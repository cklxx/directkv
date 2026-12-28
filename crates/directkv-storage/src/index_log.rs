//! Crash-safe append-only L2 index log + compacted snapshot next to the slab.
//!
//! Record (44B LE): magic|seq|key_lo|key_hi|slot|len|flags|crc32c, CRC32C over the
//! first 40B via the hardware path. A torn tail (partial/bad-CRC record) stops
//! replay and is truncated to the last good offset. Records are appended only
//! after `io_uring` completion, so a truncated tail never indexes a torn payload.
//!
//! Periodically the full index is atomically snapshotted (tmp+rename+dir fsync)
//! and the log truncated; a crash between rename and truncation is handled by
//! skipping records with `seq <= snapshot.last_seq`.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use directkv_core::BlockKey;
use directkv_sys::crc32c_hw;

const LOG_MAGIC: u32 = 0x444B_564C; // "DKVL"
const SNAP_MAGIC: u32 = 0x444B_5653; // "DKVS"
const SNAP_VERSION: u32 = 1;
const RECORD_LEN: usize = 44;
pub const INDEX_RECORD_LEN: usize = RECORD_LEN;
const RECORD_CRC_OFF: usize = 40;
const FLAG_UPSERT: u32 = 0;
const FLAG_DELETE: u32 = 1;
const SNAP_HEADER_LEN: usize = 20;
const SNAP_ENTRY_LEN: usize = 24;
const SNAP_CRC_LEN: usize = 4;
pub const DEFAULT_SNAPSHOT_EVERY: u64 = 2048;
const POISONED_ERR_MSG: &str = "index log poisoned after prior I/O failure";

#[derive(Debug, Clone, Copy)]
pub struct IndexRecord {
    pub seq: u64,
    pub key: BlockKey,
    pub disk_slot: u32,
    pub payload_len: u32,
    pub delete: bool,
}

impl IndexRecord {
    pub fn upsert(seq: u64, key: BlockKey, disk_slot: u32, payload_len: u32) -> Self {
        Self {
            seq,
            key,
            disk_slot,
            payload_len,
            delete: false,
        }
    }

    pub fn delete(seq: u64, key: BlockKey) -> Self {
        Self {
            seq,
            key,
            disk_slot: 0,
            payload_len: 0,
            delete: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SnapshotEntry {
    pub key: BlockKey,
    pub disk_slot: u32,
    pub payload_len: u32,
}

/// Fully recovered index state returned by [`IndexLog::recover`].
pub struct ReplayedIndex {
    pub snapshot: Vec<SnapshotEntry>,
    pub ops: Vec<IndexRecord>,
    /// Highest sequence number seen in snapshot + log.
    pub last_seq: u64,
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct IndexLogFaults {
    pub fail_append_after_partial_bytes: Option<usize>,
    pub fail_append_sync: bool,
    pub fail_dir_sync: bool,
}

pub struct IndexLog {
    file: File,
    snap_path: PathBuf,
    tmp_path: PathBuf,
    last_seq: u64,
    since_snapshot: u64,
    snapshot_every: u64,
    poisoned: bool,
    #[cfg(test)]
    pub(crate) faults: IndexLogFaults,
}

fn sidecar_for(slab: &Path, suffix: &str) -> PathBuf {
    let mut name = slab.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

pub fn log_path_for(slab: &Path) -> PathBuf {
    sidecar_for(slab, ".idx.log")
}

pub fn snapshot_path_for(slab: &Path) -> PathBuf {
    sidecar_for(slab, ".idx.snap")
}

pub fn encode_record(rec: &IndexRecord) -> [u8; RECORD_LEN] {
    let mut b = [0u8; RECORD_LEN];
    b[0..4].copy_from_slice(&LOG_MAGIC.to_le_bytes());
    b[4..12].copy_from_slice(&rec.seq.to_le_bytes());
    b[12..20].copy_from_slice(&rec.key.lo.to_le_bytes());
    b[20..28].copy_from_slice(&rec.key.hi.to_le_bytes());
    b[28..32].copy_from_slice(&rec.disk_slot.to_le_bytes());
    b[32..36].copy_from_slice(&rec.payload_len.to_le_bytes());
    b[36..40].copy_from_slice(&(if rec.delete { FLAG_DELETE } else { FLAG_UPSERT }).to_le_bytes());
    let crc = crc32c_hw(&b[..RECORD_CRC_OFF]);
    b[RECORD_CRC_OFF..44].copy_from_slice(&crc.to_le_bytes());
    b
}

pub fn parse_record(buf: &[u8]) -> Option<IndexRecord> {
    if buf.len() < RECORD_LEN {
        return None;
    }
    if u32::from_le_bytes(buf[0..4].try_into().ok()?) != LOG_MAGIC {
        return None;
    }
    let stored_crc = u32::from_le_bytes(buf[40..44].try_into().ok()?);
    if crc32c_hw(&buf[..40]) != stored_crc {
        return None;
    }
    let seq = u64::from_le_bytes(buf[4..12].try_into().ok()?);
    let lo = u64::from_le_bytes(buf[12..20].try_into().ok()?);
    let hi = u64::from_le_bytes(buf[20..28].try_into().ok()?);
    let disk_slot = u32::from_le_bytes(buf[28..32].try_into().ok()?);
    let payload_len = u32::from_le_bytes(buf[32..36].try_into().ok()?);
    let flags = u32::from_le_bytes(buf[36..40].try_into().ok()?);
    Some(IndexRecord {
        seq,
        key: BlockKey::new(lo, hi),
        disk_slot,
        payload_len,
        delete: flags == FLAG_DELETE,
    })
}

fn load_snapshot(path: &Path) -> io::Result<Option<(u64, Vec<SnapshotEntry>)>> {
    match std::fs::metadata(path) {
        Ok(m) if m.is_dir() => return Ok(None),
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let bad = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());
    if bytes.len() < SNAP_HEADER_LEN + SNAP_CRC_LEN {
        return Err(bad("index snapshot truncated"));
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if magic != SNAP_MAGIC || version != SNAP_VERSION {
        return Err(bad("index snapshot has bad magic/version"));
    }
    let last_seq = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let entries_bytes = count
        .checked_mul(SNAP_ENTRY_LEN)
        .ok_or_else(|| bad("index snapshot entry count overflow"))?;
    let body_len = SNAP_HEADER_LEN
        .checked_add(entries_bytes)
        .ok_or_else(|| bad("index snapshot body overflow"))?;
    let expected_len = body_len
        .checked_add(SNAP_CRC_LEN)
        .ok_or_else(|| bad("index snapshot length overflow"))?;
    if bytes.len() != expected_len {
        return Err(bad("index snapshot has unexpected length"));
    }
    let stored_crc = u32::from_le_bytes(bytes[body_len..body_len + 4].try_into().unwrap());
    if crc32c_hw(&bytes[..body_len]) != stored_crc {
        return Err(bad("index snapshot CRC mismatch"));
    }
    let mut entries = Vec::with_capacity(count);
    let mut off = SNAP_HEADER_LEN;
    for _ in 0..count {
        let lo = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap());
        let disk_slot = u32::from_le_bytes(bytes[off + 16..off + 20].try_into().unwrap());
        let payload_len = u32::from_le_bytes(bytes[off + 20..off + 24].try_into().unwrap());
        entries.push(SnapshotEntry {
            key: BlockKey::new(lo, hi),
            disk_slot,
            payload_len,
        });
        off += SNAP_ENTRY_LEN;
    }
    Ok(Some((last_seq, entries)))
}

fn snapshot_threshold(snapshot_every: u64) -> u64 {
    if snapshot_every == 0 {
        DEFAULT_SNAPSHOT_EVERY
    } else {
        snapshot_every
    }
}

impl IndexLog {
    /// Open (or create) the log after recovering its prefix. Returns the snapshot
    /// entries and post-snapshot ops that the tier must apply to its maps.
    pub fn recover(slab: &Path, snapshot_every: u64) -> io::Result<(Self, ReplayedIndex)> {
        let log_path = log_path_for(slab);
        let snap_path = snapshot_path_for(slab);
        let tmp_path = {
            let name = slab
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            slab.with_file_name(format!("{}.idx.snap.tmp", name))
        };

        let (snap_seq, snapshot) = match load_snapshot(&snap_path)? {
            Some((seq, entries)) => (seq, entries),
            None => (0, Vec::new()),
        };

        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&log_path)?;

        let mut raw = Vec::new();
        file.read_to_end(&mut raw)?;

        let mut ops = Vec::new();
        let mut last_seq = snap_seq;
        let mut applied = 0u64;
        let mut good_len = 0usize;
        let mut off = 0usize;
        while off + RECORD_LEN <= raw.len() {
            match parse_record(&raw[off..off + RECORD_LEN]) {
                Some(rec) => {
                    if rec.seq > snap_seq {
                        ops.push(rec);
                        applied += 1;
                    }
                    if rec.seq > last_seq {
                        last_seq = rec.seq;
                    }
                    good_len = off + RECORD_LEN;
                    off += RECORD_LEN;
                }
                None => {
                    // Only a torn record at the physical tail may be truncated;
                    // corruption strictly inside the log fails closed so later
                    // committed records are never silently discarded.
                    if off + RECORD_LEN >= raw.len() {
                        break;
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("corrupt index log record at offset {off}"),
                    ));
                }
            }
        }
        // Truncate a torn tail (partial record or CRC failure at the end).
        if good_len < raw.len() {
            file.set_len(good_len as u64)?;
            file.sync_all()?;
        }

        let log = Self {
            file,
            snap_path,
            tmp_path,
            last_seq,
            since_snapshot: applied,
            snapshot_every: snapshot_threshold(snapshot_every),
            poisoned: false,
            #[cfg(test)]
            faults: IndexLogFaults::default(),
        };
        Ok((
            log,
            ReplayedIndex {
                snapshot,
                ops,
                last_seq,
            },
        ))
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn last_seq(&self) -> u64 {
        self.last_seq
    }

    pub fn should_compact(&self) -> bool {
        self.since_snapshot >= self.snapshot_every
    }

    fn write_and_sync_append(&mut self, buf: &[u8]) -> io::Result<()> {
        #[cfg(test)]
        if let Some(partial) = self.faults.fail_append_after_partial_bytes {
            let n = partial.min(buf.len());
            if n > 0 {
                self.file.write_all(&buf[..n])?;
            }
            return Err(io::Error::other("injected append write_all failure"));
        }
        self.file.write_all(buf)?;
        #[cfg(test)]
        if self.faults.fail_append_sync {
            return Err(io::Error::other("injected append sync_all failure"));
        }
        self.file.sync_all()
    }

    fn sync_parent_dir(&self, parent: &Path) -> io::Result<()> {
        #[cfg(test)]
        if self.faults.fail_dir_sync {
            return Err(io::Error::other("injected parent dir sync_all failure"));
        }
        let dir = File::open(parent)?;
        dir.sync_all()
    }

    /// Assign monotonic sequences, append the batch, and fsync so the index
    /// records survive a process crash / host power loss.
    pub fn append_batch(&mut self, records: &mut [IndexRecord]) -> io::Result<()> {
        if self.poisoned {
            return Err(io::Error::other(POISONED_ERR_MSG));
        }
        if records.is_empty() {
            return Ok(());
        }
        let orig_len = self.file.metadata()?.len();
        let mut next_seq = self.last_seq;
        let mut buf = Vec::with_capacity(records.len() * RECORD_LEN);
        for rec in records.iter_mut() {
            next_seq += 1;
            rec.seq = next_seq;
            buf.extend_from_slice(&encode_record(rec));
        }
        if let Err(e) = self.write_and_sync_append(&buf) {
            let _ = self.file.set_len(orig_len);
            let _ = self.file.sync_all();
            self.poisoned = true;
            return Err(e);
        }
        self.last_seq = next_seq;
        self.since_snapshot += records.len() as u64;
        Ok(())
    }

    /// Atomically write a full-index snapshot and reset the log. Crash-safe:
    /// temp file fsync + rename + parent-directory fsync before log truncation.
    pub fn compact(&mut self, entries: &[SnapshotEntry]) -> io::Result<()> {
        if self.poisoned {
            return Err(io::Error::other(POISONED_ERR_MSG));
        }
        let mut body = Vec::with_capacity(SNAP_HEADER_LEN + entries.len() * SNAP_ENTRY_LEN + 4);
        body.extend_from_slice(&SNAP_MAGIC.to_le_bytes());
        body.extend_from_slice(&SNAP_VERSION.to_le_bytes());
        body.extend_from_slice(&self.last_seq.to_le_bytes());
        body.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for e in entries {
            body.extend_from_slice(&e.key.lo.to_le_bytes());
            body.extend_from_slice(&e.key.hi.to_le_bytes());
            body.extend_from_slice(&e.disk_slot.to_le_bytes());
            body.extend_from_slice(&e.payload_len.to_le_bytes());
        }
        let crc = crc32c_hw(&body);
        body.extend_from_slice(&crc.to_le_bytes());

        let write_tmp = || -> io::Result<()> {
            let mut tmp = File::create(&self.tmp_path)?;
            tmp.write_all(&body)?;
            tmp.sync_all()
        };
        if let Err(e) = write_tmp() {
            let _ = std::fs::remove_file(&self.tmp_path);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&self.tmp_path, &self.snap_path) {
            let _ = std::fs::remove_file(&self.tmp_path);
            return Err(e);
        }
        let parent = match self.snap_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        self.sync_parent_dir(parent)?;
        self.file.set_len(0)?;
        self.file.sync_all()?;
        self.since_snapshot = 0;
        Ok(())
    }
}

/// Remove slab sidecars (log, snapshot, temp) when the tier is configured to
/// delete its files on drop.
pub fn remove_sidecars(slab: &Path) {
    for p in [log_path_for(slab), snapshot_path_for(slab)] {
        let _ = std::fs::remove_file(p);
    }
    let tmp = {
        let name = slab
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        slab.with_file_name(format!("{}.idx.snap.tmp", name))
    };
    let _ = std::fs::remove_file(tmp);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_slab(tag: &str) -> (PathBuf, TempDir) {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dkv-idxlog-unit-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        (dir.join("node.slab"), TempDir(dir))
    }

    #[test]
    fn compact_parent_dir_fsync_error_preserves_wal_and_is_retryable() {
        let (slab, _guard) = temp_slab("dir-fsync");
        let log_path = log_path_for(&slab);
        let (mut log, _) = IndexLog::recover(&slab, 2).unwrap();

        let mut recs = vec![
            IndexRecord::upsert(0, BlockKey::new(1, 0), 0, 128),
            IndexRecord::upsert(0, BlockKey::new(2, 0), 1, 256),
        ];
        log.append_batch(&mut recs).unwrap();
        assert!(log.should_compact());
        let wal_len_before = std::fs::metadata(&log_path).unwrap().len();
        assert_eq!(wal_len_before, (2 * RECORD_LEN) as u64);

        let entries = vec![
            SnapshotEntry {
                key: BlockKey::new(1, 0),
                disk_slot: 0,
                payload_len: 128,
            },
            SnapshotEntry {
                key: BlockKey::new(2, 0),
                disk_slot: 1,
                payload_len: 256,
            },
        ];
        log.faults.fail_dir_sync = true;
        let err = log
            .compact(&entries)
            .expect_err("parent dir fsync failure must propagate");
        assert!(err.to_string().contains("parent dir sync_all"));
        assert!(!log.is_poisoned(), "compact failure must not poison log");
        assert!(
            log.should_compact(),
            "since_snapshot must stay unchanged so compaction is retryable"
        );
        assert_eq!(
            std::fs::metadata(&log_path).unwrap().len(),
            wal_len_before,
            "WAL must not be truncated before parent dir fsync succeeds"
        );

        // Retry after clearing fault must succeed and truncate WAL.
        log.faults.fail_dir_sync = false;
        log.compact(&entries)
            .expect("retryable compact must succeed");
        assert!(!log.should_compact());
        assert_eq!(std::fs::metadata(&log_path).unwrap().len(), 0);
        drop(log);

        let (_reopened, replayed) = IndexLog::recover(&slab, 2).unwrap();
        assert_eq!(replayed.snapshot.len(), 2);
        assert!(replayed.ops.is_empty());
        assert_eq!(replayed.last_seq, 2);
    }

    #[test]
    fn append_partial_write_error_preserves_seq_rolls_back_and_poisons_log() {
        let (slab, _guard) = temp_slab("partial-write");
        let log_path = log_path_for(&slab);
        let (mut log, _) = IndexLog::recover(&slab, 100).unwrap();

        let mut good = vec![
            IndexRecord::upsert(0, BlockKey::new(10, 0), 0, 64),
            IndexRecord::upsert(0, BlockKey::new(11, 0), 1, 64),
        ];
        log.append_batch(&mut good).unwrap();
        assert_eq!(log.last_seq(), 2);
        let orig_len = std::fs::metadata(&log_path).unwrap().len();
        assert_eq!(orig_len, (2 * RECORD_LEN) as u64);

        log.faults.fail_append_after_partial_bytes = Some(13);
        let mut doomed = vec![
            IndexRecord::upsert(0, BlockKey::new(12, 0), 2, 64),
            IndexRecord::upsert(0, BlockKey::new(13, 0), 3, 64),
        ];
        log.append_batch(&mut doomed)
            .expect_err("injected partial write must fail");
        assert_eq!(log.last_seq(), 2, "last_seq must not advance on error");
        assert!(
            log.is_poisoned(),
            "log must be poisoned after append I/O error"
        );
        assert_eq!(
            std::fs::metadata(&log_path).unwrap().len(),
            orig_len,
            "partial torn tail must be rolled back to orig_len"
        );

        // Subsequent mutations fail immediately while poisoned.
        log.faults.fail_append_after_partial_bytes = None;
        let mut later = vec![IndexRecord::upsert(0, BlockKey::new(14, 0), 4, 64)];
        let err = log
            .append_batch(&mut later)
            .expect_err("poisoned append must fail");
        assert!(err.to_string().contains("poisoned"));
        let err = log.compact(&[]).expect_err("poisoned compact must fail");
        assert!(err.to_string().contains("poisoned"));
        drop(log);

        // Clean recovery via recover() restores exact pre-error state.
        let (reopened, replayed) = IndexLog::recover(&slab, 100).unwrap();
        assert!(!reopened.is_poisoned());
        assert_eq!(replayed.last_seq, 2);
        assert_eq!(replayed.ops.len(), 2);
        assert_eq!(replayed.ops[0].key, BlockKey::new(10, 0));
        assert_eq!(replayed.ops[1].key, BlockKey::new(11, 0));
    }

    #[test]
    fn append_sync_error_preserves_seq_rolls_back_and_poisons_log() {
        let (slab, _guard) = temp_slab("sync-err");
        let log_path = log_path_for(&slab);
        let (mut log, _) = IndexLog::recover(&slab, 100).unwrap();

        let mut good = vec![IndexRecord::upsert(0, BlockKey::new(20, 0), 0, 64)];
        log.append_batch(&mut good).unwrap();
        let orig_len = std::fs::metadata(&log_path).unwrap().len();

        log.faults.fail_append_sync = true;
        let mut doomed = vec![IndexRecord::upsert(0, BlockKey::new(21, 0), 1, 64)];
        log.append_batch(&mut doomed)
            .expect_err("injected sync_all error must fail");
        assert_eq!(log.last_seq(), 1);
        assert!(log.is_poisoned());
        assert_eq!(std::fs::metadata(&log_path).unwrap().len(), orig_len);
        drop(log);

        let (reopened, replayed) = IndexLog::recover(&slab, 100).unwrap();
        assert!(!reopened.is_poisoned());
        assert_eq!(replayed.last_seq, 1);
        assert_eq!(replayed.ops.len(), 1);
        assert_eq!(replayed.ops[0].key, BlockKey::new(20, 0));
    }

    #[test]
    fn corrupt_snapshot_fails_closed() {
        // Bad CRC / truncated snapshot must return InvalidData, never 0 keys.
        for truncate in [false, true] {
            let (slab, _guard) = temp_slab(if truncate { "snap-trunc" } else { "snap-crc" });
            let (mut log, _) = IndexLog::recover(&slab, 2).unwrap();
            let mut recs = vec![
                IndexRecord::upsert(0, BlockKey::new(1, 0), 0, 64),
                IndexRecord::upsert(0, BlockKey::new(2, 0), 1, 64),
            ];
            log.append_batch(&mut recs).unwrap();
            let entries = vec![
                SnapshotEntry {
                    key: BlockKey::new(1, 0),
                    disk_slot: 0,
                    payload_len: 64,
                },
                SnapshotEntry {
                    key: BlockKey::new(2, 0),
                    disk_slot: 1,
                    payload_len: 64,
                },
            ];
            log.compact(&entries).unwrap();
            drop(log);
            let snap = snapshot_path_for(&slab);
            let mut bytes = std::fs::read(&snap).unwrap();
            if truncate {
                bytes.truncate(bytes.len() - 3);
            } else {
                bytes[10] ^= 0xFF;
            }
            std::fs::write(&snap, &bytes).unwrap();
            let err = IndexLog::recover(&slab, 2)
                .err()
                .expect("corrupt snapshot must fail closed");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn mid_log_corruption_fails_closed_without_truncating_later_records() {
        let (slab, _guard) = temp_slab("mid-corrupt");
        let log_path = log_path_for(&slab);
        let (mut log, _) = IndexLog::recover(&slab, 100).unwrap();
        let mut recs = vec![
            IndexRecord::upsert(0, BlockKey::new(11, 0), 0, 64),
            IndexRecord::upsert(0, BlockKey::new(12, 0), 1, 64),
            IndexRecord::upsert(0, BlockKey::new(13, 0), 2, 64),
        ];
        log.append_batch(&mut recs).unwrap();
        drop(log);

        let mut raw = std::fs::read(&log_path).unwrap();
        assert_eq!(raw.len(), 3 * RECORD_LEN);
        raw[RECORD_LEN + 7] ^= 0xFF;
        std::fs::write(&log_path, &raw).unwrap();

        let err = IndexLog::recover(&slab, 100)
            .err()
            .expect("mid-log corruption must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            std::fs::metadata(&log_path).unwrap().len(),
            (3 * RECORD_LEN) as u64,
            "mid-log corruption must not truncate later committed records"
        );
    }

    #[test]
    fn torn_log_tail_record_is_truncated() {
        let (slab, _guard) = temp_slab("tail-torn");
        let log_path = log_path_for(&slab);
        let (mut log, _) = IndexLog::recover(&slab, 100).unwrap();
        let mut recs = vec![
            IndexRecord::upsert(0, BlockKey::new(21, 0), 0, 64),
            IndexRecord::upsert(0, BlockKey::new(22, 0), 1, 64),
        ];
        log.append_batch(&mut recs).unwrap();
        drop(log);

        let mut raw = std::fs::read(&log_path).unwrap();
        let clean_len = raw.len();
        let mut torn = [0u8; RECORD_LEN];
        torn[0..4].copy_from_slice(&LOG_MAGIC.to_le_bytes());
        raw.extend_from_slice(&torn);
        std::fs::write(&log_path, &raw).unwrap();

        let (_reopened, replayed) = IndexLog::recover(&slab, 100).unwrap();
        assert_eq!(replayed.ops.len(), 2);
        assert_eq!(replayed.last_seq, 2);
        assert_eq!(
            std::fs::metadata(&log_path).unwrap().len(),
            clean_len as u64
        );
    }
}
