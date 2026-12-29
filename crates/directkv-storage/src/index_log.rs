//! Crash-safe append-only L2 index log + compacted snapshot next to the slab.
//!
//! V2 record (52B LE): magic|seq|key_lo|key_hi|slot|len|flags|hlc_ts|crc32c,
//! CRC32C over the first 48B via the hardware path. Legacy V1 records (44B,
//! no `hlc_ts`) are still parsed so existing slabs upgrade transparently.
//! V3 records (52B, magic `DKVO`) reuse the same layout and add the durable GC
//! HLC floor flag (3) whose `hlc_ts` field carries the monotonic floor.
//! `flags` distinguishes an upsert (0), a durable delete tombstone (1), a
//! durable ring-eviction intent (2), and a GC floor watermark (3). A torn tail
//! (partial/bad-CRC record) stops replay and is truncated to the last good
//! offset. Records are appended only after `io_uring` completion, so a
//! truncated tail never indexes a torn payload.
//!
//! Periodically the full index is atomically snapshotted (tmp+rename+dir fsync)
//! and the log truncated; a crash between rename and truncation is handled by
//! skipping records with `seq <= snapshot.last_seq`.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use directkv_core::BlockKey;
use directkv_sys::crc32c_hw;

const LOG_MAGIC_V1: u32 = 0x444B_564C; // "DKVL" (legacy, 44B records)
const LOG_MAGIC_V2: u32 = 0x444B_564E; // "DKVN" (versioned, 52B records)
const LOG_MAGIC_V3: u32 = 0x444B_564F; // "DKVO" (52B records + GC floor flag)
const SNAP_MAGIC: u32 = 0x444B_5653; // "DKVS"
const SNAP_VERSION_V1: u32 = 1;
const SNAP_VERSION_V2: u32 = 2;
const SNAP_VERSION: u32 = 3;
const RECORD_V1_LEN: usize = 44;
const RECORD_LEN: usize = 52;
pub const INDEX_RECORD_LEN: usize = RECORD_LEN;
const RECORD_CRC_OFF: usize = 48;
const FLAG_UPSERT: u32 = 0;
const FLAG_DELETE: u32 = 1;
const FLAG_EVICT: u32 = 2;
const FLAG_GC_FLOOR: u32 = 3;
const SNAP_HEADER_LEN: usize = 20;
const SNAP_HEADER_V3_LEN: usize = 28;
const SNAP_ENTRY_V1_LEN: usize = 24;
const SNAP_ENTRY_LEN: usize = 36;
const SNAP_CRC_LEN: usize = 4;
pub const DEFAULT_SNAPSHOT_EVERY: u64 = 2048;
const POISONED_ERR_MSG: &str = "index log poisoned after prior I/O failure";

/// Mutation HLC validation for recovery/replay. Legacy V1 records/snapshots
/// carry `0` (seeded from the on-disk slot header later), while every other
/// value must be a valid non-reserved mutation HLC.
#[inline]
fn valid_or_legacy_hlc(hlc: u64) -> bool {
    hlc == 0 || crate::valid_mutation_hlc(hlc)
}

#[derive(Debug, Clone, Copy)]
pub struct IndexRecord {
    pub seq: u64,
    pub key: BlockKey,
    pub disk_slot: u32,
    pub payload_len: u32,
    pub hlc_ts: u64,
    pub delete: bool,
    pub evict: bool,
    /// True for a durable GC HLC floor watermark record (`hlc_ts` = floor).
    pub gc_floor: bool,
}

impl IndexRecord {
    pub fn upsert(seq: u64, key: BlockKey, disk_slot: u32, payload_len: u32) -> Self {
        Self::upsert_hlc(seq, key, disk_slot, payload_len, 0)
    }

    pub fn upsert_hlc(
        seq: u64,
        key: BlockKey,
        disk_slot: u32,
        payload_len: u32,
        hlc_ts: u64,
    ) -> Self {
        Self {
            seq,
            key,
            disk_slot,
            payload_len,
            hlc_ts,
            delete: false,
            evict: false,
            gc_floor: false,
        }
    }

    pub fn delete_hlc(seq: u64, key: BlockKey, hlc_ts: u64) -> Self {
        Self {
            seq,
            key,
            disk_slot: 0,
            payload_len: 0,
            hlc_ts,
            delete: true,
            evict: false,
            gc_floor: false,
        }
    }

    pub fn evict_hlc(seq: u64, key: BlockKey, hlc_ts: u64) -> Self {
        Self {
            seq,
            key,
            disk_slot: 0,
            payload_len: 0,
            hlc_ts,
            delete: false,
            evict: true,
            gc_floor: false,
        }
    }

    pub fn gc_floor(seq: u64, floor_hlc: u64) -> Self {
        Self {
            seq,
            key: BlockKey::ZERO,
            disk_slot: 0,
            payload_len: 0,
            hlc_ts: floor_hlc,
            delete: false,
            evict: false,
            gc_floor: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SnapshotEntry {
    pub key: BlockKey,
    pub disk_slot: u32,
    pub payload_len: u32,
    pub hlc_ts: u64,
    pub delete: bool,
    pub evict: bool,
}

impl SnapshotEntry {
    pub fn upsert(key: BlockKey, disk_slot: u32, payload_len: u32, hlc_ts: u64) -> Self {
        Self {
            key,
            disk_slot,
            payload_len,
            hlc_ts,
            delete: false,
            evict: false,
        }
    }

    pub fn delete(key: BlockKey, hlc_ts: u64) -> Self {
        Self {
            key,
            disk_slot: 0,
            payload_len: 0,
            hlc_ts,
            delete: true,
            evict: false,
        }
    }

    pub fn evict(key: BlockKey, hlc_ts: u64) -> Self {
        Self {
            key,
            disk_slot: 0,
            payload_len: 0,
            hlc_ts,
            delete: false,
            evict: true,
        }
    }
}

/// Fully recovered index state returned by [`IndexLog::recover`].
pub struct ReplayedIndex {
    pub snapshot: Vec<SnapshotEntry>,
    pub ops: Vec<IndexRecord>,
    /// Highest sequence number seen in snapshot + log.
    pub last_seq: u64,
    /// Durable GC HLC floor recovered from the V3 snapshot and/or WAL records.
    pub gc_floor_hlc: u64,
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct IndexLogFaults {
    pub fail_append_after_partial_bytes: Option<usize>,
    pub fail_append_sync: bool,
    pub fail_dir_sync: bool,
    pub fail_snapshot_rename: bool,
    pub fail_gc_floor_persist: bool,
}

pub struct IndexLog {
    file: File,
    snap_path: PathBuf,
    last_seq: u64,
    since_snapshot: u64,
    snapshot_every: u64,
    gc_floor_hlc: u64,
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

fn tmp_path_for(slab: &Path) -> PathBuf {
    sidecar_for(slab, ".idx.snap.tmp")
}

/// File-name prefix for crash-recoverable snapshot temp files belonging to
/// `snap_path`. Includes the snapshot/index-log name so `remove_sidecars` can
/// reclaim only this slab's leftovers (and never another slab's active temp).
fn tmp_name_prefix(snap_path: &Path) -> String {
    let stem = snap_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    format!("dkv-snap-{stem}-")
}

fn unique_tmp_path(snap_path: &Path, attempt: u64) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = format!(
        "{}{}-{}-{}.tmp",
        tmp_name_prefix(snap_path),
        std::process::id(),
        seq,
        attempt
    );
    match snap_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(name),
        _ => PathBuf::from(name),
    }
}

#[inline]
fn encode_flags(delete: bool, evict: bool, gc_floor: bool) -> u32 {
    if gc_floor {
        FLAG_GC_FLOOR
    } else if delete {
        FLAG_DELETE
    } else if evict {
        FLAG_EVICT
    } else {
        FLAG_UPSERT
    }
}

pub fn encode_record(rec: &IndexRecord) -> [u8; RECORD_LEN] {
    let mut b = [0u8; RECORD_LEN];
    let magic = if rec.gc_floor {
        LOG_MAGIC_V3
    } else {
        LOG_MAGIC_V2
    };
    b[0..4].copy_from_slice(&magic.to_le_bytes());
    b[4..12].copy_from_slice(&rec.seq.to_le_bytes());
    b[12..20].copy_from_slice(&rec.key.lo.to_le_bytes());
    b[20..28].copy_from_slice(&rec.key.hi.to_le_bytes());
    b[28..32].copy_from_slice(&rec.disk_slot.to_le_bytes());
    b[32..36].copy_from_slice(&rec.payload_len.to_le_bytes());
    b[36..40].copy_from_slice(&encode_flags(rec.delete, rec.evict, rec.gc_floor).to_le_bytes());
    b[40..48].copy_from_slice(&rec.hlc_ts.to_le_bytes());
    let crc = crc32c_hw(&b[..RECORD_CRC_OFF]);
    b[RECORD_CRC_OFF..RECORD_LEN].copy_from_slice(&crc.to_le_bytes());
    b
}

/// Parse one complete V2 or legacy V1 record from `buf`.
/// Non-V1 records must carry a valid non-reserved HLC (or legacy zero for
/// pre-HLC V2 logs); reserved saturation sentinels are rejected.
pub fn parse_record(buf: &[u8]) -> Option<IndexRecord> {
    let rec = parse_record_raw(buf)?;
    if !valid_or_legacy_hlc(rec.hlc_ts) {
        return None;
    }
    Some(rec)
}

fn parse_record_raw(buf: &[u8]) -> Option<IndexRecord> {
    if buf.len() < 4 {
        return None;
    }
    let magic = u32::from_le_bytes(buf[0..4].try_into().ok()?);
    match magic {
        LOG_MAGIC_V2 | LOG_MAGIC_V3 => {
            if buf.len() < RECORD_LEN {
                return None;
            }
            let stored_crc = u32::from_le_bytes(buf[48..52].try_into().ok()?);
            if crc32c_hw(&buf[..48]) != stored_crc {
                return None;
            }
            let seq = u64::from_le_bytes(buf[4..12].try_into().ok()?);
            let lo = u64::from_le_bytes(buf[12..20].try_into().ok()?);
            let hi = u64::from_le_bytes(buf[20..28].try_into().ok()?);
            let disk_slot = u32::from_le_bytes(buf[28..32].try_into().ok()?);
            let payload_len = u32::from_le_bytes(buf[32..36].try_into().ok()?);
            let flags = u32::from_le_bytes(buf[36..40].try_into().ok()?);
            let hlc_ts = u64::from_le_bytes(buf[40..48].try_into().ok()?);
            let (delete, evict, gc_floor) = match flags {
                FLAG_UPSERT => (false, false, false),
                FLAG_DELETE => (true, false, false),
                FLAG_EVICT => (false, true, false),
                FLAG_GC_FLOOR if magic == LOG_MAGIC_V3 => (false, false, true),
                _ => return None,
            };
            Some(IndexRecord {
                seq,
                key: BlockKey::new(lo, hi),
                disk_slot,
                payload_len,
                hlc_ts,
                delete,
                evict,
                gc_floor,
            })
        }
        LOG_MAGIC_V1 => {
            if buf.len() < RECORD_V1_LEN {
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
            let delete = match flags {
                FLAG_UPSERT => false,
                FLAG_DELETE => true,
                _ => return None,
            };
            Some(IndexRecord {
                seq,
                key: BlockKey::new(lo, hi),
                disk_slot,
                payload_len,
                hlc_ts: 0,
                delete,
                evict: false,
                gc_floor: false,
            })
        }
        _ => None,
    }
}

fn load_snapshot(path: &Path) -> io::Result<Option<(u64, u64, Vec<SnapshotEntry>)>> {
    match std::fs::metadata(path) {
        Ok(m) if m.is_dir() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "index snapshot path is a directory",
            ));
        }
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
    if bytes.len() < SNAP_HEADER_LEN {
        return Err(bad("index snapshot truncated"));
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if magic != SNAP_MAGIC
        || (version != SNAP_VERSION && version != SNAP_VERSION_V2 && version != SNAP_VERSION_V1)
    {
        return Err(bad("index snapshot has bad magic/version"));
    }
    let header_len = if version == SNAP_VERSION {
        SNAP_HEADER_V3_LEN
    } else {
        SNAP_HEADER_LEN
    };
    if bytes.len() < header_len + SNAP_CRC_LEN {
        return Err(bad("index snapshot truncated"));
    }
    let entry_len = if version == SNAP_VERSION_V1 {
        SNAP_ENTRY_V1_LEN
    } else {
        SNAP_ENTRY_LEN
    };
    let last_seq = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let gc_floor_hlc = if version == SNAP_VERSION {
        u64::from_le_bytes(bytes[20..28].try_into().unwrap())
    } else {
        0
    };
    if !valid_or_legacy_hlc(gc_floor_hlc) {
        return Err(bad(
            "index snapshot gc_floor_hlc uses reserved HLC sentinel",
        ));
    }
    let entries_bytes = count
        .checked_mul(entry_len)
        .ok_or_else(|| bad("index snapshot entry count overflow"))?;
    let body_len = header_len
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
    let mut off = header_len;
    for _ in 0..count {
        let lo = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap());
        let disk_slot = u32::from_le_bytes(bytes[off + 16..off + 20].try_into().unwrap());
        let payload_len = u32::from_le_bytes(bytes[off + 20..off + 24].try_into().unwrap());
        let (hlc_ts, delete, evict) = if version == SNAP_VERSION_V1 {
            (0, false, false)
        } else {
            let hlc_ts = u64::from_le_bytes(bytes[off + 24..off + 32].try_into().unwrap());
            if !valid_or_legacy_hlc(hlc_ts) {
                return Err(bad("index snapshot entry uses reserved HLC sentinel"));
            }
            let flags = u32::from_le_bytes(bytes[off + 32..off + 36].try_into().unwrap());
            let (delete, evict) = match flags {
                FLAG_UPSERT => (false, false),
                FLAG_DELETE => (true, false),
                FLAG_EVICT => (false, true),
                _ => return Err(bad("index snapshot entry has unknown flags")),
            };
            (hlc_ts, delete, evict)
        };
        entries.push(SnapshotEntry {
            key: BlockKey::new(lo, hi),
            disk_slot,
            payload_len,
            hlc_ts,
            delete,
            evict,
        });
        off += entry_len;
    }
    Ok(Some((last_seq, gc_floor_hlc, entries)))
}

fn snapshot_threshold(snapshot_every: u64) -> u64 {
    if snapshot_every == 0 {
        DEFAULT_SNAPSHOT_EVERY
    } else {
        snapshot_every
    }
}

/// Fsync the parent directory of `path` so a newly created file's directory
/// entry survives power loss.
pub(crate) fn sync_parent_dir_for(path: &Path) -> io::Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let dir = File::open(parent)?;
    dir.sync_all()
}

impl IndexLog {
    /// Open (or create) the log after recovering its prefix. Returns the snapshot
    /// entries and post-snapshot ops that the tier must apply to its maps.
    pub fn recover(slab: &Path, snapshot_every: u64) -> io::Result<(Self, ReplayedIndex)> {
        Self::recover_inner(slab, snapshot_every, false)
    }

    fn recover_inner(
        slab: &Path,
        snapshot_every: u64,
        fail_new_log_dir_sync: bool,
    ) -> io::Result<(Self, ReplayedIndex)> {
        let log_path = log_path_for(slab);
        let snap_path = snapshot_path_for(slab);

        let (snap_seq, snap_floor, snapshot) = match load_snapshot(&snap_path)? {
            Some((seq, floor, entries)) => (seq, floor, entries),
            None => (0, 0, Vec::new()),
        };

        let log_existed = match std::fs::metadata(&log_path) {
            Ok(_) => true,
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => return Err(e),
        };
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&log_path)?;
        if !log_existed {
            let sync_res = if fail_new_log_dir_sync {
                Err(io::Error::other(
                    "injected new log parent dir sync_all failure",
                ))
            } else {
                sync_parent_dir_for(&log_path)
            };
            if let Err(e) = sync_res {
                // Unlink the newly-created log so a retry recreates it and
                // re-runs the parent-directory fsync.
                drop(file);
                let _ = std::fs::remove_file(&log_path);
                return Err(e);
            }
        }

        let mut raw = Vec::new();
        if let Err(e) = file.read_to_end(&mut raw) {
            if !log_existed {
                drop(file);
                let _ = std::fs::remove_file(&log_path);
            }
            return Err(e);
        }

        let mut ops = Vec::new();
        let mut last_seq = snap_seq;
        let mut applied = 0u64;
        let mut gc_floor_hlc = snap_floor;
        let mut good_len = 0usize;
        let mut off = 0usize;
        while off < raw.len() {
            if raw.len() - off < 4 {
                break; // torn tail
            }
            let magic = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            let rec_len = match magic {
                LOG_MAGIC_V2 | LOG_MAGIC_V3 => RECORD_LEN,
                LOG_MAGIC_V1 => RECORD_V1_LEN,
                _ => {
                    // Unknown magic: only acceptable as a torn trailing record.
                    if raw.len() - off < RECORD_V1_LEN {
                        break;
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("corrupt index log record at offset {off}"),
                    ));
                }
            };
            if raw.len() - off < rec_len {
                break; // partial trailing record
            }
            match parse_record(&raw[off..off + rec_len]) {
                Some(rec) => {
                    if rec.gc_floor {
                        gc_floor_hlc = gc_floor_hlc.max(rec.hlc_ts);
                    } else if rec.seq > snap_seq {
                        ops.push(rec);
                    }
                    if rec.seq > snap_seq {
                        applied += 1;
                    }
                    if rec.seq > last_seq {
                        last_seq = rec.seq;
                    }
                    good_len = off + rec_len;
                    off += rec_len;
                }
                None => {
                    // A CRC-valid record carrying a reserved HLC sentinel is
                    // corruption, never a torn tail: fail closed unconditionally.
                    if let Some(raw_rec) = parse_record_raw(&raw[off..off + rec_len]) {
                        if !valid_or_legacy_hlc(raw_rec.hlc_ts) {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "index log record at offset {off} uses reserved HLC sentinel"
                                ),
                            ));
                        }
                    }
                    // Only a torn record at the physical tail may be truncated;
                    // corruption strictly inside the log fails closed so later
                    // committed records are never silently discarded.
                    if off + rec_len >= raw.len() {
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
            last_seq,
            since_snapshot: applied,
            snapshot_every: snapshot_threshold(snapshot_every),
            gc_floor_hlc,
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
                gc_floor_hlc,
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

    pub fn gc_floor_hlc(&self) -> u64 {
        self.gc_floor_hlc
    }

    /// Durably persist a monotonic GC HLC floor watermark before any pruned
    /// tombstone/watermark state is dropped from snapshots. A failure poisons
    /// the log via `append_batch`, leaving older on-disk state intact.
    pub fn persist_gc_floor(&mut self, floor: u64) -> io::Result<()> {
        if floor > crate::MAX_VALID_HLC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gc floor must not use a reserved HLC sentinel",
            ));
        }
        if floor <= self.gc_floor_hlc {
            return Ok(());
        }
        #[cfg(test)]
        if self.faults.fail_gc_floor_persist {
            self.poisoned = true;
            return Err(io::Error::other("injected gc floor persist failure"));
        }
        let mut rec = IndexRecord::gc_floor(0, floor);
        self.append_batch(std::slice::from_mut(&mut rec))?;
        self.gc_floor_hlc = floor;
        Ok(())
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

    fn rename_snapshot(&self, tmp_path: &Path) -> io::Result<()> {
        #[cfg(test)]
        if self.faults.fail_snapshot_rename {
            return Err(io::Error::other("injected snapshot rename failure"));
        }
        std::fs::rename(tmp_path, &self.snap_path)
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
        if records.iter().any(|r| r.hlc_ts > crate::MAX_VALID_HLC) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "record HLC must not use a reserved sentinel",
            ));
        }
        let next_end_seq = self
            .last_seq
            .checked_add(records.len() as u64)
            .ok_or_else(|| io::Error::other("index sequence exhausted"))?;
        let mut next_seq = self.last_seq;
        let mut max_gc_floor = self.gc_floor_hlc;
        let mut buf = Vec::with_capacity(records.len() * RECORD_LEN);
        for rec in records.iter_mut() {
            next_seq += 1;
            rec.seq = next_seq;
            if rec.gc_floor && rec.hlc_ts > max_gc_floor {
                max_gc_floor = rec.hlc_ts;
            }
            buf.extend_from_slice(&encode_record(rec));
        }
        debug_assert_eq!(next_seq, next_end_seq);
        if let Err(e) = self.write_and_sync_append(&buf) {
            let _ = self.file.set_len(orig_len);
            let _ = self.file.sync_all();
            self.poisoned = true;
            return Err(e);
        }
        self.last_seq = next_seq;
        self.gc_floor_hlc = max_gc_floor;
        self.since_snapshot += records.len() as u64;
        Ok(())
    }

    /// Atomically write a full-index snapshot and reset the log. Crash-safe:
    /// temp file fsync + rename + parent-directory fsync before log truncation.
    pub fn compact(&mut self, entries: &[SnapshotEntry]) -> io::Result<()> {
        if self.poisoned {
            return Err(io::Error::other(POISONED_ERR_MSG));
        }
        let entry_count = u32::try_from(entries.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "too many snapshot entries")
        })?;
        let mut body = Vec::with_capacity(SNAP_HEADER_V3_LEN + entries.len() * SNAP_ENTRY_LEN + 4);
        body.extend_from_slice(&SNAP_MAGIC.to_le_bytes());
        body.extend_from_slice(&SNAP_VERSION.to_le_bytes());
        body.extend_from_slice(&self.last_seq.to_le_bytes());
        body.extend_from_slice(&entry_count.to_le_bytes());
        body.extend_from_slice(&self.gc_floor_hlc.to_le_bytes());
        for e in entries {
            if e.hlc_ts > crate::MAX_VALID_HLC {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "snapshot entry HLC must not use a reserved sentinel",
                ));
            }
            let flags = encode_flags(e.delete, e.evict, false);
            body.extend_from_slice(&e.key.lo.to_le_bytes());
            body.extend_from_slice(&e.key.hi.to_le_bytes());
            body.extend_from_slice(&e.disk_slot.to_le_bytes());
            body.extend_from_slice(&e.payload_len.to_le_bytes());
            body.extend_from_slice(&e.hlc_ts.to_le_bytes());
            body.extend_from_slice(&flags.to_le_bytes());
        }
        let crc = crc32c_hw(&body);
        body.extend_from_slice(&crc.to_le_bytes());

        let mut tmp_opt = None;
        for attempt in 0..16 {
            let candidate = unique_tmp_path(&self.snap_path, attempt);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(f) => {
                    tmp_opt = Some((candidate, f));
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        let (tmp_path, mut tmp) = tmp_opt
            .ok_or_else(|| io::Error::other("failed to allocate unique snapshot temp file"))?;
        let mut write_tmp = || -> io::Result<()> {
            tmp.write_all(&body)?;
            tmp.sync_all()
        };
        if let Err(e) = write_tmp() {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = self.rename_snapshot(&tmp_path) {
            let _ = std::fs::remove_file(&tmp_path);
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
    let snap_path = snapshot_path_for(slab);
    for p in [log_path_for(slab), snap_path.clone(), tmp_path_for(slab)] {
        let _ = std::fs::remove_file(p);
    }
    // Reclaim crash-leftover unique snapshot temp files belonging to this
    // slab's index log stem (e.g. killed during `compact` rename).
    let prefix = tmp_name_prefix(&snap_path);
    let parent = match snap_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if let Ok(entries) = std::fs::read_dir(parent) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name.starts_with(&prefix) && name.ends_with(".tmp") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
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

    fn snap_entry(key: BlockKey, disk_slot: u32, payload_len: u32) -> SnapshotEntry {
        SnapshotEntry::upsert(key, disk_slot, payload_len, 0)
    }

    #[test]
    fn remove_sidecars_reclaims_crash_leftover_snapshot_tmp_files() {
        let (slab, _guard) = temp_slab("sidecar-tmp");
        let other_slab = slab.with_file_name("other.slab");
        let snap = snapshot_path_for(&slab);
        let own_tmp = unique_tmp_path(&snap, 0);
        let other_tmp = unique_tmp_path(&snapshot_path_for(&other_slab), 0);
        for p in [&own_tmp, &other_tmp] {
            std::fs::write(p, b"leftover").unwrap();
        }
        std::fs::write(log_path_for(&slab), b"log").unwrap();
        std::fs::write(&snap, b"snap").unwrap();
        std::fs::write(tmp_path_for(&slab), b"legacy").unwrap();

        remove_sidecars(&slab);

        assert!(
            !log_path_for(&slab).exists()
                && !snap.exists()
                && !tmp_path_for(&slab).exists()
                && !own_tmp.exists()
        );
        assert!(other_tmp.exists());
        let _ = std::fs::remove_file(&other_tmp);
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
            snap_entry(BlockKey::new(1, 0), 0, 128),
            snap_entry(BlockKey::new(2, 0), 1, 256),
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
    fn snapshot_path_is_a_directory_fails_closed() {
        let (slab, _guard) = temp_slab("snap-dir");
        std::fs::create_dir(snapshot_path_for(&slab)).unwrap();
        let err = IndexLog::recover(&slab, 100)
            .err()
            .expect("directory at snapshot path must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn new_log_creation_fsyncs_parent_dir_and_propagates_failure() {
        let (slab, _guard) = temp_slab("new-log-dirsync");
        let err = IndexLog::recover_inner(&slab, 100, true)
            .err()
            .expect("injected new-log parent dir fsync failure must propagate");
        assert!(err.to_string().contains("injected new log parent dir"));
        assert!(
            !log_path_for(&slab).exists(),
            "failed parent dir fsync must unlink the newly created log"
        );
        // Retry recreates the log and must re-run the parent dir fsync.
        let err = IndexLog::recover_inner(&slab, 100, true)
            .err()
            .expect("retry must re-run the creation dir fsync");
        assert!(err.to_string().contains("injected new log parent dir"));
        assert!(!log_path_for(&slab).exists());
        // With dir-sync healthy, creation succeeds.
        let (_log, _replayed) =
            IndexLog::recover_inner(&slab, 100, false).expect("create log with healthy dir sync");
        assert!(log_path_for(&slab).exists());
        // A subsequent recover sees an existing log and skips creation sync.
        let (_log, _replayed) =
            IndexLog::recover_inner(&slab, 100, true).expect("existing log skips create fsync");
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
                snap_entry(BlockKey::new(1, 0), 0, 64),
                snap_entry(BlockKey::new(2, 0), 1, 64),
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
        torn[0..4].copy_from_slice(&LOG_MAGIC_V2.to_le_bytes());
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

    #[test]
    fn v2_snapshot_backward_compat_and_v3_floor_persistence() {
        let (slab, _guard) = temp_slab("v2-compat");
        let key = BlockKey::new(7, 8);
        // Hand-build a legacy V2 snapshot (20B header, 36B entries, no floor).
        let mut snap = Vec::new();
        snap.extend_from_slice(&SNAP_MAGIC.to_le_bytes());
        snap.extend_from_slice(&SNAP_VERSION_V2.to_le_bytes());
        snap.extend_from_slice(&1u64.to_le_bytes()); // last_seq
        snap.extend_from_slice(&1u32.to_le_bytes()); // count
        snap.extend_from_slice(&key.lo.to_le_bytes());
        snap.extend_from_slice(&key.hi.to_le_bytes());
        snap.extend_from_slice(&0u32.to_le_bytes()); // slot
        snap.extend_from_slice(&64u32.to_le_bytes()); // len
        snap.extend_from_slice(&111u64.to_le_bytes()); // hlc
        snap.extend_from_slice(&FLAG_UPSERT.to_le_bytes());
        let crc = crc32c_hw(&snap);
        snap.extend_from_slice(&crc.to_le_bytes());
        std::fs::write(snapshot_path_for(&slab), &snap).unwrap();

        let (mut log, replayed) = IndexLog::recover(&slab, 100).unwrap();
        assert_eq!(replayed.snapshot.len(), 1);
        assert_eq!(replayed.gc_floor_hlc, 0, "V2 snapshot has no floor");
        assert_eq!(replayed.snapshot[0].hlc_ts, 111);

        // Persist a floor via a V3 WAL record, then compact into a V3 snapshot.
        log.persist_gc_floor(4242).unwrap();
        assert_eq!(log.gc_floor_hlc(), 4242);
        log.compact(&replayed.snapshot).unwrap();
        drop(log);

        let (_reopened, replayed) = IndexLog::recover(&slab, 100).unwrap();
        assert_eq!(replayed.gc_floor_hlc, 4242);
        assert_eq!(replayed.snapshot.len(), 1);
        assert!(replayed.ops.is_empty());

        // Floor record round-trips through the record codec as V3 magic.
        let mut rec = IndexRecord::gc_floor(9, 4242);
        rec.seq = 9;
        let bytes = encode_record(&rec);
        assert_eq!(
            u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            LOG_MAGIC_V3
        );
        let parsed = parse_record(&bytes).expect("floor record parses");
        assert!(parsed.gc_floor);
        assert_eq!(parsed.hlc_ts, 4242);
    }

    #[test]
    fn v1_record_is_parsed_with_zero_hlc() {
        let rec = IndexRecord::upsert_hlc(7, BlockKey::new(3, 4), 5, 99, 1234);
        let v2 = encode_record(&rec);
        let parsed = parse_record(&v2).expect("v2 parse");
        assert_eq!(parsed.hlc_ts, 1234);
        assert_eq!(parsed.seq, 7);
        assert!(!parsed.delete && !parsed.evict);

        // Hand-build a legacy V1 record (magic DKVL, 44 bytes).
        let mut v1 = [0u8; RECORD_V1_LEN];
        v1[0..4].copy_from_slice(&LOG_MAGIC_V1.to_le_bytes());
        v1[4..12].copy_from_slice(&9u64.to_le_bytes());
        v1[12..20].copy_from_slice(&11u64.to_le_bytes());
        v1[20..28].copy_from_slice(&22u64.to_le_bytes());
        v1[28..32].copy_from_slice(&3u32.to_le_bytes());
        v1[32..36].copy_from_slice(&64u32.to_le_bytes());
        v1[36..40].copy_from_slice(&FLAG_UPSERT.to_le_bytes());
        let crc = crc32c_hw(&v1[..40]);
        v1[40..44].copy_from_slice(&crc.to_le_bytes());
        let parsed_v1 = parse_record(&v1).expect("v1 parse");
        assert_eq!(parsed_v1.seq, 9);
        assert_eq!(parsed_v1.hlc_ts, 0);
    }

    #[test]
    fn persist_gc_floor_rejects_reserved_hlc_sentinels() {
        let (slab, _guard) = temp_slab("floor-sentinels");
        let (mut log, _) = IndexLog::recover(&slab, 100).unwrap();
        for bad in [u64::MAX - 1, u64::MAX] {
            let err = log
                .persist_gc_floor(bad)
                .expect_err("reserved HLC floor sentinel must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(log.gc_floor_hlc(), 0);
        }
        // The highest legal value is accepted.
        log.persist_gc_floor(crate::MAX_VALID_HLC).unwrap();
        assert_eq!(log.gc_floor_hlc(), crate::MAX_VALID_HLC);
    }

    #[test]
    fn wal_records_with_reserved_hlc_sentinels_fail_closed() {
        for bad in [u64::MAX - 1, u64::MAX] {
            let rec = IndexRecord::upsert_hlc(1, BlockKey::new(0x41, 0x42), 0, 64, bad);
            let bytes = encode_record(&rec);
            assert!(
                parse_record(&bytes).is_none(),
                "parse_record must reject reserved HLC sentinel {bad}"
            );

            let (slab, _guard) = temp_slab("wal-sentinel");
            std::fs::write(log_path_for(&slab), bytes).unwrap();
            let err = IndexLog::recover(&slab, 100)
                .err()
                .expect("WAL record with reserved HLC sentinel must fail closed");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert!(
                std::fs::metadata(log_path_for(&slab)).unwrap().len() == RECORD_LEN as u64,
                "CRC-valid sentinel record must not be silently truncated as a torn tail"
            );
        }
        // Highest valid HLC still parses and replays.
        let ok = IndexRecord::upsert_hlc(1, BlockKey::new(0x41, 0x43), 0, 64, crate::MAX_VALID_HLC);
        assert_eq!(
            parse_record(&encode_record(&ok)).unwrap().hlc_ts,
            crate::MAX_VALID_HLC
        );
    }

    #[test]
    fn snapshot_entries_with_reserved_hlc_sentinels_fail_closed() {
        for bad in [u64::MAX - 1, u64::MAX] {
            let (slab, _guard) = temp_slab("snap-sentinel");
            let key = BlockKey::new(0x51, 0x52);
            // Hand-build a V2 snapshot (20B header, 36B entries) carrying a
            // reserved sentinel HLC.
            let mut snap = Vec::new();
            snap.extend_from_slice(&SNAP_MAGIC.to_le_bytes());
            snap.extend_from_slice(&SNAP_VERSION_V2.to_le_bytes());
            snap.extend_from_slice(&1u64.to_le_bytes()); // last_seq
            snap.extend_from_slice(&1u32.to_le_bytes()); // count
            snap.extend_from_slice(&key.lo.to_le_bytes());
            snap.extend_from_slice(&key.hi.to_le_bytes());
            snap.extend_from_slice(&0u32.to_le_bytes()); // slot
            snap.extend_from_slice(&64u32.to_le_bytes()); // len
            snap.extend_from_slice(&bad.to_le_bytes()); // hlc
            snap.extend_from_slice(&FLAG_UPSERT.to_le_bytes());
            let crc = crc32c_hw(&snap);
            snap.extend_from_slice(&crc.to_le_bytes());
            std::fs::write(snapshot_path_for(&slab), &snap).unwrap();
            let err = IndexLog::recover(&slab, 100)
                .err()
                .expect("snapshot entry with reserved HLC sentinel must fail closed");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        // V3 snapshot header gc_floor_hlc carrying a sentinel also fails closed.
        let (slab, _guard) = temp_slab("snap-floor-sentinel");
        let mut snap = Vec::new();
        snap.extend_from_slice(&SNAP_MAGIC.to_le_bytes());
        snap.extend_from_slice(&SNAP_VERSION.to_le_bytes());
        snap.extend_from_slice(&0u64.to_le_bytes()); // last_seq
        snap.extend_from_slice(&0u32.to_le_bytes()); // count
        snap.extend_from_slice(&(u64::MAX - 1).to_le_bytes()); // floor
        let crc = crc32c_hw(&snap);
        snap.extend_from_slice(&crc.to_le_bytes());
        std::fs::write(snapshot_path_for(&slab), &snap).unwrap();
        let err = IndexLog::recover(&slab, 100)
            .err()
            .expect("snapshot sentinel gc_floor must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn append_batch_tracks_gc_floor_rejects_sentinel_and_compact_uses_unique_tmp() {
        let (slab, _guard) = temp_slab("wave2-hardening");
        let (mut log, _) = IndexLog::recover(&slab, 100).unwrap();
        let mut bad = vec![IndexRecord::upsert_hlc(
            0,
            BlockKey::new(1, 2),
            0,
            16,
            u64::MAX,
        )];
        assert_eq!(
            log.append_batch(&mut bad).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(!log.is_poisoned());
        let mut floor_rec = vec![IndexRecord::gc_floor(0, 777)];
        log.append_batch(&mut floor_rec).unwrap();
        assert_eq!(log.gc_floor_hlc(), 777);

        // Pre-existing symlink at the legacy temp path must not be truncated.
        let victim = slab.with_file_name("victim.txt");
        std::fs::write(&victim, b"keep-me").unwrap();
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(&victim, tmp_path_for(&slab));
        log.compact(&[]).unwrap();
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep-me");
        drop(log);

        let (_reopened, replayed) = IndexLog::recover(&slab, 100).unwrap();
        assert_eq!(replayed.gc_floor_hlc, 777);
    }
}
