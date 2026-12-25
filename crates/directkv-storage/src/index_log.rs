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
        Self { seq, key, disk_slot, payload_len, delete: false }
    }

    pub fn delete(seq: u64, key: BlockKey) -> Self {
        Self { seq, key, disk_slot: 0, payload_len: 0, delete: true }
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

pub struct IndexLog {
    file: File,
    snap_path: PathBuf,
    tmp_path: PathBuf,
    last_seq: u64,
    since_snapshot: u64,
    snapshot_every: u64,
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

fn load_snapshot(path: &Path) -> Option<(u64, Vec<SnapshotEntry>)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < SNAP_HEADER_LEN + SNAP_CRC_LEN {
        return None;
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if magic != SNAP_MAGIC || version != SNAP_VERSION {
        return None;
    }
    let last_seq = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let count = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let body_len = SNAP_HEADER_LEN + count * SNAP_ENTRY_LEN;
    if bytes.len() != body_len + SNAP_CRC_LEN {
        return None;
    }
    let stored_crc = u32::from_le_bytes(bytes[body_len..body_len + 4].try_into().ok()?);
    if crc32c_hw(&bytes[..body_len]) != stored_crc {
        return None;
    }
    let mut entries = Vec::with_capacity(count);
    let mut off = SNAP_HEADER_LEN;
    for _ in 0..count {
        let lo = u64::from_le_bytes(bytes[off..off + 8].try_into().ok()?);
        let hi = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().ok()?);
        let disk_slot = u32::from_le_bytes(bytes[off + 16..off + 20].try_into().ok()?);
        let payload_len = u32::from_le_bytes(bytes[off + 20..off + 24].try_into().ok()?);
        entries.push(SnapshotEntry { key: BlockKey::new(lo, hi), disk_slot, payload_len });
        off += SNAP_ENTRY_LEN;
    }
    Some((last_seq, entries))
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

        let (snap_seq, snapshot) = match load_snapshot(&snap_path) {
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
                None => break,
            }
        }
        // Truncate a torn tail (partial record or CRC failure at the end).
        if good_len < raw.len() {
            file.set_len(good_len as u64)?;
        }

        let log = Self {
            file,
            snap_path,
            tmp_path,
            last_seq,
            since_snapshot: applied,
            snapshot_every: snapshot_threshold(snapshot_every),
        };
        Ok((log, ReplayedIndex { snapshot, ops, last_seq }))
    }

    pub fn should_compact(&self) -> bool {
        self.since_snapshot >= self.snapshot_every
    }

    /// Assign monotonic sequences, append the batch, and fsync so the index
    /// records survive a process crash / host power loss.
    pub fn append_batch(&mut self, records: &mut [IndexRecord]) -> io::Result<()> {
        let mut buf = Vec::with_capacity(records.len() * RECORD_LEN);
        for rec in records.iter_mut() {
            self.last_seq += 1;
            rec.seq = self.last_seq;
            buf.extend_from_slice(&encode_record(rec));
        }
        self.file.write_all(&buf)?;
        self.file.sync_all()?;
        self.since_snapshot += records.len() as u64;
        Ok(())
    }

    /// Atomically write a full-index snapshot and reset the log. Crash-safe:
    /// temp file fsync + rename + parent-directory fsync before log truncation.
    pub fn compact(&mut self, entries: &[SnapshotEntry]) -> io::Result<()> {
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

        {
            let mut tmp = File::create(&self.tmp_path)?;
            tmp.write_all(&body)?;
            tmp.sync_all()?;
        }
        std::fs::rename(&self.tmp_path, &self.snap_path)?;
        if let Some(parent) = self.snap_path.parent() {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
        self.file.set_len(0)?;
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
