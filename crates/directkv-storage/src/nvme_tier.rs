//! L2 Cold Tier: Raw Linux `io_uring` + `O_DIRECT` NVMe Slab Engine with End-to-End CRC Bridge.
//!
//! Uses 4096-byte page-aligned DMA slab buffers (`OwnedMemRegion::alloc_ddr`) and batched
//! `IORING_OP_READV` / `IORING_OP_WRITEV` syscalls directly against NVMe storage (`/data00`, `/data01`).
//!
//! Durability invariants:
//! - Slots are tracked explicitly. A live slot is never overwritten until a durable
//!   eviction record for its previous occupant has been appended and fsynced.
//! - Upsert records carry `hlc_ts`; delete records persist durable tombstone markers.
//! - Index/slot/header mismatches fail closed as `InvalidData` corruption.

use std::collections::HashMap;
use std::ffi::c_void;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use directkv_core::slab::align_up;
use directkv_core::{BlockKey, CrcBridgeManifest};
use directkv_sys::{memcpy_crc32c_raw, DkvIoCqe, DkvIoReq, IoUringEngine, OwnedMemRegion};
use parking_lot::{Mutex, RwLock};

use crate::index_log::{self, IndexLog, IndexRecord, SnapshotEntry};

const NVME_SLOT_MAGIC: u32 = 0x4E56_4D45; // "NVME"

/// Payload offset inside each page-aligned slot (header occupies the first 4 KiB).
pub const PAYLOAD_OFFSET: usize = DISK_HEADER_OFFSET;

#[derive(Debug, Clone)]
pub struct NvmeConfig {
    /// Primary slab file (first NVMe dir).
    pub path: PathBuf,
    /// Additional NVMe directories; each gets a slab with the same file name.
    /// Used by [`crate::striped::NvmeStripedTier`] to stripe one node over disks.
    pub extra_dirs: Vec<PathBuf>,
    pub num_slots: usize,
    pub max_payload_len: usize,
    pub queue_depth: u32,
    pub numa_node: Option<i32>,
    pub remove_on_drop: bool,
    /// Append-only index records per full-index snapshot; 0 uses the default (2048).
    pub snapshot_every: u64,
}

/// Common storage surface used by [`crate::engine::StorageEngine`], implemented
/// by both a single [`NvmeTier`] and a multi-disk [`crate::striped::NvmeStripedTier`].
pub trait NvmeBackend: Send + Sync {
    fn write_batch(&self, items: &[NvmeBatchItem<'_>]) -> io::Result<usize>;
    fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>>;
    fn delete(&self, key: BlockKey, hlc_ts: u64) -> io::Result<bool>;
    fn stats(&self) -> NvmeStats;
    fn contains(&self, key: BlockKey) -> bool;
    /// Persisted LWW state for every known key: `(key, last_hlc, tombstone_ts)`.
    fn recovered_key_states(&self) -> Vec<(BlockKey, u64, Option<u64>)> {
        Vec::new()
    }
}

impl NvmeBackend for NvmeTier {
    fn write_batch(&self, items: &[NvmeBatchItem<'_>]) -> io::Result<usize> {
        NvmeTier::write_batch(self, items)
    }
    fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>> {
        NvmeTier::read_one(self, key, out_buf)
    }
    fn delete(&self, key: BlockKey, hlc_ts: u64) -> io::Result<bool> {
        NvmeTier::delete(self, key, hlc_ts)
    }
    fn stats(&self) -> NvmeStats {
        NvmeTier::stats(self)
    }
    fn contains(&self, key: BlockKey) -> bool {
        NvmeTier::contains(self, key)
    }
    fn recovered_key_states(&self) -> Vec<(BlockKey, u64, Option<u64>)> {
        NvmeTier::recovered_key_states(self)
    }
}

#[derive(Debug, Clone, Copy)]
struct NvmeIndexEntry {
    disk_slot: u32,
    payload_len: u32,
    hlc_ts: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct LwwState {
    /// Highest accepted put/delete/eviction HLC observed for this key.
    last_hlc: u64,
    /// Timestamp of the latest accepted tombstone, if the key was deleted.
    tombstone_ts: Option<u64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DiskSlotHeader {
    magic: u32,
    payload_len: u32,
    key_lo: u64,
    key_hi: u64,
    payload_crc32c: u32,
    subchunk_count: u32,
    hlc_ts: u64,
    bridge_whole_crc: u32,
    pad: u32,
}

const DISK_HEADER_OFFSET: usize = 4096; // Payload starts on a clean 4096B page boundary

pub struct NvmeBatchItem<'a> {
    pub key: BlockKey,
    pub payload: &'a [u8],
    pub payload_crc32c: u32,
    pub hlc_ts: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NvmeStats {
    pub is_direct: bool,
    pub total_writes: u64,
    pub total_reads: u64,
    pub total_bytes_written: u64,
    pub total_bytes_read: u64,
    pub stored_keys: usize,
    pub compact_errors: u64,
    /// Number of committed keys durably evicted to recycle a full ring slot.
    pub slot_evictions: u64,
}

struct RingWorker {
    ring: IoUringEngine,
    dma_pool: OwnedMemRegion,
    batch_cap: usize,
    free_slots: Vec<usize>,
    slot_age: Vec<u64>,
    age_clock: u64,
}

pub struct NvmeTier {
    config: NvmeConfig,
    fd: i32,
    is_direct: bool,
    slot_bytes: usize,
    worker: Mutex<RingWorker>,
    index: RwLock<HashMap<BlockKey, NvmeIndexEntry>>,
    slot_keys: Mutex<Vec<Option<BlockKey>>>,
    /// Per-key durable LWW metadata (highest HLC + tombstone/watermark state).
    lww: Mutex<HashMap<BlockKey, LwwState>>,
    log: Mutex<IndexLog>,
    total_writes: AtomicU64,
    total_reads: AtomicU64,
    total_bytes_written: AtomicU64,
    total_bytes_read: AtomicU64,
    compact_errors: AtomicU64,
    slot_evictions: AtomicU64,
}

unsafe impl Send for NvmeTier {}
unsafe impl Sync for NvmeTier {}

fn validate_cqe_user_data(cqe: &DkvIoCqe, bound: usize) -> io::Result<usize> {
    if cqe.user_data >= bound as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "io_uring CQE user_data {} out of bounds for batch of {}",
                cqe.user_data, bound
            ),
        ));
    }
    Ok(cqe.user_data as usize)
}

/// Submit `reqs` and wait for every request to complete into `cqes`.
/// `short_err` builds the error returned when fewer CQEs than requests arrive.
fn submit_batch(
    guard: &mut RingWorker,
    reqs: &[DkvIoReq],
    cqes: &mut [DkvIoCqe],
    short_err: impl FnOnce(usize, usize) -> io::Error,
) -> io::Result<usize> {
    // SAFETY: `reqs` reference DMA slab buffers owned by `guard` and `cqes`
    // has at least `reqs.len()` entries (callers allocate one per request).
    let done = unsafe { guard.ring.submit_and_wait(reqs, cqes, reqs.len() as u32) }?;
    if done != reqs.len() {
        return Err(short_err(reqs.len(), done));
    }
    Ok(done)
}

/// Validate a completed slot read against `key`, then fused copy+CRC the
/// payload into `dst` (`grow_only` keeps `dst` at least `plen` long; otherwise
/// it is sized exactly to `plen`). Returns `InvalidData` when the indexed slot
/// no longer holds a valid header for `key` (slot corruption, never a clean miss).
fn decode_verify_block(
    slot_buf: *mut u8,
    key: BlockKey,
    io_len: usize,
    max_payload_len: usize,
    dst: &mut Vec<u8>,
    grow_only: bool,
    batch: bool,
) -> io::Result<(u32, u64)> {
    let hdr = unsafe { *(slot_buf as *const DiskSlotHeader) };
    if hdr.magic != NVME_SLOT_MAGIC {
        let what = if batch { "batch " } else { "" };
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "NVMe {what}slot header corruption: bad magic {:#x} for indexed key {:?}",
                hdr.magic, key
            ),
        ));
    }
    if hdr.key_lo != key.lo || hdr.key_hi != key.hi {
        let held = BlockKey::new(hdr.key_lo, hdr.key_hi);
        let what = if batch { "batch " } else { "" };
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "NVMe {what}slot key mismatch: index maps {:?} to slot holding {:?}",
                key, held
            ),
        ));
    }
    let plen = hdr.payload_len as usize;
    if plen > max_payload_len || DISK_HEADER_OFFSET + plen > io_len {
        let what = if batch { "batch " } else { "" };
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "NVMe {what}payload_len {} exceeds bounds (max={}, io_len={})",
                plen, max_payload_len, io_len
            ),
        ));
    }
    if !grow_only || dst.len() < plen {
        dst.resize(plen, 0);
    }
    let src_ptr = unsafe { slot_buf.add(DISK_HEADER_OFFSET) };
    let crc = unsafe { memcpy_crc32c_raw(dst.as_mut_ptr(), src_ptr, plen, false) };
    if crc != hdr.payload_crc32c || crc != hdr.bridge_whole_crc {
        let msg = if batch {
            format!(
                "NVMe batch CRC32C mismatch: payload={:#x}, bridge={:#x}, got={:#x}",
                hdr.payload_crc32c, hdr.bridge_whole_crc, crc
            )
        } else {
            format!(
                "NVMe CRC32C corruption detected: expected {:#x}, got {:#x}",
                hdr.payload_crc32c, crc
            )
        };
        return Err(io::Error::new(io::ErrorKind::InvalidData, msg));
    }
    Ok((crc, hdr.hlc_ts))
}

/// Apply an upsert to the index and reverse slot map. Returns the previous slot
/// freed when `key` moved from a different slot.
fn apply_upsert(
    index: &mut HashMap<BlockKey, NvmeIndexEntry>,
    slot_keys: &mut [Option<BlockKey>],
    key: BlockKey,
    disk_slot: u32,
    payload_len: u32,
    hlc_ts: u64,
) -> Option<usize> {
    let slot = disk_slot as usize;
    if slot >= slot_keys.len() {
        return None;
    }
    if let Some(old_key) = slot_keys[slot].replace(key) {
        if old_key != key {
            if let Some(existing) = index.get(&old_key) {
                if existing.disk_slot == disk_slot {
                    index.remove(&old_key);
                }
            }
        }
    }
    if let Some(previous) = index.insert(
        key,
        NvmeIndexEntry {
            disk_slot,
            payload_len,
            hlc_ts,
        },
    ) {
        if previous.disk_slot != disk_slot {
            let old_slot = previous.disk_slot as usize;
            if old_slot < slot_keys.len() && slot_keys[old_slot] == Some(key) {
                slot_keys[old_slot] = None;
            }
            return Some(old_slot);
        }
    }
    None
}

fn clear_slot_for_key(slot_keys: &mut [Option<BlockKey>], entry: NvmeIndexEntry, key: BlockKey) {
    let slot = entry.disk_slot as usize;
    if slot < slot_keys.len() && slot_keys[slot] == Some(key) {
        slot_keys[slot] = None;
    }
}

impl NvmeTier {
    pub fn open(config: NvmeConfig) -> io::Result<Self> {
        if config.num_slots == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty NVMe ring",
            ));
        }
        if let Some(parent) = config.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let slot_bytes = align_up(DISK_HEADER_OFFSET + config.max_payload_len, 4096);
        let prealloc_bytes = (slot_bytes as u64) * (config.num_slots as u64);
        let path_str = config
            .path
            .to_str()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "non-utf8 path"))?;

        // Replay the crash-safe index log + snapshot before serving reads.
        let (index_log, replayed) = IndexLog::recover(&config.path, config.snapshot_every)?;
        let mut index = HashMap::with_capacity(replayed.snapshot.len() + replayed.ops.len());
        let mut slot_keys = vec![None; config.num_slots];
        let mut lww: HashMap<BlockKey, LwwState> = HashMap::new();
        let validate = |slot: u32, len: u32| {
            if slot as usize >= config.num_slots || len as usize > config.max_payload_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "index entry exceeds NVMe geometry",
                ));
            }
            Ok(())
        };
        for e in &replayed.snapshot {
            if e.delete {
                if let Some(entry) = index.remove(&e.key) {
                    clear_slot_for_key(&mut slot_keys, entry, e.key);
                }
                let st = lww.entry(e.key).or_default();
                st.last_hlc = st.last_hlc.max(e.hlc_ts);
                st.tombstone_ts = Some(st.tombstone_ts.map_or(e.hlc_ts, |t| t.max(e.hlc_ts)));
            } else if e.evict {
                if let Some(entry) = index.remove(&e.key) {
                    clear_slot_for_key(&mut slot_keys, entry, e.key);
                }
                let st = lww.entry(e.key).or_default();
                st.last_hlc = st.last_hlc.max(e.hlc_ts);
            } else {
                validate(e.disk_slot, e.payload_len)?;
                let _ = apply_upsert(
                    &mut index,
                    &mut slot_keys,
                    e.key,
                    e.disk_slot,
                    e.payload_len,
                    e.hlc_ts,
                );
                let st = lww.entry(e.key).or_default();
                st.last_hlc = st.last_hlc.max(e.hlc_ts);
                st.tombstone_ts = None;
            }
        }
        for op in &replayed.ops {
            if op.delete {
                if let Some(entry) = index.remove(&op.key) {
                    clear_slot_for_key(&mut slot_keys, entry, op.key);
                }
                let st = lww.entry(op.key).or_default();
                st.last_hlc = st.last_hlc.max(op.hlc_ts);
                st.tombstone_ts = Some(st.tombstone_ts.map_or(op.hlc_ts, |t| t.max(op.hlc_ts)));
            } else if op.evict {
                if let Some(entry) = index.remove(&op.key) {
                    clear_slot_for_key(&mut slot_keys, entry, op.key);
                }
                let st = lww.entry(op.key).or_default();
                st.last_hlc = st.last_hlc.max(op.hlc_ts);
            } else {
                validate(op.disk_slot, op.payload_len)?;
                let _ = apply_upsert(
                    &mut index,
                    &mut slot_keys,
                    op.key,
                    op.disk_slot,
                    op.payload_len,
                    op.hlc_ts,
                );
                let st = lww.entry(op.key).or_default();
                st.last_hlc = st.last_hlc.max(op.hlc_ts);
                st.tombstone_ts = None;
            }
        }

        let mut free_slots: Vec<usize> = (0..config.num_slots)
            .filter(|&slot| slot_keys[slot].is_none())
            .collect();
        free_slots.reverse(); // pop() yields ascending slot indices

        let mut slot_age = vec![0u64; config.num_slots];
        let mut age_clock = 0u64;
        for slot in 0..config.num_slots {
            if slot_keys[slot].is_some() {
                age_clock = age_clock.wrapping_add(1);
                slot_age[slot] = age_clock;
            }
        }

        let (fd, is_direct) = IoUringEngine::open_direct_file(path_str, prealloc_bytes)?;
        let qd = config.queue_depth.clamp(8, 256);
        let batch_cap = (qd as usize).min(64);
        let ring = IoUringEngine::new(qd)?;
        let dma_pool = OwnedMemRegion::alloc_ddr(slot_bytes * batch_cap, config.numa_node, false)?;

        Ok(Self {
            log: Mutex::new(index_log),
            slot_keys: Mutex::new(slot_keys),
            lww: Mutex::new(lww),
            config,
            fd,
            is_direct,
            slot_bytes,
            worker: Mutex::new(RingWorker {
                ring,
                dma_pool,
                batch_cap,
                free_slots,
                slot_age,
                age_clock,
            }),
            index: RwLock::new(index),
            total_writes: AtomicU64::new(0),
            total_reads: AtomicU64::new(0),
            total_bytes_written: AtomicU64::new(0),
            total_bytes_read: AtomicU64::new(0),
            compact_errors: AtomicU64::new(0),
            slot_evictions: AtomicU64::new(0),
        })
    }

    /// On-disk slab path (and its `.idx.log` / `.idx.snap` sidecars).
    pub fn slab_path(&self) -> &std::path::Path {
        &self.config.path
    }

    pub(crate) fn set_remove_on_drop(&mut self, remove: bool) {
        self.config.remove_on_drop = remove;
    }

    /// Bytes per slot (4 KiB header + payload rounded to 4 KiB).
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// True if the underlying index log was poisoned by a prior I/O failure.
    pub fn is_poisoned(&self) -> bool {
        self.log.lock().is_poisoned()
    }

    pub fn stats(&self) -> NvmeStats {
        NvmeStats {
            is_direct: self.is_direct,
            total_writes: self.total_writes.load(Ordering::Relaxed),
            total_reads: self.total_reads.load(Ordering::Relaxed),
            total_bytes_written: self.total_bytes_written.load(Ordering::Relaxed),
            total_bytes_read: self.total_bytes_read.load(Ordering::Relaxed),
            stored_keys: self.index.read().len(),
            compact_errors: self.compact_errors.load(Ordering::Relaxed),
            slot_evictions: self.slot_evictions.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub fn contains(&self, key: BlockKey) -> bool {
        self.index.read().contains_key(&key)
    }

    pub fn recovered_key_states(&self) -> Vec<(BlockKey, u64, Option<u64>)> {
        let lww = self.lww.lock();
        let idx = self.index.read();
        let mut out: Vec<(BlockKey, u64, Option<u64>)> = lww
            .iter()
            .map(|(k, st)| (*k, st.last_hlc, st.tombstone_ts))
            .collect();
        for (k, e) in idx.iter() {
            if !lww.contains_key(k) {
                out.push((*k, e.hlc_ts, None));
            }
        }
        out
    }

    fn compact_if_needed(&self, log: &mut IndexLog, lww: &HashMap<BlockKey, LwwState>) {
        if !log.should_compact() {
            return;
        }
        let snap: Vec<SnapshotEntry> = {
            let idx_map = self.index.read();
            let mut snap = Vec::with_capacity(idx_map.len() + lww.len());
            for (k, e) in idx_map.iter() {
                snap.push(SnapshotEntry::upsert(
                    *k,
                    e.disk_slot,
                    e.payload_len,
                    e.hlc_ts,
                ));
            }
            for (k, st) in lww.iter() {
                if idx_map.contains_key(k) {
                    continue;
                }
                if let Some(ts) = st.tombstone_ts {
                    snap.push(SnapshotEntry::delete(*k, ts));
                } else if st.last_hlc > 0 {
                    snap.push(SnapshotEntry::evict(*k, st.last_hlc));
                }
            }
            snap
        };
        // Batch is already durably committed in WAL and published in memory:
        // isolate compaction failures so we never report Err for a committed write.
        if log.compact(&snap).is_err() {
            self.compact_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Write a batch of KV blocks to NVMe in a single `io_uring_enter` syscall with `O_DIRECT`.
    pub fn write_batch(&self, items: &[NvmeBatchItem<'_>]) -> io::Result<usize> {
        let mut log = self.log.lock();
        if log.is_poisoned() {
            return Err(io::Error::other(
                "index log poisoned after prior I/O failure",
            ));
        }
        if items.is_empty() {
            return Ok(0);
        }
        let mut lww = self.lww.lock();

        // Enforce LWW ordering defensively and collapse duplicate keys within
        // the batch to the final accepted item.
        let mut accepted: Vec<&NvmeBatchItem<'_>> = Vec::with_capacity(items.len());
        let mut accepted_pos: HashMap<BlockKey, usize> = HashMap::with_capacity(items.len());
        let mut pending: HashMap<BlockKey, LwwState> = HashMap::with_capacity(items.len());
        for item in items {
            if item.payload.len() > self.config.max_payload_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "nvme payload too large",
                ));
            }
            let state = pending
                .get(&item.key)
                .copied()
                .unwrap_or_else(|| lww.get(&item.key).copied().unwrap_or_default());
            let stale = state.tombstone_ts.is_some_and(|ts| item.hlc_ts <= ts)
                || item.hlc_ts < state.last_hlc;
            if stale {
                continue;
            }
            pending.insert(
                item.key,
                LwwState {
                    last_hlc: state.last_hlc.max(item.hlc_ts),
                    tombstone_ts: None,
                },
            );
            if let Some(&pos) = accepted_pos.get(&item.key) {
                accepted[pos] = item;
            } else {
                accepted_pos.insert(item.key, accepted.len());
                accepted.push(item);
            }
        }
        if accepted.is_empty() {
            return Ok(0);
        }

        let mut written = 0usize;
        let mut cursor = 0usize;
        while cursor < accepted.len() {
            let mut guard = self.worker.lock();
            let cap = guard.batch_cap.min(self.config.num_slots);
            let chunk_len = cap.min(accepted.len() - cursor);
            let chunk = &accepted[cursor..cursor + chunk_len];

            // 1. Prepare DMA buffers + validate ingress CRCs BEFORE mutating
            //    any slot/free-list/WAL state.
            let mut io_lens = Vec::with_capacity(chunk_len);
            for (i, item) in chunk.iter().enumerate() {
                let buf_ptr = unsafe { guard.dma_pool.as_mut_ptr().add(i * self.slot_bytes) };
                let payload_dst = unsafe { buf_ptr.add(DISK_HEADER_OFFSET) };
                let crc = unsafe {
                    memcpy_crc32c_raw(
                        payload_dst,
                        item.payload.as_ptr(),
                        item.payload.len(),
                        false,
                    )
                };
                if item.payload_crc32c != 0 && crc != item.payload_crc32c {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "nvme ingress CRC mismatch",
                    ));
                }
                let manifest = CrcBridgeManifest::from_contiguous(item.payload, 65536);
                debug_assert_eq!(manifest.whole_crc32c, crc);
                let hdr = DiskSlotHeader {
                    magic: NVME_SLOT_MAGIC,
                    payload_len: item.payload.len() as u32,
                    key_lo: item.key.lo,
                    key_hi: item.key.hi,
                    payload_crc32c: crc,
                    subchunk_count: manifest.sub_crcs.len() as u32,
                    hlc_ts: item.hlc_ts,
                    bridge_whole_crc: manifest.whole_crc32c,
                    pad: 0,
                };
                unsafe {
                    *(buf_ptr as *mut DiskSlotHeader) = hdr;
                }
                let io_len = align_up(DISK_HEADER_OFFSET + item.payload.len(), 4096);
                io_lens.push(io_len);
            }

            // 2. Allocate explicit free slots, or durably evict the oldest
            //    live occupants for the remainder before overwriting them.
            let free_take = chunk_len.min(guard.free_slots.len());
            let evict_needed = chunk_len - free_take;
            let mut victim_slots: Vec<usize> = Vec::with_capacity(evict_needed);
            let mut victim_info: Vec<(usize, BlockKey, u64)> = Vec::with_capacity(evict_needed);
            if evict_needed > 0 {
                let occupied: Vec<(u64, usize)> = {
                    let slot_keys = self.slot_keys.lock();
                    let mut occupied: Vec<(u64, usize)> = (0..self.config.num_slots)
                        .filter(|&s| slot_keys[s].is_some())
                        .map(|s| (guard.slot_age[s], s))
                        .collect();
                    occupied.sort_unstable();
                    occupied
                };
                if occupied.len() < evict_needed {
                    return Err(io::Error::other("nvme ring has insufficient slots"));
                }
                for &(_, slot) in occupied.iter().take(evict_needed) {
                    victim_slots.push(slot);
                }
                {
                    let idx = self.index.read();
                    let slot_keys = self.slot_keys.lock();
                    for &slot in &victim_slots {
                        let Some(old_key) = slot_keys[slot] else {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "nvme slot free-list corruption",
                            ));
                        };
                        let entry = idx
                            .get(&old_key)
                            .copied()
                            .filter(|e| e.disk_slot as usize == slot)
                            .ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "nvme index/slot mismatch",
                                )
                            })?;
                        victim_info.push((slot, old_key, entry.hlc_ts));
                    }
                }
            }
            if !victim_info.is_empty() {
                let mut evict_records: Vec<IndexRecord> = victim_info
                    .iter()
                    .map(|(_, key, hlc)| IndexRecord::evict_hlc(0, *key, *hlc))
                    .collect();
                // Durable eviction intent BEFORE any slab overwrite.
                log.append_batch(&mut evict_records)?;
                // Commit eviction accounting in memory only after WAL success.
                {
                    let mut idx_map = self.index.write();
                    let mut slot_keys = self.slot_keys.lock();
                    for &(slot, old_key, old_hlc) in &victim_info {
                        if idx_map
                            .get(&old_key)
                            .is_some_and(|e| e.disk_slot as usize == slot)
                        {
                            idx_map.remove(&old_key);
                        }
                        if slot_keys[slot] == Some(old_key) {
                            slot_keys[slot] = None;
                        }
                        let st = lww.entry(old_key).or_default();
                        st.last_hlc = st.last_hlc.max(old_hlc);
                    }
                }
                self.slot_evictions
                    .fetch_add(victim_info.len() as u64, Ordering::Relaxed);
            }

            let mut assigned_slots = Vec::with_capacity(chunk_len);
            for _ in 0..free_take {
                assigned_slots.push(guard.free_slots.pop().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "nvme free-list underflow")
                })?);
            }
            assigned_slots.extend(victim_slots.iter().copied());

            // 3. Submit the O_DIRECT write batch.
            let mut reqs = Vec::with_capacity(chunk_len);
            for i in 0..chunk_len {
                let buf_ptr = unsafe { guard.dma_pool.as_mut_ptr().add(i * self.slot_bytes) };
                reqs.push(DkvIoReq {
                    user_data: i as u64,
                    fd: self.fd,
                    len: io_lens[i] as u32,
                    offset: (assigned_slots[i] as u64) * (self.slot_bytes as u64),
                    buf: buf_ptr as *mut c_void,
                    is_write: 1,
                    pad: [0; 7],
                });
            }
            let mut cqes = vec![DkvIoCqe::default(); reqs.len()];
            let rollback_slots = |guard: &mut RingWorker| {
                for &slot in &assigned_slots {
                    if !guard.free_slots.contains(&slot) {
                        guard.free_slots.push(slot);
                    }
                    if slot < guard.slot_age.len() {
                        guard.slot_age[slot] = 0;
                    }
                }
            };
            let submit_res = unsafe {
                guard
                    .ring
                    .submit_and_wait(&reqs, &mut cqes, reqs.len() as u32)
            };
            let done = match submit_res {
                Ok(d) if d == reqs.len() => d,
                Ok(_) => {
                    rollback_slots(&mut guard);
                    return Err(io::Error::other("short io_uring write completion"));
                }
                Err(e) => {
                    rollback_slots(&mut guard);
                    return Err(e);
                }
            };
            let cqe_check: io::Result<()> = (|| {
                for cqe in &cqes[..done] {
                    if cqe.res < 0 {
                        return Err(io::Error::from_raw_os_error(-cqe.res));
                    }
                    let qidx = validate_cqe_user_data(cqe, reqs.len())?;
                    let expected = reqs[qidx].len as usize;
                    if (cqe.res as usize) != expected {
                        return Err(io::Error::new(
                            io::ErrorKind::WriteZero,
                            format!(
                                "short io_uring write: expected {} bytes, wrote {}",
                                expected, cqe.res
                            ),
                        ));
                    }
                }
                Ok(())
            })();
            if let Err(e) = cqe_check {
                rollback_slots(&mut guard);
                return Err(e);
            }

            // 4. Persist upsert records with hlc_ts BEFORE publishing in memory.
            let mut records: Vec<IndexRecord> = chunk
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    IndexRecord::upsert_hlc(
                        0,
                        item.key,
                        assigned_slots[i] as u32,
                        item.payload.len() as u32,
                        item.hlc_ts,
                    )
                })
                .collect();
            if let Err(e) = log.append_batch(&mut records) {
                rollback_slots(&mut guard);
                return Err(e);
            }

            // 5. Publish committed state in memory.
            let mut freed_slots = Vec::new();
            {
                let mut idx_map = self.index.write();
                let mut slot_keys = self.slot_keys.lock();
                for (i, rec) in records.iter().enumerate() {
                    let slot = assigned_slots[i];
                    if let Some(old_slot) = apply_upsert(
                        &mut idx_map,
                        &mut slot_keys,
                        rec.key,
                        rec.disk_slot,
                        rec.payload_len,
                        rec.hlc_ts,
                    ) {
                        freed_slots.push(old_slot);
                    }
                    let st = lww.entry(rec.key).or_default();
                    st.last_hlc = st.last_hlc.max(rec.hlc_ts);
                    st.tombstone_ts = None;
                    guard.age_clock = guard.age_clock.wrapping_add(1);
                    guard.slot_age[slot] = guard.age_clock;
                    written += 1;
                    self.total_writes.fetch_add(1, Ordering::Relaxed);
                    self.total_bytes_written
                        .fetch_add(io_lens[i] as u64, Ordering::Relaxed);
                }
            }
            for old_slot in freed_slots {
                if old_slot < self.config.num_slots {
                    let is_free = self.slot_keys.lock()[old_slot].is_none();
                    if is_free && !guard.free_slots.contains(&old_slot) {
                        guard.free_slots.push(old_slot);
                    }
                    if old_slot < guard.slot_age.len() {
                        guard.slot_age[old_slot] = 0;
                    }
                }
            }
            drop(guard);
            cursor += chunk_len;

            self.compact_if_needed(&mut log, &lww);
        }
        Ok(written)
    }

    /// Read a single KV block from NVMe via `io_uring` `O_DIRECT` and verify end-to-end CRC32C.
    pub fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>> {
        let mut guard = self.worker.lock();
        let entry = match self.index.read().get(&key).copied() {
            Some(e) => e,
            None => return Ok(None),
        };
        let io_len = align_up(DISK_HEADER_OFFSET + entry.payload_len as usize, 4096);
        let buf_ptr = guard.dma_pool.as_mut_ptr();
        let req = [DkvIoReq {
            user_data: 0,
            fd: self.fd,
            len: io_len as u32,
            offset: (entry.disk_slot as u64) * (self.slot_bytes as u64),
            buf: buf_ptr as *mut c_void,
            is_write: 0,
            pad: [0; 7],
        }];
        let mut cqe = [DkvIoCqe::default(); 1];
        submit_batch(&mut guard, &req, &mut cqe, |_, _| {
            io::Error::from_raw_os_error(libc::EIO)
        })?;
        validate_cqe_user_data(&cqe[0], req.len())?;
        if cqe[0].res < 0 {
            return Err(io::Error::from_raw_os_error(-cqe[0].res));
        }
        if (cqe[0].res as usize) != io_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "short io_uring read: expected {} bytes, got {}",
                    io_len, cqe[0].res
                ),
            ));
        }

        let (computed_crc, hlc_ts) = decode_verify_block(
            buf_ptr,
            key,
            io_len,
            self.config.max_payload_len,
            out_buf,
            false,
            false,
        )?;

        self.total_reads.fetch_add(1, Ordering::Relaxed);
        self.total_bytes_read
            .fetch_add(io_len as u64, Ordering::Relaxed);
        Ok(Some((computed_crc, hlc_ts)))
    }

    /// Zero-alloc high-throughput batched NVMe `io_uring` read + hardware CRC32C verification.
    /// Reuses a single caller-supplied scratch buffer (or calls `on_block`) to avoid per-block heap faults.
    pub fn read_batch_verify(
        &self,
        keys: &[BlockKey],
        scratch: &mut Vec<u8>,
    ) -> io::Result<(usize, u64)> {
        let mut guard = self.worker.lock();
        let locs: Vec<Option<NvmeIndexEntry>> = {
            let idx = self.index.read();
            keys.iter().map(|k| idx.get(k).copied()).collect()
        };
        let cap = guard.batch_cap;
        let mut cursor = 0usize;
        let mut verified_count = 0usize;
        let mut xor_crcs = 0u64;

        while cursor < keys.len() {
            let mut reqs = Vec::with_capacity(cap);
            let mut map_back = Vec::with_capacity(cap);

            while cursor < keys.len() && reqs.len() < cap {
                if let Some(loc) = locs[cursor] {
                    let slot_i = reqs.len();
                    let buf_ptr =
                        unsafe { guard.dma_pool.as_mut_ptr().add(slot_i * self.slot_bytes) };
                    let io_len = align_up(DISK_HEADER_OFFSET + loc.payload_len as usize, 4096);
                    reqs.push(DkvIoReq {
                        user_data: slot_i as u64,
                        fd: self.fd,
                        len: io_len as u32,
                        offset: (loc.disk_slot as u64) * (self.slot_bytes as u64),
                        buf: buf_ptr as *mut c_void,
                        is_write: 0,
                        pad: [0; 7],
                    });
                    map_back.push((keys[cursor], io_len));
                }
                cursor += 1;
            }

            if reqs.is_empty() {
                break;
            }
            let mut cqes = vec![DkvIoCqe::default(); reqs.len()];
            let done = submit_batch(&mut guard, &reqs, &mut cqes, |expected, got| {
                io::Error::other(format!(
                    "short io_uring read completion: expected {}, got {}",
                    expected, got
                ))
            })?;
            for cqe in &cqes[..done] {
                if cqe.res < 0 {
                    return Err(io::Error::from_raw_os_error(-cqe.res));
                }
                let slot_i = validate_cqe_user_data(cqe, map_back.len())?;
                let (key, io_len) = map_back[slot_i];
                if (cqe.res as usize) != io_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "short io_uring batch read: expected {} bytes, got {}",
                            io_len, cqe.res
                        ),
                    ));
                }
                let buf_ptr = unsafe { guard.dma_pool.as_mut_ptr().add(slot_i * self.slot_bytes) };
                let (crc, _) = decode_verify_block(
                    buf_ptr,
                    key,
                    io_len,
                    self.config.max_payload_len,
                    scratch,
                    true,
                    true,
                )?;
                verified_count += 1;
                xor_crcs ^= crc as u64;
                self.total_reads.fetch_add(1, Ordering::Relaxed);
                self.total_bytes_read
                    .fetch_add(io_len as u64, Ordering::Relaxed);
            }
        }
        Ok((verified_count, xor_crcs))
    }

    /// High-throughput batched NVMe `io_uring` read (saturates NVMe queue depth!).
    #[allow(clippy::type_complexity)]
    pub fn read_batch(&self, keys: &[BlockKey]) -> io::Result<Vec<Option<(Vec<u8>, u32)>>> {
        let mut results = vec![None; keys.len()];
        let mut guard = self.worker.lock();
        let locs: Vec<Option<NvmeIndexEntry>> = {
            let idx = self.index.read();
            keys.iter().map(|k| idx.get(k).copied()).collect()
        };
        let cap = guard.batch_cap;
        let mut cursor = 0usize;

        while cursor < keys.len() {
            let mut reqs = Vec::with_capacity(cap);
            let mut map_back = Vec::with_capacity(cap);

            while cursor < keys.len() && reqs.len() < cap {
                if let Some(loc) = locs[cursor] {
                    let slot_i = reqs.len();
                    let buf_ptr =
                        unsafe { guard.dma_pool.as_mut_ptr().add(slot_i * self.slot_bytes) };
                    let io_len = align_up(DISK_HEADER_OFFSET + loc.payload_len as usize, 4096);
                    reqs.push(DkvIoReq {
                        user_data: slot_i as u64,
                        fd: self.fd,
                        len: io_len as u32,
                        offset: (loc.disk_slot as u64) * (self.slot_bytes as u64),
                        buf: buf_ptr as *mut c_void,
                        is_write: 0,
                        pad: [0; 7],
                    });
                    map_back.push((cursor, keys[cursor], io_len));
                }
                cursor += 1;
            }

            if reqs.is_empty() {
                break;
            }
            let mut cqes = vec![DkvIoCqe::default(); reqs.len()];
            let done = submit_batch(&mut guard, &reqs, &mut cqes, |expected, got| {
                io::Error::other(format!(
                    "short io_uring batch read: expected {}, got {}",
                    expected, got
                ))
            })?;
            for cqe in &cqes[..done] {
                if cqe.res < 0 {
                    return Err(io::Error::from_raw_os_error(-cqe.res));
                }
                let slot_i = validate_cqe_user_data(cqe, map_back.len())?;
                let (orig_idx, key, io_len) = map_back[slot_i];
                if (cqe.res as usize) != io_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "short io_uring batch read: expected {} bytes, got {}",
                            io_len, cqe.res
                        ),
                    ));
                }
                let buf_ptr = unsafe { guard.dma_pool.as_mut_ptr().add(slot_i * self.slot_bytes) };
                let mut out = Vec::new();
                let (crc, _) = decode_verify_block(
                    buf_ptr,
                    key,
                    io_len,
                    self.config.max_payload_len,
                    &mut out,
                    false,
                    true,
                )?;
                results[orig_idx] = Some((out, crc));
                self.total_reads.fetch_add(1, Ordering::Relaxed);
                self.total_bytes_read
                    .fetch_add(io_len as u64, Ordering::Relaxed);
            }
        }
        Ok(results)
    }

    /// Persist a deletion tombstone with `hlc_ts` before removing the key from
    /// the in-memory maps, so a restart cannot resurrect the block or accept a
    /// stale put older than the tombstone.
    pub fn delete(&self, key: BlockKey, hlc_ts: u64) -> io::Result<bool> {
        let mut log = self.log.lock();
        if log.is_poisoned() {
            return Err(io::Error::other(
                "index log poisoned after prior I/O failure",
            ));
        }
        // Consistent lock order: log -> worker -> lww -> index -> slot_keys.
        let mut guard = self.worker.lock();
        let mut lww = self.lww.lock();
        let state = lww.get(&key).copied().unwrap_or_default();
        if hlc_ts < state.last_hlc {
            // Stale delete must not wipe a newer put or newer tombstone.
            return Ok(false);
        }
        let live_entry = self.index.read().get(&key).copied();
        if live_entry.is_none() && state.tombstone_ts.is_some_and(|ts| hlc_ts <= ts) {
            return Ok(false);
        }
        let should_append = live_entry.is_some()
            || state.tombstone_ts.is_none_or(|ts| hlc_ts > ts)
            || hlc_ts > state.last_hlc;
        if should_append {
            let mut rec = IndexRecord::delete_hlc(0, key, hlc_ts);
            log.append_batch(std::slice::from_mut(&mut rec))?;
        }
        let had_live = live_entry.is_some();
        if let Some(entry) = self.index.write().remove(&key) {
            let slot = entry.disk_slot as usize;
            {
                let mut slot_keys = self.slot_keys.lock();
                if slot < slot_keys.len() && slot_keys[slot] == Some(key) {
                    slot_keys[slot] = None;
                }
            }
            if slot < self.config.num_slots && !guard.free_slots.contains(&slot) {
                guard.free_slots.push(slot);
            }
            if slot < guard.slot_age.len() {
                guard.slot_age[slot] = 0;
            }
        }
        let st = lww.entry(key).or_default();
        st.last_hlc = st.last_hlc.max(hlc_ts);
        st.tombstone_ts = Some(st.tombstone_ts.map_or(hlc_ts, |t| t.max(hlc_ts)));
        drop(guard);
        self.compact_if_needed(&mut log, &lww);
        Ok(had_live)
    }
}

impl Drop for NvmeTier {
    fn drop(&mut self) {
        // Every appended index batch is already fsynced; the log File closes
        // when the `log` field is dropped after this body.
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
        }
        if self.config.remove_on_drop {
            index_log::remove_sidecars(&self.config.path);
            let _ = std::fs::remove_file(&self.config.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::striped::NvmeStripedTier;

    static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn unique_dir(tag: &str) -> (PathBuf, TempDir) {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = ["/data01/autoprogram/tmp", "/data00/autoprogram/tmp"]
            .into_iter()
            .map(PathBuf::from)
            .find(|p| p.parent().map(|x| x.exists()).unwrap_or(false))
            .unwrap_or_else(std::env::temp_dir);
        let _ = std::fs::create_dir_all(&root);
        let p = root.join(format!(
            "dkv-nvme-unit-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        std::fs::create_dir_all(&p).unwrap();
        (p.clone(), TempDir(p))
    }

    fn make_cfg(path: PathBuf, extra_dirs: Vec<PathBuf>) -> NvmeConfig {
        NvmeConfig {
            path,
            extra_dirs,
            num_slots: 32,
            max_payload_len: 4096,
            queue_depth: 16,
            numa_node: None,
            remove_on_drop: false,
            snapshot_every: 0,
        }
    }

    fn small_cfg(path: PathBuf, num_slots: usize, snapshot_every: u64) -> NvmeConfig {
        NvmeConfig {
            path,
            extra_dirs: Vec::new(),
            num_slots,
            max_payload_len: 4096,
            queue_depth: 16,
            numa_node: None,
            remove_on_drop: false,
            snapshot_every,
        }
    }

    fn sample_payload(seed: u8) -> Vec<u8> {
        (0..1024)
            .map(|i| (i as u8).wrapping_mul(7) ^ seed)
            .collect()
    }

    #[test]
    fn append_failure_poisons_tier_and_blocks_subsequent_mutations() {
        let (dir, _guard) = unique_dir("poison-tier");
        let cfg = make_cfg(dir.join("node.slab"), Vec::new());
        let k0 = BlockKey::new(1, 10);
        let k1 = BlockKey::new(2, 20);
        let k2 = BlockKey::new(3, 30);
        let p0 = sample_payload(1);
        let p1 = sample_payload(2);
        let p2 = sample_payload(3);

        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            let written = tier
                .write_batch(&[NvmeBatchItem {
                    key: k0,
                    payload: &p0,
                    payload_crc32c: 0,
                    hlc_ts: 1,
                }])
                .unwrap();
            assert_eq!(written, 1);

            tier.log.lock().faults.fail_append_sync = true;
            tier.write_batch(&[NvmeBatchItem {
                key: k1,
                payload: &p1,
                payload_crc32c: 0,
                hlc_ts: 2,
            }])
            .expect_err("WAL append failure must fail write_batch");
            assert!(tier.is_poisoned());
            assert!(!tier.contains(k1));

            // Clear injected fault: tier remains poisoned and fail-closed.
            tier.log.lock().faults.fail_append_sync = false;
            tier.write_batch(&[NvmeBatchItem {
                key: k2,
                payload: &p2,
                payload_crc32c: 0,
                hlc_ts: 3,
            }])
            .expect_err("poisoned tier must reject subsequent write_batch");
            tier.delete(k0, 0)
                .expect_err("poisoned tier must reject subsequent delete on existing key");
            tier.delete(k2, 0)
                .expect_err("poisoned tier must reject subsequent delete on missing key");
        }

        // Reopen recovers clean pre-error state.
        let reopened = NvmeTier::open(cfg).unwrap();
        assert!(!reopened.is_poisoned());
        assert_eq!(reopened.stats().stored_keys, 1);
        let mut buf = Vec::new();
        reopened
            .read_one(k0, &mut buf)
            .unwrap()
            .expect("k0 recovered");
        assert_eq!(buf, p0);
        assert!(!reopened.contains(k1));
        assert!(!reopened.contains(k2));
    }

    #[test]
    fn delete_wal_io_error_propagates_through_tier_and_striped() {
        let (dir, _guard) = unique_dir("delete-wal-err");
        let d0 = dir.join("d0");
        let d1 = dir.join("d1");
        std::fs::create_dir_all(&d0).unwrap();
        std::fs::create_dir_all(&d1).unwrap();

        let striped = NvmeStripedTier::open(make_cfg(d0.join("node.slab"), vec![d1])).unwrap();
        let key = BlockKey::new(42, 99);
        let payload = sample_payload(7);
        striped
            .write_batch(&[NvmeBatchItem {
                key,
                payload: &payload,
                payload_crc32c: 0,
                hlc_ts: 10,
            }])
            .unwrap();

        let owner = striped.placement_disk(key);
        striped.tier(owner).log.lock().faults.fail_append_sync = true;
        striped
            .delete(key, 20)
            .expect_err("WAL tombstone I/O error must propagate through NvmeStripedTier::delete");
        assert!(striped.tier(owner).is_poisoned());
        assert!(
            striped.contains(key),
            "key must remain indexed when WAL tombstone failed"
        );
    }

    #[test]
    fn p0_1_full_ring_evicts_oldest_durably_with_metric_and_never_overwrites_before_wal() {
        let (dir, _guard) = unique_dir("p0-1-evict");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 2, 0);
        let k0 = BlockKey::new(1, 1);
        let k1 = BlockKey::new(2, 2);
        let k2 = BlockKey::new(3, 3);
        let p0 = sample_payload(1);
        let p1 = sample_payload(2);
        let p2 = sample_payload(3);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[
                NvmeBatchItem {
                    key: k0,
                    payload: &p0,
                    payload_crc32c: 0,
                    hlc_ts: 10,
                },
                NvmeBatchItem {
                    key: k1,
                    payload: &p1,
                    payload_crc32c: 0,
                    hlc_ts: 20,
                },
            ])
            .unwrap();

            // Eviction WAL failure must fail before overwriting the live slot.
            tier.log.lock().faults.fail_append_sync = true;
            tier.write_batch(&[NvmeBatchItem {
                key: k2,
                payload: &p2,
                payload_crc32c: 0,
                hlc_ts: 30,
            }])
            .expect_err("eviction WAL append failure must fail write_batch");
            assert!(tier.is_poisoned());
            assert!(tier.contains(k0), "k0 slot must not be overwritten");
            assert!(tier.contains(k1));
            let mut buf = Vec::new();
            tier.read_one(k0, &mut buf)
                .unwrap()
                .expect("k0 still readable");
            assert_eq!(buf, p0);
            tier.log.lock().faults.fail_append_sync = false;
        }
        // Reopen sees the intact pre-eviction state on disk.
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            assert!(tier.contains(k0));
            assert!(tier.contains(k1));
            let mut buf = Vec::new();
            assert_ne!(tier.read_one(k0, &mut buf).unwrap().unwrap().0, 0);
            assert_eq!(buf, p0);
            // Successful full-ring write evicts the oldest durable key (k0).
            tier.write_batch(&[NvmeBatchItem {
                key: k2,
                payload: &p2,
                payload_crc32c: 0,
                hlc_ts: 30,
            }])
            .unwrap();
            assert_eq!(tier.stats().slot_evictions, 1);
            assert!(!tier.contains(k0), "oldest key evicted");
            assert!(tier.contains(k1));
            assert!(tier.contains(k2));
            let mut rb = Vec::new();
            tier.read_one(k2, &mut rb).unwrap().expect("k2 readable");
            assert_eq!(rb, p2);
            // Stale write older than eviction watermark is rejected.
            let stale = tier
                .write_batch(&[NvmeBatchItem {
                    key: k0,
                    payload: &p0,
                    payload_crc32c: 0,
                    hlc_ts: 5,
                }])
                .unwrap();
            assert_eq!(stale, 0, "stale write after eviction rejected");
            assert!(!tier.contains(k0));
        }
        // Restart replays eviction durably: k1/k2 stay, k0 absent.
        let tier = NvmeTier::open(cfg).unwrap();
        assert!(!tier.contains(k0));
        assert!(tier.contains(k1));
        assert!(tier.contains(k2));
        let mut buf = Vec::new();
        tier.read_one(k1, &mut buf).unwrap().expect("k1 readable");
        assert_eq!(buf, p1);
        tier.read_one(k2, &mut buf).unwrap().expect("k2 readable");
        assert_eq!(buf, p2);
    }

    #[test]
    fn p1_7_indexed_slot_with_wrong_key_is_invalid_data_not_clean_miss() {
        let (dir, _guard) = unique_dir("p1-7-corrupt");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 4, 0);
        let key = BlockKey::new(0x1111, 0x2222);
        let payload = sample_payload(9);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &payload,
                payload_crc32c: 0,
                hlc_ts: 1,
            }])
            .unwrap();
        }
        // Overwrite the stored key in slot 0's on-disk header with another key.
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(8)).unwrap();
            f.write_all(&0xDEAD_BEEFu64.to_le_bytes()).unwrap();
            f.sync_all().unwrap();
        }
        let tier = NvmeTier::open(cfg).unwrap();
        assert!(tier.contains(key));
        let mut buf = Vec::new();
        let err = tier
            .read_one(key, &mut buf)
            .expect_err("mismatched on-disk key must fail closed as corruption");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let err = tier
            .read_batch(&[key])
            .expect_err("read_batch must fail closed on key mismatch");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut scratch = Vec::new();
        let err = tier
            .read_batch_verify(&[key], &mut scratch)
            .expect_err("read_batch_verify must fail closed on key mismatch");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn p0_2_nvme_lww_hlc_and_tombstones_survive_restart_and_snapshot() {
        let (dir, _guard) = unique_dir("p0-2-lww");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path, 8, 1); // compact every mutation to exercise snapshot
        let key = BlockKey::new(0xAA, 0xBB);
        let old_payload = sample_payload(1);
        let new_payload = sample_payload(2);
        let high = (1u64 << 32) + 50;
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            assert_eq!(
                tier.write_batch(&[NvmeBatchItem {
                    key,
                    payload: &old_payload,
                    payload_crc32c: 0,
                    hlc_ts: high,
                }])
                .unwrap(),
                1
            );
            // Stale put (lower HLC) rejected by NVMe LWW defense.
            assert_eq!(
                tier.write_batch(&[NvmeBatchItem {
                    key,
                    payload: &new_payload,
                    payload_crc32c: 0,
                    hlc_ts: high - 10,
                }])
                .unwrap(),
                0
            );
            let mut buf = Vec::new();
            tier.read_one(key, &mut buf).unwrap().unwrap();
            assert_eq!(buf, old_payload);
            // Newer put updates value.
            assert_eq!(
                tier.write_batch(&[NvmeBatchItem {
                    key,
                    payload: &new_payload,
                    payload_crc32c: 0,
                    hlc_ts: high + 10,
                }])
                .unwrap(),
                1
            );
            // Durable tombstone; snapshot records the tombstone marker + hlc.
            assert!(tier.delete(key, high + 20).unwrap());
            // Stale delete ignored.
            assert!(!tier.delete(key, high + 5).unwrap());
            // Stale put older than tombstone ignored.
            assert_eq!(
                tier.write_batch(&[NvmeBatchItem {
                    key,
                    payload: &old_payload,
                    payload_crc32c: 0,
                    hlc_ts: high + 19,
                }])
                .unwrap(),
                0
            );
        }
        let snap = dir.join("node.slab.idx.snap");
        let snap_bytes = std::fs::read(&snap).unwrap();
        assert!(snap_bytes.len() >= 20 + 36 + 4);

        let tier = NvmeTier::open(cfg.clone()).unwrap();
        assert!(!tier.contains(key), "deleted key must not resurrect");
        let states = tier.recovered_key_states();
        let (_, last_hlc, tomb) = states
            .iter()
            .find(|(k, _, _)| *k == key)
            .copied()
            .expect("tombstone state recovered");
        assert_eq!(last_hlc, high + 20);
        assert_eq!(tomb, Some(high + 20));
        // Equal-HLC put is rejected because tombstone_ts >= hlc.
        assert_eq!(
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &new_payload,
                payload_crc32c: 0,
                hlc_ts: high + 20,
            }])
            .unwrap(),
            0
        );
        // Strictly newer put resurrects legitimately with new value.
        assert_eq!(
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &new_payload,
                payload_crc32c: 0,
                hlc_ts: high + 30,
            }])
            .unwrap(),
            1
        );
        let mut buf = Vec::new();
        tier.read_one(key, &mut buf).unwrap().unwrap();
        assert_eq!(buf, new_payload);
    }
}
