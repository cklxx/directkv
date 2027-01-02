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

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use directkv_core::slab::{align_up, checked_align_up};
use directkv_core::BlockKey;
use directkv_sys::{memcpy_crc32c_raw, DkvIoCqe, DkvIoReq, IoUringEngine, OwnedMemRegion};
use parking_lot::{Mutex, RwLock};

use crate::index_log::{self, IndexLog, IndexRecord, SnapshotEntry};

const NVME_SLOT_MAGIC: u32 = 0x4E56_4D45; // "NVME"
/// Generous bound on retained LWW watermarks/tombstones before pruning
/// entries that no longer back a live NVMe index slot.
const MAX_LWW_STATES: usize = 1 << 20;
/// Hard cap on the batch DMA pool so a large payload geometry cannot allocate
/// a multi-GiB pool; `batch_cap` is reduced to fit within this budget.
const MAX_DMA_POOL_BYTES: usize = 256 * 1024 * 1024;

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

/// Per-item outcome of an internal L1->L2 spill batch write.
///
/// `settled[i]` is true when item `i` was durably persisted OR definitively
/// rejected as superseded by durable newer state (so it is safe to drop from
/// the in-flight spill map). Unsettled items must stay in-flight and be
/// surfaced through `error`. `written` counts actually persisted items.
#[derive(Debug, Default)]
pub struct SpillWriteResult {
    pub settled: Vec<bool>,
    pub written: usize,
    pub error: Option<io::Error>,
}

/// Outcome of a durable delete request against an L2 NVMe tier/backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvmeDeleteOutcome {
    /// Tombstone was durably persisted (or was already durably satisfied) and
    /// any live NVMe index entry was removed.
    Deleted { had_live: bool },
    /// Request was ignored as stale/no-op relative to retained durable state;
    /// durable state was not changed and callers must not fabricate a newer
    /// in-memory tombstone.
    Stale,
    /// Request was rejected solely by the durable GC HLC floor on an absent key
    /// with no retained durable state. Nothing was written to NVMe; callers
    /// must not record an in-memory tombstone that would diverge on restart.
    FloorRejected,
}

/// Common storage surface used by [`crate::engine::StorageEngine`], implemented
/// by both a single [`NvmeTier`] and a multi-disk [`crate::striped::NvmeStripedTier`].
pub trait NvmeBackend: Send + Sync {
    fn write_batch(&self, items: &[NvmeBatchItem<'_>]) -> io::Result<usize>;
    /// Internal spill migration: like `write_batch` but exempt from the durable
    /// GC HLC floor, since live L1 blocks predating the floor must still be
    /// able to migrate to L2. Returns per-item outcomes so partial failures are
    /// never silently deleted from the in-flight spill map.
    fn write_spill_batch(&self, items: &[NvmeBatchItem<'_>]) -> SpillWriteResult;
    fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>>;
    /// Durable delete returning an explicit outcome so callers can distinguish
    /// a floor-rejected no-op from a durable tombstone or stale duplicate.
    fn delete_with_outcome(&self, key: BlockKey, hlc_ts: u64) -> io::Result<NvmeDeleteOutcome>;
    fn stats(&self) -> NvmeStats;
    fn contains(&self, key: BlockKey) -> bool;
    /// Persisted LWW state for every known key: `(key, last_hlc, tombstone_ts)`.
    fn recovered_key_states(&self) -> Vec<(BlockKey, u64, Option<u64>)> {
        Vec::new()
    }
    /// Durable exact per-key tombstone HLC retained by the backend LWW state,
    /// if the key is absent from the live index and tombstoned.
    fn exact_tombstone_hlc(&self, _key: BlockKey) -> Option<u64> {
        None
    }
    /// Durable GC HLC floor: stale mutations with `hlc_ts <= floor` are rejected.
    fn gc_floor_hlc(&self) -> u64 {
        0
    }
    /// Minimum durable floor across backing tiers. Single-tier backends report
    /// their own floor; striped backends report the lagging tier so retries
    /// always catch it up.
    fn min_gc_floor_hlc(&self) -> u64 {
        self.gc_floor_hlc()
    }
    /// Durably advance the GC HLC floor watermark.
    fn advance_gc_floor_hlc(&self, _floor: u64) -> io::Result<()> {
        Ok(())
    }
}

impl NvmeBackend for NvmeTier {
    fn write_batch(&self, items: &[NvmeBatchItem<'_>]) -> io::Result<usize> {
        NvmeTier::write_batch(self, items)
    }
    fn write_spill_batch(&self, items: &[NvmeBatchItem<'_>]) -> SpillWriteResult {
        NvmeTier::write_spill_batch(self, items)
    }
    fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>> {
        NvmeTier::read_one(self, key, out_buf)
    }
    fn delete_with_outcome(&self, key: BlockKey, hlc_ts: u64) -> io::Result<NvmeDeleteOutcome> {
        NvmeTier::delete_with_outcome(self, key, hlc_ts)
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
    fn exact_tombstone_hlc(&self, key: BlockKey) -> Option<u64> {
        NvmeTier::exact_tombstone_hlc(self, key)
    }
    fn gc_floor_hlc(&self) -> u64 {
        NvmeTier::gc_floor_hlc(self)
    }
    fn min_gc_floor_hlc(&self) -> u64 {
        NvmeTier::gc_floor_hlc(self)
    }
    fn advance_gc_floor_hlc(&self, floor: u64) -> io::Result<()> {
        NvmeTier::advance_gc_floor_hlc(self, floor)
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
    /// Number of exact LWW tombstones pruned because the hard LWW state cap
    /// was exceeded even after eviction-only watermarks were pruned. Each such
    /// prune advances the durable GC floor to the pruned tombstone HLC (lossy
    /// tombstone pruning: eviction is safe because the floor blocks stale
    /// resurrection, but exact per-key tombstone timestamps are lost).
    pub tombstone_prunes: u64,
}

struct RingWorker {
    ring: IoUringEngine,
    dma_pool: OwnedMemRegion,
    batch_cap: usize,
    free_slots: Vec<usize>,
    in_free_list: Vec<bool>,
    slot_age: Vec<u64>,
    write_order: VecDeque<(usize, u64)>,
    age_clock: u64,
}

impl RingWorker {
    fn pop_free_slot(&mut self) -> Option<usize> {
        let slot = self.free_slots.pop()?;
        if slot < self.in_free_list.len() {
            self.in_free_list[slot] = false;
        }
        Some(slot)
    }

    fn release_slot(&mut self, slot: usize) {
        if slot < self.slot_age.len() {
            self.slot_age[slot] = 0;
        }
        if slot < self.in_free_list.len() && !self.in_free_list[slot] {
            self.in_free_list[slot] = true;
            self.free_slots.push(slot);
        }
    }

    fn record_slot_written(&mut self, slot: usize) {
        self.age_clock = self.age_clock.wrapping_add(1);
        if self.age_clock == 0 {
            self.age_clock = 1;
        }
        self.slot_age[slot] = self.age_clock;
        self.write_order.push_back((slot, self.age_clock));
        if self.write_order.len() > self.slot_age.len().saturating_mul(2) {
            let slot_age = &self.slot_age;
            self.write_order
                .retain(|&(s, age)| age != 0 && s < slot_age.len() && slot_age[s] == age);
        }
    }

    fn pop_oldest_occupied(
        &mut self,
        count: usize,
        slot_keys: &[Option<BlockKey>],
    ) -> Vec<(usize, u64)> {
        let mut victims = Vec::with_capacity(count);
        while victims.len() < count {
            let Some((slot, age)) = self.write_order.pop_front() else {
                break;
            };
            if age != 0
                && slot < self.slot_age.len()
                && self.slot_age[slot] == age
                && slot < slot_keys.len()
                && slot_keys[slot].is_some()
            {
                victims.push((slot, age));
            }
        }
        victims
    }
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
    tombstone_prunes: AtomicU64,
    /// Durable GC HLC floor: any put/write_batch/delete with `hlc_ts <= floor`
    /// is rejected so pruned tombstones/watermarks can never be resurrected.
    gc_floor_hlc: AtomicU64,
    /// Set after a fatal io_uring submit failure; mutations fail closed.
    io_dead: AtomicBool,
    /// Test-only fault injection for the slab `fdatasync` durability step.
    #[cfg(test)]
    fail_slab_fdatasync: AtomicBool,
    /// Test-only override of the LWW watermarks/tombstones prune cap.
    #[cfg(test)]
    lww_gc_cap: std::sync::atomic::AtomicUsize,
}

/// Sync data (and file size metadata) of a slab fd durably to storage,
/// retrying on EINTR.
fn fdatasync_fd(fd: i32) -> io::Result<()> {
    loop {
        let rc = unsafe { libc::fdatasync(fd) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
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

/// Validate a completed slot read against `key` AND the indexed
/// `expected_payload_len` / `expected_hlc_ts`, then fused copy+CRC the
/// payload into `dst` (`grow_only` keeps `dst` at least `plen` long; otherwise
/// it is sized exactly to `plen`). Returns `InvalidData` when the indexed slot
/// no longer holds a valid header for `key` (slot corruption, never a clean miss).
#[allow(clippy::too_many_arguments)]
fn decode_verify_block(
    slot_buf: *mut u8,
    key: BlockKey,
    expected_payload_len: u32,
    expected_hlc_ts: u64,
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
    if !crate::valid_mutation_hlc(hdr.hlc_ts) {
        let what = if batch { "batch " } else { "" };
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "NVMe {what}slot header hlc_ts {} is invalid for indexed key {:?}",
                hdr.hlc_ts, key
            ),
        ));
    }
    if hdr.payload_len != expected_payload_len {
        let what = if batch { "batch " } else { "" };
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "NVMe {what}slot payload_len mismatch: header {} != index {} for {:?}",
                hdr.payload_len, expected_payload_len, key
            ),
        ));
    }
    if hdr.hlc_ts != expected_hlc_ts {
        let what = if batch { "batch " } else { "" };
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "NVMe {what}slot hlc_ts mismatch: header {} != index {} for {:?}",
                hdr.hlc_ts, expected_hlc_ts, key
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

#[derive(Debug, Clone, Copy)]
struct NvmeGeometry {
    slot_bytes: usize,
    prealloc_bytes: u64,
    batch_cap: usize,
    dma_bytes: usize,
}

fn compute_geometry(config: &NvmeConfig) -> io::Result<NvmeGeometry> {
    let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
    if config.max_payload_len == 0
        || config.max_payload_len > directkv_core::protocol::MAX_DP_PAYLOAD
    {
        return Err(invalid("nvme max_payload_len out of range"));
    }
    if config.num_slots == 0 || config.num_slots > u32::MAX as usize {
        return Err(invalid("nvme num_slots out of range"));
    }
    let raw_slot = DISK_HEADER_OFFSET
        .checked_add(config.max_payload_len)
        .ok_or_else(|| invalid("nvme slot size overflow"))?;
    let slot_bytes =
        checked_align_up(raw_slot, 4096).ok_or_else(|| invalid("nvme slot alignment overflow"))?;
    let prealloc_bytes = (slot_bytes as u64)
        .checked_mul(config.num_slots as u64)
        .ok_or_else(|| invalid("nvme slab prealloc overflow"))?;
    if prealloc_bytes > i64::MAX as u64 {
        return Err(invalid("nvme slab prealloc exceeds off_t"));
    }
    let qd = config.queue_depth.clamp(8, 256);
    let batch_cap = ((qd as usize).min(64))
        .min((MAX_DMA_POOL_BYTES / slot_bytes).max(1))
        .max(1);
    let dma_bytes = slot_bytes
        .checked_mul(batch_cap)
        .ok_or_else(|| invalid("nvme dma pool size overflow"))?;
    Ok(NvmeGeometry {
        slot_bytes,
        prealloc_bytes,
        batch_cap,
        dma_bytes,
    })
}

/// Validate all NVMe config geometry with checked arithmetic before touching
/// the filesystem or allocating any buffers.
pub(crate) fn validate_nvme_config(config: &NvmeConfig) -> io::Result<()> {
    compute_geometry(config).map(|_| ())
}

/// Parameters for validating a legacy V1 on-disk slot header/payload.
struct LegacySlotQuery<'a> {
    slot_bytes: usize,
    slot: u32,
    key: BlockKey,
    expected_payload_len: u32,
    max_payload_len: usize,
    /// Key that legitimately occupies `slot` in the final recovered index
    /// (used to distinguish genuine slot reuse from a corrupted key field).
    occupant: Option<BlockKey>,
    /// Keys legitimately written to `slot` during replay, so a legacy delete
    /// can observe a slot reused by another key that was itself later deleted
    /// without failing closed as a corrupt foreign key.
    seen_keys: Option<&'a HashSet<BlockKey>>,
}

/// Read the on-disk slot header HLC for a legacy V1 record. Returns
/// `Ok(None)` only when the referenced slot holds a fully validated header
/// for a different key that legitimately occupied the slot (final live
/// occupant or a key previously written to that slot during replay: genuine
/// slot reuse, safe to skip). A corrupt/unreadable header or payload, a
/// CRC/HLC/length mismatch, a corrupted key mismatch, or a matching-key
/// `payload_len` mismatch fails closed as `InvalidData`.
fn read_disk_slot_hlc(
    fd: i32,
    query: &LegacySlotQuery<'_>,
    scratch: &OwnedMemRegion,
) -> io::Result<Option<u64>> {
    let corrupt = |msg: String| io::Error::new(io::ErrorKind::InvalidData, msg);
    let LegacySlotQuery {
        slot_bytes,
        slot,
        key,
        expected_payload_len,
        max_payload_len,
        occupant,
        seen_keys,
    } = *query;
    if slot_bytes == 0 {
        return Err(corrupt("legacy V1 slot geometry is zero".into()));
    }
    let offset = (slot as u64)
        .checked_mul(slot_bytes as u64)
        .ok_or_else(|| corrupt("legacy V1 slot offset overflow".into()))?;
    let len = 4096usize;
    if scratch.len() < len {
        return Err(corrupt("legacy V1 header scratch buffer too small".into()));
    }
    let buf = scratch.as_ptr() as *mut libc::c_void;
    let mut done = 0usize;
    while done < len {
        let rc = unsafe {
            libc::pread(
                fd,
                (buf as *mut u8).add(done) as *mut libc::c_void,
                len - done,
                offset
                    .checked_add(done as u64)
                    .ok_or_else(|| corrupt("legacy V1 slot read offset overflow".into()))?
                    as libc::off_t,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(corrupt(format!("legacy V1 slot header unreadable: {err}")));
        }
        if rc == 0 {
            return Err(corrupt(format!(
                "legacy V1 slot header truncated for {key:?}"
            )));
        }
        done += rc as usize;
    }
    let hdr = unsafe { *(scratch.as_ptr() as *const DiskSlotHeader) };
    if hdr.magic != NVME_SLOT_MAGIC {
        return Err(corrupt(format!(
            "legacy V1 slot header corruption: bad magic {:#x} for {key:?}",
            hdr.magic
        )));
    }
    if hdr.payload_crc32c != hdr.bridge_whole_crc {
        return Err(corrupt(format!(
            "legacy V1 slot header CRC mismatch: payload={:#x}, bridge={:#x} for {key:?}",
            hdr.payload_crc32c, hdr.bridge_whole_crc
        )));
    }
    if !crate::valid_mutation_hlc(hdr.hlc_ts) {
        return Err(corrupt(format!(
            "legacy V1 slot header hlc_ts {} is invalid for {key:?}",
            hdr.hlc_ts
        )));
    }
    let plen = hdr.payload_len as usize;
    if plen > max_payload_len || DISK_HEADER_OFFSET + plen > slot_bytes {
        return Err(corrupt(format!(
            "legacy V1 slot payload_len {} exceeds slot bounds for {key:?}",
            hdr.payload_len
        )));
    }
    // Verify the payload CRC32C for BOTH matching and foreign-key headers so
    // a corrupted slot cannot masquerade as genuine slot reuse.
    let mut crc = 0u32;
    let mut remaining = plen;
    let mut read_off = offset
        .checked_add(DISK_HEADER_OFFSET as u64)
        .ok_or_else(|| corrupt("legacy V1 payload offset overflow".into()))?;
    while remaining > 0 {
        let chunk_len = remaining.min(4096);
        let mut done = 0usize;
        while done < chunk_len {
            let rc = unsafe {
                libc::pread(
                    fd,
                    (buf as *mut u8).add(done) as *mut libc::c_void,
                    chunk_len - done,
                    read_off
                        .checked_add(done as u64)
                        .ok_or_else(|| corrupt("legacy V1 payload read offset overflow".into()))?
                        as libc::off_t,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(corrupt(format!("legacy V1 slot payload unreadable: {err}")));
            }
            if rc == 0 {
                return Err(corrupt(format!(
                    "legacy V1 slot payload truncated for {key:?}"
                )));
            }
            done += rc as usize;
        }
        let chunk = unsafe { std::slice::from_raw_parts(scratch.as_ptr(), chunk_len) };
        let chunk_crc = directkv_sys::crc32c_hw(chunk);
        crc = directkv_sys::crc32c_combine(crc, chunk_crc, chunk_len);
        read_off += chunk_len as u64;
        remaining -= chunk_len;
    }
    if crc != hdr.payload_crc32c {
        return Err(corrupt(format!(
            "legacy V1 slot payload CRC mismatch: header {:#x}, got {:#x} for {key:?}",
            hdr.payload_crc32c, crc
        )));
    }
    let hdr_key = BlockKey::new(hdr.key_lo, hdr.key_hi);
    if hdr_key != key {
        let legitimately_held =
            occupant == Some(hdr_key) || seen_keys.is_some_and(|seen| seen.contains(&hdr_key));
        if !legitimately_held {
            // Foreign header that never legitimately occupied this slot during
            // replay is corruption (e.g. bit-flipped key), not slot reuse.
            return Err(corrupt(format!(
                "legacy V1 slot key mismatch: expected {key:?}, slot holds {hdr_key:?}"
            )));
        }
        return Ok(None);
    }
    if hdr.payload_len != expected_payload_len {
        return Err(corrupt(format!(
            "legacy V1 slot payload_len mismatch: header {} != index {} for {key:?}",
            hdr.payload_len, expected_payload_len
        )));
    }
    Ok(Some(hdr.hlc_ts))
}

/// Result of planning an LWW state GC pass.
struct LwwGcPlan {
    keys_to_prune: Vec<BlockKey>,
    /// Highest pruned HLC watermark; the durable GC floor must be persisted to
    /// at least this value BEFORE any tombstone/watermark is dropped.
    max_pruned_hlc: u64,
    /// Number of exact tombstones in the plan. Normally `0`: eviction-only
    /// watermarks are pruned first. If nonzero, the hard cap forced lossy
    /// tombstone pruning; `max_pruned_hlc` still advances the durable floor so
    /// the pruned tombstones' keys cannot be resurrected by stale mutations,
    /// at the cost of losing their exact per-key tombstone timestamps.
    pruned_tombstones: usize,
}

/// Plan which LWW states absent from the live index to prune once over `cap`
/// without mutating `lww`. Non-tombstone eviction watermarks are always
/// prioritized ahead of exact tombstones so tombstones are preserved as long
/// as possible; if tombstones must exceed the hard cap, the plan surfaces the
/// lossy `pruned_tombstones` count and `max_pruned_hlc` floor so callers can
/// persist the durable GC floor before applying the lossy prune.
fn plan_lww_gc(
    index: &HashMap<BlockKey, NvmeIndexEntry>,
    lww: &HashMap<BlockKey, LwwState>,
    cap: usize,
) -> LwwGcPlan {
    if lww.len() <= cap {
        return LwwGcPlan {
            keys_to_prune: Vec::new(),
            max_pruned_hlc: 0,
            pruned_tombstones: 0,
        };
    }
    let mut excess = lww.len() - cap;
    let mut keys_to_prune = Vec::with_capacity(excess);
    let mut max_pruned_hlc = 0u64;
    let mut pruned_tombstones = 0usize;
    // Prune eviction-only watermarks first; only drop active tombstones once
    // no non-tombstone candidates remain.
    for tombstone_phase in [false, true] {
        if excess == 0 {
            break;
        }
        let mut candidates: Vec<(u64, u64, u64, BlockKey)> = lww
            .iter()
            .filter(|(k, st)| {
                !index.contains_key(k) && st.tombstone_ts.is_some() == tombstone_phase
            })
            .map(|(k, st)| (st.tombstone_ts.unwrap_or(st.last_hlc), k.lo, k.hi, *k))
            .collect();
        candidates.sort_unstable_by_key(|&(hlc, lo, hi, _)| (hlc, lo, hi));
        for (_, _, _, k) in candidates {
            if excess == 0 {
                break;
            }
            keys_to_prune.push(k);
            excess -= 1;
            if tombstone_phase {
                pruned_tombstones += 1;
            }
            if let Some(st) = lww.get(&k) {
                max_pruned_hlc = max_pruned_hlc
                    .max(st.last_hlc)
                    .max(st.tombstone_ts.unwrap_or(0));
            }
        }
    }
    LwwGcPlan {
        keys_to_prune,
        max_pruned_hlc,
        pruned_tombstones,
    }
}

/// Apply a previously planned LWW GC list, returning how many entries were
/// actually removed.
fn apply_lww_gc(lww: &mut HashMap<BlockKey, LwwState>, keys: &[BlockKey]) -> usize {
    let mut removed = 0usize;
    for k in keys {
        if lww.remove(k).is_some() {
            removed += 1;
        }
    }
    removed
}

/// Prune LWW states absent from the live index once over `cap`. Returns
/// `(removed_count, max_pruned_hlc)` so callers can advance the durable GC floor
/// to the highest pruned tombstone/eviction watermark.
#[cfg(test)]
fn gc_lww_with_cap(
    index: &HashMap<BlockKey, NvmeIndexEntry>,
    lww: &mut HashMap<BlockKey, LwwState>,
    cap: usize,
) -> (usize, u64) {
    let plan = plan_lww_gc(index, lww, cap);
    let removed = apply_lww_gc(lww, &plan.keys_to_prune);
    (removed, plan.max_pruned_hlc)
}

impl NvmeTier {
    pub fn open(config: NvmeConfig) -> io::Result<Self> {
        Self::open_inner(config, false)
    }

    fn open_inner(config: NvmeConfig, fail_new_slab_dir_sync: bool) -> io::Result<Self> {
        Self::open_inner_with_faults(config, fail_new_slab_dir_sync, false)
    }

    fn open_inner_with_faults(
        config: NvmeConfig,
        fail_new_slab_dir_sync: bool,
        fail_new_slab_fdatasync: bool,
    ) -> io::Result<Self> {
        let geom = compute_geometry(&config)?;
        if let Some(parent) = config.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let path_str = config
            .path
            .to_str()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "non-utf8 path"))?
            .to_string();
        // A zero-byte or missing slab with live index sidecars is a truncated
        // slab, not a fresh tier: fail closed instead of silently
        // reinitializing over the surviving WAL/snapshot state.
        let sidecar_nonempty =
            |p: PathBuf| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0);
        let has_live_sidecars = sidecar_nonempty(index_log::log_path_for(&config.path))
            || sidecar_nonempty(index_log::snapshot_path_for(&config.path));
        let (slab_existed, slab_was_empty) = match std::fs::metadata(&config.path) {
            Ok(meta) => {
                if meta.is_file() && meta.len() == 0 && has_live_sidecars {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "existing zero-byte slab has non-empty index sidecars (truncated slab)",
                    ));
                }
                (true, meta.is_file() && meta.len() == 0)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if has_live_sidecars {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "missing slab file has non-empty index sidecars",
                    ));
                }
                (false, true)
            }
            Err(e) => return Err(e),
        };
        // A missing OR zero-byte slab is (re)initialized fresh; any failure
        // after this point must unlink the slab + sidecars and re-sync the
        // parent directory so a retry behaves identically to a first create.
        let fresh_slab = !slab_existed || slab_was_empty;
        let (fd, is_direct) = match IoUringEngine::open_direct_file(&path_str, geom.prealloc_bytes)
        {
            Ok(v) => v,
            Err(e) => {
                if fresh_slab {
                    let _ = std::fs::remove_file(&config.path);
                    index_log::remove_sidecars(&config.path);
                    let _ = index_log::sync_parent_dir_for(&config.path);
                }
                return Err(e);
            }
        };
        if fresh_slab {
            // Flush the freshly created/preallocated slab data + size metadata
            // before syncing the parent directory entry.
            let data_sync_res = if fail_new_slab_fdatasync {
                Err(io::Error::other("injected new slab fdatasync failure"))
            } else {
                fdatasync_fd(fd)
            };
            if let Err(e) = data_sync_res {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
                let _ = std::fs::remove_file(&config.path);
                index_log::remove_sidecars(&config.path);
                let _ = index_log::sync_parent_dir_for(&config.path);
                return Err(e);
            }
        }
        // Missing OR pre-existing zero-byte slabs are created/re-initialized in
        // place, so the parent directory entry must be synced for both cases.
        if fresh_slab || !slab_existed {
            let sync_res = if fail_new_slab_dir_sync {
                Err(io::Error::other(
                    "injected new slab parent dir sync_all failure",
                ))
            } else {
                index_log::sync_parent_dir_for(&config.path)
            };
            if let Err(e) = sync_res {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
                // Remove the just-created file so a retry actually recreates
                // it and re-runs the parent-directory fsync.
                let _ = std::fs::remove_file(&config.path);
                index_log::remove_sidecars(&config.path);
                let _ = index_log::sync_parent_dir_for(&config.path);
                return Err(e);
            }
        }
        match Self::open_with_fd(config.clone(), fd, is_direct, geom) {
            Ok(tier) => Ok(tier),
            Err(e) => {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
                if fresh_slab {
                    // Fresh open failed after creating the slab/log: remove
                    // both so a retry recreates and syncs the parent dir.
                    let _ = std::fs::remove_file(&config.path);
                    index_log::remove_sidecars(&config.path);
                    let _ = index_log::sync_parent_dir_for(&config.path);
                }
                Err(e)
            }
        }
    }

    fn open_with_fd(
        config: NvmeConfig,
        fd: i32,
        is_direct: bool,
        geom: NvmeGeometry,
    ) -> io::Result<Self> {
        let slot_bytes = geom.slot_bytes;
        // Replay the crash-safe index log + snapshot before serving reads.
        let (mut index_log, replayed) = IndexLog::recover(&config.path, config.snapshot_every)?;
        let mut index: HashMap<BlockKey, NvmeIndexEntry> =
            HashMap::with_capacity(replayed.snapshot.len() + replayed.ops.len());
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
        // Recovery/replay must reject reserved HLC sentinels everywhere
        // (snapshot entries, WAL ops, and legacy disk-header-resolved HLCs),
        // matching the persisted gc_floor validation. Legacy zero is allowed
        // for V1 records and resolved from the on-disk slot header below.
        let validate_hlc = |hlc: u64| -> io::Result<()> {
            if hlc == 0 || crate::valid_mutation_hlc(hlc) {
                Ok(())
            } else {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "replayed hlc_ts must not use a reserved HLC sentinel",
                ))
            }
        };
        // Legacy V1 snapshot/log records carry no HLC. Seed it from the
        // on-disk DiskSlotHeader when available so stale puts/deletes are
        // still ordered correctly after upgrade.
        let needs_disk_hlc = replayed
            .snapshot
            .iter()
            .any(|e| (!e.evict || e.delete) && e.hlc_ts == 0)
            || replayed
                .ops
                .iter()
                .any(|e| (!e.evict || e.delete) && e.hlc_ts == 0);
        let hdr_scratch = if needs_disk_hlc {
            OwnedMemRegion::alloc_ddr(4096, config.numa_node, false).ok()
        } else {
            None
        };
        let mut legacy_delete_slots: HashMap<BlockKey, (u32, u32)> = HashMap::new();
        let mut slot_seen_keys: HashMap<u32, HashSet<BlockKey>> = HashMap::new();
        for e in &replayed.snapshot {
            validate_hlc(e.hlc_ts)?;
            if e.delete {
                if e.hlc_ts == 0 {
                    if let Some(entry) = index.get(&e.key).copied() {
                        legacy_delete_slots.insert(e.key, (entry.disk_slot, entry.payload_len));
                    }
                }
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
                slot_seen_keys.entry(e.disk_slot).or_default().insert(e.key);
                // Legacy V1 records carry hlc 0 and are resolved lazily from
                // the final live index after all replay records finish.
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
            validate_hlc(op.hlc_ts)?;
            if op.delete {
                if op.hlc_ts == 0 {
                    if let Some(entry) = index.get(&op.key).copied() {
                        legacy_delete_slots.insert(op.key, (entry.disk_slot, entry.payload_len));
                    }
                }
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
                slot_seen_keys
                    .entry(op.disk_slot)
                    .or_default()
                    .insert(op.key);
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
        // Resolve deferred legacy V1 zero-HLC upserts ONLY from the final live
        // index: slots deleted/reused during replay must not brick open().
        let deferred: Vec<(BlockKey, u32, u32)> = index
            .iter()
            .filter(|(k, _)| lww.get(*k).is_none_or(|st| st.last_hlc == 0))
            .map(|(&k, e)| (k, e.disk_slot, e.payload_len))
            .collect();
        for (key, slot, payload_len) in deferred {
            let disk_hlc = match hdr_scratch.as_ref() {
                Some(scratch) => read_disk_slot_hlc(
                    fd,
                    &LegacySlotQuery {
                        slot_bytes,
                        slot,
                        key,
                        expected_payload_len: payload_len,
                        max_payload_len: config.max_payload_len,
                        occupant: slot_keys.get(slot as usize).copied().flatten(),
                        seen_keys: slot_seen_keys.get(&slot),
                    },
                    scratch,
                )?,
                None => None,
            };
            let Some(hlc) = disk_hlc else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy record disk header unreadable or has invalid hlc_ts",
                ));
            };
            if let Some(st) = lww.get_mut(&key) {
                st.last_hlc = hlc;
            }
            if let Some(entry) = index.get_mut(&key) {
                entry.hlc_ts = hlc;
            }
        }
        for (key, (slot, payload_len)) in legacy_delete_slots {
            if index.contains_key(&key) || lww.get(&key).and_then(|st| st.tombstone_ts) != Some(0) {
                continue;
            }
            let Some(scratch) = hdr_scratch.as_ref() else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy delete disk header scratch unavailable",
                ));
            };
            let Some(hlc) = read_disk_slot_hlc(
                fd,
                &LegacySlotQuery {
                    slot_bytes,
                    slot,
                    key,
                    expected_payload_len: payload_len,
                    max_payload_len: config.max_payload_len,
                    occupant: slot_keys.get(slot as usize).copied().flatten(),
                    seen_keys: slot_seen_keys.get(&slot),
                },
                scratch,
            )?
            else {
                // Slot was genuinely reused by a different key after the
                // delete: safe to skip without recovering a tombstone HLC.
                continue;
            };
            if let Some(st) = lww.get_mut(&key) {
                st.last_hlc = st.last_hlc.max(hlc);
                st.tombstone_ts = Some(st.tombstone_ts.map_or(hlc, |t| t.max(hlc)));
            }
        }
        drop(hdr_scratch);
        let gc_plan = plan_lww_gc(&index, &lww, MAX_LWW_STATES);
        let gc_floor = replayed.gc_floor_hlc.max(gc_plan.max_pruned_hlc);
        if gc_floor > crate::MAX_VALID_HLC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "persisted gc_floor_hlc must not use a reserved HLC sentinel",
            ));
        }
        // Persist the floor BEFORE pruning any tombstones/watermarks in memory.
        if gc_floor > index_log.gc_floor_hlc() {
            index_log.persist_gc_floor(gc_floor)?;
        }
        let _gc_pruned = apply_lww_gc(&mut lww, &gc_plan.keys_to_prune);

        let mut free_slots: Vec<usize> = Vec::with_capacity(config.num_slots);
        let mut in_free_list = vec![false; config.num_slots];
        for slot in (0..config.num_slots).rev() {
            if slot_keys[slot].is_none() {
                free_slots.push(slot); // pop() yields ascending slot indices
                in_free_list[slot] = true;
            }
        }

        let mut slot_age = vec![0u64; config.num_slots];
        let mut write_order = VecDeque::with_capacity(config.num_slots);
        let mut age_clock = 0u64;
        for (slot, key_opt) in slot_keys.iter().enumerate() {
            if key_opt.is_some() {
                age_clock = age_clock.wrapping_add(1);
                if age_clock == 0 {
                    age_clock = 1;
                }
                slot_age[slot] = age_clock;
                write_order.push_back((slot, age_clock));
            }
        }

        let qd = config.queue_depth.clamp(8, 256);
        let ring = IoUringEngine::new(qd)?;
        let dma_pool = OwnedMemRegion::alloc_ddr(geom.dma_bytes, config.numa_node, false)?;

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
                batch_cap: geom.batch_cap,
                free_slots,
                in_free_list,
                slot_age,
                write_order,
                age_clock,
            }),
            index: RwLock::new(index),
            total_writes: AtomicU64::new(0),
            total_reads: AtomicU64::new(0),
            total_bytes_written: AtomicU64::new(0),
            total_bytes_read: AtomicU64::new(0),
            compact_errors: AtomicU64::new(0),
            slot_evictions: AtomicU64::new(0),
            tombstone_prunes: AtomicU64::new(gc_plan.pruned_tombstones as u64),
            gc_floor_hlc: AtomicU64::new(gc_floor),
            io_dead: AtomicBool::new(false),
            #[cfg(test)]
            fail_slab_fdatasync: AtomicBool::new(false),
            #[cfg(test)]
            lww_gc_cap: std::sync::atomic::AtomicUsize::new(MAX_LWW_STATES),
        })
    }

    #[cfg(test)]
    pub(crate) fn set_lww_gc_cap_for_test(&self, cap: usize) {
        self.lww_gc_cap.store(cap, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn inject_gc_floor_persist_failure_for_test(&self) {
        self.log.lock().faults.fail_gc_floor_persist = true;
    }

    fn sync_slab_data(&self) -> io::Result<()> {
        #[cfg(test)]
        if self.fail_slab_fdatasync.load(Ordering::Relaxed) {
            return Err(io::Error::other("injected slab fdatasync failure"));
        }
        fdatasync_fd(self.fd)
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

    /// True if the underlying index log or io_uring tier was poisoned by a
    /// prior I/O failure.
    pub fn is_poisoned(&self) -> bool {
        self.io_dead.load(Ordering::Acquire) || self.log.lock().is_poisoned()
    }

    fn mark_io_dead(&self) {
        self.io_dead.store(true, Ordering::SeqCst);
    }

    fn io_dead_error() -> io::Error {
        io::Error::other("nvme io tier poisoned after prior io_uring failure")
    }

    pub fn gc_floor_hlc(&self) -> u64 {
        self.gc_floor_hlc.load(Ordering::Acquire)
    }

    /// Durably persist the floor through `log` BEFORE advancing the in-memory
    /// floor. A persistence failure leaves both the in-memory floor and all
    /// tombstones intact (and poisons the log via `append_batch`).
    fn advance_floor_locked(&self, log: &mut IndexLog, max_hlc: u64) -> io::Result<()> {
        if max_hlc == 0 {
            return Ok(());
        }
        if max_hlc > crate::MAX_VALID_HLC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gc floor must not use a reserved HLC sentinel",
            ));
        }
        let cur = self.gc_floor_hlc.load(Ordering::Acquire);
        let new_floor = cur.max(max_hlc);
        if log.gc_floor_hlc() < new_floor {
            log.persist_gc_floor(new_floor)?;
        }
        self.gc_floor_hlc.fetch_max(new_floor, Ordering::AcqRel);
        Ok(())
    }

    /// Durably advance the GC HLC floor (used by engine-level key-state GC).
    pub fn advance_gc_floor_hlc(&self, floor: u64) -> io::Result<()> {
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
        let mut log = self.log.lock();
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
        if log.is_poisoned() {
            return Err(io::Error::other(
                "index log poisoned after prior I/O failure",
            ));
        }
        self.advance_floor_locked(&mut log, floor)
    }

    fn gc_lww_locked(
        &self,
        log: &mut IndexLog,
        lww: &mut HashMap<BlockKey, LwwState>,
        cap: usize,
    ) -> io::Result<usize> {
        let plan = {
            let idx_map = self.index.read();
            plan_lww_gc(&idx_map, lww, cap)
        };
        if plan.keys_to_prune.is_empty() {
            return Ok(0);
        }
        // Persist the floor first; on failure keep all tombstones/watermarks
        // and the in-memory floor untouched so a retry can still persist them.
        if let Err(e) = self.advance_floor_locked(log, plan.max_pruned_hlc) {
            self.compact_errors.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
        if plan.pruned_tombstones > 0 {
            // Hard-cap lossy tombstone pruning: the floor above fences stale
            // resurrection, but exact per-key tombstone timestamps are gone.
            self.tombstone_prunes
                .fetch_add(plan.pruned_tombstones as u64, Ordering::Relaxed);
        }
        Ok(apply_lww_gc(lww, &plan.keys_to_prune))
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
            tombstone_prunes: self.tombstone_prunes.load(Ordering::Relaxed),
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

    /// Exact per-key tombstone HLC retained in the durable LWW state while
    /// the key has no live index entry.
    pub fn exact_tombstone_hlc(&self, key: BlockKey) -> Option<u64> {
        let lww = self.lww.lock();
        if self.index.read().contains_key(&key) {
            return None;
        }
        lww.get(&key).and_then(|st| st.tombstone_ts)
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
        let mut settled = vec![false; items.len()];
        let mut written = 0usize;
        self.write_batch_impl(items, false, &mut settled, &mut written)?;
        Ok(written)
    }

    /// Internal L1->L2 spill migration: exempt from the durable GC HLC floor so
    /// live L1 blocks older than a floor raised by key-state GC still persist.
    /// Per-item settled outcomes let the spiller keep uncommitted in-flight
    /// entries fail-closed instead of silently dropping them.
    pub fn write_spill_batch(&self, items: &[NvmeBatchItem<'_>]) -> SpillWriteResult {
        let mut settled = vec![false; items.len()];
        let mut written = 0usize;
        let error = self
            .write_batch_impl(items, true, &mut settled, &mut written)
            .err();
        SpillWriteResult {
            settled,
            written,
            error,
        }
    }

    fn write_batch_impl(
        &self,
        items: &[NvmeBatchItem<'_>],
        allow_older_than_floor: bool,
        settled: &mut [bool],
        written_total: &mut usize,
    ) -> io::Result<()> {
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
        let mut log = self.log.lock();
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
        if log.is_poisoned() {
            return Err(io::Error::other(
                "index log poisoned after prior I/O failure",
            ));
        }
        if items.is_empty() {
            return Ok(());
        }
        if settled.len() != items.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "settled outcome slice length mismatch",
            ));
        }
        if items
            .iter()
            .any(|item| !crate::valid_mutation_hlc(item.hlc_ts))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "nvme mutation hlc_ts must be valid (non-zero and not a reserved sentinel)",
            ));
        }
        let mut lww = self.lww.lock();
        let floor_hlc = self.gc_floor_hlc.load(Ordering::Acquire);

        // Enforce LWW ordering defensively and collapse duplicate keys within
        // the batch to the final accepted item.
        let mut accepted: Vec<(usize, &NvmeBatchItem<'_>)> = Vec::with_capacity(items.len());
        let mut accepted_pos: HashMap<BlockKey, usize> = HashMap::with_capacity(items.len());
        // `orig_chain[i]` links a superseded duplicate item index to the prior
        // accepted index for the same key so committing the winning slot marks
        // EVERY folded duplicate settled.
        let mut orig_chain = vec![usize::MAX; items.len()];
        let mut pending: HashMap<BlockKey, LwwState> = HashMap::with_capacity(items.len());
        for (orig_idx, item) in items.iter().enumerate() {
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
            // The global GC floor only rejects keys with no retained LWW
            // state and no live index entry; live pre-floor keys stay
            // updatable.
            let floor_stale =
                if !allow_older_than_floor && floor_hlc > 0 && item.hlc_ts <= floor_hlc {
                    let retained = pending.contains_key(&item.key)
                        || lww.contains_key(&item.key)
                        || self.index.read().contains_key(&item.key);
                    !retained
                } else {
                    false
                };
            let stale = floor_stale
                || state.tombstone_ts.is_some_and(|ts| item.hlc_ts <= ts)
                || item.hlc_ts < state.last_hlc;
            if stale {
                if allow_older_than_floor {
                    // Durable NVMe state already supersedes this spill item;
                    // it is safe for the spiller to stop tracking it.
                    settled[orig_idx] = true;
                }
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
                orig_chain[orig_idx] = accepted[pos].0;
                accepted[pos] = (orig_idx, item);
            } else {
                accepted_pos.insert(item.key, accepted.len());
                accepted.push((orig_idx, item));
            }
        }
        if accepted.is_empty() {
            return Ok(());
        }

        // Lock order across all paths: log -> lww -> worker -> index -> slot_keys.
        // Release `worker` before `fdatasync` and WAL `fsync` so concurrent L2
        // reads never stall on disk sync.
        let mut cursor = 0usize;
        while cursor < accepted.len() {
            let mut guard = self.worker.lock();
            if self.io_dead.load(Ordering::Acquire) {
                return Err(Self::io_dead_error());
            }
            let cap = guard.batch_cap.min(self.config.num_slots);
            let chunk_len = cap.min(accepted.len() - cursor);
            let chunk = &accepted[cursor..cursor + chunk_len];

            // 1. Plan explicit free slots or oldest live victims via the O(1)
            //    FIFO `write_order` queue. If evictions are needed, pre-check
            //    ingress CRCs BEFORE writing eviction WAL records and drop
            //    `worker` during the eviction WAL fsync.
            let free_take = chunk_len.min(guard.free_slots.len());
            let evict_needed = chunk_len - free_take;
            let mut victim_info: Vec<(usize, BlockKey, u64)> = Vec::new();
            if evict_needed > 0 {
                for &(_, item) in chunk {
                    if directkv_sys::crc32c_hw(item.payload) != item.payload_crc32c {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "nvme ingress CRC mismatch",
                        ));
                    }
                }
                let popped = {
                    let slot_keys = self.slot_keys.lock();
                    guard.pop_oldest_occupied(evict_needed, &slot_keys)
                };
                if popped.len() < evict_needed {
                    for &(slot, age) in popped.iter().rev() {
                        guard.write_order.push_front((slot, age));
                    }
                    return Err(io::Error::other("nvme ring has insufficient slots"));
                }
                victim_info.reserve(evict_needed);
                {
                    let idx = self.index.read();
                    let slot_keys = self.slot_keys.lock();
                    for &(slot, _) in &popped {
                        let Some(old_key) = slot_keys[slot] else {
                            for &(s, a) in popped.iter().rev() {
                                guard.write_order.push_front((s, a));
                            }
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "nvme slot free-list corruption",
                            ));
                        };
                        let Some(entry) = idx
                            .get(&old_key)
                            .copied()
                            .filter(|e| e.disk_slot as usize == slot)
                        else {
                            for &(s, a) in popped.iter().rev() {
                                guard.write_order.push_front((s, a));
                            }
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "nvme index/slot mismatch",
                            ));
                        };
                        victim_info.push((slot, old_key, entry.hlc_ts));
                    }
                }
                // Release `worker` during durable eviction WAL fsync.
                drop(guard);
                let mut evict_records: Vec<IndexRecord> = victim_info
                    .iter()
                    .map(|(_, key, hlc)| IndexRecord::evict_hlc(0, *key, *hlc))
                    .collect();
                if let Err(e) = log.append_batch(&mut evict_records) {
                    let mut guard = self.worker.lock();
                    for &(slot, age) in popped.iter().rev() {
                        guard.write_order.push_front((slot, age));
                    }
                    return Err(e);
                }
                guard = self.worker.lock();
                if self.io_dead.load(Ordering::Acquire) {
                    // Eviction WAL already committed: reflect it in memory before failing.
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
                        guard.release_slot(slot);
                    }
                    self.slot_evictions
                        .fetch_add(victim_info.len() as u64, Ordering::Relaxed);
                    return Err(Self::io_dead_error());
                }
            }

            // 2. Prepare DMA buffers + validate ingress CRCs BEFORE mutating
            //    any slot/free-list state.
            let mut io_lens = Vec::with_capacity(chunk_len);
            for (i, &(_, item)) in chunk.iter().enumerate() {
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
                if crc != item.payload_crc32c {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "nvme ingress CRC mismatch",
                    ));
                }
                let subchunk_count = item.payload.len().div_ceil(65536) as u32;
                let hdr = DiskSlotHeader {
                    magic: NVME_SLOT_MAGIC,
                    payload_len: item.payload.len() as u32,
                    key_lo: item.key.lo,
                    key_hi: item.key.hi,
                    payload_crc32c: crc,
                    subchunk_count,
                    hlc_ts: item.hlc_ts,
                    bridge_whole_crc: crc,
                    pad: 0,
                };
                unsafe {
                    *(buf_ptr as *mut DiskSlotHeader) = hdr;
                }
                let io_len = align_up(DISK_HEADER_OFFSET + item.payload.len(), 4096);
                io_lens.push(io_len);
            }

            // Commit eviction accounting in memory while holding `worker` so
            // no concurrent `read_one` can read a victim slot being overwritten.
            if !victim_info.is_empty() {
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
                assigned_slots.push(guard.pop_free_slot().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "nvme free-list underflow")
                })?);
            }
            assigned_slots.extend(victim_info.iter().map(|&(slot, _, _)| slot));

            // 3. Submit the O_DIRECT write batch via io_uring.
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
                    guard.release_slot(slot);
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
                    self.mark_io_dead();
                    return Err(io::Error::other("short io_uring write completion"));
                }
                Err(e) => {
                    rollback_slots(&mut guard);
                    self.mark_io_dead();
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
                self.mark_io_dead();
                return Err(e);
            }

            // Release `worker` BEFORE `fdatasync` + WAL `fsync` so concurrent
            // L2 reads can proceed without waiting on disk sync.
            drop(guard);

            // 3b. Flush the completed slot writes to stable storage BEFORE the
            //     WAL upsert records commit, so an acknowledged write can never
            //     reference slab bytes that are lost on power failure.
            if let Err(e) = self.sync_slab_data() {
                let mut guard = self.worker.lock();
                rollback_slots(&mut guard);
                self.mark_io_dead();
                return Err(e);
            }

            // 4. Persist upsert records with hlc_ts BEFORE publishing in memory.
            let mut records: Vec<IndexRecord> = chunk
                .iter()
                .enumerate()
                .map(|(i, &(_, item))| {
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
                let mut guard = self.worker.lock();
                rollback_slots(&mut guard);
                return Err(e);
            }

            // 5. Publish committed state in memory.
            {
                let mut guard = self.worker.lock();
                let mut freed_slots = Vec::new();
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
                    guard.record_slot_written(slot);
                    *written_total += 1;
                    let mut orig = chunk[i].0;
                    while orig != usize::MAX {
                        settled[orig] = true;
                        orig = orig_chain[orig];
                    }
                    self.total_writes.fetch_add(1, Ordering::Relaxed);
                    self.total_bytes_written
                        .fetch_add(io_lens[i] as u64, Ordering::Relaxed);
                }
                for old_slot in freed_slots {
                    if old_slot < slot_keys.len() && slot_keys[old_slot].is_none() {
                        guard.release_slot(old_slot);
                    }
                }
            }
            cursor += chunk_len;
        }
        let lww_cap = self.lww_gc_cap();
        // The batch is already durably committed and published in memory:
        // post-commit GC-floor bookkeeping failure must not report Err (which
        // would desynchronize callers from the committed NVMe state). The
        // helper increments compact_errors, keeps LWW unpruned, and leaves the
        // log poisoned so subsequent mutations fail closed.
        if self.gc_lww_locked(&mut log, &mut lww, lww_cap).is_ok() {
            self.compact_if_needed(&mut log, &lww);
        }
        Ok(())
    }

    #[inline]
    fn lww_gc_cap(&self) -> usize {
        #[cfg(test)]
        {
            self.lww_gc_cap.load(Ordering::Relaxed)
        }
        #[cfg(not(test))]
        {
            MAX_LWW_STATES
        }
    }

    /// Read a single KV block from NVMe via `io_uring` `O_DIRECT` and verify end-to-end CRC32C.
    pub fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>> {
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
        // Check `index.read()` BEFORE locking `worker` so L2 misses return
        // immediately without blocking on concurrent disk I/O or syncs.
        if !self.index.read().contains_key(&key) {
            return Ok(None);
        }
        let mut guard = self.worker.lock();
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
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
        if let Err(e) = submit_batch(&mut guard, &req, &mut cqe, |_, _| {
            io::Error::from_raw_os_error(libc::EIO)
        }) {
            self.mark_io_dead();
            return Err(e);
        }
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
            entry.payload_len,
            entry.hlc_ts,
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

    fn read_batch_with(
        &self,
        keys: &[BlockKey],
        mut on_block: impl FnMut(usize, BlockKey, NvmeIndexEntry, usize, *mut u8) -> io::Result<()>,
    ) -> io::Result<()> {
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
        if keys.is_empty() {
            return Ok(());
        }
        // Fast path: if every key is absent from the index, return immediately
        // without blocking on `worker`.
        {
            let idx = self.index.read();
            if keys.iter().all(|k| !idx.contains_key(k)) {
                return Ok(());
            }
        }
        let mut guard = self.worker.lock();
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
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
                    map_back.push((cursor, keys[cursor], io_len, loc));
                }
                cursor += 1;
            }

            if reqs.is_empty() {
                break;
            }
            let mut cqes = vec![DkvIoCqe::default(); reqs.len()];
            let done = match submit_batch(&mut guard, &reqs, &mut cqes, |expected, got| {
                io::Error::other(format!(
                    "short io_uring batch read: expected {}, got {}",
                    expected, got
                ))
            }) {
                Ok(d) => d,
                Err(e) => {
                    self.mark_io_dead();
                    return Err(e);
                }
            };
            for cqe in &cqes[..done] {
                if cqe.res < 0 {
                    return Err(io::Error::from_raw_os_error(-cqe.res));
                }
                let slot_i = validate_cqe_user_data(cqe, map_back.len())?;
                let (orig_idx, key, io_len, loc) = map_back[slot_i];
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
                on_block(orig_idx, key, loc, io_len, buf_ptr)?;
                self.total_reads.fetch_add(1, Ordering::Relaxed);
                self.total_bytes_read
                    .fetch_add(io_len as u64, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Zero-alloc high-throughput batched NVMe `io_uring` read + hardware CRC32C verification.
    /// Reuses a single caller-supplied scratch buffer to avoid per-block heap faults.
    pub fn read_batch_verify(
        &self,
        keys: &[BlockKey],
        scratch: &mut Vec<u8>,
    ) -> io::Result<(usize, u64)> {
        let mut verified_count = 0usize;
        let mut xor_crcs = 0u64;
        self.read_batch_with(keys, |_orig_idx, key, loc, io_len, buf_ptr| {
            let (crc, _) = decode_verify_block(
                buf_ptr,
                key,
                loc.payload_len,
                loc.hlc_ts,
                io_len,
                self.config.max_payload_len,
                scratch,
                true,
                true,
            )?;
            verified_count += 1;
            xor_crcs ^= crc as u64;
            Ok(())
        })?;
        Ok((verified_count, xor_crcs))
    }

    /// High-throughput batched NVMe `io_uring` read (saturates NVMe queue depth!).
    #[allow(clippy::type_complexity)]
    pub fn read_batch(&self, keys: &[BlockKey]) -> io::Result<Vec<Option<(Vec<u8>, u32)>>> {
        let mut results = vec![None; keys.len()];
        self.read_batch_with(keys, |orig_idx, key, loc, io_len, buf_ptr| {
            let mut out = Vec::new();
            let (crc, _) = decode_verify_block(
                buf_ptr,
                key,
                loc.payload_len,
                loc.hlc_ts,
                io_len,
                self.config.max_payload_len,
                &mut out,
                false,
                true,
            )?;
            results[orig_idx] = Some((out, crc));
            Ok(())
        })?;
        Ok(results)
    }

    /// Persist a deletion tombstone with `hlc_ts` before removing the key from
    /// the in-memory maps, so a restart cannot resurrect the block or accept a
    /// stale put older than the tombstone. Returns an explicit outcome so
    /// callers can distinguish a floor-rejected no-op from a durable tombstone
    /// (or stale duplicate).
    pub fn delete_with_outcome(&self, key: BlockKey, hlc_ts: u64) -> io::Result<NvmeDeleteOutcome> {
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
        let mut log = self.log.lock();
        if self.io_dead.load(Ordering::Acquire) {
            return Err(Self::io_dead_error());
        }
        if log.is_poisoned() {
            return Err(io::Error::other(
                "index log poisoned after prior I/O failure",
            ));
        }
        if !crate::valid_mutation_hlc(hlc_ts) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "delete hlc_ts must be valid (non-zero and not a reserved sentinel)",
            ));
        }
        // Consistent lock order: log -> lww -> worker -> index -> slot_keys.
        // Do NOT hold `worker` during WAL fsync; acquire `worker` briefly only
        // after WAL commit when returning a freed slot so concurrent L2 reads
        // never stall on delete commits.
        let mut lww = self.lww.lock();
        let floor_hlc = self.gc_floor_hlc.load(Ordering::Acquire);
        let stored_state = lww.get(&key).copied();
        let live_entry = self.index.read().get(&key).copied();
        let state = stored_state.unwrap_or_default();
        match crate::hlc_lww_verified::directkv_hlc_lww_decide_nvme_delete(
            hlc_ts as i64,
            floor_hlc as i64,
            stored_state.is_some(),
            live_entry.is_some(),
            state.last_hlc as i64,
            state.tombstone_ts.is_some(),
            state.tombstone_ts.unwrap_or(0) as i64,
        ) {
            crate::hlc_lww_verified::DirectkvHlcLwwNvmeDeleteDecision::FloorRejected => {
                return Ok(NvmeDeleteOutcome::FloorRejected);
            }
            crate::hlc_lww_verified::DirectkvHlcLwwNvmeDeleteDecision::Stale => {
                return Ok(NvmeDeleteOutcome::Stale);
            }
            crate::hlc_lww_verified::DirectkvHlcLwwNvmeDeleteDecision::DeleteAppend => {
                let mut rec = IndexRecord::delete_hlc(0, key, hlc_ts);
                log.append_batch(std::slice::from_mut(&mut rec))?;
            }
        }
        let had_live = live_entry.is_some();
        if had_live {
            let mut guard = self.worker.lock();
            if let Some(entry) = self.index.write().remove(&key) {
                let slot = entry.disk_slot as usize;
                {
                    let mut slot_keys = self.slot_keys.lock();
                    if slot < slot_keys.len() && slot_keys[slot] == Some(key) {
                        slot_keys[slot] = None;
                    }
                }
                guard.release_slot(slot);
            }
        }
        let st = lww.entry(key).or_default();
        st.last_hlc = st.last_hlc.max(hlc_ts);
        st.tombstone_ts = Some(st.tombstone_ts.map_or(hlc_ts, |t| t.max(hlc_ts)));
        let lww_cap = self.lww_gc_cap();
        // Durable tombstone committed + in-memory index updated: do not turn a
        // post-commit GC-floor bookkeeping failure into Err, or StorageEngine
        // would skip updating L1 slab/key_states while NVMe already deleted.
        if self.gc_lww_locked(&mut log, &mut lww, lww_cap).is_ok() {
            self.compact_if_needed(&mut log, &lww);
        }
        Ok(NvmeDeleteOutcome::Deleted { had_live })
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
    use std::time::{Duration, Instant};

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

    fn batch_item(key: BlockKey, payload: &[u8], hlc_ts: u64) -> NvmeBatchItem<'_> {
        NvmeBatchItem {
            key,
            payload,
            payload_crc32c: directkv_sys::crc32c_hw(payload),
            hlc_ts,
        }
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
                    payload_crc32c: directkv_sys::crc32c_hw(&p0),
                    hlc_ts: 1,
                }])
                .unwrap();
            assert_eq!(written, 1);

            tier.log.lock().faults.fail_append_sync = true;
            tier.write_batch(&[NvmeBatchItem {
                key: k1,
                payload: &p1,
                payload_crc32c: directkv_sys::crc32c_hw(&p1),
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
                payload_crc32c: directkv_sys::crc32c_hw(&p2),
                hlc_ts: 3,
            }])
            .expect_err("poisoned tier must reject subsequent write_batch");
            tier.delete_with_outcome(k0, 0)
                .expect_err("poisoned tier must reject subsequent delete on existing key");
            tier.delete_with_outcome(k2, 0)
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
                payload_crc32c: directkv_sys::crc32c_hw(&payload),
                hlc_ts: 10,
            }])
            .unwrap();

        let owner = striped.placement_disk(key);
        striped.tier(owner).log.lock().faults.fail_append_sync = true;
        striped.delete_with_outcome(key, 20).expect_err(
            "WAL tombstone I/O error must propagate through NvmeStripedTier::delete_with_outcome",
        );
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
                    payload_crc32c: directkv_sys::crc32c_hw(&p0),
                    hlc_ts: 10,
                },
                NvmeBatchItem {
                    key: k1,
                    payload: &p1,
                    payload_crc32c: directkv_sys::crc32c_hw(&p1),
                    hlc_ts: 20,
                },
            ])
            .unwrap();

            // Eviction WAL failure must fail before overwriting the live slot.
            tier.log.lock().faults.fail_append_sync = true;
            tier.write_batch(&[NvmeBatchItem {
                key: k2,
                payload: &p2,
                payload_crc32c: directkv_sys::crc32c_hw(&p2),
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
                payload_crc32c: directkv_sys::crc32c_hw(&p2),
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
                    payload_crc32c: directkv_sys::crc32c_hw(&p0),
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
                payload_crc32c: directkv_sys::crc32c_hw(&payload),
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
                    payload_crc32c: directkv_sys::crc32c_hw(&old_payload),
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
                    payload_crc32c: directkv_sys::crc32c_hw(&new_payload),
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
                    payload_crc32c: directkv_sys::crc32c_hw(&new_payload),
                    hlc_ts: high + 10,
                }])
                .unwrap(),
                1
            );
            // Durable tombstone; snapshot records the tombstone marker + hlc.
            assert_eq!(
                tier.delete_with_outcome(key, high + 20).unwrap(),
                NvmeDeleteOutcome::Deleted { had_live: true }
            );
            // Stale delete ignored.
            assert_eq!(
                tier.delete_with_outcome(key, high + 5).unwrap(),
                NvmeDeleteOutcome::Stale
            );
            // Stale put older than tombstone ignored.
            assert_eq!(
                tier.write_batch(&[NvmeBatchItem {
                    key,
                    payload: &old_payload,
                    payload_crc32c: directkv_sys::crc32c_hw(&old_payload),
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
                payload_crc32c: directkv_sys::crc32c_hw(&new_payload),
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
                payload_crc32c: directkv_sys::crc32c_hw(&new_payload),
                hlc_ts: high + 30,
            }])
            .unwrap(),
            1
        );
        let mut buf = Vec::new();
        tier.read_one(key, &mut buf).unwrap().unwrap();
        assert_eq!(buf, new_payload);
    }

    #[test]
    fn p1_3_nvme_config_geometry_checked_arithmetic_rejects_overflow() {
        let (dir, _guard) = unique_dir("geom-overflow");
        let bad: Vec<(usize, usize)> = vec![
            (4, usize::MAX),
            (4, 0),
            (4, u32::MAX as usize - DISK_HEADER_OFFSET + 1),
            (usize::MAX, 4096),
            (0, 4096),
        ];
        for (i, (num_slots, max_payload_len)) in bad.into_iter().enumerate() {
            let path = dir.join(format!("bad-{i}.slab"));
            let mut cfg = make_cfg(path.clone(), Vec::new());
            cfg.num_slots = num_slots;
            cfg.max_payload_len = max_payload_len;
            let err = NvmeTier::open(cfg)
                .err()
                .unwrap_or_else(|| panic!("geometry {num_slots}/{max_payload_len} must fail"));
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert!(
                !path.exists(),
                "invalid geometry must be rejected before creating the slab file"
            );
        }
        // Striped open validates before creating any directories/files.
        let striped_path = dir.join("never-created/primary.slab");
        let extra = dir.join("never-created/extra");
        let mut cfg = make_cfg(striped_path.clone(), vec![extra.clone()]);
        cfg.max_payload_len = usize::MAX;
        let err = NvmeStripedTier::open(cfg)
            .err()
            .expect("striped invalid geometry must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!extra.exists());
    }

    #[test]
    fn p2_7_nvme_max_payload_len_capped_by_dp_payload() {
        let (dir, _guard) = unique_dir("geom-dp-cap");
        let mut cfg = make_cfg(dir.join("cap.slab"), Vec::new());
        cfg.max_payload_len = directkv_core::protocol::MAX_DP_PAYLOAD + 1;
        let err = compute_geometry(&cfg).expect_err("over-DP payload must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            NvmeTier::open(cfg.clone()).err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        cfg.max_payload_len = directkv_core::protocol::MAX_DP_PAYLOAD;
        let geom = compute_geometry(&cfg).expect("max payload geometry");
        assert!(geom.batch_cap >= 1);
        assert!(
            geom.dma_bytes <= MAX_DMA_POOL_BYTES,
            "DMA pool must stay capped: {} > {}",
            geom.dma_bytes,
            MAX_DMA_POOL_BYTES
        );
    }

    #[test]
    fn p2_5_v1_snapshot_rejects_zeroed_or_unreadable_disk_header() {
        for zero_hlc in [false, true] {
            let (dir, _guard) = unique_dir("v1-hlc-zero");
            let path = dir.join("node.slab");
            let cfg = small_cfg(path.clone(), 4, 0);
            let key = BlockKey::new(0x77, 0x88);
            let payload = sample_payload(5);
            {
                let tier = NvmeTier::open(cfg.clone()).unwrap();
                tier.write_batch(&[NvmeBatchItem {
                    key,
                    payload: &payload,
                    payload_crc32c: directkv_sys::crc32c_hw(&payload),
                    hlc_ts: 777,
                }])
                .unwrap();
            }
            {
                use std::io::{Seek, SeekFrom, Write};
                let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                if zero_hlc {
                    f.seek(SeekFrom::Start(32)).unwrap();
                    f.write_all(&0u64.to_le_bytes()).unwrap();
                } else {
                    f.seek(SeekFrom::Start(0)).unwrap();
                    f.write_all(&[0u8; 64]).unwrap();
                }
                f.sync_all().unwrap();
            }
            let mut snap = Vec::new();
            snap.extend_from_slice(&0x444B_5653u32.to_le_bytes());
            snap.extend_from_slice(&1u32.to_le_bytes());
            snap.extend_from_slice(&1u64.to_le_bytes());
            snap.extend_from_slice(&1u32.to_le_bytes());
            snap.extend_from_slice(&key.lo.to_le_bytes());
            snap.extend_from_slice(&key.hi.to_le_bytes());
            snap.extend_from_slice(&0u32.to_le_bytes());
            snap.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            let crc = directkv_sys::crc32c_hw(&snap);
            snap.extend_from_slice(&crc.to_le_bytes());
            std::fs::write(crate::index_log::snapshot_path_for(&cfg.path), &snap).unwrap();
            std::fs::write(crate::index_log::log_path_for(&cfg.path), b"").unwrap();

            let err = NvmeTier::open(cfg)
                .err()
                .expect("unreadable/invalid legacy disk header must fail closed");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn p2_3_io_dead_short_circuits_mutations_before_evicting_victims() {
        let (dir, _guard) = unique_dir("io-dead");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 1, 0);
        let k0 = BlockKey::new(1, 1);
        let k1 = BlockKey::new(2, 2);
        let p0 = sample_payload(1);
        let p1 = sample_payload(2);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[NvmeBatchItem {
                key: k0,
                payload: &p0,
                payload_crc32c: directkv_sys::crc32c_hw(&p0),
                hlc_ts: 10,
            }])
            .unwrap();
            assert!(tier.contains(k0));
            tier.mark_io_dead();
            assert!(tier.is_poisoned());
            let err = tier
                .write_batch(&[NvmeBatchItem {
                    key: k1,
                    payload: &p1,
                    payload_crc32c: directkv_sys::crc32c_hw(&p1),
                    hlc_ts: 20,
                }])
                .expect_err("io-dead tier must reject write_batch before eviction");
            assert!(err.to_string().contains("poisoned"));
            let err = tier
                .delete_with_outcome(k0, 30)
                .expect_err("io-dead tier must reject delete");
            assert!(err.to_string().contains("poisoned"));
            assert!(tier.contains(k0), "live victim must remain indexed");
            assert_eq!(tier.stats().slot_evictions, 0);
            let mut buf = Vec::new();
            assert!(tier.read_one(k0, &mut buf).is_err());
        }
        // Reopen recovers the untouched durable state cleanly.
        let reopened = NvmeTier::open(cfg).unwrap();
        assert!(!reopened.is_poisoned());
        assert!(reopened.contains(k0));
        let mut buf = Vec::new();
        reopened.read_one(k0, &mut buf).unwrap().unwrap();
        assert_eq!(buf, p0);
    }

    #[test]
    fn p2_4_lww_gc_bounds_tombstones_and_preserves_active_keys() {
        let (dir, _guard) = unique_dir("lww-gc");
        let cfg = small_cfg(dir.join("node.slab"), 32, 0);
        let tier = NvmeTier::open(cfg).unwrap();
        let active = BlockKey::new(11, 11);
        let active_payload = sample_payload(11);
        tier.write_batch(&[NvmeBatchItem {
            key: active,
            payload: &active_payload,
            payload_crc32c: directkv_sys::crc32c_hw(&active_payload),
            hlc_ts: 1_000,
        }])
        .unwrap();
        for i in 0..10u64 {
            let k = BlockKey::new(100 + i, 200);
            let p = sample_payload(i as u8);
            tier.write_batch(&[NvmeBatchItem {
                key: k,
                payload: &p,
                payload_crc32c: directkv_sys::crc32c_hw(&p),
                hlc_ts: 100 + i,
            }])
            .unwrap();
            tier.delete_with_outcome(k, 500 + i).unwrap();
        }
        {
            let mut lww = tier.lww.lock();
            assert_eq!(lww.len(), 11);
            let (removed, _max_pruned) = gc_lww_with_cap(&tier.index.read(), &mut lww, 3);
            assert!(removed > 0, "over-cap LWW GC must prune absent states");
            assert!(lww.len() <= 3);
            assert!(lww.contains_key(&active), "active index key state kept");
            assert_eq!(lww[&active].last_hlc, 1_000);
        }
        // Active key's LWW semantics survive GC.
        assert_eq!(
            tier.write_batch(&[NvmeBatchItem {
                key: active,
                payload: &active_payload,
                payload_crc32c: directkv_sys::crc32c_hw(&active_payload),
                hlc_ts: 5,
            }])
            .unwrap(),
            0
        );
        assert_eq!(
            tier.write_batch(&[NvmeBatchItem {
                key: active,
                payload: &active_payload,
                payload_crc32c: directkv_sys::crc32c_hw(&active_payload),
                hlc_ts: 2_000,
            }])
            .unwrap(),
            1
        );
    }

    #[test]
    fn p2_5_v1_snapshot_upsert_seeds_hlc_from_disk_header() {
        let (dir, _guard) = unique_dir("v1-hlc-seed");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 4, 0);
        let key = BlockKey::new(0x77, 0x88);
        let payload = sample_payload(5);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &payload,
                payload_crc32c: directkv_sys::crc32c_hw(&payload),
                hlc_ts: 777,
            }])
            .unwrap();
        }
        // Replace sidecars with a legacy V1 snapshot (no HLC field) pointing
        // at slot 0 where the on-disk DiskSlotHeader records hlc_ts=777.
        let mut snap = Vec::new();
        snap.extend_from_slice(&0x444B_5653u32.to_le_bytes()); // SNAP_MAGIC
        snap.extend_from_slice(&1u32.to_le_bytes()); // version V1
        snap.extend_from_slice(&1u64.to_le_bytes()); // last_seq
        snap.extend_from_slice(&1u32.to_le_bytes()); // count
        snap.extend_from_slice(&key.lo.to_le_bytes());
        snap.extend_from_slice(&key.hi.to_le_bytes());
        snap.extend_from_slice(&0u32.to_le_bytes()); // disk_slot 0
        snap.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        let crc = directkv_sys::crc32c_hw(&snap);
        snap.extend_from_slice(&crc.to_le_bytes());
        std::fs::write(crate::index_log::snapshot_path_for(&cfg.path), &snap).unwrap();
        std::fs::write(crate::index_log::log_path_for(&cfg.path), b"").unwrap();

        let tier = NvmeTier::open(cfg).unwrap();
        let states = tier.recovered_key_states();
        let (_, last_hlc, tomb) = states
            .iter()
            .find(|(k, _, _)| *k == key)
            .copied()
            .expect("V1 key recovered");
        assert_eq!(last_hlc, 777, "V1 upsert must seed HLC from disk header");
        assert_eq!(tomb, None);
        // Stale put older than the seeded HLC must be rejected.
        assert_eq!(
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &payload,
                payload_crc32c: directkv_sys::crc32c_hw(&payload),
                hlc_ts: 500,
            }])
            .unwrap(),
            0
        );
        // Strictly newer put is accepted.
        assert_eq!(
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &payload,
                payload_crc32c: directkv_sys::crc32c_hw(&payload),
                hlc_ts: 800,
            }])
            .unwrap(),
            1
        );
    }

    #[test]
    fn p2_5_v1_snapshot_rejects_reserved_disk_header_hlc_sentinel() {
        for bad in [u64::MAX - 1, u64::MAX] {
            let (dir, _guard) = unique_dir("v1-hlc-sentinel");
            let path = dir.join("node.slab");
            let cfg = small_cfg(path.clone(), 4, 0);
            let key = BlockKey::new(0x77, 0x88);
            let payload = sample_payload(5);
            {
                let tier = NvmeTier::open(cfg.clone()).unwrap();
                tier.write_batch(&[NvmeBatchItem {
                    key,
                    payload: &payload,
                    payload_crc32c: directkv_sys::crc32c_hw(&payload),
                    hlc_ts: 777,
                }])
                .unwrap();
            }
            // Overwrite slot 0's on-disk DiskSlotHeader.hlc_ts (offset 32).
            {
                use std::io::{Seek, SeekFrom, Write};
                let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                f.seek(SeekFrom::Start(32)).unwrap();
                f.write_all(&bad.to_le_bytes()).unwrap();
                f.sync_all().unwrap();
            }
            // Replace sidecars with a legacy V1 snapshot (no HLC field)
            // pointing at slot 0 so recovery must read the disk header HLC.
            let mut snap = Vec::new();
            snap.extend_from_slice(&0x444B_5653u32.to_le_bytes()); // SNAP_MAGIC
            snap.extend_from_slice(&1u32.to_le_bytes()); // version V1
            snap.extend_from_slice(&1u64.to_le_bytes()); // last_seq
            snap.extend_from_slice(&1u32.to_le_bytes()); // count
            snap.extend_from_slice(&key.lo.to_le_bytes());
            snap.extend_from_slice(&key.hi.to_le_bytes());
            snap.extend_from_slice(&0u32.to_le_bytes()); // disk_slot 0
            snap.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            let crc = directkv_sys::crc32c_hw(&snap);
            snap.extend_from_slice(&crc.to_le_bytes());
            std::fs::write(crate::index_log::snapshot_path_for(&cfg.path), &snap).unwrap();
            std::fs::write(crate::index_log::log_path_for(&cfg.path), b"").unwrap();

            let err = NvmeTier::open(cfg)
                .err()
                .expect("legacy disk header with reserved HLC sentinel must fail closed");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn p2_5_v1_deleted_reused_slot_reopen_succeeds() {
        let (dir, _guard) = unique_dir("v1-reused-slot");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 4, 0);
        let old_key = BlockKey::new(0x11, 0x22);
        let new_key = BlockKey::new(0x33, 0x44);
        let old_payload = sample_payload(1);
        let new_payload = sample_payload(2);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[NvmeBatchItem {
                key: new_key,
                payload: &new_payload,
                payload_crc32c: directkv_sys::crc32c_hw(&new_payload),
                hlc_ts: 888,
            }])
            .unwrap();
        }
        // V1 snapshot: old_key upsert at slot 0 (hlc 0). V1 log: delete
        // old_key, then upsert new_key into the same reused slot 0.
        let mut snap = Vec::new();
        snap.extend_from_slice(&0x444B_5653u32.to_le_bytes());
        snap.extend_from_slice(&1u32.to_le_bytes());
        snap.extend_from_slice(&1u64.to_le_bytes());
        snap.extend_from_slice(&1u32.to_le_bytes());
        snap.extend_from_slice(&old_key.lo.to_le_bytes());
        snap.extend_from_slice(&old_key.hi.to_le_bytes());
        snap.extend_from_slice(&0u32.to_le_bytes());
        snap.extend_from_slice(&(old_payload.len() as u32).to_le_bytes());
        let crc = directkv_sys::crc32c_hw(&snap);
        snap.extend_from_slice(&crc.to_le_bytes());
        let mut log = Vec::new();
        for (seq, key, len, delete) in [
            (2u64, old_key, 0u32, 1u32),
            (3, new_key, new_payload.len() as u32, 0),
        ] {
            let mut rec = Vec::with_capacity(44);
            rec.extend_from_slice(&0x444B_564Cu32.to_le_bytes());
            rec.extend_from_slice(&seq.to_le_bytes());
            rec.extend_from_slice(&key.lo.to_le_bytes());
            rec.extend_from_slice(&key.hi.to_le_bytes());
            rec.extend_from_slice(&0u32.to_le_bytes());
            rec.extend_from_slice(&len.to_le_bytes());
            rec.extend_from_slice(&delete.to_le_bytes());
            let crc = directkv_sys::crc32c_hw(&rec);
            rec.extend_from_slice(&crc.to_le_bytes());
            log.extend_from_slice(&rec);
        }
        std::fs::write(crate::index_log::snapshot_path_for(&cfg.path), &snap).unwrap();
        std::fs::write(crate::index_log::log_path_for(&cfg.path), &log).unwrap();

        let tier = NvmeTier::open(cfg).unwrap();
        assert!(!tier.contains(old_key));
        assert!(tier.contains(new_key));
        let states = tier.recovered_key_states();
        let (_, last_hlc, tomb) = states
            .iter()
            .find(|(k, _, _)| *k == new_key)
            .copied()
            .expect("reused-slot key recovered");
        assert_eq!(last_hlc, 888, "final live V1 upsert seeds HLC from disk");
        assert_eq!(tomb, None);
        let mut buf = Vec::new();
        tier.read_one(new_key, &mut buf).unwrap();
        assert_eq!(buf, new_payload);
    }

    #[test]
    fn p1_3_io_dead_rechecked_after_log_and_worker_locks_for_write_batch() {
        for hold_log in [true, false] {
            let tag = if hold_log { "wlog" } else { "wworker" };
            let (dir, _guard) = unique_dir(tag);
            let path = dir.join("node.slab");
            let tier = std::sync::Arc::new(NvmeTier::open(small_cfg(path, 2, 0)).unwrap());
            let k0 = BlockKey::new(1, 1);
            let p0 = sample_payload(1);
            tier.write_batch(&[batch_item(k0, &p0, 10)]).unwrap();

            let k1 = BlockKey::new(2, 2);
            let p1 = sample_payload(2);
            let runner = tier.clone();
            if hold_log {
                let log_guard = tier.log.lock();
                let handle = std::thread::spawn(move || {
                    runner.write_batch(&[batch_item(k1, &p1, 20)]).map(|_| ())
                });
                std::thread::sleep(Duration::from_millis(50));
                tier.mark_io_dead();
                drop(log_guard);
                let err = handle
                    .join()
                    .unwrap()
                    .expect_err("lock-blocked write_batch must fail closed after mark_io_dead");
                assert!(
                    err.to_string().contains("poisoned"),
                    "unexpected error: {err}"
                );
            } else {
                let worker_guard = tier.worker.lock();
                let handle = std::thread::spawn(move || {
                    runner.write_batch(&[batch_item(k1, &p1, 20)]).map(|_| ())
                });
                let deadline = Instant::now() + Duration::from_secs(2);
                loop {
                    if tier.log.try_lock().is_none() {
                        break;
                    }
                    assert!(Instant::now() < deadline, "writer never reached log lock");
                    std::thread::sleep(Duration::from_millis(1));
                }
                tier.mark_io_dead();
                drop(worker_guard);
                let err = handle
                    .join()
                    .unwrap()
                    .expect_err("lock-blocked write_batch must fail closed after mark_io_dead");
                assert!(
                    err.to_string().contains("poisoned"),
                    "unexpected error: {err}"
                );
            }
            assert!(tier.contains(k0), "pre-existing key remains");
            assert!(!tier.contains(k1), "poisoned write must not publish");
            assert_eq!(tier.stats().slot_evictions, 0);
        }
    }

    #[test]
    fn p1_3_io_dead_rechecked_after_log_and_worker_locks_for_delete() {
        for hold_log in [true, false] {
            let tag = if hold_log { "dlog" } else { "dworker" };
            let (dir, _guard) = unique_dir(tag);
            let path = dir.join("node.slab");
            let tier = std::sync::Arc::new(NvmeTier::open(small_cfg(path, 2, 0)).unwrap());
            let k0 = BlockKey::new(3, 3);
            let p0 = sample_payload(3);
            tier.write_batch(&[batch_item(k0, &p0, 10)]).unwrap();

            let runner = tier.clone();
            if hold_log {
                let log_guard = tier.log.lock();
                let handle =
                    std::thread::spawn(move || runner.delete_with_outcome(k0, 20).map(|_| ()));
                std::thread::sleep(Duration::from_millis(50));
                tier.mark_io_dead();
                drop(log_guard);
                let err = handle
                    .join()
                    .unwrap()
                    .expect_err("lock-blocked delete must fail closed after mark_io_dead");
                assert!(
                    err.to_string().contains("poisoned"),
                    "unexpected error: {err}"
                );
            } else {
                // `delete_with_outcome` commits the WAL tombstone BEFORE
                // acquiring `worker` to return the freed slot, so marking
                // `io_dead` after WAL commit must still finish removing the
                // key in memory (staying consistent with WAL), and any
                // subsequent mutation fails closed.
                let worker_guard = tier.worker.lock();
                let handle = std::thread::spawn(move || runner.delete_with_outcome(k0, 20));
                let deadline = Instant::now() + Duration::from_secs(2);
                loop {
                    if tier.lww.try_lock().is_none() {
                        break;
                    }
                    assert!(Instant::now() < deadline, "deleter never reached lww lock");
                    std::thread::sleep(Duration::from_millis(1));
                }
                tier.mark_io_dead();
                drop(worker_guard);
                let outcome = handle
                    .join()
                    .unwrap()
                    .expect("WAL-committed delete must finish updating memory");
                assert_eq!(outcome, NvmeDeleteOutcome::Deleted { had_live: true });
                assert!(
                    !tier.contains(k0),
                    "WAL-committed delete must remove live index entry"
                );
                let err = tier
                    .delete_with_outcome(k0, 30)
                    .expect_err("subsequent delete must fail closed after mark_io_dead");
                assert!(
                    err.to_string().contains("poisoned"),
                    "unexpected error: {err}"
                );
                continue;
            }
            assert!(tier.contains(k0), "poisoned delete must not remove key");
        }
    }

    #[test]
    fn p2_1_gc_floor_blocks_tombstone_resurrection_across_restart() {
        for snapshot in [false, true] {
            let tag = if snapshot {
                "gc-floor-snap"
            } else {
                "gc-floor-wal"
            };
            let (dir, _guard) = unique_dir(tag);
            let path = dir.join("node.slab");
            let cfg = small_cfg(path, 8, if snapshot { 1 } else { 0 });
            let victim = BlockKey::new(0x51, 1);
            let active = BlockKey::new(0x51, 2);
            let payload = sample_payload(4);
            let floor_hlc = 200u64;

            {
                let tier = NvmeTier::open(cfg.clone()).unwrap();
                assert_eq!(
                    tier.write_batch(&[batch_item(active, &payload, 50)])
                        .unwrap(),
                    1
                );
                assert_eq!(
                    tier.write_batch(&[batch_item(victim, &payload, 100)])
                        .unwrap(),
                    1
                );
                assert_eq!(
                    tier.delete_with_outcome(victim, floor_hlc).unwrap(),
                    NvmeDeleteOutcome::Deleted { had_live: true }
                );

                {
                    let mut log = tier.log.lock();
                    let mut lww = tier.lww.lock();
                    let removed = tier
                        .gc_lww_locked(&mut log, &mut lww, 1)
                        .expect("gc_lww_locked");
                    assert_eq!(removed, 1, "tombstone LWW state must be pruned");
                }
                assert!(
                    tier.gc_floor_hlc() >= floor_hlc,
                    "pruning must advance gc_floor_hlc"
                );
                if snapshot {
                    let mut log = tier.log.lock();
                    let lww = tier.lww.lock();
                    tier.compact_if_needed(&mut log, &lww);
                }
                assert_eq!(
                    tier.write_batch(&[batch_item(victim, &payload, floor_hlc)])
                        .unwrap(),
                    0,
                    "stale write at floor must be rejected"
                );
                assert_eq!(
                    tier.write_batch(&[batch_item(victim, &payload, floor_hlc - 1)])
                        .unwrap(),
                    0
                );
                assert_eq!(
                    tier.delete_with_outcome(victim, floor_hlc).unwrap(),
                    NvmeDeleteOutcome::FloorRejected,
                    "stale delete at floor must be rejected"
                );
                assert!(!tier.contains(victim));
            }

            let reopened = NvmeTier::open(cfg).unwrap();
            assert!(
                reopened.gc_floor_hlc() >= floor_hlc,
                "durable GC floor must survive restart (snapshot={snapshot})"
            );
            assert_eq!(
                reopened
                    .write_batch(&[batch_item(victim, &payload, floor_hlc)])
                    .unwrap(),
                0,
                "stale write at floor rejected after restart"
            );
            assert_eq!(
                reopened
                    .write_batch(&[batch_item(victim, &payload, floor_hlc - 1)])
                    .unwrap(),
                0
            );
            assert!(matches!(
                reopened.delete_with_outcome(victim, floor_hlc).unwrap(),
                NvmeDeleteOutcome::Stale | NvmeDeleteOutcome::FloorRejected
            ));
            assert!(!reopened.contains(victim));
            let mut buf = Vec::new();
            assert!(reopened.read_one(victim, &mut buf).unwrap().is_none());
            // Strictly newer mutation is still accepted.
            assert_eq!(
                reopened
                    .write_batch(&[batch_item(victim, &payload, floor_hlc + 1)])
                    .unwrap(),
                1
            );
            let mut buf2 = Vec::new();
            reopened
                .read_one(victim, &mut buf2)
                .unwrap()
                .expect("newer value");
            assert_eq!(buf2, payload);
        }
    }

    #[test]
    fn p2_5_zero_byte_slab_with_live_sidecars_fails_closed() {
        let (dir, _guard) = unique_dir("truncated-sidecar");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 8, 0);
        let key = BlockKey::new(0x61, 7);
        let payload = sample_payload(6);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[batch_item(key, &payload, 10)]).unwrap();
        }
        // Truncate the slab to 0 bytes while the WAL sidecar still holds live state.
        {
            let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.set_len(0).unwrap();
            f.sync_all().unwrap();
        }
        let err = NvmeTier::open(cfg.clone())
            .err()
            .expect("zero-byte slab with live sidecar must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // A 0-byte slab with NO sidecars still initializes cleanly.
        let (dir2, _guard2) = unique_dir("zero-fresh");
        let path2 = dir2.join("node.slab");
        std::fs::File::create(&path2).unwrap();
        let tier = NvmeTier::open(small_cfg(path2, 4, 0))
            .expect("fresh zero-byte slab without sidecars works");
        tier.write_batch(&[batch_item(key, &payload, 10)]).unwrap();
        assert!(tier.contains(key));
    }

    #[test]
    fn p0_1_spill_batch_bypasses_gc_floor_while_public_write_batch_enforces_it() {
        let (dir, _guard) = unique_dir("spill-floor-tier");
        let cfg = small_cfg(dir.join("node.slab"), 8, 0);
        let tier = NvmeTier::open(cfg).unwrap();
        let payload = sample_payload(7);
        tier.advance_gc_floor_hlc(200).unwrap();
        let key = BlockKey::new(0x71, 3);

        assert_eq!(
            tier.write_batch(&[batch_item(key, &payload, 100)]).unwrap(),
            0,
            "public write_batch must reject below-floor client writes"
        );
        assert!(!tier.contains(key));

        let res = tier.write_spill_batch(&[batch_item(key, &payload, 100)]);
        assert!(res.error.is_none());
        assert_eq!(res.written, 1);
        assert_eq!(res.settled, vec![true]);
        assert!(tier.contains(key));
        let mut buf = Vec::new();
        let (crc, hlc) = tier
            .read_one(key, &mut buf)
            .unwrap()
            .expect("spilled key readable");
        assert_eq!(buf, payload);
        assert_eq!(hlc, 100);
        assert_ne!(crc, 0);
    }

    #[test]
    fn spill_batch_settles_superseded_duplicate_key_orig_indices() {
        let (dir, _guard) = unique_dir("spill-duplicate-settled");
        let tier = NvmeTier::open(small_cfg(dir.join("node.slab"), 8, 0)).unwrap();
        let key = BlockKey::new(0x88, 7);
        let old_payload = sample_payload(1);
        let new_payload = sample_payload(2);
        let items = [
            NvmeBatchItem {
                key,
                payload: &old_payload,
                payload_crc32c: directkv_sys::crc32c_hw(&old_payload),
                hlc_ts: 10,
            },
            NvmeBatchItem {
                key,
                payload: &new_payload,
                payload_crc32c: directkv_sys::crc32c_hw(&new_payload),
                hlc_ts: 20,
            },
        ];
        let res = tier.write_spill_batch(&items);
        assert!(res.error.is_none());
        assert_eq!(res.written, 1);
        assert_eq!(res.settled, vec![true, true]);
        let mut buf = Vec::new();
        let (_, hlc) = tier
            .read_one(key, &mut buf)
            .unwrap()
            .expect("winning duplicate readable");
        assert_eq!(hlc, 20);
        assert_eq!(buf, new_payload);
    }

    #[test]
    fn post_commit_compact_failure_does_not_fail_write_batch_and_survives_restart() {
        let (dir, _guard) = unique_dir("compact-iso-unit");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path, 64, 4);
        let keys: Vec<BlockKey> = (0..8)
            .map(|i| BlockKey::new(0x500 + i as u64, 0xAA))
            .collect();
        let payloads: Vec<Vec<u8>> = (0..8).map(|i| sample_payload(i as u8)).collect();
        let log_path = crate::index_log::log_path_for(&cfg.path);
        let snap_path = crate::index_log::snapshot_path_for(&cfg.path);

        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.log.lock().faults.fail_snapshot_rename = true;
            let refs: Vec<NvmeBatchItem<'_>> = keys[..4]
                .iter()
                .zip(payloads[..4].iter())
                .enumerate()
                .map(|(i, (k, p))| NvmeBatchItem {
                    key: *k,
                    payload: p,
                    payload_crc32c: directkv_sys::crc32c_hw(p),
                    hlc_ts: 100 + i as u64,
                })
                .collect();
            let written = tier
                .write_batch(&refs)
                .expect("post-commit compact failure must not fail committed write_batch");
            assert_eq!(written, 4);
            assert_eq!(tier.stats().compact_errors, 1);
            assert!(!tier.is_poisoned());
            assert_eq!(
                std::fs::metadata(&log_path).unwrap().len(),
                (4 * crate::index_log::INDEX_RECORD_LEN) as u64,
                "WAL must stay intact when compaction fails"
            );
            assert!(
                !snap_path.exists(),
                "failed rename must clean up the temporary snapshot"
            );
        }

        // Reopen recovers all 4 committed keys via the intact WAL.
        let reopened = NvmeTier::open(cfg.clone()).unwrap();
        assert_eq!(reopened.stats().stored_keys, 4);
        let mut buf = Vec::new();
        for i in 0..4 {
            reopened
                .read_one(keys[i], &mut buf)
                .unwrap()
                .expect("committed key recovered from WAL");
            assert_eq!(buf, payloads[i]);
        }

        // With the fault flag cleared on the fresh tier, the next compaction succeeds.
        let refs: Vec<NvmeBatchItem<'_>> = keys[4..8]
            .iter()
            .zip(payloads[4..8].iter())
            .enumerate()
            .map(|(i, (k, p))| NvmeBatchItem {
                key: *k,
                payload: p,
                payload_crc32c: directkv_sys::crc32c_hw(p),
                hlc_ts: 104 + i as u64,
            })
            .collect();
        reopened.write_batch(&refs).unwrap();
        assert!(
            snap_path.is_file(),
            "compaction should succeed once unblocked"
        );
        assert_eq!(std::fs::metadata(&log_path).unwrap().len(), 0);
        drop(reopened);

        let after = NvmeTier::open(cfg).unwrap();
        assert_eq!(after.stats().stored_keys, 8);
        for i in 0..8 {
            after
                .read_one(keys[i], &mut buf)
                .unwrap()
                .expect("key recovered after compaction");
            assert_eq!(buf, payloads[i]);
        }
    }

    #[test]
    fn p2_1_io_dead_rechecked_after_worker_lock_for_read_paths() {
        for mode in 0..3u8 {
            let tag = match mode {
                0 => "read-one-dead",
                1 => "read-verify-dead",
                _ => "read-batch-dead",
            };
            let (dir, _guard) = unique_dir(tag);
            let tier = std::sync::Arc::new(
                NvmeTier::open(small_cfg(dir.join("node.slab"), 4, 0)).unwrap(),
            );
            let k0 = BlockKey::new(11, 11);
            let p0 = sample_payload(11);
            tier.write_batch(&[batch_item(k0, &p0, 10)]).unwrap();

            let holder = tier.worker.lock();
            let runner = tier.clone();
            let handle = std::thread::spawn(move || -> io::Result<()> {
                match mode {
                    0 => {
                        let mut buf = Vec::new();
                        runner.read_one(k0, &mut buf).map(|_| ())
                    }
                    1 => {
                        let mut scratch = Vec::new();
                        runner.read_batch_verify(&[k0], &mut scratch).map(|_| ())
                    }
                    _ => runner.read_batch(&[k0]).map(|_| ()),
                }
            });
            std::thread::sleep(Duration::from_millis(50));
            tier.mark_io_dead();
            drop(holder);
            let err = handle
                .join()
                .unwrap()
                .expect_err("lock-blocked read must fail closed after mark_io_dead");
            assert!(
                err.to_string().contains("poisoned"),
                "mode {mode}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn p2_3_new_slab_creation_fsyncs_parent_dir_and_propagates_failure() {
        let (dir, _guard) = unique_dir("slab-dirsync");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 4, 0);
        let err = NvmeTier::open_inner(cfg.clone(), true)
            .err()
            .expect("injected new-slab parent dir fsync failure must propagate");
        assert!(err.to_string().contains("injected new slab parent dir"));
        assert!(
            !path.exists(),
            "failed parent-dir sync must unlink the newly created slab"
        );
        // Retry recreates the slab and must run the parent-dir sync again.
        let err = NvmeTier::open_inner(cfg.clone(), true)
            .err()
            .expect("retry must re-run the creation dir fsync");
        assert!(err.to_string().contains("injected new slab parent dir"));
        assert!(!path.exists());
        // With dir-sync healthy, creation succeeds and the slab persists.
        let tier = NvmeTier::open_inner(cfg.clone(), false).expect("create slab");
        assert!(!tier.is_poisoned());
        assert!(path.exists());
        // A subsequent open sees the existing slab and skips creation sync.
        let tier = NvmeTier::open_inner(cfg, true).expect("existing slab skips create sync");
        assert!(!tier.is_poisoned());
    }

    #[test]
    fn p2_5_zero_byte_slab_reinit_fsyncs_parent_dir() {
        let (dir, _guard) = unique_dir("zero-slab-dirsync");
        let path = dir.join("node.slab");
        std::fs::write(&path, b"").unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
        let cfg = small_cfg(path.clone(), 4, 0);
        let err = NvmeTier::open_inner_with_faults(cfg.clone(), true, false)
            .err()
            .expect("zero-byte slab re-init must run parent-dir fsync");
        assert!(err.to_string().contains("injected new slab parent dir"));
        assert!(
            !path.exists(),
            "failed zero-byte slab re-init must unlink the slab"
        );
        // Healthy retry re-initializes the slab cleanly.
        let tier = NvmeTier::open(cfg).expect("re-init zero-byte slab");
        assert!(!tier.is_poisoned());
        assert!(std::fs::metadata(&path).unwrap().len() > 0);
    }

    #[test]
    fn p2_3_striped_advance_gc_floor_advances_all_tiers_and_tracks_min() {
        let (dir, _guard) = unique_dir("striped-gc-floor-partial");
        let d0 = dir.join("d0");
        let d1 = dir.join("d1");
        std::fs::create_dir_all(&d0).unwrap();
        std::fs::create_dir_all(&d1).unwrap();
        let striped = NvmeStripedTier::open(make_cfg(d0.join("node.slab"), vec![d1])).unwrap();
        assert_eq!(striped.disk_count(), 2);
        // Fail the FIRST tier's WAL append so a naive `?` loop would abort
        // before advancing the second tier.
        striped.tier(0).log.lock().faults.fail_append_sync = true;
        let err = striped
            .advance_gc_floor_hlc(100)
            .expect_err("partial advance must report the failed tier");
        assert!(!err.to_string().is_empty());
        assert_eq!(striped.tier(0).gc_floor_hlc(), 0);
        assert_eq!(
            striped.tier(1).gc_floor_hlc(),
            100,
            "healthy tier must still advance after first tier failure"
        );
        assert_eq!(striped.gc_floor_hlc(), 100);
        assert_eq!(
            striped.min_gc_floor_hlc(),
            0,
            "min tier floor exposes the lagging tier for retry"
        );
    }

    #[test]
    fn p2_3_missing_slab_with_nonempty_sidecars_fails_closed() {
        let (dir, _guard) = unique_dir("missing-slab-sidecar");
        let path = dir.join("node.slab");
        let key = BlockKey::new(0x62, 8);
        let payload = sample_payload(8);
        let cfg = small_cfg(path.clone(), 8, 0);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[batch_item(key, &payload, 10)]).unwrap();
        }
        // Remove only the slab file, leaving live WAL/snapshot sidecars.
        std::fs::remove_file(&path).unwrap();
        assert!(!path.exists());
        assert!(crate::index_log::log_path_for(&path).exists());
        let err = NvmeTier::open(cfg)
            .err()
            .expect("missing slab with live sidecars must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            !path.exists(),
            "failing closed must not create a fresh slab over live sidecars"
        );
    }

    #[test]
    fn p2_4_striped_spill_batch_surfaces_per_disk_settled_outcomes() {
        let (dir, _guard) = unique_dir("striped-spill-partial");
        let d0 = dir.join("d0");
        let d1 = dir.join("d1");
        std::fs::create_dir_all(&d0).unwrap();
        std::fs::create_dir_all(&d1).unwrap();
        let striped = NvmeStripedTier::open(make_cfg(d0.join("node.slab"), vec![d1])).unwrap();
        assert_eq!(striped.disk_count(), 2);
        let mut k0 = None;
        let mut k1 = None;
        for i in 0..1000u64 {
            let k = BlockKey::new(0x900 + i, 0x1234);
            match striped.placement_disk(k) {
                0 if k0.is_none() => k0 = Some(k),
                1 if k1.is_none() => k1 = Some(k),
                _ => {}
            }
            if k0.is_some() && k1.is_some() {
                break;
            }
        }
        let (k0, k1) = (k0.unwrap(), k1.unwrap());
        let p0 = sample_payload(1);
        let p1 = sample_payload(2);
        let bad_disk = striped.placement_disk(k1);
        striped.tier(bad_disk).log.lock().faults.fail_append_sync = true;
        let items = [
            NvmeBatchItem {
                key: k0,
                payload: &p0,
                payload_crc32c: directkv_sys::crc32c_hw(&p0),
                hlc_ts: 10,
            },
            NvmeBatchItem {
                key: k1,
                payload: &p1,
                payload_crc32c: directkv_sys::crc32c_hw(&p1),
                hlc_ts: 20,
            },
        ];
        let res = NvmeBackend::write_spill_batch(&striped, &items);
        assert!(res.error.is_some(), "poisoned disk must surface an error");
        assert!(
            res.settled[0],
            "key on healthy disk must be settled/committed"
        );
        assert!(!res.settled[1], "key on failed disk must remain unsettled");
        assert_eq!(res.written, 1);
        assert!(striped.contains(k0));
        assert!(!striped.contains(k1));
        let mut buf = Vec::new();
        striped
            .read_one(k0, &mut buf)
            .unwrap()
            .expect("healthy disk key readable");
        assert_eq!(buf, p0);
    }

    #[test]
    fn p1_2_nvme_rejects_u64_max_and_zero_hlc_and_floor_poison() {
        let (dir, _guard) = unique_dir("hlc-sentinels");
        let cfg = small_cfg(dir.join("node.slab"), 8, 0);
        let tier = NvmeTier::open(cfg).unwrap();
        let key = BlockKey::new(0x81, 1);
        let payload = sample_payload(3);
        for bad_hlc in [0u64, u64::MAX - 1, u64::MAX] {
            let err = tier
                .write_batch(&[batch_item(key, &payload, bad_hlc)])
                .expect_err("poison/zero write_batch HLC must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            let err = tier
                .delete_with_outcome(key, bad_hlc)
                .expect_err("poison/zero delete HLC must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
        assert!(!tier.contains(key));
        assert_eq!(tier.recovered_key_states().len(), 0);
        assert_eq!(tier.gc_floor_hlc(), 0);

        for bad_floor in [u64::MAX - 1, u64::MAX] {
            let err = tier
                .advance_gc_floor_hlc(bad_floor)
                .expect_err("reserved HLC floor sentinel must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(tier.gc_floor_hlc(), 0);
        }

        // Tier stays writable after rejected sentinels (no permanent lock).
        assert_eq!(
            tier.write_batch(&[batch_item(key, &payload, 1)]).unwrap(),
            1
        );
        assert!(tier.contains(key));
    }

    #[test]
    fn p1_3_nvme_live_pre_floor_key_updates_and_deletes() {
        let (dir, _guard) = unique_dir("live-pre-floor");
        let cfg = small_cfg(dir.join("node.slab"), 8, 0);
        let tier = NvmeTier::open(cfg).unwrap();
        let key = BlockKey::new(0x82, 2);
        let v1 = sample_payload(4);
        let v2 = sample_payload(5);
        assert_eq!(tier.write_batch(&[batch_item(key, &v1, 100)]).unwrap(), 1);
        tier.advance_gc_floor_hlc(200).unwrap();
        assert_eq!(
            tier.write_batch(&[batch_item(key, &v2, 150)]).unwrap(),
            1,
            "live pre-floor NVMe key must remain updatable"
        );
        let mut buf = Vec::new();
        let (_, hlc) = tier.read_one(key, &mut buf).unwrap().unwrap();
        assert_eq!(hlc, 150);
        assert_eq!(buf, v2);
        assert_eq!(
            tier.delete_with_outcome(key, 160).unwrap(),
            NvmeDeleteOutcome::Deleted { had_live: true },
            "live pre-floor NVMe key must remain deletable"
        );
        assert!(!tier.contains(key));

        // Absent key with no retained state is still rejected at/below floor.
        let absent = BlockKey::new(0x82, 3);
        assert_eq!(
            tier.write_batch(&[batch_item(absent, &v1, 150)]).unwrap(),
            0
        );
        assert_eq!(
            tier.delete_with_outcome(absent, 150).unwrap(),
            NvmeDeleteOutcome::FloorRejected
        );
    }

    #[test]
    fn p1_2_slab_fdatasync_precedes_wal_commit_and_failure_fails_closed() {
        let (dir, _guard) = unique_dir("fdatasync-fail");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 4, 0);
        let k0 = BlockKey::new(0x90, 1);
        let k1 = BlockKey::new(0x90, 2);
        let p0 = sample_payload(1);
        let p1 = sample_payload(2);
        let log_path = crate::index_log::log_path_for(&path);
        let log_len_before;
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            assert_eq!(tier.write_batch(&[batch_item(k0, &p0, 10)]).unwrap(), 1);
            log_len_before = std::fs::metadata(&log_path).unwrap().len();
            assert!(log_len_before > 0);

            tier.fail_slab_fdatasync.store(true, Ordering::Relaxed);
            let err = tier
                .write_batch(&[batch_item(k1, &p1, 20)])
                .expect_err("slab fdatasync failure must fail write_batch");
            assert!(
                err.to_string().contains("injected slab fdatasync"),
                "unexpected error: {err}"
            );
            assert!(tier.is_poisoned(), "fdatasync failure must fail closed");
            assert_eq!(
                std::fs::metadata(&log_path).unwrap().len(),
                log_len_before,
                "WAL must not commit when slab fdatasync fails"
            );
            assert!(tier.contains(k0));
            assert!(!tier.contains(k1));
        }
        // Reopen recovers only the durably committed key.
        let reopened = NvmeTier::open(cfg).unwrap();
        assert!(reopened.contains(k0));
        assert!(!reopened.contains(k1));
        let mut buf = Vec::new();
        reopened
            .read_one(k0, &mut buf)
            .unwrap()
            .expect("k0 readable");
        assert_eq!(buf, p0);
        assert!(fdatasync_fd(-1).is_err());
    }

    #[test]
    fn p2_3_new_slab_fdatasync_failure_unlinks_file_and_is_retryable() {
        let (dir, _guard) = unique_dir("slab-fdatasync-open");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 4, 0);
        let err = NvmeTier::open_inner_with_faults(cfg.clone(), false, true)
            .err()
            .expect("injected new-slab fdatasync failure must propagate");
        assert!(err.to_string().contains("injected new slab fdatasync"));
        assert!(
            !path.exists(),
            "failed new-slab fdatasync must unlink the newly created slab"
        );
        // Retry recreates the slab cleanly.
        let tier = NvmeTier::open_inner_with_faults(cfg, false, false).expect("retry succeeds");
        assert!(!tier.is_poisoned());
        assert!(path.exists());
    }

    #[test]
    fn p2_4_zero_byte_slab_fdatasync_failure_unlinks_slab_and_sidecars() {
        let (dir, _guard) = unique_dir("zero-slab-fdatasync-open");
        let path = dir.join("node.slab");
        // Pre-existing 0-byte slab without sidecars is re-initialized fresh.
        std::fs::File::create(&path).unwrap();
        let cfg = small_cfg(path.clone(), 4, 0);
        let log_path = crate::index_log::log_path_for(&path);
        let snap_path = crate::index_log::snapshot_path_for(&path);
        let err = NvmeTier::open_inner_with_faults(cfg.clone(), false, true)
            .err()
            .expect("injected zero-byte-slab fdatasync failure must propagate");
        assert!(err.to_string().contains("injected new slab fdatasync"));
        assert!(
            !path.exists(),
            "failed fresh-init fdatasync on 0-byte slab must unlink the slab"
        );
        assert!(
            !log_path.exists(),
            "failed fresh-init must unlink log sidecar"
        );
        assert!(
            !snap_path.exists(),
            "failed fresh-init must unlink snapshot sidecar"
        );
        // Retry recreates the slab and works cleanly.
        let tier = NvmeTier::open_inner_with_faults(cfg, false, false).expect("retry succeeds");
        assert!(!tier.is_poisoned());
        assert!(path.exists());
    }

    #[test]
    fn p2_4_post_commit_gc_floor_failure_keeps_delete_and_write_batch_ok() {
        // --- delete path ---
        let (dir, _guard) = unique_dir("post-commit-gc-delete");
        let cfg = small_cfg(dir.join("node.slab"), 8, 0);
        let tier = NvmeTier::open(cfg).unwrap();
        let k0 = BlockKey::new(0xA1, 1);
        let k1 = BlockKey::new(0xA1, 2);
        let payload = sample_payload(5);
        tier.write_batch(&[batch_item(k0, &payload, 10)]).unwrap();
        tier.write_batch(&[batch_item(k1, &payload, 20)]).unwrap();
        tier.set_lww_gc_cap_for_test(0);
        tier.inject_gc_floor_persist_failure_for_test();
        assert_eq!(
            tier.delete_with_outcome(k0, 30)
                .expect("post-commit GC failure must not fail delete"),
            NvmeDeleteOutcome::Deleted { had_live: true },
            "delete must report the committed tombstone"
        );
        assert!(!tier.contains(k0), "committed NVMe delete must stick");
        assert_eq!(tier.stats().compact_errors, 1);
        assert!(
            tier.is_poisoned(),
            "GC floor persist failure must leave log poisoned"
        );
        {
            let lww = tier.lww.lock();
            assert!(
                lww.contains_key(&k0),
                "LWW tombstone must stay unpruned after GC failure"
            );
        }
        // Subsequent mutations fail closed because the log is poisoned.
        let err = tier
            .delete_with_outcome(k1, 40)
            .expect_err("poisoned tier must reject later delete");
        assert!(err.to_string().contains("poisoned"));

        // --- write_batch path ---
        let (dir2, _guard2) = unique_dir("post-commit-gc-write");
        let cfg2 = small_cfg(dir2.join("node.slab"), 8, 0);
        let tier2 = NvmeTier::open(cfg2).unwrap();
        let a = BlockKey::new(0xA2, 1);
        let b = BlockKey::new(0xA2, 2);
        tier2.write_batch(&[batch_item(a, &payload, 10)]).unwrap();
        assert_eq!(
            tier2.delete_with_outcome(a, 20).unwrap(),
            NvmeDeleteOutcome::Deleted { had_live: true }
        );
        tier2.set_lww_gc_cap_for_test(0);
        tier2.inject_gc_floor_persist_failure_for_test();
        assert_eq!(
            tier2
                .write_batch(&[batch_item(b, &payload, 30)])
                .expect("post-commit GC failure must not fail write_batch"),
            1
        );
        assert!(tier2.contains(b), "committed write must remain published");
        assert_eq!(tier2.stats().compact_errors, 1);
        assert!(tier2.is_poisoned());
        {
            let lww = tier2.lww.lock();
            assert!(lww.contains_key(&a), "tombstone watermark kept");
            assert!(lww.contains_key(&b), "write watermark kept");
        }
        let err = tier2
            .write_batch(&[batch_item(b, &payload, 40)])
            .expect_err("poisoned tier must reject later write_batch");
        assert!(err.to_string().contains("poisoned"));
    }

    #[test]
    fn p1_4_gc_floor_persist_failure_keeps_tombstones_and_in_memory_floor() {
        let (dir, _guard) = unique_dir("gc-floor-persist-fail");
        let cfg = small_cfg(dir.join("node.slab"), 8, 0);
        let tier = NvmeTier::open(cfg).unwrap();
        let active = BlockKey::new(0xA0, 1);
        let victim = BlockKey::new(0xA0, 2);
        let payload = sample_payload(3);
        assert_eq!(
            tier.write_batch(&[batch_item(active, &payload, 50)])
                .unwrap(),
            1
        );
        assert_eq!(
            tier.write_batch(&[batch_item(victim, &payload, 100)])
                .unwrap(),
            1
        );
        assert_eq!(
            tier.delete_with_outcome(victim, 200).unwrap(),
            NvmeDeleteOutcome::Deleted { had_live: true }
        );

        // Inject WAL append sync failure so persist_gc_floor fails.
        tier.log.lock().faults.fail_append_sync = true;
        {
            let mut log = tier.log.lock();
            let mut lww = tier.lww.lock();
            let err = tier
                .gc_lww_locked(&mut log, &mut lww, 1)
                .expect_err("gc floor persist failure must propagate");
            assert!(!err.to_string().is_empty());
            assert_eq!(
                tier.gc_floor_hlc(),
                0,
                "in-memory floor must not advance before durable persist"
            );
            assert_eq!(
                log.gc_floor_hlc(),
                0,
                "log floor must not advance on failed persist"
            );
            assert_eq!(
                lww.len(),
                2,
                "tombstones/watermarks must not be pruned when floor persist fails"
            );
            assert!(lww.contains_key(&victim));
            assert_eq!(lww.get(&victim).unwrap().tombstone_ts, Some(200));
        }
        assert!(tier.is_poisoned());
    }

    #[test]
    fn p2_2_delete_outcome_distinguishes_floor_rejection_from_durable_delete() {
        let (dir, _guard) = unique_dir("delete-outcome");
        let cfg = small_cfg(dir.join("node.slab"), 8, 0);
        let tier = NvmeTier::open(cfg).unwrap();
        let payload = sample_payload(1);
        let unrelated = BlockKey::new(0x31, 1);
        let key = BlockKey::new(0x31, 2);
        tier.write_batch(&[batch_item(unrelated, &payload, 150)])
            .unwrap();
        assert_eq!(
            tier.delete_with_outcome(unrelated, 200).unwrap(),
            NvmeDeleteOutcome::Deleted { had_live: true }
        );
        assert_eq!(
            tier.delete_with_outcome(unrelated, 200).unwrap(),
            NvmeDeleteOutcome::Stale,
            "equal-HLC duplicate delete is a stale no-op"
        );
        {
            let mut log = tier.log.lock();
            let mut lww = tier.lww.lock();
            tier.gc_lww_locked(&mut log, &mut lww, 0).unwrap();
        }
        assert_eq!(tier.gc_floor_hlc(), 200);
        assert_eq!(
            tier.delete_with_outcome(key, 100).unwrap(),
            NvmeDeleteOutcome::FloorRejected,
            "floor-only rejection on absent key must be distinguishable"
        );
        assert_eq!(
            tier.delete_with_outcome(key, 150).unwrap(),
            NvmeDeleteOutcome::FloorRejected
        );
        assert_eq!(tier.exact_tombstone_hlc(key), None);
        assert_eq!(
            tier.delete_with_outcome(key, 250).unwrap(),
            NvmeDeleteOutcome::Deleted { had_live: false }
        );
        assert_eq!(tier.exact_tombstone_hlc(key), Some(250));
    }

    #[test]
    fn p2_2_lww_gc_prunes_watermarks_before_exact_tombstones() {
        let index: HashMap<BlockKey, NvmeIndexEntry> = HashMap::new();
        let mut lww: HashMap<BlockKey, LwwState> = HashMap::new();
        let tombstones = [BlockKey::new(0x20, 1), BlockKey::new(0x20, 2)];
        let watermarks = [
            BlockKey::new(0x21, 1),
            BlockKey::new(0x21, 2),
            BlockKey::new(0x21, 3),
        ];
        for (i, k) in watermarks.iter().enumerate() {
            lww.insert(
                *k,
                LwwState {
                    last_hlc: 100 + i as u64,
                    tombstone_ts: None,
                },
            );
        }
        for (i, k) in tombstones.iter().enumerate() {
            let ts = 500 + i as u64;
            lww.insert(
                *k,
                LwwState {
                    last_hlc: ts,
                    tombstone_ts: Some(ts),
                },
            );
        }
        let plan = plan_lww_gc(&index, &lww, 3);
        assert_eq!(plan.keys_to_prune.len(), 2);
        assert_eq!(plan.pruned_tombstones, 0);
        assert!(plan.keys_to_prune.iter().all(|k| watermarks.contains(k)));
        assert_eq!(plan.max_pruned_hlc, 101);
        let plan = plan_lww_gc(&index, &lww, 2);
        assert_eq!(plan.keys_to_prune.len(), 3);
        assert_eq!(plan.pruned_tombstones, 0);
        assert!(plan.keys_to_prune.iter().all(|k| watermarks.contains(k)));
        // Hard cap forces lossy tombstone pruning only after all non-tombstone
        // watermarks are gone; lossy count + floor are surfaced cleanly.
        let plan = plan_lww_gc(&index, &lww, 1);
        assert_eq!(plan.keys_to_prune.len(), 4);
        assert_eq!(plan.pruned_tombstones, 1);
        assert_eq!(plan.max_pruned_hlc, 500);
        assert!(plan.keys_to_prune.contains(&tombstones[0]));
        assert!(!plan.keys_to_prune.contains(&tombstones[1]));
    }

    #[test]
    fn p2_4_disk_header_hlc_bitflip_is_rejected_on_read() {
        let (dir, _guard) = unique_dir("hlc-flip");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 4, 0);
        let key = BlockKey::new(0x77, 0x88);
        let payload = sample_payload(5);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            assert_eq!(
                tier.write_batch(&[batch_item(key, &payload, 777)]).unwrap(),
                1
            );
        }
        // Flip DiskSlotHeader.hlc_ts in slot 0 (offset 32) to another valid
        // timestamp without updating the index/WAL.
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(32)).unwrap();
            f.write_all(&778u64.to_le_bytes()).unwrap();
            f.sync_all().unwrap();
        }
        let tier = NvmeTier::open(cfg).unwrap();
        let mut buf = Vec::new();
        let err = tier
            .read_one(key, &mut buf)
            .expect_err("on-disk hlc_ts bit-flip must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("hlc"),
            "expected hlc mismatch error, got: {err}"
        );
        let err = tier
            .read_batch(&[key])
            .expect_err("batch read must reject hlc_ts bit-flip");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let err = tier
            .read_batch_verify(&[key], &mut Vec::new())
            .expect_err("batch verify must reject hlc_ts bit-flip");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn l2_miss_reads_do_not_block_on_worker_lock() {
        let (dir, _guard) = unique_dir("miss-nonblocking");
        let tier = NvmeTier::open(small_cfg(dir.join("node.slab"), 4, 0)).unwrap();
        let present = BlockKey::new(0x90, 1);
        let missing = BlockKey::new(0x90, 2);
        tier.write_batch(&[batch_item(present, &sample_payload(1), 10)])
            .unwrap();

        // Hold `worker` lock (simulating an in-flight io_uring op): L2 miss
        // paths must return immediately via `index.read()` without blocking.
        let _worker_guard = tier.worker.lock();
        let mut buf = Vec::new();
        assert!(tier.read_one(missing, &mut buf).unwrap().is_none());
        assert_eq!(tier.read_batch(&[missing]).unwrap(), vec![None]);
        assert_eq!(
            tier.read_batch_verify(&[missing], &mut buf).unwrap(),
            (0, 0)
        );
    }

    #[test]
    fn fifo_write_order_and_in_free_list_handle_overwrite_delete_and_eviction() {
        let (dir, _guard) = unique_dir("fifo-evict-queue");
        let num_slots = 4;
        let tier = NvmeTier::open(small_cfg(dir.join("node.slab"), num_slots, 0)).unwrap();

        // Repeatedly overwrite and delete to generate stale write_order entries
        // and verify bounded queue compaction + O(1) free-list dedupe.
        let k_churn = BlockKey::new(0xA0, 1);
        for round in 1..=20u64 {
            tier.write_batch(&[batch_item(k_churn, &sample_payload(round as u8), round)])
                .unwrap();
        }
        assert_eq!(
            tier.delete_with_outcome(k_churn, 100).unwrap(),
            NvmeDeleteOutcome::Deleted { had_live: true }
        );
        {
            let guard = tier.worker.lock();
            assert_eq!(guard.free_slots.len(), num_slots);
            assert!(guard.in_free_list.iter().all(|&b| b));
            assert!(
                guard.write_order.len() <= num_slots * 2,
                "write_order queue must stay bounded by compaction"
            );
        }

        // Fill all 4 slots in deterministic order k0..k3, then write k4..k5:
        // FIFO eviction must evict k0 and k1 first while keeping k2..k5.
        let keys: Vec<BlockKey> = (0..6u64).map(|i| BlockKey::new(0xA1, i)).collect();
        for (i, &k) in keys[..4].iter().enumerate() {
            tier.write_batch(&[batch_item(k, &sample_payload(i as u8), 200 + i as u64)])
                .unwrap();
        }
        tier.write_batch(&[
            batch_item(keys[4], &sample_payload(4), 204),
            batch_item(keys[5], &sample_payload(5), 205),
        ])
        .unwrap();
        assert!(!tier.contains(keys[0]));
        assert!(!tier.contains(keys[1]));
        for (i, &k) in keys[2..6].iter().enumerate() {
            let mut buf = Vec::new();
            let (_, hlc) = tier.read_one(k, &mut buf).unwrap().expect("live key");
            assert_eq!(buf, sample_payload((i + 2) as u8));
            assert_eq!(hlc, 202 + i as u64);
        }
    }

    fn write_v1_snapshot(cfg: &NvmeConfig, entries: &[(BlockKey, u32, u32)]) {
        let mut snap = Vec::new();
        snap.extend_from_slice(&0x444B_5653u32.to_le_bytes());
        snap.extend_from_slice(&1u32.to_le_bytes());
        snap.extend_from_slice(&1u64.to_le_bytes());
        snap.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for &(key, slot, len) in entries {
            snap.extend_from_slice(&key.lo.to_le_bytes());
            snap.extend_from_slice(&key.hi.to_le_bytes());
            snap.extend_from_slice(&slot.to_le_bytes());
            snap.extend_from_slice(&len.to_le_bytes());
        }
        let crc = directkv_sys::crc32c_hw(&snap);
        snap.extend_from_slice(&crc.to_le_bytes());
        std::fs::write(crate::index_log::snapshot_path_for(&cfg.path), &snap).unwrap();
        std::fs::write(crate::index_log::log_path_for(&cfg.path), b"").unwrap();
    }

    fn write_v1_delete_log(cfg: &NvmeConfig, key: BlockKey, seq: u64) {
        let mut rec = Vec::with_capacity(44);
        rec.extend_from_slice(&0x444B_564Cu32.to_le_bytes());
        rec.extend_from_slice(&seq.to_le_bytes());
        rec.extend_from_slice(&key.lo.to_le_bytes());
        rec.extend_from_slice(&key.hi.to_le_bytes());
        rec.extend_from_slice(&0u32.to_le_bytes());
        rec.extend_from_slice(&0u32.to_le_bytes());
        rec.extend_from_slice(&1u32.to_le_bytes());
        let crc = directkv_sys::crc32c_hw(&rec);
        rec.extend_from_slice(&crc.to_le_bytes());
        std::fs::write(crate::index_log::log_path_for(&cfg.path), &rec).unwrap();
    }

    #[test]
    fn p2_7_v1_snapshot_payload_len_mismatch_fails_closed() {
        let (dir, _guard) = unique_dir("v1-len-mismatch");
        let cfg = small_cfg(dir.join("node.slab"), 4, 0);
        let key = BlockKey::new(0x71, 0x82);
        let payload = sample_payload(6);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &payload,
                payload_crc32c: directkv_sys::crc32c_hw(&payload),
                hlc_ts: 777,
            }])
            .unwrap();
        }
        write_v1_snapshot(&cfg, &[(key, 0, payload.len() as u32 + 1)]);
        let err = NvmeTier::open(cfg)
            .err()
            .expect("V1 payload_len mismatch must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn p2_8_v1_legacy_delete_recovers_prior_slot_hlc() {
        let (dir, _guard) = unique_dir("v1-delete-hlc");
        let cfg = small_cfg(dir.join("node.slab"), 4, 0);
        let key = BlockKey::new(0x55, 0x66);
        let payload = sample_payload(7);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &payload,
                payload_crc32c: directkv_sys::crc32c_hw(&payload),
                hlc_ts: 777,
            }])
            .unwrap();
        }
        write_v1_snapshot(&cfg, &[(key, 0, payload.len() as u32)]);
        write_v1_delete_log(&cfg, key, 2);
        let tier = NvmeTier::open(cfg).unwrap();
        let (_, last_hlc, tomb) = tier
            .recovered_key_states()
            .into_iter()
            .find(|(k, _, _)| *k == key)
            .expect("deleted key state recovered");
        assert_eq!(last_hlc, 777);
        assert_eq!(tomb, Some(777));
        assert_eq!(
            tier.write_batch(&[NvmeBatchItem {
                key,
                payload: &payload,
                payload_crc32c: directkv_sys::crc32c_hw(&payload),
                hlc_ts: 700,
            }])
            .unwrap(),
            0,
            "stale put below recovered tombstone HLC must be rejected"
        );
    }

    #[test]
    fn v1_legacy_delete_corrupt_matching_slot_fails_closed() {
        for case in ["magic", "payload_len", "hlc"] {
            let (dir, _guard) = unique_dir("v1-delete-corrupt");
            let path = dir.join("node.slab");
            let cfg = small_cfg(path.clone(), 4, 0);
            let key = BlockKey::new(0x61, 0x72);
            let payload = sample_payload(8);
            {
                let tier = NvmeTier::open(cfg.clone()).unwrap();
                tier.write_batch(&[batch_item(key, &payload, 777)]).unwrap();
            }
            write_v1_snapshot(&cfg, &[(key, 0, payload.len() as u32)]);
            write_v1_delete_log(&cfg, key, 2);
            {
                use std::io::{Seek, SeekFrom, Write};
                let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                let (offset, bytes): (u64, Vec<u8>) = match case {
                    "magic" => (0, vec![0u8; 64]),
                    "payload_len" => (4, (payload.len() as u32 + 1).to_le_bytes().to_vec()),
                    _ => (32, u64::MAX.to_le_bytes().to_vec()),
                };
                f.seek(SeekFrom::Start(offset)).unwrap();
                f.write_all(&bytes).unwrap();
                f.sync_all().unwrap();
            }
            let err = NvmeTier::open(cfg)
                .err()
                .unwrap_or_else(|| panic!("{case}: corrupt legacy delete slot must fail closed"));
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{case}");
        }

        // Genuine slot reuse (a valid header holding a different key) still
        // opens cleanly and skips the legacy delete HLC recovery.
        let (dir, _guard) = unique_dir("v1-delete-reuse");
        let path = dir.join("node.slab");
        let cfg = small_cfg(path.clone(), 4, 0);
        let old_key = BlockKey::new(0x63, 0x74);
        let new_key = BlockKey::new(0x65, 0x76);
        let new_payload = sample_payload(9);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[batch_item(new_key, &new_payload, 888)])
                .unwrap();
        }
        write_v1_snapshot(&cfg, &[(old_key, 0, new_payload.len() as u32)]);
        let mut log = Vec::new();
        for (seq, key, len, del) in [
            (2u64, old_key, 0u32, 1u32),
            (3, new_key, new_payload.len() as u32, 0),
        ] {
            let mut rec = Vec::with_capacity(44);
            rec.extend_from_slice(&0x444B_564Cu32.to_le_bytes());
            rec.extend_from_slice(&seq.to_le_bytes());
            rec.extend_from_slice(&key.lo.to_le_bytes());
            rec.extend_from_slice(&key.hi.to_le_bytes());
            rec.extend_from_slice(&0u32.to_le_bytes());
            rec.extend_from_slice(&len.to_le_bytes());
            rec.extend_from_slice(&del.to_le_bytes());
            let crc = directkv_sys::crc32c_hw(&rec);
            rec.extend_from_slice(&crc.to_le_bytes());
            log.extend_from_slice(&rec);
        }
        std::fs::write(crate::index_log::log_path_for(&cfg.path), &log).unwrap();
        let tier = NvmeTier::open(cfg).expect("genuine slot reuse must still open cleanly");
        assert!(!tier.contains(old_key));
        assert!(tier.contains(new_key));
    }

    #[test]
    fn v1_legacy_delete_corrupt_foreign_or_crc_slot_fails_closed() {
        for case in [
            "key_lo",
            "key_hi",
            "payload_crc32c",
            "bridge_crc",
            "payload",
        ] {
            let (dir, _guard) = unique_dir("v1-delete-corrupt2");
            let path = dir.join("node.slab");
            let cfg = small_cfg(path.clone(), 4, 0);
            let key = BlockKey::new(0x61, 0x72);
            let payload = sample_payload(8);
            {
                let tier = NvmeTier::open(cfg.clone()).unwrap();
                tier.write_batch(&[batch_item(key, &payload, 777)]).unwrap();
            }
            write_v1_snapshot(&cfg, &[(key, 0, payload.len() as u32)]);
            write_v1_delete_log(&cfg, key, 2);
            {
                use std::io::{Read, Seek, SeekFrom, Write};
                let (offset, mask): (u64, u8) = match case {
                    "key_lo" => (8, 0x01),
                    "key_hi" => (16, 0x01),
                    "payload_crc32c" => (24, 0x01),
                    "bridge_crc" => (40, 0x01),
                    _ => (4096, 0x01),
                };
                let mut f = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&path)
                    .unwrap();
                f.seek(SeekFrom::Start(offset)).unwrap();
                let mut b = [0u8; 1];
                f.read_exact(&mut b).unwrap();
                f.seek(SeekFrom::Start(offset)).unwrap();
                f.write_all(&[b[0] ^ mask]).unwrap();
                f.sync_all().unwrap();
            }
            let err = NvmeTier::open(cfg)
                .err()
                .unwrap_or_else(|| panic!("{case}: corrupt legacy delete slot must fail closed"));
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{case}");
        }
    }

    #[test]
    fn v1_legacy_delete_reused_then_deleted_slot_reopen_and_foreign_fails_closed() {
        let a_key = BlockKey::new(0x31, 0x42);
        let b_key = BlockKey::new(0x53, 0x64);
        let foreign_key = BlockKey::new(0x95, 0x86);
        let a_payload = sample_payload(3);
        let b_payload = sample_payload(4);
        let foreign_payload = sample_payload(5);

        let write_sidecars = |cfg: &NvmeConfig| {
            let mut snap = Vec::new();
            snap.extend_from_slice(&0x444B_5653u32.to_le_bytes());
            snap.extend_from_slice(&1u32.to_le_bytes());
            snap.extend_from_slice(&1u64.to_le_bytes());
            snap.extend_from_slice(&1u32.to_le_bytes());
            snap.extend_from_slice(&a_key.lo.to_le_bytes());
            snap.extend_from_slice(&a_key.hi.to_le_bytes());
            snap.extend_from_slice(&0u32.to_le_bytes());
            snap.extend_from_slice(&(a_payload.len() as u32).to_le_bytes());
            let crc = directkv_sys::crc32c_hw(&snap);
            snap.extend_from_slice(&crc.to_le_bytes());
            let mut log = Vec::new();
            for (seq, key, len, del) in [
                (2u64, a_key, 0u32, 1u32),
                (3, b_key, b_payload.len() as u32, 0),
                (4, b_key, 0u32, 1u32),
            ] {
                let mut rec = Vec::with_capacity(44);
                rec.extend_from_slice(&0x444B_564Cu32.to_le_bytes());
                rec.extend_from_slice(&seq.to_le_bytes());
                rec.extend_from_slice(&key.lo.to_le_bytes());
                rec.extend_from_slice(&key.hi.to_le_bytes());
                rec.extend_from_slice(&0u32.to_le_bytes());
                rec.extend_from_slice(&len.to_le_bytes());
                rec.extend_from_slice(&del.to_le_bytes());
                let crc = directkv_sys::crc32c_hw(&rec);
                rec.extend_from_slice(&crc.to_le_bytes());
                log.extend_from_slice(&rec);
            }
            std::fs::write(crate::index_log::snapshot_path_for(&cfg.path), &snap).unwrap();
            std::fs::write(crate::index_log::log_path_for(&cfg.path), &log).unwrap();
        };

        // Disk slot 0 holds B's valid header: B occupied slot 0 during replay
        // and was then deleted, so both legacy deletes must open cleanly.
        let (dir, _guard) = unique_dir("v1-delete-reuse-deleted");
        let cfg = small_cfg(dir.join("node.slab"), 4, 0);
        {
            let tier = NvmeTier::open(cfg.clone()).unwrap();
            tier.write_batch(&[batch_item(b_key, &b_payload, 888)])
                .unwrap();
        }
        write_sidecars(&cfg);
        let tier = NvmeTier::open(cfg).expect("reused-then-deleted slot must open cleanly");
        assert!(!tier.contains(a_key));
        assert!(!tier.contains(b_key));
        let (_, last_hlc, tomb) = tier
            .recovered_key_states()
            .into_iter()
            .find(|(k, _, _)| *k == b_key)
            .expect("deleted reused-slot key state recovered");
        assert_eq!(
            last_hlc, 888,
            "B legacy delete must recover disk header HLC"
        );
        assert_eq!(tomb, Some(888));

        // A valid foreign header whose key never occupied slot 0 during replay
        // must still fail closed as corruption.
        let (dir2, _guard2) = unique_dir("v1-delete-foreign-valid");
        let cfg2 = small_cfg(dir2.join("node.slab"), 4, 0);
        {
            let tier = NvmeTier::open(cfg2.clone()).unwrap();
            tier.write_batch(&[batch_item(foreign_key, &foreign_payload, 999)])
                .unwrap();
        }
        write_sidecars(&cfg2);
        let err = NvmeTier::open(cfg2)
            .err()
            .expect("unknown foreign key in reused deleted slot must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
