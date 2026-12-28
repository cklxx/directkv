//! L2 Cold Tier: Raw Linux `io_uring` + `O_DIRECT` NVMe Slab Engine with End-to-End CRC Bridge.
//!
//! Uses 4096-byte page-aligned DMA slab buffers (`OwnedMemRegion::alloc_ddr`) and batched
//! `IORING_OP_READV` / `IORING_OP_WRITEV` syscalls directly against NVMe storage (`/data00`, `/data01`).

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
    fn delete(&self, key: BlockKey) -> io::Result<bool>;
    fn stats(&self) -> NvmeStats;
    fn contains(&self, key: BlockKey) -> bool;
}

impl NvmeBackend for NvmeTier {
    fn write_batch(&self, items: &[NvmeBatchItem<'_>]) -> io::Result<usize> {
        NvmeTier::write_batch(self, items)
    }
    fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>> {
        NvmeTier::read_one(self, key, out_buf)
    }
    fn delete(&self, key: BlockKey) -> io::Result<bool> {
        NvmeTier::delete(self, key)
    }
    fn stats(&self) -> NvmeStats {
        NvmeTier::stats(self)
    }
    fn contains(&self, key: BlockKey) -> bool {
        NvmeTier::contains(self, key)
    }
}

#[derive(Debug, Clone, Copy)]
struct NvmeIndexEntry {
    disk_slot: u32,
    payload_len: u32,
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
}

struct RingWorker {
    ring: IoUringEngine,
    dma_pool: OwnedMemRegion,
    batch_cap: usize,
    next_slot: usize,
    recovered_holes: Vec<usize>,
}

pub struct NvmeTier {
    config: NvmeConfig,
    fd: i32,
    is_direct: bool,
    slot_bytes: usize,
    worker: Mutex<RingWorker>,
    index: RwLock<HashMap<BlockKey, NvmeIndexEntry>>,
    slot_keys: Mutex<Vec<Option<BlockKey>>>,
    log: Mutex<IndexLog>,
    total_writes: AtomicU64,
    total_reads: AtomicU64,
    total_bytes_written: AtomicU64,
    total_bytes_read: AtomicU64,
    compact_errors: AtomicU64,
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

/// Apply an upsert to the reconstructed index and reverse slot map, evicting
/// the previous occupant of the reused slot (same logic as live writes).
fn apply_upsert(
    index: &mut HashMap<BlockKey, NvmeIndexEntry>,
    slot_keys: &mut [Option<BlockKey>],
    key: BlockKey,
    disk_slot: u32,
    payload_len: u32,
) {
    let slot = disk_slot as usize;
    if slot >= slot_keys.len() {
        return;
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
        },
    ) {
        if previous.disk_slot != disk_slot {
            slot_keys[previous.disk_slot as usize] = None;
        }
    }
}

impl NvmeTier {
    pub fn open(config: NvmeConfig) -> io::Result<Self> {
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
        if config.num_slots == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty NVMe ring",
            ));
        }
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
            validate(e.disk_slot, e.payload_len)?;
            apply_upsert(
                &mut index,
                &mut slot_keys,
                e.key,
                e.disk_slot,
                e.payload_len,
            );
        }
        for op in &replayed.ops {
            if op.delete {
                if let Some(entry) = index.remove(&op.key) {
                    let s = entry.disk_slot as usize;
                    if s < slot_keys.len() && slot_keys[s] == Some(op.key) {
                        slot_keys[s] = None;
                    }
                }
            } else {
                validate(op.disk_slot, op.payload_len)?;
                apply_upsert(
                    &mut index,
                    &mut slot_keys,
                    op.key,
                    op.disk_slot,
                    op.payload_len,
                );
            }
        }

        let tail = slot_keys
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |i| i + 1);
        let recovered_holes = (0..tail)
            .rev()
            .filter(|&i| slot_keys[i].is_none())
            .collect();
        let next_slot = tail % config.num_slots;
        let (fd, is_direct) = IoUringEngine::open_direct_file(path_str, prealloc_bytes)?;
        let qd = config.queue_depth.clamp(8, 256);
        let batch_cap = (qd as usize).min(64);
        let ring = IoUringEngine::new(qd)?;
        let dma_pool = OwnedMemRegion::alloc_ddr(slot_bytes * batch_cap, config.numa_node, false)?;

        Ok(Self {
            log: Mutex::new(index_log),
            slot_keys: Mutex::new(slot_keys),
            config,
            fd,
            is_direct,
            slot_bytes,
            worker: Mutex::new(RingWorker {
                ring,
                dma_pool,
                batch_cap,
                next_slot,
                recovered_holes,
            }),
            index: RwLock::new(index),
            total_writes: AtomicU64::new(0),
            total_reads: AtomicU64::new(0),
            total_bytes_written: AtomicU64::new(0),
            total_bytes_read: AtomicU64::new(0),
            compact_errors: AtomicU64::new(0),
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
        }
    }

    #[inline]
    pub fn contains(&self, key: BlockKey) -> bool {
        self.index.read().contains_key(&key)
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
        let mut written = 0usize;

        while written < items.len() {
            let mut guard = self.worker.lock();
            let cap = guard.batch_cap.min(self.config.num_slots);
            // Finish the recovered free-list before starting a ring I/O batch.
            let count = if guard.recovered_holes.is_empty() {
                cap
            } else {
                cap.min(guard.recovered_holes.len())
            };
            let chunk = &items[written..items.len().min(written + count)];
            let mut reqs = Vec::with_capacity(chunk.len());
            let mut assigned = Vec::with_capacity(chunk.len());

            for (i, item) in chunk.iter().enumerate() {
                if item.payload.len() > self.config.max_payload_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "nvme payload too large",
                    ));
                }
                let disk_slot = guard.recovered_holes.pop().unwrap_or_else(|| {
                    let slot = guard.next_slot;
                    guard.next_slot = (slot + 1) % self.config.num_slots;
                    slot
                });
                let buf_ptr = unsafe { guard.dma_pool.as_mut_ptr().add(i * self.slot_bytes) };

                // Fused copy payload into page-aligned DMA buffer + verify CRC bridge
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
                // Bridge 4KB page sub-CRCs to preserve exact end-to-end CRC continuity onto NVMe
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
                reqs.push(DkvIoReq {
                    user_data: i as u64,
                    fd: self.fd,
                    len: io_len as u32,
                    offset: (disk_slot as u64) * (self.slot_bytes as u64),
                    buf: buf_ptr as *mut c_void,
                    is_write: 1,
                    pad: [0; 7],
                });
                assigned.push((
                    disk_slot,
                    item.key,
                    item.payload.len() as u32,
                    crc,
                    item.hlc_ts,
                    io_len,
                ));
            }

            let mut cqes = vec![DkvIoCqe::default(); reqs.len()];
            let done = guard
                .ring
                .submit_and_wait(&reqs, &mut cqes, reqs.len() as u32)?;
            if done < reqs.len() {
                return Err(io::Error::other("short io_uring write completion"));
            }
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

            // Data writes are durably complete: persist index records BEFORE
            // publishing them in memory, so a crash can never expose an
            // unlogged slot or lose a committed key.
            let mut records: Vec<IndexRecord> = assigned
                .iter()
                .map(|(disk_slot, key, plen, _crc, _hlc_ts, _io_len)| {
                    IndexRecord::upsert(0, *key, *disk_slot as u32, *plen)
                })
                .collect();

            // The log mutex orders slab writes, WAL sync, publication and snapshots
            // against every other mutation, including tombstones.
            log.append_batch(&mut records)?;
            let mut idx_map = self.index.write();
            let mut slot_keys = self.slot_keys.lock();
            for (i, rec) in records.iter().enumerate() {
                let io_len = assigned[i].5;
                apply_upsert(
                    &mut idx_map,
                    &mut slot_keys,
                    rec.key,
                    rec.disk_slot,
                    rec.payload_len,
                );
                written += 1;
                self.total_writes.fetch_add(1, Ordering::Relaxed);
                self.total_bytes_written
                    .fetch_add(io_len as u64, Ordering::Relaxed);
            }
            drop(slot_keys);
            drop(guard);
            if log.should_compact() {
                let snap: Vec<SnapshotEntry> = idx_map
                    .iter()
                    .map(|(k, e)| SnapshotEntry {
                        key: *k,
                        disk_slot: e.disk_slot,
                        payload_len: e.payload_len,
                    })
                    .collect();
                drop(idx_map);
                // Batch is already durably committed in WAL and published in memory:
                // isolate compaction failures so we never report Err for a committed write.
                if log.compact(&snap).is_err() {
                    self.compact_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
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
        let done = guard.ring.submit_and_wait(&req, &mut cqe, 1)?;
        if done == 1 {
            validate_cqe_user_data(&cqe[0], req.len())?;
        }
        if done != 1 || cqe[0].res < 0 {
            let err = if done == 1 { -cqe[0].res } else { libc::EIO };
            return Err(io::Error::from_raw_os_error(err));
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

        let hdr = unsafe { *(buf_ptr as *const DiskSlotHeader) };
        if hdr.magic != NVME_SLOT_MAGIC || hdr.key_lo != key.lo || hdr.key_hi != key.hi {
            return Ok(None);
        }
        let plen = hdr.payload_len as usize;
        if plen > self.config.max_payload_len || DISK_HEADER_OFFSET + plen > io_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "NVMe payload_len {} exceeds bounds (max={}, io_len={})",
                    plen, self.config.max_payload_len, io_len
                ),
            ));
        }
        out_buf.resize(plen, 0);
        let src_ptr = unsafe { buf_ptr.add(DISK_HEADER_OFFSET) };
        let computed_crc = unsafe { memcpy_crc32c_raw(out_buf.as_mut_ptr(), src_ptr, plen, false) };
        if computed_crc != hdr.payload_crc32c || computed_crc != hdr.bridge_whole_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "NVMe CRC32C corruption detected: expected {:#x}, got {:#x}",
                    hdr.payload_crc32c, computed_crc
                ),
            ));
        }

        self.total_reads.fetch_add(1, Ordering::Relaxed);
        self.total_bytes_read
            .fetch_add(io_len as u64, Ordering::Relaxed);
        Ok(Some((computed_crc, hdr.hlc_ts)))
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
            let done = guard
                .ring
                .submit_and_wait(&reqs, &mut cqes, reqs.len() as u32)?;
            if done != reqs.len() {
                return Err(io::Error::other(format!(
                    "short io_uring read completion: expected {}, got {}",
                    reqs.len(),
                    done
                )));
            }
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
                let hdr = unsafe { *(buf_ptr as *const DiskSlotHeader) };
                if hdr.magic == NVME_SLOT_MAGIC && hdr.key_lo == key.lo && hdr.key_hi == key.hi {
                    let plen = hdr.payload_len as usize;
                    if plen > self.config.max_payload_len || DISK_HEADER_OFFSET + plen > io_len {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "NVMe batch payload_len {} exceeds bounds (max={}, io_len={})",
                                plen, self.config.max_payload_len, io_len
                            ),
                        ));
                    }
                    if scratch.len() < plen {
                        scratch.resize(plen, 0);
                    }
                    let src_ptr = unsafe { buf_ptr.add(DISK_HEADER_OFFSET) };
                    let crc =
                        unsafe { memcpy_crc32c_raw(scratch.as_mut_ptr(), src_ptr, plen, false) };
                    if crc != hdr.payload_crc32c || crc != hdr.bridge_whole_crc {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "NVMe batch CRC32C mismatch: payload={:#x}, bridge={:#x}, got={:#x}",
                                hdr.payload_crc32c, hdr.bridge_whole_crc, crc
                            ),
                        ));
                    }
                    verified_count += 1;
                    xor_crcs ^= crc as u64;
                }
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
            let done = guard
                .ring
                .submit_and_wait(&reqs, &mut cqes, reqs.len() as u32)?;
            if done != reqs.len() {
                return Err(io::Error::other(format!(
                    "short io_uring read completion: expected {}, got {}",
                    reqs.len(),
                    done
                )));
            }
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
                let hdr = unsafe { *(buf_ptr as *const DiskSlotHeader) };
                if hdr.magic == NVME_SLOT_MAGIC && hdr.key_lo == key.lo && hdr.key_hi == key.hi {
                    let plen = hdr.payload_len as usize;
                    if plen > self.config.max_payload_len || DISK_HEADER_OFFSET + plen > io_len {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "NVMe batch payload_len {} exceeds bounds (max={}, io_len={})",
                                plen, self.config.max_payload_len, io_len
                            ),
                        ));
                    }
                    let mut out = vec![0u8; plen];
                    let src_ptr = unsafe { buf_ptr.add(DISK_HEADER_OFFSET) };
                    let crc = unsafe { memcpy_crc32c_raw(out.as_mut_ptr(), src_ptr, plen, false) };
                    if crc != hdr.payload_crc32c || crc != hdr.bridge_whole_crc {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "NVMe batch CRC32C mismatch: payload={:#x}, bridge={:#x}, got={:#x}",
                                hdr.payload_crc32c, hdr.bridge_whole_crc, crc
                            ),
                        ));
                    }
                    results[orig_idx] = Some((out, crc));
                }
                self.total_reads.fetch_add(1, Ordering::Relaxed);
                self.total_bytes_read
                    .fetch_add(io_len as u64, Ordering::Relaxed);
            }
        }
        Ok(results)
    }

    /// Persist a deletion tombstone to the index log before removing the key
    /// from the in-memory maps, so a restart does not resurrect the block.
    pub fn delete(&self, key: BlockKey) -> io::Result<bool> {
        let mut log = self.log.lock();
        if log.is_poisoned() {
            return Err(io::Error::other(
                "index log poisoned after prior I/O failure",
            ));
        }
        // Consistent lock order: log -> worker -> index -> slot_keys.
        let _worker_guard = self.worker.lock();
        let entry = match self.index.read().get(&key).copied() {
            Some(e) => e,
            None => return Ok(false),
        };
        let mut rec = IndexRecord::delete(0, key);
        log.append_batch(std::slice::from_mut(&mut rec))?;
        self.index.write().remove(&key);
        let mut slot_keys = self.slot_keys.lock();
        let slot = entry.disk_slot as usize;
        if slot < slot_keys.len() && slot_keys[slot] == Some(key) {
            slot_keys[slot] = None;
        }
        Ok(true)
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
            tier.delete(k0)
                .expect_err("poisoned tier must reject subsequent delete on existing key");
            tier.delete(k2)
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
            .delete(key)
            .expect_err("WAL tombstone I/O error must propagate through NvmeStripedTier::delete");
        assert!(striped.tier(owner).is_poisoned());
        assert!(
            striped.contains(key),
            "key must remain indexed when WAL tombstone failed"
        );
    }
}
