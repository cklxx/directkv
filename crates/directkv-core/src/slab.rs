//! Lock-Free Associative Directory + Bookend-Seqlock DDR Slab Arena (1-Hop RDMA Native).
//!
//! Memory layout inside a single contiguous NUMA-pinned Hugepage / POSIX SHM / IB MR region:
//! ```text
//! [0 .. 4096)                 : ArenaSuperblock (geometry + atomic stats + clock hand)
//! [dir_offset .. data_offset) : DirBucket[num_buckets] (8-way x 64B = 512B per bucket)
//! [data_offset .. total_len)  : DataSlot[num_slots]    (4096B-aligned: 64B Header + Payload + 64B Trailer)
//! ```
//!
//! **1-Hop One-Sided RDMA Read Safety Proof**:
//! Writers acquire a striped bucket mutex (never blocking readers!), set BOTH
//! `slot.header.ver_begin = 2k+1` and `slot.trailer.ver_end = 2k+1` followed by a `Release`
//! fence BEFORE modifying any payload byte, then write payload + salted CRC32C, then publish
//! `trailer.ver_end = 2k+2` and `header.ver_begin = 2k+2` (`Release`).
//! A one-sided RDMA/SHM reader copies `[Header | Payload | Trailer]` with zero locks and zero
//! server CPU cycles, then verifies:
//!   1) `ver_b == ver_e` && `ver_b != 0` && `(ver_b & 1) == 0`
//!   2) `header.key == key && trailer.key == key`
//!   3) `crc32c(payload) == header.payload_crc32c`
//!   4) `SaltedSlotCrc(key, ver_b, hlc_ts, payload_crc, payload_len) == header.salted_crc32c`
//!      Even under completely reordered PCIe/RDMA DMA bursts, a torn read is
//!      detected with 100% certainty.

use std::io;
use std::mem::{align_of, size_of};
use std::ptr;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use directkv_sys::{crc32c_hw, OwnedMemRegion};
use parking_lot::Mutex;

use crate::crc::SaltedSlotCrc;
use crate::key::BlockKey;
use crate::protocol::MAX_DP_PAYLOAD;

pub const ARENA_MAGIC: u64 = 0x444B_565F_534C_4142; // "DKV_SLAB"
pub const SLOT_MAGIC: u32 = 0x444B_5653; // "DKVS"
pub const ASSOC_WAYS: usize = 8;
pub const DIR_FLAG_VALID: u32 = 1 << 0;

const LOCK_STRIPES: usize = 256;
const SEQLOCK_SPIN_LIMIT: usize = 32;
const READ_RETRY_ATTEMPTS: usize = 4;

/// Pure byte-wise fallback used ONLY when a slot payload region is not
/// aligned/capacity-compatible for uniform 8-byte word accesses. It is never
/// mixed with word accesses on the same live slot because alignment and slot
/// capacity are fixed per slot.
///
/// # Safety
/// `dst` must be valid for writes of `src.len()` bytes for the duration of
/// the call and must not overlap `src`.
unsafe fn atomic_store_bytes_u8(dst: *mut u8, src: &[u8]) {
    for (i, &b) in src.iter().enumerate() {
        (*(dst.add(i) as *const AtomicU8)).store(b, Ordering::Relaxed);
    }
}

/// Pure byte-wise fallback load matching [`atomic_store_bytes_u8`].
///
/// # Safety
/// `src` must be valid for reads of `dst.len()` bytes for the duration of the
/// call.
unsafe fn atomic_load_bytes_u8(src: *const u8, dst: &mut [u8]) {
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = (*(src.add(i) as *const AtomicU8)).load(Ordering::Relaxed);
    }
}

/// True when the payload region can use uniform `AtomicU64` word accesses for
/// `len` bytes: base must be 8-byte aligned, `capacity` must be a multiple of
/// 8 (so every word write stays inside the slot), and the rounded-up length
/// must fit. Once true for a slot, every payload length uses `AtomicU64`
/// words; widths are never mixed on the same byte address.
#[inline]
fn payload_uses_u64_words(base: *const u8, capacity: usize, len: usize) -> bool {
    let align = align_of::<AtomicU64>();
    let rounded = len.checked_add(align - 1).map(|v| v & !(align - 1));
    (base as usize).is_multiple_of(align)
        && capacity.is_multiple_of(align)
        && rounded.is_some_and(|r| r <= capacity)
}

/// Copy `src` into the live seqlock payload region using relaxed atomic
/// stores so concurrent lock-free readers never race non-atomically on shared
/// memory. For aligned slab payloads every store/load is uniformly 8-byte
/// wide across `round_up(len, 8)` bytes (the final partial word is packed
/// with zero-padded tail bytes in a local `u64`), eliminating mixed-size
/// atomic UB when alternating payload lengths address the same slot bytes.
///
/// # Safety
/// `dst` must be valid for writes of at least `round_up(src.len(), 8)` bytes
/// (bounded by `capacity`) and must not overlap `src`.
unsafe fn atomic_store_bytes(dst: *mut u8, capacity: usize, src: &[u8]) {
    let len = src.len();
    if !payload_uses_u64_words(dst as *const u8, capacity, len) {
        atomic_store_bytes_u8(dst, src);
        return;
    }
    let mut off = 0usize;
    while off + size_of::<AtomicU64>() <= len {
        let word = ptr::read_unaligned(src.as_ptr().add(off) as *const u64);
        (*(dst.add(off) as *const AtomicU64)).store(word, Ordering::Relaxed);
        off += 8;
    }
    if off < len {
        // Zero-padded tail word: bytes past `len` remain deterministic and
        // are still accessed as part of the same uniform AtomicU64 word.
        let mut tail = [0u8; size_of::<u64>()];
        tail[..len - off].copy_from_slice(&src[off..len]);
        let word = u64::from_ne_bytes(tail);
        (*(dst.add(off) as *const AtomicU64)).store(word, Ordering::Relaxed);
    }
}

/// Load from a live seqlock payload region into the private `dst` buffer using
/// relaxed atomic loads. Mirrors [`atomic_store_bytes`] so every byte in an
/// aligned live slot is always accessed with identical `AtomicU64` width.
///
/// # Safety
/// `src` must be valid for reads of at least `round_up(dst.len(), 8)` bytes
/// (bounded by `capacity`) for the duration of the call.
unsafe fn atomic_load_bytes(src: *const u8, capacity: usize, dst: &mut [u8]) {
    let len = dst.len();
    if !payload_uses_u64_words(src, capacity, len) {
        atomic_load_bytes_u8(src, dst);
        return;
    }
    let dst_ptr = dst.as_mut_ptr();
    let mut off = 0usize;
    while off + size_of::<AtomicU64>() <= len {
        let word = (*(src.add(off) as *const AtomicU64)).load(Ordering::Relaxed);
        ptr::write_unaligned(dst_ptr.add(off) as *mut u64, word);
        off += 8;
    }
    if off < len {
        let word = (*(src.add(off) as *const AtomicU64)).load(Ordering::Relaxed);
        let bytes = word.to_ne_bytes();
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr.add(off), len - off);
    }
}

#[inline]
pub const fn checked_align_up(v: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    match v.checked_add(align - 1) {
        Some(x) => Some(x & !(align - 1)),
        None => None,
    }
}

#[inline]
pub const fn align_up(v: usize, align: usize) -> usize {
    match checked_align_up(v, align) {
        Some(x) => x,
        None => panic!("align_up overflow"),
    }
}

#[derive(Debug, Clone)]
pub struct SlabConfig {
    pub node_id: u32,
    pub num_slots: usize,
    pub max_payload_len: usize,
    pub subchunk_size: usize,
    pub numa_node: Option<i32>,
    pub try_mlock: bool,
    /// When Some("/dkv_node_..."), creates a POSIX shared-memory RDMA MR arena accessible
    /// cross-process for true zero-syscall 1-sided RDMA reads.
    pub shm_name: Option<String>,
}

impl SlabConfig {
    pub fn num_buckets(&self) -> usize {
        self.checked_num_buckets()
            .expect("invalid slab configuration geometry")
    }

    fn checked_num_buckets(&self) -> Option<usize> {
        // Target load factor <= 0.25 per way (8 ways => ~2x slots / 8 buckets, rounded up to power of 2)
        let min_buckets = self
            .num_slots
            .checked_mul(2)?
            .checked_div(ASSOC_WAYS)?
            .max(64);
        min_buckets.checked_next_power_of_two()
    }

    pub fn slot_stride(&self) -> usize {
        self.checked_slot_stride()
            .expect("invalid slab configuration geometry")
    }

    fn checked_slot_stride(&self) -> Option<usize> {
        // 64B header + payload + 64B trailer, aligned to 4096B for NVMe O_DIRECT & DMA optimality
        let raw = size_of::<SlotHeader>()
            .checked_add(self.max_payload_len)?
            .checked_add(size_of::<SlotTrailer>())?;
        checked_align_up(raw, 4096)
    }

    pub fn dir_offset(&self) -> usize {
        4096
    }

    pub fn data_offset(&self) -> usize {
        self.checked_data_offset()
            .expect("invalid slab configuration geometry")
    }

    fn checked_data_offset(&self) -> Option<usize> {
        let dir_bytes = self
            .checked_num_buckets()?
            .checked_mul(size_of::<DirBucket>())?;
        checked_align_up(self.dir_offset().checked_add(dir_bytes)?, 4096)
    }

    pub fn total_arena_bytes(&self) -> usize {
        self.checked_total_arena_bytes()
            .expect("invalid slab configuration geometry")
    }

    fn checked_total_arena_bytes(&self) -> Option<usize> {
        let data_end = self
            .checked_data_offset()?
            .checked_add(self.num_slots.checked_mul(self.checked_slot_stride()?)?)?;
        checked_align_up(data_end, 4096)
    }

    fn validate(&self) -> io::Result<()> {
        if self.num_slots == 0
            || self.subchunk_size == 0
            || self.num_slots > u32::MAX as usize
            || self.max_payload_len > MAX_DP_PAYLOAD
            || self.subchunk_size > u32::MAX as usize
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid slab geometry: zero size or exceeds u32 range",
            ));
        }
        let num_buckets = self.checked_num_buckets().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "slab bucket count overflow")
        })?;
        if num_buckets > u32::MAX as usize || !num_buckets.is_power_of_two() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "slab bucket count must be a power of two within u32",
            ));
        }
        let slot_stride = self.checked_slot_stride().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "slab slot stride overflow")
        })?;
        if slot_stride < size_of::<SlotHeader>() + size_of::<SlotTrailer>()
            || slot_stride > u32::MAX as usize
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "slab slot stride out of range",
            ));
        }
        if self.checked_data_offset().is_none() || self.checked_total_arena_bytes().is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "slab arena geometry overflow",
            ));
        }
        Ok(())
    }
}

#[repr(C, align(64))]
pub struct ArenaSuperblock {
    pub magic: u64,
    pub version: u32,
    pub node_id: u32,
    pub arena_id: u64,
    pub epoch: AtomicU64,
    pub num_buckets: u32,
    pub assoc_ways: u32,
    pub num_slots: u32,
    pub slot_stride: u32,
    pub max_payload_len: u32,
    pub subchunk_size: u32,
    pub dir_offset: u64,
    pub data_offset: u64,
    pub total_len: u64,
    pub clock_hand: AtomicU64,
    pub total_puts: AtomicU64,
    pub total_evictions: AtomicU64,
}

#[repr(C, align(64))]
pub struct DirEntry {
    pub ver_begin: AtomicU64,
    pub key_lo: AtomicU64,
    pub key_hi: AtomicU64,
    pub slot_idx: AtomicU32,
    pub payload_len: AtomicU32,
    pub payload_crc32c: AtomicU32,
    pub hlc_epoch: AtomicU32,
    pub slot_gen: AtomicU64,
    pub access_bit: AtomicU32,
    pub flags: AtomicU32,
    pub ver_end: AtomicU64,
}

const _: () = assert!(size_of::<DirEntry>() == 64);

#[repr(C, align(64))]
pub struct DirBucket {
    pub ways: [DirEntry; ASSOC_WAYS],
}

const _: () = assert!(size_of::<DirBucket>() == 512);

#[repr(C, align(64))]
pub struct SlotHeader {
    pub magic: AtomicU32,
    pub flags: AtomicU32,
    pub ver_begin: AtomicU64,
    pub key_lo: AtomicU64,
    pub key_hi: AtomicU64,
    pub payload_len: AtomicU32,
    pub payload_crc32c: AtomicU32,
    pub salted_crc32c: AtomicU32,
    pub subchunk_size: AtomicU32,
    pub hlc_ts: AtomicU64,
    pub bridge_digest: AtomicU64,
}

const _: () = assert!(size_of::<SlotHeader>() == 64);

#[repr(C, align(64))]
pub struct SlotTrailer {
    pub ver_end: AtomicU64,
    pub key_lo: AtomicU64,
    pub key_hi: AtomicU64,
    pub payload_crc32c: AtomicU32,
    pub salted_crc32c: AtomicU32,
    pub subchunk_count: AtomicU32,
    pub bridge_digest: AtomicU32,
    pub pad: [AtomicU64; 3],
}

const _: () = assert!(size_of::<SlotTrailer>() == 64);

#[derive(Debug, Clone)]
pub struct EvictedBlock {
    pub key: BlockKey,
    pub payload: Vec<u8>,
    pub payload_crc32c: u32,
    pub hlc_ts: u64,
    pub write_seq: u64,
}

#[derive(Debug, Clone)]
pub struct SlabPutResult {
    pub slot_idx: u32,
    pub slot_gen: u64,
    pub payload_crc32c: u32,
    pub salted_crc32c: u32,
    pub evicted: Vec<EvictedBlock>,
    /// False when the write was ignored because an equal/newer `hlc_ts` already existed.
    pub applied: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabReadOutcome {
    HitPrimaryDirect {
        slot_idx: u32,
        slot_gen: u64,
        len: usize,
        crc32c: u32,
        hlc_ts: u64,
    },
    HitAssociativeDir {
        slot_idx: u32,
        slot_gen: u64,
        len: usize,
        crc32c: u32,
        hlc_ts: u64,
    },
    Miss,
    RetryRace,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SlabStatsSnapshot {
    pub num_slots: usize,
    pub slot_stride: usize,
    pub total_bytes: usize,
    pub is_hugepage: bool,
    pub is_locked: bool,
    pub total_puts: u64,
    pub total_evictions: u64,
}

/// Server-owned NUMA/Hugepage/RDMA-registered DDR Slab Arena.
pub struct SlabArena {
    region: OwnedMemRegion,
    pub config: SlabConfig,
    num_buckets: usize,
    slot_stride: usize,
    dir_offset: usize,
    data_offset: usize,
    /// Per-slot reverse ownership `(bucket_idx, way_idx)` + clock bit for O(1) eviction cleanup.
    slot_owners: Vec<Mutex<SlotOwner>>,
    /// Striped locks for concurrent writers; readers are 100% lock-free!
    bucket_locks: Vec<Mutex<()>>,
    /// Approximate count of currently occupied DataSlots for fast non-evicting hints.
    occupied_slots: AtomicUsize,
    /// Deterministic local rkey (or real IB rkey when HCA is registered).
    pub rkey: u32,
}

#[derive(Default)]
struct SlotOwner {
    occupied: bool,
    key: BlockKey,
    bucket_idx: usize,
    way_idx: usize,
    clock_ref: bool,
}

unsafe impl Send for SlabArena {}
unsafe impl Sync for SlabArena {}

fn generate_arena_id() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let pid = std::process::id() as u64;
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let raw = nanos
        ^ pid.rotate_left(32)
        ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ 0xA5A5_5A5A_5A5A_5A5A;
    if raw == 0 {
        1
    } else {
        raw
    }
}

#[derive(Clone, Copy)]
struct PutOpts {
    capture_evicted: bool,
    allow_evict: bool,
    write_seq: u64,
}

impl PutOpts {
    fn new(write_seq: u64, capture_evicted: bool, allow_evict: bool) -> Self {
        Self {
            capture_evicted,
            allow_evict,
            write_seq,
        }
    }
}

impl SlabArena {
    pub fn create(config: SlabConfig) -> io::Result<Self> {
        config.validate()?;
        let num_buckets = config.num_buckets();
        let slot_stride = config.slot_stride();
        let dir_offset = config.dir_offset();
        let data_offset = config.data_offset();
        let total_len = config.total_arena_bytes();
        let arena_id = generate_arena_id();

        let region = match &config.shm_name {
            Some(name) => {
                OwnedMemRegion::create_shm(name, total_len, config.numa_node, config.try_mlock)?
            }
            None => OwnedMemRegion::alloc_ddr(total_len, config.numa_node, config.try_mlock)?,
        };
        if region.len() < total_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "allocated slab region smaller than requested geometry",
            ));
        }

        // Initialize ArenaSuperblock at offset 0
        unsafe {
            let sb = &mut *(region.as_mut_ptr() as *mut ArenaSuperblock);
            sb.magic = ARENA_MAGIC;
            sb.version = 1;
            sb.node_id = config.node_id;
            sb.arena_id = arena_id;
            sb.epoch = AtomicU64::new(1);
            sb.num_buckets = num_buckets as u32;
            sb.assoc_ways = ASSOC_WAYS as u32;
            sb.num_slots = config.num_slots as u32;
            sb.slot_stride = slot_stride as u32;
            sb.max_payload_len = config.max_payload_len as u32;
            sb.subchunk_size = config.subchunk_size as u32;
            sb.dir_offset = dir_offset as u64;
            sb.data_offset = data_offset as u64;
            sb.total_len = total_len as u64;
            sb.clock_hand = AtomicU64::new(0);
            sb.total_puts = AtomicU64::new(0);
            sb.total_evictions = AtomicU64::new(0);
        }

        let mut slot_owners = Vec::with_capacity(config.num_slots);
        for _ in 0..config.num_slots {
            slot_owners.push(Mutex::new(SlotOwner::default()));
        }
        let mut bucket_locks = Vec::with_capacity(LOCK_STRIPES);
        for _ in 0..LOCK_STRIPES {
            bucket_locks.push(Mutex::new(()));
        }

        let rkey = crc32c_hw(&config.node_id.to_le_bytes()) ^ 0x5244_4D41;

        Ok(Self {
            region,
            config,
            num_buckets,
            slot_stride,
            dir_offset,
            data_offset,
            slot_owners,
            bucket_locks,
            occupied_slots: AtomicUsize::new(0),
            rkey,
        })
    }

    #[inline]
    pub fn base_mut_ptr(&self) -> *mut u8 {
        self.region.as_mut_ptr()
    }

    #[inline]
    pub fn total_len(&self) -> usize {
        self.region.len()
    }

    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.superblock().arena_id
    }

    #[inline]
    pub fn num_buckets(&self) -> usize {
        self.num_buckets
    }

    #[inline]
    pub fn num_slots(&self) -> usize {
        self.config.num_slots
    }

    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    #[inline]
    pub fn superblock(&self) -> &ArenaSuperblock {
        unsafe { &*(self.region.as_ptr() as *const ArenaSuperblock) }
    }

    #[inline]
    fn bucket_ptr(&self, bucket_idx: usize) -> *mut DirBucket {
        unsafe {
            self.region
                .as_mut_ptr()
                .add(self.dir_offset + bucket_idx * size_of::<DirBucket>())
                as *mut DirBucket
        }
    }

    #[inline]
    fn slot_base_ptr(&self, slot_idx: usize) -> *mut u8 {
        unsafe {
            self.region
                .as_mut_ptr()
                .add(self.data_offset + slot_idx * self.slot_stride)
        }
    }

    pub fn stats(&self) -> SlabStatsSnapshot {
        let sb = self.superblock();
        SlabStatsSnapshot {
            num_slots: self.config.num_slots,
            slot_stride: self.slot_stride,
            total_bytes: self.region.len(),
            is_hugepage: self.region.is_hugepage(),
            is_locked: self.region.is_locked(),
            total_puts: sb.total_puts.load(Ordering::Relaxed),
            total_evictions: sb.total_evictions.load(Ordering::Relaxed),
        }
    }

    /// Fast lock-free hint indicating whether `key` can likely be written
    /// without evicting any slot (either the arena has free slots or `key`
    /// already has a live directory entry for an in-place update).
    #[inline]
    pub fn can_put_without_eviction_hint(&self, key: BlockKey) -> bool {
        self.occupied_slots.load(Ordering::Relaxed) < self.config.num_slots
            || self.lookup_hint(key).is_some()
    }

    /// Attempt to insert or update a KV block without evicting any existing
    /// directory entry or slot. Returns `Ok(None)` without mutating the arena
    /// when an eviction would be required so callers can acquire eviction
    /// fences only on actual eviction paths.
    pub fn try_put_no_evict(
        &self,
        key: BlockKey,
        payload: &[u8],
        expected_crc: Option<u32>,
        hlc_ts: u64,
    ) -> io::Result<Option<SlabPutResult>> {
        self.put_inner(
            key,
            payload,
            expected_crc,
            hlc_ts,
            PutOpts::new(0, false, false),
        )
    }

    /// Like `try_put_no_evict` while tagging the slot with `write_seq` for
    /// exact equal-HLC eviction-victim supersede checks.
    pub fn try_put_no_evict_with_seq(
        &self,
        key: BlockKey,
        payload: &[u8],
        expected_crc: Option<u32>,
        hlc_ts: u64,
        write_seq: u64,
    ) -> io::Result<Option<SlabPutResult>> {
        self.put_inner(
            key,
            payload,
            expected_crc,
            hlc_ts,
            PutOpts::new(write_seq, false, false),
        )
    }

    /// Insert or update a KV block in DDR Slab Arena.
    /// Prefers deterministic `primary_slot = key.primary_slot(num_slots)` so fresh 1-hop RDMA
    /// readers hit in a SINGLE one-sided read without even consulting the directory!
    /// If `capture_evicted` is true and a cold block is evicted, returns it for NVMe L2 spill.
    pub fn put(
        &self,
        key: BlockKey,
        payload: &[u8],
        expected_crc: Option<u32>,
        hlc_ts: u64,
        capture_evicted: bool,
    ) -> io::Result<SlabPutResult> {
        self.put_inner(
            key,
            payload,
            expected_crc,
            hlc_ts,
            PutOpts::new(0, capture_evicted, true),
        )
        .map(|opt| opt.expect("eviction-enabled put always produces a result"))
    }

    /// Like `put` while tagging the slot with `write_seq`.
    pub fn put_with_seq(
        &self,
        key: BlockKey,
        payload: &[u8],
        expected_crc: Option<u32>,
        hlc_ts: u64,
        capture_evicted: bool,
        write_seq: u64,
    ) -> io::Result<SlabPutResult> {
        self.put_inner(
            key,
            payload,
            expected_crc,
            hlc_ts,
            PutOpts::new(write_seq, capture_evicted, true),
        )
        .map(|opt| opt.expect("eviction-enabled put always produces a result"))
    }

    fn put_inner(
        &self,
        key: BlockKey,
        payload: &[u8],
        expected_crc: Option<u32>,
        hlc_ts: u64,
        opts: PutOpts,
    ) -> io::Result<Option<SlabPutResult>> {
        if payload.len() > self.config.max_payload_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "payload {} exceeds max_payload_len {}",
                    payload.len(),
                    self.config.max_payload_len
                ),
            ));
        }

        // Compute CRC32C ONCE outside the bucket lock and validate ingress CRC
        // BEFORE taking any lock or evicting any slot: a rejected write must
        // neither overwrite an existing value nor discard a captured L1 victim.
        let computed_crc = crc32c_hw(payload);
        if let Some(expected) = expected_crc {
            if expected != computed_crc {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "CRC32C mismatch on ingress: expected {:#x}, got {:#x}",
                        expected, computed_crc
                    ),
                ));
            }
        }

        let bucket_idx = key.bucket_index(self.num_buckets);
        let _bguard = self.bucket_locks[bucket_idx & (LOCK_STRIPES - 1)].lock();

        // 1. Check if key already exists in this bucket, or find a free/victim way
        let bucket = unsafe { &*self.bucket_ptr(bucket_idx) };
        let mut existing_slot: Option<(usize, usize)> = None;
        let mut free_way: Option<usize> = None;

        for w in 0..ASSOC_WAYS {
            let e = &bucket.ways[w];
            if (e.flags.load(Ordering::Acquire) & DIR_FLAG_VALID) != 0 {
                if e.key_lo.load(Ordering::Relaxed) == key.lo
                    && e.key_hi.load(Ordering::Relaxed) == key.hi
                {
                    existing_slot = Some((w, e.slot_idx.load(Ordering::Relaxed) as usize));
                    break;
                }
            } else if free_way.is_none() {
                free_way = Some(w);
            }
        }

        // Last-writer-wins by full 64-bit HLC: ignore stale updates without
        // clobbering the newer value or discarding any captured victim.
        if let Some((w, s)) = existing_slot {
            if s >= self.config.num_slots {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "slab directory entry slot_idx {} exceeds num_slots {}",
                        s, self.config.num_slots
                    ),
                ));
            }
            let slot_ptr = self.slot_base_ptr(s);
            let header = unsafe { &*(slot_ptr as *const SlotHeader) };
            let magic = header.magic.load(Ordering::Acquire);
            let existing_hlc = header.hlc_ts.load(Ordering::Relaxed);
            if magic == SLOT_MAGIC && hlc_ts < existing_hlc {
                let trailer = unsafe {
                    &*(slot_ptr.add(self.slot_stride - size_of::<SlotTrailer>())
                        as *const SlotTrailer)
                };
                let entry = &bucket.ways[w];
                let salted = trailer.salted_crc32c.load(Ordering::Relaxed);
                return Ok(Some(SlabPutResult {
                    slot_idx: s as u32,
                    slot_gen: entry.slot_gen.load(Ordering::Relaxed),
                    payload_crc32c: entry.payload_crc32c.load(Ordering::Relaxed),
                    salted_crc32c: salted,
                    evicted: Vec::new(),
                    applied: false,
                }));
            }
        }

        let mut evicted_blocks = Vec::new();
        let (way_idx, slot_idx) = if let Some((w, s)) = existing_slot {
            (w, s)
        } else if !opts.allow_evict {
            let Some(fw) = free_way else {
                return Ok(None);
            };
            let primary = key.primary_slot(self.config.num_slots);
            let Some(chosen_slot) = self.acquire_free_slot_no_evict(primary, bucket_idx, fw, key)
            else {
                return Ok(None);
            };
            (fw, chosen_slot)
        } else {
            let (w, preacquired_slot) = match free_way {
                Some(fw) => (fw, None),
                None => {
                    // Pick victim way in this bucket (clock sweep across 8 ways)
                    let mut chosen = 0usize;
                    for candidate in 0..ASSOC_WAYS {
                        if bucket.ways[candidate].access_bit.swap(0, Ordering::Relaxed) == 0 {
                            chosen = candidate;
                            break;
                        }
                    }
                    let old_slot = bucket.ways[chosen].slot_idx.load(Ordering::Relaxed) as usize;
                    let old_key = BlockKey::new(
                        bucket.ways[chosen].key_lo.load(Ordering::Relaxed),
                        bucket.ways[chosen].key_hi.load(Ordering::Relaxed),
                    );
                    // Phase A: while still holding the bucket stripe, validate
                    // the bucket victim and snapshot it (read-only) BEFORE
                    // claiming any DataSlot. A WouldBlock / snapshot failure
                    // must leave the victim entry and slab slot fully intact.
                    let mut live_victim = false;
                    let mut pre_snapshot: Option<EvictedBlock> = None;
                    if old_slot < self.config.num_slots {
                        let own = self.slot_owners[old_slot].lock();
                        let owner_matches = own.occupied
                            && own.bucket_idx == bucket_idx
                            && own.way_idx == chosen
                            && own.key == old_key;
                        let entry = &bucket.ways[chosen];
                        let entry_matches = (entry.flags.load(Ordering::Relaxed) & DIR_FLAG_VALID)
                            != 0
                            && entry.key_lo.load(Ordering::Relaxed) == old_key.lo
                            && entry.key_hi.load(Ordering::Relaxed) == old_key.hi
                            && entry.slot_idx.load(Ordering::Relaxed) as usize == old_slot;
                        if entry_matches && owner_matches {
                            live_victim = true;
                            if opts.capture_evicted {
                                pre_snapshot =
                                    Some(self.snapshot_slot_locked(old_slot, old_key).ok_or_else(
                                        || {
                                            io::Error::new(
                                                io::ErrorKind::InvalidData,
                                                "failed to snapshot slab bucket eviction victim",
                                            )
                                        },
                                    )?);
                            }
                        }
                    }

                    // Phase B: claim/acquire the new DataSlot first. If this
                    // fails (e.g. WouldBlock on a contended foreign stripe),
                    // the bucket victim above has not been cleared or
                    // invalidated yet.
                    let primary = key.primary_slot(self.config.num_slots);
                    let (chosen_slot, ev) =
                        self.acquire_slot(primary, bucket_idx, chosen, key, opts.capture_evicted)?;
                    if let Some(ev_blk) = ev {
                        evicted_blocks.push(ev_blk);
                    }

                    // Phase C: release the old bucket victim only after a
                    // DataSlot is guaranteed. When `acquire_slot` picked the
                    // same slot it already snapshot/cleared/claimed it once.
                    if chosen_slot != old_slot {
                        if live_victim {
                            let mut own = self.slot_owners[old_slot].lock();
                            let owner_matches = own.occupied
                                && own.bucket_idx == bucket_idx
                                && own.way_idx == chosen
                                && own.key == old_key;
                            if owner_matches {
                                if let Some(ev_blk) = pre_snapshot.take() {
                                    evicted_blocks.push(ev_blk);
                                }
                                self.clear_slot_locked(old_slot);
                                own.occupied = false;
                                self.occupied_slots.fetch_sub(1, Ordering::Relaxed);
                            }
                        }
                        Self::invalidate_dir_entry(&bucket.ways[chosen]);
                    } else {
                        // Slot was reused in place by acquire_slot; drop the
                        // duplicate read-only snapshot and invalidate the way.
                        drop(pre_snapshot);
                        Self::invalidate_dir_entry(&bucket.ways[chosen]);
                    }
                    (chosen, Some(chosen_slot))
                }
            };

            let slot_idx = match preacquired_slot {
                Some(s) => s,
                None => {
                    // Pick target DataSlot: strongly prefer deterministic `primary_slot` for 1-hop direct RDMA!
                    let primary = key.primary_slot(self.config.num_slots);
                    let (chosen_slot, ev) =
                        self.acquire_slot(primary, bucket_idx, w, key, opts.capture_evicted)?;
                    if let Some(ev_blk) = ev {
                        evicted_blocks.push(ev_blk);
                    }
                    chosen_slot
                }
            };
            (w, slot_idx)
        };

        // 2. Write payload into chosen DataSlot using bookend seqlock protocol,
        //    reusing `computed_crc` computed outside the bucket lock.
        let slot_ptr = self.slot_base_ptr(slot_idx);
        let header = unsafe { &*(slot_ptr as *const SlotHeader) };
        let trailer = unsafe {
            &*(slot_ptr.add(self.slot_stride - size_of::<SlotTrailer>()) as *const SlotTrailer)
        };
        let dst_payload_ptr = unsafe { slot_ptr.add(size_of::<SlotHeader>()) };

        let prev_ver = header.ver_begin.load(Ordering::Relaxed);
        let odd_ver = (prev_ver & !1u64).wrapping_add(1);
        let even_ver = odd_ver.wrapping_add(1);

        // Mark BOTH bookends odd BEFORE mutating a single payload byte.
        header.ver_begin.store(odd_ver, Ordering::Relaxed);
        trailer.ver_end.store(odd_ver, Ordering::Relaxed);
        fence(Ordering::Release);

        // Copy payload with atomic stores into the live seqlock region.
        let payload_capacity =
            self.slot_stride - size_of::<SlotHeader>() - size_of::<SlotTrailer>();
        unsafe {
            atomic_store_bytes(dst_payload_ptr, payload_capacity, payload);
        }

        let salted_crc = SaltedSlotCrc::compute(key, even_ver, hlc_ts, computed_crc, payload.len());
        let subchunks = payload.len().div_ceil(self.config.subchunk_size).max(1);

        // Populate header + trailer metadata (atomics: lock-free readers race
        // only through atomic loads bracketed by the bookend seqlock).
        header.magic.store(SLOT_MAGIC, Ordering::Relaxed);
        header.flags.store(DIR_FLAG_VALID, Ordering::Relaxed);
        header.key_lo.store(key.lo, Ordering::Relaxed);
        header.key_hi.store(key.hi, Ordering::Relaxed);
        header
            .payload_len
            .store(payload.len() as u32, Ordering::Relaxed);
        header.payload_crc32c.store(computed_crc, Ordering::Relaxed);
        header.salted_crc32c.store(salted_crc, Ordering::Relaxed);
        header
            .subchunk_size
            .store(self.config.subchunk_size as u32, Ordering::Relaxed);
        header.hlc_ts.store(hlc_ts, Ordering::Relaxed);
        header
            .bridge_digest
            .store(salted_crc as u64, Ordering::Relaxed);

        trailer.key_lo.store(key.lo, Ordering::Relaxed);
        trailer.key_hi.store(key.hi, Ordering::Relaxed);
        trailer
            .payload_crc32c
            .store(computed_crc, Ordering::Relaxed);
        trailer.salted_crc32c.store(salted_crc, Ordering::Relaxed);
        trailer
            .subchunk_count
            .store(subchunks as u32, Ordering::Relaxed);
        trailer.bridge_digest.store(salted_crc, Ordering::Relaxed);
        trailer.pad[0].store(opts.write_seq, Ordering::Relaxed);

        // Publish slot atomically: Release stores order all preceding payload
        // and metadata writes before the even version becomes visible.
        trailer.ver_end.store(even_ver, Ordering::Release);
        header.ver_begin.store(even_ver, Ordering::Release);

        // 3. Publish DirEntry atomically with its own bookend seqlock
        let entry = &bucket.ways[way_idx];
        let d_prev = entry.ver_begin.load(Ordering::Relaxed);
        let d_odd = (d_prev & !1u64).wrapping_add(1);
        let d_even = d_odd.wrapping_add(1);

        entry.ver_begin.store(d_odd, Ordering::Relaxed);
        entry.ver_end.store(d_odd, Ordering::Relaxed);
        fence(Ordering::Release);

        entry.key_lo.store(key.lo, Ordering::Relaxed);
        entry.key_hi.store(key.hi, Ordering::Relaxed);
        entry.slot_idx.store(slot_idx as u32, Ordering::Relaxed);
        entry
            .payload_len
            .store(payload.len() as u32, Ordering::Relaxed);
        entry.payload_crc32c.store(computed_crc, Ordering::Relaxed);
        entry
            .hlc_epoch
            .store((hlc_ts & 0xFFFF_FFFF) as u32, Ordering::Relaxed);
        entry.slot_gen.store(even_ver, Ordering::Relaxed);
        entry.access_bit.store(1, Ordering::Relaxed);
        entry.flags.store(DIR_FLAG_VALID, Ordering::Relaxed);

        entry.ver_end.store(d_even, Ordering::Release);
        entry.ver_begin.store(d_even, Ordering::Release);

        self.superblock().total_puts.fetch_add(1, Ordering::Relaxed);

        Ok(Some(SlabPutResult {
            slot_idx: slot_idx as u32,
            slot_gen: even_ver,
            payload_crc32c: computed_crc,
            salted_crc32c: salted_crc,
            evicted: evicted_blocks,
            applied: true,
        }))
    }

    fn acquire_free_slot_no_evict(
        &self,
        primary: usize,
        new_bucket: usize,
        new_way: usize,
        new_key: BlockKey,
    ) -> Option<usize> {
        {
            let mut own = self.slot_owners[primary].lock();
            if !own.occupied {
                own.occupied = true;
                own.key = new_key;
                own.bucket_idx = new_bucket;
                own.way_idx = new_way;
                own.clock_ref = true;
                self.occupied_slots.fetch_add(1, Ordering::Relaxed);
                return Some(primary);
            }
        }
        if self.occupied_slots.load(Ordering::Relaxed) >= self.config.num_slots {
            return None;
        }
        let n = self.config.num_slots;
        let sb = self.superblock();
        for _ in 0..n {
            let idx = (sb.clock_hand.fetch_add(1, Ordering::Relaxed) as usize) % n;
            let mut own = self.slot_owners[idx].lock();
            if !own.occupied {
                own.occupied = true;
                own.key = new_key;
                own.bucket_idx = new_bucket;
                own.way_idx = new_way;
                own.clock_ref = true;
                self.occupied_slots.fetch_add(1, Ordering::Relaxed);
                return Some(idx);
            }
        }
        None
    }

    fn acquire_slot(
        &self,
        primary: usize,
        new_bucket: usize,
        new_way: usize,
        new_key: BlockKey,
        capture_evicted: bool,
    ) -> io::Result<(usize, Option<EvictedBlock>)> {
        let new_stripe = new_bucket & (LOCK_STRIPES - 1);
        // Fast path: try deterministic primary slot first if unoccupied!
        {
            let mut own = self.slot_owners[primary].lock();
            if !own.occupied {
                own.occupied = true;
                own.key = new_key;
                own.bucket_idx = new_bucket;
                own.way_idx = new_way;
                own.clock_ref = true;
                self.occupied_slots.fetch_add(1, Ordering::Relaxed);
                return Ok((primary, None));
            }
        }

        // Clock sweep for an unoccupied or cold slot
        let n = self.config.num_slots;
        let sb = self.superblock();
        for _ in 0..(n * 2) {
            let idx = (sb.clock_hand.fetch_add(1, Ordering::Relaxed) as usize) % n;
            let (old_key, old_bucket, old_way) = {
                let mut own = self.slot_owners[idx].lock();
                if !own.occupied {
                    own.occupied = true;
                    own.key = new_key;
                    own.bucket_idx = new_bucket;
                    own.way_idx = new_way;
                    own.clock_ref = true;
                    self.occupied_slots.fetch_add(1, Ordering::Relaxed);
                    return Ok((idx, None));
                }
                if own.clock_ref {
                    own.clock_ref = false;
                    continue;
                }
                (own.key, own.bucket_idx, own.way_idx)
            };

            // Acquire the victim bucket stripe (try_lock avoids ABBA) BEFORE
            // taking the owner lock / snapshotting the slot.
            let old_stripe = old_bucket & (LOCK_STRIPES - 1);
            let _stripe_guard = if old_stripe == new_stripe {
                None // Caller already holds this stripe.
            } else {
                match self.bucket_locks[old_stripe].try_lock() {
                    Some(g) => Some(g),
                    None => continue,
                }
            };

            // Stripe + owner held: re-verify ownership, snapshot safely under
            // the slot seqlock, invalidate DirEntry, and claim the slot.
            let mut own = self.slot_owners[idx].lock();
            if !own.occupied
                || own.key != old_key
                || own.bucket_idx != old_bucket
                || own.way_idx != old_way
            {
                continue; // Recycled while we acquired the stripe.
            }
            let ob = unsafe { &*self.bucket_ptr(old_bucket) };
            let entry = &ob.ways[old_way];
            let entry_matches = (entry.flags.load(Ordering::Relaxed) & DIR_FLAG_VALID) != 0
                && entry.key_lo.load(Ordering::Relaxed) == old_key.lo
                && entry.key_hi.load(Ordering::Relaxed) == old_key.hi
                && entry.slot_idx.load(Ordering::Relaxed) as usize == idx;
            if !entry_matches {
                continue;
            }
            let evicted = if capture_evicted {
                Some(self.snapshot_slot_locked(idx, old_key).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "failed to snapshot slab eviction victim",
                    )
                })?)
            } else {
                None
            };
            self.clear_slot_locked(idx);
            Self::invalidate_dir_entry(entry);
            own.occupied = true;
            own.key = new_key;
            own.bucket_idx = new_bucket;
            own.way_idx = new_way;
            own.clock_ref = true;
            sb.total_evictions.fetch_add(1, Ordering::Relaxed);
            drop(own);
            drop(_stripe_guard);
            return Ok((idx, evicted));
        }

        // Fallback: evict the deterministic primary slot. Cross-stripe
        // acquisition is try_lock-only so a writer holding its own stripe
        // can never block waiting on another writer's stripe (no ABBA).
        let evicted =
            self.fallback_claim_primary(primary, new_bucket, new_way, new_key, capture_evicted)?;
        Ok((primary, evicted))
    }

    /// Claim `primary` for `new_key`, invalidating the old directory entry
    /// first. The caller holds the new key's bucket stripe; the old entry's
    /// stripe is acquired with `try_lock` only BEFORE snapshotting or taking
    /// the owner lock. Returns `WouldBlock` when the old stripe is contended
    /// or the owner was recycled; in that case no slot is reused and no entry
    /// is left dangling.
    fn fallback_claim_primary(
        &self,
        primary: usize,
        new_bucket: usize,
        new_way: usize,
        new_key: BlockKey,
        capture_evicted: bool,
    ) -> io::Result<Option<EvictedBlock>> {
        let new_stripe = new_bucket & (LOCK_STRIPES - 1);

        // Free primary slot.
        {
            let mut own = self.slot_owners[primary].lock();
            if !own.occupied {
                own.occupied = true;
                own.key = new_key;
                own.bucket_idx = new_bucket;
                own.way_idx = new_way;
                own.clock_ref = true;
                self.occupied_slots.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
        }

        // Snapshot identity under the owner lock, then acquire the old bucket
        // stripe (try_lock) BEFORE snapshotting or re-locking the owner.
        let (old_key, old_bucket, old_way) = {
            let own = self.slot_owners[primary].lock();
            (own.key, own.bucket_idx, own.way_idx)
        };
        let old_stripe = old_bucket & (LOCK_STRIPES - 1);
        let _stripe_guard = if old_stripe == new_stripe {
            None // Caller already holds this stripe.
        } else {
            match self.bucket_locks[old_stripe].try_lock() {
                Some(guard) => Some(guard),
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "slab bucket stripe busy during fallback eviction",
                    ));
                }
            }
        };

        // Stripe held: re-verify ownership, snapshot under seqlock, invalidate
        // the entry, then claim. Hold both stripe and owner across all steps.
        let mut own = self.slot_owners[primary].lock();
        if !own.occupied
            || own.key != old_key
            || own.bucket_idx != old_bucket
            || own.way_idx != old_way
        {
            // Recycled while we acquired the stripe; never touch the new entry.
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "slab slot recycled during fallback eviction",
            ));
        }
        let ob = unsafe { &*self.bucket_ptr(old_bucket) };
        let entry = &ob.ways[old_way];
        let entry_matches = (entry.flags.load(Ordering::Relaxed) & DIR_FLAG_VALID) != 0
            && entry.key_lo.load(Ordering::Relaxed) == old_key.lo
            && entry.key_hi.load(Ordering::Relaxed) == old_key.hi
            && entry.slot_idx.load(Ordering::Relaxed) as usize == primary;
        if !entry_matches {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "slab directory entry mismatch during fallback eviction",
            ));
        }
        let evicted = if capture_evicted {
            Some(self.snapshot_slot_locked(primary, old_key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "failed to snapshot slab fallback eviction victim",
                )
            })?)
        } else {
            None
        };
        self.clear_slot_locked(primary);
        Self::invalidate_dir_entry(entry);
        own.occupied = true;
        own.key = new_key;
        own.bucket_idx = new_bucket;
        own.way_idx = new_way;
        own.clock_ref = true;
        drop(own);
        drop(_stripe_guard);
        self.superblock()
            .total_evictions
            .fetch_add(1, Ordering::Relaxed);
        Ok(evicted)
    }

    /// Snapshot a slot for L1->L2 spill. Caller MUST hold both the victim
    /// bucket stripe and `slot_owners[slot_idx]` for the whole call. The copy
    /// is bracketed by the slot bookend seqlock and CRC-verified entirely on
    /// the private copied buffer.
    fn snapshot_slot_locked(
        &self,
        slot_idx: usize,
        expected_key: BlockKey,
    ) -> Option<EvictedBlock> {
        if slot_idx >= self.config.num_slots {
            return None;
        }
        let slot_ptr = self.slot_base_ptr(slot_idx);
        let header = unsafe { &*(slot_ptr as *const SlotHeader) };
        let trailer = unsafe {
            &*(slot_ptr.add(self.slot_stride - size_of::<SlotTrailer>()) as *const SlotTrailer)
        };
        for attempt in 0..SEQLOCK_SPIN_LIMIT {
            let ver_b = header.ver_begin.load(Ordering::Acquire);
            if ver_b == 0 {
                return None;
            }
            if (ver_b & 1) != 0 {
                Self::backoff_spin(attempt);
                continue;
            }
            let magic = header.magic.load(Ordering::Relaxed);
            let klo = header.key_lo.load(Ordering::Relaxed);
            let khi = header.key_hi.load(Ordering::Relaxed);
            if magic != SLOT_MAGIC || klo != expected_key.lo || khi != expected_key.hi {
                return None;
            }
            let plen = header.payload_len.load(Ordering::Relaxed) as usize;
            if plen > self.config.max_payload_len {
                return None;
            }
            let exp_crc = header.payload_crc32c.load(Ordering::Relaxed);
            let exp_salted = header.salted_crc32c.load(Ordering::Relaxed);
            let hlc_ts = header.hlc_ts.load(Ordering::Relaxed);
            let write_seq = trailer.pad[0].load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let ver_e = trailer.ver_end.load(Ordering::Acquire);
            let tklo = trailer.key_lo.load(Ordering::Relaxed);
            let tkhi = trailer.key_hi.load(Ordering::Relaxed);
            if ver_e != ver_b
                || (ver_e & 1) != 0
                || tklo != expected_key.lo
                || tkhi != expected_key.hi
            {
                Self::backoff_spin(attempt);
                continue;
            }
            let mut buf = vec![0u8; plen];
            if plen > 0 {
                let payload_ptr = unsafe { slot_ptr.add(size_of::<SlotHeader>()) };
                let payload_capacity =
                    self.slot_stride - size_of::<SlotHeader>() - size_of::<SlotTrailer>();
                unsafe {
                    atomic_load_bytes(payload_ptr, payload_capacity, &mut buf);
                }
            }
            // CRC is computed on the private copy, never re-reading shared memory.
            let crc = crc32c_hw(&buf);
            fence(Ordering::Acquire);
            let ver_e2 = trailer.ver_end.load(Ordering::Acquire);
            let ver_b2 = header.ver_begin.load(Ordering::Acquire);
            if ver_b != ver_e2 || ver_b != ver_b2 {
                Self::backoff_spin(attempt);
                continue;
            }
            if crc != exp_crc {
                Self::backoff_spin(attempt);
                continue;
            }
            if SaltedSlotCrc::compute(expected_key, ver_b, hlc_ts, crc, plen) != exp_salted {
                Self::backoff_spin(attempt);
                continue;
            }
            return Some(EvictedBlock {
                key: expected_key,
                payload: buf,
                payload_crc32c: crc,
                hlc_ts,
                write_seq,
            });
        }
        None
    }

    /// Clear a slot's bookend metadata while the caller holds both the bucket
    /// stripe and slot owner lock, preventing stale direct 1-hop reads of an
    /// evicted slot.
    fn clear_slot_locked(&self, slot_idx: usize) {
        if slot_idx >= self.config.num_slots {
            return;
        }
        let slot_ptr = self.slot_base_ptr(slot_idx);
        let header = unsafe { &*(slot_ptr as *const SlotHeader) };
        let trailer = unsafe {
            &*(slot_ptr.add(self.slot_stride - size_of::<SlotTrailer>()) as *const SlotTrailer)
        };
        let prev = header.ver_begin.load(Ordering::Relaxed);
        let odd = (prev & !1u64).wrapping_add(1);
        let even = odd.wrapping_add(1);
        header.ver_begin.store(odd, Ordering::Relaxed);
        trailer.ver_end.store(odd, Ordering::Relaxed);
        fence(Ordering::Release);
        header.magic.store(0, Ordering::Relaxed);
        header.key_lo.store(0, Ordering::Relaxed);
        header.key_hi.store(0, Ordering::Relaxed);
        trailer.ver_end.store(even, Ordering::Release);
        header.ver_begin.store(even, Ordering::Release);
    }

    #[inline]
    fn backoff_spin(attempt: usize) {
        if attempt < 4 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }

    fn invalidate_dir_entry(entry: &DirEntry) {
        let prev = entry.ver_begin.load(Ordering::Relaxed);
        let odd = (prev & !1u64).wrapping_add(1);
        let even = odd.wrapping_add(1);
        entry.ver_begin.store(odd, Ordering::Relaxed);
        entry.ver_end.store(odd, Ordering::Relaxed);
        fence(Ordering::Release);
        entry.flags.store(0, Ordering::Relaxed);
        entry.key_lo.store(0, Ordering::Relaxed);
        entry.key_hi.store(0, Ordering::Relaxed);
        entry.ver_end.store(even, Ordering::Release);
        entry.ver_begin.store(even, Ordering::Release);
    }

    fn reader_view(&self) -> RemoteSlabReaderView {
        RemoteSlabReaderView {
            base: self.region.as_ptr(),
            total_len: self.region.len(),
            num_buckets: self.num_buckets,
            num_slots: self.config.num_slots,
            slot_stride: self.slot_stride,
            max_payload_len: self.config.max_payload_len,
            dir_offset: self.dir_offset,
            data_offset: self.data_offset,
        }
    }

    /// Server-side lock-free read (uses the exact same 1-sided reader logic!).
    pub fn get_into(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> SlabReadOutcome {
        self.reader_view().read_key_1hop(key, None, out_buf)
    }

    /// Look up slot hint without copying payload (used for batch LLM prefix resolution!).
    pub fn lookup_hint(&self, key: BlockKey) -> Option<(u32, u64, u32)> {
        self.reader_view().lookup_dir_slot(key)
    }

    /// Delete a key from DDR (invalidates DirEntry and clears DataSlot magic).
    /// A delete older than the stored value's full 64-bit `hlc_ts` is ignored.
    pub fn delete(&self, key: BlockKey, hlc_ts: u64) -> bool {
        let bucket_idx = key.bucket_index(self.num_buckets);
        let _bguard = self.bucket_locks[bucket_idx & (LOCK_STRIPES - 1)].lock();
        let bucket = unsafe { &*self.bucket_ptr(bucket_idx) };
        for w in 0..ASSOC_WAYS {
            let e = &bucket.ways[w];
            if (e.flags.load(Ordering::Acquire) & DIR_FLAG_VALID) != 0
                && e.key_lo.load(Ordering::Relaxed) == key.lo
                && e.key_hi.load(Ordering::Relaxed) == key.hi
            {
                let slot_idx = e.slot_idx.load(Ordering::Relaxed) as usize;
                if slot_idx < self.config.num_slots {
                    let slot_ptr = self.slot_base_ptr(slot_idx);
                    let header = unsafe { &*(slot_ptr as *const SlotHeader) };
                    let header_magic = header.magic.load(Ordering::Acquire);
                    let header_hlc = header.hlc_ts.load(Ordering::Relaxed);
                    if header_magic == SLOT_MAGIC && hlc_ts < header_hlc {
                        return false;
                    }
                }
                Self::invalidate_dir_entry(e);
                if slot_idx < self.config.num_slots {
                    self.clear_slot_locked(slot_idx);
                    let mut own = self.slot_owners[slot_idx].lock();
                    if own.occupied && own.key == key {
                        own.occupied = false;
                        self.occupied_slots.fetch_sub(1, Ordering::Relaxed);
                    }
                }
                return true;
            }
        }
        false
    }
}

/// Client-side attached remote RDMA/SHM Memory Region reader.
/// Performs TRUE 1-Hop One-Sided Direct Reads with ZERO locks and ZERO server CPU cycles!
pub struct RemoteSlabReader {
    _region: OwnedMemRegion,
    view: RemoteSlabReaderView,
    pub node_id: u32,
    pub arena_id: u64,
}

unsafe impl Send for RemoteSlabReader {}
unsafe impl Sync for RemoteSlabReader {}

fn validate_superblock_for_attach(
    sb: &ArenaSuperblock,
    region_len: usize,
    expected_node_id: u32,
    expected_arena_id: u64,
) -> io::Result<()> {
    let bad = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());
    if sb.magic != ARENA_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad arena magic {:#x}", sb.magic),
        ));
    }
    if sb.version != 1 {
        return Err(bad("unsupported arena version"));
    }
    if sb.node_id != expected_node_id {
        return Err(bad("arena node_id does not match node descriptor"));
    }
    if expected_arena_id == 0 || sb.arena_id != expected_arena_id {
        return Err(bad("arena_id does not match node descriptor"));
    }
    if sb.assoc_ways as usize != ASSOC_WAYS {
        return Err(bad("unexpected associative directory geometry"));
    }
    let num_buckets = sb.num_buckets as usize;
    if num_buckets == 0 || !num_buckets.is_power_of_two() {
        return Err(bad("arena num_buckets must be a non-zero power of two"));
    }
    let num_slots = sb.num_slots as usize;
    if num_slots == 0 {
        return Err(bad("arena num_slots must be non-zero"));
    }
    let slot_stride = sb.slot_stride as usize;
    let min_stride = size_of::<SlotHeader>() + size_of::<SlotTrailer>();
    if slot_stride < min_stride || slot_stride > u32::MAX as usize {
        return Err(bad("arena slot_stride out of range"));
    }
    // `SlotHeader`/`SlotTrailer` are 64-byte aligned; a zero-copy attach must
    // not create mis-aligned typed references into the mapped region.
    let header_align = align_of::<SlotHeader>();
    if !slot_stride.is_multiple_of(header_align) {
        return Err(bad("arena slot_stride is not 64-byte aligned"));
    }
    let max_payload_len = sb.max_payload_len as usize;
    if max_payload_len > slot_stride - min_stride {
        return Err(bad("arena max_payload_len exceeds slot capacity"));
    }
    if max_payload_len > MAX_DP_PAYLOAD {
        return Err(bad("arena max_payload_len exceeds MAX_DP_PAYLOAD"));
    }
    if sb.subchunk_size == 0 {
        return Err(bad("arena subchunk_size must be non-zero"));
    }
    let dir_offset = sb.dir_offset as usize;
    let data_offset = sb.data_offset as usize;
    let total_len = sb.total_len as usize;
    if dir_offset < 4096 || !dir_offset.is_multiple_of(4096) {
        return Err(bad("arena dir_offset invalid"));
    }
    if data_offset < 4096
        || !data_offset.is_multiple_of(4096)
        || !data_offset.is_multiple_of(header_align)
        || data_offset < dir_offset
    {
        return Err(bad("arena data_offset invalid"));
    }
    let dir_bytes = num_buckets
        .checked_mul(size_of::<DirBucket>())
        .ok_or_else(|| bad("arena directory size overflow"))?;
    let dir_end = dir_offset
        .checked_add(dir_bytes)
        .ok_or_else(|| bad("arena directory bounds overflow"))?;
    if dir_end > data_offset {
        return Err(bad("arena directory overlaps data region"));
    }
    let data_bytes = num_slots
        .checked_mul(slot_stride)
        .ok_or_else(|| bad("arena data size overflow"))?;
    let data_end = data_offset
        .checked_add(data_bytes)
        .ok_or_else(|| bad("arena data bounds overflow"))?;
    if total_len == 0 || total_len > region_len || data_end > total_len {
        return Err(bad("arena data region exceeds mapped bounds"));
    }
    Ok(())
}

impl RemoteSlabReader {
    /// Attach to a remote server node's shared-memory RDMA Memory Region (read-only!).
    pub fn attach_shm(
        shm_name: &str,
        total_len: usize,
        expected_node_id: u32,
        expected_arena_id: u64,
    ) -> io::Result<Self> {
        if total_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "arena length must be non-zero",
            ));
        }
        let region = OwnedMemRegion::attach_shm(shm_name, total_len, false)?;
        let sb = unsafe { &*(region.as_ptr() as *const ArenaSuperblock) };
        validate_superblock_for_attach(sb, region.len(), expected_node_id, expected_arena_id)?;
        let view = RemoteSlabReaderView {
            base: region.as_ptr(),
            total_len: region.len(),
            num_buckets: sb.num_buckets as usize,
            num_slots: sb.num_slots as usize,
            slot_stride: sb.slot_stride as usize,
            max_payload_len: sb.max_payload_len as usize,
            dir_offset: sb.dir_offset as usize,
            data_offset: sb.data_offset as usize,
        };
        let node_id = sb.node_id;
        let arena_id = sb.arena_id;
        Ok(Self {
            _region: region,
            view,
            node_id,
            arena_id,
        })
    }

    #[inline]
    pub fn read_1hop(
        &self,
        key: BlockKey,
        slot_hint: Option<u32>,
        out_buf: &mut Vec<u8>,
    ) -> SlabReadOutcome {
        self.view.read_key_1hop(key, slot_hint, out_buf)
    }
}

#[derive(Clone, Copy)]
struct RemoteSlabReaderView {
    base: *const u8,
    total_len: usize,
    num_buckets: usize,
    num_slots: usize,
    slot_stride: usize,
    max_payload_len: usize,
    dir_offset: usize,
    data_offset: usize,
}

impl RemoteSlabReaderView {
    /// True 1-Hop One-Sided Direct Read:
    /// Step 1: Optimistically read `slot_hint` (or deterministic `primary_slot = key.primary_slot`)
    ///         in ONE single fused AVX-512 copy+CRC pass — zero directory hop, zero server CPU!
    /// Step 2: Only if primary slot held a colliding key, read the 512B associative DirBucket
    ///         (still 1-sided, zero server CPU) to find the exact slot and read it!
    #[inline]
    fn read_key_1hop(
        &self,
        key: BlockKey,
        slot_hint: Option<u32>,
        out_buf: &mut Vec<u8>,
    ) -> SlabReadOutcome {
        let direct_slot = slot_hint
            .map(|s| s as usize)
            .filter(|&s| s < self.num_slots)
            .unwrap_or_else(|| key.primary_slot(self.num_slots));

        let mut raced = false;
        for _ in 0..READ_RETRY_ATTEMPTS {
            match self.try_read_slot(key, direct_slot, out_buf, true) {
                hit @ (SlabReadOutcome::HitPrimaryDirect { .. }
                | SlabReadOutcome::HitAssociativeDir { .. }) => return hit,
                SlabReadOutcome::RetryRace => {
                    raced = true;
                    std::thread::yield_now();
                }
                SlabReadOutcome::Miss => break,
            }
        }

        // Associative directory lookup (512B 1-sided RDMA read, zero server CPU)
        let (dir_hit, dir_raced) = self.lookup_dir_slot_inner(key);
        raced |= dir_raced;
        if let Some((slot_idx, _gen, _len)) = dir_hit {
            let sidx = slot_idx as usize;
            if sidx < self.num_slots {
                for _ in 0..READ_RETRY_ATTEMPTS {
                    match self.try_read_slot(key, sidx, out_buf, false) {
                        hit @ (SlabReadOutcome::HitPrimaryDirect { .. }
                        | SlabReadOutcome::HitAssociativeDir { .. }) => return hit,
                        SlabReadOutcome::RetryRace => {
                            raced = true;
                            std::thread::yield_now();
                        }
                        SlabReadOutcome::Miss => break,
                    }
                }
            }
        }
        if raced {
            SlabReadOutcome::RetryRace
        } else {
            SlabReadOutcome::Miss
        }
    }

    fn lookup_dir_slot(&self, key: BlockKey) -> Option<(u32, u64, u32)> {
        self.lookup_dir_slot_inner(key).0
    }

    fn lookup_dir_slot_inner(&self, key: BlockKey) -> (Option<(u32, u64, u32)>, bool) {
        let bidx = key.bucket_index(self.num_buckets);
        let boff = self.dir_offset + bidx * size_of::<DirBucket>();
        if boff + size_of::<DirBucket>() > self.total_len {
            return (None, false);
        }
        let bucket = unsafe { &*(self.base.add(boff) as *const DirBucket) };
        let mut raced = false;

        for w in 0..ASSOC_WAYS {
            let e = &bucket.ways[w];
            for attempt in 0..SEQLOCK_SPIN_LIMIT {
                let vb = e.ver_begin.load(Ordering::Acquire);
                if vb == 0 {
                    break;
                }
                if (vb & 1) != 0 {
                    raced = true;
                    SlabArena::backoff_spin(attempt);
                    continue;
                }
                let flags = e.flags.load(Ordering::Relaxed);
                let klo = e.key_lo.load(Ordering::Relaxed);
                let khi = e.key_hi.load(Ordering::Relaxed);
                let sidx = e.slot_idx.load(Ordering::Relaxed);
                let sgen = e.slot_gen.load(Ordering::Relaxed);
                let plen = e.payload_len.load(Ordering::Relaxed);
                fence(Ordering::Acquire);
                let ve = e.ver_end.load(Ordering::Acquire);
                if vb != ve {
                    raced = true;
                    SlabArena::backoff_spin(attempt);
                    continue;
                }
                if (flags & DIR_FLAG_VALID) != 0 && klo == key.lo && khi == key.hi {
                    if (sidx as usize) < self.num_slots && (plen as usize) <= self.max_payload_len {
                        return (Some((sidx, sgen, plen)), raced);
                    }
                    break;
                }
                break;
            }
        }
        (None, raced)
    }

    #[inline]
    fn try_read_slot(
        &self,
        key: BlockKey,
        slot_idx: usize,
        out_buf: &mut Vec<u8>,
        is_primary: bool,
    ) -> SlabReadOutcome {
        let soff = self.data_offset + slot_idx * self.slot_stride;
        if soff + self.slot_stride > self.total_len {
            return SlabReadOutcome::Miss;
        }
        let slot_ptr = unsafe { self.base.add(soff) };
        let header = unsafe { &*(slot_ptr as *const SlotHeader) };
        let trailer = unsafe {
            &*(slot_ptr.add(self.slot_stride - size_of::<SlotTrailer>()) as *const SlotTrailer)
        };

        for attempt in 0..SEQLOCK_SPIN_LIMIT {
            let ver_b = header.ver_begin.load(Ordering::Acquire);
            if ver_b == 0 {
                return SlabReadOutcome::Miss;
            }
            if (ver_b & 1) != 0 {
                SlabArena::backoff_spin(attempt);
                continue;
            }
            let magic = header.magic.load(Ordering::Relaxed);
            if magic != SLOT_MAGIC {
                return SlabReadOutcome::Miss;
            }
            let klo = header.key_lo.load(Ordering::Relaxed);
            let khi = header.key_hi.load(Ordering::Relaxed);
            if klo != key.lo || khi != key.hi {
                return SlabReadOutcome::Miss;
            }
            let plen = header.payload_len.load(Ordering::Relaxed) as usize;
            if plen > self.max_payload_len {
                SlabArena::backoff_spin(attempt);
                continue;
            }
            let exp_crc = header.payload_crc32c.load(Ordering::Relaxed);
            let exp_salted = header.salted_crc32c.load(Ordering::Relaxed);
            let hlc_ts = header.hlc_ts.load(Ordering::Relaxed);

            fence(Ordering::Acquire);
            let ver_e = trailer.ver_end.load(Ordering::Acquire);
            let tklo = trailer.key_lo.load(Ordering::Relaxed);
            let tkhi = trailer.key_hi.load(Ordering::Relaxed);
            if ver_b != ver_e || tklo != key.lo || tkhi != key.hi {
                SlabArena::backoff_spin(attempt);
                continue;
            }

            // Resize destination buffer (reuses capacity across calls — zero malloc!)
            if out_buf.len() < plen {
                out_buf.resize(plen, 0);
            } else {
                out_buf.truncate(plen);
            }

            // Atomic relaxed load of the live payload region + hardware CRC32C
            let payload_ptr = unsafe { slot_ptr.add(size_of::<SlotHeader>()) };
            if plen > 0 {
                let payload_capacity =
                    self.slot_stride - size_of::<SlotHeader>() - size_of::<SlotTrailer>();
                unsafe {
                    atomic_load_bytes(payload_ptr, payload_capacity, &mut out_buf[..plen]);
                }
            }
            let computed_crc = crc32c_hw(&out_buf[..plen]);

            // Verify bookend trailer seqlock + key + salted CRC bridge!
            fence(Ordering::Acquire);
            let ver_e2 = trailer.ver_end.load(Ordering::Acquire);
            let ver_b2 = header.ver_begin.load(Ordering::Acquire);
            if ver_b != ver_e2 || ver_b != ver_b2 {
                SlabArena::backoff_spin(attempt);
                continue;
            }
            if computed_crc != exp_crc {
                SlabArena::backoff_spin(attempt);
                continue;
            }
            let computed_salted = SaltedSlotCrc::compute(key, ver_b, hlc_ts, computed_crc, plen);
            if computed_salted != exp_salted {
                SlabArena::backoff_spin(attempt);
                continue;
            }

            return if is_primary {
                SlabReadOutcome::HitPrimaryDirect {
                    slot_idx: slot_idx as u32,
                    slot_gen: ver_b,
                    len: plen,
                    crc32c: computed_crc,
                    hlc_ts,
                }
            } else {
                SlabReadOutcome::HitAssociativeDir {
                    slot_idx: slot_idx as u32,
                    slot_gen: ver_b,
                    len: plen,
                    crc32c: computed_crc,
                    hlc_ts,
                }
            };
        }
        SlabReadOutcome::RetryRace
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    static TEST_SHM_SEQ: AtomicU64 = AtomicU64::new(0);

    fn unique_shm_name(tag: &str) -> String {
        let n = TEST_SHM_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("/dkv_slab_test_{}_{}_{}", std::process::id(), tag, n)
    }

    fn test_config(num_slots: usize) -> SlabConfig {
        SlabConfig {
            node_id: 1,
            num_slots,
            max_payload_len: 4096,
            subchunk_size: 65_536,
            numa_node: None,
            try_mlock: false,
            shm_name: None,
        }
    }

    fn key_in_bucket(bucket: usize, num_buckets: usize, tag: &str) -> BlockKey {
        for i in 0..4096u32 {
            let k = BlockKey::from_bytes(77, format!("{tag}-{i}").as_bytes());
            if k.bucket_index(num_buckets) == bucket {
                return k;
            }
        }
        panic!("no key hashed to bucket {bucket}");
    }

    fn payload(seed: usize, len: usize) -> Vec<u8> {
        (0..len)
            .map(|j| ((j.wrapping_mul(17) ^ (seed * 31)) & 0xFF) as u8)
            .collect()
    }

    fn is_hit(outcome: SlabReadOutcome) -> bool {
        matches!(
            outcome,
            SlabReadOutcome::HitPrimaryDirect { .. } | SlabReadOutcome::HitAssociativeDir { .. }
        )
    }

    // Contended fallback must fail fast with WouldBlock instead of blocking
    // on a foreign stripe or reusing a slot without invalidating its entry.
    #[test]
    fn fallback_contention_returns_wouldblock_and_preserves_entries() {
        let num_slots = 16;
        let arena = Arc::new(SlabArena::create(test_config(num_slots)).expect("create arena"));
        let num_buckets = arena.num_buckets();

        // Fill every slot with keys that do NOT live in bucket 0 (stripe 0).
        let old_keys: Vec<BlockKey> = (0..num_slots)
            .map(|i| {
                key_in_bucket(
                    1 + (i % (num_buckets - 1)),
                    num_buckets,
                    &format!("old-{i}"),
                )
            })
            .collect();
        for (i, k) in old_keys.iter().enumerate() {
            arena
                .put(*k, &payload(i, 256), None, i as u64 + 1, false)
                .expect("fill put");
        }

        let new_key = key_in_bucket(0, num_buckets, "new");

        // Hold every stripe except the new key's stripe 0: sweep and fallback
        // can only try_lock foreign stripes and must report busy, not block.
        let guards: Vec<_> = (1..LOCK_STRIPES)
            .map(|stripe| arena.bucket_locks[stripe].lock())
            .collect();
        let err = arena
            .put(new_key, &payload(99, 256), None, 99, false)
            .expect_err("contended fallback must surface WouldBlock");
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);

        // The failed put must not invalidate any entry or alter payloads.
        let mut buf = Vec::new();
        for (i, k) in old_keys.iter().enumerate() {
            assert!(
                arena.lookup_hint(*k).is_some(),
                "entry vanished under busy error"
            );
            assert!(is_hit(arena.get_into(*k, &mut buf)));
            assert_eq!(buf, payload(i, 256));
        }
        drop(guards);

        // Once contention clears, the retry succeeds.
        arena
            .put(new_key, &payload(99, 256), None, 99, false)
            .expect("retry after stripe release");

        // No stale directory entry may point at a reused slot: every key the
        // directory still hints must read byte-exactly.
        for (i, k) in old_keys.iter().enumerate() {
            if arena.lookup_hint(*k).is_some() {
                assert!(is_hit(arena.get_into(*k, &mut buf)));
                assert_eq!(buf, payload(i, 256));
            }
        }
        assert!(is_hit(arena.get_into(new_key, &mut buf)));
        assert_eq!(buf, payload(99, 256));
    }

    // Regression for UPDATE CRC failure zeroing header.magic and destroying
    // the still-valid previous value in the same slot.
    #[test]
    fn crc_mismatch_on_update_preserves_existing_value() {
        let arena = SlabArena::create(test_config(8)).expect("create arena");
        let key = BlockKey::from_bytes(7, b"update-crc");
        let v1 = payload(1, 256);
        arena
            .put(key, &v1, Some(crc32c_hw(&v1)), 1, false)
            .expect("initial put");

        let v2 = payload(2, 256);
        let wrong_crc = crc32c_hw(&v2) ^ 0xFFFF_FFFF;
        let err = arena
            .put(key, &v2, Some(wrong_crc), 2, false)
            .expect_err("bad ingress CRC must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let mut buf = Vec::new();
        let outcome = arena.get_into(key, &mut buf);
        assert!(
            is_hit(outcome),
            "old value must survive failed UPDATE: {outcome:?}"
        );
        assert_eq!(buf, v1);
        assert!(arena.lookup_hint(key).is_some());
    }

    // Regression for CRC validation happening after victim eviction: the
    // captured victim block was discarded on the error path (slab) / dropped
    // via `?` in StorageEngine. CRC must be validated before any eviction.
    #[test]
    fn crc_mismatch_on_new_key_does_not_evict_existing_blocks() {
        let num_slots = 8;
        let arena = SlabArena::create(test_config(num_slots)).expect("create arena");
        let keys: Vec<BlockKey> = (0..num_slots)
            .map(|i| BlockKey::from_bytes(9, format!("evict-{i}").as_bytes()))
            .collect();
        for (i, k) in keys.iter().enumerate() {
            arena
                .put(*k, &payload(i, 256), None, i as u64 + 1, false)
                .expect("fill put");
        }

        let new_key = BlockKey::from_bytes(10, b"bad-crc-new");
        let bad_payload = payload(77, 256);
        let err = arena
            .put(new_key, &bad_payload, Some(0xDEAD_BEEF), 99, false)
            .expect_err("bad CRC must reject before eviction");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            arena.stats().total_evictions,
            0,
            "no eviction may occur before ingress CRC validation"
        );

        let mut buf = Vec::new();
        for (i, k) in keys.iter().enumerate() {
            let outcome = arena.get_into(*k, &mut buf);
            assert!(
                is_hit(outcome),
                "victim key {i} lost after rejected put: {outcome:?}"
            );
            assert_eq!(buf, payload(i, 256));
        }
    }

    // Guard against the pre-check CRC path diverging from the fused copy CRC.
    #[test]
    fn valid_expected_crc_still_accepts_put() {
        let arena = SlabArena::create(test_config(4)).expect("create arena");
        let key = BlockKey::from_bytes(11, b"crc-ok");
        let data = payload(3, 1024);
        arena
            .put(key, &data, Some(crc32c_hw(&data)), 1, false)
            .expect("correct CRC accepted");
        let mut buf = Vec::new();
        assert!(is_hit(arena.get_into(key, &mut buf)));
        assert_eq!(buf, data);
    }

    // Two writers hold opposite bucket stripes and each drives the fallback
    // eviction of a slot owned by the other's stripe. A blocking cross-stripe
    // lock would form an ABBA cycle and hang; try_lock must return WouldBlock
    // promptly and leave both directory entries intact. Runs many rounds.
    #[test]
    fn fallback_cross_stripe_contention_is_nonblocking() {
        const ROUNDS: usize = 50;
        for round in 0..ROUNDS {
            let num_slots = 16;
            let arena = Arc::new(SlabArena::create(test_config(num_slots)).expect("create arena"));
            let nb = arena.num_buckets();

            // Fill both stripes 0 and 1 (buckets 0/1, 8 ways each).
            let mut payloads: Vec<(BlockKey, Vec<u8>)> = Vec::new();
            for stripe_bucket in 0..2usize {
                for i in 0..8usize {
                    let k = key_in_bucket(stripe_bucket, nb, &format!("fb-{stripe_bucket}-{i}"));
                    let data = payload(stripe_bucket * 8 + i, 256);
                    arena
                        .put(k, &data, None, (stripe_bucket * 8 + i + 1) as u64, false)
                        .expect("fill put");
                    payloads.push((k, data));
                }
            }

            // Pick slots cross-owned: p0 owned by stripe 1, p1 by stripe 0.
            let mut p0 = None;
            let mut p1 = None;
            let mut owner0 = BlockKey::ZERO;
            let mut owner1 = BlockKey::ZERO;
            for idx in 0..num_slots {
                let own = arena.slot_owners[idx].lock();
                if !own.occupied {
                    continue;
                }
                match own.bucket_idx & (LOCK_STRIPES - 1) {
                    1 if p0.is_none() => {
                        p0 = Some(idx);
                        owner0 = own.key;
                    }
                    0 if p1.is_none() => {
                        p1 = Some(idx);
                        owner1 = own.key;
                    }
                    _ => {}
                }
            }
            let p0 = p0.expect("stripe-1-owned slot");
            let p1 = p1.expect("stripe-0-owned slot");

            let new_a = key_in_bucket(0, nb, &format!("newa-{round}"));
            let new_b = key_in_bucket(1, nb, &format!("newb-{round}"));
            let barrier = Arc::new(Barrier::new(2));
            let done_a = Arc::new(AtomicBool::new(false));
            let done_b = Arc::new(AtomicBool::new(false));

            let arena_a = arena.clone();
            let bar_a = barrier.clone();
            let done_a2 = done_a.clone();
            let ha = thread::spawn(move || {
                let _stripe = arena_a.bucket_locks[0].lock();
                bar_a.wait();
                let r = arena_a.fallback_claim_primary(p0, 0, 0, new_a, false);
                done_a2.store(true, Ordering::Release);
                r
            });
            let arena_b = arena.clone();
            let bar_b = barrier.clone();
            let done_b2 = done_b.clone();
            let hb = thread::spawn(move || {
                let _stripe = arena_b.bucket_locks[1].lock();
                bar_b.wait();
                let r = arena_b.fallback_claim_primary(p1, 1, 0, new_b, false);
                done_b2.store(true, Ordering::Release);
                r
            });

            let deadline = Instant::now() + Duration::from_secs(5);
            while !(done_a.load(Ordering::Acquire) && done_b.load(Ordering::Acquire))
                && Instant::now() < deadline
            {
                thread::sleep(Duration::from_millis(1));
            }
            assert!(
                done_a.load(Ordering::Acquire) && done_b.load(Ordering::Acquire),
                "round {round}: fallback eviction deadlocked across stripes"
            );

            let ra = ha.join().expect("thread a");
            let rb = hb.join().expect("thread b");

            // Either the foreign stripe was still held (WouldBlock, nothing
            // touched) or the other writer finished first and the claim
            // succeeded after invalidating the old entry. Both outcomes must
            // leave no dangling directory entry.
            let mut buf = Vec::new();
            match ra {
                Ok(_) => {
                    assert!(arena.lookup_hint(owner0).is_none());
                    assert_eq!(arena.slot_owners[p0].lock().key, new_a);
                }
                Err(e) => {
                    assert_eq!(e.kind(), io::ErrorKind::WouldBlock);
                    assert!(arena.lookup_hint(owner0).is_some());
                    assert_eq!(arena.slot_owners[p0].lock().key, owner0);
                    assert!(is_hit(arena.get_into(owner0, &mut buf)));
                }
            }
            match rb {
                Ok(_) => {
                    assert!(arena.lookup_hint(owner1).is_none());
                    assert_eq!(arena.slot_owners[p1].lock().key, new_b);
                }
                Err(e) => {
                    assert_eq!(e.kind(), io::ErrorKind::WouldBlock);
                    assert!(arena.lookup_hint(owner1).is_some());
                    assert_eq!(arena.slot_owners[p1].lock().key, owner1);
                    assert!(is_hit(arena.get_into(owner1, &mut buf)));
                }
            }
        }
    }

    #[test]
    fn p2_12_invalid_config_geometry_is_rejected() {
        let mut cfgs = Vec::new();
        let mut c = test_config(8);
        c.num_slots = 0;
        cfgs.push(c);
        let mut c = test_config(8);
        c.subchunk_size = 0;
        cfgs.push(c);
        let mut c = test_config(8);
        c.max_payload_len = usize::MAX;
        cfgs.push(c);
        let mut c = test_config(8);
        c.max_payload_len = u32::MAX as usize;
        cfgs.push(c);
        let mut c = test_config(8);
        c.max_payload_len = MAX_DP_PAYLOAD + 1;
        cfgs.push(c);
        let mut c = test_config(8);
        c.num_slots = usize::MAX;
        cfgs.push(c);
        for cfg in cfgs {
            let err = SlabArena::create(cfg)
                .err()
                .expect("invalid geometry must fail");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
    }

    #[test]
    fn p1_6_arena_id_rejects_stale_or_mismatched_mapping() {
        let name = unique_shm_name("arenaid");
        let mut cfg = test_config(8);
        cfg.node_id = 7;
        cfg.shm_name = Some(name.clone());

        let arena = SlabArena::create(cfg.clone()).expect("create arena");
        let id1 = arena.arena_id();
        assert_ne!(id1, 0);
        let total = arena.total_len();
        let reader = RemoteSlabReader::attach_shm(&name, total, 7, id1).expect("attach");
        assert_eq!(reader.node_id, 7);
        assert_eq!(reader.arena_id, id1);

        let err = RemoteSlabReader::attach_shm(&name, total, 8, id1)
            .err()
            .expect("node mismatch must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let err = RemoteSlabReader::attach_shm(&name, total, 7, id1 ^ 1)
            .err()
            .expect("arena_id mismatch must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let err = RemoteSlabReader::attach_shm(&name, total, 7, 0)
            .err()
            .expect("zero arena_id must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        drop(reader);
        drop(arena);

        // Simulated fast restart reusing the same shm_name gets a fresh arena_id.
        let arena2 = SlabArena::create(cfg).expect("recreate arena");
        let id2 = arena2.arena_id();
        assert_ne!(id1, id2);
        let err = RemoteSlabReader::attach_shm(&name, arena2.total_len(), 7, id1)
            .err()
            .expect("stale arena_id must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let ok = RemoteSlabReader::attach_shm(&name, arena2.total_len(), 7, id2)
            .expect("fresh arena_id attaches");
        assert_eq!(ok.arena_id, id2);
    }

    #[test]
    fn p2_5_attach_rejects_bad_superblock_geometry() {
        let name = unique_shm_name("geom");
        let mut cfg = test_config(8);
        cfg.node_id = 9;
        cfg.max_payload_len = 4096;
        cfg.shm_name = Some(name.clone());
        let arena = SlabArena::create(cfg).expect("create arena");
        let id = arena.arena_id();
        let total = arena.total_len();

        let sb_ptr = arena.base_mut_ptr() as *mut ArenaSuperblock;
        let original = unsafe {
            (
                (*sb_ptr).magic,
                (*sb_ptr).version,
                (*sb_ptr).assoc_ways,
                (*sb_ptr).num_buckets,
                (*sb_ptr).num_slots,
                (*sb_ptr).slot_stride,
                (*sb_ptr).max_payload_len,
                (*sb_ptr).subchunk_size,
                (*sb_ptr).dir_offset,
                (*sb_ptr).data_offset,
                (*sb_ptr).total_len,
            )
        };
        let restore = |sb: &mut ArenaSuperblock| {
            sb.magic = original.0;
            sb.version = original.1;
            sb.assoc_ways = original.2;
            sb.num_buckets = original.3;
            sb.num_slots = original.4;
            sb.slot_stride = original.5;
            sb.max_payload_len = original.6;
            sb.subchunk_size = original.7;
            sb.dir_offset = original.8;
            sb.data_offset = original.9;
            sb.total_len = original.10;
        };

        let mutations: Vec<fn(&mut ArenaSuperblock)> = vec![
            |sb| sb.magic = 0,
            |sb| sb.version = 99,
            |sb| sb.assoc_ways = 4,
            |sb| sb.num_buckets = 3,
            |sb| sb.num_slots = 0,
            |sb| sb.slot_stride = 64,
            |sb| {
                sb.slot_stride = 129;
                sb.max_payload_len = 1;
            },
            |sb| sb.max_payload_len = sb.slot_stride,
            |sb| {
                sb.max_payload_len = MAX_DP_PAYLOAD as u32 + 1;
                sb.slot_stride = 1 << 28;
            },
            |sb| sb.subchunk_size = 0,
            |sb| sb.dir_offset = 0,
            |sb| sb.data_offset = sb.total_len,
            |sb| sb.num_slots = u32::MAX,
            |sb| sb.total_len = sb.total_len.saturating_add(4096),
        ];
        for mutate in mutations {
            unsafe { restore(&mut *sb_ptr) };
            unsafe { mutate(&mut *sb_ptr) };
            let err = RemoteSlabReader::attach_shm(&name, total, 9, id)
                .err()
                .expect("corrupt geometry must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
        unsafe { restore(&mut *sb_ptr) };
        RemoteSlabReader::attach_shm(&name, total, 9, id).expect("restored geometry attaches");
    }

    #[test]
    fn p1_9_slab_hlc_lww_and_delete_guard() {
        let arena = SlabArena::create(test_config(8)).expect("create arena");
        let key = BlockKey::from_bytes(17, b"hlc-lww");
        let v1 = payload(1, 512);
        let v2 = payload(2, 512);
        let low = 5u64;
        let high = (1u64 << 32) + 5;
        let newer = high + 10;
        let mid = high + 5;

        let r = arena.put(key, &v1, None, high, false).expect("first put");
        assert!(r.applied);
        let stale = arena
            .put(key, &v2, None, low, false)
            .expect("stale put is ignored with Ok");
        assert!(!stale.applied);
        let mut buf = Vec::new();
        let outcome = arena.get_into(key, &mut buf);
        assert!(matches!(
            outcome,
            SlabReadOutcome::HitPrimaryDirect { hlc_ts, .. }
                | SlabReadOutcome::HitAssociativeDir { hlc_ts, .. }
                if hlc_ts == high
        ));
        assert_eq!(buf, v1);

        assert!(
            !arena.delete(key, low),
            "older delete must not wipe newer value"
        );
        assert!(is_hit(arena.get_into(key, &mut buf)));
        assert_eq!(buf, v1);

        let r = arena.put(key, &v2, None, newer, false).expect("newer put");
        assert!(r.applied);
        assert!(
            !arena.delete(key, mid),
            "delete older than existing value must be ignored"
        );
        assert!(is_hit(arena.get_into(key, &mut buf)));
        assert_eq!(buf, v2);

        assert!(arena.delete(key, newer + 1), "newer delete removes key");
        assert!(!is_hit(arena.get_into(key, &mut buf)));
    }

    #[test]
    fn p1_5_retry_race_is_distinct_from_miss_and_survives_overwrites() {
        // Deterministic RetryRace: odd slot seqlock must not collapse to Miss.
        let arena = SlabArena::create(test_config(4)).expect("create arena");
        let key = BlockKey::from_bytes(19, b"retry-race");
        let val = payload(3, 1024);
        let pr = arena.put(key, &val, None, 1, false).expect("put");
        let slot_ptr = arena.slot_base_ptr(pr.slot_idx as usize);
        let header = unsafe { &*(slot_ptr as *const SlotHeader) };
        let prev = header.ver_begin.load(Ordering::Relaxed);
        header.ver_begin.store(prev | 1, Ordering::SeqCst);
        let mut buf = Vec::new();
        let raced = arena.get_into(key, &mut buf);
        assert!(
            matches!(raced, SlabReadOutcome::RetryRace),
            "odd seqlock must surface RetryRace, got {raced:?}"
        );
        // Now even/unchanged seqlock reads normally again.
        header.ver_begin.store(prev, Ordering::SeqCst);
        assert!(is_hit(arena.get_into(key, &mut buf)));
        assert_eq!(buf, val);

        // Concurrent overwrites of a live key must never collapse into false misses.
        let arena = Arc::new(SlabArena::create(test_config(8)).expect("create arena"));
        let hot = BlockKey::from_bytes(21, b"hot-overwrite");
        let a = vec![0xAAu8; 2048];
        let b = vec![0xBBu8; 2048];
        arena.put(hot, &a, None, 1, false).expect("seed put");
        let stop = Arc::new(AtomicBool::new(false));
        let writer_arena = arena.clone();
        let writer_stop = stop.clone();
        let a_w = a.clone();
        let b_w = b.clone();
        let writer = thread::spawn(move || {
            for i in 0..600u64 {
                let data = if i % 2 == 0 { &b_w } else { &a_w };
                writer_arena
                    .put(hot, data, None, i + 2, false)
                    .expect("overwrite put");
            }
            writer_stop.store(true, Ordering::Release);
        });
        let mut hits = 0usize;
        let mut retries = 0usize;
        let mut misses = 0usize;
        let mut local = Vec::new();
        while !stop.load(Ordering::Acquire) || hits < 64 {
            match arena.get_into(hot, &mut local) {
                SlabReadOutcome::HitPrimaryDirect { .. }
                | SlabReadOutcome::HitAssociativeDir { .. } => {
                    assert!(local == a || local == b, "torn payload observed");
                    hits += 1;
                }
                SlabReadOutcome::RetryRace => retries += 1,
                SlabReadOutcome::Miss => misses += 1,
            }
            if stop.load(Ordering::Acquire) && hits >= 64 {
                break;
            }
        }
        writer.join().expect("writer");
        assert_eq!(misses, 0, "live key must never report false Miss");
        assert!(hits > 0, "readers must make progress");
        let _ = retries;
    }

    #[test]
    fn p0_4_concurrent_update_and_eviction_never_yields_torn_snapshots() {
        const ROUNDS: usize = 12;
        const OPS: usize = 120;
        const LEN: usize = 12_288;
        let mut total_evicted = 0usize;
        for round in 0..ROUNDS {
            let mut cfg = test_config(8);
            cfg.max_payload_len = 16_384;
            let arena = Arc::new(SlabArena::create(cfg).expect("create arena"));
            let hot = BlockKey::from_bytes(123, format!("stress-hot-{round}").as_bytes());
            let hot_seed = |v: usize| vec![((v % 7) + 1) as u8; LEN];
            let hot_data = hot_seed(0);
            arena.put(hot, &hot_data, None, 1, true).expect("seed hot");
            let barrier = Arc::new(Barrier::new(3));

            let wa = arena.clone();
            let wb = barrier.clone();
            let writer = thread::spawn(move || {
                let mut out = Vec::new();
                wb.wait();
                for i in 0..OPS {
                    let data = vec![((i % 7) + 1) as u8; LEN];
                    let pr = wa
                        .put(hot, &data, None, i as u64 + 2, true)
                        .expect("hot update");
                    out.extend(pr.evicted);
                }
                out
            });
            let ea = arena.clone();
            let eb = barrier.clone();
            let evictor = thread::spawn(move || {
                let mut out = Vec::new();
                eb.wait();
                for j in 0..OPS {
                    let key =
                        BlockKey::from_bytes(456, format!("stress-filler-{round}-{j}").as_bytes());
                    let data = vec![((j % 7) + 20) as u8; LEN];
                    let pr = ea
                        .put(key, &data, None, 1_000_000 + j as u64, true)
                        .expect("filler put");
                    out.extend(pr.evicted);
                }
                out
            });
            barrier.wait();
            let mut evicted = writer.join().expect("writer join");
            evicted.extend(evictor.join().expect("evictor join"));
            assert!(
                !evicted.is_empty(),
                "round {round}: stress must exercise eviction snapshots"
            );
            assert!(
                evicted.iter().any(|e| e.key == hot),
                "round {round}: hot key must be evicted during concurrent updates"
            );
            for ev in &evicted {
                assert_eq!(ev.payload.len(), LEN);
                let first = ev.payload[0];
                assert!(
                    ev.payload.iter().all(|&b| b == first),
                    "round {round}: torn mixed payload captured for {:?}",
                    ev.key
                );
                let computed = crc32c_hw(&ev.payload);
                assert_eq!(
                    computed, ev.payload_crc32c,
                    "round {round}: snapshot CRC must match copied buffer"
                );
            }
            total_evicted += evicted.len();
        }
        assert!(total_evicted > 0);
    }

    #[test]
    fn p2_6_lookup_hint_rejects_out_of_bounds_dir_slot_and_payload_len() {
        let arena = SlabArena::create(test_config(8)).expect("create arena");
        let key = BlockKey::from_bytes(89, b"oob-hint");
        let val = payload(1, 256);
        arena.put(key, &val, None, 1, false).expect("put");

        let bidx = key.bucket_index(arena.num_buckets());
        let bucket = unsafe { &*arena.bucket_ptr(bidx) };
        let entry = (0..ASSOC_WAYS)
            .map(|w| &bucket.ways[w])
            .find(|e| {
                (e.flags.load(Ordering::Acquire) & DIR_FLAG_VALID) != 0
                    && e.key_lo.load(Ordering::Acquire) == key.lo
                    && e.key_hi.load(Ordering::Acquire) == key.hi
            })
            .expect("directory entry for key must exist");
        let orig_slot = entry.slot_idx.load(Ordering::Relaxed);
        let orig_len = entry.payload_len.load(Ordering::Relaxed);

        // slot_idx out of range must never be surfaced as a hint.
        entry
            .slot_idx
            .store(arena.num_slots() as u32, Ordering::Release);
        assert!(
            arena.lookup_hint(key).is_none(),
            "out-of-bounds slot_idx must be filtered by lookup_dir_slot_inner"
        );

        // payload_len above max_payload_len must also be filtered.
        entry.slot_idx.store(orig_slot, Ordering::Release);
        entry
            .payload_len
            .store(arena.config.max_payload_len as u32 + 1, Ordering::Release);
        assert!(
            arena.lookup_hint(key).is_none(),
            "oversized payload_len must be filtered by lookup_dir_slot_inner"
        );

        // Restoring valid bounds returns the hint again.
        entry.payload_len.store(orig_len, Ordering::Release);
        assert_eq!(
            arena.lookup_hint(key),
            Some((orig_slot, entry.slot_gen.load(Ordering::Relaxed), orig_len))
        );
    }

    #[test]
    fn p2_4_put_rejects_out_of_bounds_directory_slot_idx() {
        let arena = SlabArena::create(test_config(8)).expect("create arena");
        let key = BlockKey::from_bytes(88, b"oob-slot");
        let v1 = payload(1, 256);
        arena.put(key, &v1, None, 1, false).expect("initial put");

        let bidx = key.bucket_index(arena.num_buckets());
        let bucket = unsafe { &*arena.bucket_ptr(bidx) };
        let mut found = false;
        for w in 0..ASSOC_WAYS {
            let e = &bucket.ways[w];
            if (e.flags.load(Ordering::Acquire) & DIR_FLAG_VALID) != 0
                && e.key_lo.load(Ordering::Acquire) == key.lo
                && e.key_hi.load(Ordering::Acquire) == key.hi
            {
                e.slot_idx.store(u32::MAX, Ordering::Release);
                found = true;
                break;
            }
        }
        assert!(found, "directory entry for key must exist");

        let v2 = payload(2, 256);
        let err = arena
            .put(key, &v2, None, 2, false)
            .expect_err("out-of-bounds directory slot_idx must be rejected safely");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn p1_4_shared_memory_layout_is_preserved() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<DirEntry>(), 64);
        assert_eq!(offset_of!(DirEntry, ver_begin), 0);
        assert_eq!(offset_of!(DirEntry, key_lo), 8);
        assert_eq!(offset_of!(DirEntry, key_hi), 16);
        assert_eq!(offset_of!(DirEntry, slot_idx), 24);
        assert_eq!(offset_of!(DirEntry, payload_len), 28);
        assert_eq!(offset_of!(DirEntry, payload_crc32c), 32);
        assert_eq!(offset_of!(DirEntry, hlc_epoch), 36);
        assert_eq!(offset_of!(DirEntry, slot_gen), 40);
        assert_eq!(offset_of!(DirEntry, access_bit), 48);
        assert_eq!(offset_of!(DirEntry, flags), 52);
        assert_eq!(offset_of!(DirEntry, ver_end), 56);

        assert_eq!(size_of::<SlotHeader>(), 64);
        assert_eq!(offset_of!(SlotHeader, magic), 0);
        assert_eq!(offset_of!(SlotHeader, flags), 4);
        assert_eq!(offset_of!(SlotHeader, ver_begin), 8);
        assert_eq!(offset_of!(SlotHeader, key_lo), 16);
        assert_eq!(offset_of!(SlotHeader, key_hi), 24);
        assert_eq!(offset_of!(SlotHeader, payload_len), 32);
        assert_eq!(offset_of!(SlotHeader, payload_crc32c), 36);
        assert_eq!(offset_of!(SlotHeader, salted_crc32c), 40);
        assert_eq!(offset_of!(SlotHeader, subchunk_size), 44);
        assert_eq!(offset_of!(SlotHeader, hlc_ts), 48);
        assert_eq!(offset_of!(SlotHeader, bridge_digest), 56);

        assert_eq!(size_of::<SlotTrailer>(), 64);
        assert_eq!(offset_of!(SlotTrailer, ver_end), 0);
        assert_eq!(offset_of!(SlotTrailer, key_lo), 8);
        assert_eq!(offset_of!(SlotTrailer, key_hi), 16);
        assert_eq!(offset_of!(SlotTrailer, payload_crc32c), 24);
        assert_eq!(offset_of!(SlotTrailer, salted_crc32c), 28);
        assert_eq!(offset_of!(SlotTrailer, subchunk_count), 32);
        assert_eq!(offset_of!(SlotTrailer, bridge_digest), 36);
        assert_eq!(offset_of!(SlotTrailer, pad), 40);
        assert_eq!(size_of::<DirBucket>(), 512);
    }

    #[test]
    fn p1_1_bucket_eviction_snapshot_failure_does_not_clear_victim() {
        let num_slots = 16usize;
        let arena = SlabArena::create(test_config(num_slots)).expect("create arena");
        let num_buckets = arena.num_buckets();
        // Fill all 8 ways of bucket 0 with keys whose slots are distinct so
        // none of them evicts another bucket-0 way while filling.
        let mut keys: Vec<BlockKey> = Vec::new();
        let mut used_slots = std::collections::HashSet::new();
        for i in 0..4096u32 {
            if keys.len() == ASSOC_WAYS {
                break;
            }
            let k = BlockKey::from_bytes(99, format!("victim-bucket0-{i}").as_bytes());
            if k.bucket_index(num_buckets) != 0 {
                continue;
            }
            let p = k.primary_slot(num_slots);
            if used_slots.insert(p) {
                keys.push(k);
            }
        }
        assert_eq!(keys.len(), ASSOC_WAYS, "need 8 distinct primary slots");
        for (i, k) in keys.iter().enumerate() {
            arena
                .put(*k, &payload(i, 256), None, i as u64 + 1, true)
                .expect("fill bucket");
        }
        // Bucket victim selection picks way 0 when all access bits were set.
        let victim = keys[0];
        let (victim_slot, victim_prev_ver) = {
            let bucket = unsafe { &*arena.bucket_ptr(0) };
            let e = &bucket.ways[0];
            assert_eq!(e.key_lo.load(Ordering::Relaxed), victim.lo);
            assert_eq!(e.key_hi.load(Ordering::Relaxed), victim.hi);
            let slot = e.slot_idx.load(Ordering::Relaxed) as usize;
            let header = unsafe { &*(arena.slot_base_ptr(slot) as *const SlotHeader) };
            (slot, header.ver_begin.load(Ordering::Relaxed))
        };
        let evictions_before = arena.stats().total_evictions;
        let puts_before = arena.stats().total_puts;
        // Corrupt the victim's seqlock so snapshot_slot_locked returns None.
        {
            let header = unsafe { &*(arena.slot_base_ptr(victim_slot) as *const SlotHeader) };
            header.ver_begin.store(0, Ordering::SeqCst);
        }
        let new_key = BlockKey::from_bytes(101, b"bucket-evict-new");
        // Ensure new key also lands in bucket 0.
        let new_key = (0..4096u32)
            .map(|i| BlockKey::from_bytes(101, format!("bucket-evict-new-{i}").as_bytes()))
            .find(|k| k.bucket_index(num_buckets) == 0)
            .unwrap_or(new_key);
        let err = arena
            .put(new_key, &payload(200, 256), None, 500, true)
            .expect_err("snapshot failure must surface as InvalidData");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        // Victim directory entry/owner must remain intact and no eviction
        // counted; the victim's data slot must not have been cleared.
        assert_eq!(arena.stats().total_evictions, evictions_before);
        assert_eq!(arena.stats().total_puts, puts_before);
        {
            let bucket = unsafe { &*arena.bucket_ptr(0) };
            let e = &bucket.ways[0];
            assert_ne!(e.flags.load(Ordering::Acquire) & DIR_FLAG_VALID, 0);
            assert_eq!(e.key_lo.load(Ordering::Relaxed), victim.lo);
            assert_eq!(e.key_hi.load(Ordering::Relaxed), victim.hi);
            assert_eq!(e.slot_idx.load(Ordering::Relaxed) as usize, victim_slot);
        }
        // Restoring the seqlock proves the payload/slot was never cleared.
        {
            let header = unsafe { &*(arena.slot_base_ptr(victim_slot) as *const SlotHeader) };
            header.ver_begin.store(victim_prev_ver, Ordering::SeqCst);
        }
        let mut buf = Vec::new();
        assert!(is_hit(arena.get_into(victim, &mut buf)));
        assert_eq!(buf, payload(0, 256));
    }

    #[test]
    fn seqlock_slot_alternating_payload_lengths_under_lock_free_readers() {
        let arena = Arc::new(SlabArena::create(test_config(8)).expect("create arena"));
        let key = BlockKey::from_bytes(0x5151, b"alternating-lengths");
        let lengths = [1usize, 9, 4093, 4096];
        // Prime the slot with a valid initial payload.
        arena
            .put(key, &[0xAAu8; 1], None, 1, false)
            .expect("prime slot");

        let barrier = Arc::new(Barrier::new(4));
        let stop = Arc::new(AtomicBool::new(false));
        let hits = Arc::new(AtomicU64::new(0));

        let mut readers = Vec::new();
        for _ in 0..3 {
            let a = arena.clone();
            let s = stop.clone();
            let h = hits.clone();
            let b = barrier.clone();
            readers.push(thread::spawn(move || {
                b.wait();
                let mut buf = Vec::new();
                while !s.load(Ordering::Relaxed) {
                    match a.get_into(key, &mut buf) {
                        SlabReadOutcome::HitPrimaryDirect { .. }
                        | SlabReadOutcome::HitAssociativeDir { .. } => {
                            assert!(
                                lengths.contains(&buf.len()),
                                "unexpected payload length {}",
                                buf.len()
                            );
                            let tag = buf[0];
                            assert!(tag != 0, "zero tag observed");
                            assert!(
                                buf.iter().all(|&b| b == tag),
                                "torn payload observed across alternating atomic widths"
                            );
                            h.fetch_add(1, Ordering::Relaxed);
                        }
                        SlabReadOutcome::RetryRace | SlabReadOutcome::Miss => {}
                    }
                }
            }));
        }

        let writer = {
            let a = arena.clone();
            let b = barrier.clone();
            thread::spawn(move || {
                b.wait();
                for round in 0..1500usize {
                    let len = lengths[round % lengths.len()];
                    let tag = ((round % 250) + 1) as u8;
                    let payload = vec![tag; len];
                    a.put(key, &payload, None, round as u64 + 2, false)
                        .expect("put alternating length");
                }
            })
        };
        writer.join().unwrap();
        stop.store(true, Ordering::Relaxed);
        for h in readers {
            h.join().unwrap();
        }
        assert!(
            hits.load(Ordering::Relaxed) > 0,
            "lock-free readers must complete valid seqlock reads"
        );
        let mut out = Vec::new();
        assert!(is_hit(arena.get_into(key, &mut out)));
        let expected_len = lengths[1499 % lengths.len()];
        assert_eq!(out.len(), expected_len);
        assert!(out.iter().all(|&b| b == out[0]));
    }
}
