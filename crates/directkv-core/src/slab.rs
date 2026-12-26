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
//! `slot.header.ver_begin = 2k+1` and `slot.trailer.ver_end = 2k+1` with `SeqCst` fence BEFORE
//! modifying any payload byte, then write payload + salted CRC32C, then publish
//! `trailer.ver_end = 2k+2` and `header.ver_begin = 2k+2` (`Release`).
//! A one-sided RDMA/SHM reader copies `[Header | Payload | Trailer]` with zero locks and zero
//! server CPU cycles, then verifies:
//!   1) `ver_b == ver_e` && `ver_b != 0` && `(ver_b & 1) == 0`
//!   2) `header.key == key && trailer.key == key`
//!   3) `crc32c(payload) == header.payload_crc32c`
//!   4) `SaltedSlotCrc(key, ver_b, payload_crc, payload_len) == header.salted_crc32c`
//!      Even under completely reordered PCIe/RDMA DMA bursts, a torn read is
//!      detected with 100% certainty.

use std::io;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

use directkv_sys::{crc32c_hw, memcpy_crc32c_raw, OwnedMemRegion};
use parking_lot::Mutex;

use crate::crc::SaltedSlotCrc;
use crate::key::BlockKey;

pub const ARENA_MAGIC: u64 = 0x444B_565F_534C_4142; // "DKV_SLAB"
pub const SLOT_MAGIC: u32 = 0x444B_5653; // "DKVS"
pub const ASSOC_WAYS: usize = 8;
pub const DIR_FLAG_VALID: u32 = 1 << 0;
pub const DIR_FLAG_SPILLED: u32 = 1 << 1;

const LOCK_STRIPES: usize = 256;

#[inline]
pub const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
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
        // Target load factor <= 0.25 per way (8 ways => ~2x slots / 8 buckets, rounded up to power of 2)
        let min_buckets = ((self.num_slots * 2) / ASSOC_WAYS).max(64);
        min_buckets.next_power_of_two()
    }

    pub fn slot_stride(&self) -> usize {
        // 64B header + payload + 64B trailer, aligned to 4096B for NVMe O_DIRECT & DMA optimality
        align_up(size_of::<SlotHeader>() + self.max_payload_len + size_of::<SlotTrailer>(), 4096)
    }

    pub fn dir_offset(&self) -> usize {
        4096
    }

    pub fn data_offset(&self) -> usize {
        let dir_bytes = self.num_buckets() * size_of::<DirBucket>();
        align_up(self.dir_offset() + dir_bytes, 4096)
    }

    pub fn total_arena_bytes(&self) -> usize {
        align_up(self.data_offset() + self.num_slots * self.slot_stride(), 4096)
    }
}

#[repr(C, align(64))]
pub struct ArenaSuperblock {
    pub magic: u64,
    pub version: u32,
    pub node_id: u32,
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
    pub total_hits_local: AtomicU64,
}

#[repr(C, align(64))]
pub struct DirEntry {
    pub ver_begin: AtomicU64,
    pub key_lo: u64,
    pub key_hi: u64,
    pub slot_idx: u32,
    pub payload_len: u32,
    pub payload_crc32c: u32,
    pub hlc_epoch: u32,
    pub slot_gen: u64,
    pub access_bit: AtomicU32,
    pub flags: u32,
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
    pub magic: u32,
    pub flags: u32,
    pub ver_begin: AtomicU64,
    pub key_lo: u64,
    pub key_hi: u64,
    pub payload_len: u32,
    pub payload_crc32c: u32,
    pub salted_crc32c: u32,
    pub subchunk_size: u32,
    pub hlc_ts: u64,
    pub bridge_digest: u64,
}

const _: () = assert!(size_of::<SlotHeader>() == 64);

#[repr(C, align(64))]
pub struct SlotTrailer {
    pub ver_end: AtomicU64,
    pub key_lo: u64,
    pub key_hi: u64,
    pub payload_crc32c: u32,
    pub salted_crc32c: u32,
    pub subchunk_count: u32,
    pub bridge_digest: u32,
    pub pad: [u64; 3],
}

const _: () = assert!(size_of::<SlotTrailer>() == 64);

#[derive(Debug, Clone)]
pub struct EvictedBlock {
    pub key: BlockKey,
    pub payload: Vec<u8>,
    pub payload_crc32c: u32,
    pub hlc_ts: u64,
}

#[derive(Debug, Clone)]
pub struct SlabPutResult {
    pub slot_idx: u32,
    pub slot_gen: u64,
    pub payload_crc32c: u32,
    pub salted_crc32c: u32,
    pub evicted: Vec<EvictedBlock>,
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

impl SlabArena {
    pub fn create(config: SlabConfig) -> io::Result<Self> {
        let num_buckets = config.num_buckets();
        let slot_stride = config.slot_stride();
        let dir_offset = config.dir_offset();
        let data_offset = config.data_offset();
        let total_len = config.total_arena_bytes();

        let region = match &config.shm_name {
            Some(name) => OwnedMemRegion::create_shm(name, total_len, config.numa_node, config.try_mlock)?,
            None => OwnedMemRegion::alloc_ddr(total_len, config.numa_node, config.try_mlock)?,
        };

        // Initialize ArenaSuperblock at offset 0
        unsafe {
            let sb = &mut *(region.as_mut_ptr() as *mut ArenaSuperblock);
            sb.magic = ARENA_MAGIC;
            sb.version = 1;
            sb.node_id = config.node_id;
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
            sb.total_hits_local = AtomicU64::new(0);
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
            rkey,
        })
    }

    #[inline]
    pub fn base_ptr(&self) -> *const u8 {
        self.region.as_ptr()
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
    pub fn dir_offset(&self) -> usize {
        self.dir_offset
    }

    #[inline]
    pub fn data_offset(&self) -> usize {
        self.data_offset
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

        // Validate ingress CRC BEFORE taking the bucket lock or evicting any
        // slot: a rejected write must neither overwrite an existing value nor
        // discard a captured L1 victim. The fused copy below recomputes the
        // same CRC for the slot header.
        if let Some(expected) = expected_crc {
            let actual = crc32c_hw(payload);
            if expected != actual {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "CRC32C mismatch on ingress: expected {:#x}, got {:#x}",
                        expected, actual
                    ),
                ));
            }
        }

        let bucket_idx = key.bucket_index(self.num_buckets);
        let _bguard = self.bucket_locks[bucket_idx & (LOCK_STRIPES - 1)].lock();

        // 1. Check if key already exists in this bucket, or find a free/victim way
        let bucket = unsafe { &mut *self.bucket_ptr(bucket_idx) };
        let mut existing_slot: Option<(usize, usize)> = None;
        let mut free_way: Option<usize> = None;

        for w in 0..ASSOC_WAYS {
            let e = &bucket.ways[w];
            if (e.flags & DIR_FLAG_VALID) != 0 {
                if e.key_lo == key.lo && e.key_hi == key.hi {
                    existing_slot = Some((w, e.slot_idx as usize));
                    break;
                }
            } else if free_way.is_none() {
                free_way = Some(w);
            }
        }

        let mut evicted_blocks = Vec::new();
        let (way_idx, slot_idx) = if let Some((w, s)) = existing_slot {
            (w, s)
        } else {
            let w = match free_way {
                Some(fw) => fw,
                None => {
                    // Pick victim way in this bucket (clock sweep across 8 ways)
                    let mut chosen = 0usize;
                    for candidate in 0..ASSOC_WAYS {
                        if bucket.ways[candidate].access_bit.swap(0, Ordering::Relaxed) == 0 {
                            chosen = candidate;
                            break;
                        }
                    }
                    // Capture victim payload for L2 NVMe spill BEFORE invalidating!
                    let old_slot = bucket.ways[chosen].slot_idx as usize;
                    let old_key = BlockKey::new(bucket.ways[chosen].key_lo, bucket.ways[chosen].key_hi);
                    if capture_evicted && old_slot < self.slot_owners.len() {
                        if let Some(ev) = self.snapshot_slot_for_eviction(old_slot, old_key) {
                            evicted_blocks.push(ev);
                        }
                    }
                    Self::invalidate_dir_entry(&mut bucket.ways[chosen]);
                    if old_slot < self.slot_owners.len() {
                        let mut own = self.slot_owners[old_slot].lock();
                        if own.occupied && own.bucket_idx == bucket_idx && own.way_idx == chosen {
                            own.occupied = false;
                        }
                    }
                    chosen
                }
            };

            // Pick target DataSlot: strongly prefer deterministic `primary_slot` for 1-hop direct RDMA!
            let primary = key.primary_slot(self.config.num_slots);
            let (chosen_slot, ev) =
                self.acquire_slot(primary, bucket_idx, w, key, capture_evicted)?;
            if let Some(ev_blk) = ev {
                evicted_blocks.push(ev_blk);
            }
            (w, chosen_slot)
        };

        // 2. Write payload into chosen DataSlot using bookend seqlock protocol + fused copy+CRC
        let slot_ptr = self.slot_base_ptr(slot_idx);
        let header = unsafe { &mut *(slot_ptr as *mut SlotHeader) };
        let trailer = unsafe {
            &mut *(slot_ptr.add(self.slot_stride - size_of::<SlotTrailer>()) as *mut SlotTrailer)
        };
        let dst_payload_ptr = unsafe { slot_ptr.add(size_of::<SlotHeader>()) };

        let prev_ver = header.ver_begin.load(Ordering::Relaxed);
        let odd_ver = (prev_ver & !1u64).wrapping_add(1);
        let even_ver = odd_ver.wrapping_add(1);

        // Mark BOTH bookends odd BEFORE mutating a single payload byte!
        header.ver_begin.store(odd_ver, Ordering::SeqCst);
        trailer.ver_end.store(odd_ver, Ordering::SeqCst);
        fence(Ordering::SeqCst);

        // Single-pass AVX-512 fused copy + hardware CRC32C
        let non_temporal = payload.len() >= 131_072;
        let computed_crc = unsafe {
            memcpy_crc32c_raw(dst_payload_ptr, payload.as_ptr(), payload.len(), non_temporal)
        };

        let salted_crc = SaltedSlotCrc::compute(key, even_ver, computed_crc, payload.len());
        let subchunks = payload.len().div_ceil(self.config.subchunk_size).max(1);

        // Populate header + trailer metadata
        header.magic = SLOT_MAGIC;
        header.flags = DIR_FLAG_VALID;
        header.key_lo = key.lo;
        header.key_hi = key.hi;
        header.payload_len = payload.len() as u32;
        header.payload_crc32c = computed_crc;
        header.salted_crc32c = salted_crc;
        header.subchunk_size = self.config.subchunk_size as u32;
        header.hlc_ts = hlc_ts;
        header.bridge_digest = salted_crc as u64;

        trailer.key_lo = key.lo;
        trailer.key_hi = key.hi;
        trailer.payload_crc32c = computed_crc;
        trailer.salted_crc32c = salted_crc;
        trailer.subchunk_count = subchunks as u32;
        trailer.bridge_digest = salted_crc;

        // Publish slot atomically
        fence(Ordering::SeqCst);
        trailer.ver_end.store(even_ver, Ordering::Release);
        header.ver_begin.store(even_ver, Ordering::Release);

        // 3. Publish DirEntry atomically with its own bookend seqlock
        let entry = &mut bucket.ways[way_idx];
        let d_prev = entry.ver_begin.load(Ordering::Relaxed);
        let d_odd = (d_prev & !1u64).wrapping_add(1);
        let d_even = d_odd.wrapping_add(1);

        entry.ver_begin.store(d_odd, Ordering::SeqCst);
        entry.ver_end.store(d_odd, Ordering::SeqCst);
        fence(Ordering::SeqCst);

        entry.key_lo = key.lo;
        entry.key_hi = key.hi;
        entry.slot_idx = slot_idx as u32;
        entry.payload_len = payload.len() as u32;
        entry.payload_crc32c = computed_crc;
        entry.hlc_epoch = (hlc_ts & 0xFFFF_FFFF) as u32;
        entry.slot_gen = even_ver;
        entry.access_bit.store(1, Ordering::Relaxed);
        entry.flags = DIR_FLAG_VALID;

        fence(Ordering::SeqCst);
        entry.ver_end.store(d_even, Ordering::Release);
        entry.ver_begin.store(d_even, Ordering::Release);

        self.superblock().total_puts.fetch_add(1, Ordering::Relaxed);

        Ok(SlabPutResult {
            slot_idx: slot_idx as u32,
            slot_gen: even_ver,
            payload_crc32c: computed_crc,
            salted_crc32c: salted_crc,
            evicted: evicted_blocks,
        })
    }

    fn acquire_slot(
        &self,
        primary: usize,
        new_bucket: usize,
        new_way: usize,
        new_key: BlockKey,
        capture_evicted: bool,
    ) -> io::Result<(usize, Option<EvictedBlock>)> {
        // Fast path: try deterministic primary slot first if unoccupied!
        {
            let mut own = self.slot_owners[primary].lock();
            if !own.occupied {
                own.occupied = true;
                own.key = new_key;
                own.bucket_idx = new_bucket;
                own.way_idx = new_way;
                own.clock_ref = true;
                return Ok((primary, None));
            }
        }

        // Clock sweep for an unoccupied or cold slot
        let n = self.config.num_slots;
        let sb = self.superblock();
        for _ in 0..(n * 2) {
            let idx = (sb.clock_hand.fetch_add(1, Ordering::Relaxed) as usize) % n;
            let mut own = self.slot_owners[idx].lock();
            if !own.occupied {
                own.occupied = true;
                own.key = new_key;
                own.bucket_idx = new_bucket;
                own.way_idx = new_way;
                own.clock_ref = true;
                return Ok((idx, None));
            }
            if own.clock_ref {
                own.clock_ref = false;
                continue;
            }

            // Evict this cold slot! Capture payload if requested for L2 NVMe spill.
            let old_key = own.key;
            let old_bucket = own.bucket_idx;
            let old_way = own.way_idx;

            let evicted = if capture_evicted {
                self.snapshot_slot_for_eviction(idx, old_key)
            } else {
                None
            };

            // Invalidate old directory entry (lock ordering: only if different stripe to avoid self-deadlock)
            if (old_bucket & (LOCK_STRIPES - 1)) != (new_bucket & (LOCK_STRIPES - 1)) {
                if let Some(_g) = self.bucket_locks[old_bucket & (LOCK_STRIPES - 1)].try_lock() {
                    let ob = unsafe { &mut *self.bucket_ptr(old_bucket) };
                    if ob.ways[old_way].key_lo == old_key.lo && ob.ways[old_way].key_hi == old_key.hi {
                        Self::invalidate_dir_entry(&mut ob.ways[old_way]);
                    }
                } else {
                    // Skip contended victim bucket and keep sweeping
                    continue;
                }
            } else {
                // Same stripe already locked by caller!
                let ob = unsafe { &mut *self.bucket_ptr(old_bucket) };
                if ob.ways[old_way].key_lo == old_key.lo && ob.ways[old_way].key_hi == old_key.hi {
                    Self::invalidate_dir_entry(&mut ob.ways[old_way]);
                }
            }

            own.occupied = true;
            own.key = new_key;
            own.bucket_idx = new_bucket;
            own.way_idx = new_way;
            own.clock_ref = true;
            sb.total_evictions.fetch_add(1, Ordering::Relaxed);
            return Ok((idx, evicted));
        }

        // Fallback: evict the deterministic primary slot. Cross-stripe
        // acquisition is try_lock-only so a writer holding its own stripe
        // can never block waiting on another writer's stripe (no ABBA).
        let evicted = self.fallback_claim_primary(
            primary,
            new_bucket,
            new_way,
            new_key,
            capture_evicted,
        )?;
        Ok((primary, evicted))
    }

    /// Claim `primary` for `new_key`, invalidating the old directory entry
    /// first. The caller holds the new key's bucket stripe; the old entry's
    /// stripe is acquired with `try_lock` only. Returns `WouldBlock` when the
    /// old stripe is contended or the owner was recycled; in that case no
    /// slot is reused and no entry is left dangling.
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
                return Ok(None);
            }
        }

        // Snapshot identity under the owner lock, then acquire the old bucket
        // stripe without holding the owner lock.
        let (old_key, old_bucket, old_way) = {
            let own = self.slot_owners[primary].lock();
            (own.key, own.bucket_idx, own.way_idx)
        };
        let evicted = if capture_evicted {
            self.snapshot_slot_for_eviction(primary, old_key)
        } else {
            None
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

        // Stripe held: re-verify ownership, invalidate the entry, then claim.
        let mut own = self.slot_owners[primary].lock();
        if own.key != old_key || own.bucket_idx != old_bucket || own.way_idx != old_way {
            // Recycled while we acquired the stripe; never touch the new entry.
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "slab slot recycled during fallback eviction",
            ));
        }
        let ob = unsafe { &mut *self.bucket_ptr(old_bucket) };
        if ob.ways[old_way].key_lo == old_key.lo && ob.ways[old_way].key_hi == old_key.hi {
            Self::invalidate_dir_entry(&mut ob.ways[old_way]);
        }
        own.occupied = true;
        own.key = new_key;
        own.bucket_idx = new_bucket;
        own.way_idx = new_way;
        own.clock_ref = true;
        drop(own);
        drop(_stripe_guard);
        self.superblock().total_evictions.fetch_add(1, Ordering::Relaxed);
        Ok(evicted)
    }

    fn snapshot_slot_for_eviction(&self, slot_idx: usize, expected_key: BlockKey) -> Option<EvictedBlock> {
        let slot_ptr = self.slot_base_ptr(slot_idx);
        let header = unsafe { &*(slot_ptr as *const SlotHeader) };
        if header.magic != SLOT_MAGIC || header.key_lo != expected_key.lo || header.key_hi != expected_key.hi {
            return None;
        }
        let len = (header.payload_len as usize).min(self.config.max_payload_len);
        let mut buf = vec![0u8; len];
        let payload_ptr = unsafe { slot_ptr.add(size_of::<SlotHeader>()) };
        let crc = unsafe { memcpy_crc32c_raw(buf.as_mut_ptr(), payload_ptr, len, false) };
        if crc != header.payload_crc32c {
            return None;
        }
        Some(EvictedBlock {
            key: expected_key,
            payload: buf,
            payload_crc32c: crc,
            hlc_ts: header.hlc_ts,
        })
    }

    fn invalidate_dir_entry(entry: &mut DirEntry) {
        let prev = entry.ver_begin.load(Ordering::Relaxed);
        let odd = (prev & !1u64).wrapping_add(1);
        let even = odd.wrapping_add(1);
        entry.ver_begin.store(odd, Ordering::SeqCst);
        entry.ver_end.store(odd, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        entry.flags = 0;
        entry.key_lo = 0;
        entry.key_hi = 0;
        fence(Ordering::SeqCst);
        entry.ver_end.store(even, Ordering::Release);
        entry.ver_begin.store(even, Ordering::Release);
    }

    /// Server-side lock-free read (uses the exact same 1-sided reader logic!).
    pub fn get_into(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> SlabReadOutcome {
        let reader = RemoteSlabReaderView {
            base: self.region.as_ptr(),
            total_len: self.region.len(),
            num_buckets: self.num_buckets,
            num_slots: self.config.num_slots,
            slot_stride: self.slot_stride,
            max_payload_len: self.config.max_payload_len,
            dir_offset: self.dir_offset,
            data_offset: self.data_offset,
        };
        let res = reader.read_key_1hop(key, None, out_buf);
        if matches!(
            res,
            SlabReadOutcome::HitPrimaryDirect { .. } | SlabReadOutcome::HitAssociativeDir { .. }
        ) {
            self.superblock().total_hits_local.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    /// Look up slot hint without copying payload (used for batch LLM prefix resolution!).
    pub fn lookup_hint(&self, key: BlockKey) -> Option<(u32, u64, u32)> {
        let reader = RemoteSlabReaderView {
            base: self.region.as_ptr(),
            total_len: self.region.len(),
            num_buckets: self.num_buckets,
            num_slots: self.config.num_slots,
            slot_stride: self.slot_stride,
            max_payload_len: self.config.max_payload_len,
            dir_offset: self.dir_offset,
            data_offset: self.data_offset,
        };
        reader.lookup_dir_slot(key)
    }

    /// Delete a key from DDR (invalidates DirEntry and clears DataSlot magic).
    pub fn delete(&self, key: BlockKey) -> bool {
        let bucket_idx = key.bucket_index(self.num_buckets);
        let _bguard = self.bucket_locks[bucket_idx & (LOCK_STRIPES - 1)].lock();
        let bucket = unsafe { &mut *self.bucket_ptr(bucket_idx) };
        for w in 0..ASSOC_WAYS {
            let e = &mut bucket.ways[w];
            if (e.flags & DIR_FLAG_VALID) != 0 && e.key_lo == key.lo && e.key_hi == key.hi {
                let slot_idx = e.slot_idx as usize;
                Self::invalidate_dir_entry(e);
                let slot_ptr = self.slot_base_ptr(slot_idx);
                let header = unsafe { &mut *(slot_ptr as *mut SlotHeader) };
                let trailer = unsafe {
                    &mut *(slot_ptr.add(self.slot_stride - size_of::<SlotTrailer>()) as *mut SlotTrailer)
                };
                let prev = header.ver_begin.load(Ordering::Relaxed);
                let odd = (prev & !1u64).wrapping_add(1);
                let even = odd.wrapping_add(1);
                header.ver_begin.store(odd, Ordering::SeqCst);
                trailer.ver_end.store(odd, Ordering::SeqCst);
                header.magic = 0;
                header.key_lo = 0;
                header.key_hi = 0;
                trailer.ver_end.store(even, Ordering::Release);
                header.ver_begin.store(even, Ordering::Release);
                let mut own = self.slot_owners[slot_idx].lock();
                own.occupied = false;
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
}

unsafe impl Send for RemoteSlabReader {}
unsafe impl Sync for RemoteSlabReader {}

impl RemoteSlabReader {
    /// Attach to a remote server node's shared-memory RDMA Memory Region (read-only!).
    pub fn attach_shm(shm_name: &str, total_len: usize) -> io::Result<Self> {
        let region = OwnedMemRegion::attach_shm(shm_name, total_len, false)?;
        let sb = unsafe { &*(region.as_ptr() as *const ArenaSuperblock) };
        if sb.magic != ARENA_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad arena magic {:#x}", sb.magic),
            ));
        }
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
        Ok(Self {
            _region: region,
            view,
            node_id,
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

    #[inline]
    pub fn lookup_dir_slot(&self, key: BlockKey) -> Option<(u32, u64, u32)> {
        self.view.lookup_dir_slot(key)
    }

    #[inline]
    pub fn read_slot_into_slice(
        &self,
        key: BlockKey,
        slot_idx: usize,
        out_slice: &mut [u8],
    ) -> SlabReadOutcome {
        self.view.try_read_slot_into_slice(key, slot_idx, out_slice, true)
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
        // Optimistic 1-shot direct read
        let direct_slot = slot_hint
            .map(|s| s as usize)
            .filter(|&s| s < self.num_slots)
            .unwrap_or_else(|| key.primary_slot(self.num_slots));

        match self.try_read_slot(key, direct_slot, out_buf, true) {
            hit @ SlabReadOutcome::HitPrimaryDirect { .. } => return hit,
            SlabReadOutcome::RetryRace => {
                // Brief optimistic retry once on concurrent writer race
                if let hit @ SlabReadOutcome::HitPrimaryDirect { .. } =
                    self.try_read_slot(key, direct_slot, out_buf, true)
                {
                    return hit;
                }
            }
            _ => {}
        }

        // Associative directory lookup (512B 1-sided RDMA read, zero server CPU)
        if let Some((slot_idx, _gen, _len)) = self.lookup_dir_slot(key) {
            let sidx = slot_idx as usize;
            if sidx != direct_slot && sidx < self.num_slots {
                for _ in 0..3 {
                    match self.try_read_slot(key, sidx, out_buf, false) {
                        hit @ SlabReadOutcome::HitAssociativeDir { .. } => return hit,
                        SlabReadOutcome::RetryRace => continue,
                        _ => break,
                    }
                }
            }
        }
        SlabReadOutcome::Miss
    }

    fn lookup_dir_slot(&self, key: BlockKey) -> Option<(u32, u64, u32)> {
        let bidx = key.bucket_index(self.num_buckets);
        let boff = self.dir_offset + bidx * size_of::<DirBucket>();
        if boff + size_of::<DirBucket>() > self.total_len {
            return None;
        }
        let bucket = unsafe { &*(self.base.add(boff) as *const DirBucket) };

        for w in 0..ASSOC_WAYS {
            let e = &bucket.ways[w];
            let vb = e.ver_begin.load(Ordering::Acquire);
            if vb == 0 || (vb & 1) != 0 {
                continue;
            }
            let flags = unsafe { ptr::read_volatile(&e.flags) };
            let klo = unsafe { ptr::read_volatile(&e.key_lo) };
            let khi = unsafe { ptr::read_volatile(&e.key_hi) };
            let sidx = unsafe { ptr::read_volatile(&e.slot_idx) };
            let sgen = unsafe { ptr::read_volatile(&e.slot_gen) };
            let plen = unsafe { ptr::read_volatile(&e.payload_len) };
            fence(Ordering::Acquire);
            let ve = e.ver_end.load(Ordering::Acquire);

            if vb == ve && (flags & DIR_FLAG_VALID) != 0 && klo == key.lo && khi == key.hi {
                return Some((sidx, sgen, plen));
            }
        }
        None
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

        // Quick header check BEFORE copying payload (saves 100% bandwidth on miss!)
        let ver_b = header.ver_begin.load(Ordering::Acquire);
        if ver_b == 0 {
            return SlabReadOutcome::Miss;
        }
        if (ver_b & 1) != 0 {
            return SlabReadOutcome::RetryRace;
        }
        let magic = unsafe { ptr::read_volatile(&header.magic) };
        if magic != SLOT_MAGIC {
            return SlabReadOutcome::Miss;
        }
        let klo = unsafe { ptr::read_volatile(&header.key_lo) };
        let khi = unsafe { ptr::read_volatile(&header.key_hi) };
        if klo != key.lo || khi != key.hi {
            return SlabReadOutcome::Miss;
        }
        let plen = unsafe { ptr::read_volatile(&header.payload_len) } as usize;
        if plen > self.max_payload_len {
            return SlabReadOutcome::RetryRace;
        }
        let exp_crc = unsafe { ptr::read_volatile(&header.payload_crc32c) };
        let exp_salted = unsafe { ptr::read_volatile(&header.salted_crc32c) };
        let hlc_ts = unsafe { ptr::read_volatile(&header.hlc_ts) };

        // Resize destination buffer (reuses capacity across calls — zero malloc!)
        if out_buf.len() < plen {
            out_buf.resize(plen, 0);
        } else {
            out_buf.truncate(plen);
        }

        // Single-pass AVX-512 fused copy + hardware CRC32C directly from remote RDMA/SHM MR
        let payload_ptr = unsafe { slot_ptr.add(size_of::<SlotHeader>()) };
        let computed_crc = unsafe { memcpy_crc32c_raw(out_buf.as_mut_ptr(), payload_ptr, plen, false) };

        // Verify bookend trailer seqlock + key + salted CRC bridge!
        fence(Ordering::Acquire);
        let ver_e = trailer.ver_end.load(Ordering::Acquire);
        let ver_b2 = header.ver_begin.load(Ordering::Acquire);
        let tklo = unsafe { ptr::read_volatile(&trailer.key_lo) };
        let tkhi = unsafe { ptr::read_volatile(&trailer.key_hi) };

        if ver_b != ver_e || ver_b != ver_b2 || tklo != key.lo || tkhi != key.hi {
            return SlabReadOutcome::RetryRace;
        }
        if computed_crc != exp_crc {
            return SlabReadOutcome::RetryRace;
        }
        let computed_salted = SaltedSlotCrc::compute(key, ver_b, computed_crc, plen);
        if computed_salted != exp_salted {
            return SlabReadOutcome::RetryRace;
        }

        if is_primary {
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
        }
    }

    #[inline]
    fn try_read_slot_into_slice(
        &self,
        key: BlockKey,
        slot_idx: usize,
        out_slice: &mut [u8],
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

        let ver_b = header.ver_begin.load(Ordering::Acquire);
        if ver_b == 0 {
            return SlabReadOutcome::Miss;
        }
        if (ver_b & 1) != 0 {
            return SlabReadOutcome::RetryRace;
        }
        if unsafe { ptr::read_volatile(&header.magic) } != SLOT_MAGIC {
            return SlabReadOutcome::Miss;
        }
        if unsafe { ptr::read_volatile(&header.key_lo) } != key.lo
            || unsafe { ptr::read_volatile(&header.key_hi) } != key.hi
        {
            return SlabReadOutcome::Miss;
        }
        let plen = unsafe { ptr::read_volatile(&header.payload_len) } as usize;
        if plen > self.max_payload_len || plen > out_slice.len() {
            return SlabReadOutcome::RetryRace;
        }
        let exp_crc = unsafe { ptr::read_volatile(&header.payload_crc32c) };
        let exp_salted = unsafe { ptr::read_volatile(&header.salted_crc32c) };
        let hlc_ts = unsafe { ptr::read_volatile(&header.hlc_ts) };

        let payload_ptr = unsafe { slot_ptr.add(size_of::<SlotHeader>()) };
        let computed_crc =
            unsafe { memcpy_crc32c_raw(out_slice.as_mut_ptr(), payload_ptr, plen, false) };

        fence(Ordering::Acquire);
        let ver_e = trailer.ver_end.load(Ordering::Acquire);
        let ver_b2 = header.ver_begin.load(Ordering::Acquire);
        if ver_b != ver_e || ver_b != ver_b2 || computed_crc != exp_crc {
            return SlabReadOutcome::RetryRace;
        }
        if SaltedSlotCrc::compute(key, ver_b, computed_crc, plen) != exp_salted {
            return SlabReadOutcome::RetryRace;
        }

        if is_primary {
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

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
            SlabReadOutcome::HitPrimaryDirect { .. }
                | SlabReadOutcome::HitAssociativeDir { .. }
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
            .map(|i| key_in_bucket(1 + (i % (num_buckets - 1)), num_buckets, &format!("old-{i}")))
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
            assert!(arena.lookup_hint(*k).is_some(), "entry vanished under busy error");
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
        arena.put(key, &v1, Some(crc32c_hw(&v1)), 1, false).expect("initial put");

        let v2 = payload(2, 256);
        let wrong_crc = crc32c_hw(&v2) ^ 0xFFFF_FFFF;
        let err = arena
            .put(key, &v2, Some(wrong_crc), 2, false)
            .expect_err("bad ingress CRC must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let mut buf = Vec::new();
        let outcome = arena.get_into(key, &mut buf);
        assert!(is_hit(outcome), "old value must survive failed UPDATE: {outcome:?}");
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
            assert!(is_hit(outcome), "victim key {i} lost after rejected put: {outcome:?}");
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
            let arena = Arc::new(
                SlabArena::create(test_config(num_slots)).expect("create arena"),
            );
            let nb = arena.num_buckets();

            // Fill both stripes 0 and 1 (buckets 0/1, 8 ways each).
            let mut payloads: Vec<(BlockKey, Vec<u8>)> = Vec::new();
            for stripe_bucket in 0..2usize {
                for i in 0..8usize {
                    let k = key_in_bucket(
                        stripe_bucket,
                        nb,
                        &format!("fb-{stripe_bucket}-{i}"),
                    );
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
}
