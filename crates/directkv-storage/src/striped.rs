//! Single-node multi-NVMe striping.
//!
//! [`NvmeStripedTier`] owns one [`NvmeTier`] (and therefore one independent
//! `io_uring` ring + DMA pool + slot file) per NVMe directory. A block's disk is
//! chosen **deterministically** from its content key (`BlockKey::ring_token`), so
//! placement is stable across restarts as long as the disk set is unchanged.
//! Batched writes/reads are fanned out across disks concurrently via a scoped
//! thread per disk; each disk's queue is fully independent.

use std::collections::HashSet;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use directkv_core::BlockKey;

use crate::nvme_tier::{
    NvmeBackend, NvmeBatchItem, NvmeConfig, NvmeDeleteOutcome, NvmeStats, NvmeTier,
    SpillWriteResult,
};

pub struct NvmeStripedTier {
    tiers: Vec<Arc<NvmeTier>>,
}

impl NvmeStripedTier {
    /// Open one slab per directory: `config.path` for the primary disk and the
    /// same file name under each `config.extra_dirs` entry. Extra directories
    /// resolving to the same directory as the primary (or each other) are
    /// deduplicated so one slab file is never striped onto itself.
    pub fn open(config: NvmeConfig) -> io::Result<Self> {
        crate::nvme_tier::validate_nvme_config(&config)?;
        let file_name = config
            .path
            .file_name()
            .map(std::ffi::OsStr::to_os_string)
            .unwrap_or_default();
        let primary_dir = config
            .path
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        if !primary_dir.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(&primary_dir);
        }
        let canonical = |p: &PathBuf| std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        let mut seen: HashSet<PathBuf> = HashSet::new();
        seen.insert(canonical(&primary_dir));
        let mut extra_dirs = Vec::with_capacity(config.extra_dirs.len());
        for dir in &config.extra_dirs {
            let _ = std::fs::create_dir_all(dir);
            let canon = canonical(dir);
            if seen.insert(canon) {
                extra_dirs.push(dir.clone());
            }
        }
        let mut pending = Vec::with_capacity(1 + extra_dirs.len());

        // Open every disk with deletion disabled first: if a later disk fails,
        // dropping already-opened tiers must not unlink existing slab data.
        let mut primary_cfg = config.clone();
        primary_cfg.extra_dirs = Vec::new();
        primary_cfg.remove_on_drop = false;
        pending.push(NvmeTier::open(primary_cfg)?);
        for dir in &extra_dirs {
            let mut disk_cfg = config.clone();
            disk_cfg.path = dir.join(&file_name);
            disk_cfg.extra_dirs = Vec::new();
            disk_cfg.remove_on_drop = false;
            pending.push(NvmeTier::open(disk_cfg)?);
        }
        if config.remove_on_drop {
            for tier in &mut pending {
                tier.set_remove_on_drop(true);
            }
        }
        Ok(Self {
            tiers: pending.into_iter().map(Arc::new).collect(),
        })
    }

    pub fn disk_count(&self) -> usize {
        self.tiers.len()
    }

    /// Deterministic disk placement for a content key.
    pub fn placement_disk(&self, key: BlockKey) -> usize {
        (key.ring_token() as usize) % self.tiers.len()
    }

    pub fn tier(&self, disk: usize) -> &Arc<NvmeTier> {
        &self.tiers[disk]
    }

    /// Per-disk counters (write/read bytes and stored keys).
    pub fn disk_stats(&self) -> Vec<NvmeStats> {
        self.tiers.iter().map(|t| t.stats()).collect()
    }

    /// Count of keys assigned to each disk for the given key set (placement
    /// distribution used by benchmarks).
    pub fn placement_counts(&self, keys: &[BlockKey]) -> Vec<usize> {
        let mut counts = vec![0usize; self.tiers.len()];
        for k in keys {
            counts[self.placement_disk(*k)] += 1;
        }
        counts
    }

    /// Fan out per-disk groups across scoped threads and return the first
    /// per-disk error (if any) after every disk thread has finished.
    fn for_each_disk<T: Send>(
        &self,
        groups: Vec<Vec<T>>,
        f: impl Fn(&Arc<NvmeTier>, &[T]) -> io::Result<()> + Sync,
    ) -> io::Result<()> {
        let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.tiers.len());
            for (disk, group) in groups.into_iter().enumerate() {
                if group.is_empty() {
                    continue;
                }
                let tier = self.tiers[disk].clone();
                let f = &f;
                let err_slot = &first_err;
                handles.push(scope.spawn(move || {
                    if let Err(e) = f(&tier, &group) {
                        if let Ok(mut g) = err_slot.lock() {
                            if g.is_none() {
                                *g = Some(e);
                            }
                        }
                    }
                }));
            }
            for h in handles {
                if h.join().is_err() {
                    if let Ok(mut g) = first_err.lock() {
                        if g.is_none() {
                            *g = Some(io::Error::other("disk worker panicked"));
                        }
                    }
                }
            }
        });
        match first_err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Fan out an internal spill batch across disks, returning per-item settled
    /// outcomes so committed keys on healthy disks are released even when
    /// another disk fails.
    pub fn write_spill_batch(&self, items: &[NvmeBatchItem<'_>]) -> SpillWriteResult {
        if self.tiers.len() == 1 {
            return self.tiers[0].write_spill_batch(items);
        }
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); self.tiers.len()];
        for (i, item) in items.iter().enumerate() {
            groups[self.placement_disk(item.key)].push(i);
        }
        let settled = Mutex::new(vec![false; items.len()]);
        let written = AtomicU64::new(0);
        let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
        std::thread::scope(|scope| {
            for (disk, indices) in groups.into_iter().enumerate() {
                if indices.is_empty() {
                    continue;
                }
                let tier = &self.tiers[disk];
                let settled = &settled;
                let written = &written;
                let first_err = &first_err;
                scope.spawn(move || {
                    let batch: Vec<NvmeBatchItem<'_>> = indices
                        .iter()
                        .map(|&i| NvmeBatchItem {
                            key: items[i].key,
                            payload: items[i].payload,
                            payload_crc32c: items[i].payload_crc32c,
                            hlc_ts: items[i].hlc_ts,
                        })
                        .collect();
                    let res = tier.write_spill_batch(&batch);
                    {
                        let mut s = settled.lock().unwrap();
                        for (pos, &orig) in indices.iter().enumerate() {
                            if res.settled.get(pos).copied().unwrap_or(false) {
                                s[orig] = true;
                            }
                        }
                    }
                    written.fetch_add(res.written as u64, Ordering::Relaxed);
                    if let Some(e) = res.error {
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                });
            }
        });
        SpillWriteResult {
            settled: settled.into_inner().unwrap(),
            written: written.load(Ordering::Relaxed) as usize,
            error: first_err.into_inner().unwrap(),
        }
    }

    /// Concurrent per-disk batched verify read with independent scratch buffers.
    pub fn read_batch_verify(&self, keys: &[BlockKey]) -> io::Result<(usize, u64)> {
        let mut groups: Vec<Vec<BlockKey>> = vec![Vec::new(); self.tiers.len()];
        for k in keys {
            groups[self.placement_disk(*k)].push(*k);
        }
        let verified = AtomicU64::new(0);
        let xor_crcs = AtomicU64::new(0);
        self.for_each_disk(groups, |tier, group| {
            let mut scratch = Vec::new();
            let (cnt, xor) = tier.read_batch_verify(group, &mut scratch)?;
            verified.fetch_add(cnt as u64, Ordering::Relaxed);
            xor_crcs.fetch_xor(xor, Ordering::Relaxed);
            Ok(())
        })?;
        Ok((
            verified.load(Ordering::Relaxed) as usize,
            xor_crcs.load(Ordering::Relaxed),
        ))
    }

    /// Minimum GC floor across backing tiers. Used by the engine to detect a
    /// lagging tier after a partial advance so a retry catches it up.
    pub fn min_gc_floor_hlc(&self) -> u64 {
        self.tiers
            .iter()
            .map(|t| t.gc_floor_hlc())
            .min()
            .unwrap_or(0)
    }
}

impl NvmeBackend for NvmeStripedTier {
    fn write_batch(&self, items: &[NvmeBatchItem<'_>]) -> io::Result<usize> {
        if self.tiers.len() == 1 {
            return self.tiers[0].write_batch(items);
        }
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); self.tiers.len()];
        for (i, item) in items.iter().enumerate() {
            groups[self.placement_disk(item.key)].push(i);
        }

        let written = AtomicU64::new(0);
        self.for_each_disk(groups, |tier, indices| {
            let batch: Vec<NvmeBatchItem<'_>> = indices
                .iter()
                .map(|&i| NvmeBatchItem {
                    key: items[i].key,
                    payload: items[i].payload,
                    payload_crc32c: items[i].payload_crc32c,
                    hlc_ts: items[i].hlc_ts,
                })
                .collect();
            let n = tier.write_batch(&batch)?;
            written.fetch_add(n as u64, Ordering::Relaxed);
            Ok(())
        })?;
        Ok(written.load(Ordering::Relaxed) as usize)
    }

    fn write_spill_batch(&self, items: &[NvmeBatchItem<'_>]) -> SpillWriteResult {
        NvmeStripedTier::write_spill_batch(self, items)
    }

    fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>> {
        self.tiers[self.placement_disk(key)].read_one(key, out_buf)
    }

    fn delete(&self, key: BlockKey, hlc_ts: u64) -> io::Result<bool> {
        self.tiers[self.placement_disk(key)].delete(key, hlc_ts)
    }

    fn delete_with_outcome(&self, key: BlockKey, hlc_ts: u64) -> io::Result<NvmeDeleteOutcome> {
        self.tiers[self.placement_disk(key)].delete_with_outcome(key, hlc_ts)
    }

    fn contains(&self, key: BlockKey) -> bool {
        self.tiers[self.placement_disk(key)].contains(key)
    }

    fn recovered_key_states(&self) -> Vec<(BlockKey, u64, Option<u64>)> {
        let mut out = Vec::new();
        for tier in &self.tiers {
            out.extend(tier.recovered_key_states());
        }
        out
    }

    fn exact_tombstone_hlc(&self, key: BlockKey) -> Option<u64> {
        self.tiers[self.placement_disk(key)].exact_tombstone_hlc(key)
    }

    fn gc_floor_hlc(&self) -> u64 {
        self.tiers
            .iter()
            .map(|t| t.gc_floor_hlc())
            .max()
            .unwrap_or(0)
    }

    fn min_gc_floor_hlc(&self) -> u64 {
        NvmeStripedTier::min_gc_floor_hlc(self)
    }

    fn advance_gc_floor_hlc(&self, floor: u64) -> io::Result<()> {
        // Best-effort: advance EVERY tier even if one fails, recording the
        // first error so healthy tiers are not left behind and a retry can
        // catch up the failed tier using the minimum floor.
        let mut first_err: Option<io::Error> = None;
        for tier in &self.tiers {
            if let Err(e) = tier.advance_gc_floor_hlc(floor) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn stats(&self) -> NvmeStats {
        let mut agg = NvmeStats::default();
        for tier in &self.tiers {
            let s = tier.stats();
            agg.is_direct |= s.is_direct;
            agg.total_writes += s.total_writes;
            agg.total_reads += s.total_reads;
            agg.total_bytes_written += s.total_bytes_written;
            agg.total_bytes_read += s.total_bytes_read;
            agg.stored_keys += s.stored_keys;
            agg.compact_errors += s.compact_errors;
            agg.slot_evictions += s.slot_evictions;
            agg.tombstone_prunes += s.tombstone_prunes;
        }
        agg
    }
}
