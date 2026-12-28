//! Single-node multi-NVMe striping.
//!
//! [`NvmeStripedTier`] owns one [`NvmeTier`] (and therefore one independent
//! `io_uring` ring + DMA pool + slot file) per NVMe directory. A block's disk is
//! chosen **deterministically** from its content key (`BlockKey::ring_token`), so
//! placement is stable across restarts as long as the disk set is unchanged.
//! Batched writes/reads are fanned out across disks concurrently via a scoped
//! thread per disk; each disk's queue is fully independent.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use directkv_core::BlockKey;

use crate::nvme_tier::{NvmeBackend, NvmeBatchItem, NvmeConfig, NvmeStats, NvmeTier};

pub struct NvmeStripedTier {
    tiers: Vec<Arc<NvmeTier>>,
}

impl NvmeStripedTier {
    /// Open one slab per directory: `config.path` for the primary disk and the
    /// same file name under each `config.extra_dirs` entry.
    pub fn open(config: NvmeConfig) -> io::Result<Self> {
        let file_name = config
            .path
            .file_name()
            .map(std::ffi::OsStr::to_os_string)
            .unwrap_or_default();
        let mut pending = Vec::with_capacity(1 + config.extra_dirs.len());

        // Open every disk with deletion disabled first: if a later disk fails,
        // dropping already-opened tiers must not unlink existing slab data.
        let mut primary_cfg = config.clone();
        primary_cfg.remove_on_drop = false;
        pending.push(NvmeTier::open(primary_cfg)?);
        for dir in &config.extra_dirs {
            let mut disk_cfg = config.clone();
            disk_cfg.path = dir.join(&file_name);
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

    /// Concurrent per-disk batched verify read with independent scratch buffers.
    pub fn read_batch_verify(&self, keys: &[BlockKey]) -> io::Result<(usize, u64)> {
        let mut groups: Vec<Vec<BlockKey>> = vec![Vec::new(); self.tiers.len()];
        for k in keys {
            groups[self.placement_disk(*k)].push(*k);
        }
        let verified = AtomicU64::new(0);
        let xor_crcs = AtomicU64::new(0);
        let first_err: Mutex<Option<io::Error>> = Mutex::new(None);

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.tiers.len());
            for (disk, group) in groups.into_iter().enumerate() {
                if group.is_empty() {
                    continue;
                }
                let tier = self.tiers[disk].clone();
                let verified = &verified;
                let xor_crcs = &xor_crcs;
                let err_slot = &first_err;
                handles.push(scope.spawn(move || {
                    let mut scratch = Vec::new();
                    match tier.read_batch_verify(&group, &mut scratch) {
                        Ok((cnt, xor)) => {
                            verified.fetch_add(cnt as u64, Ordering::Relaxed);
                            xor_crcs.fetch_xor(xor, Ordering::Relaxed);
                        }
                        Err(e) => {
                            if let Ok(mut g) = err_slot.lock() {
                                if g.is_none() {
                                    *g = Some(e);
                                }
                            }
                        }
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok((
            verified.load(Ordering::Relaxed) as usize,
            xor_crcs.load(Ordering::Relaxed),
        ))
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
        let first_err: Mutex<Option<io::Error>> = Mutex::new(None);

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.tiers.len());
            for (disk, indices) in groups.into_iter().enumerate() {
                if indices.is_empty() {
                    continue;
                }
                let tier = self.tiers[disk].clone();
                let written = &written;
                let err_slot = &first_err;
                handles.push(scope.spawn(move || {
                    let batch: Vec<NvmeBatchItem<'_>> = indices
                        .iter()
                        .map(|&i| NvmeBatchItem {
                            key: items[i].key,
                            payload: items[i].payload,
                            payload_crc32c: items[i].payload_crc32c,
                            hlc_ts: items[i].hlc_ts,
                        })
                        .collect();
                    match tier.write_batch(&batch) {
                        Ok(n) => {
                            written.fetch_add(n as u64, Ordering::Relaxed);
                        }
                        Err(e) => {
                            if let Ok(mut g) = err_slot.lock() {
                                if g.is_none() {
                                    *g = Some(e);
                                }
                            }
                        }
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok(written.load(Ordering::Relaxed) as usize)
    }

    fn read_one(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<(u32, u64)>> {
        self.tiers[self.placement_disk(key)].read_one(key, out_buf)
    }

    fn delete(&self, key: BlockKey) -> io::Result<bool> {
        self.tiers[self.placement_disk(key)].delete(key)
    }

    fn contains(&self, key: BlockKey) -> bool {
        self.tiers[self.placement_disk(key)].contains(key)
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
        }
        agg
    }
}
