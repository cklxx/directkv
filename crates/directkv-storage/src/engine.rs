//! Unified Two-Tier StorageEngine:
//! - **L1 Tier**: NUMA-pinned Hugepage DDR `SlabArena` (directly exposed as RDMA/SHM MR!)
//! - **L2 Tier**: Async `io_uring` + `O_DIRECT` NVMe Cold Tier with automatic DDR eviction spill,
//!   zero-visibility-gap in-flight spill buffer, and lossless on-demand promotion back into L1 RDMA DDR!

use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use directkv_core::slab::EvictedBlock;
use directkv_core::{BlockKey, SlabArena, SlabConfig, SlabPutResult, SlabReadOutcome, SlabStatsSnapshot};
use parking_lot::{Condvar, Mutex, RwLock};

use crate::nvme_tier::{NvmeBackend, NvmeBatchItem, NvmeConfig, NvmeStats, NvmeTier};
use crate::striped::NvmeStripedTier;

#[derive(Debug, Clone)]
pub struct StorageConfig {
    pub slab: SlabConfig,
    pub nvme: Option<NvmeConfig>,
    pub spill_batch_size: usize,
}

#[derive(Debug, Clone)]
pub struct GetResult {
    pub len: usize,
    pub crc32c: u32,
    pub hlc_ts: u64,
    pub slot_idx: u32,
    pub slot_gen: u64,
    pub promoted_from_nvme: bool,
}

#[derive(Debug, Clone, Default)]
pub struct StorageMetrics {
    pub slab: SlabStatsSnapshot,
    pub nvme: Option<NvmeStats>,
    pub l1_hits: u64,
    pub l2_promotions: u64,
    pub misses: u64,
    pub async_spills: u64,
}

struct SpillQueue {
    buf: Mutex<VecDeque<BlockKey>>,
    cv: Condvar,
}

pub struct StorageEngine {
    pub slab: Arc<SlabArena>,
    pub nvme: Option<Arc<dyn NvmeBackend>>,
    spill_q: Arc<SpillQueue>,
    /// Guarantees ZERO visibility gap between L1 DDR eviction and L2 NVMe `io_uring` commit!
    in_flight_spills: Arc<RwLock<HashMap<BlockKey, EvictedBlock>>>,
    shutdown: Arc<AtomicBool>,
    spiller_thread: Mutex<Option<JoinHandle<()>>>,
    l1_hits: AtomicU64,
    l2_promotions: AtomicU64,
    misses: AtomicU64,
    async_spills: Arc<AtomicU64>,
}

impl StorageEngine {
    pub fn open(config: StorageConfig) -> io::Result<Self> {
        let slab = Arc::new(SlabArena::create(config.slab)?);
        let nvme: Option<Arc<dyn NvmeBackend>> = match config.nvme {
            Some(ncfg) if ncfg.extra_dirs.is_empty() => {
                Some(Arc::new(NvmeTier::open(ncfg)?) as Arc<dyn NvmeBackend>)
            }
            Some(ncfg) => Some(Arc::new(NvmeStripedTier::open(ncfg)?) as Arc<dyn NvmeBackend>),
            None => None,
        };
        let spill_q = Arc::new(SpillQueue {
            buf: Mutex::new(VecDeque::with_capacity(256)),
            cv: Condvar::new(),
        });
        let in_flight_spills: Arc<RwLock<HashMap<BlockKey, EvictedBlock>>> =
            Arc::new(RwLock::new(HashMap::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let async_spills = Arc::new(AtomicU64::new(0));

        let spiller_thread = if let Some(nvme_arc) = nvme.clone() {
            let q = spill_q.clone();
            let inflight = in_flight_spills.clone();
            let stop = shutdown.clone();
            let counter = async_spills.clone();
            let batch_max = config.spill_batch_size.max(1);
            let h = thread::Builder::new()
                .name("dkv-nvme-spiller".into())
                .spawn(move || {
                    let mut keys = Vec::with_capacity(batch_max);
                    let mut batch = Vec::with_capacity(batch_max);
                    loop {
                        {
                            let mut guard = q.buf.lock();
                            if guard.is_empty() && !stop.load(Ordering::Relaxed) {
                                q.cv.wait_for(&mut guard, Duration::from_millis(10));
                            }
                            while keys.len() < batch_max {
                                if let Some(k) = guard.pop_front() {
                                    keys.push(k);
                                } else {
                                    break;
                                }
                            }
                        }
                        if !keys.is_empty() {
                            {
                                let map = inflight.read();
                                for &k in &keys {
                                    if let Some(ev) = map.get(&k) {
                                        batch.push(ev.clone());
                                    }
                                }
                            }
                            if !batch.is_empty() {
                                let refs: Vec<NvmeBatchItem<'_>> = batch
                                    .iter()
                                    .map(|b| NvmeBatchItem {
                                        key: b.key,
                                        payload: &b.payload,
                                        payload_crc32c: b.payload_crc32c,
                                        hlc_ts: b.hlc_ts,
                                    })
                                    .collect();
                                if let Ok(n) = nvme_arc.write_batch(&refs) {
                                    counter.fetch_add(n as u64, Ordering::Relaxed);
                                    // Only remove from in-flight AFTER NVMe index commit!
                                    let mut map = inflight.write();
                                    for b in &batch {
                                        map.remove(&b.key);
                                    }
                                }
                            }
                            batch.clear();
                            keys.clear();
                        } else if stop.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                })?;
            Some(h)
        } else {
            None
        };

        Ok(Self {
            slab,
            nvme,
            spill_q,
            in_flight_spills,
            shutdown,
            spiller_thread: Mutex::new(spiller_thread),
            l1_hits: AtomicU64::new(0),
            l2_promotions: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            async_spills,
        })
    }

    fn enqueue_evicted(&self, evicted: Vec<EvictedBlock>) {
        if self.nvme.is_none() || evicted.is_empty() {
            return;
        }
        let mut inflight = self.in_flight_spills.write();
        let mut q = self.spill_q.buf.lock();
        for ev in evicted {
            let k = ev.key;
            inflight.insert(k, ev);
            q.push_back(k);
        }
        self.spill_q.cv.notify_one();
    }

    pub fn put(
        &self,
        key: BlockKey,
        payload: &[u8],
        expected_crc: Option<u32>,
        hlc_ts: u64,
    ) -> io::Result<SlabPutResult> {
        let capture = self.nvme.is_some();
        let mut res = self.slab.put(key, payload, expected_crc, hlc_ts, capture)?;
        let evicted = std::mem::take(&mut res.evicted);
        self.enqueue_evicted(evicted);
        Ok(res)
    }

    /// Read from L1 DDR Slab; on miss, check zero-gap in-flight spill buffer and then L2 NVMe
    /// `io_uring` tier, promoting losslessly back into L1 DDR RDMA Slab!
    pub fn get(&self, key: BlockKey, out_buf: &mut Vec<u8>) -> io::Result<Option<GetResult>> {
        match self.slab.get_into(key, out_buf) {
            SlabReadOutcome::HitPrimaryDirect {
                slot_idx,
                slot_gen,
                len,
                crc32c,
                hlc_ts,
            }
            | SlabReadOutcome::HitAssociativeDir {
                slot_idx,
                slot_gen,
                len,
                crc32c,
                hlc_ts,
            } => {
                self.l1_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(GetResult {
                    len,
                    crc32c,
                    hlc_ts,
                    slot_idx,
                    slot_gen,
                    promoted_from_nvme: false,
                }));
            }
            _ => {}
        }

        // Check in-flight spill buffer (blocks evicted from L1 and currently committing to NVMe)
        let inflight_hit = self.in_flight_spills.read().get(&key).cloned();
        if let Some(ev) = inflight_hit {
            out_buf.clear();
            out_buf.extend_from_slice(&ev.payload);
            let mut pr = self
                .slab
                .put(key, out_buf, Some(ev.payload_crc32c), ev.hlc_ts, self.nvme.is_some())?;
            let newly_ev = std::mem::take(&mut pr.evicted);
            self.enqueue_evicted(newly_ev);
            self.l2_promotions.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(GetResult {
                len: out_buf.len(),
                crc32c: ev.payload_crc32c,
                hlc_ts: ev.hlc_ts,
                slot_idx: pr.slot_idx,
                slot_gen: pr.slot_gen,
                promoted_from_nvme: true,
            }));
        }

        // Check L2 NVMe cold tier via `io_uring` O_DIRECT
        if let Some(nvme) = &self.nvme {
            if let Some((crc, hlc_ts)) = nvme.read_one(key, out_buf)? {
                // Promote losslessly: capture any displaced L1 victim back to NVMe!
                let mut pr = self.slab.put(key, out_buf, Some(crc), hlc_ts, true)?;
                let newly_ev = std::mem::take(&mut pr.evicted);
                self.enqueue_evicted(newly_ev);
                self.l2_promotions.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(GetResult {
                    len: out_buf.len(),
                    crc32c: crc,
                    hlc_ts,
                    slot_idx: pr.slot_idx,
                    slot_gen: pr.slot_gen,
                    promoted_from_nvme: true,
                }));
            }
        }

        self.misses.fetch_add(1, Ordering::Relaxed);
        Ok(None)
    }

    /// Wait until all queued L1->L2 NVMe spills have committed to NVMe.
    pub fn flush_spills(&self) {
        if self.nvme.is_none() {
            return;
        }
        self.spill_q.cv.notify_all();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if self.spill_q.buf.lock().is_empty() && self.in_flight_spills.read().is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    pub fn lookup_or_promote_hint(&self, key: BlockKey) -> io::Result<Option<(u32, u64, u32)>> {
        if let Some(hit) = self.slab.lookup_hint(key) {
            return Ok(Some(hit));
        }
        let mut tmp = Vec::new();
        if let Some(gr) = self.get(key, &mut tmp)? {
            return Ok(Some((gr.slot_idx, gr.slot_gen, gr.len as u32)));
        }
        Ok(None)
    }

    pub fn delete(&self, key: BlockKey) -> bool {
        let d1 = self.slab.delete(key);
        let d_inf = self.in_flight_spills.write().remove(&key).is_some();
        let d2 = self.nvme.as_ref().map(|n| n.delete(key)).unwrap_or(false);
        d1 || d_inf || d2
    }

    pub fn metrics(&self) -> StorageMetrics {
        StorageMetrics {
            slab: self.slab.stats(),
            nvme: self.nvme.as_ref().map(|n| n.stats()),
            l1_hits: self.l1_hits.load(Ordering::Relaxed),
            l2_promotions: self.l2_promotions.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            async_spills: self.async_spills.load(Ordering::Relaxed),
        }
    }
}

impl Drop for StorageEngine {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.spill_q.cv.notify_all();
        if let Some(h) = self.spiller_thread.lock().take() {
            let _ = h.join();
        }
    }
}
