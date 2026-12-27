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
    /// Serializes the spiller's NVMe commit against `delete`'s NVMe tombstone
    /// so a late upsert can never land after a delete.
    ///
    /// Lock order (both paths identical): `commit_gate` -> `in_flight_spills`
    /// -> NVMe internal locks (`worker` -> index -> log -> slot_keys). The
    /// spill queue mutex is always acquired before `commit_gate` and never
    /// while holding it; slab bucket/owner locks are never held together with
    /// `commit_gate`, so there is no inverse ordering.
    commit_gate: Arc<Mutex<()>>,
    /// First background spill write failure, surfaced by `flush_spills`.
    spill_error: Arc<Mutex<Option<io::Error>>>,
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
        Self::build(slab, nvme, config.spill_batch_size)
    }

    fn build(
        slab: Arc<SlabArena>,
        nvme: Option<Arc<dyn NvmeBackend>>,
        spill_batch_size: usize,
    ) -> io::Result<Self> {
        let spill_q = Arc::new(SpillQueue {
            buf: Mutex::new(VecDeque::with_capacity(256)),
            cv: Condvar::new(),
        });
        let in_flight_spills: Arc<RwLock<HashMap<BlockKey, EvictedBlock>>> =
            Arc::new(RwLock::new(HashMap::new()));
        let commit_gate = Arc::new(Mutex::new(()));
        let spill_error = Arc::new(Mutex::new(None));
        let shutdown = Arc::new(AtomicBool::new(false));
        let async_spills = Arc::new(AtomicU64::new(0));

        let spiller_thread = if let Some(nvme_arc) = nvme.clone() {
            let q = spill_q.clone();
            let inflight = in_flight_spills.clone();
            let stop = shutdown.clone();
            let counter = async_spills.clone();
            let gate = commit_gate.clone();
            let error_slot = spill_error.clone();
            let batch_max = spill_batch_size.max(1);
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
                            // Hold the commit gate across filtering, the NVMe
                            // write, and in-flight removal so `delete` (which
                            // takes the same gate around its tombstone) is
                            // serialized with the late upsert.
                            let _gate = gate.lock();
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
                                match nvme_arc.write_batch(&refs) {
                                    Ok(n) => {
                                        counter.fetch_add(n as u64, Ordering::Relaxed);
                                        // Only remove from in-flight AFTER NVMe index commit!
                                        let mut map = inflight.write();
                                        for b in &batch {
                                            map.remove(&b.key);
                                        }
                                    }
                                    Err(e) => {
                                        // Report explicitly through flush_spills.
                                        // Entries stay in `in_flight_spills` so get()
                                        // can still serve them; no automatic retry.
                                        let mut slot = error_slot.lock();
                                        if slot.is_none() {
                                            *slot = Some(e);
                                        }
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
            commit_gate,
            spill_error,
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
    /// Returns the first background write error, or a timeout error if spills
    /// remain queued/in flight past the 5s deadline.
    pub fn flush_spills(&self) -> io::Result<()> {
        if self.nvme.is_none() {
            return Ok(());
        }
        self.spill_q.cv.notify_all();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(e) = self.spill_error.lock().as_ref() {
                return Err(io::Error::new(
                    e.kind(),
                    format!("NVMe spill write failed: {e}"),
                ));
            }
            if self.spill_q.buf.lock().is_empty() && self.in_flight_spills.read().is_empty() {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "flush_spills timed out after 5s with spills still pending",
                ));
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

    pub fn delete(&self, key: BlockKey) -> io::Result<bool> {
        let d1 = self.slab.delete(key);
        // Serialize with the spiller commit gate: either the upsert commits
        // first and the tombstone below follows it, or we remove the in-flight
        // entry first and the spiller filters the key out before writing.
        let (d_inf, d2) = {
            let _gate = self.commit_gate.lock();
            let mut inflight = self.in_flight_spills.write();
            let d_inf = inflight.remove(&key).is_some();
            let d2 = match self.nvme.as_ref() {
                Some(n) => n.delete(key)?,
                None => false,
            };
            (d_inf, d2)
        };
        Ok(d1 || d_inf || d2)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Condvar, Mutex as StdMutex};
    use std::time::{Duration, Instant};

    type Stored = (Vec<u8>, u32, u64);

    struct FakeState {
        store: HashMap<BlockKey, Stored>,
        writes: usize,
        last_keys: Vec<BlockKey>,
        delete_calls: usize,
        block: bool,
        released: bool,
        fail: bool,
        fail_delete: bool,
    }

    struct FakeBackend {
        state: StdMutex<FakeState>,
        cv: Condvar,
    }

    impl FakeBackend {
        fn new(fail: bool, block: bool) -> Arc<Self> {
            Arc::new(Self {
                state: StdMutex::new(FakeState {
                    store: HashMap::new(),
                    writes: 0,
                    last_keys: Vec::new(),
                    delete_calls: 0,
                    block,
                    released: false,
                    fail,
                    fail_delete: false,
                }),
                cv: Condvar::new(),
            })
        }

        fn wait_writes(&self, want: usize, timeout: Duration) -> bool {
            let mut st = self.state.lock().unwrap();
            let deadline = Instant::now() + timeout;
            while st.writes < want {
                let now = Instant::now();
                if now >= deadline {
                    return false;
                }
                let (g, _) = self.cv.wait_timeout(st, deadline - now).unwrap();
                st = g;
            }
            true
        }

        fn last_keys(&self) -> Vec<BlockKey> {
            self.state.lock().unwrap().last_keys.clone()
        }

        fn write_count(&self) -> usize {
            self.state.lock().unwrap().writes
        }

        fn wait_delete(&self, timeout: Duration) -> bool {
            let mut st = self.state.lock().unwrap();
            let deadline = Instant::now() + timeout;
            while st.delete_calls == 0 {
                let now = Instant::now();
                if now >= deadline {
                    return false;
                }
                let (g, _) = self.cv.wait_timeout(st, deadline - now).unwrap();
                st = g;
            }
            true
        }

        fn set_fail_delete(&self, fail: bool) {
            self.state.lock().unwrap().fail_delete = fail;
        }

        fn release(&self) {
            let mut st = self.state.lock().unwrap();
            st.released = true;
            self.cv.notify_all();
        }
    }

    impl NvmeBackend for FakeBackend {
        fn write_batch(&self, items: &[NvmeBatchItem<'_>]) -> io::Result<usize> {
            let mut st = self.state.lock().unwrap();
            st.writes += 1;
            st.last_keys = items.iter().map(|i| i.key).collect();
            self.cv.notify_all();
            if st.fail {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "fake NVMe write failure",
                ));
            }
            while st.block && !st.released {
                st = self.cv.wait(st).unwrap();
            }
            for item in items {
                st.store.insert(
                    item.key,
                    (
                        item.payload.to_vec(),
                        item.payload_crc32c,
                        item.hlc_ts,
                    ),
                );
            }
            Ok(items.len())
        }

        fn read_one(
            &self,
            key: BlockKey,
            out_buf: &mut Vec<u8>,
        ) -> io::Result<Option<(u32, u64)>> {
            let st = self.state.lock().unwrap();
            Ok(st.store.get(&key).map(|(p, crc, hlc)| {
                out_buf.clear();
                out_buf.extend_from_slice(p);
                (*crc, *hlc)
            }))
        }

        fn delete(&self, key: BlockKey) -> io::Result<bool> {
            let mut st = self.state.lock().unwrap();
            st.delete_calls += 1;
            self.cv.notify_all();
            if st.fail_delete {
                return Err(io::Error::other("fake NVMe delete WAL I/O failure"));
            }
            Ok(st.store.remove(&key).is_some())
        }

        fn stats(&self) -> NvmeStats {
            NvmeStats::default()
        }

        fn contains(&self, key: BlockKey) -> bool {
            self.state.lock().unwrap().store.contains_key(&key)
        }
    }

    struct ReleaseGuard(Arc<FakeBackend>);
    impl Drop for ReleaseGuard {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    fn test_payload(seed: usize, len: usize) -> Vec<u8> {
        (0..len)
            .map(|j| ((j.wrapping_mul(13) ^ (seed * 29)) & 0xFF) as u8)
            .collect()
    }

    fn build_test_engine(
        fake: Arc<FakeBackend>,
        num_slots: usize,
        batch_size: usize,
    ) -> Arc<StorageEngine> {
        let slab = Arc::new(
            SlabArena::create(SlabConfig {
                node_id: 1,
                num_slots,
                max_payload_len: 4096,
                subchunk_size: 65_536,
                numa_node: None,
                try_mlock: false,
                shm_name: None,
            })
            .expect("slab"),
        );
        Arc::new(
            StorageEngine::build(slab, Some(fake as Arc<dyn NvmeBackend>), batch_size)
                .expect("engine"),
        )
    }

    fn test_key(i: usize) -> BlockKey {
        BlockKey::from_bytes(55, format!("engine-corruption-{i:04}").as_bytes())
    }

    // Engine-level counterpart of the slab CRC regression: a rejected ingress
    // put must not have evicted/discarded the victim before validation.
    #[test]
    fn crc_rejected_put_keeps_victim_readable() {
        let fake = FakeBackend::new(false, false);
        let engine = build_test_engine(fake.clone(), 4, 4);
        let keys: Vec<BlockKey> = (0..4).map(test_key).collect();
        for (i, k) in keys.iter().enumerate() {
            engine
                .put(*k, &test_payload(i, 256), None, i as u64 + 1)
                .expect("fill put");
        }

        let err = engine
            .put(
                test_key(100),
                &test_payload(99, 256),
                Some(0xDEAD_BEEF),
                99,
            )
            .expect_err("bad CRC must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fake.write_count(), 0, "no spill must be enqueued");

        let mut buf = Vec::new();
        for (i, k) in keys.iter().enumerate() {
            let gr = engine
                .get(*k, &mut buf)
                .expect("get")
                .expect("evicted victim must survive the rejected put");
            assert_eq!(buf, test_payload(i, 256));
            assert!(!gr.promoted_from_nvme);
        }
    }

    // Background spill write failures must be explicitly reported by flush.
    #[test]
    fn failed_spill_batch_is_reported_by_flush_spills() {
        let fake = FakeBackend::new(true, false);
        let engine = build_test_engine(fake.clone(), 4, 1);
        for i in 0..12 {
            engine
                .put(test_key(i), &test_payload(i, 256), None, i as u64 + 1)
                .expect("put");
        }
        assert!(fake.wait_writes(1, Duration::from_secs(2)), "spill attempted");

        let err = engine
            .flush_spills()
            .expect_err("spill failure must surface instead of silent success");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    // A stuck spill must make flush_spills return a timeout error, not Ok.
    #[test]
    fn flush_spills_reports_timeout() {
        let fake = FakeBackend::new(false, true);
        let engine = build_test_engine(fake.clone(), 4, 1);
        for i in 0..12 {
            engine
                .put(test_key(i), &test_payload(i, 256), None, i as u64 + 1)
                .expect("put");
        }
        assert!(fake.wait_writes(1, Duration::from_secs(2)), "spill entered");
        let _release_guard = ReleaseGuard(fake.clone());

        let start = Instant::now();
        let err = engine
            .flush_spills()
            .expect_err("timeout must be an error");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            start.elapsed() >= Duration::from_millis(4900),
            "deadline is 5s, got {:?}",
            start.elapsed()
        );
    }

    // Delete must serialize against an in-flight spill commit so the async
    // upsert can never land after the delete tombstone and resurrect the key.
    #[test]
    fn delete_serialized_against_late_spill_upsert() {
        let fake = FakeBackend::new(false, true);
        let engine = build_test_engine(fake.clone(), 4, 1);
        for i in 0..12 {
            engine
                .put(test_key(i), &test_payload(i, 256), None, i as u64 + 1)
                .expect("put");
        }
        assert!(fake.wait_writes(1, Duration::from_secs(2)), "spill entered");
        let _release_guard = ReleaseGuard(fake.clone());
        let key = fake.last_keys()[0];

        let engine_for_delete = engine.clone();
        let deleter = std::thread::spawn(move || engine_for_delete.delete(key));
        // Pre-fix code reaches the backend delete immediately; fixed code
        // blocks on the commit gate until the blocked write is released.
        let delete_observed = fake.wait_delete(Duration::from_millis(300));
        // Pre-fix: delete already completed (delete_observed=true) before the
        // late upsert is released. Fixed: delete waits on the commit gate, so
        // releasing the blocked writer lets the commit finish first.
        let _ = delete_observed;
        fake.release();
        let deleted = deleter.join().expect("delete thread").expect("delete ok");
        assert!(deleted, "delete must report the key as present");

        let mut buf = Vec::new();
        let gr = engine.get(key, &mut buf).expect("get");
        assert!(
            gr.is_none(),
            "deleted key must not resurrect via a late spill upsert"
        );
    }

    // NVMe delete WAL I/O failure must propagate Err even when slab.delete
    // succeeded, so callers never mistake a failed tombstone for a clean delete.
    #[test]
    fn delete_propagates_nvme_io_error_even_when_slab_delete_succeeds() {
        let fake = FakeBackend::new(false, false);
        let engine = build_test_engine(fake.clone(), 4, 4);
        let key = test_key(7);
        engine
            .put(key, &test_payload(7, 256), None, 1)
            .expect("put into slab");

        fake.set_fail_delete(true);
        let err = engine
            .delete(key)
            .expect_err("NVMe delete I/O error must not be masked by slab.delete");
        assert!(err.to_string().contains("WAL I/O failure"));
    }
}
