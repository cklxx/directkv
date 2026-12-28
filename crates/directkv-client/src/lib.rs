//! DirectKV Ultra-High-Performance 1-Hop Masterless Client SDK.
//!
//! Features:
//! - Masterless Control-Plane Topology Discovery via UDP SWIM Snapshot from ANY live node.
//! - True **1-Hop One-Sided RDMA Read** (zero server CPU, zero locks, fused AVX-512 copy+CRC).
//! - Automatic fallback to 1-Hop TCP Data Plane (triggering Server NVMe `io_uring` promotion
//!   and piggybacking fresh `RemoteSlotHint` for subsequent 1-hop RDMA reads).
//! - Configurable Masterless Replication (`RF`, `W`, `R`) + Read-Repair + Failover.
//! - Anti-Skew Hot-Prefix Read Spreading across replicas.
//! - Scattered Multi-Layer KV Put with Algebraic GF(2) CRC Bridging (`CrcBridgeManifest`).
//! - Optional Sharded L0 Client-Side DRAM Cache.

pub mod l0_cache;
pub mod transport;

use std::collections::HashMap;
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use directkv_core::{
    BlockKey, ConsistentHashRing, ControlMsg, CrcBridgeManifest, DataStatus, NodeStatus,
    PrefixHasher, SlabReadOutcome,
};
use directkv_sys::crc32c_hw;
use parking_lot::{Mutex, RwLock};

use crate::l0_cache::L0ClientCache;
use crate::transport::{ShmRdmaFabric, TcpPool};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportMode {
    /// Prefer 1-hop one-sided SHM-RDMA direct memory read; fall back to 1-hop TCP / NVMe promote.
    RdmaDirectFirst,
    /// Pure networked 1-hop TCP Data Plane (for cross-host benchmarks and network-only mode).
    TcpOnly,
}

#[derive(Debug, Clone)]
pub struct ClientConfig {
    pub seeds: Vec<SocketAddr>,
    pub replication_factor: usize,
    pub write_quorum: usize,
    pub read_quorum: usize,
    pub transport_mode: TransportMode,
    pub spread_hot_reads: bool,
    pub l0_cache_bytes: usize,
    pub topology_refresh_interval: Duration,
}

impl ClientConfig {
    pub fn new(seeds: Vec<SocketAddr>) -> Self {
        Self {
            seeds,
            replication_factor: 2,
            write_quorum: 2,
            read_quorum: 1,
            transport_mode: TransportMode::RdmaDirectFirst,
            spread_hot_reads: true,
            l0_cache_bytes: 0,
            topology_refresh_interval: Duration::from_millis(120),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadPath {
    L0ClientCache,
    OneHopRdmaPrimaryDirect,
    OneHopRdmaAssocDir,
    OneHopTcpOrNvmePromote,
}

#[derive(Debug, Clone, Copy)]
pub struct ClientReadResult {
    pub len: usize,
    pub crc32c: u32,
    pub hlc_ts: u64,
    pub served_by_node: u32,
    pub path: ReadPath,
}

#[derive(Debug, Default)]
pub struct ClientMetrics {
    pub tcp_fallbacks: AtomicU64,
    pub l0_hits: AtomicU64,
    pub read_repairs: AtomicU64,
    pub replica_failovers: AtomicU64,
}

const RDMA_RETRY_ATTEMPTS: usize = 4;

fn rdma_read_with_retry(
    reader: &directkv_core::RemoteSlabReader,
    key: BlockKey,
    slot_hint: Option<u32>,
    out_buf: &mut Vec<u8>,
) -> SlabReadOutcome {
    let mut outcome = reader.read_1hop(key, slot_hint, out_buf);
    for _ in 1..RDMA_RETRY_ATTEMPTS {
        if !matches!(outcome, SlabReadOutcome::RetryRace) {
            break;
        }
        thread::yield_now();
        outcome = reader.read_1hop(key, slot_hint, out_buf);
    }
    outcome
}

const HINT_SHARDS: usize = 64;

/// Immutable lock-free routing snapshot shared across all client threads via epoch caching.
/// Eliminates shared `RwLock` cacheline bouncing across 96–192 cores on the hot data path!
struct RoutingSnapshot {
    ring: ConsistentHashRing,
    /// Fast direct lookup for `node_id < 256` (zero hashing, zero lock).
    rdma_fast: Vec<Option<Arc<directkv_core::RemoteSlabReader>>>,
    rdma_overflow: HashMap<u32, Arc<directkv_core::RemoteSlabReader>>,
}

impl RoutingSnapshot {
    fn from_ring(ring: ConsistentHashRing, rdma: &ShmRdmaFabric) -> Self {
        let mut rdma_fast = vec![None; 256];
        let mut rdma_overflow = HashMap::new();
        for (&id, desc) in &ring.nodes {
            if desc.status == NodeStatus::Alive {
                if let Some(r) = rdma.get_attached(id) {
                    if (id as usize) < rdma_fast.len() {
                        rdma_fast[id as usize] = Some(r);
                    } else {
                        rdma_overflow.insert(id, r);
                    }
                }
            }
        }
        Self {
            ring,
            rdma_fast,
            rdma_overflow,
        }
    }

    #[inline]
    fn get_rdma(&self, node_id: u32) -> Option<&directkv_core::RemoteSlabReader> {
        let idx = node_id as usize;
        if idx < self.rdma_fast.len() {
            self.rdma_fast[idx].as_deref()
        } else {
            self.rdma_overflow.get(&node_id).map(|a| a.as_ref())
        }
    }
}

pub struct DirectKvClient {
    pub config: ClientConfig,
    client_id: u64,
    topo_epoch: Arc<AtomicU64>,
    snapshot: Arc<RwLock<Arc<RoutingSnapshot>>>,
    ring: Arc<RwLock<ConsistentHashRing>>,
    rdma: Arc<ShmRdmaFabric>,
    tcp: Arc<TcpPool>,
    l0: Option<L0ClientCache>,
    /// Sharded client-side `RemoteSlotHint` cache: `(BlockKey, node_id) -> slot_idx`.
    hints: Vec<RwLock<HashMap<(BlockKey, u32), u32>>>,
    req_id_gen: AtomicU64,
    shutdown: Arc<AtomicBool>,
    refresh_thread: Mutex<Option<JoinHandle<()>>>,
    pub metrics: ClientMetrics,
}

static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static TL_RR: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TL_SNAP: std::cell::RefCell<Option<(u64, u64, Arc<RoutingSnapshot>)>> = const { std::cell::RefCell::new(None) };
    static TL_NUMA: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
}

/// Set calling thread's NUMA node hint so multi-replica reads prefer NUMA-local DDR slabs.
pub fn set_thread_numa_hint(numa_node: i32) {
    TL_NUMA.with(|c| c.set(numa_node));
}

impl DirectKvClient {
    pub fn connect(config: ClientConfig) -> io::Result<Self> {
        let client_id = NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed);
        let ring = Arc::new(RwLock::new(ConsistentHashRing::new(128)));
        let rdma = Arc::new(ShmRdmaFabric::new());
        let tcp = Arc::new(TcpPool::new(64));
        let topo_epoch = Arc::new(AtomicU64::new(0));
        let init_snap = Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        ));
        let snapshot = Arc::new(RwLock::new(init_snap));
        let l0 = if config.l0_cache_bytes > 0 {
            Some(L0ClientCache::new(config.l0_cache_bytes))
        } else {
            None
        };

        // Initial masterless bootstrap from ANY reachable seed node
        refresh_topology_once(&config.seeds, &ring, &rdma, &topo_epoch, &snapshot)?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let seeds_bg = config.seeds.clone();
        let ring_bg = ring.clone();
        let rdma_bg = rdma.clone();
        let epoch_bg = topo_epoch.clone();
        let snap_bg = snapshot.clone();
        let stop_bg = shutdown.clone();
        let interval = config.topology_refresh_interval;

        let refresh_thread = thread::Builder::new()
            .name("dkv-client-topo".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    thread::sleep(interval);
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ =
                        refresh_topology_once(&seeds_bg, &ring_bg, &rdma_bg, &epoch_bg, &snap_bg);
                }
            })?;

        let mut hints = Vec::with_capacity(HINT_SHARDS);
        for _ in 0..HINT_SHARDS {
            hints.push(RwLock::new(HashMap::new()));
        }

        Ok(Self {
            config,
            client_id,
            topo_epoch,
            snapshot,
            ring,
            rdma,
            tcp,
            l0,
            hints,
            req_id_gen: AtomicU64::new(1),
            shutdown,
            refresh_thread: Mutex::new(Some(refresh_thread)),
            metrics: ClientMetrics::default(),
        })
    }

    pub fn refresh_topology(&self) -> io::Result<usize> {
        refresh_topology_once(
            &self.config.seeds,
            &self.ring,
            &self.rdma,
            &self.topo_epoch,
            &self.snapshot,
        )
    }

    #[inline]
    fn with_snapshot_fast<R>(&self, f: impl FnOnce(&RoutingSnapshot) -> R) -> R {
        let cur_epoch = self.topo_epoch.load(Ordering::Acquire);
        TL_SNAP.with(|cell| {
            let needs_refresh = {
                let b = cell.borrow();
                !matches!(*b, Some((cid, ep, _)) if cid == self.client_id && ep == cur_epoch)
            };
            if needs_refresh {
                let fresh = self.snapshot.read().clone();
                *cell.borrow_mut() = Some((self.client_id, cur_epoch, fresh));
            }
            let b = cell.borrow();
            let (_, _, ref snap) = b.as_ref().unwrap();
            f(snap)
        })
    }

    pub fn alive_nodes(&self) -> usize {
        self.ring.read().alive_count()
    }

    pub fn ring_snapshot(&self) -> ConsistentHashRing {
        self.ring.read().clone()
    }

    #[inline]
    fn next_hlc_ts(&self) -> u64 {
        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        let seq = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
        (now_ns & !0xFFFF) | (seq & 0xFFFF)
    }

    #[inline]
    fn get_hint(&self, key: BlockKey, node_id: u32) -> Option<u32> {
        let s = (key.lo as usize) & (HINT_SHARDS - 1);
        self.hints[s].read().get(&(key, node_id)).copied()
    }

    #[inline]
    fn put_hint(&self, key: BlockKey, node_id: u32, slot_idx: u32) {
        if slot_idx == u32::MAX {
            return;
        }
        let s = (key.lo as usize) & (HINT_SHARDS - 1);
        let mut g = self.hints[s].write();
        if g.len() > 4096 {
            g.clear();
        }
        g.insert((key, node_id), slot_idx);
    }

    /// 1-Hop Masterless Distributed Put:
    /// Computes `RF` replicas locally on the consistent hash ring (0 metadata RTTs),
    /// computes hardware CRC32C, and writes directly in 1 hop to replicas until `W` acks succeed.
    pub fn put(&self, key: BlockKey, payload: &[u8]) -> io::Result<u32> {
        let crc = crc32c_hw(payload);
        self.put_with_crc(key, payload, crc)
    }

    /// Scattered Multi-Layer KV Put with Algebraic GF(2) CRC Bridging ("CRC 桥接化"):
    /// Gathers scattered K/V layer tensors into one contiguous wire buffer in a SINGLE fused
    /// AVX-512 copy+CRC pass, algebraically bridges the whole-block CRC32C via GF(2), and writes!
    pub fn put_scattered_bridged(
        &self,
        key: BlockKey,
        layer_slices: &[&[u8]],
    ) -> io::Result<CrcBridgeManifest> {
        let total: usize = layer_slices.iter().map(|s| s.len()).sum();
        let mut gathered = vec![0u8; total];
        let manifest =
            CrcBridgeManifest::gather_copy_and_bridge(&mut gathered, layer_slices, false);
        self.put_with_crc(key, &gathered, manifest.whole_crc32c)?;
        Ok(manifest)
    }

    pub fn put_with_crc(&self, key: BlockKey, payload: &[u8], payload_crc: u32) -> io::Result<u32> {
        let ring = self.ring.read().clone();
        let replicas = ring.preference_list(key, self.config.replication_factor);
        if replicas.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                "no alive storage nodes",
            ));
        }

        let hlc_ts = self.next_hlc_ts();
        let required_w = self.config.write_quorum.min(replicas.len).max(1);
        let mut acks = 0usize;
        let mut last_err = None;

        for &node_id in replicas.as_slice() {
            let desc = match ring.get_node(node_id) {
                Some(d) => d,
                None => continue,
            };
            let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
            match self
                .tcp
                .rpc_put(desc.data_addr, req_id, key, payload, payload_crc, hlc_ts)
            {
                Ok(resp) if DataStatus::from_u16(resp.status) == DataStatus::Ok => {
                    acks += 1;
                    self.put_hint(key, node_id, resp.slot_idx);
                }
                Ok(resp) => {
                    last_err = Some(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "node {} put rejected: {:?}",
                            node_id,
                            DataStatus::from_u16(resp.status)
                        ),
                    ));
                }
                Err(e) => {
                    self.tcp.evict_node(desc.data_addr);
                    last_err = Some(e);
                }
            }
        }

        if acks < required_w {
            return Err(last_err.unwrap_or_else(|| {
                io::Error::other(format!(
                    "write quorum failed: acks={} < W={}",
                    acks, required_w
                ))
            }));
        }

        if let Some(l0) = &self.l0 {
            l0.put(key, payload.to_vec(), payload_crc);
        }
        Ok(payload_crc)
    }

    /// 1-Hop Masterless Read with Multi-Path Acceleration & Transparent Failover:
    /// 1) L0 Client Cache (if enabled)
    /// 2) True 1-Hop One-Sided SHM-RDMA Read (zero server CPU, zero locks, AVX-512 fused copy+CRC)
    /// 3) 1-Hop TCP Data Plane Read (promotes cold blocks from Server NVMe `io_uring` tier into L1 DDR!)
    /// 4) Automatic Failover across surviving Consistent-Hash Replicas on node crash or miss!
    pub fn get(
        &self,
        key: BlockKey,
        out_buf: &mut Vec<u8>,
    ) -> io::Result<Option<ClientReadResult>> {
        // 1. L0 Client Cache
        if let Some(l0) = &self.l0 {
            if let Some(crc) = l0.get(key, out_buf) {
                self.metrics.l0_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(ClientReadResult {
                    len: out_buf.len(),
                    crc32c: crc,
                    hlc_ts: 0,
                    served_by_node: 0,
                    path: ReadPath::L0ClientCache,
                }));
            }
        }

        // Zero-lock, zero-Arc-refcount-bounce RoutingSnapshot borrowed directly from TLS!
        #[allow(clippy::large_enum_variant)]
        enum FastResult {
            Hit(ClientReadResult),
            NeedTcp {
                replicas: directkv_core::SmallReplicaList,
                start_idx: usize,
                addrs: [Option<SocketAddr>; directkv_core::ring::MAX_REPLICAS],
            },
            NoNodes,
        }

        let fast = self.with_snapshot_fast(|snap| {
            let replicas = snap
                .ring
                .preference_list(key, self.config.replication_factor);
            if replicas.is_empty() {
                return FastResult::NoNodes;
            }

            // Prefer NUMA-local replica when caller pinned a NUMA hint, else thread-local anti-skew RR
            let numa_hint = TL_NUMA.with(|c| c.get());
            let start_idx = if numa_hint >= 0 && replicas.len > 1 {
                let mut local_idx = None;
                let offset = TL_RR.with(|cell| {
                    let v = cell.get();
                    cell.set(v.wrapping_add(1));
                    v as usize
                });
                for k in 0..replicas.len {
                    let idx = (offset + k) % replicas.len;
                    if let Some(desc) = snap.ring.get_node(replicas.ids[idx]) {
                        if desc.numa_node == numa_hint {
                            local_idx = Some(idx);
                            break;
                        }
                    }
                }
                local_idx.unwrap_or(offset % replicas.len)
            } else if self.config.spread_hot_reads && replicas.len > 1 {
                let c = TL_RR.with(|cell| {
                    let v = cell.get();
                    cell.set(v.wrapping_add(1));
                    v
                });
                (c as usize) % replicas.len
            } else {
                0
            };

            // 2. Path A: True 1-Hop One-Sided RDMA Direct Read (0 locks, 0 atomic RMW, 0 server CPU!)
            if self.config.transport_mode == TransportMode::RdmaDirectFirst {
                for attempt in 0..replicas.len {
                    let idx = (start_idx + attempt) % replicas.len;
                    let node_id = replicas.ids[idx];
                    if let Some(reader) = snap.get_rdma(node_id) {
                        match rdma_read_with_retry(reader, key, None, out_buf) {
                            SlabReadOutcome::HitPrimaryDirect {
                                len,
                                crc32c,
                                hlc_ts,
                                ..
                            } => {
                                if attempt > 0 {
                                    self.metrics
                                        .replica_failovers
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                if let Some(l0) = &self.l0 {
                                    l0.put(key, out_buf.clone(), crc32c);
                                }
                                return FastResult::Hit(ClientReadResult {
                                    len,
                                    crc32c,
                                    hlc_ts,
                                    served_by_node: node_id,
                                    path: ReadPath::OneHopRdmaPrimaryDirect,
                                });
                            }
                            SlabReadOutcome::HitAssociativeDir {
                                len,
                                crc32c,
                                hlc_ts,
                                ..
                            } => {
                                if attempt > 0 {
                                    self.metrics
                                        .replica_failovers
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                if let Some(l0) = &self.l0 {
                                    l0.put(key, out_buf.clone(), crc32c);
                                }
                                return FastResult::Hit(ClientReadResult {
                                    len,
                                    crc32c,
                                    hlc_ts,
                                    served_by_node: node_id,
                                    path: ReadPath::OneHopRdmaAssocDir,
                                });
                            }
                            _ => {}
                        }
                    }
                }
            }

            let mut addrs = [None; directkv_core::ring::MAX_REPLICAS];
            for (slot, node_id) in addrs.iter_mut().zip(replicas.ids[..replicas.len].iter()) {
                *slot = snap.ring.get_node(*node_id).map(|d| d.data_addr);
            }
            FastResult::NeedTcp {
                replicas,
                start_idx,
                addrs,
            }
        });

        let (replicas, start_idx, addrs) = match fast {
            FastResult::Hit(r) => return Ok(Some(r)),
            FastResult::NoNodes => {
                return Err(io::Error::new(
                    io::ErrorKind::NotConnected,
                    "no alive nodes",
                ))
            }
            FastResult::NeedTcp {
                replicas,
                start_idx,
                addrs,
            } => (replicas, start_idx, addrs),
        };

        // 3. Path B & C: 1-Hop Direct TCP Data Plane Read (also promotes from L2 NVMe `io_uring`!)
        //    with automatic failover across surviving replicas!
        for attempt in 0..replicas.len {
            let idx = (start_idx + attempt) % replicas.len;
            let node_id = replicas.ids[idx];
            let addr = match addrs[idx] {
                Some(a) => a,
                None => continue,
            };
            let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
            match self.tcp.rpc_get(addr, req_id, key, out_buf) {
                Ok(resp) if DataStatus::from_u16(resp.status) == DataStatus::Ok => {
                    let crc = crc32c_hw(out_buf);
                    if resp.payload_crc32c != 0 && crc != resp.payload_crc32c {
                        continue; // Corruption on wire -> failover to next replica!
                    }
                    self.metrics.tcp_fallbacks.fetch_add(1, Ordering::Relaxed);
                    if attempt > 0 {
                        self.metrics
                            .replica_failovers
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    self.put_hint(key, node_id, resp.slot_idx);
                    if let Some(l0) = &self.l0 {
                        l0.put(key, out_buf.clone(), crc);
                    }
                    return Ok(Some(ClientReadResult {
                        len: out_buf.len(),
                        crc32c: crc,
                        hlc_ts: resp.hlc_ts,
                        served_by_node: node_id,
                        path: ReadPath::OneHopTcpOrNvmePromote,
                    }));
                }
                Ok(_) => {
                    // NotFound on this replica -> try next replica!
                }
                Err(_) => {
                    self.tcp.evict_node(addr);
                    self.rdma.detach(node_id);
                }
            }
        }

        Ok(None)
    }

    /// Strong Masterless Quorum Read (`R` replicas) with automatic Read-Repair for stale/missing replicas.
    pub fn get_quorum_with_repair(
        &self,
        key: BlockKey,
        out_buf: &mut Vec<u8>,
    ) -> io::Result<Option<ClientReadResult>> {
        let ring = self.ring.read().clone();
        let replicas = ring.preference_list(key, self.config.replication_factor);
        if replicas.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                "no alive nodes",
            ));
        }

        let required_r = self.config.read_quorum.min(replicas.len).max(1);
        let mut best: Option<(Vec<u8>, ClientReadResult)> = None;
        let mut stale_or_missing: Vec<(u32, SocketAddr)> = Vec::new();
        let mut responded = 0usize;

        for &node_id in replicas.as_slice() {
            let desc = match ring.get_node(node_id) {
                Some(d) => d,
                None => continue,
            };
            let mut tmp = Vec::new();
            let hit = if self.config.transport_mode == TransportMode::RdmaDirectFirst {
                if let Some(reader) = self.rdma.get_attached(node_id) {
                    match rdma_read_with_retry(&reader, key, self.get_hint(key, node_id), &mut tmp)
                    {
                        SlabReadOutcome::HitPrimaryDirect {
                            slot_idx,
                            len,
                            crc32c,
                            hlc_ts,
                            ..
                        } => {
                            self.put_hint(key, node_id, slot_idx);
                            Some(ClientReadResult {
                                len,
                                crc32c,
                                hlc_ts,
                                served_by_node: node_id,
                                path: ReadPath::OneHopRdmaPrimaryDirect,
                            })
                        }
                        SlabReadOutcome::HitAssociativeDir {
                            slot_idx,
                            len,
                            crc32c,
                            hlc_ts,
                            ..
                        } => {
                            self.put_hint(key, node_id, slot_idx);
                            Some(ClientReadResult {
                                len,
                                crc32c,
                                hlc_ts,
                                served_by_node: node_id,
                                path: ReadPath::OneHopRdmaAssocDir,
                            })
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let hit = match hit {
                Some(h) => Some(h),
                None => {
                    let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
                    match self.tcp.rpc_get(desc.data_addr, req_id, key, &mut tmp) {
                        Ok(resp) if DataStatus::from_u16(resp.status) == DataStatus::Ok => {
                            let crc = crc32c_hw(&tmp);
                            if resp.payload_crc32c == 0 || crc == resp.payload_crc32c {
                                self.put_hint(key, node_id, resp.slot_idx);
                                Some(ClientReadResult {
                                    len: tmp.len(),
                                    crc32c: crc,
                                    hlc_ts: resp.hlc_ts,
                                    served_by_node: node_id,
                                    path: ReadPath::OneHopTcpOrNvmePromote,
                                })
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
            };

            if let Some(res) = hit {
                responded += 1;
                match &best {
                    None => best = Some((tmp, res)),
                    Some((_, cur)) => {
                        if res.hlc_ts > cur.hlc_ts {
                            if let Some(old_desc) = ring.get_node(cur.served_by_node) {
                                stale_or_missing.push((cur.served_by_node, old_desc.data_addr));
                            }
                            best = Some((tmp, res));
                        } else if res.hlc_ts < cur.hlc_ts {
                            stale_or_missing.push((node_id, desc.data_addr));
                        }
                    }
                }
            } else {
                stale_or_missing.push((node_id, desc.data_addr));
            }
        }

        if responded < required_r {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "read quorum failed: responded={} < R={}",
                    responded, required_r
                ),
            ));
        }
        if let Some((best_data, best_res)) = best {
            // Repair stale or missing replicas asynchronously / inline
            for (stale_id, addr) in stale_or_missing {
                let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
                if let Ok(resp) = self.tcp.rpc_put(
                    addr,
                    req_id,
                    key,
                    &best_data,
                    best_res.crc32c,
                    best_res.hlc_ts,
                ) {
                    if DataStatus::from_u16(resp.status) == DataStatus::Ok {
                        self.put_hint(key, stale_id, resp.slot_idx);
                        self.metrics.read_repairs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            out_buf.clear();
            out_buf.extend_from_slice(&best_data);
            Ok(Some(best_res))
        } else {
            Ok(None)
        }
    }

    /// LLM-Native Rolling Prefix Lookup:
    /// Hashes a token sequence into chained `BlockKey`s, groups keys by target primary node,
    /// resolves the entire prefix in ONE parallel batch round, caches all returned `RemoteSlotHint`s,
    /// and returns `(longest_contiguous_cached_blocks, keys)`.
    pub fn resolve_llm_prefix(
        &self,
        hasher: &PrefixHasher,
        tokens: &[u32],
    ) -> io::Result<(usize, Vec<BlockKey>)> {
        let keys = hasher.hash_token_sequence(tokens);
        if keys.is_empty() {
            return Ok((0, keys));
        }

        let ring = self.ring.read().clone();
        // Group block indices by primary replica node
        let mut by_node: HashMap<u32, Vec<(usize, BlockKey)>> = HashMap::new();
        for (idx, &k) in keys.iter().enumerate() {
            if let Some(primary) = ring
                .preference_list(k, self.config.replication_factor)
                .primary()
            {
                by_node.entry(primary).or_default().push((idx, k));
            }
        }

        let mut hit_flags = vec![false; keys.len()];
        for (node_id, items) in by_node {
            let desc = match ring.get_node(node_id) {
                Some(d) => d,
                None => continue,
            };
            let batch_keys: Vec<BlockKey> = items.iter().map(|(_, k)| *k).collect();
            let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
            if let Ok(results) = self
                .tcp
                .rpc_prefix_resolve(desc.data_addr, req_id, &batch_keys)
            {
                for ((orig_idx, key), res) in items.into_iter().zip(results) {
                    if let Some((slot_idx, _len)) = res {
                        hit_flags[orig_idx] = true;
                        self.put_hint(key, node_id, slot_idx);
                    }
                }
            }
        }

        let longest = hit_flags.iter().take_while(|&&h| h).count();
        Ok((longest, keys))
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.refresh_thread.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for DirectKvClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn bind_udp_for_target(target: &SocketAddr) -> io::Result<UdpSocket> {
    let sock = match target {
        SocketAddr::V4(_) => UdpSocket::bind("0.0.0.0:0")?,
        SocketAddr::V6(_) => UdpSocket::bind("[::]:0")?,
    };
    sock.set_read_timeout(Some(Duration::from_millis(150)))?;
    Ok(sock)
}

fn refresh_topology_once(
    seeds: &[SocketAddr],
    ring_lock: &RwLock<ConsistentHashRing>,
    rdma: &ShmRdmaFabric,
    topo_epoch: &AtomicU64,
    snapshot_lock: &RwLock<Arc<RoutingSnapshot>>,
) -> io::Result<usize> {
    const REQ_SEQ: u64 = 1;
    let req = ControlMsg::SnapshotReq { seq: REQ_SEQ }.encode();

    // Try all known alive nodes first, then static seeds (zero master!)
    let mut targets: Vec<SocketAddr> = {
        let r = ring_lock.read();
        r.nodes
            .values()
            .filter(|n| n.status == NodeStatus::Alive)
            .map(|n| n.control_addr)
            .collect()
    };
    for &s in seeds {
        if !targets.contains(&s) {
            targets.push(s);
        }
    }

    let mut rx = vec![0u8; 65_536];
    let mut v4_sock: Option<UdpSocket> = None;
    let mut v6_sock: Option<UdpSocket> = None;
    for target in targets {
        let sock = match target {
            SocketAddr::V4(_) => {
                if v4_sock.is_none() {
                    v4_sock = Some(bind_udp_for_target(&target)?);
                }
                v4_sock.as_ref().unwrap()
            }
            SocketAddr::V6(_) => {
                if v6_sock.is_none() {
                    v6_sock = Some(bind_udp_for_target(&target)?);
                }
                v6_sock.as_ref().unwrap()
            }
        };
        if sock.send_to(&req, target).is_err() {
            continue;
        }
        let deadline = std::time::Instant::now() + Duration::from_millis(150);
        loop {
            if std::time::Instant::now() >= deadline {
                break;
            }
            match sock.recv_from(&mut rx) {
                Ok((n, src)) => {
                    // Ignore spoofed/stale datagrams from other endpoints.
                    if src != target {
                        continue;
                    }
                    let Ok(ControlMsg::SnapshotResp {
                        seq,
                        epoch,
                        members,
                        ..
                    }) = ControlMsg::decode(&rx[..n])
                    else {
                        continue;
                    };
                    if seq != REQ_SEQ {
                        continue;
                    }
                    let new_ring = ConsistentHashRing::from_members(epoch, members.iter().cloned());
                    let alive = new_ring.alive_count();
                    for m in &members {
                        if m.status == NodeStatus::Alive {
                            let _ = rdma.ensure_attached(m);
                        } else {
                            rdma.detach(m.node_id);
                        }
                    }
                    let next_ep = topo_epoch.load(Ordering::Relaxed).wrapping_add(1).max(1);
                    let new_snap = Arc::new(RoutingSnapshot::from_ring(new_ring.clone(), rdma));
                    *ring_lock.write() = new_ring;
                    *snapshot_lock.write() = new_snap;
                    topo_epoch.store(next_ep, Ordering::Release);
                    return Ok(alive);
                }
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    }

    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        "failed to query topology snapshot from any node",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use directkv_core::{ConsistentHashRing, ControlMsg, NodeDescriptor, NodeStatus};

    #[test]
    fn udp_bind_uses_wildcard_matching_target_family() {
        let v4: SocketAddr = "127.0.0.1:17001".parse().unwrap();
        let sock4 = bind_udp_for_target(&v4).expect("bind v4 wildcard");
        let local4 = sock4.local_addr().unwrap();
        assert!(local4.is_ipv4());
        assert!(local4.ip().is_unspecified());
        assert_ne!(local4.port(), 0);

        let v6: SocketAddr = "[::1]:17001".parse().unwrap();
        if let Ok(sock6) = bind_udp_for_target(&v6) {
            let local6 = sock6.local_addr().unwrap();
            assert!(local6.is_ipv6());
            assert!(local6.ip().is_unspecified());
            assert_ne!(local6.port(), 0);
        }
    }

    #[test]
    fn topology_refresh_validates_response_source_and_seq() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let desc = NodeDescriptor {
            node_id: 1,
            arena_id: 42,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: addr,
            data_addr: "127.0.0.1:9".parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: 0,
            num_slots: 8,
            slot_stride: 4096,
            shm_name: String::new(),
        };
        let desc_thread = desc.clone();
        let desc_spoof = desc.clone();
        let desc_ok = desc.clone();
        let server_thread = thread::spawn(move || {
            let mut buf = [0u8; 1024];
            let (n, src) = server.recv_from(&mut buf).unwrap();
            assert!(n > 0);
            let wrong_seq = ControlMsg::SnapshotResp {
                seq: 999,
                epoch: 1,
                members: vec![desc_thread],
            }
            .encode();
            server.send_to(&wrong_seq, src).unwrap();

            let spoof = UdpSocket::bind("127.0.0.1:0").unwrap();
            let spoof_msg = ControlMsg::SnapshotResp {
                seq: 1,
                epoch: 66,
                members: vec![desc_spoof],
            }
            .encode();
            spoof.send_to(&spoof_msg, src).unwrap();

            let ok = ControlMsg::SnapshotResp {
                seq: 1,
                epoch: 2,
                members: vec![desc_ok],
            }
            .encode();
            server.send_to(&ok, src).unwrap();
        });

        let ring = RwLock::new(ConsistentHashRing::new(128));
        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        let alive =
            refresh_topology_once(&[addr], &ring, &rdma, &epoch, &snap).expect("refresh ok");
        assert_eq!(alive, 1);
        assert_eq!(ring.read().epoch, 2);
        server_thread.join().unwrap();
    }
}
