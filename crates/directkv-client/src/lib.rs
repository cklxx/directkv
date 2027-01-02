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
pub mod l0_cache_verified;
pub mod quorum_repair_verified;
pub mod transport;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use directkv_cluster::membership::{
    normalize_addr, MAX_INITIAL_INDIRECT_INCARNATION, MAX_VALID_INCARNATION,
};
use directkv_cluster::MembershipTable;
use directkv_core::protocol::{MAX_DP_PAYLOAD, MAX_HLC_OBSERVE_SKEW_NS, MAX_SHM_NAME_LEN};
use directkv_core::{
    BlockKey, ConsistentHashRing, ControlMsg, CrcBridgeManifest, DataStatus, NodeDescriptor,
    NodeStatus, PrefixHasher, SlabReadOutcome,
};
use directkv_sys::crc32c_hw;
use parking_lot::{Mutex, RwLock};

use crate::l0_cache::{L0ClientCache, DEFAULT_L0_TTL};
use crate::quorum_repair_verified::{
    directkv_quorum_repair_compare_replica_state, directkv_quorum_repair_decide_delete_repair_resp,
    directkv_quorum_repair_decide_put_repair_resp, directkv_quorum_repair_finalize_put_quorum,
    directkv_quorum_repair_is_acceptable_wire_hlc, directkv_quorum_repair_valid_peer_hlc,
    DirectkvQuorumRepairDeleteRepairAction as DeleteRepairAction,
    DirectkvQuorumRepairPutFinalizeOutcome as PutFinalizeOutcome,
    DirectkvQuorumRepairPutRepairAction as PutRepairAction,
    DirectkvQuorumRepairRankCmp as RankCmp, DirectkvQuorumRepairReplicaKind as ReplicaKind,
    DirectkvQuorumRepairWireStatus as WireStatus,
};
use crate::transport::{ShmRdmaFabric, TcpPool, MAX_IDLE_PER_NODE};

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
    /// Freshness TTL for entries cached in the optional L0 client cache.
    pub l0_cache_ttl: Duration,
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
            l0_cache_ttl: DEFAULT_L0_TTL,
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
/// Hard cap on descriptors merged from one topology refresh round.
const MAX_TOPOLOGY_MEMBERS: usize = 2048;
/// Maximum number of new, previously-unseen node IDs admitted from non-seed
/// / non-direct SnapshotResp responders within one sliding admission window.
/// Configured seeds are trusted full-snapshot sources and are not subject to
/// this budget.
const MAX_UNTRUSTED_NEW_NODES_PER_REFRESH: usize = 8;
/// Lifetime cap on untrusted-origin admissions, so repeated windows can never
/// fill the membership table or consistent-hash rings unboundedly.
const MAX_UNTRUSTED_TOTAL_ADMISSIONS: usize = 64;
/// Monotonic sliding admission window for untrusted new node IDs.
const UNTRUSTED_ADMISSION_WINDOW: Duration = Duration::from_secs(10);
/// Hard cap on control endpoints probed per topology refresh so a large or
/// ghost-filled membership cannot serialize 150ms timeouts across every node.
const MAX_REFRESH_TARGETS: usize = 16;
/// Budget reserved among refresh targets for Suspect/Dead endpoints so a
/// directly reachable restarted node can revive itself via SnapshotResp.
const MAX_REFRESH_RECOVERY_TARGETS: usize = 4;
type RefreshCandidate = (u32, SocketAddr);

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

/// Whether a peer-supplied mutation HLC is structurally valid AND within the
/// client's future-skew window relative to `now_ns`. Out-of-window HLCs are
/// treated as malformed so they cannot pin L0 floors or win quorum ranking.
#[inline]
fn is_acceptable_wire_hlc(hlc_ts: u64, now_ns: u64) -> bool {
    directkv_quorum_repair_is_acceptable_wire_hlc(
        hlc_ts as i64,
        now_ns as i64,
        MAX_HLC_OBSERVE_SKEW_NS as i64,
    )
}

/// Whether a peer-supplied `NotFound` HLC is structurally valid: either `0`
/// (no exact per-key tombstone retained) or an acceptable mutation HLC.
#[inline]
fn valid_peer_hlc(hlc_ts: u64, now_ns: u64) -> bool {
    directkv_quorum_repair_valid_peer_hlc(
        hlc_ts as i64,
        now_ns as i64,
        MAX_HLC_OBSERVE_SKEW_NS as i64,
    )
}

#[inline]
fn wire_status(status: DataStatus) -> WireStatus {
    match status {
        DataStatus::Ok => WireStatus::OkCairn,
        DataStatus::NotFound => WireStatus::NotFound,
        DataStatus::Stale => WireStatus::Stale,
        DataStatus::BadRequest => WireStatus::BadRequest,
        DataStatus::CrcMismatch | DataStatus::StorageErr => WireStatus::Other,
    }
}

fn rdma_outcome_hit(outcome: SlabReadOutcome, node_id: u32) -> Option<(u32, ClientReadResult)> {
    let (slot_idx, len, crc32c, hlc_ts, path) = match outcome {
        SlabReadOutcome::HitPrimaryDirect {
            slot_idx,
            len,
            crc32c,
            hlc_ts,
            ..
        } => (
            slot_idx,
            len,
            crc32c,
            hlc_ts,
            ReadPath::OneHopRdmaPrimaryDirect,
        ),
        SlabReadOutcome::HitAssociativeDir {
            slot_idx,
            len,
            crc32c,
            hlc_ts,
            ..
        } => (slot_idx, len, crc32c, hlc_ts, ReadPath::OneHopRdmaAssocDir),
        _ => return None,
    };
    if len > MAX_DP_PAYLOAD || !is_acceptable_wire_hlc(hlc_ts, current_time_ns()) {
        // Treat an oversized payload or zero/sentinel/out-of-window slab HLC
        // as a malformed replica response and drop it instead of caching it.
        return None;
    }
    Some((
        slot_idx,
        ClientReadResult {
            len,
            crc32c,
            hlc_ts,
            served_by_node: node_id,
            path,
        },
    ))
}

const HINT_SHARDS: usize = 64;

/// Persistent rate-based admission state for brand-new node IDs introduced by
/// non-seed / non-direct SnapshotResp responders. Survives topology refreshes
/// so adversarial relays cannot reset the budget every refresh interval.
pub(crate) struct UntrustedAdmission {
    admitted: HashMap<u32, Instant>,
    total_admitted: usize,
}

impl UntrustedAdmission {
    fn new() -> Self {
        Self {
            admitted: HashMap::new(),
            total_admitted: 0,
        }
    }

    fn try_admit(&mut self, id: u32, now: Instant) -> bool {
        let window = UNTRUSTED_ADMISSION_WINDOW;
        self.admitted
            .retain(|_, t| now.saturating_duration_since(*t) < window);
        if self.admitted.contains_key(&id) {
            return true;
        }
        if self.admitted.len() >= MAX_UNTRUSTED_NEW_NODES_PER_REFRESH
            || self.total_admitted >= MAX_UNTRUSTED_TOTAL_ADMISSIONS
        {
            return false;
        }
        self.admitted.insert(id, now);
        self.total_admitted += 1;
        true
    }

    #[cfg(test)]
    fn expire_for_test(&mut self) {
        if let Some(old) =
            Instant::now().checked_sub(UNTRUSTED_ADMISSION_WINDOW + Duration::from_secs(1))
        {
            for t in self.admitted.values_mut() {
                *t = old;
            }
        }
    }
}

#[cfg(test)]
#[inline]
fn endpoints_collide(a: &NodeDescriptor, b: &NodeDescriptor) -> bool {
    let (ac, ad) = (normalize_addr(a.control_addr), normalize_addr(a.data_addr));
    let (bc, bd) = (normalize_addr(b.control_addr), normalize_addr(b.data_addr));
    ac == bc || ac == bd || ad == bc || ad == bd
}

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
                if let Some(r) = rdma.get_attached_for(id, desc.arena_id) {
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
    /// Persistent SWIM membership table backing topology refreshes. Keeping
    /// known members across refreshes ensures indirect gossip cannot rewrite
    /// their endpoints and responder re-joins beat stale equal-incarnation
    /// Suspect/Dead descriptors.
    membership: Arc<MembershipTable>,
    rdma: Arc<ShmRdmaFabric>,
    tcp: Arc<TcpPool>,
    l0: Option<L0ClientCache>,
    /// Sharded client-side `RemoteSlotHint` cache for collision slots only:
    /// `(BlockKey, node_id) -> slot_idx`.
    hints: Vec<RwLock<HashMap<(BlockKey, u32), u32>>>,
    hint_count: AtomicUsize,
    req_id_gen: AtomicU64,
    /// Serialized per-client HLC state machine.
    hlc: Mutex<HlcState>,
    shutdown: Arc<AtomicBool>,
    refresh_thread: Mutex<Option<JoinHandle<()>>>,
    /// Serializes topology refreshes (manual + background) so concurrent
    /// snapshots cannot regress the ring/snapshot state out of order.
    refresh_lock: Arc<Mutex<()>>,
    /// Persistent rotation cursor for refresh target selection so alive and
    /// Suspect/Dead recovery candidates are probed fairly across refreshes.
    refresh_cursor: Arc<AtomicUsize>,
    /// Persistent rate-based admission bucket for unseen node IDs relayed by
    /// non-seed/non-direct SnapshotResp responders across refreshes.
    untrusted_admission: Arc<Mutex<UntrustedAdmission>>,
    pub metrics: ClientMetrics,
}

static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
thread_local! {
    static TEST_CLOCK_NOW_NS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[inline]
fn current_time_ns() -> u64 {
    #[cfg(test)]
    if let Some(ns) = TEST_CLOCK_NOW_NS.with(|c| c.get()) {
        return ns;
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}

/// Serialized client HLC state machine.
///
/// `issued` is the highest timestamp handed out so far and the next issue is
/// strictly above it. `committed` is the highest timestamp that may have been
/// accepted or observed by any replica (including CRC-mismatched `Ok` replies
/// and uncertain transport failures). `pending` tracks issued-but-unresolved
/// writes so a rollback can never lower `issued` below a concurrent in-flight
/// or committed timestamp. A write may roll back its unaccepted future-clock
/// timestamp ONLY when every contacted replica explicitly returned
/// `BadRequest`; the new `issued` is the max of `committed` and the highest
/// still-pending timestamp, never an unaccepted `prev`.
#[derive(Debug, Default)]
struct HlcState {
    issued: u64,
    committed: u64,
    pending: BTreeSet<u64>,
}

impl HlcState {
    fn issue(&mut self, now_ns: u64) -> io::Result<u64> {
        let out = directkv_storage::hlc_lww_verified::directkv_hlc_lww_decide_hlc_issue(
            self.issued as i64,
            now_ns as i64,
        );
        if !out.ok {
            let msg = if self.issued == u64::MAX {
                "client HLC clock exhausted: reserved sentinel range"
            } else {
                "client HLC clock exhausted: timestamp would use reserved sentinel"
            };
            return Err(io::Error::new(io::ErrorKind::InvalidInput, msg));
        }
        let next = out.next_hlc as u64;
        self.issued = next;
        self.pending.insert(next);
        Ok(next)
    }

    /// Mark `issued` resolved without rollback: advance the committed
    /// watermark and release its pending slot.
    fn commit(&mut self, issued: u64) {
        self.pending.remove(&issued);
        if issued > self.committed {
            self.committed = issued;
        }
        if self.issued < self.committed {
            self.issued = self.committed;
        }
    }

    /// Roll back a timestamp rejected as `BadRequest` by ALL contacted
    /// replicas, lowering `issued` only to the committed / still-in-flight
    /// watermark.
    fn rollback(&mut self, issued: u64) {
        self.pending.remove(&issued);
        let max_pending = self.pending.iter().next_back().copied().unwrap_or(0);
        self.issued = directkv_storage::hlc_lww_verified::directkv_hlc_lww_decide_hlc_rollback(
            self.issued as i64,
            issued as i64,
            self.committed as i64,
            max_pending as i64,
        ) as u64;
    }

    /// Advance `issued` past a valid remote HLC observed in a response,
    /// ignoring invalid/sentinel values and conflicts beyond `max_skew_ns`.
    /// `committed` is deliberately left untouched so an all-`BadRequest`
    /// rollback can recover instead of staying pinned at an observed value.
    fn observe(&mut self, hlc: u64, now_ns: u64, max_skew_ns: u64) {
        self.issued = directkv_storage::hlc_lww_verified::directkv_hlc_lww_decide_hlc_observe(
            self.issued as i64,
            hlc as i64,
            now_ns as i64,
            max_skew_ns as i64,
        ) as u64;
    }
}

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
        let rdma = Arc::new(ShmRdmaFabric::new());
        let tcp = Arc::new(TcpPool::new(MAX_IDLE_PER_NODE));
        let topo_epoch = Arc::new(AtomicU64::new(0));
        let init_snap = Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        ));
        let snapshot = Arc::new(RwLock::new(init_snap));
        let l0 = if config.l0_cache_bytes > 0 {
            Some(L0ClientCache::with_ttl(
                config.l0_cache_bytes,
                config.l0_cache_ttl,
            ))
        } else {
            None
        };
        let membership = Arc::new(new_client_membership());
        let refresh_cursor = Arc::new(AtomicUsize::new(0));
        let untrusted_admission = Arc::new(Mutex::new(UntrustedAdmission::new()));

        // Initial masterless bootstrap from ANY reachable seed node
        refresh_topology_once(
            &config.seeds,
            &rdma,
            &topo_epoch,
            &snapshot,
            &membership,
            &refresh_cursor,
            &untrusted_admission,
        )?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let refresh_lock = Arc::new(Mutex::new(()));
        let seeds_bg = config.seeds.clone();
        let rdma_bg = rdma.clone();
        let epoch_bg = topo_epoch.clone();
        let snap_bg = snapshot.clone();
        let membership_bg = membership.clone();
        let stop_bg = shutdown.clone();
        let refresh_lock_bg = refresh_lock.clone();
        let cursor_bg = refresh_cursor.clone();
        let admission_bg = untrusted_admission.clone();
        let interval = config.topology_refresh_interval;

        let refresh_thread = thread::Builder::new()
            .name("dkv-client-topo".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    thread::sleep(interval);
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let _guard = refresh_lock_bg.lock();
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = refresh_topology_once(
                        &seeds_bg,
                        &rdma_bg,
                        &epoch_bg,
                        &snap_bg,
                        &membership_bg,
                        &cursor_bg,
                        &admission_bg,
                    );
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
            membership,
            rdma,
            tcp,
            l0,
            hints,
            hint_count: AtomicUsize::new(0),
            req_id_gen: AtomicU64::new(1),
            hlc: Mutex::new(HlcState::default()),
            shutdown,
            refresh_thread: Mutex::new(Some(refresh_thread)),
            refresh_lock,
            refresh_cursor,
            untrusted_admission,
            metrics: ClientMetrics::default(),
        })
    }

    pub fn refresh_topology(&self) -> io::Result<usize> {
        let _guard = self.refresh_lock.lock();
        refresh_topology_once(
            &self.config.seeds,
            &self.rdma,
            &self.topo_epoch,
            &self.snapshot,
            &self.membership,
            &self.refresh_cursor,
            &self.untrusted_admission,
        )
    }

    #[inline]
    fn with_snapshot_fast<R>(&self, f: impl FnOnce(&Arc<RoutingSnapshot>) -> R) -> R {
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

    #[inline]
    fn snapshot_arc(&self) -> Arc<RoutingSnapshot> {
        self.with_snapshot_fast(Arc::clone)
    }

    pub fn alive_nodes(&self) -> usize {
        self.with_snapshot_fast(|s| s.ring.alive_count())
    }

    pub fn ring_snapshot(&self) -> ConsistentHashRing {
        self.snapshot.read().ring.clone()
    }

    #[inline]
    fn issue_hlc_ts(&self) -> io::Result<u64> {
        self.hlc.lock().issue(current_time_ns())
    }

    #[inline]
    fn commit_hlc_ts(&self, issued: u64) {
        self.hlc.lock().commit(issued);
    }

    #[inline]
    fn rollback_hlc_ts(&self, issued: u64) {
        self.hlc.lock().rollback(issued);
    }

    #[inline]
    fn observe_hlc_ts(&self, hlc_ts: u64) {
        if hlc_ts != 0 {
            self.hlc
                .lock()
                .observe(hlc_ts, current_time_ns(), MAX_HLC_OBSERVE_SKEW_NS);
        }
    }

    #[inline]
    fn get_hint(&self, key: BlockKey, node_id: u32) -> Option<u32> {
        if self.hint_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let s = (key.lo as usize) & (HINT_SHARDS - 1);
        self.hints[s].read().get(&(key, node_id)).copied()
    }

    #[inline]
    fn put_hint(&self, key: BlockKey, node_id: u32, slot_idx: u32, num_slots: u32) {
        if slot_idx == u32::MAX || num_slots == 0 {
            return;
        }
        let s = (key.lo as usize) & (HINT_SHARDS - 1);
        if slot_idx as usize == key.primary_slot(num_slots as usize) {
            // 95%+ of keys land in their deterministic primary slot; skip write locks
            // unless a stale collision hint was previously stored for this key.
            if self.hint_count.load(Ordering::Acquire) == 0 {
                return;
            }
            if self.hints[s].read().contains_key(&(key, node_id)) {
                let mut g = self.hints[s].write();
                if g.remove(&(key, node_id)).is_some() {
                    self.hint_count.fetch_sub(1, Ordering::Release);
                }
            }
            return;
        }
        let mut g = self.hints[s].write();
        if g.len() > 4096 {
            let cleared = g.len();
            g.clear();
            self.hint_count.fetch_sub(cleared, Ordering::Release);
        }
        if g.insert((key, node_id), slot_idx).is_none() {
            self.hint_count.fetch_add(1, Ordering::Release);
        }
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
        let total = layer_slices
            .iter()
            .try_fold(0usize, |a, s| a.checked_add(s.len()))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "scattered payload length overflow",
                )
            })?;
        if total > MAX_DP_PAYLOAD {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "PUT scattered payload {total} exceeds max data-plane frame {MAX_DP_PAYLOAD}"
                ),
            ));
        }
        let mut gathered = vec![0u8; total];
        let manifest =
            CrcBridgeManifest::gather_copy_and_bridge(&mut gathered, layer_slices, false);
        self.put_with_crc(key, &gathered, manifest.whole_crc32c)?;
        Ok(manifest)
    }

    pub fn put_with_crc(&self, key: BlockKey, payload: &[u8], payload_crc: u32) -> io::Result<u32> {
        if payload.len() > MAX_DP_PAYLOAD {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "PUT payload {} exceeds max data-plane frame {}",
                    payload.len(),
                    MAX_DP_PAYLOAD
                ),
            ));
        }
        let snap = self.snapshot_arc();
        let ring = &snap.ring;
        let replicas = ring.preference_list(key, self.config.replication_factor);
        if replicas.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                "no alive storage nodes",
            ));
        }

        // Never silently downgrade W to the number of currently alive replicas:
        // if the cluster cannot satisfy the configured write quorum, fail closed.
        let required_w = self.config.write_quorum.max(1);
        if replicas.len < required_w {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                format!(
                    "insufficient alive replicas for write quorum: alive={} < W={}",
                    replicas.len, required_w
                ),
            ));
        }
        // Issue the HLC only after all local preconditions (including quorum
        // availability) pass so early returns never advance the clock.
        let hlc_ts = self.issue_hlc_ts()?;
        let mut acks = 0usize;
        let mut saw_stale = false;
        let mut contacted = 0usize;
        let mut all_bad_request = true;
        let mut last_err = None;

        for &node_id in replicas.as_slice() {
            let desc = match ring.get_node(node_id) {
                Some(d) => d,
                None => continue,
            };
            contacted += 1;
            let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
            match self
                .tcp
                .rpc_put(desc.data_addr, req_id, key, payload, payload_crc, hlc_ts)
            {
                Ok(resp) => match DataStatus::from_u16(resp.status) {
                    DataStatus::Ok => {
                        all_bad_request = false;
                        self.observe_hlc_ts(resp.hlc_ts);
                        if resp.payload_crc32c != payload_crc {
                            last_err = Some(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "node {} returned mismatched payload CRC {:#x} (expected {:#x})",
                                    node_id, resp.payload_crc32c, payload_crc
                                ),
                            ));
                        } else {
                            acks += 1;
                            self.put_hint(key, node_id, resp.slot_idx, desc.num_slots);
                        }
                    }
                    DataStatus::Stale => {
                        all_bad_request = false;
                        saw_stale = true;
                        let now = current_time_ns();
                        let conflict_hlc = if is_acceptable_wire_hlc(resp.hlc_ts, now) {
                            self.observe_hlc_ts(resp.hlc_ts);
                            resp.hlc_ts
                        } else {
                            0
                        };
                        if let Some(l0) = &self.l0 {
                            l0.remove_at(key, hlc_ts.max(conflict_hlc));
                        }
                        last_err = Some(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("node {} rejected stale put (newer state exists)", node_id),
                        ));
                    }
                    DataStatus::BadRequest => {
                        last_err = Some(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("node {} rejected put hlc {} as BadRequest", node_id, hlc_ts),
                        ));
                    }
                    status => {
                        all_bad_request = false;
                        last_err = Some(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("node {} put rejected: {:?}", node_id, status),
                        ));
                    }
                },
                Err(e) => {
                    all_bad_request = false;
                    self.tcp.evict_node(desc.data_addr);
                    last_err = Some(e);
                }
            }
        }

        // Roll back the unaccepted HLC ONLY when every contacted replica
        // explicitly returned `BadRequest` (e.g. a transient >5min forward
        // clock step exceeded the server skew window). Any `Ok` (even with a
        // mismatched CRC), `Stale`, other status, or transport uncertainty may
        // have been applied, so advance the committed watermark instead. The
        // state machine never rolls back below a higher committed or still
        // in-flight HLC, so correcting the clock recovers without wedging.
        let hlc_acceptable =
            self.l0.is_some() && is_acceptable_wire_hlc(hlc_ts, current_time_ns());
        let fin = directkv_quorum_repair_finalize_put_quorum(
            acks as i32,
            required_w as i32,
            contacted as i32,
            all_bad_request,
            saw_stale,
            hlc_acceptable,
        );
        if fin.rollback_hlc {
            self.rollback_hlc_ts(hlc_ts);
        } else {
            self.commit_hlc_ts(hlc_ts);
        }
        match fin.outcome {
            PutFinalizeOutcome::FailQuorum => Err(last_err.unwrap_or_else(|| {
                io::Error::other(format!(
                    "write quorum failed: acks={} < W={}",
                    acks, required_w
                ))
            })),
            PutFinalizeOutcome::FailStale => Err(last_err.unwrap_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "at least one replica rejected stale put (newer state exists)",
                )
            })),
            PutFinalizeOutcome::OkCacheL0 => {
                if let Some(l0) = &self.l0 {
                    l0.put(key, payload.to_vec(), payload_crc, hlc_ts);
                }
                Ok(payload_crc)
            }
            PutFinalizeOutcome::OkSkipL0 => Ok(payload_crc),
        }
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
            if let Some((crc, hlc_ts)) = l0.get(key, out_buf) {
                self.metrics.l0_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(ClientReadResult {
                    len: out_buf.len(),
                    crc32c: crc,
                    hlc_ts,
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
                targets: [Option<(SocketAddr, u32)>; directkv_core::ring::MAX_REPLICAS],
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
                        let hint = self.get_hint(key, node_id);
                        let outcome = rdma_read_with_retry(reader, key, hint, out_buf);
                        if let Some((slot_idx, res)) = rdma_outcome_hit(outcome, node_id) {
                            self.observe_hlc_ts(res.hlc_ts);
                            if res.path == ReadPath::OneHopRdmaAssocDir {
                                if let Some(desc) = snap.ring.get_node(node_id) {
                                    self.put_hint(key, node_id, slot_idx, desc.num_slots);
                                }
                            }
                            if attempt > 0 {
                                self.metrics
                                    .replica_failovers
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            if let Some(l0) = &self.l0 {
                                l0.put(key, out_buf.clone(), res.crc32c, res.hlc_ts);
                            }
                            return FastResult::Hit(res);
                        }
                    }
                }
            }

            let mut targets = [None; directkv_core::ring::MAX_REPLICAS];
            for (slot, node_id) in targets.iter_mut().zip(replicas.ids[..replicas.len].iter()) {
                *slot = snap
                    .ring
                    .get_node(*node_id)
                    .map(|d| (d.data_addr, d.num_slots));
            }
            FastResult::NeedTcp {
                replicas,
                start_idx,
                targets,
            }
        });

        let (replicas, start_idx, targets) = match fast {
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
                targets,
            } => (replicas, start_idx, targets),
        };

        // 3. Path B & C: 1-Hop Direct TCP Data Plane Read (also promotes from L2 NVMe `io_uring`!)
        //    with automatic failover across surviving replicas!
        let mut saw_clean_miss = false;
        let mut saw_attempt = false;
        let mut last_err: Option<io::Error> = None;
        for attempt in 0..replicas.len {
            let idx = (start_idx + attempt) % replicas.len;
            let node_id = replicas.ids[idx];
            let (addr, num_slots) = match targets[idx] {
                Some(t) => t,
                None => continue,
            };
            saw_attempt = true;
            let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
            match self.tcp.rpc_get(addr, req_id, key, out_buf) {
                Ok(resp) if DataStatus::from_u16(resp.status) == DataStatus::Ok => {
                    if !is_acceptable_wire_hlc(resp.hlc_ts, current_time_ns()) {
                        last_err = Some(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "replica {} returned invalid hlc_ts {}",
                                node_id, resp.hlc_ts
                            ),
                        ));
                        continue; // Malformed replica response -> failover.
                    }
                    let crc = crc32c_hw(out_buf);
                    // Always compare: an empty payload has crc32c == 0, but a
                    // forged 0 on non-empty payload must never bypass the
                    // end-to-end integrity check.
                    if crc != resp.payload_crc32c {
                        last_err = Some(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("replica {} returned payload CRC mismatch", node_id),
                        ));
                        continue; // Corruption on wire -> failover to next replica!
                    }
                    self.observe_hlc_ts(resp.hlc_ts);
                    self.metrics.tcp_fallbacks.fetch_add(1, Ordering::Relaxed);
                    if attempt > 0 {
                        self.metrics
                            .replica_failovers
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    self.put_hint(key, node_id, resp.slot_idx, num_slots);
                    if let Some(l0) = &self.l0 {
                        l0.put(key, out_buf.clone(), crc, resp.hlc_ts);
                    }
                    return Ok(Some(ClientReadResult {
                        len: out_buf.len(),
                        crc32c: crc,
                        hlc_ts: resp.hlc_ts,
                        served_by_node: node_id,
                        path: ReadPath::OneHopTcpOrNvmePromote,
                    }));
                }
                Ok(resp) => {
                    let status = DataStatus::from_u16(resp.status);
                    if status == DataStatus::NotFound {
                        if !valid_peer_hlc(resp.hlc_ts, current_time_ns()) {
                            last_err = Some(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "replica {} returned invalid NotFound hlc_ts {}",
                                    node_id, resp.hlc_ts
                                ),
                            ));
                            continue;
                        }
                        // Valid authoritative miss on this replica.
                        self.observe_hlc_ts(resp.hlc_ts);
                        if let Some(l0) = &self.l0 {
                            if resp.hlc_ts != 0 {
                                l0.remove_at(key, resp.hlc_ts);
                            }
                        }
                        saw_clean_miss = true;
                    } else {
                        last_err = Some(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("replica {} get failed: {:?}", node_id, status),
                        ));
                    }
                }
                Err(e) => {
                    self.tcp.evict_node(addr);
                    self.rdma.detach(node_id);
                    last_err = Some(e);
                }
            }
        }

        if saw_clean_miss || !saw_attempt {
            Ok(None)
        } else {
            Err(last_err.unwrap_or_else(|| {
                io::Error::other("all replicas failed to serve GET without a clean miss")
            }))
        }
    }

    /// Strong Masterless Quorum Read (`R` replicas) with automatic Read-Repair for stale/missing replicas.
    pub fn get_quorum_with_repair(
        &self,
        key: BlockKey,
        out_buf: &mut Vec<u8>,
    ) -> io::Result<Option<ClientReadResult>> {
        let snap = self.snapshot_arc();
        let ring = &snap.ring;
        let replicas = ring.preference_list(key, self.config.replication_factor);
        if replicas.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                "no alive nodes",
            ));
        }
        // Never clamp R down to the number of alive replicas: fail closed.
        let required_r = self.config.read_quorum.max(1);
        if replicas.len < required_r {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                format!(
                    "insufficient alive replicas for read quorum: alive={} < R={}",
                    replicas.len, required_r
                ),
            ));
        }

        struct ReplicaResp {
            node_id: u32,
            addr: SocketAddr,
            num_slots: u32,
            hlc_ts: u64,
            tombstone: bool,
            data: Vec<u8>,
            crc: u32,
            result: Option<ClientReadResult>,
        }

        let mut responses: Vec<ReplicaResp> = Vec::with_capacity(replicas.len);
        for &node_id in replicas.as_slice() {
            let desc = match ring.get_node(node_id) {
                Some(d) => d,
                None => continue,
            };
            let mut tmp = Vec::new();
            let mut rdma_hit: Option<ClientReadResult> = None;
            if self.config.transport_mode == TransportMode::RdmaDirectFirst {
                if let Some(reader) = snap.get_rdma(node_id) {
                    let outcome =
                        rdma_read_with_retry(reader, key, self.get_hint(key, node_id), &mut tmp);
                    if let Some((slot_idx, res)) = rdma_outcome_hit(outcome, node_id) {
                        self.observe_hlc_ts(res.hlc_ts);
                        self.put_hint(key, node_id, slot_idx, desc.num_slots);
                        rdma_hit = Some(res);
                    }
                }
            }
            if let Some(res) = rdma_hit {
                responses.push(ReplicaResp {
                    node_id,
                    addr: desc.data_addr,
                    num_slots: desc.num_slots,
                    hlc_ts: res.hlc_ts,
                    tombstone: false,
                    data: tmp,
                    crc: res.crc32c,
                    result: Some(res),
                });
                continue;
            }
            let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
            if let Ok(resp) = self.tcp.rpc_get(desc.data_addr, req_id, key, &mut tmp) {
                match DataStatus::from_u16(resp.status) {
                    DataStatus::Ok if is_acceptable_wire_hlc(resp.hlc_ts, current_time_ns()) => {
                        let crc = crc32c_hw(&tmp);
                        // Unconditional CRC check (empty payload legitimately
                        // hashes to 0; forged 0 on non-empty data is rejected).
                        if crc == resp.payload_crc32c {
                            self.observe_hlc_ts(resp.hlc_ts);
                            self.put_hint(key, node_id, resp.slot_idx, desc.num_slots);
                            let res = ClientReadResult {
                                len: tmp.len(),
                                crc32c: crc,
                                hlc_ts: resp.hlc_ts,
                                served_by_node: node_id,
                                path: ReadPath::OneHopTcpOrNvmePromote,
                            };
                            responses.push(ReplicaResp {
                                node_id,
                                addr: desc.data_addr,
                                num_slots: desc.num_slots,
                                hlc_ts: resp.hlc_ts,
                                tombstone: false,
                                data: tmp,
                                crc,
                                result: Some(res),
                            });
                        }
                    }
                    DataStatus::NotFound if valid_peer_hlc(resp.hlc_ts, current_time_ns()) => {
                        // `hlc_ts != 0` carries ONLY an exact retained
                        // per-key tombstone. `0` means this replica simply
                        // has no exact tombstone for the key (never a
                        // shared global GC floor) and must not outrank a
                        // live value on another replica.
                        let exact_tombstone = resp.hlc_ts != 0;
                        self.observe_hlc_ts(resp.hlc_ts);
                        responses.push(ReplicaResp {
                            node_id,
                            addr: desc.data_addr,
                            num_slots: desc.num_slots,
                            hlc_ts: if exact_tombstone { resp.hlc_ts } else { 0 },
                            tombstone: exact_tombstone,
                            data: Vec::new(),
                            crc: 0,
                            result: None,
                        });
                    }
                    _ => {}
                }
            }
        }

        let responded = responses.len();
        if responded < required_r {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "read quorum failed: responded={} < R={}",
                    responded, required_r
                ),
            ));
        }

        // Newest state wins across BOTH values and exact tombstones using an
        // explicit order-independent rank: Tombstone > Value > Missing at
        // equal HLC, verified by `directkv.quorum_repair`.
        let replica_kind = |r: &ReplicaResp| -> ReplicaKind {
            if r.tombstone {
                ReplicaKind::Tombstone
            } else if r.result.is_some() {
                ReplicaKind::Value
            } else {
                ReplicaKind::Missing
            }
        };
        let mut best_idx: Option<usize> = None;
        for (i, r) in responses.iter().enumerate() {
            match best_idx {
                None => best_idx = Some(i),
                Some(b) => {
                    let cur = &responses[b];
                    if directkv_quorum_repair_compare_replica_state(
                        replica_kind(r),
                        r.hlc_ts as i64,
                        replica_kind(cur),
                        cur.hlc_ts as i64,
                    ) == RankCmp::Greater
                    {
                        best_idx = Some(i);
                    }
                }
            }
        }

        let Some(bi) = best_idx else {
            return Ok(None);
        };
        let best_hlc = responses[bi].hlc_ts;
        if !responses[bi].tombstone {
            let best_crc = responses[bi].crc;
            let best_data = responses[bi].data.as_slice();
            let crc_conflict = responses.iter().any(|r| {
                !r.tombstone
                    && r.result.is_some()
                    && r.hlc_ts == best_hlc
                    && (r.crc != best_crc || r.data.as_slice() != best_data)
            });
            if crc_conflict {
                if let Some(l0) = &self.l0 {
                    l0.remove_at(key, best_hlc);
                }
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("read quorum observed conflicting CRCs at equal hlc {best_hlc}"),
                ));
            }
        }
        let best_kind = replica_kind(&responses[bi]);
        let stale_idx: Vec<usize> = responses
            .iter()
            .enumerate()
            .filter(|&(i, r)| {
                i != bi
                    && directkv_quorum_repair_compare_replica_state(
                        replica_kind(r),
                        r.hlc_ts as i64,
                        best_kind,
                        best_hlc as i64,
                    ) == RankCmp::Less
            })
            .map(|(i, _)| i)
            .collect();
        if responses[bi].tombstone {
            // Newest state is an exact per-key tombstone: repair strictly
            // older replicas with a durable delete at the winning HLC, never
            // resurrect with a value. Never emit a reserved sentinel HLC.
            if !directkv_storage::valid_mutation_hlc(best_hlc) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("read quorum winner has invalid tombstone hlc {best_hlc}"),
                ));
            }
            if let Some(l0) = &self.l0 {
                l0.remove_at(key, best_hlc);
            }
            for &si in &stale_idx {
                let target = &responses[si];
                let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
                match self.tcp.rpc_delete(target.addr, req_id, key, best_hlc) {
                    Ok(resp) => {
                        let status = DataStatus::from_u16(resp.status);
                        let dec = directkv_quorum_repair_decide_delete_repair_resp(
                            wire_status(status),
                            resp.hlc_ts as i64,
                            best_hlc as i64,
                            current_time_ns() as i64,
                            MAX_HLC_OBSERVE_SKEW_NS as i64,
                        );
                        match dec.action {
                            DeleteRepairAction::CountRepaired => {
                                self.metrics.read_repairs.fetch_add(1, Ordering::Relaxed);
                            }
                            DeleteRepairAction::ObserveInvalidateCount => {
                                self.observe_hlc_ts(resp.hlc_ts);
                                if let Some(l0) = &self.l0 {
                                    l0.remove_at(key, dec.watermark_hlc as u64);
                                }
                                self.metrics.read_repairs.fetch_add(1, Ordering::Relaxed);
                            }
                            DeleteRepairAction::BestEffortSkip => {}
                            DeleteRepairAction::FailBadRequest => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    format!(
                                        "read-repair delete to replica {} rejected as BadRequest at hlc {}",
                                        target.node_id, best_hlc
                                    ),
                                ));
                            }
                            DeleteRepairAction::FailInvalidData => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!(
                                        "read-repair delete to replica {} failed with status {:?} (tombstone hlc {}) at hlc {}",
                                        target.node_id, status, resp.hlc_ts, best_hlc
                                    ),
                                ));
                            }
                        }
                    }
                    Err(e) => {
                        return Err(io::Error::new(
                            e.kind(),
                            format!(
                                "read-repair delete to replica {} failed: {e}",
                                target.node_id
                            ),
                        ));
                    }
                }
            }
            out_buf.clear();
            Ok(None)
        } else if let Some(best_res) = responses[bi].result {
            let best_data = std::mem::take(&mut responses[bi].data);
            let best_crc = responses[bi].crc;
            if directkv_storage::valid_mutation_hlc(best_hlc) {
                for &si in &stale_idx {
                    let target = &responses[si];
                    let req_id = self.req_id_gen.fetch_add(1, Ordering::Relaxed);
                    match self
                        .tcp
                        .rpc_put(target.addr, req_id, key, &best_data, best_crc, best_hlc)
                    {
                        Ok(resp) => {
                            let status = DataStatus::from_u16(resp.status);
                            let dec = directkv_quorum_repair_decide_put_repair_resp(
                                wire_status(status),
                                resp.payload_crc32c == best_crc,
                                resp.hlc_ts as i64,
                                best_hlc as i64,
                                current_time_ns() as i64,
                                MAX_HLC_OBSERVE_SKEW_NS as i64,
                            );
                            match dec.action {
                                PutRepairAction::CacheHintCount => {
                                    self.put_hint(
                                        key,
                                        target.node_id,
                                        resp.slot_idx,
                                        target.num_slots,
                                    );
                                    self.metrics.read_repairs.fetch_add(1, Ordering::Relaxed);
                                }
                                PutRepairAction::BestEffortSkip => {}
                                PutRepairAction::ObserveBestEffortSkip => {
                                    self.observe_hlc_ts(resp.hlc_ts);
                                }
                                PutRepairAction::InvalidateBestFailInvalidData => {
                                    if let Some(l0) = &self.l0 {
                                        l0.remove_at(key, dec.watermark_hlc as u64);
                                    }
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!(
                                            "read-repair put to replica {} failed with status {:?} (crc {:#x}, hlc {}) at hlc {}",
                                            target.node_id, status, resp.payload_crc32c, resp.hlc_ts, best_hlc
                                        ),
                                    ));
                                }
                                PutRepairAction::ObserveInvalidateConflictFailInvalidData => {
                                    self.observe_hlc_ts(resp.hlc_ts);
                                    if let Some(l0) = &self.l0 {
                                        l0.remove_at(key, dec.watermark_hlc as u64);
                                    }
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!(
                                            "read-repair put to replica {} rejected as stale (conflict hlc {}) at hlc {}",
                                            target.node_id, resp.hlc_ts, best_hlc
                                        ),
                                    ));
                                }
                                PutRepairAction::InvalidateBestFailBadRequest => {
                                    if let Some(l0) = &self.l0 {
                                        l0.remove_at(key, dec.watermark_hlc as u64);
                                    }
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        format!(
                                            "read-repair put to replica {} rejected as BadRequest at hlc {}",
                                            target.node_id, best_hlc
                                        ),
                                    ));
                                }
                            }
                        }
                        Err(e) => {
                            if let Some(l0) = &self.l0 {
                                l0.remove_at(key, best_hlc);
                            }
                            return Err(io::Error::new(
                                e.kind(),
                                format!(
                                    "read-repair put to replica {} failed: {e}",
                                    target.node_id
                                ),
                            ));
                        }
                    }
                }
            }
            if let Some(l0) = &self.l0 {
                // Publish only after all read-repairs succeed so a failed
                // quorum read never leaves unconfirmed data in L0.
                l0.put(key, best_data.clone(), best_crc, best_hlc);
                out_buf.clear();
                out_buf.extend_from_slice(&best_data);
            } else {
                *out_buf = best_data;
            }
            Ok(Some(best_res))
        } else {
            // Every responding replica reported NotFound without an exact
            // per-key tombstone: the key is confirmed absent.
            if let Some(l0) = &self.l0 {
                l0.remove(key);
            }
            out_buf.clear();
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

        let snap = self.snapshot_arc();
        let ring = &snap.ring;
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
                        self.put_hint(key, node_id, slot_idx, desc.num_slots);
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

thread_local! {
    static TL_SNAPSHOT_NONCE_STATE: std::collections::hash_map::RandomState =
        std::collections::hash_map::RandomState::new();
}

static SNAPSHOT_NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Unpredictable per-request `SnapshotReq.seq` nonce so responses cannot be
/// forged/replayed by guessing a sequential counter. Mixes OS-entropy-seeded
/// `RandomState` keys, wall clock, process id, and a monotonic counter.
fn next_snapshot_nonce() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let seq = SNAPSHOT_NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mixed = TL_SNAPSHOT_NONCE_STATE.with(|state| {
        let mut h = state.build_hasher();
        h.write_u64(current_time_ns());
        h.write_u64(seq);
        h.write_u64(std::process::id() as u64);
        h.finish()
    });
    if mixed == 0 {
        seq.max(1)
    } else {
        mixed
    }
}

fn client_sentinel_descriptor(node_id: u32) -> NodeDescriptor {
    let dummy: SocketAddr = "127.0.0.1:0".parse().unwrap();
    NodeDescriptor {
        node_id,
        arena_id: 1,
        incarnation: 0,
        status: NodeStatus::Alive,
        control_addr: dummy,
        data_addr: dummy,
        numa_node: -1,
        rkey: 0,
        arena_len: 0,
        num_slots: 0,
        slot_stride: 0,
        shm_name: String::new(),
    }
}

fn new_client_membership() -> MembershipTable {
    MembershipTable::new_client_sentinel(
        client_sentinel_descriptor(u32::MAX),
        Duration::from_secs(60),
        Duration::from_secs(120),
    )
}

/// Collapse rule for one `node_id` across SnapshotResp windows: highest
/// incarnation wins; at equal incarnation a responder's own authenticated
/// descriptor beats indirect gossip; otherwise Dead > Suspect > Alive.
fn topology_descriptor_wins(
    cur: &NodeDescriptor,
    cur_direct: bool,
    new: &NodeDescriptor,
    new_direct: bool,
) -> bool {
    if new.incarnation != cur.incarnation {
        return new.incarnation > cur.incarnation;
    }
    if new_direct != cur_direct {
        return new_direct;
    }
    (new.status as u8) > (cur.status as u8)
}

/// Select a bounded, deduplicated set of control endpoints to probe for a
/// topology refresh. Recovery (Suspect/Dead) slots are reserved BEFORE filling
/// with alive/seed endpoints, and a persistent cursor rotates through both
/// alive and recovery candidate lists so high-ID members are never starved even
/// when `seeds.len() >= MAX_REFRESH_TARGETS` or more than
/// `MAX_REFRESH_RECOVERY_TARGETS` Dead ghosts exist.
fn select_refresh_targets(
    seeds: &[SocketAddr],
    mut alive_addrs: Vec<RefreshCandidate>,
    mut recovery_addrs: Vec<RefreshCandidate>,
    cursor: &AtomicUsize,
) -> Vec<SocketAddr> {
    alive_addrs.sort_unstable_by_key(|&(id, _)| id);
    recovery_addrs.sort_unstable_by_key(|&(id, _)| id);
    let rotation = cursor.fetch_add(1, Ordering::Relaxed);
    let mut targets: Vec<SocketAddr> = Vec::with_capacity(MAX_REFRESH_TARGETS);
    let mut seen_targets: HashSet<SocketAddr> = HashSet::with_capacity(MAX_REFRESH_TARGETS);

    // 1. Reserve recovery slots up to the fixed recovery budget before any
    // alive/seed endpoint can consume them, rotating across dead/suspect
    // entries so more than 4 ghosts cannot permanently hide high-ID members.
    let recovery_budget = MAX_REFRESH_RECOVERY_TARGETS
        .min(MAX_REFRESH_TARGETS)
        .min(recovery_addrs.len());
    if recovery_budget > 0 {
        let len = recovery_addrs.len();
        let start = rotation % len;
        let mut added = 0usize;
        for i in 0..len {
            if added >= recovery_budget || targets.len() >= MAX_REFRESH_TARGETS {
                break;
            }
            let addr = recovery_addrs[(start + i) % len].1;
            if seen_targets.insert(addr) {
                targets.push(addr);
                added += 1;
            }
        }
    }

    // 2. Rotate through alive endpoints before static seeds so >=16 seeds
    // cannot starve known alive members; high-ID alive entries surface across
    // successive refreshes when the alive set exceeds the remaining budget.
    let alive_budget = MAX_REFRESH_TARGETS.saturating_sub(targets.len());
    if !alive_addrs.is_empty() && alive_budget > 0 {
        let len = alive_addrs.len();
        let start = rotation % len;
        let mut added = 0usize;
        for i in 0..len {
            if added >= alive_budget || targets.len() >= MAX_REFRESH_TARGETS {
                break;
            }
            let addr = alive_addrs[(start + i) % len].1;
            if seen_targets.insert(addr) {
                targets.push(addr);
                added += 1;
            }
        }
    }

    // 3. Fill any remaining capacity with deduplicated static seed endpoints.
    for &s in seeds {
        if targets.len() >= MAX_REFRESH_TARGETS {
            break;
        }
        if seen_targets.insert(s) {
            targets.push(s);
        }
    }
    targets
}

/// Publish the swept membership table into the routing snapshot: drop the
/// synthetic sentinel, rebuild vnodes, attach Alive RDMA mappings, detach
/// non-Alive/absent ones, swap the snapshot, and bump `topo_epoch`.
fn publish_routing_snapshot(
    table: &MembershipTable,
    sentinel_id: u32,
    epoch: u64,
    rdma: &ShmRdmaFabric,
    snapshot_lock: &RwLock<Arc<RoutingSnapshot>>,
    topo_epoch: &AtomicU64,
) -> usize {
    let mut new_ring = table.ring_snapshot();
    new_ring.nodes.remove(&sentinel_id);
    new_ring.rebuild_vnodes();
    new_ring.epoch = epoch;
    let alive = new_ring.alive_count();

    // Attach alive RDMA mappings and detach dead/absent nodes.
    let mut alive_ids: HashSet<u32> = HashSet::new();
    for m in new_ring.nodes.values() {
        if m.status == NodeStatus::Alive {
            alive_ids.insert(m.node_id);
            let _ = rdma.ensure_attached(m);
        }
    }
    for id in rdma.attached_node_ids() {
        if !alive_ids.contains(&id) {
            rdma.detach(id);
        }
    }

    let next_ep = topo_epoch.load(Ordering::Relaxed).wrapping_add(1).max(1);
    let new_snap = Arc::new(RoutingSnapshot::from_ring(new_ring, rdma));
    *snapshot_lock.write() = new_snap;
    topo_epoch.store(next_ep, Ordering::Release);
    alive
}

fn refresh_topology_once(
    seeds: &[SocketAddr],
    rdma: &ShmRdmaFabric,
    topo_epoch: &AtomicU64,
    snapshot_lock: &RwLock<Arc<RoutingSnapshot>>,
    table: &MembershipTable,
    refresh_cursor: &AtomicUsize,
    untrusted_admission: &Mutex<UntrustedAdmission>,
) -> io::Result<usize> {
    // Classify known endpoints first, then let the rotation-aware selector
    // reserve a recovery budget before alive/seed targets (zero master!).
    // Target probing is capped so a large/ghost-filled membership cannot
    // serialize 150ms recv timeouts across every node on each refresh.
    let seeds: Vec<SocketAddr> = seeds.iter().map(|&s| normalize_addr(s)).collect();
    let (alive_addrs, recovery_addrs): (Vec<RefreshCandidate>, Vec<RefreshCandidate>) = {
        let s = snapshot_lock.read();
        let mut alive = Vec::new();
        let mut recovering = Vec::new();
        for n in s.ring.nodes.values() {
            let addr = normalize_addr(n.control_addr);
            if n.status == NodeStatus::Alive {
                alive.push((n.node_id, addr));
            } else {
                recovering.push((n.node_id, addr));
            }
        }
        (alive, recovering)
    };
    let targets = select_refresh_targets(&seeds, alive_addrs, recovery_addrs, refresh_cursor);
    // Take one membership/endpoint snapshot per refresh: checking this map per
    // descriptor avoids O(members * descriptors) ring clones under flood.
    let pre_refresh = table.ring_snapshot();
    let mut ctrl_owners: HashMap<SocketAddr, u32> = HashMap::new();
    let mut occupied: HashSet<SocketAddr> = seeds.iter().copied().collect();
    for n in pre_refresh.nodes.values() {
        let ctrl = normalize_addr(n.control_addr);
        let data = normalize_addr(n.data_addr);
        ctrl_owners.entry(ctrl).or_insert(n.node_id);
        occupied.insert(ctrl);
        occupied.insert(data);
    }

    let mut rx = vec![0u8; 65_536];
    let mut v4_sock: Option<UdpSocket> = None;
    let mut v6_sock: Option<UdpSocket> = None;
    // Deduplicate by node_id across all responders BEFORE enforcing the cap so
    // overlapping/rotating SnapshotResp windows cannot truncate unique members.
    let mut collected: HashMap<u32, (NodeDescriptor, bool)> = HashMap::new();
    let mut max_epoch: u64 = 0;
    let mut responses = 0usize;

    for target in targets {
        let target = normalize_addr(target);
        let trusted_full_snapshot = seeds.contains(&target);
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
        let req_seq = next_snapshot_nonce();
        let req = ControlMsg::SnapshotReq { seq: req_seq }.encode();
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
                    let src_norm = normalize_addr(src);
                    if src_norm != target {
                        continue;
                    }
                    let Ok(ControlMsg::SnapshotResp {
                        seq,
                        epoch,
                        members,
                    }) = ControlMsg::decode(&rx[..n])
                    else {
                        continue;
                    };
                    if seq != req_seq {
                        continue;
                    }
                    // Bind direct-contact semantics ONLY to the pre-refresh
                    // table's known owner of the responding endpoint. Unknown
                    // sources get indirect admission only and can never
                    // mutate an existing endpoint via direct contact.
                    let src_owner = ctrl_owners.get(&src_norm).copied();
                    let mut admission = untrusted_admission.lock();
                    for m in members.into_iter() {
                        let mut m = m;
                        m.control_addr = normalize_addr(m.control_addr);
                        m.data_addr = normalize_addr(m.data_addr);
                        let direct = Some(m.node_id) == src_owner && m.control_addr == src_norm;
                        let id = m.node_id;
                        if m.control_addr.port() == 0
                            || m.data_addr.port() == 0
                            || m.shm_name.len() > MAX_SHM_NAME_LEN
                            || m.incarnation > MAX_VALID_INCARNATION
                        {
                            continue;
                        }
                        if !trusted_full_snapshot && !direct {
                            // Non-seed/learned responder claiming another node
                            // ID: never accept Dead/Suspect demotions,
                            // endpoint mutations, incarnation bumps, or
                            // unbounded new-ID floods. Known-ID lookup and the
                            // admission budget run BEFORE endpoint scanning.
                            if m.status != NodeStatus::Alive {
                                continue;
                            }
                            match pre_refresh.nodes.get(&id) {
                                Some(cur) if cur == &m => {}
                                Some(_) => continue,
                                None => {
                                    if m.incarnation > MAX_INITIAL_INDIRECT_INCARNATION
                                        || collected.contains_key(&id)
                                        || collected.len() >= MAX_TOPOLOGY_MEMBERS
                                        || occupied.contains(&m.control_addr)
                                        || occupied.contains(&m.data_addr)
                                        || !admission.try_admit(id, Instant::now())
                                    {
                                        continue;
                                    }
                                }
                            }
                        }
                        match collected.get(&id) {
                            Some((cur, cur_direct))
                                if !topology_descriptor_wins(cur, *cur_direct, &m, direct) => {}
                            _ => {
                                if collected.contains_key(&id)
                                    || collected.len() < MAX_TOPOLOGY_MEMBERS
                                {
                                    occupied.insert(m.control_addr);
                                    occupied.insert(m.data_addr);
                                    collected.insert(id, (m, direct));
                                }
                            }
                        }
                    }
                    max_epoch = max_epoch.max(epoch);
                    responses += 1;
                    break; // one valid snapshot per target; keep querying others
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

    if responses == 0 {
        // Still run expiry so stale ghosts do not accumulate while the
        // control plane is unreachable, and publish the swept membership so
        // dead/expired nodes disappear from the routing snapshot (and RDMA
        // mappings are detached) even when no responder answers.
        let _ = table.sweep_timeouts();
        let sentinel_id = table.self_id();
        let prev_epoch = snapshot_lock.read().ring.epoch;
        publish_routing_snapshot(
            table,
            sentinel_id,
            prev_epoch,
            rdma,
            snapshot_lock,
            topo_epoch,
        );
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "failed to query topology snapshot from any node",
        ));
    }

    // Persistently merge snapshots into the client's MembershipTable with
    // SWIM incarnation CRDT rules. If a real node claims the synthetic
    // sentinel identity, re-home the sentinel to a free id first.
    let sentinel_before = table.self_id();
    if collected.contains_key(&sentinel_before) {
        let mut candidate: u32 = 0;
        loop {
            if candidate != sentinel_before
                && table.member_by_node_id(candidate).is_none()
                && !collected.contains_key(&candidate)
                && !table.has_eviction_tombstone(candidate)
            {
                break;
            }
            candidate = candidate.checked_add(1).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "no free sentinel node id")
            })?;
        }
        if !table.rekey_self(candidate) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "failed to rekey client sentinel node id",
            ));
        }
    }
    let sentinel_id = table.self_id();
    let observed: Vec<(u32, NodeDescriptor, bool)> = collected
        .iter()
        .map(|(&id, (desc, direct))| (id, desc.clone(), *direct))
        .collect();
    table.merge_members_with_direct(collected.into_values(), true);
    // Refresh liveness ONLY for members confirmed Alive by their own directly
    // responding endpoint, never arbitrary indirect member-list gossip, then
    // sweep timeouts so ghosts of dead/decommissioned nodes expire.
    for (id, desc, direct) in observed {
        if id == sentinel_id {
            continue;
        }
        let observed_alive = direct
            && desc.status == NodeStatus::Alive
            && table
                .member_by_node_id(id)
                .is_some_and(|cur| cur.status == NodeStatus::Alive && cur == desc);
        if observed_alive {
            table.mark_heard(id);
        }
    }
    let _ = table.sweep_timeouts();
    Ok(publish_routing_snapshot(
        table,
        sentinel_id,
        max_epoch,
        rdma,
        snapshot_lock,
        topo_epoch,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use directkv_core::{
        ConsistentHashRing, ControlMsg, NodeDescriptor, NodeStatus, SlabArena, SlabConfig,
    };
    use std::sync::atomic::AtomicU64;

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
            let req_seq = match ControlMsg::decode(&buf[..n]).unwrap() {
                ControlMsg::SnapshotReq { seq } => seq,
                _ => panic!("expected SnapshotReq"),
            };
            assert_ne!(req_seq, 0, "request must carry a fresh nonce");
            let wrong_seq = ControlMsg::SnapshotResp {
                seq: req_seq.wrapping_add(1),
                epoch: 1,
                members: vec![desc_thread],
            }
            .encode();
            server.send_to(&wrong_seq, src).unwrap();

            let spoof = UdpSocket::bind("127.0.0.1:0").unwrap();
            let spoof_msg = ControlMsg::SnapshotResp {
                seq: req_seq,
                epoch: 66,
                members: vec![desc_spoof],
            }
            .encode();
            spoof.send_to(&spoof_msg, src).unwrap();

            let ok = ControlMsg::SnapshotResp {
                seq: req_seq,
                epoch: 2,
                members: vec![desc_ok],
            }
            .encode();
            server.send_to(&ok, src).unwrap();
        });

        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        let alive = refresh_topology_once(
            &[addr],
            &rdma,
            &epoch,
            &snap,
            &new_client_membership(),
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .expect("refresh ok");
        assert_eq!(alive, 1);
        assert_eq!(snap.read().ring.epoch, 2);
        server_thread.join().unwrap();
    }

    #[test]
    fn topology_refresh_merges_stale_and_fresh_snapshots_by_incarnation() {
        let stale_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let fresh_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let stale_addr = stale_sock.local_addr().unwrap();
        let fresh_addr = fresh_sock.local_addr().unwrap();

        let mut stale_desc = NodeDescriptor {
            node_id: 1,
            arena_id: 42,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: stale_addr,
            data_addr: "127.0.0.1:9".parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: 0,
            num_slots: 8,
            slot_stride: 4096,
            shm_name: String::new(),
        };
        let mut fresh_desc = NodeDescriptor {
            incarnation: 2,
            ..stale_desc.clone()
        };
        stale_desc.arena_id = 42;
        fresh_desc.arena_id = 43;
        let extra = NodeDescriptor {
            node_id: 2,
            arena_id: 99,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: "127.0.0.1:17099".parse().unwrap(),
            data_addr: "127.0.0.1:18099".parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: 0,
            num_slots: 8,
            slot_stride: 4096,
            shm_name: String::new(),
        };

        let spawn_responder = |sock: UdpSocket, members: Vec<NodeDescriptor>, epoch: u64| {
            thread::spawn(move || {
                let mut buf = [0u8; 1024];
                let (n, src) = sock.recv_from(&mut buf).unwrap();
                let seq = match ControlMsg::decode(&buf[..n]).unwrap() {
                    ControlMsg::SnapshotReq { seq } => seq,
                    _ => panic!("expected SnapshotReq"),
                };
                let resp = ControlMsg::SnapshotResp {
                    seq,
                    epoch,
                    members,
                }
                .encode();
                sock.send_to(&resp, src).unwrap();
            })
        };
        let stale_thread = spawn_responder(stale_sock, vec![stale_desc], 1);
        let fresh_thread = spawn_responder(fresh_sock, vec![fresh_desc, extra], 2);

        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        // Stale seed is queried first; must not pin the ring to incarnation 1.
        let alive = refresh_topology_once(
            &[stale_addr, fresh_addr],
            &rdma,
            &epoch,
            &snap,
            &new_client_membership(),
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .expect("refresh ok");
        assert_eq!(alive, 2, "both merged alive members must be visible");
        let s = snap.read();
        let node1 = s.ring.get_node(1).expect("node 1 present");
        assert_eq!(node1.incarnation, 2, "fresh incarnation must win");
        assert_eq!(node1.arena_id, 43, "fresh descriptor must win");
        assert!(s.ring.get_node(2).is_some(), "union of snapshots preserved");
        stale_thread.join().unwrap();
        fresh_thread.join().unwrap();
    }

    #[test]
    fn topology_refresh_detaches_rdma_mappings_for_absent_or_dead_nodes() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let make_arena = |node_id: u32| {
            let cfg = SlabConfig {
                node_id,
                num_slots: 8,
                max_payload_len: 4096,
                subchunk_size: 65_536,
                numa_node: None,
                try_mlock: false,
                shm_name: Some(format!(
                    "/dkv_topo_detach_{}_{}",
                    std::process::id(),
                    n + node_id as u64
                )),
            };
            let shm_name = cfg.shm_name.clone().unwrap();
            let arena = SlabArena::create(cfg).expect("create shm arena");
            let desc = NodeDescriptor {
                node_id,
                arena_id: arena.arena_id(),
                incarnation: 1,
                status: NodeStatus::Alive,
                control_addr: "127.0.0.1:1".parse().unwrap(),
                data_addr: "127.0.0.1:2".parse().unwrap(),
                numa_node: -1,
                rkey: 0,
                arena_len: arena.total_len() as u64,
                num_slots: arena.num_slots() as u32,
                slot_stride: arena.slot_stride() as u32,
                shm_name,
            };
            (arena, desc)
        };
        let (_arena1, desc1) = make_arena(1);
        let (_arena2, desc2) = make_arena(2);
        let rdma = ShmRdmaFabric::new();
        assert!(rdma.ensure_attached(&desc1).is_some());
        assert!(rdma.ensure_attached(&desc2).is_some());
        assert_eq!(rdma.attached_node_ids().len(), 2);

        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let desc_ok = desc1.clone();
        let server_thread = thread::spawn(move || {
            let mut buf = [0u8; 1024];
            let (n, src) = server.recv_from(&mut buf).unwrap();
            let seq = match ControlMsg::decode(&buf[..n]).unwrap() {
                ControlMsg::SnapshotReq { seq } => seq,
                _ => panic!("expected SnapshotReq"),
            };
            let resp = ControlMsg::SnapshotResp {
                seq,
                epoch: 5,
                // node2 is absent from the fresh snapshot -> must be detached.
                members: vec![desc_ok],
            }
            .encode();
            server.send_to(&resp, src).unwrap();
        });

        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        assert_eq!(
            refresh_topology_once(
                &[addr],
                &rdma,
                &epoch,
                &snap,
                &new_client_membership(),
                &AtomicUsize::new(0),
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            1
        );
        assert!(rdma.get_attached_for(1, desc1.arena_id).is_some());
        assert!(
            rdma.get_attached_for(2, desc2.arena_id).is_none(),
            "RDMA mapping for absent node must be detached"
        );
        assert_eq!(rdma.attached_node_ids(), vec![1]);
        server_thread.join().unwrap();
    }

    #[test]
    fn monotonic_hlc_is_strict_even_when_clock_regresses() {
        let mut state = HlcState::default();
        let t1 = state.issue(1_000).unwrap();
        let t2 = state.issue(1_000).unwrap();
        let t3 = state.issue(500).unwrap();
        let t4 = state.issue(10_000).unwrap();
        assert_eq!(t1, 1_000);
        assert!(t2 > t1, "same clock tick must still advance");
        assert!(t3 > t2, "clock regression must still advance");
        assert_eq!(t4, 10_000);
    }

    #[test]
    fn monotonic_hlc_rejects_reserved_sentinel_range() {
        let max = directkv_storage::MAX_VALID_HLC;
        let mut state = HlcState {
            issued: max - 1,
            committed: 0,
            pending: BTreeSet::new(),
        };
        let top = state.issue(1).expect("last valid HLC must be allowed");
        assert_eq!(top, max);
        for now in [1u64, max, max + 1, u64::MAX] {
            let err = state
                .issue(now)
                .expect_err("clock at MAX_VALID_HLC must fail closed");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(
                state.issued, max,
                "rejected HLC must not advance the clock into reserved sentinels"
            );
        }

        // Wall-clock already in the reserved sentinel range fails closed too.
        let mut fresh = HlcState::default();
        for now in [max + 1, u64::MAX - 1, u64::MAX] {
            let err = fresh
                .issue(now)
                .expect_err("reserved sentinel wall clock must fail closed");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(fresh.issued, 0);
        }
        // checked_add overflow path (issued at u64::MAX) must also fail closed.
        let mut exhausted = HlcState {
            issued: u64::MAX,
            committed: 0,
            pending: BTreeSet::new(),
        };
        let err = exhausted
            .issue(1)
            .expect_err("overflowing HLC clock must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn hlc_observe_is_bounded_and_advances_next_issue() {
        let mut state = HlcState::default();
        let now = 10_000u64;
        let skew = MAX_HLC_OBSERVE_SKEW_NS;
        assert!(skew < directkv_core::protocol::MAX_HLC_FUTURE_SKEW_NS);
        // 0, sentinel, the server's 300s future boundary, and anything beyond
        // the client's strictly smaller observe window are rejected.
        for bad in [
            0u64,
            directkv_storage::MAX_VALID_HLC,
            now + directkv_core::protocol::MAX_HLC_FUTURE_SKEW_NS,
            now + skew + 1,
        ] {
            state.observe(bad, now, skew);
            assert_eq!((state.issued, state.committed), (0, 0));
        }
        state.observe(5_000, now, skew);
        assert_eq!((state.issued, state.committed), (5_000, 0));
        assert_eq!(state.issue(1_000).unwrap(), 5_001);
        state.observe(4_000, now, skew);
        assert_eq!(state.issued, 5_001);
        state.observe(now + skew, now, skew);
        assert_eq!((state.issued, state.committed), (now + skew, 0));
    }

    #[test]
    fn hlc_observe_does_not_pin_committed_across_rollback() {
        let mut state = HlcState::default();
        let now = 10_000u64;
        let observed = now + MAX_HLC_OBSERVE_SKEW_NS;
        state.observe(observed, now, MAX_HLC_OBSERVE_SKEW_NS);
        assert_eq!((state.issued, state.committed), (observed, 0));
        let issued = state.issue(now).unwrap();
        assert_eq!(issued, observed + 1);
        // Every replica rejected the issued write as BadRequest: rollback must
        // recover to committed instead of staying pinned at `observed`.
        state.rollback(issued);
        assert_eq!((state.issued, state.committed), (0, 0));
    }

    #[test]
    fn hlc_rollback_preserves_concurrent_observe() {
        let mut state = HlcState::default();
        let now = 1_000u64;
        state.observe(5_000, now, MAX_HLC_OBSERVE_SKEW_NS);
        let issued = state.issue(now).unwrap();
        assert_eq!(issued, 5_001);
        // A concurrent response observes a newer HLC after `issued` was
        // handed out but before it is rolled back.
        state.observe(9_000, now, MAX_HLC_OBSERVE_SKEW_NS);
        assert_eq!(state.issued, 9_000);
        state.rollback(issued);
        assert_eq!((state.issued, state.committed), (9_000, 0));
        assert_eq!(state.issue(now).unwrap(), 9_001);
    }

    #[test]
    fn zero_responder_refresh_evicts_dead_member_and_detaches_rdma() {
        let dead_seed = UdpSocket::bind("127.0.0.1:0").unwrap();
        let seed_addr = dead_seed.local_addr().unwrap();
        let table = MembershipTable::new_client_sentinel(
            client_sentinel_descriptor(u32::MAX),
            Duration::from_millis(20),
            Duration::from_millis(20),
        );
        let cfg = SlabConfig {
            node_id: 1,
            num_slots: 8,
            max_payload_len: 4096,
            subchunk_size: 65_536,
            numa_node: None,
            try_mlock: false,
            shm_name: Some(format!("/dkv_zero_resp_{}", std::process::id())),
        };
        let shm_name = cfg.shm_name.clone().unwrap();
        let arena = SlabArena::create(cfg).expect("create shm arena");
        let desc = NodeDescriptor {
            node_id: 1,
            arena_id: arena.arena_id(),
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: seed_addr,
            data_addr: "127.0.0.1:2".parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: arena.total_len() as u64,
            num_slots: arena.num_slots() as u32,
            slot_stride: arena.slot_stride() as u32,
            shm_name,
        };
        assert!(table.merge_member(desc.clone(), true));
        let rdma = ShmRdmaFabric::new();
        assert!(rdma.ensure_attached(&desc).is_some());
        let mut init_ring = ConsistentHashRing::new(128);
        init_ring.upsert_member(desc.clone());
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(init_ring, &rdma)));
        let epoch = AtomicU64::new(4);
        // Drive Alive -> Suspect -> Dead, then wait past dead retention so the
        // refresh's sweep evicts the member.
        thread::sleep(Duration::from_millis(30));
        let _ = table.sweep_timeouts();
        thread::sleep(Duration::from_millis(30));
        let _ = table.sweep_timeouts();
        assert_eq!(table.member_by_node_id(1).unwrap().status, NodeStatus::Dead);
        thread::sleep(Duration::from_millis(30));
        let err = refresh_topology_once(
            &[seed_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .expect_err("no responder must still report TimedOut");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            snap.read().ring.get_node(1).is_none(),
            "dead node must be evicted from routing snapshot on zero responders"
        );
        assert!(
            rdma.attached_node_ids().is_empty(),
            "dead node RDMA mapping must be detached on zero responders"
        );
        assert_eq!(epoch.load(Ordering::Acquire), 5, "topo_epoch must bump");
    }

    fn snapshot_member(node_id: u32) -> NodeDescriptor {
        NodeDescriptor {
            node_id,
            arena_id: node_id as u64,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: format!("[fd00::{node_id}]:17000").parse().unwrap(),
            data_addr: format!("[fd00::{node_id}]:18000").parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: 0,
            num_slots: 8,
            slot_stride: 4096,
            shm_name: String::new(),
        }
    }

    fn spawn_one_responder(
        sock: UdpSocket,
        members: Vec<NodeDescriptor>,
        epoch: u64,
    ) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let mut buf = [0u8; 2048];
            let (n, src) = sock.recv_from(&mut buf).unwrap();
            let seq = match ControlMsg::decode(&buf[..n]).unwrap() {
                ControlMsg::SnapshotReq { seq } => seq,
                _ => panic!("expected SnapshotReq"),
            };
            let resp = ControlMsg::SnapshotResp {
                seq,
                epoch,
                members,
            }
            .encode();
            sock.send_to(&resp, src).unwrap();
        })
    }

    fn spawn_round_responder(
        sock: UdpSocket,
        rounds: usize,
        build: impl Fn(usize) -> Vec<NodeDescriptor> + Send + 'static,
    ) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let mut buf = [0u8; 65_536];
            for round in 0..rounds {
                let (n, src) = sock.recv_from(&mut buf).unwrap();
                let seq = match ControlMsg::decode(&buf[..n]).unwrap() {
                    ControlMsg::SnapshotReq { seq } => seq,
                    _ => panic!("expected SnapshotReq"),
                };
                let resp = ControlMsg::SnapshotResp {
                    seq,
                    epoch: round as u64 + 1,
                    members: build(round),
                }
                .encode();
                sock.send_to(&resp, src).unwrap();
            }
        })
    }

    #[test]
    fn non_seed_dead_member_recovers_via_restarted_alive_snapshot() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let srv_addr = server.local_addr().unwrap();
        let node1 = NodeDescriptor {
            node_id: 1,
            control_addr: srv_addr,
            ..snapshot_member(1)
        };
        let node2_ctrl: SocketAddr = "127.0.0.1:45999".parse().unwrap();
        let node2_data: SocketAddr = "127.0.0.1:46999".parse().unwrap();
        let node2_alive1 = NodeDescriptor {
            node_id: 2,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: node2_ctrl,
            data_addr: node2_data,
            ..snapshot_member(2)
        };
        let mut node2_dead = node2_alive1.clone();
        node2_dead.status = NodeStatus::Dead;
        let mut node2_alive2 = node2_alive1.clone();
        node2_alive2.incarnation = 2;
        let resp_node1 = node1.clone();
        let resp_alive1 = node2_alive1.clone();
        let resp_dead = node2_dead.clone();
        let resp_alive2 = node2_alive2.clone();
        let server_thread = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            for round in 0..3 {
                let (n, src) = server.recv_from(&mut buf).unwrap();
                let seq = match ControlMsg::decode(&buf[..n]).unwrap() {
                    ControlMsg::SnapshotReq { seq } => seq,
                    _ => panic!("expected SnapshotReq"),
                };
                let members = match round {
                    0 => vec![resp_node1.clone(), resp_alive1.clone()],
                    1 => vec![resp_node1.clone(), resp_dead.clone()],
                    _ => vec![resp_node1.clone(), resp_alive2.clone()],
                };
                let resp = ControlMsg::SnapshotResp {
                    seq,
                    epoch: (round + 1) as u64,
                    members,
                }
                .encode();
                server.send_to(&resp, src).unwrap();
            }
        });

        let table = MembershipTable::new_client_sentinel(
            client_sentinel_descriptor(u32::MAX),
            Duration::from_secs(60),
            Duration::from_millis(20),
        );
        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        assert_eq!(
            refresh_topology_once(
                &[srv_addr],
                &rdma,
                &epoch,
                &snap,
                &table,
                &AtomicUsize::new(0),
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            2
        );
        assert_eq!(
            refresh_topology_once(
                &[srv_addr],
                &rdma,
                &epoch,
                &snap,
                &table,
                &AtomicUsize::new(0),
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            2,
            "indirect snapshot Dead report must not promote Alive -> Dead"
        );
        assert_eq!(
            table.member_by_node_id(2).unwrap().status,
            NodeStatus::Alive,
            "node2 must stay Alive until local/direct failure detection marks it Dead"
        );
        // Only local failure detection (`sweep_timeouts`) may mark an Alive
        // member Dead: stage Suspect and let the suspect timer expire.
        let mut staged_suspect = node2_alive1.clone();
        staged_suspect.status = NodeStatus::Suspect;
        assert!(table.merge_member(staged_suspect, false));
        std::thread::sleep(Duration::from_millis(30));
        let _ = table.sweep_timeouts();
        assert_eq!(table.member_by_node_id(2).unwrap().status, NodeStatus::Dead);
        assert_eq!(
            refresh_topology_once(
                &[srv_addr],
                &rdma,
                &epoch,
                &snap,
                &table,
                &AtomicUsize::new(0),
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            2,
            "restarted non-seed node must recover from persistent membership Dead"
        );
        let s = snap.read();
        let recovered = s.ring.get_node(2).expect("node2 recovered");
        assert_eq!(recovered.status, NodeStatus::Alive);
        assert_eq!(recovered.incarnation, 2);
        assert_eq!(recovered.control_addr, node2_ctrl);
        assert_eq!(recovered.data_addr, node2_data);
        drop(s);
        server_thread.join().unwrap();
    }

    #[test]
    fn snapshot_responder_cannot_gain_direct_for_victim_node_id() {
        let good_ctrl: SocketAddr = "127.0.0.1:41001".parse().unwrap();
        let good_data: SocketAddr = "127.0.0.1:42001".parse().unwrap();
        let victim = NodeDescriptor {
            node_id: 2,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: good_ctrl,
            data_addr: good_data,
            ..snapshot_member(2)
        };
        let table = new_client_membership();
        assert!(table.merge_member(victim.clone(), false));

        // Unknown source (not the pre-refresh owner of its endpoint) tries to
        // claim victim node_id with direct-contact semantics.
        let attacker_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let attacker_addr = attacker_sock.local_addr().unwrap();
        let mut spoof = victim.clone();
        spoof.incarnation = 2;
        spoof.control_addr = attacker_addr;
        spoof.data_addr = "127.0.0.1:42002".parse().unwrap();
        let resp = spoof.clone();
        let handle = spawn_one_responder(attacker_sock, vec![resp], 9);

        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        assert_eq!(
            refresh_topology_once(
                &[attacker_addr],
                &rdma,
                &epoch,
                &snap,
                &table,
                &AtomicUsize::new(0),
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            1
        );
        let s = snap.read();
        let kept = s.ring.get_node(2).expect("victim must remain");
        assert_eq!(kept.control_addr, good_ctrl);
        assert_eq!(kept.data_addr, good_data);
        assert_eq!(
            kept.incarnation, 1,
            "spoofing unknown responder must not gain direct endpoint mutation"
        );
        drop(s);
        handle.join().unwrap();
    }

    #[test]
    fn snapshot_request_nonces_are_nonzero_and_not_sequential() {
        let mut seen = HashSet::new();
        for _ in 0..16 {
            let n = next_snapshot_nonce();
            assert_ne!(n, 0, "snapshot request nonce must be non-zero");
            assert!(seen.insert(n), "nonce must not repeat");
        }
        let a = next_snapshot_nonce();
        let b = next_snapshot_nonce();
        assert_ne!(
            b,
            a.wrapping_add(1),
            "nonce must not be a predictable sequential counter"
        );
    }

    #[test]
    fn persisted_membership_rejects_indirect_endpoint_hijack_on_subsequent_refresh() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let srv_addr = server.local_addr().unwrap();
        let good_ctrl: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let good_data: SocketAddr = "127.0.0.1:3".parse().unwrap();
        let evil_ctrl: SocketAddr = "127.0.0.1:2".parse().unwrap();
        let evil_data: SocketAddr = "127.0.0.1:4".parse().unwrap();

        let node1 = NodeDescriptor {
            node_id: 1,
            control_addr: srv_addr,
            ..snapshot_member(1)
        };
        let node2 = NodeDescriptor {
            node_id: 2,
            control_addr: good_ctrl,
            data_addr: good_data,
            ..snapshot_member(2)
        };
        let resp1_node1 = node1.clone();
        let resp1_node2 = node2.clone();
        let resp2_node1 = node1.clone();
        let resp2_node2 = NodeDescriptor {
            incarnation: 2,
            control_addr: evil_ctrl,
            data_addr: evil_data,
            ..node2.clone()
        };
        let server_thread = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            for round in 0..2 {
                let (n, src) = server.recv_from(&mut buf).unwrap();
                let seq = match ControlMsg::decode(&buf[..n]).unwrap() {
                    ControlMsg::SnapshotReq { seq } => seq,
                    _ => panic!("expected SnapshotReq"),
                };
                let members = if round == 0 {
                    vec![resp1_node1.clone(), resp1_node2.clone()]
                } else {
                    vec![resp2_node1.clone(), resp2_node2.clone()]
                };
                let resp = ControlMsg::SnapshotResp {
                    seq,
                    epoch: (round + 1) as u64,
                    members,
                }
                .encode();
                server.send_to(&resp, src).unwrap();
            }
        });

        let table = new_client_membership();
        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        assert_eq!(
            refresh_topology_once(
                &[srv_addr],
                &rdma,
                &epoch,
                &snap,
                &table,
                &AtomicUsize::new(0),
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            2
        );
        assert_eq!(
            refresh_topology_once(
                &[srv_addr],
                &rdma,
                &epoch,
                &snap,
                &table,
                &AtomicUsize::new(0),
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            2
        );
        let s = snap.read();
        let kept = s.ring.get_node(2).expect("node2 remains known");
        assert_eq!(kept.control_addr, good_ctrl);
        assert_eq!(kept.data_addr, good_data);
        assert_eq!(kept.incarnation, 1);
        drop(s);
        server_thread.join().unwrap();
    }

    #[test]
    fn responder_own_rejoin_beats_stale_indirect_suspect_at_equal_incarnation() {
        let sock1 = UdpSocket::bind("127.0.0.1:0").unwrap();
        let sock2 = UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr1 = sock1.local_addr().unwrap();
        let addr2 = sock2.local_addr().unwrap();
        let node1 = NodeDescriptor {
            node_id: 1,
            control_addr: addr1,
            ..snapshot_member(1)
        };
        let mut node2_suspect = snapshot_member(2);
        node2_suspect.control_addr = addr2;
        node2_suspect.status = NodeStatus::Suspect;
        let node2_alive = NodeDescriptor {
            status: NodeStatus::Alive,
            ..node2_suspect.clone()
        };

        let table = new_client_membership();
        assert!(table.merge_member(node2_suspect.clone(), false));
        assert_eq!(
            table.member_by_node_id(2).unwrap().status,
            NodeStatus::Suspect
        );

        let t1 = spawn_one_responder(sock1, vec![node1.clone(), node2_suspect.clone()], 1);
        let t2 = spawn_one_responder(sock2, vec![node2_alive.clone()], 2);

        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        let alive = refresh_topology_once(
            &[addr1, addr2],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .unwrap();
        assert_eq!(alive, 2);
        let snap_guard = snap.read();
        let node2 = snap_guard.ring.get_node(2).expect("node2 present");
        assert_eq!(
            node2.status,
            NodeStatus::Alive,
            "responder's own direct Alive@k must beat stale indirect Suspect@k"
        );
        assert_eq!(node2.incarnation, 1);
        assert_eq!(node2.control_addr, addr2);
        t1.join().unwrap();
        t2.join().unwrap();
    }

    #[test]
    fn duplicate_members_across_responders_do_not_truncate_unique_members() {
        const RESPONDERS: usize = 5;
        const SHARED: usize = 480;
        const UNIQUE_PER: usize = 19;
        let mut handles = Vec::new();
        let mut seeds = Vec::new();
        for r in 0..RESPONDERS {
            let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
            let addr = sock.local_addr().unwrap();
            seeds.push(addr);
            let own_id = r as u32 + 1;
            let own = NodeDescriptor {
                control_addr: addr,
                ..snapshot_member(own_id)
            };
            let mut members = Vec::with_capacity(1 + SHARED + UNIQUE_PER);
            members.push(own);
            for s in 0..SHARED {
                members.push(snapshot_member(100 + s as u32));
            }
            for u in 0..UNIQUE_PER {
                members.push(snapshot_member(1000 + (r as u32) * 100 + u as u32));
            }
            handles.push(spawn_one_responder(sock, members, r as u64 + 1));
        }

        let table = new_client_membership();
        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        let expected = RESPONDERS + SHARED + RESPONDERS * UNIQUE_PER;
        let alive = refresh_topology_once(
            &seeds,
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .unwrap();
        assert_eq!(
            alive, expected,
            "overlapping SnapshotResp windows must be deduped before the cap"
        );
        let s = snap.read();
        for id in 1..=RESPONDERS as u32 {
            assert!(s.ring.get_node(id).is_some(), "responder {id} missing");
        }
        for sh in 0..SHARED as u32 {
            assert!(
                s.ring.get_node(100 + sh).is_some(),
                "shared member {} truncated",
                100 + sh
            );
        }
        for rr in 0..RESPONDERS as u32 {
            for u in 0..UNIQUE_PER as u32 {
                let id = 1000 + rr * 100 + u;
                assert!(
                    s.ring.get_node(id).is_some(),
                    "unique member {id} truncated by duplicate responses"
                );
            }
        }
        drop(s);
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn refresh_target_selection_rotates_more_than_four_dead_ghosts() {
        let dead: Vec<(u32, SocketAddr)> = (10..20u32)
            .map(|id| (id, format!("127.0.0.1:{}", 31000 + id).parse().unwrap()))
            .collect();
        let alive = vec![(1u32, "127.0.0.1:30001".parse().unwrap())];
        let seeds = vec!["127.0.0.1:30002".parse().unwrap()];
        let cursor = AtomicUsize::new(0);
        let mut seen_recovery = HashSet::new();
        for _ in 0..dead.len() {
            let targets = select_refresh_targets(&seeds, alive.clone(), dead.clone(), &cursor);
            assert!(targets.len() <= MAX_REFRESH_TARGETS);
            assert_eq!(
                targets.iter().collect::<HashSet<_>>().len(),
                targets.len(),
                "targets must be deduplicated"
            );
            let recovery_in_targets: Vec<SocketAddr> = targets
                .iter()
                .copied()
                .filter(|a| dead.iter().any(|(_, d)| d == a))
                .collect();
            assert_eq!(
                recovery_in_targets.len(),
                MAX_REFRESH_RECOVERY_TARGETS,
                "recovery slots must be reserved up to the budget"
            );
            assert!(
                targets.contains(&alive[0].1),
                "reserved recovery slots must not starve alive members"
            );
            seen_recovery.extend(recovery_in_targets);
        }
        assert_eq!(
            seen_recovery.len(),
            dead.len(),
            "every Dead ghost including high IDs must be probed across refreshes"
        );
    }

    #[test]
    fn refresh_target_selection_does_not_let_16_dead_seeds_starve_alive() {
        let seeds: Vec<SocketAddr> = (0..16u32)
            .map(|i| format!("127.0.0.1:{}", 32000 + i).parse().unwrap())
            .collect();
        let alive: Vec<(u32, SocketAddr)> = (1..=20u32)
            .map(|id| (id, format!("127.0.0.1:{}", 33000 + id).parse().unwrap()))
            .collect();
        let cursor = AtomicUsize::new(0);
        let mut seen_alive = HashSet::new();
        for _ in 0..alive.len() {
            let targets = select_refresh_targets(&seeds, alive.clone(), Vec::new(), &cursor);
            assert_eq!(targets.len(), MAX_REFRESH_TARGETS);
            assert_eq!(
                targets.iter().collect::<HashSet<_>>().len(),
                targets.len(),
                "targets must be deduplicated"
            );
            let alive_in_targets: Vec<SocketAddr> = targets
                .iter()
                .copied()
                .filter(|a| alive.iter().any(|(_, x)| x == a))
                .collect();
            assert_eq!(
                alive_in_targets.len(),
                MAX_REFRESH_TARGETS,
                "alive members must be probed before 16 dead seeds"
            );
            seen_alive.extend(alive_in_targets);
        }
        assert_eq!(
            seen_alive.len(),
            alive.len(),
            "high-ID alive members must rotate through all refreshes"
        );

        // When fewer alive members exist, leftover capacity still probes seeds.
        let small_alive: Vec<(u32, SocketAddr)> = alive.iter().take(3).cloned().collect();
        let targets = select_refresh_targets(
            &seeds,
            small_alive.clone(),
            Vec::new(),
            &AtomicUsize::new(0),
        );
        assert_eq!(targets.len(), MAX_REFRESH_TARGETS);
        for (_, addr) in &small_alive {
            assert!(targets.contains(addr));
        }
        assert!(targets.iter().any(|a| seeds.contains(a)));
    }

    #[test]
    fn client_indirect_member_list_gossip_does_not_refresh_last_heard() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let srv_addr = server.local_addr().unwrap();
        let node1 = NodeDescriptor {
            node_id: 1,
            control_addr: srv_addr,
            ..snapshot_member(1)
        };
        let node2 = NodeDescriptor {
            node_id: 2,
            control_addr: "127.0.0.1:45998".parse().unwrap(),
            ..snapshot_member(2)
        };
        let resp_node1 = node1.clone();
        let resp_node2 = node2.clone();
        let server_thread = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            for round in 0..2 {
                let (n, src) = server.recv_from(&mut buf).unwrap();
                let seq = match ControlMsg::decode(&buf[..n]).unwrap() {
                    ControlMsg::SnapshotReq { seq } => seq,
                    _ => panic!("expected SnapshotReq"),
                };
                let resp = ControlMsg::SnapshotResp {
                    seq,
                    epoch: (round + 1) as u64,
                    members: vec![resp_node1.clone(), resp_node2.clone()],
                }
                .encode();
                server.send_to(&resp, src).unwrap();
            }
        });

        let table = MembershipTable::new_client_sentinel(
            client_sentinel_descriptor(u32::MAX),
            Duration::from_millis(40),
            Duration::from_millis(200),
        );
        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        let cursor = AtomicUsize::new(0);
        assert_eq!(
            refresh_topology_once(
                &[srv_addr],
                &rdma,
                &epoch,
                &snap,
                &table,
                &cursor,
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            2
        );
        thread::sleep(Duration::from_millis(70));
        assert_eq!(
            refresh_topology_once(
                &[srv_addr],
                &rdma,
                &epoch,
                &snap,
                &table,
                &cursor,
                &Mutex::new(UntrustedAdmission::new())
            )
            .unwrap(),
            1,
            "indirect ghost must time out to Suspect instead of being refreshed"
        );
        let s = snap.read();
        let cur1 = s.ring.get_node(1).expect("direct node1 present");
        let cur2 = s.ring.get_node(2).expect("indirect node2 present");
        assert_eq!(
            cur1.status,
            NodeStatus::Alive,
            "directly responding owner must stay Alive via mark_heard"
        );
        assert_eq!(
            cur2.status,
            NodeStatus::Suspect,
            "indirect member-list gossip must not refresh last_heard and defeat sweep_timeouts"
        );
        drop(s);
        server_thread.join().unwrap();
    }

    #[test]
    fn peer_hlc_and_rdma_outcome_validation_rejects_reserved_sentinels() {
        let now = 10_000u64;
        assert!(valid_peer_hlc(0, now));
        assert!(valid_peer_hlc(1, now));
        assert!(valid_peer_hlc(now + MAX_HLC_OBSERVE_SKEW_NS, now));
        assert!(!valid_peer_hlc(directkv_storage::MAX_VALID_HLC, now));
        assert!(!valid_peer_hlc(now + MAX_HLC_OBSERVE_SKEW_NS + 1, now));
        for bad in [u64::MAX - 1, u64::MAX] {
            assert!(!valid_peer_hlc(bad, now), "hlc {bad} must be rejected");
            let direct = SlabReadOutcome::HitPrimaryDirect {
                slot_idx: 1,
                slot_gen: 1,
                len: 8,
                crc32c: 0,
                hlc_ts: bad,
            };
            assert!(rdma_outcome_hit(direct, 1).is_none());
            let assoc = SlabReadOutcome::HitAssociativeDir {
                slot_idx: 1,
                slot_gen: 1,
                len: 8,
                crc32c: 0,
                hlc_ts: bad,
            };
            assert!(rdma_outcome_hit(assoc, 1).is_none());
        }
        // Live values (Ok / RDMA hit) may never carry HLC 0.
        for hit in [
            SlabReadOutcome::HitPrimaryDirect {
                slot_idx: 1,
                slot_gen: 1,
                len: 8,
                crc32c: 0,
                hlc_ts: 0,
            },
            SlabReadOutcome::HitAssociativeDir {
                slot_idx: 1,
                slot_gen: 1,
                len: 8,
                crc32c: 0,
                hlc_ts: 0,
            },
        ] {
            assert!(
                rdma_outcome_hit(hit, 1).is_none(),
                "RDMA hit with hlc_ts == 0 must be rejected"
            );
        }
        let ok = SlabReadOutcome::HitPrimaryDirect {
            slot_idx: 1,
            slot_gen: 1,
            len: 8,
            crc32c: 0,
            hlc_ts: 7,
        };
        assert_eq!(rdma_outcome_hit(ok, 1).unwrap().1.hlc_ts, 7);
        let at_cap = SlabReadOutcome::HitPrimaryDirect {
            slot_idx: 1,
            slot_gen: 1,
            len: MAX_DP_PAYLOAD,
            crc32c: 0,
            hlc_ts: 7,
        };
        assert!(rdma_outcome_hit(at_cap, 1).is_some());
        let oversize = SlabReadOutcome::HitAssociativeDir {
            slot_idx: 1,
            slot_gen: 1,
            len: MAX_DP_PAYLOAD + 1,
            crc32c: 0,
            hlc_ts: 7,
        };
        assert!(rdma_outcome_hit(oversize, 1).is_none());
    }

    enum FakeGetReply {
        Ok {
            data: Vec<u8>,
            hlc: u64,
        },
        /// Reply with an explicitly forged CRC (used to prove forged 0 is
        /// rejected rather than bypassing integrity checks).
        OkWithRawCrc {
            data: Vec<u8>,
            hlc: u64,
            crc: u32,
        },
        NotFound {
            hlc: u64,
        },
    }

    type FakeOps = Arc<std::sync::Mutex<Vec<(u8, u64)>>>;

    fn spawn_fake_data_node(
        node_id: u32,
        reply: FakeGetReply,
        ops: FakeOps,
    ) -> (NodeDescriptor, thread::JoinHandle<()>) {
        spawn_fake_data_node_with_mutation_reply(node_id, reply, None, ops)
    }

    fn spawn_fake_data_node_with_mutation_reply(
        node_id: u32,
        reply: FakeGetReply,
        mutation_reply: Option<(u16, u64)>,
        ops: FakeOps,
    ) -> (NodeDescriptor, thread::JoinHandle<()>) {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let desc = NodeDescriptor {
            node_id,
            arena_id: node_id as u64,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: "127.0.0.1:1".parse().unwrap(),
            data_addr: addr,
            numa_node: -1,
            rkey: 0,
            arena_len: 0,
            num_slots: 0,
            slot_stride: 0,
            shm_name: String::new(),
        };
        let handle = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            loop {
                let mut req = [0u8; directkv_core::protocol::DATA_HEADER_LEN];
                if stream.read_exact(&mut req).is_err() {
                    break;
                }
                let hdr = directkv_core::protocol::DataFrameHeader::from_bytes(&req).unwrap();
                ops.lock().unwrap().push((hdr.opcode, hdr.hlc_ts));
                if hdr.payload_len > 0 {
                    let mut discard = vec![0u8; hdr.payload_len as usize];
                    if stream.read_exact(&mut discard).is_err() {
                        break;
                    }
                }
                let op = directkv_core::protocol::DataOp::from_u8(hdr.opcode).unwrap();
                let (status, body, hlc, crc): (u16, Vec<u8>, u64, u32) = match (op, &reply) {
                    (
                        directkv_core::protocol::DataOp::Put
                        | directkv_core::protocol::DataOp::Delete,
                        _,
                    ) if mutation_reply.is_some() => {
                        let (status, hlc) = mutation_reply.unwrap();
                        (status, Vec::new(), hlc, 0)
                    }
                    (directkv_core::protocol::DataOp::Get, FakeGetReply::Ok { data, hlc }) => {
                        let crc = crc32c_hw(data);
                        (DataStatus::Ok as u16, data.clone(), *hlc, crc)
                    }
                    (
                        directkv_core::protocol::DataOp::Get,
                        FakeGetReply::OkWithRawCrc { data, hlc, crc },
                    ) => (DataStatus::Ok as u16, data.clone(), *hlc, *crc),
                    (directkv_core::protocol::DataOp::Get, FakeGetReply::NotFound { hlc }) => {
                        (DataStatus::NotFound as u16, Vec::new(), *hlc, 0)
                    }
                    _ => (
                        DataStatus::Ok as u16,
                        Vec::new(),
                        0,
                        if op == directkv_core::protocol::DataOp::Put {
                            hdr.payload_crc32c
                        } else {
                            0
                        },
                    ),
                };
                let mut resp = directkv_core::protocol::DataFrameHeader::new(
                    op,
                    hdr.req_id,
                    hdr.key(),
                    body.len() as u32,
                    crc,
                    hlc,
                );
                resp.status = status;
                if stream.write_all(&resp.to_bytes()).is_err() {
                    break;
                }
                if !body.is_empty() && stream.write_all(&body).is_err() {
                    break;
                }
            }
        });
        (desc, handle)
    }

    fn fake_quorum_client(nodes: Vec<NodeDescriptor>) -> DirectKvClient {
        let mut ring = ConsistentHashRing::new(128);
        for n in nodes {
            ring.upsert_member(n);
        }
        let rdma = Arc::new(ShmRdmaFabric::new());
        let snapshot = Arc::new(RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ring, &rdma,
        ))));
        let cfg = ClientConfig {
            seeds: Vec::new(),
            replication_factor: 2,
            write_quorum: 1,
            read_quorum: 1,
            transport_mode: TransportMode::TcpOnly,
            spread_hot_reads: false,
            l0_cache_bytes: 0,
            l0_cache_ttl: DEFAULT_L0_TTL,
            topology_refresh_interval: Duration::from_secs(3600),
        };
        let mut hints = Vec::with_capacity(HINT_SHARDS);
        for _ in 0..HINT_SHARDS {
            hints.push(RwLock::new(HashMap::new()));
        }
        DirectKvClient {
            config: cfg,
            client_id: NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed),
            topo_epoch: Arc::new(AtomicU64::new(1)),
            snapshot,
            membership: Arc::new(new_client_membership()),
            rdma,
            tcp: Arc::new(TcpPool::new(MAX_IDLE_PER_NODE)),
            l0: None,
            hints,
            hint_count: AtomicUsize::new(0),
            req_id_gen: AtomicU64::new(1),
            hlc: Mutex::new(HlcState::default()),
            shutdown: Arc::new(AtomicBool::new(false)),
            refresh_thread: Mutex::new(None),
            refresh_lock: Arc::new(Mutex::new(())),
            refresh_cursor: Arc::new(AtomicUsize::new(0)),
            untrusted_admission: Arc::new(Mutex::new(UntrustedAdmission::new())),
            metrics: ClientMetrics::default(),
        }
    }

    fn spawn_put_responder(
        node_id: u32,
        handler: impl Fn(&directkv_core::protocol::DataFrameHeader) -> (DataStatus, u32)
            + Send
            + Sync
            + 'static,
    ) -> (NodeDescriptor, Arc<AtomicBool>) {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let desc = NodeDescriptor {
            control_addr: "127.0.0.1:1".parse().unwrap(),
            data_addr: addr,
            ..snapshot_member(node_id)
        };
        let handler = Arc::new(handler);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        thread::spawn(move || loop {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let h = handler.clone();
                    thread::spawn(move || {
                        stream
                            .set_read_timeout(Some(Duration::from_secs(2)))
                            .unwrap();
                        loop {
                            let mut req = [0u8; directkv_core::protocol::DATA_HEADER_LEN];
                            if stream.read_exact(&mut req).is_err() {
                                break;
                            }
                            let hdr =
                                directkv_core::protocol::DataFrameHeader::from_bytes(&req).unwrap();
                            let mut discard = vec![0u8; hdr.payload_len as usize];
                            if stream.read_exact(&mut discard).is_err() {
                                break;
                            }
                            let (status, crc) = h(&hdr);
                            let mut resp = directkv_core::protocol::DataFrameHeader::new(
                                directkv_core::protocol::DataOp::Put,
                                hdr.req_id,
                                hdr.key(),
                                0,
                                crc,
                                0,
                            );
                            resp.status = status as u16;
                            if stream.write_all(&resp.to_bytes()).is_err() {
                                break;
                            }
                        }
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        });
        (desc, stop)
    }

    #[test]
    fn quorum_drops_malformed_not_found_and_repairs_with_valid_hlc_only() {
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::NotFound { hlc: u64::MAX - 1 },
            ops1.clone(),
        );
        let payload = vec![0x42u8; 64];
        let (n2, h2) = spawn_fake_data_node(
            2,
            FakeGetReply::Ok {
                data: payload.clone(),
                hlc: 7,
            },
            ops2.clone(),
        );
        let client = fake_quorum_client(vec![n1, n2]);
        let key = BlockKey::from_bytes(950, b"fake-quorum");
        let mut out = Vec::new();
        let res = client
            .get_quorum_with_repair(key, &mut out)
            .expect("quorum drops malformed NotFound response")
            .expect("valid replica supplies value");
        assert_eq!(res.hlc_ts, 7);
        assert_eq!(out, payload);
        // Malformed replica response was dropped (no repair/delete sent at
        // the invalid HLC); good replica had nothing stale to repair.
        let ops1 = ops1.lock().unwrap().clone();
        let ops2 = ops2.lock().unwrap().clone();
        assert_eq!(ops1.len(), 1);
        assert_eq!(ops1[0].0, directkv_core::protocol::DataOp::Get as u8);
        assert_eq!(ops2.len(), 1);
        assert_eq!(ops2[0].0, directkv_core::protocol::DataOp::Get as u8);
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();

        // Now the missing replica reports hlc=0 (no exact tombstone). The
        // valid value wins and the repair PUT must carry the valid HLC 7.
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(1, FakeGetReply::NotFound { hlc: 0 }, ops1.clone());
        let (n2, h2) = spawn_fake_data_node(
            2,
            FakeGetReply::Ok {
                data: payload.clone(),
                hlc: 7,
            },
            ops2.clone(),
        );
        let client = fake_quorum_client(vec![n1, n2]);
        let mut out = Vec::new();
        let res = client
            .get_quorum_with_repair(key, &mut out)
            .expect("live value wins over tombstone-less NotFound")
            .expect("valid replica supplies value");
        assert_eq!(res.hlc_ts, 7);
        let ops1 = ops1.lock().unwrap().clone();
        assert!(
            ops1.iter()
                .any(|&(op, hlc)| { op == directkv_core::protocol::DataOp::Put as u8 && hlc == 7 }),
            "repair must use the valid winning HLC 7, ops={ops1:?}"
        );
        assert!(
            ops1.iter()
                .all(|&(op, _)| op != directkv_core::protocol::DataOp::Delete as u8),
            "must never issue destructive delete at a synthetic floor"
        );
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn single_read_rejects_malformed_not_found_hlc_instead_of_clean_miss() {
        let ops: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) =
            spawn_fake_data_node(1, FakeGetReply::NotFound { hlc: u64::MAX }, ops.clone());
        let client = fake_quorum_client(vec![n1]);
        let key = BlockKey::from_bytes(951, b"fake-single");
        let mut out = Vec::new();
        let err = client
            .get(key, &mut out)
            .expect_err("sentinel NotFound HLC must be rejected as malformed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        drop(client);
        h1.join().unwrap();
    }

    #[test]
    fn forged_zero_payload_crc_is_rejected_but_empty_payload_passes() {
        let ops: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::OkWithRawCrc {
                data: vec![0xABu8; 32],
                hlc: 7,
                crc: 0,
            },
            ops,
        );
        let client = fake_quorum_client(vec![n1]);
        let key = BlockKey::from_bytes(952, b"forged-zero-crc");
        let mut out = Vec::new();
        let err = client
            .get(key, &mut out)
            .expect_err("forged payload_crc32c=0 on non-empty body must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut out = Vec::new();
        assert!(
            client.get_quorum_with_repair(key, &mut out).is_err(),
            "quorum read must reject forged zero CRC too"
        );
        drop(client);
        h1.join().unwrap();

        // Empty payload legitimately hashes to 0 and must still pass.
        let ops: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: Vec::new(),
                hlc: 9,
            },
            ops,
        );
        let client = fake_quorum_client(vec![n1]);
        let key = BlockKey::from_bytes(953, b"empty-crc-zero");
        let mut out = vec![0xAAu8; 4];
        let res = client
            .get(key, &mut out)
            .expect("empty payload with crc 0 passes")
            .expect("value present");
        assert_eq!(res.len, 0);
        assert_eq!(res.crc32c, 0);
        assert_eq!(res.hlc_ts, 9);
        assert!(out.is_empty());
        drop(client);
        h1.join().unwrap();
    }

    #[test]
    fn ok_response_with_zero_or_sentinel_hlc_is_rejected() {
        for bad_hlc in [0u64, u64::MAX - 1, u64::MAX] {
            let ops: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
            let (n1, h1) = spawn_fake_data_node(
                1,
                FakeGetReply::Ok {
                    data: vec![0x5Au8; 16],
                    hlc: bad_hlc,
                },
                ops,
            );
            let client = fake_quorum_client(vec![n1]);
            let key = BlockKey::from_bytes(954, b"ok-bad-hlc");
            let mut out = Vec::new();
            let err = client
                .get(key, &mut out)
                .expect_err("Ok response with invalid HLC must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            let mut out = Vec::new();
            assert!(
                client.get_quorum_with_repair(key, &mut out).is_err(),
                "quorum Ok with hlc={bad_hlc} must be rejected"
            );
            drop(client);
            h1.join().unwrap();
        }
    }

    #[test]
    fn put_rejects_ok_response_with_mismatched_payload_crc() {
        let ops: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        // Fake node replies DataStatus::Ok with payload_crc32c = 0 for Put.
        let (n1, h1) = spawn_fake_data_node_with_mutation_reply(
            1,
            FakeGetReply::NotFound { hlc: 0 },
            Some((DataStatus::Ok as u16, 0)),
            ops,
        );
        let client = fake_quorum_client(vec![n1]);
        let key = BlockKey::from_bytes(955, b"put-crc-mismatch");
        let payload = vec![0xABu8; 32];
        let err = client
            .put(key, &payload)
            .expect_err("Ok PUT response with mismatched payload CRC must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        drop(client);
        h1.join().unwrap();
    }

    #[test]
    fn equal_hlc_tie_break_prefers_tombstone_in_both_replica_orders() {
        let payload = vec![0x3Cu8; 48];
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(1, FakeGetReply::NotFound { hlc: 100 }, ops1.clone());
        let (n2, h2) = spawn_fake_data_node(
            2,
            FakeGetReply::Ok {
                data: payload,
                hlc: 100,
            },
            ops2.clone(),
        );
        let client = fake_quorum_client(vec![n1, n2]);
        let ring = client.ring_snapshot();
        let mut tombstone_first = None;
        let mut value_first = None;
        for i in 0..512u64 {
            let key = BlockKey::from_bytes(960, &i.to_le_bytes());
            let replicas = ring.preference_list(key, 2);
            assert_eq!(replicas.len, 2);
            if replicas.ids[0] == 1 {
                tombstone_first.get_or_insert(key);
            } else {
                value_first.get_or_insert(key);
            }
            if tombstone_first.is_some() && value_first.is_some() {
                break;
            }
        }
        let tombstone_first = tombstone_first.expect("found key with tombstone replica first");
        let value_first = value_first.expect("found key with value replica first");

        for (label, key) in [
            ("[tombstone@H, value@H]", tombstone_first),
            ("[value@H, tombstone@H]", value_first),
        ] {
            let mut out = vec![0xAAu8; 8];
            let res = client
                .get_quorum_with_repair(key, &mut out)
                .unwrap_or_else(|e| panic!("{label} quorum read failed: {e}"));
            assert!(
                res.is_none(),
                "{label}: tombstone must beat value at equal HLC"
            );
            assert!(out.is_empty(), "{label}: tombstone read returns None");
        }
        // Both stale value replicas were repaired with durable deletes at H.
        let ops2 = ops2.lock().unwrap().clone();
        let delete_repairs = ops2
            .iter()
            .filter(|&&(op, hlc)| op == directkv_core::protocol::DataOp::Delete as u8 && hlc == 100)
            .count();
        assert_eq!(
            delete_repairs, 2,
            "both equal-HLC orders must delete-repair the stale value replica: {ops2:?}"
        );
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }
    struct TestClockOverride;

    impl TestClockOverride {
        fn set(ns: u64) -> Self {
            TEST_CLOCK_NOW_NS.with(|c| c.set(Some(ns)));
            Self
        }
    }

    impl Drop for TestClockOverride {
        fn drop(&mut self) {
            TEST_CLOCK_NOW_NS.with(|c| c.set(None));
        }
    }

    #[test]
    fn transient_future_clock_bad_request_rolls_back_and_recovers() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        const FUTURE_SKEW_NS: u64 = directkv_core::protocol::MAX_HLC_FUTURE_SKEW_NS;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let desc = NodeDescriptor {
            node_id: 1,
            arena_id: 1,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: "127.0.0.1:1".parse().unwrap(),
            data_addr: addr,
            numa_node: -1,
            rkey: 0,
            arena_len: 0,
            num_slots: 0,
            slot_stride: 0,
            shm_name: String::new(),
        };
        let handle = thread::spawn(move || {
            // Two client puts: the future-HLC attempt (rejected, stream
            // dropped) and the corrected-clock retry on a fresh connection.
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                loop {
                    let mut req = [0u8; directkv_core::protocol::DATA_HEADER_LEN];
                    if stream.read_exact(&mut req).is_err() {
                        break;
                    }
                    let hdr = directkv_core::protocol::DataFrameHeader::from_bytes(&req).unwrap();
                    if hdr.payload_len > 0 {
                        let mut discard = vec![0u8; hdr.payload_len as usize];
                        if stream.read_exact(&mut discard).is_err() {
                            break;
                        }
                    }
                    let op = directkv_core::protocol::DataOp::from_u8(hdr.opcode).unwrap();
                    let mut resp = directkv_core::protocol::DataFrameHeader::new(
                        op,
                        hdr.req_id,
                        hdr.key(),
                        0,
                        0,
                        hdr.hlc_ts,
                    );
                    if hdr.hlc_ts <= current_time_ns().saturating_add(FUTURE_SKEW_NS) {
                        resp.status = DataStatus::Ok as u16;
                        resp.payload_crc32c = hdr.payload_crc32c;
                    } else {
                        resp.status = DataStatus::BadRequest as u16;
                    }
                    if stream.write_all(&resp.to_bytes()).is_err() {
                        break;
                    }
                }
            }
        });

        let client = fake_quorum_client(vec![desc]);
        let key = BlockKey::from_bytes(970, b"future-clock-rollback");
        let payload = vec![0x5Au8; 64];
        let real_now = current_time_ns();
        {
            let _clock = TestClockOverride::set(real_now + 600 * 1_000_000_000);
            let err = client
                .put(key, &payload)
                .expect_err("future HLC beyond skew window must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
        assert_eq!(
            client.hlc.lock().issued,
            0,
            "BadRequest from all replicas must roll back the unaccepted future HLC"
        );
        let crc = client
            .put(key, &payload)
            .expect("corrected clock must recover after rollback");
        assert_eq!(crc, crc32c_hw(&payload));
        drop(client);
        handle.join().unwrap();
    }

    #[test]
    fn read_repair_value_bad_request_fails_closed() {
        let payload = vec![0x33u8; 48];
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: payload.clone(),
                hlc: 10,
            },
            ops1,
        );
        let (n2, h2) = spawn_fake_data_node_with_mutation_reply(
            2,
            FakeGetReply::NotFound { hlc: 0 },
            Some((DataStatus::BadRequest as u16, 0)),
            ops2,
        );
        let client = fake_quorum_client(vec![n1, n2]);
        let key = BlockKey::from_bytes(971, b"repair-put-badrequest");
        let mut out = Vec::new();
        let err = client
            .get_quorum_with_repair(key, &mut out)
            .expect_err("BadRequest during value read-repair must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn read_repair_tombstone_bad_request_fails_closed() {
        let payload = vec![0x44u8; 48];
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(1, FakeGetReply::NotFound { hlc: 100 }, ops1);
        let (n2, h2) = spawn_fake_data_node_with_mutation_reply(
            2,
            FakeGetReply::Ok {
                data: payload,
                hlc: 50,
            },
            Some((DataStatus::BadRequest as u16, 0)),
            ops2,
        );
        let client = fake_quorum_client(vec![n1, n2]);
        let key = BlockKey::from_bytes(972, b"repair-delete-badrequest");
        let mut out = Vec::new();
        let err = client
            .get_quorum_with_repair(key, &mut out)
            .expect_err("BadRequest during tombstone read-repair must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn read_repair_tombstone_not_found_absent_replica_is_best_effort_skip() {
        let payload = vec![0x45u8; 48];
        // NotFound with hlc 0 (higher durable GC floor) or < best_hlc (older
        // retained per-key state) on an absent replica is an idempotent
        // best-effort skip and must not fail the established quorum read or
        // increment the repair metric.
        for (reply_hlc, expected_repairs) in [
            (0u64, 0u64),
            (90, 0),
            (100, 1),
            (120, 1),
            (u64::MAX - 3, 0),
            (u64::MAX - 1, 0),
            (u64::MAX, 0),
        ] {
            let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
            let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
            let (n1, h1) = spawn_fake_data_node(1, FakeGetReply::NotFound { hlc: 100 }, ops1);
            let (n2, h2) = spawn_fake_data_node_with_mutation_reply(
                2,
                FakeGetReply::Ok {
                    data: payload.clone(),
                    hlc: 50,
                },
                Some((DataStatus::NotFound as u16, reply_hlc)),
                ops2,
            );
            let client = fake_quorum_client(vec![n1, n2]);
            let key = BlockKey::from_bytes(976, b"repair-delete-skip");
            let mut out = vec![0xAAu8; 4];
            let res = client
                .get_quorum_with_repair(key, &mut out)
                .unwrap_or_else(|e| panic!("reply_hlc={reply_hlc} must not fail quorum: {e}"));
            assert!(res.is_none());
            assert!(out.is_empty());
            assert_eq!(
                client.metrics.read_repairs.load(Ordering::Relaxed),
                expected_repairs,
                "reply_hlc={reply_hlc} repair metric mismatch"
            );
            drop(client);
            h1.join().unwrap();
            h2.join().unwrap();
        }

        // StorageErr during tombstone repair still fails closed.
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(1, FakeGetReply::NotFound { hlc: 100 }, ops1);
        let (n2, h2) = spawn_fake_data_node_with_mutation_reply(
            2,
            FakeGetReply::Ok {
                data: payload,
                hlc: 50,
            },
            Some((DataStatus::StorageErr as u16, 0)),
            ops2,
        );
        let client = fake_quorum_client(vec![n1, n2]);
        let key = BlockKey::from_bytes(977, b"repair-delete-storage-err");
        let mut out = Vec::new();
        let err = client
            .get_quorum_with_repair(key, &mut out)
            .expect_err("StorageErr during tombstone repair must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn stale_put_l0_invalidation_uses_newer_conflict_hlc() {
        let ops: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node_with_mutation_reply(
            1,
            FakeGetReply::NotFound { hlc: 0 },
            Some((DataStatus::Stale as u16, 300)),
            ops.clone(),
        );
        let mut client = fake_quorum_client(vec![n1]);
        client.config.write_quorum = 1;
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let key = BlockKey::from_bytes(978, b"stale-put-l0-conflict");
        let l0 = client.l0.as_ref().unwrap();
        l0.put(key, vec![1u8; 32], 11, 250);
        let _clock = TestClockOverride::set(100);
        let err = client
            .put(key, &[2u8; 32])
            .expect_err("stale PUT must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut out = Vec::new();
        assert!(
            l0.get(key, &mut out).is_none(),
            "stale conflict @300 must evict older cached value @250"
        );
        l0.put(key, vec![1u8; 32], 11, 250);
        assert!(
            l0.get(key, &mut out).is_none(),
            "conflict watermark @300 must reject re-caching stale value @250"
        );
        // Behind-clock client observes the conflict HLC and its next write
        // advances strictly past it.
        assert!(client.hlc.lock().issued >= 300);
        let _ = client.put(key, &[2u8; 32]);
        let ops = ops.lock().unwrap();
        assert!(
            ops.len() >= 2 && ops[1].1 > 300,
            "next write after stale conflict must exceed conflict hlc: {ops:?}"
        );
        drop(ops);
        drop(client);
        h1.join().unwrap();
    }

    #[test]
    fn stale_conflict_advances_hlc_without_l0_enabled() {
        let ops: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node_with_mutation_reply(
            1,
            FakeGetReply::NotFound { hlc: 0 },
            Some((DataStatus::Stale as u16, 500)),
            ops.clone(),
        );
        let mut client = fake_quorum_client(vec![n1]);
        client.config.write_quorum = 1;
        let key = BlockKey::from_bytes(981, b"stale-put-no-l0");
        let _clock = TestClockOverride::set(100);
        assert!(client.put(key, &[1u8; 32]).is_err());
        let _ = client.put(key, &[1u8; 32]);
        let ops = ops.lock().unwrap();
        assert!(
            ops.len() >= 2 && ops[1].1 > 500,
            "behind-clock client must advance past stale conflict without L0: {ops:?}"
        );
        drop(ops);
        drop(client);
        h1.join().unwrap();
    }

    #[test]
    fn quorum_read_failed_repair_never_leaves_unconfirmed_l0_value() {
        let payload = vec![0x66u8; 64];
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: payload.clone(),
                hlc: 100,
            },
            ops1,
        );
        let (n2, h2) = spawn_fake_data_node_with_mutation_reply(
            2,
            FakeGetReply::NotFound { hlc: 0 },
            Some((DataStatus::StorageErr as u16, 0)),
            ops2,
        );
        let mut client = fake_quorum_client(vec![n1, n2]);
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let key = BlockKey::from_bytes(979, b"repair-error-l0");
        client.l0.as_ref().unwrap().put(key, vec![0u8; 8], 1, 10);
        let mut out = Vec::new();
        let err = client
            .get_quorum_with_repair(key, &mut out)
            .expect_err("failed read-repair must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut cached = Vec::new();
        assert!(
            client.l0.as_ref().unwrap().get(key, &mut cached).is_none(),
            "failed repair must leave no confirmed value in L0"
        );
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn quorum_read_rejects_equal_hlc_conflicting_crc() {
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: vec![0xA1u8; 48],
                hlc: 200,
            },
            ops1,
        );
        let (n2, h2) = spawn_fake_data_node(
            2,
            FakeGetReply::Ok {
                data: vec![0xB2u8; 48],
                hlc: 200,
            },
            ops2,
        );
        let mut client = fake_quorum_client(vec![n1, n2]);
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let key = BlockKey::from_bytes(984, b"equal-hlc-crc-conflict");
        client.l0.as_ref().unwrap().put(key, vec![0u8; 8], 1, 50);
        let mut out = Vec::new();
        let err = client
            .get_quorum_with_repair(key, &mut out)
            .expect_err("equal-HLC conflicting CRCs must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut cached = Vec::new();
        assert!(client.l0.as_ref().unwrap().get(key, &mut cached).is_none());
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn quorum_read_rejects_equal_hlc_conflicting_bytes_with_same_crc() {
        let data_a = vec![205u8, 113, 46, 146, 91, 230, 103, 12];
        let data_b = vec![41u8, 8, 129, 120, 35, 108, 22, 121];
        assert_eq!(crc32c_hw(&data_a), crc32c_hw(&data_b));
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: data_a,
                hlc: 200,
            },
            ops1,
        );
        let (n2, h2) = spawn_fake_data_node(
            2,
            FakeGetReply::Ok {
                data: data_b,
                hlc: 200,
            },
            ops2,
        );
        let mut client = fake_quorum_client(vec![n1, n2]);
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let key = BlockKey::from_bytes(985, b"equal-hlc-collision");
        client.l0.as_ref().unwrap().put(key, vec![0u8; 8], 1, 50);
        let mut out = Vec::new();
        let err = client
            .get_quorum_with_repair(key, &mut out)
            .expect_err("equal-HLC same-CRC different-byte payloads must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut cached = Vec::new();
        assert!(client.l0.as_ref().unwrap().get(key, &mut cached).is_none());
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn hints_skip_primary_slot_and_record_or_evict_collisions() {
        let client = fake_quorum_client(Vec::new());
        let key = BlockKey::from_bytes(980, b"collision-hint-test");
        let num_slots = 64u32;
        let primary = key.primary_slot(num_slots as usize) as u32;
        let collision = (primary + 1) % num_slots;

        // Primary-slot writes must not populate the hint cache.
        client.put_hint(key, 1, primary, num_slots);
        assert_eq!(client.hint_count.load(Ordering::Relaxed), 0);
        assert_eq!(client.get_hint(key, 1), None);

        // Collision-slot writes populate the hint cache and can be read back.
        client.put_hint(key, 1, collision, num_slots);
        assert_eq!(client.hint_count.load(Ordering::Relaxed), 1);
        assert_eq!(client.get_hint(key, 1), Some(collision));

        // Moving back to the primary slot clears the stale collision hint.
        client.put_hint(key, 1, primary, num_slots);
        assert_eq!(client.hint_count.load(Ordering::Relaxed), 0);
        assert_eq!(client.get_hint(key, 1), None);
    }

    #[test]
    fn concurrent_bad_request_rollback_does_not_wedge_hlc() {
        let calls = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let (calls_h, barrier_h) = (calls.clone(), barrier.clone());
        let (desc, stop) = spawn_put_responder(1, move |hdr| {
            let idx = calls_h.fetch_add(1, Ordering::SeqCst);
            if hdr.hlc_ts > current_time_ns() + directkv_core::protocol::MAX_HLC_FUTURE_SKEW_NS {
                if idx < 2 {
                    barrier_h.wait();
                }
                (DataStatus::BadRequest, 0)
            } else {
                (DataStatus::Ok, hdr.payload_crc32c)
            }
        });
        let client = Arc::new(fake_quorum_client(vec![desc]));
        let key = BlockKey::from_bytes(973, b"concurrent-future-rollback");
        let payload = vec![0x6Bu8; 64];
        let real_now = current_time_ns();
        let mut threads = Vec::new();
        for _ in 0..2 {
            let (c, p) = (client.clone(), payload.clone());
            threads.push(thread::spawn(move || {
                let _clock = TestClockOverride::set(real_now + 600 * 1_000_000_000);
                c.put(key, &p)
            }));
        }
        for h in threads {
            let err = h.join().unwrap().expect_err("future HLC must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
        let st = client.hlc.lock();
        assert_eq!((st.issued, st.committed), (0, 0));
        assert!(st.pending.is_empty());
        drop(st);
        let crc = client
            .put(key, &payload)
            .expect("corrected clock must recover after concurrent rollback");
        assert_eq!(crc, crc32c_hw(&payload));
        stop.store(true, Ordering::Relaxed);
    }

    #[test]
    fn quorum_shortfall_early_return_does_not_advance_hlc() {
        let mut client = fake_quorum_client(vec![snapshot_member(1)]);
        client.config.write_quorum = 5;
        let key = BlockKey::from_bytes(974, b"quorum-shortfall-hlc");
        let _clock = TestClockOverride::set(current_time_ns() + 600 * 1_000_000_000);
        let err = client
            .put(key, &[0x7Cu8; 32])
            .expect_err("quorum shortfall must fail");
        assert_eq!(err.kind(), io::ErrorKind::NotConnected);
        let st = client.hlc.lock();
        assert_eq!((st.issued, st.committed), (0, 0));
        assert!(st.pending.is_empty());
    }

    #[test]
    fn partial_apply_ok_plus_bad_request_does_not_roll_back_hlc() {
        let ok_hlc = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ok_hlc_h = ok_hlc.clone();
        let (ok_desc, stop1) = spawn_put_responder(1, move |hdr| {
            ok_hlc_h.lock().unwrap().push(hdr.hlc_ts);
            (DataStatus::Ok, hdr.payload_crc32c)
        });
        let (bad_desc, stop2) = spawn_put_responder(2, |_hdr| (DataStatus::BadRequest, 0));
        let mut client = fake_quorum_client(vec![ok_desc, bad_desc]);
        client.config.write_quorum = 2;
        let key = BlockKey::from_bytes(975, b"partial-apply-hlc");
        let err = client
            .put(key, &[0x7Du8; 48])
            .expect_err("one BadRequest replica prevents write quorum");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        let attempted = *ok_hlc.lock().unwrap().last().expect("Ok replica got put");
        let st = client.hlc.lock();
        assert_eq!((st.issued, st.committed), (attempted, attempted));
        assert!(st.pending.is_empty());
        stop1.store(true, Ordering::Relaxed);
        stop2.store(true, Ordering::Relaxed);
    }

    #[test]
    fn malicious_non_seed_snapshot_cannot_flood_ring_or_kill_real_nodes() {
        let (seed_sock, attacker_sock) = (
            UdpSocket::bind("127.0.0.1:0").unwrap(),
            UdpSocket::bind("127.0.0.1:0").unwrap(),
        );
        let (seed_addr, attacker_addr) = (
            seed_sock.local_addr().unwrap(),
            attacker_sock.local_addr().unwrap(),
        );
        let node1 = NodeDescriptor {
            control_addr: seed_addr,
            ..snapshot_member(1)
        };
        let attacker = NodeDescriptor {
            control_addr: attacker_addr,
            ..snapshot_member(2)
        };
        let table = new_client_membership();
        assert!(table.merge_member(node1.clone(), false));
        assert!(table.merge_member(attacker.clone(), false));
        let seed_thread = spawn_one_responder(seed_sock, vec![node1.clone()], 1);
        let mut victim_dead = node1.clone();
        victim_dead.incarnation = 9;
        victim_dead.status = NodeStatus::Dead;
        let mut malicious = vec![victim_dead];
        for i in 0..500u32 {
            let mut fake = snapshot_member(1000 + i);
            fake.control_addr = format!("127.0.0.1:{}", 20000 + i).parse().unwrap();
            fake.data_addr = format!("127.0.0.1:{}", 30000 + i).parse().unwrap();
            malicious.push(fake);
        }
        let attacker_thread = spawn_one_responder(attacker_sock, malicious, 99);
        let (rdma, epoch) = (ShmRdmaFabric::new(), AtomicU64::new(0));
        let mut init_ring = ConsistentHashRing::new(128);
        init_ring.upsert_member(node1);
        init_ring.upsert_member(attacker);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(init_ring, &rdma)));
        refresh_topology_once(
            &[seed_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .expect("refresh probes seed and learned attacker");
        let s = snap.read();
        let kept = s.ring.get_node(1).expect("real node must remain");
        assert_eq!((kept.status, kept.incarnation), (NodeStatus::Alive, 1));
        assert!(s.ring.get_node(1499).is_none());
        assert!(s.ring.nodes.len() <= 2 + MAX_UNTRUSTED_NEW_NODES_PER_REFRESH);
        drop(s);
        seed_thread.join().unwrap();
        attacker_thread.join().unwrap();
    }

    #[test]
    fn untrusted_new_node_admission_budget_persists_across_refreshes() {
        let seed_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let attacker_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let seed_addr = seed_sock.local_addr().unwrap();
        let attacker_addr = attacker_sock.local_addr().unwrap();
        let node1 = NodeDescriptor {
            control_addr: seed_addr,
            ..snapshot_member(1)
        };
        let attacker = NodeDescriptor {
            control_addr: attacker_addr,
            ..snapshot_member(2)
        };

        // Eight responsive fakes admitted in the first refresh window so later
        // refreshes can query them without waiting on 150ms UDP timeouts.
        let mut round0_members = Vec::new();
        let mut fake_threads = Vec::new();
        for j in 0..8u32 {
            let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
            let addr = sock.local_addr().unwrap();
            let desc = NodeDescriptor {
                node_id: 2000 + j,
                control_addr: addr,
                ..snapshot_member(2000 + j)
            };
            let d = desc.clone();
            fake_threads.push(spawn_round_responder(sock, 2, move |_| vec![d.clone()]));
            round0_members.push(desc);
        }
        for j in 8..20u32 {
            round0_members.push(snapshot_member(2000 + j));
        }

        let node1_for_seed = node1.clone();
        let seed_thread =
            spawn_round_responder(seed_sock, 3, move |_| vec![node1_for_seed.clone()]);
        let attacker_for_resp = attacker.clone();
        let attacker_thread = spawn_round_responder(attacker_sock, 3, move |round| {
            let mut members = vec![attacker_for_resp.clone()];
            match round {
                0 => members.extend(round0_members.clone()),
                1 => members.extend((0..20u32).map(|j| snapshot_member(2100 + j))),
                _ => members.extend((0..20u32).map(|j| snapshot_member(2200 + j))),
            }
            members
        });

        let table = new_client_membership();
        assert!(table.merge_member(node1.clone(), false));
        assert!(table.merge_member(attacker.clone(), false));
        let (rdma, epoch) = (ShmRdmaFabric::new(), AtomicU64::new(0));
        let mut init_ring = ConsistentHashRing::new(128);
        init_ring.upsert_member(node1);
        init_ring.upsert_member(attacker);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(init_ring, &rdma)));
        let admission = Mutex::new(UntrustedAdmission::new());

        let alive = refresh_topology_once(
            &[seed_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &admission,
        )
        .expect("first refresh");
        assert_eq!(alive, 2 + MAX_UNTRUSTED_NEW_NODES_PER_REFRESH);
        {
            let s = snap.read();
            assert!(s.ring.get_node(2000).is_some());
            assert!(s.ring.get_node(2008).is_none());
        }

        // Second refresh within the same admission window: a fresh batch
        // of unseen IDs must be rejected against the persistent budget.
        let alive = refresh_topology_once(
            &[seed_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &admission,
        )
        .expect("second refresh");
        assert_eq!(alive, 2 + MAX_UNTRUSTED_NEW_NODES_PER_REFRESH);
        let s = snap.read();
        assert!(
            s.ring.get_node(2100).is_none(),
            "new unseen IDs must not reset the admission budget per refresh"
        );
        assert!(s.ring.get_node(2008).is_none());
        drop(s);

        // Expire the sliding window: the next refresh admits a fresh batch.
        admission.lock().expire_for_test();
        let alive = refresh_topology_once(
            &[seed_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &admission,
        )
        .expect("third refresh after window expiry");
        assert_eq!(alive, 2 + 2 * MAX_UNTRUSTED_NEW_NODES_PER_REFRESH);
        let s = snap.read();
        assert!(s.ring.get_node(2200).is_some());
        assert!(s.ring.get_node(2208).is_none());
        assert!(s.ring.get_node(2100).is_none());
        seed_thread.join().unwrap();
        attacker_thread.join().unwrap();
        for t in fake_threads {
            t.join().unwrap();
        }
    }

    #[test]
    fn untrusted_new_descriptor_colliding_with_seed_or_live_member_is_rejected() {
        let seed_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let attacker_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let seed_addr = seed_sock.local_addr().unwrap();
        let attacker_addr = attacker_sock.local_addr().unwrap();
        let node1 = NodeDescriptor {
            control_addr: seed_addr,
            ..snapshot_member(1)
        };
        let attacker = NodeDescriptor {
            control_addr: attacker_addr,
            ..snapshot_member(2)
        };
        let seed_collision = NodeDescriptor {
            node_id: 3000,
            control_addr: seed_addr,
            ..snapshot_member(3000)
        };
        let attacker_control_collision = NodeDescriptor {
            node_id: 3001,
            control_addr: attacker_addr,
            ..snapshot_member(3001)
        };
        let attacker_data_collision = NodeDescriptor {
            node_id: 3002,
            data_addr: attacker.data_addr,
            ..snapshot_member(3002)
        };
        let valid = snapshot_member(3003);

        let seed_thread = spawn_one_responder(seed_sock, vec![node1.clone()], 1);
        let attacker_thread = spawn_one_responder(
            attacker_sock,
            vec![
                attacker.clone(),
                seed_collision,
                attacker_control_collision,
                attacker_data_collision,
                valid,
            ],
            2,
        );

        let table = new_client_membership();
        assert!(table.merge_member(node1.clone(), false));
        assert!(table.merge_member(attacker.clone(), false));
        let (rdma, epoch) = (ShmRdmaFabric::new(), AtomicU64::new(0));
        let mut init_ring = ConsistentHashRing::new(128);
        init_ring.upsert_member(node1);
        init_ring.upsert_member(attacker);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(init_ring, &rdma)));
        let alive = refresh_topology_once(
            &[seed_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .expect("refresh ok");
        assert_eq!(alive, 3, "only the non-colliding descriptor is admitted");
        let s = snap.read();
        assert!(s.ring.get_node(3000).is_none());
        assert!(s.ring.get_node(3001).is_none());
        assert!(s.ring.get_node(3002).is_none());
        assert!(s.ring.get_node(3003).is_some());
        drop(s);
        seed_thread.join().unwrap();
        attacker_thread.join().unwrap();
    }
    #[test]
    fn endpoints_collide_normalizes_ipv4_mapped_ipv6() {
        let mut a = snapshot_member(1);
        a.control_addr = "127.0.0.1:41001".parse().unwrap();
        a.data_addr = "127.0.0.1:42001".parse().unwrap();
        let mut b = snapshot_member(2);
        b.control_addr = "[::ffff:127.0.0.1]:41001".parse().unwrap();
        b.data_addr = "127.0.0.1:43001".parse().unwrap();
        assert!(endpoints_collide(&a, &b));
        b.control_addr = "127.0.0.1:44001".parse().unwrap();
        b.data_addr = "[::ffff:127.0.0.1]:42001".parse().unwrap();
        assert!(endpoints_collide(&a, &b));
        b.data_addr = "[::ffff:127.0.0.1]:45001".parse().unwrap();
        assert!(!endpoints_collide(&a, &b));
    }

    #[test]
    fn invalid_untrusted_descriptors_do_not_burn_admission_budget() {
        let (seed_sock, attacker_sock) = (
            UdpSocket::bind("127.0.0.1:0").unwrap(),
            UdpSocket::bind("127.0.0.1:0").unwrap(),
        );
        let (seed_addr, attacker_addr) = (
            seed_sock.local_addr().unwrap(),
            attacker_sock.local_addr().unwrap(),
        );
        let node1 = NodeDescriptor {
            control_addr: seed_addr,
            ..snapshot_member(1)
        };
        let attacker = NodeDescriptor {
            control_addr: attacker_addr,
            ..snapshot_member(2)
        };
        let mut invalid = vec![
            NodeDescriptor {
                node_id: 3500,
                control_addr: seed_addr,
                ..snapshot_member(3500)
            },
            NodeDescriptor {
                node_id: 3501,
                control_addr: "127.0.0.1:0".parse().unwrap(),
                ..snapshot_member(3501)
            },
        ];
        let mut members = vec![attacker.clone()];
        members.append(&mut invalid);
        for j in 0..12u32 {
            let id = 4000 + j;
            members.push(NodeDescriptor {
                node_id: id,
                control_addr: format!("127.0.0.1:{}", 35000 + j).parse().unwrap(),
                data_addr: format!("127.0.0.1:{}", 36000 + j).parse().unwrap(),
                ..snapshot_member(id)
            });
        }
        let seed_thread = spawn_one_responder(seed_sock, vec![node1.clone()], 1);
        let attacker_thread = spawn_one_responder(attacker_sock, members, 2);
        let table = new_client_membership();
        assert!(table.merge_member(node1.clone(), false));
        assert!(table.merge_member(attacker.clone(), false));
        let (rdma, epoch) = (ShmRdmaFabric::new(), AtomicU64::new(0));
        let mut init_ring = ConsistentHashRing::new(128);
        init_ring.upsert_member(node1);
        init_ring.upsert_member(attacker);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(init_ring, &rdma)));
        let alive = refresh_topology_once(
            &[seed_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .expect("refresh ok");
        assert_eq!(
            alive,
            2 + MAX_UNTRUSTED_NEW_NODES_PER_REFRESH,
            "invalid descriptors must not consume the admission budget"
        );
        let s = snap.read();
        for id in [3500u32, 3501, 4008, 4011] {
            assert!(s.ring.get_node(id).is_none(), "node {id} must be rejected");
        }
        assert!(s.ring.get_node(4007).is_some());
        drop(s);
        seed_thread.join().unwrap();
        attacker_thread.join().unwrap();
    }

    #[test]
    fn tombstone_repair_not_found_observes_newer_hlc_and_invalidates_l0() {
        let payload = vec![0x46u8; 48];
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(1, FakeGetReply::NotFound { hlc: 100 }, ops1);
        let (n2, h2) = spawn_fake_data_node_with_mutation_reply(
            2,
            FakeGetReply::Ok {
                data: payload,
                hlc: 50,
            },
            Some((DataStatus::NotFound as u16, 250)),
            ops2,
        );
        let mut client = fake_quorum_client(vec![n1, n2]);
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let key = BlockKey::from_bytes(985, b"tombstone-repair-newer-hlc");
        client.l0.as_ref().unwrap().put(key, vec![1u8; 16], 1, 200);
        let mut out = Vec::new();
        let res = client
            .get_quorum_with_repair(key, &mut out)
            .expect("tombstone wins over stale value");
        assert!(res.is_none());
        assert!(
            client.hlc.lock().issued >= 250,
            "newer Not-found tombstone HLC must advance client HLC"
        );
        let mut cached = Vec::new();
        assert!(
            client.l0.as_ref().unwrap().get(key, &mut cached).is_none(),
            "newer tombstone watermark must evict cached value at HLC 200"
        );
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn read_repair_ok_with_mismatched_payload_crc_fails_closed() {
        let payload = vec![0x47u8; 48];
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: payload,
                hlc: 100,
            },
            ops1,
        );
        // Mutation Ok echoes payload_crc32c = 0, mismatching the real CRC.
        let (n2, h2) = spawn_fake_data_node_with_mutation_reply(
            2,
            FakeGetReply::NotFound { hlc: 0 },
            Some((DataStatus::Ok as u16, 0)),
            ops2,
        );
        let mut client = fake_quorum_client(vec![n1, n2]);
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let key = BlockKey::from_bytes(986, b"repair-crc-mismatch");
        client.l0.as_ref().unwrap().put(key, vec![0u8; 8], 1, 50);
        let mut out = Vec::new();
        let err = client
            .get_quorum_with_repair(key, &mut out)
            .expect_err("read-repair Ok with mismatched CRC must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut cached = Vec::new();
        assert!(
            client.l0.as_ref().unwrap().get(key, &mut cached).is_none(),
            "failed read-repair must not leave unconfirmed L0 data"
        );
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn untrusted_admission_uses_sliding_window_and_cumulative_cap() {
        let base = Instant::now();
        let w = UNTRUSTED_ADMISSION_WINDOW;
        let mut late = UntrustedAdmission::new();
        let late_at = base + w - Duration::from_millis(100);
        for id in 0..MAX_UNTRUSTED_NEW_NODES_PER_REFRESH as u32 {
            assert!(late.try_admit(id, late_at));
        }
        // Fixed-window reset would admit a burst here; sliding keeps it closed.
        assert!(!late.try_admit(99, base + w + Duration::from_millis(100)));
        assert!(late.try_admit(99, late_at + w));

        let mut capped = UntrustedAdmission::new();
        let mut t = base;
        let mut admitted = 0usize;
        while admitted < MAX_UNTRUSTED_TOTAL_ADMISSIONS {
            if capped.try_admit(10_000 + admitted as u32, t) {
                admitted += 1;
            } else {
                t += w;
            }
        }
        assert_eq!(admitted, MAX_UNTRUSTED_TOTAL_ADMISSIONS);
        assert!(!capped.try_admit(99_999, t + w * 4));
    }

    #[test]
    fn read_repair_stale_conflict_invalidates_l0_and_advances_hlc() {
        let payload = vec![0x55u8; 48];
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: payload.clone(),
                hlc: 100,
            },
            ops1,
        );
        let (n2, h2) = spawn_fake_data_node_with_mutation_reply(
            2,
            FakeGetReply::NotFound { hlc: 0 },
            Some((DataStatus::Stale as u16, 200)),
            ops2,
        );
        let mut client = fake_quorum_client(vec![n1, n2]);
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let key = BlockKey::from_bytes(982, b"repair-stale-l0");
        client.l0.as_ref().unwrap().put(key, vec![0u8; 16], 1, 50);
        let _clock = TestClockOverride::set(100);
        let mut out = Vec::new();
        let err = client
            .get_quorum_with_repair(key, &mut out)
            .expect_err("repair Stale conflict must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut cached = Vec::new();
        assert!(client.l0.as_ref().unwrap().get(key, &mut cached).is_none());
        client
            .l0
            .as_ref()
            .unwrap()
            .put(key, payload, crc32c_hw(&[0x55u8; 48]), 100);
        assert!(
            client.l0.as_ref().unwrap().get(key, &mut cached).is_none(),
            "conflict watermark @200 must reject superseded @100 value"
        );
        assert!(client.hlc.lock().issued >= 200);
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn future_wire_hlc_is_treated_as_malformed_and_cannot_pin_l0() {
        let far = current_time_ns()
            .saturating_add(MAX_HLC_OBSERVE_SKEW_NS)
            .saturating_add(1_000_000_000);
        let payload = vec![0x77u8; 32];
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: payload.clone(),
                hlc: far,
            },
            ops1,
        );
        let mut client = fake_quorum_client(vec![n1]);
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let key = BlockKey::from_bytes(983, b"future-wire-get");
        let mut out = Vec::new();
        let err = client
            .get(key, &mut out)
            .expect_err("out-of-window Get Ok HLC must be malformed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(client.l0.as_ref().unwrap().get(key, &mut out).is_none());
        assert_eq!(client.hlc.lock().issued, 0);
        drop(client);
        h1.join().unwrap();

        // Quorum ranking: a far-future NotFound tombstone must not outrank a
        // valid value or pin L0.
        let ops1: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ops2: FakeOps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (n1, h1) = spawn_fake_data_node(
            1,
            FakeGetReply::Ok {
                data: payload.clone(),
                hlc: 100,
            },
            ops1,
        );
        let (n2, h2) = spawn_fake_data_node(2, FakeGetReply::NotFound { hlc: far }, ops2);
        let mut client = fake_quorum_client(vec![n1, n2]);
        client.l0 = Some(L0ClientCache::new(64 * 1024));
        let res = client
            .get_quorum_with_repair(key, &mut out)
            .expect("valid replica must still satisfy quorum")
            .expect("value must win over malformed future tombstone");
        assert_eq!(res.hlc_ts, 100);
        let mut cached = Vec::new();
        assert_eq!(
            client.l0.as_ref().unwrap().get(key, &mut cached),
            Some((crc32c_hw(&payload), 100))
        );
        drop(client);
        h1.join().unwrap();
        h2.join().unwrap();
    }

    #[test]
    fn high_incarnation_invalid_descriptors_do_not_starve_valid_admission() {
        let (seed_sock, attacker_sock) = (
            UdpSocket::bind("127.0.0.1:0").unwrap(),
            UdpSocket::bind("127.0.0.1:0").unwrap(),
        );
        let (seed_addr, attacker_addr) = (
            seed_sock.local_addr().unwrap(),
            attacker_sock.local_addr().unwrap(),
        );
        let node1 = NodeDescriptor {
            control_addr: seed_addr,
            ..snapshot_member(1)
        };
        let attacker = NodeDescriptor {
            control_addr: attacker_addr,
            ..snapshot_member(2)
        };
        let mut members = vec![attacker.clone()];
        for j in 0..8u32 {
            let id = 3600 + j;
            members.push(NodeDescriptor {
                node_id: id,
                incarnation: if j < 4 {
                    MAX_VALID_INCARNATION + 1
                } else {
                    MAX_INITIAL_INDIRECT_INCARNATION + 1
                },
                control_addr: format!("127.0.0.1:{}", 37000 + j).parse().unwrap(),
                data_addr: format!("127.0.0.1:{}", 38000 + j).parse().unwrap(),
                ..snapshot_member(id)
            });
        }
        for j in 0..4u32 {
            let id = 4000 + j;
            members.push(NodeDescriptor {
                node_id: id,
                control_addr: format!("127.0.0.1:{}", 39000 + j).parse().unwrap(),
                data_addr: format!("127.0.0.1:{}", 40000 + j).parse().unwrap(),
                ..snapshot_member(id)
            });
        }
        let seed_thread = spawn_one_responder(seed_sock, vec![node1.clone()], 1);
        let attacker_thread = spawn_one_responder(attacker_sock, members, 2);
        let table = new_client_membership();
        assert!(table.merge_member(node1.clone(), false));
        assert!(table.merge_member(attacker.clone(), false));
        let (rdma, epoch) = (ShmRdmaFabric::new(), AtomicU64::new(0));
        let mut init_ring = ConsistentHashRing::new(128);
        init_ring.upsert_member(node1);
        init_ring.upsert_member(attacker);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(init_ring, &rdma)));
        let alive = refresh_topology_once(
            &[seed_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .expect("refresh ok");
        assert_eq!(alive, 2 + 4, "all four valid descriptors must be admitted");
        let s = snap.read();
        for id in 4000..4004u32 {
            assert!(s.ring.get_node(id).is_some(), "valid node {id} admitted");
        }
        for id in 3600..3608u32 {
            assert!(s.ring.get_node(id).is_none(), "invalid node {id} rejected");
        }
        drop(s);
        seed_thread.join().unwrap();
        attacker_thread.join().unwrap();
    }

    #[test]
    fn client_sentinel_rekey_skips_evicted_tombstoned_node_id() {
        let table = MembershipTable::new_client_sentinel(
            client_sentinel_descriptor(u32::MAX),
            Duration::from_secs(60),
            Duration::from_millis(200),
        );
        let node0 = snapshot_member(0);
        assert!(table.merge_member(node0.clone(), true));
        let mut suspect = node0;
        suspect.incarnation = 2;
        suspect.status = NodeStatus::Suspect;
        assert!(table.merge_member(suspect, true));
        std::thread::sleep(Duration::from_millis(220));
        table.sweep_timeouts();
        std::thread::sleep(Duration::from_millis(220));
        table.sweep_timeouts();
        assert!(table.member_by_node_id(0).is_none());
        assert!(table.has_eviction_tombstone(0));
        assert!(!table.rekey_self(0), "rekey must refuse tombstoned id 0");

        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let srv_addr = server.local_addr().unwrap();
        let mut claimant = snapshot_member(1);
        claimant.node_id = u32::MAX;
        claimant.control_addr = "127.0.0.1:45100".parse().unwrap();
        claimant.data_addr = "127.0.0.1:45200".parse().unwrap();
        let handle = spawn_one_responder(server, vec![claimant], 1);
        let rdma = ShmRdmaFabric::new();
        let epoch = AtomicU64::new(0);
        let snap = RwLock::new(Arc::new(RoutingSnapshot::from_ring(
            ConsistentHashRing::new(128),
            &rdma,
        )));
        refresh_topology_once(
            &[srv_addr],
            &rdma,
            &epoch,
            &snap,
            &table,
            &AtomicUsize::new(0),
            &Mutex::new(UntrustedAdmission::new()),
        )
        .expect("refresh ok");
        assert_eq!(table.self_id(), 1, "sentinel must skip tombstoned id 0");
        handle.join().unwrap();
    }

    #[test]
    fn oversized_put_early_bad_request_rolls_back_hlc_without_retry() {
        let mut ncfg = directkv_node::NodeConfig::local_default(1, 8, 4096);
        ncfg.enable_shm_rdma = false;
        ncfg.try_mlock = false;
        ncfg.numa_node = None;
        ncfg.remove_nvme_on_drop = false;
        let node = directkv_node::DirectKvNode::start(ncfg).unwrap();
        let seed = node.control_addr();
        let mut cfg = ClientConfig::new(vec![seed]);
        cfg.replication_factor = 1;
        cfg.write_quorum = 1;
        cfg.read_quorum = 1;
        cfg.transport_mode = TransportMode::TcpOnly;
        cfg.topology_refresh_interval = Duration::from_millis(50);
        let client = DirectKvClient::connect(cfg).expect("connect");
        let key = BlockKey::from_bytes(980, b"early-reject-bad-request");
        let small = vec![0x11u8; 128];
        client
            .put(key, &small)
            .expect("small put warms pooled connection");
        let (issued, committed) = {
            let st = client.hlc.lock();
            (st.issued, st.committed)
        };
        assert_eq!(issued, committed);
        let oversized = vec![0x22u8; 8192];
        let err = client
            .put(key, &oversized)
            .expect_err("oversized put must be rejected");
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidInput,
            "must surface BadRequest, got {err}"
        );
        let st = client.hlc.lock();
        assert_eq!(
            (st.issued, st.committed),
            (issued, committed),
            "BadRequest must roll back the unaccepted HLC"
        );
        assert!(st.pending.is_empty());
        assert_eq!(
            node.data_server.total_requests.load(Ordering::Relaxed),
            1,
            "oversized early reject must not be retried as a normal request"
        );
        drop(st);
        let mut probe = Vec::new();
        assert_eq!(
            node.storage.get(key, &mut probe).unwrap().unwrap().len,
            small.len()
        );
        assert_eq!(probe, small);
        client.shutdown();
    }

    #[test]
    fn cairn_quorum_repair_u64_sign_bit_and_decision_boundaries() {
        use crate::quorum_repair_verified::directkv_quorum_repair_verify_compare_antisym;

        let hi_a = (1u64 << 63) - 1;
        let hi_b = 1u64 << 63;
        let max_valid = u64::MAX - 2;
        assert!(is_acceptable_wire_hlc(max_valid, max_valid));
        assert!(!is_acceptable_wire_hlc(0, max_valid));
        assert!(!is_acceptable_wire_hlc(u64::MAX - 1, max_valid));
        assert!(!is_acceptable_wire_hlc(u64::MAX, max_valid));
        assert!(valid_peer_hlc(0, 10));
        assert!(!valid_peer_hlc(u64::MAX - 1, max_valid));
        assert!(is_acceptable_wire_hlc(hi_b, hi_a));
        assert!(!is_acceptable_wire_hlc(hi_b, 100));

        let kinds = [ReplicaKind::Missing, ReplicaKind::Value, ReplicaKind::Tombstone];
        let hlcs = [0u64, 1, hi_a, hi_b, max_valid];
        for &ak in &kinds {
            for &ah in &hlcs {
                for &bk in &kinds {
                    for &bh in &hlcs {
                        assert!(directkv_quorum_repair_verify_compare_antisym(
                            ak, ah as i64, bk, bh as i64
                        ));
                    }
                }
            }
        }
        assert_eq!(
            directkv_quorum_repair_compare_replica_state(
                ReplicaKind::Tombstone,
                hi_b as i64,
                ReplicaKind::Value,
                hi_b as i64
            ),
            RankCmp::Greater
        );
        assert_eq!(
            directkv_quorum_repair_compare_replica_state(
                ReplicaKind::Value,
                hi_a as i64,
                ReplicaKind::Value,
                hi_b as i64
            ),
            RankCmp::Less
        );

        let rb = directkv_quorum_repair_finalize_put_quorum(0, 2, 2, true, false, true);
        assert!(rb.rollback_hlc && rb.outcome == PutFinalizeOutcome::FailQuorum);
        let st = directkv_quorum_repair_finalize_put_quorum(2, 2, 2, false, true, true);
        assert!(!st.rollback_hlc && st.outcome == PutFinalizeOutcome::FailStale);
        let ok_l0 = directkv_quorum_repair_finalize_put_quorum(2, 2, 2, false, false, true);
        assert!(!ok_l0.rollback_hlc && ok_l0.outcome == PutFinalizeOutcome::OkCacheL0);
        let ok_skip = directkv_quorum_repair_finalize_put_quorum(2, 2, 2, false, false, false);
        assert!(!ok_skip.rollback_hlc && ok_skip.outcome == PutFinalizeOutcome::OkSkipL0);

        let del_nf = directkv_quorum_repair_decide_delete_repair_resp(
            WireStatus::NotFound,
            hi_b as i64,
            hi_a as i64,
            hi_b as i64,
            100,
        );
        assert_eq!(del_nf.action, DeleteRepairAction::ObserveInvalidateCount);
        assert_eq!(del_nf.watermark_hlc as u64, hi_b);

        let put_bad_conflict = directkv_quorum_repair_decide_put_repair_resp(
            WireStatus::Stale,
            true,
            u64::MAX as i64,
            hi_a as i64,
            hi_a as i64,
            100,
        );
        assert_eq!(
            put_bad_conflict.action,
            PutRepairAction::InvalidateBestFailInvalidData
        );
        assert_eq!(put_bad_conflict.watermark_hlc as u64, hi_a);
    }
}
