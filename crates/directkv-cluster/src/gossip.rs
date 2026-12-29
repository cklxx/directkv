//! Masterless SWIM Gossip Control Plane over UDP.
//! Completely decoupled from the Data Plane: disseminates node liveness, consistent-hash
//! membership, and RDMA/SHM Memory Region descriptors (`rkey`, `shm_name`, `arena_len`).

use std::collections::{HashMap, HashSet};
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use directkv_core::protocol::{MAX_CONTROL_MEMBERS, MAX_SHM_NAME_LEN};
use directkv_core::{ControlMsg, NodeDescriptor, NodeStatus};
use parking_lot::Mutex;

use crate::membership::{
    normalize_addr, MembershipTable, MAX_INITIAL_INDIRECT_INCARNATION, MAX_VALID_INCARNATION,
};

/// Hard preflight cap for a single UDP control datagram (well under the 64 KiB
/// UDP/IP maximum, leaving headroom for both IPv4 and IPv6 headers).
pub const MAX_GOSSIP_PACKET_BYTES: usize = 60_000;

/// Upper bound on direct probes sent in a single gossip tick. Scales with the
/// membership table cap so liveness holds across `MAX_MEMBERS`.
const MAX_PROBE_FANOUT: usize = crate::membership::MAX_MEMBERS;
/// Cap on member descriptors included in a gossip `Ack` (bounds reflection
/// amplification from a tiny `Ping`).
pub const MAX_ACK_MEMBERS: usize = 64;
/// Per-source `Ping`/`Ack`-reply budget per second. Sized far above normal SWIM
/// probing (16 nodes at 40ms interval is ~25 pings/s per peer) while bounding
/// flood amplification.
pub const MAX_PINGS_PER_SOURCE_PER_SEC: u32 = 128;
/// Bound on distinct per-source rate-limit buckets retained in memory.
const MAX_SOURCE_RATE_BUCKETS: usize = 4096;
/// Bound on relayed indirect-probe bookkeeping entries.
pub const MAX_PENDING_PINGS: usize = 1024;
/// Bound on outbound direct-Ping reply bookkeeping entries.
const MAX_PENDING_OUTBOUND_PINGS: usize = 1024;
/// Bound on requester-side outbound PingReq entries awaiting a relayed Ack.
const MAX_PENDING_RELAYS: usize = 1024;
/// Per-second cap on SnapshotResp replies (reflection/amplification guard).
/// Applied per source bucket first; kept as a global secondary backstop.
pub const MAX_SNAPSHOT_RESPONSES_PER_SEC: u32 = 32;
/// Global per-second cap on `Ack` replies to inbound `Ping`s, matching the
/// `snapshot_rate` global backstop so spoofed-source reflection amplification
/// is bounded even when every packet comes from a distinct source address.
pub const MAX_ACK_REPLIES_PER_SEC: u32 = 32;
/// Global per-second cap on admitting brand-new control endpoints into the
/// membership table. Stops an unauthenticated sender from filling all member
/// slots with self-admitted `Ping` descriptors.
pub const MAX_NEW_MEMBER_ADMISSIONS_PER_SEC: u32 = 32;
/// Maximum number of brand-new member descriptors an inbound `Ack` may admit
/// in a single packet. Even an authenticated/verified sender cannot drain the
/// whole per-second admission budget with one maximal Ack, so a couple of Acks
/// can never fill `MAX_MEMBERS` or poison consistent-hash rings.
pub const MAX_NEW_MEMBERS_PER_ACK: usize = MAX_NEW_MEMBER_ADMISSIONS_PER_SEC as usize;
/// Bound on the retained outbound-handshake verified-peer address set.
const MAX_VERIFIED_PEERS: usize = crate::membership::MAX_MEMBERS * 2;
/// Additional per-config-cluster-member Ack allowance for peers whose
/// endpoint was verified by an outbound `Ping -> Ack` round trip (or is a
/// configured seed). Keeps 16+ node clusters and their bootstrap seed from
/// starving while never granting an unverified self-admitted Ping sender an
/// unbounded reflection exemption.
pub const MAX_MEMBER_ACK_REPLIES_PER_MEMBER_PER_SEC: u32 = MAX_PINGS_PER_SOURCE_PER_SEC;
/// Per-source per-second cap on SnapshotResp replies.
pub const MAX_SNAPSHOT_RESPONSES_PER_SOURCE_PER_SEC: u32 = 8;
/// Per-second cap on relayed PingReq probes (amplification guard).
pub const MAX_PINGREQ_PER_SEC: u32 = 32;
const RATE_WINDOW: Duration = Duration::from_secs(1);

#[derive(Debug, Clone)]
pub struct GossipConfig {
    pub self_desc: NodeDescriptor,
    pub seeds: Vec<SocketAddr>,
    pub gossip_interval: Duration,
    pub suspect_timeout: Duration,
    pub dead_timeout: Duration,
}

struct RateWindow {
    window_start: Instant,
    count: u32,
    limit: u32,
}

impl RateWindow {
    fn new(limit: u32) -> Self {
        Self {
            window_start: Instant::now(),
            count: 0,
            limit,
        }
    }

    fn allow(&mut self, now: Instant) -> bool {
        self.allow_with_limit(now, self.limit)
    }

    fn allow_with_limit(&mut self, now: Instant, limit: u32) -> bool {
        if now.saturating_duration_since(self.window_start) >= RATE_WINDOW {
            self.window_start = now;
            self.count = 0;
        }
        if self.count < limit {
            self.count += 1;
            true
        } else {
            false
        }
    }

    /// Non-consuming check whether a token is available in this window.
    fn has_budget(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.window_start) >= RATE_WINDOW || self.count < self.limit
    }
}

struct SourceRate {
    window: RateWindow,
    known_member: bool,
}

struct GossipState {
    /// Indirect probes this node is relaying: (target addr, seq) -> (requester addr, sent_at).
    pending_pings: HashMap<(SocketAddr, u64), (SocketAddr, Instant)>,
    /// Outbound direct Pings awaiting an Ack from the pinged endpoint.
    pending_outbound: HashMap<(SocketAddr, u64), Instant>,
    /// Outbound PingReq probes awaiting a relayed Ack from the helper endpoint:
    /// (helper addr, seq) -> (expected target node_id, sent_at).
    pending_relays: HashMap<(SocketAddr, u64), (u32, Instant)>,
    snapshot_rate: RateWindow,
    /// Global per-second cap for Ack replies to unverified sources.
    ack_rate: RateWindow,
    /// Separate global per-second budget for verified member / trusted seed
    /// Ack replies so exempt cluster traffic never starves unverified nodes.
    member_ack_rate: RateWindow,
    admission_rate: RateWindow,
    pingreq_rate: RateWindow,
    source_ping_rate: HashMap<SocketAddr, SourceRate>,
    source_snapshot_rate: HashMap<SocketAddr, SourceRate>,
    /// Configured bootstrap seeds: trusted endpoints even before membership
    /// convergence (they still must prove reachability via a normal Ping/Ack).
    trusted_seeds: HashSet<SocketAddr>,
    /// Peers whose control endpoint completed an outbound `Ping -> Ack`
    /// round-trip handshake. Only these peers (plus configured seeds) are
    /// eligible for the cluster-scaled authenticated Ack allowance; a bare
    /// self-admitted inbound `Ping` never earns it.
    verified_peers: HashSet<SocketAddr>,
    ack_alive_cursor: usize,
    ack_suspect_cursor: usize,
    snapshot_alive_cursor: usize,
    snapshot_suspect_cursor: usize,
    /// Last time `allow_source` performed a full stale-bucket sweep while the
    /// table was saturated, throttling it to at most once per
    /// `RATE_WINDOW / 4`.
    last_source_bucket_prune: Option<Instant>,
}

impl GossipState {
    fn new() -> Self {
        Self {
            pending_pings: HashMap::new(),
            pending_outbound: HashMap::new(),
            pending_relays: HashMap::new(),
            snapshot_rate: RateWindow::new(MAX_SNAPSHOT_RESPONSES_PER_SEC),
            ack_rate: RateWindow::new(MAX_ACK_REPLIES_PER_SEC),
            member_ack_rate: RateWindow::new(MAX_ACK_REPLIES_PER_SEC),
            admission_rate: RateWindow::new(MAX_NEW_MEMBER_ADMISSIONS_PER_SEC),
            pingreq_rate: RateWindow::new(MAX_PINGREQ_PER_SEC),
            source_ping_rate: HashMap::new(),
            source_snapshot_rate: HashMap::new(),
            trusted_seeds: HashSet::new(),
            verified_peers: HashSet::new(),
            ack_alive_cursor: 0,
            ack_suspect_cursor: 0,
            snapshot_alive_cursor: 0,
            snapshot_suspect_cursor: 0,
            last_source_bucket_prune: None,
        }
    }

    /// Bounded per-source rate limit. Currently live member control endpoints
    /// are never starved by a flood of unauthenticated sources: they may
    /// reclaim the oldest non-member bucket. `known_member` is refreshed on
    /// every call so an evicted/dead member's bucket cannot stay privileged.
    fn allow_source(
        buckets: &mut HashMap<SocketAddr, SourceRate>,
        src: SocketAddr,
        now: Instant,
        is_known_member: bool,
        limit: u32,
        last_prune: &mut Option<Instant>,
    ) -> bool {
        if let Some(bucket) = buckets.get_mut(&src) {
            bucket.known_member = is_known_member;
            return bucket.window.allow(now);
        }
        if buckets.len() >= MAX_SOURCE_RATE_BUCKETS {
            // Throttle the O(MAX_SOURCE_RATE_BUCKETS) stale sweep so a flood
            // of fresh-source packets cannot force a full scan per packet.
            // Periodic `prune_stale_source_buckets` also drains stale entries.
            let prune_due =
                last_prune.is_none_or(|t| now.saturating_duration_since(t) >= RATE_WINDOW / 4);
            if prune_due {
                *last_prune = Some(now);
                buckets.retain(|_, b| {
                    now.saturating_duration_since(b.window.window_start) < RATE_WINDOW
                });
            }
            if buckets.len() >= MAX_SOURCE_RATE_BUCKETS {
                if !is_known_member {
                    return false;
                }
                let victim = buckets
                    .iter()
                    .filter(|(_, b)| !b.known_member)
                    .min_by_key(|(_, b)| b.window.window_start)
                    .map(|(addr, _)| *addr);
                match victim {
                    Some(addr) => {
                        buckets.remove(&addr);
                    }
                    None => return false,
                }
            }
        }
        let mut window = RateWindow::new(limit);
        let allowed = window.allow(now);
        buckets.insert(
            src,
            SourceRate {
                window,
                known_member: is_known_member,
            },
        );
        allowed
    }

    /// True when `src` is allowed the cluster-scaled Ack allowance: a
    /// configured seed or a peer verified via a completed outbound Ping->Ack
    /// handshake, BUT only while that endpoint is still a live (non-Dead)
    /// member. Dead/evicted/spoofed seed sources never earn the exemption.
    fn is_ack_exempt(
        &self,
        src: SocketAddr,
        owner: Option<&NodeDescriptor>,
        is_known_member: bool,
    ) -> bool {
        let live_member = is_known_member && owner.is_some_and(|m| m.status != NodeStatus::Dead);
        live_member && (self.trusted_seeds.contains(&src) || self.verified_peers.contains(&src))
    }

    /// Record a peer whose control endpoint completed an outbound Ping->Ack
    /// round trip, bounding the retained set even before the next sweep.
    fn record_verified_peer(&mut self, src: SocketAddr) {
        if !self.verified_peers.contains(&src) && self.verified_peers.len() >= MAX_VERIFIED_PEERS {
            if let Some(victim) = self.verified_peers.iter().next().copied() {
                self.verified_peers.remove(&victim);
            }
        }
        self.verified_peers.insert(src);
    }

    /// Retain only verified addresses backed by a live (non-Dead) membership
    /// entry, respecting the hard cap on the retained set.
    fn prune_verified_peers(&mut self, membership: &MembershipTable) {
        self.verified_peers.retain(|addr| {
            membership
                .member_by_control_addr(*addr)
                .is_some_and(|m| m.status != NodeStatus::Dead)
        });
        if self.verified_peers.len() > MAX_VERIFIED_PEERS {
            let excess = self.verified_peers.len() - MAX_VERIFIED_PEERS;
            let victims: Vec<SocketAddr> =
                self.verified_peers.iter().take(excess).copied().collect();
            for victim in victims {
                self.verified_peers.remove(&victim);
            }
        }
    }

    /// Drop per-source rate buckets that are past their one-second window so
    /// stale entries never permanently occupy the bounded bucket table.
    fn prune_stale_source_buckets(&mut self, now: Instant) {
        self.source_ping_rate
            .retain(|_, b| now.saturating_duration_since(b.window.window_start) < RATE_WINDOW);
        self.source_snapshot_rate
            .retain(|_, b| now.saturating_duration_since(b.window.window_start) < RATE_WINDOW);
    }

    /// Filter inbound `Ack` member descriptors: known members pass through,
    /// while every previously-unknown `node_id` must consume a token from the
    /// global admission rate and respect the per-Ack new-admission cap.
    fn filter_ack_members(
        &mut self,
        membership: &MembershipTable,
        members: Vec<NodeDescriptor>,
        now: Instant,
    ) -> Vec<NodeDescriptor> {
        let mut out = Vec::with_capacity(members.len());
        let mut seen_unknown: HashSet<u32> = HashSet::new();
        let mut seen_endpoints: HashSet<SocketAddr> = HashSet::new();
        let mut new_admitted = 0usize;
        let slot_budget = membership.dead_slot_budget().min(MAX_NEW_MEMBERS_PER_ACK);
        for m in members {
            if membership.member_by_node_id(m.node_id).is_some() {
                out.push(m);
                continue;
            }
            let ctrl = normalize_addr(m.control_addr);
            let data = normalize_addr(m.data_addr);
            if m.incarnation >= MAX_VALID_INCARNATION
                || m.incarnation > MAX_INITIAL_INDIRECT_INCARNATION
                || ctrl.port() == 0
                || data.port() == 0
                || m.shm_name.len() > MAX_SHM_NAME_LEN
            {
                continue;
            }
            if !membership.precheck_new_member(&m, false) {
                continue;
            }
            if !seen_unknown.insert(m.node_id) {
                continue;
            }
            if !seen_endpoints.insert(ctrl) || (data != ctrl && !seen_endpoints.insert(data)) {
                continue;
            }
            if new_admitted >= slot_budget || !self.admission_rate.allow(now) {
                continue;
            }
            new_admitted += 1;
            out.push(m);
        }
        out
    }

    /// Bounded per-source rate limit for inbound `Ping` handling / `Ack` replies.
    /// Trusted seed endpoints are privileged for bucket reclamation too, so a
    /// flood of fresh unauthenticated buckets cannot lock a seed out.
    fn allow_ping_from(&mut self, src: SocketAddr, now: Instant, is_known_member: bool) -> bool {
        let privileged = is_known_member || self.trusted_seeds.contains(&src);
        Self::allow_source(
            &mut self.source_ping_rate,
            src,
            now,
            privileged,
            MAX_PINGS_PER_SOURCE_PER_SEC,
            &mut self.last_source_bucket_prune,
        )
    }

    /// Bounded per-source rate limit for inbound `SnapshotReq` replies.
    fn allow_snapshot_from(
        &mut self,
        src: SocketAddr,
        now: Instant,
        is_known_member: bool,
    ) -> bool {
        Self::allow_source(
            &mut self.source_snapshot_rate,
            src,
            now,
            is_known_member,
            MAX_SNAPSHOT_RESPONSES_PER_SOURCE_PER_SEC,
            &mut self.last_source_bucket_prune,
        )
    }

    fn insert_pending_outbound(&mut self, addr: SocketAddr, seq: u64, now: Instant) {
        if !self.pending_outbound.contains_key(&(addr, seq))
            && self.pending_outbound.len() >= MAX_PENDING_OUTBOUND_PINGS
        {
            if let Some(oldest) = self
                .pending_outbound
                .iter()
                .min_by_key(|(_, at)| **at)
                .map(|(k, _)| *k)
            {
                self.pending_outbound.remove(&oldest);
            }
        }
        self.pending_outbound.insert((addr, seq), now);
    }

    fn insert_pending_relay(&mut self, helper: SocketAddr, seq: u64, target_id: u32, now: Instant) {
        if !self.pending_relays.contains_key(&(helper, seq))
            && self.pending_relays.len() >= MAX_PENDING_RELAYS
        {
            if let Some(oldest) = self
                .pending_relays
                .iter()
                .min_by_key(|(_, (_, at))| *at)
                .map(|(k, _)| *k)
            {
                self.pending_relays.remove(&oldest);
            }
        }
        self.pending_relays.insert((helper, seq), (target_id, now));
    }

    fn ack_members(&mut self, membership: &MembershipTable) -> Vec<NodeDescriptor> {
        bounded_members_capped(
            membership,
            MAX_ACK_MEMBERS,
            &mut self.ack_alive_cursor,
            &mut self.ack_suspect_cursor,
        )
    }

    /// Build a bounded member list with a persistent rotating cursor so large
    /// clusters advertise every member across successive SnapshotResp replies.
    fn snapshot_members(&mut self, membership: &MembershipTable) -> Vec<NodeDescriptor> {
        bounded_members_capped(
            membership,
            MAX_CONTROL_MEMBERS,
            &mut self.snapshot_alive_cursor,
            &mut self.snapshot_suspect_cursor,
        )
    }
}

/// Rotating probe fanout for one gossip tick: sized so every alive peer is
/// directly probed well within half of `suspect_timeout`.
fn probe_fanout(peer_count: usize, interval: Duration, suspect_timeout: Duration) -> usize {
    if peer_count == 0 {
        return 0;
    }
    let interval_ms = interval.as_millis().max(1);
    let budget_ticks = ((suspect_timeout.as_millis() / 2) / interval_ms).max(1) as usize;
    peer_count
        .div_ceil(budget_ticks)
        .clamp(1, MAX_PROBE_FANOUT)
        .min(peer_count)
}

pub struct GossipAgent {
    pub membership: Arc<MembershipTable>,
    pub local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl GossipAgent {
    pub fn start(config: GossipConfig) -> io::Result<Self> {
        let mut self_desc = config.self_desc;
        self_desc.control_addr = normalize_addr(self_desc.control_addr);
        self_desc.data_addr = normalize_addr(self_desc.data_addr);
        let sock = UdpSocket::bind(self_desc.control_addr)?;
        sock.set_read_timeout(Some(Duration::from_millis(30)))?;
        let local_addr = normalize_addr(sock.local_addr()?);
        self_desc.control_addr = local_addr;

        let membership = Arc::new(MembershipTable::new(
            self_desc,
            config.suspect_timeout,
            config.dead_timeout,
        ));
        let shutdown = Arc::new(AtomicBool::new(false));

        let m_arc = membership.clone();
        let stop = shutdown.clone();
        let seeds: Vec<SocketAddr> = config.seeds.iter().map(|&s| normalize_addr(s)).collect();
        let interval = config.gossip_interval;
        let suspect_timeout = config.suspect_timeout;
        let seq_gen = Arc::new(AtomicU64::new(1));

        let worker = thread::Builder::new()
            .name(format!("dkv-gossip-{}", m_arc.self_descriptor().node_id))
            .spawn(move || {
                let mut rx_buf = vec![0u8; 65_536];
                let mut last_tick = Instant::now() - interval;
                let mut rr_idx: usize = 0;
                let mut seed_rr: usize = 0;
                let mut state = GossipState::new();
                state
                    .trusted_seeds
                    .extend(seeds.iter().copied().filter(|s| *s != local_addr));

                while !stop.load(Ordering::Relaxed) {
                    // 1. Drain inbound UDP control packets
                    match sock.recv_from(&mut rx_buf) {
                        Ok((n, src)) => {
                            if n <= MAX_GOSSIP_PACKET_BYTES {
                                if let Ok(msg) = ControlMsg::decode(&rx_buf[..n]) {
                                    handle_control_msg(&sock, &m_arc, src, msg, &mut state);
                                }
                            }
                        }
                        Err(e)
                            if e.kind() == io::ErrorKind::WouldBlock
                                || e.kind() == io::ErrorKind::TimedOut => {}
                        Err(_) => {}
                    }

                    // 2. Periodic SWIM gossip probe + failure-detector sweep
                    if last_tick.elapsed() >= interval {
                        last_tick = Instant::now();
                        let me = m_arc.self_descriptor();
                        let epoch = m_arc.epoch();
                        let seq = seq_gen.fetch_add(1, Ordering::Relaxed);
                        let ping_bytes = ControlMsg::Ping {
                            from_id: me.node_id,
                            seq,
                            epoch,
                            sender_desc: me.clone(),
                        }
                        .encode();

                        // Probe a rotating batch sized so that every alive peer is
                        // directly probed well within half of `suspect_timeout`.
                        // This prevents linear probe cycles from starving members in
                        // clusters with >= 12 nodes.
                        let peers = m_arc.alive_peers();
                        if !peers.is_empty() {
                            let fanout = probe_fanout(peers.len(), interval, suspect_timeout);
                            let now = Instant::now();
                            for k in 0..fanout {
                                let target = &peers[(rr_idx + k) % peers.len()];
                                state.insert_pending_outbound(target.control_addr, seq, now);
                                send_ctrl_bytes(&sock, &ping_bytes, target.control_addr);
                            }
                            rr_idx = (rr_idx + fanout) % peers.len();
                        }
                        // Also periodically ping seeds (allows late join & partition heal).
                        // Seed rotation is independent of `rr_idx` so a node with no
                        // alive peers still rotates across all configured seeds.
                        if !seeds.is_empty() {
                            let seed = seeds[seed_rr % seeds.len()];
                            seed_rr = seed_rr.wrapping_add(1);
                            if seed != local_addr {
                                state.insert_pending_outbound(seed, seq, Instant::now());
                                send_ctrl_bytes(&sock, &ping_bytes, seed);
                            }
                        }

                        // Prune stale source buckets and verified-peer
                        // handshake entries whose membership is gone/Dead.
                        state.prune_stale_source_buckets(Instant::now());
                        state.prune_verified_peers(&m_arc);

                        // Failure detection + SWIM indirect PingReq for newly suspected peers
                        let newly_suspected = m_arc.sweep_timeouts();
                        if !newly_suspected.is_empty() {
                            for susp in newly_suspected {
                                // Direct-probe the newly suspected node immediately.
                                let now = Instant::now();
                                state.insert_pending_outbound(susp.control_addr, seq, now);
                                send_ctrl_bytes(&sock, &ping_bytes, susp.control_addr);
                                for helper in m_arc
                                    .alive_peers()
                                    .into_iter()
                                    .filter(|p| p.node_id != susp.node_id)
                                    .take(2)
                                {
                                    let req_seq = seq_gen.fetch_add(1, Ordering::Relaxed);
                                    let pr = ControlMsg::PingReq {
                                        from_id: me.node_id,
                                        seq: req_seq,
                                        target_ctrl_addr: susp.control_addr,
                                    }
                                    .encode();
                                    state.insert_pending_relay(
                                        helper.control_addr,
                                        req_seq,
                                        susp.node_id,
                                        now,
                                    );
                                    send_ctrl_bytes(&sock, &pr, helper.control_addr);
                                }
                            }
                        }

                        // Expire stale indirect-ping bookkeeping.
                        let expire = suspect_timeout
                            .saturating_mul(2)
                            .max(Duration::from_secs(2));
                        state
                            .pending_pings
                            .retain(|_, (_, at)| at.elapsed() < expire);
                        state.pending_outbound.retain(|_, at| at.elapsed() < expire);
                        state
                            .pending_relays
                            .retain(|_, (_, at)| at.elapsed() < expire);
                    }
                }
            })?;

        Ok(Self {
            membership,
            local_addr,
            shutdown,
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for GossipAgent {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Send a pre-encoded control message, enforcing the UDP datagram size preflight.
fn send_ctrl_bytes(sock: &UdpSocket, bytes: &[u8], addr: SocketAddr) {
    if bytes.len() <= MAX_GOSSIP_PACKET_BYTES {
        let _ = sock.send_to(bytes, addr);
    }
}

/// Build a bounded member list that fits in a single control datagram.
/// Suspect/Dead entries get a bounded priority quota and Alive entries rotate
/// through a per-state cursor so every member disseminates in O(N/64) Acks.
#[cfg(test)]
fn bounded_members(membership: &MembershipTable) -> Vec<NodeDescriptor> {
    let mut alive_cursor = 0usize;
    let mut suspect_cursor = 0usize;
    bounded_members_capped(
        membership,
        MAX_CONTROL_MEMBERS,
        &mut alive_cursor,
        &mut suspect_cursor,
    )
}

fn bounded_members_capped(
    membership: &MembershipTable,
    max_members: usize,
    alive_cursor: &mut usize,
    suspect_cursor: &mut usize,
) -> Vec<NodeDescriptor> {
    // Conservative header overhead: magic(4)+tag(1)+ids+epoch+member count.
    const HEADER_OVERHEAD: usize = 64;
    membership.select_bounded_members(
        max_members.min(MAX_CONTROL_MEMBERS),
        MAX_GOSSIP_PACKET_BYTES,
        HEADER_OVERHEAD,
        alive_cursor,
        suspect_cursor,
    )
}

fn handle_control_msg(
    sock: &UdpSocket,
    membership: &MembershipTable,
    src: SocketAddr,
    msg: ControlMsg,
    state: &mut GossipState,
) {
    let src = normalize_addr(src);
    match msg {
        ControlMsg::Ping {
            from_id,
            seq,
            sender_desc,
            ..
        } => {
            let mut sender_desc = sender_desc;
            sender_desc.control_addr = normalize_addr(sender_desc.control_addr);
            sender_desc.data_addr = normalize_addr(sender_desc.data_addr);
            // A live/restarted peer always self-describes as Alive; a wire
            // Ping claiming Dead must never mark/keep a member Dead.
            if sender_desc.status == NodeStatus::Dead {
                return;
            }
            // Reject poisoned/spliced descriptors claiming another sender's
            // identity, and require the claimed control endpoint to match the
            // actual UDP source (with a concrete non-zero port) before direct
            // membership admission.
            if sender_desc.node_id != from_id {
                return;
            }
            if sender_desc.control_addr.port() == 0 || sender_desc.control_addr != src {
                return;
            }
            if sender_desc.incarnation > MAX_VALID_INCARNATION
                || sender_desc.shm_name.len() > MAX_SHM_NAME_LEN
            {
                return;
            }
            let owner = membership.member_by_control_addr(src);
            let is_known_member = owner.as_ref().is_some_and(|m| m.status != NodeStatus::Dead);
            if let Some(owner) = &owner {
                if owner.node_id != from_id {
                    return;
                }
            }
            let now = Instant::now();
            // Reject exhausted admission budget before allocating a source
            // bucket, then run per-source limiting and descriptor precheck
            // BEFORE consuming the global admission token so rejected /
            // colliding-endpoint Pings cannot drain the shared budget.
            // Configured bootstrap seeds are exempt from the admission gate
            // (still bounded per-source below).
            let is_new_member = membership.member_by_node_id(from_id).is_none() && owner.is_none();
            let trusted_seed = state.trusted_seeds.contains(&src);
            if is_new_member && !trusted_seed && !state.admission_rate.has_budget(now) {
                return;
            }
            if is_new_member && !membership.precheck_new_member(&sender_desc, true) {
                return;
            }
            if !state.allow_ping_from(src, now, is_known_member) {
                return;
            }
            if is_new_member && !trusted_seed && !state.admission_rate.allow(now) {
                return;
            }
            // Never let an unrelated control endpoint hijack an existing
            // node's identity, including a Dead node: even a Dead entry may
            // only rejoin through the same control_addr (a restarted node
            // reuses its configured endpoint).
            let allow_merge = match membership.member_by_node_id(from_id) {
                Some(existing) => existing.control_addr == sender_desc.control_addr,
                None => true,
            };
            let accepted = allow_merge && membership.merge_member(sender_desc, true);
            if accepted {
                membership.mark_heard(from_id);
            }
            // Global backstop (alongside the per-source bucket above) bounds
            // aggregate `Ack` reflection from unauthenticated/spoofed sources.
            // Only configured seeds or peers verified via an outbound
            // Ping->Ack round-trip may use the cluster-scaled authenticated
            // allowance; a self-admitted inbound Ping never earns an unbounded
            // exemption. Applied after accepting the direct Ping so liveness
            // still advances, before constructing/sending Ack.
            let owner_after = membership.member_by_control_addr(src);
            let is_known_after = owner_after
                .as_ref()
                .is_some_and(|m| m.status != NodeStatus::Dead);
            let exempt = state.is_ack_exempt(src, owner_after.as_ref(), is_known_after);
            let ack_allowed = if exempt {
                let cluster_members = membership.alive_member_count().max(1) as u32;
                let ack_limit = MAX_ACK_REPLIES_PER_SEC.saturating_add(
                    MAX_MEMBER_ACK_REPLIES_PER_MEMBER_PER_SEC.saturating_mul(cluster_members),
                );
                // Exempt cluster traffic uses its own budget so it can never
                // starve unverified/new-node Ack replies.
                state.member_ack_rate.allow_with_limit(now, ack_limit)
            } else {
                state.ack_rate.allow(now)
            };
            if !ack_allowed {
                return;
            }
            // Always Ack (even when the descriptor was rejected) so a restarted
            // node can learn the cluster view and its own stale incarnation.
            let me = membership.self_descriptor();
            let members = state.ack_members(membership);
            let ack = ControlMsg::Ack {
                from_id: me.node_id,
                seq,
                epoch: membership.epoch(),
                members,
            }
            .encode();
            send_ctrl_bytes(sock, &ack, src);
        }
        ControlMsg::Ack {
            from_id,
            seq,
            members,
            ..
        } => {
            // Fail closed on an oversized inbound Ack member list before
            // consuming pending-probe state or mutating membership.
            if members.len() > MAX_ACK_MEMBERS {
                return;
            }
            let src_owner = membership.member_by_control_addr(src);
            // Relayed Ack answering one of our outbound PingReq probes: the
            // helper must be a known member endpoint and the Ack's from_id must
            // equal the exact target we asked it to probe. Indirect contact
            // never grants direct-contact merge semantics.
            if let Some(&(expected_target, _)) = state.pending_relays.get(&(src, seq)) {
                if from_id == expected_target {
                    state.pending_relays.remove(&(src, seq));
                    let helper_live = src_owner
                        .as_ref()
                        .is_some_and(|m| m.status != NodeStatus::Dead);
                    if helper_live && membership.member_by_node_id(expected_target).is_some() {
                        let now = Instant::now();
                        let members = state.filter_ack_members(membership, members, now);
                        membership.merge_members(members, None);
                    }
                }
                return;
            }
            // Direct Ack: accept only a strictly matched outbound direct Ping
            // reply or relayed PingReq probe for this exact `(src, seq)`, from
            // either an authenticated known member endpoint with matching
            // identity or a bootstrap seed. Unsolicited Acks from known
            // member endpoints must not refresh liveness or mutate membership.
            let had_outbound = state.pending_outbound.remove(&(src, seq)).is_some();
            let direct_auth = match &src_owner {
                Some(owner) => {
                    if owner.node_id != from_id {
                        return;
                    }
                    had_outbound || state.pending_pings.contains_key(&(src, seq))
                }
                None => had_outbound,
            };
            if !direct_auth {
                return;
            }
            if had_outbound {
                // A matching Ack to our outbound Ping proves the endpoint is
                // reachable and answers as the claimed node identity.
                state.record_verified_peer(src);
            }
            membership.mark_heard(from_id);
            let now = Instant::now();
            let members = state.filter_ack_members(membership, members, now);
            membership.merge_members(members, Some(from_id));
            // Relay liveness to the requester if this Ack answers an indirect PingReq.
            let pending_key = (src, seq);
            if let Some((requester, _)) = state.pending_pings.remove(&pending_key) {
                let relay_members = state.ack_members(membership);
                let relay = ControlMsg::Ack {
                    from_id,
                    seq,
                    epoch: membership.epoch(),
                    members: relay_members,
                }
                .encode();
                send_ctrl_bytes(sock, &relay, requester);
            }
        }
        ControlMsg::PingReq {
            from_id,
            seq,
            target_ctrl_addr,
        } => {
            let target_ctrl_addr = normalize_addr(target_ctrl_addr);
            // Require an authenticated known member sender before relaying so
            // PingReq cannot be abused as an unauthenticated UDP reflector.
            let Some(requester) = membership.member_by_control_addr(src) else {
                return;
            };
            if requester.node_id != from_id {
                return;
            }
            // Only ever probe known cluster members; ignore unknown / self / requester
            // endpoints so PingReq cannot be abused as an arbitrary UDP reflector.
            let Some(target) = membership.member_by_control_addr(target_ctrl_addr) else {
                return;
            };
            let me = membership.self_descriptor();
            if target.node_id == me.node_id || target_ctrl_addr == src {
                return;
            }
            let now = Instant::now();
            if !state.pingreq_rate.allow(now) {
                return;
            }
            let pending_key = (target_ctrl_addr, seq);
            if !state.pending_pings.contains_key(&pending_key)
                && state.pending_pings.len() >= MAX_PENDING_PINGS
            {
                return;
            }
            let ping = ControlMsg::Ping {
                from_id: me.node_id,
                seq,
                epoch: membership.epoch(),
                sender_desc: me,
            }
            .encode();
            state.pending_pings.insert(pending_key, (src, now));
            send_ctrl_bytes(sock, &ping, target_ctrl_addr);
        }
        ControlMsg::SnapshotReq { seq } => {
            let now = Instant::now();
            let is_known_member = membership
                .member_by_control_addr(src)
                .is_some_and(|m| m.status != NodeStatus::Dead);
            if !state.allow_snapshot_from(src, now, is_known_member) {
                return;
            }
            // Global cap remains as a secondary safety backstop after the
            // bounded per-source bucket.
            if !state.snapshot_rate.allow(now) {
                return;
            }
            let resp = ControlMsg::SnapshotResp {
                seq,
                epoch: membership.epoch(),
                members: state.snapshot_members(membership),
            }
            .encode();
            send_ctrl_bytes(sock, &resp, src);
        }
        ControlMsg::SnapshotResp { .. } => {
            // Node gossip never solicits SnapshotResp; ignore unsolicited
            // datagrams so they cannot poison membership or reflect traffic.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(node_id: u32, control_addr: SocketAddr) -> NodeDescriptor {
        NodeDescriptor {
            node_id,
            arena_id: node_id as u64,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr,
            data_addr: format!("127.0.0.1:{}", 20000 + node_id).parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: 4096,
            num_slots: 4,
            slot_stride: 1024,
            shm_name: String::new(),
        }
    }

    fn config(self_desc: NodeDescriptor, seeds: Vec<SocketAddr>) -> GossipConfig {
        GossipConfig {
            self_desc,
            seeds,
            gossip_interval: Duration::from_millis(40),
            suspect_timeout: Duration::from_millis(400),
            dead_timeout: Duration::from_millis(900),
        }
    }

    #[test]
    fn sixteen_node_cluster_stays_alive_past_dead_timeout() {
        const N: u32 = 16;
        let bootstrap = desc(1, "127.0.0.1:0".parse().unwrap());
        let first = GossipAgent::start(config(bootstrap, Vec::new())).expect("start node 1");
        let seed = first.local_addr;
        let mut agents = vec![first];
        for id in 2..=N {
            let d = desc(id, "127.0.0.1:0".parse().unwrap());
            agents.push(GossipAgent::start(config(d, vec![seed])).expect("start node"));
        }

        // Wait until every node sees all 16 members as Alive.
        let converge_deadline = Instant::now() + Duration::from_secs(8);
        loop {
            let all_converged = agents.iter().all(|a| {
                let ring = a.membership.ring_snapshot();
                ring.alive_count() == N as usize && ring.nodes.len() == N as usize
            });
            if all_converged {
                break;
            }
            assert!(
                Instant::now() < converge_deadline,
                "16-node gossip did not converge in time: alive counts = {:?}",
                agents
                    .iter()
                    .map(|a| a.membership.ring_snapshot().alive_count())
                    .collect::<Vec<_>>()
            );
            thread::sleep(Duration::from_millis(20));
        }

        // Stay alive well past `dead_timeout` (900ms) and `suspect_timeout`.
        thread::sleep(Duration::from_millis(1500));

        for (i, agent) in agents.iter().enumerate() {
            let ring = agent.membership.ring_snapshot();
            let dead = ring
                .nodes
                .values()
                .filter(|m| m.status == NodeStatus::Dead)
                .count();
            let suspect = ring
                .nodes
                .values()
                .filter(|m| m.status == NodeStatus::Suspect)
                .count();
            assert_eq!(
                ring.alive_count(),
                N as usize,
                "node {} diverged: alive={}, suspect={}, dead={}",
                i + 1,
                ring.alive_count(),
                suspect,
                dead
            );
            assert_eq!(dead, 0, "node {} marked a peer Dead", i + 1);
            assert_eq!(suspect, 0, "node {} left a peer Suspect", i + 1);
        }

        for agent in &agents {
            agent.shutdown();
        }
    }

    #[test]
    fn ping_with_mismatched_sender_id_is_ignored() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let src = sock.local_addr().unwrap();
        let spoofed = desc(2, src);
        let msg = ControlMsg::Ping {
            from_id: 3, // claims a different sender than sender_desc.node_id
            seq: 1,
            epoch: 0,
            sender_desc: spoofed,
        };
        let mut state = GossipState::new();
        handle_control_msg(&sock, &table, src, msg, &mut state);
        assert!(
            table.ring_snapshot().get_node(2).is_none(),
            "Ping with mismatched sender identity must be ignored"
        );
    }

    #[test]
    fn pingreq_for_unknown_target_is_ignored() {
        let listener = UdpSocket::bind("127.0.0.1:0").unwrap();
        listener
            .set_read_timeout(Some(Duration::from_millis(150)))
            .unwrap();
        let helper = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, helper.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        // Target is NOT a known member.
        let unknown: SocketAddr = listener.local_addr().unwrap();
        let msg = ControlMsg::PingReq {
            from_id: 9,
            seq: 1,
            target_ctrl_addr: unknown,
        };
        let mut state = GossipState::new();
        handle_control_msg(
            &helper,
            &table,
            "127.0.0.1:50000".parse().unwrap(),
            msg,
            &mut state,
        );
        let mut buf = [0u8; 1024];
        let err = listener.recv_from(&mut buf).unwrap_err();
        assert!(
            matches!(
                err.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ),
            "unknown PingReq target must not be probed"
        );
        assert!(state.pending_pings.is_empty());
    }

    #[test]
    fn pingreq_relays_liveness_ack_back_to_requester() {
        let requester = UdpSocket::bind("127.0.0.1:0").unwrap();
        requester
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        let helper_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        helper_sock
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let target_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        target_sock
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let requester_addr = requester.local_addr().unwrap();
        let helper_addr = helper_sock.local_addr().unwrap();
        let target_addr = target_sock.local_addr().unwrap();

        let helper_table = MembershipTable::new(
            desc(1, helper_addr),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let target_desc = desc(2, target_addr);
        helper_table.merge_member(target_desc.clone(), false);
        helper_table.merge_member(desc(3, requester_addr), false);

        let mut state = GossipState::new();
        let pr = ControlMsg::PingReq {
            from_id: 3,
            seq: 42,
            target_ctrl_addr: target_addr,
        };
        handle_control_msg(&helper_sock, &helper_table, requester_addr, pr, &mut state);

        // Target receives the helper's Ping and replies with an Ack to the helper.
        let mut buf = [0u8; 2048];
        let (n, helper_src) = target_sock.recv_from(&mut buf).unwrap();
        assert_eq!(helper_src, helper_addr);
        let msg = ControlMsg::decode(&buf[..n]).unwrap();
        match msg {
            ControlMsg::Ping {
                from_id,
                seq,
                sender_desc,
                ..
            } => {
                assert_eq!(from_id, 1);
                assert_eq!(seq, 42);
                let target_table = MembershipTable::new(
                    target_desc.clone(),
                    Duration::from_millis(400),
                    Duration::from_millis(900),
                );
                let ack = ControlMsg::Ack {
                    from_id: 2,
                    seq,
                    epoch: target_table.epoch(),
                    members: vec![target_desc.clone(), sender_desc],
                };
                let bytes = ack.encode();
                target_sock.send_to(&bytes, helper_src).unwrap();
            }
            _ => panic!("expected Ping from helper"),
        }

        // Helper receives the target's Ack from target_sock and relays one to requester.
        let mut hbuf = [0u8; 2048];
        let (n, from) = helper_sock.recv_from(&mut hbuf).unwrap();
        assert_eq!(from, target_addr);
        let ack = ControlMsg::decode(&hbuf[..n]).unwrap();
        handle_control_msg(&helper_sock, &helper_table, from, ack, &mut state);

        // Requester receives the relayed Ack and feeds it into its own handler.
        let mut rbuf = [0u8; 2048];
        let (n, from) = requester.recv_from(&mut rbuf).unwrap();
        assert_eq!(from, helper_addr);
        let relayed = ControlMsg::decode(&rbuf[..n]).unwrap();
        match &relayed {
            ControlMsg::Ack { from_id, seq, .. } => {
                assert_eq!(*from_id, 2);
                assert_eq!(*seq, 42);
            }
            _ => panic!("expected relayed Ack"),
        }

        let requester_table = MembershipTable::new(
            desc(3, requester_addr),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        requester_table.merge_member(desc(1, helper_addr), false);
        requester_table.merge_member(target_desc.clone(), false);
        let stale = Instant::now() - Duration::from_secs(30);
        requester_table.set_last_heard(2, stale);
        let mut requester_state = GossipState::new();
        requester_state.insert_pending_relay(helper_addr, 42, 2, Instant::now());
        handle_control_msg(
            &requester,
            &requester_table,
            helper_addr,
            relayed,
            &mut requester_state,
        );
        assert!(requester_state.pending_relays.is_empty());
        assert_eq!(
            requester_table.last_heard_at(2),
            Some(stale),
            "relayed Ack must not refresh target liveness without direct contact"
        );
        assert!(requester_table
            .ring_snapshot()
            .get_node(2)
            .is_some_and(|d| d.status == NodeStatus::Alive));
        assert!(state.pending_pings.is_empty());
    }

    #[test]
    fn pingreq_from_unknown_sender_is_rejected() {
        let target = UdpSocket::bind("127.0.0.1:0").unwrap();
        target
            .set_read_timeout(Some(Duration::from_millis(120)))
            .unwrap();
        let helper = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, helper.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        table.merge_member(desc(2, target.local_addr().unwrap()), false);
        let mut state = GossipState::new();
        let msg = ControlMsg::PingReq {
            from_id: 9,
            seq: 1,
            target_ctrl_addr: target.local_addr().unwrap(),
        };
        handle_control_msg(
            &helper,
            &table,
            "127.0.0.1:50002".parse().unwrap(),
            msg,
            &mut state,
        );
        let mut buf = [0u8; 1024];
        assert!(
            target.recv_from(&mut buf).is_err(),
            "unauthenticated PingReq sender must not trigger any probe"
        );
        assert!(state.pending_pings.is_empty());
    }

    #[test]
    fn pingreq_pending_entry_cannot_bypass_ack_authentication() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let known_addr: SocketAddr = "127.0.0.1:43001".parse().unwrap();
        table.merge_member(desc(2, known_addr), false);
        let stale = Instant::now() - Duration::from_secs(30);
        table.set_last_heard(2, stale);
        let heard_before = table.last_heard_len();

        let attacker_src: SocketAddr = "127.0.0.1:43002".parse().unwrap();
        let mut state = GossipState::new();
        // A PingReq-induced pending_pings entry keyed at the attacker's source
        // must never authenticate an Ack claiming another member's identity.
        state.pending_pings.insert(
            (attacker_src, 7),
            ("127.0.0.1:43099".parse().unwrap(), Instant::now()),
        );
        let forged = ControlMsg::Ack {
            from_id: 2,
            seq: 7,
            epoch: 99,
            members: vec![
                desc(2, attacker_src),
                desc(3, "127.0.0.1:43003".parse().unwrap()),
            ],
        };
        handle_control_msg(&sock, &table, attacker_src, forged, &mut state);
        let snap = table.ring_snapshot();
        assert_eq!(
            snap.get_node(2).unwrap().control_addr,
            known_addr,
            "forged Ack must not hijack node 2's endpoint"
        );
        assert!(
            snap.get_node(3).is_none(),
            "forged Ack must not admit new members"
        );
        assert_eq!(
            table.last_heard_at(2),
            Some(stale),
            "forged Ack must not refresh liveness"
        );
        assert_eq!(table.last_heard_len(), heard_before);
    }

    #[test]
    fn oversized_member_list_is_truncated_and_packet_size_capped() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        // Insert many members with long shm names to stress the 60 KB cap.
        for id in 2..=600u32 {
            let mut d = desc(
                id,
                format!("127.0.0.1:{}", 17000 + (id % 1000))
                    .parse()
                    .unwrap(),
            );
            d.shm_name = format!("/very_long_shm_name_for_cap_test_{:0>80}", id);
            table.merge_member(d, false);
        }
        let members = bounded_members(&table);
        assert!(members.len() <= MAX_CONTROL_MEMBERS);
        let ack = ControlMsg::Ack {
            from_id: 1,
            seq: 1,
            epoch: table.epoch(),
            members,
        };
        let encoded = ack.encode();
        assert!(
            encoded.len() <= MAX_GOSSIP_PACKET_BYTES,
            "encoded control packet {} exceeds {}",
            encoded.len(),
            MAX_GOSSIP_PACKET_BYTES
        );
    }

    #[test]
    fn dead_first_seed_still_rotates_to_live_second_seed_with_no_peers() {
        // Keep a socket bound (but silent) as the dead first seed.
        let dead_seed = UdpSocket::bind("127.0.0.1:0").unwrap();
        let dead_addr = dead_seed.local_addr().unwrap();

        let live = GossipAgent::start(config(desc(1, "127.0.0.1:0".parse().unwrap()), Vec::new()))
            .expect("start live seed");
        let live_addr = live.local_addr;

        // Node 2 has no alive peers initially and seeds = [dead, live].
        let node2 = GossipAgent::start(config(
            desc(2, "127.0.0.1:0".parse().unwrap()),
            vec![dead_addr, live_addr],
        ))
        .expect("start node 2");

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let ring = node2.membership.ring_snapshot();
            if ring
                .get_node(1)
                .is_some_and(|d| d.status == NodeStatus::Alive)
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "node 2 never contacted live seed[1] when seed[0] was dead"
            );
            thread::sleep(Duration::from_millis(20));
        }
        node2.shutdown();
        live.shutdown();
        drop(dead_seed);
    }

    #[test]
    fn unsolicited_snapshot_resp_is_ignored_by_node_gossip() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let src = "127.0.0.1:34567".parse().unwrap();
        let attacker = desc(9, src);
        let msg = ControlMsg::SnapshotResp {
            seq: 1,
            epoch: 99,
            members: vec![attacker],
        };
        let mut state = GossipState::new();
        handle_control_msg(&sock, &table, src, msg, &mut state);
        assert!(
            table.ring_snapshot().get_node(9).is_none(),
            "unsolicited SnapshotResp must not admit members on node gossip"
        );
    }

    #[test]
    fn spoofed_source_addr_ping_is_rejected() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let claimed: SocketAddr = "127.0.0.1:40001".parse().unwrap();
        let actual: SocketAddr = "127.0.0.1:40002".parse().unwrap();
        assert_ne!(claimed, actual);
        let msg = ControlMsg::Ping {
            from_id: 2,
            seq: 1,
            epoch: 0,
            sender_desc: desc(2, claimed),
        };
        let mut state = GossipState::new();
        handle_control_msg(&sock, &table, actual, msg, &mut state);
        assert!(table.ring_snapshot().get_node(2).is_none());

        // Zero-port descriptors are never admitted either.
        let msg = ControlMsg::Ping {
            from_id: 3,
            seq: 1,
            epoch: 0,
            sender_desc: desc(3, "127.0.0.1:0".parse().unwrap()),
        };
        handle_control_msg(&sock, &table, actual, msg, &mut state);
        assert!(table.ring_snapshot().get_node(3).is_none());

        // Matching source address + non-zero port is admitted.
        let msg = ControlMsg::Ping {
            from_id: 4,
            seq: 1,
            epoch: 0,
            sender_desc: desc(4, actual),
        };
        handle_control_msg(&sock, &table, actual, msg, &mut state);
        assert!(table.ring_snapshot().get_node(4).is_some());
    }

    #[test]
    fn snapshot_req_responses_are_rate_limited() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_millis(80)))
            .unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();
        let msg = ControlMsg::SnapshotReq { seq: 7 };
        for _ in 0..200 {
            handle_control_msg(
                &server,
                &table,
                receiver.local_addr().unwrap(),
                msg.clone(),
                &mut state,
            );
        }
        let mut buf = [0u8; 2048];
        let mut replies = 0usize;
        while receiver.recv_from(&mut buf).is_ok() {
            replies += 1;
        }
        assert!(replies > 0, "rate-limited snapshot should still reply");
        assert!(
            replies <= MAX_SNAPSHOT_RESPONSES_PER_SOURCE_PER_SEC as usize,
            "per-source snapshot amplification not rate-limited: {replies} replies"
        );
        assert!(replies <= MAX_SNAPSHOT_RESPONSES_PER_SEC as usize);
    }

    #[test]
    fn snapshot_req_rate_limit_is_per_source_with_global_backstop() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();
        let msg = ControlMsg::SnapshotReq { seq: 11 };

        // Flood from source A exhausts only A's per-source bucket.
        let recv_a = UdpSocket::bind("127.0.0.1:0").unwrap();
        recv_a
            .set_read_timeout(Some(Duration::from_millis(80)))
            .unwrap();
        let src_a = recv_a.local_addr().unwrap();
        for _ in 0..200 {
            handle_control_msg(&server, &table, src_a, msg.clone(), &mut state);
        }
        let mut buf = [0u8; 2048];
        let mut replies_a = 0usize;
        while recv_a.recv_from(&mut buf).is_ok() {
            replies_a += 1;
        }
        assert!(replies_a > 0);
        assert!(replies_a <= MAX_SNAPSHOT_RESPONSES_PER_SOURCE_PER_SEC as usize);

        // A second source is still served despite A's flood.
        let recv_b = UdpSocket::bind("127.0.0.1:0").unwrap();
        recv_b
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let src_b = recv_b.local_addr().unwrap();
        handle_control_msg(&server, &table, src_b, msg.clone(), &mut state);
        let (n, _) = recv_b
            .recv_from(&mut buf)
            .expect("second source must not be starved by first source flood");
        assert!(matches!(
            ControlMsg::decode(&buf[..n]).unwrap(),
            ControlMsg::SnapshotResp { seq: 11, .. }
        ));

        // Global backstop still caps aggregate replies across many sources.
        let mut total = replies_a + 1;
        let mut receivers = Vec::new();
        for i in 0..8u16 {
            let r = UdpSocket::bind("127.0.0.1:0").unwrap();
            r.set_read_timeout(Some(Duration::from_millis(60))).unwrap();
            let src = r.local_addr().unwrap();
            for _ in 0..5 {
                handle_control_msg(
                    &server,
                    &table,
                    src,
                    ControlMsg::SnapshotReq {
                        seq: 100 + i as u64,
                    },
                    &mut state,
                );
            }
            receivers.push(r);
        }
        for r in receivers {
            while r.recv_from(&mut buf).is_ok() {
                total += 1;
            }
        }
        assert!(
            total <= MAX_SNAPSHOT_RESPONSES_PER_SEC as usize,
            "global snapshot backstop exceeded: {total} replies"
        );
    }

    #[test]
    fn snapshot_resp_rotates_cursor_across_large_cluster() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let members: Vec<NodeDescriptor> = (2..=600u32)
            .map(|id| desc(id, format!("127.0.0.1:{}", 17000 + id).parse().unwrap()))
            .collect();
        table.merge_members(members, None);

        let mut state = GossipState::new();
        let mut seen = std::collections::HashSet::new();
        let mut previous: Vec<u32> = Vec::new();
        for round in 0..3 {
            let members = state.snapshot_members(&table);
            assert!(
                members.len() <= MAX_CONTROL_MEMBERS,
                "SnapshotResp fanout {} exceeds cap {}",
                members.len(),
                MAX_CONTROL_MEMBERS
            );
            assert!(
                members.iter().any(|m| m.node_id == 1),
                "self must always be advertised"
            );
            let ids: Vec<u32> = members.iter().map(|m| m.node_id).collect();
            if round == 0 {
                previous = ids.clone();
            } else {
                assert_ne!(
                    ids, previous,
                    "rotating SnapshotResp cursor must advance across rounds"
                );
            }
            for id in ids {
                seen.insert(id);
            }
        }
        for id in 1..=600u32 {
            assert!(
                seen.contains(&id),
                "node {id} was never advertised across rotated SnapshotResp rounds"
            );
        }
    }

    #[test]
    fn unrelated_socket_cannot_claim_dead_node_with_new_control_addr() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let victim_addr: SocketAddr = "127.0.0.1:46101".parse().unwrap();
        let victim = desc(2, victim_addr);
        assert!(table.merge_member(victim.clone(), false));
        assert!(table.mark_dead_for_test(2, Some(1)));
        let stale = Instant::now() - Duration::from_secs(30);
        table.set_last_heard(2, stale);

        let attacker = UdpSocket::bind("127.0.0.1:0").unwrap();
        let attacker_addr = attacker.local_addr().unwrap();
        let mut state = GossipState::new();
        let mut forged = victim.clone();
        forged.status = NodeStatus::Alive;
        forged.incarnation = 9;
        forged.control_addr = attacker_addr;
        forged.data_addr = "127.0.0.1:46102".parse().unwrap();
        let msg = ControlMsg::Ping {
            from_id: 2,
            seq: 1,
            epoch: 0,
            sender_desc: forged,
        };
        handle_control_msg(&sock, &table, attacker_addr, msg, &mut state);

        let snap = table.ring_snapshot();
        let kept = snap.get_node(2).expect("dead victim entry must remain");
        assert_eq!(kept.control_addr, victim_addr);
        assert_eq!(kept.data_addr, victim.data_addr);
        assert_eq!(kept.status, NodeStatus::Dead);
        assert_eq!(kept.incarnation, 1);
        assert_eq!(
            table.last_heard_at(2),
            Some(stale),
            "rejected Dead takeover must not refresh liveness"
        );
    }

    #[test]
    fn authenticated_ack_two_descriptor_hijack_cannot_take_over_dead_victim() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let helper_addr: SocketAddr = "127.0.0.1:46201".parse().unwrap();
        let helper = desc(3, helper_addr);
        assert!(table.merge_member(helper, false));
        let victim_addr: SocketAddr = "127.0.0.1:46202".parse().unwrap();
        let victim = desc(2, victim_addr);
        assert!(table.merge_member(victim.clone(), false));
        let stale = Instant::now() - Duration::from_secs(30);
        table.set_last_heard(2, stale);

        let attacker_addr: SocketAddr = "127.0.0.1:46203".parse().unwrap();
        let mut victim_dead = victim.clone();
        victim_dead.status = NodeStatus::Dead;
        let mut victim_alive_attacker = victim.clone();
        victim_alive_attacker.status = NodeStatus::Alive;
        victim_alive_attacker.incarnation = 2;
        victim_alive_attacker.control_addr = attacker_addr;
        victim_alive_attacker.data_addr = "127.0.0.1:46204".parse().unwrap();
        victim_alive_attacker.shm_name = "/hijacked".into();
        victim_alive_attacker.rkey = 0xBAD;
        assert!(table.mark_dead_for_test(2, Some(1)));
        let ack = ControlMsg::Ack {
            from_id: 3,
            seq: 5,
            epoch: 1,
            members: vec![victim_dead, victim_alive_attacker],
        };
        let mut state = GossipState::new();
        state.insert_pending_outbound(helper_addr, 5, Instant::now());
        // Authenticated sender endpoint/from_id answering an outstanding
        // direct Ping, but the member descriptors for victim are still
        // indirect and must not rewrite its endpoint.
        handle_control_msg(&sock, &table, helper_addr, ack, &mut state);

        let snap = table.ring_snapshot();
        let kept = snap.get_node(2).expect("victim must remain");
        assert_eq!(kept.control_addr, victim_addr);
        assert_eq!(kept.data_addr, victim.data_addr);
        assert_eq!(kept.shm_name, victim.shm_name);
        assert_eq!(kept.rkey, victim.rkey);
        assert_eq!(kept.status, NodeStatus::Dead);
        assert_eq!(kept.incarnation, 1);
    }

    #[test]
    fn unauthenticated_ack_cannot_grow_last_heard_or_membership() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let known_addr: SocketAddr = "127.0.0.1:41001".parse().unwrap();
        table.merge_member(desc(2, known_addr), false);
        let stale_heard = Instant::now() - Duration::from_secs(30);
        table.set_last_heard(2, stale_heard);
        let heard_before = table.last_heard_len();

        // Spoofed Ack from an unknown source claiming to be node 2 or a new node.
        let spoof_src: SocketAddr = "127.0.0.1:41002".parse().unwrap();
        let spoof = ControlMsg::Ack {
            from_id: 2,
            seq: 7,
            epoch: 9,
            members: vec![
                desc(2, spoof_src),
                desc(3, "127.0.0.1:41003".parse().unwrap()),
            ],
        };
        let mut state = GossipState::new();
        handle_control_msg(&sock, &table, spoof_src, spoof, &mut state);
        let snap = table.ring_snapshot();
        assert_eq!(
            snap.get_node(2).unwrap().control_addr,
            known_addr,
            "spoofed Ack must not overwrite known member"
        );
        assert!(
            snap.get_node(3).is_none(),
            "spoofed Ack must not admit members"
        );
        assert_eq!(
            table.last_heard_len(),
            heard_before,
            "spoofed Ack must not grow last_heard"
        );
        assert_eq!(
            table.last_heard_at(2),
            Some(stale_heard),
            "spoofed Ack must not refresh an arbitrary from_id's liveness"
        );

        // Ack from a known member endpoint with a mismatched from_id is rejected too.
        let bad_id = ControlMsg::Ack {
            from_id: 3,
            seq: 8,
            epoch: 9,
            members: vec![desc(3, "127.0.0.1:41003".parse().unwrap())],
        };
        handle_control_msg(&sock, &table, known_addr, bad_id, &mut state);
        assert!(table.ring_snapshot().get_node(3).is_none());
        assert!(!table.last_heard_contains(3));
        assert_eq!(table.last_heard_len(), heard_before);

        // Unknown from_id without any pending PingReq also cannot insert last_heard.
        let unknown_id = ControlMsg::Ack {
            from_id: 99,
            seq: 9,
            epoch: 9,
            members: Vec::new(),
        };
        handle_control_msg(&sock, &table, known_addr, unknown_id, &mut state);
        assert_eq!(table.last_heard_len(), heard_before);
    }

    #[test]
    fn ping_ack_replies_are_globally_rate_limited_across_spoofed_sources() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();
        let total = MAX_ACK_REPLIES_PER_SEC as usize + 24;
        let mut receivers = Vec::with_capacity(total);
        for i in 0..total {
            let r = UdpSocket::bind("127.0.0.1:0").unwrap();
            r.set_nonblocking(true).unwrap();
            let src = r.local_addr().unwrap();
            let node_id = 1000 + i as u32;
            let msg = ControlMsg::Ping {
                from_id: node_id,
                seq: i as u64 + 1,
                epoch: 0,
                sender_desc: desc(node_id, src),
            };
            // Each Ping arrives from a distinct source address, so the
            // per-source bucket alone allows every one of them.
            handle_control_msg(&server, &table, src, msg, &mut state);
            receivers.push(r);
        }
        thread::sleep(Duration::from_millis(30));
        let mut buf = [0u8; 2048];
        let mut replies = 0usize;
        for r in &receivers {
            while let Ok((n, _)) = r.recv_from(&mut buf) {
                if matches!(
                    ControlMsg::decode(&buf[..n]).unwrap(),
                    ControlMsg::Ack { .. }
                ) {
                    replies += 1;
                }
            }
        }
        assert!(replies > 0, "first Ping must still receive an Ack");
        assert!(
            replies <= MAX_ACK_REPLIES_PER_SEC as usize,
            "global Ack reflection limit exceeded: {replies} replies"
        );
    }

    #[test]
    fn self_admitting_ping_cannot_bypass_global_ack_rate_limit() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_millis(120)))
            .unwrap();
        let src = receiver.local_addr().unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();
        // Stay below the per-source bucket limit (128/s) so only the global
        // Ack backstop can constrain replies.
        let attempts = 120usize;
        for i in 0..attempts {
            let msg = ControlMsg::Ping {
                from_id: 2,
                seq: i as u64 + 1,
                epoch: 0,
                sender_desc: desc(2, src),
            };
            handle_control_msg(&server, &table, src, msg, &mut state);
        }
        assert!(
            table.ring_snapshot().get_node(2).is_some(),
            "first Ping still admits the sender for liveness"
        );
        let mut buf = [0u8; 2048];
        let mut replies = 0usize;
        while let Ok((n, _)) = receiver.recv_from(&mut buf) {
            if matches!(
                ControlMsg::decode(&buf[..n]).unwrap(),
                ControlMsg::Ack { .. }
            ) {
                replies += 1;
            }
        }
        assert!(replies > 0, "first Ping must still receive an Ack");
        assert!(
            replies <= MAX_ACK_REPLIES_PER_SEC as usize,
            "self-admitted unauthenticated host bypassed global Ack limit: {replies} replies for {attempts} pings"
        );
        assert!(
            replies < 100,
            "self-admitted host must not receive 100 Acks/s: got {replies}"
        );
    }

    #[test]
    fn new_member_admission_is_globally_rate_limited() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();
        let total = MAX_NEW_MEMBER_ADMISSIONS_PER_SEC as usize + 40;
        let mut receivers = Vec::with_capacity(total);
        for i in 0..total {
            let r = UdpSocket::bind("127.0.0.1:0").unwrap();
            r.set_nonblocking(true).unwrap();
            let src = r.local_addr().unwrap();
            let node_id = 1000 + i as u32;
            let msg = ControlMsg::Ping {
                from_id: node_id,
                seq: i as u64 + 1,
                epoch: 0,
                sender_desc: desc(node_id, src),
            };
            handle_control_msg(&server, &table, src, msg, &mut state);
            receivers.push(r);
        }
        let admitted = table.ring_snapshot().nodes.len().saturating_sub(1);
        assert_eq!(
            admitted, MAX_NEW_MEMBER_ADMISSIONS_PER_SEC as usize,
            "brand-new member admission must be capped per second"
        );
    }

    #[test]
    fn source_bucket_known_member_flag_clears_after_member_dead() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let src = "127.0.0.1:41001".parse().unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        assert!(table.merge_member(desc(2, src), false));
        let mut state = GossipState::new();
        let now = Instant::now();
        assert!(state.allow_ping_from(src, now, true));
        assert!(state.source_ping_rate.get(&src).unwrap().known_member);
        // Mark member Dead, then its next Ping must clear the sticky flag.
        assert!(table.mark_dead_for_test(2, Some(1)));
        let msg = ControlMsg::Ping {
            from_id: 2,
            seq: 1,
            epoch: 0,
            sender_desc: desc(2, src),
        };
        handle_control_msg(&server, &table, src, msg, &mut state);
        assert!(
            !state.source_ping_rate.get(&src).unwrap().known_member,
            "known_member bucket flag must not stay sticky after member death"
        );
    }

    #[test]
    fn ping_flood_from_one_source_is_rate_limited() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_millis(80)))
            .unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let src = receiver.local_addr().unwrap();
        let mut state = GossipState::new();
        let msg = ControlMsg::Ping {
            from_id: 2,
            seq: 1,
            epoch: 0,
            sender_desc: desc(2, src),
        };
        for _ in 0..(MAX_PINGS_PER_SOURCE_PER_SEC + 60) {
            handle_control_msg(&server, &table, src, msg.clone(), &mut state);
        }
        let mut buf = [0u8; 2048];
        let mut replies = 0usize;
        while receiver.recv_from(&mut buf).is_ok() {
            replies += 1;
        }
        assert!(replies > 0, "legitimate Ping must receive an Ack");
        assert!(
            replies <= MAX_PINGS_PER_SOURCE_PER_SEC as usize,
            "per-source Ping rate limit exceeded: {replies} replies"
        );
    }

    #[test]
    fn single_source_cannot_fill_membership_with_fake_node_ids() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_millis(20)))
            .unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let src = receiver.local_addr().unwrap();
        let mut state = GossipState::new();
        for id in 2..=60u32 {
            let msg = ControlMsg::Ping {
                from_id: id,
                seq: id as u64,
                epoch: 0,
                sender_desc: desc(id, src),
            };
            handle_control_msg(&server, &table, src, msg, &mut state);
        }
        let snap = table.ring_snapshot();
        assert_eq!(
            snap.nodes.len(),
            2,
            "one control_addr must own at most one node_id"
        );
        assert!(snap.get_node(2).is_some());
        assert!(snap.get_node(3).is_none());
    }

    #[test]
    fn ack_member_fanout_is_capped() {
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let src = receiver.local_addr().unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut members = Vec::new();
        for id in 2..=200u32 {
            let mut d = desc(id, format!("127.0.0.1:{}", 27000 + id).parse().unwrap());
            if id == 2 {
                d.control_addr = src;
            }
            members.push(d);
        }
        table.merge_members(members, None);
        let mut state = GossipState::new();
        let msg = ControlMsg::Ping {
            from_id: 2,
            seq: 5,
            epoch: 0,
            sender_desc: desc(2, src),
        };
        handle_control_msg(&server, &table, src, msg, &mut state);
        let mut buf = [0u8; 8192];
        let (n, _) = receiver.recv_from(&mut buf).unwrap();
        match ControlMsg::decode(&buf[..n]).unwrap() {
            ControlMsg::Ack { members, .. } => {
                assert!(
                    members.len() <= MAX_ACK_MEMBERS,
                    "Ack fanout {} exceeds cap {}",
                    members.len(),
                    MAX_ACK_MEMBERS
                );
                assert!(!members.is_empty());
            }
            _ => panic!("expected Ack"),
        }
    }

    #[test]
    fn probe_fanout_scales_for_901_peers_across_max_members() {
        let interval = Duration::from_millis(40);
        let suspect = Duration::from_millis(400);
        let peers = 901usize;
        let fanout = probe_fanout(peers, interval, suspect);
        assert!((1..=MAX_PROBE_FANOUT).contains(&fanout));
        let cycle_ticks = peers.div_ceil(fanout);
        let worst_case = cycle_ticks as u128 * interval.as_millis();
        assert!(
            worst_case <= suspect.as_millis(),
            "SWIM liveness violated for 901 peers: fanout={fanout}, worst_case={worst_case}ms > suspect={}ms",
            suspect.as_millis()
        );

        // Also verify the worst legal cluster size at MAX_MEMBERS stays live.
        let max_peers = crate::membership::MAX_MEMBERS - 1;
        let fanout = probe_fanout(max_peers, interval, suspect);
        let worst_case = max_peers.div_ceil(fanout) as u128 * interval.as_millis();
        assert!(
            worst_case <= suspect.as_millis(),
            "SWIM liveness violated at MAX_MEMBERS: fanout={fanout}, worst_case={worst_case}ms"
        );
    }

    #[test]
    fn pingreq_pending_pings_is_bounded() {
        let helper = UdpSocket::bind("127.0.0.1:0").unwrap();
        let target = UdpSocket::bind("127.0.0.1:0").unwrap();
        target
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
        let sender_addr = sender.local_addr().unwrap();
        let table = MembershipTable::new(
            desc(1, helper.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let target_desc = desc(2, target.local_addr().unwrap());
        table.merge_member(target_desc.clone(), false);
        table.merge_member(desc(3, sender_addr), false);
        let mut state = GossipState::new();
        let dummy: SocketAddr = "127.0.0.1:1".parse().unwrap();
        for i in 0..MAX_PENDING_PINGS {
            state
                .pending_pings
                .insert((dummy, i as u64), (dummy, Instant::now()));
        }
        let msg = ControlMsg::PingReq {
            from_id: 3,
            seq: 1,
            target_ctrl_addr: target.local_addr().unwrap(),
        };
        handle_control_msg(&helper, &table, sender_addr, msg, &mut state);
        assert_eq!(state.pending_pings.len(), MAX_PENDING_PINGS);
        let mut buf = [0u8; 1024];
        assert!(
            target.recv_from(&mut buf).is_err(),
            "PingReq at pending cap must not send a probe"
        );
    }

    #[test]
    fn ping_flood_from_unknown_sources_does_not_starve_known_member() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_millis(300)))
            .unwrap();
        let known_src = receiver.local_addr().unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        table.merge_member(desc(2, known_src), false);
        let mut state = GossipState::new();
        let now = Instant::now();
        for i in 0..MAX_SOURCE_RATE_BUCKETS {
            let addr: SocketAddr = format!("127.0.0.1:{}", 10000 + i).parse().unwrap();
            assert!(
                state.allow_ping_from(addr, now, false),
                "bucket {i} should be admitted until table is full"
            );
        }
        assert_eq!(state.source_ping_rate.len(), MAX_SOURCE_RATE_BUCKETS);
        let extra: SocketAddr = "127.0.0.1:15000".parse().unwrap();
        assert!(
            !state.allow_ping_from(extra, now, false),
            "non-member source must be rejected once buckets are full"
        );
        let msg = ControlMsg::Ping {
            from_id: 2,
            seq: 1,
            epoch: 0,
            sender_desc: desc(2, known_src),
        };
        handle_control_msg(&server, &table, known_src, msg, &mut state);
        let mut buf = [0u8; 4096];
        let (n, _) = receiver
            .recv_from(&mut buf)
            .expect("known member must still receive an Ack during a source flood");
        assert!(matches!(
            ControlMsg::decode(&buf[..n]).unwrap(),
            ControlMsg::Ack { .. }
        ));
        assert!(state.source_ping_rate.contains_key(&known_src));
        assert_eq!(state.source_ping_rate.len(), MAX_SOURCE_RATE_BUCKETS);
    }

    #[test]
    fn saturated_source_bucket_table_prunes_at_most_once_per_quarter_window() {
        let mut state = GossipState::new();
        let t0 = Instant::now();
        let mut addrs = Vec::with_capacity(MAX_SOURCE_RATE_BUCKETS);
        for i in 0..MAX_SOURCE_RATE_BUCKETS {
            let addr: SocketAddr = format!("127.0.0.1:{}", 10000 + i).parse().unwrap();
            assert!(
                state.allow_ping_from(addr, t0, false),
                "bucket {i} must be admitted until table is full"
            );
            addrs.push(addr);
        }
        assert_eq!(state.source_ping_rate.len(), MAX_SOURCE_RATE_BUCKETS);
        let extra: SocketAddr = "127.0.0.1:25000".parse().unwrap();
        assert!(
            !state.allow_ping_from(extra, t0, false),
            "unprivileged fresh source rejected immediately when full"
        );
        assert_eq!(state.last_source_bucket_prune, Some(t0));

        // Age one bucket. Inside the throttle window a fresh source must be
        // rejected without scanning all MAX_SOURCE_RATE_BUCKETS entries.
        state
            .source_ping_rate
            .get_mut(&addrs[0])
            .unwrap()
            .window
            .window_start = t0 - Duration::from_secs(10);
        let t1 = t0 + Duration::from_millis(10);
        assert!(!state.allow_ping_from(extra, t1, false));
        assert_eq!(state.source_ping_rate.len(), MAX_SOURCE_RATE_BUCKETS);
        assert!(
            state.source_ping_rate.contains_key(&addrs[0]),
            "throttled allow_source must not rescan stale buckets within RATE_WINDOW/4"
        );

        // After the throttle window the stale bucket is reclaimed and the
        // fresh source is admitted.
        let t2 = t0 + RATE_WINDOW / 2;
        assert!(state.allow_ping_from(extra, t2, false));
        assert!(!state.source_ping_rate.contains_key(&addrs[0]));
        assert!(state.source_ping_rate.contains_key(&extra));
        assert_eq!(state.source_ping_rate.len(), MAX_SOURCE_RATE_BUCKETS);
    }

    #[test]
    fn known_member_pings_receive_acks_when_unknown_sources_saturate_global_cap() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let known = UdpSocket::bind("127.0.0.1:0").unwrap();
        known
            .set_read_timeout(Some(Duration::from_millis(150)))
            .unwrap();
        let known_src = known.local_addr().unwrap();
        let server_addr = server.local_addr().unwrap();
        let flood_table = MembershipTable::new(
            desc(1, server_addr),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();

        // Saturate the global Ack backstop using distinct unauthenticated
        // source endpoints (all arrive from unknown addresses). Use a
        // disposable flood table so the subsequent legitimate Ack payload
        // stays small enough for the test socket receive buffer.
        let mut unknown_receivers = Vec::new();
        for i in 0..(MAX_ACK_REPLIES_PER_SEC as usize + 8) {
            let r = UdpSocket::bind("127.0.0.1:0").unwrap();
            r.set_nonblocking(true).unwrap();
            let src = r.local_addr().unwrap();
            let node_id = 1000 + i as u32;
            let msg = ControlMsg::Ping {
                from_id: node_id,
                seq: i as u64 + 1,
                epoch: 0,
                sender_desc: desc(node_id, src),
            };
            handle_control_msg(&server, &flood_table, src, msg, &mut state);
            unknown_receivers.push(r);
        }
        let mut buf = [0u8; 65_536];
        let mut unknown_replies = 0usize;
        for r in &unknown_receivers {
            while let Ok((n, _)) = r.recv_from(&mut buf) {
                if matches!(
                    ControlMsg::decode(&buf[..n]).unwrap(),
                    ControlMsg::Ack { .. }
                ) {
                    unknown_replies += 1;
                }
            }
        }
        assert!(unknown_replies > 0);
        assert!(
            unknown_replies <= MAX_ACK_REPLIES_PER_SEC as usize,
            "unauthenticated Ack backstop exceeded: {unknown_replies}"
        );

        // A known member bursting well beyond the global 32/s cap must still
        // receive an Ack for every inbound Ping (its per-source bucket is
        // still enforced, but it can never be starved by unknown sources).
        let table = MembershipTable::new(
            desc(1, server_addr),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        assert!(table.merge_member(desc(2, known_src), false));
        // Simulate a peer verified by a completed outbound Ping -> Ack
        // round-trip handshake (the only way a non-seed member earns the
        // cluster-scaled authenticated Ack allowance).
        state.verified_peers.insert(known_src);
        let burst = (MAX_ACK_REPLIES_PER_SEC as usize) * 2;
        for seq in 1..=burst as u64 {
            let msg = ControlMsg::Ping {
                from_id: 2,
                seq,
                epoch: 0,
                sender_desc: desc(2, known_src),
            };
            handle_control_msg(&server, &table, known_src, msg, &mut state);
        }
        let mut known_replies = 0usize;
        while let Ok((n, _)) = known.recv_from(&mut buf) {
            if matches!(
                ControlMsg::decode(&buf[..n]).unwrap(),
                ControlMsg::Ack { .. }
            ) {
                known_replies += 1;
            }
        }
        assert_eq!(
            known_replies, burst,
            "known-member Pings must bypass the saturated global Ack cap"
        );
    }

    #[test]
    fn unsolicited_known_member_ack_is_ignored() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let known_addr: SocketAddr = "127.0.0.1:41111".parse().unwrap();
        table.merge_member(desc(2, known_addr), false);
        let stale = Instant::now() - Duration::from_secs(30);
        table.set_last_heard(2, stale);
        let forged = ControlMsg::Ack {
            from_id: 2,
            seq: 77,
            epoch: 9,
            members: vec![desc(3, "127.0.0.1:41112".parse().unwrap())],
        };
        let mut state = GossipState::new();
        handle_control_msg(&sock, &table, known_addr, forged, &mut state);
        assert!(
            table.ring_snapshot().get_node(3).is_none(),
            "unsolicited known-member Ack must not admit members"
        );
        assert_eq!(
            table.last_heard_at(2),
            Some(stale),
            "unsolicited known-member Ack must not refresh liveness"
        );
    }

    #[test]
    fn ack_rotation_disseminates_all_121_members_and_prioritizes_suspicion() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let src = receiver.local_addr().unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut members = Vec::new();
        for id in 2..=121u32 {
            let addr: SocketAddr = if id == 2 {
                src
            } else {
                format!("127.0.0.1:{}", 30000 + id).parse().unwrap()
            };
            members.push(desc(id, addr));
        }
        table.merge_members(members, None);
        let mut suspect120 = desc(120, "127.0.0.1:30120".parse().unwrap());
        suspect120.status = NodeStatus::Suspect;
        assert!(table.merge_member(suspect120, false));
        assert!(table.mark_dead_for_test(121, Some(1)));

        let mut state = GossipState::new();
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let rounds = 4usize;
        for round in 0..rounds {
            let msg = ControlMsg::Ping {
                from_id: 2,
                seq: round as u64 + 1,
                epoch: 0,
                sender_desc: desc(2, src),
            };
            handle_control_msg(&server, &table, src, msg, &mut state);
            let mut buf = [0u8; 65_536];
            let (n, _) = receiver.recv_from(&mut buf).unwrap();
            let ControlMsg::Ack { members, .. } = ControlMsg::decode(&buf[..n]).unwrap() else {
                panic!("expected Ack");
            };
            assert!(
                members.len() <= MAX_ACK_MEMBERS,
                "Ack fanout {} exceeds cap {}",
                members.len(),
                MAX_ACK_MEMBERS
            );
            if round == 0 {
                let first_ids: Vec<u32> = members.iter().map(|m| m.node_id).collect();
                assert!(
                    first_ids.contains(&1),
                    "self must always be included in Ack"
                );
                assert!(
                    first_ids.contains(&120) && first_ids.contains(&121),
                    "high-ID Suspect/Dead entries must be prioritized in first Ack: {first_ids:?}"
                );
                let s120 = members.iter().find(|m| m.node_id == 120).unwrap();
                assert_eq!(s120.status, NodeStatus::Suspect);
                let d121 = members.iter().find(|m| m.node_id == 121).unwrap();
                assert_eq!(d121.status, NodeStatus::Dead);
            }
            for m in members {
                seen.insert(m.node_id);
            }
        }
        for id in 1..=121u32 {
            assert!(
                seen.contains(&id),
                "node {id} never disseminated across rotated Acks"
            );
        }
        assert_eq!(seen.len(), 121);
    }

    #[test]
    fn unrelated_udp_socket_cannot_hijack_alive_or_suspect_node() {
        for suspect in [false, true] {
            let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
            let table = MembershipTable::new(
                desc(1, sock.local_addr().unwrap()),
                Duration::from_millis(400),
                Duration::from_millis(900),
            );
            let victim_addr: SocketAddr = "127.0.0.1:46001".parse().unwrap();
            let original = desc(2, victim_addr);
            assert!(table.merge_member(original.clone(), false));
            if suspect {
                let mut s = original.clone();
                s.status = NodeStatus::Suspect;
                assert!(table.merge_member(s, false));
            }

            let attacker = UdpSocket::bind("127.0.0.1:0").unwrap();
            let attacker_addr = attacker.local_addr().unwrap();
            let mut state = GossipState::new();

            // Even a strictly higher incarnation and arbitrary RDMA/SHM
            // metadata from an unrelated socket must not move the endpoint.
            let mut forged = original.clone();
            forged.control_addr = attacker_addr;
            forged.data_addr = "127.0.0.1:46002".parse().unwrap();
            forged.arena_id = 0xBAD;
            forged.rkey = 0xDEAD;
            forged.arena_len = 1 << 30;
            forged.num_slots = 1;
            forged.slot_stride = 64;
            forged.numa_node = 3;
            forged.shm_name = "/hijack".into();
            forged.incarnation = 7;
            for incarnation in [7u64, u64::MAX - 1, u64::MAX] {
                forged.incarnation = incarnation;
                let msg = ControlMsg::Ping {
                    from_id: 2,
                    seq: incarnation,
                    epoch: 0,
                    sender_desc: forged.clone(),
                };
                handle_control_msg(&sock, &table, attacker_addr, msg, &mut state);
            }

            let snap = table.ring_snapshot();
            let kept = snap.get_node(2).expect("victim must remain");
            assert_eq!(kept.control_addr, original.control_addr);
            assert_eq!(kept.data_addr, original.data_addr);
            assert_eq!(kept.arena_id, original.arena_id);
            assert_eq!(kept.rkey, original.rkey);
            assert_eq!(kept.arena_len, original.arena_len);
            assert_eq!(kept.num_slots, original.num_slots);
            assert_eq!(kept.slot_stride, original.slot_stride);
            assert_eq!(kept.numa_node, original.numa_node);
            assert_eq!(kept.shm_name, original.shm_name);
            assert!(
                kept.incarnation < u64::MAX,
                "node incarnation must never be pinned at u64::MAX"
            );
            assert_eq!(
                kept.status,
                if suspect {
                    NodeStatus::Suspect
                } else {
                    NodeStatus::Alive
                },
                "attacker must not alter status"
            );
        }
    }

    #[test]
    fn oversized_shm_name_is_rejected_and_cannot_hide_higher_id_members() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        // Oversized shm_name descriptor is rejected at merge/ingress.
        let oversized_addr: SocketAddr = "127.0.0.1:47001".parse().unwrap();
        let mut oversized = desc(9, oversized_addr);
        oversized.shm_name = "x".repeat(MAX_SHM_NAME_LEN + 1);
        assert!(!table.merge_member(oversized.clone(), true));
        let mut state = GossipState::new();
        let ping = ControlMsg::Ping {
            from_id: 9,
            seq: 1,
            epoch: 0,
            sender_desc: oversized.clone(),
        };
        handle_control_msg(&sock, &table, oversized_addr, ping, &mut state);
        assert!(table.ring_snapshot().get_node(9).is_none());

        // Fill the datagram budget with max-size valid descriptors, followed
        // by one that does not fit and then a smaller higher-ID descriptor:
        // skipping the non-fitting entry must let the higher ID through.
        for id in 2..=191u32 {
            let mut d = desc(
                id,
                format!("127.0.0.1:{}", 20000 + (id % 20000))
                    .parse()
                    .unwrap(),
            );
            d.shm_name = "s".repeat(MAX_SHM_NAME_LEN);
            assert!(table.merge_member(d, false), "member {id} admitted");
        }
        let small = desc(192, "127.0.0.1:39192".parse().unwrap());
        assert!(table.merge_member(small, false));
        let members = bounded_members(&table);
        assert!(
            !members.iter().any(|m| m.node_id == 191),
            "oversized entry must not fit"
        );
        assert!(
            members.iter().any(|m| m.node_id == 192),
            "smaller higher-ID member must not be hidden behind a non-fitting entry"
        );
    }

    #[test]
    fn restarted_node_rejoins_after_peer_marks_it_dead() {
        let first = GossipAgent::start(config(desc(1, "127.0.0.1:0".parse().unwrap()), Vec::new()))
            .expect("start node 1");
        let seed = first.local_addr;
        let second =
            GossipAgent::start(config(desc(2, "127.0.0.1:0".parse().unwrap()), vec![seed]))
                .expect("start node 2");
        let second_addr = second.local_addr;

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let n1 = first.membership.ring_snapshot().get_node(2).cloned();
            let n2 = second.membership.ring_snapshot().get_node(1).cloned();
            if n1.is_some_and(|d| d.status == NodeStatus::Alive)
                && n2.is_some_and(|d| d.status == NodeStatus::Alive)
            {
                break;
            }
            assert!(Instant::now() < deadline, "initial convergence timed out");
            thread::sleep(Duration::from_millis(20));
        }

        second.shutdown();
        drop(second);

        let deadline = Instant::now() + Duration::from_secs(6);
        loop {
            if first
                .membership
                .ring_snapshot()
                .get_node(2)
                .is_some_and(|d| d.status == NodeStatus::Dead)
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "node 1 never marked stopped node 2 Dead"
            );
            thread::sleep(Duration::from_millis(20));
        }

        // Fresh restart at incarnation 1; the node reuses its configured
        // control endpoint so peers can authenticate its rejoin.
        let restarted =
            GossipAgent::start(config(desc(2, second_addr), vec![seed])).expect("restart node 2");
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let n1 = first.membership.ring_snapshot().get_node(2).cloned();
            let n2 = restarted.membership.ring_snapshot().get_node(1).cloned();
            if n1.as_ref().is_some_and(|d| d.status == NodeStatus::Alive)
                && n2.as_ref().is_some_and(|d| d.status == NodeStatus::Alive)
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "restarted node failed to rejoin: node1={:?}, node2={:?}",
                n1.map(|d| (d.status, d.incarnation)),
                n2.map(|d| (d.status, d.incarnation))
            );
            thread::sleep(Duration::from_millis(20));
        }
        first.shutdown();
        restarted.shutdown();
    }
    #[test]
    fn oversized_inbound_ack_is_rejected_on_direct_and_relayed_paths() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let helper_addr: SocketAddr = "127.0.0.1:48001".parse().unwrap();
        assert!(table.merge_member(desc(2, helper_addr), false));
        let mut state = GossipState::new();
        let too_many: Vec<NodeDescriptor> = (100..100 + MAX_ACK_MEMBERS as u32 + 1)
            .map(|id| desc(id, format!("127.0.0.1:{}", 12000 + id).parse().unwrap()))
            .collect();
        assert_eq!(too_many.len(), MAX_ACK_MEMBERS + 1);

        // Direct path.
        state.insert_pending_outbound(helper_addr, 7, Instant::now());
        let direct = ControlMsg::Ack {
            from_id: 2,
            seq: 7,
            epoch: 1,
            members: too_many.clone(),
        };
        handle_control_msg(&sock, &table, helper_addr, direct, &mut state);
        assert!(
            !table
                .ring_snapshot()
                .nodes
                .values()
                .any(|m| m.node_id >= 100),
            "oversized direct Ack must not admit members"
        );
        assert_eq!(
            state.pending_outbound.len(),
            1,
            "rejected oversized Ack must not consume pending outbound state"
        );

        // Relayed path.
        state.insert_pending_relay(helper_addr, 9, 2, Instant::now());
        let relayed = ControlMsg::Ack {
            from_id: 2,
            seq: 9,
            epoch: 1,
            members: too_many,
        };
        handle_control_msg(&sock, &table, helper_addr, relayed, &mut state);
        assert!(
            !table
                .ring_snapshot()
                .nodes
                .values()
                .any(|m| m.node_id >= 100),
            "oversized relayed Ack must not admit members"
        );
        assert_eq!(
            state.pending_relays.len(),
            1,
            "rejected oversized relayed Ack must not consume pending relay state"
        );
    }

    #[test]
    fn invalid_high_incarnation_ack_members_do_not_consume_admission_budget() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();
        let now = Instant::now();
        state.admission_rate.window_start = now;
        for _ in 0..(MAX_NEW_MEMBER_ADMISSIONS_PER_SEC - 4) {
            assert!(state.admission_rate.allow(now));
        }
        let mut members = Vec::new();
        for j in 0..8u32 {
            let mut m = desc(100 + j, format!("127.0.0.1:{}", 22000 + j).parse().unwrap());
            m.incarnation = if j < 4 {
                MAX_VALID_INCARNATION + 1
            } else {
                MAX_INITIAL_INDIRECT_INCARNATION + 1
            };
            members.push(m);
        }
        for j in 0..4u32 {
            members.push(desc(
                200 + j,
                format!("127.0.0.1:{}", 23000 + j).parse().unwrap(),
            ));
        }
        let out = state.filter_ack_members(&table, members, now);
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|m| (200..204).contains(&m.node_id)));
        assert!(!state.admission_rate.allow(now));
    }

    #[test]
    fn colliding_endpoint_ping_and_ack_descriptors_do_not_drain_admission_budget() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let existing = desc(2, "127.0.0.1:42002".parse().unwrap());
        assert!(table.merge_member(existing.clone(), false));
        let mut state = GossipState::new();
        for i in 0..(MAX_NEW_MEMBER_ADMISSIONS_PER_SEC * 2) {
            let src: SocketAddr = format!("127.0.0.1:{}", 43000 + i).parse().unwrap();
            let mut d = desc(500 + i, src);
            d.data_addr = existing.data_addr;
            let msg = ControlMsg::Ping {
                from_id: d.node_id,
                seq: 1,
                epoch: 0,
                sender_desc: d,
            };
            handle_control_msg(&sock, &table, src, msg, &mut state);
        }
        assert_eq!(
            state.admission_rate.count, 0,
            "colliding-endpoint Pings must not drain the global admission budget"
        );
        let now = Instant::now();
        state.admission_rate.window_start = now;
        let mut colliding = Vec::new();
        for j in 0..8u32 {
            let mut d = desc(700 + j, format!("127.0.0.1:{}", 44000 + j).parse().unwrap());
            d.data_addr = existing.data_addr;
            colliding.push(d);
        }
        assert!(state.filter_ack_members(&table, colliding, now).is_empty());
        assert_eq!(
            state.admission_rate.count, 0,
            "colliding-endpoint Acks must not drain the global admission budget"
        );
        let shared = desc(800, "127.0.0.1:44500".parse().unwrap());
        let mut shared2 = shared.clone();
        shared2.node_id = 801;
        let mut shared3 = desc(802, "127.0.0.1:44502".parse().unwrap());
        shared3.data_addr = shared.data_addr;
        let out = state.filter_ack_members(&table, vec![shared, shared2, shared3], now);
        assert_eq!(
            out.len(),
            1,
            "per-batch duplicate endpoints must be dropped"
        );
        assert_eq!(state.admission_rate.count, 1);
        let valid = desc(900, "127.0.0.1:44600".parse().unwrap());
        assert_eq!(state.filter_ack_members(&table, vec![valid], now).len(), 1);
    }

    #[test]
    fn inbound_ack_admission_is_per_ack_and_globally_rate_limited() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let helper_addr: SocketAddr = "127.0.0.1:48101".parse().unwrap();
        assert!(table.merge_member(desc(2, helper_addr), false));
        let mut state = GossipState::new();

        let send_ack =
            |state: &mut GossipState, table: &MembershipTable, seq: u64, base_id: u32| {
                let members: Vec<NodeDescriptor> = (0..MAX_ACK_MEMBERS as u32)
                    .map(|i| {
                        let id = base_id + i;
                        desc(id, format!("127.0.0.1:{}", 12000 + id).parse().unwrap())
                    })
                    .collect();
                state.insert_pending_outbound(helper_addr, seq, Instant::now());
                let ack = ControlMsg::Ack {
                    from_id: 2,
                    seq,
                    epoch: 1,
                    members,
                };
                handle_control_msg(&sock, table, helper_addr, ack, state);
            };

        // First maximal Ack admits at most the per-Ack cap even though plenty
        // of global admission budget remains.
        send_ack(&mut state, &table, 1, 100);
        let after_first = table.ring_snapshot().nodes.len() - 2;
        assert_eq!(
            after_first, MAX_NEW_MEMBERS_PER_ACK,
            "one Ack must not admit more than MAX_NEW_MEMBERS_PER_ACK new members"
        );

        // Repeated Acks cannot bypass the global admission budget.
        send_ack(&mut state, &table, 2, 200);
        send_ack(&mut state, &table, 3, 300);
        let admitted = table.ring_snapshot().nodes.len() - 2;
        assert_eq!(
            admitted, MAX_NEW_MEMBER_ADMISSIONS_PER_SEC as usize,
            "inbound Ack member admission must be charged against admission_rate"
        );
        assert!(admitted < crate::membership::MAX_MEMBERS);
    }

    #[test]
    fn relayed_ack_member_admission_is_rate_limited() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let helper_addr: SocketAddr = "127.0.0.1:48102".parse().unwrap();
        assert!(table.merge_member(desc(2, helper_addr), false));
        let mut state = GossipState::new();
        let now = Instant::now();
        for _ in 0..MAX_NEW_MEMBER_ADMISSIONS_PER_SEC {
            assert!(state.admission_rate.allow(now));
        }
        state.insert_pending_relay(helper_addr, 5, 2, now);
        let ack = ControlMsg::Ack {
            from_id: 2,
            seq: 5,
            epoch: 1,
            members: vec![desc(77, "127.0.0.1:48177".parse().unwrap())],
        };
        handle_control_msg(&sock, &table, helper_addr, ack, &mut state);
        assert!(
            table.ring_snapshot().get_node(77).is_none(),
            "relayed Ack must not bypass admission_rate for unknown members"
        );
        assert!(state.pending_relays.is_empty());
    }

    #[test]
    fn trusted_seed_ping_bypasses_saturated_admission_and_recycles_stale_buckets() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let seed_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        seed_sock
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let seed_addr = seed_sock.local_addr().unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();
        state.trusted_seeds.insert(seed_addr);
        let now = Instant::now();
        for _ in 0..MAX_NEW_MEMBER_ADMISSIONS_PER_SEC {
            assert!(state.admission_rate.allow(now));
        }
        assert!(!state.admission_rate.allow(now), "admission rate saturated");
        // Fill the source-bucket table with stale entries that must be recycled.
        let stale_now = now - Duration::from_secs(10);
        for i in 0..MAX_SOURCE_RATE_BUCKETS {
            let addr: SocketAddr = format!("192.0.2.1:{}", 10000 + i).parse().unwrap();
            state.source_ping_rate.insert(
                addr,
                SourceRate {
                    window: RateWindow {
                        window_start: stale_now,
                        count: 1,
                        limit: MAX_PINGS_PER_SOURCE_PER_SEC,
                    },
                    known_member: false,
                },
            );
        }
        let ping = ControlMsg::Ping {
            from_id: 42,
            seq: 1,
            epoch: 0,
            sender_desc: desc(42, seed_addr),
        };
        handle_control_msg(&server, &table, seed_addr, ping, &mut state);
        assert!(
            table
                .ring_snapshot()
                .get_node(42)
                .is_some_and(|d| d.status == NodeStatus::Alive),
            "configured seed must be admitted even when admission_rate is saturated"
        );
        assert!(state.source_ping_rate.contains_key(&seed_addr));
        assert_eq!(
            state.source_ping_rate.len(),
            1,
            "stale source buckets must be recycled"
        );
        let mut buf = [0u8; 2048];
        let (n, _) = seed_sock
            .recv_from(&mut buf)
            .expect("trusted seed must still receive Ack");
        assert!(matches!(
            ControlMsg::decode(&buf[..n]).unwrap(),
            ControlMsg::Ack { .. }
        ));
    }

    #[test]
    fn admission_rejected_ping_does_not_create_source_bucket() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mut state = GossipState::new();
        let now = Instant::now();
        for _ in 0..MAX_NEW_MEMBER_ADMISSIONS_PER_SEC {
            assert!(state.admission_rate.allow(now));
        }
        let attacker: SocketAddr = "127.0.0.1:55551".parse().unwrap();
        let ping = ControlMsg::Ping {
            from_id: 77,
            seq: 1,
            epoch: 0,
            sender_desc: desc(77, attacker),
        };
        handle_control_msg(&server, &table, attacker, ping, &mut state);
        assert!(table.ring_snapshot().get_node(77).is_none());
        assert!(
            !state.source_ping_rate.contains_key(&attacker),
            "admission-rejected unauthenticated Ping must not allocate a source bucket"
        );
    }

    #[test]
    fn exempt_member_ping_burst_does_not_starve_new_node_ack() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let known = UdpSocket::bind("127.0.0.1:0").unwrap();
        known.set_nonblocking(true).unwrap();
        let known_src = known.local_addr().unwrap();
        let newcomer = UdpSocket::bind("127.0.0.1:0").unwrap();
        newcomer
            .set_read_timeout(Some(Duration::from_millis(400)))
            .unwrap();
        let newcomer_src = newcomer.local_addr().unwrap();
        let table = MembershipTable::new(
            desc(1, server.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        assert!(table.merge_member(desc(2, known_src), false));
        let mut state = GossipState::new();
        state.record_verified_peer(known_src);
        for seq in 1..=100u64 {
            let msg = ControlMsg::Ping {
                from_id: 2,
                seq,
                epoch: 0,
                sender_desc: desc(2, known_src),
            };
            handle_control_msg(&server, &table, known_src, msg, &mut state);
        }
        let mut buf = [0u8; 4096];
        let mut known_replies = 0usize;
        while let Ok((n, _)) = known.recv_from(&mut buf) {
            if matches!(
                ControlMsg::decode(&buf[..n]).unwrap(),
                ControlMsg::Ack { .. }
            ) {
                known_replies += 1;
            }
        }
        assert_eq!(
            known_replies, 100,
            "verified member burst should use its separate exempt Ack budget"
        );
        let new_msg = ControlMsg::Ping {
            from_id: 100,
            seq: 1,
            epoch: 0,
            sender_desc: desc(100, newcomer_src),
        };
        handle_control_msg(&server, &table, newcomer_src, new_msg, &mut state);
        let (n, _) = newcomer
            .recv_from(&mut buf)
            .expect("exempt member burst must not suppress a new node's Ack reply");
        assert!(matches!(
            ControlMsg::decode(&buf[..n]).unwrap(),
            ControlMsg::Ack { .. }
        ));
    }

    #[test]
    fn trusted_seed_ack_exemption_requires_live_non_dead_member() {
        let alive_addr: SocketAddr = "127.0.0.1:48201".parse().unwrap();
        let dead_addr: SocketAddr = "127.0.0.1:48202".parse().unwrap();
        let absent_addr: SocketAddr = "127.0.0.1:48203".parse().unwrap();
        let mut state = GossipState::new();
        state.trusted_seeds.insert(alive_addr);
        state.trusted_seeds.insert(dead_addr);
        state.trusted_seeds.insert(absent_addr);
        let alive = desc(2, alive_addr);
        let mut dead = desc(3, dead_addr);
        dead.status = NodeStatus::Dead;
        assert!(state.is_ack_exempt(alive_addr, Some(&alive), true));
        assert!(
            !state.is_ack_exempt(dead_addr, Some(&dead), false),
            "Dead seed must not earn authenticated Ack exemption"
        );
        assert!(
            !state.is_ack_exempt(dead_addr, Some(&dead), true),
            "Dead owner must not earn authenticated Ack exemption"
        );
        assert!(
            !state.is_ack_exempt(absent_addr, None, false),
            "evicted seed must not earn authenticated Ack exemption"
        );
        assert!(
            !state.is_ack_exempt(absent_addr, None, true),
            "missing owner descriptor must not earn authenticated Ack exemption"
        );
    }

    #[test]
    fn gossip_sweep_prunes_verified_peers_and_caps_retained_set() {
        let alive_addr: SocketAddr = "127.0.0.1:48301".parse().unwrap();
        let dead_addr: SocketAddr = "127.0.0.1:48302".parse().unwrap();
        let evicted_addr: SocketAddr = "127.0.0.1:48303".parse().unwrap();
        let table = MembershipTable::new(
            desc(1, "127.0.0.1:48300".parse().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        assert!(table.merge_member(desc(2, alive_addr), false));
        assert!(table.merge_member(desc(3, dead_addr), false));
        assert!(table.mark_dead_for_test(3, Some(1)));
        let mut state = GossipState::new();
        state.verified_peers.insert(alive_addr);
        state.verified_peers.insert(dead_addr);
        state.verified_peers.insert(evicted_addr);
        state.prune_verified_peers(&table);
        assert!(state.verified_peers.contains(&alive_addr));
        assert!(!state.verified_peers.contains(&dead_addr));
        assert!(!state.verified_peers.contains(&evicted_addr));
        assert_eq!(state.verified_peers.len(), 1);

        let mut state = GossipState::new();
        for i in 0..(MAX_VERIFIED_PEERS + 100) {
            let addr: SocketAddr = format!("127.0.0.1:{}", 1024 + i).parse().unwrap();
            state.record_verified_peer(addr);
        }
        assert!(
            state.verified_peers.len() <= MAX_VERIFIED_PEERS,
            "verified_peers must be hard-capped: {} > {}",
            state.verified_peers.len(),
            MAX_VERIFIED_PEERS
        );
    }
    #[test]
    fn relayed_ack_accepts_suspect_helper_but_rejects_dead_and_unknown() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let helper_addr: SocketAddr = "127.0.0.1:48201".parse().unwrap();
        let target_addr: SocketAddr = "127.0.0.1:48202".parse().unwrap();
        let build_table = |status: Option<NodeStatus>, with_helper: bool| {
            let table = MembershipTable::new(
                desc(1, sock.local_addr().unwrap()),
                Duration::from_millis(400),
                Duration::from_millis(900),
            );
            if with_helper {
                let helper = desc(2, helper_addr);
                assert!(table.merge_member(helper.clone(), false));
                if let Some(status) = status {
                    if status == NodeStatus::Dead {
                        assert!(table.mark_dead_for_test(2, Some(1)));
                    } else {
                        let mut staged = helper;
                        staged.status = status;
                        assert!(table.merge_member(staged, true));
                    }
                }
            }
            assert!(table.merge_member(desc(3, target_addr), false));
            table
        };
        let stale = Instant::now() - Duration::from_secs(30);
        let ack = ControlMsg::Ack {
            from_id: 3,
            seq: 77,
            epoch: 1,
            members: vec![
                desc(3, target_addr),
                desc(4, "127.0.0.1:48204".parse().unwrap()),
            ],
        };
        let run = |status: Option<NodeStatus>, with_helper: bool| {
            let table = build_table(status, with_helper);
            table.set_last_heard(3, stale);
            let mut state = GossipState::new();
            state.insert_pending_relay(helper_addr, 77, 3, Instant::now());
            handle_control_msg(&sock, &table, helper_addr, ack.clone(), &mut state);
            assert!(state.pending_relays.is_empty());
            (
                table.last_heard_at(3),
                table.ring_snapshot().get_node(4).is_some(),
            )
        };
        let (heard, merged) = run(Some(NodeStatus::Suspect), true);
        assert_eq!(
            heard,
            Some(stale),
            "relayed Ack must not refresh target liveness without direct contact"
        );
        assert!(merged, "Suspect helper relayed Ack must merge members");
        for (label, status, with_helper) in [
            ("Dead", Some(NodeStatus::Dead), true),
            ("unknown", None, false),
        ] {
            let (heard, merged) = run(status, with_helper);
            assert_eq!(
                heard,
                Some(stale),
                "{label} helper must not refresh liveness"
            );
            assert!(!merged, "{label} helper must not merge members");
        }
    }

    #[test]
    fn ipv4_mapped_source_and_descriptors_are_normalized() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let mapped: SocketAddr = "[::ffff:127.0.0.1]:49001".parse().unwrap();
        let plain = normalize_addr(mapped);
        let mut state = GossipState::new();
        let mut sender = desc(2, mapped);
        sender.data_addr = "[::ffff:127.0.0.1]:49002".parse().unwrap();
        let ping = ControlMsg::Ping {
            from_id: 2,
            seq: 1,
            epoch: 0,
            sender_desc: sender,
        };
        handle_control_msg(&sock, &table, mapped, ping, &mut state);
        let node = table
            .member_by_node_id(2)
            .expect("mapped Ping must be admitted");
        assert_eq!(node.control_addr, plain);
        assert_eq!(
            node.data_addr,
            "127.0.0.1:49002".parse::<SocketAddr>().unwrap()
        );
        assert!(state.source_ping_rate.contains_key(&plain));
        assert!(!state.source_ping_rate.contains_key(&mapped));

        state.insert_pending_outbound(plain, 7, Instant::now());
        let ack = ControlMsg::Ack {
            from_id: 2,
            seq: 7,
            epoch: 0,
            members: Vec::new(),
        };
        handle_control_msg(&sock, &table, mapped, ack, &mut state);
        assert!(state.verified_peers.contains(&plain));
        assert!(!state.pending_outbound.contains_key(&(plain, 7)));

        let target_addr: SocketAddr = "127.0.0.1:49003".parse().unwrap();
        let req_addr: SocketAddr = "127.0.0.1:49004".parse().unwrap();
        assert!(table.merge_member(desc(3, target_addr), false));
        assert!(table.merge_member(desc(4, req_addr), false));
        let pr = ControlMsg::PingReq {
            from_id: 4,
            seq: 9,
            target_ctrl_addr: "[::ffff:127.0.0.1]:49003".parse().unwrap(),
        };
        handle_control_msg(&sock, &table, req_addr, pr, &mut state);
        assert!(
            state.pending_pings.contains_key(&(target_addr, 9)),
            "PingReq target must be normalized before keying pending_pings"
        );
    }

    #[test]
    fn ack_admission_budget_is_capped_by_reclaimable_slots() {
        let table = MembershipTable::new(
            desc(1, "127.0.0.1:9999".parse().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let members: Vec<NodeDescriptor> = (2..=crate::membership::MAX_MEMBERS as u32)
            .map(|id| desc(id, format!("127.0.0.1:{}", 12000 + id).parse().unwrap()))
            .collect();
        table.merge_members(members, None);
        assert!(table.mark_dead_for_test(2, Some(1)));
        let mut state = GossipState::new();
        let now = Instant::now();
        state.admission_rate.window_start = now;
        let ack_members: Vec<NodeDescriptor> = (0..32u32)
            .map(|j| {
                desc(
                    5000 + j,
                    format!("127.0.0.1:{}", 45000 + j).parse().unwrap(),
                )
            })
            .collect();
        let out = state.filter_ack_members(&table, ack_members, now);
        assert_eq!(out.len(), 1, "only the one Dead slot is reclaimable");
        assert_eq!(
            state.admission_rate.count, 1,
            "32-descriptor Ack at one reclaimable slot must spend at most 1 token"
        );
    }

    #[test]
    fn raw_ping_cannot_evict_suspect_from_full_table() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, "127.0.0.1:9999".parse().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let members: Vec<NodeDescriptor> = (2..=crate::membership::MAX_MEMBERS as u32)
            .map(|id| desc(id, format!("127.0.0.1:{}", 12000 + id).parse().unwrap()))
            .collect();
        table.merge_members(members, None);
        let mut suspect = desc(2, "127.0.0.1:12002".parse().unwrap());
        suspect.status = NodeStatus::Suspect;
        assert!(table.merge_member(suspect, false));
        let new_id = crate::membership::MAX_MEMBERS as u32 + 1;
        let attacker: SocketAddr = "127.0.0.1:46000".parse().unwrap();
        let ping = ControlMsg::Ping {
            from_id: new_id,
            seq: 1,
            epoch: 0,
            sender_desc: desc(new_id, attacker),
        };
        let mut state = GossipState::new();
        handle_control_msg(&sock, &table, attacker, ping, &mut state);
        let snap = table.ring_snapshot();
        assert_eq!(snap.nodes.len(), crate::membership::MAX_MEMBERS);
        assert_eq!(snap.get_node(2).unwrap().status, NodeStatus::Suspect);
        assert!(snap.get_node(new_id).is_none());
    }

    #[test]
    fn inbound_ping_with_dead_sender_desc_cannot_mark_live_member_dead() {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let table = MembershipTable::new(
            desc(1, sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let known_addr: SocketAddr = "127.0.0.1:46301".parse().unwrap();
        assert!(table.merge_member(desc(2, known_addr), true));
        let mut state = GossipState::new();
        let mut dead_self = desc(2, known_addr);
        dead_self.status = NodeStatus::Dead;
        dead_self.incarnation = 9;
        let msg = ControlMsg::Ping {
            from_id: 2,
            seq: 1,
            epoch: 0,
            sender_desc: dead_self,
        };
        handle_control_msg(&sock, &table, known_addr, msg, &mut state);
        let kept = table
            .ring_snapshot()
            .get_node(2)
            .expect("member remains")
            .clone();
        assert_eq!(kept.status, NodeStatus::Alive);
        assert_eq!(kept.incarnation, 1);
        // Wire Dead in an Ack member list is likewise rejected, even from the
        // authenticated direct sender.
        let mut forged = desc(2, known_addr);
        forged.status = NodeStatus::Dead;
        forged.incarnation = 9;
        state.insert_pending_outbound(known_addr, 7, Instant::now());
        let ack = ControlMsg::Ack {
            from_id: 2,
            seq: 7,
            epoch: 1,
            members: vec![forged],
        };
        handle_control_msg(&sock, &table, known_addr, ack, &mut state);
        let kept = table.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.status, NodeStatus::Alive);
        assert_eq!(kept.incarnation, 1);
    }
}
