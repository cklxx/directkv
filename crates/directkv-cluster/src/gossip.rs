//! Masterless SWIM Gossip Control Plane over UDP.
//! Completely decoupled from the Data Plane: disseminates node liveness, consistent-hash
//! membership, and RDMA/SHM Memory Region descriptors (`rkey`, `shm_name`, `arena_len`).

use std::collections::HashMap;
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use directkv_core::protocol::MAX_CONTROL_MEMBERS;
use directkv_core::{ControlMsg, NodeDescriptor, NodeStatus};
use parking_lot::Mutex;

use crate::membership::MembershipTable;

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
/// Per-second cap on SnapshotResp replies (reflection/amplification guard).
pub const MAX_SNAPSHOT_RESPONSES_PER_SEC: u32 = 32;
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
        if now.saturating_duration_since(self.window_start) >= RATE_WINDOW {
            self.window_start = now;
            self.count = 0;
        }
        if self.count < self.limit {
            self.count += 1;
            true
        } else {
            false
        }
    }
}

struct GossipState {
    /// Indirect probes this node is relaying: (target addr, seq) -> (requester addr, sent_at).
    pending_pings: HashMap<(SocketAddr, u64), (SocketAddr, Instant)>,
    snapshot_rate: RateWindow,
    pingreq_rate: RateWindow,
    source_ping_rate: HashMap<SocketAddr, RateWindow>,
}

impl GossipState {
    fn new() -> Self {
        Self {
            pending_pings: HashMap::new(),
            snapshot_rate: RateWindow::new(MAX_SNAPSHOT_RESPONSES_PER_SEC),
            pingreq_rate: RateWindow::new(MAX_PINGREQ_PER_SEC),
            source_ping_rate: HashMap::new(),
        }
    }

    /// Bounded per-source rate limit for inbound `Ping` handling / `Ack` replies.
    fn allow_ping_from(&mut self, src: SocketAddr, now: Instant) -> bool {
        if !self.source_ping_rate.contains_key(&src)
            && self.source_ping_rate.len() >= MAX_SOURCE_RATE_BUCKETS
        {
            self.source_ping_rate
                .retain(|_, w| now.saturating_duration_since(w.window_start) < RATE_WINDOW);
            if self.source_ping_rate.len() >= MAX_SOURCE_RATE_BUCKETS {
                return false;
            }
        }
        self.source_ping_rate
            .entry(src)
            .or_insert_with(|| RateWindow::new(MAX_PINGS_PER_SOURCE_PER_SEC))
            .allow(now)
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
        let sock = UdpSocket::bind(config.self_desc.control_addr)?;
        sock.set_read_timeout(Some(Duration::from_millis(30)))?;
        let local_addr = sock.local_addr()?;

        let mut self_desc = config.self_desc;
        self_desc.control_addr = local_addr;

        let membership = Arc::new(MembershipTable::new(
            self_desc,
            config.suspect_timeout,
            config.dead_timeout,
        ));
        let shutdown = Arc::new(AtomicBool::new(false));

        let m_arc = membership.clone();
        let stop = shutdown.clone();
        let seeds = config.seeds;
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
                            for k in 0..fanout {
                                let target = &peers[(rr_idx + k) % peers.len()];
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
                                send_ctrl_bytes(&sock, &ping_bytes, seed);
                            }
                        }

                        // Failure detection + SWIM indirect PingReq for newly suspected peers
                        let newly_suspected = m_arc.sweep_timeouts();
                        if !newly_suspected.is_empty() {
                            for susp in newly_suspected {
                                // Direct-probe the newly suspected node immediately.
                                send_ctrl_bytes(&sock, &ping_bytes, susp.control_addr);
                                for helper in m_arc
                                    .alive_peers()
                                    .into_iter()
                                    .filter(|p| p.node_id != susp.node_id)
                                    .take(2)
                                {
                                    let pr = ControlMsg::PingReq {
                                        from_id: me.node_id,
                                        seq: seq_gen.fetch_add(1, Ordering::Relaxed),
                                        target_ctrl_addr: susp.control_addr,
                                    }
                                    .encode();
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

/// Build a bounded member list that fits in a single control datagram, keeping
/// self and Alive members ahead of Suspect/Dead ones when truncation is needed.
fn bounded_members(membership: &MembershipTable) -> Vec<NodeDescriptor> {
    bounded_members_capped(membership, MAX_CONTROL_MEMBERS)
}

fn bounded_members_capped(membership: &MembershipTable, max_members: usize) -> Vec<NodeDescriptor> {
    let self_id = membership.self_descriptor().node_id;
    let mut all = membership.all_members();
    all.sort_by_key(|m| match m.node_id == self_id {
        true => 0u8,
        false if m.status == NodeStatus::Alive => 1,
        false => 2,
    });
    // Conservative header overhead: magic(4)+tag(1)+ids+epoch+member count.
    const HEADER_OVERHEAD: usize = 64;
    let mut out = Vec::new();
    let mut size = HEADER_OVERHEAD;
    for m in all {
        let add = m.encoded_len();
        if out.len() >= max_members.min(MAX_CONTROL_MEMBERS) || size + add > MAX_GOSSIP_PACKET_BYTES
        {
            break;
        }
        size += add;
        out.push(m);
    }
    out
}

fn handle_control_msg(
    sock: &UdpSocket,
    membership: &MembershipTable,
    src: SocketAddr,
    msg: ControlMsg,
    state: &mut GossipState,
) {
    match msg {
        ControlMsg::Ping {
            from_id,
            seq,
            sender_desc,
            ..
        } => {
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
            let now = Instant::now();
            if !state.allow_ping_from(src, now) {
                return;
            }
            if let Some(owner) = membership.member_by_control_addr(src) {
                if owner.node_id != from_id {
                    return;
                }
            }
            membership.merge_member(sender_desc, true);
            membership.mark_heard(from_id);
            let me = membership.self_descriptor();
            let ack = ControlMsg::Ack {
                from_id: me.node_id,
                seq,
                epoch: membership.epoch(),
                members: bounded_members_capped(membership, MAX_ACK_MEMBERS),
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
            // Only accept an Ack from a known member's control endpoint (with a
            // matching identity) or one that answers an outstanding indirect
            // probe relayed for this source/seq. Unauthenticated Acks must not
            // refresh liveness or grow membership state.
            let authenticated = membership
                .member_by_control_addr(src)
                .is_some_and(|m| m.node_id == from_id);
            let pending_key = (src, seq);
            let pending_match = state.pending_pings.contains_key(&pending_key);
            if !authenticated && !pending_match {
                return;
            }
            membership.mark_heard(from_id);
            membership.merge_members(members, Some(from_id));
            // Relay liveness to the requester if this Ack answers an indirect PingReq.
            if let Some((requester, _)) = state.pending_pings.remove(&pending_key) {
                let relay = ControlMsg::Ack {
                    from_id,
                    seq,
                    epoch: membership.epoch(),
                    members: bounded_members_capped(membership, MAX_ACK_MEMBERS),
                }
                .encode();
                send_ctrl_bytes(sock, &relay, requester);
            }
        }
        ControlMsg::PingReq {
            from_id: _,
            seq,
            target_ctrl_addr,
        } => {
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
            if !state.snapshot_rate.allow(Instant::now()) {
                return;
            }
            let resp = ControlMsg::SnapshotResp {
                seq,
                epoch: membership.epoch(),
                members: bounded_members(membership),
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

        let helper_table = MembershipTable::new(
            desc(1, helper_sock.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let target_desc = desc(2, target_sock.local_addr().unwrap());
        helper_table.merge_member(target_desc.clone(), false);

        let mut state = GossipState::new();
        let pr = ControlMsg::PingReq {
            from_id: 3,
            seq: 42,
            target_ctrl_addr: target_sock.local_addr().unwrap(),
        };
        handle_control_msg(
            &helper_sock,
            &helper_table,
            requester.local_addr().unwrap(),
            pr,
            &mut state,
        );

        // Target receives the helper's Ping and replies with an Ack to the helper.
        let mut buf = [0u8; 2048];
        let (n, helper_src) = target_sock.recv_from(&mut buf).unwrap();
        assert_eq!(helper_src, helper_sock.local_addr().unwrap());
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
        assert_eq!(from, target_sock.local_addr().unwrap());
        let ack = ControlMsg::decode(&hbuf[..n]).unwrap();
        handle_control_msg(&helper_sock, &helper_table, from, ack, &mut state);

        // Requester receives the relayed Ack.
        let mut rbuf = [0u8; 2048];
        let (n, from) = requester.recv_from(&mut rbuf).unwrap();
        assert_eq!(from, helper_sock.local_addr().unwrap());
        match ControlMsg::decode(&rbuf[..n]).unwrap() {
            ControlMsg::Ack { from_id, seq, .. } => {
                assert_eq!(from_id, 2);
                assert_eq!(seq, 42);
            }
            _ => panic!("expected relayed Ack"),
        }
        assert!(state.pending_pings.is_empty());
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
            replies <= MAX_SNAPSHOT_RESPONSES_PER_SEC as usize,
            "snapshot amplification not rate-limited: {replies} replies"
        );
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
        let table = MembershipTable::new(
            desc(1, helper.local_addr().unwrap()),
            Duration::from_millis(400),
            Duration::from_millis(900),
        );
        let target_desc = desc(2, target.local_addr().unwrap());
        table.merge_member(target_desc.clone(), false);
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
        handle_control_msg(
            &helper,
            &table,
            "127.0.0.1:50001".parse().unwrap(),
            msg,
            &mut state,
        );
        assert_eq!(state.pending_pings.len(), MAX_PENDING_PINGS);
        let mut buf = [0u8; 1024];
        assert!(
            target.recv_from(&mut buf).is_err(),
            "PingReq at pending cap must not send a probe"
        );
    }
}
