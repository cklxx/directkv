//! Decentralized SWIM Membership Table + Incarnation CRDT + Consistent Hash Ring.

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::time::{Duration, Instant};

use directkv_core::protocol::MAX_SHM_NAME_LEN;
use directkv_core::{ConsistentHashRing, NodeDescriptor, NodeStatus};
use parking_lot::RwLock;

use crate::swim_crdt_verified::{
    directkv_swim_crdt_compute_self_refutation_incarnation, directkv_swim_crdt_decide_known_peer,
    directkv_swim_crdt_decide_unseen_peer, DirectkvSwimCrdtGossipSource,
    DirectkvSwimCrdtMemberStatus, DirectkvSwimCrdtPeerMergeDecision,
};

/// Hard cap on retained membership descriptors (including self). When full,
/// the oldest Dead member is evicted; unverified new IDs are rejected if no
/// dead entry can be reclaimed.
pub const MAX_MEMBERS: usize = 1024;

/// Highest incarnation accepted from any peer or self descriptor. The top two
/// `u64` values are reserved as poison/saturation sentinels so a node can
/// always refute suspicion by incrementing its own incarnation without
/// entering the reserved ceiling.
pub const MAX_VALID_INCARNATION: u64 = u64::MAX - 2;

/// Maximum incarnation leap accepted from indirect (non-direct-contact)
/// gossip relative to the currently known incarnation, so unverified member
/// lists cannot pin a peer at the saturation ceiling.
const MAX_INDIRECT_INCARNATION_JUMP: u64 = 1;

/// Maximum incarnation increase a single indirect (unverified) self-view may
/// apply to our own descriptor. A restarted node still outbids reasonable
/// stale incarnations, while a forged `Suspect@(MAX_VALID - 1)` cannot jump
/// self straight to the saturation ceiling. Direct contact may refute up to
/// the ceiling.
const MAX_INDIRECT_SELF_REFUTATION_JUMP: u64 = 1 << 20;

/// Upper bound on accepting an unseen `node_id` purely from indirect gossip,
/// preventing an attacker from pre-seeding a new identity near the ceiling.
pub const MAX_INITIAL_INDIRECT_INCARNATION: u64 = 1 << 20;

/// Hard cap on retained eviction tombstones so evicted node IDs cannot be
/// re-bound to different endpoints during the dead-retention window.
const MAX_EVICTED_TOMBSTONES: usize = MAX_MEMBERS * 4;

fn member_status_of(status: NodeStatus) -> DirectkvSwimCrdtMemberStatus {
    match status {
        NodeStatus::Alive => DirectkvSwimCrdtMemberStatus::Alive,
        NodeStatus::Suspect => DirectkvSwimCrdtMemberStatus::Suspect,
        NodeStatus::Dead => DirectkvSwimCrdtMemberStatus::Dead,
    }
}

fn gossip_source_of(direct_contact: bool) -> DirectkvSwimCrdtGossipSource {
    if direct_contact {
        DirectkvSwimCrdtGossipSource::Direct
    } else {
        DirectkvSwimCrdtGossipSource::Indirect
    }
}

/// Canonicalize IPv4-mapped IPv6 socket addresses (`::ffff:a.b.c.d`) to plain
/// IPv4 so endpoint ownership/collision checks cannot be bypassed by family
/// aliasing of the same underlying address.
pub fn normalize_addr(addr: SocketAddr) -> SocketAddr {
    match addr {
        SocketAddr::V6(v6) => match v6.ip().to_ipv4_mapped() {
            Some(v4) => SocketAddr::new(IpAddr::V4(v4), v6.port()),
            None => addr,
        },
        SocketAddr::V4(_) => addr,
    }
}

struct TableInner {
    self_id: u32,
    /// True when `self_id` is a synthetic client sentinel that is not a real
    /// cluster member. Capacity accounting excludes it so a full
    /// `MAX_MEMBERS`-node cluster fits alongside the sentinel.
    synthetic_self: bool,
    ring: ConsistentHashRing,
    /// Secondary index mapping each member's `control_addr` to its `node_id`
    /// for O(1) endpoint lookup and address-conflict checks.
    by_ctrl_addr: HashMap<SocketAddr, u32>,
    /// Secondary index mapping each member's `data_addr` to its `node_id`.
    by_data_addr: HashMap<SocketAddr, u32>,
    last_heard: HashMap<u32, Instant>,
    suspect_since: HashMap<u32, Instant>,
    dead_since: HashMap<u32, Instant>,
    /// Bounded eviction tombstones `(node_id -> (last_descriptor, at))` that
    /// block re-admitting an evicted ID at different endpoints during the
    /// dead-retention window. Same-endpoint renewal is allowed.
    evicted: HashMap<u32, (NodeDescriptor, Instant)>,
}

pub struct MembershipTable {
    inner: RwLock<TableInner>,
    suspect_timeout: Duration,
    dead_timeout: Duration,
}

impl MembershipTable {
    pub fn new(
        self_desc: NodeDescriptor,
        suspect_timeout: Duration,
        dead_timeout: Duration,
    ) -> Self {
        Self::new_with_self_mode(self_desc, suspect_timeout, dead_timeout, false)
    }

    /// Create a table whose `self_desc` is a synthetic client sentinel rather
    /// than a real cluster node. The sentinel does not consume one of the
    /// `MAX_MEMBERS` real-member slots, so a 1024-node cluster still fits.
    pub fn new_client_sentinel(
        self_desc: NodeDescriptor,
        suspect_timeout: Duration,
        dead_timeout: Duration,
    ) -> Self {
        Self::new_with_self_mode(self_desc, suspect_timeout, dead_timeout, true)
    }

    fn new_with_self_mode(
        self_desc: NodeDescriptor,
        suspect_timeout: Duration,
        dead_timeout: Duration,
        synthetic_self: bool,
    ) -> Self {
        let self_id = self_desc.node_id;
        let mut self_desc = self_desc;
        self_desc.control_addr = normalize_addr(self_desc.control_addr);
        self_desc.data_addr = normalize_addr(self_desc.data_addr);
        let self_ctrl_addr = self_desc.control_addr;
        let self_data_addr = self_desc.data_addr;
        let mut ring = ConsistentHashRing::new(128);
        ring.upsert_member(self_desc);
        let mut by_ctrl_addr = HashMap::new();
        by_ctrl_addr.insert(self_ctrl_addr, self_id);
        let mut by_data_addr = HashMap::new();
        by_data_addr.insert(self_data_addr, self_id);
        let mut last_heard = HashMap::new();
        last_heard.insert(self_id, Instant::now());
        Self {
            inner: RwLock::new(TableInner {
                self_id,
                synthetic_self,
                ring,
                by_ctrl_addr,
                by_data_addr,
                last_heard,
                suspect_since: HashMap::new(),
                dead_since: HashMap::new(),
                evicted: HashMap::new(),
            }),
            suspect_timeout,
            dead_timeout,
        }
    }

    pub fn self_descriptor(&self) -> NodeDescriptor {
        let g = self.inner.read();
        g.ring.nodes[&g.self_id].clone()
    }

    pub fn self_id(&self) -> u32 {
        self.inner.read().self_id
    }

    /// Whether `node_id` currently has an unexpired eviction tombstone.
    pub fn has_eviction_tombstone(&self, node_id: u32) -> bool {
        let g = self.inner.read();
        g.evicted.get(&node_id).is_some_and(|(_, at)| {
            Instant::now().saturating_duration_since(*at) <= self.dead_timeout
        })
    }

    /// Re-home the synthetic self (client sentinel) entry to a different node
    /// id while preserving all known members. Returns false if `new_id` is
    /// already occupied by another member or has an unexpired eviction
    /// tombstone.
    pub fn rekey_self(&self, new_id: u32) -> bool {
        let mut g = self.inner.write();
        let old_id = g.self_id;
        if old_id == new_id {
            return true;
        }
        if g.ring.nodes.contains_key(&new_id)
            || g.evicted.get(&new_id).is_some_and(|(_, at)| {
                Instant::now().saturating_duration_since(*at) <= self.dead_timeout
            })
        {
            return false;
        }
        let Some(mut me) = g.ring.nodes.remove(&old_id) else {
            return false;
        };
        let ctrl_addr = normalize_addr(me.control_addr);
        let data_addr = normalize_addr(me.data_addr);
        me.node_id = new_id;
        g.ring.nodes.insert(new_id, me);
        g.by_ctrl_addr.insert(ctrl_addr, new_id);
        g.by_data_addr.insert(data_addr, new_id);
        if let Some(t) = g.last_heard.remove(&old_id) {
            g.last_heard.insert(new_id, t);
        }
        if let Some(t) = g.suspect_since.remove(&old_id) {
            g.suspect_since.insert(new_id, t);
        }
        if let Some(t) = g.dead_since.remove(&old_id) {
            g.dead_since.insert(new_id, t);
        }
        g.self_id = new_id;
        bump_epoch_locked(&mut g);
        true
    }

    pub fn ring_snapshot(&self) -> ConsistentHashRing {
        self.inner.read().ring.clone()
    }

    pub fn epoch(&self) -> u64 {
        self.inner.read().ring.epoch
    }

    pub fn alive_peers(&self) -> Vec<NodeDescriptor> {
        let g = self.inner.read();
        g.ring
            .nodes
            .values()
            .filter(|n| n.node_id != g.self_id && n.status == NodeStatus::Alive)
            .cloned()
            .collect()
    }

    /// Number of currently Alive members including self (bounded by
    /// `MAX_MEMBERS + 1`). Used to scale cluster-wide gossip Ack budgets.
    pub fn alive_member_count(&self) -> usize {
        self.inner.read().ring.alive_count()
    }

    /// Look up a currently known member by node identity.
    pub fn member_by_node_id(&self, node_id: u32) -> Option<NodeDescriptor> {
        self.inner.read().ring.nodes.get(&node_id).cloned()
    }

    /// Preflight check for a previously-unknown descriptor before consuming
    /// the global admission budget. Verifies endpoint ownership, table
    /// capacity/reclaimability, and unseen-indirect incarnation bounds,
    /// mirroring the corresponding `merge_one_locked` rejection rules.
    pub fn precheck_new_member(&self, desc: &NodeDescriptor, direct: bool) -> bool {
        if desc.incarnation > MAX_VALID_INCARNATION
            || desc.shm_name.len() > MAX_SHM_NAME_LEN
            || desc.control_addr.port() == 0
            || desc.data_addr.port() == 0
        {
            return false;
        }
        let g = self.inner.read();
        let known = g.ring.nodes.contains_key(&desc.node_id);
        if !known {
            if directkv_swim_crdt_decide_unseen_peer(
                gossip_source_of(direct),
                member_status_of(desc.status),
                desc.incarnation as i64,
                MAX_VALID_INCARNATION as i64,
                MAX_INITIAL_INDIRECT_INCARNATION as i64,
            ) != DirectkvSwimCrdtPeerMergeDecision::AcceptUpdate
            {
                return false;
            }
            if let Some((evicted_desc, at)) = g.evicted.get(&desc.node_id) {
                if Instant::now().saturating_duration_since(*at) <= self.dead_timeout
                    && network_endpoints_differ(evicted_desc, desc)
                {
                    return false;
                }
            }
        }
        let ctrl = normalize_addr(desc.control_addr);
        let data = normalize_addr(desc.data_addr);
        for addr in [ctrl, data] {
            if g.by_ctrl_addr
                .get(&addr)
                .is_some_and(|&id| id != desc.node_id)
                || g.by_data_addr
                    .get(&addr)
                    .is_some_and(|&id| id != desc.node_id)
            {
                return false;
            }
        }
        if known || member_slots_used(&g) < MAX_MEMBERS {
            return true;
        }
        g.ring
            .nodes
            .iter()
            .any(|(&id, n)| id != g.self_id && n.status == NodeStatus::Dead)
    }

    /// Number of new member slots currently admissible: free capacity plus
    /// reclaimable Dead entries.
    pub fn dead_slot_budget(&self) -> usize {
        let g = self.inner.read();
        let used = member_slots_used(&g);
        if used < MAX_MEMBERS {
            return MAX_MEMBERS - used;
        }
        g.ring
            .nodes
            .iter()
            .filter(|(&id, n)| id != g.self_id && n.status == NodeStatus::Dead)
            .count()
    }

    /// Look up a currently known member by its control-plane UDP endpoint in O(1).
    pub fn member_by_control_addr(&self, addr: SocketAddr) -> Option<NodeDescriptor> {
        let g = self.inner.read();
        let &id = g.by_ctrl_addr.get(&normalize_addr(addr))?;
        g.ring.nodes.get(&id).cloned()
    }

    /// Select up to `max_members` descriptors fitting within `max_packet_bytes`
    /// directly in `BTreeMap` (`node_id`) order without cloning or sorting the
    /// full membership table.
    pub(crate) fn select_bounded_members(
        &self,
        max_members: usize,
        max_packet_bytes: usize,
        header_overhead: usize,
        alive_cursor: &mut usize,
        suspect_cursor: &mut usize,
    ) -> Vec<NodeDescriptor> {
        if max_members == 0 {
            return Vec::new();
        }
        let g = self.inner.read();
        let self_id = g.self_id;
        let mut out = Vec::with_capacity(max_members.min(g.ring.nodes.len()));
        let mut size = header_overhead;
        let try_push = |out: &mut Vec<NodeDescriptor>, size: &mut usize, m: &NodeDescriptor| {
            let add = m.encoded_len();
            if out.len() >= max_members || *size + add > max_packet_bytes {
                return false;
            }
            *size += add;
            out.push(m.clone());
            true
        };

        let mut self_present = false;
        let mut self_alive = false;
        if let Some(me) = g.ring.nodes.get(&self_id) {
            self_present = true;
            self_alive = me.status == NodeStatus::Alive;
            if !try_push(&mut out, &mut size, me) {
                return out;
            }
        }

        let alive_count = g.ring.alive_count().saturating_sub(usize::from(self_alive));
        let suspect_count = g
            .ring
            .nodes
            .len()
            .saturating_sub(usize::from(self_present))
            .saturating_sub(alive_count);

        // Priority quota for Suspect/Dead entries, then remaining room with
        // Alive members, both rotated in BTreeMap `node_id` order.
        let suspect_quota = if max_members <= 1 {
            0
        } else {
            (max_members / 2).max(1)
        };
        for (want_alive, count, quota, cursor) in [
            (false, suspect_count, suspect_quota, suspect_cursor),
            (true, alive_count, max_members, alive_cursor),
        ] {
            if count == 0 || quota == 0 || out.len() >= max_members {
                continue;
            }
            let start = *cursor % count;
            let iter = g
                .ring
                .nodes
                .iter()
                .filter(|(&id, m)| id != self_id && (m.status == NodeStatus::Alive) == want_alive)
                .map(|(_, m)| m);
            let mut taken = 0usize;
            for m in iter.clone().skip(start).chain(iter.take(start)) {
                if taken >= quota || out.len() >= max_members {
                    break;
                }
                // Skip oversized entries so they never hide smaller ones.
                if try_push(&mut out, &mut size, m) {
                    taken += 1;
                }
            }
            *cursor = (*cursor + taken) % count;
        }
        out
    }

    /// Merge a remote member descriptor using SWIM incarnation CRDT rules:
    /// - Higher incarnation always wins.
    /// - Equal incarnation: Dead > Suspect > Alive.
    /// - Direct-contact Alive from a restarted node rejoins a Suspect/Dead entry
    ///   at equal incarnation; Alive endpoints cannot be hijacked at equal
    ///   incarnation.
    /// - If someone suspects/kills US, we refute by incrementing our own incarnation!
    ///
    /// Returns true when the descriptor was accepted (timers were refreshed);
    /// false when rejected.
    pub fn merge_member(&self, desc: NodeDescriptor, direct_contact: bool) -> bool {
        self.merge_member_with_policy(desc, direct_contact, false)
    }

    /// Merge a single descriptor with an explicit policy for whether indirect
    /// (non-direct-contact) Alive gossip may revive a Dead member. Server
    /// gossip keeps this false; only the client's SnapshotResp merge path
    /// enables unchanged-endpoint indirect revival.
    pub fn merge_member_with_policy(
        &self,
        desc: NodeDescriptor,
        direct_contact: bool,
        allow_indirect_dead_revive: bool,
    ) -> bool {
        let mut g = self.inner.write();
        let now = Instant::now();
        let mut evicted_in_batch = HashSet::new();
        let cfg = MergeCfg {
            allow_indirect_dead_revive,
            dead_timeout: self.dead_timeout,
        };
        let outcome = merge_one_locked(
            &mut g,
            desc,
            direct_contact,
            now,
            cfg,
            &mut evicted_in_batch,
        );
        if outcome.changed {
            bump_epoch_locked(&mut g);
        }
        outcome.accepted
    }

    /// Merge a batch of descriptors (from an `Ack` or `SnapshotResp`) holding the
    /// table lock once and rebuilding vnodes at most once, avoiding O(members)
    /// vnode-tree rebuild amplification from a single packet.
    ///
    /// `direct_id` is the authenticated sender of the packet; only that member's
    /// descriptor is treated as a direct contact.
    pub fn merge_members<I>(&self, members: I, direct_id: Option<u32>)
    where
        I: IntoIterator<Item = NodeDescriptor>,
    {
        self.merge_members_with_direct(
            members.into_iter().map(|m| {
                let direct = direct_id.is_some_and(|id| id == m.node_id);
                (m, direct)
            }),
            false,
        );
    }

    /// Merge a batch of descriptors with an explicit per-descriptor
    /// `direct_contact` flag. The indirect incarnation jump cap is enforced
    /// against each node's PRE-BATCH incarnation (or its first appearance in
    /// this packet for a new node), including self, so duplicate descriptors
    /// for the same `node_id` in one packet cannot chain multiple jumps.
    ///
    /// `allow_indirect_dead_revive` controls whether unchanged-endpoint
    /// indirect Alive gossip may revive a Dead member (client SnapshotResp
    /// only; server gossip always passes false).
    pub fn merge_members_with_direct<I>(&self, members: I, allow_indirect_dead_revive: bool)
    where
        I: IntoIterator<Item = (NodeDescriptor, bool)>,
    {
        let mut g = self.inner.write();
        let now = Instant::now();
        let self_id = g.self_id;
        let entries: Vec<(NodeDescriptor, bool)> = members.into_iter().collect();
        let mut baseline: HashMap<u32, u64> = HashMap::new();
        for (m, _) in &entries {
            if let Some(cur) = g.ring.nodes.get(&m.node_id) {
                baseline.entry(m.node_id).or_insert(cur.incarnation);
            }
        }
        let self_baseline = baseline.get(&self_id).copied();
        let pre_batch_ids: HashSet<u32> = g.ring.nodes.keys().copied().collect();
        let dead_timeout = self.dead_timeout;
        let mut evicted_in_batch: HashSet<u32> = HashSet::new();
        let mut any_changed = false;
        for (m, direct) in entries {
            if (pre_batch_ids.contains(&m.node_id) && !g.ring.nodes.contains_key(&m.node_id))
                || evicted_in_batch.contains(&m.node_id)
            {
                // A member evicted earlier in this same batch (including one
                // admitted-then-evicted during the batch) must never be
                // re-admitted via the brand-new descriptor path.
                continue;
            }
            let base = *baseline.entry(m.node_id).or_insert(m.incarnation);
            if m.node_id == self_id {
                if !direct && m.incarnation > base.saturating_add(MAX_INDIRECT_SELF_REFUTATION_JUMP)
                {
                    continue;
                }
                // One packet may raise our own incarnation at most once;
                // subsequent self descriptors in the same batch cannot chain
                // additional jumps.
                if self_baseline.is_some_and(|b| {
                    g.ring
                        .nodes
                        .get(&self_id)
                        .is_some_and(|cur| cur.incarnation > b)
                }) {
                    continue;
                }
            } else if !direct && m.incarnation > base.saturating_add(MAX_INDIRECT_INCARNATION_JUMP)
            {
                // Unverified indirect gossip cannot chain jumps within one
                // packet.
                continue;
            }
            let cfg = MergeCfg {
                allow_indirect_dead_revive,
                dead_timeout,
            };
            any_changed |=
                merge_one_locked(&mut g, m, direct, now, cfg, &mut evicted_in_batch).changed;
        }
        if any_changed {
            bump_epoch_locked(&mut g);
        }
    }

    pub fn mark_heard(&self, node_id: u32) {
        let mut g = self.inner.write();
        if node_id == g.self_id {
            return;
        }
        // Never create orphan liveness entries for unknown/membership-less IDs.
        if !g.ring.nodes.contains_key(&node_id) {
            return;
        }
        let now = Instant::now();
        g.last_heard.insert(node_id, now);
        let is_suspect = g
            .ring
            .nodes
            .get(&node_id)
            .is_some_and(|m| m.status == NodeStatus::Suspect);
        if is_suspect {
            // SWIM rule: Suspect > Alive at equal incarnation. Hearing from a
            // suspected node refreshes liveness, but only the target itself may
            // refute with incarnation + 1; never locally resurrect it.
            g.suspect_since.insert(node_id, now);
        } else {
            g.suspect_since.remove(&node_id);
        }
    }

    /// Periodic failure-detector sweep (Alive -> Suspect -> Dead).
    /// Returns list of newly suspected peer descriptors for SWIM indirect `PingReq` probes.
    pub fn sweep_timeouts(&self) -> Vec<NodeDescriptor> {
        let mut g = self.inner.write();
        let now = Instant::now();
        let self_id = g.self_id;
        let mut newly_suspected = Vec::new();
        let mut changed = false;

        let dead_retention = self.dead_timeout;
        let ids: Vec<u32> = g.ring.nodes.keys().copied().collect();
        for id in ids {
            if id == self_id {
                continue;
            }
            // Fail closed when liveness bookkeeping is missing for an Alive
            // member: a missing timestamp must be treated as already expired,
            // never as "heard just now" (which would make the member immortal).
            let last = g.last_heard.get(&id).copied();
            let cur_status = g.ring.nodes[&id].status;

            if cur_status == NodeStatus::Alive
                && last.is_none_or(|t| now.duration_since(t) > self.suspect_timeout)
            {
                if let Some(m) = g.ring.nodes.get_mut(&id) {
                    m.status = NodeStatus::Suspect;
                    newly_suspected.push(m.clone());
                }
                g.suspect_since.insert(id, now);
                changed = true;
            } else if cur_status == NodeStatus::Suspect {
                let s_since = g.suspect_since.get(&id).copied().or(last);
                if s_since.is_none_or(|t| now.duration_since(t) > self.dead_timeout) {
                    if let Some(m) = g.ring.nodes.get_mut(&id) {
                        m.status = NodeStatus::Dead;
                    }
                    g.dead_since.insert(id, now);
                    changed = true;
                }
            } else if cur_status == NodeStatus::Dead {
                let dead_at = g
                    .dead_since
                    .get(&id)
                    .copied()
                    .or_else(|| g.suspect_since.get(&id).copied())
                    .or_else(|| g.last_heard.get(&id).copied());
                if dead_at.is_none_or(|t| now.duration_since(t) > dead_retention) {
                    if let Some(desc) = g.ring.nodes.get(&id).cloned() {
                        remember_evicted_locked(&mut g, desc, now, dead_retention);
                    }
                    remove_member_locked(&mut g, id);
                    changed = true;
                }
            }
        }

        // Drop any orphan liveness bookkeeping that no longer maps to a ring
        // member (e.g. legacy or evicted entries).
        {
            let nodes: HashSet<u32> = g.ring.nodes.keys().copied().collect();
            g.last_heard.retain(|id, _| nodes.contains(id));
            g.suspect_since.retain(|id, _| nodes.contains(id));
            g.dead_since.retain(|id, _| nodes.contains(id));
        }
        g.evicted
            .retain(|_, (_, at)| now.saturating_duration_since(*at) <= dead_retention);

        if changed {
            bump_epoch_locked(&mut g);
        }
        newly_suspected
    }

    #[cfg(test)]
    pub(crate) fn last_heard_len(&self) -> usize {
        self.inner.read().last_heard.len()
    }

    #[cfg(test)]
    pub(crate) fn last_heard_contains(&self, node_id: u32) -> bool {
        self.inner.read().last_heard.contains_key(&node_id)
    }

    #[cfg(test)]
    pub(crate) fn last_heard_at(&self, node_id: u32) -> Option<Instant> {
        self.inner.read().last_heard.get(&node_id).copied()
    }

    #[cfg(test)]
    pub(crate) fn set_last_heard(&self, node_id: u32, at: Instant) {
        self.inner.write().last_heard.insert(node_id, at);
    }

    /// Test-only local failure-detector transition to Dead (mirrors what
    /// `sweep_timeouts` does) since wire descriptors may no longer declare a
    /// member Dead.
    #[cfg(test)]
    pub(crate) fn mark_dead_for_test(&self, node_id: u32, incarnation: Option<u64>) -> bool {
        let mut g = self.inner.write();
        let Some(m) = g.ring.nodes.get_mut(&node_id) else {
            return false;
        };
        if let Some(inc) = incarnation {
            m.incarnation = inc;
        }
        m.status = NodeStatus::Dead;
        g.suspect_since.remove(&node_id);
        g.dead_since.insert(node_id, Instant::now());
        bump_epoch_locked(&mut g);
        true
    }
}

fn bump_epoch_locked(g: &mut TableInner) {
    g.ring.epoch = g.ring.epoch.wrapping_add(1);
    g.ring.rebuild_vnodes();
}

fn remove_member_locked(g: &mut TableInner, id: u32) {
    if let Some(removed) = g.ring.nodes.remove(&id) {
        let ctrl = normalize_addr(removed.control_addr);
        let data = normalize_addr(removed.data_addr);
        if g.by_ctrl_addr.get(&ctrl) == Some(&id) {
            g.by_ctrl_addr.remove(&ctrl);
        }
        if g.by_data_addr.get(&data) == Some(&id) {
            g.by_data_addr.remove(&data);
        }
    }
    g.last_heard.remove(&id);
    g.suspect_since.remove(&id);
    g.dead_since.remove(&id);
}

fn remember_evicted_locked(
    g: &mut TableInner,
    desc: NodeDescriptor,
    now: Instant,
    dead_timeout: Duration,
) {
    g.evicted
        .retain(|_, (_, at)| now.saturating_duration_since(*at) <= dead_timeout);
    if g.evicted.len() >= MAX_EVICTED_TOMBSTONES {
        if let Some(oldest) = g
            .evicted
            .iter()
            .min_by_key(|(&id, (_, at))| (*at, id))
            .map(|(&id, _)| id)
        {
            g.evicted.remove(&oldest);
        }
    }
    g.evicted.insert(desc.node_id, (desc, now));
}

fn try_evict_oldest_locked(
    g: &mut TableInner,
    now: Instant,
    dead_timeout: Duration,
) -> Option<u32> {
    let self_id = g.self_id;
    let victim = g
        .ring
        .nodes
        .iter()
        .filter(|(&id, n)| id != self_id && n.status == NodeStatus::Dead)
        .map(|(&id, _)| {
            let since = g
                .dead_since
                .get(&id)
                .copied()
                .or_else(|| g.suspect_since.get(&id).copied())
                .or_else(|| g.last_heard.get(&id).copied())
                .unwrap_or_else(Instant::now);
            (since, id)
        })
        .min_by_key(|&(since, id)| (since, id))
        .map(|(_, id)| id);
    let id = victim?;
    if let Some(desc) = g.ring.nodes.get(&id).cloned() {
        remember_evicted_locked(g, desc, now, dead_timeout);
    }
    remove_member_locked(g, id);
    Some(id)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MergeOutcome {
    accepted: bool,
    changed: bool,
}

impl MergeOutcome {
    const REJECTED: Self = Self {
        accepted: false,
        changed: false,
    };
}

/// True when the normalized control/data network endpoints differ. Volatile
/// endpoint metadata (`arena_id`, `shm_name`, `rkey`, geometry) is excluded:
/// a legitimately restarted node gets fresh volatile metadata while reusing
/// its configured `(control_addr, data_addr)`, which must not be mistaken for
/// an endpoint hijack against an eviction tombstone.
fn network_endpoints_differ(a: &NodeDescriptor, b: &NodeDescriptor) -> bool {
    normalize_addr(a.control_addr) != normalize_addr(b.control_addr)
        || normalize_addr(a.data_addr) != normalize_addr(b.data_addr)
}

fn endpoint_fields_differ(a: &NodeDescriptor, b: &NodeDescriptor) -> bool {
    a.control_addr != b.control_addr
        || a.data_addr != b.data_addr
        || a.arena_id != b.arena_id
        || a.shm_name != b.shm_name
        || a.rkey != b.rkey
        || a.arena_len != b.arena_len
        || a.num_slots != b.num_slots
        || a.slot_stride != b.slot_stride
        || a.numa_node != b.numa_node
}

/// Identity endpoint fields that must match before indirect Alive gossip may
/// revive a Dead member. All endpoint/RDMA/SHM/geometry fields must be
/// identical, reusing the same comparison as live endpoint-hijack checks.
fn revive_endpoint_matches(cur: &NodeDescriptor, desc: &NodeDescriptor) -> bool {
    !endpoint_fields_differ(cur, desc)
}

/// Number of real cluster members currently occupying table slots. A
/// synthetic client sentinel does not count against `MAX_MEMBERS`.
fn member_slots_used(g: &TableInner) -> usize {
    if g.synthetic_self {
        g.ring.nodes.len().saturating_sub(1)
    } else {
        g.ring.nodes.len()
    }
}

/// Merge one descriptor into the table.
#[derive(Clone, Copy)]
struct MergeCfg {
    allow_indirect_dead_revive: bool,
    dead_timeout: Duration,
}

fn merge_one_locked(
    g: &mut TableInner,
    mut desc: NodeDescriptor,
    direct_contact: bool,
    now: Instant,
    cfg: MergeCfg,
    evicted_in_batch: &mut HashSet<u32>,
) -> MergeOutcome {
    let allow_indirect_dead_revive = cfg.allow_indirect_dead_revive;
    let dead_timeout = cfg.dead_timeout;
    if desc.shm_name.len() > MAX_SHM_NAME_LEN {
        return MergeOutcome::REJECTED;
    }
    if desc.control_addr.port() == 0 || desc.data_addr.port() == 0 {
        // A zero port is never a valid endpoint: reject for all descriptors
        // (new, existing, or self) so direct Ping/Ack cannot poison the
        // address indexes with port-0 entries.
        return MergeOutcome::REJECTED;
    }
    desc.control_addr = normalize_addr(desc.control_addr);
    desc.data_addr = normalize_addr(desc.data_addr);
    let self_id = g.self_id;
    if desc.node_id == self_id {
        let Some(me) = g.ring.nodes.get_mut(&self_id) else {
            return MergeOutcome::REJECTED;
        };
        // The Cairn kernel treats Alive at `<= self_incarnation` as unchanged;
        // equal-incarnation Alive endpoint drift requires the same bounded
        // refutation step as a suspicion at that incarnation.
        let self_endpoint_differs = endpoint_fields_differ(me, &desc);
        let incoming_status = match desc.status {
            NodeStatus::Alive if desc.incarnation == me.incarnation && self_endpoint_differs => {
                DirectkvSwimCrdtMemberStatus::Suspect
            }
            status => member_status_of(status),
        };
        let new_inc = directkv_swim_crdt_compute_self_refutation_incarnation(
            gossip_source_of(direct_contact),
            me.incarnation as i64,
            incoming_status,
            desc.incarnation as i64,
            MAX_VALID_INCARNATION as i64,
            MAX_INDIRECT_SELF_REFUTATION_JUMP as i64,
        ) as u64;
        if new_inc > me.incarnation {
            // A restarted node must be able to refute a peer's stale high
            // incarnation or endpoint for us; the verified kernel bounds the
            // jump and never steps into the reserved ceiling.
            me.incarnation = new_inc;
            me.status = NodeStatus::Alive;
            return MergeOutcome {
                accepted: true,
                changed: true,
            };
        }
        return MergeOutcome::REJECTED;
    }

    let prev = g.ring.nodes.get(&desc.node_id).cloned();
    let source = gossip_source_of(direct_contact);
    let incoming_status = member_status_of(desc.status);
    let decision = match &prev {
        None => directkv_swim_crdt_decide_unseen_peer(
            source,
            incoming_status,
            desc.incarnation as i64,
            MAX_VALID_INCARNATION as i64,
            MAX_INITIAL_INDIRECT_INCARNATION as i64,
        ),
        Some(cur) => directkv_swim_crdt_decide_known_peer(
            source,
            member_status_of(cur.status),
            cur.incarnation as i64,
            incoming_status,
            desc.incarnation as i64,
            MAX_VALID_INCARNATION as i64,
            MAX_INDIRECT_INCARNATION_JUMP as i64,
        ),
    };
    if !matches!(
        decision,
        DirectkvSwimCrdtPeerMergeDecision::AcceptUpdate
            | DirectkvSwimCrdtPeerMergeDecision::KeepExisting
    ) {
        return MergeOutcome::REJECTED;
    }
    if prev.is_none() {
        if !g.evicted.is_empty() {
            g.evicted
                .retain(|_, (_, at)| now.saturating_duration_since(*at) <= dead_timeout);
        }
        if let Some((evicted_desc, at)) = g.evicted.get(&desc.node_id) {
            if now.saturating_duration_since(*at) <= dead_timeout
                && network_endpoints_differ(evicted_desc, &desc)
            {
                // An evicted ID may only rejoin at its last known endpoints
                // during the tombstone window; endpoint changes are rejected
                // regardless of direct contact to block ID hijacking.
                return MergeOutcome::REJECTED;
            }
        }
    }
    for addr in [desc.control_addr, desc.data_addr] {
        if g.by_ctrl_addr
            .get(&addr)
            .is_some_and(|&owner_id| owner_id != desc.node_id)
            || g.by_data_addr
                .get(&addr)
                .is_some_and(|&owner_id| owner_id != desc.node_id)
        {
            // Control/data endpoints are one shared namespace: no node (via
            // direct OR indirect contact, at any status/incarnation) may take
            // an endpoint already owned by another node_id.
            return MergeOutcome::REJECTED;
        }
    }
    if prev.is_none() && member_slots_used(g) >= MAX_MEMBERS {
        // Bounded table: only Dead entries are reclaimable here so an
        // unauthenticated raw Ping can never evict a legitimate Suspect.
        let Some(evicted_id) = try_evict_oldest_locked(g, now, dead_timeout) else {
            return MergeOutcome::REJECTED;
        };
        evicted_in_batch.insert(evicted_id);
    }
    let endpoint_changed = prev
        .as_ref()
        .is_some_and(|cur| endpoint_fields_differ(cur, &desc));
    let revive_dead = allow_indirect_dead_revive
        && prev.as_ref().is_some_and(|cur| {
            cur.status == NodeStatus::Dead
                && desc.status == NodeStatus::Alive
                && desc.incarnation >= cur.incarnation
                && revive_endpoint_matches(cur, &desc)
        });
    if !direct_contact {
        if let Some(cur) = &prev {
            // Unverified gossip (indirect Ack/Snapshot member lists) may only
            // propagate status for an existing member with identical
            // endpoint/RDMA/SHM metadata. Rejecting ANY endpoint-field
            // mutation (even for Dead entries or higher incarnations) blocks
            // the two-descriptor Dead-then-Alive endpoint hijack as well as
            // silent data_addr/shm_name rewrites. Only direct contact (or the
            // node's own live report) may move or refresh member metadata,
            // except unchanged-endpoint Alive reviving a Dead member.
            if endpoint_changed && !revive_dead {
                return MergeOutcome::REJECTED;
            }
            if cur.status == NodeStatus::Dead && desc.status != NodeStatus::Dead && !revive_dead {
                // Indirect gossip may revive a Dead member only via Alive with
                // an unchanged endpoint and incarnation >= current (e.g. a
                // restarted node rejoining); it must never transition Dead to
                // Suspect or take over the identity with a fresh endpoint.
                return MergeOutcome::REJECTED;
            }
        }
    }
    let accept = match &prev {
        None => decision == DirectkvSwimCrdtPeerMergeDecision::AcceptUpdate,
        Some(cur) => {
            let allowed = decision == DirectkvSwimCrdtPeerMergeDecision::AcceptUpdate
                || (decision == DirectkvSwimCrdtPeerMergeDecision::KeepExisting && revive_dead);
            if !allowed {
                false
            } else if desc.incarnation == cur.incarnation
                && endpoint_changed
                && cur.status == NodeStatus::Alive
            {
                // Existing live node: reject equal-incarnation endpoint hijack
                // from a fresh socket.
                false
            } else {
                true
            }
        }
    };
    if !accept {
        return MergeOutcome::REJECTED;
    }

    if prev.is_none() {
        // Same-endpoint rejoin clears any eviction tombstone for this ID.
        g.evicted.remove(&desc.node_id);
        // Every newly admitted member - regardless of the initial status - gets
        // a bootstrap liveness timestamp so a later indirect Alive transition
        // cannot leave an Alive member with no last_heard entry (which would
        // previously be treated as freshly heard forever).
        g.last_heard.insert(desc.node_id, now);
    }
    if desc.status == NodeStatus::Alive {
        if direct_contact {
            // Only direct contact (or an explicit `mark_heard`/Ping/Ack from
            // this node) may refresh liveness after admission.
            g.last_heard.insert(desc.node_id, now);
        }
        // Indirect Alive for ANY existing member (including Suspect -> Alive
        // at any incarnation and Dead -> Alive revival) must NEVER insert or
        // refresh last_heard, otherwise repeated +1 indirect Alive
        // gossip/snapshots can defeat sweep_timeouts forever.
        g.suspect_since.remove(&desc.node_id);
        g.dead_since.remove(&desc.node_id);
    } else {
        // Wire Dead descriptors are rejected above; only Suspect reaches here.
        g.suspect_since.entry(desc.node_id).or_insert(now);
        g.dead_since.remove(&desc.node_id);
    }

    let changed = prev.as_ref().is_none_or(|cur| cur != &desc);
    if changed {
        if let Some(cur) = &prev {
            let cur_ctrl = normalize_addr(cur.control_addr);
            let cur_data = normalize_addr(cur.data_addr);
            if cur_ctrl != desc.control_addr && g.by_ctrl_addr.get(&cur_ctrl) == Some(&desc.node_id)
            {
                g.by_ctrl_addr.remove(&cur_ctrl);
            }
            if cur_data != desc.data_addr && g.by_data_addr.get(&cur_data) == Some(&desc.node_id) {
                g.by_data_addr.remove(&cur_data);
            }
        }
        g.by_ctrl_addr.insert(desc.control_addr, desc.node_id);
        g.by_data_addr.insert(desc.data_addr, desc.node_id);
        g.ring.nodes.insert(desc.node_id, desc);
    }
    MergeOutcome {
        accepted: true,
        changed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swim_crdt_verified::{
        directkv_swim_crdt_compute_self_refutation_incarnation,
        directkv_swim_crdt_decide_known_peer, directkv_swim_crdt_decide_unseen_peer,
    };

    fn desc(node_id: u32, incarnation: u64, status: NodeStatus) -> NodeDescriptor {
        NodeDescriptor {
            node_id,
            arena_id: node_id as u64,
            incarnation,
            status,
            control_addr: format!("127.0.0.1:{}", 17000 + node_id).parse().unwrap(),
            data_addr: format!("127.0.0.1:{}", 33000 + node_id).parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: 4096,
            num_slots: 4,
            slot_stride: 1024,
            shm_name: String::new(),
        }
    }

    fn table() -> MembershipTable {
        MembershipTable::new(
            desc(1, 1, NodeStatus::Alive),
            Duration::from_millis(400),
            Duration::from_millis(1000),
        )
    }

    #[test]
    fn self_incarnation_ignores_u64_max_suspicion() {
        let t = table();
        t.merge_member(desc(1, u64::MAX, NodeStatus::Suspect), false);
        let me = t.self_descriptor();
        assert_eq!(me.status, NodeStatus::Alive);
        assert_eq!(
            me.incarnation, 1,
            "u64::MAX suspicion must be ignored, never wrapped/bumped"
        );
    }

    #[test]
    fn self_refutes_only_suspicion_at_or_above_own_incarnation() {
        let t = table();
        // Stale suspicion below our incarnation is ignored.
        t.merge_member(desc(1, 0, NodeStatus::Suspect), false);
        assert_eq!(t.self_descriptor().incarnation, 1);
        // Fresh suspicion at our incarnation bumps by one.
        t.merge_member(desc(1, 1, NodeStatus::Suspect), false);
        let me = t.self_descriptor();
        assert_eq!(me.status, NodeStatus::Alive);
        assert_eq!(me.incarnation, 2);
    }

    #[test]
    fn restarted_node_outbids_stale_alive_incarnation() {
        let t = table();
        // Restarted node starts at incarnation 1, but peers still remember it at 2.
        t.merge_member(desc(1, 2, NodeStatus::Alive), false);
        let me = t.self_descriptor();
        assert_eq!(me.status, NodeStatus::Alive);
        assert_eq!(
            me.incarnation, 3,
            "restarted node must bump past peers' stale Alive descriptor"
        );
        // Equal/lower Alive descriptors never bump us.
        t.merge_member(desc(1, 3, NodeStatus::Alive), false);
        assert_eq!(t.self_descriptor().incarnation, 3);
        t.merge_member(desc(1, 2, NodeStatus::Alive), false);
        assert_eq!(t.self_descriptor().incarnation, 3);
    }

    #[test]
    fn mark_heard_does_not_resurrect_suspect_at_equal_incarnation() {
        let t = table();
        t.merge_member(desc(2, 1, NodeStatus::Alive), true);
        t.merge_member(desc(2, 1, NodeStatus::Suspect), false);
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Suspect
        );

        t.mark_heard(2);
        let snap = t.ring_snapshot();
        let peer = snap.get_node(2).unwrap();
        assert_eq!(peer.status, NodeStatus::Suspect);
        assert_eq!(peer.incarnation, 1);
    }

    #[test]
    fn higher_incarnation_alive_refutation_clears_suspect_without_refreshing_last_heard() {
        let t = table();
        t.merge_member(desc(2, 1, NodeStatus::Suspect), false);
        let stale = Instant::now()
            .checked_sub(Duration::from_secs(60))
            .unwrap_or_else(|| Instant::now() - Duration::from_millis(10));
        {
            let mut g = t.inner.write();
            g.last_heard.insert(2, stale);
            g.suspect_since
                .insert(2, Instant::now() - Duration::from_millis(500));
        }

        t.merge_member(desc(2, 2, NodeStatus::Alive), false);

        let snap = t.ring_snapshot();
        let peer = snap.get_node(2).unwrap();
        assert_eq!(peer.status, NodeStatus::Alive);
        assert_eq!(peer.incarnation, 2);
        let g = t.inner.read();
        assert_eq!(
            g.last_heard.get(&2).copied(),
            Some(stale),
            "indirect Suspect -> Alive@+1 must never refresh last_heard"
        );
        assert!(
            !g.suspect_since.contains_key(&2),
            "suspect_since must be cleared on refutation"
        );
    }

    #[test]
    fn indirect_suspect_to_alive_plus_one_never_refreshes_last_heard() {
        let t = MembershipTable::new(
            desc(1, 1, NodeStatus::Alive),
            Duration::from_millis(20),
            Duration::from_millis(60),
        );
        assert!(t.merge_member(desc(2, 1, NodeStatus::Alive), true));
        let stale = Instant::now() - Duration::from_secs(5);
        t.set_last_heard(2, stale);
        // Locally suspect the peer, then feed repeated indirect Alive@+1
        // gossip; liveness must stay stale so sweep_timeouts still expires it.
        t.merge_member(desc(2, 1, NodeStatus::Suspect), false);
        for inc in 2..=4u64 {
            let mut alive = desc(2, inc, NodeStatus::Alive);
            alive.incarnation = inc;
            assert!(t.merge_member(alive, false));
            assert_eq!(
                t.last_heard_at(2),
                Some(stale),
                "indirect Suspect -> Alive@{inc} must not refresh last_heard"
            );
        }
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Alive
        );
        // A subsequent sweep still re-suspects the peer from its old liveness.
        t.sweep_timeouts();
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Suspect,
            "old last_heard must still drive failure detection after indirect revivals"
        );
    }

    #[test]
    fn batch_merge_rebuilds_ring_once() {
        let t = table();
        let epoch_before = t.epoch();
        t.merge_members(
            vec![
                desc(2, 1, NodeStatus::Alive),
                desc(3, 1, NodeStatus::Alive),
                desc(4, 1, NodeStatus::Alive),
            ],
            None,
        );
        assert_eq!(t.ring_snapshot().alive_count(), 4);
        assert_eq!(
            t.epoch(),
            epoch_before.wrapping_add(1),
            "batching descriptors must bump/rebuild once, not per member"
        );
    }

    #[test]
    fn membership_table_is_bounded_and_rejects_unverified_overflow() {
        let t = table();
        let descs: Vec<NodeDescriptor> = (2..=(MAX_MEMBERS as u32 + 100))
            .map(|id| desc(id, 1, NodeStatus::Alive))
            .collect();
        t.merge_members(descs, None);
        assert_eq!(
            t.ring_snapshot().nodes.len(),
            MAX_MEMBERS,
            "unverified descriptors must not grow past MAX_MEMBERS"
        );
        let extra_id = MAX_MEMBERS as u32 + 500;
        t.merge_member(desc(extra_id, 1, NodeStatus::Alive), false);
        assert!(t.ring_snapshot().get_node(extra_id).is_none());
        assert_eq!(t.ring_snapshot().nodes.len(), MAX_MEMBERS);

        // Mark one existing member Dead; a new descriptor must evict the
        // oldest Dead entry and take its slot.
        let dead_id = 2u32;
        assert!(t.mark_dead_for_test(dead_id, Some(2)));
        assert_eq!(
            t.ring_snapshot().get_node(dead_id).unwrap().status,
            NodeStatus::Dead
        );
        t.merge_member(desc(extra_id, 1, NodeStatus::Alive), false);
        let snap = t.ring_snapshot();
        assert!(
            snap.get_node(dead_id).is_none(),
            "oldest Dead must be evicted"
        );
        assert!(snap.get_node(extra_id).is_some());
        assert_eq!(snap.nodes.len(), MAX_MEMBERS);
    }

    #[test]
    fn mark_heard_unknown_node_does_not_create_orphan_state() {
        let t = table();
        t.mark_heard(4242);
        assert!(!t.last_heard_contains(4242));
        assert_eq!(t.last_heard_len(), 1, "only self should be tracked");
    }

    #[test]
    fn sweep_prunes_orphan_liveness_maps() {
        let t = MembershipTable::new(
            desc(1, 1, NodeStatus::Alive),
            Duration::from_millis(20),
            Duration::from_millis(50),
        );
        {
            let mut g = t.inner.write();
            g.last_heard.insert(77, Instant::now());
            g.suspect_since.insert(77, Instant::now());
            g.dead_since.insert(77, Instant::now());
        }
        t.sweep_timeouts();
        let g = t.inner.read();
        assert!(!g.last_heard.contains_key(&77));
        assert!(!g.suspect_since.contains_key(&77));
        assert!(!g.dead_since.contains_key(&77));
    }

    #[test]
    fn one_control_addr_cannot_admit_multiple_node_ids() {
        let t = table();
        let shared: SocketAddr = "127.0.0.1:23456".parse().unwrap();
        for id in 2..=50u32 {
            let mut d = desc(id, 1, NodeStatus::Alive);
            d.control_addr = shared;
            t.merge_member(d, false);
        }
        let snap = t.ring_snapshot();
        assert_eq!(snap.nodes.len(), 2, "only self + one identity per addr");
        assert!(snap.get_node(2).is_some());
        for id in 3..=50u32 {
            assert!(snap.get_node(id).is_none());
        }
    }

    #[test]
    fn sweep_prunes_long_dead_entries_from_all_maps() {
        let t = MembershipTable::new(
            desc(1, 1, NodeStatus::Alive),
            Duration::from_millis(20),
            Duration::from_millis(50),
        );
        t.merge_member(desc(2, 1, NodeStatus::Alive), false);
        assert!(t.mark_dead_for_test(2, Some(2)));
        {
            let mut g = t.inner.write();
            let old = Instant::now() - Duration::from_secs(5);
            g.dead_since.insert(2, old);
            g.last_heard.insert(2, old);
            g.suspect_since.insert(2, old);
        }
        t.sweep_timeouts();
        assert!(t.ring_snapshot().get_node(2).is_none());
        let g = t.inner.read();
        assert!(!g.last_heard.contains_key(&2));
        assert!(!g.suspect_since.contains_key(&2));
        assert!(!g.dead_since.contains_key(&2));
    }

    #[test]
    fn duplicate_control_addr_is_rejected_for_existing_node_ids_too() {
        let t = table();
        let addr_a: SocketAddr = "127.0.0.1:24001".parse().unwrap();
        let addr_b: SocketAddr = "127.0.0.1:24002".parse().unwrap();
        let mut node2 = desc(2, 1, NodeStatus::Alive);
        node2.control_addr = addr_a;
        let mut node3 = desc(3, 1, NodeStatus::Alive);
        node3.control_addr = addr_b;
        assert!(t.merge_member(node2.clone(), false));
        assert!(t.merge_member(node3, false));
        assert_eq!(t.ring_snapshot().get_node(2).unwrap().control_addr, addr_a);
        assert_eq!(t.ring_snapshot().get_node(3).unwrap().control_addr, addr_b);

        // Existing node2 cannot take node3's control_addr even at higher incarnation.
        let mut hijack = node2;
        hijack.incarnation = 5;
        hijack.control_addr = addr_b;
        assert!(
            !t.merge_member(hijack, true),
            "existing node_id must not steal another member's control_addr"
        );
        let snap = t.ring_snapshot();
        assert_eq!(snap.get_node(2).unwrap().control_addr, addr_a);
        assert_eq!(snap.get_node(2).unwrap().incarnation, 1);
        assert_eq!(snap.get_node(3).unwrap().control_addr, addr_b);
    }

    #[test]
    fn alive_node_endpoint_hijack_at_equal_incarnation_is_rejected_without_timer_refresh() {
        let t = table();
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        let stale = Instant::now() - Duration::from_secs(30);
        t.set_last_heard(2, stale);

        let mut hijacked = original.clone();
        hijacked.control_addr = "127.0.0.1:25001".parse().unwrap();
        hijacked.data_addr = "127.0.0.1:26001".parse().unwrap();
        hijacked.arena_id = 999;
        hijacked.shm_name = "/hijacked".into();
        assert!(
            !t.merge_member(hijacked.clone(), true),
            "equal-incarnation endpoint change of an Alive node must be rejected"
        );
        let snap = t.ring_snapshot();
        let kept = snap.get_node(2).unwrap();
        assert_eq!(kept.control_addr, original.control_addr);
        assert_eq!(kept.data_addr, original.data_addr);
        assert_eq!(kept.arena_id, original.arena_id);
        assert_eq!(kept.shm_name, original.shm_name);
        assert_eq!(
            t.last_heard_at(2),
            Some(stale),
            "rejected descriptor must not refresh liveness timers"
        );

        // Strictly higher incarnation may legitimately move the endpoint.
        hijacked.incarnation = 2;
        assert!(t.merge_member(hijacked.clone(), true));
        let snap = t.ring_snapshot();
        let moved = snap.get_node(2).unwrap();
        assert_eq!(moved.control_addr, hijacked.control_addr);
        assert_eq!(moved.incarnation, 2);
        assert_eq!(moved.arena_id, 999);
    }

    #[test]
    fn restarted_node_rejoins_from_suspect_and_dead_at_equal_incarnation() {
        for status in [NodeStatus::Suspect, NodeStatus::Dead] {
            let t = table();
            let mut stale = desc(2, 1, NodeStatus::Alive);
            assert!(t.merge_member(stale.clone(), true));
            if status == NodeStatus::Dead {
                assert!(t.mark_dead_for_test(2, Some(1)));
            } else {
                stale.status = status;
                assert!(t.merge_member(stale.clone(), true));
            }
            assert_eq!(t.ring_snapshot().get_node(2).unwrap().status, status);
            assert_eq!(
                t.ring_snapshot().get_node(2).unwrap().control_addr,
                stale.control_addr
            );

            let mut restarted = desc(2, 1, NodeStatus::Alive);
            restarted.control_addr = "127.0.0.1:27001".parse().unwrap();
            restarted.data_addr = "127.0.0.1:28001".parse().unwrap();
            assert!(
                t.merge_member(restarted.clone(), true),
                "direct-contact Alive must rejoin a {status:?} entry at equal incarnation"
            );
            let snap = t.ring_snapshot();
            let cur = snap.get_node(2).unwrap();
            assert_eq!(cur.status, NodeStatus::Alive);
            assert_eq!(cur.control_addr, restarted.control_addr);
            let g = t.inner.read();
            assert!(!g.suspect_since.contains_key(&2));
            assert!(!g.dead_since.contains_key(&2));
        }
    }

    #[test]
    fn self_bumps_incarnation_when_peer_reports_equal_inc_stale_endpoint() {
        let t = table();
        let mut stale_self = desc(1, 1, NodeStatus::Alive);
        stale_self.control_addr = "127.0.0.1:29999".parse().unwrap();
        assert!(t.merge_member(stale_self, false));
        let me = t.self_descriptor();
        assert_eq!(me.incarnation, 2);
        assert_eq!(me.status, NodeStatus::Alive);
    }

    #[test]
    fn merge_rejects_u64_max_incarnation_for_peer_and_existing_member() {
        let t = table();
        assert!(!t.merge_member(desc(2, u64::MAX, NodeStatus::Alive), true));
        assert!(t.ring_snapshot().get_node(2).is_none());

        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        let mut poisoned = original.clone();
        poisoned.incarnation = u64::MAX;
        poisoned.data_addr = "127.0.0.1:49999".parse().unwrap();
        poisoned.rkey = 0xDEAD_BEEF;
        assert!(!t.merge_member(poisoned, true));
        let snap = t.ring_snapshot();
        let kept = snap.get_node(2).unwrap();
        assert_eq!(kept.incarnation, 1);
        assert_eq!(kept.data_addr, original.data_addr);
        assert_eq!(kept.rkey, original.rkey);
    }

    #[test]
    fn endpoint_fields_differ_covers_all_rdma_and_geometry_fields() {
        type FieldMutation = (&'static str, fn(&mut NodeDescriptor));
        let fields: Vec<FieldMutation> = vec![
            ("control_addr", |d| {
                d.control_addr = "127.0.0.1:49001".parse().unwrap()
            }),
            ("data_addr", |d| {
                d.data_addr = "127.0.0.1:49002".parse().unwrap()
            }),
            ("arena_id", |d| d.arena_id = 99),
            ("shm_name", |d| d.shm_name = "/evil".into()),
            ("rkey", |d| d.rkey = 0x1234),
            ("arena_len", |d| d.arena_len = 1 << 20),
            ("num_slots", |d| d.num_slots = 32),
            ("slot_stride", |d| d.slot_stride = 8192),
            ("numa_node", |d| d.numa_node = 7),
        ];
        for (name, mutate) in fields {
            let t = table();
            let original = desc(2, 1, NodeStatus::Alive);
            assert!(t.merge_member(original.clone(), true));
            let mut changed = original.clone();
            mutate(&mut changed);
            assert!(
                !t.merge_member(changed.clone(), true),
                "equal-incarnation {name} change must be rejected"
            );
            let snap = t.ring_snapshot();
            let kept = snap.get_node(2).unwrap();
            assert_eq!(kept, &original, "{name} change mutated live member");
            // Unverified (indirect) gossip must never mutate ANY endpoint or
            // RDMA/SHM metadata field of an existing member, even at a higher
            // (but within the indirect jump cap) incarnation.
            changed.incarnation = 2;
            assert!(
                !t.merge_member(changed.clone(), false),
                "unverified {name} change at higher incarnation must be rejected"
            );
            assert_eq!(
                t.ring_snapshot().get_node(2).unwrap(),
                &original,
                "unverified {name} change mutated existing member"
            );
            // Direct contact at a strictly higher incarnation may legitimately
            // move/refresh the metadata (e.g. restarted node).
            assert!(t.merge_member(changed.clone(), true));
            let snap = t.ring_snapshot();
            let moved = snap.get_node(2).unwrap();
            assert_eq!(moved.incarnation, 2);
            if name == "control_addr" {
                assert_eq!(moved.control_addr, changed.control_addr);
            }
        }
    }

    #[test]
    fn unauthenticated_two_descriptor_ack_hijack_cannot_take_over_dead_victim() {
        let t = table();
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        let mut victim_dead = original.clone();
        victim_dead.status = NodeStatus::Dead;
        let mut victim_alive_attacker = original.clone();
        victim_alive_attacker.status = NodeStatus::Alive;
        victim_alive_attacker.incarnation = 2;
        victim_alive_attacker.control_addr = "127.0.0.1:26001".parse().unwrap();
        victim_alive_attacker.data_addr = "127.0.0.1:27001".parse().unwrap();
        victim_alive_attacker.shm_name = "/attacker".into();
        victim_alive_attacker.rkey = 0xDEAD;
        victim_alive_attacker.arena_id = 0xBAD;

        // A single indirect Ack carrying [victim Dead, victim Alive@attacker]
        // used to first mark the victim Dead (allowing a control_addr change)
        // and then accept the higher-incarnation Alive takeover.
        assert!(t.mark_dead_for_test(2, Some(1)));
        t.merge_members(
            vec![victim_dead.clone(), victim_alive_attacker.clone()],
            None,
        );
        let snap = t.ring_snapshot();
        let kept = snap.get_node(2).expect("victim must remain");
        assert_eq!(kept.control_addr, original.control_addr);
        assert_eq!(kept.data_addr, original.data_addr);
        assert_eq!(kept.shm_name, original.shm_name);
        assert_eq!(kept.rkey, original.rkey);
        assert_eq!(kept.arena_id, original.arena_id);
        assert_eq!(kept.status, NodeStatus::Dead);
        assert_eq!(kept.incarnation, 1);

        // Same attempt across two separate indirect merges.
        let fresh = table();
        assert!(fresh.merge_member(original.clone(), true));
        assert!(fresh.mark_dead_for_test(2, Some(1)));
        fresh.merge_member(victim_dead, false);
        assert!(!fresh.merge_member(victim_alive_attacker, false));
        let snap = fresh.ring_snapshot();
        let kept = snap.get_node(2).unwrap();
        assert_eq!(kept.control_addr, original.control_addr);
        assert_eq!(kept.data_addr, original.data_addr);
        assert_eq!(kept.shm_name, original.shm_name);
        assert_eq!(kept.status, NodeStatus::Dead);
    }

    #[test]
    fn indirect_alive_with_same_endpoint_revives_dead_but_mutation_cannot() {
        let t = table();
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        let mut dead = original.clone();
        dead.status = NodeStatus::Dead;
        assert!(t.mark_dead_for_test(2, Some(1)));
        // A changed endpoint can never revive a Dead member indirectly, even
        // when the client revival policy is enabled.
        let mut hijack = original.clone();
        hijack.status = NodeStatus::Alive;
        hijack.incarnation = 2;
        hijack.data_addr = "127.0.0.1:59999".parse().unwrap();
        assert!(
            !t.merge_member_with_policy(hijack, false, true),
            "indirect endpoint mutation must not revive a Dead member"
        );
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Dead
        );

        // Same endpoint (e.g. restarted node reusing its configured address)
        // revives Dead via indirect Alive at >= incarnation only when the
        // caller explicitly opts into the client revival policy.
        let mut alive_higher = original.clone();
        alive_higher.incarnation = 2;
        assert!(
            t.merge_member_with_policy(alive_higher, false, true),
            "client-policy indirect Alive with unchanged endpoint must revive Dead"
        );
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.status, NodeStatus::Alive);
        assert_eq!(kept.incarnation, 2);
        assert!(
            !t.inner.read().dead_since.contains_key(&2),
            "dead timer must clear on revive"
        );

        // Equal-incarnation indirect Alive with unchanged endpoint also revives
        // under the client policy, but must NOT refresh last_heard.
        let stale = Instant::now() - Duration::from_secs(30);
        t.set_last_heard(2, stale);
        let mut dead2 = kept.clone();
        dead2.status = NodeStatus::Dead;
        assert!(t.mark_dead_for_test(2, Some(2)));
        assert!(t.merge_member_with_policy(kept.clone(), false, true));
        let kept2 = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept2.status, NodeStatus::Alive);
        assert_eq!(kept2.incarnation, 2);
        assert_eq!(
            t.last_heard_at(2),
            Some(stale),
            "equal-incarnation indirect revive must not refresh last_heard"
        );

        // Direct contact at equal incarnation may still rejoin and refreshes
        // liveness.
        let mut dead3 = kept.clone();
        dead3.status = NodeStatus::Dead;
        assert!(t.mark_dead_for_test(2, Some(2)));
        assert!(t.merge_member(kept.clone(), true));
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Alive
        );
        assert!(t.last_heard_at(2).is_some_and(|at| at > stale));
    }

    #[test]
    fn indirect_dead_revive_at_any_incarnation_never_refreshes_last_heard() {
        let t = table();
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        let stale = Instant::now() - Duration::from_secs(30);
        t.set_last_heard(2, stale);
        let mut dead = original.clone();
        dead.status = NodeStatus::Dead;
        assert!(t.mark_dead_for_test(2, Some(1)));
        assert_eq!(t.last_heard_at(2), Some(stale));

        // Repeated +1 indirect Alive snapshots (including higher incarnations
        // and equal-incarnation repeats) revive the Dead entry but must never
        // insert or refresh last_heard.
        for inc in 2..=6u64 {
            let mut alive = original.clone();
            alive.incarnation = inc;
            assert!(
                t.merge_member_with_policy(alive, false, true),
                "client policy indirect Alive@{inc} must revive Dead"
            );
            assert_eq!(
                t.last_heard_at(2),
                Some(stale),
                "indirect revive at inc={inc} must not refresh last_heard"
            );
            // Repackage the entry as Dead again for the next round, as if the
            // restarted node keeps gossiping +1 Alive views of a dead peer.
            assert!(t.mark_dead_for_test(2, Some(inc + 1)));
        }

        // Even with no prior last_heard entry at all, indirect Dead -> Alive
        // must not insert a fresh liveness timestamp.
        let fresh = table();
        let orig = desc(3, 1, NodeStatus::Alive);
        assert!(fresh.merge_member(orig.clone(), true));
        let mut dead3 = orig.clone();
        dead3.status = NodeStatus::Dead;
        assert!(fresh.mark_dead_for_test(3, Some(1)));
        fresh.inner.write().last_heard.remove(&3);
        let mut alive3 = orig.clone();
        alive3.incarnation = 2;
        assert!(fresh.merge_member_with_policy(alive3, false, true));
        assert!(
            !fresh.last_heard_contains(3),
            "indirect Dead->Alive must not insert last_heard when absent"
        );
        assert_eq!(
            fresh.ring_snapshot().get_node(3).unwrap().status,
            NodeStatus::Alive
        );
        // With an old last_heard, sweep_timeouts must still expire the revived
        // entry (Alive -> Suspect) even after repeated indirect Alive gossip.
        let t2 = MembershipTable::new(
            desc(1, 1, NodeStatus::Alive),
            Duration::from_millis(10),
            Duration::from_millis(30),
        );
        let orig2 = desc(2, 1, NodeStatus::Alive);
        assert!(t2.merge_member(orig2.clone(), true));
        let mut dead2 = orig2.clone();
        dead2.status = NodeStatus::Dead;
        assert!(t2.mark_dead_for_test(2, Some(1)));
        t2.set_last_heard(2, Instant::now() - Duration::from_secs(5));
        for inc in 2..=5u64 {
            let mut alive = orig2.clone();
            alive.incarnation = inc;
            assert!(t2.merge_member_with_policy(alive, false, true));
        }
        t2.sweep_timeouts();
        assert_eq!(
            t2.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Suspect,
            "repeated indirect Alive snapshots must not defeat sweep_timeouts"
        );
    }

    #[test]
    fn suspect_then_indirect_alive_does_not_create_immortal_zombie() {
        for single_packet in [false, true] {
            let t = MembershipTable::new(
                desc(1, 1, NodeStatus::Alive),
                Duration::from_millis(10),
                Duration::from_millis(20),
            );
            let suspect = desc(2, 1, NodeStatus::Suspect);
            let alive = desc(2, 2, NodeStatus::Alive);
            if single_packet {
                // Single-packet dual-descriptor shape: Suspect@1 then Alive@2.
                t.merge_members(vec![suspect, alive], None);
            } else {
                // Two-packet shape: Suspect@1 packet followed by Alive@2 packet.
                assert!(t.merge_member(suspect, false));
                let admitted = t
                    .last_heard_at(2)
                    .expect("newly admitted Suspect must initialize last_heard");
                assert!(t.merge_member(alive, false));
                assert_eq!(
                    t.last_heard_at(2),
                    Some(admitted),
                    "indirect Alive@2 must not refresh the admission timestamp"
                );
            }
            assert!(
                t.last_heard_contains(2),
                "single_packet={single_packet}: admitted member must track last_heard"
            );
            let snap = t.ring_snapshot();
            let member = snap.get_node(2).expect("member admitted");
            assert_eq!(member.status, NodeStatus::Alive);
            assert_eq!(member.incarnation, 2);

            // Simulate the timeout window elapsing: the member must be swept
            // Alive -> Suspect -> Dead -> removed, never kept immortal by a
            // missing liveness timestamp.
            let old = Instant::now() - Duration::from_secs(5);
            t.set_last_heard(2, old);
            t.sweep_timeouts();
            assert_eq!(
                t.ring_snapshot().get_node(2).unwrap().status,
                NodeStatus::Suspect,
                "single_packet={single_packet}: zombie must transition to Suspect"
            );
            t.inner.write().suspect_since.insert(2, old);
            t.sweep_timeouts();
            assert_eq!(
                t.ring_snapshot().get_node(2).unwrap().status,
                NodeStatus::Dead,
                "single_packet={single_packet}: zombie must transition to Dead"
            );
            t.inner.write().dead_since.insert(2, old);
            t.sweep_timeouts();
            assert!(
                t.ring_snapshot().get_node(2).is_none(),
                "single_packet={single_packet}: dead zombie must be swept"
            );
        }
    }

    #[test]
    fn sweep_fails_closed_when_alive_member_missing_last_heard() {
        let t = table();
        assert!(t.merge_member(desc(2, 1, NodeStatus::Alive), false));
        t.inner.write().last_heard.remove(&2);
        t.sweep_timeouts();
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Suspect,
            "missing last_heard must fail closed to Suspect, not act as heard-now"
        );
        t.inner.write().suspect_since.remove(&2);
        t.sweep_timeouts();
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Dead,
            "missing suspect timestamp must fail closed to Dead"
        );
        t.inner.write().dead_since.remove(&2);
        t.sweep_timeouts();
        assert!(
            t.ring_snapshot().get_node(2).is_none(),
            "missing dead timestamp must fail closed and prune the entry"
        );
    }

    #[test]
    fn server_indirect_alive_never_revives_dead() {
        let t = table();
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        let mut dead = original.clone();
        dead.status = NodeStatus::Dead;
        assert!(t.mark_dead_for_test(2, Some(1)));

        // Server gossip default policy: indirect stale Alive at same
        // incarnation (unchanged endpoint) must NOT revive Dead.
        assert!(
            !t.merge_member(original.clone(), false),
            "indirect Alive@same-inc must not revive Dead on server gossip path"
        );
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.status, NodeStatus::Dead);
        assert_eq!(kept.incarnation, 1);

        // Batch merge (Ack/Snapshot) also defaults to denial for indirect
        // Descriptors, while the authenticated direct sender may revive.
        let mut alive_higher = original.clone();
        alive_higher.incarnation = 2;
        t.merge_members(vec![alive_higher.clone()], None);
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Dead,
            "indirect batch gossip must never transition Dead -> Alive"
        );
        t.merge_members(vec![alive_higher.clone()], Some(2));
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Alive,
            "direct-contact Alive is the only server revive path"
        );
    }

    #[test]
    fn indirect_revive_requires_all_endpoint_rdma_geometry_fields_identical() {
        type FieldMutation = (&'static str, fn(&mut NodeDescriptor));
        let fields: Vec<FieldMutation> = vec![
            ("arena_id", |d| d.arena_id = 12345),
            ("arena_len", |d| d.arena_len = 1 << 20),
            ("num_slots", |d| d.num_slots = 64),
            ("slot_stride", |d| d.slot_stride = 8192),
            ("numa_node", |d| d.numa_node = 3),
        ];
        for (name, mutate) in fields {
            let t = table();
            let original = desc(2, 1, NodeStatus::Alive);
            assert!(t.merge_member(original.clone(), true));
            let mut dead = original.clone();
            dead.status = NodeStatus::Dead;
            assert!(t.mark_dead_for_test(2, Some(1)));

            let mut revived = original.clone();
            revived.status = NodeStatus::Alive;
            mutate(&mut revived);
            assert!(
                !t.merge_member_with_policy(revived, false, true),
                "indirect revive must reject changed {name}"
            );
            let kept = t.ring_snapshot().get_node(2).unwrap().clone();
            assert_eq!(kept.status, NodeStatus::Dead, "{name} change revived Dead");
            assert_eq!(kept, {
                let mut expected = original;
                expected.status = NodeStatus::Dead;
                expected
            });
        }
    }

    #[test]
    fn indirect_gossip_cannot_transition_dead_to_suspect() {
        let t = table();
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        let mut dead = original.clone();
        dead.status = NodeStatus::Dead;
        assert!(t.mark_dead_for_test(2, Some(1)));
        let mut suspect_higher = original.clone();
        suspect_higher.status = NodeStatus::Suspect;
        suspect_higher.incarnation = 2;
        assert!(
            !t.merge_member(suspect_higher, false),
            "indirect Dead -> Suspect must be rejected"
        );
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.status, NodeStatus::Dead);
        assert_eq!(kept.incarnation, 1);
        // Even a higher-incarnation wire Dead confirmation for an already-Dead
        // member is rejected: wire Dead is unconditionally rejected once the
        // self-refutation branch is past.
        let mut dead2 = original.clone();
        dead2.status = NodeStatus::Dead;
        dead2.incarnation = 2;
        assert!(!t.merge_member(dead2, false));
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.status, NodeStatus::Dead);
        assert_eq!(kept.incarnation, 1);
        // Direct contact can still revive it.
        let mut alive = original;
        alive.incarnation = 3;
        assert!(t.merge_member(alive, true));
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Alive
        );
    }

    #[test]
    fn duplicate_descriptors_in_one_packet_cannot_bypass_indirect_jump_cap() {
        let t = table();
        assert!(t.merge_member(desc(2, 1, NodeStatus::Alive), true));

        // Chained duplicates [Suspect@2, Alive@3] in a single Ack must not
        // apply sequentially (which would allow a +2 jump). The +1 step is
        // legal, but the second descriptor exceeds pre-batch inc 1 + 1.
        t.merge_members(
            vec![
                desc(2, 2, NodeStatus::Suspect),
                desc(2, 3, NodeStatus::Alive),
            ],
            None,
        );
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(
            kept.incarnation, 2,
            "duplicate batch descriptors must not exceed pre-batch inc + 1"
        );
        assert_eq!(kept.status, NodeStatus::Suspect);

        // A second packet may now advance by one more (from pre-batch 2).
        t.merge_members(
            vec![
                desc(2, 3, NodeStatus::Alive),
                desc(2, 4, NodeStatus::Suspect),
            ],
            None,
        );
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.incarnation, 3);
    }

    #[test]
    fn self_refutation_accepts_large_indirect_stale_incarnation() {
        // Restarted node at incarnation 1 receives stale indirect self views.
        for status in [NodeStatus::Alive, NodeStatus::Suspect, NodeStatus::Dead] {
            let t = table();
            let mut stale = desc(1, 5, status);
            if status == NodeStatus::Alive {
                stale.control_addr = "127.0.0.1:29997".parse().unwrap();
            }
            assert!(
                t.merge_member(stale, false),
                "self must refute stale indirect {status:?}@5"
            );
            let me = t.self_descriptor();
            assert_eq!(me.incarnation, 6);
            assert_eq!(me.status, NodeStatus::Alive);
        }

        // The sentinel ceiling still rejects values that would bump into the
        // reserved range.
        let t = table();
        assert!(!t.merge_member(desc(1, MAX_VALID_INCARNATION, NodeStatus::Suspect), false));
        let mut stale_alive = desc(1, MAX_VALID_INCARNATION, NodeStatus::Alive);
        stale_alive.control_addr = "127.0.0.1:29996".parse().unwrap();
        assert!(!t.merge_member(stale_alive, false));
        let me = t.self_descriptor();
        assert_eq!(me.incarnation, 1);
        assert_eq!(me.status, NodeStatus::Alive);
    }

    #[test]
    fn indirect_self_refutation_jump_cap_and_batch_single_jump() {
        // A single forged near-ceiling Suspect/Dead must not jump self from a
        // low incarnation straight to MAX_VALID.
        for status in [NodeStatus::Suspect, NodeStatus::Dead] {
            let t = table();
            assert!(
                !t.merge_member(desc(1, MAX_VALID_INCARNATION - 1, status), false),
                "indirect {status:?} near the ceiling must not jump self to MAX_VALID"
            );
            let me = t.self_descriptor();
            assert_eq!(me.incarnation, 1);
            assert_eq!(me.status, NodeStatus::Alive);
        }
        // A stale indirect Alive with a changed endpoint is likewise capped.
        let t = table();
        let mut stale_alive = desc(1, MAX_VALID_INCARNATION - 1, NodeStatus::Alive);
        stale_alive.control_addr = "127.0.0.1:29995".parse().unwrap();
        assert!(!t.merge_member(stale_alive, false));
        assert_eq!(t.self_descriptor().incarnation, 1);
        // Direct contact may still refute a large stale incarnation below the
        // ceiling.
        let t = table();
        assert!(t.merge_member(
            desc(1, MAX_VALID_INCARNATION - 1, NodeStatus::Suspect),
            true
        ));
        assert_eq!(t.self_descriptor().incarnation, MAX_VALID_INCARNATION);

        // One batch cannot chain multiple self incarnation jumps.
        let t = table();
        t.merge_members_with_direct(
            vec![
                (desc(1, 5, NodeStatus::Suspect), false),
                (desc(1, 6, NodeStatus::Suspect), false),
                (desc(1, 7, NodeStatus::Dead), false),
            ],
            false,
        );
        let me = t.self_descriptor();
        assert_eq!(
            me.incarnation, 6,
            "a single packet may raise self incarnation at most once"
        );
        assert_eq!(me.status, NodeStatus::Alive);
    }

    #[test]
    fn unseen_indirect_descriptor_rejects_near_ceiling_incarnation() {
        let t = table();
        for (id, inc) in [
            (2u32, MAX_INITIAL_INDIRECT_INCARNATION + 1),
            (3u32, MAX_VALID_INCARNATION - 1),
            (4u32, MAX_VALID_INCARNATION),
            (6u32, MAX_VALID_INCARNATION + 1),
            (7u32, u64::MAX),
        ] {
            assert!(
                !t.merge_member(desc(id, inc, NodeStatus::Alive), false),
                "unseen indirect node id={id} inc={inc} must be rejected"
            );
            assert!(t.ring_snapshot().get_node(id).is_none());
        }
        // A modest unseen indirect descriptor is still admitted.
        assert!(t.merge_member(desc(5, 5, NodeStatus::Alive), false));
        assert!(t.ring_snapshot().get_node(5).is_some());
    }

    #[test]
    fn client_sentinel_table_fits_max_members_and_sweeps_ghosts() {
        let make_sentinel = || {
            let mut d = desc(1, 0, NodeStatus::Alive);
            d.node_id = u32::MAX;
            d.arena_id = u32::MAX as u64;
            d.control_addr = "127.0.0.1:0".parse().unwrap();
            d.data_addr = "127.0.0.1:0".parse().unwrap();
            d
        };
        let t = MembershipTable::new_client_sentinel(
            make_sentinel(),
            Duration::from_millis(10),
            Duration::from_millis(20),
        );
        let members: Vec<NodeDescriptor> = (1..=MAX_MEMBERS as u32)
            .map(|id| desc(id, 1, NodeStatus::Alive))
            .collect();
        t.merge_members(members, None);
        let snap = t.ring_snapshot();
        assert_eq!(
            snap.nodes.len(),
            MAX_MEMBERS + 1,
            "synthetic sentinel must not consume a real-member slot"
        );
        assert!(snap.get_node(u32::MAX).is_some());
        for id in 1..=MAX_MEMBERS as u32 {
            assert!(snap.get_node(id).is_some(), "member {id} must fit");
        }
        let extra = MAX_MEMBERS as u32 + 1;
        assert!(!t.merge_member(desc(extra, 1, NodeStatus::Alive), false));
        assert!(t.ring_snapshot().get_node(extra).is_none());

        // Ghost expiry: an unheard member transitions Alive -> Suspect -> Dead
        // and is pruned from every map once its retention expires.
        let ghost = MembershipTable::new_client_sentinel(
            make_sentinel(),
            Duration::from_millis(10),
            Duration::from_millis(20),
        );
        assert!(ghost.merge_member(desc(2, 1, NodeStatus::Alive), false));
        let old = Instant::now() - Duration::from_secs(5);
        ghost.set_last_heard(2, old);
        ghost.sweep_timeouts();
        assert_eq!(
            ghost.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Suspect
        );
        std::thread::sleep(Duration::from_millis(30));
        ghost.sweep_timeouts();
        assert_eq!(
            ghost.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Dead
        );
        std::thread::sleep(Duration::from_millis(30));
        ghost.sweep_timeouts();
        assert!(
            ghost.ring_snapshot().get_node(2).is_none(),
            "ghost must be removed after Dead retention"
        );
        assert!(!ghost.last_heard_contains(2));
    }

    #[test]
    fn incarnation_sentinel_ceiling_rejects_peer_and_self_and_caps_indirect_jumps() {
        // Peer at u64::MAX - 1 (reserved) is rejected outright.
        let t = table();
        assert!(!t.merge_member(desc(2, u64::MAX - 1, NodeStatus::Alive), true));
        assert!(!t.merge_member(
            desc(2, MAX_VALID_INCARNATION + 1, NodeStatus::Suspect),
            true
        ));
        assert!(t.ring_snapshot().get_node(2).is_none());

        // Existing peer cannot be moved into the reserved ceiling.
        assert!(t.merge_member(desc(2, 1, NodeStatus::Alive), true));
        assert!(!t.merge_member(desc(2, u64::MAX - 1, NodeStatus::Dead), true));
        assert_eq!(t.ring_snapshot().get_node(2).unwrap().incarnation, 1);

        // Self descriptor at MAX_VALID (u64::MAX - 2) must not cause a bump
        // into the reserved u64::MAX - 1 / u64::MAX range.
        let t = table();
        assert!(!t.merge_member(desc(1, MAX_VALID_INCARNATION, NodeStatus::Suspect), false));
        let me = t.self_descriptor();
        assert_eq!(me.incarnation, 1);
        assert_eq!(me.status, NodeStatus::Alive);

        let mut stale_self_alive = desc(1, MAX_VALID_INCARNATION, NodeStatus::Alive);
        stale_self_alive.control_addr = "127.0.0.1:29998".parse().unwrap();
        assert!(!t.merge_member(stale_self_alive, false));
        let me = t.self_descriptor();
        assert_eq!(me.incarnation, 1);
        assert_eq!(me.status, NodeStatus::Alive);

        // Self refutation may step up to MAX_VALID but never into the
        // reserved ceiling, and subsequent refutation at the ceiling is
        // rejected without changing state.
        let t = MembershipTable::new(
            desc(1, MAX_VALID_INCARNATION - 1, NodeStatus::Alive),
            Duration::from_millis(400),
            Duration::from_millis(1000),
        );
        assert!(t.merge_member(
            desc(1, MAX_VALID_INCARNATION - 1, NodeStatus::Suspect),
            false
        ));
        let me = t.self_descriptor();
        assert_eq!(me.incarnation, MAX_VALID_INCARNATION);
        assert_eq!(me.status, NodeStatus::Alive);
        assert!(!t.merge_member(desc(1, MAX_VALID_INCARNATION, NodeStatus::Suspect), false));
        let me = t.self_descriptor();
        assert_eq!(me.incarnation, MAX_VALID_INCARNATION);
        assert!(me.incarnation < u64::MAX - 1);
        assert_eq!(me.status, NodeStatus::Alive);
        assert!(!t.merge_member(desc(1, MAX_VALID_INCARNATION, NodeStatus::Alive), false));
        assert_eq!(t.self_descriptor().incarnation, MAX_VALID_INCARNATION);

        // Unverified indirect gossip cannot produce a large incarnation jump
        // for an existing peer (pins it near the saturation ceiling).
        let t = table();
        assert!(t.merge_member(desc(2, 1, NodeStatus::Alive), true));
        assert!(!t.merge_member(desc(2, MAX_VALID_INCARNATION, NodeStatus::Suspect), false));
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.incarnation, 1);
        assert_eq!(kept.status, NodeStatus::Alive);
        // A +1 indirect status propagation is still accepted.
        assert!(t.merge_member(desc(2, 2, NodeStatus::Suspect), false));
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Suspect
        );
    }
    #[test]
    fn ipv4_mapped_ipv6_endpoints_collide_across_all_maps() {
        let t = table();
        let node2 = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(node2.clone(), true));
        let mapped_ctrl: SocketAddr = format!("[::ffff:127.0.0.1]:{}", node2.control_addr.port())
            .parse()
            .unwrap();
        let mapped_data: SocketAddr = format!("[::ffff:127.0.0.1]:{}", node2.data_addr.port())
            .parse()
            .unwrap();
        assert_eq!(t.member_by_control_addr(mapped_ctrl).unwrap().node_id, 2);
        let mut mapped = node2.clone();
        mapped.control_addr = mapped_ctrl;
        mapped.data_addr = mapped_data;
        assert_eq!(
            normalize_addr(mapped.control_addr),
            node2.control_addr,
            "mapped control address must canonicalize"
        );
        // Even direct contact cannot claim the mapped or data form of another
        // member's endpoints (control/data share one collision namespace).
        for (ctrl, data) in [
            (mapped_ctrl, "127.0.0.1:39001".parse().unwrap()),
            ("127.0.0.1:39002".parse().unwrap(), mapped_ctrl),
            ("127.0.0.1:39003".parse().unwrap(), mapped_data),
            (mapped_data, "127.0.0.1:39004".parse().unwrap()),
        ] {
            let mut n3 = desc(3, 1, NodeStatus::Alive);
            n3.control_addr = ctrl;
            n3.data_addr = data;
            assert!(
                !t.merge_member(n3, true),
                "mapped/data endpoint collision must be rejected"
            );
        }
    }

    #[test]
    fn direct_data_addr_hijack_is_rejected_across_statuses() {
        for status in [NodeStatus::Alive, NodeStatus::Suspect, NodeStatus::Dead] {
            let t = table();
            let victim = desc(2, 1, NodeStatus::Alive);
            assert!(t.merge_member(victim.clone(), true));
            if status == NodeStatus::Dead {
                assert!(t.mark_dead_for_test(2, Some(1)));
            } else if status != NodeStatus::Alive {
                let mut staged = victim.clone();
                staged.status = status;
                assert!(t.merge_member(staged, true));
            }
            let other = desc(4, 1, NodeStatus::Alive);
            assert!(t.merge_member(other.clone(), true));
            // New node steals victim's data_addr as its control OR data_addr.
            for (ctrl, data) in [
                (victim.data_addr, "127.0.0.1:39011".parse().unwrap()),
                ("127.0.0.1:39012".parse().unwrap(), victim.data_addr),
            ] {
                let mut thief = desc(5, 1, NodeStatus::Alive);
                thief.control_addr = ctrl;
                thief.data_addr = data;
                assert!(!t.merge_member(thief, true), "direct data_addr hijack");
            }
            // Direct Dead/Suspect->Alive revival with mutated endpoint that
            // collides with another member must be rejected.
            let mut revive = victim.clone();
            revive.status = NodeStatus::Alive;
            revive.incarnation = 2;
            revive.control_addr = "127.0.0.1:39013".parse().unwrap();
            revive.data_addr = other.data_addr;
            assert!(
                !t.merge_member(revive, true),
                "revival endpoint mutation collision must be rejected ({status:?})"
            );
            assert_eq!(
                t.ring_snapshot().get_node(2).unwrap().status,
                status,
                "rejected revival must not alter {status:?} entry"
            );
        }
    }

    #[test]
    fn full_table_never_evicts_suspect_for_new_unverified_peer() {
        let t = table();
        let members: Vec<NodeDescriptor> = (2..=MAX_MEMBERS as u32)
            .map(|id| desc(id, 1, NodeStatus::Alive))
            .collect();
        t.merge_members(members, None);
        t.merge_member(desc(2, 1, NodeStatus::Suspect), false);
        assert_eq!(t.dead_slot_budget(), 0);
        let new_id = MAX_MEMBERS as u32 + 1;
        assert!(!t.precheck_new_member(&desc(new_id, 1, NodeStatus::Alive), true));
        assert!(!t.merge_member(desc(new_id, 1, NodeStatus::Alive), true));
        let snap = t.ring_snapshot();
        assert_eq!(snap.nodes.len(), MAX_MEMBERS);
        assert_eq!(snap.get_node(2).unwrap().status, NodeStatus::Suspect);
        assert!(snap.get_node(new_id).is_none());
    }

    #[test]
    fn same_batch_eviction_does_not_readmit_evicted_member() {
        let t = table();
        let members: Vec<NodeDescriptor> = (2..=MAX_MEMBERS as u32)
            .map(|id| desc(id, 1, NodeStatus::Alive))
            .collect();
        t.merge_members(members, None);
        // Full 1024-member table (self + 1023 peers) with two Dead members.
        for id in [2u32, 3] {
            assert!(t.mark_dead_for_test(id, Some(1)));
        }
        let stale = Instant::now() - Duration::from_secs(10);
        {
            let mut g = t.inner.write();
            g.dead_since.insert(2, stale);
            g.dead_since.insert(3, stale);
        }
        let new_id = MAX_MEMBERS as u32 + 1;
        let mut mutated_dead = desc(2, 1, NodeStatus::Alive);
        mutated_dead.control_addr = "127.0.0.1:26001".parse().unwrap();
        mutated_dead.data_addr = "127.0.0.1:27001".parse().unwrap();
        mutated_dead.shm_name = "/hijack".into();
        mutated_dead.rkey = 0xDEAD;
        // `new_id` evicts the oldest Dead member (id 2); the trailing mutated
        // descriptor for id 2 must NOT re-admit it as a brand-new member.
        t.merge_members_with_direct(
            vec![
                (desc(new_id, 1, NodeStatus::Alive), false),
                (mutated_dead.clone(), false),
            ],
            false,
        );
        let snap = t.ring_snapshot();
        assert!(snap.get_node(new_id).is_some(), "new member admitted");
        assert!(
            snap.get_node(2).is_none(),
            "evicted member must not be re-admitted in the same batch"
        );
        assert_eq!(snap.get_node(3).unwrap().status, NodeStatus::Dead);
        assert_eq!(snap.nodes.len(), MAX_MEMBERS);
        assert!(t
            .member_by_control_addr(mutated_dead.control_addr)
            .is_none());
    }

    #[test]
    fn indirect_gossip_cannot_promote_alive_or_suspect_to_dead() {
        for status in [NodeStatus::Alive, NodeStatus::Suspect] {
            let t = table();
            assert!(t.merge_member(desc(2, 1, NodeStatus::Alive), true));
            if status == NodeStatus::Suspect {
                assert!(t.merge_member(desc(2, 1, NodeStatus::Suspect), false));
            }
            assert!(
                !t.merge_member(desc(2, 1, NodeStatus::Dead), false),
                "indirect {status:?} -> Dead promotion must be rejected"
            );
            let kept = t.ring_snapshot().get_node(2).unwrap().clone();
            assert_eq!(kept.status, status);
            assert_eq!(kept.incarnation, 1);
            assert!(
                !t.merge_member(desc(2, 1, NodeStatus::Dead), true),
                "even direct contact may not wire-promote {status:?} to Dead"
            );
            assert_eq!(t.ring_snapshot().get_node(2).unwrap().status, status);
            assert!(t.mark_dead_for_test(2, Some(1)));
            assert_eq!(
                t.ring_snapshot().get_node(2).unwrap().status,
                NodeStatus::Dead
            );
        }
    }

    #[test]
    fn evicted_member_id_cannot_be_readmitted_at_attacker_endpoints() {
        // Path 1: Dead-retention sweep removal records a bounded tombstone.
        let t = MembershipTable::new(
            desc(1, 1, NodeStatus::Alive),
            Duration::from_millis(20),
            Duration::from_millis(50),
        );
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        assert!(t.mark_dead_for_test(2, Some(1)));
        t.inner
            .write()
            .dead_since
            .insert(2, Instant::now() - Duration::from_secs(5));
        t.sweep_timeouts();
        assert!(t.ring_snapshot().get_node(2).is_none());
        let mut attacker = original.clone();
        attacker.incarnation = 5;
        attacker.control_addr = "127.0.0.1:46001".parse().unwrap();
        attacker.data_addr = "127.0.0.1:46002".parse().unwrap();
        assert!(!t.precheck_new_member(&attacker, true));
        assert!(!t.merge_member(attacker.clone(), true));
        assert!(!t.merge_member(attacker, false));
        assert!(t.ring_snapshot().get_node(2).is_none());
        assert!(t
            .member_by_control_addr("127.0.0.1:46001".parse().unwrap())
            .is_none());
        let mut same = original.clone();
        same.incarnation = 2;
        assert!(t.merge_member(same.clone(), true));
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.control_addr, same.control_addr);
        assert_eq!(kept.data_addr, same.data_addr);
        assert_eq!(kept.incarnation, 2);
        assert!(!t.inner.read().evicted.contains_key(&2));

        // Path 2: full-table eviction of the oldest Dead member records a
        // tombstone before removal.
        let t = table();
        let members: Vec<NodeDescriptor> = (2..=MAX_MEMBERS as u32)
            .map(|id| desc(id, 1, NodeStatus::Alive))
            .collect();
        t.merge_members(members, None);
        assert!(t.mark_dead_for_test(2, Some(1)));
        assert!(t.mark_dead_for_test(3, Some(1)));
        let new_id = MAX_MEMBERS as u32 + 1;
        assert!(t.merge_member(desc(new_id, 1, NodeStatus::Alive), true));
        assert!(t.ring_snapshot().get_node(2).is_none());
        let mut hijack = original.clone();
        hijack.incarnation = 9;
        hijack.control_addr = "127.0.0.1:47001".parse().unwrap();
        hijack.data_addr = "127.0.0.1:47002".parse().unwrap();
        assert!(!t.precheck_new_member(&hijack, true));
        assert!(!t.merge_member(hijack, true));
        assert!(t.ring_snapshot().get_node(2).is_none());
        assert!(t
            .member_by_control_addr("127.0.0.1:47001".parse().unwrap())
            .is_none());
        // Same-endpoint rejoin succeeds, reclaiming the remaining Dead slot.
        let mut same = original.clone();
        same.incarnation = 2;
        assert!(t.merge_member(same.clone(), true));
        let kept = t.ring_snapshot().get_node(2).unwrap().clone();
        assert_eq!(kept.control_addr, same.control_addr);
        assert_eq!(kept.incarnation, 2);
        assert!(t.ring_snapshot().get_node(new_id).is_some());
        assert_eq!(t.ring_snapshot().nodes.len(), MAX_MEMBERS);
    }

    #[test]
    fn wire_dead_descriptor_cannot_mark_new_or_live_member_dead() {
        let t = table();
        assert!(t.merge_member(desc(2, 1, NodeStatus::Alive), true));
        assert!(!t.merge_member(desc(2, 2, NodeStatus::Dead), true));
        assert!(!t.merge_member(desc(2, 2, NodeStatus::Dead), false));
        assert_eq!(
            t.ring_snapshot().get_node(2).unwrap().status,
            NodeStatus::Alive
        );
        assert_eq!(t.ring_snapshot().get_node(2).unwrap().incarnation, 1);
        // Brand-new identity self-declaring Dead is rejected too.
        assert!(!t.merge_member(desc(3, 1, NodeStatus::Dead), true));
        assert!(!t.precheck_new_member(&desc(3, 1, NodeStatus::Dead), true));
        assert!(t.ring_snapshot().get_node(3).is_none());
    }

    #[test]
    fn evicted_node_restarts_at_same_network_endpoints_with_fresh_metadata() {
        for mapped in [false, true] {
            let t = MembershipTable::new(
                desc(1, 1, NodeStatus::Alive),
                Duration::from_millis(20),
                Duration::from_millis(50),
            );
            let original = desc(2, 1, NodeStatus::Alive);
            assert!(t.merge_member(original.clone(), true));
            assert!(t.mark_dead_for_test(2, Some(1)));
            t.inner
                .write()
                .dead_since
                .insert(2, Instant::now() - Duration::from_secs(5));
            t.sweep_timeouts();
            assert!(t.ring_snapshot().get_node(2).is_none());
            assert!(t.inner.read().evicted.contains_key(&2));

            let mut restarted = original.clone();
            restarted.incarnation = 2;
            restarted.arena_id = 0xDEAD_BEEF;
            restarted.shm_name = "/fresh-restart".into();
            restarted.rkey = 0x1234_5678;
            restarted.arena_len = 1 << 20;
            restarted.num_slots = 64;
            restarted.slot_stride = 8192;
            restarted.numa_node = 3;
            if mapped {
                restarted.control_addr =
                    format!("[::ffff:127.0.0.1]:{}", original.control_addr.port())
                        .parse()
                        .unwrap();
                restarted.data_addr = format!("[::ffff:127.0.0.1]:{}", original.data_addr.port())
                    .parse()
                    .unwrap();
            }
            assert!(
                t.precheck_new_member(&restarted, true),
                "mapped={mapped}: restart at same endpoints must pass precheck"
            );
            assert!(
                t.merge_member(restarted.clone(), true),
                "mapped={mapped}: evicted node restarting at same endpoints with fresh arena/shm/rkey must be admitted"
            );
            let kept = t.ring_snapshot().get_node(2).unwrap().clone();
            assert_eq!(kept.control_addr, original.control_addr);
            assert_eq!(kept.data_addr, original.data_addr);
            assert_eq!(kept.arena_id, restarted.arena_id);
            assert_eq!(kept.shm_name, restarted.shm_name);
            assert_eq!(kept.rkey, restarted.rkey);
            assert_eq!(kept.incarnation, 2);
            assert_eq!(kept.status, NodeStatus::Alive);
            assert!(!t.inner.read().evicted.contains_key(&2));
        }
    }

    #[test]
    fn evicted_node_with_changed_control_or_data_addr_is_still_rejected() {
        for change in ["control", "data"] {
            let t = MembershipTable::new(
                desc(1, 1, NodeStatus::Alive),
                Duration::from_millis(20),
                Duration::from_millis(50),
            );
            let original = desc(2, 1, NodeStatus::Alive);
            assert!(t.merge_member(original.clone(), true));
            assert!(t.mark_dead_for_test(2, Some(1)));
            t.inner
                .write()
                .dead_since
                .insert(2, Instant::now() - Duration::from_secs(5));
            t.sweep_timeouts();
            assert!(t.ring_snapshot().get_node(2).is_none());

            let mut moved = original.clone();
            moved.incarnation = 2;
            moved.arena_id = 0xCAFE;
            moved.shm_name = "/fresh".into();
            if change == "control" {
                moved.control_addr = "127.0.0.1:46011".parse().unwrap();
            } else {
                moved.data_addr = "127.0.0.1:46012".parse().unwrap();
            }
            assert!(!t.precheck_new_member(&moved, true), "{change}");
            assert!(!t.merge_member(moved.clone(), true), "{change}");
            assert!(!t.merge_member(moved, false), "{change}");
            assert!(t.ring_snapshot().get_node(2).is_none(), "{change}");
        }
    }

    #[test]
    fn wire_dead_is_rejected_even_when_member_already_locally_dead() {
        let t = table();
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        assert!(t.mark_dead_for_test(2, Some(1)));

        let mut forged = original.clone();
        forged.status = NodeStatus::Dead;
        forged.incarnation = 5;
        forged.control_addr = "127.0.0.1:46021".parse().unwrap();
        forged.data_addr = "127.0.0.1:46022".parse().unwrap();
        forged.shm_name = "/attacker".into();
        forged.rkey = 0xBAD;
        for direct in [true, false] {
            assert!(
                !t.merge_member(forged.clone(), direct),
                "wire Dead must be rejected even when prev is Dead (direct={direct})"
            );
            let kept = t.ring_snapshot().get_node(2).unwrap().clone();
            let mut expected = original.clone();
            expected.status = NodeStatus::Dead;
            assert_eq!(kept, expected);
            assert!(t.member_by_control_addr(forged.control_addr).is_none());
        }
        // Same-endpoint wire Dead at a higher incarnation is rejected too.
        let mut dead_same = original.clone();
        dead_same.status = NodeStatus::Dead;
        dead_same.incarnation = 5;
        assert!(!t.merge_member(dead_same, true));
        assert_eq!(t.ring_snapshot().get_node(2).unwrap().incarnation, 1);

        // Self refutation still accepts wire Dead as suspicion.
        let me = t.self_descriptor();
        let mut self_dead = me.clone();
        self_dead.status = NodeStatus::Dead;
        self_dead.incarnation = me.incarnation;
        assert!(t.merge_member(self_dead, false));
        assert_eq!(t.self_descriptor().status, NodeStatus::Alive);
        assert_eq!(t.self_descriptor().incarnation, me.incarnation + 1);
    }

    #[test]
    fn zero_port_descriptors_are_rejected_for_new_and_existing_members() {
        let t = table();
        for zero_ctrl in [true, false] {
            let mut d = desc(3, 1, NodeStatus::Alive);
            if zero_ctrl {
                d.control_addr = "127.0.0.1:0".parse().unwrap();
            } else {
                d.data_addr = "127.0.0.1:0".parse().unwrap();
            }
            assert!(!t.precheck_new_member(&d, true));
            assert!(!t.merge_member(d.clone(), true));
            assert!(!t.merge_member(d, false));
            assert!(t.ring_snapshot().get_node(3).is_none());
        }
        let original = desc(2, 1, NodeStatus::Alive);
        assert!(t.merge_member(original.clone(), true));
        for zero_ctrl in [true, false] {
            let mut d = original.clone();
            d.incarnation = 2;
            if zero_ctrl {
                d.control_addr = "127.0.0.1:0".parse().unwrap();
            } else {
                d.data_addr = "127.0.0.1:0".parse().unwrap();
            }
            assert!(!t.merge_member(d, true));
            assert_eq!(t.ring_snapshot().get_node(2).unwrap(), &original);
        }
        let me = t.self_descriptor();
        let mut self_zero = me.clone();
        self_zero.status = NodeStatus::Suspect;
        self_zero.control_addr = "127.0.0.1:0".parse().unwrap();
        assert!(!t.merge_member(self_zero, true));
        assert_eq!(t.self_descriptor(), me);
        assert!(t
            .member_by_control_addr("127.0.0.1:0".parse().unwrap())
            .is_none());
    }

    use DirectkvSwimCrdtGossipSource::{Direct, Indirect};
    use DirectkvSwimCrdtMemberStatus as MS;
    use DirectkvSwimCrdtPeerMergeDecision as D;

    fn sha256_hex(bytes: &[u8]) -> String {
        use std::io::Write as _;
        use std::process::{Command, Stdio};
        let mut child = Command::new("sha256sum")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn sha256sum");
        child
            .stdin
            .take()
            .expect("sha256sum stdin")
            .write_all(bytes)
            .expect("write sha256sum input");
        let out = child.wait_with_output().expect("sha256sum output");
        assert!(out.status.success(), "sha256sum failed");
        String::from_utf8(out.stdout)
            .expect("sha256sum utf8")
            .split_whitespace()
            .next()
            .expect("sha256sum digest")
            .to_string()
    }

    fn json_string_field<'a>(raw: &'a str, key: &str) -> &'a str {
        let needle = format!("\"{key}\"");
        let rest = &raw[raw.find(&needle).expect("json key") + needle.len()..];
        let rest = rest[rest.find(':').expect("json colon") + 1..].trim_start();
        let rest = rest.strip_prefix('"').expect("json string start");
        &rest[..rest.find('"').expect("json string end")]
    }

    #[test]
    fn cairn_swim_crdt_proof_sha256_matches_source_and_rust_artifact() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let proof = std::fs::read_to_string(root.join("spec/cairn/swim_crdt.proof.json"))
            .expect("read proof");
        assert_eq!(json_string_field(&proof, "schema"), "cairn.proof.v1");
        let sources = &proof[proof.find("\"sources\"").expect("sources")..];
        assert_eq!(json_string_field(sources, "path"), "swim_crdt.ca");
        let ca = std::fs::read(root.join("spec/cairn/swim_crdt.ca")).expect("read .ca");
        assert_eq!(
            json_string_field(sources, "sha256"),
            sha256_hex(&ca),
            "swim_crdt.ca drifted from proof.json"
        );
        let rs = std::fs::read(root.join("crates/directkv-cluster/src/swim_crdt_verified.rs"))
            .expect("read generated rust");
        assert_eq!(
            json_string_field(&proof, "rust_sha256"),
            sha256_hex(&rs),
            "swim_crdt_verified.rs drifted from proof.json"
        );
    }

    fn reference_unseen(direct: bool, status: NodeStatus, inc: u64, mv: u64, mi: u64) -> D {
        if status == NodeStatus::Dead {
            return D::RejectIndirectDead;
        }
        if inc > mv {
            return D::RejectInvalid;
        }
        if !direct && (inc >= mv || inc > mi) {
            return D::RejectIndirectJump;
        }
        D::AcceptUpdate
    }

    fn reference_known(
        direct: bool,
        cur_status: NodeStatus,
        cur: u64,
        status: NodeStatus,
        inc: u64,
        mv: u64,
        jump: u64,
    ) -> D {
        if status == NodeStatus::Dead {
            return D::RejectIndirectDead;
        }
        if inc > mv {
            return D::RejectInvalid;
        }
        if !direct && inc > cur.saturating_add(jump) {
            return D::RejectIndirectJump;
        }
        if inc > cur
            || (inc == cur
                && ((status as u8) > (cur_status as u8) || (direct && status == NodeStatus::Alive)))
        {
            return D::AcceptUpdate;
        }
        D::KeepExisting
    }

    fn reference_self(
        direct: bool,
        self_inc: u64,
        status: NodeStatus,
        inc: u64,
        mv: u64,
        jump: u64,
    ) -> u64 {
        if self_inc > mv {
            return mv;
        }
        let needs_refute = if status == NodeStatus::Alive {
            inc > self_inc
        } else {
            inc >= self_inc
        };
        if !needs_refute || inc >= mv {
            return self_inc;
        }
        let new_inc = inc + 1;
        if !direct && new_inc.saturating_sub(self_inc) > jump {
            return self_inc;
        }
        new_inc
    }

    #[test]
    fn cairn_swim_crdt_boundary_and_parity_invariants_hold() {
        let max_valid = MAX_VALID_INCARNATION;
        let max_initial = MAX_INITIAL_INDIRECT_INCARNATION;
        let max_jump = MAX_INDIRECT_INCARNATION_JUMP;
        let max_self = MAX_INDIRECT_SELF_REFUTATION_JUMP;

        let (mv, mi, mj, ms) = (max_valid, max_initial, max_jump, max_self);
        let unseen = |s: DirectkvSwimCrdtGossipSource, st: MS, i: u64, v: u64, m: u64| {
            directkv_swim_crdt_decide_unseen_peer(s, st, i as i64, v as i64, m as i64)
        };
        assert_eq!(
            unseen(Indirect, MS::Alive, mi + 1, mv, mi),
            D::RejectIndirectJump
        );
        assert_eq!(
            unseen(Indirect, MS::Alive, mv, mv, mv),
            D::RejectIndirectJump
        );
        assert_eq!(unseen(Direct, MS::Alive, mv, mv, mi), D::AcceptUpdate);
        assert_eq!(
            unseen(Direct, MS::Suspect, mv + 1, mv, mi),
            D::RejectInvalid
        );
        assert_eq!(
            unseen(Direct, MS::Alive, u64::MAX, mv, mi),
            D::RejectInvalid
        );
        assert_eq!(unseen(Direct, MS::Dead, 0, mv, mi), D::RejectIndirectDead);
        assert_eq!(unseen(Indirect, MS::Dead, 0, mv, mi), D::RejectIndirectDead);
        let known = |s: DirectkvSwimCrdtGossipSource, cs: MS, c: u64, st: MS, i: u64, j: u64| {
            directkv_swim_crdt_decide_known_peer(s, cs, c as i64, st, i as i64, mv as i64, j as i64)
        };
        assert_eq!(
            known(Indirect, MS::Alive, 7, MS::Suspect, 7, mj),
            D::AcceptUpdate
        );
        assert_eq!(
            known(Indirect, MS::Suspect, 7, MS::Alive, 7, mj),
            D::KeepExisting
        );
        assert_eq!(
            known(Direct, MS::Suspect, 7, MS::Alive, 7, mj),
            D::AcceptUpdate
        );
        assert_eq!(
            known(Indirect, MS::Alive, 7, MS::Alive, 7, mj),
            D::KeepExisting
        );
        assert_eq!(
            known(Direct, MS::Dead, 7, MS::Alive, 7, mj),
            D::AcceptUpdate
        );
        assert_eq!(
            known(Indirect, MS::Alive, 10, MS::Suspect, 12, mj),
            D::RejectIndirectJump
        );
        assert_eq!(
            known(Indirect, MS::Alive, 10, MS::Suspect, 11, mj),
            D::AcceptUpdate
        );
        assert_eq!(
            known(Indirect, MS::Alive, mv - 1, MS::Suspect, mv, mj),
            D::AcceptUpdate
        );
        assert_eq!(
            known(Direct, MS::Alive, 1, MS::Dead, 1, mj),
            D::RejectIndirectDead
        );
        assert_eq!(
            known(Indirect, MS::Alive, 1, MS::Dead, 1, mj),
            D::RejectIndirectDead
        );
        let selfbump = |s: DirectkvSwimCrdtGossipSource, me: u64, st: MS, i: u64, v: u64| {
            directkv_swim_crdt_compute_self_refutation_incarnation(
                s, me as i64, st, i as i64, v as i64, ms as i64,
            ) as u64
        };
        assert_eq!(selfbump(Direct, 1, MS::Suspect, mv - 1, mv), mv);
        assert_eq!(selfbump(Indirect, 1, MS::Suspect, mv - 1, mv), 1);
        assert_eq!(selfbump(Direct, 1, MS::Alive, u64::MAX, mv), 1);
        assert_eq!(selfbump(Direct, mv, MS::Suspect, mv, mv), mv);
        assert_eq!(selfbump(Indirect, 1, MS::Suspect, mi, mv), mi + 1);
        assert_eq!(selfbump(Indirect, 1, MS::Suspect, mi + 1, mv), 1);
        assert_eq!(selfbump(Indirect, 1, MS::Alive, 1, mv), 1);
        let incs = [
            0,
            1,
            2,
            3,
            max_initial - 1,
            max_initial,
            max_initial + 1,
            max_valid - 2,
            max_valid - 1,
            max_valid,
            max_valid + 1,
            (1u64 << 63) - 1,
            1u64 << 63,
            (1u64 << 63) + 1,
            u64::MAX - 1,
            u64::MAX,
        ];
        let statuses = [NodeStatus::Alive, NodeStatus::Suspect, NodeStatus::Dead];
        for &mv in &[max_valid, u64::MAX, 4] {
            for (direct, source) in [(true, Direct), (false, Indirect)] {
                for &status in &statuses {
                    for &inc in &incs {
                        assert_eq!(
                            directkv_swim_crdt_decide_unseen_peer(
                                source,
                                member_status_of(status),
                                inc as i64,
                                mv as i64,
                                max_initial as i64
                            ),
                            reference_unseen(direct, status, inc, mv, max_initial),
                            "unseen parity direct={direct} status={status:?} inc={inc} mv={mv}"
                        );
                        for &cur in &incs {
                            for &cur_status in &statuses {
                                for &jump in &[0, max_jump, max_self, u64::MAX] {
                                    assert_eq!(
                                        directkv_swim_crdt_decide_known_peer(
                                            source, member_status_of(cur_status), cur as i64,
                                            member_status_of(status), inc as i64, mv as i64,
                                            jump as i64
                                        ),
                                        reference_known(
                                            direct, cur_status, cur, status, inc, mv, jump
                                        ),
                                        "known parity direct={direct} cur={cur} status={status:?} inc={inc} mv={mv} jump={jump}"
                                    );
                                }
                            }
                        }
                        for &self_inc in &incs {
                            for &jump in &[0, max_jump, max_self, u64::MAX] {
                                assert_eq!(
                                    directkv_swim_crdt_compute_self_refutation_incarnation(
                                        source, self_inc as i64, member_status_of(status),
                                        inc as i64, mv as i64, jump as i64
                                    ) as u64,
                                    reference_self(direct, self_inc, status, inc, mv, jump),
                                    "self parity direct={direct} self={self_inc} status={status:?} inc={inc} mv={mv} jump={jump}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
