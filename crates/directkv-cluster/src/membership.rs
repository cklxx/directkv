//! Decentralized SWIM Membership Table + Incarnation CRDT + Consistent Hash Ring.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use directkv_core::{ConsistentHashRing, NodeDescriptor, NodeStatus};
use parking_lot::RwLock;

/// Hard cap on retained membership descriptors (including self). When full,
/// the oldest Dead member is evicted; unverified new IDs are rejected if no
/// dead entry can be reclaimed.
pub const MAX_MEMBERS: usize = 1024;

struct TableInner {
    self_id: u32,
    ring: ConsistentHashRing,
    last_heard: HashMap<u32, Instant>,
    suspect_since: HashMap<u32, Instant>,
    dead_since: HashMap<u32, Instant>,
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
        let self_id = self_desc.node_id;
        let mut ring = ConsistentHashRing::new(128);
        ring.upsert_member(self_desc);
        let mut last_heard = HashMap::new();
        last_heard.insert(self_id, Instant::now());
        Self {
            inner: RwLock::new(TableInner {
                self_id,
                ring,
                last_heard,
                suspect_since: HashMap::new(),
                dead_since: HashMap::new(),
            }),
            suspect_timeout,
            dead_timeout,
        }
    }

    pub fn self_descriptor(&self) -> NodeDescriptor {
        let g = self.inner.read();
        g.ring.nodes[&g.self_id].clone()
    }

    pub fn ring_snapshot(&self) -> ConsistentHashRing {
        self.inner.read().ring.clone()
    }

    pub fn epoch(&self) -> u64 {
        self.inner.read().ring.epoch
    }

    pub fn all_members(&self) -> Vec<NodeDescriptor> {
        self.inner.read().ring.nodes.values().cloned().collect()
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

    /// Look up a currently known member by its control-plane UDP endpoint.
    pub fn member_by_control_addr(&self, addr: SocketAddr) -> Option<NodeDescriptor> {
        let g = self.inner.read();
        g.ring
            .nodes
            .values()
            .find(|n| n.control_addr == addr)
            .cloned()
    }

    /// Merge a remote member descriptor using SWIM incarnation CRDT rules:
    /// - Higher incarnation always wins.
    /// - Equal incarnation: Dead > Suspect > Alive.
    /// - If someone suspects/kills US, we refute by incrementing our own incarnation!
    pub fn merge_member(&self, desc: NodeDescriptor, direct_contact: bool) {
        let mut g = self.inner.write();
        let now = Instant::now();
        if merge_one_locked(&mut g, desc, direct_contact, now) {
            bump_epoch_locked(&mut g);
        }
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
        let mut g = self.inner.write();
        let now = Instant::now();
        let mut any_changed = false;
        for m in members {
            let direct = direct_id.is_some_and(|id| id == m.node_id);
            any_changed |= merge_one_locked(&mut g, m, direct, now);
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
            let last = g.last_heard.get(&id).copied().unwrap_or(now);
            let cur_status = g.ring.nodes[&id].status;

            if cur_status == NodeStatus::Alive && now.duration_since(last) > self.suspect_timeout {
                if let Some(m) = g.ring.nodes.get_mut(&id) {
                    m.status = NodeStatus::Suspect;
                    newly_suspected.push(m.clone());
                }
                g.suspect_since.insert(id, now);
                changed = true;
            } else if cur_status == NodeStatus::Suspect {
                let s_since = g.suspect_since.get(&id).copied().unwrap_or(last);
                if now.duration_since(s_since) > self.dead_timeout {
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
                    .or_else(|| g.last_heard.get(&id).copied())
                    .unwrap_or(now);
                if now.duration_since(dead_at) > dead_retention {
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
}

fn bump_epoch_locked(g: &mut TableInner) {
    g.ring.epoch = g.ring.epoch.wrapping_add(1);
    g.ring.rebuild_vnodes();
}

fn remove_member_locked(g: &mut TableInner, id: u32) {
    g.ring.nodes.remove(&id);
    g.last_heard.remove(&id);
    g.suspect_since.remove(&id);
    g.dead_since.remove(&id);
}

fn try_evict_oldest_locked(g: &mut TableInner, status: NodeStatus) -> bool {
    let self_id = g.self_id;
    let victim = g
        .ring
        .nodes
        .iter()
        .filter(|(&id, n)| id != self_id && n.status == status)
        .map(|(&id, _)| {
            let since = match status {
                NodeStatus::Dead => g
                    .dead_since
                    .get(&id)
                    .copied()
                    .or_else(|| g.suspect_since.get(&id).copied())
                    .or_else(|| g.last_heard.get(&id).copied()),
                NodeStatus::Suspect => g
                    .suspect_since
                    .get(&id)
                    .copied()
                    .or_else(|| g.last_heard.get(&id).copied()),
                NodeStatus::Alive => g.last_heard.get(&id).copied(),
            }
            .unwrap_or_else(Instant::now);
            (since, id)
        })
        .min_by_key(|&(since, id)| (since, id))
        .map(|(_, id)| id);
    match victim {
        Some(id) => {
            remove_member_locked(g, id);
            true
        }
        None => false,
    }
}

/// Merge one descriptor into the table. Returns `true` when the ring contents
/// changed and vnodes must be rebuilt by the caller.
fn merge_one_locked(
    g: &mut TableInner,
    desc: NodeDescriptor,
    direct_contact: bool,
    now: Instant,
) -> bool {
    let self_id = g.self_id;
    if desc.node_id == self_id {
        // Reject descriptors that would saturate/wrap incarnation arithmetic.
        if desc.incarnation == u64::MAX {
            return false;
        }
        let Some(me) = g.ring.nodes.get_mut(&self_id) else {
            return false;
        };
        if desc.status != NodeStatus::Alive {
            // Refute suspicion only when it is at least as fresh as our state.
            if desc.incarnation >= me.incarnation {
                me.incarnation = desc.incarnation.saturating_add(1);
                me.status = NodeStatus::Alive;
                return true;
            }
            return false;
        }
        if desc.incarnation > me.incarnation {
            // A peer still remembers an older Alive incarnation for us (e.g. we
            // restarted). Outbid it so peers accept our new descriptor instead
            // of wedging on the stale high incarnation.
            me.incarnation = desc.incarnation.saturating_add(1);
            me.status = NodeStatus::Alive;
            return true;
        }
        return false;
    }

    let prev = g.ring.nodes.get(&desc.node_id).cloned();
    if prev.is_none()
        && g.ring
            .nodes
            .values()
            .any(|m| m.node_id != desc.node_id && m.control_addr == desc.control_addr)
    {
        // One control endpoint may only own one node identity, so a single
        // spoofed source cannot fill the bounded table with fake node_ids.
        return false;
    }
    if prev.is_none() && g.ring.nodes.len() >= MAX_MEMBERS {
        // Bounded table: reclaim the oldest Dead entry first. Verified direct
        // contacts may also replace an oldest Suspect; otherwise new
        // descriptors are rejected so the table can never grow unbounded.
        if !try_evict_oldest_locked(g, NodeStatus::Dead) && direct_contact {
            let _ = try_evict_oldest_locked(g, NodeStatus::Suspect);
        }
        if g.ring.nodes.len() >= MAX_MEMBERS {
            return false;
        }
    }
    let accept = match &prev {
        None => true,
        Some(cur) => {
            if desc.incarnation > cur.incarnation {
                true
            } else if desc.incarnation == cur.incarnation {
                status_rank(desc.status) > status_rank(cur.status)
                    || (direct_contact
                        && desc.status == NodeStatus::Alive
                        && cur.status == NodeStatus::Alive)
            } else {
                false
            }
        }
    };

    if direct_contact && desc.status == NodeStatus::Alive {
        g.last_heard.insert(desc.node_id, now);
        g.suspect_since.remove(&desc.node_id);
        g.dead_since.remove(&desc.node_id);
    }

    if !accept {
        return false;
    }

    let higher_incarnation = prev
        .as_ref()
        .is_none_or(|cur| desc.incarnation > cur.incarnation);
    if desc.status == NodeStatus::Alive {
        if higher_incarnation {
            // Higher-incarnation Alive is a refutation of prior suspicion/death:
            // reset the liveness timestamp instead of leaving a stale entry.
            g.last_heard.insert(desc.node_id, now);
        } else {
            g.last_heard.entry(desc.node_id).or_insert(now);
        }
        g.suspect_since.remove(&desc.node_id);
        g.dead_since.remove(&desc.node_id);
    } else if desc.status == NodeStatus::Suspect {
        g.suspect_since.entry(desc.node_id).or_insert(now);
        g.dead_since.remove(&desc.node_id);
    } else {
        g.dead_since.entry(desc.node_id).or_insert(now);
    }

    if prev.as_ref().is_none_or(|cur| cur != &desc) {
        g.ring.nodes.insert(desc.node_id, desc);
        true
    } else {
        false
    }
}

#[inline]
fn status_rank(s: NodeStatus) -> u8 {
    match s {
        NodeStatus::Alive => 1,
        NodeStatus::Suspect => 2,
        NodeStatus::Dead => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(node_id: u32, incarnation: u64, status: NodeStatus) -> NodeDescriptor {
        NodeDescriptor {
            node_id,
            arena_id: node_id as u64,
            incarnation,
            status,
            control_addr: format!("127.0.0.1:{}", 17000 + node_id).parse().unwrap(),
            data_addr: format!("127.0.0.1:{}", 18000 + node_id).parse().unwrap(),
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
    fn higher_incarnation_alive_refutation_resets_last_heard_and_clears_suspect() {
        let t = table();
        t.merge_member(desc(2, 1, NodeStatus::Suspect), false);
        {
            let mut g = t.inner.write();
            let stale = Instant::now()
                .checked_sub(Duration::from_secs(60))
                .unwrap_or_else(|| Instant::now() - Duration::from_millis(10));
            g.last_heard.insert(2, stale);
            g.suspect_since
                .insert(2, Instant::now() - Duration::from_millis(500));
        }

        let before = Instant::now();
        t.merge_member(desc(2, 2, NodeStatus::Alive), false);

        let snap = t.ring_snapshot();
        let peer = snap.get_node(2).unwrap();
        assert_eq!(peer.status, NodeStatus::Alive);
        assert_eq!(peer.incarnation, 2);
        let g = t.inner.read();
        let heard = *g.last_heard.get(&2).unwrap();
        assert!(
            heard >= before,
            "higher-incarnation Alive refutation must reset last_heard"
        );
        assert!(
            !g.suspect_since.contains_key(&2),
            "suspect_since must be cleared on refutation"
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
        t.merge_member(desc(dead_id, 2, NodeStatus::Dead), false);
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
        t.merge_member(desc(2, 2, NodeStatus::Dead), false);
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
}
