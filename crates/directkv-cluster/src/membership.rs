//! Decentralized SWIM Membership Table + Incarnation CRDT + Consistent Hash Ring.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use directkv_core::{ConsistentHashRing, NodeDescriptor, NodeStatus};
use parking_lot::RwLock;

struct TableInner {
    self_id: u32,
    ring: ConsistentHashRing,
    last_heard: HashMap<u32, Instant>,
    suspect_since: HashMap<u32, Instant>,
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

    /// Merge a remote member descriptor using SWIM incarnation CRDT rules:
    /// - Higher incarnation always wins.
    /// - Equal incarnation: Dead > Suspect > Alive.
    /// - If someone suspects/kills US, we refute by incrementing our own incarnation!
    pub fn merge_member(&self, desc: NodeDescriptor, direct_contact: bool) {
        let mut g = self.inner.write();
        let now = Instant::now();

        let self_id = g.self_id;
        if desc.node_id == self_id {
            if desc.status != NodeStatus::Alive {
                // Refute suspicion immediately!
                if let Some(me) = g.ring.nodes.get_mut(&self_id) {
                    me.incarnation = me.incarnation.max(desc.incarnation).wrapping_add(1);
                    me.status = NodeStatus::Alive;
                }
                g.ring.epoch = g.ring.epoch.wrapping_add(1);
                g.ring.rebuild_vnodes();
            }
            return;
        }

        let accept = match g.ring.nodes.get(&desc.node_id) {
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
        }

        if accept {
            let changed_status_or_new = g
                .ring
                .nodes
                .get(&desc.node_id)
                .map(|c| {
                    c.status != desc.status
                        || c.incarnation != desc.incarnation
                        || c.shm_name != desc.shm_name
                        || c.arena_id != desc.arena_id
                        || c.data_addr != desc.data_addr
                })
                .unwrap_or(true);
            if desc.status == NodeStatus::Alive {
                g.last_heard.entry(desc.node_id).or_insert(now);
                g.suspect_since.remove(&desc.node_id);
            } else if desc.status == NodeStatus::Suspect {
                g.suspect_since.entry(desc.node_id).or_insert(now);
            }
            if changed_status_or_new {
                g.ring.nodes.insert(desc.node_id, desc);
                g.ring.epoch = g.ring.epoch.wrapping_add(1);
                g.ring.rebuild_vnodes();
            }
        }
    }

    pub fn mark_heard(&self, node_id: u32) {
        let mut g = self.inner.write();
        if node_id == g.self_id {
            return;
        }
        g.last_heard.insert(node_id, Instant::now());
        g.suspect_since.remove(&node_id);
        if let Some(m) = g.ring.nodes.get_mut(&node_id) {
            if m.status == NodeStatus::Suspect {
                m.status = NodeStatus::Alive;
                g.ring.epoch = g.ring.epoch.wrapping_add(1);
                g.ring.rebuild_vnodes();
            }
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
                    changed = true;
                }
            }
        }

        if changed {
            g.ring.epoch = g.ring.epoch.wrapping_add(1);
            g.ring.rebuild_vnodes();
        }
        newly_suspected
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
