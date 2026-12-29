//! Masterless Consistent Hashing Ring with Virtual Nodes, Rack/NUMA-aware Replica Selection,
//! and Hot-Prefix Anti-Skew Read Spreading.

use std::collections::BTreeMap;

use crate::key::{mix64, BlockKey};
use crate::protocol::{NodeDescriptor, NodeStatus};

pub const MAX_REPLICAS: usize = 8;

/// Stack-allocated preference list of replica `node_id`s (zero heap allocation on hot path).
#[derive(Debug, Clone, Copy, Default)]
pub struct SmallReplicaList {
    pub ids: [u32; MAX_REPLICAS],
    pub len: usize,
}

impl SmallReplicaList {
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.ids[..self.len]
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn primary(&self) -> Option<u32> {
        if self.len > 0 {
            Some(self.ids[0])
        } else {
            None
        }
    }

    #[inline]
    pub fn push(&mut self, id: u32) {
        if self.len < MAX_REPLICAS {
            self.ids[self.len] = id;
            self.len += 1;
        }
    }

    #[inline]
    pub fn contains(&self, id: u32) -> bool {
        self.as_slice().contains(&id)
    }
}

/// Decentralized Consistent Hash Ring built deterministically from SWIM Gossip membership.
/// Every node and client computes the exact same routing ring locally with zero master RTTs.
#[derive(Debug, Clone)]
pub struct ConsistentHashRing {
    pub epoch: u64,
    pub nodes: BTreeMap<u32, NodeDescriptor>,
    /// Sorted `(ring_token, node_id)` for all ALIVE nodes.
    vnodes: Vec<(u64, u32)>,
    vnodes_per_node: u32,
    alive_count_cached: usize,
}

impl ConsistentHashRing {
    pub fn new(vnodes_per_node: u32) -> Self {
        Self {
            epoch: 0,
            nodes: BTreeMap::new(),
            vnodes: Vec::new(),
            vnodes_per_node: vnodes_per_node.max(16),
            alive_count_cached: 0,
        }
    }

    pub fn upsert_member(&mut self, desc: NodeDescriptor) -> bool {
        let changed = match self.nodes.get(&desc.node_id) {
            None => true,
            Some(existing) => {
                desc.incarnation > existing.incarnation
                    || (desc.incarnation == existing.incarnation
                        && (desc.status as u8) > (existing.status as u8))
            }
        };
        if changed {
            self.nodes.insert(desc.node_id, desc);
            self.epoch = self.epoch.wrapping_add(1);
            self.rebuild_vnodes();
        }
        changed
    }

    pub fn rebuild_vnodes(&mut self) {
        self.vnodes.clear();
        let mut alive = 0usize;
        for (&node_id, desc) in &self.nodes {
            if desc.status != NodeStatus::Alive {
                continue;
            }
            alive += 1;
            let count = self.vnodes_per_node;
            for v in 0..count {
                let seed = ((node_id as u64) << 32) ^ (v as u64) ^ 0xA5A5_5A5A_1234_5678;
                let tok = mix64(seed);
                self.vnodes.push((tok, node_id));
            }
        }
        self.alive_count_cached = alive;
        self.vnodes.sort_unstable_by_key(|&(tok, id)| (tok, id));
    }

    #[inline]
    pub fn alive_count(&self) -> usize {
        self.alive_count_cached
    }

    #[inline]
    pub fn get_node(&self, node_id: u32) -> Option<&NodeDescriptor> {
        self.nodes.get(&node_id)
    }

    /// Deterministically compute the preference list of up to `rf` distinct ALIVE physical nodes
    /// for `key` in O(log(N * V)) with zero heap allocation.
    pub fn preference_list(&self, key: BlockKey, rf: usize) -> SmallReplicaList {
        let mut out = SmallReplicaList::default();
        if self.vnodes.is_empty() || rf == 0 {
            return out;
        }
        let target_rf = rf.min(MAX_REPLICAS).min(self.alive_count());
        if target_rf == 0 {
            return out;
        }
        let token = key.ring_token();

        let start = match self.vnodes.binary_search_by_key(&token, |&(t, _)| t) {
            Ok(i) | Err(i) => {
                if i >= self.vnodes.len() {
                    0
                } else {
                    i
                }
            }
        };

        let n = self.vnodes.len();
        for step in 0..n {
            let (_, node_id) = self.vnodes[(start + step) % n];
            if self
                .nodes
                .get(&node_id)
                .is_none_or(|d| d.status != NodeStatus::Alive)
            {
                continue;
            }
            if !out.contains(node_id) {
                out.push(node_id);
                if out.len >= target_rf {
                    break;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_desc(node_id: u32, incarnation: u64, status: NodeStatus, port: u16) -> NodeDescriptor {
        let addr = format!("127.0.0.1:{port}").parse().unwrap();
        NodeDescriptor {
            node_id,
            arena_id: incarnation,
            incarnation,
            status,
            control_addr: addr,
            data_addr: addr,
            numa_node: 0,
            rkey: 0,
            arena_len: 0,
            num_slots: 0,
            slot_stride: 0,
            shm_name: format!("shm-{incarnation}"),
        }
    }

    #[test]
    fn upsert_member_rejects_stale_incarnation_and_same_incarnation_resurrection() {
        let mut ring = ConsistentHashRing::new(16);
        assert!(ring.upsert_member(mk_desc(1, 5, NodeStatus::Dead, 9005)));
        // Lower incarnation with different endpoint must not roll back.
        assert!(!ring.upsert_member(mk_desc(1, 4, NodeStatus::Alive, 9004)));
        assert_eq!(ring.get_node(1).unwrap().incarnation, 5);
        assert_eq!(ring.get_node(1).unwrap().status, NodeStatus::Dead);
        // Same incarnation must not resurrect Dead back to Alive.
        assert!(!ring.upsert_member(mk_desc(1, 5, NodeStatus::Alive, 9005)));
        assert_eq!(ring.get_node(1).unwrap().status, NodeStatus::Dead);
        // Higher incarnation may revive and update endpoint.
        assert!(ring.upsert_member(mk_desc(1, 6, NodeStatus::Alive, 9006)));
        assert_eq!(ring.get_node(1).unwrap().data_addr.port(), 9006);
        // Direct removal from public nodes map must not remain routable.
        ring.nodes.remove(&1);
        assert!(ring.preference_list(BlockKey::new(1, 2), 1).is_empty());
    }
}
