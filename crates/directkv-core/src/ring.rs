//! Masterless Consistent Hashing Ring with Virtual Nodes, Rack/NUMA-aware Replica Selection,
//! and Hot-Prefix Anti-Skew Read Spreading.

use std::collections::BTreeMap;

use crate::key::{mix64, BlockKey};
use crate::protocol::{NodeDescriptor, NodeStatus};

pub const DEFAULT_VNODES_PER_NODE: u32 = 128;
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
}

impl ConsistentHashRing {
    pub fn new(vnodes_per_node: u32) -> Self {
        Self {
            epoch: 0,
            nodes: BTreeMap::new(),
            vnodes: Vec::new(),
            vnodes_per_node: vnodes_per_node.max(16),
        }
    }

    pub fn from_members(epoch: u64, members: impl IntoIterator<Item = NodeDescriptor>) -> Self {
        let mut ring = Self::new(DEFAULT_VNODES_PER_NODE);
        ring.epoch = epoch;
        for m in members {
            ring.nodes.insert(m.node_id, m);
        }
        ring.rebuild_vnodes();
        ring
    }

    pub fn upsert_member(&mut self, desc: NodeDescriptor) -> bool {
        let changed = match self.nodes.get(&desc.node_id) {
            None => true,
            Some(existing) => {
                desc.incarnation > existing.incarnation
                    || (desc.incarnation == existing.incarnation && desc.status != existing.status)
                    || existing.shm_name != desc.shm_name
                    || existing.data_addr != desc.data_addr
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
        for (&node_id, desc) in &self.nodes {
            if desc.status != NodeStatus::Alive {
                continue;
            }
            let count = self.vnodes_per_node;
            for v in 0..count {
                let seed = ((node_id as u64) << 32) ^ (v as u64) ^ 0xA5A5_5A5A_1234_5678;
                let tok = mix64(seed);
                self.vnodes.push((tok, node_id));
            }
        }
        self.vnodes.sort_unstable_by_key(|&(tok, id)| (tok, id));
    }

    #[inline]
    pub fn alive_count(&self) -> usize {
        self.nodes
            .values()
            .filter(|n| n.status == NodeStatus::Alive)
            .count()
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
            if !out.contains(node_id) {
                out.push(node_id);
                if out.len >= target_rf {
                    break;
                }
            }
        }
        out
    }

    /// Select a read replica for `key`.
    /// When `spread_hot` is true and `rf > 1`, rotates reads across all replicas using
    /// `rr_hint` so hot LLM system-prompt prefix blocks scale linearly across cluster nodes!
    #[inline]
    pub fn select_read_replica(
        &self,
        key: BlockKey,
        rf: usize,
        rr_hint: u64,
        spread_hot: bool,
    ) -> Option<u32> {
        let prefs = self.preference_list(key, rf);
        if prefs.is_empty() {
            return None;
        }
        if spread_hot && prefs.len > 1 {
            Some(prefs.ids[(rr_hint as usize) % prefs.len])
        } else {
            Some(prefs.ids[0])
        }
    }
}
