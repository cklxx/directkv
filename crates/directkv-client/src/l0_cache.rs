//! Sharded L0 Client-Side DRAM Cache for ultra-hot LLM system-prompt KV blocks.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use directkv_core::BlockKey;
use parking_lot::RwLock;

const NUM_SHARDS: usize = 64;

struct Shard {
    map: HashMap<BlockKey, (Arc<Vec<u8>>, u32)>,
    order: VecDeque<BlockKey>,
    bytes: usize,
    max_bytes: usize,
}

impl Shard {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_bytes,
        }
    }

    fn insert(&mut self, key: BlockKey, data: Vec<u8>, crc: u32) {
        if self.max_bytes == 0 || data.len() > self.max_bytes {
            return;
        }
        if let Some((old, _)) = self.map.remove(&key) {
            self.bytes = self.bytes.saturating_sub(old.len());
            // Refresh must move the key to MRU instead of leaving a stale
            // entry in `order` that would push out live MRU keys later.
            self.order.retain(|k| *k != key);
        }
        while self.bytes + data.len() > self.max_bytes {
            if let Some(ev) = self.order.pop_front() {
                if let Some((v, _)) = self.map.remove(&ev) {
                    self.bytes = self.bytes.saturating_sub(v.len());
                }
            } else {
                break;
            }
        }
        self.bytes += data.len();
        self.map.insert(key, (Arc::new(data), crc));
        self.order.push_back(key);
    }
}

pub struct L0ClientCache {
    shards: Vec<RwLock<Shard>>,
}

impl L0ClientCache {
    pub fn new(total_capacity_bytes: usize) -> Self {
        let per_shard = total_capacity_bytes / NUM_SHARDS;
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(RwLock::new(Shard::new(per_shard)));
        }
        Self { shards }
    }

    #[inline]
    fn shard_idx(key: BlockKey) -> usize {
        (key.lo as usize) & (NUM_SHARDS - 1)
    }

    pub fn get(&self, key: BlockKey, out: &mut Vec<u8>) -> Option<u32> {
        let g = self.shards[Self::shard_idx(key)].read();
        if let Some((buf, crc)) = g.map.get(&key) {
            out.clear();
            out.extend_from_slice(buf);
            Some(*crc)
        } else {
            None
        }
    }

    pub fn put(&self, key: BlockKey, data: Vec<u8>, crc: u32) {
        self.shards[Self::shard_idx(key)]
            .write()
            .insert(key, data, crc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_moves_key_to_mru_and_does_not_leak_order_entries() {
        // Per-shard capacity = 100 bytes; keys share shard 0 (`lo & 63 == 0`).
        let cache = L0ClientCache::new(64 * 100);
        let key = |lo: u64, tag: u8| BlockKey {
            lo: lo & !63,
            hi: tag as u64,
        };
        let a = key(0, 0xA);
        let b = key(64, 0xB);
        let c = key(128, 0xC);
        // Sanity: all three hash to the same shard.
        assert_eq!(L0ClientCache::shard_idx(a), 0);
        assert_eq!(L0ClientCache::shard_idx(b), 0);
        assert_eq!(L0ClientCache::shard_idx(c), 0);

        let payload = |tag: u8| vec![tag; 50];
        cache.put(a, payload(0xA), 1);
        cache.put(b, payload(0xB), 2);
        // Refresh A -> A becomes MRU, B is now LRU.
        cache.put(a, payload(0xA), 3);
        // Inserting C must evict B, not A.
        cache.put(c, payload(0xC), 4);

        let mut out = Vec::new();
        assert!(cache.get(b, &mut out).is_none(), "B must be evicted");
        assert_eq!(cache.get(a, &mut out), Some(3), "A must stay live");
        assert_eq!(out, payload(0xA));
        assert_eq!(cache.get(c, &mut out), Some(4), "C must stay live");
        assert_eq!(out, payload(0xC));

        // The per-shard LRU queue must have no stale duplicate entries.
        let shard = cache.shards[0].read();
        assert_eq!(shard.order.len(), shard.map.len());
        assert_eq!(shard.bytes, 100);
    }
}
