//! Sharded L0 Client-Side DRAM Cache for ultra-hot LLM system-prompt KV blocks.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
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
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl L0ClientCache {
    pub fn new(total_capacity_bytes: usize) -> Self {
        let per_shard = total_capacity_bytes / NUM_SHARDS;
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(RwLock::new(Shard::new(per_shard)));
        }
        Self {
            shards,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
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
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(*crc)
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    pub fn put(&self, key: BlockKey, data: Vec<u8>, crc: u32) {
        self.shards[Self::shard_idx(key)]
            .write()
            .insert(key, data, crc);
    }

    pub fn invalidate(&self, key: BlockKey) {
        let mut g = self.shards[Self::shard_idx(key)].write();
        if let Some((old, _)) = g.map.remove(&key) {
            g.bytes = g.bytes.saturating_sub(old.len());
        }
    }
}
