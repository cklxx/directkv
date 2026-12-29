//! Sharded L0 Client-Side DRAM Cache for ultra-hot LLM system-prompt KV blocks.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use directkv_core::BlockKey;
use parking_lot::RwLock;

const NUM_SHARDS: usize = 64;
/// Minimum per-entry accounting overhead (key + map/LRU metadata) so zero-byte
/// values cannot grow the cache map without bound.
const ENTRY_OVERHEAD: usize = 64;
/// Default freshness TTL for cached L0 entries.
pub const DEFAULT_L0_TTL: Duration = Duration::from_secs(30);
/// Bound on retained per-shard removed-key HLC watermarks.
const MAX_REMOVED_HLC_PER_SHARD: usize = 4096;

#[inline]
fn entry_cost(len: usize) -> usize {
    len.saturating_add(ENTRY_OVERHEAD)
}

struct CacheEntry {
    data: Box<[u8]>,
    crc: u32,
    hlc_ts: u64,
    inserted: Instant,
    seq: u64,
}

struct Shard {
    map: HashMap<BlockKey, CacheEntry>,
    order: VecDeque<(BlockKey, u64)>,
    next_seq: u64,
    bytes: usize,
    max_bytes: usize,
    ttl: Duration,
    /// High-water HLC watermark for keys removed/invalidated (e.g. by a
    /// tombstone, stale PUT rejection, or expiry) so a slow older GET cannot
    /// re-populate the cache below the observed removal HLC.
    removed_hlc: HashMap<BlockKey, u64>,
}

impl Shard {
    fn new(max_bytes: usize, ttl: Duration) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            next_seq: 0,
            bytes: 0,
            max_bytes,
            ttl,
            removed_hlc: HashMap::new(),
        }
    }

    #[inline]
    fn is_expired(&self, entry: &CacheEntry, now: Instant) -> bool {
        now.saturating_duration_since(entry.inserted) >= self.ttl
    }

    #[inline]
    fn prune_order(&mut self) {
        if self.map.is_empty() {
            self.order.clear();
            return;
        }
        while let Some(&(k, seq)) = self.order.front() {
            if self.map.get(&k).is_some_and(|e| e.seq == seq) {
                break;
            }
            self.order.pop_front();
        }
        // Amortized O(1) compaction: only scan when stale duplicates exceed live entries.
        if self.order.len() > self.map.len().saturating_mul(2).max(16) {
            let map = &self.map;
            self.order
                .retain(|&(k, seq)| map.get(&k).is_some_and(|e| e.seq == seq));
        }
    }

    fn insert(&mut self, key: BlockKey, data: Vec<u8>, crc: u32, hlc_ts: u64) {
        // Monotonic by HLC: never let a slower older read overwrite a newer
        // cached value, and reject inserts at/below a recorded removal
        // watermark (e.g. after a tombstone or stale-put invalidation).
        if let Some(&removed) = self.removed_hlc.get(&key) {
            if hlc_ts <= removed {
                return;
            }
        }
        if let Some(existing) = self.map.get(&key) {
            if existing.hlc_ts > hlc_ts || (existing.hlc_ts == hlc_ts && existing.crc != crc) {
                return;
            }
        }
        let cost = entry_cost(data.len());
        if self.max_bytes == 0 || cost > self.max_bytes {
            // An oversized refresh must invalidate any stale cached entry for
            // this key rather than leaving the older value live.
            self.remove_at(key, hlc_ts);
            return;
        }
        let data = data.into_boxed_slice();
        if let Some(old) = self.map.remove(&key) {
            self.bytes = self.bytes.saturating_sub(entry_cost(old.data.len()));
        }
        while self.bytes.saturating_add(cost) > self.max_bytes {
            let Some((ev_key, ev_seq)) = self.order.pop_front() else {
                break;
            };
            if self.map.get(&ev_key).is_some_and(|e| e.seq == ev_seq) {
                if let Some(old) = self.map.remove(&ev_key) {
                    self.bytes = self.bytes.saturating_sub(entry_cost(old.data.len()));
                }
            }
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.bytes = self.bytes.saturating_add(cost);
        self.map.insert(
            key,
            CacheEntry {
                data,
                crc,
                hlc_ts,
                inserted: Instant::now(),
                seq,
            },
        );
        self.order.push_back((key, seq));
        self.removed_hlc.remove(&key);
        self.prune_order();
    }

    fn record_removed_hlc(&mut self, key: BlockKey, hlc_ts: u64) {
        if hlc_ts == 0 {
            return;
        }
        let cur = self.removed_hlc.get(&key).copied().unwrap_or(0);
        if hlc_ts > cur {
            self.removed_hlc.insert(key, hlc_ts);
        }
        if self.removed_hlc.len() > MAX_REMOVED_HLC_PER_SHARD {
            if let Some(victim) = self
                .removed_hlc
                .iter()
                .filter(|(&k, _)| k != key)
                .min_by_key(|(_, &v)| v)
                .map(|(&k, _)| k)
            {
                self.removed_hlc.remove(&victim);
            }
        }
    }

    /// Remove `key` and record `hlc_ts` (plus any evicted entry's HLC) as a
    /// monotonic removal watermark. An existing cached entry is only evicted
    /// when its HLC is at or below `hlc_ts` (or when `hlc_ts == 0`, meaning an
    /// unconditional explicit invalidation): an older tombstone/removal must
    /// never evict a newer cached value.
    fn remove_at(&mut self, key: BlockKey, hlc_ts: u64) -> bool {
        let mut evicted = false;
        let mut entry_hlc = 0u64;
        if self
            .map
            .get(&key)
            .is_some_and(|old| hlc_ts == 0 || old.hlc_ts <= hlc_ts)
        {
            if let Some(old) = self.map.remove(&key) {
                self.bytes = self.bytes.saturating_sub(entry_cost(old.data.len()));
                self.prune_order();
                entry_hlc = old.hlc_ts;
                evicted = true;
            }
        }
        let watermark = if hlc_ts == 0 {
            entry_hlc
        } else {
            entry_hlc.max(hlc_ts)
        };
        if watermark > 0 {
            self.record_removed_hlc(key, watermark);
        }
        evicted
    }

    /// Reclaim an entry (e.g. expired) without recording a removal watermark,
    /// so an unchanged hot key at the same HLC can be cached again.
    fn evict_entry(&mut self, key: BlockKey) -> Option<CacheEntry> {
        let old = self.map.remove(&key)?;
        self.bytes = self.bytes.saturating_sub(entry_cost(old.data.len()));
        self.prune_order();
        Some(old)
    }
}

pub struct L0ClientCache {
    shards: Vec<RwLock<Shard>>,
}

impl L0ClientCache {
    pub fn new(total_capacity_bytes: usize) -> Self {
        Self::with_ttl(total_capacity_bytes, DEFAULT_L0_TTL)
    }

    /// Create a cache whose entries expire after `ttl` (zero disables reuse).
    pub fn with_ttl(total_capacity_bytes: usize, ttl: Duration) -> Self {
        let per_shard = total_capacity_bytes / NUM_SHARDS;
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(RwLock::new(Shard::new(per_shard, ttl)));
        }
        Self { shards }
    }

    #[inline]
    fn shard_idx(key: BlockKey) -> usize {
        (key.lo as usize) & (NUM_SHARDS - 1)
    }

    /// Return `(crc32c, hlc_ts)` and copy the payload if the entry is fresh.
    pub fn get(&self, key: BlockKey, out: &mut Vec<u8>) -> Option<(u32, u64)> {
        let idx = Self::shard_idx(key);
        {
            let g = self.shards[idx].read();
            if let Some(entry) = g.map.get(&key) {
                if !g.is_expired(entry, Instant::now()) {
                    out.clear();
                    out.extend_from_slice(&entry.data);
                    return Some((entry.crc, entry.hlc_ts));
                }
            } else {
                return None;
            }
        }
        // Expired entry: re-check under the write lock. A concurrent `put`
        // may have refreshed this entry between the read lock release and the
        // write lock acquisition; serve that fresh entry instead of returning
        // a spurious miss.
        self.recheck_after_expired(idx, key, out)
    }

    /// Slow path after the read lock observed an expired (or vanished) entry:
    /// under the shard write lock, return a concurrently refreshed fresh entry
    /// or reclaim an expired one.
    fn recheck_after_expired(
        &self,
        idx: usize,
        key: BlockKey,
        out: &mut Vec<u8>,
    ) -> Option<(u32, u64)> {
        let mut g = self.shards[idx].write();
        let now = Instant::now();
        match g.map.get(&key) {
            Some(entry) if !g.is_expired(entry, now) => {
                out.clear();
                out.extend_from_slice(&entry.data);
                Some((entry.crc, entry.hlc_ts))
            }
            Some(_) => {
                g.evict_entry(key);
                None
            }
            None => None,
        }
    }

    pub fn put(&self, key: BlockKey, data: Vec<u8>, crc: u32, hlc_ts: u64) {
        self.shards[Self::shard_idx(key)]
            .write()
            .insert(key, data, crc, hlc_ts);
    }

    pub fn remove(&self, key: BlockKey) {
        self.remove_at(key, 0);
    }

    /// Remove `key` and record `hlc_ts` (and any cached entry's HLC) as a
    /// high-water watermark that rejects stale future inserts at or below it.
    pub fn remove_at(&self, key: BlockKey, hlc_ts: u64) {
        self.shards[Self::shard_idx(key)]
            .write()
            .remove_at(key, hlc_ts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_moves_key_to_mru_and_does_not_leak_order_entries() {
        // Per-shard capacity = 400 bytes; keys share shard 0 (`lo & 63 == 0`).
        let cache = L0ClientCache::new(64 * 400);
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

        let payload = |tag: u8| vec![tag; 100];
        cache.put(a, payload(0xA), 1, 10);
        cache.put(b, payload(0xB), 2, 20);
        // Refresh A -> A becomes MRU, B is now LRU.
        cache.put(a, payload(0xA), 3, 30);
        // Inserting C must evict B, not A.
        cache.put(c, payload(0xC), 4, 40);

        let mut out = Vec::new();
        assert!(cache.get(b, &mut out).is_none(), "B must be evicted");
        assert_eq!(cache.get(a, &mut out), Some((3, 30)), "A must stay live");
        assert_eq!(out, payload(0xA));
        assert_eq!(cache.get(c, &mut out), Some((4, 40)), "C must stay live");
        assert_eq!(out, payload(0xC));

        // The per-shard LRU queue must have no stale duplicate entries.
        let shard = cache.shards[0].read();
        assert_eq!(shard.order.len(), shard.map.len());
        assert_eq!(shard.bytes, 2 * entry_cost(100));
    }

    #[test]
    fn zero_byte_values_are_bounded_by_minimum_entry_cost() {
        // Per-shard capacity = 128 bytes => at most 2 zero-byte entries/shard.
        let cache = L0ClientCache::new(64 * 128);
        for i in 0..100u64 {
            let key = BlockKey { lo: 0, hi: i + 1 };
            assert_eq!(L0ClientCache::shard_idx(key), 0);
            cache.put(key, Vec::new(), i as u32, 500 + i);
        }
        let shard = cache.shards[0].read();
        assert!(shard.map.len() <= 2, "zero-byte entries must be bounded");
        assert_eq!(shard.order.len(), shard.map.len());
        assert_eq!(shard.bytes, shard.map.len() * ENTRY_OVERHEAD);
    }

    #[test]
    fn stores_hlc_and_invalidates_on_remove() {
        let cache = L0ClientCache::new(64 * 1024);
        let key = BlockKey { lo: 7, hi: 9 };
        cache.put(key, vec![1, 2, 3], 0xABCD, 4242);
        let mut out = Vec::new();
        assert_eq!(cache.get(key, &mut out), Some((0xABCD, 4242)));
        assert_eq!(out, vec![1, 2, 3]);
        cache.remove(key);
        assert_eq!(cache.get(key, &mut out), None);
        // Removing a missing key is a no-op.
        cache.remove(key);
    }

    #[test]
    fn oversized_refresh_removes_stale_cached_entry() {
        // Per-shard capacity = 400 bytes; key hashes to shard 0.
        let cache = L0ClientCache::new(64 * 400);
        let key = BlockKey { lo: 0, hi: 0xAA };
        assert_eq!(L0ClientCache::shard_idx(key), 0);
        cache.put(key, vec![1u8; 64], 11, 1);
        let mut out = Vec::new();
        assert_eq!(cache.get(key, &mut out), Some((11, 1)));
        assert_eq!(out, vec![1u8; 64]);

        // Oversized refresh for the same key exceeds the per-shard capacity
        // and must invalidate the stale value instead of retaining it.
        cache.put(key, vec![2u8; 400], 22, 2);
        assert!(
            cache.get(key, &mut out).is_none(),
            "oversized refresh must evict stale cached entry"
        );
        let shard = cache.shards[0].read();
        assert!(shard.map.is_empty());
        assert_eq!(shard.bytes, 0);
        assert!(shard.order.is_empty());
    }

    #[test]
    fn ttl_expires_stale_entries_and_reclaims_accounting() {
        let cache = L0ClientCache::with_ttl(64 * 1024, Duration::from_millis(40));
        let key = BlockKey { lo: 5, hi: 5 };
        cache.put(key, vec![9u8; 64], 7, 88);
        let mut out = Vec::new();
        assert_eq!(cache.get(key, &mut out), Some((7, 88)));
        std::thread::sleep(Duration::from_millis(70));
        assert_eq!(
            cache.get(key, &mut out),
            None,
            "entry older than configured TTL must not be served"
        );
        let shard = cache.shards[L0ClientCache::shard_idx(key)].read();
        assert!(shard.map.is_empty());
        assert_eq!(shard.bytes, 0);
        assert!(shard.order.is_empty());
    }

    #[test]
    fn expired_entry_can_be_recached_at_same_hlc() {
        let cache = L0ClientCache::with_ttl(64 * 1024, Duration::from_millis(30));
        let key = BlockKey { lo: 6, hi: 6 };
        let payload = vec![0x5Au8; 48];
        let crc = 0x1234;
        let hlc = 777u64;
        cache.put(key, payload.clone(), crc, hlc);
        let mut out = Vec::new();
        assert_eq!(cache.get(key, &mut out), Some((crc, hlc)));
        std::thread::sleep(Duration::from_millis(60));
        assert!(
            cache.get(key, &mut out).is_none(),
            "expired entry must be served as a miss"
        );
        // TTL expiry is not a removal/tombstone: the unchanged hot key at the
        // exact same HLC must be cacheable again.
        cache.put(key, payload.clone(), crc, hlc);
        assert_eq!(
            cache.get(key, &mut out),
            Some((crc, hlc)),
            "expired key must be re-cacheable at the same HLC"
        );
        assert_eq!(out, payload);
    }

    #[test]
    fn older_remove_at_does_not_evict_newer_cached_entry() {
        let cache = L0ClientCache::new(64 * 1024);
        let key = BlockKey { lo: 8, hi: 8 };
        let mut out = Vec::new();
        cache.put(key, vec![7u8; 32], 77, 500);
        assert_eq!(cache.get(key, &mut out), Some((77, 500)));

        // An older removal/tombstone (@300) must not evict the newer value @500.
        cache.remove_at(key, 300);
        assert_eq!(
            cache.get(key, &mut out),
            Some((77, 500)),
            "older remove_at must not evict a newer cached entry"
        );
        assert_eq!(out, vec![7u8; 32]);

        // A matching newer removal does evict and records the watermark.
        cache.remove_at(key, 500);
        assert!(cache.get(key, &mut out).is_none());
        cache.put(key, vec![8u8; 32], 88, 500);
        assert!(
            cache.get(key, &mut out).is_none(),
            "insert at/below the removal watermark must be rejected"
        );
        cache.put(key, vec![9u8; 32], 99, 501);
        assert_eq!(cache.get(key, &mut out), Some((99, 501)));
    }

    #[test]
    fn slow_older_get_cannot_overwrite_newer_put_and_removal_watermark_is_monotonic() {
        let cache = L0ClientCache::new(64 * 1024);
        let key = BlockKey { lo: 11, hi: 13 };
        let mut out = Vec::new();
        // Newer PUT @200 cached first.
        cache.put(key, vec![2u8; 8], 200, 200);
        // Slow older GET @100 completes later and must not overwrite @200.
        cache.put(key, vec![1u8; 8], 100, 100);
        assert_eq!(cache.get(key, &mut out), Some((200, 200)));
        assert_eq!(out, vec![2u8; 8]);

        // Tombstone/removal at @300 records a watermark: inserts at <=300 are
        // rejected so stale reads cannot resurrect the cached value.
        cache.remove_at(key, 300);
        assert!(cache.get(key, &mut out).is_none());
        cache.put(key, vec![3u8; 8], 300, 300);
        assert!(cache.get(key, &mut out).is_none());
        cache.put(key, vec![4u8; 8], 301, 301);
        assert_eq!(cache.get(key, &mut out), Some((301, 301)));
        assert_eq!(out, vec![4u8; 8]);

        // Same-HLC differing payload is a conflicting tie: keep the incumbent.
        cache.put(key, vec![5u8; 8], 999, 301);
        assert_eq!(cache.get(key, &mut out), Some((301, 301)));
        assert_eq!(out, vec![4u8; 8]);
        for i in 0..(MAX_REMOVED_HLC_PER_SHARD as u64 + 64) {
            cache.remove_at(BlockKey { lo: 0, hi: i + 1 }, 1_000 + i);
        }
        assert!(cache.shards[0].read().removed_hlc.len() <= MAX_REMOVED_HLC_PER_SHARD);
    }

    #[test]
    fn write_lock_recheck_returns_concurrently_refreshed_entry() {
        let cache = L0ClientCache::with_ttl(64 * 1024, Duration::from_secs(30));
        let key = BlockKey { lo: 9, hi: 9 };
        let idx = L0ClientCache::shard_idx(key);
        // Simulate `get` having observed an expired entry, then a concurrent
        // `put` refreshing the key before the write-lock re-check runs.
        cache.put(key, vec![1, 2, 3], 0x11, 5);
        let mut out = Vec::new();
        assert_eq!(
            cache.recheck_after_expired(idx, key, &mut out),
            Some((0x11, 5)),
            "fresh entry refreshed under the write lock must not be dropped as a miss"
        );
        assert_eq!(out, vec![1, 2, 3]);

        // Genuinely expired entries are still reclaimed with a miss.
        let short = L0ClientCache::with_ttl(64 * 1024, Duration::from_millis(20));
        short.put(key, vec![4, 5], 0x22, 6);
        std::thread::sleep(Duration::from_millis(40));
        let mut out = Vec::new();
        assert_eq!(short.recheck_after_expired(idx, key, &mut out), None);
        let shard = short.shards[idx].read();
        assert!(shard.map.is_empty());
        assert_eq!(shard.bytes, 0);
    }

    #[test]
    fn insert_shrinks_spare_vec_capacity_to_match_budget() {
        let cache = L0ClientCache::new(64 * 1024);
        let key = BlockKey { lo: 1, hi: 2 };
        let mut val = Vec::with_capacity(64 * 1024);
        val.extend_from_slice(b"tiny");
        cache.put(key, val, 1, 1);
        let shard = cache.shards[L0ClientCache::shard_idx(key)].read();
        let entry = shard.map.get(&key).expect("entry stored");
        assert_eq!(entry.data.len(), 4);
        assert_eq!(shard.bytes, entry_cost(4));
    }

    #[test]
    fn repeated_hot_key_refresh_keeps_order_queue_bounded() {
        let cache = L0ClientCache::new(64 * 4096);
        let cold = BlockKey { lo: 0, hi: 1 };
        let hot = BlockKey { lo: 64, hi: 2 };
        assert_eq!(L0ClientCache::shard_idx(cold), 0);
        assert_eq!(L0ClientCache::shard_idx(hot), 0);

        cache.put(cold, vec![1u8; 64], 1, 1);
        for i in 0..500u64 {
            cache.put(hot, vec![2u8; 64], i as u32, i + 2);
        }
        let shard = cache.shards[0].read();
        assert_eq!(shard.map.len(), 2);
        assert!(
            shard.order.len() <= 32,
            "stale generation entries must stay bounded, got {}",
            shard.order.len()
        );
    }
}
