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
    /// Per-key HLC floor plus optional payload CRC: removals record `None`
    /// (reject `<= hlc`), while TTL/LRU evictions record `Some(crc)` so only
    /// the exact same value at the same HLC can be re-cached.
    floor: HashMap<BlockKey, (u64, Option<u32>)>,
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
            floor: HashMap::new(),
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
        let floor = self.floor.get(&key).copied();
        let existing = self.map.get(&key);
        let cost = entry_cost(data.len());
        match crate::l0_cache_verified::directkv_l0_cache_decide_l0_insert(
            crate::l0_cache_verified::DirectkvL0CacheL0InsertReq {
                hlc_ts: hlc_ts as i64,
                crc: i64::from(crc),
                has_floor: floor.is_some(),
                floor_hlc: floor.map_or(0, |(h, _)| h) as i64,
                floor_has_crc: floor.is_some_and(|(_, c)| c.is_some()),
                floor_crc: i64::from(floor.and_then(|(_, c)| c).unwrap_or(0)),
                has_existing: existing.is_some(),
                existing_hlc: existing.map_or(0, |e| e.hlc_ts) as i64,
                existing_crc: i64::from(existing.map_or(0, |e| e.crc)),
                cost: cost as i64,
                max_bytes: self.max_bytes as i64,
            },
        ) {
            crate::l0_cache_verified::DirectkvL0CacheL0InsertDecision::Reject => return,
            crate::l0_cache_verified::DirectkvL0CacheL0InsertDecision::InvalidateOversized => {
                // An oversized refresh must invalidate any stale cached entry for
                // this key rather than leaving the older value live.
                self.remove_at(key, hlc_ts);
                return;
            }
            crate::l0_cache_verified::DirectkvL0CacheL0InsertDecision::Admit => {}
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
                let _ = self.evict_entry(ev_key);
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
        self.floor.remove(&key);
        self.prune_order();
    }

    fn record_floor(&mut self, key: BlockKey, hlc_ts: u64, crc: Option<u32>) {
        if hlc_ts == 0 {
            return;
        }
        let mut new_val = (hlc_ts, crc);
        if let Some(&(cur_hlc, cur_crc)) = self.floor.get(&key) {
            if hlc_ts < cur_hlc {
                return;
            }
            if hlc_ts == cur_hlc {
                if cur_crc.is_none() || (crc.is_some() && crc == cur_crc) {
                    return;
                }
                // Tombstone wins an equal-HLC tie; conflicting CRCs fail closed.
                new_val = (hlc_ts, None);
            }
        }
        self.floor.insert(key, new_val);
        if self.floor.len() > MAX_REMOVED_HLC_PER_SHARD {
            let rank = |v: (u64, Option<u32>)| (v.1.is_none(), v.0);
            let key_rank = rank(new_val);
            let weakest_other = self
                .floor
                .iter()
                .filter(|(&k, _)| k != key)
                .map(|(_, &v)| rank(v))
                .min();
            if weakest_other.is_none_or(|r| key_rank <= r) {
                // The incoming record (e.g. a lower-HLC tombstone) is the
                // weakest victim: drop it (the floor was already at cap, so
                // `key` had no prior floor) without evicting stronger entries.
                self.floor.remove(&key);
                return;
            }
            let target = MAX_REMOVED_HLC_PER_SHARD - MAX_REMOVED_HLC_PER_SHARD / 8;
            let remove_count = self.floor.len() - target;
            let mut victims: Vec<(BlockKey, (bool, u64))> = self
                .floor
                .iter()
                .filter(|(&k, _)| k != key)
                .map(|(&k, &v)| (k, rank(v)))
                .collect();
            victims.sort_unstable_by_key(|&(_, r)| r);
            for (vkey, _) in victims.into_iter().take(remove_count) {
                self.floor.remove(&vkey);
            }
        }
    }

    /// Remove `key` and record `hlc_ts` (plus any evicted entry's HLC) as a
    /// monotonic removal watermark. An existing cached entry is only evicted
    /// when its HLC is at or below `hlc_ts` (or when `hlc_ts == 0`, meaning an
    /// unconditional explicit invalidation): an older tombstone/removal must
    /// never evict a newer cached value.
    fn remove_at(&mut self, key: BlockKey, hlc_ts: u64) -> bool {
        let existing_hlc = self.map.get(&key).map(|old| old.hlc_ts);
        let evict_floor_hlc = self.floor.get(&key).and_then(|&(fl_hlc, c)| c.map(|_| fl_hlc));
        let dec = crate::l0_cache_verified::directkv_l0_cache_decide_l0_remove(
            hlc_ts as i64,
            existing_hlc.is_some(),
            existing_hlc.unwrap_or(0) as i64,
            evict_floor_hlc.is_some(),
            evict_floor_hlc.unwrap_or(0) as i64,
        );
        let mut evicted = false;
        if dec.should_evict {
            if let Some(old) = self.map.remove(&key) {
                self.bytes = self.bytes.saturating_sub(entry_cost(old.data.len()));
                self.prune_order();
                evicted = true;
            }
        }
        if dec.record_tombstone {
            self.record_floor(key, dec.watermark_hlc as u64, None);
        }
        evicted
    }

    /// Reclaim an entry (TTL expiry or LRU eviction) and record its HLC/CRC
    /// so only the exact same value at the same HLC can be re-cached.
    fn evict_entry(&mut self, key: BlockKey) -> Option<CacheEntry> {
        let old = self.map.remove(&key)?;
        self.bytes = self.bytes.saturating_sub(entry_cost(old.data.len()));
        self.record_floor(key, old.hlc_ts, Some(old.crc));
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
        assert!(cache.shards[0].read().floor.len() <= MAX_REMOVED_HLC_PER_SHARD);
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
    #[test]
    fn eviction_floor_rejects_stale_refill_and_different_crc_equal_hlc() {
        let cache = L0ClientCache::with_ttl(64 * 1024, Duration::from_millis(30));
        let key = BlockKey { lo: 12, hi: 12 };
        let payload = vec![0x5Au8; 48];
        cache.put(key, payload.clone(), 0x1234, 777);
        let mut out = Vec::new();
        assert_eq!(cache.get(key, &mut out), Some((0x1234, 777)));
        std::thread::sleep(Duration::from_millis(60));
        assert!(cache.get(key, &mut out).is_none());
        cache.put(key, payload.clone(), 0x1234, 776);
        assert!(cache.get(key, &mut out).is_none(), "stale GET rejected");
        cache.put(key, payload.clone(), 0x9999, 777);
        assert!(
            cache.get(key, &mut out).is_none(),
            "equal-HLC different CRC rejected"
        );
        cache.put(key, payload.clone(), 0x1234, 777);
        assert_eq!(cache.get(key, &mut out), Some((0x1234, 777)));

        // LRU eviction records the same floor semantics for the victim.
        let lru = L0ClientCache::new(64 * 400);
        let a = BlockKey { lo: 0, hi: 1 };
        let b = BlockKey { lo: 64, hi: 2 };
        let c = BlockKey { lo: 128, hi: 3 };
        lru.put(a, vec![1u8; 100], 1, 10);
        lru.put(b, vec![2u8; 100], 2, 20);
        lru.put(c, vec![3u8; 100], 3, 30);
        assert!(lru.get(a, &mut out).is_none());
        lru.put(a, vec![1u8; 100], 1, 9);
        assert!(
            lru.get(a, &mut out).is_none(),
            "LRU victim stale refill rejected"
        );
        lru.put(a, vec![1u8; 100], 9, 10);
        assert!(
            lru.get(a, &mut out).is_none(),
            "LRU victim CRC mismatch rejected"
        );
        lru.put(a, vec![1u8; 100], 1, 10);
        assert_eq!(lru.get(a, &mut out), Some((1, 10)));
    }

    #[test]
    fn floor_cap_prefers_eviction_floors_and_never_displaces_tombstones() {
        let mk = |hi: u64| BlockKey { lo: 0, hi };
        let mut shard = Shard::new(4096, Duration::from_secs(30));
        let evict = mk(MAX_REMOVED_HLC_PER_SHARD as u64 + 10);
        for i in 0..MAX_REMOVED_HLC_PER_SHARD as u64 {
            shard.record_floor(mk(i + 1), 1_000 + i, None);
        }
        shard.record_floor(evict, 9_999, Some(0xAA));
        assert_eq!(shard.floor.len(), MAX_REMOVED_HLC_PER_SHARD);
        assert!(!shard.floor.contains_key(&evict));
        assert!(shard.floor.values().all(|(_, crc)| crc.is_none()));

        let mut mixed = Shard::new(4096, Duration::from_secs(30));
        let floor_key = mk(MAX_REMOVED_HLC_PER_SHARD as u64 + 20);
        for i in 0..MAX_REMOVED_HLC_PER_SHARD as u64 - 1 {
            mixed.record_floor(mk(i + 1), 1_000 + i, None);
        }
        mixed.record_floor(floor_key, 500, Some(0xBB));
        let fresh = mk(MAX_REMOVED_HLC_PER_SHARD as u64 + 21);
        mixed.record_floor(fresh, 9_999, None);
        assert!(mixed.floor.len() <= MAX_REMOVED_HLC_PER_SHARD);
        assert!(mixed.floor.len() >= MAX_REMOVED_HLC_PER_SHARD / 2);
        assert!(!mixed.floor.contains_key(&floor_key));
        assert!(mixed.floor.contains_key(&fresh));
    }

    #[test]
    fn weaker_incoming_tombstone_does_not_evict_stronger_tombstones() {
        let mk = |hi: u64| BlockKey { lo: 0, hi };
        let mut shard = Shard::new(4096, Duration::from_secs(30));
        for i in 0..MAX_REMOVED_HLC_PER_SHARD as u64 {
            shard.record_floor(mk(i + 1), 1_000 + i, None);
        }
        let weak = mk(MAX_REMOVED_HLC_PER_SHARD as u64 + 1);
        shard.record_floor(weak, 1, None);
        assert_eq!(shard.floor.len(), MAX_REMOVED_HLC_PER_SHARD);
        assert!(!shard.floor.contains_key(&weak));
        for i in 0..MAX_REMOVED_HLC_PER_SHARD as u64 {
            assert_eq!(
                shard.floor.get(&mk(i + 1)),
                Some(&(1_000 + i, None)),
                "existing stronger tombstone must not be evicted"
            );
        }
    }

    #[test]
    fn incoming_tombstone_survives_floor_batch_prune() {
        let mk = |hi: u64| BlockKey { lo: 0, hi };
        let mut shard = Shard::new(4096, Duration::from_secs(30));
        let eviction_floors = MAX_REMOVED_HLC_PER_SHARD / 8; // 512
        for i in 0..MAX_REMOVED_HLC_PER_SHARD as u64 {
            if i < eviction_floors as u64 {
                shard.record_floor(mk(i + 1), 10, Some(0xAA));
            } else {
                shard.record_floor(mk(i + 1), 10_000 + i, None);
            }
        }
        let incoming = mk(MAX_REMOVED_HLC_PER_SHARD as u64 + 100);
        shard.record_floor(incoming, 5_000, None);
        assert_eq!(
            shard.floor.get(&incoming),
            Some(&(5_000, None)),
            "incoming tombstone ranked within the old 513-entry prune batch must stay retained"
        );
        assert_eq!(shard.floor.len(), MAX_REMOVED_HLC_PER_SHARD * 7 / 8);
    }

    #[test]
    fn explicit_remove_after_ttl_expiry_blocks_recache() {
        let cache = L0ClientCache::with_ttl(64 * 1024, Duration::from_millis(30));
        let key = BlockKey { lo: 13, hi: 13 };
        let payload = vec![0x5Au8; 48];
        cache.put(key, payload.clone(), 0x1234, 777);
        std::thread::sleep(Duration::from_millis(60));
        let mut out = Vec::new();
        assert!(cache.get(key, &mut out).is_none());
        cache.remove(key);
        cache.put(key, payload.clone(), 0x1234, 777);
        assert!(
            cache.get(key, &mut out).is_none(),
            "explicit remove after TTL expiry must block same-HLC re-caching"
        );
        cache.put(key, payload.clone(), 0x1234, 778);
        assert_eq!(cache.get(key, &mut out), Some((0x1234, 778)));
    }

    #[test]
    fn cairn_l0_cache_u64_sign_bit_and_tombstone_boundaries() {
        use crate::l0_cache_verified::{
            directkv_l0_cache_decide_l0_insert, directkv_l0_cache_decide_l0_remove,
            DirectkvL0CacheL0InsertDecision, DirectkvL0CacheL0InsertReq,
        };
        let hi = (i64::MAX as u64 + 10) as i64;
        assert_eq!(
            directkv_l0_cache_decide_l0_insert(DirectkvL0CacheL0InsertReq {
                hlc_ts: i64::MAX,
                crc: 7,
                has_floor: true,
                floor_hlc: hi,
                floor_has_crc: true,
                floor_crc: 7,
                has_existing: false,
                existing_hlc: 0,
                existing_crc: 0,
                cost: 64,
                max_bytes: 1024,
            }),
            DirectkvL0CacheL0InsertDecision::Reject
        );
        let rm = directkv_l0_cache_decide_l0_remove(i64::MAX, true, hi, false, 0);
        assert!(!rm.should_evict && rm.record_tombstone && rm.watermark_hlc == i64::MAX);
        let up = directkv_l0_cache_decide_l0_remove(0, false, 0, true, hi);
        assert!(!up.should_evict && up.record_tombstone && up.watermark_hlc == hi);
    }
}
