//! Content-addressed 128-bit `BlockKey` and LLM rolling `PrefixHasher`.

use std::fmt;

/// 128-bit content-addressed KV Cache block identifier.
/// Because LLM KV blocks for identical `(model_id, layer_group, token_prefix)` are
/// deterministic and immutable, 128-bit addressing enables masterless lock-free caching.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct BlockKey {
    pub lo: u64,
    pub hi: u64,
}

impl BlockKey {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };

    #[inline]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    /// 64-bit mixing token used for consistent-hash ring placement.
    #[inline]
    pub fn ring_token(&self) -> u64 {
        mix64(self.lo ^ self.hi.rotate_left(29))
    }

    /// Bucket index in a power-of-two directory table.
    #[inline]
    pub fn bucket_index(&self, num_buckets: usize) -> usize {
        debug_assert!(num_buckets.is_power_of_two());
        (self.lo as usize) & (num_buckets - 1)
    }

    /// Deterministic primary slot index for optimistic 1-hop direct RDMA read.
    #[inline]
    pub fn primary_slot(&self, num_slots: usize) -> usize {
        (mix64(self.hi ^ self.lo.rotate_right(17)) as usize) % num_slots
    }

    /// Hash arbitrary namespace + byte key into a 128-bit `BlockKey`.
    pub fn from_bytes(namespace: u32, data: &[u8]) -> Self {
        let mut h1: u64 =
            0x9E37_79B9_7F4A_7C15 ^ (namespace as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut h2: u64 =
            0xD1B5_4A32_D192_ED03 ^ (data.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);

        let chunks = data.chunks_exact(16);
        let rem = chunks.remainder();
        for c in chunks {
            let k1 = u64::from_le_bytes(c[0..8].try_into().unwrap());
            let k2 = u64::from_le_bytes(c[8..16].try_into().unwrap());
            h1 ^= mix64(k1);
            h1 = h1
                .rotate_left(27)
                .wrapping_add(h2)
                .wrapping_mul(5)
                .wrapping_add(0x52DC_E729);
            h2 ^= mix64(k2);
            h2 = h2
                .rotate_left(31)
                .wrapping_add(h1)
                .wrapping_mul(5)
                .wrapping_add(0x3849_5AB5);
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 16];
            tail[..rem.len()].copy_from_slice(rem);
            let k1 = u64::from_le_bytes(tail[0..8].try_into().unwrap());
            let k2 = u64::from_le_bytes(tail[8..16].try_into().unwrap());
            h1 ^= mix64(k1);
            h2 ^= mix64(k2);
        }
        h1 ^= data.len() as u64;
        h2 ^= (data.len() as u64).rotate_left(32);
        h1 = h1.wrapping_add(h2);
        h2 = h2.wrapping_add(h1);
        let lo = mix64(h1);
        let hi = mix64(h2);
        // Reserve (0, 0) as empty sentinel
        if lo == 0 && hi == 0 {
            Self { lo: 1, hi: 0 }
        } else {
            Self { lo, hi }
        }
    }

    #[inline]
    pub fn to_le_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.lo.to_le_bytes());
        out[8..16].copy_from_slice(&self.hi.to_le_bytes());
        out
    }

    #[inline]
    pub fn from_le_bytes(b: &[u8; 16]) -> Self {
        Self {
            lo: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            hi: u64::from_le_bytes(b[8..16].try_into().unwrap()),
        }
    }
}

impl fmt::Debug for BlockKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlockKey({:016x}{:016x})", self.hi, self.lo)
    }
}

impl fmt::Display for BlockKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}{:016x}", self.hi, self.lo)
    }
}

#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Rolling LLM KV Cache Prefix Hasher.
/// Chains parent block hashes with each fixed-size token block (`block_tokens`, e.g. 16 or 64)
/// so shared system prompts and multi-turn conversation prefixes map to identical `BlockKey`s.
pub struct PrefixHasher {
    model_id: u32,
    layer_group: u16,
    block_tokens: usize,
}

impl PrefixHasher {
    pub fn new(model_id: u32, layer_group: u16, block_tokens: usize) -> Self {
        assert!(block_tokens > 0);
        Self {
            model_id,
            layer_group,
            block_tokens,
        }
    }

    pub fn hash_token_sequence(&self, tokens: &[u32]) -> Vec<BlockKey> {
        let num_blocks = tokens.len() / self.block_tokens;
        let mut keys = Vec::with_capacity(num_blocks);
        let mut parent = BlockKey::ZERO;
        let mut buf = Vec::with_capacity(24 + self.block_tokens * 4);

        for chunk in tokens.chunks_exact(self.block_tokens) {
            buf.clear();
            buf.extend_from_slice(&parent.lo.to_le_bytes());
            buf.extend_from_slice(&parent.hi.to_le_bytes());
            buf.extend_from_slice(&self.model_id.to_le_bytes());
            buf.extend_from_slice(&self.layer_group.to_le_bytes());
            for &tok in chunk {
                buf.extend_from_slice(&tok.to_le_bytes());
            }
            let key = BlockKey::from_bytes(self.model_id, &buf);
            keys.push(key);
            parent = key;
        }
        keys
    }
}
