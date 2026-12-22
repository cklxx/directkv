//! End-to-End Hardware CRC32C & Algebraic GF(2) CRC Bridging ("CRC 桥接化").
//!
//! Key capabilities:
//! 1. **Salted Slot CRC Bridge**: Algebraically bridges `(key_lo, key_hi, slot_gen)` seed CRC
//!    with `payload_crc32c` in ~15 ns without re-scanning the payload — catches ABA / reordered
//!    one-sided RDMA DMA tears with zero extra bandwidth cost.
//! 2. **Scatter-Gather Sub-Chunk CRC Bridge**: Computes per-layer / per-4KB-page CRCs once during
//!    fused AVX-512 copy (`memcpy_crc32c`) and bridges them into a whole-block CRC32C via GF(2)
//!    matrix composition (`crc32c_bridge_chunks`) across Client <-> RDMA <-> DDR <-> NVMe tiers.
//! 3. **Incremental Prefix Chain Attestation**: Bridges whole-prompt KV prefix CRCs in O(log B).

use directkv_sys::{crc32c_bridge_chunks, crc32c_combine, crc32c_hw, memcpy_crc32c};

use crate::key::BlockKey;

/// Bridges `(BlockKey, ver_even)` with `payload_crc32c` via GF(2) shift composition
/// without re-reading the payload bytes.
pub struct SaltedSlotCrc;

impl SaltedSlotCrc {
    #[inline]
    pub fn compute(key: BlockKey, ver_even: u64, payload_crc32c: u32, payload_len: usize) -> u32 {
        let mut seed = [0u8; 24];
        seed[0..8].copy_from_slice(&key.lo.to_le_bytes());
        seed[8..16].copy_from_slice(&key.hi.to_le_bytes());
        seed[16..24].copy_from_slice(&ver_even.to_le_bytes());
        let seed_crc = crc32c_hw(&seed);
        crc32c_combine(seed_crc, payload_crc32c, payload_len)
    }
}

/// Manifest carrying per-subchunk CRCs (e.g., per LLM KV layer or per 4KB NVMe page)
/// alongside the algebraically bridged whole-block CRC32C.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrcBridgeManifest {
    pub subchunk_size: usize,
    pub total_len: usize,
    pub sub_crcs: Vec<u32>,
    pub sub_lens: Vec<usize>,
    pub whole_crc32c: u32,
}

impl CrcBridgeManifest {
    /// Build a manifest from contiguous data in one pass per subchunk, then algebraically
    /// bridge the subchunk CRCs into `whole_crc32c`.
    pub fn from_contiguous(data: &[u8], subchunk_size: usize) -> Self {
        let cs = subchunk_size.max(4096);
        let mut sub_crcs = Vec::with_capacity((data.len() + cs - 1) / cs);
        let mut sub_lens = Vec::with_capacity(sub_crcs.capacity());
        for chunk in data.chunks(cs) {
            sub_crcs.push(crc32c_hw(chunk));
            sub_lens.push(chunk.len());
        }
        let whole_crc32c = crc32c_bridge_chunks(&sub_crcs, &sub_lens);
        Self {
            subchunk_size: cs,
            total_len: data.len(),
            sub_crcs,
            sub_lens,
            whole_crc32c,
        }
    }

    /// Fused scatter-gather copy + CRC bridge: copies scattered slices (e.g. K/V tensors across
    /// layers) into a single contiguous RDMA/DDR destination buffer while computing per-slice CRCs
    /// in the same memory pass, then algebraically bridges the whole-block CRC32C.
    pub fn gather_copy_and_bridge(dst: &mut [u8], slices: &[&[u8]], non_temporal: bool) -> Self {
        let mut sub_crcs = Vec::with_capacity(slices.len());
        let mut sub_lens = Vec::with_capacity(slices.len());
        let mut off = 0usize;
        for s in slices {
            let crc = memcpy_crc32c(&mut dst[off..off + s.len()], s, non_temporal);
            sub_crcs.push(crc);
            sub_lens.push(s.len());
            off += s.len();
        }
        let whole_crc32c = crc32c_bridge_chunks(&sub_crcs, &sub_lens);
        Self {
            subchunk_size: slices.first().map(|s| s.len()).unwrap_or(0),
            total_len: off,
            sub_crcs,
            sub_lens,
            whole_crc32c,
        }
    }

    /// Bridge a pre-existing sequence of `(crc, len)` pairs (e.g. across NVMe stripes or
    /// multi-layer RDMA scatter-gather completions) without touching payload bytes.
    pub fn from_precomputed(subchunk_size: usize, sub_crcs: Vec<u32>, sub_lens: Vec<usize>) -> Self {
        let total_len = sub_lens.iter().sum();
        let whole_crc32c = crc32c_bridge_chunks(&sub_crcs, &sub_lens);
        Self {
            subchunk_size,
            total_len,
            sub_crcs,
            sub_lens,
            whole_crc32c,
        }
    }

    /// Verify that a re-bridged set of sub-chunk CRCs matches the manifest's `whole_crc32c`.
    #[inline]
    pub fn verify_bridge(&self) -> bool {
        crc32c_bridge_chunks(&self.sub_crcs, &self.sub_lens) == self.whole_crc32c
    }

    /// Compact 32-bit digest of the sub-chunk CRC array itself (stored in SlotTrailer).
    pub fn manifest_digest(&self) -> u32 {
        let bytes: Vec<u8> = self
            .sub_crcs
            .iter()
            .flat_map(|c| c.to_le_bytes())
            .collect();
        crc32c_hw(&bytes)
    }

    /// Algebraically extend a rolling prefix chain CRC with the next KV block's CRC.
    #[inline]
    pub fn bridge_prefix_chain(prev_prefix_crc: u32, block_crc: u32, block_len: usize) -> u32 {
        crc32c_combine(prev_prefix_crc, block_crc, block_len)
    }
}
