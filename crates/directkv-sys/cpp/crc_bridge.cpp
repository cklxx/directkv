#include "directkv_sys.h"

#include <cstring>
#include <immintrin.h>

namespace {

constexpr uint32_t kCrc32cPoly = 0x82F63B78u;

// Multiply GF(2) 32x32 matrix `mat` by 32-bit vector `vec`.
static inline uint32_t gf2_matrix_times(const uint32_t* mat, uint32_t vec) {
    uint32_t sum = 0;
    while (vec) {
        if (vec & 1u) {
            sum ^= *mat;
        }
        vec >>= 1;
        ++mat;
    }
    return sum;
}

// Compute square = mat * mat in GF(2).
static inline void gf2_matrix_square(uint32_t* square, const uint32_t* mat) {
    for (int n = 0; n < 32; ++n) {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

// Precomputed L1-resident nibble lookup tables for GF(2) CRC32C shift matrices M^{2^k}
// for k = 0..47 (covers lengths up to 256 TiB!).
// Table size = 48 * 8 * 16 * 4B = 24 KiB (fits cleanly in Sapphire Rapids 48 KiB L1D!).
// Applying M^{2^k} to a 32-bit CRC takes just 8 L1 loads + 7 XORs (~2 nanoseconds!).
constexpr int kMaxPow2Bits = 48;

struct PrecomputedCrcTables {
    uint32_t pow2_nibble[kMaxPow2Bits][8][16];
    uint32_t stripe_1x_nibble[8][16]; // M^{4096}
    uint32_t stripe_2x_nibble[8][16]; // M^{8192}

    static void fill_nibble_table(uint32_t out[8][16], const uint32_t mat[32]) {
        for (int nib = 0; nib < 8; ++nib) {
            int base = nib * 4;
            for (int val = 0; val < 16; ++val) {
                uint32_t acc = 0;
                if (val & 1) acc ^= mat[base + 0];
                if (val & 2) acc ^= mat[base + 1];
                if (val & 4) acc ^= mat[base + 2];
                if (val & 8) acc ^= mat[base + 3];
                out[nib][val] = acc;
            }
        }
    }

    PrecomputedCrcTables() {
        uint32_t odd[32];
        uint32_t even[32];
        // 1-bit shift matrix
        odd[0] = kCrc32cPoly;
        uint32_t row = 1;
        for (int n = 1; n < 32; ++n) {
            odd[n] = row;
            row <<= 1;
        }
        // Advance to 1-byte (8-bit) shift matrix: M^1
        gf2_matrix_square(even, odd); // 2 bits
        gf2_matrix_square(odd, even); // 4 bits
        gf2_matrix_square(even, odd); // 8 bits = 1 byte = M^{2^0}

        uint32_t cur[32];
        uint32_t next[32];
        std::memcpy(cur, even, sizeof(cur));
        for (int k = 0; k < kMaxPow2Bits; ++k) {
            fill_nibble_table(pow2_nibble[k], cur);
            gf2_matrix_square(next, cur);
            std::memcpy(cur, next, sizeof(cur));
        }

        // kStripeBytes = 4096 = 2^12, 2*kStripeBytes = 8192 = 2^13
        std::memcpy(stripe_1x_nibble, pow2_nibble[12], sizeof(stripe_1x_nibble));
        std::memcpy(stripe_2x_nibble, pow2_nibble[13], sizeof(stripe_2x_nibble));
    }
};

constexpr size_t kStripeBytes = 4096;

static inline uint32_t apply_nibble_table(const uint32_t tbl[8][16], uint32_t v) {
    return tbl[0][v & 0xFu]
         ^ tbl[1][(v >> 4) & 0xFu]
         ^ tbl[2][(v >> 8) & 0xFu]
         ^ tbl[3][(v >> 12) & 0xFu]
         ^ tbl[4][(v >> 16) & 0xFu]
         ^ tbl[5][(v >> 20) & 0xFu]
         ^ tbl[6][(v >> 24) & 0xFu]
         ^ tbl[7][(v >> 28) & 0xFu];
}

static const PrecomputedCrcTables& crc_tables() {
    static PrecomputedCrcTables tbls;
    return tbls;
}

static inline uint32_t crc32c_hw_scalar(uint32_t raw_state, const uint8_t* p, size_t len) {
    uint64_t state = raw_state;
    // Align to 8 bytes
    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u)) {
        state = _mm_crc32_u8(static_cast<uint32_t>(state), *p++);
        --len;
    }
    // 64-byte unrolled loop
    while (len >= 64) {
        const uint64_t* w = reinterpret_cast<const uint64_t*>(p);
        state = _mm_crc32_u64(state, w[0]);
        state = _mm_crc32_u64(state, w[1]);
        state = _mm_crc32_u64(state, w[2]);
        state = _mm_crc32_u64(state, w[3]);
        state = _mm_crc32_u64(state, w[4]);
        state = _mm_crc32_u64(state, w[5]);
        state = _mm_crc32_u64(state, w[6]);
        state = _mm_crc32_u64(state, w[7]);
        p += 64;
        len -= 64;
    }
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        state = _mm_crc32_u64(state, v);
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        state = _mm_crc32_u8(static_cast<uint32_t>(state), *p++);
        --len;
    }
    return static_cast<uint32_t>(state);
}

} // namespace

extern "C" {

uint32_t dkv_crc32c_ref(uint32_t init_crc, const uint8_t* data, size_t len) {
    uint32_t crc = ~init_crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (kCrc32cPoly & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

uint32_t dkv_crc32c_hw(uint32_t init_crc, const uint8_t* data, size_t len) {
    uint32_t raw = ~init_crc;
    const uint8_t* p = data;

    // 3-way parallel hardware CRC32C exploiting 3-cycle latency / 1-cycle throughput
    // of Intel's `crc32q` execution unit.
    if (len >= kStripeBytes * 3) {
        const auto& tbls = crc_tables();
        while (len >= kStripeBytes * 3) {
            uint64_t s0 = raw;
            uint64_t s1 = 0;
            uint64_t s2 = 0;

            const uint8_t* p0 = p;
            const uint8_t* p1 = p + kStripeBytes;
            const uint8_t* p2 = p + kStripeBytes * 2;

            for (size_t i = 0; i < kStripeBytes; i += 64) {
                uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
                uint64_t b0, b1, b2, b3, b4, b5, b6, b7;
                uint64_t c0, c1, c2, c3, c4, c5, c6, c7;

                std::memcpy(&a0, p0 + i + 0, 8);  std::memcpy(&b0, p1 + i + 0, 8);  std::memcpy(&c0, p2 + i + 0, 8);
                s0 = _mm_crc32_u64(s0, a0);       s1 = _mm_crc32_u64(s1, b0);       s2 = _mm_crc32_u64(s2, c0);
                std::memcpy(&a1, p0 + i + 8, 8);  std::memcpy(&b1, p1 + i + 8, 8);  std::memcpy(&c1, p2 + i + 8, 8);
                s0 = _mm_crc32_u64(s0, a1);       s1 = _mm_crc32_u64(s1, b1);       s2 = _mm_crc32_u64(s2, c1);
                std::memcpy(&a2, p0 + i + 16, 8); std::memcpy(&b2, p1 + i + 16, 8); std::memcpy(&c2, p2 + i + 16, 8);
                s0 = _mm_crc32_u64(s0, a2);       s1 = _mm_crc32_u64(s1, b2);       s2 = _mm_crc32_u64(s2, c2);
                std::memcpy(&a3, p0 + i + 24, 8); std::memcpy(&b3, p1 + i + 24, 8); std::memcpy(&c3, p2 + i + 24, 8);
                s0 = _mm_crc32_u64(s0, a3);       s1 = _mm_crc32_u64(s1, b3);       s2 = _mm_crc32_u64(s2, c3);
                std::memcpy(&a4, p0 + i + 32, 8); std::memcpy(&b4, p1 + i + 32, 8); std::memcpy(&c4, p2 + i + 32, 8);
                s0 = _mm_crc32_u64(s0, a4);       s1 = _mm_crc32_u64(s1, b4);       s2 = _mm_crc32_u64(s2, c4);
                std::memcpy(&a5, p0 + i + 40, 8); std::memcpy(&b5, p1 + i + 40, 8); std::memcpy(&c5, p2 + i + 40, 8);
                s0 = _mm_crc32_u64(s0, a5);       s1 = _mm_crc32_u64(s1, b5);       s2 = _mm_crc32_u64(s2, c5);
                std::memcpy(&a6, p0 + i + 48, 8); std::memcpy(&b6, p1 + i + 48, 8); std::memcpy(&c6, p2 + i + 48, 8);
                s0 = _mm_crc32_u64(s0, a6);       s1 = _mm_crc32_u64(s1, b6);       s2 = _mm_crc32_u64(s2, c6);
                std::memcpy(&a7, p0 + i + 56, 8); std::memcpy(&b7, p1 + i + 56, 8); std::memcpy(&c7, p2 + i + 56, 8);
                s0 = _mm_crc32_u64(s0, a7);       s1 = _mm_crc32_u64(s1, b7);       s2 = _mm_crc32_u64(s2, c7);
            }

            raw = apply_nibble_table(tbls.stripe_2x_nibble, static_cast<uint32_t>(s0))
                ^ apply_nibble_table(tbls.stripe_1x_nibble, static_cast<uint32_t>(s1))
                ^ static_cast<uint32_t>(s2);

            p += kStripeBytes * 3;
            len -= kStripeBytes * 3;
        }
    }

    raw = crc32c_hw_scalar(raw, p, len);
    return ~raw;
}

uint32_t dkv_memcpy_crc32c(uint8_t* dst, const uint8_t* src, size_t len, int non_temporal) {
    uint32_t raw = 0xFFFFFFFFu;
    const uint8_t* s = src;
    uint8_t* d = dst;

    const bool use_nt = (non_temporal != 0) &&
                        ((reinterpret_cast<uintptr_t>(d) & 63u) == 0);

    // Fused 3-way parallel AVX-512 copy + CRC32C over 12 KiB macro-blocks:
    // Each cacheline is read ONCE from memory, stored via 512-bit vector,
    // and checksummed across 3 parallel hardware CRC pipelines simultaneously.
    if (len >= kStripeBytes * 3) {
        const auto& tbls = crc_tables();
        while (len >= kStripeBytes * 3) {
            uint64_t s0 = raw;
            uint64_t s1 = 0;
            uint64_t s2 = 0;

            const uint8_t* sp0 = s;
            const uint8_t* sp1 = s + kStripeBytes;
            const uint8_t* sp2 = s + kStripeBytes * 2;
            uint8_t* dp0 = d;
            uint8_t* dp1 = d + kStripeBytes;
            uint8_t* dp2 = d + kStripeBytes * 2;

            for (size_t i = 0; i < kStripeBytes; i += 64) {
#if defined(__AVX512F__)
                __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(sp0 + i));
                __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(sp1 + i));
                __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(sp2 + i));
                if (use_nt) {
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dp0 + i), v0);
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dp1 + i), v1);
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dp2 + i), v2);
                } else {
                    _mm512_storeu_si512(reinterpret_cast<void*>(dp0 + i), v0);
                    _mm512_storeu_si512(reinterpret_cast<void*>(dp1 + i), v1);
                    _mm512_storeu_si512(reinterpret_cast<void*>(dp2 + i), v2);
                }
#else
                std::memcpy(dp0 + i, sp0 + i, 64);
                std::memcpy(dp1 + i, sp1 + i, 64);
                std::memcpy(dp2 + i, sp2 + i, 64);
#endif
                // CRC32C reads directly from hot L1 cachelines just loaded above
                for (size_t k = 0; k < 64; k += 8) {
                    uint64_t w0, w1, w2;
                    std::memcpy(&w0, sp0 + i + k, 8);
                    std::memcpy(&w1, sp1 + i + k, 8);
                    std::memcpy(&w2, sp2 + i + k, 8);
                    s0 = _mm_crc32_u64(s0, w0);
                    s1 = _mm_crc32_u64(s1, w1);
                    s2 = _mm_crc32_u64(s2, w2);
                }
            }

            raw = apply_nibble_table(tbls.stripe_2x_nibble, static_cast<uint32_t>(s0))
                ^ apply_nibble_table(tbls.stripe_1x_nibble, static_cast<uint32_t>(s1))
                ^ static_cast<uint32_t>(s2);

            s += kStripeBytes * 3;
            d += kStripeBytes * 3;
            len -= kStripeBytes * 3;
        }
    }

    if (len > 0) {
        std::memcpy(d, s, len);
        raw = crc32c_hw_scalar(raw, s, len);
    }

    if (use_nt) {
        _mm_sfence();
    }
    return ~raw;
}

void dkv_fast_memcpy(uint8_t* dst, const uint8_t* src, size_t len, int non_temporal) {
#if defined(__AVX512F__)
    const bool use_nt = (non_temporal != 0) &&
                        ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0);
    if (use_nt && len >= 256) {
        size_t i = 0;
        for (; i + 256 <= len; i += 256) {
            __m512i v0 = _mm512_loadu_si512(src + i);
            __m512i v1 = _mm512_loadu_si512(src + i + 64);
            __m512i v2 = _mm512_loadu_si512(src + i + 128);
            __m512i v3 = _mm512_loadu_si512(src + i + 192);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64), v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192), v3);
        }
        if (i < len) {
            std::memcpy(dst + i, src + i, len - i);
        }
        _mm_sfence();
        return;
    }
#endif
    std::memcpy(dst, src, len);
}

uint32_t dkv_crc32c_combine(uint32_t crc_a, uint32_t crc_b, size_t len_b) {
    if (len_b == 0) {
        return crc_a;
    }
    const auto& tbls = crc_tables();
    uint32_t acc = crc_a;
    uint64_t rem = static_cast<uint64_t>(len_b);
    while (rem != 0) {
        int bit = __builtin_ctzll(rem);
        if (bit < kMaxPow2Bits) {
            acc = apply_nibble_table(tbls.pow2_nibble[bit], acc);
        }
        rem &= (rem - 1);
    }
    return acc ^ crc_b;
}

uint32_t dkv_crc32c_bridge_chunks(const uint32_t* sub_crcs, const size_t* sub_lens, size_t count) {
    if (count == 0) return 0;
    uint32_t acc = sub_crcs[0];
    for (size_t i = 1; i < count; ++i) {
        acc = dkv_crc32c_combine(acc, sub_crcs[i], sub_lens[i]);
    }
    return acc;
}

} // extern "C"
