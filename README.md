# DirectKV

**Masterless, 1-Hop Direct, End-to-End Hardware CRC-Bridged Distributed LLM KV Cache Storage System** (Rust + C++17).

Designed from first principles for LLM KV Cache workloads to eliminate the centralized metadata bottleneck (FoundationDB / Mgmtd / Meta RPCs) and per-I/O server-CPU path of general-purpose distributed filesystems like DeepSeek 3FS.

## Highlights

- **Zero Master / Control-Data Separation**: Decentralized UDP SWIM Gossip (`directkv-cluster`) converges membership, Cluster Epoch, virtual-node consistent hash rings, and remote RDMA/SHM MR descriptors (`rkey`, `shm_name`, `arena_len`) with zero centralized metadata servers.
- **True 1-Hop One-Sided Direct Read (0 Server CPU)**: Clients route locally (~15 ns) and execute lock-free 1-sided reads directly against remote NUMA-pinned Hugepage DDR slabs (`directkv-core/src/slab.rs`) protected by **Bookend Seqlocks (`ver_begin == ver_end`) + Salted GF(2) CRC32C Bridging**, with automatic fallback to 8-way associative directory, L2 NVMe promotion, and surviving consistent-hash replicas.
- **C++17 Hardware Acceleration (`directkv-sys`)**:
  - 3-way parallel hardware SSE4.2 CRC32C (**22.11 GB/s** single core)
  - Single-pass AVX-512 fused `memcpy_crc32c` (**14.64 GB/s** single core)
  - L1D-resident 24 KiB precomputed GF(2) nibble shift table for algebraic **CRC32C Bridging** (`32 × 8 KiB → 256 KiB` in **148.5 ns**, 0 payload bytes touched)
  - Raw Linux `SYS_io_uring_setup/enter` batched `O_DIRECT` NVMe engine (`linux_io_uring.cpp`)
  - NUMA `mbind` + `MADV_HUGEPAGE` + `mlock` + POSIX SHM-RDMA + dynamic `dlopen("libibverbs.so.1")` HCA probe/MR registration
- **LLM-Native Primitives**: 128-bit content-addressed `BlockKey`, rolling token `PrefixHasher`, 1-RTT batch `PrefixResolve`, anti-skew hot system-prompt replica spreading, and lossless L1 DDR ↔ L2 NVMe tiering with zero-visibility-gap `in_flight_spills`.

## Measured Performance (256 KiB KV Blocks, Full End-to-End Hardware CRC32C)

Tested on Intel Xeon Platinum 8457C (192C, 2 NUMA, 2 TiB DDR5, Dual NVMe, Linux 5.4):

| Benchmark | Config | Throughput | Latency (P50 / P99) |
|---|---|---:|---:|
| **4-Node 1-Hop SHM-RDMA Read** | 64 threads, **0 Server RPCs** | **569.93 GB/s** (`2.17M blocks/s`) | `18.93 µs / 36.84 µs` |
| **Hot System-Prompt Anti-Skew** | 32 threads → 1 Key (`RF=2`) | **255.80 GB/s** (`50:50` split) | — |
| **4-Node 1-Hop TCP Data GET** | 32 threads (Loopback) | **18.54 GB/s** | `398.7 µs / 591.5 µs` |
| **4-Node 1-Hop TCP Data PUT** | 16 threads (`RF=1`) | **10.48 GB/s** | — |
| **Dual-NVMe `io_uring` `O_DIRECT` READ** | 4 Shards, `QD=32` + CRC | **7.08 GB/s** | — |
| **Dual-NVMe `io_uring` `O_DIRECT` WRITE** | 4 Shards, `QD=32` | **6.35 GB/s** | — |

See [ARCHITECTURE.md](./ARCHITECTURE.md) for full architecture diagrams, 3FS comparison, and proof of tear-free one-sided reads.

## Quickstart

```bash
cargo test --release --workspace
cargo build --release --bins
./target/release/directkv-bench
```
