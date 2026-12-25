# DirectKV

**Masterless, 1-Hop Direct, End-to-End Hardware CRC-Bridged Distributed LLM KV Cache Storage System** (Rust + C++17).

Designed from first principles for LLM KV Cache workloads to eliminate the centralized metadata bottleneck (FoundationDB / Mgmtd / Meta RPCs) and per-I/O server-CPU path of general-purpose POSIX distributed filesystems like DeepSeek 3FS.

## Highlights

- **Zero Master / Control-Data Separation**: Decentralized UDP SWIM Gossip (`directkv-cluster`) converges membership, Cluster Epoch, virtual-node consistent hash rings, and remote RDMA/SHM MR descriptors (`rkey`, `shm_name`, `arena_len`) with zero centralized metadata servers.
- **True 1-Hop One-Sided Direct Read (0 Server CPU)**: Clients route locally (~15 ns via zero-lock TLS `RoutingSnapshot`) and execute lock-free 1-sided reads directly against remote NUMA-pinned Hugepage DDR slabs (`crates/directkv-core/src/slab.rs`) protected by **Bookend Seqlocks (`ver_begin == ver_end`) + Salted GF(2) CRC32C Bridging**, with automatic fallback to an 8-way associative directory (512B 1-sided read, still 0 server CPU), L2 NVMe promotion, and surviving consistent-hash replicas.
- **C++17 Hardware Acceleration (`crates/directkv-sys/cpp/`)**:
  - 3-way parallel hardware SSE4.2 CRC32C (**22.11 GB/s** single core)
  - Single-pass AVX-512 fused `memcpy_crc32c` (**14.64 GB/s** single core; portable scalar/SSE4.2 fallback when AVX-512 is absent)
  - L1D-resident 24 KiB precomputed GF(2) nibble shift table for algebraic **CRC32C Bridging** (`32 × 8 KiB → 256 KiB` in **148.5 ns**, 0 payload bytes touched)
  - Raw Linux `SYS_io_uring_setup/enter` batched `O_DIRECT` NVMe engine (`linux_io_uring.cpp`, zero `liburing-dev` dependency)
  - NUMA `mbind` + `MADV_HUGEPAGE` + `mlock` + POSIX SHM-RDMA + dynamic `dlopen("libibverbs.so.1")` HCA probe/MR registration
- **LLM-Native Primitives**: 128-bit content-addressed `BlockKey`, rolling token `PrefixHasher`, 1-RTT batch `PrefixResolve`, anti-skew hot system-prompt replica spreading, and lossless L1 DDR ↔ L2 NVMe tiering with zero-visibility-gap `in_flight_spills`.
- **Restart-Persistent L2 Index**: the NVMe `BlockKey → slot` index is persisted in a CRC32C-protected append-only log (`<slab>.idx.log`) plus atomically compacted snapshots (`<slab>.idx.snap`), replayed on startup with torn-tail truncation; payload CRCs are re-verified on every recovery read, so a node restart keeps its L2 cache without serving corrupt blocks.
- **Single-Node Multi-NVMe Striping**: `--nvme-dir` accepts repeated flags or a comma list; one `StorageEngine` deterministically stripes blocks across all NVMe directories with a dedicated `io_uring` queue per disk, and `directkv-cfs-bench` reports per-disk plus aggregate throughput.

## Measured Performance (256 KiB KV Blocks, Full End-to-End Hardware CRC32C)

Tested on a single Intel Xeon Platinum 8457C host (192C, 2 NUMA, 2 TiB DDR5, Dual NVMe, Linux 5.4). Note that the 1-hop SHM-RDMA numbers below exercise cross-process POSIX shared-memory one-sided reads on a single multi-NUMA box (multi-node RDMA throughput scales to NIC line rate, e.g., 50–100 GB/s per node on 400GbE/NDR):

| Benchmark | Config | Throughput | Latency (P50 / P99) | Source |
|---|---|---:|---:|---|
| **C++ 3-Way HW CRC32C** | 1 Core | **22.11 GB/s** | — | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **C++ Fused AVX-512 `memcpy_crc32c`** | 1 Core | **14.64 GB/s** | — | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **GF(2) CRC32C Bridge (`32×8KiB→256KiB`)** | 1 Core (0 payload bytes touched) | — | **148.5 ns** | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **4-Node 1-Hop SHM-RDMA Read** | 64 threads, **0 Server RPCs** | **569.93 GB/s** (`2.17M blocks/s`) | `18.93 µs / 36.84 µs` | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **Hot System-Prompt Anti-Skew** | 32 threads → 1 Key (`RF=2`) | **255.80 GB/s** (`50:50` split) | — | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **4-Node 1-Hop TCP Data GET** | 32 threads (Loopback) | **18.54 GB/s** | `398.7 µs / 591.5 µs` | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **4-Node 1-Hop TCP Data PUT** | 16 threads (`RF=1`) | **10.48 GB/s** | — | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **Dual-NVMe `io_uring` `O_DIRECT` READ** | 4 Shards, `QD=32` + CRC + index WAL | **6.2–7.3 GB/s** | — | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **Dual-NVMe `io_uring` `O_DIRECT` WRITE** | 4 Shards, `QD=32` + CRC + index WAL fsync | **4.8–4.9 GB/s** | — | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |
| **Dual-NVMe 8-Shard `O_DIRECT` (2 GiB)** | 8 rings, `QD=32` + index WAL | **6.01 GB/s W / 9.64 GB/s R** | — | [`directkv-cfs-bench.rs`](crates/directkv-client/src/bin/directkv-cfs-bench.rs) |
| **L2 Index Replay Recovery** | 1k–16k blocks (64 MiB–1 GiB), cold open | **2.1–3.7 ms** | — | `cargo test bench_recovery_time -- --nocapture` |
| **Node SIGKILL → Restart L2 Recovery** | 64 KiB blocks, 120 puts, 56 spilled | **56/56 L2 blocks byte-exact** | — | [`engine_restart.rs`](crates/directkv-storage/tests/engine_restart.rs) |
| **Single-Node 2-NVMe Striping** | 1 ring/disk, `QD=64`, 2 GiB, deterministic hash | **3.5 W / 6.2 R GB/s aggregate** (≈1.7–1.8 W / 3.0–3.2 R per disk, 1.04× balance) | — | [`directkv-cfs-bench.rs`](crates/directkv-client/src/bin/directkv-cfs-bench.rs) |
| **Concurrent Torn-Read & Bit-Flip Chaos** | 400 overwrite rounds, **19,011 reads** | **0 torn reads**, **100% 1-bit reject** | — | [`directkv-bench.rs`](crates/directkv-client/src/bin/directkv-bench.rs) |

See [ARCHITECTURE.md](./ARCHITECTURE.md) for full architecture diagrams, 3FS comparison, and the proof of tear-free one-sided reads.

## When Does KV Offload Beat GPU Recomputation? (Crossover Math)

On a single box without RDMA, DirectKV serves hot KV out of **L1 NUMA Hugepage DDR** (PCIe 4.0 H2D ~20–25 GB/s to the GPU) and spills overflow to **L2 NVMe `io_uring` `O_DIRECT`** (3.5–7.0+ GB/s). Whether fetching cached KV beats recomputing the prefix depends on:

$$\frac{B_{\text{KV/tok}}}{\text{BW}_{\text{tier}}} + \frac{t_{\text{fixed}}}{L_{\text{prefix}}} \;<\; \frac{2 N_{\text{active}} + 2\,n_{\text{layers}}\,d_{\text{model}}\,L_{\text{prefix}}}{\text{FLOPS}_{\text{eff}}}$$

Concrete example — **RTX 3090** (~70 TFLOPS effective FP16 prefill) running **Llama-3-8B GQA** ($B_{\text{KV/tok}} = 128\text{ KiB/tok}$, so 1 × 256 KiB block = 2 full-model tokens, or 16 tokens per 8-layer group):

| Path | Per-Token Cost (Steady State) | Effective Token Rate | Notes |
|---|---:|---:|---|
| **RTX 3090 Prefill Recompute** | `~230–350 µs/tok` | `~2.8k – 4.3k tok/s` | Grows linearly with $L$ due to $O(L^2)$ attention |
| **Single Gen4 NVMe (`3.5 GB/s`)** | `~36.6 µs/tok` | `~27k tok/s` | Plus `~50–150 µs` fixed `io_uring` I/O floor |
| **Dual Gen4 NVMe (`6.2–7.3 GB/s`)** | `~18–21 µs/tok` | `~48–56k tok/s` | Measured in `directkv-bench` with CRC32C + persistent index WAL |
| **Host L1 DDR → GPU (PCIe 4.0, `~22 GB/s`)** | `~5.8 µs/tok` | `~170k tok/s` | Primary single-box tier before NVMe spill |

- **Where it actually flips**: Below the GPU's arithmetic-intensity ridge (~150–250 tokens on a 3090, where loading 16 GB FP16 weights at 936 GB/s already costs a ~17 ms floor), recomputing tiny prefixes rides nearly free inside the suffix prefill step. Once shared prefixes pass **~512–1,024 tokens** (even lower for 32B/70B dense models or MLA architectures with tiny KV/token; higher for tiny 1–3B MHA models on slow single NVMe), NVMe/DDR offload wins decisively and the gap widens with context length $L$.

## Prefix Reuse Boundaries (`PrefixResolve`)

- **Exact causal prefixes only by default**: `PrefixHasher` (`crates/directkv-core/src/key.rs`) chains each block's parent hash into the next (`hash(parent || model_id || layer_group || tokens)`). Because standard causal self-attention makes every token depend on all earlier tokens, **once two prompts diverge at block $k$, exact `PrefixResolve` hit rate for blocks $\ge k$ is strictly `0%`**.
- **Where multi-node reuse wins big**: multi-turn coding/tool agents (same system prompt + tool schemas + growing trajectory, typically 80–95% prefix overlap), shared system prompts / few-shot templates, and canonicalized RAG ordering.
- **Non-prefix / unordered chunk reuse**: requires an approximate attention-repair layer above storage (e.g., CacheBlend-style selective recomputation of cross-chunk tokens). DirectKV's storage layer is key-agnostic—callers can key independent chunks via `BlockKey::from_bytes` without parent chaining.

## Prerequisites

- **OS**: Linux `x86_64` (kernel >= 5.1 for raw `io_uring`; uses `SYS_io_uring_setup/enter` directly with no `liburing-dev` needed)
- **Toolchain**: Rust stable (`cargo`) + C++17 compiler (`g++` or `clang++`)
- **CPU**: SSE4.2 (`crc32q`) recommended; AVX-512 auto-enabled via `-march=native` when supported
- **Optional**: `libibverbs.so.1` (dynamically probed via `dlopen` for real RDMA HCA MR registration)

## Quickstart & How to Reproduce

```bash
git clone https://github.com/cklxx/directkv.git
cd directkv

# 1. Run full workspace unit & integration tests
cargo test --release --workspace

# 2. Build all binaries (node server + benchmark suites)
cargo build --release --bins

# 3. Run the end-to-end correctness, chaos (torn-read / failover), and throughput benchmark
#    Optional: point DIRECTKV_NVME_DIR0 / DIRECTKV_NVME_DIR1 at NVMe mount points (defaults to /tmp)
./target/release/directkv-bench

# 4. (High-RAM / Multi-NUMA Linux boxes) Run the 8 GiB cold-DDR L3-busting + 4 KiB IOPS benchmark
./target/release/directkv-cfs-bench
```

### Run a Standalone 3-Node Masterless Cluster Locally

```bash
./target/release/directkv-node --id 1 --ctrl 127.0.0.1:17001 --data 127.0.0.1:18001 --slots 1024 --block-bytes 262144 --numa 0 --nvme-dir /tmp/dkv-n1 &
./target/release/directkv-node --id 2 --ctrl 127.0.0.1:17002 --data 127.0.0.1:18002 --seeds 127.0.0.1:17001 --slots 1024 --block-bytes 262144 --numa 0 --nvme-dir /tmp/dkv-n2 &
./target/release/directkv-node --id 3 --ctrl 127.0.0.1:17003 --data 127.0.0.1:18003 --seeds 127.0.0.1:17001 --slots 1024 --block-bytes 262144 --numa 0 &
```

### Restart persistence of the L2 NVMe cache

The node keeps the L2 index next to the slab (`directkv_node_<id>.slab.idx.log`
and `.idx.snap`). Restarting the same node with the same `--nvme-dir` replays the
index; blocks spilled to NVMe are served again (and promoted back to L1) without
re-spill. Blocks still resident only in volatile L1 DDR are not expected to survive.
Crash tests (kill mid-write, torn log tail, payload CRC corruption, replay and
recovery timing) run via:

```bash
cargo test --release -p directkv-storage --test wal_recovery --test engine_restart
```

### One node using all NVMe disks

`--nvme-dir` is repeatable and also accepts a comma-separated list. Each directory
gets its own slab file and `io_uring` queue; blocks are placed by a deterministic
hash of the `BlockKey`:

```bash
./target/release/directkv-node --id 1 --ctrl 127.0.0.1:17001 --data 127.0.0.1:18001 \
  --slots 4096 --block-bytes 262144 \
  --nvme-dir /data00/dkv-n1 --nvme-dir /data01/dkv-n1
# or: --nvme-dir /data00/dkv-n1,/data01/dkv-n1
```

`DIRECTKV_NVME_DIR0` / `DIRECTKV_NVME_DIR1` (or `DIRECTKV_NVME_DIRS=a,b`) point the
benchmarks at the same mounts; the cfs bench prints per-disk and aggregate rates.

## Workspace Layout

```text
crates/
├── directkv-sys/      # C++17 FFI: AVX-512 fused memcpy+CRC32C, GF(2) CRC bridge, raw io_uring, NUMA/SHM, dlopen libibverbs
├── directkv-core/     # BlockKey, PrefixHasher, ConsistentHashRing, lock-free SlabArena (Bookend Seqlock + 8-way DirBucket)
├── directkv-cluster/  # Masterless UDP SWIM Gossip + Epoch membership convergence
├── directkv-storage/  # L1 DDR <-> L2 NVMe io_uring tiering with zero-gap in_flight_spills
├── directkv-node/     # Standalone storage node binary (TCP Put/Promote/PrefixResolve + SHM/RDMA arena)
└── directkv-client/   # Zero-lock TLS RoutingSnapshot SDK + directkv-bench & directkv-cfs-bench
```

## License

[MIT](./LICENSE)
