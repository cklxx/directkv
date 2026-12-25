# DirectKV: Masterless 1-Hop Consistent LLM KV Cache Storage

**DirectKV** 是一个面向大模型 KV Cache 设计的**无主（Masterless）、控制面/数据面分离、一跳直连（1-Hop Direct）、端到端硬件 CRC 桥接化**的分布式存储系统。主体采用 Rust 实现分布式路由、SWIM Gossip 控制面、两级存储与客户端 SDK，底层硬件关键路径采用 C++17 深度调优 Linux `io_uring`、`mbind`/NUMA Hugepage、`libibverbs` 动态 RDMA Verbs 与 AVX-512/SSE4.2 SIMD 融合 CRC32C 桥接引擎。

---

## 1. 为什么在 LLM KV Cache 场景下结构性优于 DeepSeek 3FS

| 维度 | DeepSeek 3FS (通用 POSIX 文件系统) | DirectKV (原生 LLM KV Cache 架构) |
|---|---|---|
| **元数据与主节点** | 依赖中心化 FoundationDB (FDB) + Mgmtd + Meta Server；每次 open/lookup 需 `2~4+` 次元数据 RTT | **完全无主（Masterless）**：去中心化 SWIM Gossip + Epoch 一致性哈希环，客户端本地 ~15 ns 计算路由，**0 元数据 RTT** |
| **热路径跳数与服务端 CPU** | Meta 查 layout → Storage RPC（服务端 CPU 参与每次 I/O 编排） | **一跳单边 RDMA 直读（1-Hop One-Sided）**：客户端凭缓存 `RemoteSlotHint` 或确定性 `primary_slot`，直接单边读远端已注册 DDR MR，**0 Server CPU RPC、0 锁、0 系统调用** |
| **一致性模型** | Mgmtd 编排的 CRAQ 链式复制（依赖主控切链） | **无主内容寻址（Content-Addressed Immutable KV）+ Dynamo Quorum (`RF/W/R`) + Read-Repair**：128-bit 前缀哈希唯一锚定不可变 KV 块，读路径结合**双端 Bookend Seqlock + 盐化 CRC 桥接**保证无锁防撕裂 |
| **内存与存储层级** | 以 NVMe 为中心，缺乏 RDMA 原生大页 DDR 内存池 | **NUMA 亲和大页 DDR L1（直接注册为 RDMA/SHM MR）+ 裸 Linux `io_uring` `O_DIRECT` NVMe L2**：冷块无空窗期异步下刷，命中 L2 自动晋升回 L1 |
| **完整性与 CRC 桥接化** | 端、网、盘各层重复扫描计算校验和 | **单遍 AVX-512 融合 `memcpy_crc32c` + L1 查表 GF(2) 代数 CRC32C 桥接**：多层 K/V 散射聚合并桥接整块 CRC 仅需 **148 ns**（零二次扫内存），贯穿 `Client ↔ RDMA ↔ DDR ↔ NVMe` |
| **LLM 热点抗倾斜** | 单文件/单主分片易被共享 System Prompt 打爆 | **多副本读打散（Anti-Skew Replica Spreading）+ 批量前缀树解析（`PrefixResolve`）**：热点 System Prompt 在 `RF` 副本间无锁均摊，单热点 Key 32 线程达 **255.80 GB/s** |

---

## 2. 系统总体架构（控制面 / 数据面分离）

```mermaid
flowchart LR
    subgraph Client["Client Process (directkv-client)"]
        L0["L0 Sharded DRAM Cache"]
        PH["PrefixHasher & ConsistentHashRing"]
        CRC_C["C++17 AVX-512 Fused memcpy_crc32c & GF(2) Bridge"]
        SHM_C["1-Hop One-Sided RDMA/SHM Reader"]
        TCP_C["1-Hop Pipelined TCP Pool"]
    end

    subgraph Control["Control Plane (UDP SWIM Gossip - Zero Master)"]
        G1["Node 1 Gossip (Epoch + MR rkey/shm)"]
        G2["Node 2 Gossip (PING/ACK/PING_REQ)"]
        G3["Node N Gossip (Incarnation CRDT)"]
        G1 <--> G2
        G2 <--> G3
        G1 <--> G3
    end

    subgraph Node["Storage Node (directkv-node + directkv-storage)"]
        DS["TCP Data Plane (Put / NVMe Promote / PrefixResolve)"]
        L1["L1 NUMA Hugepage DDR Slab Arena (mlock + RDMA/SHM MR)"]
        IF["Zero-Gap In-Flight Spill Buffer"]
        L2["L2 NVMe Tier (Raw Linux io_uring O_DIRECT)"]
        DS --> L1
        L1 -- "Clock Evict" --> IF
        IF -- "Batched io_uring WRITEV" --> L2
        L2 -- "io_uring READV Promote" --> L1
    end

    PH -. "Async Topology Refresh (UDP)" .-> Control
    PH --> L0
    SHM_C == "Path A: 1-Hop Direct Read (0 Server CPU, 0 Lock)" ==> L1
    TCP_C -- "Path B: 1-Hop Put / Cold NVMe Promote / Failover" --> DS
    SHM_C --- CRC_C
```

---

## 3. 核心关键机制设计

### 3.1 一跳无锁单边 RDMA 直读与防撕裂证明 (`crates/directkv-core/src/slab.rs`)

每个 Storage Node 将一块连续的 `mmap + MADV_HUGEPAGE + mbind(NUMA) + mlock` DDR 区域（同时支持 POSIX SHM-RDMA 跨进程映射与 `libibverbs.so.1` 动态 HCA MR 注册）划分为三个 4096B 对齐区段：

1. **`ArenaSuperblock` (`[0..4096)`)**：几何参数、Cluster Epoch、原子时钟指针与统计计数器。
2. **`DirBucket[N]`（8-Way 组相联目录，每桶 512B，每项 64B Cacheline 对齐）**：支持 1 次 512B 单边 RDMA 读定位哈希冲突槽位。
3. **`DataSlot[M]`（每槽 4096B 对齐）**：`64B SlotHeader` + `Payload` + `64B SlotTrailer`。

**一跳直读路径**：
- 写入优先落位至确定性 `primary_slot = key.primary_slot(num_slots)`，并在 Put/Promote 响应中回带 `RemoteSlotHint`。
- 读取时客户端直接发起 **1 次单边 RDMA Read** 读取目标槽位（零目录跳、零服务端 CPU），在一次 AVX-512 融合拷贝中同时校验：
  1. `header.ver_begin == trailer.ver_end` 且为非零偶数（写者修改任意 Payload 字节前先将首尾版本置为奇数 + `SeqCst` 栅栏，写完再原子发布偶数版本）。
  2. `header.key == key && trailer.key == key`。
  3. `crc32c_hw(payload) == header.payload_crc32c`。
  4. **盐化 CRC 桥接校验**：`crc32c_combine(crc32c(key || ver_even), payload_crc, payload_len) == header.salted_crc32c`——即使 PCIe/RDMA DMA 发生跨包乱序，也 100% 捕获撕裂读。

### 3.2 端到端硬件 CRC 桥接化 (`crates/directkv-sys/cpp/crc_bridge.cpp`)

- **3-Way 并行硬件 SSE4.2 CRC32C**：利用 Intel `crc32q`（3 周期延迟 / 1 周期吞吐）按 3×4 KiB 条带并行折叠，单核达 **22.11 GB/s**（接近单核理论极限）。
- **单遍融合 AVX-512 `memcpy_crc32c`**：一次内存读取同时完成 512-bit 向量搬运（支持大块 Non-Temporal Store）与硬件 CRC32C 计算，消除独立校验带来的额外内存带宽消耗。
- **L1 常驻预计算 GF(2) 移位查表桥接**：预计算 $M^{2^k}$ 的 4-bit Nibble 查表（总计 24 KiB，常驻 L1D Cache），将 `CRC32C(A || B)` 归约为按位查表异或（单次合并 ~4.7 ns）：
  - **多层 K/V 散射聚合写入**：逐层融合拷贝计算子 CRC，代数桥接出整块 CRC 零二次扫描。
  - **跨层级端到端连续性**：同一套 CRC32C 与桥接摘要贯穿 `Client ↔ RDMA/TCP Wire ↔ L1 DDR Slab ↔ L2 NVMe O_DIRECT Slab`。

### 3.3 L1 DDR ↔ L2 NVMe 无空窗期分层与重启持久化索引 (`crates/directkv-storage/`)

- C++ 裸系统调用 `SYS_io_uring_setup / SYS_io_uring_enter` 实现 `IORING_OP_READV / IORING_OP_WRITEV` 批量 `O_DIRECT` 异步引擎（不依赖系统 `liburing-dev`）。
- 引入 `in_flight_spills` 写前登记缓冲：L1 DDR 淘汰的冷块先进入 `in_flight_spills` 再由后台线程批量提交 `io_uring` 落盘，仅在 NVMe 索引提交后移除——彻底消除冷块在 L1 淘汰与 L2 落盘之间的可见性空窗。
- **崩溃安全的 L2 索引（重启不丢缓存）**：L2 的 `BlockKey → (disk_slot, payload_len)` 索引除内存外，以**追加式索引日志** `<slab>.idx.log` 持久化在 NVMe slab 旁。每条记录 44 字节（magic/单调 `seq`/key/slot/len/flags），CRC32C 覆盖前 40 字节（复用硬件 CRC 路径），并在数据 `io_uring` 写完成后 `write_all + fsync` 才发布内存索引；显式删除追加 tombstone。每累积 2048 条记录（`NvmeConfig.snapshot_every` 可调）将全量索引写入 `<slab>.idx.snap`（临时文件 fsync + 原子 rename + 父目录 fsync）后截断日志。
- **启动回放与撕裂尾安全**：打开时先校验并加载快照，再顺序回放 `seq > snapshot.last_seq` 的日志记录；遇到截断的半条/CRC 错误记录即判定为崩溃撕裂尾，截断至最后一条完整记录。槽位复用时回放同样执行“旧 key 索引摘除 + 新 key 占位”，因此重启后索引与 slab 内容一致。
- **恢复后绝不返回 CRC 失配块**：`read_one`/批量读在 `memcpy_crc32c` 搬运时重新校验载荷 CRC32C 与页头 `payload_crc32c/bridge_whole_crc`，失配即报错（单读）或返回 `None`（批量读），不会把损坏载荷上送；索引只引用已完成写的槽位，撕裂的孤儿槽位不会被索引。
- **单机多 NVMe 条带化**：`--nvme-dir` 可重复传入或用逗号分隔多个目录；`NvmeStripedTier` 为每个目录持有独立 `NvmeTier`（独立 slab 文件、独立 `io_uring` ring 与 DMA 池）。块按内容键的确定性哈希 `BlockKey::ring_token() % N` 选择磁盘，重启且磁盘集合不变时落盘位置稳定；批量写/读按磁盘分组后用 scoped 线程并发提交到各盘队列，`directkv-cfs-bench` 分别输出每盘与聚合吞吐。`NvmeBackend` trait 让 `StorageEngine` 对单盘/条带后端透明。

---

## 4. 本机实测结果（Intel Xeon 8457C 192C / 2 NUMA / 2 TiB DDR5 / 双 NVMe）

### 4.1 分布式正确性与混沌验证

| 验证项 | 实测结果 |
|---|---|
| **无主 SWIM Gossip 收敛** | 4 节点无中心 Seed 自动收敛至一致 Ring Epoch，耗时 **100.3 ms** |
| **一跳单边 RDMA 零服务端 CPU 证明** | 1,000 次 64 KiB 读全部命中 `OneHopRdmaPrimaryDirect`，服务端 TCP RPC 增量 **= 0** |
| **LLM 前缀树批量解析** | 128-token（8 块）序列 1 轮批量解析命中 5/8 前缀并预填 `SlotHint` |
| **L1 DDR ↔ L2 NVMe `io_uring` 分层** | 异步下刷 182 块，冷读透明晋升 77 块，100% 端到端 CRC32C 一致 |
| **节点 SIGKILL→重启 L2 索引恢复** | 120×64KiB 写入（64 L1 槽），56 块下刷；`kill -9` 后同目录重启，**56/56 块字节级一致恢复**，仍在易失 L1 的 64 块按设计丢失 |
| **L2 索引日志回放耗时** | 1k/4k/16k 块（64MiB/256MiB/1GiB）冷打开 **2.1/2.1/3.7 ms**；全量载荷 CRC 校验读 112/485/835 ms |
| **撕裂尾 / CRC 损坏恢复** | 半条与坏 CRC 记录均被截断；载荷篡改后单读报错、批量读返回 `None`，0 块损坏数据上送 |
| **单机多 NVMe 条带化** | 4 节点各挂 2 盘，182 下刷 / 77 晋升全部 CRC 一致；8192×256KiB 落点 4175:4017（1.04×），聚合 3.46–3.51 W / 6.11–6.25 R GB/s |
| **主节点强杀故障转移 + Read-Repair** | 强杀主副本 Node 2，SWIM **0.48 s** 检出死亡并无损切换至 Node 3，触发读修复 |
| **并发读写防撕裂 + CRC 位翻转拦截** | 400 轮高速覆写下并发执行 **19,011 次** 无锁单边读：**0 撕裂读**，注入 1-bit 错误 100% 拒收 |
| **多进程跨 OS 进程集群端到端验证** | 3 个独立 `directkv-node` OS 进程 259 ms 收敛，客户端跨进程完成 256 KiB 一跳 SHM-RDMA 直读 |

### 4.2 吞吐与延迟基准测试（256 KiB 大模型 KV Block，全链路开启硬件 CRC32C）

| 基准项 | 并发/配置 | 实测吞吐 | 吞吐 (Blocks/s) | 延迟 (P50 / P99) |
|---|---|---|---|---|
| **C++ 3-Way HW CRC32C** | 1 Core | **22.11 GB/s** | — | — |
| **C++ Fused AVX-512 `memcpy_crc32c`** | 1 Core | **14.64 GB/s** | — | — |
| **GF(2) CRC32C Bridge (32×8KiB→256KiB)** | 1 Core (0 字节搬运) | — | — | **148.5 ns** |
| **4-Node 1-Hop SHM-RDMA Read** | 1 Thread | **11.84 GB/s** | 45,171 | 15.31 µs / 100.49 µs |
| **4-Node 1-Hop SHM-RDMA Read** | 8 Threads | **84.72 GB/s** | 323,167 | 13.84 µs / 42.21 µs |
| **4-Node 1-Hop SHM-RDMA Read** | 16 Threads | **163.21 GB/s** | 622,612 | 16.69 µs / 44.92 µs |
| **4-Node 1-Hop SHM-RDMA Read** | 32 Threads | **318.10 GB/s** | 1,213,439 | 14.40 µs / 22.35 µs |
| **4-Node 1-Hop SHM-RDMA Read** | **64 Threads** | **569.93 GB/s** | **2,174,129** | **18.93 µs / 36.84 µs** |
| **Hot System-Prompt 单 Key 抗倾斜** | 32 Threads (RF=2 均摊) | **255.80 GB/s** | 975,800 | N1=48k / N2=48k (50:50) |
| **4-Node 1-Hop TCP Data Plane GET** | 32 Threads (Loopback) | **18.54 GB/s** | 70,730 | 398.7 µs / 591.5 µs |
| **4-Node 1-Hop TCP Data Plane PUT** | 16 Threads (RF=1) | **10.48 GB/s** | 39,989 | — |
| **Dual-NVMe `io_uring` `O_DIRECT` WRITE（含索引 WAL fsync）** | 4 Shards, QD=32 | **4.8–4.9 GB/s** | ≈18.3–18.7k | — |
| **Dual-NVMe `io_uring` `O_DIRECT` READ（含索引 WAL）** | 4 Shards, QD=32 + CRC | **6.2–7.3 GB/s** | ≈23.7–27.9k | — |
| **Dual-NVMe 8-Shard `O_DIRECT`（2 GiB，含 WAL）** | 8 rings, QD=32 | **6.01 GB/s W / 9.64 GB/s R** | 22.9k / 36.8k | — |
| **单节点双 NVMe 条带化（每盘独立 ring，2 GiB）** | 1 ring/disk, QD=64, 确定性哈希 | **3.46–3.51 W / 6.11–6.25 R GB/s 聚合**（每盘 ≈1.7–1.8 W / 3.0–3.2 R，落点 4175:4017，均衡比 1.04×） | ≈13.2k / 23.3k | — |

---

## 5. 快速构建与本地多节点运行

```bash
git clone https://github.com/cklxx/directkv.git
cd directkv

# 1. 运行全仓单元测试与编译
cargo test --release --workspace
cargo build --release --bins

# 2. 运行完整验证 + 性能压测套件（可选指定 NVMe 目录 DIRECTKV_NVME_DIR0 / DIRECTKV_NVME_DIR1）
./target/release/directkv-bench
./target/release/directkv-cfs-bench

# 3. 手动启动独立多进程无主集群（3 个节点）
./target/release/directkv-node --id 1 --ctrl 127.0.0.1:17001 --data 127.0.0.1:18001 --slots 1024 --block-bytes 262144 --numa 0 --nvme-dir /tmp/dkv-n1 &
./target/release/directkv-node --id 2 --ctrl 127.0.0.1:17002 --data 127.0.0.1:18002 --seeds 127.0.0.1:17001 --slots 1024 --block-bytes 262144 --numa 1 --nvme-dir /tmp/dkv-n2 &
./target/release/directkv-node --id 3 --ctrl 127.0.0.1:17003 --data 127.0.0.1:18003 --seeds 127.0.0.1:17001 --slots 1024 --block-bytes 262144 --numa 0 &
```
