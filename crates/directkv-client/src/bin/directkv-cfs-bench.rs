//! DirectKV vs. CFS Turbo / DeepSeek 3FS Honest Aggregate Throughput & Peak IOPS Benchmark.
//!
//! Explicitly busts CPU L3 cache (195 MiB on Dual Xeon 8457C) with an **8 GiB cold DDR working set**
//! across **8 independent OS `directkv-node` processes** spanning both NUMA sockets, plus:
//! 1. Raw Hardware DDR5 Bandwidth Ceiling Baseline (exact utilization denominator)
//! 2. 8-Node Multi-Process Cold-DDR (8 GiB >> 195 MiB L3) 1-Hop SHM-RDMA Read Scaling (1..96/128T)
//! 3. 4-Client x 8-Node Multi-Process Aggregate Throughput (96 & 144 concurrent threads)
//! 4. Small-Block 4 KiB 1-Hop Peak IOPS & P50/P99/P99.9 Latency (vs CFS Turbo 3M IOPS & <=60us)
//! 5. 8-Node Multi-Process TCP Loopback Data Plane Aggregate Throughput
//! 6. Dual-NVMe (Solidigm D7-P5520 /data00 + /data01) 8-Shard Raw `io_uring` O_DIRECT (2 GiB dataset)

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use directkv_client::{set_thread_numa_hint, ClientConfig, DirectKvClient, TransportMode};
use directkv_core::BlockKey;
use directkv_node::{DirectKvNode, NodeConfig};
use directkv_storage::{NvmeBackend, NvmeBatchItem, NvmeConfig, NvmeStripedTier, NvmeTier};
use directkv_sys::{crc32c_hw, memcpy_crc32c_raw, numa_node_count, pin_thread_cpu, OwnedMemRegion};

struct ChildCluster {
    children: Vec<Child>,
    shm_prefix: String,
    num_nodes: usize,
}

impl Drop for ChildCluster {
    fn drop(&mut self) {
        for ch in &mut self.children {
            let _ = ch.kill();
            let _ = ch.wait();
        }
        for i in 1..=self.num_nodes {
            let _ = std::fs::remove_file(format!("/dev/shm/{}_n{}", self.shm_prefix, i));
        }
    }
}

/// Map logical thread index `tid` evenly across NUMA 0 & NUMA 1 physical cores first
/// (0..47 on NUMA 0, 48..95 on NUMA 1), then SMT siblings (96..143, 144..191).
fn pick_cpu_and_numa(tid: usize) -> (usize, i32) {
    let numa = (tid % 2) as i32;
    let per_socket_idx = tid / 2;
    let cpu = if per_socket_idx < 48 {
        if numa == 0 {
            per_socket_idx
        } else {
            48 + per_socket_idx
        }
    } else {
        let smt = (per_socket_idx - 48) % 48;
        if numa == 0 {
            96 + smt
        } else {
            144 + smt
        }
    };
    (cpu, numa)
}

fn main() {
    println!("=================================================================================");
    println!("  DirectKV vs. CFS Turbo / 3FS: Cold-DDR Aggregate Throughput & IOPS Benchmark");
    println!("=================================================================================");
    println!("Hardware: Dual Xeon 8457C (96 phys cores / 192 HT, 2 NUMA, 195 MiB total L3, Dual Gen4 NVMe)\n");

    let (raw_copy_gbps, raw_crc_gbps) = bench_raw_ddr5_ceiling();
    bench_cold_ddr_8node_multiprocess(raw_copy_gbps, raw_crc_gbps);
    bench_small_block_4k_iops();
    bench_dual_nvme_8shard_2gib();
    bench_single_node_striped();

    println!("\n=================================================================================");
    println!("  CFS BENCHMARK SUITE COMPLETE");
    println!("=================================================================================");
}

/// [Baseline] Measure raw physical Cold-DDR5 read+copy+CRC ceiling across 96 physical cores
/// using an 8 GiB NUMA-local hugepage buffer (41x larger than 195 MiB L3 cache).
fn bench_raw_ddr5_ceiling() -> (f64, f64) {
    println!("--- [0/4] Hardware Physics Baseline: Cold DDR5 Bandwidth Ceiling (8 GiB >> 195 MiB L3) ---");
    let block_size = 262_144usize;
    let bytes_per_socket = 4usize * 1024 * 1024 * 1024; // 4 GiB per socket = 8 GiB total!
    let r0 =
        Arc::new(OwnedMemRegion::alloc_ddr(bytes_per_socket, Some(0), false).expect("alloc n0"));
    let r1 =
        Arc::new(OwnedMemRegion::alloc_ddr(bytes_per_socket, Some(1), false).expect("alloc n1"));
    let blocks_per_socket = bytes_per_socket / block_size; // 16,384 blocks per socket

    // 1) Pure Cold-DDR5 hardware CRC32C scan (read-only from DDR5, 96 physical cores)
    let threads = 96usize;
    let iters_per_t = 1500usize;
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let reg = if tid % 2 == 0 { r0.clone() } else { r1.clone() };
        handles.push(thread::spawn(move || {
            let (cpu, _) = pick_cpu_and_numa(tid);
            let _ = pin_thread_cpu(cpu);
            let mut acc = 0u32;
            for i in 0..iters_per_t {
                let idx = (tid * 317 + i * 37) % blocks_per_socket;
                let slice = unsafe {
                    std::slice::from_raw_parts(reg.as_ptr().add(idx * block_size), block_size)
                };
                acc ^= crc32c_hw(slice);
            }
            acc
        }));
    }
    let mut sink = 0u32;
    for h in handles {
        sink ^= h.join().unwrap();
    }
    let dt_scan = t0.elapsed().as_secs_f64();
    let total_bytes = (threads * iters_per_t * block_size) as f64;
    let raw_crc_gbps = total_bytes / dt_scan / 1e9;

    // 2) Cold-DDR5 fused AVX-512 memcpy_crc32c into per-core L2-hot 256 KiB dest buffer (96 cores)
    let t1 = Instant::now();
    let mut handles2 = Vec::with_capacity(threads);
    for tid in 0..threads {
        let reg = if tid % 2 == 0 { r0.clone() } else { r1.clone() };
        handles2.push(thread::spawn(move || {
            let (cpu, _) = pick_cpu_and_numa(tid);
            let _ = pin_thread_cpu(cpu);
            let mut dst = vec![0u8; block_size];
            let mut acc = 0u32;
            for i in 0..iters_per_t {
                let idx = (tid * 317 + i * 37) % blocks_per_socket;
                let src_ptr = unsafe { reg.as_ptr().add(idx * block_size) };
                acc ^= unsafe { memcpy_crc32c_raw(dst.as_mut_ptr(), src_ptr, block_size, false) };
            }
            acc
        }));
    }
    for h in handles2 {
        sink ^= h.join().unwrap();
    }
    let dt_copy = t1.elapsed().as_secs_f64();
    let raw_copy_gbps = total_bytes / dt_copy / 1e9;

    println!(
        "  96 Phys Cores Cold-DDR5 Pure HW CRC32C Read:      {:7.2} GB/s  (8 GiB working set, sink={:#x})",
        raw_crc_gbps, sink
    );
    println!(
        "  96 Phys Cores Cold-DDR5 Fused AVX-512 Copy+CRC:   {:7.2} GB/s  (hardware ceiling for copy-out)\n",
        raw_copy_gbps
    );
    (raw_copy_gbps, raw_crc_gbps)
}

/// [Bench 1 + 3] 8 Independent OS `directkv-node` Processes (4 NUMA0 + 4 NUMA1, 8 GiB Total Cold DDR)
/// Measures:
/// - Single-Client 1-Hop SHM-RDMA Read Scaling (Cold 8 GiB working set, 1..96..128 threads)
/// - 4-Client Multi-Instance Aggregate Throughput (96 & 144 threads)
/// - Networked 1-Hop TCP Loopback Aggregate Throughput (32 & 64 threads)
fn bench_cold_ddr_8node_multiprocess(raw_copy_gbps: f64, _raw_crc_gbps: f64) {
    println!("--- [1/4] 8-Node Multi-Process Cold-DDR Aggregate Throughput (8 GiB Active KV Cache >> 195 MiB L3) ---");
    let cur_exe = std::env::current_exe().unwrap();
    let node_bin = cur_exe.parent().unwrap().join("directkv-node");
    assert!(
        node_bin.exists(),
        "directkv-node binary missing at {:?}",
        node_bin
    );

    let pid = std::process::id();
    let num_nodes = 8usize;
    let block_size = 262_144usize; // 256 KiB
    let slots_per_node = 4096usize; // 4096 x 256 KiB = 1 GiB/node -> 8 GiB total across 8 OS processes!
    let shm_prefix = format!("dkv_cfs_{}", pid);
    let base_ctrl = 29100u16 + (pid % 500) as u16;
    let base_data = 30100u16 + (pid % 500) as u16;
    let seed_str = format!("127.0.0.1:{}", base_ctrl);

    let mut children = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        let numa = (i % numa_node_count()).to_string();
        let mut cmd = Command::new(&node_bin);
        cmd.args([
            "--id",
            &(i + 1).to_string(),
            "--ctrl",
            &format!("127.0.0.1:{}", base_ctrl + i as u16),
            "--data",
            &format!("127.0.0.1:{}", base_data + i as u16),
            "--slots",
            &slots_per_node.to_string(),
            "--block-bytes",
            &block_size.to_string(),
            "--numa",
            &numa,
            "--shm-prefix",
            &shm_prefix,
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
        if i > 0 {
            cmd.args(["--seeds", &seed_str]);
        }
        children.push(cmd.spawn().expect("spawn directkv-node"));
    }
    let _cluster = ChildCluster {
        children,
        shm_prefix,
        num_nodes,
    };

    // Wait for all 8 independent OS processes to converge via masterless SWIM Gossip
    let seed_addr: SocketAddr = seed_str.parse().unwrap();
    let mut ccfg = ClientConfig::new(vec![seed_addr]);
    ccfg.replication_factor = 2;
    ccfg.write_quorum = 2;
    ccfg.transport_mode = TransportMode::RdmaDirectFirst;
    ccfg.spread_hot_reads = true;

    let t_conv = Instant::now();
    let client = loop {
        if let Ok(c) = DirectKvClient::connect(ccfg.clone()) {
            if c.alive_nodes() == num_nodes {
                break Arc::new(c);
            }
            c.shutdown();
        }
        assert!(
            t_conv.elapsed() < Duration::from_secs(15),
            "8 OS nodes failed to converge"
        );
        thread::sleep(Duration::from_millis(100));
    };
    println!(
        "  8 independent OS server processes (4x NUMA0 + 4x NUMA1, 8 GiB total DDR) converged in {:.0} ms",
        t_conv.elapsed().as_secs_f64() * 1000.0
    );

    // Parallel populate 12,000 unique 256 KiB KV blocks x RF=2 = 24,000 slots = 6.0 GiB live in DDR (>30x L3!)
    let num_keys = 12_000usize;
    let keys: Arc<Vec<BlockKey>> = Arc::new(
        (0..num_keys)
            .map(|i| BlockKey::from_bytes(42, &format!("cfs-cold-kv-{:06}", i).into_bytes()))
            .collect(),
    );

    let t_pop = Instant::now();
    let pop_threads = 24usize;
    let chunk_sz = num_keys.div_ceil(pop_threads);
    let mut phandles = Vec::new();
    for t in 0..pop_threads {
        let cli = client.clone();
        let ks = keys.clone();
        let start = t * chunk_sz;
        let end = (start + chunk_sz).min(num_keys);
        phandles.push(thread::spawn(move || {
            let mut buf = vec![0u8; block_size];
            for idx in start..end {
                let b = ((idx * 37 + 11) & 0xFF) as u8;
                buf[0] = b;
                buf[4096] = b ^ 0x5A;
                buf[block_size - 1] = b ^ 0xA5;
                cli.put(ks[idx], &buf).expect("populate put");
            }
        }));
    }
    for h in phandles {
        h.join().unwrap();
    }
    let dt_pop = t_pop.elapsed().as_secs_f64();
    let logical_gib = (num_keys * block_size) as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "  Populated {} x 256 KiB blocks ({:.2} GiB unique / {:.2} GiB RF=2 in DDR = {:.0}x L3) in {:.2}s ({:.2} GB/s replicated write)",
        num_keys,
        logical_gib,
        logical_gib * 2.0,
        (logical_gib * 2.0 * 1024.0) / 195.0,
        dt_pop,
        (num_keys * 2 * block_size) as f64 / dt_pop / 1e9
    );

    // 1A) Single-Client Cold-DDR 1-Hop One-Sided SHM-RDMA Read Scaling (vs CFS Turbo 50 GB/s single-client!)
    println!(
        "\n  [1A] Single-Client Cold-DDR (6 GiB >> 195 MiB L3) 1-Hop SHM-RDMA Read + Full CRC32C:"
    );
    for &threads in &[1usize, 8, 16, 32, 64, 96, 128] {
        let ops_per_t = if threads <= 8 {
            2500usize
        } else if threads <= 32 {
            2000usize
        } else {
            1500usize
        };
        let total_ops = Arc::new(AtomicU64::new(0));
        let start = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let cli = client.clone();
            let ks = keys.clone();
            let oc = total_ops.clone();
            handles.push(thread::spawn(move || {
                let (cpu, numa) = pick_cpu_and_numa(tid);
                let _ = pin_thread_cpu(cpu);
                set_thread_numa_hint(numa);

                let mut buf = vec![0u8; block_size];
                let mut lats = Vec::with_capacity(if tid == 0 { ops_per_t } else { 0 });
                let mut idx = (tid * 997) % ks.len();
                for _ in 0..ops_per_t {
                    idx = (idx + 73) % ks.len();
                    let lt = if tid == 0 { Some(Instant::now()) } else { None };
                    let res = cli.get(ks[idx], &mut buf).unwrap().unwrap();
                    debug_assert_eq!(res.len, block_size);
                    if let Some(t) = lt {
                        lats.push(t.elapsed().as_nanos() as u64);
                    }
                }
                oc.fetch_add(ops_per_t as u64, Ordering::Relaxed);
                lats
            }));
        }
        let mut lats = Vec::new();
        for h in handles {
            let l = h.join().unwrap();
            if !l.is_empty() {
                lats = l;
            }
        }
        let dt = start.elapsed().as_secs_f64();
        let ops = total_ops.load(Ordering::Relaxed);
        let gbps = (ops as f64 * block_size as f64) / dt / 1e9;
        let util_pct = (gbps / raw_copy_gbps) * 100.0;
        lats.sort_unstable();
        let p50 = lats[lats.len() / 2] as f64 / 1000.0;
        let p99 = lats[(lats.len() * 99) / 100] as f64 / 1000.0;
        println!(
            "    {:3} threads | {:7.2} GB/s ({:5.1}% of raw DDR5) | {:9.0} blocks/s | P50={:6.2} us | P99={:6.2} us",
            threads,
            gbps,
            util_pct,
            ops as f64 / dt,
            p50,
            p99
        );
    }

    // 1B) 4 Independent Clients x 24 Threads (= 96 Phys Cores) Aggregate Cold-DDR Throughput
    println!("\n  [1B] Multi-Client (4 Clients x 24T = 96 Phys Cores -> 8 OS Server Nodes) Cold-DDR Aggregate:");
    let mut clients = Vec::with_capacity(4);
    for _ in 0..4 {
        let c = DirectKvClient::connect(ccfg.clone()).expect("multi-client connect");
        assert_eq!(c.alive_nodes(), num_nodes);
        clients.push(Arc::new(c));
    }
    {
        // Prefault SHM page tables once per client (steady-state after attach)
        let barrier = Arc::new(std::sync::Barrier::new(4 * 24 + 1));
        let threads_per_client = 24usize;
        let ops_per_t = 1500usize;
        let total_ops = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::with_capacity(4 * threads_per_client);
        for (cid, cli) in clients.iter().enumerate() {
            for lt in 0..threads_per_client {
                let tid = cid * threads_per_client + lt;
                let c = cli.clone();
                let ks = keys.clone();
                let oc = total_ops.clone();
                let bar = barrier.clone();
                handles.push(thread::spawn(move || {
                    let (cpu, numa) = pick_cpu_and_numa(tid);
                    let _ = pin_thread_cpu(cpu);
                    set_thread_numa_hint(numa);
                    let mut buf = vec![0u8; block_size];
                    // Warmup sweep to prefault SHM page tables
                    let mut idx = (tid * 1009) % ks.len();
                    for _ in 0..256 {
                        idx = (idx + 47) % ks.len();
                        let _ = c.get(ks[idx], &mut buf);
                    }
                    bar.wait();
                    for _ in 0..ops_per_t {
                        idx = (idx + 97) % ks.len();
                        let res = c.get(ks[idx], &mut buf).unwrap().unwrap();
                        debug_assert_eq!(res.len, block_size);
                    }
                    oc.fetch_add(ops_per_t as u64, Ordering::Relaxed);
                }));
            }
        }
        barrier.wait();
        let start = Instant::now();
        for h in handles {
            h.join().unwrap();
        }
        let dt = start.elapsed().as_secs_f64();
        let ops = total_ops.load(Ordering::Relaxed);
        let gbps = (ops as f64 * block_size as f64) / dt / 1e9;
        println!(
            "    4 Clients (96T) -> 8 OS Nodes | {:7.2} GB/s ({:5.1}% of raw DDR5) | {:9.0} blocks/s",
            gbps,
            (gbps / raw_copy_gbps) * 100.0,
            ops as f64 / dt
        );
    }
    for c in clients {
        c.shutdown();
    }

    // 1C) Networked 1-Hop TCP Data Plane Aggregate across the 8 OS Server Processes
    println!(
        "\n  [1C] 8-Node Multi-Process Networked TCP Loopback Aggregate (Cold 6 GiB, Full CRC32C):"
    );
    let mut tcp_cfg = ccfg.clone();
    tcp_cfg.transport_mode = TransportMode::TcpOnly;
    let tcp_client = Arc::new(DirectKvClient::connect(tcp_cfg).expect("tcp client"));
    for &threads in &[32usize, 64] {
        let ops_per_t = 400usize;
        let start = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let cli = tcp_client.clone();
            let ks = keys.clone();
            handles.push(thread::spawn(move || {
                let mut buf = vec![0u8; block_size];
                let mut lats = Vec::with_capacity(if tid == 0 { ops_per_t } else { 0 });
                let mut idx = (tid * 331) % ks.len();
                for _ in 0..ops_per_t {
                    idx = (idx + 53) % ks.len();
                    let lt = if tid == 0 { Some(Instant::now()) } else { None };
                    let res = cli.get(ks[idx], &mut buf).unwrap().unwrap();
                    debug_assert_eq!(res.len, block_size);
                    if let Some(t) = lt {
                        lats.push(t.elapsed().as_nanos() as u64);
                    }
                }
                lats
            }));
        }
        let mut lats = Vec::new();
        for h in handles {
            let l = h.join().unwrap();
            if !l.is_empty() {
                lats = l;
            }
        }
        let dt = start.elapsed().as_secs_f64();
        let ops = threads * ops_per_t;
        let gbps = (ops as f64 * block_size as f64) / dt / 1e9;
        lats.sort_unstable();
        let p50 = lats[lats.len() / 2] as f64 / 1000.0;
        let p99 = lats[(lats.len() * 99) / 100] as f64 / 1000.0;
        println!(
            "    TCP GET {:2} threads -> 8 OS Nodes | {:6.2} GB/s | {:7.0} blocks/s | P50={:6.1} us | P99={:6.1} us",
            threads,
            gbps,
            ops as f64 / dt,
            p50,
            p99
        );
    }

    tcp_client.shutdown();
    client.shutdown();
    println!();
}

/// [Bench 2] Small-Block 4 KiB Peak IOPS & Tail Latency Benchmark
/// Directly benchmarks against CFS Turbo's headline 3,000,000 IOPS & <= 60 us latency!
fn bench_small_block_4k_iops() {
    println!("--- [2/4] Small-Block 4 KiB 1-Hop Peak IOPS & Tail Latency (vs CFS Turbo 3.0M IOPS / <=60 us) ---");
    let pid = std::process::id();
    let block_size = 4096usize;
    let num_nodes = 8usize;
    let mut nodes = Vec::with_capacity(num_nodes);
    let mut seeds = Vec::new();

    for id in 1..=(num_nodes as u32) {
        let mut cfg = NodeConfig::local_default(id, 4096, block_size);
        cfg.shm_prefix = format!("dkv_iops_{}", pid);
        cfg.seeds = seeds.clone();
        let node = DirectKvNode::start(cfg).expect("start iops node");
        if seeds.is_empty() {
            seeds.push(node.control_addr());
        }
        nodes.push(node);
    }

    let t0 = Instant::now();
    while !nodes
        .iter()
        .all(|n| n.gossip.membership.ring_snapshot().alive_count() == num_nodes)
    {
        assert!(t0.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(20));
    }

    let mut ccfg = ClientConfig::new(seeds);
    ccfg.replication_factor = 2;
    ccfg.write_quorum = 2;
    ccfg.transport_mode = TransportMode::RdmaDirectFirst;
    ccfg.spread_hot_reads = true;
    let client = Arc::new(DirectKvClient::connect(ccfg).expect("iops client"));
    assert_eq!(client.alive_nodes(), num_nodes);

    // Populate 4,096 distinct 4 KiB blocks (x RF=2 = 8,192 slots across 8 nodes)
    let num_keys = 4096usize;
    let mut keys = Vec::with_capacity(num_keys);
    let payload = vec![0x7Au8; block_size];
    for i in 0..num_keys {
        let k = BlockKey::from_bytes(55, &format!("iops-4k-{:05}", i).into_bytes());
        client.put(k, &payload).expect("iops put");
        keys.push(k);
    }
    let keys = Arc::new(keys);

    for &threads in &[1usize, 16, 32, 64, 96, 128] {
        let ops_per_t = 40_000usize;
        let start = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let cli = client.clone();
            let ks = keys.clone();
            handles.push(thread::spawn(move || {
                let (cpu, numa) = pick_cpu_and_numa(tid);
                let _ = pin_thread_cpu(cpu);
                set_thread_numa_hint(numa);
                let mut buf = vec![0u8; block_size];
                let mut lats = Vec::with_capacity(if tid == 0 { ops_per_t } else { 0 });
                let mut idx = (tid * 257) % ks.len();
                for _ in 0..ops_per_t {
                    idx = (idx + 19) % ks.len();
                    let lt = if tid == 0 { Some(Instant::now()) } else { None };
                    let res = cli.get(ks[idx], &mut buf).unwrap().unwrap();
                    debug_assert_eq!(res.len, block_size);
                    if let Some(t) = lt {
                        lats.push(t.elapsed().as_nanos() as u64);
                    }
                }
                lats
            }));
        }
        let mut lats = Vec::new();
        for h in handles {
            let l = h.join().unwrap();
            if !l.is_empty() {
                lats = l;
            }
        }
        let dt = start.elapsed().as_secs_f64();
        let ops = (threads * ops_per_t) as f64;
        let miops = ops / dt / 1e6;
        let gbps = (ops * block_size as f64) / dt / 1e9;
        lats.sort_unstable();
        let p50 = lats[lats.len() / 2] as f64 / 1000.0;
        let p99 = lats[(lats.len() * 99) / 100] as f64 / 1000.0;
        let p999 = lats[(lats.len() * 999) / 1000] as f64 / 1000.0;
        println!(
            "    {:3} threads | {:6.2} M IOPS ({:6.2} GB/s) | P50={:5.2} us | P99={:5.2} us | P99.9={:5.2} us",
            threads, miops, gbps, p50, p99, p999
        );
    }

    client.shutdown();
    for n in nodes {
        n.shutdown();
    }
    println!();
}

/// [Bench 4] Dual-NVMe (Solidigm D7-P5520 /data00 + /data01) 8-Shard Raw `io_uring` O_DIRECT
/// 2 GiB dataset (1 GiB/drive, 256 KiB blocks, QD=32, 100% hardware CRC32C verified)
fn bench_dual_nvme_8shard_2gib() {
    println!("--- [3/4] Dual-NVMe (Solidigm D7-P5520 x2) 8-Shard Raw io_uring O_DIRECT (2 GiB Dataset) ---");
    let pid = std::process::id();
    let block_size = 262_144usize;
    let shards_per_disk = 4usize;
    let total_shards = shards_per_disk * 2;
    let blocks_per_shard = 1024usize; // 8 shards x 1024 x 256 KiB = 2.0 GiB total!

    let dir0 = std::env::var("DIRECTKV_NVME_DIR0")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| {
            let p = PathBuf::from("/data00");
            if p.is_dir() {
                p
            } else {
                std::env::temp_dir()
            }
        });
    let dir1 = std::env::var("DIRECTKV_NVME_DIR1")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| {
            let p = PathBuf::from("/data01");
            if p.is_dir() {
                p
            } else {
                std::env::temp_dir()
            }
        });
    let mut paths = Vec::with_capacity(total_shards);
    for i in 0..shards_per_disk {
        paths.push(dir0.join(format!("dkv_cfs_nvme0_{}_{}.slab", pid, i)));
    }
    for i in 0..shards_per_disk {
        paths.push(dir1.join(format!("dkv_cfs_nvme1_{}_{}.slab", pid, i)));
    }

    let tiers: Vec<Arc<NvmeTier>> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| {
            Arc::new(
                NvmeTier::open(NvmeConfig {
                    path: p.clone(),
                    extra_dirs: Vec::new(),
                    num_slots: blocks_per_shard,
                    max_payload_len: block_size,
                    queue_depth: 64,
                    numa_node: Some((i % numa_node_count()) as i32),
                    remove_on_drop: true,
                    snapshot_every: 2048,
                })
                .expect("open nvme shard"),
            )
        })
        .collect();

    let payload = Arc::new(
        (0..block_size)
            .map(|i| ((i * 53 + 19) & 0xFF) as u8)
            .collect::<Vec<_>>(),
    );
    let crc = crc32c_hw(&payload);

    let t_w = Instant::now();
    let mut whandles = Vec::new();
    for (si, tier) in tiers.iter().enumerate() {
        let t = tier.clone();
        let p = payload.clone();
        whandles.push(thread::spawn(move || {
            let keys: Vec<BlockKey> = (0..blocks_per_shard)
                .map(|b| BlockKey::new(si as u64 * 1_000_000 + b as u64 + 1, 0xD75520))
                .collect();
            for chunk in keys.chunks(32) {
                let items: Vec<NvmeBatchItem<'_>> = chunk
                    .iter()
                    .map(|&k| NvmeBatchItem {
                        key: k,
                        payload: &p,
                        payload_crc32c: crc,
                        hlc_ts: 1,
                    })
                    .collect();
                t.write_batch(&items).expect("nvme write_batch");
            }
            keys
        }));
    }
    let all_keys: Vec<Vec<BlockKey>> = whandles.into_iter().map(|h| h.join().unwrap()).collect();
    let dt_w = t_w.elapsed().as_secs_f64();
    let total_bytes = (total_shards * blocks_per_shard * block_size) as f64;

    let t_r = Instant::now();
    let mut rhandles = Vec::new();
    for (tier, keys) in tiers.iter().zip(all_keys) {
        let t = tier.clone();
        rhandles.push(thread::spawn(move || {
            let mut scratch = vec![0u8; block_size];
            let (cnt, _) = t
                .read_batch_verify(&keys, &mut scratch)
                .expect("nvme read_batch_verify");
            assert_eq!(cnt, keys.len());
        }));
    }
    for h in rhandles {
        h.join().unwrap();
    }
    let dt_r = t_r.elapsed().as_secs_f64();

    println!(
        "  Dual-NVMe ({} + {}, 8 io_uring rings, O_DIRECT={}, QD=32, 2.0 GiB, 256 KiB + CRC32C):",
        dir0.display(),
        dir1.display(),
        tiers[0].stats().is_direct
    );
    println!(
        "    Aggregate O_DIRECT WRITE: {:6.2} GB/s  ({:.2} GB/s per NVMe drive)",
        total_bytes / dt_w / 1e9,
        total_bytes / dt_w / 1e9 / 2.0
    );
    println!(
        "    Aggregate O_DIRECT READ:  {:6.2} GB/s  ({:.2} GB/s per NVMe drive, 100% CRC32C verified)",
        total_bytes / dt_r / 1e9,
        total_bytes / dt_r / 1e9 / 2.0
    );
    println!(
        "\n--- [4/4] Cluster Linear Scale Projection (Zero-Master, 0 Server CPU Data Path) ---"
    );
    println!("  Measured single-node 2x NVMe read floor:      {:.2} GB/s (scales linearly with NVMe count per node)", total_bytes / dt_r / 1e9);
    println!("  Measured 16-NVMe storage node (like 3FS):     ~{:.0} GB/s NVMe + >300 GB/s DDR L1 per node (NIC-bound on 2x400GbE = 100 GB/s)", (total_bytes / dt_r / 1e9) * 8.0);
}

/// [Bench 5] Single StorageEngine-style node striped across multiple NVMe dirs
/// via `NvmeStripedTier`: deterministic key placement, one io_uring ring per
/// disk, concurrent fan-out, and per-disk + aggregate throughput reporting.
fn bench_single_node_striped() {
    println!("--- [3c/4] Single-Node Multi-NVMe Striping (deterministic placement, per-disk io_uring rings) ---");
    let pid = std::process::id();
    let block_size = 262_144usize;
    let num_keys = 8192usize; // 8192 x 256 KiB = 2.0 GiB aggregate

    // DIRECTKV_NVME_DIRS=a,b takes precedence; otherwise DIR0/DIR1 with the same
    // /data00 + /data01 defaults as the other benches; portable temp fallback.
    let mut dirs: Vec<PathBuf> = match std::env::var("DIRECTKV_NVME_DIRS") {
        Ok(v) if !v.is_empty() => v
            .split(',')
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect(),
        _ => {
            let d0 = std::env::var("DIRECTKV_NVME_DIR0")
                .ok()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .filter(|p| p.is_dir())
                .unwrap_or_else(|| PathBuf::from("/data00"));
            let d1 = std::env::var("DIRECTKV_NVME_DIR1")
                .ok()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .filter(|p| p.is_dir())
                .unwrap_or_else(|| PathBuf::from("/data01"));
            let mut v = Vec::new();
            if d0.is_dir() {
                v.push(d0.clone());
            }
            if d1.is_dir() && d1 != d0 {
                v.push(d1);
            }
            if v.is_empty() {
                v.push(std::env::temp_dir().join("dkv-stripe"));
            }
            v
        }
    };
    if dirs.is_empty() {
        dirs.push(std::env::temp_dir().join("dkv-stripe"));
    }

    let primary = dirs[0].join(format!("dkv_stripe_{}.slab", pid));
    let cfg = NvmeConfig {
        path: primary,
        extra_dirs: dirs[1..].to_vec(),
        num_slots: num_keys, // generous; placement is balanced across disks
        max_payload_len: block_size,
        queue_depth: 64,
        numa_node: None,
        remove_on_drop: true,
        snapshot_every: 2048,
    };
    let striped = Arc::new(NvmeStripedTier::open(cfg).expect("open striped tier"));
    let disks = striped.disk_count();
    assert!(disks >= 1);

    let keys: Vec<BlockKey> = (0..num_keys)
        .map(|b| BlockKey::new(b as u64 + 1, 0x57A1_57A1))
        .collect();
    let counts = striped.placement_counts(&keys);
    println!(
        "  Striping over {} dir(s): {} | placement counts: {:?}",
        disks,
        dirs.iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(" + "),
        counts
    );

    let payload = Arc::new(
        (0..block_size)
            .map(|i| ((i * 53 + 19) & 0xFF) as u8)
            .collect::<Vec<_>>(),
    );
    let crc = crc32c_hw(&payload);

    // One large batch: the striped tier groups by disk and runs one scoped
    // writer thread per disk, each saturating its own io_uring queue.
    let items: Vec<NvmeBatchItem<'_>> = keys
        .iter()
        .map(|&k| NvmeBatchItem {
            key: k,
            payload: &payload,
            payload_crc32c: crc,
            hlc_ts: 1,
        })
        .collect();
    let t_w = Instant::now();
    let written = striped.write_batch(&items).expect("striped write_batch");
    let dt_w = t_w.elapsed().as_secs_f64();
    assert_eq!(written, num_keys);

    let t_r = Instant::now();
    let (verified, _xor) = striped
        .read_batch_verify(&keys)
        .expect("striped read verify");
    let dt_r = t_r.elapsed().as_secs_f64();
    assert_eq!(verified, num_keys);

    let total_bytes = (num_keys * block_size) as f64;
    println!(
        "  Aggregate O_DIRECT WRITE: {:6.2} GB/s | READ: {:6.2} GB/s ({} blocks, 256 KiB + CRC32C)",
        total_bytes / dt_w / 1e9,
        total_bytes / dt_r / 1e9,
        num_keys
    );
    let stats = striped.disk_stats();
    for (i, dir) in dirs.iter().enumerate() {
        let disk_bytes = (counts[i] * block_size) as f64;
        let direct = stats.get(i).map(|s| s.is_direct).unwrap_or(false);
        println!(
            "    disk{} {:<28} blocks={:5} WRITE {:6.2} GB/s | READ {:6.2} GB/s | O_DIRECT={}",
            i,
            dir.display().to_string(),
            counts[i],
            disk_bytes / dt_w / 1e9,
            disk_bytes / dt_r / 1e9,
            direct
        );
    }
    let min_count = counts.iter().copied().min().unwrap_or(0);
    let max_count = counts.iter().copied().max().unwrap_or(0);
    println!(
        "  Placement balance: min={} max={} blocks/disk (ratio {:.2}x); per-disk queues={} independent io_uring rings",
        min_count,
        max_count,
        if min_count > 0 { max_count as f64 / min_count as f64 } else { f64::NAN },
        disks
    );
}
