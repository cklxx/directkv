use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use directkv_node::{DirectKvNode, NodeConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut node_id: u32 = 1;
    let mut ctrl: SocketAddr = "127.0.0.1:17001".parse().unwrap();
    let mut data: SocketAddr = "127.0.0.1:18001".parse().unwrap();
    let mut seeds: Vec<SocketAddr> = Vec::new();
    let mut num_slots: usize = 2048;
    let mut block_bytes: usize = 262_144;
    let mut numa: Option<i32> = None;
    let mut shm_prefix = String::from("directkv");
    let mut nvme_dirs: Vec<PathBuf> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--id" => {
                i += 1;
                node_id = args[i].parse().expect("invalid --id");
            }
            "--ctrl" => {
                i += 1;
                ctrl = args[i].parse().expect("invalid --ctrl");
            }
            "--data" => {
                i += 1;
                data = args[i].parse().expect("invalid --data");
            }
            "--seeds" => {
                i += 1;
                for s in args[i].split(',').filter(|x| !x.is_empty()) {
                    seeds.push(s.parse().expect("invalid seed addr"));
                }
            }
            "--slots" => {
                i += 1;
                num_slots = args[i].parse().expect("invalid --slots");
            }
            "--block-bytes" => {
                i += 1;
                block_bytes = args[i].parse().expect("invalid --block-bytes");
            }
            "--numa" => {
                i += 1;
                numa = Some(args[i].parse().expect("invalid --numa"));
            }
            "--shm-prefix" => {
                i += 1;
                shm_prefix = args[i].clone();
            }
            "--nvme-dir" => {
                i += 1;
                // Repeatable flag and/or comma-separated list for multi-disk striping.
                for dir in args[i].split(',').filter(|s| !s.is_empty()) {
                    nvme_dirs.push(PathBuf::from(dir));
                }
            }
            _ => {}
        }
        i += 1;
    }

    let cfg = NodeConfig {
        node_id,
        control_addr: ctrl,
        data_addr: data,
        seeds,
        num_slots,
        max_payload_len: block_bytes,
        subchunk_size: 65_536,
        numa_node: numa,
        try_mlock: true,
        enable_shm_rdma: true,
        shm_prefix,
        nvme_dirs,
        nvme_slots: num_slots * 2,
        remove_nvme_on_drop: false,
    };

    let node = DirectKvNode::start(cfg).expect("failed to start DirectKvNode");
    let stats = node.storage.metrics();
    println!(
        "[DirectKV Node {}] UP | ctrl={} | data={} | DDR={:.1} MiB (hugepage={}, mlock={}) | shm={} | ib_hca={} | nvme={}",
        node.node_id,
        node.control_addr(),
        node.data_addr(),
        stats.slab.total_bytes as f64 / (1024.0 * 1024.0),
        stats.slab.is_hugepage,
        stats.slab.is_locked,
        node.descriptor.shm_name,
        node.ib_mr.is_some(),
        stats.nvme.is_some(),
    );

    let running = Arc::new(AtomicBool::new(true));
    while running.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_secs(5));
        let alive = node.gossip.membership.ring_snapshot().alive_count();
        let m = node.storage.metrics();
        println!(
            "[Node {}] alive_nodes={} epoch={} puts={} evicts={} l1_hits={} l2_promotes={} tcp_reqs={}",
            node.node_id,
            alive,
            node.gossip.membership.epoch(),
            m.slab.total_puts,
            m.slab.total_evictions,
            m.l1_hits,
            m.l2_promotions,
            node.data_server.total_requests.load(Ordering::Relaxed),
        );
    }
}
