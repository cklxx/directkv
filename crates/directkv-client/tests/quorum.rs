//! Quorum-read + read-repair enforcement regression tests.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use directkv_client::{ClientConfig, DirectKvClient, TransportMode};
use directkv_core::BlockKey;
use directkv_node::{DirectKvNode, NodeConfig};

fn start_node(node_id: u32, seeds: Vec<SocketAddr>) -> DirectKvNode {
    let mut cfg = NodeConfig::local_default(node_id, 32, 4096);
    cfg.control_addr = "127.0.0.1:0".parse().unwrap();
    cfg.data_addr = "127.0.0.1:0".parse().unwrap();
    cfg.seeds = seeds;
    cfg.numa_node = None;
    cfg.try_mlock = false;
    cfg.enable_shm_rdma = false;
    cfg.shm_prefix = format!("dkv_q{}", std::process::id());
    cfg.nvme_dirs = Vec::new();
    cfg.remove_nvme_on_drop = false;
    DirectKvNode::start(cfg).expect("start node")
}

#[test]
fn read_quorum_timeout_skips_repair_and_single_read_repairs() {
    let node1 = start_node(1, Vec::new());
    let seed = node1.control_addr();
    let node2 = start_node(2, vec![seed]);
    let nodes = [node1, node2];

    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 2;
    cfg.write_quorum = 1;
    cfg.read_quorum = 1;
    cfg.transport_mode = TransportMode::TcpOnly;
    cfg.topology_refresh_interval = Duration::from_millis(50);
    let client = DirectKvClient::connect(cfg).expect("client connect");

    let deadline = Instant::now() + Duration::from_secs(5);
    while client.alive_nodes() < 2 && Instant::now() < deadline {
        let _ = client.refresh_topology();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(client.alive_nodes(), 2, "two-node gossip must converge");

    let key = BlockKey::from_bytes(501, b"quorum-key");
    let payload = vec![0x5Au8; 1024];
    client.put(key, &payload).expect("replicated put");

    let ring = client.ring_snapshot();
    let replicas = ring.preference_list(key, 2);
    assert_eq!(replicas.len, 2);
    let victim_id = replicas.ids[1];
    let victim = nodes
        .iter()
        .find(|n| n.node_id == victim_id)
        .expect("victim node");
    assert!(
        victim.storage.slab.delete(key, u64::MAX),
        "victim replica must have held the key"
    );
    let mut probe = Vec::new();
    assert!(victim.storage.get(key, &mut probe).unwrap().is_none());

    // R=2: only one replica responds -> TimedOut and repair must be skipped.
    let mut strict_cfg = ClientConfig::new(vec![seed]);
    strict_cfg.replication_factor = 2;
    strict_cfg.write_quorum = 1;
    strict_cfg.read_quorum = 2;
    strict_cfg.transport_mode = TransportMode::TcpOnly;
    let strict = DirectKvClient::connect(strict_cfg).expect("strict connect");
    let mut out = Vec::new();
    let err = strict
        .get_quorum_with_repair(key, &mut out)
        .expect_err("R=2 must fail when only one replica responds");
    assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
    assert!(
        victim.storage.get(key, &mut probe).unwrap().is_none(),
        "failed read quorum must skip repair"
    );

    // R=1: best replica is returned and the missing replica is repaired inline.
    let mut relaxed_cfg = ClientConfig::new(vec![seed]);
    relaxed_cfg.replication_factor = 2;
    relaxed_cfg.write_quorum = 1;
    relaxed_cfg.read_quorum = 1;
    relaxed_cfg.transport_mode = TransportMode::TcpOnly;
    let relaxed = DirectKvClient::connect(relaxed_cfg).expect("relaxed connect");
    let mut out = Vec::new();
    let res = relaxed
        .get_quorum_with_repair(key, &mut out)
        .expect("R=1 succeeds")
        .expect("key found");
    assert_eq!(out, payload);
    assert_eq!(res.len, payload.len());
    assert!(
        victim.storage.get(key, &mut probe).unwrap().is_some(),
        "successful quorum read must repair stale/missing replica"
    );
    assert_eq!(probe, payload);

    client.shutdown();
    strict.shutdown();
    relaxed.shutdown();
}

#[test]
fn single_node_put_fails_when_write_quorum_is_two() {
    let node = start_node(1, Vec::new());
    let seed = node.control_addr();

    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 2;
    cfg.write_quorum = 2;
    cfg.read_quorum = 1;
    cfg.transport_mode = TransportMode::TcpOnly;
    let client = DirectKvClient::connect(cfg).expect("client connect");
    assert_eq!(client.alive_nodes(), 1);

    let key = BlockKey::from_bytes(777, b"one-node-quorum");
    let err = client
        .put(key, b"payload")
        .expect_err("put must fail when only 1 replica is alive but W=2");
    assert_eq!(err.kind(), std::io::ErrorKind::NotConnected);

    // Nothing may have been committed to the single node.
    let mut probe = Vec::new();
    assert!(node.storage.get(key, &mut probe).unwrap().is_none());

    client.shutdown();
}
