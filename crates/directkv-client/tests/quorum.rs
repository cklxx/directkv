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

    // NotFound is a valid replica response and counts toward R: delete victim
    // again and verify R=2 succeeds (repairing victim) instead of timing out.
    assert!(victim.storage.slab.delete(key, u64::MAX));
    let mut strict_cfg = ClientConfig::new(vec![seed]);
    strict_cfg.replication_factor = 2;
    strict_cfg.write_quorum = 1;
    strict_cfg.read_quorum = 2;
    strict_cfg.transport_mode = TransportMode::TcpOnly;
    let strict = DirectKvClient::connect(strict_cfg).expect("strict connect");
    let strict_repairs_before = strict
        .metrics
        .read_repairs
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(strict_repairs_before, 0);
    let mut out = Vec::new();
    let res = strict
        .get_quorum_with_repair(key, &mut out)
        .expect("R=2 counts NotFound response")
        .expect("key found on healthy replica");
    assert_eq!(out, payload);
    assert_eq!(res.len, payload.len());
    assert!(
        victim.storage.get(key, &mut probe).unwrap().is_some(),
        "R=2 quorum read must repair the stale NotFound replica"
    );
    assert_eq!(probe, payload);

    // With a replica truly unreachable, R=2 must fail closed and skip repair.
    assert!(victim.storage.slab.delete(key, u64::MAX));
    assert!(victim.storage.get(key, &mut probe).unwrap().is_none());
    victim.data_server.shutdown();
    let repairs_before = strict
        .metrics
        .read_repairs
        .load(std::sync::atomic::Ordering::Relaxed);
    let mut out = Vec::new();
    let err = strict
        .get_quorum_with_repair(key, &mut out)
        .expect_err("R=2 must fail when only one replica actually responds");
    assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
    assert_eq!(
        strict
            .metrics
            .read_repairs
            .load(std::sync::atomic::Ordering::Relaxed),
        repairs_before,
        "failed read quorum must skip repair"
    );
    assert!(victim.storage.get(key, &mut probe).unwrap().is_none());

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

#[test]
fn read_quorum_fails_closed_when_alive_replicas_below_configured_r() {
    let node = start_node(1, Vec::new());
    let seed = node.control_addr();
    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 1;
    cfg.write_quorum = 1;
    cfg.read_quorum = 2;
    cfg.transport_mode = TransportMode::TcpOnly;
    let client = DirectKvClient::connect(cfg).expect("connect");
    assert_eq!(client.alive_nodes(), 1);
    let key = BlockKey::from_bytes(900, b"alive-below-r");
    let mut out = Vec::new();
    let err = client
        .get_quorum_with_repair(key, &mut out)
        .expect_err("alive=1 < R=2 must fail closed");
    assert_eq!(err.kind(), std::io::ErrorKind::NotConnected);
    client.shutdown();
}

#[test]
fn read_quorum_counts_tombstone_responses_and_repairs_without_resurrection() {
    let node1 = start_node(1, Vec::new());
    let seed = node1.control_addr();
    let node2 = start_node(2, vec![seed]);
    let nodes = [node1, node2];

    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 2;
    cfg.write_quorum = 2;
    cfg.read_quorum = 2;
    cfg.transport_mode = TransportMode::TcpOnly;
    let client = DirectKvClient::connect(cfg).expect("connect");
    let deadline = Instant::now() + Duration::from_secs(5);
    while client.alive_nodes() < 2 && Instant::now() < deadline {
        let _ = client.refresh_topology();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(client.alive_nodes(), 2);

    let key = BlockKey::from_bytes(901, b"tombstone-quorum");
    let old_payload = vec![0x11u8; 512];
    client.put(key, &old_payload).expect("replicated put");

    // Delete on exactly one replica with a newer durable tombstone HLC.
    let ring = client.ring_snapshot();
    let replicas = ring.preference_list(key, 2);
    assert_eq!(replicas.len, 2);
    let tomb_ts = u64::MAX - 7;
    let tomb_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[0])
        .expect("replica 0 node");
    let stale_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[1])
        .expect("replica 1 node");
    assert!(tomb_node.storage.delete(key, tomb_ts).unwrap());

    // Quorum read must pick the tombstone over the older value, return None,
    // and repair the stale replica with a durable delete.
    let mut out = vec![0xAAu8; 16];
    assert!(
        client
            .get_quorum_with_repair(key, &mut out)
            .expect("quorum read succeeds")
            .is_none(),
        "tombstone must win over older value"
    );
    assert!(out.is_empty(), "tombstone read returns None");
    let mut probe = Vec::new();
    assert!(
        stale_node.storage.get(key, &mut probe).unwrap().is_none(),
        "stale pre-delete value must be repaired away, not resurrected"
    );
    assert_eq!(stale_node.storage.tombstone_ts(key), Some(tomb_ts));
    assert_eq!(tomb_node.storage.tombstone_ts(key), Some(tomb_ts));

    // Both replicas now respond NotFound (tombstone); R=2 must still succeed.
    let mut out = Vec::new();
    assert!(client
        .get_quorum_with_repair(key, &mut out)
        .expect("tombstone responses count toward R")
        .is_none());
    client.shutdown();
}

#[test]
fn stale_put_is_not_counted_as_quorum_ack_or_cached_in_l0() {
    let node = start_node(1, Vec::new());
    let seed = node.control_addr();
    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 1;
    cfg.write_quorum = 1;
    cfg.read_quorum = 1;
    cfg.transport_mode = TransportMode::TcpOnly;
    cfg.l0_cache_bytes = 1024 * 1024;
    let client = DirectKvClient::connect(cfg).expect("connect");
    assert_eq!(client.alive_nodes(), 1);

    let key = BlockKey::from_bytes(902, b"stale-put-quorum");
    let newer_payload = vec![0x22u8; 512];
    let stale_payload = vec![0x33u8; 512];
    // Seed the node directly with an HLC greater than any client wall-clock HLC.
    assert!(
        node.storage
            .put(key, &newer_payload, None, u64::MAX - 5)
            .unwrap()
            .applied
    );

    let err = client
        .put(key, &stale_payload)
        .expect_err("stale put must not satisfy W quorum as Ok");
    assert!(
        err.to_string().contains("stale") || err.to_string().contains("failed"),
        "unexpected stale put error: {err}"
    );
    // L0 must not have cached the rejected payload.
    let mut out = Vec::new();
    let res = client
        .get(key, &mut out)
        .expect("get")
        .expect("newer value");
    assert_eq!(out, newer_payload);
    assert_eq!(res.hlc_ts, u64::MAX - 5);
    client.shutdown();
}
