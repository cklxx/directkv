//! Quorum-read + read-repair enforcement regression tests.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use directkv_client::{ClientConfig, DirectKvClient, ReadPath, TransportMode};
use directkv_core::BlockKey;
use directkv_node::{DirectKvNode, NodeConfig};
use std::sync::atomic::Ordering;

fn near_future_hlc() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos() as u64;
    now_ns.saturating_add(directkv_core::protocol::MAX_HLC_OBSERVE_SKEW_NS - 5 * 1_000_000_000)
}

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
    let tomb_ts = near_future_hlc();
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
    // Seed the node directly with a valid near-future HLC within the window.
    let newer_hlc = near_future_hlc();
    assert!(
        node.storage
            .put(key, &newer_payload, None, newer_hlc)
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
    assert_eq!(res.hlc_ts, newer_hlc);
    client.shutdown();
}

#[test]
fn put_fails_when_any_replica_rejects_stale_even_if_w_acks_met() {
    let node1 = start_node(1, Vec::new());
    let seed = node1.control_addr();
    let node2 = start_node(2, vec![seed]);
    let nodes = [node1, node2];

    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 2;
    cfg.write_quorum = 1;
    cfg.read_quorum = 1;
    cfg.transport_mode = TransportMode::TcpOnly;
    cfg.l0_cache_bytes = 1024 * 1024;
    let client = DirectKvClient::connect(cfg).expect("connect");
    let deadline = Instant::now() + Duration::from_secs(5);
    while client.alive_nodes() < 2 && Instant::now() < deadline {
        let _ = client.refresh_topology();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(client.alive_nodes(), 2);

    let key = BlockKey::from_bytes(903, b"stale-rf2-w1");
    let ring = client.ring_snapshot();
    let replicas = ring.preference_list(key, 2);
    assert_eq!(replicas.len, 2);
    let stale_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[0])
        .expect("replica 0");
    let newer_payload = vec![0x66u8; 512];
    // Seed only the first replica with a much newer HLC; the second replica
    // accepts the client put (satisfying W=1), but the stale rejection from
    // replica 0 must fail the write closed.
    let newer_hlc = near_future_hlc();
    assert!(
        stale_node
            .storage
            .put(key, &newer_payload, None, newer_hlc)
            .unwrap()
            .applied
    );
    let err = client
        .put(key, &vec![0x77u8; 512])
        .expect_err("stale rejection from any replica must fail the put");
    assert!(
        err.to_string().contains("stale") || err.to_string().contains("failed"),
        "unexpected error: {err}"
    );
    let mut probe = Vec::new();
    let got = stale_node
        .storage
        .get(key, &mut probe)
        .unwrap()
        .expect("newer");
    assert_eq!(got.hlc_ts, newer_hlc);
    assert_eq!(probe, newer_payload);
    client.shutdown();
}

#[test]
fn quorum_read_does_not_resurrect_deleted_key_after_tombstone_gc_pruning() {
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

    let key = BlockKey::from_bytes(904, b"gc-tombstone-quorum");
    let old_payload = vec![0x33u8; 512];
    client.put(key, &old_payload).expect("replicated put");

    let ring = client.ring_snapshot();
    let replicas = ring.preference_list(key, 2);
    assert_eq!(replicas.len, 2);
    let tomb_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[0])
        .expect("replica 0");
    let stale_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[1])
        .expect("replica 1");
    let tomb_ts = near_future_hlc();
    // Delete on one replica only, then prune its tombstone key-state via GC.
    // The other replica still holds the older live value.
    assert!(tomb_node.storage.delete(key, tomb_ts).unwrap());
    assert!(tomb_node.storage.gc_key_states_with_cap(0) >= 1);
    assert_eq!(tomb_node.storage.tombstone_ts(key), None);
    assert!(tomb_node.storage.gc_floor_hlc() >= tomb_ts);

    // After pruning the volatile KeyState, the exact per-key tombstone must
    // still be reported (preserved across GC / durable LWW) so the tombstone
    // wins cleanly without resurrecting the old value on the stale replica and
    // without failing the already-established quorum read.
    assert_eq!(tomb_node.storage.exact_tombstone_hlc(key), tomb_ts);
    let mut out = vec![0xAAu8; 16];
    let res = client
        .get_quorum_with_repair(key, &mut out)
        .expect("quorum read must not fail on a pruned in-memory tombstone");
    assert!(
        res.is_none(),
        "deleted key after tombstone GC pruning must return Ok(None), got {res:?}"
    );
    assert!(out.is_empty());
    let mut probe = Vec::new();
    assert!(
        stale_node.storage.get(key, &mut probe).unwrap().is_none(),
        "stale replica must be delete-repaired, not left resurrectable"
    );
    assert_eq!(stale_node.storage.tombstone_ts(key), Some(tomb_ts));
    assert_eq!(tomb_node.storage.tombstone_ts(key), None);
    client.shutdown();
}

#[test]
fn audit99_unrelated_gc_floor_does_not_delete_live_key_on_other_replica() {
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

    let key = BlockKey::from_bytes(930, b"audit99-live-key");
    let other = BlockKey::from_bytes(931, b"audit99-unrelated-key");
    let payload = vec![0x5Cu8; 512];
    let ring = client.ring_snapshot();
    let replicas = ring.preference_list(key, 2);
    assert_eq!(replicas.len, 2);
    let live_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[0])
        .expect("replica A");
    let gc_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[1])
        .expect("replica B");

    // Replica A holds live key K@100; replica B does not have K.
    assert!(
        live_node
            .storage
            .put(key, &payload, None, 100)
            .unwrap()
            .applied
    );
    // Replica B deletes unrelated key X@200 and runs GC, advancing its global
    // gc_floor_hlc to 200 while K is absent (no per-key tombstone for K).
    assert!(
        gc_node
            .storage
            .put(other, &vec![0x7Au8; 256], None, 150)
            .unwrap()
            .applied
    );
    assert!(gc_node.storage.delete(other, 200).unwrap());
    assert!(gc_node.storage.gc_key_states_with_cap(0) >= 1);
    assert_eq!(gc_node.storage.gc_floor_hlc(), 200);
    assert_eq!(gc_node.storage.tombstone_ts(key), None);
    assert_eq!(gc_node.storage.tombstone_ts(other), None);

    let mut out = vec![0xAAu8; 16];
    let res = client
        .get_quorum_with_repair(key, &mut out)
        .expect("unrelated replica GC floor must not fail an established quorum read")
        .expect("live value on replica A must be returned");
    assert_eq!(out, payload);
    assert_eq!(res.hlc_ts, 100);

    // K must remain live on replica A, with no delete/tombstone issued.
    let mut probe = Vec::new();
    let got = live_node
        .storage
        .get(key, &mut probe)
        .unwrap()
        .expect("live key K must survive on replica A");
    assert_eq!(probe, payload);
    assert_eq!(got.hlc_ts, 100);
    assert_eq!(live_node.storage.tombstone_ts(key), None);
    assert_eq!(gc_node.storage.tombstone_ts(key), None);
    client.shutdown();
}

#[test]
fn pruned_older_tombstone_with_higher_global_floor_does_not_fail_quorum_read() {
    let node1 = start_node(1, Vec::new());
    let seed = node1.control_addr();
    let node2 = start_node(2, vec![seed]);
    let nodes = [node1, node2];

    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 2;
    cfg.write_quorum = 2;
    cfg.read_quorum = 2;
    cfg.transport_mode = TransportMode::TcpOnly;
    let client = DirectKvClient::connect(cfg).expect("client connect");
    let deadline = Instant::now() + Duration::from_secs(5);
    while client.alive_nodes() < 2 && Instant::now() < deadline {
        let _ = client.refresh_topology();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(client.alive_nodes(), 2);

    let key = BlockKey::from_bytes(990, b"audit114-pruned-tombstone-floor");
    let other = BlockKey::from_bytes(991, b"audit114-unrelated-floor");
    let payload = vec![0x5Du8; 512];
    let ring = client.ring_snapshot();
    let replicas = ring.preference_list(key, 2);
    assert_eq!(replicas.len, 2);
    let live_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[0])
        .expect("replica A");
    let gc_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[1])
        .expect("replica B");

    // Replica B: pruned tombstone K@150 plus unrelated delete X@500 whose GC
    // advances the global floor to 500 while preserving K's exact tombstone
    // HLC 150. Replica A holds live K@300.
    assert!(!gc_node.storage.delete(key, 150).unwrap());
    assert!(
        gc_node
            .storage
            .put(other, &vec![0x7Au8; 256], None, 400)
            .unwrap()
            .applied
    );
    assert!(gc_node.storage.delete(other, 500).unwrap());
    assert!(gc_node.storage.gc_key_states_with_cap(0) >= 1);
    assert_eq!(gc_node.storage.gc_floor_hlc(), 500);
    assert_eq!(gc_node.storage.exact_tombstone_hlc(key), 150);
    assert!(
        live_node
            .storage
            .put(key, &payload, None, 300)
            .unwrap()
            .applied
    );

    // Repair of B at HLC 300 is rejected only by B's global floor 500; B's
    // older pruned tombstone HLC 150 must NOT be reported as a conflict and
    // the already-established quorum read must return K@300 cleanly.
    let mut out = vec![0xAAu8; 16];
    let res = client
        .get_quorum_with_repair(key, &mut out)
        .expect("older pruned tombstone must not fail quorum read")
        .expect("live K@300 must be returned");
    assert_eq!(out, payload);
    assert_eq!(res.hlc_ts, 300);
    assert_eq!(live_node.storage.tombstone_ts(key), None);
    client.shutdown();
}

#[test]
fn client_rejects_sentinel_hlc_from_replica_and_never_repairs_with_it() {
    let node1 = start_node(1, Vec::new());
    let seed = node1.control_addr();
    let node2 = start_node(2, vec![seed]);
    let nodes = [node1, node2];

    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 2;
    cfg.write_quorum = 1;
    cfg.read_quorum = 1;
    cfg.transport_mode = TransportMode::TcpOnly;
    cfg.spread_hot_reads = false;
    let client = DirectKvClient::connect(cfg).expect("connect");
    let deadline = Instant::now() + Duration::from_secs(5);
    while client.alive_nodes() < 2 && Instant::now() < deadline {
        let _ = client.refresh_topology();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(client.alive_nodes(), 2);

    let key = BlockKey::from_bytes(940, b"sentinel-hlc-replica");
    let payload = vec![0x2Bu8; 512];
    let ring = client.ring_snapshot();
    let replicas = ring.preference_list(key, 2);
    assert_eq!(replicas.len, 2);
    let corrupt_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[0])
        .expect("replica 0");
    let good_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[1])
        .expect("replica 1");
    let pr_corrupt = corrupt_node
        .storage
        .put(key, &payload, None, 7)
        .expect("put on corrupt replica");
    assert!(pr_corrupt.applied);
    assert!(
        good_node
            .storage
            .put(key, &payload, None, 7)
            .unwrap()
            .applied
    );
    let slot_ptr = unsafe {
        corrupt_node.storage.slab.base_mut_ptr().add(
            corrupt_node.storage.slab.superblock().data_offset as usize
                + pr_corrupt.slot_idx as usize * corrupt_node.storage.slab.slot_stride(),
        ) as *const directkv_core::SlotHeader
    };
    let header = unsafe { &*slot_ptr };

    for sentinel in [u64::MAX - 1, u64::MAX] {
        header.hlc_ts.store(sentinel, Ordering::SeqCst);

        let mut out = Vec::new();
        let res = client
            .get_quorum_with_repair(key, &mut out)
            .expect("malformed replica is dropped, good replica still serves")
            .expect("good replica has the value");
        assert_eq!(res.hlc_ts, 7);
        assert_eq!(out, payload);

        let mut out = Vec::new();
        let res = client
            .get(key, &mut out)
            .expect("get drops malformed replica and fails over")
            .expect("good replica has the value");
        assert_eq!(res.hlc_ts, 7);
        assert_eq!(out, payload);
    }

    // The good replica must not have been overwritten by a sentinel repair.
    let mut probe = Vec::new();
    let got = good_node
        .storage
        .get(key, &mut probe)
        .unwrap()
        .expect("good replica value intact");
    assert_eq!(got.hlc_ts, 7);
    assert_eq!(probe, payload);
    client.shutdown();
}

#[test]
fn quorum_reads_and_deletes_keep_l0_cache_coherent() {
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

    let key = BlockKey::from_bytes(910, b"l0-coherence");
    let v1 = vec![0x41u8; 512];
    let v2 = vec![0x42u8; 512];
    client.put(key, &v1).expect("put v1");

    let mut out = Vec::new();
    let r1 = client.get(key, &mut out).unwrap().expect("cached v1");
    assert_eq!(out, v1);
    assert_eq!(r1.path, ReadPath::L0ClientCache);
    let hlc1 = r1.hlc_ts;
    assert_ne!(hlc1, 0, "L0 entry must return its stored hlc_ts");

    // Newer value written directly on the node bypasses the client L0 cache.
    let hlc2 = hlc1.saturating_add(1_000);
    assert!(node.storage.put(key, &v2, None, hlc2).unwrap().applied);
    let mut out = Vec::new();
    let r2 = client
        .get_quorum_with_repair(key, &mut out)
        .unwrap()
        .expect("quorum value");
    assert_eq!(out, v2);
    assert_eq!(r2.hlc_ts, hlc2);
    let mut out = Vec::new();
    let r3 = client.get(key, &mut out).unwrap().expect("L0 updated");
    assert_eq!(out, v2, "quorum read must refresh stale L0 value");
    assert_eq!(r3.hlc_ts, hlc2);
    assert_eq!(r3.path, ReadPath::L0ClientCache);

    // Tombstone wins in quorum read and removes the L0 entry so a plain get
    // cannot resurrect the deleted value from cache.
    let tomb_ts = near_future_hlc();
    assert!(node.storage.delete(key, tomb_ts).unwrap());
    let mut out = vec![0xAAu8; 8];
    assert!(client
        .get_quorum_with_repair(key, &mut out)
        .unwrap()
        .is_none());
    assert!(out.is_empty());
    let mut out = Vec::new();
    assert!(
        client.get(key, &mut out).unwrap().is_none(),
        "deleted key must not be served from stale L0 cache"
    );
    client.shutdown();
}

#[test]
fn l0_cache_ttl_config_expires_stale_client_entries() {
    let node = start_node(1, Vec::new());
    let seed = node.control_addr();
    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 1;
    cfg.write_quorum = 1;
    cfg.read_quorum = 1;
    cfg.transport_mode = TransportMode::TcpOnly;
    cfg.l0_cache_bytes = 1024 * 1024;
    cfg.l0_cache_ttl = Duration::from_millis(50);
    let client = DirectKvClient::connect(cfg).expect("connect");
    assert_eq!(client.alive_nodes(), 1);

    let key = BlockKey::from_bytes(911, b"l0-ttl");
    let v1 = vec![0x51u8; 512];
    let v2 = vec![0x52u8; 512];
    client.put(key, &v1).expect("put v1");
    let mut out = Vec::new();
    let cached = client.get(key, &mut out).unwrap().expect("cached v1");
    assert_eq!(out, v1);
    assert_eq!(cached.path, ReadPath::L0ClientCache);
    let hlc1 = cached.hlc_ts;

    assert!(
        node.storage
            .put(key, &v2, None, hlc1.saturating_add(1_000))
            .unwrap()
            .applied
    );
    // Before TTL expiry the cache still serves v1 (proves L0 is in use).
    let mut out = Vec::new();
    let before = client.get(key, &mut out).unwrap().unwrap();
    assert_eq!(out, v1);
    assert_eq!(before.path, ReadPath::L0ClientCache);

    std::thread::sleep(Duration::from_millis(80));
    let mut out = Vec::new();
    let fresh = client.get(key, &mut out).unwrap().unwrap();
    assert_eq!(out, v2, "expired L0 entry must be refetched from replica");
    assert_eq!(fresh.hlc_ts, hlc1.saturating_add(1_000));
    client.shutdown();
}

#[test]
fn tombstone_repair_treats_delete_not_found_with_matching_tombstone_as_success() {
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

    let key = BlockKey::from_bytes(920, b"idempotent-tombstone-repair");
    let ring = client.ring_snapshot();
    let replicas = ring.preference_list(key, 2);
    assert_eq!(replicas.len, 2);
    let tomb_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[0])
        .expect("replica 0 node");
    let empty_node = nodes
        .iter()
        .find(|n| n.node_id == replicas.ids[1])
        .expect("replica 1 node");
    let tomb_ts = near_future_hlc();
    // Winning replica has a tombstone but no value; the other replica has
    // neither key nor tombstone (NotFound hlc=0). Repairing the other replica
    // with Delete at tomb_ts sets its tombstone but returns NotFound + matching
    // tombstone HLC, which must count as a successful read-repair.
    assert!(!tomb_node.storage.delete(key, tomb_ts).unwrap());
    assert_eq!(tomb_node.storage.tombstone_ts(key), Some(tomb_ts));
    assert_eq!(empty_node.storage.tombstone_ts(key), None);

    let repairs_before = client
        .metrics
        .read_repairs
        .load(std::sync::atomic::Ordering::Relaxed);
    let mut out = vec![0xAAu8; 8];
    assert!(client
        .get_quorum_with_repair(key, &mut out)
        .expect("tombstone quorum read succeeds")
        .is_none());
    assert!(out.is_empty());
    assert_eq!(empty_node.storage.tombstone_ts(key), Some(tomb_ts));
    assert_eq!(
        client
            .metrics
            .read_repairs
            .load(std::sync::atomic::Ordering::Relaxed),
        repairs_before + 1,
        "idempotent NotFound delete with matching tombstone must count as a repair"
    );
    client.shutdown();
}

#[test]
fn single_read_surfaces_storage_error_instead_of_false_not_found() {
    let node = start_node(1, Vec::new());
    let seed = node.control_addr();
    let mut cfg = ClientConfig::new(vec![seed]);
    cfg.replication_factor = 1;
    cfg.write_quorum = 1;
    cfg.read_quorum = 1;
    cfg.transport_mode = TransportMode::TcpOnly;
    let client = DirectKvClient::connect(cfg).expect("connect");
    assert_eq!(client.alive_nodes(), 1);

    let key = BlockKey::from_bytes(912, b"storage-error-get");
    let data = vec![0x61u8; 256];
    let pr = node.storage.put(key, &data, None, 7).unwrap();
    assert!(pr.applied);
    let slot_ptr = unsafe {
        node.storage.slab.base_mut_ptr().add(
            node.storage.slab.superblock().data_offset as usize
                + pr.slot_idx as usize * node.storage.slab.slot_stride(),
        ) as *const directkv_core::SlotHeader
    };
    let header = unsafe { &*slot_ptr };
    let prev = header.ver_begin.load(Ordering::Relaxed);
    header.ver_begin.store(prev | 1, Ordering::SeqCst);

    let mut out = Vec::new();
    let err = client
        .get(key, &mut out)
        .expect_err("all-replica StorageErr must surface Err, not Ok(None)");
    assert!(
        err.kind() == std::io::ErrorKind::InvalidData || err.kind() == std::io::ErrorKind::Other,
        "unexpected error kind: {err:?}"
    );

    header.ver_begin.store(prev, Ordering::SeqCst);
    let mut out = Vec::new();
    let ok = client.get(key, &mut out).unwrap().expect("readable again");
    assert_eq!(out, data);
    assert_eq!(ok.hlc_ts, 7);
    client.shutdown();
}
