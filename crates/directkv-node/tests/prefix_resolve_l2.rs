use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use directkv_core::protocol::{DataFrameHeader, DATA_HEADER_LEN};
use directkv_core::{BlockKey, DataOp, DataStatus};
use directkv_node::{DirectKvNode, NodeConfig};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("dkv-node-prefix-{}-{tag}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn prefix_resolve_reports_l2_nvme_hits_without_promoting_into_l1() {
    let dir = temp_dir("l2-hit");
    let mut cfg = NodeConfig::local_default(1, 1, 4096);
    cfg.enable_shm_rdma = false;
    cfg.try_mlock = false;
    cfg.nvme_dirs = vec![dir.clone()];
    cfg.nvme_slots = 8;
    let node = DirectKvNode::start(cfg).expect("start node");

    let key_l2 = BlockKey::from_bytes(61, b"prefix-l2-hit");
    let key_evict = BlockKey::from_bytes(62, b"prefix-l2-evict");
    let key_missing = BlockKey::from_bytes(63, b"prefix-l2-missing");
    let payload = vec![0x5Au8; 256];
    node.storage.put(key_l2, &payload, None, 10).unwrap();
    node.storage.put(key_evict, &payload, None, 20).unwrap();
    node.storage.flush_spills().expect("flush spills");

    assert!(
        node.storage.slab.lookup_hint(key_l2).is_none(),
        "victim must have been evicted from L1"
    );
    assert!(node.storage.contains_in_l2_or_inflight(key_l2));

    let mut client = TcpStream::connect(node.data_server.local_addr).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut body = Vec::new();
    for k in [key_l2, key_missing] {
        body.extend_from_slice(&k.to_le_bytes());
    }
    let hdr = DataFrameHeader::new(
        DataOp::PrefixResolve,
        1,
        BlockKey::ZERO,
        body.len() as u32,
        0,
        0,
    );
    client.write_all(&hdr.to_bytes()).unwrap();
    client.write_all(&body).unwrap();
    let mut rh = [0u8; DATA_HEADER_LEN];
    client.read_exact(&mut rh).unwrap();
    let resp = DataFrameHeader::from_bytes(&rh).unwrap();
    assert_eq!(DataStatus::from_u16(resp.status), DataStatus::Ok);
    assert_eq!(resp.payload_len, 24);
    let mut out = [0u8; 24];
    client.read_exact(&mut out).unwrap();
    let found = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let slot = u32::from_le_bytes(out[4..8].try_into().unwrap());
    let len = u32::from_le_bytes(out[8..12].try_into().unwrap());
    assert_eq!(found, 1, "L2 NVMe key must be reported as present");
    assert_eq!(slot, u32::MAX, "L2 hit must not expose a stale L1 slot");
    assert_eq!(len, 0);
    let missing_found = u32::from_le_bytes(out[12..16].try_into().unwrap());
    assert_eq!(missing_found, 0);
    assert!(
        node.storage.slab.lookup_hint(key_l2).is_none(),
        "PrefixResolve must remain non-promoting"
    );

    node.shutdown();
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
