//! Engine-level restart persistence: L1 DDR is volatile, but blocks spilled to
//! L2 NVMe must survive a full `StorageEngine` drop/reopen via the replayed index.

use std::path::{Path, PathBuf};

use directkv_core::{BlockKey, SlabConfig};
use directkv_storage::{NvmeConfig, StorageConfig, StorageEngine};

mod common;

fn unique_dir(tag: &str) -> (PathBuf, common::TempDir) {
    common::unique_dir("dkv-engine-restart", tag)
}

fn payload(i: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|j| ((j.wrapping_mul(17) ^ (i * 31)) & 0xFF) as u8)
        .collect()
}

#[test]
fn spilled_l2_blocks_survive_engine_restart() {
    let (dir, _guard) = unique_dir("restart");
    let maxlen = 65_536usize;
    let n = 96usize;
    let slab_path = dir.join("engine.slab");

    let keys: Vec<BlockKey> = (0..n)
        .map(|i| BlockKey::from_bytes(77, format!("engine-restart-{:04}", i).as_bytes()))
        .collect();

    let make_config = || StorageConfig {
        slab: SlabConfig {
            node_id: 1,
            num_slots: 32, // small L1 to force DDR->NVMe eviction
            max_payload_len: maxlen,
            subchunk_size: 65_536,
            numa_node: None,
            try_mlock: false,
            shm_name: None,
        },
        nvme: Some(NvmeConfig {
            path: slab_path.to_path_buf(),
            extra_dirs: Vec::new(),
            num_slots: 512,
            max_payload_len: maxlen,
            queue_depth: 64,
            numa_node: None,
            remove_on_drop: false, // persist across restart
            snapshot_every: 0,
        }),
        spill_batch_size: 16,
    };

    let spilled = {
        let engine = StorageEngine::open(make_config()).expect("open engine");
        for (i, k) in keys.iter().enumerate() {
            engine
                .put(*k, &payload(i, maxlen), None, i as u64 + 1)
                .expect("put");
        }
        engine
            .flush_spills()
            .expect("spills must commit before restart");
        let n_spilled = engine.metrics().async_spills;
        assert!(n_spilled > 0, "expected DDR evictions to spill to NVMe");
        n_spilled
    };
    // `engine` dropped here: spiller thread joined, index log fsynced.

    let restarted = StorageEngine::open(make_config()).expect("reopen engine");
    assert_eq!(
        restarted.metrics().nvme.as_ref().unwrap().stored_keys,
        spilled as usize,
        "index must replay every committed spill"
    );
    let mut buf = Vec::with_capacity(maxlen);
    // Read a subset that fits in the fresh 32-slot L1 so promotion cannot
    // re-evict/recycle NVMe slots during verification. The earliest keys were
    // guaranteed evicted during the 96-block populate.
    let verify_n = 16;
    let mut recovered = 0usize;
    for (i, k) in keys.iter().take(verify_n).enumerate() {
        let gr = restarted
            .get(*k, &mut buf)
            .expect("get")
            .expect("early evicted key must recover from L2 after restart");
        assert!(
            gr.promoted_from_nvme,
            "recovered block must promote from L2"
        );
        assert_eq!(buf, payload(i, maxlen), "payload must match after replay");
        recovered += 1;
    }
    assert_eq!(recovered, verify_n);
    assert!(restarted.metrics().l2_promotions >= recovered as u64);

    // Sidecar index files must remain next to the slab.
    assert!(dir.join("engine.slab.idx.log").is_file());
}

fn restart_config(slab_path: &Path, maxlen: usize, slab_slots: usize) -> StorageConfig {
    StorageConfig {
        slab: SlabConfig {
            node_id: 1,
            num_slots: slab_slots,
            max_payload_len: maxlen,
            subchunk_size: 65_536,
            numa_node: None,
            try_mlock: false,
            shm_name: None,
        },
        nvme: Some(NvmeConfig {
            path: slab_path.to_path_buf(),
            extra_dirs: Vec::new(),
            num_slots: 256,
            max_payload_len: maxlen,
            queue_depth: 64,
            numa_node: None,
            remove_on_drop: false,
            snapshot_every: 1,
        }),
        spill_batch_size: 8,
    }
}

#[test]
fn p0_2_restart_rejects_stale_put_shadowing_newer_l2_value() {
    let (dir, _guard) = unique_dir("lww-stale-shadow");
    let maxlen = 4096usize;
    let slab_path = dir.join("engine.slab");
    let cfg = restart_config(&slab_path, maxlen, 1);
    let key = BlockKey::from_bytes(501, b"lww-stale-shadow");
    let filler = BlockKey::from_bytes(502, b"lww-stale-filler");
    let newer = payload(1, 512);
    let stale = payload(2, 512);
    let fill = payload(3, 512);
    let high = (1u64 << 40) + 100;

    {
        let engine = StorageEngine::open(cfg.clone()).expect("open");
        assert!(engine.put(key, &newer, None, high).unwrap().applied);
        // Evict `key` from the 1-slot L1 slab and commit it to L2 NVMe.
        assert!(engine.put(filler, &fill, None, high + 10).unwrap().applied);
        engine.flush_spills().expect("spill committed");
    }

    let engine = StorageEngine::open(cfg).expect("reopen");
    // Without persisted HLC, stale is accepted into empty L1 and shadows the
    // newer L2 value; with persisted HLC it must be rejected.
    let stale_res = engine.put(key, &stale, None, high - 10).unwrap();
    assert!(
        !stale_res.applied,
        "stale put after restart must be rejected by recovered LWW state"
    );
    let mut buf = Vec::new();
    let gr = engine
        .get(key, &mut buf)
        .expect("get")
        .expect("newer L2 value recovered after restart");
    assert_eq!(buf, newer);
    assert_eq!(gr.hlc_ts, high);
    assert!(gr.promoted_from_nvme);

    // A strictly newer put still wins.
    assert!(engine.put(key, &stale, None, high + 5).unwrap().applied);
    let gr2 = engine.get(key, &mut buf).unwrap().unwrap();
    assert_eq!(buf, stale);
    assert_eq!(gr2.hlc_ts, high + 5);
}

#[test]
fn p0_2_restart_preserves_tombstone_and_blocks_delete_resurrection() {
    let (dir, _guard) = unique_dir("lww-tombstone");
    let maxlen = 4096usize;
    let slab_path = dir.join("engine.slab");
    let cfg = restart_config(&slab_path, maxlen, 1);
    let key = BlockKey::from_bytes(601, b"lww-tombstone");
    let filler = BlockKey::from_bytes(602, b"lww-tombstone-filler");
    let old_value = payload(1, 512);
    let stale_value = payload(2, 512);
    let new_value = payload(3, 512);
    let fill = payload(4, 512);
    let high = (1u64 << 40) + 200;
    let delete_ts = high + 20;

    {
        let engine = StorageEngine::open(cfg.clone()).expect("open");
        assert!(engine.put(key, &old_value, None, high).unwrap().applied);
        assert!(engine.put(filler, &fill, None, high + 1).unwrap().applied);
        engine.flush_spills().expect("spill committed");
        assert!(engine.delete(key, delete_ts).unwrap());
        assert!(engine.get(key, &mut Vec::new()).unwrap().is_none());
    }

    let engine = StorageEngine::open(cfg).expect("reopen");
    let mut buf = Vec::new();
    assert!(
        engine.get(key, &mut buf).unwrap().is_none(),
        "deleted key must not resurrect after restart"
    );
    assert_eq!(engine.tombstone_ts(key), Some(delete_ts));

    // Stale put (older than tombstone) must be rejected, not resurrect the key.
    let stale = engine.put(key, &stale_value, None, delete_ts - 1).unwrap();
    assert!(!stale.applied, "pre-tombstone put must not resurrect key");
    assert!(engine.get(key, &mut buf).unwrap().is_none());
    // Equal-HLC put is also stale relative to the tombstone.
    let equal = engine.put(key, &stale_value, None, delete_ts).unwrap();
    assert!(!equal.applied);
    assert!(engine.get(key, &mut buf).unwrap().is_none());

    // Strictly newer put is accepted.
    assert!(
        engine
            .put(key, &new_value, None, delete_ts + 10)
            .unwrap()
            .applied
    );
    let gr = engine.get(key, &mut buf).unwrap().unwrap();
    assert_eq!(buf, new_value);
    assert_eq!(gr.hlc_ts, delete_ts + 10);
}
