//! Multi-NVMe striping tests: deterministic placement, per-disk routing,
//! concurrent batched verify reads, delete routing, and engine integration.

use std::path::{Path, PathBuf};

use directkv_core::{BlockKey, SlabConfig};
use directkv_storage::{
    NvmeBackend, NvmeBatchItem, NvmeConfig, NvmeStripedTier, NvmeTier, StorageConfig, StorageEngine,
};

mod common;

fn two_dirs(tag: &str) -> (PathBuf, PathBuf, common::TempDir) {
    let (base, guard) = common::unique_dir("dkv-stripe", tag);
    let d0 = base.join("disk0");
    let d1 = base.join("disk1");
    std::fs::create_dir_all(&d0).unwrap();
    std::fs::create_dir_all(&d1).unwrap();
    (d0, d1, guard)
}

fn config(d0: &Path, d1: &Path, slots: usize, remove: bool) -> NvmeConfig {
    NvmeConfig {
        path: d0.join("node.slab"),
        extra_dirs: vec![d1.to_path_buf()],
        num_slots: slots,
        max_payload_len: 65_536,
        queue_depth: 64,
        numa_node: None,
        remove_on_drop: remove,
        snapshot_every: 0,
    }
}

fn payload(i: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|j| ((j.wrapping_mul(11) ^ (i * 17)) & 0xFF) as u8)
        .collect()
}

#[test]
fn keys_stripe_deterministically_across_disks() {
    let (d0, d1, _g) = two_dirs("placement");
    let tier = NvmeStripedTier::open(config(&d0, &d1, 512, true)).unwrap();
    assert_eq!(tier.disk_count(), 2);

    let keys: Vec<BlockKey> = (0..200)
        .map(|i| BlockKey::from_bytes(9, format!("stripe-{}", i).as_bytes()))
        .collect();
    let counts = tier.placement_counts(&keys);
    assert!(
        counts[0] > 0 && counts[1] > 0,
        "expected both disks used: {counts:?}"
    );

    // Placement is a pure function of the key and stable across instances.
    for k in &keys {
        let again = {
            let t2 = NvmeStripedTier::open(config(&d0, &d1, 512, true)).unwrap();
            t2.placement_disk(*k)
        };
        assert_eq!(again, tier.placement_disk(*k));
    }
}

#[test]
fn striped_write_and_verify_reads_routed_to_owner_disk() {
    let (d0, d1, _g) = two_dirs("read");
    let tier = NvmeStripedTier::open(config(&d0, &d1, 512, true)).unwrap();
    let n = 128usize;
    let keys: Vec<BlockKey> = (0..n)
        .map(|i| BlockKey::new(i as u64 + 1, 0xABCD))
        .collect();
    let payloads: Vec<Vec<u8>> = (0..n).map(|i| payload(i, 65_536)).collect();
    let items: Vec<NvmeBatchItem<'_>> = keys
        .iter()
        .zip(payloads.iter())
        .enumerate()
        .map(|(i, (k, p))| NvmeBatchItem {
            key: *k,
            payload: p,
            payload_crc32c: directkv_sys::crc32c_hw(p),
            hlc_ts: i as u64 + 1,
        })
        .collect();
    assert_eq!(tier.write_batch(&items).unwrap(), n);

    let disk_stats = tier.disk_stats();
    let total_stored: usize = disk_stats.iter().map(|s| s.stored_keys).sum();
    assert_eq!(total_stored, n);

    // Batched verify read through the striped wrapper.
    let (verified, _xor) = tier.read_batch_verify(&keys).unwrap();
    assert_eq!(verified, n);

    // Single reads route to the owner disk and return exact payload.
    let mut buf = Vec::with_capacity(65_536);
    for (i, k) in keys.iter().enumerate() {
        let (crc, hlc) = tier.read_one(*k, &mut buf).unwrap().expect("routed read");
        assert_eq!(buf, payload(i, 65_536));
        assert_ne!(crc, 0);
        assert_eq!(hlc, i as u64 + 1);
    }

    // Delete routes to owner disk; subsequent read misses.
    let victim = keys[0];
    assert_eq!(
        tier.delete_with_outcome(victim, 1_000_000).unwrap(),
        directkv_storage::NvmeDeleteOutcome::Deleted { had_live: true }
    );
    assert!(!tier.contains(victim));
    assert!(tier.read_one(victim, &mut buf).unwrap().is_none());
    assert_eq!(tier.stats().stored_keys, n - 1);
}

#[test]
fn engine_stripes_evicted_blocks_over_both_disks() {
    let (d0, d1, _g) = two_dirs("engine");
    let maxlen = 65_536usize;
    let engine = StorageEngine::open(StorageConfig {
        slab: SlabConfig {
            node_id: 1,
            num_slots: 32,
            max_payload_len: maxlen,
            subchunk_size: 65_536,
            numa_node: None,
            try_mlock: false,
            shm_name: None,
        },
        nvme: Some(NvmeConfig {
            path: d0.join("node.slab"),
            extra_dirs: vec![d1.clone()],
            num_slots: 512,
            max_payload_len: maxlen,
            queue_depth: 64,
            numa_node: None,
            remove_on_drop: true,
            snapshot_every: 0,
        }),
        spill_batch_size: 16,
    })
    .unwrap();

    let keys: Vec<BlockKey> = (0..96)
        .map(|i| BlockKey::from_bytes(55, format!("engine-stripe-{}", i).as_bytes()))
        .collect();
    for (i, k) in keys.iter().enumerate() {
        engine
            .put(*k, &payload(i, maxlen), None, i as u64 + 1)
            .unwrap();
    }
    engine.flush_spills().expect("spills must commit");
    let m = engine.metrics();
    assert!(m.async_spills > 0);
    let nvme = m.nvme.expect("nvme enabled");
    assert_eq!(nvme.stored_keys, m.async_spills as usize);

    // Early keys were evicted and must promote through the striped backend.
    let mut buf = Vec::new();
    for (i, k) in keys.iter().take(16).enumerate() {
        let gr = engine
            .get(*k, &mut buf)
            .unwrap()
            .expect("evicted key recovered from striped NVMe");
        assert!(gr.promoted_from_nvme);
        assert_eq!(buf, payload(i, maxlen));
    }
}

#[test]
fn partial_striped_open_failure_preserves_primary_disk_data() {
    let (d0, d1, _g) = two_dirs("partial-open");
    // Replace the second disk directory with a regular file so opening the
    // second tier fails after the primary tier has already opened.
    std::fs::remove_dir(&d1).unwrap();
    std::fs::write(&d1, b"not a directory").unwrap();

    let primary_path = d0.join("node.slab");
    let key = BlockKey::new(0x5151, 0x2222);
    let data = payload(3, 4096);
    {
        let tier = NvmeTier::open(NvmeConfig {
            path: primary_path.clone(),
            extra_dirs: Vec::new(),
            num_slots: 32,
            max_payload_len: 4096,
            queue_depth: 16,
            numa_node: None,
            remove_on_drop: false,
            snapshot_every: 0,
        })
        .unwrap();
        tier.write_batch(&[NvmeBatchItem {
            key,
            payload: &data,
            payload_crc32c: directkv_sys::crc32c_hw(&data),
            hlc_ts: 7,
        }])
        .unwrap();
    }
    let log_path = d0.join("node.slab.idx.log");
    assert!(primary_path.is_file());
    assert!(log_path.is_file());

    let cfg = NvmeConfig {
        path: primary_path.clone(),
        extra_dirs: vec![d1.clone()],
        num_slots: 32,
        max_payload_len: 4096,
        queue_depth: 16,
        numa_node: None,
        remove_on_drop: true,
        snapshot_every: 0,
    };
    NvmeStripedTier::open(cfg)
        .err()
        .expect("opening the broken second disk must fail");
    assert!(
        primary_path.is_file(),
        "partial striped open failure must not unlink primary slab"
    );
    assert!(
        log_path.is_file(),
        "partial striped open failure must not unlink primary sidecars"
    );

    let reopened = NvmeTier::open(NvmeConfig {
        path: primary_path,
        extra_dirs: Vec::new(),
        num_slots: 32,
        max_payload_len: 4096,
        queue_depth: 16,
        numa_node: None,
        remove_on_drop: true,
        snapshot_every: 0,
    })
    .unwrap();
    let mut buf = Vec::new();
    let (crc, hlc) = reopened
        .read_one(key, &mut buf)
        .unwrap()
        .expect("key intact");
    assert_eq!(buf, data);
    assert_eq!(hlc, 7);
    assert_eq!(crc, directkv_sys::crc32c_hw(&data));
}

#[test]
fn duplicate_extra_dirs_matching_primary_or_each_other_are_deduped() {
    let (d0, d1, _g) = two_dirs("dedup");
    let cfg = NvmeConfig {
        path: d0.join("node.slab"),
        extra_dirs: vec![d0.clone(), d1.clone(), d0.clone(), d1.clone()],
        num_slots: 64,
        max_payload_len: 4096,
        queue_depth: 16,
        numa_node: None,
        remove_on_drop: true,
        snapshot_every: 0,
    };
    let tier = NvmeStripedTier::open(cfg).unwrap();
    assert_eq!(
        tier.disk_count(),
        2,
        "primary and duplicate extra dirs must be deduplicated to one tier per real directory"
    );
    let keys = [
        BlockKey::new(1, 11),
        BlockKey::new(2, 22),
        BlockKey::new(3, 33),
    ];
    let payloads: Vec<Vec<u8>> = (0..keys.len()).map(|i| payload(i, 512)).collect();
    let items: Vec<NvmeBatchItem<'_>> = keys
        .iter()
        .zip(payloads.iter())
        .enumerate()
        .map(|(i, (k, p))| NvmeBatchItem {
            key: *k,
            payload: p,
            payload_crc32c: directkv_sys::crc32c_hw(p),
            hlc_ts: i as u64 + 1,
        })
        .collect();
    assert_eq!(tier.write_batch(&items).unwrap(), keys.len());
    let mut buf = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        tier.read_one(*k, &mut buf)
            .unwrap()
            .expect("key readable on deduped striped tier");
        assert_eq!(buf, payloads[i]);
    }
}
