//! Multi-NVMe striping tests: deterministic placement, per-disk routing,
//! concurrent batched verify reads, delete routing, and engine integration.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use directkv_core::{BlockKey, SlabConfig};
use directkv_storage::{
    NvmeBackend, NvmeBatchItem, NvmeConfig, NvmeStripedTier, StorageConfig, StorageEngine,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn test_root() -> PathBuf {
    if let Ok(d) = std::env::var("DKV_TEST_TMP") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    for cand in ["/data01/autoprogram/tmp", "/data00/autoprogram/tmp"] {
        let p = PathBuf::from(cand);
        if p.parent().map(|x| x.exists()).unwrap_or(false) {
            let _ = std::fs::create_dir_all(&p);
            return p;
        }
    }
    std::env::temp_dir()
}

struct Guard(PathBuf);
impl Drop for Guard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn two_dirs(tag: &str) -> (PathBuf, PathBuf, Guard) {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = test_root().join(format!("dkv-stripe-{}-{}-{}", std::process::id(), tag, n));
    let d0 = base.join("disk0");
    let d1 = base.join("disk1");
    std::fs::create_dir_all(&d0).unwrap();
    std::fs::create_dir_all(&d1).unwrap();
    (d0, d1, Guard(base))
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
    (0..len).map(|j| ((j.wrapping_mul(11) ^ (i * 17)) & 0xFF) as u8).collect()
}

#[test]
fn keys_stripe_deterministically_across_disks() {
    let (d0, d1, _g) = two_dirs("placement");
    let tier = NvmeStripedTier::open(config(&d0, &d1, 512, true)).unwrap();
    assert_eq!(tier.disk_count(), 2);

    let keys: Vec<BlockKey> = (0..200).map(|i| BlockKey::from_bytes(9, format!("stripe-{}", i).as_bytes())).collect();
    let counts = tier.placement_counts(&keys);
    assert!(counts[0] > 0 && counts[1] > 0, "expected both disks used: {counts:?}");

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
    let keys: Vec<BlockKey> = (0..n).map(|i| BlockKey::new(i as u64 + 1, 0xABCD)).collect();
    let payloads: Vec<Vec<u8>> = (0..n).map(|i| payload(i, 65_536)).collect();
    let items: Vec<NvmeBatchItem<'_>> = keys
        .iter()
        .zip(payloads.iter())
        .enumerate()
        .map(|(i, (k, p))| NvmeBatchItem {
            key: *k,
            payload: p,
            payload_crc32c: 0,
            hlc_ts: i as u64,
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
        assert_eq!(hlc, i as u64);
    }

    // Delete routes to owner disk; subsequent read misses.
    let victim = keys[0];
    assert!(tier.delete(victim).unwrap());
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
        engine.put(*k, &payload(i, maxlen), None, i as u64 + 1).unwrap();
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
