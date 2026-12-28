//! Engine-level restart persistence: L1 DDR is volatile, but blocks spilled to
//! L2 NVMe must survive a full `StorageEngine` drop/reopen via the replayed index.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use directkv_core::{BlockKey, SlabConfig};
use directkv_storage::{NvmeConfig, StorageConfig, StorageEngine};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn test_root() -> PathBuf {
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

fn unique_dir(tag: &str) -> (PathBuf, Guard) {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let p = test_root().join(format!(
        "dkv-engine-restart-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    std::fs::create_dir_all(&p).unwrap();
    (p.clone(), Guard(p))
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
            path: slab_path.clone(),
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
