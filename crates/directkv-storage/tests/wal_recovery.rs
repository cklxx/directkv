//! Crash-recovery tests for the persistent L2 NVMe index log.
//!
//! All scratch files live under `/data01/autoprogram/tmp` (or `/data00/...`) on
//! this host; `std::env::temp_dir()` is only a portable fallback for machines
//! without those mounts.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use directkv_core::BlockKey;
use directkv_storage::{
    encode_record, parse_record, IndexLog, IndexRecord, NvmeBatchItem, NvmeConfig, NvmeTier,
    SnapshotEntry, INDEX_RECORD_LEN,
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

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unique_dir(tag: &str) -> (PathBuf, TempDir) {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = test_root().join(format!(
        "dkv-wal-{}-{}-{}-{}",
        std::process::id(),
        tag,
        n,
        nanos
    ));
    std::fs::create_dir_all(&p).expect("create temp dir");
    (p.clone(), TempDir(p))
}

fn config(dir: &Path, name: &str, slots: usize, max_payload: usize, remove: bool) -> NvmeConfig {
    NvmeConfig {
        path: dir.join(name),
        extra_dirs: Vec::new(),
        num_slots: slots,
        max_payload_len: max_payload,
        queue_depth: 64,
        numa_node: None,
        remove_on_drop: remove,
        snapshot_every: 0,
    }
}

fn block_key(i: usize) -> BlockKey {
    BlockKey::from_bytes(100, format!("wal-recovery-block-{:06}", i).as_bytes())
}

fn payload_for(i: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|j| ((j.wrapping_mul(13) ^ (i * 29)) & 0xFF) as u8)
        .collect()
}

fn write_keys(tier: &NvmeTier, keys: &[BlockKey], payload_len: usize, start: usize) {
    for (ci, chunk) in keys.chunks(16).enumerate() {
        let base = ci * 16;
        let items: Vec<(usize, BlockKey, Vec<u8>)> = chunk
            .iter()
            .enumerate()
            .map(|(off, &k)| (base + off, k, payload_for(start + base + off, payload_len)))
            .collect();
        let refs: Vec<NvmeBatchItem<'_>> = items
            .iter()
            .map(|(gi, k, p)| NvmeBatchItem {
                key: *k,
                payload: p,
                payload_crc32c: 0, // ingress CRC gate skipped; stored CRC is recomputed
                hlc_ts: (start as u64 + 1) * 1000 + *gi as u64,
            })
            .collect();
        tier.write_batch(&refs).expect("write_batch");
    }
}

fn verify_keys(tier: &NvmeTier, keys: &[BlockKey], payload_len: usize, start: usize) {
    let mut buf = Vec::with_capacity(payload_len);
    for (i, &k) in keys.iter().enumerate() {
        let (crc, hlc) = tier
            .read_one(k, &mut buf)
            .expect("indexed key must read")
            .unwrap_or_else(|| panic!("key {:?} missing after replay", k));
        assert_eq!(buf.len(), payload_len);
        assert_eq!(buf, payload_for(start + i, payload_len));
        assert_ne!(crc, 0);
        assert!(hlc > 0, "hlc_ts must survive in the slot header");
    }
}

#[test]
fn replay_restores_all_keys_and_payloads_after_restart() {
    let (dir, _guard) = unique_dir("replay");
    let maxlen = 65_536usize;
    let n = 48usize;
    let keys: Vec<BlockKey> = (0..n).map(block_key).collect();

    {
        let tier = NvmeTier::open(config(&dir, "node.slab", n + 32, maxlen, false)).unwrap();
        write_keys(&tier, &keys, maxlen, 0);
    } // drop: closes slab + log; log records were fsynced

    let reopened = NvmeTier::open(config(&dir, "node.slab", n + 32, maxlen, false)).unwrap();
    assert_eq!(reopened.stats().stored_keys, n);
    verify_keys(&reopened, &keys, maxlen, 0);
}

#[test]
fn torn_log_tail_is_truncated_and_later_keys_are_not_served() {
    let (dir, _guard) = unique_dir("torn");
    let maxlen = 65_536usize;
    let n = 20usize;
    let keys: Vec<BlockKey> = (0..n).map(block_key).collect();
    let log_path = dir.join("node.slab.idx.log");

    {
        let tier = NvmeTier::open(config(&dir, "node.slab", 64, maxlen, false)).unwrap();
        write_keys(&tier, &keys, maxlen, 0);
    }
    let clean_len = std::fs::metadata(&log_path).unwrap().len();
    assert_eq!(clean_len, (n * 44) as u64);

    // 1) Partial record (crash mid-append): 7 trailing bytes.
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&log_path)
            .unwrap();
        f.write_all(&[0x44, 0x4B, 0x56, 0x4C, 0x01, 0x02, 0x03])
            .unwrap();
        f.sync_all().unwrap();
    }
    let tier = NvmeTier::open(config(&dir, "node.slab", 64, maxlen, false)).unwrap();
    assert_eq!(tier.stats().stored_keys, n);
    verify_keys(&tier, &keys, maxlen, 0);
    assert_eq!(std::fs::metadata(&log_path).unwrap().len(), clean_len);

    // 2) Complete-looking record with a bad CRC: must be treated as torn tail.
    drop(tier);
    {
        use std::io::Write;
        let mut bad = [0u8; 44];
        bad[0..4].copy_from_slice(&0x444B_564Cu32.to_le_bytes()); // magic only, CRC wrong
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&log_path)
            .unwrap();
        f.write_all(&bad).unwrap();
        f.sync_all().unwrap();
    }
    let tier = NvmeTier::open(config(&dir, "node.slab", 64, maxlen, false)).unwrap();
    assert_eq!(tier.stats().stored_keys, n);
    assert!(!tier.contains(BlockKey::new(0xDEAD, 0xBEEF)));
    assert_eq!(std::fs::metadata(&log_path).unwrap().len(), clean_len);
}

#[test]
fn kill_mid_write_orphan_slot_and_restart_remain_consistent() {
    let (dir, _guard) = unique_dir("kill");
    let maxlen = 65_536usize;
    let n = 16usize;
    let keys: Vec<BlockKey> = (0..n).map(block_key).collect();

    let tier = NvmeTier::open(config(&dir, "node.slab", 128, maxlen, false)).unwrap();
    write_keys(&tier, &keys, maxlen, 0);

    // Restart appends eight blocks after the sixteen recovered slots.
    drop(tier);
    let tier = NvmeTier::open(config(&dir, "node.slab", 128, maxlen, false)).unwrap();
    let new_keys: Vec<BlockKey> = (100..108)
        .map(|i| BlockKey::from_bytes(200, format!("new-{}", i).as_bytes()))
        .collect();
    write_keys(&tier, &new_keys, maxlen, 100);

    // Simulate a kill mid-io_uring write into an unindexed free slot (24):
    // partial payload bytes with no index record (record is appended only
    // after IO completion).
    {
        use std::io::{Seek, SeekFrom, Write};
        let off = 24 * tier.slot_bytes() + directkv_storage::PAYLOAD_OFFSET;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(tier.slab_path())
            .unwrap();
        f.seek(SeekFrom::Start(off as u64)).unwrap();
        f.write_all(&[0xABu8; 128]).unwrap();
        f.sync_all().unwrap();
    }
    drop(tier);

    let recovered = NvmeTier::open(config(&dir, "node.slab", 128, maxlen, false)).unwrap();
    verify_keys(&recovered, &keys, maxlen, 0);
    let mut buf = Vec::new();
    for (i, k) in new_keys.iter().enumerate() {
        recovered.read_one(*k, &mut buf).unwrap().expect("new key");
        assert_eq!(buf, payload_for(100 + i, maxlen));
    }
    // Orphan torn slot is not indexed and therefore never served.
    assert_eq!(recovered.stats().stored_keys, 24);
}

#[test]
fn payload_crc_mismatch_after_recovery_is_never_served() {
    let (dir, _guard) = unique_dir("crc");
    let maxlen = 65_536usize;
    let n = 8usize;
    let keys: Vec<BlockKey> = (0..n).map(block_key).collect();

    {
        let tier = NvmeTier::open(config(&dir, "node.slab", 64, maxlen, false)).unwrap();
        write_keys(&tier, &keys, maxlen, 0);
    }

    // Corrupt one payload byte in slot 3 after clean shutdown.
    {
        use std::io::{Seek, SeekFrom, Write};
        let tier = NvmeTier::open(config(&dir, "node.slab", 64, maxlen, false)).unwrap();
        let slot_bytes = tier.slot_bytes();
        let path = tier.slab_path().to_path_buf();
        drop(tier);
        let off = 3 * slot_bytes + directkv_storage::PAYLOAD_OFFSET + 64;
        let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(off as u64)).unwrap();
        f.write_all(&[0xFF]).unwrap();
        f.sync_all().unwrap();
    }

    let tier = NvmeTier::open(config(&dir, "node.slab", 64, maxlen, false)).unwrap();
    assert_eq!(tier.stats().stored_keys, n, "index still lists the slot");

    // Single-read path must reject rather than return corrupt bytes.
    let mut buf = Vec::new();
    let err = tier
        .read_one(keys[3], &mut buf)
        .expect_err("corrupt payload must error");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // Batched paths must fail-closed with InvalidData on corrupt slots.
    let err = tier
        .read_batch(&[keys[3], keys[4]])
        .expect_err("corrupt payload must fail-closed in read_batch");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    let mut scratch = vec![0u8; maxlen];
    let err = tier
        .read_batch_verify(&[keys[3], keys[4]], &mut scratch)
        .expect_err("corrupt payload must fail-closed in read_batch_verify");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // Genuinely missing keys still return Ok(None) alongside valid keys.
    let missing = BlockKey::new(0xDEAD_BEEF, 0xCAFE_BABE);
    let locs = tier.read_batch(&[missing, keys[4]]).unwrap();
    assert!(locs[0].is_none());
    assert!(locs[1].is_some());

    // All other blocks remain readable and CRC-valid.
    for (i, k) in keys.iter().enumerate() {
        if i == 3 {
            continue;
        }
        let (crc, _) = tier.read_one(*k, &mut buf).unwrap().expect("good key");
        assert_eq!(buf, payload_for(i, maxlen));
        assert_ne!(crc, 0);
    }
}

#[test]
fn snapshot_compaction_replays_full_index() {
    let (dir, _guard) = unique_dir("snap");
    let maxlen = 65_536usize;
    let n = 30usize;
    let keys: Vec<BlockKey> = (0..n).map(block_key).collect();

    let open = || {
        let mut c = config(&dir, "node.slab", 128, maxlen, false);
        c.snapshot_every = 8;
        NvmeTier::open(c).unwrap()
    };
    {
        let tier = open();
        write_keys(&tier, &keys, maxlen, 0);
        drop(tier);
    }
    let snap = dir.join("node.slab.idx.snap");
    assert!(snap.is_file(), "compacted snapshot should exist");

    let reopened = open();
    assert_eq!(reopened.stats().stored_keys, n);
    verify_keys(&reopened, &keys, maxlen, 0);
}

/// Recovery-time benchmark for N blocks (prints with `--nocapture`).
#[test]
fn bench_recovery_time_for_n_blocks() {
    let maxlen = 65_536usize;
    let sizes: Vec<usize> = std::env::var("DKV_RECOVERY_SIZES")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![256, 1024, 4096]);

    for n in sizes {
        let (dir, _guard) = unique_dir("bench");
        let keys: Vec<BlockKey> = (0..n).map(block_key).collect();
        let t0 = Instant::now();
        {
            let tier = NvmeTier::open(config(&dir, "node.slab", n + 64, maxlen, false)).unwrap();
            write_keys(&tier, &keys, maxlen, 0);
        }
        let write_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let tier = NvmeTier::open(config(&dir, "node.slab", n + 64, maxlen, false)).unwrap();
        let open_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(tier.stats().stored_keys, n);

        // Verify every payload on the recovered index (CRC path included).
        let mut buf = Vec::with_capacity(maxlen);
        let tv = Instant::now();
        for (i, k) in keys.iter().enumerate() {
            tier.read_one(*k, &mut buf).unwrap().expect("bench key");
            assert_eq!(buf.len(), maxlen);
            let _ = i;
        }
        let verify_ms = tv.elapsed().as_secs_f64() * 1000.0;
        println!(
            "RECOVERY_BENCH n={n} blocks={mb:.1} MiB write_ms={write_ms:.1} index_replay_open_ms={open_ms:.2} full_verify_read_ms={verify_ms:.1}",
            mb = (n as f64 * maxlen as f64) / (1024.0 * 1024.0)
        );
    }
}

#[test]
fn record_codec_roundtrip_and_crc() {
    let rec = IndexRecord::upsert(42, BlockKey::new(0x11, 0x22), 7, 1234);
    let bytes = encode_record(&rec);
    assert_eq!(bytes.len(), INDEX_RECORD_LEN);
    let parsed = parse_record(&bytes).expect("valid record");
    assert_eq!(parsed.seq, 42);
    assert_eq!(parsed.key, rec.key);
    assert_eq!(parsed.disk_slot, 7);
    assert_eq!(parsed.payload_len, 1234);
    assert!(!parsed.delete);

    let mut bad = bytes;
    bad[20] ^= 0xFF;
    assert!(
        parse_record(&bad).is_none(),
        "CRC mismatch must be rejected"
    );
    assert!(
        parse_record(&bytes[..INDEX_RECORD_LEN - 1]).is_none(),
        "short record rejected"
    );
}

#[test]
fn snapshot_rename_window_skips_stale_log_records() {
    use std::fs::OpenOptions;
    use std::io::Write;

    let (dir, _guard) = unique_dir("window");
    let slab = dir.join("node.slab");
    let log_path = dir.join("node.slab.idx.log");

    let entries = vec![
        SnapshotEntry {
            key: BlockKey::new(1, 0),
            disk_slot: 0,
            payload_len: 10,
        },
        SnapshotEntry {
            key: BlockKey::new(2, 0),
            disk_slot: 1,
            payload_len: 20,
        },
    ];
    let (mut log, _) = IndexLog::recover(&slab, 0).unwrap();
    let mut recs = vec![
        IndexRecord::upsert(0, BlockKey::new(1, 0), 0, 10),
        IndexRecord::upsert(0, BlockKey::new(2, 0), 1, 20),
        IndexRecord::upsert(0, BlockKey::new(3, 0), 2, 30),
        IndexRecord::upsert(0, BlockKey::new(4, 0), 3, 40),
    ];
    log.append_batch(&mut recs).unwrap();
    log.compact(&entries).unwrap();
    drop(log);

    // Crash between snapshot rename and log truncation: stale seq 1,2 remain.
    let stale = [
        encode_record(&IndexRecord::upsert(1, BlockKey::new(1, 0), 0, 10)),
        encode_record(&IndexRecord::upsert(2, BlockKey::new(2, 0), 1, 20)),
    ]
    .concat();
    let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
    f.write_all(&stale).unwrap();
    f.sync_all().unwrap();
    drop(f);

    let (_log, replayed) = IndexLog::recover(&slab, 0).unwrap();
    assert_eq!(replayed.snapshot.len(), 2);
    assert!(
        replayed.ops.is_empty(),
        "stale records at/below snapshot seq skipped"
    );
    assert_eq!(replayed.last_seq, 4);
}

#[test]
fn post_commit_compact_failure_does_not_fail_write_batch_and_survives_restart() {
    let (dir, _guard) = unique_dir("compact-iso");
    let maxlen = 65_536usize;
    let keys: Vec<BlockKey> = (0..8).map(block_key).collect();
    let snap_path = dir.join("node.slab.idx.snap");
    let log_path = dir.join("node.slab.idx.log");

    // Block snapshot rename with a directory at snap_path (rename -> EISDIR).
    std::fs::create_dir(&snap_path).unwrap();

    let open = || {
        let mut c = config(&dir, "node.slab", 64, maxlen, false);
        c.snapshot_every = 4;
        NvmeTier::open(c).unwrap()
    };

    {
        let tier = open();
        let payloads: Vec<Vec<u8>> = (0..4).map(|i| payload_for(i, maxlen)).collect();
        let refs: Vec<NvmeBatchItem<'_>> = keys[..4]
            .iter()
            .zip(payloads.iter())
            .enumerate()
            .map(|(i, (k, p))| NvmeBatchItem {
                key: *k,
                payload: p,
                payload_crc32c: 0,
                hlc_ts: 100 + i as u64,
            })
            .collect();
        let written = tier
            .write_batch(&refs)
            .expect("post-commit compact failure must not fail committed write_batch");
        assert_eq!(written, 4);
        assert_eq!(tier.stats().compact_errors, 1);
        assert!(!tier.is_poisoned());
        assert_eq!(
            std::fs::metadata(&log_path).unwrap().len(),
            (4 * INDEX_RECORD_LEN) as u64,
            "WAL must stay intact when compaction fails"
        );
    }

    // Reopen recovers all 4 committed keys via the intact WAL.
    let reopened = open();
    assert_eq!(reopened.stats().stored_keys, 4);
    verify_keys(&reopened, &keys[..4], maxlen, 0);

    // Removing the blocker allows subsequent compaction to succeed.
    std::fs::remove_dir(&snap_path).unwrap();
    write_keys(&reopened, &keys[4..8], maxlen, 4);
    assert!(
        snap_path.is_file(),
        "compaction should succeed once unblocked"
    );
    assert_eq!(std::fs::metadata(&log_path).unwrap().len(), 0);
    drop(reopened);

    let after = open();
    assert_eq!(after.stats().stored_keys, 8);
    verify_keys(&after, &keys, maxlen, 0);
}

#[test]
fn bridge_whole_crc_corruption_fails_closed_in_all_read_paths() {
    let (dir, _guard) = unique_dir("bridge-crc");
    let maxlen = 65_536usize;
    let keys: Vec<BlockKey> = (0..4).map(block_key).collect();

    let (slot_bytes, slab_path) = {
        let tier = NvmeTier::open(config(&dir, "node.slab", 32, maxlen, false)).unwrap();
        write_keys(&tier, &keys, maxlen, 0);
        (tier.slot_bytes(), tier.slab_path().to_path_buf())
    };

    // Flip a bit in `bridge_whole_crc` (offset 40 in DiskSlotHeader) of slot 2,
    // leaving `payload_crc32c` and the payload bytes completely intact.
    {
        use std::io::{Read, Seek, SeekFrom, Write};
        let off = (2 * slot_bytes + 40) as u64;
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&slab_path)
            .unwrap();
        let mut b = [0u8; 4];
        f.seek(SeekFrom::Start(off)).unwrap();
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0x01;
        f.seek(SeekFrom::Start(off)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
    }

    let tier = NvmeTier::open(config(&dir, "node.slab", 32, maxlen, false)).unwrap();
    let mut buf = Vec::new();
    let err = tier
        .read_one(keys[2], &mut buf)
        .expect_err("read_one must reject bridge_whole_crc corruption");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    let err = tier
        .read_batch(&[keys[2], keys[3]])
        .expect_err("read_batch must reject bridge_whole_crc corruption");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    let mut scratch = vec![0u8; maxlen];
    let err = tier
        .read_batch_verify(&[keys[2], keys[3]], &mut scratch)
        .expect_err("read_batch_verify must reject bridge_whole_crc corruption");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // Genuinely missing key + clean key still succeed.
    let missing = BlockKey::new(0x1234, 0x5678);
    let batch = tier.read_batch(&[missing, keys[3]]).unwrap();
    assert!(batch[0].is_none());
    assert!(batch[1].is_some());
}

#[test]
fn truncated_slab_fails_closed_across_all_read_paths() {
    let (dir, _guard) = unique_dir("short-read");
    let maxlen = 65_536usize;
    let k0 = block_key(0);
    let k1 = block_key(1);
    let p0 = payload_for(0, 1024);
    let p1 = payload_for(1, 16_384);

    let tier = NvmeTier::open(config(&dir, "node.slab", 16, maxlen, false)).unwrap();
    tier.write_batch(&[
        NvmeBatchItem {
            key: k0,
            payload: &p0,
            payload_crc32c: 0,
            hlc_ts: 1,
        },
        NvmeBatchItem {
            key: k1,
            payload: &p1,
            payload_crc32c: 0,
            hlc_ts: 2,
        },
    ])
    .unwrap();

    // Warm dma_pool across all three read paths with valid magic, key, and CRCs.
    let mut buf = Vec::new();
    let mut scratch = vec![0u8; maxlen];
    assert!(tier.read_one(k0, &mut buf).unwrap().is_some());
    assert_eq!(buf, p0);
    assert!(tier.read_one(k1, &mut buf).unwrap().is_some());
    assert_eq!(buf, p1);
    assert!(tier
        .read_batch(&[k0, k1])
        .unwrap()
        .into_iter()
        .all(|x| x.is_some()));
    assert_eq!(
        tier.read_batch_verify(&[k0, k1], &mut scratch).unwrap().0,
        2
    );

    // Partial short read (res == 4096 < io_len) on slot-1 key k1 after truncating slab to slot_bytes + 4096 B.
    let slab_path = tier.slab_path().to_path_buf();
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(&slab_path)
        .unwrap();
    f.set_len(tier.slot_bytes() as u64 + 4096).unwrap();
    f.sync_all().unwrap();

    assert_eq!(
        tier.read_one(k1, &mut buf).unwrap_err().kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        tier.read_batch(&[k1]).unwrap_err().kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        tier.read_batch_verify(&[k1], &mut scratch)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::UnexpectedEof
    );

    // EOF short read (res == 0) after truncating slab to 0 B must never return stale DMA bytes.
    f.set_len(0).unwrap();
    f.sync_all().unwrap();

    assert_eq!(
        tier.read_one(k0, &mut buf).unwrap_err().kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        tier.read_batch(&[k0]).unwrap_err().kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        tier.read_batch_verify(&[k0], &mut scratch)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::UnexpectedEof
    );
}

#[test]
fn restart_fills_free_slots_before_reusing_l2_blocks() {
    let (dir, _guard) = unique_dir("restart-ring");
    let cfg = config(&dir, "node.slab", 16, 4096, false);
    let keys: Vec<_> = (0..20).map(block_key).collect();
    {
        let tier = NvmeTier::open(cfg.clone()).unwrap();
        write_keys(&tier, &keys[..14], 512, 0);
        tier.delete(keys[2]).unwrap();
        tier.delete(keys[7]).unwrap();
    }

    let tier = NvmeTier::open(cfg).unwrap();
    write_keys(&tier, &keys[14..18], 512, 14);
    verify_keys(&tier, &keys[..2], 512, 0);
    verify_keys(&tier, &keys[3..7], 512, 3);
    verify_keys(&tier, &keys[8..18], 512, 8);
}

#[test]
fn invalid_recovered_geometry_fails_open() {
    for snapshot in [false, true] {
        for (disk_slot, payload_len) in [(4, 512), (0, 4097)] {
            let (dir, _guard) = unique_dir("invalid-index");
            let cfg = config(&dir, "node.slab", 4, 4096, false);
            let key = block_key(0);
            let (mut log, _) = IndexLog::recover(&cfg.path, 1).unwrap();
            log.append_batch(&mut [IndexRecord::upsert(0, key, disk_slot, payload_len)])
                .unwrap();
            if snapshot {
                log.compact(&[SnapshotEntry {
                    key,
                    disk_slot,
                    payload_len,
                }])
                .unwrap();
            }
            drop(log);
            assert_eq!(
                NvmeTier::open(cfg).err().unwrap().kind(),
                std::io::ErrorKind::InvalidData
            );
        }
    }
}

#[test]
fn readers_and_mutations_survive_repeated_compaction() {
    let (dir, _guard) = unique_dir("concurrent-snapshot");
    let mut cfg = config(&dir, "node.slab", 32, 4096, false);
    cfg.snapshot_every = 1;
    let keys: Vec<_> = (0..17).map(block_key).collect();
    let tier = NvmeTier::open(cfg.clone()).unwrap();
    write_keys(&tier, &keys[..1], 512, 0);
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for _ in 0..128 {
                verify_keys(&tier, &keys[..1], 512, 0);
            }
        });
        start.wait();
        for i in 1..keys.len() {
            write_keys(&tier, &keys[i..=i], 512, i);
            if i % 2 == 0 {
                assert!(tier.delete(keys[i]).unwrap());
            }
        }
    });
    assert_eq!(tier.stats().compact_errors, 0);
    drop(tier);
    let tier = NvmeTier::open(cfg).unwrap();
    for (i, key) in keys.iter().enumerate() {
        if i > 0 && i % 2 == 0 {
            assert!(!tier.contains(*key));
        } else {
            verify_keys(&tier, std::slice::from_ref(key), 512, i);
        }
    }
}
