//! Shared scratch-directory helpers for storage integration tests.
#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn test_root() -> PathBuf {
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

pub struct TempDir(pub PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn unique_dir(prefix: &str, tag: &str) -> (PathBuf, TempDir) {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = test_root().join(format!(
        "{}-{}-{}-{}-{}",
        prefix,
        std::process::id(),
        tag,
        n,
        nanos
    ));
    std::fs::create_dir_all(&p).unwrap();
    (p.clone(), TempDir(p))
}
