use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread;
use std::time::Duration;

use directkv_node::data_server::{DEFAULT_IDLE_TIMEOUT, DEFAULT_MAX_CONNS_PER_SOURCE};
use directkv_node::{DirectKvNode, NodeConfig};

static RUNNING: AtomicBool = AtomicBool::new(true);
static SHUTDOWN_SIGNALS: AtomicU32 = AtomicU32::new(0);

extern "C" fn handle_shutdown_signal(sig: libc::c_int) {
    RUNNING.store(false, Ordering::SeqCst);
    let prev = SHUTDOWN_SIGNALS.fetch_add(1, Ordering::SeqCst);
    if prev >= 1 {
        // Second signal during shutdown: force immediate termination.
        // `_exit` is async-signal-safe.
        unsafe {
            libc::_exit(128 + sig);
        }
    }
}

fn install_shutdown_handlers() {
    unsafe {
        libc::signal(
            libc::SIGTERM,
            handle_shutdown_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGINT,
            handle_shutdown_signal as *const () as libc::sighandler_t,
        );
    }
}

#[derive(Debug, Clone)]
struct CliArgs {
    node_id: u32,
    ctrl: SocketAddr,
    data: SocketAddr,
    seeds: Vec<SocketAddr>,
    num_slots: usize,
    block_bytes: usize,
    numa: Option<i32>,
    shm_prefix: String,
    nvme_dirs: Vec<PathBuf>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            node_id: 1,
            ctrl: "127.0.0.1:17001".parse().unwrap(),
            data: "127.0.0.1:18001".parse().unwrap(),
            seeds: Vec::new(),
            num_slots: 2048,
            block_bytes: 262_144,
            numa: None,
            shm_prefix: String::from("directkv"),
            nvme_dirs: Vec::new(),
        }
    }
}

fn next_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    let mut out = CliArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--id" => {
                let v = next_value(args, &mut i, "--id")?;
                out.node_id = v.parse().map_err(|_| format!("invalid --id: {v}"))?;
            }
            "--ctrl" => {
                let v = next_value(args, &mut i, "--ctrl")?;
                out.ctrl = v.parse().map_err(|_| format!("invalid --ctrl: {v}"))?;
            }
            "--data" => {
                let v = next_value(args, &mut i, "--data")?;
                out.data = v.parse().map_err(|_| format!("invalid --data: {v}"))?;
            }
            "--seeds" => {
                let v = next_value(args, &mut i, "--seeds")?;
                for s in v.split(',').filter(|x| !x.is_empty()) {
                    out.seeds
                        .push(s.parse().map_err(|_| format!("invalid seed addr: {s}"))?);
                }
            }
            "--slots" => {
                let v = next_value(args, &mut i, "--slots")?;
                out.num_slots = v.parse().map_err(|_| format!("invalid --slots: {v}"))?;
            }
            "--block-bytes" => {
                let v = next_value(args, &mut i, "--block-bytes")?;
                out.block_bytes = v
                    .parse()
                    .map_err(|_| format!("invalid --block-bytes: {v}"))?;
            }
            "--numa" => {
                let v = next_value(args, &mut i, "--numa")?;
                out.numa = Some(v.parse().map_err(|_| format!("invalid --numa: {v}"))?);
            }
            "--shm-prefix" => {
                let v = next_value(args, &mut i, "--shm-prefix")?;
                out.shm_prefix = v.to_string();
            }
            "--nvme-dir" => {
                let v = next_value(args, &mut i, "--nvme-dir")?;
                // Repeatable flag and/or comma-separated list for multi-disk striping.
                for dir in v.split(',').filter(|s| !s.is_empty()) {
                    out.nvme_dirs.push(PathBuf::from(dir));
                }
            }
            _ => {}
        }
        i += 1;
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cli = match parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("argument error: {e}");
            std::process::exit(2);
        }
    };
    let cfg = NodeConfig {
        node_id: cli.node_id,
        control_addr: cli.ctrl,
        data_addr: cli.data,
        seeds: cli.seeds,
        num_slots: cli.num_slots,
        max_payload_len: cli.block_bytes,
        subchunk_size: 65_536,
        numa_node: cli.numa,
        try_mlock: true,
        enable_shm_rdma: true,
        shm_prefix: cli.shm_prefix,
        nvme_dirs: cli.nvme_dirs,
        nvme_slots: cli.num_slots.saturating_mul(2),
        remove_nvme_on_drop: false,
        data_idle_timeout: DEFAULT_IDLE_TIMEOUT,
        max_conns_per_source: DEFAULT_MAX_CONNS_PER_SOURCE,
    };

    // Install handlers BEFORE starting the node so a signal arriving during
    // startup is handled gracefully instead of hitting the default disposition.
    install_shutdown_handlers();
    let node = DirectKvNode::start(cfg).expect("failed to start DirectKvNode");
    if !RUNNING.load(Ordering::SeqCst) {
        node.shutdown();
        return;
    }
    let stats = node.storage.metrics();
    println!(
        "[DirectKV Node {}] UP | ctrl={} | data={} | DDR={:.1} MiB (hugepage={}, mlock={}) | shm={} | ib_hca={} | nvme={}",
        node.node_id,
        node.control_addr(),
        node.data_addr(),
        stats.slab.total_bytes as f64 / (1024.0 * 1024.0),
        stats.slab.is_hugepage,
        stats.slab.is_locked,
        node.descriptor.shm_name,
        node.ib_mr.is_some(),
        stats.nvme.is_some(),
    );

    while RUNNING.load(Ordering::Relaxed) {
        // Poll in short slices so SIGTERM/SIGINT shutdown begins promptly.
        for _ in 0..50 {
            if !RUNNING.load(Ordering::Relaxed) {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        if !RUNNING.load(Ordering::Relaxed) {
            break;
        }
        let alive = node.gossip.membership.ring_snapshot().alive_count();
        let m = node.storage.metrics();
        println!(
            "[Node {}] alive_nodes={} epoch={} puts={} evicts={} l1_hits={} l2_promotes={} tcp_reqs={}",
            node.node_id,
            alive,
            node.gossip.membership.epoch(),
            m.slab.total_puts,
            m.slab.total_evictions,
            m.l1_hits,
            m.l2_promotions,
            node.data_server.total_requests.load(Ordering::Relaxed),
        );
    }
    node.shutdown();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn missing_flag_values_return_error_instead_of_panicking() {
        for flag in [
            "--id",
            "--ctrl",
            "--data",
            "--seeds",
            "--slots",
            "--block-bytes",
            "--numa",
            "--shm-prefix",
            "--nvme-dir",
        ] {
            let err = parse_args(&args(&[flag])).expect_err("missing value must be an error");
            assert!(err.contains(flag), "unexpected error: {err}");
        }
        let err = parse_args(&args(&["--id", "not-a-number"])).unwrap_err();
        assert!(err.contains("--id"));
        let err = parse_args(&args(&["--ctrl", "bogus"])).unwrap_err();
        assert!(err.contains("--ctrl"));
    }

    #[test]
    fn parses_valid_flags() {
        let parsed = parse_args(&args(&[
            "--id",
            "7",
            "--ctrl",
            "127.0.0.1:19001",
            "--data",
            "127.0.0.1:20001",
            "--seeds",
            "127.0.0.1:19001,127.0.0.1:19002",
            "--slots",
            "64",
            "--block-bytes",
            "8192",
            "--numa",
            "1",
            "--shm-prefix",
            "px",
            "--nvme-dir",
            "/tmp/a,/tmp/b",
        ]))
        .expect("valid args");
        assert_eq!(parsed.node_id, 7);
        assert_eq!(parsed.num_slots, 64);
        assert_eq!(parsed.block_bytes, 8192);
        assert_eq!(parsed.numa, Some(1));
        assert_eq!(parsed.seeds.len(), 2);
        assert_eq!(parsed.nvme_dirs.len(), 2);
        assert_eq!(parsed.shm_prefix, "px");
    }
}
