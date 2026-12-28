//! Shared multi-process `directkv-node` cluster spawning and teardown for benchmarks.

use std::path::Path;
use std::process::{Child, Command, Stdio};

pub struct ChildCluster {
    children: Vec<Child>,
    shm_prefix: String,
    num_nodes: usize,
}

impl ChildCluster {
    /// Spawn `count` `directkv-node` processes with ids `1..=count` on consecutive
    /// control/data ports; every node after the first seeds from the first node.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        node_bin: &Path,
        count: usize,
        base_ctrl: u16,
        base_data: u16,
        slots: usize,
        block_bytes: usize,
        shm_prefix: &str,
        numa_nodes: usize,
    ) -> Self {
        let seed = format!("127.0.0.1:{base_ctrl}");
        let children = (0..count)
            .map(|i| {
                let mut cmd = Command::new(node_bin);
                cmd.args([
                    "--id",
                    &(i + 1).to_string(),
                    "--ctrl",
                    &format!("127.0.0.1:{}", base_ctrl + i as u16),
                    "--data",
                    &format!("127.0.0.1:{}", base_data + i as u16),
                    "--slots",
                    &slots.to_string(),
                    "--block-bytes",
                    &block_bytes.to_string(),
                    "--shm-prefix",
                    shm_prefix,
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null());
                if numa_nodes > 0 {
                    cmd.args(["--numa", &(i % numa_nodes).to_string()]);
                }
                if i > 0 {
                    cmd.args(["--seeds", &seed]);
                }
                cmd.spawn().expect("spawn directkv-node")
            })
            .collect();
        Self {
            children,
            shm_prefix: shm_prefix.to_string(),
            num_nodes: count,
        }
    }
}

impl Drop for ChildCluster {
    fn drop(&mut self) {
        for ch in &mut self.children {
            let _ = ch.kill();
            let _ = ch.wait();
        }
        for i in 1..=self.num_nodes {
            let _ = std::fs::remove_file(format!("/dev/shm/{}_n{}", self.shm_prefix, i));
        }
    }
}
