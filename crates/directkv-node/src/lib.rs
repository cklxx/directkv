//! DirectKV Storage Node: combines NUMA-DDR RDMA Slab + NVMe `io_uring` Tier +
//! Masterless SWIM Gossip Control Plane + High-Throughput Data Plane Server.

pub mod data_server;

use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use directkv_cluster::{GossipAgent, GossipConfig};
use directkv_core::{NodeDescriptor, NodeStatus, SlabConfig};
use directkv_storage::{NvmeConfig, StorageConfig, StorageEngine};
use directkv_sys::IbMrRegistration;

use crate::data_server::DataServer;

#[derive(Debug, Clone)]
pub struct NodeConfig {
    pub node_id: u32,
    pub control_addr: SocketAddr,
    pub data_addr: SocketAddr,
    pub seeds: Vec<SocketAddr>,
    pub num_slots: usize,
    pub max_payload_len: usize,
    pub subchunk_size: usize,
    pub numa_node: Option<i32>,
    pub try_mlock: bool,
    pub enable_shm_rdma: bool,
    pub shm_prefix: String,
    /// One or more NVMe directories; the engine strips blocks across them.
    pub nvme_dirs: Vec<PathBuf>,
    pub nvme_slots: usize,
    pub remove_nvme_on_drop: bool,
    /// Idle data-plane connections are closed after this duration.
    pub data_idle_timeout: Duration,
    /// Per-source (IPv4 peer or IPv6 `/64`) concurrent connection cap.
    pub max_conns_per_source: usize,
}

impl NodeConfig {
    pub fn local_default(node_id: u32, num_slots: usize, max_payload_len: usize) -> Self {
        Self {
            node_id,
            control_addr: "127.0.0.1:0".parse().unwrap(),
            data_addr: "127.0.0.1:0".parse().unwrap(),
            seeds: Vec::new(),
            num_slots,
            max_payload_len,
            subchunk_size: 65_536,
            numa_node: Some((node_id as i32) % (directkv_sys::numa_node_count() as i32)),
            try_mlock: true,
            enable_shm_rdma: true,
            shm_prefix: format!("dkv_p{}", std::process::id()),
            nvme_dirs: Vec::new(),
            nvme_slots: num_slots * 2,
            remove_nvme_on_drop: true,
            data_idle_timeout: crate::data_server::DEFAULT_IDLE_TIMEOUT,
            max_conns_per_source: crate::data_server::DEFAULT_MAX_CONNS_PER_SOURCE,
        }
    }
}

pub struct DirectKvNode {
    pub node_id: u32,
    /// Drop order matters: deregister the RDMA MR *before* `storage` drops and
    /// unmaps/frees the slab arena it covers.
    pub ib_mr: Option<IbMrRegistration>,
    pub gossip: GossipAgent,
    pub data_server: DataServer,
    pub storage: Arc<StorageEngine>,
    pub descriptor: NodeDescriptor,
}

impl DirectKvNode {
    pub fn start(cfg: NodeConfig) -> io::Result<Self> {
        let shm_name = if cfg.enable_shm_rdma {
            Some(format!("/{}_n{}", cfg.shm_prefix, cfg.node_id))
        } else {
            None
        };

        let nvme = if cfg.nvme_dirs.is_empty() {
            None
        } else {
            let mut dirs = cfg.nvme_dirs.clone();
            let primary = dirs.remove(0);
            Some(NvmeConfig {
                path: primary.join(format!("directkv_node_{}.slab", cfg.node_id)),
                extra_dirs: dirs,
                num_slots: cfg.nvme_slots,
                max_payload_len: cfg.max_payload_len,
                queue_depth: 64,
                numa_node: cfg.numa_node,
                remove_on_drop: cfg.remove_nvme_on_drop,
                snapshot_every: 2048,
            })
        };

        let storage = Arc::new(StorageEngine::open(StorageConfig {
            slab: SlabConfig {
                node_id: cfg.node_id,
                num_slots: cfg.num_slots,
                max_payload_len: cfg.max_payload_len,
                subchunk_size: cfg.subchunk_size,
                numa_node: cfg.numa_node,
                try_mlock: cfg.try_mlock,
                shm_name: shm_name.clone(),
            },
            nvme,
            spill_batch_size: 16,
        })?);

        // Auto-probe real InfiniBand/RoCE HCA and register DDR slab arena as RDMA MR if available
        let ib_mr = unsafe {
            IbMrRegistration::try_register(0, storage.slab.base_mut_ptr(), storage.slab.total_len())
        };
        let rkey = ib_mr.as_ref().map(|m| m.rkey).unwrap_or(storage.slab.rkey);

        let data_server = DataServer::start_with_limits(
            cfg.data_addr,
            storage.clone(),
            cfg.node_id,
            cfg.data_idle_timeout,
            crate::data_server::MAX_CONCURRENT_CONNECTIONS,
            cfg.max_conns_per_source,
        )?;

        let descriptor = NodeDescriptor {
            node_id: cfg.node_id,
            arena_id: storage.slab.arena_id(),
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: cfg.control_addr,
            data_addr: data_server.local_addr,
            numa_node: cfg.numa_node.unwrap_or(-1),
            rkey,
            arena_len: storage.slab.total_len() as u64,
            num_slots: storage.slab.num_slots() as u32,
            slot_stride: storage.slab.slot_stride() as u32,
            shm_name: shm_name.unwrap_or_default(),
        };

        let gossip = GossipAgent::start(GossipConfig {
            self_desc: descriptor.clone(),
            seeds: cfg.seeds,
            gossip_interval: Duration::from_millis(60),
            suspect_timeout: Duration::from_millis(450),
            dead_timeout: Duration::from_millis(1200),
        })?;

        let mut final_desc = descriptor;
        final_desc.control_addr = gossip.local_addr;

        Ok(Self {
            node_id: cfg.node_id,
            storage,
            data_server,
            gossip,
            descriptor: final_desc,
            ib_mr,
        })
    }

    pub fn control_addr(&self) -> SocketAddr {
        self.gossip.local_addr
    }

    pub fn data_addr(&self) -> SocketAddr {
        self.data_server.local_addr
    }

    pub fn shutdown(&self) {
        self.gossip.shutdown();
        self.data_server.shutdown();
        if let Err(e) = self.storage.flush_spills() {
            eprintln!(
                "[DirectKV Node {}] flush_spills on shutdown failed: {e}",
                self.node_id
            );
        }
    }
}
