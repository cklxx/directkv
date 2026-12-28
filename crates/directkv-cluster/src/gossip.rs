//! Masterless SWIM Gossip Control Plane over UDP.
//! Completely decoupled from the Data Plane: disseminates node liveness, consistent-hash
//! membership, and RDMA/SHM Memory Region descriptors (`rkey`, `shm_name`, `arena_len`).

use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use directkv_core::{ControlMsg, NodeDescriptor};
use parking_lot::Mutex;

use crate::membership::MembershipTable;

#[derive(Debug, Clone)]
pub struct GossipConfig {
    pub self_desc: NodeDescriptor,
    pub seeds: Vec<SocketAddr>,
    pub gossip_interval: Duration,
    pub suspect_timeout: Duration,
    pub dead_timeout: Duration,
}

pub struct GossipAgent {
    pub membership: Arc<MembershipTable>,
    pub local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl GossipAgent {
    pub fn start(config: GossipConfig) -> io::Result<Self> {
        let sock = UdpSocket::bind(config.self_desc.control_addr)?;
        sock.set_read_timeout(Some(Duration::from_millis(30)))?;
        let local_addr = sock.local_addr()?;

        let mut self_desc = config.self_desc;
        self_desc.control_addr = local_addr;

        let membership = Arc::new(MembershipTable::new(
            self_desc,
            config.suspect_timeout,
            config.dead_timeout,
        ));
        let shutdown = Arc::new(AtomicBool::new(false));

        let m_arc = membership.clone();
        let stop = shutdown.clone();
        let seeds = config.seeds;
        let interval = config.gossip_interval;
        let seq_gen = Arc::new(AtomicU64::new(1));

        let worker = thread::Builder::new()
            .name(format!("dkv-gossip-{}", m_arc.self_descriptor().node_id))
            .spawn(move || {
                let mut rx_buf = vec![0u8; 65_536];
                let mut last_tick = Instant::now() - interval;
                let mut rr_idx: usize = 0;

                while !stop.load(Ordering::Relaxed) {
                    // 1. Drain inbound UDP control packets
                    match sock.recv_from(&mut rx_buf) {
                        Ok((n, src)) => {
                            if let Ok(msg) = ControlMsg::decode(&rx_buf[..n]) {
                                handle_control_msg(&sock, &m_arc, src, msg);
                            }
                        }
                        Err(e)
                            if e.kind() == io::ErrorKind::WouldBlock
                                || e.kind() == io::ErrorKind::TimedOut => {}
                        Err(_) => {}
                    }

                    // 2. Periodic SWIM gossip probe + failure-detector sweep
                    if last_tick.elapsed() >= interval {
                        last_tick = Instant::now();
                        let me = m_arc.self_descriptor();
                        let epoch = m_arc.epoch();
                        let seq = seq_gen.fetch_add(1, Ordering::Relaxed);
                        let ping_bytes = ControlMsg::Ping {
                            from_id: me.node_id,
                            seq,
                            epoch,
                            sender_desc: me.clone(),
                        }
                        .encode();

                        // Probe one rotating known peer + bootstrap seeds if still discovering
                        let peers = m_arc.alive_peers();
                        if !peers.is_empty() {
                            let target = &peers[rr_idx % peers.len()];
                            rr_idx = rr_idx.wrapping_add(1);
                            let _ = sock.send_to(&ping_bytes, target.control_addr);
                        }
                        // Also periodically ping seeds (allows late join & partition heal)
                        if !seeds.is_empty() {
                            let seed = seeds[rr_idx % seeds.len()];
                            if seed != local_addr {
                                let _ = sock.send_to(&ping_bytes, seed);
                            }
                            if peers.is_empty() {
                                rr_idx = rr_idx.wrapping_add(1);
                            }
                        }

                        // Failure detection + SWIM indirect PingReq for newly suspected peers
                        let newly_suspected = m_arc.sweep_timeouts();
                        if !newly_suspected.is_empty() && !peers.is_empty() {
                            for susp in newly_suspected {
                                for helper in
                                    peers.iter().filter(|p| p.node_id != susp.node_id).take(2)
                                {
                                    let pr = ControlMsg::PingReq {
                                        from_id: me.node_id,
                                        seq: seq_gen.fetch_add(1, Ordering::Relaxed),
                                        target_ctrl_addr: susp.control_addr,
                                    }
                                    .encode();
                                    let _ = sock.send_to(&pr, helper.control_addr);
                                }
                            }
                        }
                    }
                }
            })?;

        Ok(Self {
            membership,
            local_addr,
            shutdown,
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for GossipAgent {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn handle_control_msg(
    sock: &UdpSocket,
    membership: &MembershipTable,
    src: SocketAddr,
    msg: ControlMsg,
) {
    match msg {
        ControlMsg::Ping {
            from_id,
            seq,
            sender_desc,
            ..
        } => {
            membership.merge_member(sender_desc, true);
            membership.mark_heard(from_id);
            let me = membership.self_descriptor();
            let ack = ControlMsg::Ack {
                from_id: me.node_id,
                seq,
                epoch: membership.epoch(),
                members: membership.all_members(),
            }
            .encode();
            let _ = sock.send_to(&ack, src);
        }
        ControlMsg::Ack {
            from_id, members, ..
        } => {
            membership.mark_heard(from_id);
            for m in members {
                let direct = m.node_id == from_id;
                membership.merge_member(m, direct);
            }
        }
        ControlMsg::PingReq {
            seq,
            target_ctrl_addr,
            ..
        } => {
            let me = membership.self_descriptor();
            let ping = ControlMsg::Ping {
                from_id: me.node_id,
                seq,
                epoch: membership.epoch(),
                sender_desc: me,
            }
            .encode();
            let _ = sock.send_to(&ping, target_ctrl_addr);
        }
        ControlMsg::SnapshotReq { seq } => {
            let resp = ControlMsg::SnapshotResp {
                seq,
                epoch: membership.epoch(),
                members: membership.all_members(),
            }
            .encode();
            let _ = sock.send_to(&resp, src);
        }
        ControlMsg::SnapshotResp { members, .. } => {
            for m in members {
                membership.merge_member(m, false);
            }
        }
    }
}
