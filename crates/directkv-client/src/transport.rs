//! Multi-Fabric 1-Hop Client Transport:
//! - `ShmRdmaFabric`: attaches remote server POSIX SHM RDMA Memory Regions for true
//!   zero-syscall, zero-server-CPU 1-sided RDMA reads.
//! - `TcpPool`: pooled persistent TCP Data-Plane connections (`TCP_NODELAY`, 4 MiB buffers)
//!   for 1-hop writes, cross-host reads, NVMe promotions, and batch LLM prefix resolution.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use directkv_core::protocol::{
    tune_tcp_socket, write_vectored_all, DATA_HEADER_LEN, MAX_DP_PAYLOAD,
};
use directkv_core::{
    BlockKey, DataFrameHeader, DataOp, DataStatus, NodeDescriptor, RemoteSlabReader,
};
use parking_lot::{Mutex, RwLock};

#[derive(Clone, PartialEq, Eq, Hash)]
struct ShmCacheKey {
    node_id: u32,
    arena_id: u64,
    shm_name: String,
    arena_len: u64,
}

pub struct ShmRdmaFabric {
    /// Cache keyed by (node_id, arena_id, shm_name, arena_len) so a fast
    /// restart creating a new arena with the same shm name never reuses a
    /// stale mapping.
    attached: RwLock<HashMap<ShmCacheKey, Arc<RemoteSlabReader>>>,
}

impl ShmRdmaFabric {
    pub fn new() -> Self {
        Self {
            attached: RwLock::new(HashMap::new()),
        }
    }

    pub fn ensure_attached(&self, desc: &NodeDescriptor) -> Option<Arc<RemoteSlabReader>> {
        if desc.shm_name.is_empty() || desc.arena_len == 0 || desc.arena_id == 0 {
            return None;
        }
        let key = ShmCacheKey {
            node_id: desc.node_id,
            arena_id: desc.arena_id,
            shm_name: desc.shm_name.clone(),
            arena_len: desc.arena_len,
        };
        {
            let r = self.attached.read();
            if let Some(reader) = r.get(&key) {
                return Some(reader.clone());
            }
        }
        // Attach remote server's shared-memory RDMA Memory Region read-only
        match RemoteSlabReader::attach_shm(
            &desc.shm_name,
            desc.arena_len as usize,
            desc.node_id,
            desc.arena_id,
        ) {
            Ok(reader) => {
                let arc = Arc::new(reader);
                let mut w = self.attached.write();
                w.retain(|k, _| k.node_id != desc.node_id);
                w.insert(key, arc.clone());
                Some(arc)
            }
            Err(_) => None,
        }
    }

    #[inline]
    pub fn get_attached(&self, node_id: u32) -> Option<Arc<RemoteSlabReader>> {
        let r = self.attached.read();
        r.iter()
            .find(|(k, _)| k.node_id == node_id)
            .map(|(_, reader)| reader.clone())
    }

    pub fn detach(&self, node_id: u32) {
        self.attached.write().retain(|k, _| k.node_id != node_id);
    }
}

impl Default for ShmRdmaFabric {
    fn default() -> Self {
        Self::new()
    }
}

pub struct TcpPool {
    pools: RwLock<HashMap<SocketAddr, Arc<Mutex<Vec<TcpStream>>>>>,
    max_idle_per_node: usize,
}

impl TcpPool {
    pub fn new(max_idle_per_node: usize) -> Self {
        Self {
            pools: RwLock::new(HashMap::new()),
            max_idle_per_node,
        }
    }

    fn get_bucket(&self, addr: SocketAddr) -> Arc<Mutex<Vec<TcpStream>>> {
        if let Some(b) = self.pools.read().get(&addr) {
            return b.clone();
        }
        let mut w = self.pools.write();
        w.entry(addr)
            .or_insert_with(|| Arc::new(Mutex::new(Vec::new())))
            .clone()
    }

    pub fn checkout(&self, addr: SocketAddr) -> io::Result<TcpStream> {
        let bucket = self.get_bucket(addr);
        if let Some(s) = bucket.lock().pop() {
            return Ok(s);
        }
        let stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500))?;
        tune_tcp_socket(&stream, Duration::from_secs(3), Duration::from_secs(3));
        Ok(stream)
    }

    pub fn checkin(&self, addr: SocketAddr, stream: TcpStream) {
        let bucket = self.get_bucket(addr);
        let mut g = bucket.lock();
        if g.len() < self.max_idle_per_node {
            g.push(stream);
        }
    }

    pub fn evict_node(&self, addr: SocketAddr) {
        self.pools.write().remove(&addr);
    }

    pub fn rpc_put(
        &self,
        addr: SocketAddr,
        req_id: u64,
        key: BlockKey,
        payload: &[u8],
        payload_crc32c: u32,
        hlc_ts: u64,
    ) -> io::Result<DataFrameHeader> {
        if payload.len() > MAX_DP_PAYLOAD {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "PUT payload exceeds MAX_DP_PAYLOAD",
            ));
        }
        let mut stream = self.checkout(addr)?;
        let hdr = DataFrameHeader::new(
            DataOp::Put,
            req_id,
            key,
            payload.len() as u32,
            payload_crc32c,
            hlc_ts,
        );
        let hb = hdr.to_bytes();
        let res = (|| -> io::Result<DataFrameHeader> {
            write_vectored_all(&mut stream, &hb, payload)?;
            let mut rh = [0u8; DATA_HEADER_LEN];
            stream.read_exact(&mut rh)?;
            let resp = DataFrameHeader::from_bytes(&rh)?;
            validate_response(&resp, DataOp::Put, req_id)?;
            Ok(resp)
        })();
        self.finish_rpc(addr, stream, res)
    }

    pub fn rpc_get(
        &self,
        addr: SocketAddr,
        req_id: u64,
        key: BlockKey,
        out_buf: &mut Vec<u8>,
    ) -> io::Result<DataFrameHeader> {
        let mut stream = self.checkout(addr)?;
        let hdr = DataFrameHeader::new(DataOp::Get, req_id, key, 0, 0, 0);
        let hb = hdr.to_bytes();
        let res = (|| -> io::Result<DataFrameHeader> {
            stream.write_all(&hb)?;
            let mut rh = [0u8; DATA_HEADER_LEN];
            stream.read_exact(&mut rh)?;
            let resp = DataFrameHeader::from_bytes(&rh)?;
            validate_response(&resp, DataOp::Get, req_id)?;
            let plen = resp.payload_len as usize;
            if plen > MAX_DP_PAYLOAD || (resp.status != DataStatus::Ok as u16 && plen != 0) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid GET body length",
                ));
            }
            if plen > 0 {
                out_buf.resize(plen, 0);
                stream.read_exact(out_buf)?;
            } else {
                out_buf.clear();
            }
            Ok(resp)
        })();
        self.finish_rpc(addr, stream, res)
    }

    pub fn rpc_prefix_resolve(
        &self,
        addr: SocketAddr,
        req_id: u64,
        keys: &[BlockKey],
    ) -> io::Result<Vec<Option<(u32, u32)>>> {
        if keys.len().saturating_mul(16) > MAX_DP_PAYLOAD
            || keys.len().saturating_mul(12) > MAX_DP_PAYLOAD
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prefix resolve request exceeds MAX_DP_PAYLOAD",
            ));
        }
        let mut stream = self.checkout(addr)?;
        let mut req_payload = Vec::with_capacity(keys.len() * 16);
        for k in keys {
            req_payload.extend_from_slice(&k.to_le_bytes());
        }
        let hdr = DataFrameHeader::new(
            DataOp::PrefixResolve,
            req_id,
            BlockKey::ZERO,
            req_payload.len() as u32,
            0,
            0,
        );
        let hb = hdr.to_bytes();
        let res = (|| -> io::Result<Vec<Option<(u32, u32)>>> {
            write_vectored_all(&mut stream, &hb, &req_payload)?;
            let mut rh = [0u8; DATA_HEADER_LEN];
            stream.read_exact(&mut rh)?;
            let resp = DataFrameHeader::from_bytes(&rh)?;
            validate_response(&resp, DataOp::PrefixResolve, req_id)?;
            if resp.status != DataStatus::Ok as u16 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "prefix resolve response not OK",
                ));
            }
            let plen = resp.payload_len as usize;
            if plen > MAX_DP_PAYLOAD || plen != keys.len().saturating_mul(12) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid prefix response length",
                ));
            }
            let mut body = vec![0u8; plen];
            if plen > 0 {
                stream.read_exact(&mut body)?;
            }
            let count = plen / 12;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let off = i * 12;
                let found = u32::from_le_bytes(body[off..off + 4].try_into().unwrap());
                let sidx = u32::from_le_bytes(body[off + 4..off + 8].try_into().unwrap());
                let len = u32::from_le_bytes(body[off + 8..off + 12].try_into().unwrap());
                if found != 0 {
                    out.push(Some((sidx, len)));
                } else {
                    out.push(None);
                }
            }
            Ok(out)
        })();
        match res {
            Ok(v) => {
                self.checkin(addr, stream);
                Ok(v)
            }
            Err(e) => Err(e),
        }
    }

    /// Return a response only if the connection is still in a clean framing state.
    /// A `BadRequest` response may mean the peer rejected a malformed frame without
    /// consuming its body, so the stream must be dropped instead of pooled.
    fn finish_rpc<T>(
        &self,
        addr: SocketAddr,
        stream: TcpStream,
        res: io::Result<T>,
    ) -> io::Result<T>
    where
        T: ResponseStatus,
    {
        match res {
            Ok(resp) if resp.response_status() != DataStatus::BadRequest => {
                self.checkin(addr, stream);
                Ok(resp)
            }
            Ok(resp) => Ok(resp),
            Err(e) => Err(e),
        }
    }
}

trait ResponseStatus {
    fn response_status(&self) -> DataStatus;
}

impl ResponseStatus for DataFrameHeader {
    fn response_status(&self) -> DataStatus {
        DataStatus::from_u16(self.status)
    }
}

impl ResponseStatus for Vec<Option<(u32, u32)>> {
    fn response_status(&self) -> DataStatus {
        DataStatus::Ok
    }
}

fn validate_response(resp: &DataFrameHeader, op: DataOp, req_id: u64) -> io::Result<()> {
    if resp.req_id != req_id || resp.opcode != op as u8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "mismatched data-plane response: req_id={} (want {}), opcode={} (want {})",
                resp.req_id, req_id, resp.opcode, op as u8
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use directkv_core::{NodeStatus, SlabArena, SlabConfig};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SHM_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn oversized_get_response_leaves_buffer_and_pool_empty() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut header = [0; DATA_HEADER_LEN];
            stream.read_exact(&mut header).unwrap();
            let mut response = DataFrameHeader::from_bytes(&header).unwrap();
            response.payload_len = u32::MAX;
            stream.write_all(&response.to_bytes()).unwrap();
        });
        let pool = TcpPool::new(1);
        let mut out = Vec::new();
        let error = pool.rpc_get(addr, 1, BlockKey::ZERO, &mut out).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(out.capacity(), 0);
        assert!(pool.get_bucket(addr).lock().is_empty());
        peer.join().unwrap();
    }

    #[test]
    fn mismatched_response_req_id_is_rejected_and_socket_dropped() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut header = [0; DATA_HEADER_LEN];
            stream.read_exact(&mut header).unwrap();
            let mut response = DataFrameHeader::from_bytes(&header).unwrap();
            response.req_id = response.req_id.wrapping_add(1);
            stream.write_all(&response.to_bytes()).unwrap();
            // Keep the connection open; the pool must drop it rather than reuse.
            std::thread::sleep(Duration::from_millis(50));
        });
        let pool = TcpPool::new(2);
        let mut out = Vec::new();
        let error = pool.rpc_get(addr, 7, BlockKey::ZERO, &mut out).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(pool.get_bucket(addr).lock().is_empty());
        peer.join().unwrap();
    }

    #[test]
    fn bad_request_response_is_not_returned_to_pool() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut header = [0; DATA_HEADER_LEN];
            stream.read_exact(&mut header).unwrap();
            let req = DataFrameHeader::from_bytes(&header).unwrap();
            let payload_len = req.payload_len as usize;
            let mut payload = vec![0u8; payload_len];
            stream.read_exact(&mut payload).unwrap();
            let mut response =
                DataFrameHeader::new(DataOp::Put, req.req_id, req.key(), 0, 0, req.hlc_ts);
            response.status = DataStatus::BadRequest as u16;
            stream.write_all(&response.to_bytes()).unwrap();
            std::thread::sleep(Duration::from_millis(50));
        });
        let pool = TcpPool::new(2);
        let resp = pool
            .rpc_put(addr, 11, BlockKey::from_bytes(1, b"k"), b"small", 0, 1)
            .expect("client receives BadRequest response");
        assert_eq!(resp.status, DataStatus::BadRequest as u16);
        assert!(pool.get_bucket(addr).lock().is_empty());
        peer.join().unwrap();
    }

    #[test]
    fn shm_fabric_reattaches_when_arena_id_changes_for_same_name() {
        let n = SHM_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let shm_name = format!("/dkv_client_shm_test_{}_{}", std::process::id(), n);
        let cfg = SlabConfig {
            node_id: 1,
            num_slots: 8,
            max_payload_len: 4096,
            subchunk_size: 65_536,
            numa_node: None,
            try_mlock: false,
            shm_name: Some(shm_name.clone()),
        };
        let arena1 = SlabArena::create(cfg.clone()).unwrap();
        let id1 = arena1.arena_id();
        let desc1 = NodeDescriptor {
            node_id: 1,
            arena_id: id1,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: "127.0.0.1:1".parse().unwrap(),
            data_addr: "127.0.0.1:2".parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: arena1.total_len() as u64,
            num_slots: arena1.num_slots() as u32,
            slot_stride: arena1.slot_stride() as u32,
            shm_name: shm_name.clone(),
        };
        let fabric = ShmRdmaFabric::new();
        let reader1 = fabric.ensure_attached(&desc1).expect("attach old arena");
        assert_eq!(reader1.arena_id, id1);
        drop(arena1);

        // Fast restart with the same shm_name produces a fresh arena_id.
        let arena2 = SlabArena::create(cfg).unwrap();
        let id2 = arena2.arena_id();
        assert_ne!(id1, id2);
        assert!(
            ShmRdmaFabric::new().ensure_attached(&desc1).is_none(),
            "descriptor with stale arena_id must not attach"
        );
        let desc2 = NodeDescriptor {
            arena_id: id2,
            arena_len: arena2.total_len() as u64,
            ..desc1
        };
        let reader2 = fabric
            .ensure_attached(&desc2)
            .expect("reattach fresh arena");
        assert_eq!(reader2.arena_id, id2);
        assert_eq!(fabric.get_attached(1).unwrap().arena_id, id2);
    }
}
