//! Multi-Fabric 1-Hop Client Transport:
//! - `ShmRdmaFabric`: attaches remote server POSIX SHM RDMA Memory Regions for true
//!   zero-syscall, zero-server-CPU 1-sided RDMA reads.
//! - `TcpPool`: pooled persistent TCP Data-Plane connections (`TCP_NODELAY`, 4 MiB buffers)
//!   for 1-hop writes, cross-host reads, NVMe promotions, and batch LLM prefix resolution.

use std::collections::HashMap;
use std::io::{self, IoSlice, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use std::time::Duration;

use directkv_core::protocol::{DATA_HEADER_LEN, MAX_DP_PAYLOAD};
use directkv_core::{
    BlockKey, DataFrameHeader, DataOp, DataStatus, NodeDescriptor, RemoteSlabReader,
};
use parking_lot::{Mutex, RwLock};

pub struct ShmRdmaFabric {
    /// node_id -> (shm_name, attached RemoteSlabReader)
    attached: RwLock<HashMap<u32, (String, Arc<RemoteSlabReader>)>>,
}

impl ShmRdmaFabric {
    pub fn new() -> Self {
        Self {
            attached: RwLock::new(HashMap::new()),
        }
    }

    pub fn ensure_attached(&self, desc: &NodeDescriptor) -> Option<Arc<RemoteSlabReader>> {
        if desc.shm_name.is_empty() || desc.arena_len == 0 {
            return None;
        }
        {
            let r = self.attached.read();
            if let Some((name, reader)) = r.get(&desc.node_id) {
                if name == &desc.shm_name {
                    return Some(reader.clone());
                }
            }
        }
        // Attach remote server's shared-memory RDMA Memory Region read-only
        match RemoteSlabReader::attach_shm(&desc.shm_name, desc.arena_len as usize) {
            Ok(reader) => {
                let arc = Arc::new(reader);
                self.attached
                    .write()
                    .insert(desc.node_id, (desc.shm_name.clone(), arc.clone()));
                Some(arc)
            }
            Err(_) => None,
        }
    }

    #[inline]
    pub fn get_attached(&self, node_id: u32) -> Option<Arc<RemoteSlabReader>> {
        self.attached
            .read()
            .get(&node_id)
            .map(|(_, r)| r.clone())
    }

    pub fn detach(&self, node_id: u32) {
        self.attached.write().remove(&node_id);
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
        configure_client_tcp(&stream);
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
            DataFrameHeader::from_bytes(&rh)
        })();
        match res {
            Ok(resp) => {
                self.checkin(addr, stream);
                Ok(resp)
            }
            Err(e) => Err(e),
        }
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
        match res {
            Ok(resp) => {
                self.checkin(addr, stream);
                Ok(resp)
            }
            Err(e) => Err(e),
        }
    }

    pub fn rpc_promote_hint(
        &self,
        addr: SocketAddr,
        req_id: u64,
        key: BlockKey,
    ) -> io::Result<DataFrameHeader> {
        let mut stream = self.checkout(addr)?;
        let hdr = DataFrameHeader::new(DataOp::PromoteHint, req_id, key, 0, 0, 0);
        let res = (|| -> io::Result<DataFrameHeader> {
            stream.write_all(&hdr.to_bytes())?;
            let mut rh = [0u8; DATA_HEADER_LEN];
            stream.read_exact(&mut rh)?;
            DataFrameHeader::from_bytes(&rh)
        })();
        match res {
            Ok(resp) => {
                self.checkin(addr, stream);
                Ok(resp)
            }
            Err(e) => Err(e),
        }
    }

    pub fn rpc_prefix_resolve(
        &self,
        addr: SocketAddr,
        req_id: u64,
        keys: &[BlockKey],
    ) -> io::Result<Vec<Option<(u32, u32)>>> {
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
}

fn configure_client_tcp(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    let fd = stream.as_raw_fd();
    let buf_sz: libc::c_int = 4 * 1024 * 1024;
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_SNDBUF,
            &buf_sz as *const _ as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            &buf_sz as *const _ as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}

fn write_vectored_all(stream: &mut TcpStream, hdr: &[u8], payload: &[u8]) -> io::Result<()> {
    let mut h_off = 0usize;
    let mut p_off = 0usize;
    while h_off < hdr.len() || p_off < payload.len() {
        let mut slices = [IoSlice::new(&[]), IoSlice::new(&[])];
        let mut count = 0;
        if h_off < hdr.len() {
            slices[count] = IoSlice::new(&hdr[h_off..]);
            count += 1;
        }
        if p_off < payload.len() {
            slices[count] = IoSlice::new(&payload[p_off..]);
            count += 1;
        }
        let n = stream.write_vectored(&slices[..count])?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "write zero"));
        }
        let h_rem = hdr.len() - h_off;
        if n <= h_rem {
            h_off += n;
        } else {
            h_off = hdr.len();
            p_off += n - h_rem;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
