//! Multi-Fabric 1-Hop Client Transport:
//! - `ShmRdmaFabric`: attaches remote server POSIX SHM RDMA Memory Regions for true
//!   zero-syscall, zero-server-CPU 1-sided RDMA reads.
//! - `TcpPool`: pooled persistent TCP Data-Plane connections (`TCP_NODELAY`, 4 MiB buffers)
//!   for 1-hop writes, cross-host reads, NVMe promotions, and batch LLM prefix resolution.

use std::collections::HashMap;
use std::io::{self, IoSlice, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use directkv_core::protocol::{
    tune_tcp_socket, write_vectored_all, DATA_HEADER_LEN, MAX_DP_PAYLOAD, MAX_PREFIX_RESOLVE_BYTES,
    MAX_PREFIX_RESOLVE_KEYS,
};
use directkv_core::{
    BlockKey, DataFrameHeader, DataOp, DataStatus, NodeDescriptor, RemoteSlabReader,
};
use parking_lot::{Mutex, RwLock};

struct AttachedArena {
    arena_id: u64,
    shm_name: String,
    arena_len: u64,
    reader: Arc<RemoteSlabReader>,
}

pub struct ShmRdmaFabric {
    /// Cache keyed by `node_id` storing arena metadata alongside the reader so
    /// a fast restart creating a new arena with the same shm name never reuses
    /// a stale mapping.
    attached: RwLock<HashMap<u32, AttachedArena>>,
}

impl ShmRdmaFabric {
    pub fn new() -> Self {
        Self {
            attached: RwLock::new(HashMap::new()),
        }
    }

    pub fn ensure_attached(&self, desc: &NodeDescriptor) -> Option<Arc<RemoteSlabReader>> {
        if desc.shm_name.is_empty() || desc.arena_len == 0 || desc.arena_id == 0 {
            // A descriptor without a valid RDMA arena must not leave an older
            // mapping cached for the same node.
            self.attached.write().remove(&desc.node_id);
            return None;
        }
        {
            let r = self.attached.read();
            if let Some(entry) = r.get(&desc.node_id) {
                if entry.arena_id == desc.arena_id
                    && entry.arena_len == desc.arena_len
                    && entry.shm_name == desc.shm_name
                    && entry.reader.arena_id == desc.arena_id
                {
                    return Some(entry.reader.clone());
                }
            }
        }
        // Attach remote server's shared-memory RDMA Memory Region read-only
        match RemoteSlabReader::attach_shm(
            &desc.shm_name,
            desc.arena_len as usize,
            desc.node_id,
            desc.arena_id,
        ) {
            Ok(reader) if reader.arena_id == desc.arena_id => {
                let arc = Arc::new(reader);
                self.attached.write().insert(
                    desc.node_id,
                    AttachedArena {
                        arena_id: desc.arena_id,
                        shm_name: desc.shm_name.clone(),
                        arena_len: desc.arena_len,
                        reader: arc.clone(),
                    },
                );
                Some(arc)
            }
            Err(_) | Ok(_) => {
                // Never keep a stale mapping for this node after a failed
                // re-attach (e.g. restarted arena with a new arena_id).
                self.attached.write().remove(&desc.node_id);
                None
            }
        }
    }

    /// Return the attached reader only when it matches both node and arena id.
    pub fn get_attached_for(&self, node_id: u32, arena_id: u64) -> Option<Arc<RemoteSlabReader>> {
        let r = self.attached.read();
        r.get(&node_id)
            .filter(|e| e.arena_id == arena_id && e.reader.arena_id == arena_id)
            .map(|e| e.reader.clone())
    }

    pub fn attached_node_ids(&self) -> Vec<u32> {
        self.attached.read().keys().copied().collect()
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

/// Default cap on idle pooled connections kept per remote node.
pub const MAX_IDLE_PER_NODE: usize = 16;
/// Idle pooled sockets older than this are discarded instead of reused.
/// Kept below the server's 30s default data-plane idle timeout so stale server
/// sockets are normally avoided; a pooled connection that still fails is
/// retried once on a fresh TCP connection.
pub const DEFAULT_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(20);
/// Shared wall-clock deadline for one RPC including a pooled-connection retry,
/// so a stalled pooled socket followed by a fresh retry cannot double the
/// worst-case stall.
pub const DEFAULT_RPC_DEADLINE: Duration = Duration::from_secs(3);
const CONNECT_TIMEOUT: Duration = Duration::from_millis(500);
/// Minimum remaining budget required to even attempt the fresh retry.
const MIN_RETRY_WINDOW: Duration = Duration::from_millis(10);

struct PooledConn {
    stream: TcpStream,
    idle_since: Instant,
}

/// Read/write adapter bound to one absolute wall-clock RPC deadline: every
/// syscall re-arms `SO_RCVTIMEO`/`SO_SNDTIMEO` with the remaining budget so a
/// trickling peer can never extend an RPC past its deadline.
struct DeadlineStream<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
}

impl<'a> DeadlineStream<'a> {
    fn new(stream: &'a TcpStream, deadline: Instant) -> io::Result<Self> {
        TcpPool::apply_deadline(stream, deadline)?;
        Ok(Self { stream, deadline })
    }

    #[inline]
    fn arm(&self) -> io::Result<()> {
        TcpPool::apply_deadline(self.stream, self.deadline)
    }
}

impl Read for DeadlineStream<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.arm()?;
        self.stream.read(buf)
    }
}

impl Write for DeadlineStream<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.arm()?;
        self.stream.write(buf)
    }

    fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        self.arm()?;
        self.stream.write_vectored(bufs)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.arm()?;
        self.stream.flush()
    }
}

/// Hard cap on retained per-address pool buckets; idle/empty buckets are
/// pruned and the least-recently-used bucket is evicted when full.
const MAX_POOL_BUCKETS: usize = 256;

struct PoolBucket {
    conns: Arc<Mutex<Vec<PooledConn>>>,
    last_used_ns: AtomicU64,
}

impl PoolBucket {
    fn new(epoch: Instant) -> Self {
        Self {
            conns: Arc::new(Mutex::new(Vec::new())),
            last_used_ns: AtomicU64::new(epoch.elapsed().as_nanos() as u64),
        }
    }

    fn touch(&self, epoch: Instant) {
        self.last_used_ns
            .store(epoch.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    fn idle_for(&self, epoch: Instant) -> Duration {
        let now = epoch.elapsed().as_nanos();
        let used = self.last_used_ns.load(Ordering::Relaxed) as u128;
        Duration::from_nanos(now.saturating_sub(used).min(u64::MAX as u128) as u64)
    }
}

pub struct TcpPool {
    pools: RwLock<HashMap<SocketAddr, PoolBucket>>,
    epoch: Instant,
    max_idle_per_node: usize,
    idle_timeout: Duration,
    rpc_deadline: Duration,
}

impl TcpPool {
    pub fn new(max_idle_per_node: usize) -> Self {
        Self::with_idle_timeout(max_idle_per_node, DEFAULT_POOL_IDLE_TIMEOUT)
    }

    pub fn with_idle_timeout(max_idle_per_node: usize, idle_timeout: Duration) -> Self {
        Self {
            pools: RwLock::new(HashMap::new()),
            epoch: Instant::now(),
            max_idle_per_node,
            idle_timeout,
            rpc_deadline: DEFAULT_RPC_DEADLINE,
        }
    }

    fn get_bucket(&self, addr: SocketAddr) -> Arc<Mutex<Vec<PooledConn>>> {
        if let Some(b) = self.pools.read().get(&addr) {
            b.touch(self.epoch);
            return b.conns.clone();
        }
        let mut w = self.pools.write();
        if let Some(b) = w.get(&addr) {
            b.touch(self.epoch);
            return b.conns.clone();
        }
        self.prune_stale_buckets(&mut w);
        if w.len() >= MAX_POOL_BUCKETS {
            if let Some(victim) = w
                .iter()
                .min_by_key(|(_, b)| b.last_used_ns.load(Ordering::Relaxed))
                .map(|(a, _)| *a)
            {
                w.remove(&victim);
            }
        }
        let bucket = PoolBucket::new(self.epoch);
        let conns = bucket.conns.clone();
        w.insert(addr, bucket);
        conns
    }

    fn prune_stale_buckets(&self, pools: &mut HashMap<SocketAddr, PoolBucket>) {
        let idle = self.idle_timeout;
        pools.retain(|_, b| {
            if b.idle_for(self.epoch) < idle {
                return true;
            }
            let Some(mut g) = b.conns.try_lock() else {
                return true;
            };
            g.retain(|c| c.idle_since.elapsed() < idle);
            !g.is_empty()
        });
    }

    fn remaining_before(deadline: Instant) -> io::Result<Duration> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "RPC deadline exceeded",
            ))
        } else {
            Ok(remaining)
        }
    }

    fn apply_deadline(stream: &TcpStream, deadline: Instant) -> io::Result<()> {
        let remaining = Self::remaining_before(deadline)?;
        stream.set_read_timeout(Some(remaining))?;
        stream.set_write_timeout(Some(remaining))?;
        Ok(())
    }

    /// Open a fresh connection configured once with the pool's default RPC
    /// deadline so pooled hot-path RPCs require zero `setsockopt` syscalls.
    fn connect_fresh(&self, addr: SocketAddr) -> io::Result<TcpStream> {
        let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT.min(self.rpc_deadline))?;
        tune_tcp_socket(&stream, self.rpc_deadline, self.rpc_deadline);
        Ok(stream)
    }

    fn connect_fresh_for_retry(
        &self,
        addr: SocketAddr,
        deadline: Instant,
    ) -> io::Result<TcpStream> {
        let remaining = Self::remaining_before(deadline)?;
        let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT.min(remaining))?;
        tune_tcp_socket(&stream, remaining, remaining);
        Self::apply_deadline(&stream, deadline)?;
        Ok(stream)
    }

    /// Check out a connection, reporting whether it came from the idle pool.
    /// Pooled sockets already carry `self.rpc_deadline` from connect time.
    fn checkout_inner(&self, addr: SocketAddr) -> io::Result<(TcpStream, bool)> {
        let bucket = self.get_bucket(addr);
        loop {
            let popped = bucket.lock().pop();
            match popped {
                Some(conn) => {
                    if conn.idle_since.elapsed() < self.idle_timeout {
                        return Ok((conn.stream, true));
                    }
                    // Expired idle socket: drop it and try the next/new one.
                }
                None => break,
            }
        }
        Ok((self.connect_fresh(addr)?, false))
    }

    /// Run one RPC attempt. A pooled connection that fails before producing a
    /// valid response (e.g. the server closed an idle socket) is dropped and
    /// retried ONCE on a freshly opened TCP connection, all within one shared
    /// deadline so the retry cannot double the worst-case stall.
    fn reset_deadline(&self, stream: &TcpStream) -> bool {
        stream.set_read_timeout(Some(self.rpc_deadline)).is_ok()
            && stream.set_write_timeout(Some(self.rpc_deadline)).is_ok()
    }

    fn rpc_with_retry<T>(
        &self,
        addr: SocketAddr,
        mut attempt: impl FnMut(&mut DeadlineStream<'_>) -> io::Result<T>,
    ) -> io::Result<T>
    where
        T: ResponseStatus,
    {
        let deadline = Instant::now() + self.rpc_deadline;
        let (stream, from_pool) = self.checkout_inner(addr)?;
        let res = {
            let mut ds = DeadlineStream::new(&stream, deadline)?;
            attempt(&mut ds)
        };
        if res.is_ok() && !self.reset_deadline(&stream) {
            return res;
        }
        if res.is_ok()
            || !from_pool
            || matches!(&res, Err(e) if e.kind() == io::ErrorKind::InvalidData)
        {
            return self.finish_rpc(addr, stream, res);
        }
        // Drop the stale pooled socket; never return it to the pool.
        drop(stream);
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining < MIN_RETRY_WINDOW {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "RPC deadline exceeded before retry",
            ));
        }
        let fresh = self.connect_fresh_for_retry(addr, deadline)?;
        let res = {
            let mut ds = DeadlineStream::new(&fresh, deadline)?;
            attempt(&mut ds)
        };
        if res.is_ok() && !self.reset_deadline(&fresh) {
            return res;
        }
        self.finish_rpc(addr, fresh, res)
    }

    pub fn checkin(&self, addr: SocketAddr, stream: TcpStream) {
        // Never recreate a bucket for an evicted address; if no live bucket
        // exists the connection is simply dropped.
        let conns = {
            let r = self.pools.read();
            let Some(b) = r.get(&addr) else {
                return;
            };
            b.touch(self.epoch);
            b.conns.clone()
        };
        let mut g = conns.lock();
        g.retain(|c| c.idle_since.elapsed() < self.idle_timeout);
        if g.len() < self.max_idle_per_node {
            g.push(PooledConn {
                stream,
                idle_since: Instant::now(),
            });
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
        let hdr = DataFrameHeader::new(
            DataOp::Put,
            req_id,
            key,
            payload.len() as u32,
            payload_crc32c,
            hlc_ts,
        );
        let hb = hdr.to_bytes();
        self.rpc_with_retry(addr, |stream| {
            let resp =
                write_request_and_read_header(stream, &hb, payload, DataOp::Put, req_id, key)?;
            if resp.payload_len != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PUT response must not carry a payload",
                ));
            }
            Ok(resp)
        })
    }

    pub fn rpc_delete(
        &self,
        addr: SocketAddr,
        req_id: u64,
        key: BlockKey,
        hlc_ts: u64,
    ) -> io::Result<DataFrameHeader> {
        let hdr = DataFrameHeader::new(DataOp::Delete, req_id, key, 0, 0, hlc_ts);
        let hb = hdr.to_bytes();
        self.rpc_with_retry(addr, |stream| {
            let resp =
                write_request_and_read_header(stream, &hb, &[], DataOp::Delete, req_id, key)?;
            if resp.payload_len != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "DELETE response must not carry a payload",
                ));
            }
            Ok(resp)
        })
    }

    pub fn rpc_get(
        &self,
        addr: SocketAddr,
        req_id: u64,
        key: BlockKey,
        out_buf: &mut Vec<u8>,
    ) -> io::Result<DataFrameHeader> {
        let hdr = DataFrameHeader::new(DataOp::Get, req_id, key, 0, 0, 0);
        let hb = hdr.to_bytes();
        self.rpc_with_retry(addr, |stream| {
            stream.write_all(&hb)?;
            let mut rh = [0u8; DATA_HEADER_LEN];
            stream.read_exact(&mut rh)?;
            let resp = DataFrameHeader::from_bytes(&rh)?;
            validate_response(&resp, DataOp::Get, req_id, key)?;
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
        })
    }

    pub fn rpc_prefix_resolve(
        &self,
        addr: SocketAddr,
        req_id: u64,
        keys: &[BlockKey],
    ) -> io::Result<Vec<Option<(u32, u32)>>> {
        if keys.len() > MAX_PREFIX_RESOLVE_KEYS
            || keys.len().saturating_mul(16) > MAX_PREFIX_RESOLVE_BYTES
            || keys.len().saturating_mul(12) > MAX_DP_PAYLOAD
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prefix resolve request exceeds key/payload caps",
            ));
        }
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
        self.rpc_with_retry(addr, |stream| {
            let resp = write_request_and_read_header(
                stream,
                &hb,
                &req_payload,
                DataOp::PrefixResolve,
                req_id,
                BlockKey::ZERO,
            )?;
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
        })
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

/// Write a request frame and read its response header. If the server
/// early-rejected the request (e.g. oversized body) and the write races with
/// the close, still try to read the already-sent response header so a
/// terminal status like `BadRequest` is surfaced instead of a retryable error.
fn write_request_and_read_header(
    stream: &mut DeadlineStream<'_>,
    hb: &[u8],
    payload: &[u8],
    op: DataOp,
    req_id: u64,
    key: BlockKey,
) -> io::Result<DataFrameHeader> {
    let written = if payload.is_empty() {
        stream.write_all(hb)
    } else {
        write_vectored_all(stream, hb, payload)
    };
    if let Err(e) = written {
        if !matches!(
            e.kind(),
            io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset
        ) {
            return Err(e);
        }
    }
    let mut rh = [0u8; DATA_HEADER_LEN];
    stream.read_exact(&mut rh)?;
    let resp = DataFrameHeader::from_bytes(&rh)?;
    validate_response(&resp, op, req_id, key)?;
    Ok(resp)
}

fn validate_response(
    resp: &DataFrameHeader,
    op: DataOp,
    req_id: u64,
    expected_key: BlockKey,
) -> io::Result<()> {
    if resp.req_id != req_id || resp.opcode != op as u8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "mismatched data-plane response: req_id={} (want {}), opcode={} (want {})",
                resp.req_id, req_id, resp.opcode, op as u8
            ),
        ));
    }
    if resp.key() != expected_key {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "mismatched data-plane response key: got {:?} (want {:?})",
                resp.key(),
                expected_key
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
            .rpc_put(
                addr,
                11,
                BlockKey::from_bytes(1, b"k"),
                b"small",
                directkv_sys::crc32c_hw(b"small"),
                1,
            )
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
        assert_eq!(fabric.get_attached_for(1, id2).unwrap().arena_id, id2);
        assert!(
            fabric.get_attached_for(1, id1).is_none(),
            "mismatched arena_id must not return a cached reader"
        );
    }

    #[test]
    fn p2_1_attach_failure_removes_stale_rdma_entry() {
        let n = SHM_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let shm_name = format!("/dkv_client_shm_fail_{}_{}", std::process::id(), n);
        let cfg = SlabConfig {
            node_id: 5,
            num_slots: 8,
            max_payload_len: 4096,
            subchunk_size: 65_536,
            numa_node: None,
            try_mlock: false,
            shm_name: Some(shm_name.clone()),
        };
        let arena = SlabArena::create(cfg).unwrap();
        let id = arena.arena_id();
        let desc = NodeDescriptor {
            node_id: 5,
            arena_id: id,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: "127.0.0.1:1".parse().unwrap(),
            data_addr: "127.0.0.1:2".parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: arena.total_len() as u64,
            num_slots: arena.num_slots() as u32,
            slot_stride: arena.slot_stride() as u32,
            shm_name,
        };
        let fabric = ShmRdmaFabric::new();
        assert!(fabric.ensure_attached(&desc).is_some());
        assert!(fabric.get_attached_for(5, id).is_some());

        // A descriptor with no RDMA arena also clears the stale mapping.
        let no_rdma = NodeDescriptor {
            shm_name: String::new(),
            ..desc.clone()
        };
        assert!(fabric.ensure_attached(&no_rdma).is_none());
        assert!(fabric.get_attached_for(5, id).is_none());

        assert!(fabric.ensure_attached(&desc).is_some());
        // Same shm name/node but mismatched arena_id: attach must fail and
        // purge the previously cached mapping instead of leaving it stale.
        let bad = NodeDescriptor {
            arena_id: id ^ 1,
            ..desc
        };
        assert!(fabric.ensure_attached(&bad).is_none());
        assert!(
            fabric.get_attached_for(5, id).is_none(),
            "stale attached entry must be removed on ensure_attached failure"
        );
        assert!(fabric.attached_node_ids().is_empty());
    }

    #[test]
    fn p2_7_put_response_with_payload_is_rejected_and_socket_dropped() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut header = [0; DATA_HEADER_LEN];
            stream.read_exact(&mut header).unwrap();
            let req = DataFrameHeader::from_bytes(&header).unwrap();
            let plen = req.payload_len as usize;
            let mut payload = vec![0u8; plen];
            stream.read_exact(&mut payload).unwrap();
            let mut response =
                DataFrameHeader::new(DataOp::Put, req.req_id, req.key(), 4, 0, req.hlc_ts);
            response.status = DataStatus::Ok as u16;
            stream.write_all(&response.to_bytes()).unwrap();
            stream.write_all(&[1, 2, 3, 4]).unwrap();
            std::thread::sleep(Duration::from_millis(50));
        });
        let pool = TcpPool::new(2);
        let err = pool
            .rpc_put(
                addr,
                21,
                BlockKey::from_bytes(1, b"k"),
                b"payload",
                directkv_sys::crc32c_hw(b"payload"),
                1,
            )
            .expect_err("PUT response with payload_len != 0 must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(pool.get_bucket(addr).lock().is_empty());
        peer.join().unwrap();
    }

    #[test]
    fn p2_7_checkin_does_not_recreate_evicted_pool_bucket() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let acceptor = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            s
        });
        let stream = TcpStream::connect(addr).unwrap();
        let _server_stream = acceptor.join().unwrap();

        let pool = TcpPool::new(2);
        pool.evict_node(addr);
        pool.checkin(addr, stream);
        assert!(
            pool.pools.read().get(&addr).is_none(),
            "checkin after evict_node must not recreate a pool bucket"
        );
    }

    #[test]
    fn expired_idle_pooled_connection_is_not_reused() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut c1, _) = listener.accept().unwrap();
            let _ = c1.set_read_timeout(Some(Duration::from_secs(2)));
            // Wait until the client drops the expired pooled stream, then
            // accept the fresh replacement connection and send a marker.
            let mut byte = [0u8; 1];
            let _ = c1.read(&mut byte);
            let (mut c2, _) = listener.accept().unwrap();
            c2.write_all(b"new").unwrap();
        });
        let pool = TcpPool::with_idle_timeout(1, Duration::from_millis(50));
        let (s1, _) = pool.checkout_inner(addr).expect("first connect");
        pool.checkin(addr, s1);
        assert_eq!(pool.get_bucket(addr).lock().len(), 1);
        std::thread::sleep(Duration::from_millis(90));
        let (mut s2, _) = pool.checkout_inner(addr).expect("second connect");
        s2.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut buf = [0u8; 3];
        s2.read_exact(&mut buf)
            .expect("replacement connection used");
        assert_eq!(&buf, b"new");
        assert!(pool.get_bucket(addr).lock().is_empty());
        server.join().unwrap();
    }

    #[test]
    fn pooled_connection_stale_after_server_idle_close_retries_once() {
        use directkv_node::data_server::DataServer;
        let storage = std::sync::Arc::new(
            directkv_storage::StorageEngine::open(directkv_storage::StorageConfig {
                slab: SlabConfig {
                    node_id: 1,
                    num_slots: 8,
                    max_payload_len: 4096,
                    subchunk_size: 65_536,
                    numa_node: None,
                    try_mlock: false,
                    shm_name: None,
                },
                nvme: None,
                spill_batch_size: 4,
            })
            .expect("storage"),
        );
        let server = DataServer::start_with_limits(
            "127.0.0.1:0".parse().unwrap(),
            storage,
            1,
            Duration::from_millis(60),
            directkv_node::data_server::MAX_CONCURRENT_CONNECTIONS,
            directkv_node::data_server::DEFAULT_MAX_CONNS_PER_SOURCE,
        )
        .expect("data server");
        let addr = server.local_addr;
        // Client pool timeout is far above the server idle timeout (30s vs 60ms).
        let pool = TcpPool::with_idle_timeout(4, Duration::from_secs(30));
        let key = BlockKey::from_bytes(33, b"pool-retry");
        let payload = vec![0xA5u8; 512];

        let put_resp = pool
            .rpc_put(
                addr,
                1,
                key,
                &payload,
                directkv_sys::crc32c_hw(&payload),
                10,
            )
            .expect("put succeeds");
        assert_eq!(put_resp.status, DataStatus::Ok as u16);
        assert_eq!(pool.get_bucket(addr).lock().len(), 1, "connection pooled");

        // Let the server close the idle connection.
        std::thread::sleep(Duration::from_millis(90));

        let mut out = Vec::new();
        let get_resp = pool
            .rpc_get(addr, 2, key, &mut out)
            .expect("get on stale pooled connection must retry on fresh connection");
        assert_eq!(get_resp.status, DataStatus::Ok as u16);
        assert_eq!(out, payload);
        drop(pool);
        server.shutdown();
    }

    #[test]
    fn pooled_retry_attempts_share_one_rpc_deadline() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut c1, _) = listener.accept().unwrap();
            let mut hdr = [0u8; DATA_HEADER_LEN];
            c1.read_exact(&mut hdr).unwrap();
            // Keep the pooled connection stalled past the client's deadline.
            std::thread::sleep(Duration::from_millis(450));
            listener.set_nonblocking(true).unwrap();
            let second_attempt = listener.accept().is_ok();
            drop(c1);
            second_attempt
        });
        let mut pool = TcpPool::new(2);
        pool.rpc_deadline = Duration::from_millis(200);
        let (s1, _) = pool.checkout_inner(addr).expect("connect pooled socket");
        pool.checkin(addr, s1);
        assert_eq!(pool.get_bucket(addr).lock().len(), 1);

        let started = Instant::now();
        let mut out = Vec::new();
        let err = pool
            .rpc_get(addr, 1, BlockKey::ZERO, &mut out)
            .expect_err("stalled pooled attempt must respect the shared deadline");
        assert_eq!(
            err.kind(),
            io::ErrorKind::TimedOut,
            "unexpected error: {err}"
        );
        assert!(
            started.elapsed() < Duration::from_millis(400),
            "retry must not reset/double the RPC deadline: elapsed {:?}",
            started.elapsed()
        );
        assert!(
            !server.join().unwrap(),
            "no fresh retry connection may be opened after the shared deadline expires"
        );
    }

    #[test]
    fn trickling_peer_respects_absolute_rpc_deadline_on_fresh_and_pooled_sockets() {
        for pooled in [false, true] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_write_timeout(Some(Duration::from_millis(500)))
                    .unwrap();
                let serve = |stream: &mut TcpStream, trickle: bool| {
                    let mut req = [0u8; DATA_HEADER_LEN];
                    if stream.read_exact(&mut req).is_err() {
                        return false;
                    }
                    let hdr = DataFrameHeader::from_bytes(&req).unwrap();
                    let plen = if trickle { 128u32 } else { 0 };
                    let mut resp = DataFrameHeader::new(
                        DataOp::Get,
                        hdr.req_id,
                        hdr.key(),
                        plen,
                        0,
                        if plen == 0 { 7 } else { 0 },
                    );
                    resp.status = DataStatus::Ok as u16;
                    if stream.write_all(&resp.to_bytes()).is_err() {
                        return false;
                    }
                    if plen > 0 {
                        let end = Instant::now() + Duration::from_millis(1500);
                        while Instant::now() < end && stream.write_all(&[0u8]).is_ok() {
                            std::thread::sleep(Duration::from_millis(100));
                        }
                    }
                    true
                };
                if pooled && !serve(&mut stream, false) {
                    return;
                }
                serve(&mut stream, true);
            });
            let mut pool = TcpPool::new(2);
            pool.rpc_deadline = Duration::from_millis(300);
            let mut out = Vec::new();
            if pooled {
                let resp = pool
                    .rpc_get(addr, 1, BlockKey::ZERO, &mut out)
                    .expect("first request succeeds and pools socket");
                assert_eq!(resp.status, DataStatus::Ok as u16);
            }
            let started = Instant::now();
            let err = pool
                .rpc_get(addr, 2, BlockKey::ZERO, &mut out)
                .expect_err("trickling peer must time out at rpc_deadline");
            let elapsed = started.elapsed();
            assert_eq!(
                err.kind(),
                io::ErrorKind::TimedOut,
                "pooled={pooled} unexpected error: {err}"
            );
            assert!(
                elapsed < Duration::from_millis(1200),
                "pooled={pooled} RPC exceeded deadline: {elapsed:?}"
            );
            server.join().unwrap();
        }
    }

    #[test]
    fn checkin_bounds_idle_connections_per_node() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut accepted = Vec::new();
            for _ in 0..5 {
                accepted.push(listener.accept().unwrap().0);
            }
            accepted
        });
        let pool = TcpPool::new(2);
        let mut streams = Vec::new();
        for _ in 0..5 {
            streams.push(pool.checkout_inner(addr).expect("connect").0);
        }
        let _server_streams = server.join().unwrap();
        for s in streams {
            pool.checkin(addr, s);
        }
        assert_eq!(pool.get_bucket(addr).lock().len(), 2);
    }

    #[test]
    fn response_with_mismatched_key_is_rejected_for_all_data_ops() {
        let key = BlockKey::from_bytes(77, b"expected-response-key");
        let wrong = BlockKey::from_bytes(78, b"attacker-response-key");
        for op in [
            DataOp::Put,
            DataOp::Get,
            DataOp::Delete,
            DataOp::PrefixResolve,
        ] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let peer = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut header = [0; DATA_HEADER_LEN];
                stream.read_exact(&mut header).unwrap();
                let req = DataFrameHeader::from_bytes(&header).unwrap();
                let plen = req.payload_len as usize;
                let mut payload = vec![0u8; plen];
                if plen > 0 {
                    stream.read_exact(&mut payload).unwrap();
                }
                let mut response = DataFrameHeader::new(op, req.req_id, wrong, 0, 0, req.hlc_ts);
                response.status = DataStatus::Ok as u16;
                stream.write_all(&response.to_bytes()).unwrap();
                std::thread::sleep(Duration::from_millis(40));
            });
            let pool = TcpPool::new(2);
            let err = match op {
                DataOp::Put => {
                    let payload = b"payload";
                    pool.rpc_put(addr, 1, key, payload, directkv_sys::crc32c_hw(payload), 10)
                        .map(|_| ())
                        .unwrap_err()
                }
                DataOp::Get => {
                    let mut out = Vec::new();
                    pool.rpc_get(addr, 1, key, &mut out)
                        .map(|_| ())
                        .unwrap_err()
                }
                DataOp::Delete => pool.rpc_delete(addr, 1, key, 10).map(|_| ()).unwrap_err(),
                DataOp::PrefixResolve => pool
                    .rpc_prefix_resolve(addr, 1, &[key])
                    .map(|_| ())
                    .unwrap_err(),
                DataOp::Ping => unreachable!(),
            };
            assert_eq!(
                err.kind(),
                io::ErrorKind::InvalidData,
                "{op:?} response with wrong key must be rejected"
            );
            assert!(
                pool.get_bucket(addr).lock().is_empty(),
                "{op:?} mismatched-key connection must not be pooled"
            );
            peer.join().unwrap();
        }
    }
    #[test]
    fn p2_7_tcp_pool_prunes_stale_and_bounds_bucket_count() {
        let pool = TcpPool::with_idle_timeout(1, Duration::from_millis(20));
        for i in 0..(MAX_POOL_BUCKETS as u32 + 8) {
            let addr: SocketAddr = format!("127.0.0.1:{}", 50000 + i).parse().unwrap();
            pool.get_bucket(addr);
            assert!(pool.pools.read().len() <= MAX_POOL_BUCKETS);
        }
        std::thread::sleep(Duration::from_millis(40));
        let fresh: SocketAddr = "127.0.0.1:60000".parse().unwrap();
        pool.get_bucket(fresh);
        assert_eq!(
            pool.pools.read().len(),
            1,
            "stale empty buckets must be pruned"
        );
    }
}
