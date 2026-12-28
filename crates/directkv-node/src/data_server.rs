//! High-Throughput Data-Plane TCP Server (strictly separated from SWIM Control Plane).
//!
//! Uses `TCP_NODELAY`, 4 MiB socket buffers, zero-alloc per-connection scratch buffers,
//! and piggybacks `RemoteSlotHint` on every Put/Get/Promote response so clients upgrade
//! immediately to 1-hop one-sided RDMA reads.

use std::io::{self, IoSlice, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use directkv_core::protocol::{DATA_HEADER_LEN, MAX_DP_PAYLOAD};
use directkv_core::{BlockKey, DataFrameHeader, DataOp, DataStatus};
use directkv_storage::StorageEngine;
use parking_lot::Mutex;

pub struct DataServer {
    pub local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
    pub total_requests: Arc<AtomicU64>,
}

impl DataServer {
    pub fn start(
        bind_addr: SocketAddr,
        storage: Arc<StorageEngine>,
        node_id: u32,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let total_requests = Arc::new(AtomicU64::new(0));

        let stop = shutdown.clone();
        let reqs = total_requests.clone();

        let accept_thread = thread::Builder::new()
            .name(format!("dkv-data-accept-{}", node_id))
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            configure_tcp_socket(&stream);
                            let st = storage.clone();
                            let stop_c = stop.clone();
                            let reqs_c = reqs.clone();
                            let _ = thread::Builder::new()
                                .name(format!("dkv-data-conn-{}", node_id))
                                .spawn(move || {
                                    handle_connection(stream, st, stop_c, reqs_c);
                                });
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(5));
                        }
                    }
                }
            })?;

        Ok(Self {
            local_addr,
            shutdown,
            accept_thread: Mutex::new(Some(accept_thread)),
            total_requests,
        })
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.accept_thread.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for DataServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub fn configure_tcp_socket(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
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

fn handle_connection(
    mut stream: TcpStream,
    storage: Arc<StorageEngine>,
    shutdown: Arc<AtomicBool>,
    total_requests: Arc<AtomicU64>,
) {
    let mut hdr_buf = [0u8; DATA_HEADER_LEN];
    const RETAINED_BYTES: usize = 262_144;
    let mut rx_payload = Vec::new();
    let mut tx_payload = Vec::with_capacity(262_144);

    while !shutdown.load(Ordering::Relaxed) {
        // Read fixed 56-byte frame header
        match read_exact_or_timeout(&mut stream, &mut hdr_buf, &shutdown) {
            Ok(true) => {}
            Ok(false) => continue, // read timeout, check shutdown flag
            Err(_) => break,       // peer closed or error
        }

        let req = match DataFrameHeader::from_bytes(&hdr_buf) {
            Ok(h) => h,
            Err(_) => break,
        };
        let op = match DataOp::from_u8(req.opcode) {
            Some(o) => o,
            None => break,
        };

        let plen = req.payload_len as usize;
        let limit = match op {
            DataOp::Put => storage.slab.config.max_payload_len.min(MAX_DP_PAYLOAD),
            DataOp::PrefixResolve => MAX_DP_PAYLOAD,
            _ => 0,
        };
        if plen > limit {
            let mut resp = DataFrameHeader::new(op, req.req_id, req.key(), 0, 0, 0);
            resp.status = DataStatus::BadRequest as u16;
            let _ = stream.write_all(&resp.to_bytes());
            break;
        }
        if plen > 0 {
            if rx_payload.len() < plen {
                rx_payload.resize(plen, 0);
            }
            if stream.read_exact(&mut rx_payload[..plen]).is_err() {
                break;
            }
        }

        total_requests.fetch_add(1, Ordering::Relaxed);
        let key = req.key();

        match op {
            DataOp::Put => {
                let exp_crc = if req.payload_crc32c != 0 {
                    Some(req.payload_crc32c)
                } else {
                    None
                };
                let mut resp = DataFrameHeader::new(DataOp::Put, req.req_id, key, 0, 0, req.hlc_ts);
                match storage.put(key, &rx_payload[..plen], exp_crc, req.hlc_ts) {
                    Ok(pr) => {
                        resp.status = DataStatus::Ok as u16;
                        resp.payload_crc32c = pr.payload_crc32c;
                        resp.slot_idx = pr.slot_idx;
                        resp.slot_gen_lo = (pr.slot_gen & 0xFFFF_FFFF) as u32;
                    }
                    Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                        resp.status = DataStatus::CrcMismatch as u16;
                    }
                    Err(_) => {
                        resp.status = DataStatus::StorageErr as u16;
                    }
                }
                if stream.write_all(&resp.to_bytes()).is_err() {
                    break;
                }
            }

            DataOp::Get => {
                tx_payload.clear();
                let mut resp = DataFrameHeader::new(DataOp::Get, req.req_id, key, 0, 0, 0);
                match storage.get(key, &mut tx_payload) {
                    Ok(Some(gr)) if gr.len <= MAX_DP_PAYLOAD => {
                        resp.status = DataStatus::Ok as u16;
                        resp.payload_len = gr.len as u32;
                        resp.payload_crc32c = gr.crc32c;
                        resp.hlc_ts = gr.hlc_ts;
                        resp.slot_idx = gr.slot_idx;
                        resp.slot_gen_lo = (gr.slot_gen & 0xFFFF_FFFF) as u32;
                        let hb = resp.to_bytes();
                        if write_vectored_all(&mut stream, &hb, &tx_payload[..gr.len]).is_err() {
                            break;
                        }
                    }
                    Ok(None) => {
                        resp.status = DataStatus::NotFound as u16;
                        if stream.write_all(&resp.to_bytes()).is_err() {
                            break;
                        }
                    }
                    Ok(Some(_)) | Err(_) => {
                        resp.status = DataStatus::StorageErr as u16;
                        if stream.write_all(&resp.to_bytes()).is_err() {
                            break;
                        }
                    }
                }
            }

            DataOp::PromoteHint => {
                let mut resp = DataFrameHeader::new(DataOp::PromoteHint, req.req_id, key, 0, 0, 0);
                match storage.lookup_or_promote_hint(key) {
                    Ok(Some((sidx, sgen, len))) => {
                        resp.status = DataStatus::Ok as u16;
                        resp.payload_len = len;
                        resp.slot_idx = sidx;
                        resp.slot_gen_lo = (sgen & 0xFFFF_FFFF) as u32;
                    }
                    Ok(None) => {
                        resp.status = DataStatus::NotFound as u16;
                    }
                    Err(_) => {
                        resp.status = DataStatus::StorageErr as u16;
                    }
                }
                if stream.write_all(&resp.to_bytes()).is_err() {
                    break;
                }
            }

            DataOp::PrefixResolve => {
                // Request payload contains N packed 16-byte BlockKeys.
                // Response payload contains N packed 12-byte descriptors: (found: u32, slot_idx: u32, len: u32)
                let count = plen / 16;
                tx_payload.clear();
                tx_payload.reserve(count * 12);
                for i in 0..count {
                    let off = i * 16;
                    let k = BlockKey::from_le_bytes(rx_payload[off..off + 16].try_into().unwrap());
                    if let Ok(Some((sidx, _sgen, len))) = storage.lookup_or_promote_hint(k) {
                        tx_payload.extend_from_slice(&1u32.to_le_bytes());
                        tx_payload.extend_from_slice(&sidx.to_le_bytes());
                        tx_payload.extend_from_slice(&len.to_le_bytes());
                    } else {
                        tx_payload.extend_from_slice(&0u32.to_le_bytes());
                        tx_payload.extend_from_slice(&u32::MAX.to_le_bytes());
                        tx_payload.extend_from_slice(&0u32.to_le_bytes());
                    }
                }
                let mut resp = DataFrameHeader::new(
                    DataOp::PrefixResolve,
                    req.req_id,
                    key,
                    tx_payload.len() as u32,
                    0,
                    0,
                );
                resp.status = DataStatus::Ok as u16;
                let hb = resp.to_bytes();
                if write_vectored_all(&mut stream, &hb, &tx_payload).is_err() {
                    break;
                }
            }

            DataOp::Delete => {
                let mut resp = DataFrameHeader::new(DataOp::Delete, req.req_id, key, 0, 0, 0);
                resp.status = match storage.delete(key) {
                    Ok(true) => DataStatus::Ok as u16,
                    Ok(false) => DataStatus::NotFound as u16,
                    Err(_) => DataStatus::StorageErr as u16,
                };
                if stream.write_all(&resp.to_bytes()).is_err() {
                    break;
                }
            }

            DataOp::Ping => {
                let mut resp = DataFrameHeader::new(DataOp::Ping, req.req_id, key, 0, 0, 0);
                resp.status = DataStatus::Ok as u16;
                if stream.write_all(&resp.to_bytes()).is_err() {
                    break;
                }
            }
        }
        if rx_payload.capacity() > RETAINED_BYTES {
            rx_payload = Vec::new();
        }
        if tx_payload.capacity() > RETAINED_BYTES {
            tx_payload = Vec::new();
        }
    }
}

fn read_exact_or_timeout(
    stream: &mut TcpStream,
    buf: &mut [u8],
    shutdown: &AtomicBool,
) -> io::Result<bool> {
    let mut read = 0;
    while read < buf.len() {
        match stream.read(&mut buf[read..]) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof")),
            Ok(n) => read += n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                if read == 0 {
                    return Ok(false);
                }
                if shutdown.load(Ordering::Relaxed) {
                    return Err(e);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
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
    use crate::{DirectKvNode, NodeConfig};

    #[test]
    fn oversized_header_is_rejected_before_body_read() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let exchange = |op, len| {
            let mut client = TcpStream::connect(node.data_server.local_addr).unwrap();
            client
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let hdr = DataFrameHeader::new(op, 1, BlockKey::ZERO, len, 0, 0);
            client.write_all(&hdr.to_bytes()).unwrap();
            let mut reply = [0; DATA_HEADER_LEN];
            client.read_exact(&mut reply).unwrap();
            (client, DataFrameHeader::from_bytes(&reply).unwrap())
        };
        let (mut client, reply) = exchange(DataOp::Put, u32::MAX);
        assert_eq!(reply.status, DataStatus::BadRequest as u16);
        assert_eq!(client.read(&mut [0]).unwrap(), 0);
        assert_eq!(exchange(DataOp::Ping, 0).1.status, DataStatus::Ok as u16);
    }
}
