//! High-Throughput Data-Plane TCP Server (strictly separated from SWIM Control Plane).
//!
//! Uses `TCP_NODELAY`, 4 MiB socket buffers, zero-alloc per-connection scratch buffers,
//! and piggybacks `RemoteSlotHint` on every Put/Get/Promote response so clients upgrade
//! immediately to 1-hop one-sided RDMA reads.

use std::collections::HashMap;
use std::io::{self, IoSlice, Read, Write};
use std::net::{IpAddr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub use directkv_core::protocol::MAX_HLC_FUTURE_SKEW_NS;
use directkv_core::protocol::{
    tune_tcp_socket, DATA_HEADER_LEN, MAX_DP_PAYLOAD, MAX_PREFIX_RESOLVE_BYTES,
    MAX_PREFIX_RESOLVE_KEYS,
};
use directkv_core::{BlockKey, DataFrameHeader, DataOp, DataStatus};
use directkv_storage::{valid_mutation_hlc, StorageEngine};
use parking_lot::Mutex;

/// Hard cap on concurrently handled data-plane connections.
pub const MAX_CONCURRENT_CONNECTIONS: usize = 256;
/// Default per-source concurrent connection cap. Sources are IPv4 addresses or
/// IPv6 `/64` prefixes (so rotating within a `/64` cannot bypass the cap). The
/// default leaves at least half of the server's slots for other sources while
/// preventing a single source from exhausting all 256 slots.
pub const DEFAULT_MAX_CONNS_PER_SOURCE: usize = MAX_CONCURRENT_CONNECTIONS / 2;
/// Default global cap on in-flight request/response payload bytes across all
/// data-plane connections handled by one server.
pub const DEFAULT_MAX_INFLIGHT_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

/// RAII reservation against the server-wide in-flight payload byte budget.
struct PayloadBudgetGuard {
    budget: Arc<AtomicUsize>,
    reserved: usize,
}

impl PayloadBudgetGuard {
    fn try_reserve(budget: &Arc<AtomicUsize>, bytes: usize) -> Option<Self> {
        let mut cur = budget.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > DEFAULT_MAX_INFLIGHT_PAYLOAD_BYTES {
                return None;
            }
            match budget.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return Some(Self {
                        budget: budget.clone(),
                        reserved: bytes,
                    })
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn shrink(&mut self, new_bytes: usize) {
        if new_bytes < self.reserved {
            let delta = self.reserved - new_bytes;
            self.budget.fetch_sub(delta, Ordering::AcqRel);
            self.reserved = new_bytes;
        }
    }
}

impl Drop for PayloadBudgetGuard {
    fn drop(&mut self) {
        if self.reserved > 0 {
            self.budget.fetch_sub(self.reserved, Ordering::AcqRel);
        }
    }
}

fn current_time_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

/// Validate a wire mutation HLC: structurally valid AND not unreasonably far
/// in the future relative to the server wall clock.
fn valid_wire_mutation_hlc(hlc_ts: u64) -> bool {
    if !valid_mutation_hlc(hlc_ts) {
        return false;
    }
    hlc_ts <= current_time_ns().saturating_add(MAX_HLC_FUTURE_SKEW_NS)
}

/// Bucket a peer address for per-source connection accounting. IPv6 peers are
/// grouped by their high 64 bits (`/64` prefix) so address rotation within a
/// routed `/64` shares one budget.
fn connection_bucket(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) => IpAddr::V4(v4),
        IpAddr::V6(v6) => {
            // IPv4-mapped IPv6 peers (e.g. from dual-stack sockets) must share
            // the bucket of their IPv4 address, not collapse into ::/64.
            if let Some(v4) = v6.to_ipv4_mapped() {
                return IpAddr::V4(v4);
            }
            let s = v6.segments();
            IpAddr::V6(Ipv6Addr::new(s[0], s[1], s[2], s[3], 0, 0, 0, 0))
        }
    }
}

/// Read payload incrementally in bounded chunks so a forged 64 MiB header
/// cannot force a multi-megabyte allocation before bytes actually arrive.
const FRAME_READ_CHUNK: usize = 64 * 1024;

/// Hard overall deadline for a single frame (header + payload). Once the first
/// header byte arrives, the whole frame must complete within this window.
pub const FRAME_TIMEOUT: Duration = Duration::from_secs(3);

/// Short deadline for a fresh connection to deliver its first complete frame
/// header before being closed, independent of the longer idle timeout.
pub const PRE_HEADER_TIMEOUT: Duration = Duration::from_secs(3);

/// Default idle timeout for data-plane connections.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
// Keep socket poll slices short so shutdown/idle checks stay responsive.
const SOCKET_POLL_TIMEOUT: Duration = Duration::from_millis(250);

pub struct DataServer {
    pub local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
    pub total_requests: Arc<AtomicU64>,
    /// High-water mark of the per-connection receive payload buffer capacity.
    pub peak_rx_payload_bytes: Arc<AtomicUsize>,
    /// Shared in-flight payload byte budget across all data connections.
    pub payload_budget: Arc<AtomicUsize>,
}

impl DataServer {
    /// Start the server with explicit idle-timeout, total connection cap, and
    /// per-source (IPv4 address or IPv6 `/64`) connection cap.
    pub fn start_with_limits(
        bind_addr: SocketAddr,
        storage: Arc<StorageEngine>,
        node_id: u32,
        idle_timeout: Duration,
        max_connections: usize,
        max_conns_per_source: usize,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        let per_source_limit = max_conns_per_source.min(max_connections.max(1)).max(1);
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let total_requests = Arc::new(AtomicU64::new(0));
        let peak_rx_payload_bytes = Arc::new(AtomicUsize::new(0));
        let payload_budget = Arc::new(AtomicUsize::new(0));
        let active_connections = Arc::new(AtomicUsize::new(0));
        let per_ip_counts: Arc<Mutex<HashMap<IpAddr, usize>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let stop = shutdown.clone();
        let reqs = total_requests.clone();
        let peak_rx = peak_rx_payload_bytes.clone();
        let budget = payload_budget.clone();
        let active = active_connections.clone();
        let per_ip = per_ip_counts.clone();

        let accept_thread = thread::Builder::new()
            .name(format!("dkv-data-accept-{}", node_id))
            .spawn(move || {
                let listener_fd = listener.as_raw_fd();
                let mut handles: Vec<JoinHandle<()>> = Vec::new();
                while !stop.load(Ordering::Relaxed) {
                    // Reap finished connection threads so tracking stays bounded.
                    let mut i = 0;
                    while i < handles.len() {
                        if handles[i].is_finished() {
                            let h = handles.swap_remove(i);
                            let _ = h.join();
                        } else {
                            i += 1;
                        }
                    }
                    match listener.accept() {
                        Ok((stream, peer)) => {
                            let peer_ip = connection_bucket(peer.ip());
                            let reserved = {
                                let mut counts = per_ip.lock();
                                if counts.get(&peer_ip).copied().unwrap_or(0) >= per_source_limit {
                                    false
                                } else if active.fetch_add(1, Ordering::AcqRel) >= max_connections {
                                    active.fetch_sub(1, Ordering::AcqRel);
                                    false
                                } else {
                                    *counts.entry(peer_ip).or_insert(0) += 1;
                                    true
                                }
                            };
                            if !reserved {
                                drop(stream);
                                continue;
                            }
                            let poll = SOCKET_POLL_TIMEOUT
                                .min(idle_timeout.max(Duration::from_millis(10)));
                            configure_tcp_socket_with_poll(&stream, poll);
                            let st = storage.clone();
                            let stop_c = stop.clone();
                            let reqs_c = reqs.clone();
                            let active_c = active.clone();
                            let peak_c = peak_rx.clone();
                            let budget_c = budget.clone();
                            let per_ip_c = per_ip.clone();
                            let spawned = thread::Builder::new()
                                .name(format!("dkv-data-conn-{}", node_id))
                                .spawn(move || {
                                    struct ConnGuard {
                                        active: Arc<AtomicUsize>,
                                        per_ip: Arc<Mutex<HashMap<IpAddr, usize>>>,
                                        ip: IpAddr,
                                    }
                                    impl Drop for ConnGuard {
                                        fn drop(&mut self) {
                                            self.active.fetch_sub(1, Ordering::AcqRel);
                                            let mut counts = self.per_ip.lock();
                                            if let Some(count) = counts.get_mut(&self.ip) {
                                                *count = count.saturating_sub(1);
                                                if *count == 0 {
                                                    counts.remove(&self.ip);
                                                }
                                            }
                                        }
                                    }
                                    let _guard = ConnGuard {
                                        active: active_c,
                                        per_ip: per_ip_c,
                                        ip: peer_ip,
                                    };
                                    handle_connection(
                                        stream,
                                        st,
                                        stop_c,
                                        reqs_c,
                                        peak_c,
                                        budget_c,
                                        idle_timeout,
                                    );
                                });
                            match spawned {
                                Ok(h) => handles.push(h),
                                Err(_) => {
                                    active.fetch_sub(1, Ordering::AcqRel);
                                    let mut counts = per_ip.lock();
                                    if let Some(count) = counts.get_mut(&peer_ip) {
                                        *count = count.saturating_sub(1);
                                        if *count == 0 {
                                            counts.remove(&peer_ip);
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            let mut pfd = libc::pollfd {
                                fd: listener_fd,
                                events: libc::POLLIN,
                                revents: 0,
                            };
                            // Wake immediately on incoming connections (<10us) while staying
                            // responsive to shutdown without busy-sleeping every 2ms.
                            let _ = unsafe { libc::poll(&mut pfd, 1, 20) };
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            thread::sleep(Duration::from_millis(5));
                        }
                    }
                }
                // Shutdown: wait for all connection threads to observe the stop flag.
                for h in handles {
                    let _ = h.join();
                }
            })?;

        Ok(Self {
            local_addr,
            shutdown,
            accept_thread: Mutex::new(Some(accept_thread)),
            total_requests,
            peak_rx_payload_bytes,
            payload_budget,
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

fn configure_tcp_socket_with_poll(stream: &TcpStream, poll_timeout: Duration) {
    let _ = stream.set_nonblocking(false);
    tune_tcp_socket(stream, poll_timeout, Duration::from_secs(5));
}

fn handle_connection(
    mut stream: TcpStream,
    storage: Arc<StorageEngine>,
    shutdown: Arc<AtomicBool>,
    total_requests: Arc<AtomicU64>,
    peak_rx_payload_bytes: Arc<AtomicUsize>,
    payload_budget: Arc<AtomicUsize>,
    idle_timeout: Duration,
) {
    let mut hdr_buf = [0u8; DATA_HEADER_LEN];
    const RETAINED_BYTES: usize = 262_144;
    let mut rx_payload = Vec::new();
    let mut tx_payload = Vec::new();
    let mut last_activity = Instant::now();
    // Bound fresh connections that never deliver a complete header so idle
    // sockets cannot hold a per-IP/global slot for the long idle timeout.
    let pre_header_deadline = Instant::now() + idle_timeout.min(PRE_HEADER_TIMEOUT);
    let mut seen_first_header = false;

    while !shutdown.load(Ordering::Relaxed) {
        // Read fixed 56-byte frame header with a deadline once bytes start arriving.
        let frame_deadline = match read_frame_header(&mut stream, &mut hdr_buf, &shutdown) {
            Ok(Some(deadline)) => {
                seen_first_header = true;
                deadline
            }
            Ok(None) => {
                // No bytes arrived during this poll slice. A fresh connection
                // gets a short pre-header deadline; established connections
                // use the configured idle timeout.
                if !seen_first_header {
                    if Instant::now() >= pre_header_deadline {
                        break;
                    }
                } else if last_activity.elapsed() >= idle_timeout {
                    break;
                }
                continue;
            }
            Err(_) => break, // peer closed, timed out, or error
        };

        let req = match DataFrameHeader::from_bytes(&hdr_buf) {
            Ok(h) => h,
            Err(_) => break,
        };
        let op = match DataOp::from_u8(req.opcode) {
            Some(o) => o,
            None => break,
        };

        let plen = req.payload_len as usize;
        let prefix_cap = MAX_PREFIX_RESOLVE_KEYS
            .saturating_mul(16)
            .min(MAX_PREFIX_RESOLVE_BYTES);
        let limit = match op {
            DataOp::Put => storage.slab.config.max_payload_len.min(MAX_DP_PAYLOAD),
            DataOp::PrefixResolve => prefix_cap,
            _ => 0,
        };
        let bad_prefix = op == DataOp::PrefixResolve
            && (!plen.is_multiple_of(16) || plen / 16 > MAX_PREFIX_RESOLVE_KEYS);
        if plen > limit || bad_prefix {
            let mut resp = DataFrameHeader::new(op, req.req_id, req.key(), 0, 0, 0);
            resp.status = DataStatus::BadRequest as u16;
            let _ = write_all_deadline(
                &mut stream,
                &resp.to_bytes(),
                Instant::now() + FRAME_TIMEOUT,
                &shutdown,
            );
            // Half-close before closing so the client can read BadRequest
            // instead of seeing an RST caused by closing with unread body
            // bytes, then drain the announced body within the frame deadline.
            let _ = stream.shutdown(Shutdown::Write);
            let mut remaining = plen;
            while remaining > 0 {
                let chunk = remaining.min(hdr_buf.len());
                if read_exact_deadline(
                    &mut stream,
                    &mut hdr_buf[..chunk],
                    &shutdown,
                    frame_deadline,
                )
                .is_err()
                {
                    break;
                }
                remaining -= chunk;
            }
            break;
        }
        // Reserve the announced body bytes before buffering them. On budget
        // exhaustion, fail closed with StorageErr without reading the body
        // into memory, then close the connection.
        let _payload_guard = if plen > 0 {
            match PayloadBudgetGuard::try_reserve(&payload_budget, plen) {
                Some(guard) => Some(guard),
                None => {
                    let mut drain = [0u8; 4096];
                    let mut remaining = plen;
                    while remaining > 0 {
                        let chunk = remaining.min(drain.len());
                        if read_exact_deadline(
                            &mut stream,
                            &mut drain[..chunk],
                            &shutdown,
                            frame_deadline,
                        )
                        .is_err()
                        {
                            break;
                        }
                        remaining -= chunk;
                    }
                    let mut resp = DataFrameHeader::new(op, req.req_id, req.key(), 0, 0, 0);
                    resp.status = DataStatus::StorageErr as u16;
                    let _ = write_all_deadline(
                        &mut stream,
                        &resp.to_bytes(),
                        Instant::now() + FRAME_TIMEOUT,
                        &shutdown,
                    );
                    break;
                }
            }
        } else {
            None
        };
        if plen > 0 {
            rx_payload.clear();
            let mut received = 0usize;
            let mut failed = false;
            while received < plen {
                let chunk = (plen - received).min(FRAME_READ_CHUNK);
                let start = rx_payload.len();
                rx_payload.resize(start + chunk, 0);
                peak_rx_payload_bytes.fetch_max(rx_payload.capacity(), Ordering::Relaxed);
                if read_exact_deadline(
                    &mut stream,
                    &mut rx_payload[start..start + chunk],
                    &shutdown,
                    frame_deadline,
                )
                .is_err()
                {
                    failed = true;
                    break;
                }
                received += chunk;
            }
            if failed {
                break;
            }
        }

        total_requests.fetch_add(1, Ordering::Relaxed);
        let key = req.key();
        let resp_deadline = Instant::now() + FRAME_TIMEOUT;

        match op {
            DataOp::Put => {
                // Always verify the wire CRC32C, including a forged zero on a
                // non-empty body. Empty payloads legitimately hash to 0.
                let exp_crc = Some(req.payload_crc32c);
                let mut resp = DataFrameHeader::new(DataOp::Put, req.req_id, key, 0, 0, req.hlc_ts);
                if !valid_wire_mutation_hlc(req.hlc_ts) {
                    resp.status = DataStatus::BadRequest as u16;
                } else {
                    match storage.put(key, &rx_payload[..plen], exp_crc, req.hlc_ts) {
                        Ok(pr) if pr.applied => {
                            resp.status = DataStatus::Ok as u16;
                            resp.payload_crc32c = pr.payload_crc32c;
                            resp.slot_idx = pr.slot_idx;
                            resp.slot_gen_lo = (pr.slot_gen & 0xFFFF_FFFF) as u32;
                        }
                        Ok(_) => {
                            resp.status = DataStatus::Stale as u16;
                            // Report the target's exact per-key authoritative
                            // conflict HLC ONLY when it is >= attempted HLC;
                            // 0 means floor-only rejection or retained state
                            // older than the attempted write (e.g. pruned
                            // tombstone superseded by a higher global floor).
                            // This lets quorum read-repair skip best-effort
                            // rejections without failing an established read,
                            // while still failing closed on genuine per-key
                            // conflicts/tombstones.
                            resp.hlc_ts = storage.put_rejection_hlc(key, req.hlc_ts);
                        }
                        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                            resp.status = DataStatus::CrcMismatch as u16;
                        }
                        Err(_) => {
                            resp.status = DataStatus::StorageErr as u16;
                        }
                    }
                }
                if write_all_deadline(&mut stream, &resp.to_bytes(), resp_deadline, &shutdown)
                    .is_err()
                {
                    break;
                }
            }

            DataOp::Get => {
                tx_payload.clear();
                let mut resp = DataFrameHeader::new(DataOp::Get, req.req_id, key, 0, 0, 0);
                let get_cap = storage.slab.config.max_payload_len.min(MAX_DP_PAYLOAD);
                match PayloadBudgetGuard::try_reserve(&payload_budget, get_cap) {
                    None => {
                        resp.status = DataStatus::StorageErr as u16;
                        if write_all_deadline(
                            &mut stream,
                            &resp.to_bytes(),
                            resp_deadline,
                            &shutdown,
                        )
                        .is_err()
                        {
                            break;
                        }
                    }
                    Some(mut guard) => match storage.get(key, &mut tx_payload) {
                        Ok(Some(gr)) if gr.len <= MAX_DP_PAYLOAD => {
                            guard.shrink(gr.len);
                            resp.status = DataStatus::Ok as u16;
                            resp.payload_len = gr.len as u32;
                            resp.payload_crc32c = gr.crc32c;
                            resp.hlc_ts = gr.hlc_ts;
                            resp.slot_idx = gr.slot_idx;
                            resp.slot_gen_lo = (gr.slot_gen & 0xFFFF_FFFF) as u32;
                            let hb = resp.to_bytes();
                            if write_vectored_all_deadline(
                                &mut stream,
                                &hb,
                                &tx_payload[..gr.len],
                                resp_deadline,
                                &shutdown,
                            )
                            .is_err()
                            {
                                break;
                            }
                        }
                        Ok(None) => {
                            resp.status = DataStatus::NotFound as u16;
                            // Report ONLY the exact per-key tombstone (0 if none).
                            // Never leak the global GC floor as a per-key tombstone.
                            resp.hlc_ts = storage.exact_tombstone_hlc(key);
                            if write_all_deadline(
                                &mut stream,
                                &resp.to_bytes(),
                                resp_deadline,
                                &shutdown,
                            )
                            .is_err()
                            {
                                break;
                            }
                        }
                        Ok(Some(_)) | Err(_) => {
                            resp.status = DataStatus::StorageErr as u16;
                            if write_all_deadline(
                                &mut stream,
                                &resp.to_bytes(),
                                resp_deadline,
                                &shutdown,
                            )
                            .is_err()
                            {
                                break;
                            }
                        }
                    },
                }
            }

            DataOp::PrefixResolve => {
                // Request payload contains N packed 16-byte BlockKeys.
                // Response payload contains N packed 12-byte descriptors: (found: u32, slot_idx: u32, len: u32)
                let count = plen / 16;
                tx_payload.clear();
                tx_payload.reserve(count * 12);
                let mut aborted = false;
                for i in 0..count {
                    if shutdown.load(Ordering::Relaxed) {
                        aborted = true;
                        break;
                    }
                    let off = i * 16;
                    let k = BlockKey::from_le_bytes(rx_payload[off..off + 16].try_into().unwrap());
                    // Resolve hints from L1 without promoting cold L2 NVMe /
                    // in-flight spill blocks into L1. Keys present there still
                    // report a hit with a sentinel slot hint (no RDMA slot).
                    let resolved = storage
                        .slab
                        .lookup_hint(k)
                        .map(|(sidx, _sgen, len)| (sidx, len))
                        .or_else(|| {
                            storage
                                .contains_in_l2_or_inflight(k)
                                .then_some((u32::MAX, 0))
                        });
                    if let Some((sidx, len)) = resolved {
                        tx_payload.extend_from_slice(&1u32.to_le_bytes());
                        tx_payload.extend_from_slice(&sidx.to_le_bytes());
                        tx_payload.extend_from_slice(&len.to_le_bytes());
                    } else {
                        tx_payload.extend_from_slice(&0u32.to_le_bytes());
                        tx_payload.extend_from_slice(&u32::MAX.to_le_bytes());
                        tx_payload.extend_from_slice(&0u32.to_le_bytes());
                    }
                }
                if aborted {
                    break;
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
                if write_vectored_all_deadline(
                    &mut stream,
                    &hb,
                    &tx_payload,
                    resp_deadline,
                    &shutdown,
                )
                .is_err()
                {
                    break;
                }
            }

            DataOp::Delete => {
                let mut resp = DataFrameHeader::new(DataOp::Delete, req.req_id, key, 0, 0, 0);
                if !valid_wire_mutation_hlc(req.hlc_ts) {
                    resp.status = DataStatus::BadRequest as u16;
                } else {
                    resp.status = match storage.delete(key, req.hlc_ts) {
                        Ok(true) => DataStatus::Ok as u16,
                        Ok(false) => DataStatus::NotFound as u16,
                        Err(_) => DataStatus::StorageErr as u16,
                    };
                    resp.hlc_ts = storage.exact_tombstone_hlc(key);
                }
                if write_all_deadline(&mut stream, &resp.to_bytes(), resp_deadline, &shutdown)
                    .is_err()
                {
                    break;
                }
            }

            DataOp::Ping => {
                let mut resp = DataFrameHeader::new(DataOp::Ping, req.req_id, key, 0, 0, 0);
                resp.status = DataStatus::Ok as u16;
                if write_all_deadline(&mut stream, &resp.to_bytes(), resp_deadline, &shutdown)
                    .is_err()
                {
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
        last_activity = Instant::now();
    }
}

/// Read a fixed frame header. Returns `Ok(None)` when the connection is idle
/// (no bytes arrived before the socket poll timeout), `Ok(Some(deadline))` when
/// a complete header arrived (with the shared frame deadline), or an error for
/// EOF/timeout/shutdown. A partial trickled header is bounded by the deadline.
fn read_frame_header(
    stream: &mut TcpStream,
    buf: &mut [u8],
    shutdown: &AtomicBool,
) -> io::Result<Option<Instant>> {
    let mut read = 0usize;
    let mut deadline: Option<Instant> = None;
    while read < buf.len() {
        if shutdown.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "shutting down"));
        }
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "frame header deadline exceeded",
                ));
            }
        }
        match stream.read(&mut buf[read..]) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof")),
            Ok(n) => {
                read += n;
                if deadline.is_none() {
                    deadline = Some(Instant::now() + FRAME_TIMEOUT);
                }
            }
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                if read == 0 {
                    return Ok(None);
                }
                // Partial header: keep waiting until the hard deadline.
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(Some(
        deadline.unwrap_or_else(|| Instant::now() + FRAME_TIMEOUT),
    ))
}

/// Read exactly `buf.len()` bytes while enforcing a hard overall deadline and
/// honoring shutdown so slowloris trickle clients cannot hold workers forever.
fn read_exact_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    shutdown: &AtomicBool,
    deadline: Instant,
) -> io::Result<()> {
    let mut read = 0usize;
    while read < buf.len() {
        if shutdown.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "shutting down"));
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "frame deadline exceeded",
            ));
        }
        match stream.read(&mut buf[read..]) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof")),
            Ok(n) => read += n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                // Re-check the deadline and shutdown flag on the next iteration.
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn remaining_write_budget(deadline: Instant) -> io::Result<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "response write deadline exceeded",
        ))
    } else {
        Ok(remaining)
    }
}

/// Write `buf` while re-arming the socket write timeout with the remaining
/// absolute deadline and honoring shutdown before every syscall chunk.
fn write_all_deadline(
    stream: &mut TcpStream,
    buf: &[u8],
    deadline: Instant,
    shutdown: &AtomicBool,
) -> io::Result<()> {
    let mut off = 0usize;
    while off < buf.len() {
        if shutdown.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "shutting down"));
        }
        let _ = stream.set_write_timeout(Some(remaining_write_budget(deadline)?));
        match stream.write(&buf[off..]) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "write zero")),
            Ok(n) => off += n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut =>
            {
                // Re-check the absolute deadline and shutdown flag.
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Vectored header+payload write bounded by one absolute wall-clock deadline.
fn write_vectored_all_deadline(
    stream: &mut TcpStream,
    hdr: &[u8],
    payload: &[u8],
    deadline: Instant,
    shutdown: &AtomicBool,
) -> io::Result<()> {
    let mut h_off = 0usize;
    let mut p_off = 0usize;
    while h_off < hdr.len() || p_off < payload.len() {
        if shutdown.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "shutting down"));
        }
        let _ = stream.set_write_timeout(Some(remaining_write_budget(deadline)?));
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
        let n = match stream.write_vectored(&slices[..count]) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "write zero")),
            Ok(n) => n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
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

    #[test]
    fn oversized_put_with_body_reads_bad_request_without_reset() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let mut client = TcpStream::connect(node.data_server.local_addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let payload = vec![0x5Au8; 32 * 1024];
        let hdr = DataFrameHeader::new(
            DataOp::Put,
            1,
            BlockKey::from_bytes(90, b"oversized-body"),
            payload.len() as u32,
            directkv_sys::crc32c_hw(&payload),
            10,
        );
        let hb = hdr.to_bytes();
        directkv_core::protocol::write_vectored_all(&mut client, &hb, &payload)
            .expect("server must drain oversized body instead of resetting");
        let mut reply = [0u8; DATA_HEADER_LEN];
        client
            .read_exact(&mut reply)
            .expect("BadRequest header must be readable");
        assert_eq!(
            DataFrameHeader::from_bytes(&reply).unwrap().status,
            DataStatus::BadRequest as u16
        );
    }

    #[test]
    fn slowloris_payload_trickle_times_out_without_allocating_64mib() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let mut client = TcpStream::connect(node.data_server.local_addr).unwrap();
        client
            .set_read_timeout(Some(FRAME_TIMEOUT + Duration::from_secs(3)))
            .unwrap();

        // PrefixResolve frames are capped at MAX_PREFIX_RESOLVE_KEYS * 16 (1 MiB).
        let max_prefix = MAX_PREFIX_RESOLVE_KEYS
            .saturating_mul(16)
            .min(MAX_PREFIX_RESOLVE_BYTES);
        let hdr = DataFrameHeader::new(
            DataOp::PrefixResolve,
            1,
            BlockKey::ZERO,
            max_prefix as u32,
            0,
            0,
        );
        client.write_all(&hdr.to_bytes()).unwrap();

        // Trickle one byte every 100 ms; the server must enforce its hard frame
        // deadline and must never size its receive buffer for the whole 64 MiB.
        let mut writer = client.try_clone().unwrap();
        let trickle_end = Instant::now() + FRAME_TIMEOUT + Duration::from_millis(800);
        let trickle = thread::spawn(move || {
            while Instant::now() < trickle_end {
                if writer.write_all(&[0u8]).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(100));
            }
        });

        let started = Instant::now();
        let mut buf = [0u8; 64];
        loop {
            match client.read(&mut buf) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(e) if e.kind() == io::ErrorKind::ConnectionReset => break,
                Err(e) => panic!("unexpected client read error: {e}"),
            }
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed <= FRAME_TIMEOUT + Duration::from_secs(2),
            "slowloris connection was not timed out promptly: {elapsed:?}"
        );
        assert!(
            elapsed >= FRAME_TIMEOUT / 2,
            "connection closed too early to prove the deadline: {elapsed:?}"
        );
        let peak = node
            .data_server
            .peak_rx_payload_bytes
            .load(Ordering::Relaxed);
        assert!(
            peak < 1024 * 1024,
            "slowloris header must not allocate 64 MiB; peak buffer = {peak} bytes"
        );
        trickle.join().unwrap();
    }

    fn send_put(addr: SocketAddr, key: BlockKey, hlc_ts: u64, payload: &[u8]) -> DataFrameHeader {
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let hdr = DataFrameHeader::new(
            DataOp::Put,
            1,
            key,
            payload.len() as u32,
            directkv_sys::crc32c_hw(payload),
            hlc_ts,
        );
        client.write_all(&hdr.to_bytes()).unwrap();
        client.write_all(payload).unwrap();
        let mut reply = [0u8; DATA_HEADER_LEN];
        client.read_exact(&mut reply).unwrap();
        DataFrameHeader::from_bytes(&reply).unwrap()
    }

    fn send_get(addr: SocketAddr, key: BlockKey) -> (DataFrameHeader, Vec<u8>) {
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let hdr = DataFrameHeader::new(DataOp::Get, 1, key, 0, 0, 0);
        client.write_all(&hdr.to_bytes()).unwrap();
        let mut reply = [0u8; DATA_HEADER_LEN];
        client.read_exact(&mut reply).unwrap();
        let resp = DataFrameHeader::from_bytes(&reply).unwrap();
        let mut body = vec![0u8; resp.payload_len as usize];
        if !body.is_empty() {
            client.read_exact(&mut body).unwrap();
        }
        (resp, body)
    }

    fn send_delete(addr: SocketAddr, key: BlockKey, hlc_ts: u64) -> DataFrameHeader {
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let hdr = DataFrameHeader::new(DataOp::Delete, 1, key, 0, 0, hlc_ts);
        client.write_all(&hdr.to_bytes()).unwrap();
        let mut reply = [0u8; DATA_HEADER_LEN];
        client.read_exact(&mut reply).unwrap();
        DataFrameHeader::from_bytes(&reply).unwrap()
    }

    #[test]
    fn poison_and_zero_hlc_mutations_return_bad_request() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;
        let key = BlockKey::from_bytes(78, b"server-hlc-sentinel");
        let payload = vec![0x5Au8; 128];

        for bad_hlc in [0u64, u64::MAX - 1, u64::MAX] {
            let put_reply = send_put(addr, key, bad_hlc, &payload);
            assert_eq!(
                DataStatus::from_u16(put_reply.status),
                DataStatus::BadRequest,
                "put hlc={bad_hlc} must be BadRequest"
            );
            let del_reply = send_delete(addr, key, bad_hlc);
            assert_eq!(
                DataStatus::from_u16(del_reply.status),
                DataStatus::BadRequest,
                "delete hlc={bad_hlc} must be BadRequest"
            );
        }
        let (resp, _) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::NotFound);
        // Valid mutation still succeeds afterwards.
        let ok = send_put(addr, key, 10, &payload);
        assert_eq!(DataStatus::from_u16(ok.status), DataStatus::Ok);
        let (resp, body) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::Ok);
        assert_eq!(body, payload);
        assert_eq!(resp.hlc_ts, 10);
    }

    #[test]
    fn stale_put_returns_explicit_stale_and_get_returns_tombstone_hlc() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;
        let key = BlockKey::from_bytes(77, b"server-stale-put");
        let high = 1u64 << 40;
        let high_payload = vec![0xA1u8; 128];
        let stale_payload = vec![0xB2u8; 128];
        assert!(
            node.storage
                .put(key, &high_payload, None, high)
                .unwrap()
                .applied
        );

        let reply = send_put(addr, key, high - 1, &stale_payload);
        assert_eq!(
            DataStatus::from_u16(reply.status),
            DataStatus::Stale,
            "stale put must report explicit Stale status, not Ok"
        );
        assert_eq!(
            reply.hlc_ts, high,
            "Stale response must report the target's exact per-key conflict HLC"
        );
        assert_eq!(reply.payload_len, 0);
        let (resp, body) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::Ok);
        assert_eq!(body, high_payload);
        assert_eq!(resp.hlc_ts, high);

        let delete_ts = high + 10;
        assert!(node.storage.delete(key, delete_ts).unwrap());
        let (resp, body) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::NotFound);
        assert!(body.is_empty());
        assert_eq!(
            resp.hlc_ts, delete_ts,
            "NotFound response must carry durable tombstone HLC"
        );
    }

    #[test]
    fn stale_put_rejected_only_by_unrelated_gc_floor_reports_zero_hlc() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;
        let unrelated = BlockKey::from_bytes(79, b"server-unrelated-floor");
        let absent = BlockKey::from_bytes(80, b"server-absent-key");
        assert!(
            node.storage
                .put(unrelated, &[0x11u8; 64], None, 150)
                .unwrap()
                .applied
        );
        assert!(node.storage.delete(unrelated, 200).unwrap());
        assert!(node.storage.gc_key_states_with_cap(0) >= 1);
        assert_eq!(node.storage.gc_floor_hlc(), 200);

        // Absent key rejected only by the global floor has no exact per-key
        // state or tombstone: Stale must carry hlc_ts == 0 so quorum repair
        // can treat it as a best-effort skip.
        let reply = send_put(addr, absent, 100, &[0x22u8; 64]);
        assert_eq!(DataStatus::from_u16(reply.status), DataStatus::Stale);
        assert_eq!(
            reply.hlc_ts, 0,
            "floor-only stale rejection must not report a synthetic per-key HLC"
        );

        // An absent key rejected by an exact retained tombstone reports that
        // tombstone HLC (genuine conflict).
        let tomb_key = BlockKey::from_bytes(81, b"server-tomb-key");
        assert!(!node.storage.delete(tomb_key, 300).unwrap());
        let reply = send_put(addr, tomb_key, 250, &[0x33u8; 64]);
        assert_eq!(DataStatus::from_u16(reply.status), DataStatus::Stale);
        assert_eq!(reply.hlc_ts, 300);
    }

    #[test]
    fn far_future_wire_hlc_mutations_are_rejected_as_bad_request() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;
        let key = BlockKey::from_bytes(82, b"server-future-hlc");
        let payload = vec![0x44u8; 128];

        // Structurally valid but far beyond wall-clock + allowed skew.
        for bad in [
            directkv_storage::MAX_VALID_HLC,
            current_time_ns() + MAX_HLC_FUTURE_SKEW_NS + 1_000_000_000,
        ] {
            let put_reply = send_put(addr, key, bad, &payload);
            assert_eq!(
                DataStatus::from_u16(put_reply.status),
                DataStatus::BadRequest,
                "put hlc={bad} far in the future must be BadRequest"
            );
            let del_reply = send_delete(addr, key, bad);
            assert_eq!(
                DataStatus::from_u16(del_reply.status),
                DataStatus::BadRequest,
                "delete hlc={bad} far in the future must be BadRequest"
            );
        }
        let (resp, _) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::NotFound);

        // A modest future skew within the configured window is accepted.
        let within_skew = current_time_ns() + MAX_HLC_FUTURE_SKEW_NS / 2;
        let ok = send_put(addr, key, within_skew, &payload);
        assert_eq!(DataStatus::from_u16(ok.status), DataStatus::Ok);
    }

    #[test]
    fn put_with_forged_zero_crc_on_non_empty_body_is_rejected() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;
        let key = BlockKey::from_bytes(83, b"server-forged-zero-crc");
        let payload = vec![0x5Au8; 128];

        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let hdr = DataFrameHeader::new(DataOp::Put, 1, key, payload.len() as u32, 0, 10);
        client.write_all(&hdr.to_bytes()).unwrap();
        client.write_all(&payload).unwrap();
        let mut reply = [0u8; DATA_HEADER_LEN];
        client.read_exact(&mut reply).unwrap();
        let resp = DataFrameHeader::from_bytes(&reply).unwrap();
        assert_eq!(
            DataStatus::from_u16(resp.status),
            DataStatus::CrcMismatch,
            "forged payload_crc32c=0 on non-empty body must be rejected"
        );
        let (resp, body) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::NotFound);
        assert!(body.is_empty());

        // Empty payload legitimately hashes to CRC32C 0 and must still pass.
        let ok = send_put(addr, key, 11, &[]);
        assert_eq!(DataStatus::from_u16(ok.status), DataStatus::Ok);
        assert_eq!(ok.payload_crc32c, 0);
        let (resp, body) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::Ok);
        assert_eq!(resp.payload_len, 0);
        assert!(body.is_empty());
    }

    #[test]
    fn prefix_resolve_over_key_or_payload_cap_is_rejected_early() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;

        for plen in [
            ((MAX_PREFIX_RESOLVE_KEYS as u32) + 1) * 16,
            MAX_PREFIX_RESOLVE_BYTES as u32 + 16,
            8u32, // not a whole number of 16-byte keys
        ] {
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let hdr = DataFrameHeader::new(DataOp::PrefixResolve, 7, BlockKey::ZERO, plen, 0, 0);
            client.write_all(&hdr.to_bytes()).unwrap();
            let mut reply = [0u8; DATA_HEADER_LEN];
            client.read_exact(&mut reply).unwrap();
            let resp = DataFrameHeader::from_bytes(&reply).unwrap();
            assert_eq!(
                DataStatus::from_u16(resp.status),
                DataStatus::BadRequest,
                "plen={plen} must be rejected before reading body"
            );
            assert_eq!(resp.payload_len, 0);
        }
    }

    #[test]
    fn idle_data_plane_connections_are_reclaimed_and_new_requests_succeed() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        cfg.data_idle_timeout = Duration::from_millis(150);
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;

        // Open several idle connections that send no bytes.
        let mut idle = Vec::new();
        for _ in 0..8 {
            let s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            idle.push(s);
        }
        let started = Instant::now();
        for mut s in idle {
            let mut buf = [0u8; 16];
            loop {
                match s.read(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => continue,
                    Err(e)
                        if e.kind() == io::ErrorKind::ConnectionReset
                            || e.kind() == io::ErrorKind::BrokenPipe =>
                    {
                        break
                    }
                    Err(e) => panic!("idle connection was not closed: {e}"),
                }
            }
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(100),
            "idle connections closed too early: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "idle connections were not reclaimed promptly: {elapsed:?}"
        );

        // A fresh connection must still be accepted and served.
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let hdr = DataFrameHeader::new(DataOp::Ping, 7, BlockKey::ZERO, 0, 0, 0);
        client.write_all(&hdr.to_bytes()).unwrap();
        let mut reply = [0u8; DATA_HEADER_LEN];
        client.read_exact(&mut reply).unwrap();
        let resp = DataFrameHeader::from_bytes(&reply).unwrap();
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::Ok);
    }

    #[test]
    fn fresh_idle_connection_closes_at_short_pre_header_deadline() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        cfg.data_idle_timeout = Duration::from_secs(30);
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;

        let mut idle = TcpStream::connect(addr).unwrap();
        idle.set_read_timeout(Some(PRE_HEADER_TIMEOUT + Duration::from_secs(2)))
            .unwrap();
        let started = Instant::now();
        let mut buf = [0u8; 16];
        loop {
            match idle.read(&mut buf) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(e)
                    if e.kind() == io::ErrorKind::ConnectionReset
                        || e.kind() == io::ErrorKind::BrokenPipe =>
                {
                    break
                }
                Err(e) => panic!("idle pre-header connection was not closed: {e}"),
            }
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed >= PRE_HEADER_TIMEOUT - Duration::from_millis(700),
            "fresh connection closed before pre-header deadline: {elapsed:?}"
        );
        assert!(
            elapsed < PRE_HEADER_TIMEOUT + Duration::from_secs(2),
            "fresh idle connection was not closed at short pre-header deadline: {elapsed:?}"
        );
    }

    #[test]
    fn exhausted_payload_budget_fails_closed_and_releases_on_drop() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;
        let key = BlockKey::from_bytes(84, b"server-budget");

        let budget = Arc::new(AtomicUsize::new(0));
        let full = PayloadBudgetGuard::try_reserve(&budget, DEFAULT_MAX_INFLIGHT_PAYLOAD_BYTES)
            .expect("full budget reserves once");
        assert!(PayloadBudgetGuard::try_reserve(&budget, 1).is_none());
        drop(full);
        assert_eq!(budget.load(Ordering::Acquire), 0);
        let small = PayloadBudgetGuard::try_reserve(&budget, 7).unwrap();
        assert_eq!(budget.load(Ordering::Acquire), 7);
        drop(small);
        assert_eq!(budget.load(Ordering::Acquire), 0);

        // Exhaust the server's shared budget: Put and Get fail closed.
        node.data_server
            .payload_budget
            .store(DEFAULT_MAX_INFLIGHT_PAYLOAD_BYTES, Ordering::SeqCst);
        let payload = vec![0x5Au8; 128];
        assert_eq!(
            DataStatus::from_u16(send_put(addr, key, 10, &payload).status),
            DataStatus::StorageErr
        );
        let (resp, body) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::StorageErr);
        assert!(body.is_empty());

        // Releasing the budget allows normal requests and reservations drain.
        node.data_server
            .payload_budget
            .store(0, Ordering::SeqCst);
        let ok = send_put(addr, key, 10, &payload);
        assert_eq!(DataStatus::from_u16(ok.status), DataStatus::Ok);
        let deadline = Instant::now() + Duration::from_secs(2);
        while node.data_server.payload_budget.load(Ordering::Acquire) != 0 {
            assert!(Instant::now() < deadline, "payload budget leaked after put");
            thread::sleep(Duration::from_millis(5));
        }
        let (resp, body) = send_get(addr, key);
        assert_eq!(DataStatus::from_u16(resp.status), DataStatus::Ok);
        assert_eq!(body, payload);
        let deadline = Instant::now() + Duration::from_secs(2);
        while node.data_server.payload_budget.load(Ordering::Acquire) != 0 {
            assert!(Instant::now() < deadline, "payload budget leaked after get");
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn ipv6_peers_in_same_64_share_one_connection_bucket() {
        let a: IpAddr = "2001:db8:1:2:aaaa::1".parse().unwrap();
        let b: IpAddr = "2001:db8:1:2:bbbb:ffff:1:2".parse().unwrap();
        let c: IpAddr = "2001:db8:1:3::1".parse().unwrap();
        assert_eq!(connection_bucket(a), connection_bucket(b));
        assert_ne!(connection_bucket(a), connection_bucket(c));

        let v4: IpAddr = "192.0.2.10".parse().unwrap();
        assert_eq!(connection_bucket(v4), v4);
        assert_eq!(
            connection_bucket(a),
            "2001:db8:1:2::".parse::<IpAddr>().unwrap()
        );
    }

    #[test]
    fn ipv4_mapped_ipv6_peers_bucket_by_embedded_ipv4() {
        let mapped: IpAddr = "::ffff:192.0.2.10".parse().unwrap();
        let other: IpAddr = "::ffff:192.0.2.11".parse().unwrap();
        assert_eq!(
            connection_bucket(mapped),
            IpAddr::V4("192.0.2.10".parse().unwrap())
        );
        assert_ne!(connection_bucket(mapped), connection_bucket(other));
        assert_eq!(
            connection_bucket(mapped),
            connection_bucket("192.0.2.10".parse().unwrap())
        );
    }

    #[test]
    fn per_source_connection_cap_prevents_idle_socket_starvation() {
        let mut cfg = NodeConfig::local_default(1, 8, 4096);
        cfg.enable_shm_rdma = false;
        cfg.try_mlock = false;
        cfg.data_idle_timeout = Duration::from_secs(1);
        cfg.max_conns_per_source = 8;
        let cap = cfg.max_conns_per_source;
        let node = DirectKvNode::start(cfg).unwrap();
        let addr = node.data_server.local_addr;

        // Fill one peer source's connection budget with idle sockets.
        let mut idle = Vec::new();
        for _ in 0..cap {
            idle.push(TcpStream::connect(addr).unwrap());
        }
        thread::sleep(Duration::from_millis(250));

        // The next connection from the same IP is accepted then dropped
        // immediately instead of consuming a worker slot.
        let mut extra = TcpStream::connect(addr).unwrap();
        extra
            .set_read_timeout(Some(Duration::from_millis(800)))
            .unwrap();
        let ping = DataFrameHeader::new(DataOp::Ping, 1, BlockKey::ZERO, 0, 0, 0);
        let _ = extra.write_all(&ping.to_bytes());
        let mut reply = [0u8; DATA_HEADER_LEN];
        let rejected_promptly = match extra.read(&mut reply) {
            Ok(0) => true,
            Err(e)
                if e.kind() == io::ErrorKind::ConnectionReset
                    || e.kind() == io::ErrorKind::BrokenPipe =>
            {
                true
            }
            Ok(n) => panic!("over-cap connection was served ({n} bytes)"),
            Err(e) => panic!("unexpected over-cap connection error: {e}"),
        };
        assert!(
            rejected_promptly,
            "over-per-IP-cap connection must be closed promptly"
        );

        // Once the idle sockets time out, fresh connections succeed again.
        drop(idle);
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            if let Ok(mut client) = TcpStream::connect(addr) {
                client
                    .set_read_timeout(Some(Duration::from_millis(500)))
                    .unwrap();
                if client.write_all(&ping.to_bytes()).is_ok() {
                    let mut hdr = [0u8; DATA_HEADER_LEN];
                    if client.read_exact(&mut hdr).is_ok() {
                        let resp = DataFrameHeader::from_bytes(&hdr).unwrap();
                        if DataStatus::from_u16(resp.status) == DataStatus::Ok {
                            break;
                        }
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "server never recovered after idle sockets timed out"
            );
            thread::sleep(Duration::from_millis(50));
        }
    }
}
