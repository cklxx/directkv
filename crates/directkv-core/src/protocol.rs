//! Separated Control-Plane (SWIM Gossip + MR Exchange) and Data-Plane Binary Wire Protocol.

use std::io::{self, IoSlice, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::io::AsRawFd;
use std::time::Duration;

use crate::key::BlockKey;

/// Maximum TCP data-plane body, independent of a node's local slab geometry.
pub const MAX_DP_PAYLOAD: usize = 64 * 1024 * 1024;

/// Maximum future clock skew accepted for inbound wire `Put`/`Delete` HLCs
/// relative to a server's wall clock (5 minutes).
pub const MAX_HLC_FUTURE_SKEW_NS: u64 = 300 * 1_000_000_000;

/// Maximum future skew clients accept for observed/validated wire HLCs.
/// Strictly below `MAX_HLC_FUTURE_SKEW_NS` to leave a clock-drift and latency
/// margin below the server's own future-skew acceptance boundary.
pub const MAX_HLC_OBSERVE_SKEW_NS: u64 = 270 * 1_000_000_000;

/// Hard cap on PrefixResolve request payload bytes (returned early as BadRequest).
pub const MAX_PREFIX_RESOLVE_BYTES: usize = 4 * 1024 * 1024;

/// Hard cap on the number of BlockKeys in one PrefixResolve request.
pub const MAX_PREFIX_RESOLVE_KEYS: usize = 64 * 1024;

pub const DATA_MAGIC: u32 = 0x444B_5644; // "DKVD"
pub const CTRL_MAGIC: u32 = 0x444B_5643; // "DKVC"

/// Minimum wire size of an encoded `NodeDescriptor` (IPv4 addresses, empty shm_name):
/// node_id(4) + arena_id(8) + incarnation(8) + status(1) + control_addr(7) +
/// data_addr(7) + numa_node(4) + rkey(4) + arena_len(8) + num_slots(4) +
/// slot_stride(4) + shm_len(2) = 61 bytes.
pub const MIN_DESCRIPTOR_LEN: usize = 61;

/// Hard cap on the number of descriptors carried in a single control message.
pub const MAX_CONTROL_MEMBERS: usize = 512;

/// Hard cap on `NodeDescriptor::shm_name` bytes. Bounds descriptor size so a
/// single oversized entry can never consume a control datagram's member budget.
pub const MAX_SHM_NAME_LEN: usize = 255;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeStatus {
    Alive = 1,
    Suspect = 2,
    Dead = 3,
}

impl NodeStatus {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Alive,
            2 => Self::Suspect,
            _ => Self::Dead,
        }
    }
}

/// Complete Control-Plane descriptor of a storage node, disseminated via SWIM Gossip.
/// Includes BOTH network endpoints AND RDMA/SHM Memory Region descriptors (`rkey`, `shm_name`,
/// geometry) so clients perform 1-hop one-sided RDMA reads with zero extra metadata hops!
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeDescriptor {
    pub node_id: u32,
    pub arena_id: u64,
    pub incarnation: u64,
    pub status: NodeStatus,
    pub control_addr: SocketAddr,
    pub data_addr: SocketAddr,
    pub numa_node: i32,
    pub rkey: u32,
    pub arena_len: u64,
    pub num_slots: u32,
    pub slot_stride: u32,
    pub shm_name: String,
}

impl NodeDescriptor {
    /// Exact encoded wire length of this descriptor.
    pub fn encoded_len(&self) -> usize {
        let addr_len = |a: SocketAddr| match a {
            SocketAddr::V4(_) => 7,
            SocketAddr::V6(_) => 19,
        };
        4 + 8
            + 8
            + 1
            + addr_len(self.control_addr)
            + addr_len(self.data_addr)
            + 4
            + 4
            + 8
            + 4
            + 4
            + 2
            + self.shm_name.len()
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.node_id.to_le_bytes());
        out.extend_from_slice(&self.arena_id.to_le_bytes());
        out.extend_from_slice(&self.incarnation.to_le_bytes());
        out.push(self.status as u8);
        encode_addr(self.control_addr, out);
        encode_addr(self.data_addr, out);
        out.extend_from_slice(&self.numa_node.to_le_bytes());
        out.extend_from_slice(&self.rkey.to_le_bytes());
        out.extend_from_slice(&self.arena_len.to_le_bytes());
        out.extend_from_slice(&self.num_slots.to_le_bytes());
        out.extend_from_slice(&self.slot_stride.to_le_bytes());
        let sb = self.shm_name.as_bytes();
        out.extend_from_slice(&(sb.len() as u16).to_le_bytes());
        out.extend_from_slice(sb);
    }

    pub fn decode(buf: &[u8], pos: &mut usize) -> io::Result<Self> {
        let node_id = read_u32(buf, pos)?;
        let arena_id = read_u64(buf, pos)?;
        let incarnation = read_u64(buf, pos)?;
        let status = NodeStatus::from_u8(read_u8(buf, pos)?);
        let control_addr = decode_addr(buf, pos)?;
        let data_addr = decode_addr(buf, pos)?;
        let numa_node = read_i32(buf, pos)?;
        let rkey = read_u32(buf, pos)?;
        let arena_len = read_u64(buf, pos)?;
        let num_slots = read_u32(buf, pos)?;
        let slot_stride = read_u32(buf, pos)?;
        let slen = read_u16(buf, pos)? as usize;
        if slen > MAX_SHM_NAME_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "descriptor shm_name exceeds maximum length",
            ));
        }
        if *pos + slen > buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "shm_name truncated",
            ));
        }
        let shm_name = String::from_utf8_lossy(&buf[*pos..*pos + slen]).into_owned();
        *pos += slen;
        Ok(Self {
            node_id,
            arena_id,
            incarnation,
            status,
            control_addr,
            data_addr,
            numa_node,
            rkey,
            arena_len,
            num_slots,
            slot_stride,
            shm_name,
        })
    }
}

/// Decentralized SWIM Control-Plane UDP messages (completely isolated from Data Plane!).
#[derive(Debug, Clone)]
pub enum ControlMsg {
    Ping {
        from_id: u32,
        seq: u64,
        epoch: u64,
        sender_desc: NodeDescriptor,
    },
    Ack {
        from_id: u32,
        seq: u64,
        epoch: u64,
        members: Vec<NodeDescriptor>,
    },
    PingReq {
        from_id: u32,
        seq: u64,
        target_ctrl_addr: SocketAddr,
    },
    SnapshotReq {
        seq: u64,
    },
    SnapshotResp {
        seq: u64,
        epoch: u64,
        members: Vec<NodeDescriptor>,
    },
}

impl ControlMsg {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&CTRL_MAGIC.to_le_bytes());
        match self {
            ControlMsg::Ping {
                from_id,
                seq,
                epoch,
                sender_desc,
            } => {
                out.push(1);
                out.extend_from_slice(&from_id.to_le_bytes());
                out.extend_from_slice(&seq.to_le_bytes());
                out.extend_from_slice(&epoch.to_le_bytes());
                sender_desc.encode(&mut out);
            }
            ControlMsg::Ack {
                from_id,
                seq,
                epoch,
                members,
            } => {
                out.push(2);
                out.extend_from_slice(&from_id.to_le_bytes());
                out.extend_from_slice(&seq.to_le_bytes());
                out.extend_from_slice(&epoch.to_le_bytes());
                out.extend_from_slice(&(members.len() as u16).to_le_bytes());
                for m in members {
                    m.encode(&mut out);
                }
            }
            ControlMsg::PingReq {
                from_id,
                seq,
                target_ctrl_addr,
            } => {
                out.push(3);
                out.extend_from_slice(&from_id.to_le_bytes());
                out.extend_from_slice(&seq.to_le_bytes());
                encode_addr(*target_ctrl_addr, &mut out);
            }
            ControlMsg::SnapshotReq { seq } => {
                out.push(4);
                out.extend_from_slice(&seq.to_le_bytes());
            }
            ControlMsg::SnapshotResp {
                seq,
                epoch,
                members,
            } => {
                out.push(5);
                out.extend_from_slice(&seq.to_le_bytes());
                out.extend_from_slice(&epoch.to_le_bytes());
                out.extend_from_slice(&(members.len() as u16).to_le_bytes());
                for m in members {
                    m.encode(&mut out);
                }
            }
        }
        out
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let mut pos = 0;
        let magic = read_u32(buf, &mut pos)?;
        if magic != CTRL_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad control magic",
            ));
        }
        let tag = read_u8(buf, &mut pos)?;
        match tag {
            1 => {
                let from_id = read_u32(buf, &mut pos)?;
                let seq = read_u64(buf, &mut pos)?;
                let epoch = read_u64(buf, &mut pos)?;
                let sender_desc = NodeDescriptor::decode(buf, &mut pos)?;
                Ok(Self::Ping {
                    from_id,
                    seq,
                    epoch,
                    sender_desc,
                })
            }
            2 => {
                let from_id = read_u32(buf, &mut pos)?;
                let seq = read_u64(buf, &mut pos)?;
                let epoch = read_u64(buf, &mut pos)?;
                let n = read_u16(buf, &mut pos)? as usize;
                check_member_count(buf, pos, n)?;
                let mut members = Vec::with_capacity(n);
                for _ in 0..n {
                    members.push(NodeDescriptor::decode(buf, &mut pos)?);
                }
                Ok(Self::Ack {
                    from_id,
                    seq,
                    epoch,
                    members,
                })
            }
            3 => {
                let from_id = read_u32(buf, &mut pos)?;
                let seq = read_u64(buf, &mut pos)?;
                let target_ctrl_addr = decode_addr(buf, &mut pos)?;
                Ok(Self::PingReq {
                    from_id,
                    seq,
                    target_ctrl_addr,
                })
            }
            4 => {
                let seq = read_u64(buf, &mut pos)?;
                Ok(Self::SnapshotReq { seq })
            }
            5 => {
                let seq = read_u64(buf, &mut pos)?;
                let epoch = read_u64(buf, &mut pos)?;
                let n = read_u16(buf, &mut pos)? as usize;
                check_member_count(buf, pos, n)?;
                let mut members = Vec::with_capacity(n);
                for _ in 0..n {
                    members.push(NodeDescriptor::decode(buf, &mut pos)?);
                }
                Ok(Self::SnapshotResp {
                    seq,
                    epoch,
                    members,
                })
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown control msg tag",
            )),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataOp {
    Put = 1,
    Get = 2,
    Delete = 3,
    PrefixResolve = 4,
    Ping = 6,
}

impl DataOp {
    #[inline]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Put),
            2 => Some(Self::Get),
            3 => Some(Self::Delete),
            4 => Some(Self::PrefixResolve),
            6 => Some(Self::Ping),
            _ => None,
        }
    }
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataStatus {
    Ok = 0,
    NotFound = 1,
    CrcMismatch = 2,
    StorageErr = 4,
    BadRequest = 5,
    /// Put was rejected by LWW/tombstone ordering (an equal-or-newer state exists).
    Stale = 6,
}

impl DataStatus {
    #[inline]
    pub fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::Ok,
            1 => Self::NotFound,
            2 => Self::CrcMismatch,
            4 => Self::StorageErr,
            5 => Self::BadRequest,
            6 => Self::Stale,
            _ => Self::BadRequest,
        }
    }
}

/// Compact 56-byte Data-Plane Binary Frame Header (zero serialization overhead).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DataFrameHeader {
    pub magic: u32,
    pub opcode: u8,
    pub flags: u8,
    pub status: u16,
    pub req_id: u64,
    pub key_lo: u64,
    pub key_hi: u64,
    pub payload_len: u32,
    pub payload_crc32c: u32,
    /// Value HLC for a successful `Get`; exact retained per-key tombstone HLC
    /// for a `Get`/`Delete` `NotFound` response, or `0` when no exact
    /// per-key tombstone is retained (never the global GC floor watermark).
    pub hlc_ts: u64,
    pub slot_idx: u32,
    pub slot_gen_lo: u32,
}

pub const DATA_HEADER_LEN: usize = 56;
const _: () = assert!(std::mem::size_of::<DataFrameHeader>() == DATA_HEADER_LEN);

impl DataFrameHeader {
    #[inline]
    pub fn new(
        op: DataOp,
        req_id: u64,
        key: BlockKey,
        payload_len: u32,
        payload_crc32c: u32,
        hlc_ts: u64,
    ) -> Self {
        Self {
            magic: DATA_MAGIC,
            opcode: op as u8,
            flags: 0,
            status: DataStatus::Ok as u16,
            req_id,
            key_lo: key.lo,
            key_hi: key.hi,
            payload_len,
            payload_crc32c,
            hlc_ts,
            slot_idx: u32::MAX,
            slot_gen_lo: 0,
        }
    }

    #[inline]
    pub fn key(&self) -> BlockKey {
        BlockKey::new(self.key_lo, self.key_hi)
    }

    #[inline]
    pub fn to_bytes(&self) -> [u8; DATA_HEADER_LEN] {
        let mut b = [0u8; DATA_HEADER_LEN];
        b[0..4].copy_from_slice(&self.magic.to_le_bytes());
        b[4] = self.opcode;
        b[5] = self.flags;
        b[6..8].copy_from_slice(&self.status.to_le_bytes());
        b[8..16].copy_from_slice(&self.req_id.to_le_bytes());
        b[16..24].copy_from_slice(&self.key_lo.to_le_bytes());
        b[24..32].copy_from_slice(&self.key_hi.to_le_bytes());
        b[32..36].copy_from_slice(&self.payload_len.to_le_bytes());
        b[36..40].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        b[40..48].copy_from_slice(&self.hlc_ts.to_le_bytes());
        b[48..52].copy_from_slice(&self.slot_idx.to_le_bytes());
        b[52..56].copy_from_slice(&self.slot_gen_lo.to_le_bytes());
        b
    }

    #[inline]
    pub fn from_bytes(b: &[u8; DATA_HEADER_LEN]) -> io::Result<Self> {
        let magic = u32::from_le_bytes(b[0..4].try_into().unwrap());
        if magic != DATA_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad data frame magic",
            ));
        }
        Ok(Self {
            magic,
            opcode: b[4],
            flags: b[5],
            status: u16::from_le_bytes(b[6..8].try_into().unwrap()),
            req_id: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            key_lo: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            key_hi: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            payload_len: u32::from_le_bytes(b[32..36].try_into().unwrap()),
            payload_crc32c: u32::from_le_bytes(b[36..40].try_into().unwrap()),
            hlc_ts: u64::from_le_bytes(b[40..48].try_into().unwrap()),
            slot_idx: u32::from_le_bytes(b[48..52].try_into().unwrap()),
            slot_gen_lo: u32::from_le_bytes(b[52..56].try_into().unwrap()),
        })
    }
}

/// Reject member counts that cannot possibly fit in the remaining buffer (or exceed
/// the hard per-packet cap) before allocating a `Vec` for them.
fn check_member_count(buf: &[u8], pos: usize, n: usize) -> io::Result<()> {
    let remaining = buf.len().saturating_sub(pos);
    if n > MAX_CONTROL_MEMBERS || n > remaining / MIN_DESCRIPTOR_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control message member count exceeds packet bounds",
        ));
    }
    Ok(())
}

fn encode_addr(addr: SocketAddr, out: &mut Vec<u8>) {
    match addr {
        SocketAddr::V4(v4) => {
            out.push(4);
            out.extend_from_slice(&v4.ip().octets());
            out.extend_from_slice(&v4.port().to_le_bytes());
        }
        SocketAddr::V6(v6) => {
            out.push(6);
            out.extend_from_slice(&v6.ip().octets());
            out.extend_from_slice(&v6.port().to_le_bytes());
        }
    }
}

fn decode_addr(buf: &[u8], pos: &mut usize) -> io::Result<SocketAddr> {
    let fam = read_u8(buf, pos)?;
    match fam {
        4 => {
            if *pos + 6 > buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "ipv4 truncated",
                ));
            }
            let ip =
                std::net::Ipv4Addr::new(buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]);
            *pos += 4;
            let port = read_u16(buf, pos)?;
            Ok(SocketAddr::from((ip, port)))
        }
        6 => {
            if *pos + 18 > buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "ipv6 truncated",
                ));
            }
            let mut oct = [0u8; 16];
            oct.copy_from_slice(&buf[*pos..*pos + 16]);
            *pos += 16;
            let port = read_u16(buf, pos)?;
            Ok(SocketAddr::from((std::net::Ipv6Addr::from(oct), port)))
        }
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "bad ip family")),
    }
}

fn read_u8(buf: &[u8], pos: &mut usize) -> io::Result<u8> {
    if *pos + 1 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "u8"));
    }
    let v = buf[*pos];
    *pos += 1;
    Ok(v)
}

fn read_u16(buf: &[u8], pos: &mut usize) -> io::Result<u16> {
    if *pos + 2 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "u16"));
    }
    let v = u16::from_le_bytes(buf[*pos..*pos + 2].try_into().unwrap());
    *pos += 2;
    Ok(v)
}

fn read_u32(buf: &[u8], pos: &mut usize) -> io::Result<u32> {
    if *pos + 4 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "u32"));
    }
    let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn read_i32(buf: &[u8], pos: &mut usize) -> io::Result<i32> {
    if *pos + 4 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "i32"));
    }
    let v = i32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], pos: &mut usize) -> io::Result<u64> {
    if *pos + 8 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "u64"));
    }
    let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    Ok(v)
}

/// Write a header+payload frame completely, preserving framing on partial writes.
pub fn write_vectored_all<W: Write + ?Sized>(
    stream: &mut W,
    hdr: &[u8],
    payload: &[u8],
) -> io::Result<()> {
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
        let n = match stream.write_vectored(&slices[..count]) {
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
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

/// Apply low-latency data-plane TCP tuning to an established connection:
/// `TCP_NODELAY`, the given read/write timeouts, and 4 MiB socket buffers.
pub fn tune_tcp_socket(stream: &TcpStream, read_timeout: Duration, write_timeout: Duration) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(read_timeout));
    let _ = stream.set_write_timeout(Some(write_timeout));
    let buf_sz: libc::c_int = 4 * 1024 * 1024;
    let apply = |opt| unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            opt,
            &buf_sz as *const _ as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    };
    apply(libc::SO_SNDBUF);
    apply(libc::SO_RCVBUF);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_descriptor_roundtrips_arena_id_and_shm_geometry() {
        let desc = NodeDescriptor {
            node_id: 3,
            arena_id: 0xDEAD_BEEF_CAFE_BABE,
            incarnation: 9,
            status: NodeStatus::Alive,
            control_addr: "127.0.0.1:17001".parse().unwrap(),
            data_addr: "127.0.0.1:18001".parse().unwrap(),
            numa_node: 1,
            rkey: 0x1234_5678,
            arena_len: 1 << 20,
            num_slots: 2048,
            slot_stride: 4096,
            shm_name: "/dkv_test".into(),
        };
        let msg = ControlMsg::Ping {
            from_id: 3,
            seq: 42,
            epoch: 7,
            sender_desc: desc.clone(),
        };
        let bytes = msg.encode();
        match ControlMsg::decode(&bytes).unwrap() {
            ControlMsg::Ping {
                from_id,
                seq,
                epoch,
                sender_desc,
            } => {
                assert_eq!(from_id, 3);
                assert_eq!(seq, 42);
                assert_eq!(epoch, 7);
                assert_eq!(sender_desc, desc);
                assert_eq!(sender_desc.arena_id, 0xDEAD_BEEF_CAFE_BABE);
            }
            _ => panic!("wrong control message"),
        }
    }

    #[test]
    fn descriptor_encoded_len_matches_wire_encoding() {
        for addr in ["127.0.0.1:17001", "[::1]:17001"] {
            let desc = NodeDescriptor {
                node_id: 7,
                arena_id: 9,
                incarnation: 2,
                status: NodeStatus::Alive,
                control_addr: addr.parse().unwrap(),
                data_addr: addr.parse().unwrap(),
                numa_node: 0,
                rkey: 1,
                arena_len: 4096,
                num_slots: 4,
                slot_stride: 1024,
                shm_name: "/dkv_len_check".into(),
            };
            let mut encoded = Vec::new();
            desc.encode(&mut encoded);
            assert_eq!(desc.encoded_len(), encoded.len());
            assert!(encoded.len() >= MIN_DESCRIPTOR_LEN);
        }
    }

    #[test]
    fn decode_rejects_oversized_shm_name_descriptor() {
        let desc = NodeDescriptor {
            node_id: 3,
            arena_id: 1,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: "127.0.0.1:17001".parse().unwrap(),
            data_addr: "127.0.0.1:18001".parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: 4096,
            num_slots: 4,
            slot_stride: 1024,
            shm_name: "x".repeat(MAX_SHM_NAME_LEN + 1),
        };
        let msg = ControlMsg::Ping {
            from_id: 3,
            seq: 1,
            epoch: 0,
            sender_desc: desc,
        };
        let err = ControlMsg::decode(&msg.encode()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // A descriptor at the exact maximum still decodes.
        let ok_desc = NodeDescriptor {
            node_id: 4,
            arena_id: 1,
            incarnation: 1,
            status: NodeStatus::Alive,
            control_addr: "127.0.0.1:17001".parse().unwrap(),
            data_addr: "127.0.0.1:18001".parse().unwrap(),
            numa_node: -1,
            rkey: 0,
            arena_len: 4096,
            num_slots: 4,
            slot_stride: 1024,
            shm_name: "x".repeat(MAX_SHM_NAME_LEN),
        };
        let ok = ControlMsg::Ping {
            from_id: 4,
            seq: 1,
            epoch: 0,
            sender_desc: ok_desc,
        };
        assert!(ControlMsg::decode(&ok.encode()).is_ok());
    }

    #[test]
    fn decode_rejects_forged_huge_member_count_without_allocating() {
        // SnapshotResp header claiming u16::MAX members with an empty body.
        let mut buf = Vec::new();
        buf.extend_from_slice(&CTRL_MAGIC.to_le_bytes());
        buf.push(5); // SnapshotResp
        buf.extend_from_slice(&1u64.to_le_bytes()); // seq
        buf.extend_from_slice(&1u64.to_le_bytes()); // epoch
        buf.extend_from_slice(&u16::MAX.to_le_bytes()); // forged count
        let err = ControlMsg::decode(&buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Truncated body with a plausible small count is rejected too.
        let mut buf = Vec::new();
        buf.extend_from_slice(&CTRL_MAGIC.to_le_bytes());
        buf.push(2); // Ack
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&100u16.to_le_bytes());
        let err = ControlMsg::decode(&buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    struct InterruptOnceWriter {
        data: Vec<u8>,
        interrupted: bool,
    }

    impl Write for InterruptOnceWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if !self.interrupted {
                self.interrupted = true;
                return Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"));
            }
            self.data.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn write_vectored_all_retries_interrupted() {
        let mut w = InterruptOnceWriter {
            data: Vec::new(),
            interrupted: false,
        };
        write_vectored_all(&mut w, b"header", b"payload").unwrap();
        assert_eq!(w.data, b"headerpayload");
    }
}
