//! Safe Rust FFI bindings to `directkv-sys` C++17 hardware acceleration layer:
//! - 3-way hardware SSE4.2 CRC32C, AVX-512 fused copy+CRC, and GF(2) CRC32C bridging
//! - Linux NUMA `mbind`, `MADV_HUGEPAGE`, `mlock`, and POSIX SHM-RDMA memory regions
//! - Raw Linux `io_uring` (`O_DIRECT` + batched SQE/CQE) NVMe async I/O engine
//! - Dynamic `libibverbs.so.1` hardware RDMA Verbs probe and MR registration

use std::ffi::{CStr, CString};
use std::io;
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DkvMemRegion {
    pub ptr: *mut c_void,
    pub len: usize,
    pub shm_fd: c_int,
    pub numa_node: c_int,
    pub is_hugepage: c_int,
    pub is_locked: c_int,
}

impl Default for DkvMemRegion {
    fn default() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            shm_fd: -1,
            numa_node: -1,
            is_hugepage: 0,
            is_locked: 0,
        }
    }
}

#[repr(C)]
pub struct DkvUring {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DkvIoReq {
    pub user_data: u64,
    pub fd: i32,
    pub len: u32,
    pub offset: u64,
    pub buf: *mut c_void,
    pub is_write: u8,
    pub pad: [u8; 7],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DkvIoCqe {
    pub user_data: u64,
    pub res: i32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DkvRdmaDeviceInfo {
    pub name: [c_char; 64],
    pub node_guid: u64,
    pub transport_type: i32,
    pub available: i32,
}

impl Default for DkvRdmaDeviceInfo {
    fn default() -> Self {
        Self {
            name: [0; 64],
            node_guid: 0,
            transport_type: 0,
            available: 0,
        }
    }
}

#[repr(C)]
pub struct DkvIbContext {
    _private: [u8; 0],
}

extern "C" {
    fn dkv_crc32c_hw(init_crc: u32, data: *const u8, len: usize) -> u32;
    fn dkv_memcpy_crc32c(dst: *mut u8, src: *const u8, len: usize, non_temporal: c_int) -> u32;
    fn dkv_crc32c_combine(crc_a: u32, crc_b: u32, len_b: usize) -> u32;
    fn dkv_crc32c_bridge_chunks(sub_crcs: *const u32, sub_lens: *const usize, count: usize) -> u32;

    fn dkv_alloc_ddr_arena(
        len: usize,
        numa_node: c_int,
        try_mlock: c_int,
        out: *mut DkvMemRegion,
    ) -> c_int;
    fn dkv_create_shm_arena(
        shm_name: *const c_char,
        len: usize,
        numa_node: c_int,
        try_mlock: c_int,
        out: *mut DkvMemRegion,
    ) -> c_int;
    fn dkv_attach_shm_arena(
        shm_name: *const c_char,
        len: usize,
        writable: c_int,
        out: *mut DkvMemRegion,
    ) -> c_int;
    fn dkv_free_mem_region(reg: *mut DkvMemRegion, unlink_name: *const c_char);
    fn dkv_pin_thread_cpu(cpu_id: c_int) -> c_int;
    fn dkv_numa_node_count() -> c_int;

    fn dkv_uring_create(entries: u32) -> *mut DkvUring;
    fn dkv_uring_destroy(ring: *mut DkvUring);
    fn dkv_open_direct_file(
        path: *const c_char,
        prealloc_bytes: u64,
        out_is_direct: *mut c_int,
    ) -> c_int;
    fn dkv_uring_submit_and_wait(
        ring: *mut DkvUring,
        reqs: *const DkvIoReq,
        num_reqs: u32,
        out_cqes: *mut DkvIoCqe,
        max_cqes: u32,
        min_complete: u32,
    ) -> c_int;

    fn dkv_rdma_probe_devices(out_devs: *mut DkvRdmaDeviceInfo, max_devs: c_int) -> c_int;
    fn dkv_rdma_open_and_reg(
        dev_index: c_int,
        addr: *mut c_void,
        len: usize,
        out_lkey: *mut u32,
        out_rkey: *mut u32,
    ) -> *mut DkvIbContext;
    fn dkv_rdma_close(ctx: *mut DkvIbContext);
}

// ============================================================================
// Safe Wrappers: CRC32C & CRC Bridging
// ============================================================================

#[inline]
pub fn crc32c_hw(data: &[u8]) -> u32 {
    unsafe { dkv_crc32c_hw(0, data.as_ptr(), data.len()) }
}

/// Fused AVX-512 copy + hardware CRC32C in one memory pass.
#[inline]
pub fn memcpy_crc32c(dst: &mut [u8], src: &[u8], non_temporal: bool) -> u32 {
    assert_eq!(dst.len(), src.len());
    unsafe {
        dkv_memcpy_crc32c(
            dst.as_mut_ptr(),
            src.as_ptr(),
            src.len(),
            if non_temporal { 1 } else { 0 },
        )
    }
}

/// Raw-pointer fused copy + CRC32C (for zero-copy RDMA/SHM arena reads).
///
/// # Safety
/// `dst` and `src` must be valid for `len` bytes and non-overlapping.
#[inline]
pub unsafe fn memcpy_crc32c_raw(
    dst: *mut u8,
    src: *const u8,
    len: usize,
    non_temporal: bool,
) -> u32 {
    dkv_memcpy_crc32c(dst, src, len, if non_temporal { 1 } else { 0 })
}

/// Algebraic GF(2) CRC32C bridge: `CRC32C(A || B)` from `CRC32C(A)`, `CRC32C(B)`, `len(B)`.
#[inline]
pub fn crc32c_combine(crc_a: u32, crc_b: u32, len_b: usize) -> u32 {
    unsafe { dkv_crc32c_combine(crc_a, crc_b, len_b) }
}

/// Bridge multiple sub-chunk CRCs into a single whole-block CRC32C without touching payload bytes.
#[inline]
pub fn crc32c_bridge_chunks(sub_crcs: &[u32], sub_lens: &[usize]) -> u32 {
    assert_eq!(sub_crcs.len(), sub_lens.len());
    unsafe { dkv_crc32c_bridge_chunks(sub_crcs.as_ptr(), sub_lens.as_ptr(), sub_crcs.len()) }
}

// ============================================================================
// Safe Wrappers: NUMA / Hugepage / SHM-RDMA Memory Arena
// ============================================================================

pub struct OwnedMemRegion {
    raw: DkvMemRegion,
    unlink_name: Option<CString>,
}

// Raw mmap/SHM base pointer is thread-safe to share across threads when synchronized
// via atomics/seqlocks inside `directkv-core`.
unsafe impl Send for OwnedMemRegion {}
unsafe impl Sync for OwnedMemRegion {}

impl OwnedMemRegion {
    pub fn alloc_ddr(len: usize, numa_node: Option<i32>, try_mlock: bool) -> io::Result<Self> {
        let mut raw = DkvMemRegion::default();
        let rc = unsafe {
            dkv_alloc_ddr_arena(
                len,
                numa_node.unwrap_or(-1),
                if try_mlock { 1 } else { 0 },
                &mut raw,
            )
        };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(-rc));
        }
        Ok(Self {
            raw,
            unlink_name: None,
        })
    }

    pub fn create_shm(
        shm_name: &str,
        len: usize,
        numa_node: Option<i32>,
        try_mlock: bool,
    ) -> io::Result<Self> {
        let cname = CString::new(shm_name)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid shm_name"))?;
        let mut raw = DkvMemRegion::default();
        let rc = unsafe {
            dkv_create_shm_arena(
                cname.as_ptr(),
                len,
                numa_node.unwrap_or(-1),
                if try_mlock { 1 } else { 0 },
                &mut raw,
            )
        };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(-rc));
        }
        Ok(Self {
            raw,
            unlink_name: Some(cname),
        })
    }

    pub fn attach_shm(shm_name: &str, len: usize, writable: bool) -> io::Result<Self> {
        let cname = CString::new(shm_name)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid shm_name"))?;
        let mut raw = DkvMemRegion::default();
        let rc = unsafe {
            dkv_attach_shm_arena(cname.as_ptr(), len, if writable { 1 } else { 0 }, &mut raw)
        };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(-rc));
        }
        Ok(Self {
            raw,
            unlink_name: None, // Client never unlinks server's SHM
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.raw.ptr as *const u8
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.raw.ptr as *mut u8
    }

    #[inline]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.raw.len
    }

    #[inline]
    pub fn is_hugepage(&self) -> bool {
        self.raw.is_hugepage != 0
    }

    #[inline]
    pub fn is_locked(&self) -> bool {
        self.raw.is_locked != 0
    }
}

impl Drop for OwnedMemRegion {
    fn drop(&mut self) {
        let unlink_ptr = self
            .unlink_name
            .as_ref()
            .map(|c| c.as_ptr())
            .unwrap_or(ptr::null());
        unsafe { dkv_free_mem_region(&mut self.raw, unlink_ptr) };
    }
}

/// Maximum CPU id addressable by a `cpu_set_t` on Linux (`CPU_SETSIZE`).
const MAX_PINNABLE_CPU_ID: c_int = 1024;

pub fn pin_thread_cpu(cpu_id: usize) -> io::Result<()> {
    // Validate BEFORE narrowing to c_int: `cpu_id as c_int` silently wraps
    // values like `(1usize << 32) + 5` to CPU 5 and would pin to the wrong core.
    let cpu_id = c_int::try_from(cpu_id)
        .ok()
        .filter(|&id| (0..MAX_PINNABLE_CPU_ID).contains(&id))
        .ok_or_else(|| io::Error::from_raw_os_error(libc::EINVAL))?;
    let rc = unsafe { dkv_pin_thread_cpu(cpu_id) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(-rc))
    }
}

pub fn numa_node_count() -> usize {
    (unsafe { dkv_numa_node_count() }).max(1) as usize
}

// ============================================================================
// Safe Wrappers: Linux io_uring Direct NVMe Engine
// ============================================================================

pub struct IoUringEngine {
    raw: *mut DkvUring,
}

unsafe impl Send for IoUringEngine {}

impl IoUringEngine {
    pub fn new(entries: u32) -> io::Result<Self> {
        let raw = unsafe { dkv_uring_create(entries) };
        if raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { raw })
    }

    pub fn open_direct_file(path: &str, prealloc_bytes: u64) -> io::Result<(i32, bool)> {
        let cpath = CString::new(path)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid path"))?;
        let mut is_direct: c_int = 0;
        let fd = unsafe { dkv_open_direct_file(cpath.as_ptr(), prealloc_bytes, &mut is_direct) };
        if fd < 0 {
            return Err(io::Error::from_raw_os_error(-fd));
        }
        Ok((fd, is_direct != 0))
    }

    /// Submit a batch of async I/O requests and wait for every request in
    /// `reqs` to complete. Returns the number of CQEs written into `out_cqes`.
    ///
    /// `min_complete` must equal `reqs.len()`: returning before all submitted
    /// requests complete would leave in-flight kernel DMA referencing caller
    /// buffers that Rust may free as soon as this call returns.
    ///
    /// # Safety
    /// For every request in `reqs`, `buf` must point to at least `len` writable
    /// bytes that remain valid and exclusively owned until this call returns,
    /// and `fd` must be a valid descriptor open for the requested direction.
    pub unsafe fn submit_and_wait(
        &mut self,
        reqs: &[DkvIoReq],
        out_cqes: &mut [DkvIoCqe],
        min_complete: u32,
    ) -> io::Result<usize> {
        if reqs.len() > u32::MAX as usize || out_cqes.len() > u32::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "io_uring batch length exceeds u32",
            ));
        }
        if reqs.len() > out_cqes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "reqs length must not exceed out_cqes length",
            ));
        }
        if min_complete != reqs.len() as u32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "min_complete must equal reqs length to drain all in-flight DMA",
            ));
        }
        if min_complete > out_cqes.len() as u32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "min_complete must not exceed out_cqes length",
            ));
        }
        let rc = unsafe {
            // SAFETY: caller guarantees buffer/fd validity and lifetime for all
            // requests; lengths and min_complete bounds were validated above.
            dkv_uring_submit_and_wait(
                self.raw,
                reqs.as_ptr(),
                reqs.len() as u32,
                out_cqes.as_mut_ptr(),
                out_cqes.len() as u32,
                min_complete,
            )
        };
        if rc < 0 {
            return Err(io::Error::from_raw_os_error(-rc));
        }
        Ok(rc as usize)
    }
}

impl Drop for IoUringEngine {
    fn drop(&mut self) {
        unsafe { dkv_uring_destroy(self.raw) };
    }
}

// ============================================================================
// Safe Wrappers: Dynamic libibverbs RDMA Verbs Probe
// ============================================================================

#[derive(Debug, Clone)]
pub struct RdmaDevice {
    pub name: String,
    pub node_guid: u64,
    pub transport_type: i32,
}

pub fn probe_rdma_devices() -> io::Result<Vec<RdmaDevice>> {
    let mut infos = [DkvRdmaDeviceInfo::default(); 16];
    let rc = unsafe { dkv_rdma_probe_devices(infos.as_mut_ptr(), infos.len() as c_int) };
    if rc < 0 {
        return Err(io::Error::from_raw_os_error(-rc));
    }
    let n = (rc as usize).min(infos.len());
    let mut out = Vec::with_capacity(n);
    for info in &infos[..n] {
        let cname = unsafe { CStr::from_ptr(info.name.as_ptr()) };
        out.push(RdmaDevice {
            name: cname.to_string_lossy().into_owned(),
            node_guid: info.node_guid,
            transport_type: info.transport_type,
        });
    }
    Ok(out)
}

pub struct IbMrRegistration {
    raw: *mut DkvIbContext,
    pub lkey: u32,
    pub rkey: u32,
}

unsafe impl Send for IbMrRegistration {}
unsafe impl Sync for IbMrRegistration {}

impl IbMrRegistration {
    /// Attempt to open hardware RDMA HCA and register `[addr, addr+len)` as a remote-accessible MR.
    ///
    /// # Safety
    /// The caller must guarantee `addr..addr+len` outlives `IbMrRegistration`.
    pub unsafe fn try_register(dev_index: i32, addr: *mut u8, len: usize) -> Option<Self> {
        let mut lkey = 0u32;
        let mut rkey = 0u32;
        let raw = dkv_rdma_open_and_reg(dev_index, addr as *mut c_void, len, &mut lkey, &mut rkey);
        if raw.is_null() {
            None
        } else {
            Some(Self { raw, lkey, rkey })
        }
    }
}

impl Drop for IbMrRegistration {
    fn drop(&mut self) {
        unsafe { dkv_rdma_close(self.raw) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32c_ref(data: &[u8]) -> u32 {
        const POLY: u32 = 0x82F6_3B78;
        let mut crc = !0u32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = (crc >> 1) ^ (POLY & 0u32.wrapping_sub(crc & 1));
            }
        }
        !crc
    }

    #[test]
    fn test_crc32c_hw_matches_ref_and_bridge_exact() {
        let lengths = [
            0usize, 1, 3, 7, 8, 15, 63, 64, 1000, 4096, 12287, 12288, 12289, 65536, 262144,
        ];
        for &len in &lengths {
            let data: Vec<u8> = (0..len).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
            let c_ref = crc32c_ref(&data);
            let c_hw = crc32c_hw(&data);
            assert_eq!(c_hw, c_ref, "CRC mismatch at len={}", len);

            // Verify fused memcpy + crc32c
            let mut dst = vec![0u8; len];
            let c_fused = memcpy_crc32c(&mut dst, &data, false);
            assert_eq!(
                c_fused, c_ref,
                "Fused memcpy_crc32c mismatch at len={}",
                len
            );
            assert_eq!(dst, data);
        }

        // Verify algebraic CRC32C bridging across arbitrary KV layer slices
        let total = vec![0u8; 262_144]
            .into_iter()
            .enumerate()
            .map(|(i, _)| ((i.wrapping_mul(251) ^ (i >> 3)) & 0xFF) as u8)
            .collect::<Vec<_>>();
        let whole_crc = crc32c_hw(&total);

        let split_sizes = [4096usize, 8192, 16384, 32768, 65536, 135168];
        let mut sub_crcs = Vec::new();
        let mut sub_lens = Vec::new();
        let mut off = 0;
        for &sz in &split_sizes {
            sub_crcs.push(crc32c_hw(&total[off..off + sz]));
            sub_lens.push(sz);
            off += sz;
        }
        assert_eq!(off, total.len());
        let bridged = crc32c_bridge_chunks(&sub_crcs, &sub_lens);
        assert_eq!(
            bridged, whole_crc,
            "Algebraic CRC32C bridge must equal whole-buffer CRC"
        );
    }

    #[test]
    fn test_numa_shm_and_io_uring_direct() {
        assert!(numa_node_count() >= 1);

        // Allocate NUMA hugepage DDR arena
        let ddr = OwnedMemRegion::alloc_ddr(4 * 1024 * 1024, Some(0), true).expect("alloc_ddr");
        assert!(ddr.len() >= 4 * 1024 * 1024);

        // Create & cross-attach POSIX SHM-RDMA arena
        let shm_name = format!("/dkv_sys_test_{}", std::process::id());
        let srv =
            OwnedMemRegion::create_shm(&shm_name, 1024 * 1024, Some(0), true).expect("create_shm");
        let cli = OwnedMemRegion::attach_shm(&shm_name, 1024 * 1024, false).expect("attach_shm");
        unsafe {
            ptr::write_bytes(srv.as_mut_ptr(), 0xA5, 4096);
            let mut local = vec![0u8; 4096];
            let c1 = memcpy_crc32c_raw(local.as_mut_ptr(), cli.as_ptr(), 4096, false);
            assert_eq!(c1, crc32c_hw(&local));
            assert!(local.iter().all(|&b| b == 0xA5));
        }

        // Test raw Linux io_uring O_DIRECT write + read (prefer /data00 NVMe if writable, else temp_dir)
        let mut ring = IoUringEngine::new(32).expect("io_uring_create");
        let base_dir = if std::path::Path::new("/data00").is_dir() {
            std::path::PathBuf::from("/data00")
        } else {
            std::env::temp_dir()
        };
        let test_file = base_dir
            .join(format!("dkv_uring_unit_{}.bin", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let (fd, _is_direct) =
            IoUringEngine::open_direct_file(&test_file, 1024 * 1024).expect("open_direct");

        let wbuf = OwnedMemRegion::alloc_ddr(65536, Some(0), false).unwrap();
        let rbuf = OwnedMemRegion::alloc_ddr(65536, Some(0), false).unwrap();
        unsafe {
            for i in 0..65536usize {
                *wbuf.as_mut_ptr().add(i) = ((i * 37 + 11) & 0xFF) as u8;
            }
        }
        let wreq = [DkvIoReq {
            user_data: 0,
            fd,
            len: 65536,
            offset: 0,
            buf: wbuf.as_mut_ptr() as *mut c_void,
            is_write: 1,
            pad: [0; 7],
        }];
        let mut cqes = [DkvIoCqe::default(); 4];
        // SAFETY: buffers are live, page-aligned DDR regions; `cqes` has >= reqs.len() entries.
        let n = unsafe { ring.submit_and_wait(&wreq, &mut cqes, 1) }.expect("uring write");
        assert_eq!(n, 1);
        assert_eq!(cqes[0].res, 65536);

        let rreq = [DkvIoReq {
            user_data: 0,
            fd,
            len: 65536,
            offset: 0,
            buf: rbuf.as_mut_ptr() as *mut c_void,
            is_write: 0,
            pad: [0; 7],
        }];
        // SAFETY: buffers are live, page-aligned DDR regions; `cqes` has >= reqs.len() entries.
        let n = unsafe { ring.submit_and_wait(&rreq, &mut cqes, 1) }.expect("uring read");
        assert_eq!(n, 1);
        assert_eq!(cqes[0].res, 65536);

        unsafe {
            let ws = std::slice::from_raw_parts(wbuf.as_ptr(), 65536);
            let rs = std::slice::from_raw_parts(rbuf.as_ptr(), 65536);
            assert_eq!(crc32c_hw(ws), crc32c_hw(rs));
            assert_eq!(ws, rs);
        }
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(&test_file);

        // Probe libibverbs.so.1 dynamically (should succeed with 0 devices on VM without HCA)
        let devs = probe_rdma_devices().expect("libibverbs.so.1 probe should succeed");
        eprintln!("Probed RDMA hardware devices: {:?}", devs);
    }

    #[test]
    fn alloc_ddr_rejects_page_align_overflow() {
        let err = OwnedMemRegion::alloc_ddr(usize::MAX, None, false)
            .err()
            .expect("overflowing length must be rejected");
        assert_eq!(err.raw_os_error(), Some(libc::EOVERFLOW));
    }

    #[test]
    fn attach_shm_rejects_truncated_shm_file() {
        let name = format!("/dkv_sys_trunc_{}_{}", std::process::id(), 1);
        let cname = CString::new(name.clone()).unwrap();
        unsafe {
            libc::shm_unlink(cname.as_ptr());
        }
        let fd = unsafe {
            libc::shm_open(
                cname.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                0o600,
            )
        };
        assert!(fd >= 0, "shm_open failed: {}", io::Error::last_os_error());
        assert_eq!(unsafe { libc::ftruncate(fd, 4096) }, 0);
        unsafe {
            libc::close(fd);
        }
        let err = OwnedMemRegion::attach_shm(&name, 8192, false)
            .err()
            .expect("attached shm smaller than requested length must be rejected");
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
        unsafe {
            libc::shm_unlink(cname.as_ptr());
        }
    }

    #[test]
    fn pin_thread_cpu_rejects_out_of_bounds_cpu_ids() {
        for cpu in [10_000usize, 100_000, 1 << 20] {
            let err = pin_thread_cpu(cpu).expect_err("out-of-range cpu id must fail");
            assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
        }
        let err = pin_thread_cpu(usize::MAX).expect_err("negative cpu id must fail");
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL));

        // usize -> c_int truncation must be rejected with InvalidInput instead
        // of silently pinning to CPU 5.
        let err = pin_thread_cpu((1usize << 32) + 5)
            .expect_err("truncating cpu id must not pin to CPU 5");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
    }

    #[test]
    fn uring_create_rejects_absurd_entry_counts() {
        for entries in [u32::MAX, 1u32 << 31, (1u32 << 31) + 1, 1u32 << 20, 32_769] {
            match IoUringEngine::new(entries) {
                Err(e) => assert_eq!(
                    e.raw_os_error(),
                    Some(libc::EINVAL),
                    "entries={entries} should be rejected with EINVAL"
                ),
                Ok(_) => panic!("entries={entries} must be rejected, not accepted/hung"),
            }
        }
    }

    #[test]
    fn uring_submit_validates_batch_bounds() {
        let mut ring = IoUringEngine::new(8).expect("io_uring_create");
        let req = DkvIoReq {
            user_data: 0,
            fd: -1,
            len: 0,
            offset: 0,
            buf: ptr::null_mut(),
            is_write: 0,
            pad: [0; 7],
        };
        let mut cqes = [DkvIoCqe::default(); 2];
        let empty: [DkvIoReq; 0] = [];
        let two = [req, req];
        let mut one_cqe = [DkvIoCqe::default(); 1];
        unsafe {
            // min_complete > reqs.len()
            let err = ring.submit_and_wait(&[req], &mut cqes, 2).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            // Partial min_complete < reqs.len() must be rejected so caller
            // buffers can never remain referenced by in-flight kernel DMA.
            let err = ring.submit_and_wait(&two, &mut cqes, 1).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            // reqs.len() > out_cqes.len()
            let err = ring.submit_and_wait(&two, &mut one_cqe, 1).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            // min_complete != reqs.len() when reqs is empty.
            let err = ring.submit_and_wait(&empty, &mut cqes, 1).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            // Valid empty batch.
            assert_eq!(ring.submit_and_wait(&empty, &mut cqes, 0).unwrap(), 0);
        }
    }

    #[test]
    fn uring_back_to_back_batches_require_full_completion() {
        let mut ring = IoUringEngine::new(8).expect("io_uring_create");
        let base_dir = if std::path::Path::new("/data00").is_dir() {
            std::path::PathBuf::from("/data00")
        } else {
            std::env::temp_dir()
        };
        let test_file = base_dir
            .join(format!("dkv_uring_b2b_{}.bin", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let (fd, _is_direct) =
            IoUringEngine::open_direct_file(&test_file, 256 * 1024).expect("open_direct");

        let w1 = OwnedMemRegion::alloc_ddr(65536, None, false).unwrap();
        let w2 = OwnedMemRegion::alloc_ddr(65536, None, false).unwrap();
        let r1 = OwnedMemRegion::alloc_ddr(65536, None, false).unwrap();
        let r2 = OwnedMemRegion::alloc_ddr(65536, None, false).unwrap();
        unsafe {
            ptr::write_bytes(w1.as_mut_ptr(), 0x11, 65536);
            ptr::write_bytes(w2.as_mut_ptr(), 0x22, 65536);
        }

        let wreqs = [
            DkvIoReq {
                user_data: 0,
                fd,
                len: 65536,
                offset: 0,
                buf: w1.as_mut_ptr() as *mut c_void,
                is_write: 1,
                pad: [0; 7],
            },
            DkvIoReq {
                user_data: 1,
                fd,
                len: 65536,
                offset: 65536,
                buf: w2.as_mut_ptr() as *mut c_void,
                is_write: 1,
                pad: [0; 7],
            },
        ];
        let mut cqes = [DkvIoCqe::default(); 4];
        // Partial min_complete is rejected: all submitted buffers must finish
        // before returning so kernel DMA cannot reference freed caller memory.
        // SAFETY: buffers are live DDR regions and cqes.len() >= wreqs.len().
        let err = unsafe { ring.submit_and_wait(&wreqs, &mut cqes, 1) }.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        // SAFETY: buffers are live DDR regions and cqes.len() >= wreqs.len().
        let n = unsafe { ring.submit_and_wait(&wreqs, &mut cqes, 2) }.expect("first write batch");
        assert_eq!(n, 2);

        let rreqs = [
            DkvIoReq {
                user_data: 0,
                fd,
                len: 65536,
                offset: 0,
                buf: r1.as_mut_ptr() as *mut c_void,
                is_write: 0,
                pad: [0; 7],
            },
            DkvIoReq {
                user_data: 1,
                fd,
                len: 65536,
                offset: 65536,
                buf: r2.as_mut_ptr() as *mut c_void,
                is_write: 0,
                pad: [0; 7],
            },
        ];
        let mut rcqes = [DkvIoCqe::default(); 4];
        // SAFETY: buffers are live DDR regions and rcqes.len() >= rreqs.len().
        let n = unsafe { ring.submit_and_wait(&rreqs, &mut rcqes, 2) }
            .expect("second back-to-back read batch");
        assert_eq!(n, 2, "back-to-back batch must return fresh CQEs only");
        for cqe in &rcqes[..2] {
            assert_eq!(cqe.res, 65536);
            assert!(cqe.user_data < 2);
        }
        let mut seen = [false; 2];
        for cqe in &rcqes[..2] {
            seen[cqe.user_data as usize] = true;
        }
        assert_eq!(seen, [true, true]);

        unsafe {
            let s1 = std::slice::from_raw_parts(r1.as_ptr(), 65536);
            let s2 = std::slice::from_raw_parts(r2.as_ptr(), 65536);
            assert!(s1.iter().all(|&b| b == 0x11));
            assert!(s2.iter().all(|&b| b == 0x22));
            libc::close(fd);
        }
        let _ = std::fs::remove_file(&test_file);
    }

    #[test]
    fn uring_reaps_all_cqes_in_mixed_success_and_error_batch() {
        let mut ring = IoUringEngine::new(8).expect("io_uring_create");
        let base_dir = if std::path::Path::new("/data00").is_dir() {
            std::path::PathBuf::from("/data00")
        } else {
            std::env::temp_dir()
        };
        let test_file = base_dir
            .join(format!("dkv_uring_mixed_{}.bin", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let (fd, _is_direct) =
            IoUringEngine::open_direct_file(&test_file, 64 * 1024).expect("open_direct");
        let path_c = std::ffi::CString::new(test_file.as_str()).unwrap();
        let ro_fd = unsafe { libc::open(path_c.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        assert!(
            ro_fd >= 0,
            "open read-only fd: {}",
            io::Error::last_os_error()
        );

        let wbuf = OwnedMemRegion::alloc_ddr(4096, None, false).unwrap();
        let rbuf = OwnedMemRegion::alloc_ddr(4096, None, false).unwrap();
        unsafe {
            ptr::write_bytes(wbuf.as_mut_ptr(), 0x5A, 4096);
        }
        let reqs = [
            DkvIoReq {
                user_data: 0,
                fd,
                len: 4096,
                offset: 0,
                buf: wbuf.as_mut_ptr() as *mut c_void,
                is_write: 1,
                pad: [0; 7],
            },
            DkvIoReq {
                user_data: 1,
                fd: ro_fd,
                len: 4096,
                offset: 0,
                buf: wbuf.as_mut_ptr() as *mut c_void,
                is_write: 1, // write on O_RDONLY fd completes with -EBADF
                pad: [0; 7],
            },
        ];
        let mut cqes = [DkvIoCqe::default(); 2];
        // SAFETY: buffers are live DDR regions and cqes.len() == reqs.len().
        let n = unsafe { ring.submit_and_wait(&reqs, &mut cqes, 2) }
            .expect("mixed batch must reap every submitted completion");
        assert_eq!(n, 2, "all submitted SQEs must complete before return");
        let mut seen = [false; 2];
        for cqe in &cqes[..2] {
            assert!(cqe.user_data < 2);
            seen[cqe.user_data as usize] = true;
            if cqe.user_data == 0 {
                assert_eq!(cqe.res, 4096, "valid write must succeed");
            } else {
                assert_eq!(cqe.res, -(libc::EBADF), "read-only fd write must error");
            }
        }
        assert_eq!(seen, [true, true], "both CQEs must be reaped exactly once");

        // Ring must remain healthy and return only fresh completions for the
        // next batch after a batch containing error results.
        let rreqs = [DkvIoReq {
            user_data: 0,
            fd,
            len: 4096,
            offset: 0,
            buf: rbuf.as_mut_ptr() as *mut c_void,
            is_write: 0,
            pad: [0; 7],
        }];
        let mut rcqes = [DkvIoCqe::default(); 1];
        // SAFETY: buffers are live DDR regions and rcqes.len() == rreqs.len().
        let n = unsafe { ring.submit_and_wait(&rreqs, &mut rcqes, 1) }
            .expect("follow-up read batch must succeed");
        assert_eq!(n, 1);
        assert_eq!(rcqes[0].user_data, 0);
        assert_eq!(rcqes[0].res, 4096);
        unsafe {
            let got = std::slice::from_raw_parts(rbuf.as_ptr(), 4096);
            assert!(got.iter().all(|&b| b == 0x5A));
            libc::close(ro_fd);
            libc::close(fd);
        }
        let _ = std::fs::remove_file(&test_file);
    }

    #[test]
    fn crc32c_combine_handles_length_bits_at_and_above_48() {
        let a = 0x1234_5678u32;
        let b = 0x9ABC_DEF0u32;
        let bit47 = 1usize << 47;

        // M^(2^48) is M^(2^47) applied twice; old code silently skipped bit 48.
        let mut shifted48 = a;
        for _ in 0..2 {
            shifted48 = crc32c_combine(shifted48, 0, bit47);
        }
        assert_eq!(crc32c_combine(a, b, 1usize << 48), shifted48 ^ b);
        assert_ne!(
            crc32c_combine(a, 0, 1usize << 48),
            a,
            "bit 48 shift must not be silently skipped"
        );

        // Also exercise higher on-demand matrix-squaring bits.
        for bit in [49usize, 50usize] {
            let mut expected_shift = a;
            for _ in 0..(1usize << (bit - 47)) {
                expected_shift = crc32c_combine(expected_shift, 0, bit47);
            }
            assert_eq!(
                crc32c_combine(a, b, 1usize << bit),
                expected_shift ^ b,
                "combine mismatch at bit {bit}"
            );
        }

        // Linearity / identity sanity checks.
        assert_eq!(crc32c_combine(a, b, 0), a);
        assert_eq!(crc32c_combine(a, b, 1), crc32c_combine(a, 0, 1) ^ b);
    }

    #[test]
    fn open_direct_file_reinitializes_zero_byte_slab_and_rejects_truncated_one() {
        let base_dir = if std::path::Path::new("/data00").is_dir() {
            std::path::PathBuf::from("/data00")
        } else {
            std::env::temp_dir()
        };
        let zero = base_dir.join(format!("dkv_zero_slab_{}.bin", std::process::id()));
        std::fs::write(&zero, b"").unwrap();
        let zero_str = zero.to_string_lossy().into_owned();
        let (fd, _is_direct) = IoUringEngine::open_direct_file(&zero_str, 64 * 1024)
            .expect("existing 0-byte slab must be re-initialized");
        assert!(std::fs::metadata(&zero).unwrap().len() >= 64 * 1024);
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(&zero);

        let trunc = base_dir.join(format!("dkv_trunc_slab_{}.bin", std::process::id()));
        std::fs::write(&trunc, vec![0xABu8; 4096]).unwrap();
        let trunc_str = trunc.to_string_lossy().into_owned();
        let err = IoUringEngine::open_direct_file(&trunc_str, 64 * 1024)
            .expect_err("existing non-empty truncated slab must still fail closed");
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
        let _ = std::fs::remove_file(&trunc);
    }

    #[test]
    fn open_direct_file_unlinks_new_slab_on_prealloc_failure() {
        let base_dir = if std::path::Path::new("/data00").is_dir() {
            std::path::PathBuf::from("/data00")
        } else {
            std::env::temp_dir()
        };
        let path = base_dir.join(format!("dkv_prealloc_fail_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path_str = path.to_string_lossy().into_owned();

        // u64::MAX overflows off_t, so fallocate/ftruncate fail after the
        // brand-new file is created; it must be unlinked before returning.
        let err = IoUringEngine::open_direct_file(&path_str, u64::MAX)
            .expect_err("overflowing prealloc must fail");
        assert!(err.raw_os_error().is_some());
        assert!(
            !path.exists(),
            "newly created slab must be unlinked on preallocation failure"
        );

        // A retry with valid geometry recreates the file cleanly.
        let (fd, _is_direct) =
            IoUringEngine::open_direct_file(&path_str, 64 * 1024).expect("retry succeeds");
        assert!(path.exists());
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_file(&path);
    }
}
