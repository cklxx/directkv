#ifndef DIRECTKV_SYS_H
#define DIRECTKV_SYS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. Hardware-Accelerated CRC32C, Fused Copy+CRC, and Algebraic CRC Bridging
// ============================================================================

// Hardware-accelerated 3-way parallel SSE4.2 CRC32C (Castagnoli 0x82F63B78).
uint32_t dkv_crc32c_hw(uint32_t init_crc, const uint8_t* data, size_t len);

// Fused single-pass AVX-512/AVX2 copy + hardware CRC32C.
// When non_temporal != 0 and dst is 64-byte aligned, uses streaming NT stores
// to avoid polluting L1/L2 cache during large DDR/RDMA block transfers.
uint32_t dkv_memcpy_crc32c(uint8_t* dst, const uint8_t* src, size_t len, int non_temporal);

// Algebraic GF(2) CRC32C bridge: computes CRC32C(A || B) from CRC32C(A),
// CRC32C(B), and len(B) in O(log(len_b)) without touching payload bytes.
uint32_t dkv_crc32c_combine(uint32_t crc_a, uint32_t crc_b, size_t len_b);

// Bridge an array of scatter-gather sub-chunk CRCs into one end-to-end CRC32C.
uint32_t dkv_crc32c_bridge_chunks(const uint32_t* sub_crcs, const size_t* sub_lens, size_t count);

// ============================================================================
// 2. Linux NUMA, Hugepage, mlock, and Shared-Memory RDMA Arena Allocation
// ============================================================================

typedef struct DkvMemRegion {
    void*    ptr;
    size_t   len;
    int      shm_fd;       // >= 0 if POSIX shm-backed, -1 for anonymous mmap
    int      numa_node;
    int      is_hugepage;
    int      is_locked;
} DkvMemRegion;

// Allocate an aligned anonymous DDR region with MADV_HUGEPAGE, optional NUMA
// mbind (numa_node >= 0), and optional mlock.
int dkv_alloc_ddr_arena(size_t len, int numa_node, int try_mlock, DkvMemRegion* out);

// Create and map a POSIX shared-memory arena (/dev/shm/<name>) for cross-process
// zero-copy SHM-RDMA 1-sided access.
int dkv_create_shm_arena(const char* shm_name, size_t len, int numa_node, int try_mlock, DkvMemRegion* out);

// Attach an existing POSIX shared-memory arena (read-only or read-write) from
// another process (client attaching server's RDMA Memory Region).
int dkv_attach_shm_arena(const char* shm_name, size_t len, int writable, DkvMemRegion* out);

// Unmap and close a memory region. If unlink_name != NULL, also shm_unlink it.
void dkv_free_mem_region(DkvMemRegion* reg, const char* unlink_name);

// Pin calling thread to a specific CPU core. Returns 0 on success.
int dkv_pin_thread_cpu(int cpu_id);

// Query number of online NUMA nodes and CPUs.
int dkv_numa_node_count(void);

// ============================================================================
// 3. Raw Linux io_uring Direct NVMe Engine (O_DIRECT + Batched SQE/CQE)
// ============================================================================

typedef struct DkvUring DkvUring;

typedef struct DkvIoReq {
    uint64_t user_data;
    int32_t  fd;
    uint32_t len;
    uint64_t offset;
    void*    buf;
    uint8_t  is_write;     // 0 = readv, 1 = writev
    uint8_t  pad[7];
} DkvIoReq;

typedef struct DkvIoCqe {
    uint64_t user_data;
    int32_t  res;
    uint32_t flags;
} DkvIoCqe;

// Create a raw Linux io_uring instance with `entries` SQ slots (power of 2).
DkvUring* dkv_uring_create(uint32_t entries);
void      dkv_uring_destroy(DkvUring* ring);

// Open a file with O_DIRECT | O_RDWR | O_CREAT and optionally preallocate `size_bytes`.
int dkv_open_direct_file(const char* path, uint64_t prealloc_bytes, int* out_is_direct);

// Submit a batch of async O_DIRECT read/write requests and wait for ALL
// `num_reqs` completions (`min_complete` must equal `num_reqs`). Returns
// number of CQEs written to `out_cqes`, or < 0 on errno.
int dkv_uring_submit_and_wait(
    DkvUring*       ring,
    const DkvIoReq* reqs,
    uint32_t        num_reqs,
    DkvIoCqe*       out_cqes,
    uint32_t        max_cqes,
    uint32_t        min_complete
);

// ============================================================================
// 4. Dynamic libibverbs RDMA Verbs Probe & One-Sided Adapter
// ============================================================================

typedef struct DkvRdmaDeviceInfo {
    char     name[64];
    uint64_t node_guid;
    int32_t  transport_type;  // 0=IB, 1=iWARP, 2=RoCE/other
    int32_t  available;
} DkvRdmaDeviceInfo;

typedef struct DkvIbContext DkvIbContext;

// Dynamically probe libibverbs.so.1 and enumerate hardware RDMA HCAs.
// If out_devs != NULL and max_devs > 0, writes at most max_devs entries and
// returns the number actually filled (min(found, max_devs)).
// If max_devs <= 0, writes nothing and returns the total number found.
// If out_devs == NULL and max_devs > 0, returns -EINVAL.
// Also returns 0 if none or no /dev/infiniband, -ENOENT if libibverbs absent.
int dkv_rdma_probe_devices(DkvRdmaDeviceInfo* out_devs, int max_devs);

// Open first available hardware RDMA HCA + allocate PD + register memory region.
DkvIbContext* dkv_rdma_open_and_reg(int dev_index, void* addr, size_t len, uint32_t* out_lkey, uint32_t* out_rkey);
void          dkv_rdma_close(DkvIbContext* ctx);

#ifdef __cplusplus
}
#endif

#endif // DIRECTKV_SYS_H
