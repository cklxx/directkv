#include "directkv_sys.h"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

namespace {

// Linux kernel hard limit for io_uring SQ/CQ entries.
constexpr uint32_t kMaxUringEntries = 1u << 15; // 32768 (IORING_MAX_ENTRIES)
// Bound submit-enter retry loops so EINTR/zero-progress cannot spin forever.
// Note: CQ reaping itself is NEVER abandoned early: returning while any
// submitted SQE is still in flight would let kernel DMA touch caller buffers
// after the call returns.
constexpr int kMaxEnterRetries = 100000;
constexpr long kReapBackoffNanos = 50 * 1000; // 50 microseconds
constexpr long kReapBackoffMaxNanos = 1000 * 1000; // 1 millisecond cap

inline void short_reap_backoff(int retries) {
    if (retries < 8) {
        sched_yield();
        return;
    }
    unsigned shift = static_cast<unsigned>(retries - 8);
    if (shift > 5) shift = 5;
    long ns = kReapBackoffNanos << shift;
    if (ns > kReapBackoffMaxNanos) ns = kReapBackoffMaxNanos;
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = ns;
    nanosleep(&ts, nullptr);
}

inline int clamped_backoff_level(int level) {
    return level < 64 ? level : 64;
}

static inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) {
    return static_cast<int>(syscall(__NR_io_uring_setup, entries, p));
}

static inline int sys_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
    return static_cast<int>(syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}

} // namespace

struct DkvUring {
    int      ring_fd = -1;
    uint32_t sq_entries = 0;
    uint32_t cq_entries = 0;

    void*    sq_ring_ptr = nullptr;
    size_t   sq_ring_sz = 0;
    void*    cq_ring_ptr = nullptr;
    size_t   cq_ring_sz = 0;
    bool     single_mmap = false;

    struct io_uring_sqe* sqes = nullptr;
    size_t   sqes_sz = 0;

    // Pointers into mapped SQ ring
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;

    // Pointers into mapped CQ ring
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    // Pre-allocated per-SQE iovec slot so IORING_OP_READV/WRITEV is zero-alloc
    struct iovec* iovecs = nullptr;

    // Number of submitted requests whose CQEs have not yet been consumed.
    // Leftover completions from a partial/min_complete batch are drained before
    // a new batch is submitted so stale CQEs can never leak across batches.
    uint32_t pending_cqes = 0;

    // Once an enter/submit failure leaves SQ/CQ state ambiguous, the ring is
    // poisoned and never reused so stale CQEs cannot misindex a later batch.
    bool poisoned = false;
};

namespace {
bool valid_cqe(const struct io_uring_cqe* cqe, uint32_t num_reqs) {
    return cqe->user_data < num_reqs;
}

// Consume remaining completions from a previous batch before reusing the ring.
// Never discards uncompleted in-flight kernel requests: loops until every
// pending CQE has been observed, falling back to direct polling of the mapped
// CQ ring if io_uring_enter becomes unusable.
int drain_pending_cqes(DkvUring* r) {
    int no_progress = 0;
    int err = 0;
    bool enter_broken = false;
    while (r->pending_cqes > 0) {
        uint32_t chead = __atomic_load_n(r->cq_head, __ATOMIC_RELAXED);
        uint32_t ctail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        uint32_t available = ctail - chead;
        if (available > 0) {
            if (available > r->pending_cqes) available = r->pending_cqes;
            chead += available;
            r->pending_cqes -= available;
            __atomic_store_n(r->cq_head, chead, __ATOMIC_RELEASE);
            no_progress = 0;
            continue;
        }
        if (!enter_broken) {
            int ret = sys_io_uring_enter(r->ring_fd, 0, r->pending_cqes, IORING_ENTER_GETEVENTS);
            if (ret > 0) {
                no_progress = 0;
                continue;
            }
            if (ret == 0) {
                ++no_progress;
                if (no_progress >= 8) short_reap_backoff(clamped_backoff_level(no_progress));
                continue;
            }
            int e = errno;
            if (e == EINTR || e == EAGAIN || e == EBUSY) {
                ++no_progress;
                if (no_progress >= 8) short_reap_backoff(clamped_backoff_level(no_progress));
                continue;
            }
            // EBADF/ENXIO/unexpected enter error: the request is still in
            // flight in the kernel, so keep polling the mapped CQ ring until
            // its completion appears before marking the ring unusable.
            err = -EIO;
            enter_broken = true;
            ++no_progress;
            continue;
        }
        ++no_progress;
        if (no_progress >= 8) short_reap_backoff(clamped_backoff_level(no_progress));
    }
    if (err != 0) {
        r->poisoned = true;
    }
    return err;
}

// Reap exactly `expected` completions from the CQ ring, waiting via
// IORING_ENTER_GETEVENTS as needed. DMA-safety invariant: this function NEVER
// returns early while any of the expected completions is still in flight in
// the kernel. Transient enter errors (EINTR/EAGAIN/EBUSY/ret==0) sleep with
// bounded exponential backoff while draining completed CQEs; fatal enter
// errors (EBADF/ENXIO/unexpected) stop calling enter and poll the mapped CQ
// ring directly until all expected completions have been consumed. Returns 0,
// or -EIO if an out-of-range CQE was seen or an enter error occurred, but only
// AFTER `reaped == expected`.
int reap_expected_cqes(
    DkvUring* r,
    uint32_t expected,
    uint32_t valid_bound,
    DkvIoCqe* out_cqes,
    uint32_t* out_reaped
) {
    if (expected == 0) {
        *out_reaped = 0;
        return 0;
    }
    const uint32_t cmask = *r->cq_mask;
    uint32_t chead = __atomic_load_n(r->cq_head, __ATOMIC_RELAXED);
    uint32_t reaped = 0;
    int err = 0;
    int no_progress = 0;
    bool enter_broken = false;
    while (reaped < expected) {
        uint32_t ctail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        bool made_progress = false;
        while (chead != ctail && reaped < expected) {
            const struct io_uring_cqe* cqe = &r->cqes[chead & cmask];
            if (!valid_cqe(cqe, valid_bound)) {
                err = -EIO;
            } else {
                out_cqes[reaped].user_data = cqe->user_data;
                out_cqes[reaped].res       = cqe->res;
                out_cqes[reaped].flags     = cqe->flags;
            }
            ++chead;
            ++reaped;
            made_progress = true;
            if (r->pending_cqes > 0) --r->pending_cqes;
        }
        __atomic_store_n(r->cq_head, chead, __ATOMIC_RELEASE);
        if (reaped >= expected) break;
        if (made_progress) {
            no_progress = 0;
            continue;
        }
        if (!enter_broken) {
            int ret = sys_io_uring_enter(r->ring_fd, 0, expected - reaped, IORING_ENTER_GETEVENTS);
            if (ret > 0) {
                no_progress = 0;
                continue;
            }
            if (ret == 0) {
                // GETEVENTS can return 0 even as completions arrive.
                ++no_progress;
                if (no_progress >= 8) short_reap_backoff(clamped_backoff_level(no_progress));
                continue;
            }
            int e = errno;
            if (e == EINTR || e == EAGAIN || e == EBUSY) {
                ++no_progress;
                if (no_progress >= 8) short_reap_backoff(clamped_backoff_level(no_progress));
                continue;
            }
            // Fatal enter error: do not discard in-flight requests. Stop
            // calling enter and poll the mapped CQ ring directly until every
            // expected completion has been observed, then report -EIO so the
            // caller poisons the ring for future submits.
            err = -EIO;
            enter_broken = true;
            ++no_progress;
            continue;
        }
        ++no_progress;
        if (no_progress >= 8) short_reap_backoff(clamped_backoff_level(no_progress));
    }
    *out_reaped = reaped;
    return err;
}
} // namespace

extern "C" {

DkvUring* dkv_uring_create(uint32_t entries) {
    if (entries > kMaxUringEntries) {
        errno = EINVAL;
        return nullptr;
    }
    if (entries < 4) entries = 4;
    // Round up to power of 2 (bounded input, checked shift).
    uint32_t p2 = 1;
    while (p2 < entries) {
        if (p2 > (UINT32_MAX >> 1)) {
            errno = EINVAL;
            return nullptr;
        }
        p2 <<= 1;
    }

    struct io_uring_params params;
    std::memset(&params, 0, sizeof(params));

    int fd = sys_io_uring_setup(p2, &params);
    if (fd < 0) {
        return nullptr;
    }

    DkvUring* r = new DkvUring();
    r->ring_fd = fd;
    r->sq_entries = params.sq_entries;
    r->cq_entries = params.cq_entries;

    size_t sring_sz = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    size_t cring_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);

    if (params.features & IORING_FEAT_SINGLE_MMAP) {
        if (cring_sz > sring_sz) sring_sz = cring_sz;
        cring_sz = sring_sz;
        r->single_mmap = true;
    }

    r->sq_ring_ptr = mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (r->sq_ring_ptr == MAP_FAILED) {
        close(fd);
        delete r;
        return nullptr;
    }
    r->sq_ring_sz = sring_sz;

    if (r->single_mmap) {
        r->cq_ring_ptr = r->sq_ring_ptr;
        r->cq_ring_sz = cring_sz;
    } else {
        r->cq_ring_ptr = mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (r->cq_ring_ptr == MAP_FAILED) {
            munmap(r->sq_ring_ptr, r->sq_ring_sz);
            close(fd);
            delete r;
            return nullptr;
        }
        r->cq_ring_sz = cring_sz;
    }

    r->sqes_sz = params.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = static_cast<struct io_uring_sqe*>(
        mmap(nullptr, r->sqes_sz, PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES));
    if (r->sqes == MAP_FAILED) {
        if (!r->single_mmap) munmap(r->cq_ring_ptr, r->cq_ring_sz);
        munmap(r->sq_ring_ptr, r->sq_ring_sz);
        close(fd);
        delete r;
        return nullptr;
    }

    auto* sq_base = static_cast<uint8_t*>(r->sq_ring_ptr);
    auto* cq_base = static_cast<uint8_t*>(r->cq_ring_ptr);

    r->sq_head  = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
    r->sq_tail  = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
    r->sq_mask  = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
    r->sq_array = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);

    r->cq_head  = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
    r->cq_tail  = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
    r->cq_mask  = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
    r->cqes     = reinterpret_cast<struct io_uring_cqe*>(cq_base + params.cq_off.cqes);

    r->iovecs = new struct iovec[r->sq_entries];
    return r;
}

void dkv_uring_destroy(DkvUring* r) {
    if (!r) return;
    delete[] r->iovecs;
    if (r->sqes) munmap(r->sqes, r->sqes_sz);
    if (!r->single_mmap && r->cq_ring_ptr) munmap(r->cq_ring_ptr, r->cq_ring_sz);
    if (r->sq_ring_ptr) munmap(r->sq_ring_ptr, r->sq_ring_sz);
    if (r->ring_fd >= 0) close(r->ring_fd);
    delete r;
}

int dkv_open_direct_file(const char* path, uint64_t prealloc_bytes, int* out_is_direct) {
    if (!path) return -EINVAL;
    struct stat pre_st;
    bool existed = false;
    if (stat(path, &pre_st) == 0) {
        existed = true;
    } else if (errno == ENOENT) {
        existed = false;
    } else {
        // Distinguish a genuinely missing slab (ENOENT) from other stat
        // failures (e.g. EACCES/EMFILE) which must not be misclassified as a
        // fresh file that cleanup is allowed to unlink.
        return -errno;
    }
    // A pre-existing zero-byte slab is re-initialized in place below and must
    // be treated as fresh in failure cleanup so a retry starts clean.
    bool fresh_slab = !existed || (pre_st.st_size == 0);
    int flags = O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC;
    int fd = open(path, flags, 0644);
    int is_direct = 1;
    if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
        // Fallback if filesystem (e.g., tmpfs) rejects O_DIRECT
        fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        is_direct = 0;
    }
    if (fd < 0) {
        return -errno;
    }
    if (out_is_direct) *out_is_direct = is_direct;

    // If this call created or re-initialized the slab file and preallocation
    // fails below, unlink it so a retry creates a fresh file and replays the
    // parent-dir fsync path.
    auto fail_cleanup = [&](int err) -> int {
        close(fd);
        if (fresh_slab) {
            unlink(path);
        }
        return -err;
    };

    if (prealloc_bytes > 0) {
        struct stat st;
        if (fstat(fd, &st) != 0) {
            return fail_cleanup(errno);
        }
        uint64_t size = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0u;
        if (existed && size > 0 && size < prealloc_bytes) {
            // An existing non-empty slab file smaller than the required
            // geometry was truncated/corrupted; fail closed instead of
            // silently extending it.
            return fail_cleanup(EINVAL);
        }
        // A leftover 0-byte slab file (e.g. from an interrupted create) is
        // re-initialized in place by the preallocation below.
        if (size < prealloc_bytes) {
            if (fallocate(fd, 0, 0, static_cast<off_t>(prealloc_bytes)) != 0) {
                // Fallback to ftruncate if fallocate unsupported
                if (ftruncate(fd, static_cast<off_t>(prealloc_bytes)) != 0) {
                    return fail_cleanup(errno);
                }
            }
        }
    }
    return fd;
}

int dkv_uring_submit_and_wait(
    DkvUring*       r,
    const DkvIoReq* reqs,
    uint32_t        num_reqs,
    DkvIoCqe*       out_cqes,
    uint32_t        max_cqes,
    uint32_t        min_complete
) {
    if (!r) return -EINVAL;
    if (r->poisoned) return -EIO;
    if (num_reqs > r->sq_entries) return -E2BIG;
    if (num_reqs > max_cqes) return -EINVAL;
    // Never return while any submitted request is still in flight in the
    // kernel: DMA must not reference caller buffers after this call returns.
    if (min_complete != num_reqs) return -EINVAL;
    if (max_cqes < num_reqs) return -EINVAL;
    if (num_reqs > 0 && !reqs) return -EINVAL;
    if (max_cqes > 0 && !out_cqes) return -EINVAL;
    for (uint32_t i = 0; i < num_reqs; ++i) {
        if (reqs[i].user_data >= num_reqs) return -EINVAL;
    }

    // Drain stale completions from a partial previous batch before submitting.
    if (r->pending_cqes > 0) {
        int rc = drain_pending_cqes(r);
        if (rc < 0) return rc;
    }
    if (num_reqs == 0) return 0;

    const uint32_t smask = *r->sq_mask;
    uint32_t sq_head = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
    uint32_t tail = __atomic_load_n(r->sq_tail, __ATOMIC_RELAXED);
    uint32_t used = tail - sq_head;
    if (used > r->sq_entries || num_reqs > r->sq_entries - used) {
        return -EBUSY;
    }

    for (uint32_t i = 0; i < num_reqs; ++i) {
        uint32_t idx = tail & smask;
        struct io_uring_sqe* sqe = &r->sqes[idx];
        std::memset(sqe, 0, sizeof(*sqe));

        r->iovecs[idx].iov_base = reqs[i].buf;
        r->iovecs[idx].iov_len  = reqs[i].len;

        sqe->opcode    = reqs[i].is_write ? IORING_OP_WRITEV : IORING_OP_READV;
        sqe->fd        = reqs[i].fd;
        sqe->off       = reqs[i].offset;
        sqe->addr      = reinterpret_cast<uint64_t>(&r->iovecs[idx]);
        sqe->len       = 1;
        sqe->user_data = reqs[i].user_data;

        r->sq_array[idx] = idx;
        ++tail;
    }

    __atomic_store_n(r->sq_tail, tail, __ATOMIC_RELEASE);
    r->pending_cqes += num_reqs;

    const uint32_t flags = (num_reqs > 0) ? IORING_ENTER_GETEVENTS : 0;
    // Track actual kernel consumption of SQEs via the kernel-updated sq_head;
    // an EINTR/partial return may have already consumed entries even when
    // `io_uring_enter` returns 0, so counting `ret` alone could spin or poison.
    int submit_err = 0;
    int retries = 0;
    for (;;) {
        uint32_t sq_head_now = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
        uint32_t remaining = tail - sq_head_now;
        if (remaining == 0) break;
        if (remaining > r->sq_entries) remaining = r->sq_entries;
        int ret = sys_io_uring_enter(r->ring_fd, remaining, num_reqs, flags);
        if (ret < 0) {
            if (errno == EINTR) {
                uint32_t after = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
                if (after != sq_head_now) {
                    retries = 0;
                    continue;
                }
                if (++retries < kMaxEnterRetries) continue;
                submit_err = -EIO;
                break;
            }
            submit_err = -errno;
            break;
        }
        uint32_t after = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
        if (after != sq_head_now || ret > 0) {
            retries = 0;
        } else if (++retries >= kMaxEnterRetries) {
            submit_err = -EIO;
            break;
        }
    }

    if (submit_err != 0) {
        // Some or all SQEs may already have been consumed by the kernel before
        // the failure. Unconsumed SQEs were never submitted (and the ring is
        // poisoned/never reused), but every consumed SQE is in flight and MUST
        // be reaped before returning so caller DMA buffers stay valid.
        uint32_t sq_head_now = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
        uint32_t remaining = tail - sq_head_now;
        if (remaining > num_reqs) remaining = num_reqs;
        uint32_t consumed = num_reqs - remaining;
        r->pending_cqes = consumed;
        if (consumed > 0) {
            uint32_t drained = 0;
            // reap_expected_cqes never returns until all `consumed` in-flight
            // kernel completions have been observed. Only after that is it
            // safe to poison the ring for future submits.
            (void)reap_expected_cqes(r, consumed, num_reqs, out_cqes, &drained);
        }
        r->pending_cqes = 0;
        r->poisoned = true;
        return submit_err;
    }

    // All SQEs were consumed by the kernel. Wait for every submitted request
    // to complete; no CQE may remain outstanding when this function returns.
    uint32_t reaped = 0;
    int reap_err = reap_expected_cqes(r, num_reqs, num_reqs, out_cqes, &reaped);
    if (reap_err != 0) {
        r->poisoned = true;
        return reap_err;
    }
    return static_cast<int>(reaped);
}

} // extern "C"
