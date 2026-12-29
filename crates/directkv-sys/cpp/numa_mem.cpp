#include "directkv_sys.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

// Linux mbind constants (from linux/mempolicy.h)
constexpr int kMpolPreferred = 1;
constexpr int kMpolBind = 2;
constexpr unsigned kMpolMfMove = (1u << 1);

static int try_mbind_numa(void* ptr, size_t len, int numa_node) {
    if (numa_node < 0 || numa_node >= 64) return 0;
    unsigned long nodemask = (1UL << numa_node);
    long rc = syscall(__NR_mbind, ptr, len, kMpolBind, &nodemask, 64UL, kMpolMfMove);
    if (rc != 0) {
        rc = syscall(__NR_mbind, ptr, len, kMpolPreferred, &nodemask, 64UL, 0u);
    }
    return (rc == 0) ? 0 : -errno;
}

static bool align_up_page(size_t n, size_t* out) {
    constexpr size_t kAlign = 4096;
    if (n > static_cast<size_t>(-1) - (kAlign - 1)) {
        return false;
    }
    *out = (n + kAlign - 1) & ~(kAlign - 1);
    return true;
}

} // namespace

extern "C" {

int dkv_alloc_ddr_arena(size_t len, int numa_node, int try_mlock, DkvMemRegion* out) {
    if (!out || len == 0) return -EINVAL;
    std::memset(out, 0, sizeof(*out));
    out->shm_fd = -1;
    out->numa_node = numa_node;

    size_t aligned = 0;
    if (!align_up_page(len, &aligned)) return -EOVERFLOW;
    void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return -errno;
    }

    if (madvise(ptr, aligned, MADV_HUGEPAGE) == 0) {
        out->is_hugepage = 1;
    }

    if (numa_node >= 0) {
        try_mbind_numa(ptr, aligned, numa_node);
    }

    // Touch pages (prefault) so first-touch NUMA binding & hugepage collapse take effect now
    constexpr size_t kStep = 4096;
    auto* bytes = static_cast<volatile uint8_t*>(ptr);
    for (size_t off = 0; off < aligned; off += kStep) {
        bytes[off] = 0;
    }

    if (try_mlock && mlock(ptr, aligned) == 0) {
        out->is_locked = 1;
    }

    out->ptr = ptr;
    out->len = aligned;
    return 0;
}

int dkv_create_shm_arena(const char* shm_name, size_t len, int numa_node, int try_mlock, DkvMemRegion* out) {
    if (!shm_name || !out || len == 0) return -EINVAL;
    std::memset(out, 0, sizeof(*out));
    out->shm_fd = -1;
    out->numa_node = numa_node;

    size_t aligned = 0;
    if (!align_up_page(len, &aligned)) return -EOVERFLOW;

    // Ensure clean recreate
    shm_unlink(shm_name);
    int fd = shm_open(shm_name, O_CREAT | O_RDWR | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        return -errno;
    }
    if (ftruncate(fd, static_cast<off_t>(aligned)) != 0) {
        int e = errno;
        close(fd);
        shm_unlink(shm_name);
        return -e;
    }

    void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        int e = errno;
        close(fd);
        shm_unlink(shm_name);
        return -e;
    }

    if (madvise(ptr, aligned, MADV_HUGEPAGE) == 0) {
        out->is_hugepage = 1;
    }
    if (numa_node >= 0) {
        try_mbind_numa(ptr, aligned, numa_node);
    }

    auto* bytes = static_cast<volatile uint8_t*>(ptr);
    for (size_t off = 0; off < aligned; off += 4096) {
        bytes[off] = 0;
    }

    if (try_mlock && mlock(ptr, aligned) == 0) {
        out->is_locked = 1;
    }

    out->ptr = ptr;
    out->len = aligned;
    out->shm_fd = fd;
    return 0;
}

int dkv_attach_shm_arena(const char* shm_name, size_t len, int writable, DkvMemRegion* out) {
    if (!shm_name || !out || len == 0) return -EINVAL;
    std::memset(out, 0, sizeof(*out));
    out->shm_fd = -1;
    out->numa_node = -1;

    size_t aligned = 0;
    if (!align_up_page(len, &aligned)) return -EOVERFLOW;
    int oflags = (writable ? O_RDWR : O_RDONLY) | O_CLOEXEC;
    int prot   = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;

    int fd = shm_open(shm_name, oflags, 0600);
    if (fd < 0) {
        return -errno;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        return -e;
    }
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) < aligned) {
        close(fd);
        return -EINVAL;
    }

    void* ptr = mmap(nullptr, aligned, prot, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        int e = errno;
        close(fd);
        return -e;
    }

    out->is_hugepage = (madvise(ptr, aligned, MADV_HUGEPAGE) == 0) ? 1 : 0;

    out->ptr = ptr;
    out->len = aligned;
    out->shm_fd = fd;
    return 0;
}

void dkv_free_mem_region(DkvMemRegion* reg, const char* unlink_name) {
    if (!reg) return;
    if (reg->ptr && reg->len > 0) {
        if (reg->is_locked) {
            munlock(reg->ptr, reg->len);
        }
        munmap(reg->ptr, reg->len);
    }
    if (reg->shm_fd >= 0) {
        close(reg->shm_fd);
    }
    if (unlink_name) {
        shm_unlink(unlink_name);
    }
    std::memset(reg, 0, sizeof(*reg));
    reg->shm_fd = -1;
}

int dkv_pin_thread_cpu(int cpu_id) {
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return -EINVAL;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    return (rc == 0) ? 0 : -rc;
}

int dkv_numa_node_count(void) {
    DIR* dir = opendir("/sys/devices/system/node");
    if (!dir) return 1;
    int count = 0;
    struct dirent* ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        if (std::strncmp(ent->d_name, "node", 4) == 0 && ent->d_name[4] >= '0' && ent->d_name[4] <= '9') {
            ++count;
        }
    }
    closedir(dir);
    return count > 0 ? count : 1;
}

} // extern "C"
