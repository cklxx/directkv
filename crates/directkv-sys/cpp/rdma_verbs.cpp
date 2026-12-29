#include "directkv_sys.h"

#include <cerrno>
#include <cstring>
#include <dlfcn.h>
#include <mutex>

// Minimal ABI-compatible forward declarations for libibverbs.so.1 (v1.14 / rdma-core)
// loaded dynamically via dlopen so builds succeed even without libibverbs-dev headers
// while transparently activating hardware IB/RoCE Verbs when HCAs exist on the host.
namespace {

struct ibv_device_compat {
    void* _ops_pad[2];
    int   node_type;
    int   transport_type;
    char  name[64];
    char  dev_name[64];
    char  dev_path[256];
    char  ibdev_path[256];
};

struct ibv_context_compat;
struct ibv_pd_compat;

struct ibv_mr_compat {
    ibv_context_compat* context;
    ibv_pd_compat*      pd;
    void*               addr;
    size_t              length;
    uint32_t            handle;
    uint32_t            lkey;
    uint32_t            rkey;
};

constexpr int kIbvAccessLocalWrite = 1;
constexpr int kIbvAccessRemoteRead = (1 << 2);

using fn_get_device_list  = ibv_device_compat** (*)(int* num_devices);
using fn_free_device_list = void (*)(ibv_device_compat** list);
using fn_get_device_name  = const char* (*)(ibv_device_compat* dev);
using fn_get_device_guid  = uint64_t (*)(ibv_device_compat* dev);
using fn_open_device      = ibv_context_compat* (*)(ibv_device_compat* dev);
using fn_close_device     = int (*)(ibv_context_compat* ctx);
using fn_alloc_pd         = ibv_pd_compat* (*)(ibv_context_compat* ctx);
using fn_dealloc_pd       = int (*)(ibv_pd_compat* pd);
using fn_reg_mr           = ibv_mr_compat* (*)(ibv_pd_compat* pd, void* addr, size_t len, int access);
using fn_dereg_mr         = int (*)(ibv_mr_compat* mr);

struct VerbsApi {
    void* handle = nullptr;
    fn_get_device_list  get_device_list  = nullptr;
    fn_free_device_list free_device_list = nullptr;
    fn_get_device_name  get_device_name  = nullptr;
    fn_get_device_guid  get_device_guid  = nullptr;
    fn_open_device      open_device      = nullptr;
    fn_close_device     close_device     = nullptr;
    fn_alloc_pd         alloc_pd         = nullptr;
    fn_dealloc_pd       dealloc_pd       = nullptr;
    fn_reg_mr           reg_mr           = nullptr;
    fn_dereg_mr         dereg_mr         = nullptr;
    bool ready = false;
    std::once_flag once;

    bool init() {
        std::call_once(once, [this]() { this->load(); });
        return ready;
    }

    void load() {
        void* h = dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) {
            h = dlopen("libibverbs.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!h) return;

        // Resolve every symbol into locals before publishing anything into the
        // shared struct, so concurrent callers never observe partial function tables.
        auto l_get_device_list =
            reinterpret_cast<fn_get_device_list>(dlsym(h, "ibv_get_device_list"));
        auto l_free_device_list =
            reinterpret_cast<fn_free_device_list>(dlsym(h, "ibv_free_device_list"));
        auto l_get_device_name =
            reinterpret_cast<fn_get_device_name>(dlsym(h, "ibv_get_device_name"));
        auto l_get_device_guid =
            reinterpret_cast<fn_get_device_guid>(dlsym(h, "ibv_get_device_guid"));
        auto l_open_device =
            reinterpret_cast<fn_open_device>(dlsym(h, "ibv_open_device"));
        auto l_close_device =
            reinterpret_cast<fn_close_device>(dlsym(h, "ibv_close_device"));
        auto l_alloc_pd =
            reinterpret_cast<fn_alloc_pd>(dlsym(h, "ibv_alloc_pd"));
        auto l_dealloc_pd =
            reinterpret_cast<fn_dealloc_pd>(dlsym(h, "ibv_dealloc_pd"));
        auto l_reg_mr =
            reinterpret_cast<fn_reg_mr>(dlsym(h, "ibv_reg_mr"));
        auto l_dereg_mr =
            reinterpret_cast<fn_dereg_mr>(dlsym(h, "ibv_dereg_mr"));

        if (!l_get_device_list || !l_free_device_list || !l_open_device ||
            !l_close_device || !l_alloc_pd || !l_dealloc_pd || !l_reg_mr ||
            !l_dereg_mr) {
            dlclose(h);
            handle = nullptr;
            return;
        }

        get_device_list  = l_get_device_list;
        free_device_list = l_free_device_list;
        get_device_name  = l_get_device_name;
        get_device_guid  = l_get_device_guid;
        open_device      = l_open_device;
        close_device     = l_close_device;
        alloc_pd         = l_alloc_pd;
        dealloc_pd       = l_dealloc_pd;
        reg_mr           = l_reg_mr;
        dereg_mr         = l_dereg_mr;
        handle = h;
        ready = true;
    }
};

static VerbsApi& verbs_api() {
    static VerbsApi api;
    return api;
}

} // namespace

struct DkvIbContext {
    ibv_context_compat* ctx = nullptr;
    ibv_pd_compat*      pd  = nullptr;
    ibv_mr_compat*      mr  = nullptr;
};

extern "C" {

int dkv_rdma_probe_devices(DkvRdmaDeviceInfo* out_devs, int max_devs) {
    if (!out_devs && max_devs > 0) return -EINVAL;
    if (max_devs < 0) max_devs = 0;
    auto& api = verbs_api();
    if (!api.init()) {
        return -ENOENT;
    }

    int num = 0;
    ibv_device_compat** list = api.get_device_list(&num);
    if (!list) {
        return 0;
    }

    int count = (num < max_devs) ? num : max_devs;
    for (int i = 0; i < count; ++i) {
        std::memset(&out_devs[i], 0, sizeof(DkvRdmaDeviceInfo));
        const char* name = api.get_device_name ? api.get_device_name(list[i]) : list[i]->name;
        if (name) {
            std::strncpy(out_devs[i].name, name, sizeof(out_devs[i].name) - 1);
        }
        out_devs[i].node_guid      = api.get_device_guid ? api.get_device_guid(list[i]) : 0;
        out_devs[i].transport_type = list[i]->transport_type;
        out_devs[i].available      = 1;
    }

    api.free_device_list(list);
    return (out_devs != nullptr && max_devs > 0) ? count : num;
}

DkvIbContext* dkv_rdma_open_and_reg(int dev_index, void* addr, size_t len, uint32_t* out_lkey, uint32_t* out_rkey) {
    if (!addr || len == 0) return nullptr;
    auto& api = verbs_api();
    if (!api.init()) return nullptr;

    int num = 0;
    ibv_device_compat** list = api.get_device_list(&num);
    if (!list || dev_index < 0 || dev_index >= num) {
        if (list) api.free_device_list(list);
        return nullptr;
    }

    ibv_context_compat* ctx = api.open_device(list[dev_index]);
    api.free_device_list(list);
    if (!ctx) return nullptr;

    ibv_pd_compat* pd = api.alloc_pd(ctx);
    if (!pd) {
        api.close_device(ctx);
        return nullptr;
    }

    int access = kIbvAccessLocalWrite | kIbvAccessRemoteRead;
    ibv_mr_compat* mr = api.reg_mr(pd, addr, len, access);
    if (!mr) {
        api.dealloc_pd(pd);
        api.close_device(ctx);
        return nullptr;
    }

    if (out_lkey) *out_lkey = mr->lkey;
    if (out_rkey) *out_rkey = mr->rkey;

    auto* out = new DkvIbContext();
    out->ctx = ctx;
    out->pd  = pd;
    out->mr  = mr;
    return out;
}

void dkv_rdma_close(DkvIbContext* c) {
    if (!c) return;
    auto& api = verbs_api();
    if (c->mr)  api.dereg_mr(c->mr);
    if (c->pd)  api.dealloc_pd(c->pd);
    if (c->ctx) api.close_device(c->ctx);
    delete c;
}

} // extern "C"
