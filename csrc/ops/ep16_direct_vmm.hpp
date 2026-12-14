#pragma once

#include <acl/acl.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>
#include <deep_ep/layout/ep/direct_stripe.hpp>
#include <deep_ep/layout/ep/expert_batch.hpp>

namespace deepep::ep16_direct {
inline void check_vmm(aclError rc, const char* op)
{
    if (rc != ACL_SUCCESS) throw std::runtime_error(std::string(op) + ": ACL " + std::to_string(rc));
}

struct Mapping {
    aclrtDrvMemHandle handle = nullptr;
    void* va = nullptr;
    bool mapped = false;
    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    void map(size_t bytes)
    {
        check_vmm(aclrtReserveMemAddress(&va, bytes, 0, nullptr, 1), "reserve EP16 VA");
        check_vmm(aclrtMapMem(va, bytes, 0, handle, 0), "map EP16 HBM");
        mapped = true;
    }
    void close()
    {
        if (mapped) {
            check_vmm(aclrtUnmapMem(va), "unmap EP16 VA");
            mapped = false;
        }
        if (va) {
            check_vmm(aclrtReleaseMemAddress(va), "release EP16 VA");
            va = nullptr;
        }
        if (handle) {
            check_vmm(aclrtFreePhysical(handle), "release EP16 HBM handle");
            handle = nullptr;
        }
    }
    ~Mapping()
    {
        if (mapped) aclrtUnmapMem(va);
        if (va) aclrtReleaseMemAddress(va);
        if (handle) aclrtFreePhysical(handle);
    }
};

// 同一目标的两条路径使用独立 backing；没有两个导入句柄争用同一块物理内存的选路属性。
class Arena {
    std::array<Mapping, 2> local_;
    std::array<std::array<Mapping, 2>, 16> remote_;
    std::array<size_t, 2> bytes_{};
    int device_ = -1;
    bool connected_ = false;

public:
    Arena(uint32_t capacity, uint32_t experts, uint32_t stride, bool expert_layout = false)
    {
        if (!capacity || capacity > 256 || experts < 16 || experts > 1024 || experts % 16 || !stride ||
            stride > 255U * 512U || stride % 512U)
            throw std::invalid_argument("invalid EP16 LL wire dimensions");
        check_vmm(aclrtGetDevice(&device_), "get EP16 device");
        aclrtPhysicalMemProp prop{};
        prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
        prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
        prop.memAttr = ACL_HBM_MEM_HUGE;
        prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        size_t page = 0;
        check_vmm(aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &page),
                  "get EP16 VMM granularity");
        if (!page) throw std::runtime_error("invalid EP16 VMM granularity");
        for (unsigned rail = 0; rail < 2; ++rail) {
            const size_t slots = expert_layout ? deep_ep::ep16_direct::expert_slots(capacity, experts, rail)
                : deep_ep::ep16_direct::slots_per_bank(uint64_t(capacity) * experts, rail);
            const size_t need = 2 * slots * stride;
            bytes_[rail] = (need + page - 1) / page * page;
            auto& m = local_[rail];
            check_vmm(aclrtMallocPhysical(&m.handle, bytes_[rail], &prop, 0), "allocate EP16 HBM");
            m.map(bytes_[rail]);
            check_vmm(aclrtMemset(m.va, bytes_[rail], 0, bytes_[rail]), "initialize both LL flag banks");
        }
    }

    std::array<uint64_t, 2> export_to(std::vector<int32_t> pids)
    {
        if (pids.size() != 16) throw std::invalid_argument("expected 16 EP16 process IDs");
        std::array<uint64_t, 2> handles{};
        for (unsigned rail = 0; rail < 2; ++rail) {
            check_vmm(aclrtMemExportToShareableHandle(local_[rail].handle, ACL_MEM_HANDLE_TYPE_NONE, 0, &handles[rail]),
                      "export local EP16 handle");
            check_vmm(aclrtMemSetPidToShareableHandle(handles[rail], pids.data(), pids.size()), "allow EP16 peer PIDs");
        }
        return handles;
    }

    std::array<std::array<uint64_t, 2>, 16> connect(const std::array<std::array<uint64_t, 2>, 16>& handles,
                                                    uint32_t rank, bool striped)
    {
        if (rank >= 16 || connected_) throw std::invalid_argument("invalid EP16 peer setup");
        connected_ = true;
        std::array<std::array<uint64_t, 2>, 16> table{};
        for (uint32_t peer = 0; peer < 16; ++peer) {
            for (unsigned rail = 0; rail < 2; ++rail) {
                if (peer == rank) {
                    table[peer][rail] = reinterpret_cast<uint64_t>(local_[rail].va);
                    continue;
                }
                auto& m = remote_[peer][rail];
                check_vmm(aclrtMemImportFromShareableHandle(handles[peer][rail], device_, &m.handle),
                          "import EP16 peer");
                const auto link = deep_ep::ep16_direct::one_port(rank, peer, rail, striped)
                                      ? ACL_RT_MEM_ACCESS_UB_ONE_PORT_PATH
                                      : ACL_RT_MEM_ACCESS_UB_MULTI_PORT_PATH;
                check_vmm(aclrtMemMapSetLink(m.handle, link), "set EP16 peer link (no fallback)");
                m.map(bytes_[rail]);
                table[peer][rail] = reinterpret_cast<uint64_t>(m.va);
            }
        }
        return table;
    }
    void release_peers()
    {
        for (auto& peer : remote_)
            for (auto& mapping : peer) mapping.close();
    }
    void release_local()
    {
        for (auto& mapping : local_) mapping.close();
    }
};

inline void bind(pybind11::module_& module)
{
    module.def("ep16_direct_pid", [] {
        int32_t pid = 0;
        check_vmm(aclrtDeviceGetBareTgid(&pid), "get EP16 process ID");
        return pid;
    });
    pybind11::class_<Arena>(module, "Ep16DirectArena")
        .def(pybind11::init<uint32_t, uint32_t, uint32_t, bool>(), pybind11::arg("capacity"),
             pybind11::arg("experts"), pybind11::arg("stride"), pybind11::arg("expert_layout") = false)
        .def("export_to", &Arena::export_to)
        .def("connect", &Arena::connect)
        .def("release_peers", &Arena::release_peers)
        .def("release_local", &Arena::release_local);
}
}  // namespace deepep::ep16_direct
