// gfx11-engine :: common/device_info.hpp
// Device topology probe and facts.  Pure HIP (ROCm core-10.2).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace gx {

struct DevFacts {
    int id = -1;
    std::string name;
    std::string gcn;
    int cu = 0;                   ///< compute units (2 x WGP on RDNA3 gfx11xx)
    int wgp = 0;                  ///< workgroup processors (HIP multiProcessorCount on RDNA3)
    int max_threads_per_cu = 0;
    size_t shared_per_block = 0;
    size_t shared_per_block_optin = 0;
    size_t shared_per_cu = 0;
    int l2_bytes = 0;
    size_t total_global = 0;
    size_t free_before_init = 0;  ///< hipMemGetInfo right after init (driver reservations taken)
    size_t free_usable = 0;       ///< hipMemGetInfo after a 1 GiB touch-and-free cycle
    int memory_clock_khz = 0;
    int memory_bus_bits = 0;
    int pci_bus = -1, pci_dev = -1, pci_domain = -1;
    int is_large_bar = -1;
    int integrated = 0;
    std::string bar_bytes;        ///< decoded from /sys/bus/pci/devices/<bdf>/resource (BAR0 size)
};

inline const char* hip_err(hipError_t e) { return hipGetErrorName(e); }

inline bool probe_device(int i, DevFacts& f, std::string& err) {
    hipDeviceProp_t p{};
    hipError_t e = hipGetDeviceProperties(&p, i);
    if (e != hipSuccess) { err = std::string("hipGetDeviceProperties: ") + hip_err(e); return false; }
    f.id = i;
    f.name = p.name;
    f.gcn = p.gcnArchName;
    if (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 && p.multiProcessorCount <= 64) {
        f.wgp = p.multiProcessorCount;
        f.cu = p.multiProcessorCount * 2;
    } else {
        f.cu = p.multiProcessorCount;
        f.wgp = f.cu / 2;
    }
    f.max_threads_per_cu = p.maxThreadsPerMultiProcessor;
    f.shared_per_block = p.sharedMemPerBlock;
    f.shared_per_block_optin = p.sharedMemPerBlockOptin;
    f.shared_per_cu = p.sharedMemPerMultiprocessor;
    f.l2_bytes = p.l2CacheSize;
    f.total_global = p.totalGlobalMem;
    f.memory_clock_khz = p.memoryClockRate;
    f.memory_bus_bits = p.memoryBusWidth;
    f.pci_bus = p.pciBusID;
    f.pci_dev = p.pciDeviceID;
    f.pci_domain = p.pciDomainID;
    f.is_large_bar = p.isLargeBar;
    f.integrated = p.integrated;

    char bdf[64];
    std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.0", f.pci_domain, f.pci_bus, f.pci_dev);
    char path[256];
    std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/resource", bdf);
    if (FILE* fp = std::fopen(path, "rb")) {
        unsigned long long start = 0, end = 0, flags = 0;
        if (std::fscanf(fp, "%llx %llx %llx", &start, &end, &flags) == 3 && end >= start) {
            const unsigned long long bytes = end - start + 1;
            char buf[64];
            std::snprintf(buf, sizeof buf, "%llu", bytes);
            f.bar_bytes = buf;
        }
        std::fclose(fp);
    }
    if (f.bar_bytes.empty()) f.bar_bytes = "unknown";
    return true;
}

struct P2PFacts {
    int can[2][2] = {{0, 0}, {0, 0}};
    int access_supported = -1;
    int native_atomic = -1;
    int perf_rank = -1;
    int hip_array = -1;
    int enable_rc = -1;
    int alloc_rc = -1;
    int memcpy_rc = -1;
    double memcpy_gbs = 0.0;
};

}  // namespace gx
