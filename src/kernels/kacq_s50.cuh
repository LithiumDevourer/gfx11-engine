// src/kernels/kacq_s50.cuh — Stage §50.2 Rev4: In-Kernel Agent Acquire Prologue for Own-Packet AQL Dispatch
//
// Strictly Neon-authored, inspired by Strata-rdna3 `include/strata/kernels/kacq.cuh` (Apache-2.0 lineage).
//
// Compiled ONLY into Qwen4-35B builds (`-DGX_KACQ_ENABLE`, ROCm 10.2 `gfx1100`).
// On QFN (`build/test_tp2_fast`), `GX_KACQ()` expands to empty so QFN code objects & 82-spill sum stay untouched.
//
// When launched from `OwnDispatch` (`src/core/own_dispatch_s50.hpp`), byte 24 of the code-object-v5
// hidden implicitarg block holds `GX_KACQ_MAGIC`, so each wave executes agent-scope L0/GL1/scalar-cache
// invalidations (`buffer_gl1_inv; buffer_gl0_inv; s_gl1_inv; s_dcache_inv`) allowing the AQL packet to
// drop its command-processor `HSA_FENCE_SCOPE_AGENT` acquire stall (`HSA_FENCE_SCOPE_NONE`).
// When launched via normal `hipGraphLaunch`, prefill, or `GX_OWN_DISPATCH=0`, byte 24 != magic so the
// kernel pays only one scalar load + branch and keeps the packet's CP acquire.
#pragma once

#define GX_KACQ_MAGIC 0x5175616B61637121ull
#define GX_KACQ_MAGIC_OFFSET 24

#if defined(GX_KACQ_ENABLE) && defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define GX_KACQ()                                                                                       \
    do {                                                                                                \
        if (((const unsigned long long*)__builtin_amdgcn_implicitarg_ptr())[GX_KACQ_MAGIC_OFFSET / 8] == \
            GX_KACQ_MAGIC) {                                                                            \
            asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_gl1_inv\n\ts_dcache_inv" ::: "memory"); \
        }                                                                                               \
    } while (0)
#define GX_KACQ_IF(...)                           \
    do {                                          \
        if constexpr (__VA_ARGS__) { GX_KACQ(); } \
    } while (0)
#else
#define GX_KACQ()
#define GX_KACQ_IF(...)
#endif
