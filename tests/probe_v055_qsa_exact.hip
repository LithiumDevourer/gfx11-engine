// tests/probe_v055_qsa_exact.hip — Standalone gfx1100 ISA & Descriptor Probe for v0.5.5 Track P2:
// Instantiates EVERY v0.5.5 QSA kernel (`QSA_QUAD<16/32>`, `QSA_DPF<16/32>`, `QSA_PREFILTER<QT=1/2>`)
// with `-DGX_KACQ_ENABLE` so `tools/readelf_desc.py` and `llvm-objdump` verify offline on laptop:
//   - 0 VGPR spills, 0 priv (scratch_segment_size == 0)
//   - max_lds <= 32,768 B across ALL kernels
//   - 0 AMDGPUPromoteAlloca, 0 grid barriers
//   - 100% GX_KACQ() (`buffer_gl1_inv`, `buffer_gl0_inv`, `s_gl1_inv`, `s_dcache_inv`)
//   - Real `v_dot4_i32_i8` in `k_dpf_mark_v055` (`GUARDRAILS §1.8`)
//
// Compile (offline laptop, single-file ISA probe):
//   /opt/rocm/lib/llvm/bin/clang++ -O3 -std=c++20 --offload-arch=gfx1100 \
//     --rocm-path=/opt/rocm -DGX_KACQ_ENABLE -Isrc -I/opt/rocm/include \
//     tests/probe_v055_qsa_exact.hip -o /tmp/probe_v055_qsa_exact -L/opt/rocm/lib -lamdhip64
#include "core/own_dispatch_s50.hpp"
#include "kernels/qsa_exact_prefilter_v055.hip"
#include "mtp/df2_ddtree_v045.hpp"

namespace gx {
namespace v055_qsa {

// Explicit instantiations covering every NQ_MAX={16,32}, IS_TREE={false,true}, QT={1,2} kernel
template __global__ void k_qsa_quad_v055<16, false, V055NullTreeMeta>(
    const __half*, const float*, const float*, const int*, int, int, int, float*,
    const V055NullTreeMeta*, const __half*);
template __global__ void k_qsa_quad_v055<32, false, V055NullTreeMeta>(
    const __half*, const float*, const float*, const int*, int, int, int, float*,
    const V055NullTreeMeta*, const __half*);
template __global__ void k_qsa_quad_v055<16, true, gx::v045::DynTreeMeta>(
    const __half*, const float*, const float*, const int*, int, int, int, float*,
    const gx::v045::DynTreeMeta*, const __half*);
template __global__ void k_qsa_quad_v055<32, true, gx::v045::DynTreeMeta>(
    const __half*, const float*, const float*, const int*, int, int, int, float*,
    const gx::v045::DynTreeMeta*, const __half*);

template __global__ void k_dpf_convert_v055<false, V055NullTreeMeta>(
    const __half*, uint8_t*, const int*, int, int, const int32_t*, const int32_t*,
    const V055NullTreeMeta*);
template __global__ void k_dpf_convert_v055<true, gx::v045::DynTreeMeta>(
    const __half*, uint8_t*, const int*, int, int, const int32_t*, const int32_t*,
    const gx::v045::DynTreeMeta*);

template __global__ void k_dpf_rescore_v055<16, false, V055NullTreeMeta>(
    const __half*, const float*, const float*, const int*, int, int, int, float*,
    const int32_t*, const int32_t*, const int32_t*, int*, const V055NullTreeMeta*, const __half*);
template __global__ void k_dpf_rescore_v055<32, false, V055NullTreeMeta>(
    const __half*, const float*, const float*, const int*, int, int, int, float*,
    const int32_t*, const int32_t*, const int32_t*, int*, const V055NullTreeMeta*, const __half*);
template __global__ void k_dpf_rescore_v055<16, true, gx::v045::DynTreeMeta>(
    const __half*, const float*, const float*, const int*, int, int, int, float*,
    const int32_t*, const int32_t*, const int32_t*, int*, const gx::v045::DynTreeMeta*, const __half*);
template __global__ void k_dpf_rescore_v055<32, true, gx::v045::DynTreeMeta>(
    const __half*, const float*, const float*, const int*, int, int, int, float*,
    const int32_t*, const int32_t*, const int32_t*, int*, const gx::v045::DynTreeMeta*, const __half*);

template __global__ void k_dpf_thr_v055<false, V055NullTreeMeta>(
    const int*, int, int*, float*, const float*, const V055NullTreeMeta*);
template __global__ void k_dpf_thr_v055<true, gx::v045::DynTreeMeta>(
    const int*, int, int*, float*, const float*, const gx::v045::DynTreeMeta*);

template __global__ void k_dpf_mark_v055<16, false, V055NullTreeMeta>(
    const uint8_t*, const int*, int, int, int, const float*, uint32_t*, int,
    int32_t*, const int32_t*, const V055NullTreeMeta*);
template __global__ void k_dpf_mark_v055<32, false, V055NullTreeMeta>(
    const uint8_t*, const int*, int, int, int, const float*, uint32_t*, int,
    int32_t*, const int32_t*, const V055NullTreeMeta*);
template __global__ void k_dpf_mark_v055<16, true, gx::v045::DynTreeMeta>(
    const uint8_t*, const int*, int, int, int, const float*, uint32_t*, int,
    int32_t*, const int32_t*, const gx::v045::DynTreeMeta*);
template __global__ void k_dpf_mark_v055<32, true, gx::v045::DynTreeMeta>(
    const uint8_t*, const int*, int, int, int, const float*, uint32_t*, int,
    int32_t*, const int32_t*, const gx::v045::DynTreeMeta*);

template __global__ void k_dpf_select_gvr_v055<false, V055NullTreeMeta>(
    const float*, const int*, int, int, int, const int32_t*, const int32_t*, int*, int*, int*,
    const V055NullTreeMeta*);
template __global__ void k_dpf_select_gvr_v055<true, gx::v045::DynTreeMeta>(
    const float*, const int*, int, int, int, const int32_t*, const int32_t*, int*, int*, int*,
    const gx::v045::DynTreeMeta*);

template __global__ void k_pf_approx_v055<1>(
    const __half*, const float*, int, int, int, int, float*, float*, float*);
template __global__ void k_pf_approx_v055<2>(
    const __half*, const float*, int, int, int, int, float*, float*, float*);

}  // namespace v055_qsa
}  // namespace gx

int main(int argc, char** argv) {
    int dev = (argc > 1) ? std::atoi(argv[1]) : 0;
    return gx::v055_qsa::run_qsa_exact_selftest(dev);
}
