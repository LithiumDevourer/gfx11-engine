// src/cuda/cu_moe_api.h — Pure C ABI for RTX 4070 Ti (sm_89) Static Expert Tier (CuMoePool).
//
// Zero HIP or CUDA headers included: safe to include from HIP TUs, C++ host TUs, and CUDA TUs.
// Loaded at runtime via dlopen("libgx_cuda_moe.so") ONLY when --cuda-moe is enabled (ldd_bad == 0).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GX_CU_API_VERSION 3
#define GX_CU_MAX_T 16
#define GX_CU_MAX_STREAMS 2
#define GX_CU_MAX_RANKS 16
#define GX_CU_MAX_TASKS 256

#define GX_CU_ACT_SWIGLU       0   // Qwen4: silu(gate) * up
#define GX_CU_ACT_RELU2_CLAMP  1   // NemoChonk: non-gated relu(clamp * tanh(up / clamp))^2 (gate_raw == NULL)
#define GX_CU_ACT_SWIGLU_CLAMP 2   // Hy4.1 / DeepSeek-V4.1 / GLM-5.3: silu(min(gate, clamp)) * clamp(up, -clamp, +clamp)

typedef struct GxCuModelDesc {
    int32_t n_layers;
    int32_t embd;        // MoE input/output dim: ActiveSpec::kMoeInputDim (768 NemoChonk, 1536 Hy4.1, 2560 QFN, 2048 35B)
    int32_t moe_inter;   // e.g. 4096 (NemoChonk), 1536 (Hy4.1), 640 (QFN), 512 (35B)
    int32_t top_k;       // e.g. 10 (NemoChonk/QFN), 16 (Hy4.1), 8 (35B)
    int32_t max_T;       // <= GX_CU_MAX_T (16)
    int32_t act_kind;    // GX_CU_ACT_* (0 default = SwiGLU for backwards safety with 5-field init)
    float   act_clamp;   // 16.0f (NemoChonk relu2_clamp), 10.0f (Hy4.1/DS-V4.1 swiglu_clamp), 0.0f (unclamped)
} GxCuModelDesc;

// One cold expert task in a layer batch (flat-token-batched, T <= 16).
// rank_plus1[t]: 1-based router rank (1..GX_CU_MAX_RANKS) for exact 0-ULP T=1 == T>=2
// router-rank reduction order in Stage B; 0 = unordered fallback (safe for zero-init callers).
typedef struct GxCuTask {
    int32_t  cu_slot;                     // Global slot returned by gx_cu_alloc_expert_slot()
    uint32_t tok_mask;                    // Bit t set if token t activates this expert
    float    weights[GX_CU_MAX_T];        // Router weight for token t
    uint8_t  rank_plus1[GX_CU_MAX_T];     // 1-based router slot (1..16) for token t, or 0
} GxCuTask;

typedef struct GxCuStats {
    int32_t  device_id;
    int32_t  sm_major;
    int32_t  sm_minor;
    char     device_name[128];
    uint64_t vram_total_bytes;
    uint64_t vram_budget_bytes;
    uint64_t vram_used_bytes;
    uint64_t resident_experts;
    uint64_t dispatch_calls;
    uint64_t dispatched_experts;
    uint64_t total_kernel_ns;
    uint64_t total_wait_ns;
    int32_t  max_kernel_regs;
    int32_t  total_spill_bytes;
} GxCuStats;

// Initialize CUDA Driver API context, load sm_89 PTX module, allocate static VRAM budget & streams.
// max_vram_bytes == 0 => auto-size to (free_vram - 800 MiB).
// Returns 0 on success, non-zero error code on failure.
int gx_cu_init(int device_id, uint64_t max_vram_bytes, const GxCuModelDesc* desc);

// Free all CUDA allocations, streams, and context cleanly.
void gx_cu_shutdown(void);

// Upload one expert's raw GGUF gate/up/down tensors into the static VRAM pool.
// Returns 0 on success (writing *out_slot >= 0), or ENOMEM (12) if VRAM budget is exhausted.
int gx_cu_alloc_expert_slot(
    int layer,
    const void* gate_raw, size_t gate_b, int gate_type, int gate_rb,
    const void* up_raw,   size_t up_b,   int up_type,   int up_rb,
    const void* down_raw, size_t down_b, int down_type, int down_rb,
    int32_t* out_slot);

// Finalize expert descriptor table upload to device VRAM (call once after all alloc_expert_slot calls).
int gx_cu_finalize_uploads(void);

// Asynchronous submit on stream_id (0 or 1):
//   x_in_host: [T][x_stride_floats] FP32 input activations (only first desc.embd floats per token read)
//   tasks[0..n_tasks-1]: active CUDA-resident expert tasks for this layer
// Copies x_in & tasks to pinned staging, launches fused Stage A (gate_up+SiLU) + Stage B (down+reduce),
// and queues async D2H of y_out[T][embd] into pinned staging.
int gx_cu_submit_async(
    int stream_id,
    int layer,
    int T,
    const float* x_in_host,
    int x_stride_floats,
    const GxCuTask* tasks,
    int n_tasks);

// Wait for stream_id completion and write (accumulate==0) or add (accumulate!=0) y_out[T][embd]
// into y_out_host[T][y_stride_floats].
int gx_cu_wait(
    int stream_id,
    int T,
    float* y_out_host,
    int y_stride_floats,
    int accumulate);

// Synchronous convenience wrapper (submit_async + wait).
int gx_cu_dispatch_sync(
    int stream_id,
    int layer,
    int T,
    const float* x_in_host,
    int x_stride_floats,
    const GxCuTask* tasks,
    int n_tasks,
    float* y_out_host,
    int y_stride_floats,
    int accumulate);

// Query pool stats and hardware cuFuncGetAttribute register/spill telemetry.
void gx_cu_query_stats(GxCuStats* out);

// Print per-kernel (regs, local/spill bytes, smem bytes) from cuFuncGetAttribute.
void gx_cu_dump_kernel_attrs(void);

// Last human-readable error message (thread-local or static).
const char* gx_cu_last_error(void);

#ifdef __cplusplus
}
#endif
