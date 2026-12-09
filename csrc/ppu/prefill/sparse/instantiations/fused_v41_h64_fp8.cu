// Use the PPU1.5 E4M3 MMA atom and its swizzled shared-memory layout in this TU.
#if defined(ACOMPUTE_VERSION)
#undef ACOMPUTE_VERSION
#endif
#define ACOMPUTE_VERSION 10500

#include "api/common.h"
#include "ppu/sparse/fused_v41.h"
#include "ppu/prefill/sparse/fused_v41_prefill_fp8.cuh"

#include "ppu/prefill/sparse/fused_v41_prefill_fp8_pipeline.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

template<bool EnableNorm>
void run_fused_norm_rope_attn_rope_cast_prefill_hs64_fp8(const Params& p, void* debug_dump) {
    TORCH_CHECK(p.mode == FwdMode::Prefill && p.arch == 89 && p.h_q == 64,
                "fp8_compute requires the H64 five-in-one prefill path on sm89");
    TORCH_CHECK(p.per_token_scale,
                "fp8_compute requires per-token FP32 output scales (num_per_channels=4096)");
    TORCH_CHECK(p.topk >= 0 && p.topk <= 5312,
                "fp8_compute prefill topk must be within [0, 5312]");
    TORCH_CHECK(p.stride_kv_s_kv == 512,
                "fp8_compute expects the dense E4M3 workspace (row stride 512)");
    TORCH_CHECK(p.wv_group_size == 8 && p.n_wv_group == 8);
    if (p.s_q == 0) return;
    auto* out_sf = reinterpret_cast<float*>(p.out_sf);
    constexpr int BM = 64;
    const bool vector_io = !EnableNorm && p.s_q >= 512 && !debug_dump &&
        reinterpret_cast<uintptr_t>(p.q) % 16 == 0 && p.stride_q_s_q % 8 == 0;
    if (vector_io && p.topk == 128) {
        fp8_prefill::launch_fused_prefill_fp8<BM, false, 128, true>(
            p.q, p.kv, p.indices, p.topk_length, p.attn_sink, p.token_positions, p.cos_sin_cache,
            p.out_fp8, out_sf, p.max_logits, p.lse, p.sm_scale_log2, p.rms_norm_eps, p.topk,
            p.s_kv, p.s_q, p.n_wv_group, p.stride_q_s_q, p.stride_indices_s_q, p.stream);
    } else if (vector_io && p.topk > 128 && p.topk <= 640) {
        auto kernel = prefill_pipeline::fused_prefill_fp8_pipeline;
        constexpr int bytes = prefill_pipeline::SharedBytes;
        C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
        kernel<<<p.s_q, prefill_pipeline::Threads, bytes, p.stream>>>(p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (p.topk <= 2176) {
        fp8_prefill::launch_fused_prefill_fp8<BM, EnableNorm, 2176>(
            p.q, p.kv, p.indices, p.topk_length, p.attn_sink, p.token_positions, p.cos_sin_cache,
            p.out_fp8, out_sf, p.max_logits, p.lse, p.sm_scale_log2, p.rms_norm_eps, p.topk,
            p.s_kv, p.s_q, p.n_wv_group, p.stride_q_s_q, p.stride_indices_s_q,
            p.stream, debug_dump);
    } else {
        // Wide sparse rows keep the same kernel; only the index staging grows,
        // which drops the launch to one CTA per CU.
        fp8_prefill::launch_fused_prefill_fp8<BM, EnableNorm, 5312>(
            p.q, p.kv, p.indices, p.topk_length, p.attn_sink, p.token_positions, p.cos_sin_cache,
            p.out_fp8, out_sf, p.max_logits, p.lse, p.sm_scale_log2, p.rms_norm_eps, p.topk,
            p.s_kv, p.s_q, p.n_wv_group, p.stride_q_s_q, p.stride_indices_s_q,
            p.stream, debug_dump);
    }
}

template void run_fused_norm_rope_attn_rope_cast_prefill_hs64_fp8<false>(const Params&, void*);
template void run_fused_norm_rope_attn_rope_cast_prefill_hs64_fp8<true>(const Params&, void*);

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
