#pragma once

#include "params.h"
#include <cstdint>
#include <limits>

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

enum class FwdMode : uint8_t { Prefill, Decode };
enum class OutputFormat : uint8_t { FP8, INT8, BF16 };

struct Params {
    FwdMode mode;
    int arch;
    int s_q, s_kv, h_q, topk;
    float sm_scale, sm_scale_log2, rms_norm_eps;
    bool enable_q_norm;
    bool per_token_scale;
    OutputFormat output_format = OutputFormat::FP8;
    const void* q;
    const void* kv;
    const int32_t* indices;
    const int32_t* topk_length;
    const float* attn_sink;
    const int32_t* token_positions;
    const float* cos_sin_cache;
    int64_t stride_q_s_q;
    int64_t stride_kv_s_kv;
    int64_t stride_indices_s_q;
    int num_blocks, page_block_size;
    const void* extra_kv;
    const int32_t* extra_indices;
    const int32_t* extra_topk_length;
    int extra_num_blocks, extra_page_block_size, extra_topk;
    int64_t stride_extra_kv_block;
    int64_t stride_extra_indices_s_q;
    bool extra_fp4;
    bool v41_float_kv = kDefaultV41FloatKv;
    int n_wv_group, wv_group_size;
    uint8_t* out_fp8;
    uint32_t* out_sf;
    float* max_logits;
    float* lse;
    int64_t stride_out_sf_token, stride_out_sf_group, stride_out_sf_word;
    hggcStream_t stream;
    int d_qk = 512;
    int cache_bytes = 528;
};

inline bool has_h32n64_aligned_inputs(const Params& p) {
    const auto addresses = reinterpret_cast<uintptr_t>(p.q)
        | reinterpret_cast<uintptr_t>(p.indices)
        | reinterpret_cast<uintptr_t>(p.cos_sin_cache);
    return (addresses & 15) == 0 && p.stride_q_s_q % 8 == 0 && p.stride_indices_s_q % 4 == 0;
}

inline bool has_h32n64_narrow_kv_offsets(const Params& p) {
    const int64_t last_offset = (int64_t(p.s_kv) - 1) * p.stride_kv_s_kv;
    return last_offset > std::numeric_limits<int32_t>::min()
        && last_offset <= std::numeric_limits<int32_t>::max();
}

inline bool has_h64_prefill_u32_kv_byte_offsets(const Params& p) {
    constexpr int64_t max_offset = std::numeric_limits<int32_t>::max();
    constexpr int64_t last_column = 511;
    return p.s_kv > 0 && p.stride_kv_s_kv >= 512 && p.stride_kv_s_kv <= max_offset
        && (int64_t(p.s_kv) - 1) * p.stride_kv_s_kv <= max_offset - last_column;
}

inline bool has_h32n64_supported_softmax_scale(const Params& p) {
    // The split-D softmax scales masked scores set to negative infinity.
    return p.sm_scale_log2 >= std::numeric_limits<float>::min()
        && p.sm_scale_log2 <= std::numeric_limits<float>::max();
}

inline bool has_h64_resident_head_prefill_inputs(const Params& p) {
    constexpr int max_stride = std::numeric_limits<int>::max();
    return p.arch == 89 && p.d_qk == 512 && p.h_q == 64
        && !p.enable_q_norm && p.per_token_scale && p.output_format == OutputFormat::FP8
        && has_h32n64_supported_softmax_scale(p)
        && p.topk_length == nullptr && p.s_kv > 0
        && has_h32n64_aligned_inputs(p) && (reinterpret_cast<uintptr_t>(p.kv) & 15) == 0
        && p.stride_q_s_q >= 64 * 512 && p.stride_q_s_q <= max_stride
        && p.stride_kv_s_kv >= 512 && p.stride_kv_s_kv <= max_stride && p.stride_kv_s_kv % 8 == 0
        && p.stride_indices_s_q >= p.topk && p.stride_indices_s_q <= max_stride
        && has_h32n64_narrow_kv_offsets(p);
}

inline bool use_h64_resident_head_prefill(const Params& p) {
    return ((p.topk == 640 && p.s_q >= 20) || (p.topk == 1024 && p.s_q == 48))
        && has_h64_resident_head_prefill_inputs(p);
}

inline bool use_h32n64_splitd_prefill(const Params& p) {
    // On the 39-SM M890P2, the split-head wave count and HS64's
    // persistent-launch threshold determine where Split-P wins for each TopK.
    int small_q_limit, persistent_q_limit;
    switch (p.topk) {
        case 512: small_q_limit = 19; persistent_q_limit = 58; break;
        case 640: small_q_limit = 19; persistent_q_limit = 56; break;
        case 1024: small_q_limit = 19; persistent_q_limit = 46; break;
        default: return false;
    }
    const bool supported_rows = (p.s_q > 0 && p.s_q <= small_q_limit)
        || (p.s_q >= 40 && p.s_q <= persistent_q_limit);
    constexpr int max_stride = std::numeric_limits<int>::max();
    const bool supported = p.arch == 89 && p.d_qk == 512 && p.h_q == 64
        && supported_rows && p.s_kv > 0
        && !p.enable_q_norm && p.per_token_scale && p.output_format == OutputFormat::FP8
        && has_h32n64_supported_softmax_scale(p)
        && p.topk_length == nullptr && (reinterpret_cast<uintptr_t>(p.kv) & 15) == 0
        && p.stride_kv_s_kv % 8 == 0 && p.stride_q_s_q <= max_stride
        && p.stride_kv_s_kv <= max_stride && p.stride_indices_s_q <= max_stride;
    if (!supported) return false;
    // Keep the wide-offset split-D fallback for K640/Q8.
    if (p.topk == 640 && p.s_q == 8) return true;
    return has_h32n64_narrow_kv_offsets(p) &&
        (has_h32n64_aligned_inputs(p) || (p.topk == 640 && p.s_q <= 19));
}

// Keep output-format choices constant inside kernels while the host API selects
// the format for each call through the existing quantization parameters.
template<bool PerTokenScale>
struct OutputParams : Params {
    static constexpr bool per_token_scale = PerTokenScale;
};

template<FwdMode Mode, int Heads, bool EnableNorm, bool ExtraFP4>
void run_fused_norm_rope_attn_rope_cast_fwd_kernel(const Params& params);

template<bool EnableNorm>
void run_fused_norm_rope_attn_rope_cast_prefill_hs64(const Params& params);

template<bool EnableNorm>
void run_fused_norm_rope_attn_rope_cast_prefill_h128(const Params& params);

template<bool Norm>
void run_fused_norm_rope_attn_rope_cast_prefill_small(const Params& params);

void run_fused_norm_rope_attn_rope_cast_prefill_h64_k128(const Params& params);
void run_fused_norm_rope_attn_rope_cast_prefill_h64_k640(const Params& params);
void run_fused_norm_rope_attn_rope_cast_prefill_h64_k640_large(const Params& params);
void run_fused_norm_rope_attn_rope_cast_prefill_h64_k640_small(const Params& params);

struct SplitKVParams {
    int* tile_scheduler_metadata;
    int* num_splits;
    int num_sm_parts;
    float* lse_accum;
    float* o_accum;
};

template<int Heads, bool EnableNorm, bool ExtraFP4>
void run_fused_norm_rope_attn_rope_cast_decode_splitkv_kernel(
    const Params& params, const SplitKVParams& splitkv);

template<bool Norm>
bool run_fused_norm_rope_attn_rope_cast_decode_native_wi(
    const Params& params, const SplitKVParams& splitkv);

}
