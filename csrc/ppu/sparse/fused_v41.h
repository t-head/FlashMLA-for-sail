#pragma once

#include "params.h"
#include <cstdint>
#include <limits>

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

enum class FwdMode : uint8_t { Prefill, Decode };
enum class OutputFormat : uint8_t { FP8, INT8, BF16 };

constexpr int kV32QKDim = 576;
constexpr int kV32KVBytesPerToken = 656;
constexpr int kV40KVBytesPerToken = 584;
constexpr int kV41KVBytesPerToken = 528;
constexpr int kV41Extra4BitKVBytesPerToken = 288;

struct Params {
    FwdMode mode;
    int arch;
    int s_q, s_kv, h_q, topk;
    float sm_scale, sm_scale_log2, rms_norm_eps;
    bool enable_q_norm;
    bool per_token_scale;
    OutputFormat output_format = OutputFormat::FP8;
    float q_scale = 1.f, kv_scale = 1.f; // Native E4M3 scalar dequantization scales.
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
    int cache_bytes = kV41KVBytesPerToken;

    bool is_v32() const { return cache_bytes == kV32KVBytesPerToken; }
    bool is_v40() const { return cache_bytes == kV40KVBytesPerToken; }
    bool is_v41() const { return cache_bytes == kV41KVBytesPerToken; }
    bool is_sm80_v32() const { return arch == 80 && is_v32(); }
};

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

void dispatch_fused_prefill(const Params& p, int sm_count);
void run_fused_prefill_hs64_wide_offsets(const Params& p);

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
