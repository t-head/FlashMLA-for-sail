// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cutlass/numeric_types.h>
#include "ppuxx/decode/combine/fused_v41.h"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

// Native WI, HeadSplit and SplitKV receive flattened tokens with per-query lengths.
template<int Heads, int HeadDim = 512>
inline void init_fused_decode(Flash_fwd_params& p, const Params& params,
                              int main_bytes, int extra_bytes, bool has_extra,
                              const SplitKVParams* schedule = nullptr) {
    p.b = params.s_q;
    p.q_orig = 1;
    p.seqlen_q = p.h_q = p.ngroups = Heads;
    p.d = HeadDim;
    p.d_v = 512;
    p.h = p.h_h_k_ratio = 1;
    p.scale_softmax = params.sm_scale;
    p.scale_softmax_log2 = params.sm_scale_log2;
    p.q_ptr = const_cast<void*>(params.q);
    p.k_ptr = const_cast<void*>(params.kv);
    p.indices_ptr = const_cast<int*>(params.indices);
    p.topk_len_ptr = const_cast<int*>(params.topk_length);
    p.attn_sink_ptr = const_cast<float*>(params.attn_sink);
    p.q_batch_stride = params.stride_q_s_q;
    p.q_row_stride = HeadDim;
    p.k_batch_stride = params.stride_kv_s_kv;
    p.k_row_stride = main_bytes;
    p.indices_batch_stride = params.stride_indices_s_q;
    p.page_block_size = params.page_block_size;
    p.num_blocks = params.num_blocks;
    p.topk = params.topk;
    if (has_extra) {
        p.extra_k_ptr = const_cast<void*>(params.extra_kv);
        p.extra_indices_ptr = const_cast<int*>(params.extra_indices);
        p.extra_topk_len_ptr = const_cast<int*>(params.extra_topk_length);
        p.extra_k_batch_stride = params.stride_extra_kv_block;
        p.extra_k_row_stride = extra_bytes;
        p.extra_indices_batch_stride = params.stride_extra_indices_s_q;
        p.extra_num_blocks = params.extra_num_blocks;
        p.extra_page_block_size = params.extra_page_block_size;
        p.extra_topk = params.extra_topk;
    } else {
        p.extra_topk = -1;
    }
    if (!schedule) return;
    const auto& split = *schedule;
    p.tile_scheduler_metadata_ptr = split.tile_scheduler_metadata;
    p.num_sm_parts = split.num_sm_parts;
    p.num_splits_ptr = split.num_splits;
    p.softmax_lseaccum_ptr = split.lse_accum;
    p.oaccum_ptr = split.o_accum;
    p.lse_to_log2 = float(M_LOG2E);
}

// Direct decode expresses output strides in BF16 elements even for FP8 storage.
template<int Heads>
inline void init_direct_output(Flash_fwd_params& p, const Params& params) {
    p.o_ptr = params.out_fp8;
    p.o_row_stride = params.output_format == OutputFormat::BF16
        ? 512 : 512 / sizeof(cutlass::bfloat16_t);
    p.o_batch_stride = Heads * p.o_row_stride;
    p.softmax_lse_ptr = params.lse;
}

template<class Output>
inline void init_fused_quantization(Output& p, const Params& params) {
    p.rms_norm_eps = params.rms_norm_eps;
    p.token_positions = params.token_positions;
    p.cos_sin_cache = params.cos_sin_cache;
    p.out_fp8 = params.out_fp8;
    p.output_format = params.output_format;
    p.round_sf = params.round_sf;
    p.out_sf = params.out_sf;
    p.stride_out_sf_group = params.stride_out_sf_group;
    p.stride_out_sf_word = params.stride_out_sf_word;
    p.stride_out_sf_token = params.stride_out_sf_token;
}

template<int Heads, bool PerTokenScale, int HeadDim = 512>
inline combine::Params make_fused_combine(const Params& params, const SplitKVParams& split) {
    combine::Params c{};
    c.s_q = params.s_q;
    c.h_q = Heads;
    c.num_sm_parts = split.num_sm_parts;
    c.arch = params.arch;
    c.per_token_scale = PerTokenScale;
    c.apply_output_rope = HeadDim == 512;
    c.output_format = params.output_format;
    c.round_sf = params.round_sf;
    c.num_splits = split.num_splits;
    c.lse_accum = split.lse_accum;
    c.o_accum = split.o_accum;
    c.attn_sink = params.attn_sink;
    c.token_positions = params.token_positions;
    c.cos_sin_cache = params.cos_sin_cache;
    c.out_fp8 = params.out_fp8;
    c.out_sf = params.out_sf;
    c.lse = params.lse;
    c.stride_out_sf_group = params.stride_out_sf_group;
    c.stride_out_sf_word = params.stride_out_sf_word;
    c.stride_out_sf_token = params.stride_out_sf_token;
    c.stream = params.stream;
    return c;
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
