#include "common.h"
#include <cmath>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include "fused_norm_rope_attn_rope_cast_fwd.h"
#include "ppu/decode/sparse/sparse_decode_wg.h"
#include "ppu/sparse/fused_v41.h"
#include "ppu/sparse_native_fp8_attention.cuh"
#include "ppu/sparse/fused_v41_projection.h"
#include "ppuxx/decode/combine/fused_v41.h"
#include "v32_tail_plan.h"

void get_mla_metadata_func(Mla_metadata_params &params, hggcStream_t stream);
void get_mla_uniform_sparse_metadata_func(Mla_metadata_params &params, hggcStream_t stream);

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {
void run_fused_norm_rope_attn_rope_cast_decode_fp8_channelwise(const Params& params);
void run_fused_norm_rope_attn_rope_cast_prefill_fp8(const Params& params, bool rotated_query);
bool guarded_fp8_verify(const Params&, bool rotated_query);
void run_native_fp8_verify(const Params&, int width, int pitch, int* rows, bool refresh, bool rotated_query);
void run_fused_v32_fp8(const Params& params, const SplitKVParams& split, bool qbf);
void run_fused_v32_h8_flat(const Params& p, bool qbf);
bool try_fused_v32_fp8_wide(const Params& p, bool qbf);
template<bool Norm, bool ExtraFP4>
void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed(const Params& params);
void run_fused_norm_rope_attn_rope_cast_decode_hs64_direct(const Params& params, int grid_rows);
bool try_fused_decode_hs64_head_split_wi(const Params& params, bool extra_fp4);
void run_fused_decode_hs64_v32_swa_k128(const Params& params, int grid_rows);
void run_v32_head_split(const Params&, float*, int);
void run_v32_head_split_long(const Params&, float* scratch = nullptr);
void run_fused_decode_hs64_v32_paged(const Params& params, int grid_rows);
}

namespace {

namespace fused = flashmla::fused_norm_rope_attn_rope_cast_fwd;
using Params = fused::core_attn::Params;
using FwdMode = fused::core_attn::FwdMode;
using OutputFormat = fused::core_attn::OutputFormat;

bool is_v32_kimi_head_count(int64_t heads) {
    return heads == 6 || heads == 12 || heads == 24 || heads == 48 || heads == 96;
}

// Native V3.2 CTA head groups, independent of the WV output groups.
int v32_head_groups(int heads) {
    return heads > 64 ? 2 : 1;
}

at::Tensor allocate_scale_factor(
    int64_t rows, int64_t hidden_dim, int64_t gran, const at::Tensor& like,
    std::optional<int64_t> groups = std::nullopt) {
    TORCH_CHECK(hidden_dim % (gran * 4) == 0);
    const int64_t aligned_rows = (rows + 3) / 4 * 4;
    auto sf = torch::empty({groups.value_or(1), hidden_dim / (gran * 4), aligned_rows},
                           like.options().dtype(torch::kInt32));
    sf = sf.transpose(1, 2).narrow(1, 0, rows);
    return groups.has_value() ? sf : sf.squeeze(0);
}

at::Tensor allocate_output_scale_factor(const Params& p, const at::Tensor& like) {
    if (p.per_token_scale) {
        return torch::empty({p.s_q, p.n_wv_group, 1}, like.options().dtype(torch::kFloat32));
    }
    const int64_t words = p.wv_group_size * 512 / (32 * 4);
    const int64_t aligned_rows = (int64_t(p.s_q) + 3) / 4 * 4;
    return torch::empty_strided({p.s_q, p.n_wv_group, words},
        {1, aligned_rows * words, aligned_rows}, like.options().dtype(torch::kInt32));
}

using FusedOutput = std::pair<at::Tensor, at::Tensor>;

FusedOutput bind_fused_output(Params& p, const at::Tensor& out, const at::Tensor& out_sf) {
    p.out_fp8 = static_cast<uint8_t*>(out.data_ptr());
    if (p.output_format != OutputFormat::BF16) {
        p.out_sf = reinterpret_cast<uint32_t*>(out_sf.data_ptr());
        p.stride_out_sf_token = out_sf.stride(0);
        p.stride_out_sf_group = out_sf.stride(1);
        p.stride_out_sf_word = out_sf.stride(2);
    }
    return {out, out_sf};
}

FusedOutput allocate_fused_output(Params& p, const at::Tensor& q) {
    const bool bf16_output = p.output_format == OutputFormat::BF16;
    const auto dtype = bf16_output ? torch::kBFloat16 : p.output_format == OutputFormat::INT8
        ? torch::kInt8 : torch::kFloat8_e4m3fn;
    const auto opts = q.options().dtype(dtype);
    auto out = bf16_output && p.d_qk == 576
        ? torch::empty({p.s_q, p.h_q, 512}, opts)
        : torch::empty({p.s_q, p.n_wv_group, p.wv_group_size * 512}, opts);
    auto out_sf = bf16_output ? torch::empty({0}, q.options().dtype(torch::kFloat32))
                             : allocate_output_scale_factor(p, q);
    return bind_fused_output(p, out, out_sf);
}

Params make_fused_params(
    FwdMode mode, const at::Tensor& q, double sm_scale, int64_t d_v,
    const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions,
    bool is_rope_neox_style, int64_t rope_dim, const at::Tensor& cos_sin_cache,
    int64_t n_wv_group, int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0, bool native_compute,
    bool rotated_query = false) {
    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);
    KU_CHECK_NDIM(token_positions, 1);
    KU_CHECK_NDIM(cos_sin_cache, 2);
    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);
    KU_CHECK_DEVICE(token_positions);
    KU_CHECK_DEVICE(cos_sin_cache);
    if (rotated_query) {
        KU_CHECK_DTYPE(q, torch::kFloat8_e4m3fn);
    } else if (native_compute && q.size(2) == 576) {
        TORCH_CHECK(q.scalar_type() == torch::kBFloat16 ||
                    q.scalar_type() == torch::kFloat8_e4m3fn ||
                    q.scalar_type() == torch::kUInt8,
                    "V3.2 native FP8 ", mode == FwdMode::Decode ? "decode" : "prefill",
                    " Q must be BF16, FP8 E4M3, or uint8");
    } else {
        KU_CHECK_DTYPE(q, torch::kBFloat16);
    }
    KU_CHECK_DTYPE(attn_sink, torch::kFloat32);
    KU_CHECK_DTYPE(topk_length, torch::kInt32);
    KU_CHECK_DTYPE(token_positions, torch::kInt32);
    KU_CHECK_DTYPE(cos_sin_cache, torch::kFloat32);
    const int64_t heads = q.size(1);
    const bool v32 = q.size(2) == 576;
    const bool kimi_heads = v32 && is_v32_kimi_head_count(heads);
    TORCH_CHECK(heads == 8 || heads == 64 || heads == 128 || kimi_heads,
                "Only 8, 64 or 128 Q heads are supported outside native D576; "
                "native D576 also supports 6, 12, 24, 48 or 96 Q heads");
    TORCH_CHECK(d_v == 512 && (q.size(2) == 512 || v32),
                "Fused attention requires D512 or D576 queries, and D512 values");
    TORCH_CHECK(!is_rope_neox_style && rope_dim == 64);
    TORCH_CHECK(num_per_channels == 32 || num_per_channels == 4096 ||
                num_per_channels == -32 || num_per_channels == -4096 || num_per_channels == 0,
                "num_per_channels selects FP8 (32 or 4096), INT8 (-32 or -4096), or BF16 (0)");
    const auto output_format = num_per_channels == 0 ? OutputFormat::BF16 :
                               num_per_channels < 0 ? OutputFormat::INT8 : OutputFormat::FP8;
    if (v32 && output_format == OutputFormat::BF16) {
        TORCH_CHECK(n_wv_group == 1 || (heads % 8 == 0 && n_wv_group == heads / 8),
                    "D576 BF16 output requires n_wv_group=1 or h_q/8 when h_q is divisible by 8");
    } else {
        TORCH_CHECK(!kimi_heads || heads % 8 == 0,
                    "D576 H6 and H12 support only BF16 output; FP8 Channel4096 requires 8 heads per WV group");
        TORCH_CHECK(n_wv_group > 0 && heads % n_wv_group == 0 && heads / n_wv_group == 8,
                    "WV group size must be 8 (n_wv_group must equal h_q/8)");
    }
    TORCH_CHECK(!kimi_heads || native_compute,
                "D576 Kimi head counts require native FP8 compute (use_fp8_compute=True)");
    const bool per_token_scale = num_per_channels == 4096 || num_per_channels == -4096;
    if (per_token_scale) {
        TORCH_CHECK(!use_tma_aligned_col_major_sf && !round_sf && !use_packed_ue8m0,
                    "Per-token output requires row-major, unrounded FP32 scales");
    } else if (output_format != OutputFormat::BF16) {
        TORCH_CHECK(use_tma_aligned_col_major_sf && round_sf && use_packed_ue8m0);
    }
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    TORCH_CHECK(q.stride(1) == q.size(2), "Q must be contiguous within each token");
    KU_CHECK_SHAPE(attn_sink, q.size(1));
    KU_CHECK_SHAPE(topk_length, q.size(0));
    KU_CHECK_SHAPE(token_positions, q.size(0));
    KU_CHECK_SHAPE(cos_sin_cache, cos_sin_cache.size(0), rope_dim);
    KU_CHECK_CONTIGUOUS(attn_sink);
    KU_CHECK_CONTIGUOUS(topk_length);
    KU_CHECK_CONTIGUOUS(token_positions);
    KU_CHECK_CONTIGUOUS(cos_sin_cache);
    const auto check_device = [&](const at::Tensor& tensor) {
        TORCH_CHECK(tensor.device() == q.device(), "All fused inputs must be on the Q device");
        return true;
    };
    _check_optional_tensor(attn_sink, check_device);
    _check_optional_tensor(topk_length, check_device);
    check_device(token_positions);
    check_device(cos_sin_cache);
    const auto* device_props = at::cuda::getDeviceProperties(q.get_device());
    const int major = device_props->major;
    const int minor = device_props->minor;
    TORCH_CHECK(major == 8 && (minor == 0 || minor == 9), "Fused attention requires PPU SM80 or SM89");
    TORCH_CHECK(output_format != OutputFormat::INT8 || minor == 0,
                "Fused INT8 output requires SM80");

    Params p{};
    p.mode = mode;
    p.arch = minor == 9 ? 89 : 80;
    p.s_q = int64_stride_to_int(q.size(0));
    p.h_q = int64_stride_to_int(q.size(1));
    p.d_qk = int64_stride_to_int(q.size(2));
    p.sm_scale = static_cast<float>(sm_scale);
    p.sm_scale_log2 = static_cast<float>(sm_scale * LOG_2_E);
    p.enable_q_norm = enable_q_norm;
    p.per_token_scale = per_token_scale;
    p.output_format = output_format;
    p.rms_norm_eps = static_cast<float>(rms_norm_eps);
    p.q = q.data_ptr();
    p.topk_length = get_optional_tensor_ptr<int32_t>(topk_length);
    p.attn_sink = get_optional_tensor_ptr<float>(attn_sink);
    p.token_positions = token_positions.data_ptr<int32_t>();
    p.cos_sin_cache = cos_sin_cache.data_ptr<float>();
    p.stride_q_s_q = q.stride(0);
    p.n_wv_group = int64_stride_to_int(n_wv_group);
    p.wv_group_size = p.h_q / p.n_wv_group;
    p.stream = at::cuda::getCurrentCUDAStream().stream();
    return p;
}

int logical_sm_count();

template<int Heads, bool EnableNorm>
void launch_fused_decode_direct(const Params& p) {
    if (p.extra_fp4)
        fused::core_attn::run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Decode, Heads, EnableNorm, true>(p);
    else
        fused::core_attn::run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Decode, Heads, EnableNorm, false>(p);
}

bool is_quantized_cache(const at::Tensor& cache) {
    return cache.scalar_type() == torch::kFloat8_e4m3fn ||
           cache.scalar_type() == torch::kInt8 || cache.scalar_type() == torch::kUInt8;
}

int logical_sm_count() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    return std::string(props->name).find("810E") != std::string::npos ? 20 : props->multiProcessorCount;
}

struct UniformSplitWorkspace {
    at::Tensor storage;
    fused::core_attn::SplitKVParams params;
    float* part_max;
};

UniformSplitWorkspace allocate_uniform_split(const Params& p, const at::Tensor& q, int splits) {
    const int offsets = (p.s_q + 1 + 63) / 64 * 64;
    const int64_t rows = int64_t(p.s_q) * splits * p.h_q;
    // BF16 decode keeps (max, sum) instead of a single rounded partial LSE.
    const int stats = p.output_format == OutputFormat::BF16 ? 2 : 1;
    auto storage = torch::empty({offsets + rows * (stats + 512 + (p.max_logits ? 1 : 0))},
                                q.options().dtype(torch::kFloat32));
    auto* data = storage.data_ptr<float>();
    auto* partial_out = data + offsets + rows * stats;
    return {storage, {nullptr, reinterpret_cast<int*>(data), splits, data + offsets, partial_out},
            p.max_logits ? partial_out + rows * 512 : nullptr};
}

int v32_decode_splits(const Params& p, int sms, int tiles) {
    const int64_t ctas = int64_t(p.s_q) * v32_head_groups(p.h_q);
    const int capacity_splits = 2 * sms / ctas;
    if (is_v32_kimi_head_count(p.h_q)) {
        if (p.output_format == OutputFormat::FP8)
            return std::min({16, tiles / 2, capacity_splits});
        // Use single-tile parts if two tiles per part would leave CUs idle.
        const int two_tile_parts = std::min({32, tiles / 2, capacity_splits});
        if (ctas * two_tile_parts < sms)
            return std::min({32, tiles, capacity_splits});
        return two_tile_parts;
    }
    int splits = std::min({16, tiles / 2, capacity_splits});
    if (sms == 39) {
        // H8 fits two CTAs per CU. Use one tile per CTA only while the
        // entire grid fits, so that reduction doesn't add another wave.
        const bool h8 = p.h_q == 8;
        const int capacity = h8 ? 2 * sms : sms;
        if (tiles >= (h8 ? 3 : 4) && tiles <= 16 && p.s_q <= capacity / tiles) {
            splits = tiles;
        } else if (p.s_q > sms && p.s_q <= 4 * sms / 3 && tiles >= (h8 ? 16 : 24)) {
            // Just over one wave of long lists, three parts fill up to four
            // waves and avoid a nearly idle second wave of whole queries.
            splits = 3;
        }
    }
    return splits;
}

void run_v32_fp8_split(const Params& p, const at::Tensor& q, int splits) {
    const bool qbf = q.scalar_type() == torch::kBFloat16;
    auto workspace = allocate_uniform_split(p, q, splits);
    const auto& split = workspace.params;
    Params partial = p;
    partial.max_logits = workspace.part_max;
    fused::core_attn::run_fused_v32_fp8(partial, split, qbf);
    if (p.output_format == OutputFormat::BF16) return;  // Merged by the native kernel launcher.

    // Only the final reduction applies the sink and the WV-group scale.
    fused::combine::Params c{};
    c.s_q = p.s_q;
    c.h_q = p.h_q;
    c.num_sm_parts = splits;
    c.arch = p.arch;
    c.num_splits = split.num_splits;
    c.lse_accum = split.lse_accum;
    c.o_accum = split.o_accum;
    c.attn_sink = p.attn_sink;
    c.out_fp8 = p.out_fp8;
    c.out_sf = p.out_sf;
    c.lse = p.lse;
    c.per_token_scale = true;
    c.apply_output_rope = false;
    c.stride_out_sf_token = p.stride_out_sf_token;
    c.stride_out_sf_group = p.stride_out_sf_group;
    c.stream = p.stream;
    if (p.max_logits)
        fused::combine::run_fused_v32_prefill_combine(c, workspace.part_max, p.max_logits);
    else
        fused::combine::run_fused_norm_rope_attn_rope_cast_combine_kernel(c);
}

// The shared H8 WI kernels use dense Q and index rows. The last 64
// words after the 2048 physical indices hold the per-warp validity map.
bool v32_h8_ws_eligible(const Params& p, int sms) {
    return sms == 39 && p.h_q == 8 && p.stride_q_s_q == 8 * 576 &&
        p.topk >= 128 && p.topk <= flashmla::sparse_native_fp8::MaxTopk &&
        p.topk % 64 == 0 && p.stride_indices_s_q == p.topk;
}

void launch_v32_fp8_decode(const Params& p, const at::Tensor& q) {
    const int tiles = (p.topk + 63) / 64;
    const int sms = logical_sm_count();
    const bool qbf = q.scalar_type() == torch::kBFloat16;
    int splits = v32_decode_splits(p, sms, tiles);
    if (splits < 2) {
        // Large E4M3-Q pools pay for full first waves; launch the prefix as one
        // unsplit grid and re-split only the small tail through the existing merge.
        const int prefix = !qbf && p.topk_length == nullptr &&
            p.stride_q_s_q == int64_t(p.h_q) * p.d_qk &&
            p.stride_indices_s_q == p.topk
            ? flashmla::v32_tail::v32_decode_tail_prefix(
                  sms, p.h_q, p.s_kv, p.topk, p.s_q, true)
            : 0;
        if (prefix > 0) {
            Params prefix_p = p;
            prefix_p.s_q = prefix;
            fused::core_attn::run_fused_v32_fp8(
                prefix_p, {}, qbf);

            Params tail_p = p;
            tail_p.s_q = p.s_q - prefix;
            tail_p.q = static_cast<const uint8_t*>(p.q) +
                int64_t(prefix) * p.stride_q_s_q;
            tail_p.indices = p.indices + int64_t(prefix) * p.stride_indices_s_q;
            tail_p.out_fp8 = p.out_fp8 + int64_t(prefix) * p.h_q * 512;
            tail_p.out_sf = p.out_sf + int64_t(prefix) * p.stride_out_sf_token;
            tail_p.lse = p.lse + int64_t(prefix) * p.h_q;
            run_v32_fp8_split(tail_p, q, v32_decode_splits(tail_p, sms, tiles));
            return;
        }
        // With two CTAs per CU, a batch just over one wave leaves
        // most of the next wave idle. Split long lists evenly. Shorter lists
        // would spend more time merging.
        bool split_tail_wave = sms == 39 && p.h_q == 64 && !qbf &&
            p.topk_length == nullptr && p.s_q > 2 * sms && p.s_q <= 5 * sms / 2 &&
            tiles >= 28 && tiles <= 32 && p.topk % 128 == 0;
        if (!split_tail_wave) {
            fused::core_attn::run_fused_v32_fp8(p, {}, qbf);
            return;
        }
        splits = 2;
    }
    run_v32_fp8_split(p, q, splits);
}

template<bool EnableNorm, bool ExtraFP4>
bool try_launch_hs64_decode_wi(const Params& p, int sm_count) {
    const bool m890 = p.arch == 89 && sm_count == 39;
    const bool sm80 = p.arch == 80 && !EnableNorm && ExtraFP4
        && !p.per_token_scale && !p.topk_length && !p.extra_topk_length;
    if (!m890 && !sm80) return false;

    const bool has_extra = p.extra_topk > 0;
    const auto aligned = [](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
    constexpr int extra_bytes = ExtraFP4 ? 288 : 528;
    constexpr int extra_unit = ExtraFP4 ? 4 : 8;
    const auto cache_supported = [](int blocks, int page_size, int unit, int64_t stride) {
        return blocks > 0 && page_size > 0 && stride >= 0 && stride % unit == 0
            && int64_t(blocks) * page_size <= std::numeric_limits<int32_t>::max();
    };
    if (p.stride_q_s_q % 8 != 0 || !aligned(p.q) || !aligned(p.kv)
        || !cache_supported(p.num_blocks, p.page_block_size, 8, p.stride_kv_s_kv)
        || (has_extra && (!aligned(p.extra_kv) || !cache_supported(
            p.extra_num_blocks, p.extra_page_block_size, extra_unit, p.stride_extra_kv_block)))) return false;

    if (m890 && fused::core_attn::try_fused_decode_hs64_head_split_wi(p, ExtraFP4)) return true;
    if (p.s_q > 65535) return false;
    using flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported;
    const bool narrow_offsets = sparse_decode_hs64_v41_cache_range_supported(
            p.num_blocks, p.page_block_size, 528, 8, p.stride_kv_s_kv)
        && (!has_extra || sparse_decode_hs64_v41_cache_range_supported(
                p.extra_num_blocks, p.extra_page_block_size, extra_bytes, extra_unit,
                p.stride_extra_kv_block));

    if (sm80) {
        if (!narrow_offsets || p.s_q < sm_count || p.topk != 128 || p.extra_topk != 512) return false;
        const bool contiguous = p.stride_kv_s_kv == int64_t(p.page_block_size) * 528
            && p.stride_extra_kv_block == int64_t(p.extra_page_block_size) * extra_bytes;
        if (sm_count == 20 && contiguous) {
            fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<EnableNorm, ExtraFP4>(p);
            return true;
        }
        const auto pow2 = [](int size) { return (size & (size - 1)) == 0; };
        if (!pow2(p.page_block_size) || !pow2(p.extra_page_block_size)
            || p.stride_kv_s_kv % 16 != 0 || p.stride_extra_kv_block % 16 != 0) return false;
        fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_hs64_direct(p, sm_count);
        return true;
    }

    // A query per SM keeps Packed busy. Below that, use the extra list per
    // query to decide whether splitting KV across more SMs is worthwhile.
    const bool use_packed = p.topk <= 256 && p.extra_topk <= 8192
        && (narrow_offsets || (!EnableNorm && p.per_token_scale))
        && (p.s_q >= sm_count
            || (p.extra_topk <= std::max<int64_t>(512, int64_t(p.s_q) * 64)
                && (!EnableNorm || p.s_q > 1 || p.extra_topk <= 256)));
    if (!use_packed) return false;

    fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<EnableNorm, ExtraFP4>(p);
    return true;
}

template<int Heads, bool EnableNorm, bool ExtraFP4>
void launch_fused_decode_complete_queries(const Params& p, int grid_rows) {
    const fused::core_attn::SplitKVParams split{nullptr, nullptr, grid_rows, nullptr, nullptr};
    fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<
        Heads, EnableNorm, ExtraFP4>(p, split);
}

template<int Heads, bool EnableNorm, bool ExtraFP4, bool Legacy = false>
void launch_fused_decode_splitkv(const Params& raw, const at::Tensor& q) {
    Params p = raw;
    const int sm_count = logical_sm_count();
    if constexpr (!Legacy && Heads == 64) {
        if (try_launch_hs64_decode_wi<EnableNorm, ExtraFP4>(p, sm_count)) return;
    }
    // Split the uniform H8 workload into equal KV-block intervals, without metadata.
    const int h8_parts = p.s_q == 1 ? sm_count : 2 * sm_count;
    const bool h8_static_split =
        Heads == 8 && !EnableNorm && ExtraFP4 && !p.per_token_scale
        && p.arch == 80 && p.s_q >= 1
        && (p.s_q == 1 || p.s_q > h8_parts) && p.s_q < 4 * h8_parts
        && p.topk == 128 && p.extra_topk == 512
        && !p.topk_length && !p.extra_topk_length
        && (p.s_q * 20) % h8_parts == 0;
    if (h8_static_split) {
        const auto f32_opts = q.options().dtype(torch::kFloat32);
        // Keep all transient split-KV storage in one stream-owned allocation.
        const int accum_rows = p.s_q + h8_parts;
        const int split_words = (p.s_q + 1 + 63) / 64 * 64;
        const int lse_words = (accum_rows * Heads + 63) / 64 * 64;
        auto workspace = torch::empty({int64_t(split_words) + lse_words
            + int64_t(accum_rows) * Heads * 512}, f32_opts);
        auto* data = workspace.data_ptr<float>();
        const fused::core_attn::SplitKVParams split{
            nullptr, reinterpret_cast<int*>(data), h8_parts,
            data + split_words, data + split_words + lse_words};
        fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<
            Heads, EnableNorm, ExtraFP4>(p, split);
        return;
    }
    if constexpr (!Legacy && (Heads == 8 || (Heads == 64 && !EnableNorm && ExtraFP4))) {
        if (p.s_q >= 1 && p.topk == 128 && p.extra_topk == 512
            && !p.topk_length && !p.extra_topk_length
            && (Heads == 8 || (p.arch == 80 && p.extra_kv != nullptr))) {
            if constexpr (Heads == 64) {
                // Sixteen complete-query CTAs use the existing direct kernel and epilogue.
                const bool direct16 = !p.per_token_scale
                    && p.arch == 80 && p.s_q == 16 && sm_count == 20;
                if (!direct16 && p.s_q < 8 * sm_count && p.s_q % sm_count != 0) {
                    const auto f32_opts = q.options().dtype(torch::kFloat32);
                    const int leading_rows = p.s_q / sm_count * sm_count;
                    const int active_parts = std::min(sm_count, (p.s_q % sm_count) * 10);
                    const int accum_rows = leading_rows + active_parts;
                    const int split_words = (p.s_q + 1 + 63) / 64 * 64;
                    const int lse_words = (accum_rows * Heads + 63) / 64 * 64;
                    auto workspace = torch::empty({int64_t(split_words) + lse_words
                        + int64_t(accum_rows) * Heads * 512}, f32_opts);
                    auto* data = workspace.data_ptr<float>();
                    const fused::core_attn::SplitKVParams tail{
                        nullptr, reinterpret_cast<int*>(data), sm_count,
                        data + split_words, data + split_words + lse_words};
                    fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<
                        Heads, EnableNorm, ExtraFP4>(p, tail);
                    return;
                }
            }
            // Complete-query CTAs avoid metadata and combine launches.
            launch_fused_decode_complete_queries<Heads, EnableNorm, ExtraFP4>(
                p, std::min(p.s_q, (Heads == 8 ? 2 : 1) * sm_count));
            return;
        }
    }
    at::Tensor main_length, extra_length;
    if (p.topk_length) {
        main_length = torch::from_blob(const_cast<int*>(p.topk_length), {p.s_q},
                                      q.options().dtype(torch::kInt32)).clamp(0, p.topk);
        p.topk_length = main_length.data_ptr<int>();
    }
    if (p.extra_topk_length) {
        extra_length = torch::from_blob(const_cast<int*>(p.extra_topk_length), {p.s_q},
                                       q.options().dtype(torch::kInt32)).clamp(0, p.extra_topk);
        p.extra_topk_length = extra_length.data_ptr<int>();
    }
    const int num_sm_parts = std::min(get_num_sm_parts(Heads, 1, p.s_q, true), sm_count);
    const auto int_opts = q.options().dtype(torch::kInt32);
    auto metadata = torch::empty({num_sm_parts, TileSchedulerMetaDataSize}, int_opts);
    auto num_splits = torch::empty({p.s_q + 1}, int_opts);
    Mla_metadata_params meta{};
    meta.tile_scheduler_metadata_ptr = metadata.data_ptr<int>();
    meta.num_splits_ptr = num_splits.data_ptr<int>();
    meta.batch_size = p.s_q;
    meta.block_size_n = 64;
    const bool fixed_v32 = Legacy && p.arch == 89 && p.cache_bytes == 656 &&
        p.topk >= 1024 && p.topk <= 2048 && !p.extra_kv && p.extra_topk == 0 &&
        !p.topk_length && !p.extra_topk_length;
    meta.fixed_overhead_num_blocks = fixed_v32 ? 2 : 5;
    meta.num_sm_parts = num_sm_parts;
    meta.topk = p.topk;
    meta.extra_topk = p.extra_topk;
    meta.topk_length = const_cast<int*>(p.topk_length);
    meta.extra_topk_length = const_cast<int*>(p.extra_topk_length);
    const bool uniform_sparse = (p.topk == 128 && p.extra_topk == 512) ||
        (Legacy && p.cache_bytes == 656 && p.topk == 640 && p.extra_topk == 0);
    if (Heads == 64 && p.arch == 89 && p.s_q >= sm_count && uniform_sparse
        && !p.topk_length && !p.extra_topk_length) {
        get_mla_uniform_sparse_metadata_func(meta, p.stream);
    } else {
        get_mla_metadata_func(meta, p.stream);
    }
    const auto f32_opts = q.options().dtype(torch::kFloat32);
    auto lse_accum = torch::empty({p.s_q + num_sm_parts, 1, Heads}, f32_opts);
    auto o_accum = torch::empty({p.s_q + num_sm_parts, 1, Heads, 512}, f32_opts);
    const fused::core_attn::SplitKVParams splitkv{
        metadata.data_ptr<int>(), num_splits.data_ptr<int>(), num_sm_parts,
        lse_accum.data_ptr<float>(), o_accum.data_ptr<float>()};
    if constexpr (Heads == 128 && ExtraFP4) {
        if (p.arch == 89 && p.s_q >= sm_count
            && p.topk == 128 && p.extra_topk >= 128 && p.extra_topk % 64 == 0
            && p.topk_length == nullptr && p.extra_topk_length == nullptr) {
            if (fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_native_wi<EnableNorm>(p, splitkv)) return;
        }
    }
    fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<Heads, EnableNorm, ExtraFP4>(p, splitkv);
}

template<int Heads, bool EnableNorm>
void launch_fused_decode(const Params& p, const at::Tensor& q) {
    if constexpr (Heads == 128) {
        if (p.s_q >= logical_sm_count()) {
            const bool uniform_topk = !p.topk_length && !p.extra_topk_length;
            const bool long_extra = p.topk == 64 && p.extra_topk == 2048;
            const bool use_wi = p.arch == 89
                ? (p.extra_topk == 0 && p.topk <= 128) || long_extra
                : p.v41_float_kv && uniform_topk && !p.extra_fp4 && long_extra;
            if (use_wi) {
                launch_fused_decode_direct<Heads, EnableNorm>(p);
                return;
            }
        }
    }
    if (p.extra_fp4) launch_fused_decode_splitkv<Heads, EnableNorm, true>(p, q);
    else launch_fused_decode_splitkv<Heads, EnableNorm, false>(p, q);
}

void dispatch_fused_decode(const Params& p, const at::Tensor& q) {
    if (p.cache_bytes != 528) {
        const int sm_count = logical_sm_count();
        if (p.cache_bytes == 584 && p.h_q == 128) {
            // Native V4 is already flattened. One CTA owns a complete token.
            TORCH_CHECK(fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_native_wi<false>(p, {}),
                        "Unsupported V4 H128 fused Decode layout");
            return;
        }
        const bool v32 = p.cache_bytes == 656;
        const bool v32_sparse = v32 && p.topk == 640;
        const bool v4_sparse = p.cache_bytes == 584 && p.topk == 128 && p.extra_topk == 512
            && p.extra_page_block_size == 64;
        const bool sparse_page128 = p.page_block_size == 128 && (v32_sparse || v4_sparse);
        const bool fixed_lengths = !p.topk_length && !p.extra_topk_length;
        if (v32 && p.h_q == 128) {
            if (fixed_lengths && !p.attn_sink && p.s_q <= 65535 && p.topk <= 2048 &&
                p.page_block_size == 64 && p.stride_kv_s_kv == 65 * 656 &&
                p.sm_scale > 0.f && p.sm_scale <= 1.f && p.s_kv <= std::numeric_limits<int>::max() - p.num_blocks) {
                if (sm_count == 39 && p.s_q <= 11 && p.topk == 2048 &&
                    p.s_kv >= p.s_q * (p.topk / 4)) {
                    // A single CTA shares KV across both halves of an H128 partition.
                    const int words = 2 * flashmla::dsa::v32_head_split_floats(p.s_q);
                    auto scratch = torch::empty({words}, q.options().dtype(at::kFloat));
                    fused::core_attn::run_v32_head_split_long(p, scratch.data_ptr<float>());
                } else if (sm_count == 39 && p.topk == 2048 && p.s_q > sm_count / 2 && p.s_q <= sm_count / 2 + 4 &&
                           p.s_kv > p.s_q * (p.topk / 4) &&
                           flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                               p.num_blocks, p.page_block_size, 656, 16, p.stride_kv_s_kv)) {
                    // Fill the unused slots in two waves of H64 CTAs. Splitting a
                    // query replaces each of its two CTAs with four shorter ones.
                    constexpr int parts = flashmla::dsa::kV32TailParts;
                    const int rows = (sm_count - p.s_q) / (parts - 1);
                    const int words = rows * parts * 128 * (2 + 512);
                    auto scratch = torch::empty({words}, q.options().dtype(at::kFloat));
                    fused::core_attn::run_v32_head_split(p, scratch.data_ptr<float>(), p.s_q - rows);
                } else {
                    fused::core_attn::run_v32_head_split_long(p);
                }
                return;
            }
            launch_fused_decode_complete_queries<128, false, false>(p, std::min(p.s_q, 65535));
            return;
        }
        if (p.h_q == 8) {
            const bool small_complete = sm_count == 39 && p.s_q == 16 && sparse_page128
                && !p.attn_sink && fixed_lengths;
            if (p.s_q >= sm_count || small_complete) {
                const bool full_grid = v32 && fixed_lengths && p.topk >= 1024 && p.s_q <= 65535;
                launch_fused_decode_complete_queries<8, false, false>(
                    p, full_grid ? p.s_q : std::min(p.s_q, 2 * sm_count));
            } else {
                launch_fused_decode_splitkv<8, false, false, true>(p, q);
            }
            return;
        }
        // Native admission already validates the SM89 format and Q/KV alignment. Only H64 reaches here.
        const bool swa = p.topk == 128 && p.extra_topk == 0 && !p.extra_kv;
        const bool fixed_swa = swa && p.s_q == 128 && !p.attn_sink && p.page_block_size == 128;
        if (v32 && sm_count == 39 && fixed_lengths && fixed_swa
            && p.num_blocks == 512 && p.stride_kv_s_kv == 129 * 656
            && flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                p.num_blocks, p.page_block_size, p.cache_bytes, 16, p.stride_kv_s_kv)) {
            fused::core_attn::run_fused_decode_hs64_v32_swa_k128(p, sm_count);
            return;
        }
        const bool fixed_sparse = sparse_page128 && (v32_sparse ? p.stride_kv_s_kv == 129 * 656
            : p.stride_kv_s_kv == 74880 && p.stride_extra_kv_block == 37440);
        const bool page64_sink = p.attn_sink && p.page_block_size == 64 && (
            (v32_sparse && p.stride_kv_s_kv == 65 * 656) ||
            (p.cache_bytes == 584 && p.topk == 128 && p.extra_kv && p.extra_topk == 512
                && p.stride_kv_s_kv == 37440 && p.extra_page_block_size == 128
                && p.stride_extra_kv_block == 74880));
        // Keep the tuned K640 profiles based on query count and cache footprint.
        const bool v32_mid = !p.attn_sink && fixed_sparse
            && (p.s_q == 128 || p.s_q == 256 || p.s_q == 512)
            && p.num_blocks == 36 * int64_t(p.s_q);
        const bool v32_sink = page64_sink && (p.s_q == 256 || p.s_q == 512 || p.s_q == 1024)
            && p.num_blocks == 129 * int64_t(p.s_q);
        if (sm_count == 39 && v32_sparse && fixed_lengths && (v32_mid || v32_sink)
            && reinterpret_cast<uintptr_t>(p.out_fp8) % 16 == 0
            && flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                p.num_blocks, p.page_block_size, 656, 16, p.stride_kv_s_kv)) {
            fused::core_attn::run_fused_decode_hs64_v32_paged(p, v32_mid && p.s_q == 512 ? 2 * sm_count : sm_count);
            return;
        }
        const bool v32_full = v32 && flashmla::dsa::v32_use_complete_queries(p.s_q, p.topk, sm_count, /*fused=*/true);
        const int split_rows = flashmla::dsa::v32_head_split_rows(p.s_q, 1, sm_count, true);
        const bool split_layout = v32 && p.arch == 89 &&
            p.topk >= 256 && p.topk <= 2048 && p.topk % 128 == 0 &&
            p.per_token_scale && p.output_format == OutputFormat::FP8 &&
            p.n_wv_group == 8 && p.wv_group_size == 8 && !p.enable_q_norm &&
            p.stride_kv_s_kv > 0 && uint64_t(p.num_blocks) <= (uint64_t{1} << 32) / p.stride_kv_s_kv;
        // Above half a wave, a single CTA per query avoids a second split-K wave.
        // For short caches the combine can cost more than the saved work even
        // on smaller grids. Capacity only guides scheduling, never masking.
        const bool long_layout = split_layout && p.page_block_size == 64 && sm_count == 39 &&
            p.sm_scale > 0.f && p.sm_scale <= 1.f;
        const bool short_grid = long_layout && p.topk == 2048 && p.s_q < 3 * sm_count &&
            ((p.s_q > sm_count / 2 && p.s_q < sm_count) ||
             (p.s_q > sm_count / 4 && p.s_kv < p.s_q * (p.topk / 4)));
        const bool v32_split = split_layout && p.topk == 2048 && split_rows > 0;
        if ((short_grid || v32_split || v32_full) && fixed_lengths && !p.attn_sink && p.s_q <= 65535 &&
            p.topk <= 2048 && p.topk % 128 == 0 && !p.extra_kv && p.extra_topk == 0 &&
            (p.page_block_size == 64 || p.page_block_size == 128) &&
            p.stride_kv_s_kv == (p.page_block_size + 1) * 656 &&
            reinterpret_cast<uintptr_t>(p.out_fp8) % 16 == 0 &&
            flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                p.num_blocks, p.page_block_size, 656, 16, p.stride_kv_s_kv)) {
            if (short_grid || (long_layout && !v32_split && p.s_q >= 24)) {
                fused::core_attn::run_v32_head_split_long(p);
            } else if (v32_split) {
                const int words = flashmla::dsa::v32_head_split_floats(split_rows);
                auto scratch = torch::empty({words}, q.options().dtype(at::kFloat));
                const int prefix = p.s_q - split_rows;
                if (prefix && long_layout) {
                    fused::core_attn::run_v32_head_split(p, scratch.data_ptr<float>(), prefix);
                    return;
                }
                auto tail = p;
                if (prefix) {
                    auto bulk = p;
                    bulk.s_q = prefix;
                    fused::core_attn::run_fused_decode_hs64_v32_paged(bulk, prefix);
                    tail.q = static_cast<const cutlass::bfloat16_t*>(p.q) + int64_t(prefix) * p.stride_q_s_q;
                    tail.indices += int64_t(prefix) * p.stride_indices_s_q;
                    if (tail.token_positions)
                        tail.token_positions += prefix;
                    tail.out_fp8 += int64_t(prefix) * 32768;
                    tail.out_sf += int64_t(prefix) * p.stride_out_sf_token;
                    tail.lse += int64_t(prefix) * 64;
                }
                tail.s_q = split_rows;
                fused::core_attn::run_v32_head_split(tail, scratch.data_ptr<float>(), 0);
            } else
                fused::core_attn::run_fused_decode_hs64_v32_paged(p, p.s_q);
            return;
        }
        bool use_complete_queries = p.s_q >= sm_count && p.s_q <= 65535 && fixed_lengths
            && ((!p.attn_sink && (swa || fixed_sparse || v32_full)) || page64_sink);
        if (sm_count == 39 && sparse_page128 && !p.attn_sink && fixed_lengths
            && (p.s_q == 1 || p.s_q == 16)) {
            if (fixed_sparse) {
                const int parts = p.s_q == 1 ? 10 : 32;
                const int split_words = 64;
                const int lse_words = parts * 64;
                auto workspace = torch::empty({split_words + lse_words + lse_words * 512},
                                              q.options().dtype(torch::kFloat32));
                auto* data = workspace.data_ptr<float>();
                const fused::core_attn::SplitKVParams split{
                    nullptr, reinterpret_cast<int*>(data), parts,
                    data + split_words, data + split_words + lse_words};
                fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<
                    64, false, false>(p, split);
                return;
            }
            use_complete_queries = true;
        }
        const bool fixed_head_split = (fixed_swa && p.stride_kv_s_kv == 74880)
            || (fixed_sparse && !p.attn_sink && (p.s_q == 64 || p.s_q >= 2 * sm_count))
            || (page64_sink && p.s_q >= 2 * sm_count);
        if (p.cache_bytes == 584 && sm_count == 39 && p.s_q <= 65535
            && (!fixed_lengths || fixed_head_split)) {
            // The two V4.1 head-split kernels keep one query per CTA. Long
            // rows need more concurrent queries to beat a split reduction.
            // A compact compressed pool compared with the index width hints
            // at short rows sharing a wave with a few much longer ones. Let
            // SplitKV distribute those rows without synchronizing on lengths.
            const bool compact_hca = p.extra_page_block_size == 2 && p.extra_topk_length &&
                int64_t(p.extra_num_blocks) * p.extra_page_block_size * 2 <
                    int64_t(std::min(p.num_blocks, p.s_q)) * p.extra_topk;
            const int min_queries = p.extra_topk > 512 ? (compact_hca ? 2 : 1) * sm_count / 3
                : p.extra_topk > 0 ? 4 : 1;
            const bool paired = (p.topk == 128 || p.topk == 256) && p.s_q >= min_queries &&
                p.sm_scale > 0.f && p.sm_scale <= 1.f &&
                (!p.extra_kv || (p.extra_topk > 0 && p.extra_topk <= 1024 && p.extra_topk % 64 == 0 &&
                 int64_t(p.extra_num_blocks) * p.extra_page_block_size <= std::numeric_limits<int>::max()));
            if (paired && fused::core_attn::try_fused_decode_hs64_head_split_wi(p, false)) return;
            if (!fixed_lengths) use_complete_queries = p.s_q >= (p.extra_topk > 0 ? 4 : 2) * sm_count;
        }
        if (use_complete_queries) {
            launch_fused_decode_complete_queries<64, false, false>(p, p.s_q);
        } else {
            launch_fused_decode_splitkv<64, false, false, true>(p, q);
        }
        return;
    }
    if (p.h_q == 8) {
        if (p.enable_q_norm) launch_fused_decode<8, true>(p, q);
        else launch_fused_decode<8, false>(p, q);
    } else if (p.h_q == 64) {
        if (p.enable_q_norm) launch_fused_decode<64, true>(p, q);
        else launch_fused_decode<64, false>(p, q);
    } else {
        if (p.enable_q_norm) launch_fused_decode<128, true>(p, q);
        else launch_fused_decode<128, false>(p, q);
    }
}

void set_native_fp8_scales(Params& p, double sm_scale, double q_scale, double kv_scale) {
    const auto checked_scale = [](double value) {
        const float fp32 = static_cast<float>(value);
        TORCH_CHECK(std::isfinite(value) && value > 0. && std::isnormal(fp32),
                    "Native FP8 scales must be finite, positive FP32 normal values");
        return fp32;
    };
    p.q_scale = checked_scale(q_scale);
    p.kv_scale = checked_scale(kv_scale);
    p.sm_scale_log2 = checked_scale(sm_scale * q_scale * kv_scale * LOG_2_E);
}

void check_v32_flat_scale(const Params& p) {
    // The native scans initialize the running maximum to -1e30.
    constexpr float max_abs_dot = 576.f * 448.f * 448.f;
    TORCH_CHECK(p.sm_scale_log2 * max_abs_dot < 1e30f,
                "V3.2 native FP8 combined QK scale exceeds the softmax range");
}

bool supports_v32_output(const Params& p, bool native_flat, const at::Tensor& q, const at::Tensor& kv) {
    if (p.output_format == OutputFormat::FP8) return p.per_token_scale;
    return p.output_format == OutputFormat::BF16 && native_flat &&
           (p.h_q == 64 || is_v32_kimi_head_count(p.h_q)) && !p.attn_sink &&
           q.element_size() == 1 && kv.element_size() == 1;
}

bool try_v32_kimi_ws(const Params& p, const at::Tensor& q, int sms) {
    namespace native = flashmla::sparse_native_fp8;
    constexpr int D = 576;
    if (p.cache_bytes != D || p.stride_kv_s_kv != D || p.topk <= 0 ||
        p.topk > native::MaxTopk || p.topk % native::TileKeys || p.stride_indices_s_q != p.topk ||
        p.stride_q_s_q > std::numeric_limits<int>::max())
        return false;

    const bool direct = p.output_format == OutputFormat::BF16;
    const bool decode = p.mode == FwdMode::Decode;
    if (!direct && !(p.h_q == 96 ? p.s_q >= 16 :
        p.h_q == 48 ? p.s_q >= (decode ? 20 : 25) : p.h_q == 24 && p.s_q >= 25))
        return false;
    const auto* device = at::cuda::getCurrentDeviceProperties();
    if (device->sharedMemPerBlockOptin < 130560 || device->maxThreadsPerBlock < (p.h_q <= 16 ? 256 : 512))
        return false;
    const int chosen = direct ? native::choose_splits(p.s_q, p.h_q, p.topk, sms) : 1;
    const int splits = (decode || chosen >= 4) ? chosen : 1;
    if (int64_t(p.s_q) * p.h_q * splits > std::numeric_limits<int>::max())
        return false;

    native::AttentionParams a{};
    a.q = p.q;
    a.kv = p.s_kv ? p.kv : p.q;
    a.idx = p.indices;
    a.sink = p.attn_sink;
    a.lengths = p.topk_length;
    a.out = p.out_fp8;
    a.lse = p.lse;
    a.lse_queries = 1;
    a.maxima = p.max_logits;
    a.scale = p.sm_scale_log2;
    a.os = p.kv_scale;
    a.dim = D;
    a.queries = p.s_q;
    a.heads = p.h_q;
    a.width = p.topk;
    a.kvrows = p.s_kv;
    a.qst = static_cast<int>(p.stride_q_s_q);
    a.compute_units = sms;
    a.cache_bytes = device->l2CacheSize;
    a.cache_resident = int64_t(p.s_kv) * D <= a.cache_bytes;
    a.two_stage = native::prefer_two_stages(p.s_q, splits, p.h_q, sms);
    a.splits = splits;
    a.stream = p.stream;
    native::V32IO io{};
    io.direct_bf16 = direct;
    if (!direct) {
        io.wv = p.out_fp8;
        io.sf = reinterpret_cast<float*>(p.out_sf);
    }
    if (splits == 1) {
        run_native_fp8_attention_ws(a, io);
    } else {
        const int64_t rows = int64_t(p.s_q) * splits * p.h_q;
        auto storage = torch::empty({rows * (256 + 1 + (p.max_logits != nullptr))}, q.options().dtype(torch::kFloat32));
        auto* data = storage.data_ptr<float>();
        a.part = data;
        a.plse = data + rows * 256;
        a.partial_maxima = p.max_logits ? a.plse + rows : nullptr;
        auto view = a;
        view.out = a.part;
        view.lse = a.plse;
        view.maxima = a.partial_maxima;
        view.sink = nullptr;
        view.lse_queries = 0;
        run_native_fp8_attention_ws(view, io);
        run_native_fp8_attention_merge(native::MergeParams(a));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

// Both callers supply E4M3 rows with physical row indices.
void launch_v32_fp8_flat(const Params& p, const at::Tensor& q) {
    const bool qbf = q.scalar_type() == torch::kBFloat16;
    const int sms = logical_sm_count();
    if (!qbf && is_v32_kimi_head_count(p.h_q) &&
        (fused::core_attn::try_fused_v32_fp8_wide(p, qbf) || try_v32_kimi_ws(p, q, sms)))
        return;
    if (is_v32_kimi_head_count(p.h_q) && p.s_q <= 24 &&
        (p.mode == FwdMode::Decode || (p.output_format == OutputFormat::FP8 && p.topk >= 512))) {
        const int splits = v32_decode_splits(p, sms, (p.topk + 63) / 64);
        if (splits > 1) {
            run_v32_fp8_split(p, q, splits);
            return;
        }
    }
    const bool fixed = !p.topk_length && p.topk % 64 == 0;
    // Choose splits before checking WI eligibility. A strided index tensor
    // can use the compact split kernel without copying indices for WI.
    // For shorter lists, split H8 only when every 64-key tile fits
    // in a single wave. A single query otherwise serializes all tiles.
    const bool small_h8 = p.h_q == 8 && p.s_q <= 24 &&
        (p.topk >= 1536 || (p.topk >= 512 && p.s_q * (p.topk / 64) <= 2 * sms));
    const bool small_wide = p.h_q >= 64 && p.s_q <= 16 && p.topk >= 512;
    const bool bf16_decode = p.output_format == OutputFormat::BF16 && p.mode == FwdMode::Decode;
    if (sms == 39 && (small_h8 || small_wide) &&
        ((p.output_format == OutputFormat::FP8 && fixed) || bf16_decode)) {
        const int groups = v32_head_groups(p.h_q);
        const int splits = std::min(v32_decode_splits(p, sms, p.topk / 64),
                                    2 * sms / (p.s_q * groups));
        if (splits > 1) {
            // Twelve parts per row fit in two waves for six verification rows.
            const bool verify = bf16_decode && (p.s_q == 3 || p.s_q == 6);
            run_v32_fp8_split(p, q, verify ? std::min(splits, 12) : splits);
            return;
        }
    }
    if (p.s_kv && p.stride_kv_s_kv == 576 && v32_h8_ws_eligible(p, sms) &&
        at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin >= 130560) {
        fused::core_attn::run_fused_v32_h8_flat(p, qbf);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        fused::core_attn::run_fused_v32_fp8(p, {}, qbf);
    }
}

void check_prefill_output(const Params& p, const at::Tensor& q, const at::Tensor& kv,
                          const at::Tensor& indices, const std::optional<at::Tensor>& attn_sink,
                          const std::optional<at::Tensor>& topk_length, const at::Tensor& token_positions,
                          const at::Tensor& cos_sin_cache, const at::Tensor& out_data,
                          const at::Tensor& out_scale) {
    TORCH_CHECK(p.d_qk == 512 && p.output_format == OutputFormat::FP8,
                "caller-owned prefill outputs require D512 and FP8 output");
    TORCH_CHECK(out_data.device() == q.device() && out_scale.device() == q.device(),
                "prefill outputs must be on the Q device");
    KU_CHECK_DTYPE(out_data, torch::kFloat8_e4m3fn);
    KU_CHECK_SHAPE(out_data, p.s_q, p.n_wv_group, p.wv_group_size * 512);
    KU_CHECK_CONTIGUOUS(out_data);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out_data.data_ptr()) % 16 == 0,
                "out_data must be 16-byte aligned");
    if (p.per_token_scale) {
        KU_CHECK_DTYPE(out_scale, torch::kFloat32);
        KU_CHECK_SHAPE(out_scale, p.s_q, p.n_wv_group, 1);
        KU_CHECK_CONTIGUOUS(out_scale);
    } else {
        KU_CHECK_DTYPE(out_scale, torch::kInt32);
        KU_CHECK_SHAPE(out_scale, p.s_q, p.n_wv_group, 32);
        // A token slice keeps the padded row stride of the full MN-major buffer.
        TORCH_CHECK(out_scale.stride(0) == 1 && out_scale.stride(2) >= p.s_q &&
                    out_scale.stride(1) == 32 * out_scale.stride(2),
                    "packed out_scale must have non-overlapping MN-major strides");
    }

    // A non-dense packed slice can yield TooHard even when it aliases an input.
    const auto check_disjoint = [](const at::Tensor& a, const at::Tensor& b) {
        const auto status = at::get_overlap_status(a, b);
        TORCH_CHECK(status == at::MemOverlapStatus::No ||
                    (status == at::MemOverlapStatus::TooHard && !a.is_alias_of(b)),
                    "prefill outputs must not overlap each other or inputs");
    };
    check_disjoint(out_data, out_scale);
    const auto check_input = [&](const at::Tensor& input) {
        check_disjoint(out_data, input);
        check_disjoint(out_scale, input);
    };
    check_input(q);
    check_input(kv);
    check_input(indices);
    check_input(token_positions);
    check_input(cos_sin_cache);
    if (attn_sink) check_input(*attn_sink);
    if (topk_length) check_input(*topk_length);
}

std::vector<at::Tensor> fused_prefill_impl(
    const at::Tensor& query, const at::Tensor& kv, const at::Tensor& indices,
    double sm_scale, int64_t d_v, const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions, bool is_rope_neox_style,
    int64_t rope_dim, const at::Tensor& cos_sin_cache, int64_t n_wv_group,
    int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0, bool native_fp8, double q_scale, double kv_scale,
    const std::optional<FusedOutput>& outputs = std::nullopt) {
    const bool rotated_query = native_fp8 && query.dim() == 4;
    if (rotated_query) {
        TORCH_CHECK(query.size(1) == 32 && query.size(2) == 64 && query.size(3) == 16
                    && query.stride(3) == 1 && query.stride(2) == 16 && query.stride(1) == 1024
                    && query.stride(0) >= 32768 && query.stride(0) % 16 == 0
                    && reinterpret_cast<uintptr_t>(query.data_ptr()) % 16 == 0,
                    "Expected aligned, rotated Q [tokens,32,64,16] with contiguous rows");
        TORCH_CHECK(!enable_q_norm && num_per_channels == 4096 && q_scale == 1.,
                    "Rotated prefill requires unit Q scale, no Q norm and FP8 Channel4096 output");
    }
    const auto q = rotated_query ? query.view({query.size(0), 64, 512}) : query;
    KU_CHECK_DEVICE(q);
    at::cuda::CUDAGuard guard(q.device());
    auto p = make_fused_params(FwdMode::Prefill, q, sm_scale, d_v, attn_sink, topk_length, enable_q_norm,
        rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,
        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0,
        native_fp8, rotated_query);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    TORCH_CHECK(kv.device() == q.device() && indices.device() == q.device());
    const bool native_v41 = native_fp8 && p.d_qk == 512;
    if (native_v41) {
        TORCH_CHECK(p.arch == 89 && (p.h_q == 64 || p.h_q == 128),
                    "Native FP8 Mega prefill requires PPU0015, D512 and H64 or H128");
        TORCH_CHECK(p.output_format == OutputFormat::FP8,
                    "Native FP8 Mega prefill requires FP8 block32 or channel4096 output");
        KU_CHECK_DTYPE(kv, torch::kFloat8_e4m3fn);
        set_native_fp8_scales(p, sm_scale, q_scale, kv_scale);
        // Keep every valid D512 score above the -1e30 log2 sentinel.
        constexpr float max_abs_dot = 512.f * 448.f * 448.f;
        TORCH_CHECK(p.sm_scale_log2 * max_abs_dot < 1e30f,
                    "Native FP8 Mega prefill combined QK scale exceeds the softmax range");
    } else if (native_fp8) {
        TORCH_CHECK(p.d_qk == 576, "V3.2 native FP8 prefill requires D576");
        TORCH_CHECK(kv.scalar_type() == torch::kBFloat16 || kv.scalar_type() == torch::kFloat8_e4m3fn
                    || kv.scalar_type() == torch::kUInt8, "Expected BF16, E4M3 or uint8 KV");
        set_native_fp8_scales(p, sm_scale, q_scale, kv_scale);
        check_v32_flat_scale(p);
    } else {
        KU_CHECK_DTYPE(kv, torch::kBFloat16);
    }
    KU_CHECK_DTYPE(indices, torch::kInt32);
    KU_CHECK_SHAPE(kv, kv.size(0), 1, p.d_qk);
    KU_CHECK_SHAPE(indices, p.s_q, 1, indices.size(2));
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    p.s_kv = int64_stride_to_int(kv.size(0));
    p.topk = int64_stride_to_int(indices.size(2));
    p.kv = kv.data_ptr();
    p.indices = indices.data_ptr<int32_t>();
    p.stride_kv_s_kv = kv.stride(0);
    p.stride_indices_s_q = indices.stride(0);
    if (native_v41) {
        TORCH_CHECK(!rotated_query || p.stride_kv_s_kv == 512,
                    "Rotated prefill requires packed E4M3 KV rows");
        TORCH_CHECK(p.topk <= 2176, "Native FP8 Mega prefill supports at most 2176 sparse entries");
        TORCH_CHECK(int64_t(p.s_q) * (p.h_q / 64) <= std::numeric_limits<int>::max(),
                    "Native FP8 Mega prefill exceeds the grid limit");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(p.kv) % 16 == 0 && p.stride_kv_s_kv % 16 == 0,
                    "Native FP8 Mega prefill requires 16-byte-aligned KV rows");
        // A flat prefill pool has one 512-byte E4M3 row per logical page.
        p.num_blocks = p.s_kv;
        p.page_block_size = 1;
        p.cache_bytes = 512;
    } else if (p.d_qk == 576) {
        TORCH_CHECK(p.arch == 89 && !p.enable_q_norm && supports_v32_output(p, native_fp8, q, kv),
                    "V3.2 fused Prefill requires SM89, Q norm disabled, and FP8 Channel4096 output"
                    " or BF16 output (H6/H12/H24/H48/H64/H96 only, with native FP8 compute,"
                    " post-RoPE E4M3/uint8 Q and flat E4M3/uint8 KV, and no attention sink)");
        TORCH_CHECK(p.stride_q_s_q % (16 / q.element_size()) == 0 && reinterpret_cast<uintptr_t>(p.q) % 16 == 0
                    && p.stride_kv_s_kv % (16 / kv.element_size()) == 0 && reinterpret_cast<uintptr_t>(p.kv) % 16 == 0,
                    "V3.2 fused Prefill requires 16-byte-aligned Q and KV rows");
        if (native_fp8) {
            TORCH_CHECK(p.topk <= 2176, "V3.2 native FP8 prefill supports at most 2176 sparse entries");
            TORCH_CHECK(int64_t(p.s_q) * v32_head_groups(p.h_q) <= std::numeric_limits<int>::max(),
                        "V3.2 native FP8 prefill exceeds the grid limit");
        } else if (p.h_q == 8) {
            TORCH_CHECK(p.topk > 0 && p.topk % 64 == 0,
                        "V3.2 fused Prefill requires positive topk divisible by 64");
        }
    }

    if (outputs) {
        check_prefill_output(p, q, kv, indices, attn_sink, topk_length, token_positions,
                             cos_sin_cache, outputs->first, outputs->second);
    }
    auto [out, out_sf] = outputs ? bind_fused_output(p, outputs->first, outputs->second)
                                 : allocate_fused_output(p, q);
    auto max_logits = torch::empty({p.s_q, p.h_q}, q.options().dtype(torch::kFloat32));
    auto lse = torch::empty_like(max_logits);
    p.max_logits = max_logits.data_ptr<float>();
    p.lse = lse.data_ptr<float>();
    ppu::fmha::FmhaProfParam fmha_prof_params;
    if (ppu::fmha::ProfilingInterface::Instance().get_op_info()) {
        hggcStreamCaptureStatus capture_status;
        hggcStreamIsCapturing(p.stream, &capture_status);
        std::string topk_len_str;
        if (p.topk_length) {
            if (capture_status != hggcStreamCaptureStatusNone) {
                GraphCaptureModeSuspender protector(hggcStreamCaptureModeRelaxed);
                hggcStream_t side_stream;
                if (hggcStreamCreateWithFlags(&side_stream, hggcStreamNonBlocking) == hggcSuccess) {
                    auto stream_guard = c10::make_scope_exit([&] { hggcStreamDestroy(side_stream); });
                    topk_len_str = fmha_prof_params.nvtx_param2str<int>(p.topk_length, p.s_q, side_stream);
                }
            } else {
                topk_len_str = fmha_prof_params.nvtx_param2str<int>(p.topk_length, p.s_q, p.stream);
            }
        }
        if (native_fp8) {
            fmha_prof_params.set_flash_attn_sparse_native_fp8_params(
                true, q.scalar_type() == torch::kBFloat16, p.h_q, p.d_qk, d_v,
                p.s_q, p.s_kv, p.topk, bool(p.attn_sink), topk_len_str, -1, "", 0);
        } else {
            fmha_prof_params.set_flash_attn_sparse_prefill_params(
                q.scalar_type() == torch::kBFloat16, p.h_q, 1, p.d_qk, d_v,
                p.s_q, p.s_kv, p.topk, bool(p.attn_sink), topk_len_str);
        }
        fmha_prof_params.add_mha_params("fused", true);
    }
    ppu::fmha::ProfilingInterface::Instance().instrument(true, fmha_prof_params);
    auto profiling_guard = c10::make_scope_exit([&] {
        ppu::fmha::ProfilingInterface::Instance().instrument(false, fmha_prof_params);
    });
    if (!native_fp8) {
        fused::core_attn::dispatch_fused_prefill(p, p.arch == 89 ? logical_sm_count() : 0);
    } else if (p.s_q && (!p.s_kv || !p.topk)) {
        out.zero_();
        if (native_v41) {
            out_sf.fill_(p.per_token_scale ? 1 : 0x7f7f7f7f);
        } else {
            out_sf.fill_(1e-4f / 448.f);
        }
        max_logits.fill_(-INFINITY);
        lse.fill_(INFINITY);
    } else if (p.s_q && native_v41) {
        fused::core_attn::run_fused_norm_rope_attn_rope_cast_prefill_fp8(p, rotated_query);
    } else if (p.s_q) {
        at::Tensor converted;
        if (kv.scalar_type() == torch::kBFloat16) {
            converted = torch::empty({p.s_kv, 1, p.d_qk}, kv.options().dtype(torch::kFloat8_e4m3fn));
            prepare_sparse_prefill_fp8_kv(p.kv, converted.data_ptr(), p.s_kv, p.d_qk,
                p.stride_kv_s_kv, p.stream, 1.f / p.kv_scale);
            p.kv = converted.data_ptr();
            p.stride_kv_s_kv = p.d_qk;
        }
        p.cache_bytes = p.d_qk;  // The scan sees E4M3 even for BF16 input.
        launch_v32_fp8_flat(p, q);
    }
    return {out, out_sf, max_logits, lse};
}

} // namespace

std::vector<at::Tensor> fused_norm_rope_attn_rope_cast_fwd(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    double sm_scale, int64_t d_v, const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions, bool is_rope_neox_style,
    int64_t rope_dim, const at::Tensor& cos_sin_cache, int64_t n_wv_group,
    int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0) {
    return fused_prefill_impl(q, kv, indices, sm_scale, d_v, attn_sink, topk_length, enable_q_norm,
        rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache, n_wv_group,
        num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0, false, 1., 1.);
}

std::vector<at::Tensor> fused_norm_rope_attn_rope_cast_fwd_out(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    double sm_scale, int64_t d_v, const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions, bool is_rope_neox_style,
    int64_t rope_dim, const at::Tensor& cos_sin_cache, int64_t n_wv_group,
    int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0,
    const at::Tensor& out_data, const at::Tensor& out_scale) {
    return fused_prefill_impl(q, kv, indices, sm_scale, d_v, attn_sink, topk_length, enable_q_norm,
        rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache, n_wv_group,
        num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0, false, 1., 1.,
        FusedOutput{out_data, out_scale});
}

std::vector<at::Tensor> fused_norm_rope_attn_rope_cast_fwd_fp8(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    double sm_scale, int64_t d_v, const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions, bool is_rope_neox_style,
    int64_t rope_dim, const at::Tensor& cos_sin_cache, int64_t n_wv_group,
    int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0, double q_scale, double kv_scale) {
    return fused_prefill_impl(q, kv, indices, sm_scale, d_v, attn_sink, topk_length, enable_q_norm,
        rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache, n_wv_group,
        num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0, true, q_scale, kv_scale);
}

namespace {

std::vector<at::Tensor> fused_decode_impl(
    const at::Tensor& query, const at::Tensor& kv, const at::Tensor& indices,
    double sm_scale, int64_t d_v, const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, const std::optional<at::Tensor>& extra_kv,
    const std::optional<at::Tensor>& extra_indices,
    const std::optional<at::Tensor>& extra_topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions, bool is_rope_neox_style,
    int64_t rope_dim, const at::Tensor& cos_sin_cache, int64_t n_wv_group,
    int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0, bool native_compute, double q_scale, double kv_scale,
    const std::optional<at::Tensor>* prepared_rows = nullptr) {
    // A distinct rank makes post-RoPE, chunk-major Q unambiguous at the ABI.
    const bool rotated_query = native_compute && query.dim() == 4;
    if (rotated_query) {
        TORCH_CHECK(query.size(1) == 32 && query.size(2) == 64 && query.size(3) == 16
            && query.stride(3) == 1 && query.stride(2) == 16 && query.stride(1) == 1024
            && query.stride(0) >= 32768 && query.stride(0) % 16 == 0,
            "Rotated native Q must be [tokens, 32, 64, 16] with contiguous rows and aligned row stride");
    }
    // Both layouts have the same logical token/head/dimension counts.
    const auto q = rotated_query ? query.view({query.size(0), 64, 512}) : query;
    KU_CHECK_DEVICE(q);
    at::cuda::CUDAGuard guard(q.device());
    auto p = make_fused_params(FwdMode::Decode, q, sm_scale, d_v, attn_sink, topk_length, enable_q_norm,
        rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,
        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0,
        native_compute, rotated_query);
    const bool native_v41 = native_compute && p.d_qk == 512;
    TORCH_CHECK(!prepared_rows || native_v41, "Sparse row snapshots require native V4.1 decode");
    TORCH_CHECK(p.s_q > 0);
    KU_CHECK_NDIM(kv, 4);
    KU_CHECK_NDIM(indices, 2);
    KU_CHECK_NDIM(extra_kv, 4);
    KU_CHECK_NDIM(extra_indices, 2);
    KU_CHECK_NDIM(extra_topk_length, 1);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(extra_kv);
    KU_CHECK_DEVICE(extra_indices);
    KU_CHECK_DEVICE(extra_topk_length);
    TORCH_CHECK(kv.device() == q.device() && indices.device() == q.device());
    p.cache_bytes = int64_stride_to_int(kv.size(3));
    const bool flat_v32 = native_compute && p.d_qk == 576 && p.cache_bytes == 576;
    if (native_v41) {
        TORCH_CHECK(p.arch == 89, "FP8 Mega MLA requires PPU0015 (M890P)");
        TORCH_CHECK(p.output_format == OutputFormat::FP8, "Native FP8 Mega requires FP8 output");
        KU_CHECK_DTYPE(kv, torch::kFloat8_e4m3fn);
        TORCH_CHECK((p.h_q == 64 || p.h_q == 128) && p.cache_bytes == 512,
                    "Native FP8 Mega requires H64 or H128, D512 and 512-byte E4M3 KV rows");
        set_native_fp8_scales(p, sm_scale, q_scale, kv_scale);
    } else if (native_compute) {
        TORCH_CHECK(p.d_qk == 576, "V3.2 native FP8 decode requires D576");
        TORCH_CHECK(p.cache_bytes == 656 || flat_v32,
                    "V3.2 native FP8 decode requires 656-byte KV rows or contiguous 576-byte E4M3 rows");
        set_native_fp8_scales(p, sm_scale, q_scale, kv_scale);
        if (flat_v32) {
            TORCH_CHECK(kv.is_contiguous(), "V3.2 576-byte KV pages must be contiguous");
            check_v32_flat_scale(p);
        }
        TORCH_CHECK(indices.size(1) <= 2176, "FP8 Mega MLA supports at most 2176 padded sparse entries");
        TORCH_CHECK(p.h_q != 128,
                    "Native V3.2 fused Decode supports 8 or 64 heads or Kimi H6/H12/H24/H48/H96; "
                    "H128 requires use_fp8_compute=False");
        TORCH_CHECK(int64_t(p.s_q) * v32_head_groups(p.h_q) <= std::numeric_limits<int>::max(),
                    "V3.2 native FP8 decode exceeds the grid limit");
    } else {
        TORCH_CHECK(is_quantized_cache(kv), "KV must have dtype FP8 E4M3, int8 or uint8");
        TORCH_CHECK(p.d_qk == 576 ? p.cache_bytes == 656 : (p.cache_bytes == 528 || p.cache_bytes == 584),
                    "Fused Decode requires D576/656-byte V3.2, D512/584-byte V4, or D512/528-byte V4.1 KV");
    }
    KU_CHECK_DTYPE(indices, torch::kInt32);
    KU_CHECK_DTYPE(extra_indices, torch::kInt32);
    KU_CHECK_DTYPE(extra_topk_length, torch::kInt32);
    const bool native_fp8 = !native_v41 && p.cache_bytes != 528;
    const auto check_native_pages = [](const at::Tensor& cache) {
        TORCH_CHECK(cache.scalar_type() == torch::kFloat8_e4m3fn || cache.scalar_type() == torch::kUInt8,
                    "Native V3.2/V4 KV must contain FP8 E4M3 data");
        TORCH_CHECK(cache.stride(0) >= cache.size(1) * cache.size(3) && cache.stride(0) % 16 == 0
                    && reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0,
                    "Native V3.2/V4 KV pages must not overlap and must be 16-byte aligned");
    };
    if (native_fp8) {
        TORCH_CHECK(p.arch == 89 && !p.enable_q_norm && supports_v32_output(p, flat_v32, q, kv),
                    native_compute
                        ? "Native V3.2 fused Decode requires SM89, Q norm disabled, and FP8 Channel4096 output"
                          " or BF16 output (H6/H12/H24/H48/H64/H96 only, with post-RoPE E4M3/uint8 Q,"
                          " flat 576-byte E4M3/uint8 KV, and no attention sink)"
                        : "Native V3.2/V4 fused Decode requires SM89, 8, 64 or 128 heads, Q norm disabled, and FP8 Channel4096 output");
        const bool q_bytes = q.element_size() == 1;
        TORCH_CHECK((q_bytes ? p.stride_q_s_q % 16 == 0 : p.stride_q_s_q % 8 == 0)
                    && reinterpret_cast<uintptr_t>(p.q) % 16 == 0,
                    "Native V3.2/V4 Q rows must be 16-byte aligned");
        TORCH_CHECK(!q_bytes || p.stride_q_s_q >= int64_t(p.h_q) * p.d_qk,
                    "V3.2 native FP8 decode Q rows must be non-overlapping");
        TORCH_CHECK(p.d_qk != 576 || !extra_kv.has_value(), "V3.2 fused Decode does not support extra KV");
        check_native_pages(kv);
    }
    KU_CHECK_SHAPE(kv, kv.size(0), kv.size(1), 1, p.cache_bytes);
    KU_CHECK_SHAPE(indices, p.s_q, indices.size(1));
    KU_CHECK_SHAPE(extra_topk_length, p.s_q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_LAST_DIM_CONTIGUOUS(extra_kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(extra_indices);
    KU_CHECK_CONTIGUOUS(extra_topk_length);
    TORCH_CHECK(kv.size(1) > 0 && kv.stride(1) == p.cache_bytes);
    TORCH_CHECK(indices.size(1) > 0);
    TORCH_CHECK(extra_kv.has_value() == extra_indices.has_value());
    TORCH_CHECK(extra_kv.has_value() || !extra_topk_length.has_value());
    p.num_blocks = int64_stride_to_int(kv.size(0));
    p.page_block_size = int64_stride_to_int(kv.size(1));
    p.s_kv = int64_stride_to_int(kv.size(0) * kv.size(1));
    p.topk = int64_stride_to_int(indices.size(1));
    p.kv = kv.data_ptr();
    p.indices = indices.data_ptr<int32_t>();
    // With tightly packed pages, page * page_size + slot is a flat row.
    p.stride_kv_s_kv = flat_v32 ? kv.stride(1) : kv.stride(0);
    p.stride_indices_s_q = indices.stride(0);
    if (extra_kv.has_value()) {
        const auto& cache = *extra_kv;
        const auto& extra_idx = *extra_indices;
        TORCH_CHECK(cache.device() == q.device() && extra_idx.device() == q.device());
        if (native_v41) {
            KU_CHECK_DTYPE(cache, torch::kFloat8_e4m3fn);
            TORCH_CHECK(cache.size(3) == 512, "Native FP8 extra KV must have 512 elements per row");
        } else {
            TORCH_CHECK(is_quantized_cache(cache));
            TORCH_CHECK(cache.size(3) == p.cache_bytes || (!native_fp8 && cache.size(3) == 288),
                        "Extra KV must match the primary cache format or use 288-byte V4.1 packed 4-bit KV");
        }
        TORCH_CHECK(cache.size(1) > 0 && cache.stride(1) == cache.size(3));
        if (native_fp8) check_native_pages(cache);
        KU_CHECK_SHAPE(cache, cache.size(0), cache.size(1), 1, cache.size(3));
        KU_CHECK_SHAPE(extra_idx, p.s_q, extra_idx.size(1));
        if (extra_topk_length.has_value()) TORCH_CHECK(extra_topk_length->device() == q.device());
        p.extra_kv = cache.data_ptr();
        p.extra_indices = extra_idx.data_ptr<int32_t>();
        p.extra_topk_length = get_optional_tensor_ptr<int32_t>(extra_topk_length);
        p.extra_num_blocks = int64_stride_to_int(cache.size(0));
        p.extra_page_block_size = int64_stride_to_int(cache.size(1));
        p.extra_topk = int64_stride_to_int(extra_idx.size(1));
        p.stride_extra_kv_block = cache.stride(0);
        p.stride_extra_indices_s_q = extra_idx.stride(0);
        p.extra_fp4 = cache.size(3) == 288;
    }
    p.v41_float_kv = p.arch != 80 || resolve_v41_float_kv(kv, extra_kv);
    TORCH_CHECK(int64_t(p.topk) + p.extra_topk + 63 <= std::numeric_limits<int>::max(),
                "Combined topk exceeds the kernel index range");

    auto [out, out_sf] = allocate_fused_output(p, q);
    auto lse = torch::empty({p.s_q, p.h_q}, q.options().dtype(torch::kFloat32));
    p.lse = lse.data_ptr<float>();
    ppu::fmha::FmhaProfParam fmha_prof_params;
    if (ppu::fmha::ProfilingInterface::Instance().get_op_info()) {
        hggcStreamCaptureStatus capture_status;
        hggcStreamIsCapturing(p.stream, &capture_status);
        std::string topk_len_str;
        std::string extra_topk_len_str;
        if (!native_compute && capture_status != hggcStreamCaptureStatusNone) {
            GraphCaptureModeSuspender protector(hggcStreamCaptureModeRelaxed);
            hggcStream_t side_stream;
            if (hggcStreamCreateWithFlags(&side_stream, hggcStreamNonBlocking) == hggcSuccess) {
                auto stream_guard = c10::make_scope_exit([&] { hggcStreamDestroy(side_stream); });
                if (p.topk_length) {
                    topk_len_str = fmha_prof_params.nvtx_param2str<int>(p.topk_length, p.s_q, side_stream);
                }
                if (p.extra_topk_length) {
                    extra_topk_len_str = fmha_prof_params.nvtx_param2str<int>(p.extra_topk_length, p.s_q, side_stream);
                }
            }
        } else if (capture_status == hggcStreamCaptureStatusNone) {
            if (p.topk_length) {
                topk_len_str = fmha_prof_params.nvtx_param2str<int>(p.topk_length, p.s_q, p.stream);
            }
            if (p.extra_topk_length) {
                extra_topk_len_str = fmha_prof_params.nvtx_param2str<int>(p.extra_topk_length, p.s_q, p.stream);
            }
        }
        if (native_compute) {
            fmha_prof_params.set_flash_attn_sparse_native_fp8_params(
                false, q.scalar_type() == torch::kBFloat16, p.h_q, p.d_qk, d_v,
                p.s_q, p.s_kv, p.topk, bool(p.attn_sink), topk_len_str,
                p.extra_kv ? p.extra_topk : -1, extra_topk_len_str, 0);
        } else {
            fmha_prof_params.set_flash_attn_params(
                q.scalar_type() == torch::kBFloat16, false, p.s_q, p.h_q, 1,
                p.d_qk, d_v, 1, "", p.topk, true, bool(p.attn_sink), topk_len_str,
                p.extra_kv ? p.extra_topk : -1, extra_topk_len_str);
        }
        fmha_prof_params.add_mha_params("fused", true);
    }
    ppu::fmha::ProfilingInterface::Instance().instrument(true, fmha_prof_params);
    auto profiling_guard = c10::make_scope_exit([&] {
        ppu::fmha::ProfilingInterface::Instance().instrument(false, fmha_prof_params);
    });
    if (native_v41) {
        const int64_t width = ((int64_t(p.topk) + 63) / 64 + (int64_t(p.extra_topk) + 63) / 64) * 64;
        TORCH_CHECK(width <= 2176, "FP8 Mega MLA supports at most 2176 padded sparse entries");
        TORCH_CHECK(int64_t(p.s_kv) + int64_t(p.extra_num_blocks) * p.extra_page_block_size
                    <= std::numeric_limits<int>::max(), "FP8 Mega MLA cache index range overflow");
        const auto aligned = [](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
        TORCH_CHECK(aligned(p.kv) && p.stride_kv_s_kv % 16 == 0
                    && (!p.extra_kv || (aligned(p.extra_kv) && p.stride_extra_kv_block % 16 == 0)),
                    "FP8 Mega MLA requires 16-byte-aligned KV pages");
        if (rotated_query)
            TORCH_CHECK(p.per_token_scale, "Rotated native Q requires per-token/group FP32 output scales");
        if (prepared_rows || fused::core_attn::guarded_fp8_verify(p, rotated_query)) {
            TORCH_CHECK(p.per_token_scale && width <= 768, "Invalid output format or width for prepared rows");
            const int pitch = int(width + width / 32 + 16) & ~15;
            const bool refresh = !prepared_rows || !prepared_rows->has_value();
            auto rows = refresh ? torch::empty({p.s_q, pitch}, indices.options()) : **prepared_rows;
            TORCH_CHECK(rows.device() == q.device() && rows.scalar_type() == at::kInt
                && rows.dim() == 2 && rows.size(0) == p.s_q && rows.size(1) == pitch
                && rows.is_contiguous() && aligned(rows.data_ptr()), "Invalid sparse row snapshot");
            if (!refresh) {
                c10::cuda::CUDACachingAllocator::recordStream(rows.storage().data_ptr(),
                    c10::cuda::getCurrentCUDAStream(q.get_device()));
            }
            fused::core_attn::run_native_fp8_verify(p, int(width), pitch, rows.data_ptr<int32_t>(), refresh, rotated_query);
            if (prepared_rows) return {out, out_sf, lse, rows};
            return {out, out_sf, lse};
        }
        if (rotated_query) {
            fused::core_attn::run_native_fp8_verify(p, int(width), 0, nullptr, false, true);
        } else if (p.per_token_scale) {
            fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_fp8_channelwise(p);
        } else {
            fused::core_attn::run_fused_norm_rope_attn_rope_cast_decode_fp8(p);
        }
    } else if (flat_v32) {
        launch_v32_fp8_flat(p, q);
    } else if (native_compute) {
        launch_v32_fp8_decode(p, q);
    } else {
        dispatch_fused_decode(p, q);
    }
    ppu::fmha::ProfilingInterface::Instance().instrument(false, fmha_prof_params);
    profiling_guard.release();
    return {out, out_sf, lse};
}

} // namespace

std::vector<at::Tensor> fused_norm_rope_attn_rope_cast_decode(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    double sm_scale, int64_t d_v, const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, const std::optional<at::Tensor>& extra_kv,
    const std::optional<at::Tensor>& extra_indices,
    const std::optional<at::Tensor>& extra_topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions, bool is_rope_neox_style,
    int64_t rope_dim, const at::Tensor& cos_sin_cache, int64_t n_wv_group,
    int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0) {
    return fused_decode_impl(q, kv, indices, sm_scale, d_v, attn_sink, topk_length,
        extra_kv, extra_indices, extra_topk_length, enable_q_norm, rms_norm_eps, token_positions,
        is_rope_neox_style, rope_dim, cos_sin_cache, n_wv_group, num_per_channels,
        use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0, false, 1., 1.);
}

std::vector<at::Tensor> fused_norm_rope_attn_rope_cast_decode_fp8(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    double sm_scale, int64_t d_v, const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, const std::optional<at::Tensor>& extra_kv,
    const std::optional<at::Tensor>& extra_indices,
    const std::optional<at::Tensor>& extra_topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions, bool is_rope_neox_style,
    int64_t rope_dim, const at::Tensor& cos_sin_cache, int64_t n_wv_group,
    int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0, double q_scale, double kv_scale) {
    return fused_decode_impl(q, kv, indices, sm_scale, d_v, attn_sink, topk_length,
        extra_kv, extra_indices, extra_topk_length, enable_q_norm, rms_norm_eps, token_positions,
        is_rope_neox_style, rope_dim, cos_sin_cache, n_wv_group, num_per_channels,
        use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0, true, q_scale, kv_scale);
}

std::vector<at::Tensor> fused_norm_rope_attn_rope_cast_decode_fp8_rows(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    double sm_scale, int64_t d_v, const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length, const std::optional<at::Tensor>& extra_kv,
    const std::optional<at::Tensor>& extra_indices,
    const std::optional<at::Tensor>& extra_topk_length, bool enable_q_norm,
    double rms_norm_eps, const at::Tensor& token_positions, bool is_rope_neox_style,
    int64_t rope_dim, const at::Tensor& cos_sin_cache, int64_t n_wv_group,
    int64_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0, double q_scale, double kv_scale,
    const std::optional<at::Tensor>& prepared_rows) {
    return fused_decode_impl(q, kv, indices, sm_scale, d_v, attn_sink, topk_length,
        extra_kv, extra_indices, extra_topk_length, enable_q_norm, rms_norm_eps, token_positions,
        is_rope_neox_style, rope_dim, cos_sin_cache, n_wv_group, num_per_channels,
        use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0, true, q_scale, kv_scale, &prepared_rows);
}

int64_t native_fp8_capture_id(const at::Tensor& q) {
    KU_CHECK_DEVICE(q);
    at::cuda::CUDAGuard guard(q.device());
    hggcStreamCaptureStatus status{};
    unsigned long long capture_id = 0;
    C10_CUDA_CHECK(hggcStreamGetCaptureInfo(
        at::cuda::getCurrentCUDAStream().stream(), &status, &capture_id));
    return status == hggcStreamCaptureStatusActive ? static_cast<int64_t>(capture_id) : 0;
}

std::vector<at::Tensor> permute_q_b_proj(
    const at::Tensor& q_b_proj, const at::Tensor& scale_factors, int64_t h_q, int64_t d_q) {
    KU_CHECK_NDIM(q_b_proj, 2);
    KU_CHECK_NDIM(scale_factors, 2);
    KU_CHECK_DEVICE(q_b_proj);
    KU_CHECK_DEVICE(scale_factors);
    KU_CHECK_DTYPE(q_b_proj, torch::kFloat8_e4m3fn);
    KU_CHECK_DTYPE(scale_factors, torch::kInt32);
    TORCH_CHECK(q_b_proj.device() == scale_factors.device());
    TORCH_CHECK(h_q > 0 && d_q > 0 && d_q % 16 == 0);
    TORCH_CHECK(scale_factors.size(1) > 0);
    const int64_t rank = q_b_proj.size(1);
    const int64_t gran = rank / (4 * scale_factors.size(1));
    TORCH_CHECK((gran == 32 || gran == 128) && rank % (gran * 4) == 0);
    KU_CHECK_SHAPE(q_b_proj, h_q * d_q, rank);
    KU_CHECK_SHAPE(scale_factors, h_q * d_q, rank / (gran * 4));
    KU_CHECK_LAST_DIM_CONTIGUOUS(q_b_proj);
    TORCH_CHECK(scale_factors.stride(0) == 1);
    at::cuda::CUDAGuard guard(q_b_proj.device());
    auto weight = torch::empty(q_b_proj.sizes(), q_b_proj.options());
    auto sf = allocate_scale_factor(h_q * d_q, rank, gran, q_b_proj);
    fused::permute_q_b_proj::Params p{
        static_cast<uint32_t>(h_q), static_cast<uint32_t>(d_q),
        static_cast<uint32_t>(rank), static_cast<uint32_t>(gran),
        static_cast<fused::permute_q_b_proj::fp8_e4m3*>(q_b_proj.data_ptr()),
        static_cast<uint64_t>(q_b_proj.stride(0)), scale_factors.data_ptr<int32_t>(),
        static_cast<uint64_t>(scale_factors.stride(1)),
        static_cast<fused::permute_q_b_proj::fp8_e4m3*>(weight.data_ptr()),
        static_cast<uint64_t>(weight.stride(0)), sf.data_ptr<int32_t>(),
        static_cast<uint64_t>(sf.stride(1)), at::cuda::getCurrentCUDAStream().stream()};
    fused::permute_q_b_proj::run_permute_q_b_proj_kernel(p);
    return {weight, sf};
}

std::vector<at::Tensor> permute_wv_proj(
    const at::Tensor& wv_proj, const at::Tensor& scale_factors,
    int64_t wv_group_size, int64_t d_o) {
    KU_CHECK_NDIM(wv_proj, 3);
    KU_CHECK_NDIM(scale_factors, 3);
    KU_CHECK_DEVICE(wv_proj);
    KU_CHECK_DEVICE(scale_factors);
    KU_CHECK_DTYPE(wv_proj, torch::kFloat8_e4m3fn);
    const bool channel_wise = scale_factors.scalar_type() == torch::kFloat32;
    TORCH_CHECK(channel_wise || scale_factors.scalar_type() == torch::kInt32,
                "WV scales must be per-channel FP32 or packed per-32 UE8M0");
    TORCH_CHECK(wv_proj.device() == scale_factors.device());
    TORCH_CHECK(wv_group_size > 0 && d_o == 512);
    TORCH_CHECK(scale_factors.size(2) > 0);
    const int64_t groups = wv_proj.size(0);
    const int64_t rows = wv_proj.size(1);
    const int64_t hidden = wv_group_size * d_o;
    // The K permutation always moves 32-element chunks, independently of the
    // quantization granularity. A per-channel scale is unchanged by this move.
    constexpr int64_t gran = 32;
    TORCH_CHECK(hidden % (gran * 4) == 0);
    KU_CHECK_SHAPE(wv_proj, groups, rows, hidden);
    KU_CHECK_SHAPE(scale_factors, groups, rows, channel_wise ? 1 : hidden / (gran * 4));
    KU_CHECK_LAST_DIM_CONTIGUOUS(wv_proj);
    TORCH_CHECK(channel_wise || scale_factors.stride(1) == 1);
    at::cuda::CUDAGuard guard(wv_proj.device());
    auto weight = torch::empty(wv_proj.sizes(), wv_proj.options());
    auto sf = channel_wise ? scale_factors
                          : allocate_scale_factor(rows, hidden, 32, wv_proj, groups);
    fused::permute_wv_proj::Params p{
        static_cast<uint32_t>(d_o), static_cast<uint32_t>(gran),
        static_cast<uint32_t>(wv_group_size), static_cast<uint32_t>(groups),
        static_cast<uint32_t>(rows),
        static_cast<fused::permute_wv_proj::fp8_e4m3*>(wv_proj.data_ptr()),
        static_cast<uint64_t>(wv_proj.stride(0)), static_cast<uint64_t>(wv_proj.stride(1)),
        channel_wise ? nullptr : scale_factors.data_ptr<int32_t>(),
        static_cast<uint64_t>(scale_factors.stride(0)),
        static_cast<uint64_t>(scale_factors.stride(2)),
        static_cast<fused::permute_wv_proj::fp8_e4m3*>(weight.data_ptr()),
        static_cast<uint64_t>(weight.stride(0)), static_cast<uint64_t>(weight.stride(1)),
        channel_wise ? nullptr : sf.data_ptr<int32_t>(), static_cast<uint64_t>(sf.stride(0)),
        static_cast<uint64_t>(sf.stride(2)), at::cuda::getCurrentCUDAStream().stream()};
    fused::permute_wv_proj::run_permute_wv_proj_kernel(p);
    return {weight, sf};
}
