/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
#pragma once

#ifdef FLASHMLA_C_ENABLE_DECODE_SPARSE

#include "common.h"
#include "sparse_quantized.h"
#include "params.h"
#include "kerutils/common/static_switch.h"
#include "decode/sparse/sparse_decode_wg.h"

template<typename T, bool IsFP8, int Headdim, int Headdim_V,
         bool IsV41FP8, bool IsExtraFP4 = false>
void run_sparse_decode_fwd_dispatch(Flash_fwd_params &params, hggcStream_t stream);
void get_mla_metadata_func(Mla_metadata_params &params, hggcStream_t stream);
void get_mla_uniform_sparse_metadata_func(Mla_metadata_params &params, hggcStream_t stream);
void run_flash_sparse_decode_wg_kernel_v32_fp8(Flash_fwd_params &params, hggcStream_t stream);
void run_v32_compact_h64(Flash_fwd_params &params, hggcStream_t stream);




static bool use_v32_packed_wg(const Flash_fwd_params &p) {
    constexpr int64_t max_int = std::numeric_limits<int>::max();
    constexpr int64_t max_offset = std::numeric_limits<int64_t>::max();
    if (p.d != 576 || p.d_v != 512 ||
        (p.ngroups != 128 && p.ngroups != 64 && p.ngroups != 96 && p.ngroups != 48) ||
        p.h != 1 || p.h_h_k_ratio != 1 || p.b <= 0 || p.q_orig <= 0 ||
        int64_t(p.seqlen_q) != int64_t(p.q_orig) * p.ngroups ||
        p.num_sm_parts <= 0 || p.num_sm_parts > 65535 ||
        p.extra_topk >= 0 || p.extra_k_ptr || p.extra_indices_ptr || p.extra_topk_len_ptr ||
        !flashmla::dsa::sparse_decode_m128_index_tiles_supported(p) || p.topk > max_int - 127 ||
        p.num_blocks <= 0 || p.page_block_size <= 0 ||
        (p.page_block_size & (p.page_block_size - 1)) != 0)
        return false;

    const auto aligned16 = [](const void *ptr) {
        return ptr && (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{15}) == 0;
    };
    if (!aligned16(p.q_ptr) || !aligned16(p.o_ptr) || !aligned16(p.k_ptr) ||
        !p.indices_ptr || !p.tile_scheduler_metadata_ptr || !p.num_splits_ptr ||
        p.k_row_stride != 656 || p.k_batch_stride < int64_t(p.page_block_size) * 656 ||
        p.k_batch_stride % 16 != 0 ||
        p.q_row_stride < 576 || p.q_row_stride > max_int || p.q_row_stride % 8 != 0 ||
        p.q_batch_stride <= 0 || p.q_batch_stride % 8 != 0 ||
        p.o_row_stride < 512 || p.o_row_stride % 8 != 0 ||
        p.o_batch_stride <= 0 || p.o_batch_stride % 8 != 0 ||
        p.indices_batch_stride < 0 || p.indices_row_stride < 0)
        return false;

    // Split-output indexing remains int32 even when cache addresses are wide.
    if ((int64_t(p.b) + p.num_sm_parts) * p.seqlen_q > max_int / 512)
        return false;
    const auto span_fits = [](int batches, int rows, int64_t batch_stride,
                              int64_t row_stride, int64_t width, int64_t limit) {
        if (row_stride > 0 && int64_t(rows - 1) > (limit - width) / row_stride)
            return false;
        const int64_t row_span = int64_t(rows - 1) * row_stride + width;
        return batch_stride == 0 || int64_t(batches - 1) <= (limit - row_span) / batch_stride;
    };
    return span_fits(p.num_blocks, p.page_block_size, p.k_batch_stride, 656, 656, max_offset) &&
           span_fits(p.b, p.seqlen_q, p.q_batch_stride, p.q_row_stride, 576, max_offset / 2) &&
           span_fits(p.b, p.seqlen_q, p.o_batch_stride, p.o_row_stride, 512, max_offset / 2) &&
           span_fits(p.b, p.q_orig, p.indices_batch_stride, p.indices_row_stride, p.topk, max_offset / 4);
}

// The partial-head kernels consume absolute KV slots. With packed query
// strides, a full wave can end inside a multi-token batch. Reshape only
// the local launch descriptor so the caller's metadata stays reusable.
static int v32_partial_query_tail(Flash_fwd_params& p, int sm_count) {
    const int64_t queries = int64_t(p.b) * p.q_orig;
    if (queries <= sm_count || queries > 65535) return 0;
    const int tail = queries % sm_count;
    // H96 can run even a single full wave with its 48+48 head layout.
    // A wider tail can fit one long and two short K partitions on each
    // remaining CU. Limit the extra merge to grids with a material tail.
    const bool staggered = p.ngroups == 96 && queries <= 10 * sm_count &&
        flashmla::dsa::v32_staggered_tail(tail);
    const int min_parts = p.ngroups == 96 ? 2 : 3;
    if (!tail || (!staggered && tail * min_parts > sm_count)) return 0;
    // Capacity is a scheduling hint only. Short caches rarely repay
    // the extra launch, even when the final wave is nearly empty.
    if (int64_t(p.num_blocks) * p.page_block_size < int64_t(p.b) * (p.topk + p.topk / 2))
        return 0;
    if (p.q_batch_stride != int64_t(p.seqlen_q) * p.q_row_stride ||
        p.o_batch_stride != int64_t(p.seqlen_q) * p.o_row_stride ||
        p.indices_batch_stride != int64_t(p.q_orig) * p.indices_row_stride)
        return 0;
    p.q_batch_stride /= p.q_orig;
    p.o_batch_stride /= p.q_orig;
    p.indices_batch_stride = p.indices_row_stride;
    p.b = static_cast<int>(queries);
    p.q_orig = 1;
    p.seqlen_q = p.ngroups;
    return tail;
}

namespace flashmla::dsa::v41 {
void run_h8_fp8_fp4_direct(Flash_fwd_params &, hggcStream_t);
}

static int v41_h8_direct_parts(const Flash_fwd_params &p) {
    constexpr int kMainPage = 128;
    constexpr int kExtraPage = 64;
    if (p.ngroups != 8 || p.h != 1 || p.d != 512 || p.d_v != 512 ||
        p.topk != kMainPage || p.extra_topk != 512 ||
        p.page_block_size != kMainPage || p.extra_page_block_size != kExtraPage ||
        p.k_batch_stride != kMainPage * 528 || p.extra_k_batch_stride != kExtraPage * 288 ||
        p.num_blocks <= 0 || p.extra_num_blocks <= 0 || p.q_orig <= 0)
        return 0;

    const auto aligned = [](const void *ptr) {
        return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{15}) == 0;
    };
    const auto aligned_qo_strides = [](int64_t batch_stride, int64_t row_stride) {
        return batch_stride > 0 && batch_stride % 8 == 0 &&
               row_stride >= 512 && row_stride % 8 == 0 &&
               row_stride <= std::numeric_limits<int>::max();
    };
    if (!aligned(p.q_ptr) || !aligned(p.o_ptr) || !aligned(p.k_ptr) || !aligned(p.extra_k_ptr) ||
        !aligned_qo_strides(p.q_batch_stride, p.q_row_stride) ||
        !aligned_qo_strides(p.o_batch_stride, p.o_row_stride))
        return 0;

    const auto *device = at::cuda::getCurrentDeviceProperties();
    if (device->major != 8 || device->minor != 9) return 0;
    const int parts = 2 * get_num_sm_parts(p.ngroups, p.h, p.b, /*is_sparse_attn=*/true);
    const int64_t queries = int64_t(p.b) * p.q_orig;
    return parts > 0 && queries >= parts && queries <= std::numeric_limits<int>::max() ? parts : 0;
}

namespace flashmla::dsa::hs64 {
bool supports_v41_packed_flat_mtp(const Flash_fwd_params &, int extra_bytes);
bool try_v41_fp8_head_split(const Flash_fwd_params &, hggcStream_t);
void run_v41_packed_page_decode(Flash_fwd_params &, hggcStream_t, bool sm80);
void run_legacy_int8_decode(Flash_fwd_params &, hggcStream_t);
}

static bool use_sm80_legacy_int8_hs64(const Flash_fwd_params &p) {
    constexpr int kLegacyInt8PageSize = 64;
    const auto *device = at::cuda::getCurrentDeviceProperties();
    const bool fixed_case = p.b == 64 && p.topk == 640;
    const int cache_bytes = p.d == 576 ? 656 : 584;
    const auto aligned = [](const void *ptr) {
        return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
    };
    return device->major == 8 && device->minor == 0 && fixed_case &&
        p.q_orig == 1 && p.ngroups == 64 && p.h == 1 && p.seqlen_q == 64 &&
        (p.d == 512 || p.d == 576) && p.d_v == 512 &&
        p.extra_topk < 0 && !p.topk_len_ptr && !p.attn_sink_ptr && p.num_sm_parts > 0 &&
        p.page_block_size == kLegacyInt8PageSize && p.num_blocks > 0 &&
        p.k_batch_stride == kLegacyInt8PageSize * cache_bytes &&
        uint64_t(p.num_blocks) * p.k_batch_stride <= std::numeric_limits<uint32_t>::max() &&
        p.q_row_stride == p.d && p.q_batch_stride == 64 * p.d &&
        p.o_row_stride == p.d_v && p.o_batch_stride == 64 * p.d_v &&
        aligned(p.q_ptr) && aligned(p.k_ptr) && aligned(p.o_ptr);
}

template<bool ExtraFP4 = true>
static bool use_v41_packed_h64(const Flash_fwd_params &p) {
    constexpr int extra_bytes = ExtraFP4 ? 288 : 528;
    const bool fixed_window = p.topk == 128 && p.page_block_size == 128;
    const bool ragged_window = p.topk == 256 && p.page_block_size == 256;
    if ((!fixed_window && !ragged_window) || p.ngroups != 64 || p.h != 1 ||
        p.num_blocks <= 0 || p.extra_num_blocks <= 0 ||
        p.d != 512 || p.d_v != 512 || p.extra_topk != 512 || p.extra_page_block_size != 64 ||
        p.k_batch_stride != p.page_block_size * 528 || p.extra_k_batch_stride != 64 * extra_bytes ||
        p.b <= 0 || p.b > 65535 || p.num_sm_parts <= 0)
        return false;

    const auto aligned = [](const void *ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0; };
    const auto max_stride = std::numeric_limits<int>::max();
    if (!aligned(p.q_ptr) || !aligned(p.o_ptr) || !aligned(p.k_ptr) || !aligned(p.extra_k_ptr) ||
        p.q_batch_stride <= 0 || p.q_batch_stride % 8 != 0 ||
        p.q_row_stride < p.d || p.q_row_stride > max_stride || p.q_row_stride % 8 != 0 ||
        p.indices_batch_stride < 0 || p.indices_row_stride < 0 || p.indices_row_stride > max_stride ||
        p.extra_indices_batch_stride < 0 || p.extra_indices_row_stride < 0 || p.extra_indices_row_stride > max_stride)
        return false;

    const auto *device = at::cuda::getCurrentDeviceProperties();
    if (device->major == 8 && device->minor == 0) {
        return ExtraFP4 && fixed_window && p.q_orig == 1 && p.b >= 40 &&
               !p.topk_len_ptr && !p.extra_topk_len_ptr &&
               p.o_batch_stride > 0 && p.o_batch_stride % 8 == 0 &&
               p.o_row_stride >= p.d_v && p.o_row_stride <= max_stride && p.o_row_stride % 8 == 0;
    }
    const int sm_count = device->multiProcessorCount;
    if (device->major != 8 || device->minor != 9 || sm_count != 39) return false;
    const bool fixed_lengths = fixed_window && !p.topk_len_ptr &&
        !p.extra_topk_len_ptr && !p.attn_sink_ptr;
    if constexpr (ExtraFP4) {
        if (p.q_orig == 2) {
            // Only the flat view is enabled for Sq2. Keep the ordinary split
            // path when Q, O, or either index tensor cannot be flattened.
            // With a fixed 128+512 window, the B8 schedule already assigns
            // each query its full KV range. Use the packed kernel and skip combine.
            const bool small_fixed_batch = p.b == 8 && fixed_lengths;
            return (int64_t(p.b) * p.q_orig >= 2 * sm_count || small_fixed_batch) &&
                   p.o_row_stride >= p.d_v && p.o_row_stride <= max_stride && p.o_row_stride % 8 == 0 &&
                   flashmla::dsa::hs64::supports_v41_packed_flat_mtp(p, extra_bytes);
        }
    }
    // On FP8 + FP8, a full query per CTA also wins when the last of
    // the first two waves fills at least half the CUs. Retain split-KV
    // for smaller tails where it can balance work across more CUs.
    const int64_t queries = int64_t(p.b) * p.q_orig;
    const bool packed_grid = queries >= 2 * sm_count ||
        (!ExtraFP4 && queries > 0 && (queries - 1) % sm_count >= sm_count / 2);
    if (p.q_orig != 1)
        return fixed_window && (p.q_orig == 3 || p.q_orig == 4 || p.q_orig == 5) &&
               packed_grid;

    // At B64 the split scheduler groups complete queries on the same CTA.
    // Assign each query its own CTA in the existing packed kernel.
    const bool small_fixed_batch = ExtraFP4 && p.b == 64 && fixed_lengths &&
        p.seqlen_q == 64 && p.o_batch_stride > 0 && p.o_batch_stride % 8 == 0 &&
        p.o_row_stride >= p.d_v && p.o_row_stride <= max_stride && p.o_row_stride % 8 == 0;
    return packed_grid || small_fixed_batch;
}

static bool use_v41_packed_fp8_extra_h64(const Flash_fwd_params &p) {
    const int sq = p.q_orig;
    if (!(sq == 1 || sq == 3 || sq == 4 || sq == 5) || p.b <= 0 || p.b > 65535 / sq ||
        p.seqlen_q != 64 * sq ||
        p.o_row_stride < p.d_v || p.o_row_stride > std::numeric_limits<int>::max() ||
        p.o_row_stride % 8 != 0 || !use_v41_packed_h64<false>(p))
        return false;
    if (sq == 1) return true;
    const auto affine = [](int64_t batch_pitch, int64_t row_pitch, int rows) {
        return batch_pitch > 0 && row_pitch > 0 &&
               batch_pitch % rows == 0 && batch_pitch / rows == row_pitch;
    };
    return affine(p.q_batch_stride, p.q_row_stride, sq * 64) &&
           affine(p.o_batch_stride, p.o_row_stride, sq * 64) &&
           affine(p.indices_batch_stride, p.indices_row_stride, sq) &&
           affine(p.extra_indices_batch_stride, p.extra_indices_row_stride, sq);
}

static bool use_v41_packed_swa_h64(const Flash_fwd_params &p) {
    // One CTA owns a whole SWA row (one or two pairs of 64-token tiles).
    // Packed addressing requires unpadded pages matching the index capacity.
    const auto aligned = [](const void *ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0; };
    const auto valid_stride = [](int64_t stride) {
        return stride >= 512 && stride <= std::numeric_limits<int>::max() && stride % 8 == 0;
    };
    return p.extra_topk < 0 && p.b <= 65535 && p.q_orig > 0 &&
           int64_t(p.b) * p.q_orig <= std::numeric_limits<int>::max() / 64 &&
           (p.topk == 128 || p.topk == 256) && p.page_block_size == p.topk &&
           p.k_batch_stride == p.page_block_size * 528 &&
           flashmla::dsa::sparse_decode_hs64_v41_supported(p, false) &&
           aligned(p.q_ptr) && aligned(p.o_ptr) && aligned(p.k_ptr) &&
           valid_stride(p.q_row_stride) && valid_stride(p.o_row_stride) &&
           p.q_batch_stride > 0 && p.q_batch_stride % 8 == 0 &&
           p.o_batch_stride > 0 && p.o_batch_stride % 8 == 0 && p.indices_batch_stride >= 0;
}

static std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>,
                  std::optional<at::Tensor>, std::optional<at::Tensor>>
sparse_attn_decode_interface(
    at::Tensor &q,                               // batch_size x seqlen_q_ori x num_heads_ori x head_size
    const at::Tensor &kv,                        // num_blocks x page_block_size x num_heads_k x head_size
    const int head_size_v,
    const at::Tensor &indices,                   // batch_size x seqlen_q_ori x topk
    const std::optional<at::Tensor> &attn_sink,  // num_heads_q
    std::optional<at::Tensor> topk_length,        // batch_size
    std::optional<at::Tensor> &tile_scheduler_metadata,   // num_sm_parts x TileSchedulerMetaDataSize
    std::optional<at::Tensor> &num_splits,                // batch_size + 1
    const std::optional<at::Tensor> &extra_kv,            // extra_num_blocks x extra_page_block_size x num_heads_k x head_size
    const std::optional<at::Tensor> &extra_indices,       // batch_size x seqlen_q_ori x extra_topk
    std::optional<at::Tensor> extra_topk_length,          // batch_size
    const float softmax_scale,
    const std::optional<at::Tensor> &out_,                // batch_size x seqlen_q_ori x num_heads_ori x head_size_v
    const bool enable_batch_invariant,
    // HS64-specific scheduler cache, carried on the Python-side
    // FlashMLASchedMeta object alongside tile_scheduler_metadata/num_splits.
    // In:  the tensors produced by a previous call sharing this scheduler
    //      object (std::nullopt on the first layer).
    // Out: the 128-token HS64 schedule and its num_splits, so the next layer
    //      reuses them instead of recomputing (see the HS64 branch below).
    std::optional<at::Tensor> &hs64_tile_scheduler_metadata,
    std::optional<at::Tensor> &hs64_num_splits
) {
    // Packed caches include scale/RoPE storage beyond D. Only the flat,
    // dimension-matched encoding dispatches to the quantized compute backend.
    if (kv.scalar_type() == torch::kFloat8_e4m3fn && q.dim() == 4 && kv.dim() == 4 &&
        kv.size(3) == q.size(3)) {
        auto result = flashmla::quantized_attention::paged_attention(q, kv, head_size_v,
            indices, softmax_scale, attn_sink, topk_length, extra_kv, extra_indices,
            extra_topk_length, out_, enable_batch_invariant);
        return {result[0], result[1], tile_scheduler_metadata, num_splits,
                hs64_tile_scheduler_metadata, hs64_num_splits};
    }

    bool is_fp8 = (kv.dtype() == torch::kFloat8_e4m3fn ||
                   kv.dtype() == torch::kInt8 ||
                   kv.dtype() == torch::kUInt8);
    bool is_v41_fp8 = false;
    bool is_extra_fp4 = false;
    constexpr int64_t v40_cores = 39;
    const int64_t queries = q.size(0) * q.size(1);
    const bool partial_wave = queries * 2 >= v40_cores && queries * 2 < 3 * v40_cores;
    // Only the partially filled waves between the two whole-query thresholds
    // need the padded H64 specialization. Both launch and schedule use this test.
    const bool padded_h64_tail = is_fp8 && q.size(2) == 64 && q.size(3) == 576 &&
        kv.size(1) == 64 && kv.size(2) == 1 && kv.size(3) == 656 && kv.stride(0) == 65 * 656 &&
        indices.size(-1) == 2048 && !enable_batch_invariant && !topk_length && !attn_sink &&
        !extra_kv && !extra_indices && !extra_topk_length &&
        flashmla::dsa::v32_use_complete_queries(queries, 2048, 39, true) &&
        !flashmla::dsa::v32_use_complete_queries(queries, 2048, 39);
    // Eight pages per request hold one quarter of TopK. This is only a
    // cost estimate. Shared pages and repeated indices are valid.
    const bool compact_h64 = padded_h64_tail && kv.size(0) <= q.size(0) * 8;

    // A small pool compared with the index width hints at a few long HCA
    // rows among many short ones. Capacity affects only the cost model.
    // Partition boundaries and masks still use the device-side lengths.
    enum class HcaSchedule { Default, SplitHeads, SplitKeys };
    const auto hca_schedule = [&] {
        if (enable_batch_invariant || !is_fp8 || kv.size(3) != 584 || kv.size(2) != 1 ||
            q.size(2) != 128 || !extra_kv || extra_kv->size(1) != 2 || !extra_topk_length ||
            !extra_indices || queries < 8 || queries >= 4 * v40_cores)
            return HcaSchedule::Default;
        const int64_t width = extra_indices->size(-1);
        const int64_t capacity = extra_kv->size(0) * extra_kv->size(1);
        const int64_t slots = std::min(kv.size(0), q.size(0)) * width;
        if (width < 512 || width > 4096 || capacity * 4 >= slots)
            return HcaSchedule::Default;

        // M64 supplies two independent head tiles. For a single short
        // query per request the M128 tile wins once a full wave fits.
        const bool short_main = q.size(1) == 1 && kv.size(1) <= 128;
        const bool split_heads = width <= 512 ? !short_main || queries < v40_cores
            : width <= 1024 ? capacity * 8 < slots : short_main;
        if (queries * 2 < 3 * v40_cores && split_heads)
            return HcaSchedule::SplitHeads;

        // For longer rows shorten the last M128 task by allowing more
        // key splits. Preserve the default cost for existing M64 stripes.
        const int64_t wave_limit = width > 2048 ? 4 : kv.size(1) <= 128 ? 3 : 2;
        if (width > 1024 && !(width >= 2048 && partial_wave) && queries < wave_limit * v40_cores)
            return HcaSchedule::SplitKeys;
        return HcaSchedule::Default;
    }();

    // Capability checks and metadata creation must use the same device as dispatch.
    at::cuda::CUDAGuard device_guard{q.device()};
    const bool v32_extra = is_fp8 && q.size(-1) == 576 &&
        (extra_kv || extra_indices || extra_topk_length) && is_sm89_or_newer();
    if (v32_extra) {
        TORCH_CHECK(extra_kv && extra_indices,
                    "V3.2 extra KV and extra indices must be supplied together");
        const auto check_pool = [&](const at::Tensor &cache, const at::Tensor &ids, const char *pool) {
            TORCH_CHECK(ids.dim() == 3 && ids.size(0) == q.size(0) && ids.size(1) == q.size(1) &&
                        ids.stride(-1) == 1 && ids.scalar_type() == torch::kInt32 && ids.device() == q.device(),
                        "V3.2 ", pool, " indices must be int32 [batch, queries, topk] on the query device");
            TORCH_CHECK(cache.dim() == 4 && cache.size(1) > 0 && cache.size(2) == 1 &&
                        cache.device() == q.device() && (ids.size(2) == 0 || cache.size(0) > 0),
                        "Invalid V3.2 ", pool, " KV cache");
            if (ids.size(2) > 0) {
                TORCH_CHECK((reinterpret_cast<uintptr_t>(cache.data_ptr()) & 15u) == 0 &&
                            cache.stride(0) % 16 == 0,
                            "V3.2 ", pool, " KV base and page stride must be 16-byte aligned");
            }
        };
        check_pool(kv, indices, "primary");
        check_pool(*extra_kv, *extra_indices, "extra");
        // Reserve room for the primary placeholder and rounding both pools to K64.
        TORCH_CHECK(indices.size(2) + extra_indices->size(2) <= std::numeric_limits<int>::max() - 127,
                    "V3.2 combined index width is too large");

        // Both the scheduler and the decode kernel read lengths with unit stride.
        const auto prepare_lengths = [&](std::optional<at::Tensor> &lengths, const char *pool) {
            if (!lengths) return;
            TORCH_CHECK(lengths->dim() == 1 && lengths->size(0) == q.size(0) &&
                        lengths->device() == q.device() && lengths->scalar_type() == torch::kInt32,
                        "Invalid V3.2 ", pool, " topk lengths");
            if (!lengths->is_contiguous()) lengths = lengths->contiguous();
        };
        prepare_lengths(topk_length, "primary");
        prepare_lengths(extra_topk_length, "extra");
        TORCH_CHECK(!attn_sink || (attn_sink->dim() == 1 && attn_sink->size(0) == q.size(2) &&
                    attn_sink->device() == q.device() && attn_sink->is_contiguous() &&
                    attn_sink->scalar_type() == torch::kFloat32),
                    "V3.2 attn_sink must be contiguous float32 [heads] on the query device");
    }

    // ========== Phase 1: Lazy metadata ==========
    if (!tile_scheduler_metadata.has_value()) {
        const auto sizes = q.sizes();
        const int batch_size = sizes[0];
        const int num_heads_ori = sizes[2];
        const int num_heads_k = kv.size(2);
        TORCH_CHECK(num_heads_ori % num_heads_k == 0);
        const int ngroups = num_heads_ori / num_heads_k;

        int num_sm_parts = get_num_sm_parts(ngroups, num_heads_k, batch_size, /*is_sparse_attn=*/true);

        // HS64 advances by 128 tokens. FP8 and the M128 WG kernel
        // preserve main's original 64-token scheduler quantum.
        int block_size_n = flashmla::dsa::sparse_decode_metadata_block_size_n(
            ngroups, is_fp8);

        static constexpr int fixed_overhead_num_blocks = 5;

        // H128/Sq1 WG128 has one M tile: candidate CU / gcd(1, CU) parts.
        // Use its own work guard so the unchanged launcher selects WG128.
        if (!is_fp8 && is_sm89_or_newer() && ngroups == 128 &&
            num_heads_k == 1 && sizes[1] == 1) {
            const auto *dprops = at::cuda::getCurrentDeviceProperties();
            int wg_parts = dprops->multiProcessorCount;
            if (std::string(dprops->name).find("810E") != std::string::npos) wg_parts = 20;
            Flash_fwd_params index_shape = {};
            index_shape.topk = indices.size(-1);
            index_shape.extra_topk = extra_indices.has_value()
                ? (int)extra_indices->size(-1) : -1;
            const auto is_pow2 = [](int n) { return n > 0 && (n & (n - 1)) == 0; };
            const int64_t kv_tokens = int64_t(index_shape.topk) +
                std::max(index_shape.extra_topk, 0);
            const int64_t batch_cost = cutlass::ceil_div(kv_tokens, int64_t(block_size_n)) +
                fixed_overhead_num_blocks;
            const int64_t payload = cutlass::ceil_div(int64_t(batch_size) * batch_cost,
                int64_t(wg_parts)) + fixed_overhead_num_blocks;
            // Prefer legacy stripes for small uniform workloads that split batches.
            const bool keep_legacy_stripe = !topk_length.has_value() &&
                !extra_topk_length.has_value() && int64_t(num_sm_parts) * 2 == wg_parts &&
                int64_t(batch_size) >= wg_parts &&
                int64_t(batch_size) * kv_tokens <= int64_t(wg_parts) * 3584 &&
                payload % batch_cost > fixed_overhead_num_blocks;
            if (is_pow2(kv.size(1)) &&
                (!extra_kv.has_value() || is_pow2(extra_kv->size(1))) &&
                flashmla::dsa::sparse_decode_m128_index_tiles_supported(index_shape) &&
                int64_t(batch_size) * kv_tokens > int64_t(wg_parts) * 256 &&
                !keep_legacy_stripe) {
                num_sm_parts = wg_parts;
            }
        }

        const auto *dprops = at::cuda::getCurrentDeviceProperties();
        const bool is_810e = std::string(dprops->name).find("810E") != std::string::npos;
        const int logical_sm_count = is_810e ? 20 : dprops->multiProcessorCount;
        const int q_aware_parts = is_810e && is_fp8 && kv.size(3) == 584 && sizes[1] <= logical_sm_count
            ? num_sm_parts
            : std::max(logical_sm_count / std::max(int(sizes[1]), 1), 1);
        num_sm_parts = enable_batch_invariant ? 1 : std::min(num_sm_parts, q_aware_parts);

        auto options = q.options().dtype(torch::kInt32);
        auto tile_scheduler_metadata_t = torch::empty({num_sm_parts, TileSchedulerMetaDataSize}, options);
        auto num_splits_t = torch::empty({batch_size + 1}, options);

        auto meta_stream = at::cuda::getCurrentCUDAStream().stream();
        Mla_metadata_params meta_params = {};
        meta_params.seqlens_k_ptr = nullptr;
        meta_params.tile_scheduler_metadata_ptr = tile_scheduler_metadata_t.data_ptr<int>();
        meta_params.num_splits_ptr = num_splits_t.data_ptr<int>();
        meta_params.batch_size = batch_size;
        meta_params.block_size_n = block_size_n;
        // Charge the row transition in 64-key tiles. A full H128 WG
        // carries more accumulator state than the smaller head tiles.
        const bool v32_fixed = is_fp8 && dprops->major == 8 && dprops->minor == 9 &&
            sizes[3] == 576 && kv.size(3) == 656 && num_heads_k == 1 &&
            (ngroups == 8 || ngroups == 16 || ngroups == 32 || ngroups == 64 || ngroups == 128) &&
            !enable_batch_invariant && !topk_length &&
            !extra_kv && !extra_indices && !extra_topk_length &&
            indices.size(-1) >= 1024 && indices.size(-1) <= 2048 &&
            batch_size > 0 && batch_size <= num_sm_parts;
        const bool split_long_rows = hca_schedule == HcaSchedule::SplitKeys &&
            dprops->major == 8 && dprops->minor == 9 && logical_sm_count == v40_cores;
        meta_params.fixed_overhead_num_blocks = v32_fixed
            ? (ngroups == 128 ? 4 : ngroups == 64 ? 2 : 3)
            : (split_long_rows ? 1 : fixed_overhead_num_blocks);
        meta_params.num_sm_parts = num_sm_parts;
        meta_params.topk = indices.size(-1);
        meta_params.extra_topk = extra_indices.has_value() ? (int)extra_indices->size(-1) : 0;
        meta_params.clamp_sparse_lengths = v32_extra;
        meta_params.topk_length = topk_length.has_value() ? topk_length->data_ptr<int>() : nullptr;
        meta_params.extra_topk_length = extra_topk_length.has_value() ? extra_topk_length->data_ptr<int>() : nullptr;

        // Single-token decode has one part per SM. Build its fixed-width
        // schedule without walking each request serially. Keep the cached
        // metadata available to subsequent layers, including split launches.
        if (compact_h64 && sizes[1] == 1 && num_sm_parts == 39 &&
            dprops->major == 8 && dprops->minor == 9 && logical_sm_count == 39)
            get_mla_uniform_sparse_metadata_func(meta_params, meta_stream);
        else
            get_mla_metadata_func(meta_params, meta_stream);

        tile_scheduler_metadata = tile_scheduler_metadata_t;
        num_splits = num_splits_t;
    }

    // ========== Phase 2: Kernel dispatch ==========
    auto [cc_major, cc_minor] = get_compute_capability(get_current_device());
    bool is_sm8x = cc_major == 8 && cc_minor >= 0;
    TORCH_CHECK(is_sm8x);

    auto q_dtype = q.dtype();
    TORCH_CHECK(q_dtype == torch::kBFloat16, "Sparse only supports BFloat16");
    if (!is_fp8) {
        TORCH_CHECK(kv.dtype() == q_dtype, "query and key must have the same dtype");
    } else {
        TORCH_CHECK(kv.dtype() == torch::kFloat8_e4m3fn || kv.dtype() == torch::kInt8 || kv.dtype() == torch::kUInt8, "key must have dtype fp8_e4m3fn or int8 or uint8");
    }
    CHECK_DEVICE(q); CHECK_DEVICE(kv);
    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(kv.stride(-1) == 1, "Input tensor must have contiguous last dimension");

    const auto sizes = q.sizes();
    const int batch_size = sizes[0];
    const int seqlen_q_ori = sizes[1];
    const int num_heads_ori = sizes[2];
    const int head_size = sizes[3];
    TORCH_CHECK(head_size % 8 == 0, "head_size should be a multiple of 8");
    TORCH_CHECK(head_size_v % 32 == 0, "head_size_v should be a multiple of 32");
    TORCH_CHECK(head_size == 576 || head_size == 512);

    const int num_blocks = kv.size(0);
    const int page_block_size = kv.size(1);
    const int num_heads_k = kv.size(2);
    TORCH_CHECK(batch_size > 0, "batch size must be postive");
    TORCH_CHECK(num_heads_ori % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");

    if (is_fp8) {
        int bytes_per_token;
        if (head_size == 576 && head_size_v == 512) {
            // V3.2 style
            bytes_per_token = 512 + 64*2 + (512/128)*4;
        } else if (head_size == 512 && head_size_v == 512) {
            const int actual_bytes_per_token = kv.size(3);
            TORCH_CHECK(actual_bytes_per_token == 584 || actual_bytes_per_token == 528,
                        "DeepSeek V4/V4.1 FP8 KV cache must use 584 or 528 bytes per token, got ", actual_bytes_per_token);
            bytes_per_token = actual_bytes_per_token;
            is_v41_fp8 = bytes_per_token == 528;
        } else {
            TORCH_CHECK(false, "Unsupported head sizes for is_fp8_kvcache == True");
        }
        CHECK_SHAPE(kv, num_blocks, page_block_size, num_heads_k, bytes_per_token);
        TORCH_CHECK(num_heads_k == 1, "Currently the number of k heads must be 1 when is_fp8_kvcache is True");
        TORCH_CHECK(kv.stride(1) == bytes_per_token, "The whole block must be contiguous when is_fp8_cache is True");
        if (extra_kv.has_value()) {
            TORCH_CHECK(extra_kv->dtype() == torch::kFloat8_e4m3fn ||
                            extra_kv->dtype() == torch::kInt8 || extra_kv->dtype() == torch::kUInt8,
                        "FP8/FP4 extra_kv must use a one-byte storage dtype");
            CHECK_DEVICE(extra_kv.value());
            TORCH_CHECK(extra_kv->stride(-1) == 1,
                        "extra_kv must have contiguous packed bytes");
            const int extra_bytes_per_token = extra_kv->size(3);
            is_extra_fp4 = extra_bytes_per_token == 288;
            TORCH_CHECK(extra_bytes_per_token == bytes_per_token || (is_v41_fp8 && is_extra_fp4),
                        "extra_kv must match the primary layout, except V4.1 FP8 may pair with V4.1 FP4 (288 bytes), got ",
                        extra_bytes_per_token);
            CHECK_SHAPE(extra_kv.value(), extra_kv->size(0), extra_kv->size(1), num_heads_k, extra_bytes_per_token);
            TORCH_CHECK(extra_kv->stride(1) == extra_bytes_per_token,
                        "extra_kv rows must expose bytes_per_token stride");
        }
    } else if (extra_kv.has_value()) {
        TORCH_CHECK(extra_kv->dtype() == kv.dtype(),
                    "BF16 extra_kv must have the same dtype as the primary KV cache");
        CHECK_DEVICE(extra_kv.value());
        CHECK_SHAPE(extra_kv.value(), extra_kv->size(0), extra_kv->size(1), num_heads_k, head_size);
        TORCH_CHECK(extra_kv->stride(-1) == 1,
                    "BF16 extra_kv must have contiguous head dimension");
    }
    // Match the fused SM80 path's encoding convention for packed KV.
    const bool v41_float_kv = is_fp8 &&
        (cc_major != 8 || cc_minor != 0 || resolve_v41_float_kv(kv, extra_kv));

    const int topk = indices.size(-1);
    CHECK_DEVICE(indices);
    CHECK_SHAPE(indices, batch_size, seqlen_q_ori, topk);
    TORCH_CHECK(indices.dtype() == torch::kInt32, "indices must have dtype int32");
    TORCH_CHECK(indices.stride(-1) == 1, "indices must have contiguous last dimension");

    const int ngroups = num_heads_ori / num_heads_k;
    const int seqlen_q = seqlen_q_ori * ngroups;
    const int num_heads = num_heads_k;

    const bool use_v41_wg = is_v41_fp8 &&
        flashmla::dsa::v41::sparse_decode_wg_v41_supported(
        is_sm89_or_newer(), ngroups, page_block_size,
        extra_kv.has_value() ? static_cast<int>(extra_kv->size(1)) : 0);
    if (use_v41_wg) {
        // Keep query/head strides: flattening a strided MTP Q can require a copy.
        if (!flashmla::dsa::v41::sparse_decode_wg_v41_q_alignment_supported(
                q.data_ptr(), q.stride(0), q.stride(1), q.stride(2), head_size)) {
            // clone also repairs an unaligned offset on an otherwise contiguous view.
            q = q.clone(at::MemoryFormat::Contiguous);
        }
    } else {
        q = q.view({batch_size, seqlen_q_ori, num_heads_k, ngroups, head_size}).transpose(2, 3)
                .reshape({batch_size, seqlen_q, num_heads, head_size});
    }

    auto opts = q.options();
    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.dtype() == q_dtype, "out must have the same dtype as q");
        KU_CHECK_SHAPE(out, batch_size, seqlen_q_ori, num_heads_ori, head_size_v);
        out = out.view({batch_size, seqlen_q_ori, num_heads_k, ngroups, head_size_v}).transpose(2, 3)
                .reshape({batch_size, seqlen_q, num_heads, head_size_v});
        KU_CHECK_CONTIGUOUS(out);
        KU_CHECK_DEVICE(out);
        TORCH_CHECK(!(cc_major == 8 && cc_minor == 9 && is_fp8 && !is_v41_fp8) ||
                    (reinterpret_cast<uintptr_t>(out.data_ptr()) & uintptr_t{15}) == 0,
                    head_size == 576 ? "V3.2" : "V4", " FP8 out must have a 16-byte-aligned base address");
    } else {
        out = torch::empty({batch_size, seqlen_q, num_heads, head_size_v}, opts);
    }
    at::Tensor softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));

    const at::Tensor &vcache = kv;

    Flash_fwd_params params {};

    params.b = batch_size;
    params.seqlen_q = seqlen_q;
    params.q_orig = seqlen_q_ori;
    params.cu_seqlens_k = nullptr;
    params.h = num_heads;
    params.h_h_k_ratio = num_heads / num_heads_k;
    params.ngroups = ngroups;
    params.is_causal = false;
    params.v41_float_kv = v41_float_kv;
    params.topk = topk;

    params.d = head_size;
    params.d_v = head_size_v;
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = float(softmax_scale * M_LOG2E);

    params.q_ptr = q.data_ptr();
    params.k_ptr = kv.data_ptr();
    params.v_ptr = vcache.data_ptr();
    params.o_ptr = out.data_ptr();
    params.softmax_lse_ptr = softmax_lse.data_ptr();
    params.indices_ptr = indices.data_ptr<int>();
    params.attn_sink_ptr = attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr;
    params.topk_len_ptr = topk_length.has_value() ? topk_length->data_ptr<int>() : nullptr;
    params.extra_k_ptr = extra_kv.has_value() ? extra_kv->data_ptr() : nullptr;
    params.extra_indices_ptr = extra_indices.has_value() ? extra_indices->data_ptr<int>() : nullptr;
    params.extra_topk_len_ptr = extra_topk_length.has_value() ? extra_topk_length->data_ptr<int>() : nullptr;

    params.q_batch_stride = q.stride(0);
    params.k_batch_stride = kv.stride(0);
    params.v_batch_stride = vcache.stride(0);
    params.o_batch_stride = out.stride(0);
    params.q_row_stride = q.stride(-3);
    params.k_row_stride = kv.stride(-3);
    params.v_row_stride = vcache.stride(-3);
    params.o_row_stride = out.stride(-3);
    params.q_head_stride = q.stride(-2);
    params.k_head_stride = kv.stride(-2);
    params.v_head_stride = vcache.stride(-2);
    params.o_head_stride = out.stride(-2);
    params.block_table = nullptr;
    params.block_table_batch_stride = 0;
    params.page_block_size = page_block_size;
    params.num_blocks = num_blocks;
    params.indices_batch_stride = indices.stride(0);
    params.indices_row_stride = indices.stride(1);
    params.extra_k_batch_stride = extra_kv.has_value() ? extra_kv->stride(0) : 0;
    params.extra_k_row_stride = extra_kv.has_value() ? extra_kv->stride(-3) : 0;
    params.extra_k_head_stride = extra_kv.has_value() ? extra_kv->stride(-2) : 0;
    params.extra_indices_batch_stride = extra_indices.has_value() ? extra_indices->stride(0) : 0;
    params.extra_indices_row_stride = extra_indices.has_value() ? extra_indices->stride(1) : 0;
    params.extra_num_blocks = extra_kv.has_value() ? extra_kv->size(0) : 0;
    params.extra_page_block_size = extra_kv.has_value() ? extra_kv->size(1) : 0;
    params.extra_topk = extra_indices.has_value() ? (int)extra_indices->size(-1) : -1;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    // export PPU_LIB_SHOW_PARAMS=1
    ppu::fmha::FmhaProfParam fmha_prof_params;
    if (ppu::fmha::ProfilingInterface::Instance().get_op_info()) {
        hggcStreamCaptureStatus captureStatus;
        hggcStreamIsCapturing(stream, &captureStatus);

        std::string topk_len_str = "";
        std::string extra_topk_len_str = "";
        if (captureStatus != hggcStreamCaptureStatusNone) {
            GraphCaptureModeSuspender protector(hggcStreamCaptureModeRelaxed);
            // Create a temporary side stream not associated with the capture
            hggcStream_t side_stream;
            if (hggcStreamCreateWithFlags(&side_stream, hggcStreamNonBlocking) == hggcSuccess) {
                auto stream_guard = c10::make_scope_exit([&] { hggcStreamDestroy(side_stream); });
                // Perform Device-to-Host copy on the side stream
                // This won't be recorded in the graph
                if (params.topk_len_ptr) {
                    topk_len_str = fmha_prof_params.nvtx_param2str<int>(params.topk_len_ptr, params.b, side_stream);
                }
                if (params.extra_topk_len_ptr) {
                    extra_topk_len_str = fmha_prof_params.nvtx_param2str<int>(params.extra_topk_len_ptr, params.b, side_stream);
                }
            }
        } else {
            // Construct the string for profiling/UT analysis
            if (params.topk_len_ptr) {
                topk_len_str = fmha_prof_params.nvtx_param2str<int>(params.topk_len_ptr, params.b, stream);
            }
            if (params.extra_topk_len_ptr) {
                extra_topk_len_str = fmha_prof_params.nvtx_param2str<int>(params.extra_topk_len_ptr, params.b, stream);
            }
        }

        fmha_prof_params.set_flash_attn_params(
                q_dtype == torch::kBFloat16/*data_type*/,
                params.is_causal/*custom_mask*/, params.b/*batch_size*/,
                num_heads_ori/*num_heads*/, num_heads_k/*num_heads_k*/,
                params.d/*head_dim*/, params.d_v/*head_dim_value*/,
                seqlen_q_ori/*seqlen_q*/, /*seqlen_kv_str=*/"",
                topk, is_fp8, bool(params.attn_sink_ptr), topk_len_str,
                params.extra_topk, extra_topk_len_str
            );
    }

    // tile_scheduler
    TORCH_CHECK(tile_scheduler_metadata->dtype() == torch::kInt32, "tile_scheduler_metadata must have dtype int32");
    TORCH_CHECK(tile_scheduler_metadata->size(1) == TileSchedulerMetaDataSize);
    CHECK_DEVICE(tile_scheduler_metadata.value());
    CHECK_CONTIGUOUS(tile_scheduler_metadata.value());
    params.tile_scheduler_metadata_ptr = tile_scheduler_metadata->data_ptr<int>();
    params.num_sm_parts = tile_scheduler_metadata->size(0);
    TORCH_CHECK(!enable_batch_invariant || params.num_sm_parts == 1,
                "batch-invariant metadata must contain exactly one SM part");
    TORCH_CHECK(num_splits->dtype() == torch::kInt32, "num_splits must have dtype int32");
    CHECK_DEVICE(num_splits.value());
    CHECK_CONTIGUOUS(num_splits.value());
    params.num_splits_ptr = num_splits->data_ptr<int>();

    const auto dense_vector = [&](const std::optional<at::Tensor> &t, int size) {
        return !t || (t->device() == q.device() && t->is_contiguous() && t->numel() == size);
    };
    const auto packed_inputs_supported = [&] {
        return kv.device() == q.device() && indices.device() == q.device() && out.device() == q.device() &&
            dense_vector(topk_length, batch_size) && dense_vector(attn_sink, ngroups);
    };
    const int h8_direct_parts = !enable_batch_invariant && is_v41_fp8 && is_extra_fp4 &&
        ngroups == 8 && !topk_length && !extra_topk_length &&
        kv.device() == q.device() && extra_kv->device() == q.device() && out.device() == q.device() &&
        indices.device() == q.device() && extra_indices && extra_indices->device() == q.device() &&
        extra_indices->scalar_type() == torch::kInt32 && extra_indices->dim() == 3 &&
        extra_indices->size(0) == batch_size && extra_indices->size(1) == seqlen_q_ori &&
        extra_indices->stride(-1) == 1 && dense_vector(attn_sink, ngroups)
        ? v41_h8_direct_parts(params) : 0;
    // Contiguous token rows can use 128-token pages without moving cache bytes.
    const int64_t alias_tokens = int64_t(num_blocks) * page_block_size;
    const bool page_alias = !enable_batch_invariant && is_v41_fp8 && is_sm89_or_newer() && ngroups == 64 &&
        !topk_length && !extra_topk_length &&
        (page_block_size == 32 || page_block_size == 64 || page_block_size == 256) && params.topk == 128 &&
        params.extra_topk == 512 && params.extra_page_block_size == 64 &&
        params.k_batch_stride == int64_t(page_block_size) * 528 && params.v_batch_stride == params.k_batch_stride &&
        alias_tokens > 0 && alias_tokens % 128 == 0 && alias_tokens / 128 <= std::numeric_limits<int>::max();
    if (page_alias) {
        params.num_blocks = alias_tokens / 128;
        params.page_block_size = 128;
        params.k_batch_stride = 128 * 528;
        params.v_batch_stride = params.k_batch_stride;
    }
    const bool packed_h64 = !enable_batch_invariant && is_v41_fp8 && is_extra_fp4 &&
        kv.device() == q.device() && extra_kv->device() == q.device() && out.device() == q.device() &&
        indices.device() == q.device() && extra_indices && extra_indices->device() == q.device() &&
        extra_indices->dim() == 3 &&
        extra_indices->size(0) == batch_size && extra_indices->size(1) == seqlen_q_ori &&
        extra_indices->stride(-1) == 1 &&
        dense_vector(topk_length, batch_size) && dense_vector(extra_topk_length, batch_size) &&
        dense_vector(attn_sink, ngroups) &&
        use_v41_packed_h64(params);
    const bool packed_fp8_extra_h64 = !enable_batch_invariant && is_v41_fp8 && !is_extra_fp4 &&
        extra_kv && extra_indices &&
        kv.device() == q.device() && extra_kv->device() == q.device() && out.device() == q.device() &&
        indices.device() == q.device() && extra_indices->device() == q.device() &&
        extra_indices->dim() == 3 && extra_indices->dtype() == torch::kInt32 &&
        extra_indices->size(0) == batch_size && extra_indices->size(1) == seqlen_q_ori &&
        extra_indices->stride(-1) == 1 &&
        dense_vector(topk_length, batch_size) && dense_vector(extra_topk_length, batch_size) &&
        dense_vector(attn_sink, ngroups) &&
        use_v41_packed_fp8_extra_h64(params);
    const bool packed_swa_h64 = !enable_batch_invariant && is_v41_fp8 &&
        cc_major == 8 && cc_minor == 9 && !extra_kv && !extra_indices && !extra_topk_length &&
        packed_inputs_supported() && use_v41_packed_swa_h64(params);
    const bool packed_decode = packed_h64 || packed_fp8_extra_h64 || packed_swa_h64;
    if (page_alias && !packed_decode) {
        params.num_blocks = num_blocks;
        params.page_block_size = page_block_size;
        params.k_batch_stride = kv.stride(0);
        params.v_batch_stride = vcache.stride(0);
    }
    const bool legacy_int8_hs64 = is_fp8 && !is_v41_fp8 && !v41_float_kv && !enable_batch_invariant &&
        use_sm80_legacy_int8_hs64(params);
    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const auto paired_pool = [](const at::Tensor &pool) {
        return pool.size(0) > 0 && pool.size(1) > 0 &&
            pool.size(0) <= std::numeric_limits<int>::max() / pool.size(1) &&
            pool.stride(0) >= pool.size(1) * 584 && pool.stride(0) % 16 == 0 &&
            (reinterpret_cast<uintptr_t>(pool.data_ptr()) & 15) == 0;
    };
    const int64_t v40_keys = int64_t(topk) + std::max(0, params.extra_topk);
    const bool v40_m890 = !enable_batch_invariant && is_fp8 && kv.size(3) == 584 &&
        cc_major == 8 && cc_minor == 9 && (ngroups == 64 || ngroups == 128) &&
        params.b <= 65535 && sm_count == v40_cores;
    const bool v40_wg = v40_m890 && params.num_sm_parts > 0 && params.num_sm_parts <= 65535 &&
        topk > 0 && v40_keys <= std::numeric_limits<int>::max() - 128 &&
        params.q_row_stride <= std::numeric_limits<int>::max() &&
        flashmla::dsa::v41::sparse_decode_wg_v41_q_alignment_supported(
            params.q_ptr, params.q_batch_stride, params.q_row_stride * ngroups, params.q_row_stride, head_size) &&
        packed_inputs_supported() && paired_pool(kv) && dense_vector(extra_topk_length, batch_size) &&
        ((!extra_kv && !extra_indices && !extra_topk_length) ||
         (extra_kv && extra_indices && extra_kv->device() == q.device() &&
          params.extra_page_block_size > 0 && paired_pool(*extra_kv) &&
          extra_indices->device() == q.device() && extra_indices->dim() == 3 &&
          extra_indices->size(0) == batch_size && extra_indices->size(1) == seqlen_q_ori &&
          extra_indices->stride(-1) == 1 && extra_indices->scalar_type() == torch::kInt32));
    // A short row split across many CUs is cheaper with the smaller M64 tile.
    // With long, compressed rows a split M128 task can leave most cores idle
    // for the second wave, while M64 supplies two independent head tiles.
    const bool v40_short_grid = params.extra_topk < 1024 && queries * 2 < v40_cores;
    const bool use_v40_paired = v40_wg && ngroups == 128 &&
        num_splits->numel() == int64_t(params.b) + 1 &&
        int64_t(params.b) + params.num_sm_parts - 1 <= 65535 &&
        flashmla::dsa::sparse_decode_m128_index_tiles_supported(params) &&
        // The paired softmax needs its scaled mask (-1e33) below the initial maximum (-1e30).
        params.scale_softmax_log2 > 1e-3f && params.scale_softmax <= 1.f &&
        queries >= (3072 + v40_keys - 1) / v40_keys &&
        (params.extra_page_block_size != 2 ||
         (hca_schedule != HcaSchedule::SplitHeads && !v40_short_grid && queries >= 6 &&
          !(params.extra_topk >= 2048 && partial_wave))) &&
        flashmla::dsa::v41::sparse_decode_wg_v41_supported(
            true, ngroups, page_block_size, params.extra_page_block_size);
    const auto flat_indices = [&](const at::Tensor &t) {
        return batch_size == 1 || seqlen_q_ori == 1 ||
            t.stride(0) == int64_t(seqlen_q_ori) * t.stride(1);
    };
    // H64 issues one CTA per query. Prefer SplitKV for a sparse last wave
    // or small compressed pages where splitting the keys balances the load.
    const int64_t wave_slots = (queries + v40_cores - 1) / v40_cores * v40_cores;
    const bool dense_waves = queries <= v40_cores
        ? 2 * queries >= v40_cores : 6 * queries >= 5 * wave_slots;
    // Large packed HCA grids also fit the K32 HeadSplit plan, including
    // single-query requests and flattened variable-length queries.
    const bool packed_hca = queries >= 8 * v40_cores && params.page_block_size == topk &&
        params.k_batch_stride == int64_t(topk) * 585 && params.extra_k_batch_stride == 1728;
    const bool head_split_hca = params.extra_page_block_size == 2 &&
        (packed_hca || (topk == 128 && params.q_orig > 1 &&
         (params.extra_topk <= 256 || queries >= 4 * v40_cores) &&
         (params.extra_topk > 64 || 10 * queries >= 9 * wave_slots)));
    // Fixed MTP rows use the same HeadSplit loaders with full index widths.
    // On a dense fixed grid each strided request can own its whole KV row
    // in SplitKV, avoiding a second kernel to combine partial outputs.
    const bool fixed_mtp = v40_wg && ngroups == 64 && !params.topk_len_ptr &&
        !params.extra_topk_len_ptr && (params.q_orig == 4 || params.q_orig == 5) &&
        params.b >= 2 * v40_cores;
    const bool use_v40_head_split = v40_wg && ngroups == 64 &&
        (topk == 128 || topk == 256) &&
        queries > 0 && queries <= 65535 &&
        (params.topk_len_ptr || params.extra_topk_len_ptr || fixed_mtp) &&
        q.is_contiguous() && params.scale_softmax > 0.f && params.scale_softmax <= 1.f &&
        flat_indices(indices) && (!extra_indices || (dense_waves &&
            (params.extra_page_block_size > 2 || head_split_hca) &&
            params.extra_topk > 0 && params.extra_topk <= 1024 && params.extra_topk % 64 == 0 &&
            flat_indices(*extra_indices)));
    // CSA fills the paired grid with half a wave of queries. Keep more
    // partitions for the uneven extra lengths of small-page HCA.
    const bool v40_large_grid = v40_m890 && params.topk_len_ptr &&
        queries >= (params.extra_topk > 0 ? 6 : 4) * v40_cores;
    const bool v40_direct_extra = params.extra_page_block_size > 2 && queries * 2 >= v40_cores;
    const bool v40_direct = use_v40_head_split || fixed_mtp ||
        (use_v40_paired && (params.extra_topk <= 0 || v40_direct_extra || v40_large_grid)) ||
        (v40_large_grid && (ngroups == 128 || params.extra_page_block_size <= 2) &&
         q.is_contiguous() && q.numel() <= std::numeric_limits<int>::max() &&
         flashmla::dsa::sparse_decode_m128_index_tiles_supported(params));
    at::Tensor hs64_metadata, hs64_num_splits_t;
    if (legacy_int8_hs64 || (!packed_decode && is_v41_fp8 &&
        flashmla::dsa::sparse_decode_hs64_v41_supported(params, is_extra_fp4) &&
        is_sm89_or_newer())) {
        // The default packed-cache scheduler advances by 64 tokens. HS64
        // consumes the separate cached schedule with a 128-token quantum.
        //
        // Previously this branch rebuilt that 128-token schedule on EVERY call,
        // i.e. once per layer, even though all layers sharing one
        // FlashMLASchedMeta pass identical arguments. The Python layer already
        // caches per scheduler object and hands the same object back to us on
        // every layer (flash_mla_interface.py: numpy-free `sched_meta` reuse +
        // write-back at :245). We reuse that contract here: build the HS64
        // schedule once and write it back into the caller's tensors, so the
        // next layer finds it already present.
        //
        // FlashMLASchedMeta.config pins b / s_q / h_q / page_block_size / h_k /
        // causal / is_fp8_kvcache / qkv_fp8 / topk / extra_* for every reuse
        // (flash_mla_interface.py:194-206), num_sm_parts is a pure function of
        // those pinned values. It is therefore stable across layers sharing one
        // scheduler object, and a single cached pair is sufficient.
        const bool hs64_uses_cached =
            hs64_tile_scheduler_metadata.has_value() &&
            hs64_num_splits.has_value() &&
            hs64_tile_scheduler_metadata->defined() &&
            hs64_num_splits->defined() &&
            hs64_tile_scheduler_metadata->dim() == 2 &&
            hs64_tile_scheduler_metadata->size(1) == TileSchedulerMetaDataSize &&
            hs64_num_splits->numel() == params.b + 1;

        if (hs64_uses_cached) {
            // Reuse: adopt the cached tensors and the num_sm_parts they encode.
            hs64_metadata = *hs64_tile_scheduler_metadata;
            hs64_num_splits_t = *hs64_num_splits;
            params.num_sm_parts = hs64_metadata.size(0);
        } else {
            // Keep cached FP8 metadata at 64 tokens; HS64 consumes a private 128-token schedule.
            const auto metadata_options = q.options().dtype(torch::kInt32);
            hs64_metadata = torch::empty(
                {params.num_sm_parts, TileSchedulerMetaDataSize}, metadata_options);
            hs64_num_splits_t = torch::empty({params.b + 1}, metadata_options);
            Mla_metadata_params hs64_meta_params = {};
            hs64_meta_params.seqlens_k_ptr = nullptr;
            hs64_meta_params.tile_scheduler_metadata_ptr = hs64_metadata.data_ptr<int>();
            hs64_meta_params.num_splits_ptr = hs64_num_splits_t.data_ptr<int>();
            hs64_meta_params.batch_size = params.b;
            hs64_meta_params.block_size_n = 128;
            hs64_meta_params.fixed_overhead_num_blocks = 5;
            hs64_meta_params.num_sm_parts = params.num_sm_parts;
            hs64_meta_params.topk = params.topk;
            hs64_meta_params.extra_topk = params.extra_topk >= 0 ? params.extra_topk : 0;
            hs64_meta_params.topk_length = params.topk_len_ptr;
            hs64_meta_params.extra_topk_length = params.extra_topk_len_ptr;
            get_mla_metadata_func(hs64_meta_params, stream);
        }
        params.tile_scheduler_metadata_ptr = hs64_metadata.data_ptr<int>();
        params.num_splits_ptr = hs64_num_splits_t.data_ptr<int>();
        // Publish the HS64 schedule back to the caller so every later layer on
        // the same FlashMLASchedMeta reuses it (see the cache note above).
        // Harmless on the reuse path: both already alias the cached tensors.
        hs64_tile_scheduler_metadata = hs64_metadata;
        hs64_num_splits = hs64_num_splits_t;
    }

    const bool v32 = is_fp8 && head_size == 576 && cc_major == 8 && cc_minor == 9 &&
        kv.size(3) == 656 && !extra_kv && !extra_indices && !extra_topk_length;
    const bool packed_v32 = v32 && packed_inputs_supported() && use_v32_packed_wg(params);
    const bool use_v32_wg = packed_v32 && ngroups == 128;
    // Partial head tiles use the plain V3.2 split/whole kernels only. Keep
    // metadata and user buffers at the logical width even for multi-token Q.
    // One query caps the split at 16 parts per half. The compact scheduled
    // kernel avoids its partial-head scratch and reduction overhead.
    const bool partial_v32 = packed_v32 && (ngroups == 48 || ngroups == 96) && queries > 1 &&
        sm_count == 39 && params.topk == 2048 && !enable_batch_invariant && !topk_length &&
        params.b <= 65535 && params.q_orig <= 65535 && !params.attn_sink_ptr &&
        params.scale_softmax > 0.f && params.scale_softmax <= 1.f &&
        params.k_batch_stride == int64_t(params.page_block_size) * 656 &&
        flashmla::dsa::sparse_decode_hs64_addressing_supported(params) &&
        flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
            params.num_blocks, params.page_block_size, 656, 16, params.k_batch_stride);
    const bool direct_wg = use_v32_wg &&
        params.k_batch_stride == int64_t(params.page_block_size) * 656 &&
        uint64_t(params.num_blocks) <= (uint64_t{1} << 32) / params.k_batch_stride;
    const bool h64_long = flashmla::dsa::v32_head_split_long(
        queries, params.topk, sm_count, params.scale_softmax);
    const bool h64_layout = packed_v32 && ngroups == 64 &&
        !params.attn_sink_ptr && params.topk % 128 == 0 && params.topk <= 2048 &&
        flashmla::dsa::sparse_decode_hs64_addressing_supported(params) &&
        flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
            params.num_blocks, params.page_block_size, 656, 16, params.k_batch_stride);
    // Keep the split and short direct kernels restricted to contiguous pages.
    const bool h64_tiles = h64_layout && params.k_batch_stride == int64_t(params.page_block_size) * 656;
    const bool padded_tail = h64_layout && h64_long && padded_h64_tail;
    const bool partial_h64 = partial_v32 && ngroups == 48;
    const int query_tail = partial_v32 ? v32_partial_query_tail(params, sm_count) : 0;
    const int split_rows = partial_h64 && query_tail ? query_tail :
        partial_h64 && queries <= sm_count / 2 ? params.b :
        flashmla::dsa::v32_head_split_rows(params.b, params.q_orig, sm_count, false);
    const bool v32_split = split_rows > 0 && (partial_h64 ||
        (h64_tiles && params.topk == 2048 && params.k_batch_stride > 0 &&
         uint64_t(params.num_blocks) <= (uint64_t{1} << 32) / params.k_batch_stride));
    const bool direct_v32 = v32 && !enable_batch_invariant && !topk_length &&
        params.b > 0 && params.b <= 65535 && ngroups <= 64 &&
        (partial_h64 || v32_split || flashmla::dsa::v32_use_complete_queries(queries, params.topk, sm_count, ngroups == 64));
    const bool direct_v32_h64 = direct_v32 && (h64_tiles || padded_tail || partial_h64);
    const bool direct_v32_h128 = (partial_v32 && ngroups == 96) ||
        (direct_wg && !enable_batch_invariant && !topk_length &&
        sm_count == 39 && params.topk >= 256 && params.topk <= 2048 && params.topk % 128 == 0 &&
        params.scale_softmax > 0.f && params.scale_softmax <= 1.f &&
        params.b > 0 && params.b <= 65535 && !params.attn_sink_ptr &&
        flashmla::dsa::sparse_decode_hs64_addressing_supported(params) &&
        flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
            params.num_blocks, params.page_block_size, 656, 16, params.k_batch_stride));
    const int h128_split_tail = direct_v32_h128 ?
        (query_tail ? query_tail : flashmla::dsa::v32_h128_split_tail_batches(params)) : 0;

    // The cached metadata remains valid for layers that still split K. Only
    // override the local descriptor for launches that schedule their own work.
    at::Tensor softmax_lse_accum, out_accum;
    if (direct_v32 || direct_v32_h128 || v40_direct) {
        params.tile_scheduler_metadata_ptr = nullptr;
        params.num_sm_parts = params.b;
    } else if (!enable_batch_invariant && !packed_decode && !h8_direct_parts) {
        softmax_lse_accum = torch::empty({batch_size + params.num_sm_parts, num_heads, seqlen_q}, opts.dtype(at::kFloat));
        out_accum = torch::empty({batch_size + params.num_sm_parts, num_heads, seqlen_q, head_size_v}, opts.dtype(at::kFloat));
        params.softmax_lseaccum_ptr = softmax_lse_accum.data_ptr();
        params.oaccum_ptr = out_accum.data_ptr();
    }

    ppu::fmha::ProfilingInterface::Instance().instrument(true, fmha_prof_params);
    auto profiling_guard = c10::make_scope_exit([&] {
        ppu::fmha::ProfilingInterface::Instance().instrument(false, fmha_prof_params);
    });
    // TORCH_CHECK(head_size == 576);

    if (h8_direct_parts) {
        params.num_sm_parts = h8_direct_parts;
        flashmla::dsa::v41::run_h8_fp8_fp4_direct(params, stream);
    } else if (packed_decode) {
        if (packed_swa_h64) {
            // The shared loader may form addresses for masked lookahead lanes.
            // Keep their bases valid without enabling any extra tokens.
            params.extra_k_ptr = params.k_ptr;
            params.extra_indices_ptr = params.indices_ptr;
        }
        if (!packed_fp8_extra_h64 || !flashmla::dsa::hs64::try_v41_fp8_head_split(params, stream))
            flashmla::dsa::hs64::run_v41_packed_page_decode(params, stream, cc_major == 8 && cc_minor == 0);
    } else if (legacy_int8_hs64) {
        flashmla::dsa::hs64::run_legacy_int8_decode(params, stream);
    } else if (use_v40_head_split) {
        flashmla::dsa::hs64::run_v40_head_split(params, stream);
    } else if (use_v40_paired) {
        // Unlike SplitKV, the paired task addresses queries and heads separately.
        params.q_head_stride = params.q_row_stride;
        params.q_row_stride *= ngroups;
        run_flash_sparse_decode_wg_kernel<cutlass::bfloat16_t, 89, true, 128>(params, stream);
    } else if (is_fp8) {
        if (head_size == 576) {
            if (direct_v32_h128 && !h128_split_tail) {
                flashmla::dsa::hs64::run_v32_head_split_long(params, stream);
            } else if (h128_split_tail > 0) {
                const int prefix = params.b - h128_split_tail;
                auto tail_params = params;
                if (prefix > 0) {
                    auto bulk = params;
                    bulk.b = bulk.num_sm_parts = prefix;
                    flashmla::dsa::hs64::run_v32_head_split_long(bulk, stream);
                    tail_params.q_ptr =
                        static_cast<cutlass::bfloat16_t*>(params.q_ptr) + int64_t(prefix) * params.q_batch_stride;
                    tail_params.o_ptr =
                        static_cast<cutlass::bfloat16_t*>(params.o_ptr) + int64_t(prefix) * params.o_batch_stride;
                    tail_params.indices_ptr += int64_t(prefix) * params.indices_batch_stride;
                    tail_params.softmax_lse_ptr =
                        static_cast<float*>(params.softmax_lse_ptr) + int64_t(prefix) * params.seqlen_q;
                }
                tail_params.b = h128_split_tail;
                const int tail_q = h128_split_tail * params.q_orig;
                const int words = flashmla::dsa::v32_head_split_floats(tail_q, params.topk, 2);
                auto scratch = torch::empty({words}, opts.dtype(at::kFloat));
                flashmla::dsa::hs64::run_v32_head_split(tail_params, stream, scratch.data_ptr<float>());
            } else if (direct_v32_h64 && compact_h64) {
                run_v32_compact_h64(params, stream);
            } else if (direct_v32_h64) {
                if (!v32_split && (partial_h64 || h64_long)) {
                    flashmla::dsa::hs64::run_v32_head_split_long(params, stream);
                } else if (v32_split) {
                    const int words = flashmla::dsa::v32_head_split_floats(split_rows * params.q_orig);
                    auto scratch = torch::empty({words}, opts.dtype(at::kFloat));
                    auto tail_params = params;
                    const int prefix = params.b - split_rows;
                    if (prefix) {
                        auto bulk = params;
                        bulk.b = bulk.num_sm_parts = prefix;
                        if (partial_h64 || flashmla::dsa::v32_head_split_long(
                                int64_t(prefix) * params.q_orig, params.topk, sm_count, params.scale_softmax)) {
                            flashmla::dsa::hs64::run_v32_head_split_long(bulk, stream);
                        } else {
                            flashmla::dsa::hs64::run_flash_sparse_decode_wg_kernel_hs64_v32_direct(bulk, stream);
                        }
                        tail_params.q_ptr =
                            static_cast<cutlass::bfloat16_t*>(params.q_ptr) + int64_t(prefix) * params.q_batch_stride;
                        tail_params.o_ptr =
                            static_cast<cutlass::bfloat16_t*>(params.o_ptr) + int64_t(prefix) * params.o_batch_stride;
                        tail_params.indices_ptr += int64_t(prefix) * params.indices_batch_stride;
                        tail_params.softmax_lse_ptr =
                            static_cast<float*>(params.softmax_lse_ptr) + int64_t(prefix) * params.seqlen_q;
                    }
                    tail_params.b = split_rows;
                    flashmla::dsa::hs64::run_v32_head_split(tail_params, stream, scratch.data_ptr<float>());
                } else {
                    flashmla::dsa::hs64::run_flash_sparse_decode_wg_kernel_hs64_v32_direct(
                        params, stream);
                }
            } else if (use_v32_wg) {
                run_flash_sparse_decode_wg_kernel_v32_fp8(params, stream);
            } else {
                run_sparse_decode_fwd_dispatch<cutlass::bfloat16_t, true, 576, 512, false>(params, stream);
            }
        } else if (is_v41_fp8) {
            if (is_extra_fp4) {
                run_sparse_decode_fwd_dispatch<cutlass::bfloat16_t, true, 512, 512, true, true>(params, stream);
            } else {
                run_sparse_decode_fwd_dispatch<cutlass::bfloat16_t, true, 512, 512, true, false>(params, stream);
            }
        } else {
            run_sparse_decode_fwd_dispatch<cutlass::bfloat16_t, true, 512, 512, false>(params, stream);
        }
    } else {
        if (head_size == 576) {
            run_sparse_decode_fwd_dispatch<cutlass::bfloat16_t, false, 576, 512, false>(params, stream);
        } else {
            run_sparse_decode_fwd_dispatch<cutlass::bfloat16_t, false, 512, 512, false>(params, stream);
        }
    }

    ppu::fmha::ProfilingInterface::Instance().instrument(false, fmha_prof_params);
    profiling_guard.release();

    out = out.view({batch_size, seqlen_q_ori, ngroups, num_heads_k, head_size_v}).transpose(2, 3)
            .reshape({batch_size, seqlen_q_ori, num_heads_ori, head_size_v});
    softmax_lse = softmax_lse.view({batch_size, num_heads_k, seqlen_q_ori, ngroups}).transpose(2, 3)
            .reshape({batch_size, num_heads_ori, seqlen_q_ori});

    return std::make_tuple(out, softmax_lse, tile_scheduler_metadata, num_splits,
                           hs64_tile_scheduler_metadata, hs64_num_splits);
}

#endif // FLASHMLA_C_ENABLE_DECODE_SPARSE
