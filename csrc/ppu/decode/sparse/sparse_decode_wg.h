#pragma once

#include "params.h"
#include <cstdint>
#include <limits>

template<typename InputT, int Arch, bool IsFP8 = true, int BlockM = 128,
         bool IsV41FP8 = false, bool IsExtraFP4 = false>
void run_flash_sparse_decode_wg_kernel(Flash_fwd_params &params, hggcStream_t stream);

namespace flashmla {
namespace dsa {

namespace hs64 {

void run_flash_sparse_decode_wg_kernel_hs64(
    Flash_fwd_params &params,
    hggcStream_t stream,
    bool is_v41_fp8 = false,
    bool is_extra_fp4 = false);

void run_flash_sparse_decode_wg_kernel_hs64_v40_fp8(
    Flash_fwd_params &params, hggcStream_t stream);

void run_flash_sparse_decode_wg_kernel_hs64_v32_direct(
    Flash_fwd_params &params, hggcStream_t stream);

void run_v32_head_split(const Flash_fwd_params&, hggcStream_t, float*);
void run_v32_head_split_long(const Flash_fwd_params&, hggcStream_t);

} // namespace hs64

inline int v32_head_split_parts(int queries, int topk = 2048, int halves = 1) {
    const int total_blocks = topk >> 6;
    int parts = 39 / (queries * halves);
    if (parts > 16) parts = 16;
    if (parts > total_blocks) parts = total_blocks;
    return parts;
}

inline int v32_head_split_floats(int queries, int topk = 2048, int halves = 1) {
    // Per split, retain max and denominator plus 512 FP32 accumulators per head.
    return queries * halves * v32_head_split_parts(queries, topk, halves) * 64 * (2 + 512);
}

// Native 128-head V3.2 paired 32-key pipeline (1 CTA/query, 2M x 2N x 2-way split-D).
inline bool v32_h128_native_long(int64_t queries, int topk, int sm_count, float scale) {
    if (sm_count != 39 || topk < 256 || topk > 2048 || topk % 128 != 0 ||
        scale <= 0.f || scale > 1.f)
        return false;
    return queries >= 98 || (queries >= 59 && queries <= 78);
}

// Split-K H64x2 tail selector for tiny H128 grids (Q<=9) and 2-wave edge tails (Q=20..23).
inline int v32_h128_split_tail_batches(int batches, int sq, int topk, int sm_count, float scale) {
    if (sm_count != 39 || sq <= 0 || batches <= 0 || topk < 256 || topk > 2048 ||
        topk % 128 != 0 || scale <= 0.f || scale > 1.f)
        return 0;
    const int64_t q = int64_t(batches) * sq;
    if (q <= 9) {
        const int parts = v32_head_split_parts(int(q), topk, 2);
        return (parts >= 3 || (parts == 2 && 8 * int(q) * parts >= 3 * sm_count)) ? batches : 0;
    }
    if (q >= 20 && q <= 23) {
        const int prefix = 19 / sq;
        const int tail = batches - prefix;
        if (prefix > 0 && tail > 0 && v32_head_split_parts(tail * sq, topk, 2) >= 2)
            return tail;
    }
    return 0;
}

// Dual 64-head V3.2 pipeline (2 CTAs/query via gridDim.x=2) for medium H128 grids.
inline bool v32_h128_h64x2_long(int64_t queries, int topk, int sm_count, float scale) {
    if (sm_count != 39 || queries < 10 || topk < 256 || topk > 2048 || topk % 128 != 0 ||
        scale <= 0.f || scale > 1.f)
        return false;
    return !v32_h128_native_long(queries, topk, sm_count, scale);
}

// When a query wave fills enough SMs (at least 24 queries on 39-SM M890),
// let each CTA finish all 64 heads via the paired 64-key pipeline for
// 128-aligned V3.2 TopK up to 2048.
inline bool v32_head_split_long(int64_t queries, int topk, int sm_count, float scale) {
    return sm_count == 39 && queries >= 24 && topk >= 256 && topk <= 2048 && topk % 128 == 0 &&
           scale > 0.f && scale <= 1.f;
}

// M890 has 39 SMs. Keep whole batches on the full waves. On short grids
// the last wave can instead spread a query over multiple KV partitions.
// Larger grids amortize the tail and avoid two extra launches on short rows.
inline int v32_head_split_rows(int batches, int sq, int sm_count, bool fused) {
    if (sm_count != 39 || sq <= 0 || batches <= 0 || sq > sm_count / 2) return 0;
    const int64_t queries = int64_t(batches) * sq;
    if (queries >= 3 * sm_count || queries % sm_count == 0) return 0;
    const int tail = batches - (queries / sm_count * sm_count) / sq;
    // With an existing complete wave the reduction must save enough to
    // compensate for a separate launch. Aim for at least four partitions.
    const int min_parts = queries < sm_count ? 2 : 4;
    if (!fused) {
        // A two-way split must fill at least three quarters of the wave
        // to repay the extra merge. Smaller grids can use more partitions.
        if (queries < 3 || (3 * queries > sm_count && 8 * queries < 3 * sm_count)) return 0;
    }
    return min_parts * tail * sq <= sm_count ? tail : 0;
}

// A complete query avoids split workspaces and the final reduction. For a
// short grid the last partial wave must not leave too many SMs idle.
inline bool v32_use_complete_queries(int64_t queries, int topk, int sm_count,
                                     bool fused = false) {
    if (sm_count <= 0 || queries <= 0) return false;
    if (queries >= 3LL * sm_count && topk >= 256 && topk <= 2048 && topk % 128 == 0) return true;
    if (topk < 1024) return false;
    // The fused epilogue avoids another launch and intermediate output.
    // It pays for a partial wave sooner than the plain decode kernel.
    if (queries >= 3LL * sm_count) return true;
    const int64_t capacity = ((queries + sm_count - 1) / sm_count) * sm_count;
    return fused ? 5 * queries >= 3 * capacity : 4 * queries >= 3 * capacity;
}

// FP8 caches 64-token metadata; V4.1 H64 MTP creates a private 128-token schedule.
inline bool sparse_decode_needs_128_token_quantum(
        int ngroups, bool is_fp8_kvcache) {
    return !is_fp8_kvcache &&
           ngroups % 128 == 64;
}

inline int sparse_decode_metadata_block_size_n(
        int ngroups, bool is_fp8_kvcache) {
    return sparse_decode_needs_128_token_quantum(
               ngroups, is_fp8_kvcache)
        ? 128
        : 64;
}

inline bool sparse_decode_hs64_cache_range_supported(
        int num_blocks, int page_size, int head_dim,
        Flash_fwd_params::index_t page_stride) {
    // HS64 exchanges uint32 offsets in 16-byte atoms. Keep every token,
    // including its final copy, inside that 64-GiB relative-address range.
    constexpr uint64_t kMaxElements = uint64_t{1} << 35; // BF16 elements
    if (num_blocks <= 0 || page_size <= 0 || page_stride < 0) return false;
    const uint64_t page_elements = uint64_t(page_size) * head_dim;
    return page_elements <= kMaxElements &&
           (page_stride == 0 ||
            uint64_t(num_blocks - 1) <=
                (kMaxElements - page_elements) / uint64_t(page_stride));
}

inline bool sparse_decode_hs64_addressing_supported(const Flash_fwd_params &p) {
    constexpr int64_t kMaxQueryStride = (int64_t{1} << 31) - 1;
    return p.num_blocks > 0 && p.page_block_size > 0 && p.k_batch_stride >= 0 &&
           p.indices_row_stride >= 0 && p.indices_row_stride <= kMaxQueryStride &&
           (p.extra_topk < 0 ||
            (p.extra_num_blocks > 0 && p.extra_page_block_size > 0 &&
             p.extra_k_batch_stride >= 0 && p.extra_indices_row_stride >= 0 &&
             p.extra_indices_row_stride <= kMaxQueryStride));
}

inline bool sparse_decode_hs64_kv_offsets_fit_u32(const Flash_fwd_params &p) {
    return sparse_decode_hs64_cache_range_supported(
               p.num_blocks, p.page_block_size, p.d, p.k_batch_stride) &&
           (p.extra_topk < 0 || sparse_decode_hs64_cache_range_supported(
               p.extra_num_blocks, p.extra_page_block_size, p.d,
               p.extra_k_batch_stride));
}

// Narrow non-packed offsets use row-aligned units; packed offsets retain 8/4-byte units.
constexpr int kHs64V41Fp8RowUnitBytes = 16;
constexpr int kHs64V41Fp4RowUnitBytes = 32;

inline bool sparse_decode_hs64_v41_cache_range_supported(
        int num_blocks, int page_size, int data_bytes_per_token,
        int address_unit_bytes, Flash_fwd_params::index_t page_stride_bytes) {
    if (num_blocks <= 0 || page_size <= 0 || page_stride_bytes < 0 ||
        address_unit_bytes <= 0 || page_stride_bytes % address_unit_bytes != 0) return false;
    // The two copy waves exchange uint32 offsets measured in address_unit_bytes.
    // Avoid truncating a page offset before the lane adds its within-token address.
    const uint64_t limit = (uint64_t{1} << 32) * address_unit_bytes;
    const uint64_t row_bytes = uint64_t(page_size) * data_bytes_per_token;
    return row_bytes <= limit &&
        uint64_t(num_blocks - 1) <=
            (limit - row_bytes) / uint64_t(page_stride_bytes ? page_stride_bytes : 1);
}

inline bool sparse_decode_hs64_v41_supported(
        const Flash_fwd_params &p, bool extra_fp4) {
    const auto pow2 = [](int size) { return size > 0 && (size & (size - 1)) == 0; };
    constexpr int64_t max_index_stride = std::numeric_limits<int>::max();
    // The API already validates D512/Hkv1 for V4.1.
    return p.ngroups == 64 && p.q_orig > 0 && p.num_sm_parts > 0 &&
           p.num_blocks > 0 && pow2(p.page_block_size) &&
           p.k_batch_stride >= 0 && p.k_batch_stride % 8 == 0 &&
           p.indices_row_stride >= 0 && p.indices_row_stride <= max_index_stride &&
           (p.extra_topk < 0 ||
            (p.extra_num_blocks > 0 && pow2(p.extra_page_block_size) &&
             p.extra_k_batch_stride >= 0 &&
             p.extra_k_batch_stride % (extra_fp4 ? 4 : 8) == 0 &&
             p.extra_indices_row_stride >= 0 && p.extra_indices_row_stride <= max_index_stride));
}

template<bool Packed>
inline bool sparse_decode_hs64_v41_kv_offsets_fit_u32(
        const Flash_fwd_params &p, bool extra_fp4) {
    constexpr int fp8_unit = Packed ? 8 : kHs64V41Fp8RowUnitBytes;
    constexpr int fp4_unit = Packed ? 4 : kHs64V41Fp4RowUnitBytes;
    return sparse_decode_hs64_v41_cache_range_supported(
               p.num_blocks, p.page_block_size, 528, fp8_unit, p.k_batch_stride) &&
           (p.extra_topk < 0 || sparse_decode_hs64_v41_cache_range_supported(
               p.extra_num_blocks, p.extra_page_block_size,
               extra_fp4 ? 288 : 528, extra_fp4 ? fp4_unit : fp8_unit,
               p.extra_k_batch_stride));
}

inline bool sparse_decode_hs64_v40_supported(const Flash_fwd_params &p) {
    const auto aligned = [](const void *ptr) {
        return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
    };
    const auto cache_supported = [&](const void *ptr, int blocks, int page_size,
                                     Flash_fwd_params::index_t stride, int64_t row_stride) {
        if (!aligned(ptr) || blocks <= 0 || page_size <= 0 ||
            (page_size & (page_size - 1)) != 0 || stride <= 0 || stride % 16 != 0 ||
            row_stride != 584) return false;
        const uint64_t page_bytes = uint64_t(page_size) * 584;
        const uint64_t limit = std::numeric_limits<Flash_fwd_params::index_t>::max();
        return uint64_t(stride) >= page_bytes && page_bytes <= limit &&
               uint64_t(blocks - 1) <= (limit - page_bytes) / uint64_t(stride);
    };
    constexpr int64_t max_stride = std::numeric_limits<int>::max();
    return p.b > 0 && p.ngroups == 64 && p.h == 1 && p.d == 512 && p.d_v == 512 &&
           p.q_orig > 0 && p.num_sm_parts > 0 && p.topk >= 0 && p.extra_topk >= -1 &&
           int64_t(p.topk) + (p.extra_topk > 0 ? p.extra_topk : 0) <= max_stride - 255 &&
           aligned(p.q_ptr) && p.q_batch_stride > 0 && p.q_batch_stride % 8 == 0 &&
           p.q_row_stride >= 512 && p.q_row_stride <= max_stride && p.q_row_stride % 8 == 0 &&
           p.indices_batch_stride >= 0 && p.indices_row_stride >= 0 &&
           p.indices_row_stride <= max_stride &&
           cache_supported(p.k_ptr, p.num_blocks, p.page_block_size,
                           p.k_batch_stride, p.k_row_stride) &&
           (p.extra_topk < 0 ||
            (p.extra_indices_batch_stride >= 0 && p.extra_indices_row_stride >= 0 &&
             p.extra_indices_row_stride <= max_stride &&
             cache_supported(p.extra_k_ptr, p.extra_num_blocks, p.extra_page_block_size,
                             p.extra_k_batch_stride, p.extra_k_row_stride)));
}

inline bool sparse_decode_hs64_v40_kv_offsets_fit_u32(const Flash_fwd_params &p) {
    return sparse_decode_hs64_v41_cache_range_supported(
               p.num_blocks, p.page_block_size, 584, 8, p.k_batch_stride) &&
           (p.extra_topk < 0 || sparse_decode_hs64_v41_cache_range_supported(
               p.extra_num_blocks, p.extra_page_block_size, 584, 8,
               p.extra_k_batch_stride));
}

inline bool sparse_decode_m128_index_tiles_supported(const Flash_fwd_params &p) {
    // M128 prefetches both 32-token halves without element-level bounds checks.
    // Ragged storage uses the predicated legacy loader, not this hot pipeline.
    return p.topk > 0 && p.topk % 64 == 0 &&
           (p.extra_topk < 0 || p.extra_topk % 64 == 0);
}

} // namespace dsa
} // namespace flashmla

namespace flashmla::dsa::v41 {
inline bool sparse_decode_wg_v41_supported(
        bool is_sm89_or_newer, int ngroups,
        int primary_page_size, int extra_page_size) {
    const auto pow2 = [](int value) {
        return value > 0 && (value & (value - 1)) == 0;
    };
    // The caller validates V4.1, BF16 Q, Dqk=Dv=512 and Hkv=1.
    return is_sm89_or_newer
        && ngroups >= 128 && ngroups % 128 == 0
        && pow2(primary_page_size)
        && (extra_page_size == 0 || pow2(extra_page_size));
}
inline bool sparse_decode_wg_v41_q_alignment_supported(
        const void *q, int64_t batch_stride, int64_t query_stride,
        int64_t head_stride, int head_size) {
    return (reinterpret_cast<uintptr_t>(q) & uintptr_t(15)) == 0
        && batch_stride > 0 && batch_stride % 8 == 0
        && query_stride > 0 && query_stride % 8 == 0
        && head_stride >= head_size && head_stride % 8 == 0
        && head_stride <= std::numeric_limits<int>::max();
}

} // namespace flashmla::dsa::v41
