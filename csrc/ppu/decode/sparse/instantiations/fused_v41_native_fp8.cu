#include "ppu/sparse/fused_v41.h"
#include <c10/cuda/CUDAException.h>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "ppu/sparse_native_fp8_attention.cuh"
#include <ppu/cute/arch/copy_ppu0015_aiu.hpp>
#include <hgrt/hggc_extend_fp16_functions.h>

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {
namespace {
using namespace cute;
using namespace flashmla_fp8_std;
constexpr int Threads = 256;
constexpr int V32HeadDim = 576;
constexpr int V32CacheBytes = 656;
constexpr int V32ScaleWidth = 128;
constexpr int V32RopeOffset = DV + (DV / V32ScaleWidth) * sizeof(float);
constexpr int V32TailBytes = 64 * (V32CacheBytes - DV);
static_assert(V32CacheBytes == V32RopeOffset + (V32HeadDim - DV) * sizeof(cutlass::bfloat16_t));
constexpr int BaseShared = 3 * 64 * 512 + 64 * 64 + 2176 * 4 + 11 * 64 * 4 + 256;
constexpr int Shared = 64 * 512 * sizeof(float);
constexpr int CompactVerifyShared = 85 * 1024;
constexpr int WideVerifyShared = 168 * 1024;

enum class ProbabilityLayout { Interleaved, Matrix, Split };
enum class WideStageRotation { None, AlternatingCTA, LaunchGroup };
enum class PVWarpRotation { None, LaunchGroup, XorCTA };
enum class SparsePrefetch { None, BeforeSwa, DuringSwa };
// Three KV tiles, a compact Q tail, the probability tile, and row metadata.
constexpr int ResidentQChunks = 10;
constexpr int ThreeStageMaxIndices = 768;
constexpr int ThreeStageBytes = 3 * 64 * 512 + 64 * (512 - ResidentQChunks * 32)
    + 64 * 64 + ThreeStageMaxIndices * sizeof(int) + 7 * 64 * sizeof(float)
    + sizeof(int) + (ThreeStageMaxIndices / 32) * sizeof(uint32_t);
constexpr int ThreeStageShared = (ThreeStageBytes + 255) / 256 * 256;
static_assert(ThreeStageShared <= Shared);
constexpr int ValidityWords = (2176 + 31) / 32;
static_assert(BaseShared + 64 * sizeof(float) + ValidityWords * sizeof(uint32_t) <= Shared);

using flashmla::sparse_native_fp8::load_projected_q16;

__device__ __forceinline__ float2 rotate(float2 x, float c, float s) {
    return {fmaf(x.x, c, -x.y * s), fmaf(x.x, s, x.y * c)};
}

// Round-nearest BF16 pair as a single 32-bit word (low half = v.x).
__device__ __forceinline__ uint32_t pack_bf16_pair(float2 v) {
    const __ppu_bfloat162 bf = __floats2bfloat162_rn(v.x, v.y);
    return *reinterpret_cast<const uint32_t*>(&bf);
}

__device__ __forceinline__ cute::uint128_t pack_v32_bf16_16(
    const cutlass::bfloat16_t* src, float inv_scale, const float* rope = nullptr, int first_pair = 0) {
    if (!rope && inv_scale == 1.f)
        return load_projected_q16(src);

    const auto* input = reinterpret_cast<const cute::uint128_t*>(src);
    const auto lo = input[0], hi = input[1];
    cute::uint128_t packed;
    auto* pairs = reinterpret_cast<uint16_t*>(&packed);
    CUTE_UNROLL
    for (int j = 0; j < 16; j += 2) {
        const auto* half = reinterpret_cast<const cutlass::bfloat16_t*>(j < 8 ? &lo : &hi);
        float2 x{float(half[j & 7]), float(half[(j & 7) + 1])};
        if (rope) {
            const int pair = first_pair + j / 2;
            x = rotate(x, rope[pair], rope[32 + pair]);
            x = {float(cutlass::bfloat16_t(x.x)), float(cutlass::bfloat16_t(x.y))};
        }
        pairs[j / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
            make_float2(x.x * inv_scale, x.y * inv_scale));
    }
    return packed;
}

// Raw Q is native [token, head, 576] E4M3 (or BF16 converted when qbf) with
// no RoPE. Fused Q is BF16 [token, dim-major, head] with RoPE and dequant
// scale when qbf, otherwise already post-RoPE, q_scale-quantized native
// [token, head, 576] E4M3. All share the prefix/tail packing.
template<bool Raw, int Heads, int LogicalHeads, int Prefix, class P, class QTile, class TailTile>
__device__ __forceinline__ void prepare_v32_q(
    const P& p, int token, int group, QTile& sq, TailTile& tail, int tid) {
    const int64_t row = int64_t(token) * p.stride_q_s_q;
    [[maybe_unused]] const auto* bf16_base = static_cast<const cutlass::bfloat16_t*>(p.q);
    [[maybe_unused]] const auto* e4m3_base = static_cast<const E4M3*>(p.q);
    [[maybe_unused]] const auto* rope = (!Raw && p.qbf)
        ? p.cos_sin_cache + int64_t(p.token_positions[token]) * 64 : nullptr;
    [[maybe_unused]] const float inv_scale = (!Raw && p.qbf) ? 1.f / p.q_scale : 1.f;
    CUTE_UNROLL
    for (int chunk = tid; chunk < Heads * (V32HeadDim / 16); chunk += Threads) {
        const int head = chunk % Heads;
        const int dim = chunk / Heads * 16;
        cute::uint128_t packed{};
        if (head < LogicalHeads) {
            const int h = group * LogicalHeads + head;
            if (!p.qbf) {
                const int64_t off = row + int64_t(h) * V32HeadDim + dim;
                packed = *reinterpret_cast<const cute::uint128_t*>(e4m3_base + off);
            } else if constexpr (Raw) {
                const int64_t off = row + int64_t(h) * V32HeadDim + dim;
                packed = flashmla::sparse_native_fp8::load_bf16_as_fp8_16(bf16_base + off);
            } else {
                const auto* src = bf16_base + row + int64_t(dim) * p.h_q + int64_t(h) * 16;
                packed = pack_v32_bf16_16(src, inv_scale, dim >= DV ? rope : nullptr, (dim - DV) / 2);
            }
        }
        if (dim < Prefix * 32)
            *reinterpret_cast<cute::uint128_t*>(&sq(head, dim)) = packed;
        else
            *reinterpret_cast<cute::uint128_t*>(&tail(head, dim - Prefix * 32)) = packed;
    }
}

template<bool HalfProduct>
__device__ __forceinline__ cute::uint128_t pack_v32_nope_16(cute::uint128_t loaded, float scale) {
    if constexpr (HalfProduct) {
        const auto multiplier = __floats2half2_rn(scale, scale);
        const auto* src = reinterpret_cast<const __hg_fp8x2_e4m3*>(&loaded);
        cute::uint128_t result;
        auto* dst = reinterpret_cast<uint32_t*>(&result);
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
            const auto high = __hmul2(static_cast<__half2>(src[2 * i + 1]), multiplier);
            const auto low = __hmul2(static_cast<__half2>(src[2 * i]), multiplier);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
            dst[i] = __ppu_f162e4m3_rtte(low, __ppu_f162e4m3_rtte(high, 0, 0), 0);
#else
            dst[i] = __hg_fp8x2_e4m3(low).__x | (uint32_t(__hg_fp8x2_e4m3(high).__x) << 16);
#endif
        }
        return result;
    }
    const auto* values = reinterpret_cast<const __hg_fp8x4_e4m3*>(&loaded);
    cute::uint128_t packed;
    auto* words = reinterpret_cast<uint32_t*>(&packed);
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
        const float4 x = static_cast<float4>(values[i]);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        const int high = __ppu_f322e4m3_rtte(x.z * scale, x.w * scale, 0, 0);
        words[i] = __ppu_f322e4m3_rtte(x.x * scale, x.y * scale, high, 0);
#else
        const uint32_t lo = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(x.x * scale, x.y * scale));
        const uint32_t hi = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(x.z * scale, x.w * scale));
        words[i] = lo | (hi << 16);
#endif
    }
    return packed;
}

template<class KTile>
__device__ __forceinline__ void issue_v32_k(
    const Params& p, KTile& stage, uint8_t* tail, const int* ids, int tid, int unit_mode) {
    // Four adjacent lanes gather 64 contiguous channels of the same row.
    const int row = tid / 4, stripe = (tid & 3) * 16;
    const int index = ids[row];
    if (index < 0) return;

    int64_t offset;
    if (unit_mode != 0) {
        // ids[] already hold non-negative 16-byte-unit offsets for the flat or
        // pow2-plus-padding layouts qualified on the host.
        offset = static_cast<int64_t>(static_cast<uint32_t>(index)) << 4;
    } else {
        const int page_size = p.page_block_size;
        const bool power_of_two_page = (page_size & (page_size - 1)) == 0;
        const int page = power_of_two_page ? index >> (__ffs(page_size) - 1) : index / page_size;
        const int slot = index - page * page_size;
        offset = int64_t(page) * p.stride_kv_s_kv + int64_t(slot) * V32CacheBytes;
    }
    const auto* src = static_cast<const uint8_t*>(p.kv) + offset;
    // NoPE lands in its final swizzled tile. Only the FP32 scales and BF16
    // tail need extra storage until the in-place conversion.
    auto copy = [](const uint8_t* from, void* to) {
        cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(from),
            *reinterpret_cast<cute::uint128_t*>(to), true);
    };
    CUTE_UNROLL
    for (int dim = stripe; dim < DV; dim += 64) copy(src + dim, &stage(row, dim));
    if (stripe == 0) copy(src + DV, tail + row * 16);
    CUTE_UNROLL
    for (int i = 0; i < 2; ++i)
        copy(src + V32RopeOffset + 2 * stripe + i * 16, tail + 64 * 16 + tid * 32 + i * 16);
}

template<int Unroll, class KTile>
__device__ __forceinline__ void finish_v32_k(
    const Params& p, KTile& stage, const uint8_t* tail, const int* ids, int tid) {
    const int row = tid / 4, stripe = (tid & 3) * 16;
    const bool valid = ids[row] >= 0;
    const float inv_scale = 1.f / p.kv_scale;
    // Invalid lanes vote true and never touch tail, so a full warp of valid
    // power-of-two rows still keeps the FP16 path when neighbours are masked.
    // Compute the vote before the early return so every lane participates.
    float scale = 0.f;
    bool half_product = true;
    if (valid) {
        scale = reinterpret_cast<const float*>(tail)[tid] * inv_scale;
        half_product = (__float_as_uint(scale) & 0x7fffffu) == 0
                       && scale >= 0x1p-14f && scale <= 128.f;
    }
    // The existing H64 short-list specialization (Unroll == 4) keeps the
    // per-lane decision and a compact FP32 loop; every other shape keeps the
    // warp vote, so no new kernel variants are introduced.
    constexpr bool ShortList = Unroll == 4;
    const bool use_half =
        ShortList ? half_product : __all_sync(0xffffffffu, half_product);
    if (!valid) {
        CUTE_UNROLL
        for (int dim = stripe; dim < V32HeadDim; dim += 64)
            *reinterpret_cast<cute::uint128_t*>(&stage(row, dim)) = cute::uint128_t{};
        return;
    }
    const auto* rope = reinterpret_cast<const cutlass::bfloat16_t*>(tail + 64 * 16 + tid * 32);
    *reinterpret_cast<cute::uint128_t*>(&stage(row, DV + stripe)) = pack_v32_bf16_16(rope, inv_scale);

    // Each of the four lanes now owns one 128-channel scale block. Rotate
    // the 16-byte accesses so the lanes use different shared-memory banks.
    auto chunk = [&](int i) {
        const int dim = (tid & 3) * V32ScaleWidth + ((i * 16) ^ stripe);
        return reinterpret_cast<cute::uint128_t*>(&stage(row, dim));
    };
    // The whole warp takes FP16 only when every lane's product is exact there;
    // a single FP32 lane sends all lanes down the uniform FP32 loop so mixed
    // blocks no longer serialize the two branches.
    if (use_half) {
        if constexpr (Unroll == 8) {
            // Read every chunk before writing any back, so the shared loads
            // issue as one burst instead of interleaving with the stores.
            cute::uint128_t loaded[V32ScaleWidth / 16];
            CUTE_UNROLL
            for (int i = 0; i < V32ScaleWidth / 16; ++i) loaded[i] = *chunk(i);
            CUTE_UNROLL
            for (int i = 0; i < V32ScaleWidth / 16; ++i)
                *chunk(i) = pack_v32_nope_16<true>(loaded[i], scale);
        } else {
#pragma unroll Unroll
            for (int i = 0; i < V32ScaleWidth / 16; ++i)
                *chunk(i) = pack_v32_nope_16<true>(*chunk(i), scale);
        }
    } else {
        constexpr int FloatUnroll = ShortList ? 1 : 2;
#pragma unroll FloatUnroll
        for (int i = 0; i < V32ScaleWidth / 16; ++i)
            *chunk(i) = pack_v32_nope_16<false>(*chunk(i), scale);
    }
}

// Each eight-lane group owns one head. The input is the same dim-16/head
// permutation produced by permute_q_b_proj for the BF16 Mega kernel.
template<bool Norm, class QTile>
__device__ __forceinline__ void prepare_q(const Params& p, int token, int group,
                                        QTile& sq, float* scale, int thread) {
    if constexpr (!Norm) {
        const auto* source = static_cast<const cutlass::bfloat16_t*>(p.q)
            + int64_t(token) * p.stride_q_s_q;
        if (p.q_scale == 1.f && (reinterpret_cast<uintptr_t>(source) & 15) == 0) {
            const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
            // Adjacent threads read adjacent dim-16 projection chunks. Keep the
            // BF16 input transactions coalesced before writing swizzled Q8.
            CUTE_UNROLL
            for (int chunk = thread; chunk < 64 * 32; chunk += Threads) {
                const int head = chunk % 64;
                const int dim = chunk / 64 * 16;
                const auto* src = source + (dim / 16) * p.h_q * 16 + (group * 64 + head) * 16;
                cute::uint128_t packed;
                if (dim < 448) {
                    packed = load_projected_q16(src);
                } else {
                    const cute::uint128_t lo = *reinterpret_cast<const cute::uint128_t*>(src);
                    const cute::uint128_t hi = *reinterpret_cast<const cute::uint128_t*>(src + 8);
                    auto* pairs = reinterpret_cast<uint16_t*>(&packed);
                    CUTE_UNROLL
                    for (int j = 0; j < 16; j += 2) {
                        const auto* half = reinterpret_cast<const cutlass::bfloat16_t*>(j < 8 ? &lo : &hi);
                        const int pair = (dim + j - 448) / 2;
                        float2 x{float(half[j & 7]), float(half[(j & 7) + 1])};
                        x = rotate(x, rope[pair], rope[32 + pair]);
                        const __ppu_bfloat162 bf = __floats2bfloat162_rn(x.x, x.y);
                        pairs[j / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                            *reinterpret_cast<const __ppu_bfloat162_raw*>(&bf));
                    }
                }
                *reinterpret_cast<cute::uint128_t*>(&sq(head, dim)) = packed;
            }
            if (thread < 64) scale[thread] = 1.f;
            return;
        }
    }
    CUTE_UNROLL
    for (int tid = thread; tid < 512; tid += Threads) {
        const int head = tid / 8, lane = tid & 7;
        const int actual_head = group * 64 + head;
        const auto* q = static_cast<const cutlass::bfloat16_t*>(p.q) + int64_t(token) * p.stride_q_s_q;
        const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
        float values[64];
        float sum = 0.f;
        CUTE_UNROLL
        for (int j = 0; j < 64; j += 2) {
            const int dim = lane * 64 + j;
            const int offset = (dim / 16) * p.h_q * 16 + actual_head * 16 + dim % 16;
            float2 x{float(q[offset]), float(q[offset + 1])};
            if constexpr (Norm) {
                sum = fmaf(x.x, x.x, sum);
                sum = fmaf(x.y, x.y, sum);
            }
            if (dim >= 448) {
                const int pair = (dim - 448) / 2;
                x = rotate(x, rope[pair], rope[32 + pair]);
                // Match the BF16 rounding point of the existing Mega Q loader.
                x = {float(cutlass::bfloat16_t(x.x)), float(cutlass::bfloat16_t(x.y))};
            }
            values[j] = x.x;
            values[j + 1] = x.y;
        }
        CUTE_UNROLL
        for (int d = 1; d < 8; d *= 2) {
            if constexpr (Norm) sum += __shfl_xor_sync(0xffffffff, sum, d);
        }
        const float inv = 1.f / p.q_scale;
        if (lane == 0) scale[head] = Norm ? rsqrtf(sum / 512.f + p.rms_norm_eps) : 1.f;
        CUTE_UNROLL
        for (int j = 0; j < 64; j += 16) {
            uint4 packed;
            auto* pairs = reinterpret_cast<uint16_t*>(&packed);
            CUTE_UNROLL
            for (int i = 0; i < 16; i += 2)
                pairs[i / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                    make_float2(values[j + i] * inv, values[j + i + 1] * inv));
            *reinterpret_cast<uint4*>(&sq(head, lane * 64 + j)) = packed;
        }
    }
}

template<bool LocalRows = false, int CopyThreads = Threads>
__device__ __forceinline__ void prepare_indices(const Params& p, int token, int* ids,
                                               int width, int tid, uint32_t* validity = nullptr) {
    const int main_width = (p.topk + 63) / 64 * 64;
    const int main_length = p.topk_length ? max(0, min(p.topk, p.topk_length[token])) : p.topk;
    const int extra_length = p.extra_topk_length
        ? max(0, min(p.extra_topk, p.extra_topk_length[token])) : p.extra_topk;
    const int main_rows = p.num_blocks * p.page_block_size;
    const int extra_rows = p.extra_num_blocks * p.extra_page_block_size;
    for (int i = tid; i < width; i += CopyThreads) {
        int value = -1;
        if (i < main_length) {
            const int v = p.indices[int64_t(token) * p.stride_indices_s_q + i];
            if (unsigned(v) < unsigned(main_rows)) value = v;
        } else if (i >= main_width && i - main_width < extra_length) {
            const int v = p.extra_indices[int64_t(token) * p.stride_extra_indices_s_q + i - main_width];
            if (unsigned(v) < unsigned(extra_rows)) value = LocalRows ? v : v + main_rows;
        }
        ids[i] = value;
        if (validity) {
            // width is padded to64 rows, so each participating warp votes
            // with all32 lanes even for a ragged sparse-list tail.
            const uint32_t bits = __ballot_sync(0xffffffff, value >= 0);
            if ((i & 31) == 0) validity[i / 32] = bits;
        }
    }
}

// Snapshot both sparse pools once for each set of selections. The first
// width entries are checked physical rows, followed by one ballot per warp.
// The final word carries the active tile counts, including ragged rows.
template<bool CacheFullTiles, int CopyThreads = Threads>
__device__ __forceinline__ void publish_sparse_rows(
    const Params& p, int width, int pitch, int* out, const int* checked,
    const uint32_t* masks, int q, int tid, int* local_descriptor = nullptr) {
    int* row = out + int64_t(q) * pitch;
    for (int i = tid; i < width; i += CopyThreads) row[i] = checked[i];
    if (tid < width / 32) row[width + tid] = static_cast<int>(masks[tid]);
    unsigned full_tiles = 0;
    if constexpr (CacheFullTiles) {
        if (tid < 32) {
            const bool full = tid < 10 && (masks[2 * tid] & masks[2 * tid + 1]) == 0xffffffffu;
            full_tiles = __ballot_sync(0xffffffffu, full);
        }
    }
    if (tid == 0) {
        const int main = p.topk_length ? max(0, min(p.topk, p.topk_length[q])) : p.topk;
        const int extra = p.extra_topk_length ? max(0, min(p.extra_topk, p.extra_topk_length[q])) : p.extra_topk;
        int descriptor = (main + 63) / 64 | (((extra + 63) / 64) << 8);
        // The high bit distinguishes an enriched descriptor from an older row snapshot.
        if constexpr (CacheFullTiles) descriptor |= static_cast<int>(0x80000000u | (full_tiles << 16));
        row[pitch - 1] = descriptor;
        if (local_descriptor) *local_descriptor = descriptor;
    }
}

template<bool CacheFullTiles>
__global__ __launch_bounds__(Threads) void prepare_sparse_rows(Params p, int width, int pitch, int* out) {
    __shared__ int checked[ThreeStageMaxIndices];
    __shared__ uint32_t masks[ThreeStageMaxIndices / 32];
    const int tid = threadIdx.x;
    const int q = blockIdx.x;
    prepare_indices<true>(p, q, checked, width, tid, masks);
    __syncthreads();
    publish_sparse_rows<CacheFullTiles>(p, width, pitch, out, checked, masks, q, tid);
}

template<int Rows = 64>
struct VerifyKV128 {
    E4M3* data;

    __device__ __forceinline__ E4M3& operator()(int row, int dim) const {
        constexpr int Width = 128;
        const int column = (dim % Width) ^ ((row & 7) * 16);
        return data[(dim / Width) * (Rows * Width) + row * Width + column];
    }
};

// The last four channel cubes exchange their two K32 halves. This
// distributes simultaneous PV loads across all four TSM groups.
struct VerifyKVBalanced {
    E4M3* base;

    __device__ __forceinline__ E4M3& operator()(int row, int dim) const {
        const int cube = dim / 64;
        const int physical = row ^ ((cube & 4) * 8);
        return base[cube * 4096 + physical * 64 + ((dim & 63) ^ ((physical & 6) << 3))];
    }
};

// Native FP8 cache: 512 E4M3 bytes per row and one scalar KV scale.
// Copy the next tile asynchronously while the current QK/PV tile executes.
template<bool FlatCache, bool LocalRows = false, bool CheckedSnapshot = false, int TileRows = 64, int CopyThreads = Threads, bool Interleave = false, bool WholeGatherRow = false, class KTile>
__device__ __forceinline__ void issue_k(const Params& p, KTile& sk, const int* ids, int tid,
                                        const uint8_t* tile_base = nullptr, int pool_rows = 0) {
    constexpr int Repeats = TileRows * 8 / CopyThreads;
    const int lane = tid & 7;
    if constexpr (Interleave) {
        static_assert(FlatCache && LocalRows && CheckedSnapshot && Repeats == 2);
        // Prepare both row addresses before issuing the striped copies.
        const int row0 = tid / 8, row1 = row0 + CopyThreads / 8;
        const int token0 = ids[row0], token1 = ids[row1];
        const bool valid0 = unsigned(token0) < unsigned(pool_rows);
        const bool valid1 = unsigned(token1) < unsigned(pool_rows);
        const auto* src0 = tile_base + int64_t(valid0 ? token0 : 0) * 512;
        const auto* src1 = tile_base + int64_t(valid1 ? token1 : 0) * 512;
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) {
            const bool second = WholeGatherRow ? i / 4 : i & 1;
            const int stripe = WholeGatherRow ? i & 3 : i / 2;
            const int dim = lane * 16 + stripe * 128;
            const auto* src = second ? src1 : src0;
            const int row = second ? row1 : row0;
            const bool valid = second ? valid1 : valid0;
            cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                *reinterpret_cast<const cute::uint128_t*>(src + dim),
                *reinterpret_cast<cute::uint128_t*>(&sk(row, dim)), valid);
        }
        return;
    }
    const int main_rows = p.num_blocks * p.page_block_size;
    CUTE_UNROLL
    for (int r = 0; r < Repeats; ++r) {
        const int row = (tid + r * CopyThreads) / 8;
        const int token = ids[row];
        // A snapshot is a caller-owned tensor. Bounds also hold if its
        // contents were changed or it is used with a smaller pool.
        const bool valid = CheckedSnapshot ? static_cast<unsigned>(token) < static_cast<unsigned>(pool_rows)
                                           : token >= 0;
        const bool extra = !LocalRows && token >= main_rows;
        const int pos = valid ? token - (extra ? main_rows : 0) : 0;
        const int page = extra ? p.extra_page_block_size : p.page_block_size;
        const int64_t stride = extra ? p.stride_extra_kv_block : p.stride_kv_s_kv;
        const auto* base = LocalRows ? tile_base : static_cast<const uint8_t*>(extra ? p.extra_kv : p.kv);
        int64_t offset;
        if constexpr (FlatCache) {
            // Contiguous native pages form one flat row array. Eliminate page
            // division/modulo from every token gather in the common case.
            offset = int64_t(pos) * 512;
        } else {
            offset = int64_t(pos / page) * stride + int64_t(pos % page) * 512;
        }
        const uint8_t* source = base + offset;
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            const int dim = lane * 16 + j * 128;
            cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                *reinterpret_cast<const cute::uint128_t*>(source + dim),
                *reinterpret_cast<cute::uint128_t*>(&sk(row, dim)), valid);
        }
    }
}

template<int Heads = 64, class Output>
__device__ __forceinline__ void store_output(const Params& p, int token, int group,
                                            const Output& staged, int thread) {
    CUTE_UNROLL
    for (int tid = thread; tid < Heads * 8; tid += Threads) {
        const int head = tid % Heads, chunk = tid / Heads;
        const int actual_head = group * Heads + head;
        const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
        CUTE_UNROLL
        for (int step = 0; step < 2; ++step) {
            const int tile = chunk + step * 8;
            float values[32];
            float amax = 0.f;
            CUTE_UNROLL
            for (int i = 0; i < 32; i += 2) {
                float2 x{staged(head, tile * 32 + i), staged(head, tile * 32 + i + 1)};
                if (tile >= 14) {
                    const int pair = (tile - 14) * 16 + i / 2;
                    x = rotate(x, rope[pair], -rope[32 + pair]);
                }
                values[i] = x.x;
                values[i + 1] = x.y;
                amax = fmaxf(amax, fmaxf(fabsf(x.x), fabsf(x.y)));
            }
            const float raw = fmaxf(amax, 1e-4f) / 448.f;
            const int code = int((__float_as_uint(raw) - 1u) >> 23) + 1;
            const float inv = __uint_as_float(uint32_t(254 - code) << 23);
            alignas(16) uint16_t packed[16];
            CUTE_UNROLL
            for (int i = 0; i < 32; i += 2)
                packed[i / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                    make_float2(values[i] * inv, values[i + 1] * inv));
            const int wv_group = actual_head / 8, in_group = actual_head & 7;
            const int64_t offset = int64_t(token) * p.h_q * 512 + wv_group * 4096 + tile * 256 + in_group * 32;
            auto* dst = reinterpret_cast<uint4*>(p.out_fp8 + offset);
            const auto* words = reinterpret_cast<const uint4*>(packed);
            dst[0] = words[0];
            dst[1] = words[1];
            const int sf_index = tile * 8 + in_group;
            auto* word = p.out_sf + token + int64_t(wv_group) * p.stride_out_sf_group
                + int64_t(sf_index / 4) * p.stride_out_sf_word;
            reinterpret_cast<uint8_t*>(word)[sf_index % 4] = uint8_t(code);
        }
    }
}

template<int Heads, class Output>
__device__ __forceinline__ void store_block32_warp_output(
    const Params& p, int token, int group, const Output& staged, int thread) {
    const int warp = thread / 32, lane = thread & 31;
    const int actual_group = group * (Heads / 8) + warp;
    const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
        const int offset = step * 512 + lane * 16;
        const int head = warp * 8 + ((offset / 32) & 7);
        const int dim = (offset / 256) * 32 + (offset & 31);
        float values[16];
        float maximum = 0.f;
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2) {
            float2 x{staged(head, dim + i), staged(head, dim + i + 1)};
            if (dim >= 448) {
                const int pair = (dim - 448 + i) / 2;
                x = rotate(x, rope[pair], -rope[32 + pair]);
            }
            values[i] = x.x;
            values[i + 1] = x.y;
            maximum = fmaxf(maximum, fmaxf(fabsf(x.x), fabsf(x.y)));
        }
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1));
        const float raw = fmaxf(maximum, 1e-4f) / 448.f;
        const int code = int((__float_as_uint(raw) - 1u) >> 23) + 1;
        const float inverse = __uint_as_float(uint32_t(254 - code) << 23);
        alignas(16) uint16_t packed[8];
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2)
            packed[i / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(values[i] * inverse, values[i + 1] * inverse));
        const int64_t output = (int64_t(token) * p.n_wv_group + actual_group) * 4096 + offset;
        *reinterpret_cast<uint4*>(p.out_fp8 + output) = *reinterpret_cast<const uint4*>(packed);
        if ((lane & 1) == 0) {
            const int block = offset / 32;
            auto* word = p.out_sf + token + int64_t(actual_group) * p.stride_out_sf_group
                + int64_t(block / 4) * p.stride_out_sf_word;
            reinterpret_cast<uint8_t*>(word)[block % 4] = uint8_t(code);
        }
    }
}

template<int Heads, bool InverseRope = true, class Output>
__device__ __forceinline__ void store_channelwise_output(
    const Params& p, int token, int group, const Output& staged, int thread) {
    const int warp = thread / 32, lane = thread & 31;
    // A warp owns the complete eight-head WV contraction. Its maximum needs
    // no cross-warp scratch or CTA barrier, including the compact H32 tile.
    if (warp >= Heads / 8) return;
    const int actual_group = group * (Heads / 8) + warp;
    const float* rope = InverseRope ? p.cos_sin_cache + int64_t(p.token_positions[token]) * 64 : nullptr;
    float values[128];
    float maximum = 0.f;
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
        const int offset = step * 512 + lane * 16;
        const int head = warp * 8 + ((offset / 32) & 7);
        const int dim = (offset / 256) * 32 + (offset & 31);
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2) {
            float2 x{staged(head, dim + i), staged(head, dim + i + 1)};
            if constexpr (InverseRope) {
                if (dim >= 448) {
                    const int pair = (dim - 448 + i) / 2;
                    x = rotate(x, rope[pair], -rope[32 + pair]);
                }
            }
            values[step * 16 + i] = x.x;
            values[step * 16 + i + 1] = x.y;
            maximum = fmaxf(maximum, fmaxf(fabsf(x.x), fabsf(x.y)));
        }
    }
    CUTE_UNROLL
    for (int delta = 16; delta > 0; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
    const float scale = fmaxf(maximum, 1e-4f) / 448.f;
    const float inverse = 1.f / scale;
    if (lane == 0)
        reinterpret_cast<float*>(p.out_sf)[int64_t(token) * p.n_wv_group + actual_group] = scale;
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
        alignas(16) uint16_t packed[8];
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2)
            packed[i / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(
                values[step * 16 + i] * inverse, values[step * 16 + i + 1] * inverse));
        const int64_t offset = (int64_t(token) * p.n_wv_group + actual_group) * 4096
            + step * 512 + lane * 16;
        *reinterpret_cast<uint4*>(p.out_fp8 + offset) = *reinterpret_cast<const uint4*>(packed);
    }
}

// The QK N warps own complementary 16-column halves of a PV K32 atom.
// Pack the two half-fragments directly into the reader's lane order.
template<class Traits, int BM, int ScoreValues, bool CheckSaturation = false, bool LaneSum = false,
         ProbabilityLayout PLayout = ProbabilityLayout::Interleaved, bool CenterBeforeScaling = false, class Scores>
__device__ __forceinline__ unsigned publish_pv_fragments(
    Scores& scores, E4M3* shared_p, float* sums, int lane, int wm, int wn,
    int r0, int r1, float mx0, float mx1, float scale_log2, float2* lane_sum = nullptr) {
    static_assert((ScoreValues == 16 && Traits::QKWarpN == 2) ||
                  ((ScoreValues == 8 || ScoreValues == 16) && Traits::QKWarpN == 4));
    unsigned clipped = 0;
    float partial[2] = {};
    uint16_t pairs[ScoreValues / 2];
    auto save_pair = [&](int e, uint16_t word) { pairs[e / 2] = word; };
    flashmla_fp8_std::quantize_probability<Traits, ScoreValues, CenterBeforeScaling>(
        scores, partial, mx0, mx1, scale_log2, save_pair);
    CUTE_UNROLL
    for (int k = 0; k < ScoreValues / 8; ++k) {
        const int pair = Traits::QKWarpN == 4 ? wn / 2 + 2 * k : k;
        const uint2 fragment{
            uint32_t(pairs[k * 4]) | (uint32_t(pairs[k * 4 + 2]) << 16),
            uint32_t(pairs[k * 4 + 1]) | (uint32_t(pairs[k * 4 + 3]) << 16)};
        constexpr int Panels = ScoreValues == 16 && Traits::QKWarpN == 4 ? 4 : 2;
        if constexpr (PLayout == ProbabilityLayout::Matrix) {
            // Match the native PV matrix load's head/key order and TSM swizzle.
            const int column = pair * 32 + (wn & 1) * 16 + (lane & 3) * 4;
            constexpr int Width = ScoreValues == 16 && Traits::QKWarpN == 4 ? 128 : 64;
            const int swizzle = Width == 128 ? (r0 & 7) * 16 : (r0 & 6) << 3;
            const int offset = r0 * Width + (column ^ swizzle);
            *reinterpret_cast<uint32_t*>(shared_p + offset) = fragment.x;
            *reinterpret_cast<uint32_t*>(shared_p + offset + 8 * Width) = fragment.y;
        } else if constexpr (PLayout == ProbabilityLayout::Split) {
            // Write the complementary key halves into separate 256-byte planes.
            const int offset = (wm * Panels + pair) * 512 + (wn & 1) * 256 + lane * 8;
            *reinterpret_cast<uint2*>(shared_p + offset) = fragment;
        } else {
            const int offset = ((wm * Panels + pair) * 32 + lane) * 16 + (wn & 1) * 8;
            *reinterpret_cast<uint2*>(shared_p + offset) = fragment;
        }
        if constexpr (CheckSaturation) {
            // Positive E4M3 bytes cannot carry into their neighbor when adding two.
            // Codes 0x7e and 0x7f flag possible saturation or a NaN.
            clipped |= (fragment.x + 0x02020202u) | (fragment.y + 0x02020202u);
        }
    }
    if constexpr (LaneSum) {
        *lane_sum = make_float2(partial[0], partial[1]);
    } else {
        CUTE_UNROLL
        for (int row = 0; row < 2; ++row) {
            partial[row] += __shfl_xor_sync(0xffffffff, partial[row], 1);
            partial[row] += __shfl_xor_sync(0xffffffff, partial[row], 2);
        }
        if ((lane & 3) == 0) {
            sums[wn * BM + r0] = partial[0];
            sums[wn * BM + r1] = partial[1];
        }
    }
    return clipped & 0x80808080u;
}

// On a potentially clipped tile all heads recompute their probabilities at the
// updated exponent. The four-bit exponent margin reduces repeat repairs and
// changes rounding for probabilities that enter the E4M3 subnormal range.
__device__ __forceinline__ float2 unpack_verify_half(uint32_t word) {
    return __half22float2(*reinterpret_cast<const __half2*>(&word));
}

__device__ __forceinline__ uint32_t scale_verify_half(uint32_t word, float factor) {
    const __half2 packed = *reinterpret_cast<const __half2*>(&word);
    if (factor == 0.f || factor >= 0x1p-24f) {
        const __half2 product = __hmul2(packed, __floats2half2_rn(factor, factor));
        return *reinterpret_cast<const uint32_t*>(&product);
    }
    const float2 a = __half22float2(packed);
    const __half2 product = __floats2half2_rn(a.x * factor, a.y * factor);
    return *reinterpret_cast<const uint32_t*>(&product);
}

template<bool Selective, bool SkipUnit, class Output>
__device__ __forceinline__ void rescale_half_fragments(
        Output& acc, const float* factors, int row, unsigned changed_low = 0, unsigned changed_high = 0) {
    CUTE_UNROLL
    for (int m = 0; m < 4; ++m) {
        CUTE_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int group = 2 * m + h;
            if constexpr (Selective) {
                const unsigned changed = m < 2 ? changed_low : changed_high;
                if (((changed >> ((group & 3) * 8)) & 0xffu) == 0) continue;
            }
            const float factor = factors[group * 8 + row];
            if constexpr (SkipUnit) {
                if (factor == 1.f) continue;
            }
            const bool use_half = factor == 0.f || factor >= 0x1p-24f;
            const __half2 packed_factor = __floats2half2_rn(factor, factor);
            CUTE_UNROLL
            for (int n = 0; n < 4; ++n) {
                CUTE_UNROLL
                for (int pair = 0; pair < 2; ++pair) {
                    const int e = h + 2 * pair;
                    uint32_t word = acc(e, m, n);
                    if (use_half) {
                        const auto value = *reinterpret_cast<const __half2*>(&word);
                        const auto scaled = __hmul2(value, packed_factor);
                        word = *reinterpret_cast<const uint32_t*>(&scaled);
                    } else {
                        word = scale_verify_half(word, factor);
                    }
                    acc(e, m, n) = word;
                }
            }
        }
    }
}

template<class Traits, int BM, int ScoreValues, int Margin, bool LaneSum, bool Final,
         ProbabilityLayout PLayout, bool SelectivePV, bool BoostInitialGauge, bool FirstTile = false, bool SkipUnit = false,
         bool BufferedGauge = false, bool TsmPublication = false, bool AtomicClipVote = false, class Scores, class Output>
__device__ __forceinline__ void guarded_probability_tile(
        Scores& scores, Output& output, E4M3* probabilities, float* partial_max,
        float* partial_sum, float* running_max, float& running_sum, float2& denominator, float* factors,
        int* rescale, int tile, int wm, int wn, int lane, int r0, int r1, float scale, float2 prefetched_gauge, unsigned* tile_clip = nullptr) {
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    auto publish_shared = [] {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        // This rendezvous publishes only TSM state. The KV pipeline
        // waits for its asynchronous copies at the PV retirement point.
        if constexpr (TsmPublication)
            __ppu_barrier_sync(7, Traits::Threads, 15u);
        else
#endif
            __syncthreads();
    };
    static_assert(!LaneSum || Traits::QKWarpN == 2 || Traits::QKWarpN == 4);
    constexpr bool Packed = std::is_same_v<typename Output::value_type, uint32_t>;
    static_assert(!SelectivePV || (Packed && BM == 64));
    float owner_factor = 1.f;
    float2 local = make_float2(0.f, 0.f);
    // FP32 exponent corrections apply to all lanes of a head. Reduce
    // their separately accumulated sums before the last tile's publication.
    auto publish_denominator = [&](float2 sum) {
        sum.x += __shfl_xor_sync(0xffffffffu, sum.x, 1);
        sum.x += __shfl_xor_sync(0xffffffffu, sum.x, 2);
        sum.y += __shfl_xor_sync(0xffffffffu, sum.y, 1);
        sum.y += __shfl_xor_sync(0xffffffffu, sum.y, 2);
        if ((lane & 3) == 0) {
            partial_sum[wn * BM + r0] = sum.x;
            partial_sum[wn * BM + r1] = sum.y;
        }
    };
    // The wide verify CTA already loads the gauge for each head it owns.
    // Recompute the corrected gauge locally so one barrier can publish both
    // the FP8 probabilities and the factors used to rescale PV.
    constexpr bool MergePublish = Traits::Threads == 512 && LaneSum;
    const bool first = FirstTile || tile == 0;
    bool refresh = first;
    float2 old_gauge = make_float2(NEG_INF, NEG_INF);
    // Prepared rows keep their validity bitmap with the indices, leaving
    // the scratch after the rescale flag available for one byte per warp.
    auto* votes = reinterpret_cast<unsigned*>(rescale + 1);
    if (!refresh) {
        old_gauge = BufferedGauge ? prefetched_gauge : make_float2(running_max[r0], running_max[r1]);
        const unsigned clipped = publish_pv_fragments<Traits, BM, ScoreValues, true, LaneSum, PLayout>(
            scores, probabilities, partial_sum, lane, wm, wn, r0, r1,
            old_gauge.x, old_gauge.y, scale, &local);
        if constexpr (LaneSum) {
            local.x += denominator.x;
            local.y += denominator.y;
            if constexpr (Final) publish_denominator(local);
        }
        const unsigned bad = __ballot_sync(0xffffffffu, clipped != 0);
        if constexpr (AtomicClipVote) {
            if (lane == 0 && bad != 0) atomicOr(tile_clip, 1u);
            publish_shared();
            refresh = UNIF(*tile_clip) != 0;
        } else {
            if (lane == 0) reinterpret_cast<uint8_t*>(votes)[warp] = bad != 0;
            publish_shared();
            if constexpr (MergePublish) {
                // Split the four vote words across lanes and reduce once per warp.
                constexpr int Words = Traits::Threads / 128;
                refresh = UNIF(__any_sync(0xffffffffu, votes[lane & (Words - 1)] != 0));
            } else {
                unsigned saturated = votes[0] | votes[1];
                if constexpr (Traits::Threads == 512)
                    saturated |= votes[2] | votes[3];
                refresh = UNIF(saturated) != 0;
            }
        }
    }
    if (refresh) {
        if constexpr (!SelectivePV) {
            if (tid == 0) *rescale = 0;
        }
        flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(
            scores, partial_max, lane, wn, r0, r1);
        publish_shared();
        auto repaired_gauge = [&](int row, float old) {
            float maximum = fmaxf(partial_max[row], partial_max[BM + row]);
            if constexpr (Traits::QKWarpN == 4)
                maximum = fmaxf(maximum, fmaxf(partial_max[2 * BM + row], partial_max[3 * BM + row]));
            const float peak = maximum * scale;
            // Add headroom only if the first tile has a low log2 maximum.
            const int margin = Margin + (BoostInitialGauge && first && peak <= 4.f ? 2 : 0);
            return peak > old ? ceilf(peak) + float(margin) : old;
        };
        auto correction = [](float old, float next) {
            return old == NEG_INF ? 1.f : exp2f(old - next);
        };
        if (tid < BM) {
            const float old = FirstTile ? NEG_INF : running_max[tid];
            const float next = repaired_gauge(tid, old);
            const float factor = correction(old, next);
            running_max[tid] = next;
            owner_factor = factor;
            factors[tid] = factor;
            if constexpr (SelectivePV) {
                const unsigned changed = __ballot_sync(0xffffffffu, factor != 1.f);
                // One ballot covers four head groups and is shared by all PV warps.
                if (lane == 0) votes[warp] = changed;
            } else {
                if (factor != 1.f) *rescale = 1;
            }
        }
        if constexpr (!MergePublish) publish_shared();
        const float next0 = MergePublish ? repaired_gauge(r0, old_gauge.x) : running_max[r0];
        const float next1 = MergePublish ? repaired_gauge(r1, old_gauge.y) : running_max[r1];
        publish_pv_fragments<Traits, BM, ScoreValues, false, LaneSum, PLayout>(
            scores, probabilities, partial_sum, lane, wm, wn, r0, r1, next0, next1, scale, &local);
        if constexpr (LaneSum) {
            const float factor0 = MergePublish ? correction(old_gauge.x, next0) : factors[r0];
            const float factor1 = MergePublish ? correction(old_gauge.y, next1) : factors[r1];
            local.x = fmaf(denominator.x, factor0, local.x);
            local.y = fmaf(denominator.y, factor1, local.y);
            if constexpr (Final) publish_denominator(local);
        }
        if constexpr (MergePublish) publish_shared();
        if constexpr (!FirstTile) {
            if constexpr (SelectivePV) {
                const unsigned changed_low = UNIF(votes[0]), changed_high = UNIF(votes[1]);
                if (changed_low | changed_high)
                    rescale_half_fragments<true, SkipUnit>(output, factors, lane / 4, changed_low, changed_high);
            } else if (*rescale) {
                if constexpr (Packed)
                    rescale_half_fragments<false, SkipUnit>(output, factors, lane / 4);
                else
                    flashmla_fp8_std::rescale_output<Traits, BM>(output, factors, lane / 4);
            }
        }
        if constexpr (!MergePublish) publish_shared();
    }
    if constexpr (LaneSum) {
        if constexpr (Final) {
            if (tid < BM) {
                running_sum = partial_sum[tid] + partial_sum[BM + tid];
                if constexpr (Traits::QKWarpN == 4)
                    running_sum += partial_sum[2 * BM + tid] + partial_sum[3 * BM + tid];
            }
        } else {
            denominator = local;
        }
    } else if (tid < BM) {
        float tile_sum = partial_sum[tid] + partial_sum[BM + tid];
        if constexpr (Traits::QKWarpN == 4)
            tile_sum += partial_sum[2 * BM + tid] + partial_sum[3 * BM + tid];
        running_sum = refresh ? running_sum * owner_factor + tile_sum : running_sum + tile_sum;
    }
}

// b16 transpose returns two adjacent V channels. Arrange the K bytes in the
// same order as publish_pv_fragments. The n permutation is undone on output.
template<int Heads, bool PairColumns = false, class PFragment, class PVMma, class Output>
__device__ __forceinline__ void accumulate_pv_direct(
    E4M3* shared_k, const E4M3* shared_p, PFragment& rP, PVMma mpv, Output& acc_o) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    using VLoad = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, 64, 32, true, true, 8>;
    auto slice = mpv.get_slice(threadIdx.x);
    auto rV = slice.partition_fragment_B(
        make_tensor(make_smem_ptr(shared_k), Layout<Shape<_512, _64>, Stride<_1, _512>>{}));
    CUTE_UNROLL
    for (int k = 0; k < 2; ++k) {
        CUTE_UNROLL
        for (int m = 0; m < Heads / 16; ++m) {
            const auto* pp = reinterpret_cast<const uint4*>(shared_p);
            const uint4 words = pp[(m * 2 + k) * 32 + lane];
            auto* a = reinterpret_cast<uint32_t*>(&rP(0, m, k));
            a[0] = words.x;
            a[1] = words.y;
            a[2] = words.z;
            a[3] = words.w;
        }
        CUTE_UNROLL
        for (int pair = 0; pair < 2; ++pair) {
            uint32_t lower[4], upper[4];
            VLoad::copy(lower, shared_k, 32 * k, 16 * pair, warp);
            VLoad::copy(upper, shared_k, 32 * k + 16, 16 * pair, warp);
            CUTE_UNROLL
            for (int h = 0; h < 2; ++h) {
                const int n = 2 * pair + h;
                auto* b = reinterpret_cast<uint32_t*>(&rV(0, n, k));
                b[0] = __byte_perm(lower[h * 2], lower[h * 2 + 1], 0x6420);
                b[1] = __byte_perm(upper[h * 2], upper[h * 2 + 1], 0x6420);
                b[2] = __byte_perm(lower[h * 2], lower[h * 2 + 1], 0x7531);
                b[3] = __byte_perm(upper[h * 2], upper[h * 2 + 1], 0x7531);
                if constexpr (!PairColumns) {
                    CUTE_UNROLL
                    for (int m = 0; m < Heads / 16; ++m)
                        cute::gemm(mpv, rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
                }
            }
            if constexpr (PairColumns) {
                CUTE_UNROLL
                for (int m = 0; m < Heads / 16; ++m) {
                    CUTE_UNROLL
                    for (int h = 0; h < 2; ++h) {
                        const int n = 2 * pair + h;
                        cute::gemm(mpv, rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
                    }
                }
            }
        }
    }
}

template<class A, class B, class C>
__device__ __forceinline__ void verify_mma_half(A a, B b, C c) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    const auto* x = reinterpret_cast<const uint32_t*>(&a(0));
    const auto* y = reinterpret_cast<const uint32_t*>(&b(0));
    auto* out = reinterpret_cast<uint32_t*>(&c(0));
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3};"
                 : "+r"(out[0]), "+r"(out[1]), "+r"(out[2]), "+r"(out[3])
                 : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]),
                   "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]));
#else
    assert(false && "FP8 half accumulation requires M890P");
#endif
}

using VerifyVWords = uint32_t __attribute__((ext_vector_type(4)));

extern "C" __device__ VerifyVWords __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4_trans_b16(
    const int*, int, int, int);

template<bool UniformWarp = false, bool WiderCube = false, ProbabilityLayout PLayout = ProbabilityLayout::Interleaved,
         bool BalanceKV = false, bool DeepVLookahead = false, bool SequentialPV = false, int ColumnVLead = 0, class PFragment, class PVMma, class Output, class PVEnd = decltype(nullptr)>
__device__ __forceinline__ void accumulate_pv_64_heads(
    E4M3* shared_k, const E4M3* shared_p, PFragment& rP, PVMma mpv, Output& acc_o,
    PVEnd end = {}, int remapped_warp = -1) {
    const int lane = threadIdx.x % 32;
    // Packed PV uses warp-uniform column tiles. Keep their addresses scalar.
    const int warp = remapped_warp >= 0 ? remapped_warp
        : UniformWarp ? UNIF(threadIdx.x / 32) : threadIdx.x / 32;
    constexpr int CubeWords = WiderCube ? 64 : 32;
    using VLoad = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, 64, CubeWords, true, true, 256 / CubeWords>;
    const int cube = WiderCube ? warp / 2 : warp;
    const int channel = WiderCube ? (warp & 1) * 32 : 0;
    auto slice = mpv.get_slice(threadIdx.x);
    auto rV = slice.partition_fragment_B(
        make_tensor(make_smem_ptr(shared_k), Layout<Shape<_512, _64>, Stride<_1, _512>>{}));
    uint32_t lower[2][2][4], upper[2][2][4];
    uint32_t columns[2][4][4];
    constexpr bool LoadColumns = UniformWarp && WiderCube;
    static_assert(!ColumnVLead || LoadColumns);
    constexpr int VLead = ColumnVLead ? ColumnVLead : LoadColumns ? (DeepVLookahead ? 4 : 2) : 1;
    // Each V load supplies a pair of columns. Visit both columns before
    // moving to the next head fragment, keeping their independent MMA chains live.
    // Start K32 panel 1 after twelve panel-0 updates. The four overlapping
    // chains target different head/column fragments and preserve each dot product's K order.
    auto scheduled_packet = [](int step) {
        if (SequentialPV || step < 12 || step >= 20) return step;
        const int offset = step - 12;
        return ((offset & 1) ? 16 : 12) + offset / 2;
    };
    CUTE_UNROLL
    for (int step = -VLead; step < 32; ++step) {
        const int next = scheduled_packet(step + 1);
        if constexpr (LoadColumns) {
            const int packet = scheduled_packet(step + VLead);
            if (packet < 32 && packet % 8 < 2) {
                const int k = packet / 16, n = (packet / 8 % 2) * 2 + packet % 2;
                // Load one K32-by-N16 column fragment. Each lane still
                // holds both channel bytes for the same keys.
                const int address = UNIF(int(reinterpret_cast<uintptr_t>(shared_k) / 16)
                    + cube * 512 + k * 256 + channel / 8 + n);
                const auto* ptr = reinterpret_cast<const int*>(static_cast<uintptr_t>(address));
                const auto words = __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4_trans_b16(ptr, 128, 64, 0);
                CUTE_UNROLL
                for (int i = 0; i < 4; ++i) columns[k][n][i] = words[i];
            }
        } else if (next < 32 && next % 8 == 0) {
            const int k = next / 16, pair = (next / 8) % 2;
            const int row = (k ^ int(BalanceKV && warp >= 4)) * 32;
            VLoad::copy(lower[k][pair], shared_k, row, channel + pair * 16, cube);
            VLoad::copy(upper[k][pair], shared_k, row + 16, channel + pair * 16, cube);
        }
        if (next >= 0 && next < 32 && next % 16 < 8 && next % 2 == 0) {
            const int k = next / 16, m = (next % 8) / 2;
            if constexpr (PLayout == ProbabilityLayout::Matrix) {
                const int base = UNIF(int(reinterpret_cast<uintptr_t>(shared_p) / 16));
                PPU_LDM(reinterpret_cast<uint32_t*>(&rP(0, m, k)), base + m * 64 + k * 2, 1, 32);
            } else if constexpr (PLayout == ProbabilityLayout::Split) {
                auto* packet = reinterpret_cast<uint2*>(&rP(0, m, k));
                const auto* plane = reinterpret_cast<const uint2*>(shared_p) + (m * 2 + k) * 64 + lane;
                packet[0] = plane[0];
                packet[1] = plane[32];
            } else {
                *reinterpret_cast<uint4*>(&rP(0, m, k)) =
                    reinterpret_cast<const uint4*>(shared_p)[(m * 2 + k) * 32 + lane];
            }
        }
        if (step >= 0) {
            const int packet = scheduled_packet(step);
            const int k = packet / 16, m = (packet % 8) / 2, n = ((packet / 8) % 2) * 2 + packet % 2;
            if (m == 0) {
                const uint32_t* lo;
                const uint32_t* hi;
                if constexpr (LoadColumns) {
                    lo = columns[k][n];
                    hi = lo + 2;
                } else {
                    lo = lower[k][n / 2] + (n % 2) * 2;
                    hi = upper[k][n / 2] + (n % 2) * 2;
                }
                auto* v = reinterpret_cast<uint32_t*>(&rV(0, n, k));
                v[0] = __byte_perm(lo[0], lo[1], 0x6420);
                v[1] = __byte_perm(hi[0], hi[1], 0x6420);
                v[2] = __byte_perm(lo[0], lo[1], 0x7531);
                v[3] = __byte_perm(hi[0], hi[1], 0x7531);
            }
            if constexpr (std::is_same_v<typename Output::value_type, uint32_t>)
                verify_mma_half(rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
            else
                cute::gemm(mpv, rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
            if constexpr (!std::is_same_v<PVEnd, decltype(nullptr)>) {
                // The last V load has completed at packet 24. The
                // remaining packets use only register operands.
                if (step == 24) end();
            }
        }
    }
}

// Each warp consumes four P packets and accumulates 32 output channels.
template<bool WiderCube = false, bool MatrixP = false, class Mma, class Output>
__device__ __forceinline__ void accumulate_pv_sixteen_warps(
    E4M3* kv, const E4M3* shared_p, Mma mma, Output& acc) {
    const int warp = UNIF(threadIdx.x / 32), lane = threadIdx.x & 31;
    constexpr int Steps = 16, PLead = 3, VLead = 5;
    constexpr int CubeWords = WiderCube ? 64 : 32;
    using Load = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, 128, CubeWords, true, true, 256 / CubeWords>;
    const int cube = WiderCube ? warp / 4 : warp / 2;
    const int channel = (warp & (WiderCube ? 3 : 1)) * 16;
    const int base = UNIF(int(reinterpret_cast<uintptr_t>(shared_p) / 16));
    uint32_t lower[4][4], upper[4][4];
    auto probability = make_tensor<E4M3>(Shape<_16, _16>{});
    auto left = make_tensor<E4M3>(Shape<_16>{});
    auto right = make_tensor<E4M3>(Shape<_16>{});
    // Prefetch each probability and value packet ahead of its first MMA.
    // Each output fragment still accumulates the four K panels in order.
    CUTE_UNROLL
    for (int step = -VLead; step < Steps; ++step) {
        const int p_next = step + PLead;
        if (p_next >= 0 && p_next < Steps) {
            const int m = p_next % 4, k = p_next / 4;
            if constexpr (MatrixP) {
                PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, false>{}(
                    reinterpret_cast<int*>(&probability(0, p_next)), base + m * 128 + k * 2, 1, 64, 0);
            } else {
                *reinterpret_cast<uint4*>(&probability(0, p_next)) =
                    reinterpret_cast<const uint4*>(shared_p)[(m * 4 + k) * 32 + lane];
            }
        }
        const int v_next = step + VLead;
        if (v_next >= 0 && v_next < Steps && v_next % 4 == 0) {
            const int k = v_next / 4;
            Load::copy(lower[k], kv, k * 32, channel, cube);
            Load::copy(upper[k], kv, k * 32 + 16, channel, cube);
        }
        if (step >= 0) {
            const int m = step % 4, k = step / 4;
            if (m == 0) {
                const auto* lo = lower[k];
                const auto* hi = upper[k];
                auto* a = reinterpret_cast<uint32_t*>(&left(0));
                auto* b = reinterpret_cast<uint32_t*>(&right(0));
                a[0] = __byte_perm(lo[0], lo[1], 0x6420);
                a[1] = __byte_perm(hi[0], hi[1], 0x6420);
                a[2] = __byte_perm(lo[0], lo[1], 0x7531);
                a[3] = __byte_perm(hi[0], hi[1], 0x7531);
                b[0] = __byte_perm(lo[2], lo[3], 0x6420);
                b[1] = __byte_perm(hi[2], hi[3], 0x6420);
                b[2] = __byte_perm(lo[2], lo[3], 0x7531);
                b[3] = __byte_perm(hi[2], hi[3], 0x7531);
            }
            cute::gemm(mma, probability(_, step), left, acc(_, m, 0));
            cute::gemm(mma, probability(_, step), right, acc(_, m, 1));
        }
    }
}

template<int Heads, int LogicalHeads = Heads, bool StoreBF16 = false, class Output, class Stage>
__device__ __forceinline__ void normalize_direct_pv(
    const Output& output, Stage& stage, const float (&row_scales)[Heads / 8], int lane, int warp) {
    CUTE_UNROLL
    for (int n = 0; n < 4; ++n) {
        const int dim = warp * 64 + n * 16 + (lane & 3) * 4;
        CUTE_UNROLL
        for (int m = 0; m < Heads / 16; ++m) {
            CUTE_UNROLL
            for (int half = 0; half < 2; ++half) {
                if (16 * m + 8 * half >= LogicalHeads) continue;
                const int head = 16 * m + lane / 4 + 8 * half;
                const float scale = row_scales[m * 2 + half];
                const int j = 2 * half;
                if constexpr (StoreBF16) {
                    *reinterpret_cast<uint2*>(&stage(head, dim)) = make_uint2(
                        pack_bf16_pair(make_float2(output(j, m, n) * scale, output(j + 4, m, n) * scale)),
                        pack_bf16_pair(make_float2(output(j + 1, m, n) * scale, output(j + 5, m, n) * scale)));
                } else {
                    *reinterpret_cast<float4*>(&stage(head, dim)) = make_float4(
                        output(j, m, n) * scale, output(j + 4, m, n) * scale,
                        output(j + 1, m, n) * scale, output(j + 5, m, n) * scale);
                }
            }
        }
    }
}


// The PV fragment owns contiguous four-channel pieces. Keep them in registers
// through normalization and inverse RoPE. Eight warps contribute to each
// scale for the following WO-A contraction (eight heads by 512 channels).
template<int Groups = 8, bool InverseRope = true, bool WidePV = false, class Output, int ScaleCount>
__device__ __forceinline__ void store_channelwise_fragment(
    const Params& p, int token, int head_group, Output& acc, const float (&rs)[ScaleCount],
    char* scratch, int warp, int lane) {
    static_assert(Groups <= ScaleCount);
    auto* partial = reinterpret_cast<float*>(scratch);
    auto* inverses = partial + 8 * Groups;
    const int tid = warp * 32 + lane;
    const auto* rope = InverseRope ? p.cos_sin_cache + int64_t(p.token_positions[token]) * 64 : nullptr;
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        float maximum = 0.f;
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
            float2 a{acc(j, m, n) * rs[g], acc(j + 4, m, n) * rs[g]};
            float2 b{acc(j + 1, m, n) * rs[g], acc(j + 5, m, n) * rs[g]};
            if (InverseRope && warp == 7) {
                const int pair = n * 8 + (lane & 3) * 2;
                a = rotate(a, rope[pair], -rope[32 + pair]);
                b = rotate(b, rope[pair + 1], -rope[33 + pair]);
            }
            acc(j, m, n) = a.x;
            acc(j + 4, m, n) = a.y;
            acc(j + 1, m, n) = b.x;
            acc(j + 5, m, n) = b.y;
            const float absolute = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                                         fmaxf(fabsf(b.x), fabsf(b.y)));
            maximum = fmaxf(maximum, absolute);
        }
        // Nonnegative FP32 values have the same ordering as unsigned bits.
        maximum = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(maximum)));
        if (lane == 0) partial[g * 8 + warp] = maximum;
    }
    __syncthreads();
    const int64_t group_base = int64_t(token) * p.n_wv_group + head_group * Groups;
    if (tid < (Groups == 1 ? 32 : 8 * Groups)) {
        // For H8 replicate the single reduction across a complete warp.
        float maximum = partial[Groups == 1 ? (lane & 7) : tid];
        CUTE_UNROLL
        for (int d = 4; d > 0; d /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        if ((lane & 7) == 0 && tid < 8 * Groups) {
            const float scale = fmaxf(maximum, 1e-4f) / 448.f;
            inverses[tid / 8] = 1.f / scale;
            reinterpret_cast<float*>(p.out_sf)[group_base + tid / 8] = scale;
        }
    }
    __syncthreads();
    auto* output = p.out_fp8 + group_base * 4096;
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        const float inv = inverses[g];
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
            const int dim = (WidePV ? warp * 32 + (n & 1) * 16 + (n >> 1) * 256
                                    : warp * 64 + n * 16) + (lane & 3) * 4;
            const int offset = g * 4096 + (dim / 32) * 256 + (lane / 4) * 32 + (dim & 31);
            const uint32_t low = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(acc(j, m, n) * inv, acc(j + (WidePV ? 1 : 4), m, n) * inv));
            const uint32_t high = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(acc(j + (WidePV ? 4 : 1), m, n) * inv, acc(j + 5, m, n) * inv));
            *reinterpret_cast<uint32_t*>(output + offset) = low | (high << 16);
        }
    }
}

extern "C" __device__ uint32_t __ppukernel_vmaxu2_u32(uint32_t, uint32_t);

// PV warps produce disjoint channel ranges. Stage the normalized values in
// [8-head group, D/32, head within group, D%32] order. A reading warp then
// owns the complete WO-A scale and its lanes write consecutive four-byte words.
template<bool PackedHalf = false, bool WideVerify = false, bool FoldWoaScale = false, class Output>
__device__ __forceinline__ bool store_prepared_channelwise_output(
    const Params& p, int token, int head_group, const Output& acc,
    const float (&row_scales)[8], char* scratch, int warp, int lane,
    const float* shared_scales = nullptr) {
    auto* staged = reinterpret_cast<float*>(scratch);
    const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    CUTE_UNROLL
    for (int group = 0; group < 8; ++group) {
        const int m = group / 2, j = 2 * (group & 1);
        CUTE_UNROLL
        for (int n = 0; n < (WideVerify ? 2 : 4); ++n) {
            const int dim = warp * (WideVerify ? 32 : 64) + n * 16 + (lane & 3) * 4;
            // Adjacent four-lane producers use different 64-byte halves of the bank range.
            const int offset = group * 4096 + (dim / 32) * 256 + (lane / 4) * 32 +
                               ((dim & 31) ^ ((lane & 4) << 2));
            if constexpr (PackedHalf) {
                static_assert(std::is_same_v<typename Output::value_type, uint32_t>);
                auto* raw = reinterpret_cast<uint16_t*>(scratch);
                *reinterpret_cast<uint2*>(raw + offset) = make_uint2(acc(j / 2, m, n), acc(j / 2 + 2, m, n));
            } else {
                *reinterpret_cast<float4*>(staged + offset) = make_float4(
                    acc(j, m, n) * row_scales[group], acc(j + 4, m, n) * row_scales[group],
                    acc(j + 1, m, n) * row_scales[group], acc(j + 5, m, n) * row_scales[group]);
            }
        }
    }
    __syncthreads();
    // The WO-A scale and output still belong to eight 8-head groups.
    if constexpr (WideVerify) {
        if (warp >= 8) return false;
    }

    const int64_t group = int64_t(token) * p.n_wv_group + head_group * 8 + warp;
    static_assert(!FoldWoaScale || (PackedHalf && !WideVerify));
    float4 values[FoldWoaScale ? 4 : 32];
    uint2 packed_values[FoldWoaScale ? 28 : 1];
    float maximum = 0.f;
    unsigned magnitude = 0;
    float scale0, scale1;
    if constexpr (PackedHalf) {
        scale0 = shared_scales[warp * 8 + lane / 8];
        scale1 = shared_scales[warp * 8 + lane / 8 + 4];
    }
    auto unpack_scaled = [](uint2 body, float factor) {
        const float2 a = unpack_verify_half(body.x);
        const float2 b = unpack_verify_half(body.y);
        return make_float4(a.x * factor, b.x * factor, a.y * factor, b.y * factor);
    };
    auto raw_word = [&](int step) {
        const int offset = step * 128 + (lane ^ ((lane >> 1) & 4)) * 4;
        const auto* raw = reinterpret_cast<const uint16_t*>(scratch);
        return *reinterpret_cast<const uint2*>(raw + warp * 4096 + offset);
    };
    auto read = [&](int step) {
        float4 v;
        if constexpr (PackedHalf) {
            v = unpack_scaled(raw_word(step), (step & 1) ? scale1 : scale0);
        } else {
            const int offset = step * 128 + (lane ^ ((lane >> 1) & 4)) * 4;
            v = *reinterpret_cast<const float4*>(staged + warp * 4096 + offset);
        }
        // Each pair of steps spans the eight heads of one 32-channel stripe.
        if (step >= 28) {
            const int dim = (step / 2) * 32 + ((lane * 4) & 31);
            const int pair = (dim - 448) / 2;
            const float2 a = rotate(make_float2(v.x, v.y), rope[pair], -rope[32 + pair]);
            const float2 b = rotate(make_float2(v.z, v.w), rope[pair + 1], -rope[33 + pair]);
            v = make_float4(a.x, a.y, b.x, b.y);
        }
        return v;
    };
    if constexpr (FoldWoaScale) {
        uint32_t maxima[2]{};
        CUTE_UNROLL
        for (int step = 0; step < 28; ++step) {
            const uint2 raw = raw_word(step);
            packed_values[step] = raw;
            const uint32_t magnitudes = __ppukernel_vmaxu2_u32(raw.x & 0x7fff7fffu, raw.y & 0x7fff7fffu);
            maxima[step & 1] = __ppukernel_vmaxu2_u32(maxima[step & 1], magnitudes);
        }
        const auto a = unpack_verify_half(maxima[0]);
        const auto b = unpack_verify_half(maxima[1]);
        const float hi0 = fmaxf(a.x, a.y) * fabsf(scale0);
        const float hi1 = fmaxf(b.x, b.y) * fabsf(scale1);
        magnitude = max(__float_as_uint(hi0) & 0x7fffffffu, __float_as_uint(hi1) & 0x7fffffffu);
        const uint32_t flags = __ppukernel_vmaxu2_u32(maxima[0], maxima[1]);
        if (max(flags & 0xffffu, flags >> 16) >= 0x7c00u)
            magnitude = 0x7f800000u;
    }
    constexpr int First = FoldWoaScale ? 28 : 0;
    CUTE_UNROLL
    for (int step = First; step < 32; ++step) {
        const float4 v = read(step);
        values[step - First] = v;
        if constexpr (PackedHalf) {
            const unsigned a = max(__float_as_uint(v.x) & 0x7fffffffu, __float_as_uint(v.y) & 0x7fffffffu);
            const unsigned b = max(__float_as_uint(v.z) & 0x7fffffffu, __float_as_uint(v.w) & 0x7fffffffu);
            magnitude = max(magnitude, max(a, b));
        } else {
            maximum = fmaxf(maximum, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    if constexpr (PackedHalf) {
        magnitude = __reduce_max_sync(0xffffffff, magnitude);
        maximum = __uint_as_float(min(magnitude, 0x7f800000u));
    } else {
        maximum = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(maximum)));
    }
    const float scale = fmaxf(maximum, 1e-4f) / 448.f;
    const float inverse = 1.f / scale;
    if (lane == 0) reinterpret_cast<float*>(p.out_sf)[group] = scale;

    float merged0, merged1;
    if constexpr (FoldWoaScale) {
        // A finite group maximum bounds the folded factor for any nonzero
        // half. Keep folded factors finite even for an all-zero head.
        constexpr float Largest = std::numeric_limits<float>::max();
        merged0 = fminf(scale0 * inverse, Largest);
        merged1 = fminf(scale1 * inverse, Largest);
    }
    CUTE_UNROLL
    for (int step = 0; step < 32; ++step) {
        float4 v;
        float factor = inverse;
        if constexpr (FoldWoaScale) {
            if (step < 28) {
                v = unpack_scaled(packed_values[step], (step & 1) ? merged1 : merged0);
                factor = 1.f;
            } else {
                v = values[step - First];
            }
        } else {
            v = values[step];
        }
        const uint32_t lo = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v.x * factor, v.y * factor));
        const uint32_t hi = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v.z * factor, v.w * factor));
        const int offset = step * 128 + lane * 4;
        *reinterpret_cast<uint32_t*>(p.out_fp8 + group * 4096 + offset) = lo | (hi << 16);
    }
    return __float_as_uint(scale) >= 0x7f800000u;
}

template<int Heads, int CTAThreads, bool NativePack = false, class QTile>
__device__ __forceinline__ void prepare_q_unit_compact(const Params& p, int token, int group,
                                                QTile& sq, int thread) {
    const auto* source = static_cast<const cutlass::bfloat16_t*>(p.q)
        + int64_t(token) * p.stride_q_s_q;
    const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    // Adjacent threads read adjacent dim-16 projection chunks. Keep the
    // BF16 input transactions coalesced before writing swizzled Q8.
    CUTE_UNROLL
    for (int chunk = thread; chunk < Heads * 32; chunk += CTAThreads) {
        const int head = chunk % Heads;
        const int dim = chunk / Heads * 16;
        const auto* src = source + (dim / 16) * p.h_q * 16 + (group * Heads + head) * 16;
        cute::uint128_t packed;
        if (dim < 448) {
            if constexpr (NativePack) packed = load_projected_q16(src);
            else packed = flashmla::sparse_native_fp8::load_bf16_as_fp8_16(src);
        } else {
            const cute::uint128_t lo = *reinterpret_cast<const cute::uint128_t*>(src);
            const cute::uint128_t hi = *reinterpret_cast<const cute::uint128_t*>(src + 8);
            auto* pairs = reinterpret_cast<uint16_t*>(&packed);
            CUTE_UNROLL
            for (int j = 0; j < 16; j += 2) {
                const auto* half = reinterpret_cast<const cutlass::bfloat16_t*>(j < 8 ? &lo : &hi);
                const int pair = (dim + j - 448) / 2;
                float2 x{float(half[j & 7]), float(half[(j & 7) + 1])};
                x = rotate(x, rope[pair], rope[32 + pair]);
                const __ppu_bfloat162 bf = __floats2bfloat162_rn(x.x, x.y);
                pairs[j / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                    *reinterpret_cast<const __ppu_bfloat162_raw*>(&bf));
            }
        }
        *reinterpret_cast<cute::uint128_t*>(&sq(head, dim)) = packed;
    }
}

// Q occupies the third KV stage only until every warp has retained its prefix.
template<int Prefix, class Tile>
struct SplitQueryTile {
    Tile front, tail;
    __device__ __forceinline__ E4M3& operator()(int row, int col) const {
        return col < Prefix * 32 ? front(row, col) : tail(row, col - Prefix * 32);
    }
};

// Both selected 64-key tiles fit simultaneously. Complete their QK products
// before allocating a live output accumulator, reusing the query operand.
template<class S0, class S1>
struct WindowScoreMaximum {
    const S0& first;
    const S1& second;
    __device__ __forceinline__ float operator()(int i) const {
        return fmaxf(first(i), second(i));
    }
};

template<bool HalfPV, bool SplitHeads = false, bool Bulk16 = false, int ResidentQ = 16, bool InlineRetry = false, bool ScopedTsm = false>
__device__ __forceinline__ bool verify_swa128_body(Params p, char* smem, int tok) {
    using Traits = Fp8SparsePrefillTraits<64, 256, 64>;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    constexpr bool PackedTsmPublication = ScopedTsm;
#else
    constexpr bool PackedTsmPublication = false;
#endif
    static_assert(!ScopedTsm || (HalfPV && !SplitHeads && !InlineRetry));
    auto publish_tsm = [] {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (PackedTsmPublication)
            __ppu_barrier_sync(7, Threads, 15u);
        else
#endif
            __syncthreads();
    };
    using KLayout = decltype(tile_to_shape(AtomS8{}, Shape<_64, Int<512>>{}));
    E4M3 *kv = reinterpret_cast<E4M3 *>(smem);
    // The two 64-key slots and their two 64x64 probability tiles stay live
    // until both PV products have consumed them. The WO-A store reuses the arena.
    constexpr int tile_bytes = 64 * 512;
    E4M3 *p0 = kv + 2 * tile_bytes;
    E4M3 *p1 = p0 + 4096;
    auto* masks = reinterpret_cast<uint32_t*>(p1 + 4096);
    auto* change = masks + 8;
    // Both tiles follow the sequential online maximum and probability scaling.
    float *part0 = reinterpret_cast<float *>(change + 2);
    float *part1 = part0 + 128;
    float *max0 = part1 + 128;
    float *max1 = max0 + 64;
    float *factor = max1 + 64;
    float *inverse = factor + 64;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wp = SplitHeads ? UNIF(tid >> 5) : tid >> 5;
    const int qw = (wp & 1) | ((wp & 2) << 1) | ((wp & 4) >> 1);
    const int wm = qw & 3, wn = qw >> 2, mi = lane >> 2;
    const int r0 = wm * 16 + mi, r1 = r0 + 8;
    auto sk0 = make_tensor(make_smem_ptr(kv), KLayout{});
    auto sk1 = make_tensor(make_smem_ptr(kv + tile_bytes), KLayout{});
    auto pp0 = make_tensor(make_smem_ptr(p0), typename Traits::LayoutP{});
    auto pp1 = make_tensor(make_smem_ptr(p1), typename Traits::LayoutP{});

    // Four warps copy each tile. One lane loads each row ID, then the
    // four copying lanes share it by shuffle. The QK wait publishes both
    // the KV tiles and the warp validity masks.
    constexpr int RowsPerWarp = 16, LanesPerRow = 4;
    constexpr int RowsPerPass = 32 / LanesPerRow;
    const auto* pool = static_cast<const uint8_t*>(p.kv);
    const int* index = p.indices + int64_t(tok) * p.stride_indices_s_q;
    const int length = p.topk_length ? max(0, min(128, p.topk_length[tok])) : 128;
    const int pos = wp * RowsPerWarp + lane;
    const int selected = lane < RowsPerWarp && pos < length ? index[pos] : -1;
    const bool valid = unsigned(selected) < unsigned(p.num_blocks * p.page_block_size);
    const int checked = valid ? selected : -1;
    const uint32_t bitmap = __ballot_sync(0xffffffffu, valid);
    if (lane == 0) masks[wp] = bitmap;
    bool copied_bulk = false;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    if constexpr (Bulk16) {
        const int first = __shfl_sync(0xffffffffu, checked, 0);
        const int last = __shfl_sync(0xffffffffu, checked, RowsPerWarp - 1);
        const int delta = last - first;
        if ((bitmap & 0xffffu) == 0xffffu && (delta == 15 || delta == -15)) {
            const int stride = delta > 0 ? 1 : -1;
            const bool adjacent = lane >= RowsPerWarp || checked == first + stride * lane;
            if (__all_sync(0xffffffffu, adjacent)) {
                const int start = UNIF(min(first, last));
                // All 16 physical rows are valid. An ascending bulk copy
                // covers the same selected rows for either direction.
                using Copy = cute::PPU0015_AIU_LOAD<Int<RowsPerWarp * 64 * 8>,
                                                    uint8_t, false, RowsPerWarp, 64>;
                AiuDesc descriptor;
                descriptor.init(pool, p.num_blocks * p.page_block_size, 512, 512);
                auto* target = kv + (wp / 4) * tile_bytes + (wp & 3) * RowsPerWarp * 64;
                CUTE_UNROLL
                for (int cube = 0; cube < 8; ++cube)
                    Copy::copy(target + cube * 4096, pool, descriptor, cube * 64, start);
                copied_bulk = true;
            }
        }
    }
#endif
    auto stage = make_tensor(make_smem_ptr(kv + (wp / 4) * tile_bytes), KLayout{});
    if (!copied_bulk) {
        CUTE_UNROLL
        for (int i = 0; i < RowsPerWarp; i += RowsPerPass) {
            const int subrow = i + lane / LanesPerRow;
            const int row = (wp & 3) * RowsPerWarp + subrow;
            const int id = __shfl_sync(0xffffffffu, checked, subrow);
            const auto* data = pool + (id < 0 ? 0 : int64_t(id) * 512);
            CUTE_UNROLL
            for (int j = 0; j < 32 / LanesPerRow; ++j) {
                const int dim = ((lane % LanesPerRow) + LanesPerRow * j) * 16;
                cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                    *reinterpret_cast<const cute::uint128_t*>(data + dim),
                    *reinterpret_cast<cute::uint128_t*>(&stage(row, dim)), id >= 0);
            }
        }
    }
    cute::cp_async_fence();
    typename Traits::MmaQK mma;
    auto qs = mma.get_slice(qw * 32 + lane);
    auto q = qs.partition_fragment_A(sk0);
    auto k0 = qs.partition_fragment_B(sk0), k1 = qs.partition_fragment_B(sk1);
    auto score0 = qs.partition_fragment_C(pp0), score1 = qs.partition_fragment_C(pp1);
    clear(score0);
    clear(score1);
    const auto *query =
        reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(p.q) + int64_t(tok) * p.stride_q_s_q);
    auto load_q = [&](int kk) {
        auto *frag = reinterpret_cast<uint32_t *>(&q(0, 0, kk));
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j)
            frag[j] = query[((kk * 2 + j / 2) * 64 + wm * 16 + mi + (j & 1) * 8) * 4 + (lane & 3)];
    };
    // The load addresses are uniform within a QK warp.
    const int base = UNIF(int(reinterpret_cast<uintptr_t>(kv) / 16) + wn * 64);
    auto load_k = [](auto &frag, int idx, int tile, int addr_base) {
        CUTE_UNROLL
        for (int n = 0; n < 2; ++n)
            PPU_LDM(reinterpret_cast<uint32_t *>(&frag(0, n, idx)),
                    addr_base + tile * 2048 + (idx / 2) * 256 + (idx & 1) * 2 + n * 128, 32, 1);
    };
    CUTE_UNROLL
    for (int kk = 0; kk < ResidentQ; ++kk)
        load_q(kk);
    cute::cp_async_wait<0>();
    __syncthreads();
    constexpr int KeyLead = SplitHeads ? 1 : 2;
    CUTE_UNROLL
    for (int i = 0; i < KeyLead; ++i) {
        load_k(k0, i, 0, base);
        load_k(k1, i, 1, base);
    }
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
        // Feed the rest of Q once, ahead of both K64 products.
        const int next_q = i + 3;
        if (next_q >= ResidentQ && next_q < 16) load_q(next_q);
        if (i + KeyLead < 16) {
            load_k(k0, i + KeyLead, 0, base);
            load_k(k1, i + KeyLead, 1, base);
        }
        cute::gemm(mma, q(_, _, i), k0(_, _, i), score0);
        cute::gemm(mma, q(_, _, i), k1(_, _, i), score1);
    }
    // Handle ragged lengths and invalid physical rows in either tile.
    auto apply_mask = [&](auto &scores, int tile) {
        const uint32_t lo = UNIF(masks[4 * tile] | (masks[4 * tile + 1] << 16));
        const uint32_t hi = UNIF(masks[4 * tile + 2] | (masks[4 * tile + 3] << 16));
        if ((lo & hi) != 0xffffffffu) {
            CUTE_UNROLL
            for (int e = 0; e < 16; ++e) {
                const int bit = wn * 16 + (lane & 3) * 2 + ((e >> 2) & 1) * 8 + (e & 1);
                if (!(((e < 8 ? lo : hi) >> bit) & 1))
                    scores(e) = -INFINITY;
            }
        }
    };
    apply_mask(score0, 0);
    apply_mask(score1, 1);
    if constexpr (HalfPV) {
        WindowScoreMaximum<decltype(score0), decltype(score1)> scores{score0, score1};
        flashmla_fp8_std::reduce_score_max<Traits, 64, 16>(scores, part1, lane, wn, r0, r1);
    } else {
        flashmla_fp8_std::reduce_score_max<Traits, 64, 16>(score0, part0, lane, wn, r0, r1);
        flashmla_fp8_std::reduce_score_max<Traits, 64, 16>(score1, part1, lane, wn, r0, r1);
    }
    publish_tsm();
    auto gauge = [&](int head) {
        return fmaxf(NEG_INF, ceilf(fmaxf(part1[head], part1[64 + head]) * p.sm_scale_log2)) + 2.f;
    };
    if constexpr (HalfPV) {
        // Both score tiles share their maximum. Each QK warp reads it
        // directly and reduces the two tiles' lane sums together.
        const float mx0 = gauge(r0), mx1 = gauge(r1);
        float2 left, right;
        publish_pv_fragments<Traits, 64, 16, false, true>(
            score0, p0, part0, lane, wm, wn, r0, r1, mx0, mx1, p.sm_scale_log2, &left);
        publish_pv_fragments<Traits, 64, 16, false, true>(
            score1, p1, part1, lane, wm, wn, r0, r1, mx0, mx1, p.sm_scale_log2, &right);
        float x = left.x + right.x, y = left.y + right.y;
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        y += __shfl_xor_sync(0xffffffffu, y, 1);
        y += __shfl_xor_sync(0xffffffffu, y, 2);
        if ((lane & 3) == 0) {
            part0[wn * 64 + r0] = x;
            part0[wn * 64 + r1] = y;
        }
    } else {
        if (tid < 64) {
            const float first = fmaxf(NEG_INF, ceilf(fmaxf(part0[tid], part0[64 + tid]) * p.sm_scale_log2));
            const float second = ceilf(fmaxf(part1[tid], part1[64 + tid]) * p.sm_scale_log2);
            const float second_or_first = fmaxf(first, second);
            const float sc = first == NEG_INF ? 1.f : exp2f(first - second_or_first);
            max0[tid] = first;
            max1[tid] = second_or_first;
            factor[tid] = sc;
            const auto bits = __ballot_sync(0xffffffff, sc != 1.f);
            if (!lane) change[wp] = bits;
        }
        __syncthreads();
        publish_pv_fragments<Traits, 64, 16>(score0, p0, part0, lane, wm, wn, r0, r1,
                                             max0[r0], max0[r1], p.sm_scale_log2);
        publish_pv_fragments<Traits, 64, 16>(score1, p1, part1, lane, wm, wn, r0, r1,
                                             max1[r0], max1[r1], p.sm_scale_log2);
    }
    publish_tsm();
    if (tid < 64) {
        const float first = part0[tid] + part0[64 + tid];
        const float sum = HalfPV ? first : first * factor[tid] + (part1[tid] + part1[64 + tid]);
        const float peak = HalfPV ? gauge(tid) : max1[tid];
        float den = sum;
        if (p.attn_sink)
            den += exp2f(p.attn_sink[tid] * 1.4426950408889634f - peak + LOG2_P_SCALE);
        inverse[tid] = den > 0.f && den == den ? p.kv_scale / den : 0.f;
        p.lse[int64_t(tok) * 64 + tid] = sum > 0.f ? (peak + log2f(sum / P_SCALE)) * float(M_LN2) : INFINITY;
    }
    typename Traits::MmaPV mpv;
    auto ps = mpv.get_slice(tid);
    auto rp = ps.partition_fragment_A(pp0);
    auto gout = make_tensor(make_gmem_ptr(static_cast<cutlass::bfloat16_t *>(nullptr)), Shape<_64, Int<512>>{},
                            GenRowMajor{});
    if constexpr (SplitHeads) {
        static_assert(!HalfPV);
        // The two 32-head groups share the same KV and scores. Keeping one
        // FP32 numerator live at a time allows three resident CTAs.
        auto* epilogue = reinterpret_cast<char*>(inverse + 64);
        const bool rescale = UNIF(change[0] | change[1]) != 0;
        CUTE_UNROLL
        for (int group = 0; group < 2; ++group) {
            constexpr int HalfProbabilityTile = 32 * 64;
            auto partial = make_tensor<float>(Shape<_8, _2, _4>{});
            clear(partial);
            accumulate_pv_direct<32, true>(kv, p0 + group * HalfProbabilityTile, rp, mpv, partial);
            if (rescale) {
                CUTE_UNROLL
                for (int m = 0; m < 2; ++m) {
                    const int head = group * 32 + m * 16 + mi;
                    const float f0 = factor[head], f1 = factor[head + 8];
                    CUTE_UNROLL
                    for (int n = 0; n < 4; ++n) {
                        CUTE_UNROLL
                        for (int e = 0; e < 8; ++e)
                            partial(e, m, n) *= ((e >> 1) & 1) ? f1 : f0;
                    }
                }
            }
            accumulate_pv_direct<32, true>(kv + tile_bytes, p1 + group * HalfProbabilityTile, rp, mpv, partial);
            __syncthreads();
            float row_scales[4];
            CUTE_UNROLL
            for (int g = 0; g < 4; ++g) row_scales[g] = inverse[group * 32 + g * 8 + mi];
            store_channelwise_fragment<4>(p, tok, group, partial, row_scales, epilogue, wp, lane);
            if (group == 0) __syncthreads();
        }
        return false;
    }
    auto acc = [&] {
        if constexpr (HalfPV) return make_tensor<uint32_t>(Shape<_4, _4, _4>{});
        else return ps.partition_fragment_C(gout);
    }();
    clear(acc);
    if constexpr (HalfPV) {
        accumulate_pv_64_heads<true>(kv, p0, rp, mpv, acc);
        accumulate_pv_64_heads<true>(kv + tile_bytes, p1, rp, mpv, acc);
    } else {
        accumulate_pv_direct<64, true>(kv, p0, rp, mpv, acc);
        if (UNIF(change[0] | change[1]))
            flashmla_fp8_std::rescale_output<Traits, 64>(acc, factor, mi);
        accumulate_pv_direct<64, true>(kv + tile_bytes, p1, rp, mpv, acc);
    }
    publish_tsm();
    float rs[8];
    CUTE_UNROLL
    for (int g = 0; g < 8; ++g)
        rs[g] = inverse[g * 8 + mi];
    // The packed small-window path reads inverse after its staging barrier.
    // Packed writeback overwrites the retired KV slots. Its row scales
    // are outside that range and are already visible after PV retirement.
    if constexpr (!InlineRetry && !PackedTsmPublication) __syncthreads();
    return store_prepared_channelwise_output<HalfPV>(p, tok, 0, acc, rs, smem, wp, lane, inverse);
}

__device__ __forceinline__ bool block_woa_overflow(bool overflow, char* smem) {
    // The packed SWA path leaves the end of its shared arena free.
    auto* votes = reinterpret_cast<uint32_t*>(smem + Shared - 16);
    const int tid = threadIdx.x;
    if ((tid & 31) == 0)
        reinterpret_cast<uint8_t*>(votes)[tid / 32] = overflow;
    __syncthreads();
    return UNIF(votes[0] | votes[1]) != 0;
}

template<bool HalfPV = false, bool SplitHeads = false, bool Bulk16 = false, bool InlineRetry = false, int ResidentQ = 16, bool ScopedTsm = false>
__global__ __launch_bounds__(Threads, (HalfPV && !InlineRetry) || SplitHeads ? 3 : 2) void verify_swa128(Params p) {
    extern __shared__ char smem[];
    const bool overflow = verify_swa128_body<HalfPV, SplitHeads, Bulk16, ResidentQ, InlineRetry, ScopedTsm>(p, smem, blockIdx.x);
    if constexpr (InlineRetry) {
        static_assert(HalfPV && !SplitHeads);
        if (block_woa_overflow(overflow, smem))
            verify_swa128_body<false>(p, smem, blockIdx.x);
    }
}

template<bool WiderCube = false>
__device__ __forceinline__ void load_verify_key_panels(uint32_t* first, uint32_t* second, int address) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    asm volatile(
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%8], %10,%11,%12;"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%4,%5,%6,%7}, [%9], %10,%11,%12;"
        : "=&r"(first[0]), "=&r"(first[1]), "=&r"(first[2]), "=&r"(first[3]),
          "=&r"(second[0]), "=&r"(second[1]), "=&r"(second[2]), "=&r"(second[3])
        : "l"(address), "l"(address + (WiderCube ? 256 : 128)),
          "r"(WiderCube ? 64 : 32), "r"(1), "n"(WiderCube ? 0 : 1));
#else
    constexpr int Lbo = WiderCube ? 64 : 32;
    PPU_LDM(first, address, Lbo, 1);
    PPU_LDM(second, address + (WiderCube ? 256 : 128), Lbo, 1);
#endif
}


#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
template<int Rows>
__device__ __forceinline__ void copy_snapshot_stripe(void* destination, const void* source) {
    const auto target = cute::cast_smem_ptr_to_uint(destination);
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b8"
        " [%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %7;"
        :: "r"(target), "l"(source), "r"(128), "r"(Rows), "r"(1),
           "l"(uint64_t(128)), "l"(uint64_t(128 * Rows)), "r"(0) : "memory");
}

__device__ __forceinline__ void copy_prepared_snapshot(int* destination, const int* source) {
    const int warp = UNIF(threadIdx.x / 32);
    if (warp == 0) copy_snapshot_stripe<16>(destination, source);
    if (warp == 1) copy_snapshot_stripe<4>(destination + 512, source + 512);
    if (warp == 2) copy_snapshot_stripe<1>(destination + 640, source + 640);
}

__device__ __forceinline__ void copy_query_tail(void* destination, const void* source) {
    constexpr int Width = 128, Rows = 96;
    const auto target = cute::cast_smem_ptr_to_uint(destination);
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b8"
        " [%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %7;"
        :: "r"(target), "l"(source), "r"(Width), "r"(Rows), "r"(1),
           "l"(uint64_t(Width)), "l"(uint64_t(Width * Rows)), "r"(0) : "memory");
}
#endif

template<class QFragment>
__device__ __forceinline__ void load_compact_verify_q(
    QFragment& q, const Params& p, int token, int head_tile, int head_lane, int lane, int k) {
    const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(token) * p.stride_q_s_q;
    const auto* words = reinterpret_cast<const uint32_t*>(row);
    auto* fragment = reinterpret_cast<uint32_t*>(&q(0, 0, k));
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
        const int head = head_tile * 16 + head_lane + (j & 1) * 8;
        const int slice = k * 2 + j / 2;
        fragment[j] = words[(slice * 64 + head) * 4 + (lane & 3)];
    }
}

template<bool Norm, bool FlatCache, bool Channelwise = false, bool ThreeStage = false, bool Prepared = false, bool RotatedQuery = false, bool Scheduled = false, int GuardMargin = -1, bool PrepareHere = false, bool HalfPV = false, bool CompactVerify = false, bool WideVerify = false, bool LaneSum = false, bool WideFusedKeys = false, ProbabilityLayout PLayout = ProbabilityLayout::Interleaved, bool BalanceKV = false, bool BoostInitialGauge = false, bool FoldWoaScale = false, bool PeelFirst = false, bool LargeWideKV = false, bool KnownComplete = false, bool DeepVLookahead = false, WideStageRotation StageRotation = WideStageRotation::None, int GaugeLead = 0, bool UseNativePrologue = true, bool SequentialPV = false, int ColumnVLead = 0, bool BulkQueryCopy = false, bool BulkSnapshot = false, PVWarpRotation RotatePV = PVWarpRotation::None, bool InterleaveKV = false, bool WholeGatherRow = false, int InitialKeyLead = 2, bool PrefetchResidentQuery = false, SparsePrefetch Prefetch = SparsePrefetch::None, bool AtomicClipVote = false>
__device__ __forceinline__ void mega_fp8_decode_body(Params p, int n_tiles, int* refresh_out, char* smem, int retry_token) {
    constexpr int BM = 64, DQK = 512, DenseThreads = WideVerify ? 512 : Threads, BlockN = WideVerify ? 128 : 64;
    constexpr int PackedPrefix = CompactVerify ? 10 : 16;
    constexpr bool WiderCube = WideVerify || (LaneSum && !HalfPV) || WideFusedKeys;
    static_assert(!WiderCube || (Scheduled && Prepared && RotatedQuery));
    // The one-CTA wide verify path has space for all 16 rotated Q fragments.
    constexpr int QueryPrefix = WideVerify ? 16 : ResidentQChunks;
    constexpr int LogicalHeads = 64, Prefix = ThreeStage ? (HalfPV ? PackedPrefix : QueryPrefix) : 4;
    constexpr bool RefillDuringPV = CompactVerify && (!WiderCube || LargeWideKV);
    constexpr bool TwoKVSlots = CompactVerify || WideVerify;
    constexpr int Stages = ThreeStage && !TwoKVSlots ? 3 : 2;
    static_assert(!CompactVerify || (HalfPV && Prepared && Scheduled && RotatedQuery));
    static_assert(!BalanceKV || (CompactVerify && !WiderCube));
    static_assert(!LargeWideKV || (WiderCube && CompactVerify && HalfPV && PeelFirst));
    static_assert(Prefetch == SparsePrefetch::None || (LargeWideKV && CompactVerify && !PrepareHere));
    static_assert(!KnownComplete || (WideVerify && !PrepareHere));
    static_assert(!WideVerify || (!HalfPV && Prepared && Scheduled && RotatedQuery && GuardMargin == 4));
    constexpr bool EarlyKV = Scheduled && Prepared && RotatedQuery;
    static_assert(PLayout == ProbabilityLayout::Interleaved ||
                  (GuardMargin == 4 && EarlyKV));
    static_assert(PLayout != ProbabilityLayout::Split || CompactVerify);
    static_assert(!(Prepared || RotatedQuery) || ThreeStage);
    static_assert(!ThreeStage || (Channelwise && FlatCache && !Norm));
    // The host selects this prepared schedule only for H64, SWA128 + top-512.
    constexpr int VerifyMain = 128, VerifyExtra = 512, VerifyPitch = 672;
    const int h_q = EarlyKV ? BM : p.h_q;
    const float qk_scale_log2 = p.sm_scale_log2;
    using Traits = Fp8SparsePrefillTraits<BM, DenseThreads, BlockN>;
    constexpr int BN = BlockN;
    constexpr bool SingleTile = BlockN == 128 && !WideVerify;
    constexpr bool COMPACT = Traits::Compact;
    static_assert(LogicalHeads == BM || (BM == 16 && LogicalHeads == 8),
        "supported partial head tile");
    constexpr int NTHR = Traits::Threads, QK_THREADS = Traits::QKThreads;
    using MmaQK = typename Traits::MmaQK;
    using MmaPV = typename Traits::MmaPV;
    using LayoutP8 = typename Traits::LayoutP;
    static_assert(DQK == 512 || DQK == 576, "supported q8 sparse head dims are 512 and 576");
    static constexpr int NK_QK = DQK / 32;
    static constexpr int NFrag = (BN / 16) / Traits::QKWarpN, ScoreValues = 8 * NFrag;
    static constexpr int QTILE = BM * DQK, KTILE = BN * DQK;
    using LayoutQ8 = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<DQK>>{}));
    using LayoutK8 = decltype(tile_to_shape(AtomS8{}, Shape<Int<BN>, Int<DQK>>{}));

    constexpr bool Guarded = GuardMargin >= 0;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    constexpr bool BulkQuery = BulkQueryCopy && !WideVerify;
    constexpr bool ReuseNextKVSlotForQ = PrefetchResidentQuery;
    constexpr int NativePrefix = BulkQueryCopy && WideVerify ? 8 : 0;
#else
    constexpr bool BulkQuery = false;
    constexpr bool ReuseNextKVSlotForQ = false;
    constexpr int NativePrefix = 0;
#endif
    constexpr int CompactCachedQ = 4;
    static_assert(!ReuseNextKVSlotForQ || (CompactVerify && EarlyKV && !PrepareHere && Stages == 2));
    static_assert(!BulkQuery || (EarlyKV && Prefix == 10 && !WideVerify));
    // Alternate the live operand buffers between two shared-memory group
    // offsets. The full-size output tile reuses the unshifted allocation.
    constexpr bool ShiftOperands = !ThreeStage && Channelwise && FlatCache && !Norm;
    constexpr int ShiftBytes = 2048;
    static_assert(BaseShared + BM * sizeof(float) + ValidityWords * sizeof(uint32_t) + ShiftBytes <= Shared);
    // Rotate aligned operand origins without splitting matrix loads across TSM groups.
    constexpr bool RotateWideKV = StageRotation != WideStageRotation::None;
    constexpr int WideShiftBytes = RotateWideKV ? 1024 : 0;
    // Use groups of 39 blocks for the BS256 launch on M890P.
    const unsigned phase = StageRotation == WideStageRotation::LaunchGroup ? blockIdx.x / 39 : blockIdx.x;
    const int shift = int(phase & 1) * (ShiftOperands ? ShiftBytes : WideShiftBytes);
    char* operands = smem + shift;
    auto* storage = reinterpret_cast<E4M3*>(operands);
    E4M3* pK = ThreeStage ? storage : storage + QTILE;
    E4M3* pQ = ThreeStage ? storage + 2 * KTILE : storage;
    E4M3* qTail = pK + Stages * KTILE;
    E4M3* pP = ThreeStage ? qTail + BM * (DQK - Prefix * 32) : pK + (SingleTile ? 1 : 2) * KTILE;
    int* sIdx = reinterpret_cast<int*>(pP + BM * BN);
    constexpr int PreparedCapacity = CompactVerify ? VerifyPitch : ThreeStageMaxIndices + 32;
    float* sf = reinterpret_cast<float*>(sIdx + (Prepared ? PreparedCapacity :
        ThreeStage ? ThreeStageMaxIndices : Traits::MaxTopk));
    constexpr int ScoreParts = ThreeStage ? Traits::QKWarpN : 4;
    // The final lane-sum reduction reuses the retired maxima in the wide CTA.
    static_assert(!RotateWideKV || (LargeWideKV && Guarded && LaneSum && DenseThreads == 256));
    constexpr int MaxScratchParts = RotateWideKV ? 1 : 2;
    float* sPmax = sf;
    float* sPsum = sf + (MaxScratchParts - 1) * ScoreParts * BM;
    float* sRunMax = sf + MaxScratchParts * ScoreParts * BM;
    float *sRunSum = sRunMax + BM, *sScale = sRunSum + BM;
    int *sFlag = reinterpret_cast<int *>(sScale + BM);
    constexpr int TwoSlotBytes = Stages * KTILE + BM * (DQK - Prefix * 32) + BM * BN
        + PreparedCapacity * sizeof(int) + (MaxScratchParts * ScoreParts + 3) * BM * sizeof(float)
        + sizeof(int) + DenseThreads / 32;
    constexpr int ClipSlots = (VerifyMain + VerifyExtra) / BN;
    constexpr int ClipBytes = AtomicClipVote ? ClipSlots * sizeof(unsigned) : 0;
    static_assert(!AtomicClipVote || (CompactVerify && LargeWideKV && DenseThreads == 256));
    static_assert(!CompactVerify || TwoSlotBytes + ClipBytes + WideShiftBytes <= CompactVerifyShared);
    auto* tile_clip = reinterpret_cast<unsigned*>(sFlag + 3);
    static_assert(!WideVerify || TwoSlotBytes <= WideVerifyShared);
    constexpr int PrefixOffset = (TwoSlotBytes + 127) & ~127;
    static_assert(!NativePrefix || (WideVerify && Prepared &&
        PrefixOffset + NativePrefix * BM * 32 <= WideVerifyShared));
    E4M3* wide_query = storage + PrefixOffset;

    const int tid = threadIdx.x, lane = tid % 32;
    const int wp = WiderCube ? UNIF(tid / 32) : tid / 32;
    constexpr bool ShiftPVWarps = RotatePV != PVWarpRotation::None;
    static_assert(!ShiftPVWarps || (LargeWideKV && HalfPV && CompactVerify));
    // Stagger the V reads across resident CTAs on M890P. Each logical
    // PV warp retains its channel coordinates through the output store.
    const unsigned pv_phase = RotatePV == PVWarpRotation::LaunchGroup
        ? blockIdx.x / 39 : blockIdx.x ^ (blockIdx.x >> 5);
    const int pv_warp = ShiftPVWarps ? (wp + int(pv_phase & 3) * 2) & 7 : wp;
    // Keep head groups adjacent to reuse KV, without the grid.y size limit.
    const int head_groups = (EarlyKV || COMPACT) ? 1 : h_q / BM;
    const int q_token = retry_token < 0 ? blockIdx.x / head_groups : retry_token;
    const int head_group = blockIdx.x % head_groups;
    const int tile_count = EarlyKV ? (VerifyMain + VerifyExtra) / BN : n_tiles;
    const int topk_length = tile_count * BN;
    const int pitch = EarlyKV ? VerifyPitch : int(p.stride_indices_s_q);
    const int* snapshot = Prepared && !PrepareHere ? p.indices + int64_t(q_token) * pitch : nullptr;
    int main_tiles, valid_tiles;
    if constexpr (!Prepared) {
        const int main_length = p.topk_length ? max(0, min(p.topk, p.topk_length[q_token])) : p.topk;
        const int extra_length = p.extra_topk_length
            ? max(0, min(p.extra_topk, p.extra_topk_length[q_token])) : p.extra_topk;
        main_tiles = (main_length + BN - 1) / BN;
        valid_tiles = main_tiles + (extra_length + BN - 1) / BN;
    }
    const int qk_warp = [&] {
        if constexpr (WideVerify) {
            // Spread the wide QK key panels across the physical warp groups.
            // PV and the WO-A store retain their channel and head assignments.
            return ((wp & 2) >> 1) | ((wp & 8) >> 2) | ((wp & 1) << 2) | ((wp & 4) << 1);
        }
        if constexpr ((Prepared && RotatedQuery) || Scheduled)
            return (wp & 1) | ((wp & 2) << 1) | ((wp & 4) >> 1);
        return wp;
    }();
    const int wm = qk_warp % 4, wn = qk_warp / 4, mi = lane / 4;
    const int r0 = wm * 16 + mi, r1 = r0 + 8;
    Tensor sQt = make_tensor(make_smem_ptr(pQ), LayoutQ8{});
    Tensor sKt0 = make_tensor(make_smem_ptr(pK), LayoutK8{});
    Tensor sPt = make_tensor(make_smem_ptr(pP), LayoutP8{});
    float* qscale = reinterpret_cast<float*>(operands + BaseShared);
    uint32_t* validity = ThreeStage ? reinterpret_cast<uint32_t*>(sFlag + 1)
                                    : reinterpret_cast<uint32_t*>(qscale + BM);
    if constexpr (PrepareHere) {
        static_assert(EarlyKV && Guarded);
        validity = reinterpret_cast<uint32_t*>(sIdx + topk_length);
        prepare_indices<true, DenseThreads>(p, q_token, sIdx, topk_length, tid, validity);
        __syncthreads();
        publish_sparse_rows<true, DenseThreads>(p, topk_length, pitch, refresh_out, sIdx, validity,
                                  q_token, tid, sIdx + pitch - 1);
        __syncthreads();
    } else if constexpr (Prepared) {
        // The prepared path receives its snapshot in the index pointer and
        // its pitch in stride_indices_s_q; the original lists were consumed
        // by the producer. Start DMA before BF16-to-FP8 Q packing.
        static_assert(PreparedCapacity >= VerifyPitch);
        bool bulk = false;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (BulkSnapshot) {
            static_assert(EarlyKV && VerifyPitch * sizeof(int) == 21 * 128);
            bulk = (cute::cast_smem_ptr_to_uint(sIdx) & 127) == 0;
            if (bulk) {
                if constexpr (WideVerify) {
                    if (tid < 32) copy_snapshot_stripe<KnownComplete ? 20 : 21>(sIdx, snapshot);
                } else {
                    copy_prepared_snapshot(sIdx, snapshot);
                }
            }
        }
#endif
        if (!bulk) {
            for (int i = tid; i < pitch / 4; i += DenseThreads)
                PPU_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
                    reinterpret_cast<const cute::uint128_t*>(snapshot)[i],
                    reinterpret_cast<cute::uint128_t*>(sIdx)[i]);
        }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (NativePrefix) {
            const int stripe = wp - 1;
            if (unsigned(stripe) < unsigned(NativePrefix / 4)) {
                constexpr int Bytes = 4 * BM * 32;
                const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
                copy_snapshot_stripe<Bytes / 128>(wide_query + stripe * Bytes, row + stripe * Bytes);
            }
        }
#endif
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (ReuseNextKVSlotForQ) {
            if (wp == 3) {
                // The second KV slot is idle while the first tile is gathered.
                const auto* q = static_cast<const uint8_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
                copy_snapshot_stripe<CompactCachedQ * BM * 32 / 128>(pK + KTILE, q);
            }
        }
#endif
        cute::cp_async_fence();
        validity = reinterpret_cast<uint32_t*>(sIdx + topk_length);
    }
    if constexpr (ThreeStage) {
        Tensor tail = make_tensor(make_smem_ptr(qTail), LayoutQ8{});
        SplitQueryTile<Prefix, decltype(sQt)> query{sQt, tail};
        if constexpr (RotatedQuery && !WideVerify) {
            // Input order is [dimension / 16, head, dimension % 16].
            const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
            if constexpr (BulkQuery) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
                if (wp == 0) copy_query_tail(qTail, row + Prefix * 2 * BM * 16);
#endif
            } else {
                CUTE_UNROLL
                for (int chunk = Prefix * 2 * BM + tid; chunk < BM * DQK / 16; chunk += DenseThreads) {
                    PPU_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
                        reinterpret_cast<const cute::uint128_t*>(row)[chunk],
                        *reinterpret_cast<cute::uint128_t*>(&query(chunk % BM, (chunk / BM) * 16)));
                }
            }
            cute::cp_async_fence();
        } else if constexpr (!RotatedQuery) {
            prepare_q_unit_compact<BM, Threads, true>(p, q_token, head_group, query, tid);
        }
    } else {
        prepare_q<Norm>(p, q_token, head_group, sQt, qscale, tid);
    }
    if constexpr (!Prepared) {
        if constexpr (Channelwise) prepare_indices<FlatCache>(p, q_token, sIdx, topk_length, tid, validity);
        else prepare_indices(p, q_token, sIdx, topk_length, tid);
    }

    MmaQK mqk;
    auto tqk = mqk.get_slice((qk_warp * 32 + lane) % QK_THREADS);
    MmaPV mpv;
    auto tpv = mpv.get_slice(tid);
    Tensor gOt = make_tensor(make_gmem_ptr(static_cast<cutlass::bfloat16_t*>(nullptr)), Shape<Int<BM>, Int<DV>>{}, GenRowMajor{});
    auto acc_o = [&] {
        if constexpr (HalfPV) return make_tensor<uint32_t>(Shape<_4, _4, _4>{});
        else return tpv.partition_fragment_C(gOt);
    }();
    clear(acc_o);

    // tile_to_shape(8x64 atom, (rows, cols)) puts cube (r/8, c/64) at
    //   ((c/64)*(rows/8) + r/8)*512 + (r%8)*64 + (c%64)
    // and for a 16-aligned row r%8 == 0, so the swizzle XOR key is 0.
    const int qk_lbo_a = 1, qk_sbo_a = 32;
    const int qk_lbo_b = 32, qk_sbo_b = 1;
    // Tile addresses are uniform within each warp; keep them in scalar registers.
    const int qtsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pQ) / 16) + wm * 64);
    const int ktsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pK) / 16) + wn * 64);
    const int ptsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pP) / 16));
    const int kstage = KTILE / 16;
    const int tail_tsm = UNIF(int(reinterpret_cast<uintptr_t>(qTail) / 16) + wm * 64);

    Tensor rQ = tqk.partition_fragment_A(sQt);
    Tensor rK = tqk.partition_fragment_B(sKt0);
    Tensor rP = tpv.partition_fragment_A(sPt);

    const int main_padded_tiles = EarlyKV ? VerifyMain / BN : (p.topk + BN - 1) / BN;
    int active_tiles;
    auto read_tile_counts = [&](const int* row) {
        if constexpr (KnownComplete) {
            main_tiles = VerifyMain / BN;
            valid_tiles = (VerifyMain + VerifyExtra) / BN;
        } else if constexpr (Prepared) {
            const auto* count = row + pitch - 1;
            const unsigned descriptor = UNIF(static_cast<unsigned>(EarlyKV && !PrepareHere ? __ldg(count) : *count));
            constexpr int PackedTiles = BN / 64;
            const auto tile_count_for = [](unsigned tiles) { return int((tiles + PackedTiles - 1) / PackedTiles); };
            main_tiles = min(tile_count_for(descriptor & 255), main_padded_tiles);
            valid_tiles = main_tiles + min(tile_count_for((descriptor >> 8) & 255), tile_count - main_padded_tiles);
        }
        active_tiles = max(1, valid_tiles);
    };
    auto source_tile = [&](int tile) {
        return valid_tiles == 0 ? 0
            : tile < main_tiles ? tile : main_padded_tiles + tile - main_tiles;
    };
    auto prefetch_sparse_tile = [&](int t) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (Prefetch != SparsePrefetch::None) {
            if (t < active_tiles && tid < BN) {
                const int tile = source_tile(t);
                if (tile >= main_padded_tiles) {
                    const int row = __ldg(snapshot + tile * BN + tid);
                    if (unsigned(row) < unsigned(p.extra_num_blocks * p.extra_page_block_size)) {
                        auto* address = const_cast<uint8_t*>(static_cast<const uint8_t*>(p.extra_kv)) +
                            int64_t(row) * DQK;
                        __ppu_prefetch_KVDx4(address);
                    }
                }
            }
        }
#endif
    };
    auto issue_K = [&](int t) {
        auto* kv = pK + (t % Stages) * KTILE;
        auto stage = [&] {
            if constexpr (BalanceKV) return VerifyKVBalanced{kv};
            else if constexpr (WiderCube) return VerifyKV128<BN>{kv};
            else return make_tensor(make_smem_ptr(kv), LayoutK8{});
        }();
        const int tile = source_tile(t);
        if constexpr (Channelwise && FlatCache) {
            // Lists start at separate tile boundaries. Every row in the tile
            // belongs to the same pool, even when some indices are invalid.
            const auto* base = static_cast<const uint8_t*>(
                p.extra_kv && tile >= main_padded_tiles ? p.extra_kv : p.kv);
            if constexpr (Prepared) {
                const int rows = tile < main_padded_tiles ? p.s_kv : p.extra_num_blocks * p.extra_page_block_size;
                const int* checked = EarlyKV && !PrepareHere && t == 0 ? snapshot : sIdx;
                issue_k<true, true, true, BN, DenseThreads, CompactVerify || InterleaveKV, WholeGatherRow>(
                    p, stage, checked + tile * BN, tid, base, rows);
            } else {
                issue_k<true, true>(p, stage, sIdx + tile * BN, tid, base);
            }
        } else {
            issue_k<FlatCache>(p, stage, sIdx + tile * BN, tid);
        }
    };
    auto issue_prologue_K = [&](int t) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (UseNativePrologue && ((BalanceKV && PeelFirst) || LargeWideKV)) {
            constexpr int CubeWidth = LargeWideKV ? 128 : 64;
            const int tile = source_tile(t);
            if (tile < main_padded_tiles && (reinterpret_cast<uintptr_t>(p.kv) & (CubeWidth - 1)) == 0) {
                const int* ids = (t == 0 ? snapshot : sIdx) + tile * BN;
                const int low = ids[lane], high = ids[lane + 32];
                const int first = __shfl_sync(0xffffffffu, low, 0);
                const int last = __shfl_sync(0xffffffffu, high, 31);
                const bool descending = last < first;
                const unsigned first_row = unsigned(first);
                const unsigned step = descending ? -1u : 1u;
                const bool contiguous = unsigned(low) < unsigned(p.s_kv) &&
                    unsigned(high) < unsigned(p.s_kv) && unsigned(low) == first_row + step * lane &&
                    unsigned(high) == first_row + step * (lane + 32);
                if (__all_sync(0xffffffffu, contiguous)) {
                    // Keep the K32 products in the original order. Each
                    // bulk copy reads the rows of one K32 in ascending order.
                    const int cube = UNIF(tid / 32);
                    const int lo = UNIF(min(first,last)), hi = lo + 32;
                    const auto* pool = static_cast<const uint8_t*>(p.kv);
                    if (cube < 512 / CubeWidth) {
                        AiuDesc desc;
                        desc.init(pool, p.s_kv, 512, 512);
                        auto* target = pK + t * KTILE + cube * 64 * CubeWidth;
                        const bool front = descending != (BalanceKV && cube >= 4);
                        using Copy = cute::PPU0015_AIU_LOAD<Int<32 * CubeWidth * 8>, uint8_t,
                            false, 32, CubeWidth>;
                        Copy::copy(target, pool, desc, cube * CubeWidth, front ? hi : lo);
                        Copy::copy(target + 32 * CubeWidth, pool, desc, cube * CubeWidth, front ? lo : hi);
                    }
                    return;
                }
            }
        }
#endif
        issue_K(t);
    };
    if constexpr (EarlyKV) {
        // Start the first gather directly from the checked row IDs. Its
        // transfer can overlap the register loads for the rotated Q prefix.
        read_tile_counts(PrepareHere ? sIdx : snapshot);
        if constexpr (Prefetch == SparsePrefetch::BeforeSwa)
            prefetch_sparse_tile(2);
        issue_prologue_K(0);
        cute::cp_async_fence();
    }
    // Keep four Q fragments resident with the lane-local denominator.
    // Prefetch the rest of the register prefix ahead of the K32 products.
    if constexpr (RotatedQuery) {
        if constexpr (CompactVerify && !ReuseNextKVSlotForQ) {
            CUTE_UNROLL
            for (int k = 0; k < CompactCachedQ; ++k)
                load_compact_verify_q(rQ, p, q_token, wm, mi, lane, k);
        } else if constexpr (!CompactVerify) {
            // Neighboring lanes read adjacent words of one projected 16-channel
            // slice. Each QK warp keeps its reusable K32 prefix in A registers
            // while the query tail and checked row IDs are copied into shared memory.
            const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
            const auto* words = reinterpret_cast<const uint32_t*>(row);
            CUTE_UNROLL
            for (int k = NativePrefix; k < Prefix; ++k) {
                auto* fragment = reinterpret_cast<uint32_t*>(&rQ(0, 0, k));
                CUTE_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const int head = wm * 16 + mi + (j & 1) * 8;
                    const int slice = k * 2 + j / 2;
                    fragment[j] = words[(slice * BM + head) * 4 + (lane & 3)];
                }
            }
        }
    }
    if constexpr (AtomicClipVote) {
        // Each tile starts clear and only warps observing clipping write it.
        if (tid < ClipSlots) tile_clip[tid] = 0;
    }
    if (tid < BM) {
        sRunMax[tid] = NEG_INF;
        sRunSum[tid] = 0.f;
    }
    if constexpr (EarlyKV) {
        // The earlier row and Q-tail copies must finish before priming tile 1.
        cute::cp_async_wait<1>();
    } else if constexpr (Prepared || RotatedQuery) {
        cute::cp_async_wait<0>();
    }
    __syncthreads();
    if constexpr (!EarlyKV) read_tile_counts(sIdx);
    // PV reads the same swizzled KV stage as QK for both head tiles.
    const int vrow = (lane & 3) * 4 + ((lane >> 2) & 3);
    const int vcol = wp * 16 + (lane >> 4) * 4;
    const int voff = (int)(reinterpret_cast<const uint8_t *>(&sKt0(vrow, vcol)) -
                           reinterpret_cast<const uint8_t *>(pK));
    if constexpr (ReuseNextKVSlotForQ) {
        CUTE_UNROLL
        for (int k = 0; k < CompactCachedQ; ++k) {
            const int slice = k * 2 + lane / 16;
            const int head = wm * 16 + lane % 16;
            const auto* from = reinterpret_cast<const cute::uint128_t*>(pK + KTILE) + slice * BM + head;
            auto* words = reinterpret_cast<uint32_t*>(&rQ(0, 0, k));
            cute::PPU_U32x4_LDSM_N::copy(*from, words[0], words[1], words[2], words[3]);
        }
        __syncthreads();
    }
    if constexpr (ThreeStage) {
        if constexpr (!EarlyKV) {
            issue_K(0);
            cute::cp_async_fence();
        }
        if (active_tiles > 1) {
            issue_prologue_K(1);
            cute::cp_async_fence();
        }
    }
    if constexpr (NativePrefix) {
        CUTE_UNROLL
        for (int k = 0; k < NativePrefix; ++k) {
            const int slice = k * 2 + lane / 16;
            const int head = wm * 16 + lane % 16;
            const auto* from = reinterpret_cast<const cute::uint128_t*>(wide_query) + slice * BM + head;
            auto* words = reinterpret_cast<uint32_t*>(&rQ(0, 0, k));
            cute::PPU_U32x4_LDSM_N::copy(*from, words[0], words[1], words[2], words[3]);
        }
    }
    if constexpr (Prefix > 0 && !RotatedQuery) {
        CUTE_UNROLL
        for (int k = 0; k < Prefix; ++k)
            PPU_LDM((uint32_t *)&rQ(0, 0, k), qtsm0 + (k >> 1) * (BM * 4) + (k & 1) * 2, qk_lbo_a,
                qk_sbo_a);
    }
    if constexpr (!ThreeStage) flashmla_fp8_std::prime_kv_pipeline(issue_K);

    uint32_t full_tiles = 0;
    if constexpr (WideVerify && !KnownComplete) {
        const auto* mask = PrepareHere ? validity : reinterpret_cast<const uint32_t*>(snapshot + topk_length);
        const unsigned descriptor = PrepareHere ? static_cast<unsigned>(sIdx[pitch - 1]) :
            __ldg(reinterpret_cast<const unsigned*>(snapshot + pitch - 1));
        bool full = false;
        if (lane < tile_count) {
            if (descriptor >> 31) {
                full = ((descriptor >> (16 + 2 * lane)) & 3u) == 3u;
            } else {
                const auto* start = mask + lane * 4;
                full = (__ldg(start) & __ldg(start + 1) & __ldg(start + 2) & __ldg(start + 3)) == 0xffffffffu;
            }
        }
        full_tiles = __ballot_sync(0xffffffffu, full);
    } else if constexpr (EarlyKV && !KnownComplete) {
        // Each lane examines one tile. Partial tiles continue to mask each
        // score against the two words copied from this same snapshot.
        const unsigned descriptor = PrepareHere ? static_cast<unsigned>(sIdx[pitch - 1]) :
            Guarded ? __ldg(reinterpret_cast<const unsigned*>(snapshot + pitch - 1)) : 0;
        if (PrepareHere || (Guarded && (descriptor >> 31))) {
            full_tiles = (descriptor >> 16) & 0x3ffu;
        } else {
            const auto* masks = reinterpret_cast<const uint32_t*>(snapshot + topk_length);
            const uint32_t lo = lane < tile_count ? __ldg(masks + 2 * lane) : 0;
            const uint32_t hi = lane < tile_count ? __ldg(masks + 2 * lane + 1) : 0;
            full_tiles = __ballot_sync(0xffffffffu, (lo & hi) == 0xffffffffu);
        }
    }
    constexpr int Dynamic = 0, Interior = 1, Final = 2, Initial = 3;
    float owner_sum = 0.f;
    float2 denominator = make_float2(0.f, 0.f);
    auto visit_tile = [&](int t, auto position) {
        constexpr int phase = decltype(position)::value;
        const bool has_next = phase == Interior || phase == Initial ||
                              (phase == Dynamic && t + 1 < active_tiles);

        if constexpr (RefillDuringPV) {
            // Previous tiles publish KV readiness during their last
            // PV packets. The first tile waits for the prologue.
            if (phase == Initial || t == 0) {
                if (has_next) cute::cp_async_wait<1>();
                else cute::cp_async_wait<0>();
                __syncthreads();
            }
        } else if constexpr (TwoKVSlots) {
            // The prologue fills both slots. Refill the retired slot once
            // the current tile has landed and all previous readers finish.
            if (has_next && t == 0) cute::cp_async_wait<1>();
            else cute::cp_async_wait<0>();
            __syncthreads();
            if (has_next && t > 0) {
                issue_K(t + 1);
                cute::cp_async_fence();
            }
        } else if constexpr (ThreeStage) {
            if (has_next) cute::cp_async_wait<1>();
            else cute::cp_async_wait<0>();
            // Retire every Q-prefix or V reader before reusing its KV stage.
            __syncthreads();
            if (phase != Final && t + 2 < active_tiles) {
                issue_K(t + 2);
                cute::cp_async_fence();
            }
        } else {
            flashmla_fp8_std::prefetch_next_kv(issue_K, t, active_tiles);
        }

        if constexpr (Prefetch == SparsePrefetch::DuringSwa) {
            if (t == 0) {
                prefetch_sparse_tile(2);
                prefetch_sparse_tile(3);
            }
        }
        float2 gauge{};
        Tensor acc_s = tqk.partition_fragment_C(sPt);
        clear(acc_s);
        if (tid < QK_THREADS) {
// Streamed QK: only a small window of Q/K fragments is live at once, so the
// per-thread register footprint drops far enough to run 2 CTAs/CU.
            const int local_q = qtsm0;
            const int local_k = ktsm0 + (t % Stages) * kstage;
#define QADDR(kk) (local_q + ((kk) >> 1) * (BM * 4) + ((kk) & 1) * 2)
#define KADDR(kk) (local_k + ((kk) >> 1) * (BN * 4) + ((kk) & 1) * 2)
            if constexpr (WideVerify) {
                static_assert(NFrag == 2);
                const int base = WiderCube
                    ? UNIF(int(reinterpret_cast<uintptr_t>(pK) / 16) + wn * 128 + (t % Stages) * kstage)
                    : UNIF(local_k);
                CUTE_UNROLL
                for (int step = -2; step < NK_QK; ++step) {
                    const int next = step + 2;
                    if (next >= Prefix && next < NK_QK) {
                        const int j = next - Prefix;
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rQ(0, 0, next)), tail_tsm + (j / 2) * 256 + (j & 1) * 2, 1, 32);
                    }
                    CUTE_UNROLL
                    for (int panel = 0; panel < NFrag; ++panel) {
                        if (next < NK_QK) {
                            auto* words = reinterpret_cast<uint32_t*>(&rK(0, panel, next));
                            if constexpr (WiderCube) {
                                const int addr = base + (next / 4) * (BN * 8) + (next % 4) * 2 + panel * Traits::QKWarpN * 128;
                                PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, false>{}(
                                    reinterpret_cast<int*>(words), addr, 64, 1, 0);
                            } else {
                                PPU_LDM(words, base + (next / 2) * (BN * 4) + (next & 1) * 2 + panel * Traits::QKWarpN * 64,
                                        32, 1);
                            }
                        }
                        if (step >= 0)
                            cute::gemm(mqk, rQ(_, 0, step), rK(_, panel, step), acc_s(_, 0, panel));
                    }
                }
            } else if constexpr (Scheduled) {
                static_assert(ThreeStage && Channelwise && FlatCache && !Norm && NFrag == 2);
                const int key_base = WiderCube
                    ? UNIF(int(reinterpret_cast<uintptr_t>(pK) / 16) + wn * 128 + (t % Stages) * kstage)
                    : UNIF(ktsm0 + (t % Stages) * kstage);
                auto load_key = [&](uint32_t* words, int k, int panel) {
                    if constexpr (WiderCube) {
                        const int addr = key_base + (k / 4) * 512 + (k % 4) * 2 + panel * 256;
                        PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, false>{}(
                            reinterpret_cast<int*>(words), addr, 64, 1, 0);
                    } else {
                        const int addr = key_base + (k / 2) * 256 + (k & 1) * 2 + panel * 128;
                        PPU_LDM(words, addr, 32, 1);
                    }
                };
                // The first tile can prime an extra K fragment before the steady pipeline.
                constexpr int KLead = CompactVerify && phase == Initial ? InitialKeyLead : 2;
                CUTE_UNROLL
                for (int step = KLead > 2 ? -KLead : -2; step < NK_QK; ++step) {
                    if constexpr (GaugeLead && phase != Initial) {
                        if (step == NK_QK - GaugeLead) {
                            // Hide the current row gauge read behind the last K32 products.
                            const auto* gauges = static_cast<const volatile float*>(sRunMax);
                            gauge = make_float2(gauges[r0], gauges[r1]);
                        }
                    }
                    const int next = step + 2;
                    if constexpr (!CompactVerify) {
                        if (next < NK_QK)
                            load_key(reinterpret_cast<uint32_t*>(&rK(0, 0, next)), next, 0);
                    }
                    if (step >= 0)
                        cute::gemm(mqk, rQ(_, 0, step), rK(_, 0, step), acc_s(_, 0, 0));
                    if constexpr (CompactVerify) {
                        const int k = step + 3;
                        if (k >= CompactCachedQ && k < Prefix)
                            load_compact_verify_q(rQ, p, q_token, wm, mi, lane, k);
                    }
                    if (next >= Prefix && next < NK_QK) {
                        const int j = next - Prefix;
                        auto* words = reinterpret_cast<uint32_t*>(&rQ(0, 0, next));
                        if constexpr (BulkQuery) {
                            const int slice = j * 2 + lane / 16;
                            const int head = wm * 16 + lane % 16;
                            const auto* source = reinterpret_cast<const cute::uint128_t*>(qTail) + slice * BM + head;
                            cute::PPU_U32x4_LDSM_N::copy(*source, words[0], words[1], words[2], words[3]);
                        } else {
                            PPU_LDM(words, tail_tsm + (j / 2) * 256 + (j & 1) * 2, 1, 32);
                        }
                    }
                    const int next_key = step + KLead;
                    if (next_key >= 0 && next_key < NK_QK) {
                        if constexpr (CompactVerify) {
                            // Issue both loads after the preceding Q fragment.
                            if constexpr (WiderCube) {
                                if constexpr (PrefetchResidentQuery && UseNativePrologue && phase == Initial) {
                                    const int addr = UNIF(key_base + (next_key / 4) * 512 + (next_key % 4) * 2);
                                    load_verify_key_panels<true>(
                                        reinterpret_cast<uint32_t*>(&rK(0, 0, next_key)),
                                        reinterpret_cast<uint32_t*>(&rK(0, 1, next_key)), addr);
                                } else {
                                    load_key(reinterpret_cast<uint32_t*>(&rK(0, 0, next_key)), next_key, 0);
                                    load_key(reinterpret_cast<uint32_t*>(&rK(0, 1, next_key)), next_key, 1);
                                }
                            } else {
                                const int addr = UNIF(local_k) + (next_key / 2) * 256 + (next_key & 1) * 2;
                                const int first = BalanceKV && next_key >= NK_QK / 2 ? 1 : 0;
                                load_verify_key_panels(reinterpret_cast<uint32_t*>(&rK(0, first, next_key)),
                                                       reinterpret_cast<uint32_t*>(&rK(0, 1 - first, next_key)), addr);
                            }
                        } else {
                            load_key(reinterpret_cast<uint32_t*>(&rK(0, 1, next_key)), next_key, 1);
                        }
                    }
                    if (step >= 0)
                        cute::gemm(mqk, rQ(_, 0, step), rK(_, 1, step), acc_s(_, 0, 1));
                }
            } else if constexpr (Prefix > 0) {
                auto load = [&](int k) {
                    if (k >= Prefix) {
                        const int j = k - Prefix;
                        const int addr = ThreeStage ? tail_tsm + (j >> 1) * (BM * 4) + (j & 1) * 2 : QADDR(k);
                        PPU_LDM((uint32_t *)&rQ(0, 0, k), addr, qk_lbo_a, qk_sbo_a);
                    }
                    CUTE_UNROLL
                    for (int n = 0; n < NFrag; ++n)
                        PPU_LDM((uint32_t *)&rK(0, n, k), KADDR(k) + n * Traits::QKWarpN * 64,
                            qk_lbo_b, qk_sbo_b);
                };
                load(0);
                load(1);
                CUTE_UNROLL
                for (int k = 0; k < NK_QK; ++k) {
                    if (k + 2 < NK_QK)
                        load(k + 2);
                    cute::gemm(mqk, rQ(_, _, k), rK(_, _, k), acc_s);
                }
            } else {
                auto load = [&](int k) {
                    PPU_LDM((uint32_t *)&rQ(0, 0, k), QADDR(k), qk_lbo_a, qk_sbo_a);
                    CUTE_UNROLL
                    for (int n = 0; n < NFrag; ++n)
                        PPU_LDM((uint32_t *)&rK(0, n, k), KADDR(k) + n * Traits::QKWarpN * 64,
                            qk_lbo_b, qk_sbo_b);
                };
                load(0);
                load(1);
                load(2);
                CUTE_UNROLL
                for (int k = 0; k + 2 < NK_QK; k += 3) {
                    if (k + 3 < NK_QK)
                        load(k + 3);
                    if (k + 4 < NK_QK)
                        load(k + 4);
                    if (k + 5 < NK_QK)
                        load(k + 5);
                    cute::gemm(mqk, rQ(_, _, k), rK(_, _, k), acc_s);
                    cute::gemm(mqk, rQ(_, _, k + 1), rK(_, _, k + 1), acc_s);
                    cute::gemm(mqk, rQ(_, _, k + 2), rK(_, _, k + 2), acc_s);
                }
                constexpr int Tail = (NK_QK / 3) * 3;
                if constexpr (NK_QK % 3 >= 1)
                    cute::gemm(mqk, rQ(_, _, Tail), rK(_, _, Tail), acc_s);
                if constexpr (NK_QK % 3 == 2)
                    cute::gemm(mqk, rQ(_, _, Tail + 1), rK(_, _, Tail + 1), acc_s);
            }

#undef QADDR
#undef KADDR
            if constexpr (WideVerify) {
                const int tile = source_tile(t);
                if (!KnownComplete && (full_tiles & (1u << tile)) == 0) {
                    CUTE_UNROLL
                    for (int e = 0; e < ScoreValues; ++e) {
                        const int word = 2 * (e / 8) + wn / 2;
                        const int col = (wn & 1) * 16 + (lane % 4) * 2 + ((e >> 2) & 1) * 8 + (e & 1);
                        if (((UNIF(validity[tile * 4 + word]) >> col) & 1u) == 0) acc_s(e) = -INFINITY;
                    }
                }
            } else if constexpr (Channelwise) {
                static_assert(BN == 64 && Traits::QKWarpN == 2);
                const int tile = source_tile(t);
                uint32_t valid_low, valid_high;
                bool partial;
                if constexpr (EarlyKV) {
                    partial = (full_tiles & (1u << tile)) == 0;
                } else {
                    valid_low = UNIF(validity[tile * 2]);
                    valid_high = UNIF(validity[tile * 2 + 1]);
                    partial = !UNIF((valid_low & valid_high) == 0xffffffffu);
                }
                if constexpr (Norm) {
                    CUTE_UNROLL
                    for (int e = 0; e < ScoreValues; ++e) {
                        const int row = wm * 16 + mi + Traits::score_row_offset(e);
                        acc_s(e) *= qscale[row];
                    }
                }
                // Full tiles need no per-score predicate. Invalid sparse slots
                // and partial tiles still follow the exact validity bitmap.
                if (partial) {
                    if constexpr (EarlyKV) {
                        valid_low = UNIF(validity[tile * 2]);
                        valid_high = UNIF(validity[tile * 2 + 1]);
                    }
                    CUTE_UNROLL
                    for (int e = 0; e < ScoreValues; ++e) {
                        const int column_in_word = wn * 16 + (lane % 4) * 2 +
                                                   ((e >> 2) & 1) * 8 + (e & 1);
                        const uint32_t bits = e < 8 ? valid_low : valid_high;
                        acc_s(e) = ((bits >> column_in_word) & 1u) ? acc_s(e) : -INFINITY;
                    }
                }
            } else {
                CUTE_UNROLL
                for (int e = 0; e < ScoreValues; ++e) {
                    const int col = wn * 16 + (e / 8) * Traits::QKWarpN * 16 + (lane % 4) * 2 +
                                    ((e >> 2) & 1) * 8 + (e & 1);
                    const bool valid = sIdx[source_tile(t) * BN + col] >= 0;
                    const int row = wm * 16 + mi + Traits::score_row_offset(e);
                    acc_s(e) *= qscale[row];
                    acc_s(e) = valid ? acc_s(e) : -INFINITY;
                }
            }
        }
        if constexpr (Guarded) {
            static_assert(EarlyKV && BM == 64 && QK_THREADS == DenseThreads && !SingleTile);
            guarded_probability_tile<Traits, BM, ScoreValues, GuardMargin, LaneSum, phase == Final, PLayout,
                                     HalfPV && WideFusedKeys && !LargeWideKV, GuardMargin == 4 &&
                                         (WideVerify || BalanceKV || BoostInitialGauge), phase == Initial,
                                     HalfPV && (BalanceKV || LargeWideKV) && PeelFirst, (GaugeLead > 0),
                                     CompactVerify && (LargeWideKV || (WideFusedKeys && LaneSum)), AtomicClipVote>(
                acc_s, acc_o, pP, sPmax, sPsum, sRunMax, owner_sum, denominator, sScale, sFlag,
                t, wm, wn, lane, r0, r1, qk_scale_log2, gauge, AtomicClipVote ? tile_clip + t : nullptr);
        } else {
            if (tid < QK_THREADS) {
                if (tid == 0)
                    *sFlag = 0;

                flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(acc_s, sPmax, lane, wn, r0, r1);
            }
            __syncthreads();
            if constexpr (!SingleTile) {
                if (tid < BM)
                    flashmla_fp8_std::update_running_max<Traits, BM>(sPmax, sRunMax, sScale, sFlag, tid, qk_scale_log2);
                __syncthreads();
            }
            if (tid < QK_THREADS) {
                float mx0, mx1;
                if constexpr (SingleTile) {
                    float m0 = fmaxf(sPmax[r0], sPmax[BM + r0]);
                    float m1 = fmaxf(sPmax[r1], sPmax[BM + r1]);
                    if constexpr (Traits::QKWarpN == 4) {
                        m0 = fmaxf(m0, fmaxf(sPmax[2 * BM + r0], sPmax[3 * BM + r0]));
                        m1 = fmaxf(m1, fmaxf(sPmax[2 * BM + r1], sPmax[3 * BM + r1]));
                    }
                    mx0 = fmaxf(NEG_INF, ceilf(m0 * qk_scale_log2));
                    mx1 = fmaxf(NEG_INF, ceilf(m1 * qk_scale_log2));
                    if (wn == 0 && (lane & 3) == 0) {
                        sRunMax[r0] = mx0;
                        sRunMax[r1] = mx1;
                    }
                } else {
                    mx0 = sRunMax[r0];
                    mx1 = sRunMax[r1];
                }
                if constexpr (Channelwise && FlatCache && !Norm) {
                    publish_pv_fragments<Traits, BM, ScoreValues>(
                        acc_s, pP, sPsum, lane, wm, wn, r0, r1, mx0, mx1, qk_scale_log2);
                } else {
                    flashmla_fp8_std::quantize_probability<Traits, BM, ScoreValues>(
                        acc_s, tqk, sPt, sPsum, lane, wn, r0, r1, mx0, mx1, qk_scale_log2);
                }
            }

            if (!SingleTile && *sFlag) {
                flashmla_fp8_std::rescale_output<Traits, BM>(acc_o, sScale, mi);
            }
            __syncthreads();

            if (tid < BM) {
                flashmla_fp8_std::update_running_sum<Traits, BM, SingleTile>(sPsum, sRunSum, sScale, tid);
            }
        }
        if (tid < BM) {
            if constexpr (Channelwise && FlatCache && !Norm) {
                if (!has_next) {
                    // Publish one normalization factor per head while the final PV runs.
                    const float sum = Guarded ? owner_sum : sRunSum[tid];
                    const float logmax = sRunMax[tid];
                    float denominator = sum;
                    if (p.attn_sink) {
                        const float sink = p.attn_sink[head_group * BM + tid] * 1.4426950408889634f;
                        denominator += exp2f(sink - logmax + LOG2_P_SCALE);
                    }
                    sRunSum[tid] = denominator > 0.f && denominator == denominator ? p.kv_scale / denominator : 0.f;
                    p.lse[int64_t(q_token) * h_q + head_group * BM + tid] = sum > 0.f
                        ? (logmax + log2f(sum / P_SCALE)) * float(M_LN2) : INFINITY;
                }
            }
        }

        // Accumulate PV directly in the running output fragment.
        // Fragment storage follows the logical PV operand shape. Actual loads
        // transpose four-byte pieces from the swizzled KV stage into that shape.
        if constexpr (Channelwise && FlatCache && !Norm) {
            if constexpr (WideVerify)
                accumulate_pv_sixteen_warps<WiderCube, PLayout == ProbabilityLayout::Matrix>(pK + (t % Stages) * KTILE, pP, mpv, acc_o);
            else if constexpr (RefillDuringPV) {
                auto retire = [&] {
                    if (has_next) {
                        cute::cp_async_wait<0>();
                        __syncthreads();
                        if (t + 2 < active_tiles) {
                            issue_K(t + 2);
                            cute::cp_async_fence();
                        }
                    }
                };
                accumulate_pv_64_heads<CompactVerify, WiderCube, PLayout, BalanceKV, DeepVLookahead, SequentialPV, ColumnVLead>(
                    pK + (t % Stages) * KTILE, pP, rP, mpv, acc_o, retire, ShiftPVWarps ? pv_warp : -1);
            } else if constexpr (Scheduled) {
                accumulate_pv_64_heads<CompactVerify || ColumnVLead != 0, WiderCube, PLayout, BalanceKV,
                                       false, false, ColumnVLead>(pK + (t % Stages) * KTILE, pP, rP, mpv, acc_o);
            } else
                accumulate_pv_direct<BM, ThreeStage>(pK + (t % Stages) * KTILE, pP, rP, mpv, acc_o);
        } else {
            flashmla_fp8_std::accumulate_pv<Traits, BM, BN>(
                tpv, rP, mpv, acc_o, pK + (t % Stages) * KTILE, ptsm0, voff);
        }

        if constexpr (!ThreeStage) flashmla_fp8_std::wait_next_kv(t, active_tiles);
    };
    if constexpr (Guarded) {
        if constexpr (PeelFirst) {
            if (active_tiles > 1) visit_tile(0, Int<Initial>{});
        }
        for (int t = PeelFirst ? 1 : 0; t + 1 < active_tiles; ++t) visit_tile(t, Int<Interior>{});
        visit_tile(active_tiles - 1, Int<Final>{});
    } else {
        for (int t = 0; t < active_tiles; ++t) visit_tile(t, Int<Dynamic>{});
    }
    // Publish the final running sum before any PV warp consumes it.
    __syncthreads();
    float rs[BM / 8];
    if constexpr (Channelwise && FlatCache && !Norm) {
        CUTE_UNROLL
        for (int j = 0; j < BM / 8; ++j) rs[j] = sRunSum[j * 8 + mi];
    } else {
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) {
            float s = sRunSum[j * 8 + mi];
            if (p.attn_sink) {
                // s is P_SCALE * sum(exp2(logit - running_max)). attn_sink is in
                // natural-log space, matching sparse_prefill_fwd's public contract.
                const float sink_log2 = p.attn_sink[head_group * BM + j * 8 + mi] * 1.4426950408889634f;
                s += exp2f(sink_log2 - sRunMax[j * 8 + mi] + LOG2_P_SCALE);
            }
            rs[j] = (s > 0.f && s == s) ? (p.kv_scale / s) : 0.f;
        }

        if (tid < BM) {
            const float sum = sRunSum[tid];
            p.lse[int64_t(q_token) * h_q + head_group * BM + tid] = sum > 0.f
                ? (sRunMax[tid] + log2f(sum / P_SCALE)) * float(M_LN2) : INFINITY;
        }
    }
    // The epilogue reuses shared memory once all row factors are in registers.
    __syncthreads();
    if constexpr (Channelwise && FlatCache && !Norm) {
        if constexpr (Prepared || Scheduled)
            store_prepared_channelwise_output<HalfPV, WideVerify, FoldWoaScale>(
                p, q_token, head_group, acc_o, rs, smem, pv_warp, lane, sRunSum);
        else
            store_channelwise_fragment(p, q_token, head_group, acc_o, rs, smem, wp, lane);
    } else {
        using OutputAtom = decltype(composition(Swizzle<2, 2, 3>{},
            Layout<Shape<_8, _16>, Stride<_16, _1>>{}));
        using OutputLayout = decltype(tile_to_shape(OutputAtom{}, Shape<_64, _512>{}));
        Tensor staged = make_tensor(make_smem_ptr(reinterpret_cast<float*>(smem)), OutputLayout{});
        Tensor cO = tpv.partition_C(staged);
        CUTE_UNROLL
        for (int e = 0; e < size(acc_o); e += 2) {
            const float factor = rs[Traits::output_row(e) >> 3];
            *reinterpret_cast<float2*>(&cO(e)) = {acc_o(e) * factor, acc_o(e + 1) * factor};
        }
        __syncthreads();
        if constexpr (Channelwise) store_channelwise_output<64>(p, q_token, head_group, staged, tid);
        else store_block32_warp_output<64>(p, q_token, head_group, staged, tid);

    }
}

template<bool Norm, bool FlatCache, bool Channelwise = false, bool ThreeStage = false, bool Prepared = false, bool RotatedQuery = false, bool Scheduled = false, int GuardMargin = -1, bool PrepareHere = false, bool HalfPV = false, bool CompactVerify = false, bool WideVerify = false, bool LaneSum = false, bool WideFusedKeys = false, ProbabilityLayout PLayout = ProbabilityLayout::Interleaved, bool BalanceKV = false, bool BoostInitialGauge = false, bool FoldWoaScale = false, bool PeelFirst = false, bool LargeWideKV = false, bool DeepVLookahead = false, WideStageRotation StageRotation = WideStageRotation::None, int GaugeLead = 0, bool UseNativePrologue = true, bool SequentialPV = false, int ColumnVLead = 0, bool BulkQueryCopy = false, bool BulkSnapshot = false, PVWarpRotation RotatePV = PVWarpRotation::None, bool InterleaveKV = false, bool WholeGatherRow = false, int InitialKeyLead = 2, bool PrefetchResidentQuery = false, SparsePrefetch Prefetch = SparsePrefetch::None, bool AtomicClipVote = false>
__global__ __launch_bounds__(WideVerify ? 512 : Threads, WideVerify ? 1 : CompactVerify ? 3 : 2)
void mega_fp8_decode_kernel(Params p, int n_tiles, int* rows) {

    extern __shared__ char smem[];
    if constexpr (WideVerify && !PrepareHere) {
        // The snapshot contains ten full K64 tiles, two from SWA.
        constexpr int Pitch = 672;
        const int* snapshot = BulkQueryCopy ? rows : p.indices;
        const auto* row = snapshot + int64_t(blockIdx.x) * Pitch;
        const unsigned descriptor = UNIF(static_cast<unsigned>(__ldg(row + Pitch - 1)));
        constexpr unsigned CountsAndValidity = 0x83ffffffu;
        constexpr unsigned Complete = 0x83ff0802u;
        if ((descriptor & CountsAndValidity) == Complete) {
            mega_fp8_decode_body<Norm, FlatCache, Channelwise, ThreeStage, Prepared, RotatedQuery,
                                 Scheduled, GuardMargin, PrepareHere, HalfPV, CompactVerify, WideVerify, LaneSum, WideFusedKeys, PLayout, BalanceKV, BoostInitialGauge, FoldWoaScale, PeelFirst, LargeWideKV, true, DeepVLookahead, StageRotation, GaugeLead, UseNativePrologue, SequentialPV, ColumnVLead, BulkQueryCopy, BulkSnapshot, RotatePV, InterleaveKV, WholeGatherRow, InitialKeyLead, PrefetchResidentQuery, Prefetch, AtomicClipVote>(
                p, n_tiles, rows, smem, -1);
            return;
        }
    }
    mega_fp8_decode_body<Norm, FlatCache, Channelwise, ThreeStage, Prepared, RotatedQuery,
                         Scheduled, GuardMargin, PrepareHere, HalfPV, CompactVerify, WideVerify, LaneSum, WideFusedKeys, PLayout, BalanceKV, BoostInitialGauge, FoldWoaScale, PeelFirst, LargeWideKV, false, DeepVLookahead, StageRotation, GaugeLead, UseNativePrologue, SequentialPV, ColumnVLead, BulkQueryCopy, BulkSnapshot, RotatePV, InterleaveKV, WholeGatherRow, InitialKeyLead, PrefetchResidentQuery, Prefetch, AtomicClipVote>(
        p, n_tiles, rows, smem, -1);
}


template<bool WindowOnly = false, int ScanRows = 4, bool WideRecovery = false>
__global__ __launch_bounds__(Threads, 2)
void retry_half_pv_rows(Params p, int n_tiles) {
    extern __shared__ char smem[];
    static_assert(ScanRows == 4 || ScanRows == 8 || ScanRows == 16);
    constexpr int VoteWarps = ScanRows / 4;
    auto* vote = reinterpret_cast<uint32_t*>(smem);
    const int first = blockIdx.x, stride = gridDim.x;
    if (threadIdx.x < ScanRows * 8) {
        const int token = first + (threadIdx.x / 8) * stride;
        const auto* scale = p.out_sf + int64_t(token) * p.n_wv_group + (threadIdx.x & 7);
        unsigned bad = __ballot_sync(0xffffffffu, __ldg(scale) >= 0x7f800000u);
        if constexpr (ScanRows == 4) {
            if (threadIdx.x == 0) *vote = bad;
        } else {
            if ((threadIdx.x & 31) == 0) {
                // Convert each byte of the warp ballot to one bit per token.
                bad |= bad >> 4;
                bad |= bad >> 2;
                bad |= bad >> 1;
                vote[threadIdx.x / 32] = (bad & 1u) | ((bad >> 7) & 2u)
                    | ((bad >> 14) & 4u) | ((bad >> 21) & 8u);
            }
        }
    }
    __syncthreads();
    unsigned bits = UNIF(vote[0]);
    if constexpr (ScanRows > 4) {
        CUTE_UNROLL
        for (int w = 1; w < VoteWarps; ++w) bits |= UNIF(vote[w]) << (4 * w);
    }
    if (bits == 0) return;
    __syncthreads();
    do {
        const int row = (__ffs(static_cast<int>(bits)) - 1) / (ScanRows == 4 ? 8 : 1);
        const int token = first + row * stride;
        if constexpr (WindowOnly) {
            verify_swa128_body<false>(p, smem, token);
        } else {
            mega_fp8_decode_body<false, true, true, true, true, true, true, 4,
                                 false, false, false, false, false, WideRecovery>(
                p, n_tiles, nullptr, smem, token);
        }
        bits &= ~(ScanRows == 4 ? 0xffu << (8 * row) : 1u << row);
        if (bits) __syncthreads();
    } while (bits);
}

template<int Heads>
struct CompactMegaTraits : flashmla_fp8_std::ScoreRows {
    static constexpr int Threads = 256;
    static constexpr int QKWarpN = Heads == 64 ? 2 : 4;
    static constexpr int QKThreads = (Heads / 16) * QKWarpN * 32;
    static constexpr int MaxTopk = 2176;
    using MmaQK = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<Int<Heads / 16>, Int<QKWarpN>, _1>>, Tile<Int<Heads>, Int<16 * QKWarpN>, _32>>;
    using MmaPV = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_1, _8, _1>>, Tile<_16, _128, _32>>;
    using LayoutP = decltype(tile_to_shape(AtomS8{}, Shape<Int<Heads>, _64>{}));
    CUTE_HOST_DEVICE static constexpr int output_row(int e) {
        return ((e >> 3) % (Heads / 16)) * 16 + ((e >> 1) & 1) * 8;
    }
};
constexpr int CompactShared = 2 * 64 * 512 + 32 * 256 + 32 * 64 + 2176 * 4 + 11 * 32 * 4 + 256;
static_assert(CompactShared * 3 <= 256 * 1024);

template<int Heads>
constexpr int v32_shared_bytes() {
    constexpr int pipeline_bytes = 2 * 64 * V32HeadDim + Heads * (V32HeadDim - 8 * 32)
        + Heads * 64 + CompactMegaTraits<Heads>::MaxTopk * sizeof(int)
        + 11 * Heads * sizeof(float) + 16 + V32TailBytes;
    return (pipeline_bytes + 255) / 256 * 256;
}
static_assert(v32_shared_bytes<16>() <= Shared && v32_shared_bytes<32>() <= Shared
              && v32_shared_bytes<64>() <= Shared);

struct V32Params : Params {
    SplitKVParams split;
    // 0 keeps the full 64-bit path; 1/2 select 16-byte-unit offsets that the
    // host qualified for the flat / pow2-plus-padding layouts.
    int kv_unit_mode;
    bool qbf;
};

// Qualify the flat and pow2-plus-padding layouts that fit 16-byte-unit offsets
// in 32 bits; every other layout keeps the 64-bit page/slot path.
inline int v32_kv_unit_mode(const Params& p) {
    if (p.s_kv <= 0 || p.page_block_size <= 0) return 0;
    const int page = p.page_block_size;
    const int64_t flat = int64_t(page) * V32CacheBytes;
    const int64_t stride = p.stride_kv_s_kv;
    const int64_t last = int64_t(p.s_kv) - 1;
    constexpr int64_t unit = V32CacheBytes / 16;
    int64_t max_unit;
    int mode;
    if (stride == flat) {
        mode = 1;
        max_unit = last * unit;
    } else if ((page & (page - 1)) == 0 && stride == flat + V32CacheBytes) {
        mode = 2;
        max_unit = (last + (last >> __builtin_ctz(page))) * unit;
    } else {
        return 0;
    }
    if (max_unit > int64_t(std::numeric_limits<int32_t>::max())) return 0;
    return mode;
}

// Raw single-pool D576 decode drives the same Mega loop with untransformed
// E4M3 KV (one contiguous 576-byte row per slot) and a BF16 result pointer.
struct RawV32Params : V32Params {
    cutlass::bfloat16_t* out;
    int lse_queries;
};
// v32_shared_bytes<64>() minus the fused BF16-rope/per-row-scale tail; that tail
// (V32TailBytes) is a multiple of 256, so the result stays 256-aligned.
constexpr int V32RawShared = v32_shared_bytes<64>() - V32TailBytes;
static_assert(V32RawShared <= Shared);

// Raw KV rows are already [slot, 576] E4M3. Four lanes move nine 16-byte
// vectors each; invalid indices zero-fill from safe row zero.
template<class KTile>
__device__ __forceinline__ void issue_raw_k(
    const RawV32Params& p, KTile& stage, const int* ids, int tid) {
    const int row = tid / 4, stripe = (tid & 3) * 16;
    if (row >= 64) return;
    const int index = ids[row];
    const auto* base = static_cast<const E4M3*>(p.kv);
    const E4M3* src = base + int64_t(index >= 0 ? index : 0) * V32HeadDim;
    CUTE_UNROLL
    for (int dim = stripe; dim < V32HeadDim; dim += 64)
        cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(src + dim),
            *reinterpret_cast<cute::uint128_t*>(&stage(row, dim)), index >= 0);
}

constexpr int V32MarkWords = 4096;

__global__ void clear_v32_bits(unsigned int* bits, int words) {
    for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < words; w += gridDim.x * blockDim.x)
        bits[w] = 0u;
}

// Mark the rows selected by any query through one shared bitmap per CTA. The
// input is a packed [s_q, topk] list, so stream it as one contiguous range.
template<int MarkWords>
__global__ void mark_v32_bits(Params p, unsigned int* bits, int64_t offset, int64_t size,
        const int* done) {
    if (done != nullptr && *done != 0) return;
    __shared__ unsigned int map[MarkWords];
    const int words = (p.s_kv + 31) / 32;
    for (int w = threadIdx.x; w < words; w += blockDim.x) map[w] = 0u;
    __syncthreads();
    const int* base = p.indices + offset;
    const int64_t thread = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    int previous = -1;
    auto mark = [&](int id) {
        if (id != previous && unsigned(id) < unsigned(p.s_kv))
            atomicOr(map + (id >> 5), 1u << (id & 31));
        previous = id;
    };
    if ((reinterpret_cast<uintptr_t>(base) & 15) == 0 && (size & 3) == 0) {
        const int4* ids = reinterpret_cast<const int4*>(base);
        const int64_t vectors = size >> 2;
        for (int64_t v = thread; v < vectors; v += stride) {
            const int4 loaded = ids[v];
            mark(loaded.x);
            mark(loaded.y);
            mark(loaded.z);
            mark(loaded.w);
        }
    } else {
        for (int64_t i = thread; i < size; i += stride) mark(base[i]);
    }
    __syncthreads();
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        const unsigned int marked = map[w];
        if (marked) atomicOr(bits + w, marked);
    }
}

// Single-CTA check that every valid slot bit is set in the global bitmap.
__global__ void verify_v32_bits(const unsigned int* bits, int* done, int s_kv) {
    __shared__ unsigned int missing;
    if (threadIdx.x == 0) missing = 0u;
    __syncthreads();
    const int words = (s_kv + 31) / 32;
    int absent = 0;
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        unsigned int valid = 0xffffffffu;
        if (w == words - 1 && (s_kv & 31))
            valid = (1u << (s_kv & 31)) - 1u;
        if ((bits[w] & valid) != valid) absent = 1;
    }
    if (absent) atomicOr(&missing, 1u);
    __syncthreads();
    if (threadIdx.x == 0) *done = missing ? 0 : 1;
}

// Convert one prefetched 8-dim BF16 rope segment into 8 E4M3 bytes matching
// pack_v32_bf16_16 and load_projected_q16 bit for bit.
__device__ __forceinline__ uint64_t pack_v32_rope8(cute::uint128_t value, float inv_scale) {
    if (inv_scale == 1.f) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&value);
        uint64_t packed;
        auto* words = reinterpret_cast<uint32_t*>(&packed);
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
            const float2 lower = __bfloat1622float2(pairs[(i & 1) * 2]);
            const float2 upper = __bfloat1622float2(pairs[(i & 1) * 2 + 1]);
            const int high = __ppu_f322e4m3_rtte(upper.x, upper.y, 0, 0);
            words[i] = __ppu_f322e4m3_rtte(lower.x, lower.y, high, 0);
        }
        return packed;
#else
        uint64_t packed;
        auto* pairs = reinterpret_cast<__hg_fp8x2_storage_t*>(&packed);
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j)
            pairs[j] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                reinterpret_cast<const __ppu_bfloat162_raw*>(&value)[j]);
        return packed;
#endif
    }
    uint64_t packed;
    auto* pairs = reinterpret_cast<uint16_t*>(&packed);
    const auto* half = reinterpret_cast<const cutlass::bfloat16_t*>(&value);
    CUTE_UNROLL
    for (int j = 0; j < 8; j += 2) {
        const float2 x{float(half[j]), float(half[j + 1])};
        pairs[j / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
            make_float2(x.x * inv_scale, x.y * inv_scale));
    }
    return packed;
}

// Transform the selected raw rows into the flat [slot, 576] E4M3 pool once;
// the wide scan then gathers it with its ordinary valid-index mask.
__global__ void pack_v32_flat(Params p, E4M3* out, const unsigned int* bits, int kv_unit_mode) {
    const int row = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (row >= p.s_kv) return;
    if (!((bits[row >> 5] >> (row & 31)) & 1u)) return;
    const int lane = threadIdx.x & 7;
    const uint8_t* src;
    if (kv_unit_mode != 0) {
        // Dense (mode 1, shift 31) and pow2-plus-one-row-pad (mode 2) layouts
        // qualified on the host. (row + (row >> shift)) * 656 stays in int32
        // bytes for s_kv <= 262144.
        const uint32_t r = static_cast<uint32_t>(row);
        const uint32_t shift = kv_unit_mode == 1 ? 31u
            : static_cast<uint32_t>(__ffs(p.page_block_size) - 1);
        const uint32_t offset = (r + (r >> shift)) * uint32_t(V32CacheBytes);
        src = static_cast<const uint8_t*>(p.kv) + offset;
    } else {
        const int page = row / p.page_block_size, off = row - page * p.page_block_size;
        src = static_cast<const uint8_t*>(p.kv)
            + int64_t(page) * p.stride_kv_s_kv + int64_t(off) * V32CacheBytes;
    }
    const float inv = 1.f / p.kv_scale;
    E4M3* dst = out + int64_t(row) * V32HeadDim;
    // Each of the eight lanes prefetches one contiguous 16-byte BF16 rope
    // segment, four 16-byte NoPE vectors and the four shared scales before
    // converting. Vector j (c = lane + 8*j) belongs to scale block j.
    const cute::uint128_t rope_loaded =
        *reinterpret_cast<const cute::uint128_t*>(src + V32RopeOffset + lane * 16);
    const cute::uint128_t loaded0 = *reinterpret_cast<const cute::uint128_t*>(src + lane * 16);
    const cute::uint128_t loaded1 = *reinterpret_cast<const cute::uint128_t*>(src + (lane + 8) * 16);
    const cute::uint128_t loaded2 = *reinterpret_cast<const cute::uint128_t*>(src + (lane + 16) * 16);
    const cute::uint128_t loaded3 = *reinterpret_cast<const cute::uint128_t*>(src + (lane + 24) * 16);
    const float4 scales = *reinterpret_cast<const float4*>(src + DV);
    const float scale0 = scales.x * inv;
    const float scale1 = scales.y * inv;
    const float scale2 = scales.z * inv;
    const float scale3 = scales.w * inv;
    const bool half0 = (__float_as_uint(scale0) & 0x7fffffu) == 0u
        && scale0 >= 0x1p-14f && scale0 <= 128.f;
    const bool half1 = (__float_as_uint(scale1) & 0x7fffffu) == 0u
        && scale1 >= 0x1p-14f && scale1 <= 128.f;
    const bool half2 = (__float_as_uint(scale2) & 0x7fffffu) == 0u
        && scale2 >= 0x1p-14f && scale2 <= 128.f;
    const bool half3 = (__float_as_uint(scale3) & 0x7fffffu) == 0u
        && scale3 >= 0x1p-14f && scale3 <= 128.f;
    *reinterpret_cast<cute::uint128_t*>(dst + lane * 16) =
        half0 ? pack_v32_nope_16<true>(loaded0, scale0) : pack_v32_nope_16<false>(loaded0, scale0);
    *reinterpret_cast<cute::uint128_t*>(dst + (lane + 8) * 16) =
        half1 ? pack_v32_nope_16<true>(loaded1, scale1) : pack_v32_nope_16<false>(loaded1, scale1);
    *reinterpret_cast<cute::uint128_t*>(dst + (lane + 16) * 16) =
        half2 ? pack_v32_nope_16<true>(loaded2, scale2) : pack_v32_nope_16<false>(loaded2, scale2);
    *reinterpret_cast<cute::uint128_t*>(dst + (lane + 24) * 16) =
        half3 ? pack_v32_nope_16<true>(loaded3, scale3) : pack_v32_nope_16<false>(loaded3, scale3);
    // Each lane converts its 8-dim BF16 rope segment into 8 E4M3 bytes.
    *reinterpret_cast<uint64_t*>(dst + DV + lane * 8) = pack_v32_rope8(rope_loaded, inv);
}

// Fused and unfused decode share the N128 QK and PV loop. Large FP8 Q pools
// interleave the two gather rows.
struct WideFusedPolicy {
    static constexpr bool InterleaveGather = false;
    template <class QTile>
    static __device__ __forceinline__ void prepare_q(
        const V32Params& p, int token, int group, QTile& sQt, int tid) {
        prepare_v32_q<false, 64, 64, 18>(p, token, group, sQt, sQt, tid);
    }

    // Natural-log LSE (empty row -> +inf) then the shared channelwise FP8 store.
    template <class Output, int ScaleCount>
    static __device__ __forceinline__ void store_out(
        const V32Params& p, int token, int group, Output& acc, const float (&rs)[ScaleCount],
        char* scratch, int warp, int lane, const float* run_max, const float* run_sum) {
        const int tid = warp * 32 + lane;
        if (tid < 64 && p.lse) {
            const float m = run_max[tid], s = run_sum[tid];
            p.lse[int64_t(token) * p.h_q + group * 64 + tid] =
                (s > 0.f) ? (m + log2f(s * (1.f / P_SCALE))) * 0.6931471805599453f : INFINITY;
        }
        store_channelwise_fragment<8, false, true>(p, token, group, acc, rs, scratch, warp, lane);
    }
};

struct WideFusedInterleavedPolicy : WideFusedPolicy {
    static constexpr bool InterleaveGather = true;
};

template<bool Channelwise = false, int BM = 32, int DQK = 512, int LogicalHeads = BM, int V32Unroll = 8,
    bool Raw = false>
__global__ __launch_bounds__(Threads, DQK == V32HeadDim ? 2 : 3)
void mega_fp8_compact_std_kernel(
    std::conditional_t<Raw, RawV32Params, std::conditional_t<DQK == V32HeadDim, V32Params, Params>> p,
    int n_tiles) {
    constexpr int BN = 64, Prefix = 8;
    constexpr bool V32 = DQK == V32HeadDim;
    static_assert(DQK == 512 || (V32 && Channelwise));
    static_assert(!Raw || (V32 && Channelwise), "raw path requires the channelwise V3.2 Mega loop");
    const int h_q = p.h_q;
    const float qk_scale_log2 = p.sm_scale_log2;
    using Traits = CompactMegaTraits<BM>;
    static_assert(LogicalHeads == BM || (BM == 16 && LogicalHeads == 8),
        "supported partial head tile");
    constexpr int QK_THREADS = Traits::QKThreads;
    using MmaQK = typename Traits::MmaQK;
    using MmaPV = typename Traits::MmaPV;
    using LayoutP8 = typename Traits::LayoutP;
    static constexpr int NK_QK = DQK / 32;
    static constexpr int NFrag = (BN / 16) / Traits::QKWarpN, ScoreValues = 8 * NFrag;
    static constexpr int KTILE = BN * DQK;
    using LayoutQ8 = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<DQK>>{}));
    using LayoutK8 = decltype(tile_to_shape(AtomS8{}, Shape<Int<BN>, Int<DQK>>{}));

    extern __shared__ char smem[];
    E4M3 *pK = reinterpret_cast<E4M3 *>(smem);
    // V3.2 can fetch KV0 while Q is still live in KV1.
    E4M3 *pQ = pK + (V32 ? KTILE : 0);
    E4M3 *pQTail = pK + 2 * KTILE;
    E4M3 *pP = pQTail + BM * (DQK - Prefix * 32);
    int *sIdx = reinterpret_cast<int *>(pP + BM * BN);
    float *sf = reinterpret_cast<float *>(sIdx + Traits::MaxTopk);
    float *sPmax = sf, *sPsum = sf + 4 * BM, *sRunMax = sf + 8 * BM;
    float *sRunSum = sRunMax + BM, *sScale = sRunSum + BM;
    int *sFlag = reinterpret_cast<int *>(sScale + BM);

    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32;
    // Keep head groups adjacent to reuse KV, without the grid.y size limit.
    const int head_groups = h_q / LogicalHeads;
    const int q_token = blockIdx.x / head_groups;
    const int head_group = blockIdx.x % head_groups;

    const int main_length = p.topk_length ? max(0, min(p.topk, p.topk_length[q_token])) : p.topk;
    const int extra_length = p.extra_topk_length
        ? max(0, min(p.extra_topk, p.extra_topk_length[q_token])) : p.extra_topk;
    const int main_tiles = (main_length + BN - 1) / BN;
    const int valid_tiles = main_tiles + (extra_length + BN - 1) / BN;
    const int splits = V32 ? int(gridDim.y) : 1;
    const int part = V32 ? int(blockIdx.y) : 0;
    const int first_tile = main_tiles * part / splits;
    int active_tiles = max(1, valid_tiles);
    const int64_t part_row = (int64_t(q_token) * splits + part) * h_q + head_group * LogicalHeads;
    if constexpr (V32) {
        if (splits > 1) {
            if (part == 0 && head_group == 0 && tid == 0) {
                p.split.num_splits[q_token] = q_token * splits;
                if (q_token == p.s_q - 1) p.split.num_splits[p.s_q] = p.s_q * splits;
            }
            // Divide the live prefix on device so graph replay can change lengths.
            active_tiles = main_tiles * (part + 1) / splits - first_tile;
            if (!active_tiles) {
                // The combine kernel skips the output load for zero-weight parts.
                if (tid < LogicalHeads) p.split.lse_accum[part_row + tid] = -INFINITY;
                return;
            }
        }
    }
    const int main_padded_tiles = (p.topk + BN - 1) / BN;
    auto source_tile = [&](int tile) {
        if constexpr (V32) return tile;
        return valid_tiles == 0 ? 0
            : tile < main_tiles ? tile : main_padded_tiles + tile - main_tiles;
    };
    const int wm = wp % (BM / 16), wn = (wp % (QK_THREADS / 32)) / (BM / 16), mi = lane / 4;
    const int r0 = wm * 16 + mi, r1 = r0 + 8;
    Tensor sQt = make_tensor(make_smem_ptr(pQ), LayoutQ8{});
    Tensor sKt0 = make_tensor(make_smem_ptr(pK), LayoutK8{});
    Tensor sPt = make_tensor(make_smem_ptr(pP), LayoutP8{});
    if constexpr (V32) {
        const auto* indices = p.indices + int64_t(q_token) * p.stride_indices_s_q;
        // Fused V3.2 may pre-encode 16-byte-unit offsets so the gather skips the
        // page-stride multiply; raw keeps native row ids (invalid stays -1).
        int unit_mode = 0, page_shift = 0;
        if constexpr (!Raw) {
            unit_mode = p.kv_unit_mode;
            if (unit_mode == 2) page_shift = __ffs(p.page_block_size) - 1;
        }
        const int unit_scale = V32CacheBytes / 16;
        for (int i = tid; i < active_tiles * BN; i += Threads) {
            const int col = first_tile * BN + i;
            const int id = col < main_length ? indices[col] : -1;
            int value = -1;
            if (unsigned(id) < unsigned(p.s_kv)) {
                if (unit_mode == 1) value = id * unit_scale;
                else if (unit_mode == 2) value = (id + (id >> page_shift)) * unit_scale;
                else value = id;
            }
            sIdx[i] = value;
        }
    } else {
        prepare_q_unit_compact<BM, Threads>(p, q_token, head_group, sQt, tid);
        prepare_indices(p, q_token, sIdx, n_tiles * BN, tid);
    }

    MmaQK mqk;
    auto tqk = mqk.get_slice(tid % QK_THREADS);
    MmaPV mpv;
    auto tpv = mpv.get_slice(tid);
    Tensor gOt = make_tensor(make_gmem_ptr(static_cast<cutlass::bfloat16_t*>(nullptr)), Shape<Int<BM>, Int<DV>>{}, GenRowMajor{});
    Tensor acc_o = tpv.partition_fragment_C(gOt);
    clear(acc_o);

    // tile_to_shape(8x64 atom, (rows, cols)) puts cube (r/8, c/64) at
    //   ((c/64)*(rows/8) + r/8)*512 + (r%8)*64 + (c%64)
    // and for a 16-aligned row r%8 == 0, so the swizzle XOR key is 0.
    const int qk_lbo_a = 1, qk_sbo_a = 32;
    const int qk_lbo_b = 32, qk_sbo_b = 1;
    // Tile addresses are uniform within each warp; keep them in scalar registers.
    const int qtsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pQ) / 16) + wm * 64);
    const int ktsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pK) / 16) + wn * 64);
    const int ptsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pP) / 16));
    const int kstage = KTILE / 16;
    const int qtailtsm0 = UNIF(int(reinterpret_cast<uintptr_t>(pQTail) / 16) + wm * 64);

    Tensor rQ = tqk.partition_fragment_A(sQt);
    Tensor rK = tqk.partition_fragment_B(sKt0);
    Tensor rP = tpv.partition_fragment_A(sPt);

    if (tid < BM) {
        sRunMax[tid] = NEG_INF;
        sRunSum[tid] = 0.f;
    }
    __syncthreads();
    [[maybe_unused]] auto* raw_tail = reinterpret_cast<uint8_t*>(sFlag + 4);
    if constexpr (Raw) {
        issue_raw_k(p, sKt0, sIdx, tid);
        cute::cp_async_fence();
    } else if constexpr (V32) {
        issue_v32_k(p, sKt0, raw_tail, sIdx, tid, p.kv_unit_mode);
        cute::cp_async_fence();
    }
    using TailLayout = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<DQK - Prefix * 32>>{}));
    auto tail = make_tensor(make_smem_ptr(pQTail), TailLayout{});
    if constexpr (V32) {
        // Overlap KV0 with Q packing. Only the register-resident prefix
        // uses the future KV1 slot. The tail goes straight to its final tile.
        bool async_q = false;
        if constexpr (BM == 64 && LogicalHeads == 64) {
            if (!p.qbf) {
                const auto* q_src = static_cast<const E4M3*>(p.q)
                    + int64_t(q_token) * p.stride_q_s_q
                    + int64_t(head_group) * LogicalHeads * V32HeadDim;
                for (int i = tid; i < BM * (DQK / 16); i += Threads) {
                    const int row = i / (DQK / 16);
                    const int dim = i % (DQK / 16) * 16;
                    const auto* src = q_src + int64_t(row) * V32HeadDim + dim;
                    auto* dst = dim < Prefix * 32
                        ? reinterpret_cast<cute::uint128_t*>(&sQt(row, dim))
                        : reinterpret_cast<cute::uint128_t*>(&tail(row, dim - Prefix * 32));
                    cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                        *reinterpret_cast<const cute::uint128_t*>(src), *dst, true);
                }
                cute::cp_async_fence();
                cute::cp_async_wait<0>();
                async_q = true;
            }
        }
        if (!async_q)
            prepare_v32_q<Raw, BM, LogicalHeads, Prefix>(p, q_token, head_group, sQt, tail, tid);
        __syncthreads();
    } else {
        for (int chunk = tid; chunk < BM * ((DQK - Prefix * 32) / 16); chunk += Threads) {
            const int row = chunk / ((DQK - Prefix * 32) / 16);
            const int col = chunk % ((DQK - Prefix * 32) / 16) * 16;
            *reinterpret_cast<uint128_t*>(&tail(row, col)) =
                *reinterpret_cast<const uint128_t*>(&sQt(row, col + Prefix * 32));
        }
    }
    auto issue_K = [&](int t) {
        Tensor stage = make_tensor(make_smem_ptr(pK + (t & 1) * KTILE), LayoutK8{});
        const auto* tile_indices = sIdx + source_tile(t) * BN;
        if constexpr (Raw)
            issue_raw_k(p, stage, tile_indices, tid);
        else if constexpr (V32)
            issue_v32_k(p, stage, raw_tail, tile_indices, tid, p.kv_unit_mode);
        else
            issue_k<true>(p, stage, tile_indices, tid);
    };
    auto finish_K = [&](int t) {
        Tensor stage = make_tensor(make_smem_ptr(pK + (t & 1) * KTILE), LayoutK8{});
        finish_v32_k<V32Unroll>(p, stage, raw_tail, sIdx + t * BN, tid);
    };
    // PV reads the same swizzled KV stage as QK for both head tiles.
    const int vrow = (lane & 3) * 4 + ((lane >> 2) & 3);
    const int vcol = wp * 16 + (lane >> 4) * 4;
    const int voff = (int)(reinterpret_cast<const uint8_t *>(&sKt0(vrow, vcol)) -
                           reinterpret_cast<const uint8_t *>(pK));
    if constexpr (Prefix > 0) {
        CUTE_UNROLL
        for (int k = 0; k < Prefix; ++k)
            PPU_LDM((uint32_t *)&rQ(0, 0, k), qtsm0 + (k >> 1) * (BM * 4) + (k & 1) * 2, qk_lbo_a,
                qk_sbo_a);
    }
    if constexpr (V32) {
        cute::cp_async_wait<0>();
        __syncthreads();
        if constexpr (!Raw) {
            finish_K(0);
            __syncthreads();
        }
    } else {
        __syncthreads(); // All Q reads must finish before KV0 overwrites them.
        flashmla_fp8_std::prime_kv_pipeline(issue_K);
    }

    for (int t = 0; t < active_tiles; ++t) {
        flashmla_fp8_std::prefetch_next_kv(issue_K, t, active_tiles);

        Tensor acc_s = tqk.partition_fragment_C(sPt);
        clear(acc_s);
        if (tid < QK_THREADS) {
// Retain Prefix Q fragments and stream the independent tail so three compact
// CTAs can reside per CU without spilling the output accumulator.
#define QADDR(kk) (qtsm0 + ((kk) >> 1) * (BM * 4) + ((kk) & 1) * 2)
#define KADDR(kk) (ktsm0 + ((t & 1) * kstage) + ((kk) >> 1) * (BN * 4) + ((kk) & 1) * 2)
            if constexpr (Prefix > 0) {
                auto load = [&](int k) {
                    if (k >= Prefix)
                        PPU_LDM((uint32_t *)&rQ(0, 0, k), qtailtsm0 + ((k - Prefix) >> 1) * (BM * 4) + ((k - Prefix) & 1) * 2, qk_lbo_a, qk_sbo_a);
                    CUTE_UNROLL
                    for (int n = 0; n < NFrag; ++n)
                        PPU_LDM((uint32_t *)&rK(0, n, k), KADDR(k) + n * Traits::QKWarpN * 64,
                            qk_lbo_b, qk_sbo_b);
                };
                load(0);
                load(1);
                CUTE_UNROLL
                for (int k = 0; k < NK_QK; ++k) {
                    if (k + 2 < NK_QK)
                        load(k + 2);
                    cute::gemm(mqk, rQ(_, _, k), rK(_, _, k), acc_s);
                }
            } else {
                auto load = [&](int k) {
                    PPU_LDM((uint32_t *)&rQ(0, 0, k), QADDR(k), qk_lbo_a, qk_sbo_a);
                    CUTE_UNROLL
                    for (int n = 0; n < NFrag; ++n)
                        PPU_LDM((uint32_t *)&rK(0, n, k), KADDR(k) + n * Traits::QKWarpN * 64,
                            qk_lbo_b, qk_sbo_b);
                };
                load(0);
                load(1);
                load(2);
                CUTE_UNROLL
                for (int k = 0; k + 2 < NK_QK; k += 3) {
                    if (k + 3 < NK_QK)
                        load(k + 3);
                    if (k + 4 < NK_QK)
                        load(k + 4);
                    if (k + 5 < NK_QK)
                        load(k + 5);
                    cute::gemm(mqk, rQ(_, _, k), rK(_, _, k), acc_s);
                    cute::gemm(mqk, rQ(_, _, k + 1), rK(_, _, k + 1), acc_s);
                    cute::gemm(mqk, rQ(_, _, k + 2), rK(_, _, k + 2), acc_s);
                }
                constexpr int Tail = (NK_QK / 3) * 3;
                if constexpr (NK_QK % 3 >= 1)
                    cute::gemm(mqk, rQ(_, _, Tail), rK(_, _, Tail), acc_s);
                if constexpr (NK_QK % 3 == 2)
                    cute::gemm(mqk, rQ(_, _, Tail + 1), rK(_, _, Tail + 1), acc_s);
            }

#undef QADDR
#undef KADDR
            CUTE_UNROLL
            for (int e = 0; e < ScoreValues; ++e) {
                const int col = wn * 16 + (e / 8) * Traits::QKWarpN * 16 + (lane % 4) * 2 +
                                ((e >> 2) & 1) * 8 + (e & 1);
                const bool valid = sIdx[source_tile(t) * BN + col] >= 0;
                acc_s(e) = valid ? acc_s(e) : -INFINITY;
            }
            if (tid == 0)
                *sFlag = 0;

            flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(acc_s, sPmax, lane, wn, r0, r1);
        } // All participating QK warps reconverge before the block barrier.
        __syncthreads();
        if (tid < BM) {
            flashmla_fp8_std::update_running_max<Traits, BM>(sPmax, sRunMax, sScale, sFlag, tid, qk_scale_log2);
        }
        __syncthreads();

        if (tid < QK_THREADS) {
            const float mx0 = sRunMax[r0], mx1 = sRunMax[r1];
            if constexpr (Channelwise) {
                publish_pv_fragments<Traits, BM, ScoreValues, false, false, ProbabilityLayout::Interleaved, V32>(
                    acc_s, pP, sPsum, lane, wm, wn, r0, r1, mx0, mx1, qk_scale_log2);
            } else {
                flashmla_fp8_std::quantize_probability<Traits, BM, ScoreValues>(
                    acc_s, tqk, sPt, sPsum, lane, wn, r0, r1, mx0, mx1, qk_scale_log2);
            }
        }

        if (*sFlag) {
            flashmla_fp8_std::rescale_output<Traits, BM>(acc_o, sScale, mi);
        }
        if constexpr (V32) {
            if (t + 1 < active_tiles) cute::cp_async_wait<0>();
        }
        __syncthreads();

        if (tid < BM) {
            flashmla_fp8_std::update_running_sum<Traits, BM, false>(sPsum, sRunSum, sScale, tid);
        }

        // Accumulate PV directly in the running output fragment.
        // Fragment storage follows the logical PV operand shape. Actual loads
        // transpose four-byte pieces from the swizzled KV stage into that shape.
        if constexpr (Channelwise) {
            if constexpr (V32 && BM == 64) {
                accumulate_pv_64_heads<true, false>(pK + (t & 1) * KTILE, pP, rP, mpv, acc_o);
            } else {
                accumulate_pv_direct<BM>(pK + (t & 1) * KTILE, pP, rP, mpv, acc_o);
            }
        } else {
            flashmla_fp8_std::accumulate_pv<Traits, BM, BN>(
                tpv, rP, mpv, acc_o, pK + (t & 1) * KTILE, ptsm0, voff);
        }

        if constexpr (V32) {
            if (t + 1 < active_tiles) {
                if constexpr (!Raw) finish_K(t + 1);
                __syncthreads();
            }
        } else {
            flashmla_fp8_std::wait_next_kv(t, active_tiles);
        }
    }
    // Fold the sink and inverse sum into a per-row factor. The H64 V3.2 loop,
    // including the raw native path, lets each row owner publish sScale once:
    // its last-tile running sum and max are already final when the loop exits.
    // All other sScale readers are ordered before the write: rescale_output
    // runs before the loop's per-tile barrier, and update_running_sum runs on
    // the same row owner, so no extra barrier is needed. The existing final
    // CTA barrier then publishes the factors to every consumer, which reads
    // them instead of repeating the sink load, exp2 and divide per lane.
    auto row_scale = [&](int row) {
        float s = sRunSum[row];
        if (splits == 1 && p.attn_sink && row < LogicalHeads) {
            // s is P_SCALE * sum(exp2(logit - running_max)). attn_sink is in
            // natural-log space, matching sparse_prefill_fwd's public contract.
            const float sink_log2 = p.attn_sink[head_group * LogicalHeads + row] * 1.4426950408889634f;
            s += exp2f(sink_log2 - sRunMax[row] + LOG2_P_SCALE);
        }
        return (s > 0.f && s == s) ? (p.kv_scale / s) : 0.f;
    };
    float rs[BM / 8];
    if constexpr (V32 && BM == 64) {
        if (tid < BM) sScale[tid] = row_scale(tid);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) rs[j] = sScale[j * 8 + mi];
    } else {
        // Smaller V3.2 head tiles and the V4.1 loop keep the original per-lane
        // epilogue and its existing barrier position.
        __syncthreads();
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) rs[j] = row_scale(j * 8 + mi);
    }

    if (tid < LogicalHeads) {
        const float sum = sRunSum[tid];
        if constexpr (Raw) {
            // Native flat contract: base-2 LSE, -inf for an empty row, no sink.
            flashmla::sparse_native_fp8::store_lse(p.lse, q_token,
                head_group * LogicalHeads + tid, p.h_q, p.lse_queries,
                sum > 0.f ? sRunMax[tid] + log2f(sum / P_SCALE) : -INFINITY);
        } else {
            float* lse = p.lse;
            if constexpr (V32) {
                if (splits > 1) lse = p.split.lse_accum;
            }
            lse[part_row + tid] = sum > 0.f
                ? (sRunMax[tid] + log2f(sum / P_SCALE)) * float(M_LN2)
                : (splits > 1 ? -INFINITY : INFINITY);
        }
    }
    if constexpr (V32) {
        if constexpr (Raw) {
            // Raw output has no inverse RoPE; write packed BF16 channels
            // straight to the native result tensor.
            auto out = make_tensor(make_gmem_ptr(p.out + part_row * DV),
                Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
            normalize_direct_pv<BM, LogicalHeads, true>(acc_o, out, rs, lane, wp);
            return;
        }
        if (splits > 1) {
            auto partial = make_tensor(make_gmem_ptr(p.split.o_accum + part_row * DV),
                Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
            normalize_direct_pv<BM, LogicalHeads>(acc_o, partial, rs, lane, wp);
            return;
        }
        // V3.2 has no inverse output RoPE. Reduce and pack each eight-head
        // group directly from the PV registers, including the H64 tile.
        store_channelwise_fragment<LogicalHeads / 8, false>(p, q_token, head_group, acc_o, rs, smem, wp, lane);
        return;
    }
    // All normalization factors are now in registers. Reuse Q/K/P shared
    // memory for FP32 output and the selected output postprocessing.
    __syncthreads();
    using OutputAtom = decltype(composition(Swizzle<2, 2, 3>{},
        Layout<Shape<_8, _16>, Stride<_16, _1>>{}));
    using OutputLayout = decltype(tile_to_shape(OutputAtom{}, Shape<Int<BM>, _512>{}));
    Tensor staged = make_tensor(make_smem_ptr(reinterpret_cast<float*>(smem)), OutputLayout{});
    if constexpr (Channelwise) {
        normalize_direct_pv<BM>(acc_o, staged, rs, lane, wp);
    } else {
        Tensor cO = tpv.partition_C(staged);
        CUTE_UNROLL
        for (int e = 0; e < size(acc_o); e += 2) {
            const float factor = rs[Traits::output_row(e) >> 3];
            *reinterpret_cast<float2*>(&cO(e)) = {acc_o(e) * factor, acc_o(e + 1) * factor};
        }
    }
    __syncthreads();
    if constexpr (Channelwise) store_channelwise_output<LogicalHeads, !V32>(p, q_token, head_group, staged, tid);
    else store_output<BM>(p, q_token, head_group, staged, tid);

}

} // namespace

template<bool Channelwise>
void launch_native_fp8(const Params& p) {
    const int width = ((p.topk + 63) / 64 + (p.extra_topk + 63) / 64) * 64;
    const bool flat = p.stride_kv_s_kv == int64_t(p.page_block_size) * 512
        && (!p.extra_kv || p.stride_extra_kv_block == int64_t(p.extra_page_block_size) * 512);
    const bool unit_q = p.q_scale == 1.f && (reinterpret_cast<uintptr_t>(p.q) & 15) == 0
        && p.stride_q_s_q % 8 == 0;
    // Split H64 across CTAs when a small verify grid underfills the device.
    if (p.h_q == 64 && p.s_q <= 16 && !p.enable_q_norm && flat && width <= 2048 && unit_q) {
        // Four head slices expose 64 CTAs when local B4 verifies 16 rows.
        // Keep the 32-head tile for the original packed-output specialization.
        constexpr int heads_per_cta = Channelwise ? 16 : 32;
        auto kernel = mega_fp8_compact_std_kernel<Channelwise, heads_per_cta>;
        C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, CompactShared));
        kernel<<<int64_t(p.s_q) * (p.h_q / heads_per_cta), Threads, CompactShared, p.stream>>>(p, width / 64);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if constexpr (Channelwise) {
        if (p.h_q == 64 && p.s_q > 16 && flat && unit_q && !p.enable_q_norm && width <= ThreeStageMaxIndices) {
            // The fixed verify graphs issue four query rows for each request.
            const bool power_of_two_rows = (p.s_q & (p.s_q - 1)) == 0;
            const bool sparse_verify = p.topk == 128 && p.s_q >= 32 && p.s_q <= 1024 && power_of_two_rows;
            const bool scheduled = p.extra_topk == 512 && (sparse_verify || (p.topk == 256 && p.s_q == 1024));
            auto kernel = scheduled ? mega_fp8_decode_kernel<false, true, true, true, false, false, true>
                                    : mega_fp8_decode_kernel<false, true, true, true>;
            // The scheduled epilogue transposes the completed FP32 output in the retired KV arena.
            const int shared = scheduled ? 64 * 512 * sizeof(float) : ThreeStageShared;
            C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, shared));
            kernel<<<p.s_q, Threads, shared, p.stream>>>(p, width / 64, nullptr);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
    auto kernel = p.enable_q_norm
        ? (flat ? mega_fp8_decode_kernel<true, true, Channelwise> : mega_fp8_decode_kernel<true, false, Channelwise>)
        : (flat ? mega_fp8_decode_kernel<false, true, Channelwise> : mega_fp8_decode_kernel<false, false, Channelwise>);
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared));
    kernel<<<int64_t(p.s_q) * (p.h_q / 64), Threads, Shared, p.stream>>>(p, width / 64, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int guarded_probability_margin() {
    static const int margin = [] {
        const char* setting = std::getenv("FLASHMLA_NATIVE_FP8_GUARDED_SOFTMAX");
        if (!setting || std::strcmp(setting, "1") == 0) return 4;
        return std::strcmp(setting, "strict") == 0 ? 0 : -1;
    }();
    return margin;
}

static bool half_pv_enabled(bool window_only) {
    const char* setting = std::getenv("FLASHMLA_NATIVE_FP8_HALF_PV");
    return !setting || std::strcmp(setting, "all") == 0
        || (!window_only && std::strcmp(setting, "1") == 0);
}

static bool is_large_sparse_verify(const Params& p, bool rotated_query) {
    return rotated_query && p.s_q == 1024 && p.topk == 128 && p.extra_topk == 512;
}

bool guarded_fp8_verify(const Params& p, bool rotated_query) {
    return is_large_sparse_verify(p, rotated_query) && guarded_probability_margin() >= 0;
}

void run_native_fp8_verify(const Params& p, int width, int pitch, int* rows, bool refresh, bool rotated_query) {
    TORCH_CHECK(p.h_q == 64 && p.s_q > 16 && !p.enable_q_norm && p.q_scale == 1.f
        && (reinterpret_cast<uintptr_t>(p.q) & 15) == 0 && p.stride_q_s_q % 8 == 0
        && width <= ThreeStageMaxIndices && p.stride_kv_s_kv == int64_t(p.page_block_size) * 512
        && (!p.extra_kv || p.stride_extra_kv_block == int64_t(p.extra_page_block_size) * 512),
        "Prepared rows and rotated queries require H64 flat, unit-Q-scale native FP8 verify attention");
    // Keep the pipelined verified-Q schedule for power-of-two graph sizes.
    const bool power_of_two_rows = (p.s_q & (p.s_q - 1)) == 0;
    const bool use_scheduled = rows && rotated_query && p.topk == 128 && p.extra_topk == 512
        && width == 640 && pitch == 672
        && p.s_q >= 32 && p.s_q <= 2048 && power_of_two_rows;
    const int margin = use_scheduled ? guarded_probability_margin() : -1;
    const bool aligned_query = (reinterpret_cast<uintptr_t>(p.q) & 127) == 0 && (p.stride_q_s_q & 127) == 0;
    const bool aligned_snapshot = (reinterpret_cast<uintptr_t>(rows) & 127) == 0;
    // Fold the snapshot launch into the first attention CTA at 32 or 64 Q rows.
    // Later layers consume the snapshot through the normal prepared path.
    if (margin >= 0 && refresh && p.s_q <= 64) {
        const bool wide = margin == 4 && p.s_q == 32;
        auto fused = wide
            ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, true, false, false, true, true, false, ProbabilityLayout::Matrix>
            : margin == 0 ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 0, true>
                          : mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, true>;
        if (p.s_q == 64) {
            // Use the same KV layout as subsequent BS16 layers. Keep the
            // strict reduction order; the opt-in path already uses lane sums.
            fused = margin == 0
                ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 0, true, false, false, false, false, true>
                : mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4,
                                         true, false, false, false, true, false,
                                         ProbabilityLayout::Interleaved, false, true>;
        }
        const int shared = wide ? WideVerifyShared : Shared;
        C10_CUDA_CHECK(hggcFuncSetAttribute(fused, hggcFuncAttributeMaxDynamicSharedMemorySize, shared));
        fused<<<p.s_q, wide ? 512 : Threads, shared, p.stream>>>(p, width / (wide ? 128 : 64), rows);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if (refresh) {
        auto prepare = margin >= 0 ? prepare_sparse_rows<true> : prepare_sparse_rows<false>;
        prepare<<<p.s_q, Threads, 0, p.stream>>>(p, width, pitch, rows);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    Params prepared = p;
    if (rows) {
        prepared.indices = rows;
        prepared.stride_indices_s_q = pitch;
    }

    // At BS8 the 32 prepared rows fit in one wave, so wider key tiles
    // amortize softmax synchronization without displacing another CTA.
    if (margin == 4 && p.s_q == 32) {
        auto wide = aligned_snapshot
            ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, false, false,
                true, true, false, ProbabilityLayout::Matrix, false, false, false, false, false, false,
                WideStageRotation::None, 0, true, false, 0, false, true>
            : mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, false, false,
                true, true, false, ProbabilityLayout::Matrix>;
        if (aligned_query && aligned_snapshot) {
            // The 512-thread verify CTA has room for the first eight Q
            // fragments. Transfer them with the snapshot and retain the
            // remaining Q fragments in registers during the copy.
            wide = mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4,
                    false, false, false, true, true, false, ProbabilityLayout::Matrix,
                    false, false, false, false, false, false, WideStageRotation::None,
                    0, true, false, 0, true, true>;
        }
        C10_CUDA_CHECK(hggcFuncSetAttribute(wide, hggcFuncAttributeMaxDynamicSharedMemorySize, WideVerifyShared));
        wide<<<p.s_q, 512, WideVerifyShared, p.stream>>>(prepared, width / 128, rows);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    // Lane-local sums save shuffle and TSM work at medium graph batches.
    const bool lane_sum = p.s_q >= 64 && p.s_q <= 512;
    const bool wide_half_pv = p.s_q == 256;
    if (margin == 4 && (wide_half_pv || p.s_q >= 512) && p.per_token_scale
        && p.n_wv_group == 8 && half_pv_enabled(false)) {
        // At 256 rows the wider KV swizzle improves the compact packed PV path.
        auto main = wide_half_pv
            ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                                     false, true, true, ProbabilityLayout::Split, false, false, true>
            : p.s_q == 512
                ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                                         false, true, false, ProbabilityLayout::Split, true, false, true>
                : mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                                         false, true, false, ProbabilityLayout::Split, true, false, false, true>;
        if (p.s_q >= 1024 && (reinterpret_cast<uintptr_t>(p.kv) & 127) == 0) {
            main = p.s_q == 1024
                ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                    false, true, true, ProbabilityLayout::Split, false, true, false, true, true, true,
                    WideStageRotation::LaunchGroup, 2, true, true, 0, false, false,
                    PVWarpRotation::XorCTA, false, true, 3>
                : mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                    false, true, true, ProbabilityLayout::Split, false, true, false, true, true, false,
                    WideStageRotation::AlternatingCTA, 5>;
            if (p.s_q == 1024 && aligned_query)
                main = mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                    false, true, true, ProbabilityLayout::Split, false, true, false, true, true, true,
                    WideStageRotation::LaunchGroup, 2, true, true, 0, false, false,
                    PVWarpRotation::XorCTA, false, true, 3, false, SparsePrefetch::DuringSwa, true>;
            if (p.s_q == 2048 && aligned_snapshot)
                main = mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                    false, true, true, ProbabilityLayout::Split, false, true, false, true, true, false,
                    WideStageRotation::AlternatingCTA, 5, true, false, 0, false, true,
                    PVWarpRotation::LaunchGroup>;
            if (aligned_query && aligned_snapshot && p.s_q == 2048)
                main = mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                    false, true, true, ProbabilityLayout::Split, false, true, false, true, true, false,
                    WideStageRotation::AlternatingCTA, 3, true, false, 0, false, false,
                    PVWarpRotation::LaunchGroup, false, false, 2, true, SparsePrefetch::BeforeSwa>;
        } else if (p.s_q == 512 && (reinterpret_cast<uintptr_t>(p.kv) & 127) == 0) {
            // Use the wider KV stage while keeping the original SWA key order.
            main = mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                false, true, true, ProbabilityLayout::Split, false, true, true, true, true, true,
                WideStageRotation::AlternatingCTA, 2, false, false, 0, false, false,
                PVWarpRotation::LaunchGroup, false, true>;
            if (aligned_query)
                main = mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, true, true,
                    false, true, true, ProbabilityLayout::Split, false, true, true, true, true, true,
                    WideStageRotation::AlternatingCTA, 2, false, false, 6, false, false,
                    PVWarpRotation::LaunchGroup, false, true, 2, true>;
        }
        constexpr int main_shared = CompactVerifyShared;
        C10_CUDA_CHECK(hggcFuncSetAttribute(main, hggcFuncAttributeMaxDynamicSharedMemorySize, main_shared));
        main<<<p.s_q, Threads, main_shared, p.stream>>>(prepared, width / 64, nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        // Scan more rows per CTA as the verify grid grows. Keep enough
        // CTAs to distribute FP32 recovery if many rows overflow.
        auto retry = retry_half_pv_rows<false>;
        int rows_per_block = 4;
        if (p.s_q >= 1024) {
            // The wider KV swizzle improves the FP32 replay under load.
            retry = retry_half_pv_rows<false, 16, true>;
            rows_per_block = 16;
        } else if (p.s_q == 512) {
            retry = retry_half_pv_rows<false, 8>;
            rows_per_block = 8;
        }
        C10_CUDA_CHECK(hggcFuncSetAttribute(retry, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared));
        retry<<<p.s_q / rows_per_block, Threads, Shared, p.stream>>>(prepared, width / 64);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    // Prepared output stores an FP32 tile in the retired KV stages.
    const int shared = rows ? Shared : ThreeStageShared;
    const bool window_verify = p.s_q == 32 || p.s_q == 64 || p.s_q == 128 || p.s_q >= 256;
    if (!rows && rotated_query && window_verify && p.topk == 128 && !p.extra_kv && !p.extra_topk) {
        if ((p.s_q == 64 || p.s_q == 128) && guarded_probability_margin() == 4 && half_pv_enabled(true)) {
            auto window = p.s_q == 64 ? verify_swa128<true, false, false, true, 8>
                                      : verify_swa128<true, false, false, true>;
            C10_CUDA_CHECK(hggcFuncSetAttribute(window, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared));
            window<<<p.s_q, Threads, Shared, p.stream>>>(prepared);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        if (p.s_q >= 256 && p.s_q % 4 == 0 && guarded_probability_margin() == 4
            && half_pv_enabled(true)) {
            // Both key tiles, probability tiles and the packed epilogue
            // fit three such arenas in the M890P's 256 KiB of TSM.
            constexpr int Arena = 80 * 1024;
            auto window = p.s_q == 1024 ? verify_swa128<true, false, true, false, 16, true>
                : p.s_q > 1024 ? verify_swa128<true, false, true> : verify_swa128<true>;
            C10_CUDA_CHECK(hggcFuncSetAttribute(window, hggcFuncAttributeMaxDynamicSharedMemorySize, Arena));
            window<<<p.s_q, Threads, Arena, p.stream>>>(prepared);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            C10_CUDA_CHECK(hggcFuncSetAttribute(retry_half_pv_rows<true>, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared));
            retry_half_pv_rows<true><<<p.s_q / 4, Threads, Shared, p.stream>>>(prepared, width / 64);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        const bool split_heads = p.s_q >= 512;
        auto window = split_heads ? verify_swa128<false, true> : verify_swa128<false>;
        const int arena = split_heads ? 80 * 1024 : Shared;
        C10_CUDA_CHECK(hggcFuncSetAttribute(window, hggcFuncAttributeMaxDynamicSharedMemorySize, arena));
        window<<<p.s_q, Threads, arena, p.stream>>>(prepared);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    auto kernel = mega_fp8_decode_kernel<false, true, true, true, false, true>;
    if (use_scheduled) {
        switch (margin) {
            case 0:
                kernel = mega_fp8_decode_kernel<false, true, true, true, true, true, true, 0>;
                break;
            case 4:
                if (p.s_q == 64) {
                    kernel = aligned_query
                        ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4,
                            false, false, false, false, true, false, ProbabilityLayout::Matrix,
                            false, true, false, false, false, false, WideStageRotation::None, 2, true, false, 1, true>
                        : mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4,
                            false, false, false, false, true, false, ProbabilityLayout::Matrix,
                            false, true, false, false, false, false, WideStageRotation::None, 2, true, false, 1>;
                    break;
                }
                if (lane_sum && p.s_q <= 256) {
                    kernel = p.s_q == 128
                        ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, false, false,
                            false, true, false, ProbabilityLayout::Matrix, false, false, false, false, false, false,
                            WideStageRotation::None, 5, true, false, 0, false, false, PVWarpRotation::None, true>
                        : mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, false, false,
                            false, true, false, ProbabilityLayout::Matrix>;
                    break;
                }
                kernel = lane_sum
                    ? mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4, false, false, false, false, true>
                    : mega_fp8_decode_kernel<false, true, true, true, true, true, true, 4>;
                break;
            default:
                kernel = mega_fp8_decode_kernel<false, true, true, true, true, true, true>;
                break;
        }
    } else if (rows) {
        kernel = rotated_query
            ? mega_fp8_decode_kernel<false, true, true, true, true, true>
            : mega_fp8_decode_kernel<false, true, true, true, true>;
    }
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, shared));
    kernel<<<p.s_q, Threads, shared, p.stream>>>(prepared, width / 64, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run_fused_norm_rope_attn_rope_cast_decode_fp8(const Params& p) {
    launch_native_fp8<false>(p);
}

void run_fused_norm_rope_attn_rope_cast_decode_fp8_channelwise(const Params& p) {
    launch_native_fp8<true>(p);
}

void run_fused_norm_rope_attn_rope_cast_decode_v32_fp8(
        const Params& p, const SplitKVParams& split, bool qbf) {
    const bool h8 = p.h_q == 8;
    const int splits = split.num_splits ? split.num_sm_parts : 1;
    const bool split_heads = !h8 && splits == 1 && p.s_q <= 16;
    const int head_groups = split_heads ? 2 : 1;
    const int shared = h8 ? v32_shared_bytes<16>()
                       : split_heads ? v32_shared_bytes<32>() : v32_shared_bytes<64>();
    auto kernel = h8 ? mega_fp8_compact_std_kernel<true, 16, V32HeadDim, 8>
                     : split_heads ? mega_fp8_compact_std_kernel<true, 32, V32HeadDim>
                                   : mega_fp8_compact_std_kernel<true, 64, V32HeadDim>;
    // Partial KV unrolling is faster for large batches of short lists.
    if (!h8 && p.s_q >= 512 && p.topk <= 256)
        kernel = mega_fp8_compact_std_kernel<true, 64, V32HeadDim, 64, 4>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, shared));
    kernel<<<dim3(p.s_q * head_groups, splits), Threads, shared, p.stream>>>(
        V32Params{p, split, v32_kv_unit_mode(p), qbf}, (p.topk + 63) / 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Non-fused native D576 decode through the shared Mega loop. Returns false
// outside the H64 single-split shape so the caller keeps its own path.
bool try_v32_shared_decode(const flashmla::sparse_native_fp8::AttentionParams& params) {
    if (params.dim != V32HeadDim || params.heads != 64) return false;
    if (params.splits != 1 || params.qpr != 1) return false;
    if (params.queries <= 0 || params.kvrows <= 0) return false;
    if (params.width <= 0 || params.width > 2048 || params.width % 64 != 0) return false;
    // E4M3 only wins on the short fixed list; long lists keep the wide kernel,
    // while BF16 accepts both.
    if (params.width != 128 && !(params.qbf && params.width >= 512)) return false;
    if (params.queries < 2 * params.compute_units) return false;
    if (params.compute_units != 39) return false;
    if (params.maxima != nullptr) return false;
    if (params.extra != nullptr || params.extra_width != 0 || params.extra_rows != 0) return false;
    if (params.idx == nullptr) return false;
    // Single flat pool: contiguous [token, head, dim] Q in the native layout.
    if (params.qst != params.heads * params.dim || params.qsh != params.dim) return false;
    if (!params.q || !params.kv || !params.out || !params.lse) return false;
    if ((reinterpret_cast<uintptr_t>(params.q) & 15) || (reinterpret_cast<uintptr_t>(params.kv) & 15))
        return false;
    if (reinterpret_cast<uintptr_t>(params.out) & 7) return false;

    RawV32Params rp{};
    rp.q = params.q;
    rp.kv = params.kv;
    rp.indices = params.idx;
    rp.topk_length = params.lengths;
    rp.attn_sink = params.sink;
    rp.s_kv = params.kvrows;
    rp.s_q = params.queries;
    rp.h_q = params.heads;
    rp.topk = params.width;
    rp.stride_q_s_q = params.qst;
    rp.stride_indices_s_q = params.width;
    rp.q_scale = 1.f;
    rp.kv_scale = params.os;
    rp.sm_scale_log2 = params.scale;
    rp.lse = params.lse;
    rp.out = static_cast<cutlass::bfloat16_t*>(params.out);
    rp.lse_queries = params.lse_queries;
    rp.qbf = params.qbf;
    rp.stream = params.stream;

    const int shared = V32RawShared;
    auto kernel = mega_fp8_compact_std_kernel<true, 64, V32HeadDim, 64, 8, true>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, shared));
    kernel<<<dim3(params.queries, 1), Threads, shared, params.stream>>>(rp, 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

// Flatten only the selected 656-byte rows into the 576-byte native pool inside
// the same call, then run the unfused N128 wide scan with the fused Q
// preparation and channelwise FP8 epilogue.
void run_fused_norm_rope_attn_rope_cast_decode_v32_fp8_reuse(
        const Params& p, void* flat, void* bits, bool qbf) {
    TORCH_INTERNAL_ASSERT(p.s_kv > 0 && p.s_kv <= 2 * V32MarkWords * 32
        && p.page_block_size > 0 && p.s_q > 0 && p.topk > 0,
        "V3.2 reuse decode needs a bounded flat pool and non-empty grid");
    auto* marked = static_cast<unsigned int*>(bits);
    const int words = (p.s_kv + 31) / 32;
    clear_v32_bits<<<(words + 255) / 256, 256, 0, p.stream>>>(marked, words);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t total = int64_t(p.s_q) * p.topk;
    const auto* device = flashmla::sparse_native_fp8::device_properties();
    const bool wide_mark = !qbf && p.s_kv >= 65536 &&
        device != nullptr && device->max_threads >= 1024;
    auto mark = [&](int64_t offset, int64_t size, const int* done) {
        // Mid pool uses one or two groups of 39 CTAs by per-call size.
        // The large bitmap keeps two groups.
        const bool single_wave = words <= V32MarkWords && size < (int64_t(1) << 20);
        const int blocks = wide_mark ? (single_wave ? 39 : 78) : 128;
        const int threads = wide_mark ? 1024 : 256;
        if (words <= V32MarkWords)
            mark_v32_bits<V32MarkWords><<<blocks, threads, 0, p.stream>>>(p, marked, offset, size, done);
        else
            mark_v32_bits<2 * V32MarkWords><<<blocks, threads, 0, p.stream>>>(p, marked, offset, size, done);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    const bool high_reuse = !qbf && total >= (1LL << 22) && total >= 40LL * p.s_kv;
    if (high_reuse) {
        // Flag borrows flat[0] before pack, unmarked slots are never decoded.
        const int64_t split = int64_t(16) * p.s_kv;
        auto* done = reinterpret_cast<int*>(flat);
        mark(0, split, nullptr);
        verify_v32_bits<<<1, 256, 0, p.stream>>>(marked, done, p.s_kv);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        mark(split, total - split, done);
    } else {
        mark(0, total, nullptr);
    }
    const int kv_unit_mode = v32_kv_unit_mode(p);
    pack_v32_flat<<<int((int64_t(p.s_kv) + 31) / 32), 256, 0, p.stream>>>(
        p, static_cast<E4M3*>(flat), marked, kv_unit_mode);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    constexpr int WideShared = flashmla_fp8_std::WideScanSharedBytes;
    static_assert(V32HeadDim == 576);
    const bool partial_wide = (p.topk % 128) == 64;
    const int n_tiles = partial_wide ? (p.topk + 127) / 128 : p.topk / 128;
    using flashmla_fp8_std::resident_wide_scan_kernel;
    const bool aiu_q = !qbf && !partial_wide &&
        flashmla::sparse_native_fp8::aiu_q_eligible(
            p.topk, p.s_kv, p.h_q, p.d_qk, p.q, p.stride_q_s_q);
    auto kernel = resident_wide_scan_kernel<false, false, false, V32Params, WideFusedPolicy>(aiu_q);
    if (partial_wide) {
        kernel = resident_wide_scan_kernel<false, false, true, V32Params, WideFusedPolicy>();
    } else if (!qbf && p.s_kv >= V32MarkWords * 32) {
        kernel = resident_wide_scan_kernel<false, false, false, V32Params, WideFusedInterleavedPolicy>(aiu_q);
    }
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, WideShared));
    kernel<<<dim3(p.s_q), 256, WideShared, p.stream>>>(
        V32Params{p, SplitKVParams{}, 0, qbf}, static_cast<const E4M3*>(flat), p.indices,
        static_cast<cutlass::bfloat16_t*>(nullptr),
        p.sm_scale_log2, n_tiles, p.s_kv, p.kv_scale, p.h_q,
        nullptr, nullptr, p.attn_sink, p.topk_length, nullptr,
        0, nullptr, nullptr, nullptr, partial_wide ? p.topk : 0, 0, 1, 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
