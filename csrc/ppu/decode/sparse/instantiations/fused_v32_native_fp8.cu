#include "ppu/sparse/fused_v41.h"
#include <c10/cuda/CUDAException.h>
#include <limits>
#include "ppu/sparse_native_fp8_attention.cuh"
#include <hgrt/hggc_extend_fp16_functions.h>
#include "kerutils/common/api_compat.h"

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
constexpr int Shared = 64 * 512 * sizeof(float);

using flashmla::sparse_native_fp8::pack_v32_bf16_16;

// Round-nearest BF16 pair as a single 32-bit word (low half = v.x).
__device__ __forceinline__ uint32_t pack_bf16_pair(float2 v) {
    const __ppu_bfloat162 bf = FLASH_MLA_FLOATS2BF162_RN(v.x, v.y);
    return *reinterpret_cast<const uint32_t*>(&bf);
}

// Raw Q is native [token, head, 576] E4M3 (or BF16 converted when qbf) with
// no RoPE. Fused Q is BF16 [token, dim-major, head] with RoPE and dequant
// scale when qbf, otherwise already post-RoPE, q_scale-quantized native
// [token, head, 576] E4M3. All share the prefix/tail packing.
template<bool Raw, int Heads, int LogicalHeads, int Prefix, int QThreads = Threads,
         class P, class QTile, class TailTile>
__device__ __forceinline__ void prepare_v32_q(
    const P& p, int token, int head_group, QTile& sq, TailTile& tail, int tid,
    int active_heads = LogicalHeads) {
    const int64_t row = int64_t(token) * p.stride_q_s_q;
    [[maybe_unused]] const auto* bf16_base = static_cast<const cutlass::bfloat16_t*>(p.q);
    [[maybe_unused]] const auto* e4m3_base = static_cast<const E4M3*>(p.q);
    [[maybe_unused]] const auto* rope = (!Raw && p.qbf)
        ? p.cos_sin_cache + int64_t(p.token_positions[token]) * 64 : nullptr;
    [[maybe_unused]] const float inv_scale = (!Raw && p.qbf) ? 1.f / p.q_scale : 1.f;
    CUTE_UNROLL
    for (int chunk = tid; chunk < Heads * (V32HeadDim / 16); chunk += QThreads) {
        const int head = chunk % Heads;
        const int dim = chunk / Heads * 16;
        cute::uint128_t packed{};
        if (head < active_heads) {
            const int h = head_group * LogicalHeads + head;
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
    // Masked rows zero-fill both the NoPE tile and the scale/RoPE tail.
    const int id = ids[row];
    const bool valid = id >= 0;
    const int index = valid ? id : 0;

    int64_t offset;
    if (unit_mode != 0) {
        // Valid ids already hold 16-byte-unit offsets for the flat or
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
    auto copy = [valid](const uint8_t* from, void* to) {
        cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(from),
            *reinterpret_cast<cute::uint128_t*>(to), valid);
    };
    CUTE_UNROLL
    for (int dim = stripe; dim < DV; dim += 64) copy(src + dim, &stage(row, dim));
    if (stripe == 0) copy(src + DV, tail + row * 16);
    CUTE_UNROLL
    for (int i = 0; i < 2; ++i)
        copy(src + V32RopeOffset + 2 * stripe + i * 16, tail + 64 * 16 + tid * 32 + i * 16);
}

template<class KTile>
__device__ __forceinline__ void finish_v32_k(
    const Params& p, KTile& stage, const uint8_t* tail, const int* ids, int tid) {
    const int row = tid / 4, stripe = (tid & 3) * 16;
    const bool valid = ids[row] >= 0;
    const float inv_scale = 1.f / p.kv_scale;
    const float scale = reinterpret_cast<const float*>(tail)[tid] * inv_scale;
    // Zero-filled lanes must not force valid neighbours onto the FP32 path.
    const bool half_product = (__float_as_uint(scale) & 0x7fffffu) == 0 &&
        scale >= 0x1p-14f && scale <= 128.f;
    const bool use_half = __all_sync(0xffffffffu, half_product || !valid);
    const auto* rope = reinterpret_cast<const cutlass::bfloat16_t*>(tail + 64 * 16 + tid * 32);
    *reinterpret_cast<cute::uint128_t*>(&stage(row, DV + stripe)) = pack_v32_bf16_16(rope, inv_scale);

    // The gather already placed NoPE bytes in their final shared-memory layout.
    // A unit multiplier leaves this lane's entire 128-channel block unchanged.
    if (scale == 1.f || !valid) return;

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
        // Read every chunk before writing any back, so the shared loads
        // issue as one burst instead of interleaving with the stores.
        cute::uint128_t loaded[V32ScaleWidth / 16];
        CUTE_UNROLL
        for (int i = 0; i < V32ScaleWidth / 16; ++i) loaded[i] = *chunk(i);
        CUTE_UNROLL
        for (int i = 0; i < V32ScaleWidth / 16; ++i)
            *chunk(i) = pack_v32_nope_16<true>(loaded[i], scale);
    } else {
#pragma unroll 2
        for (int i = 0; i < V32ScaleWidth / 16; ++i)
            *chunk(i) = pack_v32_nope_16<false>(*chunk(i), scale);
    }
}

// The QK N warps own complementary 16-column halves of a PV K32 atom.
// Pack the two half-fragments directly into the reader's lane order.
template<class Traits, int BM, int ScoreValues, class Scores>
__device__ __forceinline__ void publish_pv_fragments(
    Scores& scores, E4M3* shared_p, float* sums, int lane, int wm, int wn,
    int r0, int r1, float mx0, float mx1, float scale_log2) {
    static_assert((ScoreValues == 16 && Traits::QKWarpN == 2) ||
                  (ScoreValues == 8 && Traits::QKWarpN == 4));
    float partial[2] = {};
    uint16_t pairs[ScoreValues / 2];
    auto save_pair = [&](int e, uint16_t word) { pairs[e / 2] = word; };
    flashmla_fp8_std::quantize_probability<Traits, ScoreValues, true>(
        scores, partial, mx0, mx1, scale_log2, save_pair);
    CUTE_UNROLL
    for (int k = 0; k < ScoreValues / 8; ++k) {
        const int pair = Traits::QKWarpN == 4 ? wn / 2 + 2 * k : k;
        const uint2 fragment{
            uint32_t(pairs[k * 4]) | (uint32_t(pairs[k * 4 + 2]) << 16),
            uint32_t(pairs[k * 4 + 1]) | (uint32_t(pairs[k * 4 + 3]) << 16)};
        const int offset = ((wm * 2 + pair) * 32 + lane) * 16 + (wn & 1) * 8;
        *reinterpret_cast<uint2*>(shared_p + offset) = fragment;
    }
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

// b16 transpose returns two adjacent V channels. Arrange the K bytes in the
// same order as publish_pv_fragments. The n permutation is undone on output.
template<int Heads, class PFragment, class PVMma, class Output>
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
                CUTE_UNROLL
                for (int m = 0; m < Heads / 16; ++m)
                    cute::gemm(mpv, rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
            }
        }
    }
}

template<class PFragment, class PVMma, class Output>
__device__ __forceinline__ void accumulate_pv_64_heads(
    E4M3* shared_k, const E4M3* shared_p, PFragment& rP, PVMma mpv, Output& acc_o) {
    const int lane = threadIdx.x % 32;
    // Packed PV uses warp-uniform column tiles. Keep their addresses scalar.
    const int warp = UNIF(threadIdx.x / 32);
    using VLoad = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, 64, 32, true, true, 8>;
    auto slice = mpv.get_slice(threadIdx.x);
    auto rV = slice.partition_fragment_B(
        make_tensor(make_smem_ptr(shared_k), Layout<Shape<_512, _64>, Stride<_1, _512>>{}));
    uint32_t lower[2][2][4], upper[2][2][4];
    // Each V load supplies a pair of columns. Visit both columns before
    // moving to the next head fragment, keeping their independent MMA chains live.
    // Start K32 panel 1 after twelve panel-0 updates. The four overlapping
    // chains target different head/column fragments and preserve each dot product's K order.
    auto scheduled_packet = [](int step) {
        if (step < 12 || step >= 20) return step;
        const int offset = step - 12;
        return ((offset & 1) ? 16 : 12) + offset / 2;
    };
    CUTE_UNROLL
    for (int step = -1; step < 32; ++step) {
        const int next = scheduled_packet(step + 1);
        if (next < 32 && next % 8 == 0) {
            const int k = next / 16, pair = (next / 8) % 2;
            VLoad::copy(lower[k][pair], shared_k, k * 32, pair * 16, warp);
            VLoad::copy(upper[k][pair], shared_k, k * 32 + 16, pair * 16, warp);
        }
        if (next < 32 && next % 16 < 8 && next % 2 == 0) {
            const int k = next / 16, m = (next % 8) / 2;
            *reinterpret_cast<uint4*>(&rP(0, m, k)) =
                reinterpret_cast<const uint4*>(shared_p)[(m * 2 + k) * 32 + lane];
        }
        if (step >= 0) {
            const int packet = scheduled_packet(step);
            const int k = packet / 16, m = (packet % 8) / 2, n = ((packet / 8) % 2) * 2 + packet % 2;
            if (m == 0) {
                const auto* lo = lower[k][n / 2] + (n % 2) * 2;
                const auto* hi = upper[k][n / 2] + (n % 2) * 2;
                auto* v = reinterpret_cast<uint32_t*>(&rV(0, n, k));
                v[0] = __byte_perm(lo[0], lo[1], 0x6420);
                v[1] = __byte_perm(hi[0], hi[1], 0x6420);
                v[2] = __byte_perm(lo[0], lo[1], 0x7531);
                v[3] = __byte_perm(hi[0], hi[1], 0x7531);
            }
            cute::gemm(mpv, rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
        }
    }
}

template<int Heads, int LogicalHeads = Heads, bool StoreBF16 = false, bool WidePV = false,
         int Warps = 8, class Output, class Stage, int ScaleCount>
__device__ __forceinline__ void normalize_direct_pv(
    const Output& output, Stage& stage, const float (&row_scales)[ScaleCount], int lane, int warp,
    int active_heads = LogicalHeads) {
    static_assert(LogicalHeads <= Heads && (LogicalHeads + 7) / 8 <= ScaleCount);
    CUTE_UNROLL
    for (int n = 0; n < 32 / Warps; ++n) {
        const int dim = (WidePV ? warp * 32 + (n & 1) * 16 + (n >> 1) * (Warps * 32)
                                : warp * 64 + n * 16) + (lane & 3) * 4;
        CUTE_UNROLL
        for (int m = 0; m < (LogicalHeads + 15) / 16; ++m) {
            CUTE_UNROLL
            for (int half = 0; half < 2; ++half) {
                if (16 * m + 8 * half >= LogicalHeads) continue;
                const int head = 16 * m + lane / 4 + 8 * half;
                if (head >= active_heads) continue;
                const float scale = row_scales[m * 2 + half];
                const int j = 2 * half;
                if constexpr (StoreBF16) {
                    *reinterpret_cast<uint2*>(&stage(head, dim)) = make_uint2(
                        pack_bf16_pair(make_float2(output(j, m, n) * scale, output(j + (WidePV ? 1 : 4), m, n) * scale)),
                        pack_bf16_pair(make_float2(output(j + (WidePV ? 4 : 1), m, n) * scale, output(j + 5, m, n) * scale)));
                } else {
                    *reinterpret_cast<float4*>(&stage(head, dim)) = make_float4(
                        output(j, m, n) * scale, output(j + 4, m, n) * scale,
                        output(j + 1, m, n) * scale, output(j + 5, m, n) * scale);
                }
            }
        }
    }
}

// Each scale covers eight heads of 512 channels. V3.2 normalizes and
// quantizes directly in PV registers, with no inverse output rotation.
template<int Groups, bool WidePV, bool DirectBF16, int Warps = 8, bool ConsumerOnly = false,
         unsigned BarrierFc = 15u, class Output, int ScaleCount>
__device__ __forceinline__ void store_v32_fragment(
    const Params& p, int token, int head_group, Output& acc, const float (&rs)[ScaleCount],
    char* scratch, int warp, int lane) {
    static_assert(Groups <= ScaleCount);
    if constexpr (DirectBF16) {
        constexpr int Heads = Groups * 8;
        auto* dst = reinterpret_cast<cutlass::bfloat16_t*>(p.out_fp8)
            + (int64_t(token) * p.h_q + int64_t(head_group) * Heads) * DV;
        auto out = make_tensor(make_gmem_ptr(dst), Shape<Int<Heads>, Int<DV>>{}, GenRowMajor{});
        return normalize_direct_pv<Heads, Heads, true, WidePV, Warps>(acc, out, rs, lane, warp);
    }
    auto* partial = reinterpret_cast<float*>(scratch);
    auto* inverses = partial + Warps * Groups;
    const int tid = warp * 32 + lane;
    constexpr bool FoldNormalization = ConsumerOnly || WidePV;
    [[maybe_unused]] float group_max[Groups];
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        float maximum = 0.f;
        CUTE_UNROLL
        for (int n = 0; n < 32 / Warps; ++n) {
            if constexpr (FoldNormalization) {
                const float absolute = fmaxf(fmaxf(fabsf(acc(j, m, n)), fabsf(acc(j + 4, m, n))),
                                             fmaxf(fabsf(acc(j + 1, m, n)), fabsf(acc(j + 5, m, n))));
                maximum = fmaxf(maximum, absolute);
            } else {
                float2 a{acc(j, m, n) * rs[g], acc(j + 4, m, n) * rs[g]};
                float2 b{acc(j + 1, m, n) * rs[g], acc(j + 5, m, n) * rs[g]};
                acc(j, m, n) = a.x;
                acc(j + 4, m, n) = a.y;
                acc(j + 1, m, n) = b.x;
                acc(j + 5, m, n) = b.y;
                const float absolute = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                                             fmaxf(fabsf(b.x), fabsf(b.y)));
                maximum = fmaxf(maximum, absolute);
            }
        }
        // Apply the per-head factor before the warp reduction mixes heads.
        if constexpr (FoldNormalization) maximum *= rs[g];
        // Nonnegative FP32 values have the same ordering as unsigned bits.
        maximum = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(maximum)));
        if constexpr (FoldNormalization) group_max[g] = maximum;
        else if (lane == 0) partial[g * Warps + warp] = maximum;
    }
    if constexpr (FoldNormalization) {
        if (lane == 0) {
            CUTE_UNROLL
            for (int g = 0; g < Groups; ++g) partial[g * Warps + warp] = group_max[g];
        }
    }
    if constexpr (ConsumerOnly) __ppu_barrier_sync(13, 256, BarrierFc);
    else __syncthreads();
    const int64_t group_base = int64_t(token) * p.n_wv_group + int64_t(head_group) * Groups;
    constexpr bool full_warps = (Warps * Groups) % 32 == 0;
    if (tid < ((Warps * Groups + 31) & ~31)) {
        float maximum;
        if constexpr (full_warps) maximum = partial[tid];
        else maximum = tid < Warps * Groups ? partial[tid] : 0.f;
        CUTE_UNROLL
        for (int d = Warps / 2; d > 0; d /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        if ((lane & (Warps - 1)) == 0 && (full_warps || tid < Warps * Groups)) {
            const float scale = fmaxf(maximum, 1e-4f) / 448.f;
            inverses[tid / Warps] = 1.f / scale;
            reinterpret_cast<float*>(p.out_sf)[group_base + tid / Warps] = scale;
        }
    }
    if constexpr (ConsumerOnly) __ppu_barrier_sync(13, 256, BarrierFc);
    else __syncthreads();
    auto* output = p.out_fp8 + group_base * 4096;
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        const float inv = FoldNormalization ? rs[g] * inverses[g] : inverses[g];
        CUTE_UNROLL
        for (int n = 0; n < 32 / Warps; ++n) {
            const int dim = (WidePV ? warp * 32 + (n & 1) * 16 + (n >> 1) * (Warps * 32)
                                    : warp * 64 + n * 16) + (lane & 3) * 4;
            const int offset = g * 4096 + (dim / 32) * 256 + (lane / 4) * 32 + (dim & 31);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
            if constexpr (FoldNormalization) {
                const int hi = __ppu_f322e4m3_rtte(acc(j + (WidePV ? 4 : 1), m, n) * inv,
                                                 acc(j + 5, m, n) * inv, 0, 0);
                *reinterpret_cast<uint32_t*>(output + offset) = __ppu_f322e4m3_rtte(
                    acc(j, m, n) * inv, acc(j + (WidePV ? 1 : 4), m, n) * inv, hi, 0);
                continue;
            }
#endif
            const uint32_t low = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(acc(j, m, n) * inv, acc(j + (WidePV ? 1 : 4), m, n) * inv));
            const uint32_t high = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(acc(j + (WidePV ? 4 : 1), m, n) * inv, acc(j + 5, m, n) * inv));
            *reinterpret_cast<uint32_t*>(output + offset) = low | (high << 16);
        }
    }
}

template<int Heads>
struct V32CompactTraits : flashmla_fp8_std::ScoreRows {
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

template<int Heads>
constexpr int v32_shared_bytes() {
    constexpr int pipeline_bytes = 2 * 64 * V32HeadDim + Heads * (V32HeadDim - 8 * 32)
        + Heads * 64 + V32CompactTraits<Heads>::MaxTopk * sizeof(int)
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
    if (p.cache_bytes != V32CacheBytes || p.s_kv <= 0 || p.page_block_size <= 0) return 0;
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

// A BF16 output pointer selects the raw single-pool decode contract in the
// same BM64 compact kernel that handles flat prefill and paged decode.
struct CompactV32Params : V32Params {
    cutlass::bfloat16_t* raw_out = nullptr;
    int lse_queries = 0;
};
// v32_shared_bytes<64>() minus the fused BF16-rope/per-row-scale tail; that tail
// (V32TailBytes) is a multiple of 256, so the result stays 256-aligned.
constexpr int V32RawShared = v32_shared_bytes<64>() - V32TailBytes;
static_assert(V32RawShared <= Shared);

// Flat decode and fused prefill both gather E4M3 rows. Four lanes move
// nine 16-byte vectors each; invalid indices zero-fill from safe row zero.
template<class KTile>
__device__ __forceinline__ void issue_raw_k(
    const Params& p, KTile& stage, const int* ids, int tid) {
    const int row = tid / 4, stripe = (tid & 3) * 16;
    if (row >= 64) return;
    const int index = ids[row];
    const auto* base = static_cast<const E4M3*>(p.kv);
    const E4M3* src = base + int64_t(index >= 0 ? index : 0) * p.stride_kv_s_kv;
    CUTE_UNROLL
    for (int dim = stripe; dim < V32HeadDim; dim += 64)
        cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(src + dim),
            *reinterpret_cast<cute::uint128_t*>(&stage(row, dim)), index >= 0);
}

// Flat fused attention shares the N128 QK and PV loop with flat native FP8 attention.
template<bool DirectBF16, int LogicalHeads>
struct WideFusedPolicy {
    static_assert(!DirectBF16 && (LogicalHeads == 64 || LogicalHeads == 48));
    static __device__ __forceinline__ bool interleave_gather(const V32Params& p) {
        return !p.qbf && p.s_kv >= 131072;
    }
    template <class QTile>
    static __device__ __forceinline__ void prepare_q(
        const V32Params& p, int token, int group, QTile& sQt, int tid) {
        prepare_v32_q<false, 64, LogicalHeads, 18>(p, token, group, sQt, sQt, tid);
    }

    // Natural-log LSE (empty row -> +inf) is independent of the output format.
    template <class Output, int ScaleCount>
    static __device__ __forceinline__ void store_out(
        const V32Params& p, int token, int group, Output& acc, const float (&rs)[ScaleCount],
        char* scratch, int warp, int lane, const float* run_max, const float* run_sum) {
        const int tid = warp * 32 + lane;
        if (tid < LogicalHeads && p.lse) {
            const float m = run_max[tid], s = run_sum[tid];
            p.lse[int64_t(token) * p.h_q + int64_t(group) * LogicalHeads + tid] =
                (s > 0.f) ? (m + log2f(s * (1.f / P_SCALE))) * 0.6931471805599453f : INFINITY;
        }
        if (p.output_format == OutputFormat::BF16)
            return store_v32_fragment<LogicalHeads / 8, true, true>(p, token, group, acc, rs, scratch, warp, lane);
        store_v32_fragment<LogicalHeads / 8, true, false>(p, token, group, acc, rs, scratch, warp, lane);
    }
};

template<int BM, int LogicalHeads, bool Flat, bool DirectBF16 = false, bool SplitBF16 = false,
         bool ByHead = false, bool DynamicSplit = false>
__device__ __forceinline__ void v32_compact_attention(const CompactV32Params& p) {
    constexpr int BN = 64, Prefix = 8, DQK = V32HeadDim;
    const int h_q = (BM == 64 && !Flat && LogicalHeads == 64) ? 64 : p.h_q;
    const float qk_scale_log2 = p.sm_scale_log2;
    using Traits = V32CompactTraits<BM>;
    static_assert(LogicalHeads <= BM && LogicalHeads >= BM - 16 && LogicalHeads > 0);
    static_assert(!ByHead || (DirectBF16 && !SplitBF16 && !DynamicSplit));
    static_assert(!DynamicSplit || (DirectBF16 && !SplitBF16));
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
    E4M3 *pQ = pK + KTILE;
    E4M3 *pQTail = pK + 2 * KTILE;
    E4M3 *pP = pQTail + BM * (DQK - Prefix * 32);
    int *sIdx = reinterpret_cast<int *>(pP + BM * BN);
    float *sf = reinterpret_cast<float *>(sIdx + Traits::MaxTopk);
    float *sPmax = sf, *sPsum = sf + 4 * BM, *sRunMax = sf + 8 * BM;
    float *sRunSum = sRunMax + BM, *sScale = sRunSum + BM;
    int *sFlag = reinterpret_cast<int *>(sScale + BM);

    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32;
    // Keep head groups adjacent to reuse KV, without the grid.y size limit.
    constexpr bool runtime_heads = BM == 16 && DirectBF16 && !ByHead;
    const int head_groups = runtime_heads ? 1 : h_q / LogicalHeads;
    const int block = int(blockIdx.x);  // Host grid.x is bounded by INT_MAX.
    const int q_token = ByHead ? block : block / head_groups;
    const int head_group = ByHead ? int(blockIdx.y) : block % head_groups;
    const int first_head = head_group * LogicalHeads;
    const int active_heads = runtime_heads ? h_q : LogicalHeads;

    const int main_length = p.topk_length ? max(0, min(p.topk, p.topk_length[q_token])) : p.topk;
    const int main_tiles = (main_length + BN - 1) / BN;
    const int splits = DirectBF16 && !SplitBF16 && !DynamicSplit ? 1 : int(gridDim.y);
    const int part = ByHead ? 0 : int(blockIdx.y);
    const int first_tile = main_tiles * part / splits;
    int active_tiles = max(1, main_tiles);
    const int64_t part_row = (int64_t(q_token) * splits + part) * h_q + first_head;
    if (splits > 1) {
        if (!DirectBF16 && part == 0 && head_group == 0 && tid == 0) {
            p.split.num_splits[q_token] = q_token * splits;
            if (q_token == p.s_q - 1) p.split.num_splits[p.s_q] = p.s_q * splits;
        }
        // Divide the live prefix on device so graph replay can change lengths.
        active_tiles = main_tiles * (part + 1) / splits - first_tile;
        if (!active_tiles) {
            // The combine kernel skips the output load for zero-weight parts.
            if (tid < active_heads) {
                if (p.max_logits) p.max_logits[part_row + tid] = -INFINITY;
                if constexpr (DirectBF16)
                    reinterpret_cast<float2*>(p.split.lse_accum)[part_row + tid] = make_float2(-INFINITY, 0.f);
                else
                    p.split.lse_accum[part_row + tid] = -INFINITY;
            }
            return;
        }
    }
    const int wm = wp % (BM / 16), wn = (wp % (QK_THREADS / 32)) / (BM / 16), mi = lane / 4;
    const int r0 = wm * 16 + mi, r1 = r0 + 8;
    Tensor sQt = make_tensor(make_smem_ptr(pQ), LayoutQ8{});
    Tensor sKt0 = make_tensor(make_smem_ptr(pK), LayoutK8{});
    Tensor sPt = make_tensor(make_smem_ptr(pP), LayoutP8{});
    const auto* indices = p.indices + int64_t(q_token) * p.stride_indices_s_q;
    // Fused V3.2 may pre-encode 16-byte-unit offsets so the gather skips the
    // page-stride multiply; raw keeps native row ids (invalid stays -1).
    const int unit_mode = p.kv_unit_mode;
    const int page_shift = unit_mode == 2 ? __ffs(p.page_block_size) - 1 : 0;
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

    MmaQK mqk;
    auto tqk = mqk.get_slice(tid % QK_THREADS);
    MmaPV mpv;
    auto tpv = mpv.get_slice(tid);
    Tensor gOt = make_tensor(make_gmem_ptr(static_cast<cutlass::bfloat16_t*>(nullptr)),
        Shape<Int<BM>, Int<DV>>{}, GenRowMajor{});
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
    auto* raw_tail = reinterpret_cast<uint8_t*>(sFlag + 4);
    const bool raw = !DirectBF16 && BM == 64 && Flat && p.raw_out != nullptr;
    const bool flat_kv = (BM == 64 || DirectBF16) ? Flat : p.cache_bytes == V32HeadDim;
    auto issue_K = [&](int t) {
        Tensor stage = make_tensor(make_smem_ptr(pK + (t & 1) * KTILE), LayoutK8{});
        const auto* tile_indices = sIdx + t * BN;
        if (flat_kv) issue_raw_k(p, stage, tile_indices, tid);
        else issue_v32_k(p, stage, raw_tail, tile_indices, tid, p.kv_unit_mode);
    };
    issue_K(0);
    cute::cp_async_fence();
    using TailLayout = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<DQK - Prefix * 32>>{}));
    auto tail = make_tensor(make_smem_ptr(pQTail), TailLayout{});
    // Overlap KV0 with Q packing. Only the register-resident prefix
    // uses the future KV1 slot. The tail goes straight to its final tile.
    bool q_ready = false;
    if constexpr (BM == 64 || DirectBF16) {
        if (!p.qbf) {
            const auto* q_src = static_cast<const E4M3*>(p.q)
                + int64_t(q_token) * p.stride_q_s_q + int64_t(first_head) * V32HeadDim;
            for (int i = tid; i < BM * (DQK / 16); i += Threads) {
                const int row = i / (DQK / 16);
                const int dim = i % (DQK / 16) * 16;
                auto* dst = dim < Prefix * 32
                    ? reinterpret_cast<cute::uint128_t*>(&sQt(row, dim))
                    : reinterpret_cast<cute::uint128_t*>(&tail(row, dim - Prefix * 32));
                if constexpr (LogicalHeads == BM && !runtime_heads) {
                    const auto* src = q_src + int64_t(row) * V32HeadDim + dim;
                    cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                        *reinterpret_cast<const cute::uint128_t*>(src), *dst, true);
                } else {
                    const bool valid = row < active_heads;
                    const auto* src = q_src + int64_t(valid ? row : 0) * V32HeadDim + dim;
                    cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                        *reinterpret_cast<const cute::uint128_t*>(src), *dst, valid);
                }
            }
            cute::cp_async_fence();
            cute::cp_async_wait<0>();
            q_ready = true;
        } else if (raw) {
            prepare_v32_q<true, BM, LogicalHeads, Prefix>(p, q_token, head_group, sQt, tail, tid);
            q_ready = true;
        }
    }
    if (!q_ready)
        prepare_v32_q<false, BM, LogicalHeads, Prefix>(p, q_token, head_group, sQt, tail, tid, active_heads);
    __syncthreads();
    auto finish_K = [&](int t) {
        Tensor stage = make_tensor(make_smem_ptr(pK + (t & 1) * KTILE), LayoutK8{});
        finish_v32_k(p, stage, raw_tail, sIdx + t * BN, tid);
    };
    CUTE_UNROLL
    for (int k = 0; k < Prefix; ++k)
        PPU_LDM((uint32_t *)&rQ(0, 0, k), qtsm0 + (k >> 1) * (BM * 4) + (k & 1) * 2, qk_lbo_a,
            qk_sbo_a);
    cute::cp_async_wait<0>();
    __syncthreads();
    if (!flat_kv) {
        finish_K(0);
        __syncthreads();
    }

    // The row owner keeps the true peak in a register. The shared running
    // maximum is rounded up for the power-of-two softmax correction.
    float peak = -INFINITY;
    for (int t = 0; t < active_tiles; ++t) {
        flashmla_fp8_std::prefetch_next_kv(issue_K, t, active_tiles);

        Tensor acc_s = tqk.partition_fragment_C(sPt);
        clear(acc_s);
        if (tid < QK_THREADS) {
            // Keep the Q prefix in registers while streaming the independent tail.
#define KADDR(kk) (ktsm0 + ((t & 1) * kstage) + ((kk) >> 1) * (BN * 4) + ((kk) & 1) * 2)
            auto load = [&](int k) {
                if (k >= Prefix)
                    PPU_LDM((uint32_t *)&rQ(0, 0, k), qtailtsm0 + ((k - Prefix) >> 1) * (BM * 4)
                        + ((k - Prefix) & 1) * 2, qk_lbo_a, qk_sbo_a);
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
#undef KADDR
            CUTE_UNROLL
            for (int e = 0; e < ScoreValues; ++e) {
                const int col = wn * 16 + (e / 8) * Traits::QKWarpN * 16 + (lane % 4) * 2 +
                                ((e >> 2) & 1) * 8 + (e & 1);
                const bool valid = sIdx[t * BN + col] >= 0;
                acc_s(e) = valid ? acc_s(e) : -INFINITY;
            }
            if (tid == 0)
                *sFlag = 0;

            flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(acc_s, sPmax, lane, wn, r0, r1);
        } // All participating QK warps reconverge before the block barrier.
        __syncthreads();
        if (tid < BM) {
            const float tile_max = flashmla_fp8_std::update_running_max<Traits, BM>(
                sPmax, sRunMax, sScale, sFlag, tid, qk_scale_log2, LogicalHeads == 8 || runtime_heads);
            if constexpr (BM != 64 || Flat) peak = fmaxf(peak, tile_max);
        }
        __syncthreads();

        if (tid < QK_THREADS) {
            const float mx0 = sRunMax[r0], mx1 = sRunMax[r1];
            publish_pv_fragments<Traits, BM, ScoreValues>(
                acc_s, pP, sPsum, lane, wm, wn, r0, r1, mx0, mx1, qk_scale_log2);
        }

        if (*sFlag) {
            flashmla_fp8_std::rescale_output<Traits, BM>(acc_o, sScale, mi);
        }
        if (t + 1 < active_tiles) cute::cp_async_wait<0>();
        __syncthreads();

        if (tid < BM) {
            flashmla_fp8_std::update_running_sum<Traits, BM, false>(sPsum, sRunSum, sScale, tid);
        }

        // H8 can convert the next stage before PV reads the current one.
        if constexpr (LogicalHeads == 8) {
            if (t + 1 < active_tiles && !flat_kv) finish_K(t + 1);
        }

        // Accumulate PV directly in the running output fragment.
        // Fragment storage follows the logical PV operand shape. Actual loads
        // transpose four-byte pieces from the swizzled KV stage into that shape.
        if constexpr (LogicalHeads == 64) {
            accumulate_pv_64_heads(pK + (t & 1) * KTILE, pP, rP, mpv, acc_o);
        } else {
            accumulate_pv_direct<((LogicalHeads + 15) / 16) * 16>(
                pK + (t & 1) * KTILE, pP, rP, mpv, acc_o);
        }

        if (t + 1 < active_tiles) {
            if constexpr (LogicalHeads != 8) {
                if (!flat_kv) finish_K(t + 1);
            }
            __syncthreads();
        }
    }
    if (SplitBF16 || (DynamicSplit && splits > 1)) {
        // A large logit can hide the count in a rounded LSE.
        if (tid < active_heads) {
            reinterpret_cast<float2*>(p.split.lse_accum)[part_row + tid] =
                make_float2(sRunMax[tid], sRunSum[tid]);
            if (p.max_logits)
                p.max_logits[part_row + tid] = sRunSum[tid] > 0.f ? peak * float(M_LN2) : -INFINITY;
        }
        float ones[BM / 8];
        CUTE_UNROLL
        for (int j = 0; j < BM / 8; ++j) ones[j] = 1.f;
        auto partial = make_tensor(make_gmem_ptr(p.split.o_accum + part_row * DV),
            Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
        return normalize_direct_pv<BM, LogicalHeads>(acc_o, partial, ones, lane, wp, active_heads);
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
        if (splits == 1 && p.attn_sink && row < active_heads) {
            // s is P_SCALE * sum(exp2(logit - running_max)). attn_sink is in
            // natural-log space, matching sparse_prefill_fwd's public contract.
            const float sink_log2 = p.attn_sink[first_head + row] * 1.4426950408889634f;
            s += exp2f(sink_log2 - sRunMax[row] + LOG2_P_SCALE);
        }
        return (s > 0.f && s == s) ? (p.kv_scale / s) : 0.f;
    };
    float rs[BM / 8];
    if constexpr (BM == 64) {
        if (tid < BM) sScale[tid] = row_scale(tid);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) rs[j] = sScale[j * 8 + mi];
    } else {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) rs[j] = row_scale(j * 8 + mi);
    }

    if (raw) {
        if (tid < LogicalHeads) {
            const float sum = sRunSum[tid];
            // Native flat contract: base-2 LSE, -inf for an empty row, no sink.
            flashmla::sparse_native_fp8::store_lse(p.lse, q_token,
                first_head + tid, p.h_q, p.lse_queries,
                sum > 0.f ? sRunMax[tid] + log2f(sum / P_SCALE) : -INFINITY);
        }
        auto out = make_tensor(make_gmem_ptr(p.raw_out + part_row * DV),
            Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
        normalize_direct_pv<BM, LogicalHeads, true>(acc_o, out, rs, lane, wp);
        return;
    }
    if (tid < active_heads) {
        const float sum = sRunSum[tid];
        float* lse = splits > 1 ? p.split.lse_accum : p.lse;
        if ((BM != 64 || Flat) && p.max_logits)
            p.max_logits[part_row + tid] = sum > 0.f ? peak * float(M_LN2) : -INFINITY;
        lse[part_row + tid] = sum > 0.f
            ? (sRunMax[tid] + log2f(sum / P_SCALE)) * float(M_LN2)
            : (splits > 1 ? -INFINITY : INFINITY);
    }
    if constexpr (DirectBF16) {
        auto* dst = reinterpret_cast<cutlass::bfloat16_t*>(p.out_fp8) + part_row * DV;
        auto out = make_tensor(make_gmem_ptr(dst), Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
        normalize_direct_pv<BM, LogicalHeads, true>(acc_o, out, rs, lane, wp, active_heads);
    } else if (splits > 1) {
        auto partial = make_tensor(make_gmem_ptr(p.split.o_accum + part_row * DV),
            Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
        normalize_direct_pv<BM, LogicalHeads>(acc_o, partial, rs, lane, wp);
    } else {
        store_v32_fragment<LogicalHeads / 8, false, false>(p, q_token, head_group, acc_o, rs, smem, wp, lane);
    }
}

template<int BM, int LogicalHeads = BM>
__global__ __launch_bounds__(Threads, 2)
void v32_fp8_bf16_output_kernel(CompactV32Params p) {
    v32_compact_attention<BM, LogicalHeads, true, true, false, false, LogicalHeads != 64>(p);
}

// Keep the choice on device so one graph can replay with mixed and changing lengths.
__device__ __forceinline__ bool split_v32_heads(const Params& p, int token) {
    return p.topk_length && p.topk_length[token] <= flashmla::sparse_native_fp8::V32HeadSplitKeys;
}

__global__ __launch_bounds__(Threads, 2)
void v32_fp8_bf16_split_kernel(CompactV32Params p) {
    // Short rows split heads instead of KV. Fit the head groups in one wave
    // on 39 CUs, and write disjoint BF16 outputs without partials.
    if (!split_v32_heads(p, blockIdx.x))
        return v32_compact_attention<64, 64, true, true, true>(p);
    if (4 * p.s_q <= 39 && gridDim.y >= 4) {
        if (blockIdx.y < 4) v32_compact_attention<16, 16, true, true, false, true>(p);
    } else if (blockIdx.y < 2) {
        v32_compact_attention<32, 32, true, true, false, true>(p);
    }
}

template<int BM, int LogicalHeads = BM>
__global__ __launch_bounds__(Threads, 2)
void v32_fp8_compact_kernel(CompactV32Params p) {
    if constexpr (BM == 64) {
        if (p.raw_out || p.cache_bytes == V32HeadDim)
            return v32_compact_attention<BM, LogicalHeads, true>(p);
    }
    v32_compact_attention<BM, LogicalHeads, false>(p);
}

struct WideKimi96WI {
    static constexpr unsigned kTsmBarFc = 1u;
    static constexpr int BM = 96, BN = 128, BlockThreads = 512, RoleThreads = 256;
    static constexpr int PReady = 4, ConsSync = 10, QPrefixDone = 11, ProdSync = 12, ScaleReady = 13;
    static constexpr int QPrefix = 12;
    static constexpr int KHalfRows = 64, KHalfTile = KHalfRows * V32HeadDim, KSlots = 5;
    static constexpr int QTailDims = V32HeadDim - QPrefix * 32;
    static constexpr int MaxTopk = 2176, LiveTileCapacity = 20, PTile = BM * BN;
    static_assert(MaxTopk / BN <= LiveTileCapacity && BM * QPrefix * 32 <= KHalfTile);
    static constexpr int SharedBytes = (KSlots * KHalfTile + BM * QTailDims + 2 * PTile +
        2 * MaxTopk * sizeof(int) + 13 * BM * sizeof(float) + 10 * sizeof(unsigned) + 2 * LiveTileCapacity + 255) / 256 * 256;
    using MmaQK = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_2, _4, _1>>, Tile<_32, _64, _32>>;
    using MmaPV = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_1, _8, _1>>, Tile<_16, Layout<Shape<_16, _8, _2>, Stride<_1, _32, _16>>, _32>>;
};
static_assert(WideKimi96WI::SharedBytes == 249856);

template<class Output>
__device__ __forceinline__ void wide_kimi96_output_inverses(
    Output& acc, const float* sScale_cur, float* sFinalAlpha, float* scratch,
    float* out_sf, int warp, int lane) {
    using T = WideKimi96WI;
    constexpr int Groups = T::BM / 8, Warps = T::RoleThreads / 32;
    const float* lane_scales = sScale_cur + (lane >> 2);
    float sc[Groups];
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) sc[g] = lane_scales[g * 8];
    float group_max[Groups];
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        float maximum = fmaxf(fmaxf(fabsf(acc(j, m, 0)), fabsf(acc(j + 4, m, 0))),
                              fmaxf(fabsf(acc(j + 1, m, 0)), fabsf(acc(j + 5, m, 0))));
        CUTE_UNROLL
        for (int n = 1; n < 32 / Warps; ++n) {
            const float absolute = fmaxf(fmaxf(fabsf(acc(j, m, n)), fabsf(acc(j + 4, m, n))),
                                         fmaxf(fabsf(acc(j + 1, m, n)), fabsf(acc(j + 5, m, n))));
            maximum = fmaxf(maximum, absolute);
        }
        maximum *= sc[g];
        group_max[g] = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(maximum)));
    }
    if (lane == 0) {
        CUTE_UNROLL
        for (int g = 0; g < Groups; ++g) scratch[g * Warps + warp] = group_max[g];
    }
    __ppu_barrier_sync(T::ConsSync, T::RoleThreads, T::kTsmBarFc);
    const int tid = warp * 32 + lane;
    if (tid < Groups * Warps) {
        float maximum = scratch[tid];
        const float cur_scale = sScale_cur[tid];
        CUTE_UNROLL
        for (int d = Warps / 2; d; d /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        const float scale = fmaxf(maximum, 1e-4f) / 448.f;
        if ((lane & (Warps - 1)) == 0) out_sf[unsigned(tid) >> 3] = scale;
        sFinalAlpha[tid] = cur_scale * (1.f / scale);
    }
}

template<bool BF16, class Output>
__device__ __forceinline__ void store_wide_kimi96_output(
    uint8_t* output, const Output& acc, int warp, int lane) {
    using T = WideKimi96WI;
    constexpr int Warps = T::RoleThreads / 32;
    const unsigned lane_col = (unsigned(lane) & 3u) * 4;
    const unsigned head = unsigned(lane) / 4;
    const unsigned dst = BF16 ? (head * DV + unsigned(warp) * 32 + lane_col) * 2
                              : unsigned(warp) * 256 + head * 32 + lane_col;
    auto* first_col = output + dst;
    CUTE_UNROLL
    for (int n = 0; n < 32 / Warps; ++n) {
        const int offset = BF16 ? (n & 1) * 32 + (n >> 1) * (Warps * 64)
                                : (n & 1) * 16 + (n >> 1) * (Warps * 256);
        auto* col_out = first_col + offset;
        CUTE_UNROLL
        for (int g = 0; g < T::BM / 8; ++g) {
            const int m = g / 2, j = 2 * (g & 1);
            const float a = acc(j, m, n), b = acc(j + 1, m, n), c = acc(j + 4, m, n), d = acc(j + 5, m, n);
            if constexpr (BF16) {
                *reinterpret_cast<uint2*>(col_out + g * 8192) = make_uint2(
                    pack_bf16_pair(make_float2(a, b)), pack_bf16_pair(make_float2(c, d)));
            } else {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
                const int hi = __ppu_f322e4m3_rtte(c, d, 0, 0);
                *reinterpret_cast<uint32_t*>(col_out + g * 4096) = __ppu_f322e4m3_rtte(a, b, hi, 0);
#else
                const uint32_t lo = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(a, b));
                const uint32_t hi = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(c, d));
                *reinterpret_cast<uint32_t*>(col_out + g * 4096) = lo | (hi << 16);
#endif
            }
        }
    }
}

template<class QTile, class TailTile>
__device__ __forceinline__ void prepare_wide_kimi96_q(
    const V32Params& p, int token, QTile& prefix, TailTile& tail, int tid) {
    using T = WideKimi96WI;
    const auto* q = static_cast<const cutlass::bfloat16_t*>(p.q) + int64_t(token) * p.stride_q_s_q;
    const auto* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    const float inv_scale = 1.f / p.q_scale;
#pragma unroll 1
    for (int chunk = tid; chunk < T::BM * (V32HeadDim / 16); chunk += T::BlockThreads) {
        const int head = chunk % T::BM, dim = chunk / T::BM * 16;
        const auto* src = reinterpret_cast<const __ppu_bfloat162*>(q + dim * T::BM + head * 16);
        auto* dst = dim < T::QPrefix * 32 ? &prefix(head, dim) : &tail(head, dim - T::QPrefix * 32);
        auto* dst32 = reinterpret_cast<uint32_t*>(dst);
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            auto u = FLASH_MLA_BF1622FLOAT2(src[2 * w]);
            auto v = FLASH_MLA_BF1622FLOAT2(src[2 * w + 1]);
            if (dim >= DV) {
                const int r = (dim - DV) / 2 + 2 * w;
                u = flashmla::sparse_native_fp8::rotate(u, rope[r], rope[32 + r]);
                v = flashmla::sparse_native_fp8::rotate(v, rope[r + 1], rope[33 + r]);
                u = FLASH_MLA_BF1622FLOAT2(FLASH_MLA_FLOATS2BF162_RN(u.x, u.y));
                v = FLASH_MLA_BF1622FLOAT2(FLASH_MLA_FLOATS2BF162_RN(v.x, v.y));
            }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
            const int high = __ppu_f322e4m3_rtte(v.x * inv_scale, v.y * inv_scale, 0, 0);
            dst32[w] = __ppu_f322e4m3_rtte(u.x * inv_scale, u.y * inv_scale, high, 0);
#else
            const uint32_t low = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(u.x * inv_scale, u.y * inv_scale));
            const uint32_t high = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v.x * inv_scale, v.y * inv_scale));
            dst32[w] = low | (high << 16);
#endif
        }
    }
}

__global__ __launch_bounds__(512, 1)
void v32_wide_kimi96_wi_kernel(V32Params p) {
    using T = WideKimi96WI;
    constexpr int BM = T::BM, BN = T::BN, NTHR = T::BlockThreads, RoleThreads = T::RoleThreads;
    constexpr int KHalfRows = T::KHalfRows, KHalfTile = T::KHalfTile, KSlots = T::KSlots;
    constexpr int QPrefix = T::QPrefix, QTailDims = T::QTailDims, PTILE = T::PTile, D = V32HeadDim;
    const unsigned thread = threadIdx.x;
    const int tid = thread, wp = thread >> 5, lane = thread & 31, mi = (thread & 31) >> 2;
    const int grid = int(gridDim.x);
    const int token0 = (p.s_q - 1) - int(blockIdx.x);
    extern __shared__ char smem[];
    auto* pK = reinterpret_cast<E4M3*>(smem);
    auto* pQTail = pK + KSlots * KHalfTile;
    auto* pP = pQTail + BM * QTailDims;
    auto* sIdx = reinterpret_cast<int*>(pP + 2 * PTILE);
    auto* sPmax = reinterpret_cast<float*>(sIdx + 2 * T::MaxTopk);
    auto* sPsum = sPmax + 4 * BM;
    auto* sFinalAlpha = sPsum + 4 * BM;
    auto* sAlpha = sFinalAlpha + BM;
    auto* sScale = sAlpha + 2 * BM;
    auto* sFlag = reinterpret_cast<unsigned*>(sScale + 2 * BM);
    auto* sMasks = sFlag + 2;
    auto* sFullMask = sMasks + 4;
    auto* sNumLive = reinterpret_cast<int*>(sFullMask + 2);
    auto* sLiveTiles = reinterpret_cast<uint8_t*>(sNumLive + 2);

    using KHalfLayout = decltype(tile_to_shape(AtomS8{}, Shape<Int<KHalfRows>, Int<D>>{}));
    using QPrefixLayout = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<QPrefix * 32>>{}));
    using QTailLayout = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<QTailDims>>{}));
    using PLayout = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<BN>>{}));
    auto sKHalf = make_tensor(make_smem_ptr(pK), KHalfLayout{});
    auto sQTail = make_tensor(make_smem_ptr(pQTail), QTailLayout{});
    auto sPt0 = make_tensor(make_smem_ptr(pP), PLayout{});

    constexpr int GatherLanes = 4, GatherWarps = RoleThreads / 32;
    static_assert(32 * GatherWarps / GatherLanes == KHalfRows);
    const int cwp = UNIF(wp & (GatherWarps - 1));
    using ProducerSetup = std::integral_constant<int, 2>;
    // Keep cold address calculations out of the register-heavy QK loop.
    auto remat_tid = [tid](int anchor) {
        unsigned cold_tid;
        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(cold_tid) : "r"(tid), "r"(anchor));
        return cold_tid - unsigned(anchor);
    };
    auto issue_K_half_slot = [&](int half, int tile, int slot_idx, const int* cur_idx, auto setup) {
        int gather_lane = lane, gather_wp = cwp;
        if constexpr (decltype(setup)::value == ProducerSetup::value) {
            const unsigned cold_tid = remat_tid(slot_idx);
            gather_lane = cold_tid & 31;
            gather_wp = UNIF((cold_tid >> 5) & (GatherWarps - 1));
        }
        const int row_in_half = (gather_lane / GatherLanes) * GatherWarps + gather_wp;
        const int row_in_tile = row_in_half + half * KHalfRows;
        const int id = cur_idx[tile * BN + row_in_tile];
        const bool valid = unsigned(id) < unsigned(p.s_kv);
        unsigned col = (gather_lane % GatherLanes) * 16;
        unsigned safe_id = valid ? unsigned(id) : 0u;
        if constexpr (decltype(setup)::value == std::true_type::value) {
            asm volatile("ppu.add.u32 %0, %0, %1;" : "+r"(col) : "r"(safe_id));
            col -= safe_id;
        }
        const auto* src = static_cast<const E4M3*>(p.kv) + uint64_t(safe_id) * D + col;
        auto* dst = pK + slot_idx * KHalfTile + sKHalf.layout()(row_in_half, col);
        auto copy = [&](int j) {
            PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                *reinterpret_cast<const cute::uint128_t*>(src + j * 64),
                *reinterpret_cast<cute::uint128_t*>(dst + j * 64 * KHalfRows), valid);
        };
        if constexpr (decltype(setup)::value != std::false_type::value) {
#pragma unroll 1
            for (int j = 0; j < D / 64; ++j) copy(j);
        } else {
            CUTE_UNROLL
            for (int j = 0; j < D / 64; ++j) copy(j);
        }
    };
    const bool producer = UNIF(wp) < GatherWarps;
    int h0 = 0, h1 = 1;
    const bool fast_indices = UNIF(
        !p.topk_length && (p.topk & (BN - 1)) == 0 &&
        ((unsigned(reinterpret_cast<uintptr_t>(p.indices)) & 15u) == 0) &&
        ((p.stride_indices_s_q & 3) == 0));
    if (producer) {
        auto issue_q = [&](int q_token, E4M3* q_prefix, auto unroll_inner) {
            const unsigned cold_tid = remat_tid(q_token);
            const int q_lane = cold_tid & 31;
            const int q_wp = UNIF((cold_tid >> 5) & (GatherWarps - 1));
            const int q_row0 = q_wp * 8 + (q_lane >> 2);
            const int q_col = (q_lane & 3) * 16;
            const auto* q_base = static_cast<const E4M3*>(p.q) + int64_t(q_token) * p.stride_q_s_q + q_row0 * D + q_col;
            auto* qp_ptr = q_prefix + QPrefixLayout{}(q_row0, q_col);
            auto* qt_ptr = pQTail + sQTail.layout()(q_row0, q_col);
            if constexpr (decltype(unroll_inner)::value) {
                int pass_lim = UNIF(q_wp < (BM - 64) / 8 ? 2 : 1);
                asm volatile("" : "+s"(pass_lim));
#pragma unroll 1
                for (int pass = 0; pass < pass_lim; ++pass) {
                    const auto* q_src = q_base + pass * (64 * D);
                    auto* qp = qp_ptr + pass * (64 * 64);
                    auto* qt = qt_ptr + pass * (64 * 64);
                    #pragma unroll 1
                    for (int j = 0; j < QPrefix / 2; ++j)
                        PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                            *reinterpret_cast<const cute::uint128_t*>(q_src + j * 64),
                            *reinterpret_cast<cute::uint128_t*>(qp + j * (64 * BM)));
                    CUTE_UNROLL
                    for (int j = 0; j < QTailDims / 64; ++j)
                        PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                            *reinterpret_cast<const cute::uint128_t*>(q_src + QPrefix * 32 + j * 64),
                            *reinterpret_cast<cute::uint128_t*>(qt + j * (64 * BM)));
                }
            } else {
                int lim = UNIF(q_wp < (BM - 64) / 8 ? 2 * (D / 64) : (D / 64));
                asm volatile("" : "+s"(lim));
                int pass = 0, j = 0;
#pragma unroll 1
                for (int it = 0; it < lim; ++it) {
                    auto* dst = j < QPrefix / 2
                        ? qp_ptr + pass * (64 * 64) + j * (64 * BM)
                        : qt_ptr + pass * (64 * 64) + (j - QPrefix / 2) * (64 * BM);
                    PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                        *reinterpret_cast<const cute::uint128_t*>(q_base + pass * (64 * D) + j * 64),
                        *reinterpret_cast<cute::uint128_t*>(dst));
                    if (++j == D / 64) { j = 0; ++pass; }
                }
            }
            cp_async_fence();
        };
        int scan_token = token0, scan_buf = 0;
        bool initial = true;
        bool prev_fast_prefetch = false;
        int p_slot = 0;
#pragma unroll 1
        for (;;) {
            auto* cur_idx = sIdx + scan_buf * T::MaxTopk;
            auto* cur_live = sLiveTiles + scan_buf * T::LiveTileCapacity;
            const int s2 = h1 == KSlots - 1 ? 0 : h1 + 1;
            auto* qpre_ptr = pK + s2 * KHalfTile;
            auto sQPrefix = make_tensor(make_smem_ptr(qpre_ptr), QPrefixLayout{});
            unsigned full_mask;
            int num_live;
            if (prev_fast_prefetch) {
                num_live = UNIF(sNumLive[scan_buf]);
                full_mask = UNIF(sFullMask[scan_buf]);
                cp_async_wait<0>();
                __ppu_barrier_sync(T::ProdSync, RoleThreads, T::kTsmBarFc);
            } else {
                unsigned live_mask = 1;
                if (scan_token >= 0) {
                    int load_tid = tid;
                    asm volatile("" : "+r"(load_tid) : "s"(scan_token));
                    const int length = p.topk_length ? max(0, min(p.topk, p.topk_length[scan_token])) : p.topk;
                    const unsigned tiles = max(1u, (unsigned(length) + BN - 1) / BN);
                    const auto* ids = p.indices + int64_t(scan_token) * p.stride_indices_s_q;
                    auto* masks = sMasks + scan_buf * 2;
                    if (fast_indices) {
                        const auto* src = reinterpret_cast<const char*>(ids);
                        auto* dst = reinterpret_cast<char*>(cur_idx);
#pragma unroll 1
                        for (int i = load_tid; i < p.topk / 4; i += RoleThreads) {
                            unsigned offset = (unsigned(i) & 1023u) * sizeof(uint128_t);
                            asm volatile("" : "+r"(offset));
                            PPU_CP_ASYNC_CACHEREADONLY<uint128_t>::copy(
                                *reinterpret_cast<const uint128_t*>(src + offset),
                                *reinterpret_cast<uint128_t*>(dst + offset));
                        }
                        cp_async_fence();
                        cp_async_wait<0>();
                    } else {
#pragma unroll 1
                        for (int i = load_tid; i < int(tiles * BN); i += RoleThreads) {
                            // Keep address widening inside the fallback loop on PPU.
                            static_assert(T::MaxTopk <= 4096);
                            const unsigned offset = (unsigned(i) & 4095u) * sizeof(int);
                            const auto* src = reinterpret_cast<const char*>(ids) + offset;
                            cur_idx[i] = i < length ? *reinterpret_cast<const int*>(src) : -1;
                        }
                    }
                    if (tid < 2) masks[tid] = 0;
                    __ppu_barrier_sync(T::ProdSync, RoleThreads, T::kTsmBarFc);
                    unsigned live = 0, full = 0;
                    unsigned scan_tid = tid;
                    asm volatile("" : "+r"(scan_tid));
#pragma unroll 1
                    for (int t = scan_tid >> 5; t < tiles; t += RoleThreads / 32) {
                        const int4 idx = reinterpret_cast<const int4*>(cur_idx + t * BN)[lane];
                        const unsigned ux = unsigned(idx.x), uy = unsigned(idx.y);
                        const unsigned uz = unsigned(idx.z), uw = unsigned(idx.w);
                        const unsigned lo = min(min(ux, uy), min(uz, uw));
                        const unsigned hi = max(max(ux, uy), max(uz, uw));
                        const unsigned flags = __reduce_or_sync(0xffffffffu,
                            unsigned(lo < unsigned(p.s_kv)) | (unsigned(hi >= unsigned(p.s_kv)) << 1));
                        live |= (flags & 1u) ? (1u << t) : 0u;
                        full |= (flags & 2u) ? 0u : (1u << t);
                    }
                    if (lane == 0) {
                        atomicOr(masks, live);
                        atomicOr(masks + 1, full);
                    }
                    __ppu_barrier_sync(T::ProdSync, RoleThreads, T::kTsmBarFc);
                    const unsigned valid_mask = UNIF(masks[0]);
                    full_mask = UNIF(masks[1]);
                    live_mask = valid_mask ? valid_mask : 1u;
                    num_live = __popc(live_mask);
                    if (tid < tiles && ((live_mask >> tid) & 1u))
                        cur_live[__popc(live_mask & ((1u << tid) - 1))] = uint8_t(tid);
                    if (tid == 0) {
                        sNumLive[scan_buf] = num_live;
                        sFullMask[scan_buf] = full_mask;
                    }
                }
                if (!initial) __ppu_barrier_arrive(T::ScaleReady + (scan_buf ^ 1), NTHR, T::kTsmBarFc);
                if (scan_token < 0) break;
                if (initial) issue_q(scan_token, qpre_ptr, std::false_type{});
                const int tile0 = __ffs(live_mask) - 1;
#pragma unroll 1
                for (int half = 0; half < 2; ++half)
                    issue_K_half_slot(half, tile0, half ? h1 : h0, cur_idx, ProducerSetup{});
                cp_async_fence();
                cp_async_wait<1>();
                __ppu_barrier_sync(T::ProdSync, RoleThreads, T::kTsmBarFc);
            }
            const int q_buf = scan_buf, token = scan_token, next_token = token - grid;
            const int gt = tid, wm = wp % 2, wn = wp / 2;
            const bool lo_owner = UNIF(wp) < 2;
            const bool hi_owner = (UNIF(wn) == 1) && ((lane & 3) < 2);
            auto owner_row_for = [](int gt) {
                return gt < 64
                    ? ((gt >> 2) & 7) + (gt & 1) * 8 + (gt / 32) * 16 + ((gt >> 1) & 1) * 32
                    : gt;
            };
            T::MmaQK mqk;
            auto tqk = mqk.get_slice(gt);
            constexpr int MFragments = 3, Ring = 2;
            auto rQRes = tqk.partition_fragment_A(sQPrefix);
            const int qtail_tsm = UNIF(int(reinterpret_cast<uintptr_t>(pQTail) / 16) + wm * 64);
            const float qk_scale = p.sm_scale_log2;
            int qpre_tsm = UNIF(int(reinterpret_cast<uintptr_t>(qpre_ptr) / 16) + wm * 64);
            const unsigned rt = remat_tid(token);
            int my_row = lo_owner
                ? owner_row_for(int(rt))
                : 64 + int((rt >> 5) & 1u) * 16 + int((rt & 31u) >> 2) + int(rt & 1u) * 8;
            int64_t row = int64_t(token) * BM + my_row;
            asm volatile("" : "+s"(qpre_tsm), "+&r"(my_row), "+&l"(row));
            CUTE_UNROLL
            for (int k = 0; k < QPrefix; ++k) {
                CUTE_UNROLL
                for (int m = 0; m < MFragments; ++m)
                    PPU_LDM(reinterpret_cast<uint32_t*>(&rQRes(0, m, k)),
                        qpre_tsm + (k / 2) * (BM * 4) + (k & 1) * 2 + m * 128, 1, 32);
            }
            if (!prev_fast_prefetch) cp_async_wait<0>();
            __ppu_wait_tsmcnt(0);
            if (initial) {
                __ppu_barrier_sync(T::QPrefixDone, NTHR, T::kTsmBarFc);
            } else {
                __ppu_barrier_sync(T::ProdSync, RoleThreads, T::kTsmBarFc);
                if (num_live > 1) {
                    issue_K_half_slot(0, cur_live[1], s2, cur_idx, ProducerSetup{});
                    cp_async_fence();
                }
            }
            const int row0 = wm * 16 + mi;
            const int col = wn * 16 + (lane & 3) * 2;
            const int base = int(sPt0.layout()(row0, StdPairedVLoad::column(col)));
            const int pmax_off = wn * BM + wm * 32 + lane;
            const int pmax_hi_off = wn * BM + 64 + row0;
            auto reduce_rows = [&](auto maximum, const float (&values)[6], float* dst) {
                constexpr bool IsMax = decltype(maximum)::value;
                const float first[4] = {values[0], values[1], values[2], values[3]};
                const float owner_tile = reduce_four_rows_to_owners<IsMax>(first, lane);
                if constexpr (IsMax) dst[pmax_off] = owner_tile;
                else if (UNIF(wn) != 0) dst[pmax_off] = owner_tile;
                CUTE_UNROLL
                for (int r = 0; r < 2; ++r) {
                    float v = values[4 + r];
                    const float peer1 = __shfl_xor_sync(0xffffffffu, v, 1);
                    if constexpr (IsMax) v = fmaxf(v, peer1);
                    else v += peer1;
                    const float peer2 = __shfl_xor_sync(0xffffffffu, v, 2);
                    if constexpr (IsMax) v = fmaxf(v, peer2);
                    else v += peer2;
                    if ((lane & 3) == 0) dst[pmax_hi_off + r * 8] = v;
                }
                return owner_tile;
            };
            __builtin_assume(num_live >= 1);
            float peak = -INFINITY, running_sum = 0.f;
            float owner_run_max = NEG_INF, owner_run_max_hi = NEG_INF;
#pragma unroll 1
            for (int step = 0; step < num_live; ++step) {
                const int slot = UNIF(p_slot);
                const int t = cur_live[step];
                auto acc_s = tqk.partition_fragment_C(sPt0);
                clear(acc_s);
                auto rQWindow = tqk.partition_fragment_A(make_tensor(make_smem_ptr(pQTail),
                    Shape<Int<BM>, Int<32 * Ring>>{}, GenRowMajor{}));
                auto rKWindow = tqk.partition_fragment_B(make_tensor(make_smem_ptr(pK),
                    Shape<Int<BN>, Int<32 * Ring>>{}, GenRowMajor{}));
                const int ktsm0 = UNIF(int(reinterpret_cast<uintptr_t>(pK + h0 * KHalfTile) / 16) + wn * 64);
                const int ktsm1 = UNIF(int(reinterpret_cast<uintptr_t>(pK + h1 * KHalfTile) / 16) + wn * 64);
                auto load = [&rQWindow, &rKWindow, ktsm0, ktsm1, qtail_tsm](auto slice) {
                    constexpr int k = decltype(slice)::value, r = k & 1;
                    const int ka0 = ktsm0 + (k / 2) * (KHalfRows * 4) + (k & 1) * 2;
                    const int ka1 = ktsm1 + (k / 2) * (KHalfRows * 4) + (k & 1) * 2;
                    PPU_LDM(reinterpret_cast<uint32_t*>(&rKWindow(0, 0, r)), ka0, 32, 1);
                    if constexpr (k >= QPrefix) {
                        constexpr int q = k - QPrefix;
                        const int qa = qtail_tsm + (q / 2) * (BM * 4) + (q & 1) * 2;
                        CUTE_UNROLL
                        for (int m = 0; m < MFragments; ++m) {
                            auto* dst = reinterpret_cast<uint32_t*>(&rQWindow(0, m, r));
                            PPU_LDM(dst, qa + m * 128, 1, 32);
                        }
                    }
                    PPU_LDM(reinterpret_cast<uint32_t*>(&rKWindow(0, 1, r)), ka1, 32, 1);
                };
                load(Int<0>{});
                load(Int<1>{});
                cute::for_each(make_int_sequence<D / 32>{}, [&](auto slice) {
                    constexpr int k = decltype(slice)::value, r = k & 1;
                    if constexpr (k < QPrefix) cute::gemm(mqk, rQRes(_, _, k), rKWindow(_, _, r), acc_s);
                    else cute::gemm(mqk, rQWindow(_, _, r), rKWindow(_, _, r), acc_s);
                    if constexpr (k + 2 < D / 32) load(Int<k + 2>{});
                });
                if (!((full_mask >> t) & 1u)) {
                    const int* tile_idx = cur_idx + t * BN;
                    CUTE_UNROLL
                    for (int n = 0; n < 2; ++n) {
                        CUTE_UNROLL
                        for (int e = 0; e < 8; e += 2) {
                            const int j = col + n * 64 + ((e & 4) ? 8 : 0);
                            float a0 = acc_s(e, 0, n), a1 = acc_s(e, 1, n), a2 = acc_s(e, 2, n);
                            float b0 = acc_s(e + 1, 0, n), b1 = acc_s(e + 1, 1, n), b2 = acc_s(e + 1, 2, n);
                            asm volatile(
                                "{ .reg .pred a, b; "
                                "ppu.setp.lt.u32 a, %6, %8; ppu.setp.lt.u32 b, %7, %8; "
                                "ppu.selp.b32 %0, %0, 0xff800000, a; ppu.selp.b32 %1, %1, 0xff800000, a; "
                                "ppu.selp.b32 %2, %2, 0xff800000, a; ppu.selp.b32 %3, %3, 0xff800000, b; "
                                "ppu.selp.b32 %4, %4, 0xff800000, b; ppu.selp.b32 %5, %5, 0xff800000, b; }"
                                : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(b0), "+f"(b1), "+f"(b2)
                                : "r"(unsigned(tile_idx[j])), "r"(unsigned(tile_idx[j + 1])), "r"(unsigned(p.s_kv)));
                            acc_s(e, 0, n) = a0; acc_s(e, 1, n) = a1; acc_s(e, 2, n) = a2;
                            acc_s(e + 1, 0, n) = b0; acc_s(e + 1, 1, n) = b1; acc_s(e + 1, 2, n) = b2;
                        }
                    }
                }
                float mx[2 * MFragments];
                CUTE_UNROLL
                for (int m = 0; m < MFragments; ++m) {
                    CUTE_UNROLL
                    for (int r = 0; r < 2; ++r) {
                        const int e = 2 * r;
                        const float lo = fmaxf(fmaxf(acc_s(e, m, 0), acc_s(e + 1, m, 0)),
                                               fmaxf(acc_s(e + 4, m, 0), acc_s(e + 5, m, 0)));
                        const float hi = fmaxf(fmaxf(acc_s(e, m, 1), acc_s(e + 1, m, 1)),
                                               fmaxf(acc_s(e + 4, m, 1), acc_s(e + 5, m, 1)));
                        mx[2 * m + r] = fmaxf(lo, hi);
                    }
                }
                reduce_rows(std::bool_constant<true>{}, mx, sPmax);
                if (gt == 0) sFlag[slot] = 0;
                __ppu_barrier_sync(T::ProdSync, RoleThreads, T::kTsmBarFc);
                const unsigned softmax_tid = remat_tid(step);
                const int row_base = int(softmax_tid & 63u);
                const int hi_row = 64 + int((softmax_tid >> 5) & 1u) * 16 + int((softmax_tid & 31u) >> 2) + int(softmax_tid & 1u) * 8;
                const float maximum = fmaxf(NEG_INF, fmaxf(fmaxf(sPmax[row_base], sPmax[BM + row_base]),
                                            fmaxf(sPmax[2 * BM + row_base], sPmax[3 * BM + row_base]))) * qk_scale;
                const float prev = owner_run_max, curr = fmaxf(prev, ceilf(maximum));
                owner_run_max = curr;
                const float maximum_hi = fmaxf(NEG_INF, fmaxf(fmaxf(sPmax[hi_row], sPmax[BM + hi_row]),
                                               fmaxf(sPmax[2 * BM + hi_row], sPmax[3 * BM + hi_row]))) * qk_scale;
                const float prev_hi = owner_run_max_hi, curr_hi = fmaxf(prev_hi, ceilf(maximum_hi));
                owner_run_max_hi = curr_hi;
                float owner_sc = 1.f;
                if (lo_owner) {
                    peak = fmaxf(peak, maximum);
                    owner_sc = prev == NEG_INF ? 1.f : exp2f(prev - curr);
                    sAlpha[slot * BM + my_row] = owner_sc;
                    if (owner_sc != 1.f) sFlag[slot] = 1;
                } else if (hi_owner) {
                    peak = fmaxf(peak, maximum_hi);
                    owner_sc = prev_hi == NEG_INF ? 1.f : exp2f(prev_hi - curr_hi);
                    sAlpha[slot * BM + hi_row] = owner_sc;
                    if (owner_sc != 1.f) sFlag[slot] = 1;
                }
                const float bias_lo = LOG2_P_SCALE - curr, bias_hi = LOG2_P_SCALE - curr_hi;
                float maxima[MFragments][2], sums[MFragments][2];
                maxima[0][0] = __shfl_sync(0xffffffffu, fmaxf(curr, NEG_INF), 0, 4);
                maxima[0][1] = __shfl_sync(0xffffffffu, fmaxf(curr, NEG_INF), 1, 4);
                maxima[1][0] = __shfl_sync(0xffffffffu, fmaxf(curr, NEG_INF), 2, 4);
                maxima[1][1] = __shfl_sync(0xffffffffu, fmaxf(curr, NEG_INF), 3, 4);
                maxima[2][0] = __shfl_sync(0xffffffffu, fmaxf(curr_hi, NEG_INF), 0, 4);
                maxima[2][1] = __shfl_sync(0xffffffffu, fmaxf(curr_hi, NEG_INF), 1, 4);
                auto* current_p = pP + slot * PTILE;
                CUTE_UNROLL
                for (int n = 0; n < 2; ++n) {
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m) {
                        uint16_t lo[2];
                        auto store = [&](int e, uint16_t pair) {
                            const int r = (e >> 1) & 1;
                            if ((e & 4) == 0) lo[r] = pair;
                            else *reinterpret_cast<uint32_t*>(current_p + base + m * 2048 + r * 512 + n * BM * 64) =
                                uint32_t(lo[r]) | (uint32_t(pair) << 16);
                        };
                        CUTE_UNROLL
                        for (int e = 0; e < 8; e += 2) {
                            const int r = ScoreRows::score_row_offset(e) != 0;
                            const float v0 = probability_weight<false>(acc_s(e, m, n), qk_scale, maxima[m][r]);
                            const float v1 = probability_weight<false>(acc_s(e + 1, m, n), qk_scale, maxima[m][r]);
                            const float pair_sum = v0 + v1;
                            if (n == 0 && e < 4) sums[m][r] = pair_sum;
                            else sums[m][r] += pair_sum;
                            store(e, flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v0, v1)));
                        }
                    }
                }
                float rows[2 * MFragments];
                CUTE_UNROLL
                for (int m = 0; m < MFragments; ++m) {
                    rows[2 * m] = sums[m][0];
                    rows[2 * m + 1] = sums[m][1];
                }
                const float owner_tile_sum = reduce_rows(std::bool_constant<false>{}, rows, sPsum);
                if (!initial && step == 0 && num_live > 1) cp_async_wait<0>();
                __ppu_barrier_sync(T::PReady + slot, NTHR, T::kTsmBarFc);
                if (lo_owner) {
                    const float sum = (owner_tile_sum + sPsum[BM + gt]) + (sPsum[2 * BM + gt] + sPsum[3 * BM + gt]);
                    running_sum = running_sum * owner_sc + sum;
                } else if (hi_owner) {
                    const float sum = (sPsum[hi_row] + sPsum[BM + hi_row]) + (sPsum[2 * BM + hi_row] + sPsum[3 * BM + hi_row]);
                    running_sum = running_sum * owner_sc + sum;
                }
                p_slot ^= 1;
                h0 = h0 + 2 >= KSlots ? h0 - (KSlots - 2) : h0 + 2;
                h1 = h1 + 2 >= KSlots ? h1 - (KSlots - 2) : h1 + 2;
            }
            const bool fast_prefetch = UNIF(fast_indices && next_token >= 0 && num_live >= 4);
            if (next_token >= 0) {
                const int s2_next = h1 == KSlots - 1 ? 0 : h1 + 1;
                issue_q(next_token, pK + s2_next * KHalfTile, std::true_type{});
            }
            if (lo_owner || hi_owner) {
                const float mx = lo_owner ? owner_run_max : owner_run_max_hi;
                if (p.max_logits) p.max_logits[row] = running_sum > 0.f ? peak * float(M_LN2) : -INFINITY;
                if (p.lse) p.lse[row] = running_sum > 0.f
                    ? (mx + log2f(running_sum / P_SCALE)) * float(M_LN2) : INFINITY;
                float sum = running_sum;
                if (p.attn_sink && running_sum > 0.f) {
                    // The positive sum has a clear sign bit; use it to prevent sink-address hoisting.
                    const unsigned sink_row = unsigned(my_row) ^ (__float_as_uint(running_sum) >> 31);
                    sum += exp2f(p.attn_sink[sink_row] * float(M_LOG2E) - mx + LOG2_P_SCALE);
                }
                sScale[q_buf * BM + my_row] = sum > 0.f ? p.kv_scale / sum : 0.f;
            }
            if (fast_prefetch) __ppu_barrier_arrive(T::ScaleReady + q_buf, NTHR, T::kTsmBarFc);
            prev_fast_prefetch = fast_prefetch;
            scan_token = next_token;
            scan_buf = q_buf ^ 1;
            initial = false;
        }
    } else {
        auto issue_K_half_slot_base = [&](int half, int idx_base, int slot_idx, auto setup, const int* next_idx = nullptr, int loaded_id = -1) {
            const int row_in_half = (lane / GatherLanes) * GatherWarps + cwp;
            const int row_in_tile = row_in_half + half * KHalfRows;
            const int id = decltype(setup)::value ? next_idx[idx_base + half * KHalfRows] : (half == 1 ? loaded_id : sIdx[idx_base + row_in_tile]);
            const bool valid = unsigned(id) < unsigned(p.s_kv);
            const unsigned col = (lane % GatherLanes) * 16;
            const unsigned safe_id = valid ? unsigned(id) : 0u;
            const auto* src = static_cast<const E4M3*>(p.kv) + uint64_t(safe_id) * D + col;
            auto* dst = pK + slot_idx * KHalfTile + sKHalf.layout()(row_in_half, col);
            auto copy = [&](int j) {
                PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                    *reinterpret_cast<const cute::uint128_t*>(src + j * 64),
                    *reinterpret_cast<cute::uint128_t*>(dst + j * 64 * KHalfRows), valid);
            };
            if constexpr (decltype(setup)::value) {
#pragma unroll 1
                for (int j = 0; j < D / 64; ++j) copy(j);
            } else {
                const uint32_t dst_addr = cast_smem_ptr_to_uint(dst);
                const int src_size = valid ? 16 : 0;
                static_assert(D == 576 && KHalfRows == 64);
                asm volatile(
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+0], [%1+0], 16, %2; "
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+4096], [%1+64], 16, %2; "
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+8192], [%1+128], 16, %2; "
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+12288], [%1+192], 16, %2; "
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+16384], [%1+256], 16, %2; "
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+20480], [%1+320], 16, %2; "
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+24576], [%1+384], 16, %2; "
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+28672], [%1+448], 16, %2; "
                    "ppu.cp.async" CUTE_PPU_CP_ASYNC_RO_MODIFIER ".shared.global.LLC::128B [%0+32768], [%1+512], 16, %2; "
                    :: "r"(dst_addr), "l"(src), "r"(src_size));
            }
        };
        int p_slot = 0;
#pragma unroll 1
        for (int q_iter = 0, token = token0; token >= 0; ++q_iter, token -= grid) {
            const bool initial = q_iter == 0;
            const int q_buf = q_iter & 1, next_token = token - grid;
            auto* cur_idx = sIdx + q_buf * T::MaxTopk;
            const auto* cur_live = sLiveTiles + q_buf * T::LiveTileCapacity;
            constexpr int MFragments = 6, VFragments = 4, VWidth = 256;
            const int ctid = tid - RoleThreads;
            T::MmaPV mpv;
            auto tpv = mpv.get_slice(ctid);
            auto acc_o = tpv.partition_fragment_C(make_tensor(make_gmem_ptr(p.out_fp8),
                Shape<Int<BM>, Int<DV>>{}, GenRowMajor{}));
            static_assert(size(acc_o) == 192);
            if (initial) __ppu_barrier_sync(T::QPrefixDone, NTHR, T::kTsmBarFc);
            const int num_live = UNIF(sNumLive[q_buf]);
            __builtin_assume(num_live >= 1);
            const bool fast_prefetch = UNIF(fast_indices && next_token >= 0 && num_live >= 4);
            if (initial) {
                const int prime_halves = num_live > 1 ? 2 : 0;
#pragma unroll 1
                for (int half = 0; half < prime_halves; ++half) {
                    issue_K_half_slot(half, cur_live[1], half + 2, cur_idx, std::true_type{});
                    if (half == 1) cp_async_fence();
                }
            }
            clear(acc_o);
            if (num_live > 1) cp_async_wait<0>();
            const bool bf16 = p.output_format == OutputFormat::BF16;
            const float* sScale_cur = sScale + q_buf * BM;
            const float* epilogue_alpha = bf16 ? sScale_cur : sFinalAlpha;
            const int row_in_half = (lane / GatherLanes) * GatherWarps + cwp;
            uintptr_t pv_spacer = reinterpret_cast<uintptr_t>(sIdx + (q_buf ^ 1) * T::MaxTopk + row_in_half);
            unsigned pv_spacer_0;
            asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(pv_spacer_0) : "r"(unsigned(row_in_half)), "r"(unsigned(token)));
#pragma unroll 1
            for (int step = 0; ; ++step) {
                const int slot = UNIF(p_slot);
                int prev_k3_base = -1;
                const int prev_h1 = UNIF(h0 == 0 ? KSlots - 1 : h0 - 1);
                auto prefetch_h0 = [&](int base) {
                    if (UNIF(base >= 0)) {
                    issue_K_half_slot_base(0, base, prev_h1, std::false_type{});
                    cp_async_fence();
                    }
                };
                const bool epilogue = step == num_live;
                const int rem = UNIF(num_live - step);
                const int cur_base = UNIF(q_buf * T::MaxTopk);
                bool do_scale;
                const float* alpha;
                if (__builtin_expect(epilogue, 1)) {
                    __ppu_wait_tsmcnt(0);
                    __ppu_barrier_sync(T::ScaleReady + q_buf, NTHR, T::kTsmBarFc);
                    if (next_token >= 0 && !fast_prefetch) {
                        const int next_buf = q_buf ^ 1;
                        const int next_num_live = UNIF(sNumLive[next_buf]);
                        const auto* next_live = sLiveTiles + next_buf * T::LiveTileCapacity;
                        const auto* next_idx = reinterpret_cast<const int*>(pv_spacer) + int((pv_spacer_0 - unsigned(row_in_half) - unsigned(token)));
                        const int s3 = h0 + 3 >= KSlots ? h0 + 3 - KSlots : h0 + 3;
                        if (next_num_live > 1) {
                            issue_K_half_slot_base(1, int(next_live[1]) * BN, s3, std::true_type{}, next_idx);
                            cp_async_fence();
                        }
                    }
                    if (!bf16) {
                        int sf_token = token;
                        asm volatile("" : "+s"(sf_token));
                        unsigned epi_tid = tid;
                        asm volatile("" : "+r"(epi_tid) : "s"(sf_token));
                        const int epi_warp = UNIF((epi_tid >> 5) & (GatherWarps - 1)), epi_lane = epi_tid & 31;
                        wide_kimi96_output_inverses(acc_o, sScale_cur, sFinalAlpha,
                            reinterpret_cast<float*>(cur_idx), reinterpret_cast<float*>(p.out_sf) + int64_t(sf_token) * p.n_wv_group,
                            epi_warp, epi_lane);
                        __ppu_barrier_sync(T::ConsSync, RoleThreads, T::kTsmBarFc);
                    }
                    auto ep_base = reinterpret_cast<uintptr_t>(epilogue_alpha);
                    asm volatile("" : "+s"(ep_base));
                    do_scale = true;
                    alpha = reinterpret_cast<const float*>(ep_base) + mi;
                } else {
                    prev_k3_base = -1;
                    if (UNIF(rem > 2)) prev_k3_base = UNIF(cur_base + int(cur_live[step + 2]) * BN);
                    else if (fast_prefetch && UNIF(rem == 2)) {
                        const int nb = UNIF(q_buf ^ 1);
                        prev_k3_base = UNIF(nb * T::MaxTopk + int(sLiveTiles[nb * T::LiveTileCapacity]) * BN);
                    }
                    __ppu_barrier_sync(T::PReady + slot, NTHR, T::kTsmBarFc);
                    do_scale = UNIF(*static_cast<const volatile unsigned*>(sFlag + slot)) != 0;
                    alpha = sAlpha + slot * BM + mi;
                }
                if (do_scale) {
                    prefetch_h0(prev_k3_base);
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m) {
                        const float a0 = alpha[m * 16], a1 = alpha[m * 16 + 8];
                        CUTE_UNROLL
                        for (int n = 0; n < VFragments; ++n) {
                            CUTE_UNROLL
                            for (int e = 0; e < 8; ++e)
                                acc_o(e, m, n) *= (e & 2) ? a1 : a0;
                        }
                    }
                } else {
                    int no_scale_base = prev_k3_base;
                    asm volatile("" : "+s"(no_scale_base));
                    prefetch_h0(no_scale_base);
                }
                if (epilogue) break;
                int k1_base = -1;
                if (UNIF(rem > 5)) {
                    k1_base = UNIF(cur_base + int(cur_live[step + 2]) * BN);
                } else {
                    if (UNIF(rem > 2)) k1_base = UNIF(cur_base + int(cur_live[step + 2]) * BN);
                    if (fast_prefetch && UNIF(rem >= 3)) {
                        unsigned cold_s;
                        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(cold_s) : "r"(unsigned(token)), "r"(unsigned(ctid)));
                        const unsigned cold_ctid = cold_s - unsigned(token);
                        const int cold_z = UNIF(int(cold_ctid - unsigned(ctid)));
                        const int cold_nbuf = UNIF((q_buf ^ 1) ^ cold_z);
                        int* sIdx_next = sIdx + cold_nbuf * T::MaxTopk;
                        unsigned* sMasks_next = sMasks + cold_nbuf * 2;
                        const bool nl4 = UNIF(num_live == 4);
                        const bool do_load = UNIF(rem == 5 || (rem == 4 && nl4));
                        const bool do_scan = UNIF((rem == 4 && !nl4) || (rem == 3 && nl4));
                        const bool do_pub = UNIF(rem == 3);
                        if (do_load) {
                            const unsigned fast_ntok = unsigned(UNIF(next_token + cold_z));
                            const auto* src = reinterpret_cast<const char*>(
                                p.indices + int64_t(fast_ntok) * p.stride_indices_s_q);
                            auto* dst = reinterpret_cast<char*>(sIdx_next);
                            const int nvec = p.topk / 4;
#pragma unroll 1
                            for (int i = int(cold_ctid); i < nvec; i += RoleThreads) {
                                unsigned offset = (unsigned(i) & 1023u) * sizeof(uint128_t);
                                asm volatile("" : "+r"(offset));
                                PPU_CP_ASYNC_CACHEREADONLY<uint128_t>::copy(
                                    *reinterpret_cast<const uint128_t*>(src + offset),
                                    *reinterpret_cast<uint128_t*>(dst + offset));
                            }
                            if (cold_ctid < 2) sMasks_next[cold_ctid] = 0;
                        }
                        if (do_scan) {
                            const int next_tiles = p.topk / BN;
                            const int cold_cwp = UNIF(int(cold_ctid >> 5));
                            const int cold_lane = int(cold_ctid & 31u);
                            unsigned live = 0, full = 0;
#pragma unroll 1
                            for (int t = cold_cwp; UNIF(t < next_tiles); t += GatherWarps) {
                                const int4 idx = reinterpret_cast<const int4*>(sIdx_next + t * BN)[cold_lane];
                                const unsigned ux = unsigned(idx.x), uy = unsigned(idx.y);
                                const unsigned uz = unsigned(idx.z), uw = unsigned(idx.w);
                                const unsigned u_skv = unsigned(p.s_kv);
                                const unsigned lo = min(min(ux, uy), min(uz, uw));
                                const unsigned hi = max(max(ux, uy), max(uz, uw));
                                const unsigned flags = __reduce_or_sync(0xffffffffu,
                                    unsigned(lo < u_skv) | (unsigned(hi >= u_skv) << 1));
                                live |= (flags & 1u) ? (1u << t) : 0u;
                                full |= (flags & 2u) ? 0u : (1u << t);
                            }
                            if (cold_lane == 0) {
                                atomicOr(sMasks_next, live);
                                atomicOr(sMasks_next + 1, full);
                            }
                        }
                        if (do_pub) {
                            if (nl4) __ppu_barrier_sync(T::ConsSync, RoleThreads, T::kTsmBarFc);
                            const unsigned next_valid = UNIF(sMasks_next[0]);
                            const unsigned next_full = UNIF(sMasks_next[1]);
                            const unsigned next_live = next_valid ? next_valid : 1u;
                            const int next_num_live = __popc(next_live);
                            if (cold_ctid == 0) {
                                sNumLive[cold_nbuf] = next_num_live;
                                sFullMask[cold_nbuf] = next_full;
                            }
                            if (cold_ctid < T::LiveTileCapacity && ((next_live >> cold_ctid) & 1u))
                                sLiveTiles[cold_nbuf * T::LiveTileCapacity + __popc(next_live & ((1u << cold_ctid) - 1))] = uint8_t(cold_ctid);
                        }
                    } else if (fast_prefetch) {
                        const int nb = UNIF(q_buf ^ 1);
                        if (rem == 2) {
                            k1_base = UNIF(nb * T::MaxTopk + int(sLiveTiles[nb * T::LiveTileCapacity]) * BN);
                        } else {
                            const int next_n = UNIF(sNumLive[nb]);
                            if (next_n > 1)
                                k1_base = UNIF(nb * T::MaxTopk + int(sLiveTiles[nb * T::LiveTileCapacity + 1]) * BN);
                        }
                    }
                }
                const auto* k0_ptr = pK + h0 * KHalfTile;
                const auto* k1_ptr = pK + h1 * KHalfTile;
                auto* current_p = pP + slot * PTILE;
                int pbase = UNIF(int(reinterpret_cast<uintptr_t>(current_p) / 16));
                uint32_t lo[4], hi[4];
                StdPairedVLoad::load<64, true>(lo, hi, k0_ptr, cwp * 32, 0);
                auto pv = [&](auto slice) {
                    constexpr int k = decltype(slice)::value;
                    auto rV = tpv.partition_fragment_B(make_tensor(make_smem_ptr(pK),
                        Layout<Shape<Int<VWidth>, _32>, Stride<_1, Int<VWidth>>>{}));
                    static_assert(size(rV) * sizeof(E4M3) == 8 * sizeof(uint32_t));
                    auto* v0 = reinterpret_cast<uint32_t*>(&rV(0, 0, 0));
                    auto* v1 = reinterpret_cast<uint32_t*>(&rV(0, 1, 0));
                    auto rP = tpv.partition_fragment_A(make_tensor(make_smem_ptr(current_p),
                        Shape<Int<BM>, _32>{}, GenRowMajor{}));
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m)
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rP(0, m, 0)),
                            pbase + (k / 2) * (BM * 4) + m * 64 + (k & 1) * 2, 1, 32);
                    __ppu_sched_bound();
                    StdPairedVLoad::unpack<0>(v0, lo, hi);
                    StdPairedVLoad::unpack<1>(v1, lo, hi);
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m)
                        cute::gemm(mpv, rP(_, m, 0), rV(_, 0, 0), acc_o(_, m, 0));

                    StdPairedVLoad::load<64, true>(lo, hi, k < 2 ? k0_ptr : k1_ptr, cwp * 32 + VWidth, k & 1);
                    __ppu_sched_bound();
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m)
                        cute::gemm(mpv, rP(_, m, 0), rV(_, 1, 0), acc_o(_, m, 1));
                    __ppu_sched_bound();
                    StdPairedVLoad::unpack<0>(v0, lo, hi);
                    StdPairedVLoad::unpack<1>(v1, lo, hi);

                    if constexpr (k == 1) {
                        if (UNIF(k1_base >= 0)) {
                            __ppu_sched_bound();
                            const int id1 = sIdx[k1_base + KHalfRows + row_in_half];
                            __ppu_wait_tsmcnt(0);
                            __ppu_barrier_sync(T::ConsSync, RoleThreads, T::kTsmBarFc);
                            issue_K_half_slot_base(1, k1_base, h0, std::false_type{}, nullptr, id1);
                            cp_async_fence();
                        }
                    }
                    if constexpr (k < 3) {
                        StdPairedVLoad::load<64, true>(lo, hi, k + 1 < 2 ? k0_ptr : k1_ptr, cwp * 32, (k + 1) & 1);
                        __ppu_sched_bound();
                    }
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m) {
                        cute::gemm(mpv, rP(_, m, 0), rV(_, 0, 0), acc_o(_, m, 2));
                        cute::gemm(mpv, rP(_, m, 0), rV(_, 1, 0), acc_o(_, m, 3));
                    }
                };
                // Keep one epilogue-live VReg across PV to separate the operand banks.
                asm volatile("" : "+s"(pbase), "+&l"(pv_spacer));
                pv(Int<0>{});
                pv(Int<1>{});
                pv(Int<2>{});
                pv(Int<3>{});
                asm volatile("" :: "r"(pv_spacer_0));
                if (UNIF(rem > 1 && k1_base >= 0)) cp_async_wait<0>();
                p_slot ^= 1;
                h0 = h0 + 2 >= KSlots ? h0 - (KSlots - 2) : h0 + 2;
                h1 = h1 + 2 >= KSlots ? h1 - (KSlots - 2) : h1 + 2;
            }
            StdPairedVLoad::restore_output(acc_o);
            unsigned store_tid = tid;
            asm volatile("" : "+r"(store_tid) : "s"(h0));
            const int store_warp = UNIF((store_tid >> 5) & (GatherWarps - 1)), store_lane = store_tid & 31;
            int out_token = token;
            asm volatile("" : "+s"(out_token));
            const int64_t base = int64_t(out_token) * (bf16 ? BM / 8 : p.n_wv_group);
            auto* output = p.out_fp8 + base * (bf16 ? 8192 : 4096);
            if (bf16) store_wide_kimi96_output<true>(output, acc_o, store_warp, store_lane);
            else store_wide_kimi96_output<false>(output, acc_o, store_warp, store_lane);
        }
    }
}

bool launch_wide_kimi96_wi(const Params& p, bool qbf,
                           const flashmla::sparse_native_fp8::DeviceProperties& device) {
    using T = WideKimi96WI;
    if (qbf || device.shared_bytes < T::SharedBytes || device.max_threads < T::BlockThreads) return false;
    auto kernel = v32_wide_kimi96_wi_kernel;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, T::SharedBytes));
    const int grid = std::min(p.s_q, device.compute_units);
    kernel<<<dim3(grid), T::BlockThreads, T::SharedBytes, p.stream>>>(V32Params{p, SplitKVParams{}, 0, false});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

struct WideH64WI {
    static constexpr int BM = 64, BN = 128, BlockThreads = 512, RoleThreads = 256;
    static constexpr int PReady = 4, ScaleReady = 6, ProdSync = 12, ConsSync = 13;
    static constexpr int QPrefix = 18, KTile = BN * V32HeadDim, KStages = 3;
    static constexpr int MaxTopk = 2176, LiveTileCapacity = 20, PTile = BM * BN;
    static_assert(MaxTopk / BN <= LiveTileCapacity && BM * QPrefix * 32 <= KTile);
    static constexpr int SharedBytes = (KStages * KTile + 2 * PTile +
        2 * MaxTopk * sizeof(int) + 12 * BM * sizeof(float) + 8 * sizeof(unsigned) +
        2 * LiveTileCapacity + 255) / 256 * 256;
    static_assert(SharedBytes == 258304 && SharedBytes <= 262144);
    using MmaQK = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_2, _4, _1>>, Tile<_32, _64, _32>>;
    using MmaPV = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_1, _8, _1>>, Tile<_16, Layout<Shape<_16, _8, _2>, Stride<_1, _32, _16>>, _32>>;
};

__global__ __launch_bounds__(512, 1)
void v32_wide_h64_wi_kernel(V32Params p) {
    using T = WideH64WI;
    // Cross-role data stays in TSM; output stores are not read by this kernel.
    static constexpr unsigned int kTsmBarFc = 1u;
    constexpr int BM = T::BM, BN = T::BN, NTHR = T::BlockThreads, RoleThreads = T::RoleThreads;
    constexpr int KTile = T::KTile, KStages = T::KStages;
    constexpr int QPrefix = T::QPrefix, PTILE = T::PTile, D = V32HeadDim;
    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32, mi = lane / 4;
    const int grid = int(gridDim.x);
    int token = (p.s_q - 1) - int(blockIdx.x);
    extern __shared__ char smem[];
    auto* pK = reinterpret_cast<E4M3*>(smem);
    auto* pQTmp = pK + KTile;
    auto* pP = pK + KStages * KTile;
    auto* sIdx = reinterpret_cast<int*>(pP + 2 * PTILE);
    auto* sPmax = reinterpret_cast<float*>(sIdx + 2 * T::MaxTopk);
    auto* sPsum = sPmax + 4 * BM;
    auto* sAlpha = sPsum + 4 * BM;
    auto* sScale = sAlpha + 2 * BM;
    auto* sFlag = reinterpret_cast<unsigned*>(sScale + 2 * BM);
    auto* sMasks = sFlag + 2;
    auto* sNumLive = reinterpret_cast<int*>(sMasks + 4);
    auto* sLiveTiles = reinterpret_cast<uint8_t*>(sNumLive + 2);

    using KLayout = decltype(tile_to_shape(AtomS8{}, Shape<_128, Int<576>>{}));
    using QLayout = decltype(tile_to_shape(AtomS8{}, Shape<_64, Int<576>>{}));
    using PLayout = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<BN>>{}));
    auto sQTmp = make_tensor(make_smem_ptr(pQTmp), QLayout{});
    auto sPt0 = make_tensor(make_smem_ptr(pP), PLayout{});

    const int length = p.topk_length ? max(0, min(p.topk, p.topk_length[token])) : p.topk;
    const int tiles = max(1, (length + BN - 1) / BN);
    const auto* ids = p.indices + int64_t(token) * p.stride_indices_s_q;
    if (!p.topk_length && (reinterpret_cast<uintptr_t>(ids) & 15u) == 0 && (p.topk & 3) == 0) {
        const auto* src = reinterpret_cast<const uint128_t*>(ids);
        auto* dst = reinterpret_cast<uint128_t*>(sIdx);
#pragma unroll 1
        for (int i = tid; i < p.topk / 4; i += NTHR)
            PPU_CP_ASYNC_CACHEREADONLY<uint128_t>::copy(src[i], dst[i]);
#pragma unroll 1
        for (int i = p.topk + tid; i < tiles * BN; i += NTHR)
            sIdx[i] = -1;
        cp_async_fence();
        cp_async_wait<0>();
    } else {
#pragma unroll 1
        for (int i = tid; i < tiles * BN; i += NTHR)
            sIdx[i] = i < length ? ids[i] : -1;
    }
    if (tid < 2) sMasks[tid] = 0;
    __syncthreads();

    unsigned live = 0, full = 0;
#pragma unroll 1
    for (int t = wp; t < tiles; t += NTHR / 32) {
        const int4 idx = reinterpret_cast<const int4*>(sIdx + t * BN)[lane];
        const bool a = unsigned(idx.x) < unsigned(p.s_kv), b = unsigned(idx.y) < unsigned(p.s_kv);
        const bool c = unsigned(idx.z) < unsigned(p.s_kv), d = unsigned(idx.w) < unsigned(p.s_kv);
        if (__any_sync(0xffffffffu, a || b || c || d)) live |= 1u << t;
        if (__all_sync(0xffffffffu, a && b && c && d)) full |= 1u << t;
    }
    if (lane == 0) {
        if (live) atomicOr(sMasks, live);
        if (full) atomicOr(sMasks + 1, full);
    }
    __syncthreads();
    const unsigned valid_mask = UNIF(sMasks[0]);
    const unsigned live_mask = valid_mask ? valid_mask : 1u;
    const int num_live = __popc(live_mask);
    const int tile0 = __ffs(live_mask) - 1;
    if (tid == 0) sNumLive[0] = num_live;
    if (tid < tiles && ((live_mask >> tid) & 1u))
        sLiveTiles[__popc(live_mask & ((1u << tid) - 1))] = uint8_t(tid);

    constexpr int GatherLanes = 4, GatherWarps = RoleThreads / 32;
    const int cwp = wp % GatherWarps;
    const int gather_row = (lane / GatherLanes) * GatherWarps + cwp;
    const int gather_col = (lane % GatherLanes) * 16;
    using GCopy = PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>;
    auto issue_K_row = [&](int tile, int row, int col, E4M3* stage, const int* idx) {
        const int id = idx[tile * BN + row];
        const bool valid = unsigned(id) < unsigned(p.s_kv);
        const auto* src = static_cast<const E4M3*>(p.kv) + int64_t(valid ? id : 0) * D + col;
        auto* dst = stage + KLayout{}(row, col);
        CUTE_UNROLL
        for (int j = 0; j < D / 64; ++j)
            GCopy::copy(*reinterpret_cast<const cute::uint128_t*>(src + j * 64),
                *reinterpret_cast<cute::uint128_t*>(dst + j * 64 * BN), valid);
    };
    auto issue_K_stage = [&](int tile_bn, int stage_idx, const int* idx) {
        auto* stage = pK + stage_idx * KTile;
        if (p.s_kv >= 131072) {
            const int row0 = gather_row, row1 = row0 + 64;
            const int id0 = idx[tile_bn + row0], id1 = idx[tile_bn + row1];
            const bool valid0 = unsigned(id0) < unsigned(p.s_kv), valid1 = unsigned(id1) < unsigned(p.s_kv);
            const auto* src0 = static_cast<const E4M3*>(p.kv) + int64_t(valid0 ? id0 : 0) * D + gather_col;
            const auto* src1 = static_cast<const E4M3*>(p.kv) + int64_t(valid1 ? id1 : 0) * D + gather_col;
            auto* dst0 = stage + KLayout{}(row0, gather_col);
            auto* dst1 = stage + KLayout{}(row1, gather_col);
            CUTE_UNROLL
            for (int j = 0; j < D / 64; ++j) {
                GCopy::copy(*reinterpret_cast<const cute::uint128_t*>(src0 + j * 64),
                    *reinterpret_cast<cute::uint128_t*>(dst0 + j * 64 * BN), valid0);
                GCopy::copy(*reinterpret_cast<const cute::uint128_t*>(src1 + j * 64),
                    *reinterpret_cast<cute::uint128_t*>(dst1 + j * 64 * BN), valid1);
            }
        } else {
            CUTE_UNROLL
            for (int r = 0; r < 2; ++r)
                issue_K_row(0, gather_row + r * 64, gather_col, stage, idx + tile_bn);
        }
    };
    const int startup_row = gather_row + (wp / GatherWarps) * 64;
    issue_K_row(tile0, startup_row, gather_col, pK, sIdx);
    const auto* q = static_cast<const E4M3*>(p.q) + int64_t(token) * p.stride_q_s_q;
    CUTE_UNROLL
    for (int dim = (tid / BM) * 16; dim < D; dim += (NTHR / BM) * 16) {
        const int row = tid % BM;
        PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(q + row * D + dim),
            *reinterpret_cast<cute::uint128_t*>(&sQTmp(row, dim)));
    }
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    if (UNIF(wp) < GatherWarps) {
        const bool row_owner = UNIF(wp) < 2;
        const int gt = tid, wm = wp % 2, wn = wp / 2;
        const int row0 = wm * 16 + mi;
        const int owner_row = ((gt >> 2) & 7) + (gt & 1) * 8 + (gt / 32) * 16 + ((gt >> 1) & 1) * 32;
        T::MmaQK mqk;
        auto tqk = mqk.get_slice(gt);
        constexpr int MFragments = 2, Ring = 3;
        auto rQRes = tqk.partition_fragment_A(sQTmp);
        const int col = wn * 16 + (lane & 3) * 2;
        const int base = int(sPt0.layout()(row0, StdPairedVLoad::column(col)));
        const float qk_scale = p.sm_scale_log2;
        const int row_base = wm * 32 + lane;
        const int pmax_off = wn * BM + row_base;
        int kslot = 0, q_buf = 0, p_slot = 0;
#pragma unroll 1
        while (token >= 0) {
            const int qb = UNIF(q_buf);
            const int* sIdx_cur = sIdx + qb * T::MaxTopk;
            const uint8_t* sLive_cur = sLiveTiles + qb * T::LiveTileCapacity;
            const int num_live = UNIF(sNumLive[qb]);
            __builtin_assume(num_live >= 1);
            const unsigned full_mask = UNIF(sMasks[qb * 2 + 1]);
            const int q_stage = kslot == 2 ? 0 : kslot + 1;
            auto* q_dst = pK + q_stage * KTile;
            const int qpre_tsm = UNIF(int(reinterpret_cast<uintptr_t>(q_dst) / 16) + wm * 64);
            CUTE_UNROLL
            for (int k = 0; k < QPrefix; ++k) {
                CUTE_UNROLL
                for (int m = 0; m < MFragments; ++m)
                    PPU_LDM(reinterpret_cast<uint32_t*>(&rQRes(0, m, k)),
                        qpre_tsm + (k / 2) * (BM * 4) + (k & 1) * 2 + m * 128, 1, 32);
            }
            __ppu_wait_tsmcnt(0);
            cp_async_wait<0>();
            __ppu_barrier_sync(T::ProdSync, RoleThreads, kTsmBarFc);
            // Q is now in registers; its stage can hold tile1 while QK0 runs.
            if (num_live > 1) {
                unsigned cold_tid;
                asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(cold_tid) : "r"(tid), "r"(token));
                cold_tid -= unsigned(token);
                const int cold_wp = cold_tid / 32, cold_lane = cold_tid % 32;
                const int cold_row = (cold_lane / GatherLanes) * GatherWarps + cold_wp;
                const int cold_col = (cold_lane % GatherLanes) * 16;
#pragma unroll 1
                for (int r = 0; r < 2; ++r)
                    issue_K_row(sLive_cur[1], cold_row + r * 64, cold_col, q_dst, sIdx_cur);
                cp_async_fence();
            }
            float peak = -INFINITY, running_sum = 0.f, owner_run_max = NEG_INF;
#pragma unroll 1
            for (int step = 0; step < num_live; ++step) {
                const int slot = UNIF(p_slot);
                const int t = sLive_cur[step];
                auto acc_s = tqk.partition_fragment_C(sPt0);
                clear(acc_s);
                auto rKWindow = tqk.partition_fragment_B(make_tensor(make_smem_ptr(pK),
                    Shape<Int<BN>, Int<32 * Ring>>{}, GenRowMajor{}));
                const int ktsm = UNIF(int(reinterpret_cast<uintptr_t>(pK + kslot * KTile) / 16) + wn * 64);
                auto load = [&rKWindow, ktsm](auto slice) {
                    constexpr int k = decltype(slice)::value, r = k % Ring;
                    const int ka = ktsm + (k / 2) * (BN * 4) + (k & 1) * 2;
                    PPU_LDM(reinterpret_cast<uint32_t*>(&rKWindow(0, 0, r)), ka, 32, 1);
                    PPU_LDM(reinterpret_cast<uint32_t*>(&rKWindow(0, 1, r)), ka + 256, 32, 1);
                };
                load(Int<0>{});
                load(Int<1>{});
                cute::for_each(make_int_sequence<QPrefix>{}, [&](auto slice) {
                    constexpr int k = decltype(slice)::value;
                    if constexpr (k + 2 < QPrefix) load(Int<k + 2>{});
                    cute::gemm(mqk, rQRes(_, _, k), rKWindow(_, _, k % Ring), acc_s);
                });
                if (!((full_mask >> t) & 1u)) {
                    CUTE_UNROLL
                    for (int n = 0; n < 2; ++n) {
                        CUTE_UNROLL
                        for (int e = 0; e < 8; e += 2) {
                            const int j = col + n * 64 + ((e & 4) ? 8 : 0);
                            const bool a = unsigned(sIdx_cur[t * BN + j]) < unsigned(p.s_kv);
                            const bool b = unsigned(sIdx_cur[t * BN + j + 1]) < unsigned(p.s_kv);
                            CUTE_UNROLL
                            for (int m = 0; m < MFragments; ++m) {
                                acc_s(e, m, n) = a ? acc_s(e, m, n) : -INFINITY;
                                acc_s(e + 1, m, n) = b ? acc_s(e + 1, m, n) : -INFINITY;
                            }
                        }
                    }
                }
                float mx[2 * MFragments];
                static_assert(ScoreRows::score_row_offset(0) == 0 && ScoreRows::score_row_offset(1) == 0 &&
                              ScoreRows::score_row_offset(2) == 8 && ScoreRows::score_row_offset(3) == 8 &&
                              ScoreRows::score_row_offset(4) == 0 && ScoreRows::score_row_offset(5) == 0 &&
                              ScoreRows::score_row_offset(6) == 8 && ScoreRows::score_row_offset(7) == 8);
                auto max4 = [](float a, float b, float c, float d) {
                    return fmaxf(fmaxf(a, b), fmaxf(c, d));
                };
                CUTE_UNROLL
                for (int m = 0; m < MFragments; ++m) {
                    auto lo = acc_s(_, m, 0), hi = acc_s(_, m, 1);
                    mx[2 * m] = fmaxf(fmaxf(max4(lo(0), lo(1), lo(4), lo(5)), max4(hi(0), hi(1), hi(4), hi(5))), NEG_INF);
                    mx[2 * m + 1] = fmaxf(fmaxf(max4(lo(2), lo(3), lo(6), lo(7)), max4(hi(2), hi(3), hi(6), hi(7))), NEG_INF);
                }
                const float owner_tile_max = reduce_four_rows_to_owners<true>(mx, lane);
                sPmax[pmax_off] = owner_tile_max;
                if (gt == 0) sFlag[slot] = 0;
                __ppu_barrier_sync(T::ProdSync, RoleThreads, kTsmBarFc);
                const float m0 = sPmax[row_base], m1 = sPmax[BM + row_base],
                            m2 = sPmax[2 * BM + row_base], m3 = sPmax[3 * BM + row_base];
                const float maximum = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)) * qk_scale;
                const float prev = owner_run_max, curr = fmaxf(prev, ceilf(maximum));
                owner_run_max = curr;
                float owner_sc = 1.f;
                if (row_owner) {
                    peak = fmaxf(peak, maximum);
                    owner_sc = prev == NEG_INF ? 1.f : exp2f(prev - curr);
                    sAlpha[slot * BM + owner_row] = owner_sc;
                    if (owner_sc != 1.f) sFlag[slot] = 1;
                }
                float maxima[MFragments][2], sums[MFragments][2];
                maxima[0][0] = __shfl_sync(0xffffffffu, curr, 0, 4);
                maxima[0][1] = __shfl_sync(0xffffffffu, curr, 1, 4);
                maxima[1][0] = __shfl_sync(0xffffffffu, curr, 2, 4);
                maxima[1][1] = __shfl_sync(0xffffffffu, curr, 3, 4);
                auto* current_p = pP + slot * PTILE;
                auto quantize = [qk_scale](const auto& scores, float (&sm)[2],
                    const float (&row_max)[2], bool first, auto store_pair) __attribute__((always_inline)) {
                    cute::for_each(make_int_sequence<4>{}, [&](auto pair) {
                        constexpr int e = 2 * decltype(pair)::value;
                        constexpr int r = ScoreRows::score_row_offset(e) ? 1 : 0;
                        const float v0 = probability_weight<false>(scores(e), qk_scale, row_max[r]);
                        const float v1 = probability_weight<false>(scores(e + 1), qk_scale, row_max[r]);
                        if (first && e < 4) sm[r] = v0 + v1;
                        else sm[r] += v0 + v1;
                        store_pair(e, flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v0, v1)));
                    });
                };
                CUTE_UNROLL
                for (int n = 0; n < 2; ++n) {
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m) {
                        uint16_t lo[2];
                        auto store = [&](int e, uint16_t pair) {
                            const int r = (e >> 1) & 1;
                            if ((e & 4) == 0) lo[r] = pair;
                            else *reinterpret_cast<uint32_t*>(current_p + base + m * 2048 + r * 512 + n * BM * 64) =
                                uint32_t(lo[r]) | (uint32_t(pair) << 16);
                        };
                        auto scores = acc_s(_, m, n);
                        quantize(scores, sums[m], maxima[m], n == 0, store);
                    }
                }
                float rows[2 * MFragments];
                CUTE_UNROLL
                for (int m = 0; m < MFragments; ++m) {
                    rows[2 * m] = sums[m][0];
                    rows[2 * m + 1] = sums[m][1];
                }
                const float owner_tile_sum = reduce_four_rows_to_owners<false>(rows, lane);
                if (UNIF(wn) != 0) sPsum[pmax_off] = owner_tile_sum;
                if (step == 0 && num_live > 1) cp_async_wait<0>();
                __ppu_barrier_sync(T::PReady + slot, NTHR, kTsmBarFc);
                if (row_owner) {
                    const float sum = (owner_tile_sum + sPsum[BM + gt]) + (sPsum[2 * BM + gt] + sPsum[3 * BM + gt]);
                    running_sum = running_sum * owner_sc + sum;
                }
                kslot = kslot == 2 ? 0 : kslot + 1;
                p_slot ^= 1;
            }
            const int next_token = UNIF(token - grid);
            const int next_q_stage = kslot == 2 ? 0 : kslot + 1;
            if (next_token >= 0) {
                static_assert(QLayout{}(0, 64) - QLayout{}(0, 0) == 64 * BM &&
                              QLayout{}(17, 16 + 7 * 64) - QLayout{}(17, 16) == 7 * 64 * BM);
                unsigned cold_tid;
                asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(cold_tid) : "r"(tid), "r"(token));
                cold_tid -= unsigned(token);
                const int q_row = int(cold_tid) & (BM - 1);
                const int q_dim0 = (int(cold_tid) >> 6) * 16;
                const auto* q_src = static_cast<const E4M3*>(p.q) + int64_t(next_token) * p.stride_q_s_q + q_row * D + q_dim0;
                auto sQNext = make_tensor(make_smem_ptr(pK + next_q_stage * KTile), QLayout{});
                auto* q_smem = &sQNext(q_row, q_dim0);
                CUTE_UNROLL
                for (int k = 0; k < D / 64; ++k) {
                    PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                        *reinterpret_cast<const cute::uint128_t*>(q_src + k * 64),
                        *reinterpret_cast<cute::uint128_t*>(q_smem + k * 64 * BM));
                }
                cp_async_fence();
            }
            if (row_owner) {
                const int64_t row = int64_t(token) * BM + owner_row;
                const float mx = owner_run_max;
                if (p.max_logits) p.max_logits[row] = running_sum > 0.f ? peak * float(M_LN2) : -INFINITY;
                if (p.lse) p.lse[row] = running_sum > 0.f
                    ? (mx + log2f(running_sum / P_SCALE)) * float(M_LN2) : INFINITY;
                float denom = running_sum;
                if (p.attn_sink && running_sum > 0.f)
                    denom += exp2f(p.attn_sink[owner_row] * float(M_LOG2E) - mx + LOG2_P_SCALE);
                sScale[qb * BM + owner_row] = denom > 0.f ? p.kv_scale / denom : 0.f;
            }
            __ppu_barrier_arrive(T::ScaleReady + qb, NTHR, kTsmBarFc);
            if (next_token < 0) break;
            const int next_buf = qb ^ 1;
            if (UNIF(num_live) >= 4) {
                cp_async_wait<0>();
                __ppu_barrier_sync(T::ProdSync, RoleThreads, kTsmBarFc);
            } else {
                unsigned cold_tid;
                asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(cold_tid) : "r"(tid), "r"(token));
                cold_tid -= unsigned(token);
                const int cold_gt = cold_tid, cold_wp = UNIF(cold_tid / 32), cold_lane = cold_tid % 32;
                const int next_length = p.topk_length ? max(0, min(p.topk, p.topk_length[next_token])) : p.topk;
                const int next_tiles = max(1, (next_length + BN - 1) / BN);
                const auto* next_ids = p.indices + int64_t(next_token) * p.stride_indices_s_q;
                int* sIdx_next = sIdx + next_buf * T::MaxTopk;
                unsigned* sMasks_next = sMasks + next_buf * 2;
                uint8_t* sLive_next = sLiveTiles + next_buf * T::LiveTileCapacity;
                if (cold_gt < 2) sMasks_next[cold_gt] = 0;
                if (!p.topk_length && (reinterpret_cast<uintptr_t>(next_ids) & 15u) == 0 && (p.topk & 3) == 0) {
                    const auto* src = reinterpret_cast<const uint128_t*>(next_ids);
                    auto* dst = reinterpret_cast<uint128_t*>(sIdx_next);
#pragma unroll 1
                    for (int i = cold_gt; i < p.topk / 4; i += RoleThreads)
                        PPU_CP_ASYNC_CACHEREADONLY<uint128_t>::copy(src[i], dst[i]);
                    cp_async_fence();
                } else {
#pragma unroll 1
                    for (int i = cold_gt; i < next_tiles * BN; i += RoleThreads)
                        sIdx_next[i] = i < next_length ? next_ids[i] : -1;
                }
                cp_async_wait<0>();
                __ppu_barrier_sync(T::ProdSync, RoleThreads, kTsmBarFc);

                unsigned live = 0, full = 0;
#pragma unroll 1
                for (int t = cold_wp; UNIF(t < next_tiles); t += GatherWarps) {
                    const int4 idx = reinterpret_cast<const int4*>(sIdx_next + t * BN)[cold_lane];
                    const bool a = unsigned(idx.x) < unsigned(p.s_kv), b = unsigned(idx.y) < unsigned(p.s_kv);
                    const bool c = unsigned(idx.z) < unsigned(p.s_kv), d = unsigned(idx.w) < unsigned(p.s_kv);
                    const unsigned flags = __reduce_or_sync(0xffffffffu,
                        unsigned(a || b || c || d) | (unsigned(!(a && b && c && d)) << 1));
                    live |= (flags & 1u) ? (1u << t) : 0u;
                    full |= (flags & 2u) ? 0u : (1u << t);
                }
                if (cold_lane == 0) {
                    if (live) atomicOr(sMasks_next, live);
                    if (full) atomicOr(sMasks_next + 1, full);
                }
                __ppu_barrier_sync(T::ProdSync, RoleThreads, kTsmBarFc);

                const unsigned next_valid = UNIF(sMasks_next[0]);
                const unsigned next_live = next_valid ? next_valid : 1u;
                const int next_num_live = __popc(next_live);
                if (cold_gt == 0) sNumLive[next_buf] = next_num_live;
                if (cold_gt < next_tiles && ((next_live >> cold_gt) & 1u))
                    sLive_next[__popc(next_live & ((1u << cold_gt) - 1))] = uint8_t(cold_gt);
                const int next_tile0 = __ffs(next_live) - 1;
                auto* next_k0 = pK + kslot * KTile;
                const int cold_row = (cold_lane / GatherLanes) * GatherWarps + cold_wp;
                const int cold_col = (cold_lane % GatherLanes) * 16;
#pragma unroll 1
                for (int r = 0; r < 2; ++r)
                    issue_K_row(next_tile0, cold_row + r * 64, cold_col, next_k0, sIdx_next);
                cp_async_fence();
                __ppu_barrier_sync(T::ProdSync, RoleThreads, kTsmBarFc);
            }
            q_buf = next_buf;
            token = next_token;
        }
    } else {
        constexpr int MFragments = 4, VFragments = 4, VWidth = 256;
        const int cwp = wp - GatherWarps, ctid = tid - RoleThreads;
        T::MmaPV mpv;
        auto tpv = mpv.get_slice(ctid);
        auto acc_o = tpv.partition_fragment_C(make_tensor(make_gmem_ptr(static_cast<const E4M3*>(nullptr)),
            Shape<Int<BM>, Int<DV>>{}, GenRowMajor{}));
        static_assert(size(acc_o) == 128);
        int kslot = 0, q_buf = 0, p_slot = 0;
#pragma unroll 1
        while (token >= 0) {
            const int qb = UNIF(q_buf);
            const int* sIdx_cur = sIdx + qb * T::MaxTopk;
            const uint8_t* sLive_cur = sLiveTiles + qb * T::LiveTileCapacity;
            const bool has_next = UNIF(token - grid) >= 0;
            int next_kslot = kslot == 0 ? 2 : kslot - 1;
            int num_live = 1;
            clear(acc_o);
#pragma unroll 1
            for (int step = 0; step < num_live; ++step) {
                const int slot = UNIF(p_slot);
                __ppu_barrier_sync(T::PReady + slot, NTHR, kTsmBarFc);
                int rem;
                bool has_cur_k;
                if (UNIF(step) == 0) {
                    num_live = max(1, UNIF(sNumLive[qb]));
                    rem = num_live;
                    has_cur_k = num_live > 2;
                } else {
                    rem = UNIF(num_live - step);
                    has_cur_k = rem > 2;
                }
                bool do_k = has_cur_k;
                int k_tile_bn = 0;
                const int* k_idx = sIdx_cur;
                if (has_next && UNIF(num_live) >= 4 && rem >= 2 && rem <= 4) {
                    unsigned cold_s;
                    asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(cold_s) : "r"(unsigned(token)), "r"(unsigned(ctid)));
                    const unsigned cold_ctid = cold_s - unsigned(token);
                    const int cold_z = UNIF(int(cold_ctid - unsigned(ctid)));
                    const int cold_nbuf = UNIF((qb ^ 1) ^ cold_z);
                    int* sIdx_next = sIdx + cold_nbuf * T::MaxTopk;
                    unsigned* sMasks_next = sMasks + cold_nbuf * 2;
                    if (rem == 4) {
                        if (cold_ctid < 2) sMasks_next[cold_ctid] = 0;
                        if (!p.topk_length &&
                            ((unsigned(reinterpret_cast<uintptr_t>(p.indices)) & 15u) == 0) &&
                            ((p.stride_indices_s_q & 3) == 0) && ((p.topk & 3) == 0)) {
                            const unsigned fast_ntok = unsigned(UNIF((token - grid) + cold_z));
                            const auto* src = reinterpret_cast<const uint128_t*>(
                                p.indices + int64_t(fast_ntok) * p.stride_indices_s_q);
                            auto* dst = reinterpret_cast<uint128_t*>(sIdx_next);
                            const int nvec = p.topk / 4;
#pragma unroll 1
                            for (int i = int(cold_ctid); i < nvec; i += RoleThreads)
                                PPU_CP_ASYNC_CACHEREADONLY<uint128_t>::copy(src[i], dst[i]);
                        } else {
                            const unsigned slow_ntok = unsigned(UNIF((token - grid) + cold_z));
                            const auto* next_ids = p.indices + int64_t(slow_ntok) * p.stride_indices_s_q;
                            const int next_length = p.topk_length ? max(0, min(p.topk, p.topk_length[slow_ntok])) : p.topk;
                            const int next_tiles = max(1, (next_length + BN - 1) / BN);
#pragma unroll 1
                            for (int i = int(cold_ctid); i < next_tiles * BN; i += RoleThreads)
                                sIdx_next[i] = i < next_length ? next_ids[i] : -1;
                        }
                    } else if (rem == 3) {
                        int next_tiles = p.topk / BN;
                        if (p.topk_length) {
                            const unsigned cold_ntok = unsigned(UNIF((token - grid) + cold_z));
                            const int next_length = max(0, min(p.topk, p.topk_length[cold_ntok]));
                            next_tiles = max(1, (next_length + BN - 1) / BN);
                        }
                        const int cold_cwp = UNIF(int(cold_ctid / 32));
                        const int cold_lane = int(cold_ctid % 32);
                        unsigned live = 0, full = 0;
#pragma unroll 1
                        for (int t = cold_cwp; UNIF(t < next_tiles); t += GatherWarps) {
                            const int4 idx = reinterpret_cast<const int4*>(sIdx_next + t * BN)[cold_lane];
                            const unsigned ux = unsigned(idx.x), uy = unsigned(idx.y);
                            const unsigned uz = unsigned(idx.z), uw = unsigned(idx.w);
                            const unsigned u_skv = unsigned(p.s_kv);
                            const unsigned lo = min(min(ux, uy), min(uz, uw));
                            const unsigned hi = max(max(ux, uy), max(uz, uw));
                            const unsigned flags = __reduce_or_sync(0xffffffffu,
                                unsigned(lo < u_skv) | (unsigned(hi >= u_skv) << 1));
                            live |= (flags & 1u) ? (1u << t) : 0u;
                            full |= (flags & 2u) ? 0u : (1u << t);
                        }
                        if (cold_lane == 0) {
                            if (live) atomicOr(sMasks_next, live);
                            if (full) atomicOr(sMasks_next + 1, full);
                        }
                    } else {
                        do_k = true;
                        uint8_t* sLive_next = sLiveTiles + cold_nbuf * T::LiveTileCapacity;
                        const unsigned next_valid = UNIF(sMasks_next[0]);
                        const unsigned next_live = next_valid ? next_valid : 1u;
                        const int next_num_live = __popc(next_live);
                        if (cold_ctid == 0) sNumLive[cold_nbuf] = next_num_live;
                        if (cold_ctid < 32 && ((next_live >> cold_ctid) & 1u))
                            sLive_next[__popc(next_live & ((1u << cold_ctid) - 1))] = uint8_t(cold_ctid);
                        k_tile_bn = (__ffs(next_live) - 1) * BN;
                        k_idx = sIdx_next;
                    }
                }
                if (has_cur_k) k_tile_bn = UNIF(int(sLive_cur[step + 2])) * BN;
                if (do_k) {
                    issue_K_stage(k_tile_bn, next_kslot, k_idx);
                    cp_async_fence();
                }
                if (UNIF(*static_cast<const volatile unsigned*>(sFlag + slot)) != 0) {
                    unsigned a_slot;
                    asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(a_slot) : "r"(unsigned(slot)), "r"(unsigned(token)));
                    a_slot -= unsigned(token);
                    const auto* alpha = sAlpha + UNIF(int(a_slot)) * BM + mi;
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m) {
                        const float a0 = alpha[m * 16], a1 = alpha[m * 16 + 8];
                        CUTE_UNROLL
                        for (int n = 0; n < VFragments; ++n) {
                            CUTE_UNROLL
                            for (int e = 0; e < 8; ++e)
                                acc_o(e, m, n) *= (e & 2) ? a1 : a0;
                        }
                    }
                }
                const auto* current_k = pK + kslot * KTile;
                auto* current_p = pP + slot * PTILE;
                const int pbase = UNIF(int(reinterpret_cast<uintptr_t>(current_p) / 16));
                uint32_t lo[4], hi[4];
                StdPairedVLoad::load<128, true>(lo, hi, current_k, cwp * 32, 0);
                auto pv = [&](auto slice) {
                    constexpr int k = decltype(slice)::value;
                    auto rV = tpv.partition_fragment_B(make_tensor(make_smem_ptr(pK),
                        Layout<Shape<Int<VWidth>, _32>, Stride<_1, Int<VWidth>>>{}));
                    static_assert(size(rV) * sizeof(E4M3) == 8 * sizeof(uint32_t));
                    auto* v0 = reinterpret_cast<uint32_t*>(&rV(0, 0, 0));
                    auto* v1 = reinterpret_cast<uint32_t*>(&rV(0, 1, 0));
                    auto rP = tpv.partition_fragment_A(make_tensor(make_smem_ptr(current_p),
                        Shape<Int<BM>, _32>{}, GenRowMajor{}));
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m)
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rP(0, m, 0)),
                            pbase + (k / 2) * (BM * 4) + m * 64 + (k & 1) * 2, 1, 32);
                    __ppu_sched_bound();
                    StdPairedVLoad::unpack<0>(v0, lo, hi);
                    StdPairedVLoad::unpack<1>(v1, lo, hi);
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m)
                        cute::gemm(mpv, rP(_, m, 0), rV(_, 0, 0), acc_o(_, m, 0));

                    StdPairedVLoad::load<128, true>(lo, hi, current_k, cwp * 32 + VWidth, k);
                    __ppu_sched_bound();
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m)
                        cute::gemm(mpv, rP(_, m, 0), rV(_, 1, 0), acc_o(_, m, 1));
                    __ppu_sched_bound();
                    StdPairedVLoad::unpack<0>(v0, lo, hi);
                    StdPairedVLoad::unpack<1>(v1, lo, hi);

                    if constexpr (k < 3) {
                        StdPairedVLoad::load<128, true>(lo, hi, current_k, cwp * 32, k + 1);
                        __ppu_sched_bound();
                    }
                    CUTE_UNROLL
                    for (int m = 0; m < MFragments; ++m) {
                        cute::gemm(mpv, rP(_, m, 0), rV(_, 0, 0), acc_o(_, m, 2));
                        cute::gemm(mpv, rP(_, m, 0), rV(_, 1, 0), acc_o(_, m, 3));
                    }
                };
                pv(Int<0>{});
                pv(Int<1>{});
                pv(Int<2>{});
                pv(Int<3>{});
                // The next PReady publishes the completed K copy and retires this PV stage.
                if (do_k) cp_async_wait<0>();
                kslot = kslot == 2 ? 0 : kslot + 1;
                next_kslot = next_kslot == 2 ? 0 : next_kslot + 1;
                p_slot ^= 1;
            }
            __ppu_barrier_sync(T::ScaleReady + qb, NTHR, kTsmBarFc);
            unsigned epi_tid = tid;
            asm volatile("" : "+r"(epi_tid));
            const int epi_warp = (epi_tid / 32) & (GatherWarps - 1), epi_lane = epi_tid & 31;
            const int epi_mi = epi_lane / 4;
            const unsigned scale_base = unsigned(reinterpret_cast<const char*>(sScale) - smem);
            const unsigned scale_index = unsigned(qb * BM + epi_mi) * sizeof(float);
            unsigned scale_offset;
            // Keep the full TSM address opaque so the unrolled loads use small relative offsets.
            asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(scale_offset) : "r"(scale_base), "r"(scale_index));
            const auto* sc = reinterpret_cast<const float*>(smem + scale_offset);
            float rs[2 * MFragments];
            CUTE_UNROLL
            for (int i = 0; i < 2 * MFragments; ++i)
                rs[i] = sc[i * 8];
            StdPairedVLoad::restore_output(acc_o);
            if (p.output_format == OutputFormat::BF16) {
                static_assert(BM * DV * sizeof(cutlass::bfloat16_t) <= KTile);
                // ScaleReady retires the last PV reads; its K stage is not reused before the next PReady.
                const int last_kslot = UNIF(next_kslot);
                auto* sOut_base = pK + last_kslot * KTile;
                auto* sOut_u2 = reinterpret_cast<uint2*>(sOut_base);
                auto* sOut_u4 = reinterpret_cast<const uint4*>(sOut_base);
                auto* dst = reinterpret_cast<cutlass::bfloat16_t*>(p.out_fp8) + int64_t(token) * p.h_q * DV;
                const int row = epi_lane / 4;
                CUTE_UNROLL
                for (int g = 0; g < 8; ++g) {
                    const int m = g / 2, j = 2 * (g & 1);
                    const float scale = rs[g];
                    const int out_row = g * 8 + row;
                    CUTE_UNROLL
                    for (int n = 0; n < 4; ++n) {
                        const int dim = epi_warp * 32 + (n & 1) * 16 + (n >> 1) * 256 + (epi_lane & 3) * 4;
                        const int col = (dim >> 3) ^ ((row & 3) << 1);
                        sOut_u2[(out_row * 64 + col) * 2 + ((dim >> 2) & 1)] = make_uint2(
                            pack_bf16_pair(make_float2(acc_o(j, m, n) * scale, acc_o(j + 1, m, n) * scale)),
                            pack_bf16_pair(make_float2(acc_o(j + 4, m, n) * scale, acc_o(j + 5, m, n) * scale)));
                    }
                    __ppu_sched_bound();
                }
                __ppu_barrier_sync(T::ConsSync, RoleThreads, kTsmBarFc);
#pragma unroll 1
                for (int g = 0; g < 8; ++g) {
                    const int out_row = g * 8 + epi_warp;
                    auto* dst_row = reinterpret_cast<uint4*>(dst + out_row * DV);
                    CUTE_UNROLL
                    for (int pass = 0; pass < 2; ++pass) {
                        const int c = epi_lane + pass * 32;
                        dst_row[c] = sOut_u4[out_row * 64 + (c ^ ((epi_warp & 3) << 1))];
                    }
                }
            } else {
                store_v32_fragment<BM / 8, true, false, 8, true, kTsmBarFc>(p, token, 0, acc_o,
                    rs, reinterpret_cast<char*>(const_cast<int*>(sIdx_cur)), epi_warp, epi_lane);
            }
            q_buf ^= 1;
            token -= grid;
        }
    }
}

bool launch_wide_h64_wi(const Params& p, bool qbf,
                           const flashmla::sparse_native_fp8::DeviceProperties& device) {
    using T = WideH64WI;
    if (qbf || device.shared_bytes < T::SharedBytes || device.max_threads < T::BlockThreads) return false;
    auto kernel = v32_wide_h64_wi_kernel;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, T::SharedBytes));
    const int grid = std::min(p.s_q, device.compute_units);
    kernel<<<dim3(grid), T::BlockThreads, T::SharedBytes, p.stream>>>(V32Params{p, SplitKVParams{}, 0, false});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

} // namespace

template<int LogicalHeads>
static void launch_fused_v32_wide(const Params& p, bool qbf);

bool try_fused_v32_fp8_wide(const Params& p, bool qbf) {
    if (p.h_q < 48 || p.cache_bytes != V32HeadDim || p.s_kv <= 0 ||
        p.stride_kv_s_kv != V32HeadDim || p.stride_indices_s_q != p.topk ||
        p.topk < 256 || p.topk > WideKimi96WI::MaxTopk || p.topk % 128 != 0)
        return false;
    const auto* device = flashmla::sparse_native_fp8::device_properties();
    if (!device || device->registers < 131072 ||
        p.s_q < (p.h_q == 48 ? 40 : device->compute_units)) return false;
    if (p.h_q == 96) return launch_wide_kimi96_wi(p, qbf, *device);
    if (p.h_q == 64) return launch_wide_h64_wi(p, qbf, *device);
    if (p.h_q != 48) return false;
    if (device->shared_bytes < flashmla_fp8_std::WideScanSharedBytes || device->max_threads < 256)
        return false;
    if (p.h_q == 48) launch_fused_v32_wide<48>(p, qbf);
    return true;
}

void run_fused_v32_fp8(
        const Params& p, const SplitKVParams& split, bool qbf) {
    const int splits = split.num_splits ? split.num_sm_parts : 1;
    if (splits == 1 && try_fused_v32_fp8_wide(p, qbf)) return;
    const bool h48_tile = p.h_q == 48 || p.h_q == 96;
    const bool direct_bf16 = p.output_format == OutputFormat::BF16;
    const int64_t grid_x = int64_t(p.s_q) * (p.h_q > 64 ? 2 : 1);
    const int bm = p.h_q <= 16 ? 16 : p.h_q == 24 ? 32 : 64;
    const int shared = bm == 16 ? v32_shared_bytes<16>() :
                       bm == 32 ? v32_shared_bytes<32>() : v32_shared_bytes<64>();
    auto kernel = v32_fp8_compact_kernel<64>;
    if (direct_bf16) {
        if (bm == 16) kernel = v32_fp8_bf16_output_kernel<16>;
        else if (bm == 32) kernel = v32_fp8_bf16_output_kernel<32, 24>;
        else if (h48_tile) kernel = v32_fp8_bf16_output_kernel<64, 48>;
        else kernel = splits > 1 ? v32_fp8_bf16_split_kernel : v32_fp8_bf16_output_kernel<64>;
    } else if (bm == 16) kernel = v32_fp8_compact_kernel<16, 8>;
    else if (bm == 32) kernel = v32_fp8_compact_kernel<32, 24>;
    else if (h48_tile) kernel = v32_fp8_compact_kernel<64, 48>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, shared));
    CompactV32Params args{{p, split, v32_kv_unit_mode(p), qbf}};
    // Give masked async copies an aligned source even for a cache with no storage.
    if (p.s_kv == 0) args.kv = p.q;
    kernel<<<dim3(grid_x, splits), Threads, shared, p.stream>>>(args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1 && direct_bf16) {
        flashmla::sparse_native_fp8::MergeParams merge;
        merge.part = split.o_accum;
        merge.plse = split.lse_accum;
        merge.out = p.out_fp8;
        merge.lse = p.lse;
        merge.tokens = p.s_q;
        merge.splits = splits;
        merge.heads = p.h_q;
        merge.stream = p.stream;
        merge.unnormalized = true;
        merge.lengths = p.h_q == 64 ? p.topk_length : nullptr;
        merge.kv_scale = p.kv_scale;
        run_native_fp8_attention_merge(merge);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

// Non-fused native D576 decode through the shared compact loop. Returns false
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

    CompactV32Params rp{};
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
    rp.stride_kv_s_kv = V32HeadDim;
    rp.stride_indices_s_q = params.width;
    rp.kv_scale = params.os;
    rp.sm_scale_log2 = params.scale;
    rp.lse = params.lse;
    rp.raw_out = static_cast<cutlass::bfloat16_t*>(params.out);
    rp.lse_queries = params.lse_queries;
    rp.qbf = params.qbf;

    auto kernel = v32_fp8_compact_kernel<64>;
    // Keep the same per-function limit as fused launches on other streams.
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize,
        v32_shared_bytes<64>()));
    kernel<<<dim3(params.queries, 1), Threads, V32RawShared, params.stream>>>(rp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

template<int LogicalHeads>
static void launch_fused_v32_wide(const Params& p, bool qbf) {
    constexpr int WideShared = flashmla_fp8_std::WideScanSharedBytes;
    static_assert(V32HeadDim == 576);
    const int n_tiles = p.topk / 128;
    using flashmla_fp8_std::resident_wide_scan_kernel;
    const bool aiu_q = LogicalHeads == 64 && !qbf &&
        flashmla::sparse_native_fp8::aiu_q_eligible(
            p.topk, p.s_kv, p.h_q, p.d_qk, p.q, p.stride_q_s_q);
    auto kernel = resident_wide_scan_kernel<false, V32Params, WideFusedPolicy<false, LogicalHeads>, LogicalHeads>();
    const auto mode = aiu_q ? flashmla_fp8_std::WideQ::Aiu : flashmla_fp8_std::WideQ::E4M3;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, WideShared));
    kernel<<<dim3(int64_t(p.s_q) * (p.h_q / LogicalHeads)), 256, WideShared, p.stream>>>(
        V32Params{p, SplitKVParams{}, 0, qbf}, static_cast<const E4M3*>(p.kv), p.indices,
        static_cast<cutlass::bfloat16_t*>(nullptr),
        p.sm_scale_log2, n_tiles, p.s_kv, p.kv_scale, p.h_q,
        nullptr, nullptr, p.attn_sink, p.topk_length, nullptr,
        0, nullptr, nullptr, nullptr, p.topk, 0, 1, 0, mode);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
