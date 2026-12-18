#include "ppu/sparse/fused_v41.h"
#include <c10/cuda/CUDAException.h>
#include <limits>
#include "ppu/sparse_native_fp8_attention.cuh"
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
constexpr int Shared = 64 * 512 * sizeof(float);

using flashmla::sparse_native_fp8::pack_v32_bf16_16;

// Round-nearest BF16 pair as a single 32-bit word (low half = v.x).
__device__ __forceinline__ uint32_t pack_bf16_pair(float2 v) {
    const __ppu_bfloat162 bf = __floats2bfloat162_rn(v.x, v.y);
    return *reinterpret_cast<const uint32_t*>(&bf);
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
        cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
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
         class Output, class Stage>
__device__ __forceinline__ void normalize_direct_pv(
    const Output& output, Stage& stage, const float (&row_scales)[Heads / 8], int lane, int warp) {
    CUTE_UNROLL
    for (int n = 0; n < 4; ++n) {
        const int dim = (WidePV ? warp * 32 + (n & 1) * 16 + (n >> 1) * 256
                                : warp * 64 + n * 16) + (lane & 3) * 4;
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
template<int Groups, bool WidePV, bool DirectBF16, class Output, int ScaleCount>
__device__ __forceinline__ void store_v32_fragment(
    const Params& p, int token, int head_group, Output& acc, const float (&rs)[ScaleCount],
    char* scratch, int warp, int lane) {
    static_assert(Groups <= ScaleCount);
    if constexpr (DirectBF16) {
        constexpr int Heads = Groups * 8;
        auto* dst = reinterpret_cast<cutlass::bfloat16_t*>(p.out_fp8)
            + (int64_t(token) * p.h_q + head_group * Heads) * DV;
        auto out = make_tensor(make_gmem_ptr(dst), Shape<Int<Heads>, Int<DV>>{}, GenRowMajor{});
        return normalize_direct_pv<Heads, Heads, true, WidePV>(acc, out, rs, lane, warp);
    }
    auto* partial = reinterpret_cast<float*>(scratch);
    auto* inverses = partial + 8 * Groups;
    const int tid = warp * 32 + lane;
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        float maximum = 0.f;
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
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
static_assert(v32_shared_bytes<16>() <= Shared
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
        cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(src + dim),
            *reinterpret_cast<cute::uint128_t*>(&stage(row, dim)), index >= 0);
}

// Flat fused attention shares the N128 QK and PV loop with flat native FP8 attention.
template<bool DirectBF16>
struct WideFusedPolicy {
    static __device__ __forceinline__ bool interleave_gather(const V32Params& p) {
        return !p.qbf && p.s_kv >= 131072;
    }
    template <class QTile>
    static __device__ __forceinline__ void prepare_q(
        const V32Params& p, int token, int group, QTile& sQt, int tid) {
        prepare_v32_q<false, 64, 64, 18>(p, token, group, sQt, sQt, tid);
    }

    // Natural-log LSE (empty row -> +inf) is independent of the output format.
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
        store_v32_fragment<8, true, DirectBF16>(p, token, group, acc, rs, scratch, warp, lane);
    }
};

template<int BM, int LogicalHeads, bool Flat, bool DirectBF16 = false, bool SplitBF16 = false>
__device__ __forceinline__ void v32_compact_attention(const CompactV32Params& p) {
    constexpr int BN = 64, Prefix = 8, DQK = V32HeadDim;
    const int h_q = BM == 64 && !Flat ? 64 : p.h_q;
    const float qk_scale_log2 = p.sm_scale_log2;
    using Traits = V32CompactTraits<BM>;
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
    const int head_groups = h_q / LogicalHeads;
    constexpr bool by_head = DirectBF16 && BM < 64;
    const int q_token = by_head ? blockIdx.x : blockIdx.x / head_groups;
    const int head_group = by_head ? blockIdx.y : blockIdx.x % head_groups;

    const int main_length = p.topk_length ? max(0, min(p.topk, p.topk_length[q_token])) : p.topk;
    const int main_tiles = (main_length + BN - 1) / BN;
    const int splits = DirectBF16 && !SplitBF16 ? 1 : int(gridDim.y);
    const int part = by_head ? 0 : int(blockIdx.y);
    const int first_tile = main_tiles * part / splits;
    int active_tiles = max(1, main_tiles);
    const int64_t part_row = (int64_t(q_token) * splits + part) * h_q + head_group * LogicalHeads;
    if (splits > 1) {
        if (!SplitBF16 && part == 0 && head_group == 0 && tid == 0) {
            p.split.num_splits[q_token] = q_token * splits;
            if (q_token == p.s_q - 1) p.split.num_splits[p.s_q] = p.s_q * splits;
        }
        // Divide the live prefix on device so graph replay can change lengths.
        active_tiles = main_tiles * (part + 1) / splits - first_tile;
        if (!active_tiles) {
            // The combine kernel skips the output load for zero-weight parts.
            if (tid < LogicalHeads) {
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
    const bool flat_kv = (BM == 64 || by_head) ? Flat : p.cache_bytes == V32HeadDim;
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
    if constexpr ((BM == 64 && LogicalHeads == 64) || by_head) {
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
            q_ready = true;
        } else if (raw) {
            prepare_v32_q<true, BM, LogicalHeads, Prefix>(p, q_token, head_group, sQt, tail, tid);
            q_ready = true;
        }
    }
    if (!q_ready)
        prepare_v32_q<false, BM, LogicalHeads, Prefix>(p, q_token, head_group, sQt, tail, tid);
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
                sPmax, sRunMax, sScale, sFlag, tid, qk_scale_log2, LogicalHeads == 8);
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
        if constexpr (BM == 64) {
            accumulate_pv_64_heads(pK + (t & 1) * KTILE, pP, rP, mpv, acc_o);
        } else {
            accumulate_pv_direct<BM>(pK + (t & 1) * KTILE, pP, rP, mpv, acc_o);
        }

        if (t + 1 < active_tiles) {
            if constexpr (LogicalHeads != 8) {
                if (!flat_kv) finish_K(t + 1);
            }
            __syncthreads();
        }
    }
    if constexpr (SplitBF16) {
        // Keep the unscaled FP32 numerator and the two softmax statistics
        // separate. A large logit can hide the count in a rounded LSE.
        if (tid < LogicalHeads) {
            reinterpret_cast<float2*>(p.split.lse_accum)[part_row + tid] =
                make_float2(sRunMax[tid], sRunSum[tid]);
        }
        float ones[BM / 8];
        CUTE_UNROLL
        for (int j = 0; j < BM / 8; ++j) ones[j] = 1.f;
        auto partial = make_tensor(make_gmem_ptr(p.split.o_accum + part_row * DV),
            Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
        return normalize_direct_pv<BM, LogicalHeads>(acc_o, partial, ones, lane, wp);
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
                head_group * LogicalHeads + tid, p.h_q, p.lse_queries,
                sum > 0.f ? sRunMax[tid] + log2f(sum / P_SCALE) : -INFINITY);
        }
        auto out = make_tensor(make_gmem_ptr(p.raw_out + part_row * DV),
            Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
        normalize_direct_pv<BM, LogicalHeads, true>(acc_o, out, rs, lane, wp);
        return;
    }
    if (tid < LogicalHeads) {
        const float sum = sRunSum[tid];
        float* lse = splits > 1 ? p.split.lse_accum : p.lse;
        if ((BM != 64 || Flat) && p.max_logits)
            p.max_logits[part_row + tid] = sum > 0.f ? peak * float(M_LN2) : -INFINITY;
        lse[part_row + tid] = sum > 0.f
            ? (sRunMax[tid] + log2f(sum / P_SCALE)) * float(M_LN2)
            : (splits > 1 ? -INFINITY : INFINITY);
    }
    if (splits > 1) {
        auto partial = make_tensor(make_gmem_ptr(p.split.o_accum + part_row * DV),
            Shape<Int<LogicalHeads>, Int<DV>>{}, GenRowMajor{});
        normalize_direct_pv<BM, LogicalHeads>(acc_o, partial, rs, lane, wp);
        return;
    }
    // V3.2 has no inverse output RoPE. Reduce and pack each eight-head
    // group directly from the PV registers, including the H64 tile.
    store_v32_fragment<LogicalHeads / 8, false, DirectBF16>(p, q_token, head_group, acc_o, rs, smem, wp, lane);
}

__global__ __launch_bounds__(Threads, 2)
void v32_fp8_bf16_output_kernel(CompactV32Params p) {
    v32_compact_attention<64, 64, true, true>(p);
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
        if (blockIdx.y < 4) v32_compact_attention<16, 16, true, true>(p);
    } else if (blockIdx.y < 2) {
        v32_compact_attention<32, 32, true, true>(p);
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

} // namespace

static void launch_fused_v32_wide(const Params& p, bool qbf);

void run_fused_v32_fp8(
        const Params& p, const SplitKVParams& split, bool qbf) {
    const bool h8 = p.h_q == 8;
    // Prefill and compact E4M3 caches share the resident-Q scan.
    // Legacy 656-byte pages are converted directly in the compact loop.
    if (p.cache_bytes == V32HeadDim && p.s_kv > 0 && !h8 && p.stride_kv_s_kv == V32HeadDim &&
        p.stride_indices_s_q == p.topk && p.topk >= 256 && p.topk % 128 == 0) {
        const auto* device = flashmla::sparse_native_fp8::device_properties();
        if (device && device->shared_bytes >= flashmla_fp8_std::WideScanSharedBytes &&
            device->max_threads >= 256 && device->registers >= 131072 &&
            int64_t(p.s_q) * (p.h_q / 64) >= device->compute_units) {
            launch_fused_v32_wide(p, qbf);
            return;
        }
    }
    const int splits = split.num_splits ? split.num_sm_parts : 1;
    const int head_groups = h8 ? 1 : p.h_q / 64;
    const int shared = h8 ? v32_shared_bytes<16>() : v32_shared_bytes<64>();
    auto kernel = h8 ? v32_fp8_compact_kernel<16, 8> : v32_fp8_compact_kernel<64>;
    if (p.output_format == OutputFormat::BF16)
        kernel = splits > 1 ? v32_fp8_bf16_split_kernel : v32_fp8_bf16_output_kernel;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, shared));
    CompactV32Params args{{p, split, v32_kv_unit_mode(p), qbf}};
    // An empty cache masks every row. Give predicated copies a valid,
    // aligned source address even when the cache has no backing storage.
    if (p.mode == FwdMode::Decode && p.s_kv == 0) args.kv = p.q;
    kernel<<<dim3(p.s_q * head_groups, splits), Threads, shared, p.stream>>>(args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1 && p.output_format == OutputFormat::BF16) {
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
        merge.lengths = p.topk_length;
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

static void launch_fused_v32_wide(const Params& p, bool qbf) {
    constexpr int WideShared = flashmla_fp8_std::WideScanSharedBytes;
    static_assert(V32HeadDim == 576);
    const int n_tiles = p.topk / 128;
    using flashmla_fp8_std::resident_wide_scan_kernel;
    const bool aiu_q = !qbf &&
        flashmla::sparse_native_fp8::aiu_q_eligible(
            p.topk, p.s_kv, p.h_q, p.d_qk, p.q, p.stride_q_s_q);
    auto kernel = p.output_format == OutputFormat::BF16
        ? resident_wide_scan_kernel<false, V32Params, WideFusedPolicy<true>>()
        : resident_wide_scan_kernel<false, V32Params, WideFusedPolicy<false>>();
    const auto mode = aiu_q ? flashmla_fp8_std::WideQ::Aiu : flashmla_fp8_std::WideQ::E4M3;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, WideShared));
    kernel<<<dim3(p.s_q * (p.h_q / 64)), 256, WideShared, p.stream>>>(
        V32Params{p, SplitKVParams{}, 0, qbf}, static_cast<const E4M3*>(p.kv), p.indices,
        static_cast<cutlass::bfloat16_t*>(nullptr),
        p.sm_scale_log2, n_tiles, p.s_kv, p.kv_scale, p.h_q,
        nullptr, nullptr, p.attn_sink, p.topk_length, nullptr,
        0, nullptr, nullptr, nullptr, p.topk, 0, 1, 0, mode);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
