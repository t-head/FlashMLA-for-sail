#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <set>
#include <tuple>
#include <type_traits>
#include <cutlass/float8.h>

#include "sparse/fused_v41.h"
#include "sparse/fused_v41_output.cuh"
#include "ppuxx/decode/combine/fused_v41.h"
#include "decode/sparse/splitkv_mla.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

namespace splitkv {

using namespace cute;

template<int Heads, bool PagePow2, bool ThinH8 = false, bool WideThinH8 = false, int HeadDim = 512>
using Traits = Flash_fwd_kernel_traits<
    HeadDim, Heads == 8 ? (ThinH8 ? 8 : 16) : 64, Heads == 8 && !WideThinH8 ? 32 : 64,
    Heads == 8 && !WideThinH8 ? 8 : 16,
    /*Is_Q_in_regs=*/true, /*Share_Q_K_smem=*/false,
    cutlass::bfloat16_t, 512, /*CrossCut=*/true, /*USE_MMA_M8=*/Heads == 8 && ThinH8,
    /*AtomLayoutQ=*/Heads == 8 ? 1 : 4, /*AtomLayoutP=*/Heads == 8 ? 1 : 2,
    Heads == 8 && !WideThinH8 ? 32 : 64, 2,
    /*kNWarps0=*/Heads == 8 ? (WideThinH8 ? 4 : 2) : 16, PagePow2>;

struct NativeH64V4AsyncQ : Traits<64, true> {
    static constexpr bool kNativeWideDequant = true;
};

template<typename KT>
inline constexpr bool kNativeWideH8 = KT::kBlockM == 16 && KT::kBlockN == 64
    && KT::kNThreads == 512;

template<typename KT>
struct NativeH8V32WideDequant : KT {
    static constexpr bool kNativeWideDequant = true;
};

template<typename KT>
struct NativeH8V4WideDequant : KT {
    static constexpr bool kNativeWideDequant = true;
};

template<typename KT>
struct NativeH64V32WideDequant : KT {
    static constexpr bool kNativeWideDequant = true;
};

template<typename KT, bool ExtraFP4>
constexpr size_t scratch_offset() {
    return KT::kSmemSizeAccum + KT::kBlockN * 2 * sizeof(int)
        + (ExtraFP4 && KT::kBlockM > 32 ? flash::kFp4LutEntries * sizeof(uint32_t) : 0);
}

template<typename KT>
constexpr size_t scratch_bytes() {
    return (KT::kNThreads + KT::kBlockM) * sizeof(float);
}

__forceinline__ __device__ float2 apply_rope(float2 x, float c, float s) {
    return float2{fmaf(x.x, c, -x.y * s), fmaf(x.x, s, x.y * c)};
}

template<int Rows>
__forceinline__ __device__ int native_offset(int row, int dim) {
#if ACOMPUTE_VERSION == 10000
    // All callers address nonnegative rows/dimensions. Keep this permutation
    // unsigned so power-of-two divisions do not emit signed remainder fixes.
    const uint32_t r = uint32_t(row), d = uint32_t(dim);
    const uint32_t tile = d >> 6, col = d & 63u, slice = col >> 4;
    const uint32_t rotation = (((slice & 1u) << 1) + ((slice & 2u) >> 1)) * 2u;
    const uint32_t vec = (((r & 3u) * 2u + ((col & 15u) >> 3)) ^ ((r >> 2) & 1u));
    return int(tile * Rows * 64u + slice * Rows * 16u + (r >> 2) * 64u
        + ((vec + rotation) & 7u) * 8u + (col & 7u));
#else
    const int tile = dim / 64;
    const int col = dim % 64;
    return tile * Rows * 64 + row * 64 + (col ^ ((row & 7) << 3));
#endif
}

template<typename KT, bool ExtraFP4>
__forceinline__ __device__ float* scratch(char* smem) {
    return reinterpret_cast<float*>(smem + scratch_offset<KT, ExtraFP4>());
}

template<typename KT, bool ExtraFP4, typename P>
__forceinline__ __device__ void load_q(
    const P& p, int token, int h_k_idx, char* smem, int tidx) {
    using Element = cutlass::bfloat16_t;
    constexpr int kBlockM = KT::kBlockM;
    constexpr bool kWideThinH8 = kBlockM == 8 && KT::kBlockN == 64 && KT::kNThreads == 512;
    static_assert(!kWideThinH8 || (!P::kEnableNorm && !P::per_token_scale));
    constexpr int kQThreads = kWideThinH8 ? 256 : KT::kNThreads;
    constexpr int kParts = kQThreads / kBlockM;
    constexpr int kChunks = KT::kHeadDim / 16;
    constexpr int kRopeStart = KT::kHeadDim - 64;
    // Only this helper returns: all 512 threads still reach the caller's Q/K barriers.
    if constexpr (kWideThinH8) { if (tidx >= kQThreads) return; }
    static_assert((KT::kHeadDim == 512 || KT::kHeadDim == 576) && (kParts & (kParts - 1)) == 0);
    static_assert(kBlockM * KT::kHeadDim * sizeof(Element) <= KT::kSmemQSize);
    static_assert(!KT::Share_Q_K_smem);
    constexpr bool h8 = kBlockM == 16;
    constexpr bool fixed_h64_q = std::is_same_v<KT, NativeH64V4AsyncQ>;
    static_assert(!fixed_h64_q || (kBlockM == 64 && KT::kHeadDim == 512 &&
        KT::Is_Q_in_regs && !P::kEnableNorm && !ExtraFP4 && P::per_token_scale));
    const int row = h8 ? (tidx % 8) + (tidx / (8 * kParts)) * 8 : tidx % kBlockM;
    const int part = h8 ? (tidx / 8) % kParts : tidx / kBlockM;
    const int head = h_k_idx * kBlockM + row;
    const int real_heads = fixed_h64_q ? 64 : p.real_heads;
    const bool live = fixed_h64_q || head < real_heads;
    const Element* src = reinterpret_cast<const Element*>(p.q_ptr)
        + int64_t(token) * p.stride_q_token + head * 16;
    Element* dst = reinterpret_cast<Element*>(smem);
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < (kChunks + kParts - 1) / kParts; ++k) {
        const int chunk = part + k * kParts;
        // The 576-dim tail must not write past Q into the adjacent KV storage.
        if constexpr (kChunks % kParts != 0) {
            if (chunk >= kChunks) continue;
        }
        if constexpr ((fixed_h64_q ||
                       (h8 && !P::kEnableNorm && (ExtraFP4 || kNativeWideH8<KT>) && P::per_token_scale))
                      && ACOMPUTE_VERSION >= 10500) {
            if ((fixed_h64_q || !p.tile_scheduler_metadata_ptr) && chunk < kRopeStart / 16) {
                // The existing Q commit and wait_group<1> in compute_attn
                // retire these copies before the Q register load.
                const Element* source = reinterpret_cast<const Element*>(p.q_ptr)
                    + int64_t(token) * p.stride_q_token + (live ? head : 0) * 16
                    + int64_t(chunk) * (real_heads * 16);
                const auto* g = reinterpret_cast<const cute::uint128_t*>(source);
                PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                    g[0], *reinterpret_cast<cute::uint128_t*>(
                        dst + native_offset<kBlockM>(row, chunk * 16)), live);
                PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                    g[1], *reinterpret_cast<cute::uint128_t*>(
                        dst + native_offset<kBlockM>(row, chunk * 16 + 8)), live);
                continue;
            }
        }
        uint4 raw[2]{};
        if (live) {
            const uint4* g = reinterpret_cast<const uint4*>(
                src + int64_t(chunk) * (real_heads * 16));
            raw[0] = __ldg(g);
            raw[1] = __ldg(g + 1);
        }
        if constexpr (!P::kEnableNorm && (h8 || ACOMPUTE_VERSION == 10000)) {
            if (chunk < kRopeStart / 16 || !live) {
                *reinterpret_cast<uint4*>(dst + native_offset<kBlockM>(row, chunk * 16)) = raw[0];
                *reinterpret_cast<uint4*>(dst + native_offset<kBlockM>(row, chunk * 16 + 8)) = raw[1];
                continue;
            }
        }
        float x[16];
        const Element* e = reinterpret_cast<const Element*>(raw);
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = float(e[i]);
        if constexpr (P::kEnableNorm) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) sum = fmaf(x[i], x[i], sum);
        }
        if (chunk >= kRopeStart / 16 && live) {
            const int position = __ldg(p.token_positions + token);
            const float* rope = p.cos_sin_cache + int64_t(position) * 64;
            #pragma unroll
            for (int i = 0; i < 16; i += 2) {
                const int pair = (chunk * 16 + i - kRopeStart) / 2;
                const float2 rotated = apply_rope(float2{x[i], x[i + 1]},
                    __ldg(rope + pair), __ldg(rope + 32 + pair));
                x[i] = rotated.x;
                x[i + 1] = rotated.y;
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            alignas(16) Element packed[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) packed[j] = Element(x[h * 8 + j]);
            *reinterpret_cast<uint4*>(dst + native_offset<kBlockM>(row, chunk * 16 + h * 8))
                = *reinterpret_cast<const uint4*>(packed);
        }
    }
    if constexpr (P::kEnableNorm) {
        float* partials = scratch<KT, ExtraFP4>(smem);
        float* norm = partials + KT::kNThreads;
        partials[part * kBlockM + row] = sum;
        __syncthreads();
        if (tidx < kBlockM) {
            static_assert(kParts == 8 || kParts == 16);
            float sums[kParts / 8];
            #pragma unroll
            for (int group = 0; group < kParts / 8; ++group) {
                const float* group_partials = partials + group * 8 * kBlockM + tidx;
                const float s01 = __fadd_rn(group_partials[0], group_partials[kBlockM]);
                const float s23 = __fadd_rn(group_partials[2 * kBlockM], group_partials[3 * kBlockM]);
                const float s45 = __fadd_rn(group_partials[4 * kBlockM], group_partials[5 * kBlockM]);
                const float s67 = __fadd_rn(group_partials[6 * kBlockM], group_partials[7 * kBlockM]);
                sums[group] = __fadd_rn(__fadd_rn(s01, s23), __fadd_rn(s45, s67));
            }
            float sqr = sums[0];
            if constexpr (kParts == 16) {
                sqr = __fadd_rn(sums[0], sums[1]);
            }
            // Apply this FP32 factor to QK scores, not to a second BF16 Q image.
            norm[tidx] = h_k_idx * kBlockM + tidx < p.real_heads
                ? rsqrtf(sqr / float(KT::kHeadDim) + p.rms_norm_eps) : 1.0f;
        }
        __syncthreads();
    }
}

template<typename KT, bool ExtraFP4, typename Frag, typename ThrMma>
__forceinline__ __device__ void load_row_scale(Frag& frag, ThrMma& thr_mma, char* smem) {
    const float* norm = scratch<KT, ExtraFP4>(smem) + KT::kNThreads;
    Tensor cS = make_identity_tensor(Shape<Int<KT::kBlockM>, Int<KT::kBlockN>>{});
    Tensor tScS = thr_mma.partition_C(cS);
    static_assert(decltype(size(tScS))::value == decltype(size(frag))::value);
    #pragma unroll
    for (int i = 0; i < size(frag); ++i) frag(i) = norm[get<0>(tScS(i))];
}

#if ACOMPUTE_VERSION == 10000
// Exponent plus four fraction bits retain every E4M3 rounding boundary.
// Each entry stores the tie and its first successor. A readonly global table
// uses the data cache, avoiding divergent constant-memory serialization.
inline __device__ const uint16_t kFp8RoundLookup[4096] = {
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0100, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101,
    0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0202, 0x0202, 0x0202, 0x0202, 0x0202, 0x0202, 0x0202, 0x0202,
    0x0202, 0x0202, 0x0202, 0x0202, 0x0302, 0x0303, 0x0303, 0x0303, 0x0303, 0x0303, 0x0303, 0x0303, 0x0404, 0x0404, 0x0404, 0x0404,
    0x0404, 0x0404, 0x0504, 0x0505, 0x0505, 0x0505, 0x0606, 0x0606, 0x0606, 0x0606, 0x0706, 0x0707, 0x0707, 0x0707, 0x0808, 0x0808,
    0x0808, 0x0908, 0x0909, 0x0a0a, 0x0a0a, 0x0b0a, 0x0b0b, 0x0c0c, 0x0c0c, 0x0d0c, 0x0d0d, 0x0e0e, 0x0e0e, 0x0f0e, 0x0f0f, 0x1010,
    0x1010, 0x1110, 0x1111, 0x1212, 0x1212, 0x1312, 0x1313, 0x1414, 0x1414, 0x1514, 0x1515, 0x1616, 0x1616, 0x1716, 0x1717, 0x1818,
    0x1818, 0x1918, 0x1919, 0x1a1a, 0x1a1a, 0x1b1a, 0x1b1b, 0x1c1c, 0x1c1c, 0x1d1c, 0x1d1d, 0x1e1e, 0x1e1e, 0x1f1e, 0x1f1f, 0x2020,
    0x2020, 0x2120, 0x2121, 0x2222, 0x2222, 0x2322, 0x2323, 0x2424, 0x2424, 0x2524, 0x2525, 0x2626, 0x2626, 0x2726, 0x2727, 0x2828,
    0x2828, 0x2928, 0x2929, 0x2a2a, 0x2a2a, 0x2b2a, 0x2b2b, 0x2c2c, 0x2c2c, 0x2d2c, 0x2d2d, 0x2e2e, 0x2e2e, 0x2f2e, 0x2f2f, 0x3030,
    0x3030, 0x3130, 0x3131, 0x3232, 0x3232, 0x3332, 0x3333, 0x3434, 0x3434, 0x3534, 0x3535, 0x3636, 0x3636, 0x3736, 0x3737, 0x3838,
    0x3838, 0x3938, 0x3939, 0x3a3a, 0x3a3a, 0x3b3a, 0x3b3b, 0x3c3c, 0x3c3c, 0x3d3c, 0x3d3d, 0x3e3e, 0x3e3e, 0x3f3e, 0x3f3f, 0x4040,
    0x4040, 0x4140, 0x4141, 0x4242, 0x4242, 0x4342, 0x4343, 0x4444, 0x4444, 0x4544, 0x4545, 0x4646, 0x4646, 0x4746, 0x4747, 0x4848,
    0x4848, 0x4948, 0x4949, 0x4a4a, 0x4a4a, 0x4b4a, 0x4b4b, 0x4c4c, 0x4c4c, 0x4d4c, 0x4d4d, 0x4e4e, 0x4e4e, 0x4f4e, 0x4f4f, 0x5050,
    0x5050, 0x5150, 0x5151, 0x5252, 0x5252, 0x5352, 0x5353, 0x5454, 0x5454, 0x5554, 0x5555, 0x5656, 0x5656, 0x5756, 0x5757, 0x5858,
    0x5858, 0x5958, 0x5959, 0x5a5a, 0x5a5a, 0x5b5a, 0x5b5b, 0x5c5c, 0x5c5c, 0x5d5c, 0x5d5d, 0x5e5e, 0x5e5e, 0x5f5e, 0x5f5f, 0x6060,
    0x6060, 0x6160, 0x6161, 0x6262, 0x6262, 0x6362, 0x6363, 0x6464, 0x6464, 0x6564, 0x6565, 0x6666, 0x6666, 0x6766, 0x6767, 0x6868,
    0x6868, 0x6968, 0x6969, 0x6a6a, 0x6a6a, 0x6b6a, 0x6b6b, 0x6c6c, 0x6c6c, 0x6d6c, 0x6d6d, 0x6e6e, 0x6e6e, 0x6f6e, 0x6f6f, 0x7070,
    0x7070, 0x7170, 0x7171, 0x7272, 0x7272, 0x7372, 0x7373, 0x7474, 0x7474, 0x7574, 0x7575, 0x7676, 0x7676, 0x7776, 0x7777, 0x7878,
    0x7878, 0x7978, 0x7979, 0x7a7a, 0x7a7a, 0x7b7a, 0x7b7b, 0x7c7c, 0x7c7c, 0x7d7c, 0x7d7d, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e, 0x7e7e,
    0x7f7e, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f, 0x7f7f,
};

__forceinline__ __device__ uint8_t fp8_from_float_sm80(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t magnitude = bits & 0x7fffffffu;
    const uint32_t entry = __ldg(kFp8RoundLookup + (magnitude >> 19));
    const uint32_t shift = uint32_t((magnitude & 0x7ffffu) != 0) * 8;
    const uint32_t code = (entry >> shift) & 0xffu;
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t finite_mask = 0u - uint32_t(code != 0x7fu);
    return uint8_t(code | (sign & finite_mask));
}
#else
__forceinline__ __device__ uint8_t fp8_from_float_sm80(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t magnitude = bits & 0x7fffffffu;
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t clipped = min(magnitude, 0x43e00000u);
    const uint32_t normal = (clipped - 0x3c000000u + 0x7ffffu + ((clipped >> 20) & 1u)) >> 20;
    const uint32_t subnormal = __float2uint_rn(__uint_as_float(clipped) * 512.0f);
    // Integer masks avoid changing the execution mask for each output element.
    const uint32_t subnormal_mask = 0u - ((clipped - 0x3c800000u) >> 31);
    const uint32_t rounded = normal ^ ((normal ^ subnormal) & subnormal_mask);
    const uint32_t encoded = sign | rounded;
    const uint32_t nan_mask = 0u - ((0x7f800000u - magnitude) >> 31);
    return uint8_t(encoded ^ ((encoded ^ 0x7fu) & nan_mask));
}
#endif

__forceinline__ __device__ uint16_t fp8_pair_from_float(float low, float high) {
#if ACOMPUTE_VERSION >= 10500
    uint16_t result;
    asm volatile("ppu.cvt.rtte.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(result) : "f"(high), "f"(low));
    return result;
#elif ACOMPUTE_VERSION == 10000
    return uint16_t(fp8_from_float_sm80(low)) | (uint16_t(fp8_from_float_sm80(high)) << 8);
#else
    return uint16_t(cutlass::float_e4m3_t::from_float(low).storage)
        | (uint16_t(cutlass::float_e4m3_t::from_float(high).storage) << 8);
#endif
}

__forceinline__ __device__ uint16_t pack_output_pair(OutputFormat format, float low, float high) {
    if (format == OutputFormat::INT8) {
        return uint16_t(output::pack_int8(low)) | (uint16_t(output::pack_int8(high)) << 8);
    }
    return fp8_pair_from_float(low, high);
}

// Reuse the retired KV storage after the FP32 output image for this epilogue.
// Each scale belongs to one token and eight complete 512-channel heads.
template<typename KT, bool H8, bool EnableNorm = true, typename P, typename TensorO, typename Retired>
__forceinline__ __device__ void store_per_token_output(
    const P& p, int64_t token, int first_head, char* smem, TensorO& sO, Retired& retired,
    const bool* valid = nullptr, const float* lse = nullptr) {
    const auto format = ACOMPUTE_VERSION == 10000 ? p.output_format : OutputFormat::FP8;
    constexpr int kGroups = H8 ? 1 : KT::kBlockM / 8;
    constexpr int kThreadsPerGroup = KT::kNThreads / kGroups;
    constexpr int kWarpsPerGroup = kThreadsPerGroup / 32;
    constexpr int kWarps = KT::kNThreads / 32;
    constexpr bool kCooperativeScale = H8 && !EnableNorm && ACOMPUTE_VERSION >= 10500;
    constexpr size_t kStageBytes = cute::cosize(typename KT::SmemLayoutO{}) * sizeof(float);
    static_assert(KT::kBlockM % 8 == 0 && KT::kHeadDimV == 512);
    static_assert(KT::kNThreads % kGroups == 0 && kThreadsPerGroup % 32 == 0);
    static_assert(kStageBytes + (kWarps + kGroups) * sizeof(float) <= KT::kSmemSizeAccum);
    float* partials = reinterpret_cast<float*>(smem + kStageBytes);
    float* inverses = partials + kWarps;
    const int tidx = threadIdx.x;
    const int group = tidx / kThreadsPerGroup;
    const int group_lane = tidx % kThreadsPerGroup;
    const int global_group = first_head / 8 + group;
    const float* rope = nullptr;
    if constexpr (KT::kHeadDim == 512) {
        const int position = __ldg(p.token_positions + token);
        rope = p.cos_sin_cache + int64_t(position) * 64;
    }

    auto publish_inverse = [&](float amax) {
        if constexpr (!EnableNorm) {
            // All warps in a WV group need the same maximum. After publishing
            // partials, each warp derives its own inverse, so no CTA barrier
            // follows the independent global SF write.
            if constexpr (kWarpsPerGroup > 1) {
                if (tidx % 32 == 0) partials[tidx / 32] = amax;
                __syncthreads();
            }
            if constexpr (kCooperativeScale) {
                static_assert(H8 && kWarpsPerGroup <= 32);
                const int lane = tidx % 32;
                const float partial = lane < kWarpsPerGroup
                    ? fmaxf(1e-4f, partials[group * kWarpsPerGroup + lane]) : 1e-4f;
                amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(partial)));
            }
            float inverse = 0.0f;
            if (tidx % 32 == 0) {
                if constexpr (kWarpsPerGroup > 1 && !kCooperativeScale) {
                    amax = 1e-4f;
                    #pragma unroll
                    for (int warp = 0; warp < kWarpsPerGroup; ++warp)
                        amax = fmaxf(amax, partials[group * kWarpsPerGroup + warp]);
                }
                const float scale = output::quant_scale(amax, format);
                inverse = 1.0f / scale;
                if (group_lane == 0 && global_group < p.h_q / 8) {
                    reinterpret_cast<float*>(p.out_sf)[token * p.stride_out_sf_token
                        + int64_t(global_group) * p.stride_out_sf_group] = scale;
                }
            }
            return __shfl_sync(0xffffffff, inverse, 0);
        } else {
            if (tidx % 32 == 0) partials[tidx / 32] = amax;
            __syncthreads();
            if (group_lane == 0) {
                #pragma unroll
                for (int warp = 0; warp < kWarpsPerGroup; ++warp)
                    amax = fmaxf(amax, partials[group * kWarpsPerGroup + warp]);
                const float scale = output::quant_scale(amax, format);
                inverses[group] = 1.0f / scale;
                if (global_group < p.h_q / 8) {
                    reinterpret_cast<float*>(p.out_sf)[token * p.stride_out_sf_token
                        + int64_t(global_group) * p.stride_out_sf_group] = scale;
                }
            }
            __syncthreads();
            return inverses[group];
        }
    };

    if constexpr (H8 && kThreadsPerGroup == 256) {
        // Each H8 thread owns two vectors. Keep the post-RoPE FP32 bits
        // across the scale reduction instead of storing and reloading sO.
        alignas(16) float retained[2][8]{};
        float amax = 1e-4f;
        float amax1 = 0.0f, amax2 = 0.0f, amax3 = 0.0f;
        cute::for_each(make_seq<2>{}, [&](auto slot) {
            constexpr int kSlot = decltype(slot)::value;
            const int vector = group_lane + kSlot * kThreadsPerGroup;
            const int row = group * 8 + vector / 64;
            const int col = (vector % 64) * 8;
            const int head = first_head + row;
            const bool live = head < p.h_q && (valid ? valid[row]
                : (!lse || ((__float_as_uint(lse[token * p.h_q + head]) & 0x7f800000u) != 0x7f800000u)));
            auto& values = retained[kSlot];
            if (live) {
                *reinterpret_cast<float4*>(values) = *reinterpret_cast<const float4*>(&sO(row, col));
                *reinterpret_cast<float4*>(values + 4) = *reinterpret_cast<const float4*>(&sO(row, col + 4));
            }
            if constexpr (KT::kHeadDim == 512) {
                if (col >= 448) {
                    #pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        const int pair = (col - 448 + i) / 2;
                        const float2 x = apply_rope(float2{values[i], values[i + 1]},
                            __ldg(rope + pair), -__ldg(rope + 32 + pair));
                        values[i] = x.x;
                        values[i + 1] = x.y;
                    }
                }
            }
            if constexpr (!EnableNorm) {
                #pragma unroll
                for (int i = 0; i < 8; i += 4) {
                    amax = fmaxf(amax, fabsf(values[i]));
                    amax1 = fmaxf(amax1, fabsf(values[i + 1]));
                    amax2 = fmaxf(amax2, fabsf(values[i + 2]));
                    amax3 = fmaxf(amax3, fabsf(values[i + 3]));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(values[i]));
            }
        });
        if constexpr (!EnableNorm)
            amax = fmaxf(fmaxf(amax, amax1), fmaxf(amax2, amax3));
        if constexpr (!EnableNorm && ACOMPUTE_VERSION >= 10500) {
            // Each lane maximum is positive (floor1e-4). Its unsigned IEEE
            // bits have the same ordering; SM89 lowers this to v.red.max.u32.
            amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(amax)));
        } else {
        #pragma unroll
        for (int delta = 16; delta > 0; delta /= 2)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta));
        }
        const float scale_inv = publish_inverse(amax);
        cute::for_each(make_seq<2>{}, [&](auto slot) {
            constexpr int kSlot = decltype(slot)::value;
            const int vector = group_lane + kSlot * kThreadsPerGroup;
            const int row = group * 8 + vector / 64;
            const int col = (vector % 64) * 8;
            if (first_head + row >= p.h_q) return;
            const auto& values = retained[kSlot];
            uint2 packed;
            #pragma unroll
            for (int i = 0; i < 8; i += 4) {
                const uint32_t low = pack_output_pair(format, values[i] * scale_inv,
                    values[i + 1] * scale_inv);
                const uint32_t high = pack_output_pair(format, values[i + 2] * scale_inv,
                    values[i + 3] * scale_inv);
                (i == 0 ? packed.x : packed.y) = low | (high << 16);
            }
            const int64_t offset = token * p.h_q * 512 + int64_t(global_group) * 4096
                + (col / 32) * (8 * 32) + (row % 8) * 32 + col % 32;
            *reinterpret_cast<uint2*>(p.out_fp8 + offset) = packed;
        });
        return;
    }
    if constexpr (!EnableNorm && !H8) {
        // The MMA accumulator is retired after staging O. Keep the transformed
        // values there until the group scale is ready instead of staging twice.
        constexpr int kVectors = 512 / kThreadsPerGroup;
        static_assert(decltype(cute::size(retired))::value >= kVectors * 8);
        float amax = 1e-4f;
        float amax1 = 0.0f, amax2 = 0.0f, amax3 = 0.0f;
        cute::for_each(make_seq<kVectors>{}, [&](auto slot) {
        constexpr int kSlot = decltype(slot)::value;
        const int vector = group_lane + kSlot * kThreadsPerGroup;
        const int row = group * 8 + vector / 64;
        const int col = (vector % 64) * 8;
        const int head = first_head + row;
        const bool live = head < p.h_q && (valid ? valid[row]
            : (!lse || ((__float_as_uint(lse[token * p.h_q + head]) & 0x7f800000u) != 0x7f800000u)));
        alignas(16) float values[8]{};
        if (live) {
            *reinterpret_cast<float4*>(values) = *reinterpret_cast<const float4*>(&sO(row, col));
            *reinterpret_cast<float4*>(values + 4) = *reinterpret_cast<const float4*>(&sO(row, col + 4));
        }
        if constexpr (KT::kHeadDim == 512) {
            if (col >= 448) {
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const int pair = (col - 448 + i) / 2;
                    const float2 x = apply_rope(float2{values[i], values[i + 1]},
                        __ldg(rope + pair), -__ldg(rope + 32 + pair));
                    values[i] = x.x;
                    values[i + 1] = x.y;
                }
            }
        }
        if constexpr (!EnableNorm) {
                #pragma unroll
                for (int i = 0; i < 8; i += 4) {
                    amax = fmaxf(amax, fabsf(values[i]));
                    amax1 = fmaxf(amax1, fabsf(values[i + 1]));
                    amax2 = fmaxf(amax2, fabsf(values[i + 2]));
                    amax3 = fmaxf(amax3, fabsf(values[i + 3]));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(values[i]));
            }
        #pragma unroll
        for (int i = 0; i < 8; ++i) retired(kSlot * 8 + i) = values[i];
        });
    if constexpr (!EnableNorm)
            amax = fmaxf(fmaxf(amax, amax1), fmaxf(amax2, amax3));
    if constexpr (!EnableNorm && ACOMPUTE_VERSION >= 10500) {
            // Each lane maximum is positive (floor1e-4). Its unsigned IEEE
            // bits have the same ordering; SM89 lowers this to v.red.max.u32.
            amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(amax)));
        } else {
    #pragma unroll
    for (int delta = 16; delta > 0; delta /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta));
        }
    const float scale_inv = publish_inverse(amax);
        auto pack_vectors = [&](auto pack_format) {
            cute::for_each(make_seq<kVectors>{}, [&](auto slot) {
                constexpr int kSlot = decltype(slot)::value;
                const int vector = group_lane + kSlot * kThreadsPerGroup;
                const int row = group * 8 + vector / 64;
                const int col = (vector % 64) * 8;
                if (first_head + row >= p.h_q) return;
                uint2 packed;
                #pragma unroll
                for (int i = 0; i < 8; i += 4) {
                    const uint32_t low = pack_output_pair(pack_format, retired(kSlot * 8 + i) * scale_inv,
                        retired(kSlot * 8 + i + 1) * scale_inv);
                    const uint32_t high = pack_output_pair(pack_format, retired(kSlot * 8 + i + 2) * scale_inv,
                        retired(kSlot * 8 + i + 3) * scale_inv);
                    (i == 0 ? packed.x : packed.y) = low | (high << 16);
                }
                const int64_t offset = token * p.h_q * 512 + int64_t(global_group) * 4096
                    + (col / 32) * (8 * 32) + (row % 8) * 32 + col % 32;
                *reinterpret_cast<uint2*>(p.out_fp8 + offset) = packed;
            });
        };
        if constexpr (ACOMPUTE_VERSION == 10000 && KT::kHeadDim == 576) {
            if (format == OutputFormat::INT8) {
                pack_vectors(cute::C<OutputFormat::INT8>{});
            } else {
                pack_vectors(cute::C<OutputFormat::FP8>{});
            }
        } else {
            pack_vectors(format);
        }
        return;
    }
    float amax = 1e-4f;
    #pragma unroll
    for (int vector = group_lane; vector < 4096 / 8; vector += kThreadsPerGroup) {
        const int row = group * 8 + vector / 64;
        const int col = (vector % 64) * 8;
        const int head = first_head + row;
        const bool live = head < p.h_q && (valid ? valid[row]
            : (!lse || ((__float_as_uint(lse[token * p.h_q + head]) & 0x7f800000u) != 0x7f800000u)));
        alignas(16) float values[8]{};
        if (live) {
            *reinterpret_cast<float4*>(values) = *reinterpret_cast<const float4*>(&sO(row, col));
            *reinterpret_cast<float4*>(values + 4) = *reinterpret_cast<const float4*>(&sO(row, col + 4));
        }
        if constexpr (KT::kHeadDim == 512) {
            if (col >= 448) {
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const int pair = (col - 448 + i) / 2;
                    const float2 x = apply_rope(float2{values[i], values[i + 1]},
                        __ldg(rope + pair), -__ldg(rope + 32 + pair));
                    values[i] = x.x;
                    values[i + 1] = x.y;
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(values[i]));
        *reinterpret_cast<float4*>(&sO(row, col)) = *reinterpret_cast<const float4*>(values);
        *reinterpret_cast<float4*>(&sO(row, col + 4)) = *reinterpret_cast<const float4*>(values + 4);
    }
    if constexpr (!EnableNorm && ACOMPUTE_VERSION >= 10500) {
            // Each lane maximum is positive (floor1e-4). Its unsigned IEEE
            // bits have the same ordering; SM89 lowers this to v.red.max.u32.
            amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(amax)));
        } else {
    #pragma unroll
    for (int delta = 16; delta > 0; delta /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta));
        }
    const float scale_inv = publish_inverse(amax);
    #pragma unroll
    for (int vector = group_lane; vector < 4096 / 8; vector += kThreadsPerGroup) {
        const int row = group * 8 + vector / 64;
        const int col = (vector % 64) * 8;
        if (first_head + row >= p.h_q) continue;
        uint2 packed;
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            const uint32_t low = pack_output_pair(format, sO(row, col + i) * scale_inv,
                sO(row, col + i + 1) * scale_inv);
            const uint32_t high = pack_output_pair(format, sO(row, col + i + 2) * scale_inv,
                sO(row, col + i + 3) * scale_inv);
            (i == 0 ? packed.x : packed.y) = low | (high << 16);
        }
        const int64_t offset = token * p.h_q * 512 + int64_t(global_group) * 4096
            + (col / 32) * (8 * 32) + (row % 8) * 32 + col % 32;
        *reinterpret_cast<uint2*>(p.out_fp8 + offset) = packed;
    }
}


template<typename KT>
constexpr bool h8_output_float4_layout() {
    typename KT::SmemLayoutO layout{};
    for (int head = 0; head < 8; ++head) {
        for (int col = 0; col < KT::kHeadDimV; col += 4) {
            const int offset = layout(head, col);
            if (offset % 4 != 0) return false;
            for (int i = 1; i < 4; ++i) {
                if (layout(head, col + i) != offset + i) return false;
            }
        }
    }
    return true;
}

template<typename KT, typename P, typename TensorO>
__forceinline__ __device__ void store_h8_output(const P& p, int token, int tidx, const TensorO& sO) {
    const auto format = ACOMPUTE_VERSION == 10000 ? p.output_format : OutputFormat::FP8;
    constexpr int kHeads = 8;
    constexpr int kChunks = KT::kHeadDimV / 32;
    constexpr int kLanesPerScale = 2;
    constexpr int kChannelsPerLane = 32 / kLanesPerScale;
    constexpr bool kWideThinH8 = KT::kBlockM == 8 && KT::kBlockN == 64 && KT::kNThreads == 512;
    constexpr int kOutputThreads = kHeads * kChunks * kLanesPerScale;
    static_assert(KT::kNThreads == kOutputThreads || kWideThinH8);
    static_assert(!kWideThinH8 || (!P::kEnableNorm && !P::per_token_scale));
    static_assert(h8_output_float4_layout<KT>());
    // store_output has already staged O and published it with all CTA threads.
    if constexpr (kWideThinH8) { if (tidx >= kOutputThreads) return; }

    // Each contiguous pair owns one 32-channel scale.
    const int scale_index = tidx / kLanesPerScale;
    const int head = scale_index % kHeads;
    const int chunk = scale_index / kHeads;
    const int lane = tidx % kLanesPerScale;
    const int col = chunk * 32 + lane * kChannelsPerLane;
    alignas(16) float values[kChannelsPerLane];
    #pragma unroll
    for (int i = 0; i < kChannelsPerLane; i += 4) {
        const float4 values4 = *reinterpret_cast<const float4*>(&sO(head, col + i));
        *reinterpret_cast<float4*>(values + i) = values4;
    }
    if constexpr (KT::kHeadDim == 512) {
        if (col >= 448) {
            const int position = __ldg(p.token_positions + token);
            const float* rope = p.cos_sin_cache + int64_t(position) * 64;
            #pragma unroll
            for (int i = 0; i < kChannelsPerLane; i += 2) {
                const int pair = (col - 448 + i) / 2;
                const float2 rotated = apply_rope(float2{values[i], values[i + 1]},
                    __ldg(rope + pair), -__ldg(rope + 32 + pair));
                values[i] = rotated.x;
                values[i + 1] = rotated.y;
            }
        }
    }

    const int64_t out_offset = int64_t(token) * kHeads * KT::kHeadDimV + scale_index * 32
        + lane * kChannelsPerLane;
    if (P::kSm89Bf16Output || format == OutputFormat::BF16) {
        #pragma unroll
        for (int i = 0; i < kChannelsPerLane; ++i)
            output::store_bf16(p.out_fp8, out_offset + i, values[i]);
        return;
    }

    float amax = 1e-4f;
    #pragma unroll
    for (int i = 0; i < kChannelsPerLane; ++i) amax = fmaxf(amax, fabsf(values[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1, kLanesPerScale));
    const float scale = output::quant_scale(amax, format);
    const int exponent = int((__float_as_uint(scale) - 1u) >> 23) + 1 - 127;
    const float scale_inv = __uint_as_float(uint32_t(127 - exponent) << 23);
    uint32_t words[4];
    #pragma unroll
    for (int i = 0; i < kChannelsPerLane / 4; ++i) {
        const int d = i * 4;
        const uint32_t pair_lo = pack_output_pair(format, values[d] * scale_inv, values[d + 1] * scale_inv);
        const uint32_t pair_hi = pack_output_pair(format, values[d + 2] * scale_inv, values[d + 3] * scale_inv);
        words[i] = pair_lo | (pair_hi << 16);
    }
    *reinterpret_cast<uint4*>(p.out_fp8 + out_offset) = make_uint4(words[0], words[1], words[2], words[3]);
    if (lane == 0) {
        auto* sf_word = p.out_sf + token + int64_t(scale_index / 4) * p.stride_out_sf_word;
        reinterpret_cast<uint8_t*>(sf_word)[scale_index % 4] = uint8_t(exponent + 127);
    }
}

template<typename KT, typename P, typename AccO, typename Softmax>
__forceinline__ __device__ void store_output(
    const P& p, int token, int h_k_idx, char* smem, AccO& acc_o, Softmax& softmax) {
    const auto format = ACOMPUTE_VERSION == 10000 ? p.output_format : OutputFormat::FP8;
    constexpr int kBlockM = KT::kBlockM;
    constexpr int kChunks = KT::kHeadDimV / 32;
    constexpr int MMA_ATOM_M = KT::USE_MMA_M8 ? 8 : 16;
    constexpr int MMA_ATOM_K_M = KT::USE_MMA_M8 ? 1 : 2;
    static_assert(KT::CrossCut && !KT::QKV_FP8 && KT::kHeadDimV == 512);
    const int tidx = threadIdx.x;
    const int warp = tidx / 32;
    const int lane = tidx % 32;
    constexpr bool kDeferredLSE = P::per_token_scale && !P::kEnableNorm;
    constexpr size_t kStageBytes = cute::cosize(typename KT::SmemLayoutO{}) * sizeof(float);
    constexpr size_t kPartialsBytes = (KT::kNThreads / 32 + kBlockM / 8) * sizeof(float);
    if constexpr (kDeferredLSE)
        static_assert(kStageBytes + kPartialsBytes + kBlockM * sizeof(bool) <= KT::kSmemSizeAccum);
    bool* row_valid = reinterpret_cast<bool*>(smem + KT::kSmemSizeAccum - kBlockM * sizeof(bool));
    auto publish_lse = [&](auto local_only) {
    if (warp < KT::AtomLayoutQ && lane % 4 == 0) {
        const int row_base = warp * MMA_ATOM_M + lane / 4;
        #pragma unroll
        for (int mi = 0; mi < size(softmax.lse); ++mi) {
            const int row = row_base + (mi / MMA_ATOM_K_M) * (MMA_ATOM_M * KT::AtomLayoutQ)
                + (mi % MMA_ATOM_K_M) * 8;
            const int head = h_k_idx * kBlockM + row;
            if constexpr (decltype(local_only)::value) {
                row_valid[row] = (__float_as_uint(softmax.lse(mi)) & 0x7f800000u) != 0x7f800000u;
            } else {
                if (head < p.real_heads) p.lse_out[int64_t(token) * p.real_heads + head] = softmax.lse(mi);
            }
        }
    }
    };
    // The staging barrier publishes local validity. Keep the public LSE store
    // after quantization so this path does not reread its own global output.
    publish_lse(cute::bool_constant<kDeferredLSE>{});
    // H8 stages O below the row scales, so its PV warps can finish rescaling independently.
    if constexpr (kBlockM != 16) __syncthreads();

    Tensor sO = make_tensor(make_smem_ptr(reinterpret_cast<float*>(smem)), typename KT::SmemLayoutO{});
    typename KT::TiledMma tiled_mma;
    auto smem_tiled_copy_O = make_tiled_copy_C(typename KT::SmemCopyAtomOaccum{}, tiled_mma);
    auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(tidx);
    Tensor tOrO = smem_thr_copy_O.retile_S(acc_o);
    Tensor tOsO = smem_thr_copy_O.partition_D(sO);
    cute::copy(smem_tiled_copy_O, tOrO, tOsO);
    __syncthreads();

    if constexpr (P::per_token_scale) {
        store_per_token_output<KT, kBlockM == 16, P::kEnableNorm>(
            p, token, h_k_idx * kBlockM, smem, sO, acc_o,
            kDeferredLSE ? row_valid : nullptr, kDeferredLSE ? nullptr : p.lse_out);
        if constexpr (kDeferredLSE) publish_lse(cute::false_type{});
        return;
    }
    if constexpr (!P::per_token_scale && (kBlockM == 8 || kBlockM == 16)) {
        store_h8_output<KT>(p, token, tidx, sO);
        return;
    }

    const float* rope = nullptr;
    if constexpr (KT::kHeadDim == 512) {
        const int position = __ldg(p.token_positions + token);
        rope = p.cos_sin_cache + int64_t(position) * 64;
    }
    #pragma unroll 1
    for (int item = tidx; item < kBlockM * kChunks; item += KT::kNThreads) {
        const int row = item % kBlockM;
        const int chunk = item / kBlockM;
        const int head = h_k_idx * kBlockM + row;
        if (head >= p.real_heads) continue;
        alignas(16) float values[32];
        if constexpr (ACOMPUTE_VERSION == 10000 && !P::kEnableNorm) {
            #pragma unroll
            for (int i = 0; i < 32; i += 4)
                *reinterpret_cast<float4*>(values + i) = *reinterpret_cast<const float4*>(&sO(row, chunk * 32 + i));
        } else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) values[i] = sO(row, chunk * 32 + i);
        }
        if constexpr (KT::kHeadDim == 512) {
            if (chunk >= 14) {
                #pragma unroll
                for (int i = 0; i < 32; i += 2) {
                    const int pair = (chunk - 14) * 16 + i / 2;
                    const float2 rotated = apply_rope(float2{values[i], values[i + 1]},
                        __ldg(rope + pair), -__ldg(rope + 32 + pair));
                    values[i] = rotated.x;
                    values[i + 1] = rotated.y;
                }
            }
        }
        const int group = head / 8;
        const int in_group = head & 7;
        const int64_t out_offset = int64_t(token) * p.real_heads * 512
            + group * (8 * 512) + chunk * (8 * 32) + in_group * 32;
        if (P::kSm89Bf16Output || format == OutputFormat::BF16) {
            #pragma unroll
            for (int i = 0; i < 32; ++i)
                output::store_bf16(p.out_fp8, out_offset + i, values[i]);
            continue;
        }
        float amax = 0.0f;
        if constexpr (ACOMPUTE_VERSION == 10000 && !P::kEnableNorm) {
            float amax1 = 0.0f, amax2 = 0.0f, amax3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                amax = fmaxf(amax, fabsf(values[i]));
                amax1 = fmaxf(amax1, fabsf(values[i + 1]));
                amax2 = fmaxf(amax2, fabsf(values[i + 2]));
                amax3 = fmaxf(amax3, fabsf(values[i + 3]));
            }
            amax = fmaxf(fmaxf(amax, amax1), fmaxf(amax2, amax3));
        } else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(values[i]));
        }
        amax = fmaxf(1e-4f, amax);
        const float scale = output::quant_scale(amax, format);
        const int exponent = int((__float_as_uint(scale) - 1u) >> 23) + 1 - 127;
        const float scale_inv = __uint_as_float(uint32_t(127 - exponent) << 23);
        alignas(16) uint8_t packed[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
#if ACOMPUTE_VERSION == 10000
            const float scaled = values[i] * scale_inv;
            packed[i] = format == OutputFormat::INT8 ? output::pack_int8(scaled)
                                                     : fp8_from_float_sm80(scaled);
#else
            packed[i] = cutlass::float_e4m3_t::from_float(values[i] * scale_inv).storage;
#endif
        }
        uint4* out = reinterpret_cast<uint4*>(p.out_fp8 + out_offset);
        out[0] = reinterpret_cast<const uint4*>(packed)[0];
        out[1] = reinterpret_cast<const uint4*>(packed)[1];
        const int sf_index = chunk * 8 + in_group;
        auto* sf_word = p.out_sf + token + int64_t(group) * p.stride_out_sf_group
            + int64_t(sf_index / 4) * p.stride_out_sf_word;
        reinterpret_cast<uint8_t*>(sf_word)[sf_index % 4] = uint8_t(exponent + 127);
    }
}

}

template<bool EnableNorm, bool PerTokenScale, bool Sm89Bf16Output>
struct FusedSplitKVParams : Flash_fwd_params {
    static_assert(!Sm89Bf16Output || !PerTokenScale);
    static constexpr bool kSm89Bf16Output = Sm89Bf16Output;
    float rms_norm_eps;
    OutputFormat output_format = OutputFormat::FP8;
    const int32_t* token_positions;
    const float* cos_sin_cache;
    uint8_t* out_fp8;
    uint32_t* out_sf;
    float* lse_out;
    int64_t stride_out_sf_group;
    int64_t stride_out_sf_word;
    int64_t stride_out_sf_token;
    static constexpr bool per_token_scale = PerTokenScale;
    int64_t stride_q_token;
    int real_heads;

    static constexpr bool kFusedSplitKV = true;
    static constexpr bool kEnableNorm = EnableNorm;

    template<typename KT, bool ExtraFP4>
    static __forceinline__ __device__ void load_q(
        const FusedSplitKVParams& p, int token, int h_k_idx, char* smem, int tidx) {
        splitkv::load_q<KT, ExtraFP4>(p, token, h_k_idx, smem, tidx);
    }

    template<typename KT, bool ExtraFP4, typename Frag, typename ThrMma>
    static __forceinline__ __device__ void load_row_scale(Frag& frag, ThrMma& thr_mma, char* smem) {
        splitkv::load_row_scale<KT, ExtraFP4>(frag, thr_mma, smem);
    }

    template<typename KT, typename AccO, typename Softmax>
    static __forceinline__ __device__ void store_output(
        const FusedSplitKVParams& p, int token, int h_k_idx, char* smem, AccO& acc_o, Softmax& softmax) {
        splitkv::store_output<KT>(p, token, h_k_idx, smem, acc_o, softmax);
    }
};

template<typename KT, bool EnableNorm, bool ExtraFP4, bool Direct, bool TailSplit, bool FloatKV,
         bool PerTokenScale, bool Sm89Bf16Output, bool IsV41>
__global__ void __launch_bounds__(KT::kNThreads, 1, 1)
fused_norm_rope_attn_rope_cast_decode_splitkv_kernel(
    __grid_constant__ const FusedSplitKVParams<EnableNorm, PerTokenScale, Sm89Bf16Output> params) {
    constexpr bool kSm80V32Generic = ACOMPUTE_VERSION == 10000 && !IsV41 &&
        KT::kHeadDim == 576 && !Direct && !TailSplit;
    if constexpr (((IsV41 && !Sm89Bf16Output) || ACOMPUTE_VERSION >= 10500 ||
                   kSm80V32Generic) &&
                  (KT::kBlockM != 8 || ACOMPUTE_VERSION == 10000)) {
        constexpr int kBlockN = KT::kBlockN;
        constexpr int kMetadataBlockN = 64;
        const int m_block = blockIdx.x;
        const int bidh = blockIdx.y;
        const int partition_idx = blockIdx.z;

        if constexpr (!IsV41) {
            if constexpr (Direct) {
                static_assert(KT::kBlockM == 16 && !EnableNorm && !ExtraFP4 && !TailSplit
                    && FloatKV && PerTokenScale && !Sm89Bf16Output);
                constexpr bool has_extra = KT::kHeadDim == 512;
                constexpr int main_topk = has_extra ? 128 : 640;
                constexpr int extra_topk = has_extra ? 512 : 0;
                static_assert(main_topk % kBlockN == 0 && extra_topk % kBlockN == 0);
                if constexpr (splitkv::kNativeWideH8<KT>) {
                    // The wide launch assigns exactly one complete query to each CTA.
                    flash::compute_attn_fp8_sparse_splitkv<KT, false, false, false, false, FloatKV>(
                        params, partition_idx, 0, 0, 0, 0, (main_topk + extra_topk) / kBlockN,
                        true, main_topk, main_topk / kBlockN, extra_topk);
                    __syncthreads();
                    return;
                }
                const int rows = params.b / params.num_sm_parts;
                const int remainder = params.b % params.num_sm_parts;
                const int begin = partition_idx * rows + cute::min(partition_idx, remainder);
                const int end = begin + rows + int(partition_idx < remainder);

                auto fixed = params;
                fixed.q_orig = fixed.h = fixed.h_h_k_ratio = 1;
                fixed.seqlen_q = fixed.h_q = fixed.ngroups = fixed.real_heads = 8;
                fixed.d = fixed.q_row_stride = KT::kHeadDim;
                fixed.d_v = 512;
                fixed.k_row_stride = has_extra ? kV40KVBytesPerToken : kV32KVBytesPerToken;
                fixed.extra_k_row_stride = has_extra ? kV40KVBytesPerToken : 0;
                fixed.topk = main_topk;
                fixed.extra_topk = has_extra ? extra_topk : -1;
                fixed.topk_len_ptr = nullptr;
                fixed.extra_topk_len_ptr = nullptr;
                fixed.attn_sink_ptr = nullptr;
                #pragma unroll 1
                for (int token = begin; token < end; ++token) {
                    flash::compute_attn_fp8_sparse_splitkv<KT, false, false, false, false, FloatKV>(
                        fixed, token, 0, 0, 0, 0, (main_topk + extra_topk) / kBlockN,
                        true, main_topk, main_topk / kBlockN, extra_topk);
                    __syncthreads();
                }
                return;
            } else if (!params.tile_scheduler_metadata_ptr) {
                for (int64_t query = partition_idx; query < params.b; query += params.num_sm_parts) {
                    const int token = static_cast<int>(query);
                    const int main_length = params.topk_len_ptr
                        ? min(max(__ldg(params.topk_len_ptr + token), 0), params.topk) : params.topk;
                    const int extra_length = params.extra_topk > 0
                        ? (params.extra_topk_len_ptr
                            ? min(max(__ldg(params.extra_topk_len_ptr + token), 0), params.extra_topk)
                            : params.extra_topk) : 0;
                    const int main_padded = params.extra_topk > 0
                        ? cute::round_up(max(main_length, 1), kMetadataBlockN) : max(main_length, 1);
                    const int main_blocks = cute::ceil_div(main_padded, kBlockN);
                    const int total_blocks = cute::ceil_div(main_padded + extra_length, kBlockN);
                    flash::compute_attn_fp8_sparse_splitkv<KT, false, false, false, false, FloatKV>(
                        params, token, bidh, m_block, 0, 0, total_blocks, true,
                        main_length, main_blocks, extra_length);
                    __syncthreads();
                }
                return;
            }
        }

        if constexpr (IsV41 && KT::kBlockM == 8 && TailSplit) {
            // Uniform fixed-length rows can be partitioned without a metadata kernel.
            constexpr int main_topk = 128;
            constexpr int extra_topk = 512;
            constexpr int blocks_per_row = (main_topk + extra_topk) / kBlockN;
            const int blocks_per_part = params.b * blocks_per_row / params.num_sm_parts;
            const int block_begin = partition_idx * blocks_per_part;
            const int block_end = block_begin + blocks_per_part;
            int divisor = blocks_per_row;
            int remainder = blocks_per_part;
            while (remainder != 0) {
                const int next = divisor % remainder;
                divisor = remainder;
                remainder = next;
            }
            const int common_period = blocks_per_row / divisor * blocks_per_part;
            const auto prefix = [&](int token) {
                const int before = token * blocks_per_row - 1;
                return token == 0 ? 0
                    : token + before / blocks_per_part - before / common_period;
            };
            #pragma unroll 1
            for (int token = block_begin / blocks_per_row;
                 token * blocks_per_row < block_end; ++token) {
                const int row_begin = token * blocks_per_row;
                const int first_part = row_begin / blocks_per_part;
                const int begin = cute::max(block_begin - row_begin, 0);
                const int end = cute::min(block_end - row_begin, blocks_per_row);
                const int slot = prefix(token) + partition_idx - first_part;
                if (threadIdx.x == 0 && partition_idx == first_part)
                    params.num_splits_ptr[token] = prefix(token);
                flash::compute_attn_fp8_sparse_splitkv<KT, true, ExtraFP4, false, true, FloatKV>(
                    params, token, 0, 0, slot, begin, end,
                    begin == 0 && end == blocks_per_row,
                    main_topk, main_topk / kBlockN, extra_topk);
                __syncthreads();
            }
            if (threadIdx.x == 0 && partition_idx == params.num_sm_parts - 1)
                params.num_splits_ptr[params.b] = prefix(params.b);
            return;
        }

        if constexpr (IsV41 && (KT::kBlockM == 16 || Direct)) {
            if (Direct || !params.tile_scheduler_metadata_ptr) {
                // The direct dispatch guarantees full 128 + 512 index rows.
                constexpr int kMainTopk = 128;
                constexpr int kExtraTopk = 512;
                const int rows = params.b / params.num_sm_parts;
                const int remainder = params.b % params.num_sm_parts;
                const int begin = partition_idx * rows + (TailSplit ? 0 : cute::min(partition_idx, remainder));
                const int end = begin + rows + (TailSplit ? 0 : int(partition_idx < remainder));
                if constexpr (TailSplit) {
                    for (int token = begin + threadIdx.x; token < end; token += KT::kNThreads)
                        params.num_splits_ptr[token] = token;
                }
                const auto run_full_rows = [&](const auto& row_params) {
                    #pragma unroll 1
                    for (int token = begin; token < end; ++token) {
                        flash::compute_attn_fp8_sparse_splitkv<KT, true, ExtraFP4, false, false, FloatKV>(
                            row_params, token, 0, 0, 0, 0, (kMainTopk + kExtraTopk) / kBlockN,
                            true, kMainTopk, kMainTopk / kBlockN, kExtraTopk);
                        __syncthreads();
                    }
                };
                if constexpr (KT::kBlockM == 16 && !EnableNorm && ExtraFP4 && PerTokenScale) {
                    // The H8 complete-query route fixes these logical dimensions.
                    auto fixed = params;
                    fixed.q_orig = fixed.h = fixed.h_h_k_ratio = 1;
                    fixed.seqlen_q = fixed.h_q = fixed.ngroups = fixed.real_heads = 8;
                    fixed.d = fixed.d_v = 512;
                    fixed.q_row_stride = 512;
                    fixed.k_row_stride = kV41KVBytesPerToken;
                    fixed.extra_k_row_stride = kV41Extra4BitKVBytesPerToken;
                    fixed.topk = kMainTopk;
                    fixed.extra_topk = kExtraTopk;
                    run_full_rows(fixed);
                } else {
                    run_full_rows(params);
                }
                if constexpr (TailSplit) {
                    constexpr int blocks_per_row = (kMainTopk + kExtraTopk) / kBlockN;
                    const int leading_rows = rows * params.num_sm_parts;
                    const int active_parts = cute::min(params.num_sm_parts, remainder * blocks_per_row);
                    if (partition_idx < active_parts) {
                        const int tail_row = partition_idx * remainder / active_parts;
                        const int first_part = cute::ceil_div(tail_row * active_parts, remainder);
                        const int end_part = cute::ceil_div((tail_row + 1) * active_parts, remainder);
                        const int row_parts = end_part - first_part;
                        const int local_part = partition_idx - first_part;
                        const int token = leading_rows + tail_row;
                        if (threadIdx.x == 0) {
                            if (partition_idx == first_part)
                                params.num_splits_ptr[token] = leading_rows + first_part;
                            if (partition_idx == active_parts - 1)
                                params.num_splits_ptr[params.b] = leading_rows + active_parts;
                        }
                        // Absolute slots avoid reading prefixes written by another CTA.
                        flash::compute_attn_fp8_sparse_splitkv<KT, true, ExtraFP4, false, true, FloatKV>(
                            params, token, 0, 0, leading_rows + partition_idx,
                            local_part * blocks_per_row / row_parts,
                            (local_part + 1) * blocks_per_row / row_parts, row_parts == 1,
                            kMainTopk, kMainTopk / kBlockN, kExtraTopk);
                        __syncthreads();
                    }
                }
                return;
            }
        }
        const int* metadata = params.tile_scheduler_metadata_ptr + partition_idx * TileSchedulerMetaDataSize;
        const int4 tile = __ldg(reinterpret_cast<const int4*>(metadata));
        const int begin_idx = tile.x;
        const int begin_seqlen = tile.y;
        const int end_idx = tile.z;
        const int end_seqlen = tile.w;
        if (begin_idx >= params.b) return;
        const int begin_n_split_idx = __ldg(metadata + 4);

        #pragma unroll 1
        for (int batch_id = begin_idx; batch_id <= end_idx; ++batch_id) {
            const int n_split_idx = batch_id == begin_idx ? begin_n_split_idx : 0;
            const int seqlen_k = params.topk_len_ptr ? params.topk_len_ptr[batch_id] : params.topk;
            int seqlen_kpad = cute::max(seqlen_k, 1);
            int extra_seqlen_k = 0;
            if (params.extra_topk > 0) {
                seqlen_kpad = cute::round_up(seqlen_kpad, kMetadataBlockN);
                extra_seqlen_k = params.extra_topk_len_ptr
                    ? params.extra_topk_len_ptr[batch_id] : params.extra_topk;
            }
            const int total_k = seqlen_kpad + extra_seqlen_k;
            const int n_block_min = batch_id == begin_idx ? begin_seqlen / kBlockN : 0;
            const int n_block_max = batch_id == end_idx
                ? cute::ceil_div(end_seqlen, kBlockN) : cute::ceil_div(total_k, kBlockN);
            const bool no_split = n_block_min == 0 && n_block_max == cute::ceil_div(total_k, kBlockN);
            const int ori_block_max = cute::ceil_div(seqlen_kpad, kBlockN);
            flash::compute_attn_fp8_sparse_splitkv<KT, IsV41, ExtraFP4, false, false, FloatKV>(
                params, batch_id, bidh, m_block, n_split_idx,
                n_block_min, n_block_max, no_split, seqlen_k,
                ori_block_max, extra_seqlen_k);
            __syncthreads();
        }
    }
}

// Canonical native KV uses ten 64-token tiles per complete query.
template<typename KT, int HeadDim>
__global__ void __launch_bounds__(KT::kNThreads, 1, 1)
fused_norm_rope_attn_rope_cast_decode_splitkv_kernel(
    __grid_constant__ const FusedSplitKVParams<false, true, false> params) {
    if constexpr (ACOMPUTE_VERSION >= 10500) {
        static_assert(KT::kHeadDim == HeadDim && KT::kBlockM == 64 && KT::kBlockN == 64);
        constexpr bool has_extra = HeadDim == 512;
        constexpr int main_topk = has_extra ? 128 : 640;
        constexpr int extra_topk = has_extra ? 512 : 0;
        auto fixed = params;
        fixed.topk = main_topk;
        fixed.extra_topk = has_extra ? extra_topk : -1;
        fixed.page_block_size = 128;
        fixed.k_row_stride = has_extra ? kV40KVBytesPerToken : kV32KVBytesPerToken;
        fixed.k_batch_stride = has_extra ? 74880 : 129 * kV32KVBytesPerToken;
        if constexpr (has_extra) {
            fixed.extra_page_block_size = 64;
            fixed.extra_k_row_stride = kV40KVBytesPerToken;
            fixed.extra_k_batch_stride = 37440;
        }
        for (int64_t query = blockIdx.z; query < params.b; query += params.num_sm_parts) {
            flash::compute_attn_fp8_sparse_splitkv<KT, false, false, false, false, true>(
                fixed, static_cast<int>(query), 0, 0, 0, 0, 640 / KT::kBlockN,
                true, main_topk, main_topk / KT::kBlockN, extra_topk);
            __syncthreads();
        }
    }
}

// Use the same complete-query computation for the packed sink pages.
template<typename KT, int HeadDim, int MainPage>
__global__ void __launch_bounds__(KT::kNThreads, 1, 1)
fused_norm_rope_attn_rope_cast_decode_splitkv_kernel(
    __grid_constant__ const FusedSplitKVParams<false, true, false> params) {
    if constexpr (ACOMPUTE_VERSION >= 10500) {
        static_assert(MainPage == 64 && KT::kHeadDim == HeadDim && KT::kBlockM == 64 && KT::kBlockN == 64);
        constexpr bool has_extra = HeadDim == 512;
        constexpr int main_topk = has_extra ? 128 : 640;
        constexpr int extra_topk = has_extra ? 512 : 0;
        auto fixed = params;
        fixed.topk = main_topk;
        fixed.extra_topk = has_extra ? extra_topk : -1;
        fixed.page_block_size = MainPage;
        fixed.k_row_stride = has_extra ? kV40KVBytesPerToken : kV32KVBytesPerToken;
        fixed.k_batch_stride = has_extra ? 37440 : (MainPage + 1) * kV32KVBytesPerToken;
        if constexpr (has_extra) {
            fixed.extra_page_block_size = 128;
            fixed.extra_k_row_stride = kV40KVBytesPerToken;
            fixed.extra_k_batch_stride = 74880;
        }
        for (int64_t query = blockIdx.z; query < params.b; query += params.num_sm_parts) {
            flash::compute_attn_fp8_sparse_splitkv<KT, false, false, false, false, true>(
                fixed, static_cast<int>(query), 0, 0, 0, 0, 640 / KT::kBlockN,
                true, main_topk, main_topk / KT::kBlockN, extra_topk);
            __syncthreads();
        }
    }
}

template<typename KT, bool HasExtra, int PartsPerQuery>
__global__ void __launch_bounds__(KT::kNThreads, 1, 1)
fused_decode_h64_fixed_split(
    __grid_constant__ const FusedSplitKVParams<false, true, false> params) {
    if constexpr (ACOMPUTE_VERSION >= 10500) {
        constexpr int main_topk = HasExtra ? 128 : 640;
        constexpr int extra_topk = HasExtra ? 512 : 0;
        constexpr int tiles = (main_topk + extra_topk) / KT::kBlockN;
        static_assert(KT::kBlockM == 64 && KT::kBlockN == 64 && tiles % PartsPerQuery == 0);
        constexpr int tiles_per_part = tiles / PartsPerQuery;
        const int slot = blockIdx.z;
        const int query = slot / PartsPerQuery;
        const int part = slot % PartsPerQuery;
        if (part == 0 && threadIdx.x == 0) {
            params.num_splits_ptr[query] = slot;
            if (query + 1 == params.b) params.num_splits_ptr[params.b] = slot + PartsPerQuery;
        }
        // Each CTA writes its own partial slot without reading a prefix from another CTA.
        flash::compute_attn_fp8_sparse_splitkv<KT, false, false, false, true, true>(
            params, query, 0, 0, slot, part * tiles_per_part, (part + 1) * tiles_per_part,
            false, main_topk, main_topk / KT::kBlockN, extra_topk);
    }
}

template<typename KT, bool EnableNorm, bool ExtraFP4, bool PerTokenScale, bool Direct = false,
         bool TailSplit = false, bool Sm89Bf16Output = false, bool IsV41 = true>
auto fused_decode_splitkv_kernels() {
    static_assert(IsV41 || (!Direct && !TailSplit && !ExtraFP4));
    // Legacy D512 keeps FP8; D576 selects the reader from the cache dtype.
    constexpr bool kIsV40 = !IsV41 && KT::kHeadDim == 512;
    constexpr bool kFp8OnlyKV = Sm89Bf16Output || kIsV40;
    return std::array{
        &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<KT, EnableNorm, ExtraFP4, Direct, TailSplit,
            kFp8OnlyKV, PerTokenScale, Sm89Bf16Output, IsV41>,
        &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<KT, EnableNorm, ExtraFP4, Direct, TailSplit,
            true, PerTokenScale, Sm89Bf16Output, IsV41>,
    };
}

template<int Heads, bool EnableNorm, bool ExtraFP4, bool PerTokenScale, bool Sm89Bf16Output = false,
         int HeadDim = 512, bool IsV41 = true>
void launch_fused_decode_splitkv(
    const Params& params, const SplitKVParams& split) {
    static_assert(Heads == 8 || Heads == 64 || Heads == 128);
    static_assert(HeadDim == 512 || HeadDim == 576);
    static_assert(!IsV41 || HeadDim == 512);
    static_assert(IsV41 || !ExtraFP4);
    TORCH_CHECK(params.mode == FwdMode::Decode && params.h_q == Heads
        && params.enable_q_norm == EnableNorm && params.extra_fp4 == ExtraFP4);
    TORCH_CHECK(params.wv_group_size == 8 && params.n_wv_group == Heads / 8);
    TORCH_CHECK(params.page_block_size > 0 && split.num_sm_parts > 0);
    TORCH_CHECK(params.stride_q_s_q % 8 == 0 && reinterpret_cast<uintptr_t>(params.q) % 16 == 0);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(params.out_fp8) % 16 == 0);
    if (params.s_q == 0) return;
    const bool has_extra = params.extra_kv != nullptr && params.extra_topk > 0;
    // Fixed SplitKV assigns a known number of KV partitions to each query.
    // CTAs process them in parallel, then combine the partial results without
    // building or reading dynamic tile scheduler metadata.
    const bool fixed_split = !IsV41 && Heads == 64 && !split.tile_scheduler_metadata && split.num_splits;
    if (has_extra) TORCH_CHECK(params.extra_page_block_size > 0);
    if constexpr (!IsV41) {
        static_assert((Heads == 8 || Heads == 64) && !EnableNorm && !Sm89Bf16Output
            && (PerTokenScale || HeadDim == 576));
        TORCH_CHECK((split.tile_scheduler_metadata && split.num_splits) ||
                    (!split.tile_scheduler_metadata && !split.num_splits && !split.lse_accum && !split.o_accum) ||
                    (fixed_split && split.lse_accum && split.o_accum));
        TORCH_CHECK(params.d_qk == HeadDim
                    && params.cache_bytes == (HeadDim == 576 ? kV32KVBytesPerToken : kV40KVBytesPerToken));
        TORCH_CHECK(HeadDim == 512 || !has_extra, "V32 fused decode does not support extra KV");
        if (fixed_split) {
            TORCH_CHECK((params.s_q == 1 && split.num_sm_parts == 10) ||
                        (params.s_q == 16 && split.num_sm_parts == 32));
            TORCH_CHECK(HeadDim == 576 ? params.topk == 640 : (params.topk == 128 && params.extra_topk == 512));
        }
    }

    FusedSplitKVParams<EnableNorm, PerTokenScale, Sm89Bf16Output> p{};
    p.b = params.s_q;
    p.q_orig = 1;
    p.seqlen_q = Heads;
    p.d = HeadDim;
    p.d_v = 512;
    p.h = 1;
    p.h_q = Heads;
    p.h_h_k_ratio = 1;
    p.ngroups = Heads;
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
    p.k_row_stride = IsV41 ? kV41KVBytesPerToken : (HeadDim == 576 ? kV32KVBytesPerToken : kV40KVBytesPerToken);
    p.indices_batch_stride = params.stride_indices_s_q;
    p.page_block_size = params.page_block_size;
    p.num_blocks = params.num_blocks;
    p.topk = params.topk;
    if (has_extra) {
        p.extra_k_ptr = const_cast<void*>(params.extra_kv);
        p.extra_indices_ptr = const_cast<int*>(params.extra_indices);
        p.extra_topk_len_ptr = const_cast<int*>(params.extra_topk_length);
        p.extra_k_batch_stride = params.stride_extra_kv_block;
        p.extra_k_row_stride = IsV41
            ? (ExtraFP4 ? kV41Extra4BitKVBytesPerToken : kV41KVBytesPerToken) : kV40KVBytesPerToken;
        p.extra_indices_batch_stride = params.stride_extra_indices_s_q;
        p.extra_num_blocks = params.extra_num_blocks;
        p.extra_page_block_size = params.extra_page_block_size;
        p.extra_topk = params.extra_topk;
    } else {
        p.extra_topk = -1;
    }
    p.tile_scheduler_metadata_ptr = split.tile_scheduler_metadata;
    p.num_sm_parts = split.num_sm_parts;
    p.num_splits_ptr = split.num_splits;
    p.softmax_lseaccum_ptr = split.lse_accum;
    p.oaccum_ptr = split.o_accum;
    p.lse_to_log2 = float(M_LOG2E);
    p.rms_norm_eps = params.rms_norm_eps;
    p.token_positions = params.token_positions;
    p.cos_sin_cache = params.cos_sin_cache;
    p.out_fp8 = params.out_fp8;
    p.output_format = params.output_format;
    p.out_sf = params.out_sf;
    p.lse_out = params.lse;
    p.stride_out_sf_group = params.stride_out_sf_group;
    p.stride_out_sf_word = params.stride_out_sf_word;
    p.stride_out_sf_token = params.stride_out_sf_token;
    p.stride_q_token = params.stride_q_s_q;
    p.real_heads = Heads;

    IS_PAGE_POWER2(p.page_block_size, p.extra_page_block_size, [&] {
        using KT = splitkv::Traits<Heads, kPagePow2, false, false, HeadDim>;
        constexpr size_t smem_size = splitkv::scratch_offset<KT, ExtraFP4>() + splitkv::scratch_bytes<KT>();
        static_assert(smem_size <= 256 * 1024);
        auto kernels = fused_decode_splitkv_kernels<KT, EnableNorm, ExtraFP4, PerTokenScale,
            false, false, Sm89Bf16Output, IsV41>();
        size_t launch_smem_size = smem_size;
        int launch_threads = KT::kNThreads;
        if constexpr (IsV41 && Heads == 8 && !EnableNorm && ExtraFP4 && !PerTokenScale && !Sm89Bf16Output) {
            if (params.arch == 80 && !split.tile_scheduler_metadata) {
                using ThinKT = splitkv::Traits<Heads, kPagePow2, true>;
                constexpr size_t thin_smem_size = splitkv::scratch_offset<ThinKT, ExtraFP4>()
                    + splitkv::scratch_bytes<ThinKT>();
                static_assert(thin_smem_size <= 256 * 1024);
                if (split.num_splits)
                    kernels = fused_decode_splitkv_kernels<ThinKT, EnableNorm, ExtraFP4, PerTokenScale, true, true>();
                else
                    kernels = fused_decode_splitkv_kernels<ThinKT, EnableNorm, ExtraFP4, PerTokenScale, true>();
                launch_smem_size = thin_smem_size;
                // The fixed 16-query direct route owns complete rows; no split/combine changes.
                if (params.s_q == 16 && !split.num_splits && split.num_sm_parts == 16
                    && params.topk == 128 && params.extra_topk == 512
                    && !params.topk_length && !params.extra_topk_length) {
                    using WideThinKT = splitkv::Traits<Heads, kPagePow2, true, true>;
                    constexpr size_t wide_smem_size = splitkv::scratch_offset<WideThinKT, ExtraFP4>()
                        + splitkv::scratch_bytes<WideThinKT>();
                    static_assert(WideThinKT::kBlockM == 8 && WideThinKT::kBlockN == 64
                        && WideThinKT::kNThreads == 512 && WideThinKT::kNWarps0 == 4);
                    static_assert(wide_smem_size <= 256 * 1024);
                    kernels = fused_decode_splitkv_kernels<WideThinKT, EnableNorm, ExtraFP4, PerTokenScale, true>();
                    launch_smem_size = wide_smem_size;
                    launch_threads = WideThinKT::kNThreads;
                }
            }
        }
        if constexpr (IsV41 && Heads == 64 && !EnableNorm && ExtraFP4) {
            if (!split.tile_scheduler_metadata) {
                if (split.num_splits)
                    kernels = fused_decode_splitkv_kernels<KT, EnableNorm, ExtraFP4, PerTokenScale,
                        true, true, Sm89Bf16Output>();
                else
                    kernels = fused_decode_splitkv_kernels<KT, EnableNorm, ExtraFP4, PerTokenScale,
                        true, false, Sm89Bf16Output>();
            }
        }
        auto kernel = kernels[params.v41_float_kv];
        if constexpr (!IsV41 && PerTokenScale && Heads == 8 && kPagePow2) {
            const bool fixed_sparse = params.page_block_size == 128 && (HeadDim == 576
                ? !has_extra && params.topk == 640
                : has_extra && params.topk == 128 && params.extra_topk == 512
                    && params.extra_page_block_size == 64);
            // Native direct specializations require SM89; SM80 keeps its dtype-selected generic kernel.
            if (params.arch == 89 && !split.tile_scheduler_metadata && !split.num_splits
                && !params.attn_sink && !params.topk_length && !params.extra_topk_length
                && fixed_sparse) {
                if (params.s_q == 16 && split.num_sm_parts == params.s_q) {
                    using WideKT = splitkv::Traits<8, true, false, true, HeadDim>;
                    static_assert(splitkv::kNativeWideH8<WideKT> && WideKT::kNWarps0 == 4);
                    constexpr size_t wide_smem_size = splitkv::scratch_offset<WideKT, false>()
                        + splitkv::scratch_bytes<WideKT>();
                    static_assert(wide_smem_size <= 256 * 1024);
                    kernel = &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<
                        WideKT, EnableNorm, false, true, false, true, PerTokenScale, false, false>;
                    launch_smem_size = wide_smem_size;
                    launch_threads = WideKT::kNThreads;
                } else {
                    kernel = &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<
                        KT, EnableNorm, false, true, false, true, PerTokenScale, false, false>;
                    const bool wide_dequant_pages = HeadDim == 576
                        ? !params.extra_kv && params.extra_topk == 0 && params.num_blocks == 2304
                            && params.stride_kv_s_kv == 129 * kV32KVBytesPerToken
                        : params.num_blocks == 256 && params.extra_num_blocks == 4096
                            && params.stride_kv_s_kv == 74880 && params.stride_extra_kv_block == 37440
                            && reinterpret_cast<uintptr_t>(params.extra_kv) % 16 == 0;
                    if (params.s_q == 64 && split.num_sm_parts == params.s_q
                        && wide_dequant_pages && reinterpret_cast<uintptr_t>(params.kv) % 16 == 0
                        && at::cuda::getCurrentDeviceProperties()->multiProcessorCount == 39) {
                        using WideDequantKT = std::conditional_t<HeadDim == 576,
                            splitkv::NativeH8V32WideDequant<KT>, splitkv::NativeH8V4WideDequant<KT>>;
                        kernel = &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<
                            WideDequantKT, EnableNorm, false, true, false, true,
                            PerTokenScale, false, false>;
                    }
                }
            }
        } else if constexpr (!IsV41 && PerTokenScale && Heads == 64) {
            // Keep fixed_split semantics while limiting fixed-page specializations to SM89.
            const bool canonical_k640 = params.arch == 89 && !split.tile_scheduler_metadata && !split.num_splits
                && params.s_q >= 39 && !params.topk_length && !params.extra_topk_length
                && params.page_block_size == 128
                && (HeadDim == 576
                    ? !has_extra && params.topk == 640 && params.stride_kv_s_kv == 129 * kV32KVBytesPerToken
                    : has_extra && params.topk == 128 && params.extra_topk == 512
                        && params.stride_kv_s_kv == 74880 && params.extra_page_block_size == 64
                        && params.stride_extra_kv_block == 37440);
            const bool canonical_sink_k640 = params.arch == 89 && !split.tile_scheduler_metadata && !split.num_splits
                && params.s_q >= 39 && params.attn_sink && !params.topk_length && !params.extra_topk_length
                && params.page_block_size == 64
                && (HeadDim == 576
                    ? !has_extra && params.topk == 640 && params.stride_kv_s_kv == 65 * kV32KVBytesPerToken
                    : has_extra && params.topk == 128 && params.extra_topk == 512
                        && params.stride_kv_s_kv == 37440 && params.extra_page_block_size == 128
                        && params.stride_extra_kv_block == 74880);
            if (fixed_split) {
                kernel = params.s_q == 1
                    ? &fused_decode_h64_fixed_split<KT, HeadDim == 512, 10>
                    : &fused_decode_h64_fixed_split<KT, HeadDim == 512, 2>;
                if constexpr (HeadDim == 576 && kPagePow2) {
                    if (params.arch == 89 && params.s_q == 16 && params.num_blocks == 288
                        && params.page_block_size == 128 && params.stride_kv_s_kv == 129 * kV32KVBytesPerToken
                        && !params.extra_kv && params.extra_topk == 0
                        && !params.attn_sink && !params.topk_length && !params.extra_topk_length
                        && reinterpret_cast<uintptr_t>(params.kv) % 16 == 0
                        && at::cuda::getCurrentDeviceProperties()->multiProcessorCount == 39) {
                        using WideDequantKT = splitkv::NativeH64V32WideDequant<KT>;
                        kernel = &fused_decode_h64_fixed_split<WideDequantKT, false, 2>;
                    }
                } else if constexpr (HeadDim == 512 && kPagePow2 && PerTokenScale) {
                    if (params.arch == 89 && params.s_q == 16 && split.num_sm_parts == 32 && has_extra
                        && !params.attn_sink && !params.topk_length && !params.extra_topk_length
                        && params.page_block_size == 128 && params.extra_page_block_size == 64
                        && params.num_blocks == 32 && params.extra_num_blocks == 512
                        && params.topk == 128 && params.extra_topk == 512
                        && params.stride_kv_s_kv == 74880 && params.stride_extra_kv_block == 37440
                        && params.output_format == OutputFormat::FP8 && params.stride_q_s_q % 8 == 0
                        && reinterpret_cast<uintptr_t>(params.q) % 16 == 0
                        && reinterpret_cast<uintptr_t>(params.kv) % 16 == 0
                        && reinterpret_cast<uintptr_t>(params.extra_kv) % 16 == 0
                        && reinterpret_cast<uintptr_t>(params.out_fp8) % 16 == 0) {
                        kernel = &fused_decode_h64_fixed_split<splitkv::NativeH64V4AsyncQ, true, 2>;
                    }
                }
            } else if constexpr (kPagePow2) {
                const auto use_wide_v32_dequant = [&] {
                    return params.arch == 89 && split.num_sm_parts == params.s_q
                        && !params.extra_kv && params.extra_topk == 0
                        && params.per_token_scale && params.output_format == OutputFormat::FP8
                        && reinterpret_cast<uintptr_t>(params.kv) % 16 == 0
                        && at::cuda::getCurrentDeviceProperties()->multiProcessorCount == 39;
                };
                if (canonical_k640) {
                    kernel = &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<KT, HeadDim>;
                    if constexpr (HeadDim == 576) {
                        if (!params.attn_sink && use_wide_v32_dequant()) {
                            using WideDequantKT = splitkv::NativeH64V32WideDequant<KT>;
                            kernel = &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<WideDequantKT, HeadDim>;
                        }
                    }
                } else if (canonical_sink_k640) {
                    kernel = &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<KT, HeadDim, 64>;
                    if constexpr (HeadDim == 576) {
                        if (use_wide_v32_dequant()) {
                            using WideDequantKT = splitkv::NativeH64V32WideDequant<KT>;
                            kernel = &fused_norm_rope_attn_rope_cast_decode_splitkv_kernel<WideDequantKT, HeadDim, 64>;
                        }
                    }
                }
            }
        }
        if (launch_smem_size >= 48 * 1024) {
            static std::mutex attr_mutex;
            static std::set<std::tuple<const void*, int, size_t>> attr_configured;
            int device = 0;
            C10_CUDA_CHECK(hggcGetDevice(&device));
            const auto key = std::make_tuple(reinterpret_cast<const void*>(kernel), device, launch_smem_size);
            std::lock_guard<std::mutex> lock(attr_mutex);
            if (attr_configured.find(key) == attr_configured.end()) {
                C10_CUDA_CHECK(hggcFuncSetAttribute(
                    kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, launch_smem_size));
                attr_configured.insert(key);
            }
        }
        kernel<<<dim3(cute::ceil_div(Heads, KT::kBlockM), 1, split.num_sm_parts),
            launch_threads, launch_smem_size, params.stream>>>(p);
        CHECK_CUDA_KERNEL_LAUNCH();
    });

    if constexpr (!IsV41 || Heads == 8 || Heads == 64) {
        if (!split.tile_scheduler_metadata && !split.num_splits) return;
    }
    combine::Params c{};
    c.s_q = params.s_q;
    c.h_q = Heads;
    c.num_sm_parts = split.num_sm_parts;
    c.arch = params.arch;
    c.per_token_scale = PerTokenScale;
    c.apply_output_rope = HeadDim == 512;
    c.output_format = params.output_format;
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
    if constexpr (IsV41) {
        if (!split.tile_scheduler_metadata && Heads != 8) {
            const int leading_rows = params.s_q / split.num_sm_parts * split.num_sm_parts;
            c.s_q -= leading_rows;
            c.num_splits += leading_rows;
            c.token_positions += leading_rows;
            const int bytes_per_element = params.output_format == OutputFormat::BF16 ? 2 : 1;
            c.out_fp8 += int64_t(leading_rows) * Heads * 512 * bytes_per_element;
            if (c.out_sf) c.out_sf += int64_t(leading_rows) * params.stride_out_sf_token;
            c.lse += int64_t(leading_rows) * Heads;
        }
    }
    if constexpr (!IsV41 && Heads == 64 && HeadDim == 512) {
        if (fixed_split && params.s_q == 16) {
            combine::run_fused_decode_h64_pair_combine(c);
            return;
        }
    }
    combine::run_fused_norm_rope_attn_rope_cast_combine_kernel(c);
}

template<int Heads, bool EnableNorm, bool ExtraFP4>
void run_fused_norm_rope_attn_rope_cast_decode_splitkv_kernel(
    const Params& params, const SplitKVParams& split) {
    if (!params.is_v41()) {
        if constexpr ((Heads == 8 || Heads == 64) && !EnableNorm && !ExtraFP4) {
            if (params.arch == 80 && params.d_qk == 576) {
                // SM80 V3.2 uses the same D576 path for INT8 and FP8 KV.
                // The cache dtype selects the dequantization mode separately.
                TORCH_CHECK(params.output_format == OutputFormat::BF16 || params.per_token_scale,
                            "SM80 V3.2 fused SplitKV requires BF16 or channel4096 output");
                if (params.per_token_scale)
                    launch_fused_decode_splitkv<Heads, false, false, true, false, 576, false>(params, split);
                else
                    launch_fused_decode_splitkv<Heads, false, false, false, false, 576, false>(params, split);
                return;
            }
            TORCH_CHECK(params.arch == 89 && params.per_token_scale
                        && params.output_format == OutputFormat::FP8,
                        "Legacy fused SplitKV requires SM89 and per-token FP8 output");
            if (params.d_qk == 576) {
                launch_fused_decode_splitkv<Heads, false, false, true, false, 576, false>(params, split);
            } else {
                launch_fused_decode_splitkv<Heads, false, false, true, false, 512, false>(params, split);
            }
            return;
        }
        TORCH_CHECK(false, "Legacy fused SplitKV requires 8 or 64 heads and no Q normalization or FP4 cache");
    }
    if (params.per_token_scale)
        launch_fused_decode_splitkv<Heads, EnableNorm, ExtraFP4, true>(params, split);
    else if (params.arch == 89 && params.output_format == OutputFormat::BF16)
        launch_fused_decode_splitkv<Heads, EnableNorm, ExtraFP4, false, true>(params, split);
    else
        launch_fused_decode_splitkv<Heads, EnableNorm, ExtraFP4, false>(params, split);
}

}
