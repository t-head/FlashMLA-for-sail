// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "decode/sparse/sparse_decode_wg_traits.h"
#include "sparse/fused_v41_output.cuh"

#if ACOMPUTE_VERSION >= 10500
namespace flashmla::dsa::paired {
using Element = cutlass::bfloat16_t;

// HeadSplit and paired decode use the same eight BF16 lanes per fragment.
template <bool Transpose>
__device__ __forceinline__ void read_matrix(void* dst, uint32_t address, int lbo, int sbo) {
    using Copy = cute::SparsePairedTsmUnit16<Element, 64, true, Transpose, -1>;
    using Atom = cute::Copy_Atom<Copy, Element>;
    const cute::SparseTsmAddressUnit16 source{address, lbo, sbo};
    const auto desc = cute::make_tensor(cute::make_rmem_ptr(&source), cute::make_layout(cute::_1{}));
    auto fragment = cute::make_tensor(cute::make_rmem_ptr<Element>(dst), cute::make_layout(cute::_8{}));
    cute::copy(Atom{}, desc, fragment);
}

__device__ __forceinline__ void mma(float* acc, const void* a, const void* b) {
    using Atom = cute::MMA_Atom<cute::PPU0015_16x16x16_F32BF16BF16F32_TN>;
    auto layout = cute::make_layout(cute::_8{});
    auto c = cute::make_tensor(cute::make_rmem_ptr(acc), layout);
    const auto lhs = cute::make_tensor(cute::make_rmem_ptr<Element>(a), layout);
    const auto rhs = cute::make_tensor(cute::make_rmem_ptr<Element>(b), layout);
    cute::gemm(Atom{}, lhs, rhs, c);
}

// V4 stores 448 E4M3 values, 64 BF16 RoPE values and seven UE8M0 codes per token.
template <int Page> __device__ __forceinline__ int2 offsets(int idx) {
    static_assert(Page == 256 || Page == 128 || Page == 64 || Page == 2);
    // All byte pitches include page padding after the UE8M0 table.
    constexpr int pitch = (Page == 2 ? 1728 : Page * 585) / 4;
    const unsigned token = unsigned(idx) % Page;
    const int base = (unsigned(idx) / Page) * pitch;
    return make_int2(base + token * 144, base + Page * 144 + token * 2);
}

__device__ __forceinline__ bool needs_normalization(uint2 codes) {
    // The 8th byte is padding. Each of the other bytes is >= 135 iff
    // its high bit is set and adding 121 to the low 7 bits sets bit 7.
    auto high = [](unsigned x) { return x & ((x & 0x7f7f7f7fu) + 0x79797979u); };
    const unsigned bits = high(codes.x) | high(codes.y & 0x00ffffffu);
    return (bits & 0x80808080u) != 0;
}

// The first six fragments cover pairs of 64-channel blocks. The
// seventh has one scale for all lanes and the last fragment is BF16.
__device__ __forceinline__ uint8_t scale_code(uint2 codes, int i, int half) {
    const int shift = i == 6 ? 16 : (i / 2 % 2) * 16 + half * 8;
    return (i < 4 ? codes.x : codes.y) >> shift;
}

// Each group of four lanes owns one head and a 4x4 array of BF16
// pairs. Swap one column bit with one lane bit at each step so every
// lane can write four consecutive pairs in a single 16-byte store.
__device__ __forceinline__ void transpose4_lane(uint32_t v[4], int lane) {
    #pragma unroll
    for (int p = 0; p < 4; p += 2) {
        uint32_t send = (lane & 1) ? v[p] : v[p + 1];
        uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
        if (lane & 1) v[p] = recv; else v[p + 1] = recv;
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        uint32_t send = (lane & 2) ? v[p] : v[p + 2];
        uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 2);
        if (lane & 2) v[p] = recv; else v[p + 2] = recv;
    }
}

// Each lane owns adjacent BF16 pairs for heads h and h+8. Fold the
// M16N16 fragment order into increasing groups of eight D channels.
__device__ __forceinline__ auto output_fragment(float* acc) {
    using namespace cute;
    using OutputLayout = Layout<Shape<_2, _2, Shape<_2, _4, _2, _2>>,
                                Stride<_1, _2, Stride<_32, _8, _4, _64>>>;
    static_assert(cosize_v<OutputLayout> == 128);
    return make_tensor(make_rmem_ptr(acc), OutputLayout{});
}

template<int SumStride>
__device__ __forceinline__ auto normalized_output(float* acc, const float* inverse) {
    auto frag = output_fragment(acc);
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float inv = inverse[g * SumStride];
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            frag(0, g, c) *= inv;
            frag(1, g, c) *= inv;
        }
    }
    return frag;
}

// Each channel4096 scale spans eight heads and all 512 channels. Exchange
// warp peaks after inverse RoPE, using the caller's barrier and retired slots.
template<class Frag, class Lane, class Params, class Index, class Rotate, class Pack>
__device__ __forceinline__ void store_channel4096(
        Frag& frag, const Lane& t, int group, float2* local, const float2* peer,
        const Params& p, Index first_group, Rotate rotate, Pack pack) {
    namespace fused = flashmla::fused_norm_rope_attn_rope_cast_fwd;
    if (group == 1) {
        #pragma unroll
        for (int c = 24; c < 32; ++c) {
            const int pair = (c - 24) * 4 + (t.lane & 3);
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const auto xy = rotate(make_float2(frag(0, g, c), frag(1, g, c)), pair);
                frag(0, g, c) = xy.x;
                frag(1, g, c) = xy.y;
            }
        }
    }
    float peak[2];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        unsigned bits = __float_as_uint(1e-4f);
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            bits = max(bits, __float_as_uint(frag(0, g, c)) & 0x7fffffffu);
            bits = max(bits, __float_as_uint(frag(1, g, c)) & 0x7fffffffu);
        }
        bits = __reduce_max_sync(0xffffffffu, bits);
        if (__builtin_expect(bits > 0x7f800000u, false)) {
            bits = __float_as_uint(1e-4f);
            #pragma unroll
            for (int c = 0; c < 32; ++c) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    auto& value = frag(i, g, c);
                    if (isnan(value)) value = 0.f;
                    bits = max(bits, __float_as_uint(value) & 0x7fffffffu);
                }
            }
            bits = __reduce_max_sync(0xffffffffu, bits);
        }
        peak[g] = __uint_as_float(bits);
    }
    if (t.lane == 0) *local = make_float2(peak[0], peak[1]);
    t.sync();
    const auto other = *peer;
    // Read output pointers only after the exchange. K32 uses a 32-bit word
    // offset (at most 65535 tokens x 8 groups), H128 retains a wide offset.
    auto* dst = reinterpret_cast<uint16_t*>(p.out_fp8) + first_group * 2048;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float scale = fused::output::quant_scale(
            fmaxf(peak[g], g == 0 ? other.x : other.y), fused::core_attn::OutputFormat::FP8, p.round_sf);
        if (group == 0 && t.lane == 0) p.out_sf[first_group + g] = __float_as_uint(scale);
        const float inv = 1.f / scale;
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int col = (group * 8 + c / 4) * 128 + t.lane / 4 * 16 + c % 4 * 4 + (t.lane & 3);
            dst[g * 2048 + col] = pack(frag(0, g, c) * inv, frag(1, g, c) * inv);
        }
    }
}
} // namespace flashmla::dsa::paired
#endif
