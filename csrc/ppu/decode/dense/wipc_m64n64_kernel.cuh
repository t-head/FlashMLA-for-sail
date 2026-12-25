#pragma once

#include <cstddef>
#include <cstdint>
#include "params.h"
#include <cute/tensor.hpp>
#include <cutlass/barrier.h>
#include <hggc_pipeline.h>
#include "kerutils/common/api_compat.h"
#include "ppu/ppu_include.hpp"

#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
#pragma push_macro("ACOMPUTE_VERSION")
#undef ACOMPUTE_VERSION
#define ACOMPUTE_VERSION 10500
#include "ppu/cute/arch/copy_ppu0015_aiu.hpp"
#include "ppu/cute/arch/mma_ppu0015.hpp"
#include "ppu/cute/atom/mma_traits_ppu0015.hpp"
#pragma pop_macro("ACOMPUTE_VERSION")
#include "ppu/cute/atom/copy_traits_ppu0015_aiu.hpp"

namespace cute {

struct WipcAiuPUnit16 {
    CUTE_HOST_DEVICE static void copy(void *dst, void *base, unsigned w, unsigned h,
                                      unsigned cube = 0, unsigned stage = 0) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        const auto base_u = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base) >> 4);
        const uint32_t units = base_u + 512u * (cube + stage) + h * 8u + (w >> 3);
        PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, false, false>()(
            reinterpret_cast<int *>(dst), static_cast<int>(units), 1, 64, 0);
#else
        CUTE_RUNTIME_ASSERT("WIPC P requires PPU1.5");
#endif
    }
};

struct WipcAiuVtUnit16 {
    CUTE_HOST_DEVICE static void copy(void *dst, void *base, unsigned h, unsigned w,
                                      unsigned cube = 0, unsigned stage = 0) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        const auto base_u = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base) >> 4);
        const unsigned stg = cube + stage;
        const uint32_t units = base_u + 512u * (stg & ~1u) + (stg & 1u) + h * 16u + (w >> 3);
        PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, true, false>()(
            reinterpret_cast<int *>(dst), static_cast<int>(units), 128, 64, 0);
#else
        CUTE_RUNTIME_ASSERT("WIPC V requires PPU1.5");
#endif
    }
};

template<>
struct Copy_Traits<WipcAiuPUnit16>
    : Copy_Traits<PPU0015_TSM_LD_SWZL<cutlass::bfloat16_t, 64, 64, false, false, 1>> {
    template<class Coord, int... Is>
    CUTE_HOST_DEVICE void unpack(void *dst, void *base, Coord const &coord, seq<Is...>) const {
        WipcAiuPUnit16::copy(dst, base, static_cast<unsigned>(get<Is>(coord))...);
    }
    template<class TS, class LS, class TD, class LD>
    CUTE_HOST_DEVICE friend void copy_unpack(Copy_Traits const &traits, Tensor<TS, LS> const &src,
                                             Tensor<TD, LD> &dst) {
        static_assert(is_mix_iterator<typename TS::iterator>::value);
        traits.unpack(raw_pointer_cast(dst.data()), src.data().ptr_.get(), src.data().coord_,
                      tuple_seq<decltype(src.data().coord_)>{});
    }
};

template<>
struct Copy_Traits<WipcAiuVtUnit16>
    : Copy_Traits<PPU0015_TSM_LD_SWZL_CVT<cutlass::bfloat16_t, 16, 64, 64, 128, true, true, 1, true, -1>> {
    template<class Coord, int... Is>
    CUTE_HOST_DEVICE void unpack(void *dst, void *base, Coord const &coord, seq<Is...>) const {
        WipcAiuVtUnit16::copy(dst, base, static_cast<unsigned>(get<Is>(coord))...);
    }
    template<class TS, class LS, class TD, class LD>
    CUTE_HOST_DEVICE friend void copy_unpack(Copy_Traits const &traits, Tensor<TS, LS> const &src,
                                             Tensor<TD, LD> &dst) {
        static_assert(is_mix_iterator<typename TS::iterator>::value);
        traits.unpack(raw_pointer_cast(dst.data()), src.data().ptr_.get(), src.data().coord_,
                      tuple_seq<decltype(src.data().coord_)>{});
    }
};

} // namespace cute
#endif

namespace flashmla::dense::wipc {

using namespace cute;
using Bf16 = cutlass::bfloat16_t;
constexpr int M = 64, N = 64, D = 576, V = 512;
constexpr int Threads = 512, Slots = 3, CubeElems = 16 * 64, PageElems = N * D;
constexpr uint32_t kBankStride = PageElems * sizeof(Bf16);
constexpr uint32_t kSPBase = Slots * kBankStride;
constexpr uint32_t kSPStride = M * N * sizeof(Bf16);
constexpr uint32_t kHalfStride = N * (V / 2) * sizeof(Bf16);
constexpr uint32_t PageUnits = kBankStride / 16, PUnits = kSPStride / 16;
constexpr unsigned kTsmBarFc = 1u, kConsBarFc = 0u;
static_assert(PageUnits == 4608u && PUnits == 512u && kHalfStride == 32768u);

struct alignas(8192) WipcAiuSmem {
    Bf16 bank[3][PageElems];
    Bf16 sP[3][M * N];
    alignas(16) float sScale[3][M];
    alignas(16) uint32_t sNeedScale[3];
    alignas(16) float sFinalScale[M];
    alignas(16) float2 sCrossN[2][2][32];
    alignas(16) float2 sCrossN_L[2][32];
    __mbarrier_t bar_q;
    __mbarrier_t bar_k[3];
};
static_assert(sizeof(WipcAiuSmem) == 253952);
static_assert(offsetof(WipcAiuSmem, sP) == kSPBase);

#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
using MmaQK = TiledMMA<MMA_Atom<PPU0015_16x16x16_F32BF16BF16F32_TN>,
                       Layout<Shape<_4, _2, _1>>, Tile<_64, _32, _16>>;
using MmaPV = TiledMMA<MMA_Atom<PPU0015_16x16x16_F32BF16BF16F32_TN>,
                       Layout<Shape<_2, _4, _1>>, Tile<_32, _64, _16>>;
using Dma = PPU_AIU_LOAD<Int<16 * 64 * 16>, Bf16, false, 16, 64>;
using SmemLayoutP = decltype(tile_to_shape(
    composition(Swizzle<3, 3, 3>{}, Layout<Shape<_64, _64>, Stride<_64, _1>>{}), Shape<_64, _64>{}));
using SmemLayoutKHigh4 = decltype(tile_to_shape(
    composition(Swizzle<3, 3, 3>{}, Layout<Shape<_8, _64>, Stride<_64, _1>>{}), Shape<_64, _256>{}));
using SmemLayoutVtHalf = decltype(composition(
    SmemLayoutKHigh4{}, make_layout(Shape<_256, _64>{}, GenRowMajor{})));

__device__ __forceinline__ uint32_t unit16(const Bf16 *ptr) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr) >> 4);
}

__device__ __forceinline__ void load_u16(Bf16 *dst, uint32_t units, int lbo, int sbo) {
    PPU0015_TSM_LD_SWZL_IMPL<Bf16, false, false>()(
        reinterpret_cast<int *>(dst), static_cast<int>(units), lbo, sbo, 0);
}

__device__ __forceinline__ Bf16 *cube_paired(Bf16 *base, int tile, int row_tile) {
    const int offset = tile == 8 ? 32 + row_tile : (tile / 2 * 4 + row_tile) * 2 + tile % 2;
    return base + offset * CubeElems;
}

__device__ __forceinline__ AiuDesc dma_desc(int stride, int rows) {
    AiuDesc desc{};
    desc.dim_h = rows;
    desc.dim_w = D;
    desc.stride_w = stride;
    return desc;
}

__device__ __forceinline__ void dma_q_paired(WipcAiuSmem &s, const Bf16 *src, int stride, int rows, int local_warp) {
    if (local_warp < 4) return;
    const auto desc = dma_desc(stride, rows);
    const int r = local_warp - 4;
    #pragma unroll
    for (int d = 0; d < 9; ++d) {
        Dma::copy(cube_paired(s.bank[2], d, r), src, desc, d * 64, r * 16);
    }
    cutlass::arch::cpasync_barrier_arrive_noinc(&s.bar_q);
}

template<int DmaWarps>
__device__ __forceinline__ void dma_k_paired(WipcAiuSmem &s, const Flash_fwd_params &p, const int *table,
                                             int block, int slot, int head, int len, int local_warp) {
    if (local_warp >= DmaWarps) return;
    const int page = __ppu_read_firstlane(__ldg(table + block));
    const auto *src = static_cast<const Bf16 *>(p.k_ptr) + int64_t(page) * p.k_batch_stride
                      + int64_t(head) * p.k_head_stride;
    const auto desc = dma_desc(p.k_row_stride, min(N, len - block * N));
    #pragma unroll
    for (int d = 0; d < 9; ++d) {
        Dma::copy(cube_paired(s.bank[slot], d, local_warp), src, desc, d * 64, local_warp * 16);
    }
    cutlass::arch::cpasync_barrier_arrive_noinc(&s.bar_k[slot]);
}

__device__ __forceinline__ void wait_dma(__mbarrier_t *bar, bool phase) {
    while (!cutlass::arch::test_wait(bar, phase, 1)) __nanosleep(1);
}

__device__ __forceinline__ int adv_stage(int slot) {
    return slot == Slots - 1 ? 0 : slot + 1;
}

__device__ __forceinline__ uint32_t qk_units(uint32_t base, int i, int r) {
    const int d = i / 4;
    const uint32_t k = (i % 4) * 2u;
    return d == 8 ? base + 4096u + r * 128u + k
                  : base + (d / 2 * 4 + r) * 256u + d % 2 + k;
}

__device__ __forceinline__ int qk_stride(int i) {
    const int d = i / 4;
    return d == 8 ? 1 : ((d % 2) ? 127 : 129);
}

template<int PV_LEAD, int QkStages, bool AdvanceStage, typename RQ, typename RP>
__device__ __forceinline__ void wg0_qk_regQ(const RQ &rQ, uint32_t sk_u, RP &rP, int warp_n,
                                           __mbarrier_t &bar_k, bool phase, int t, int prev_slot) {
    static_assert(QkStages == 6 || QkStages == 10);
    constexpr int preload = QkStages == 6 ? 6 : QkStages - 2;
    auto b = make_tensor<Bf16>(Shape<_8, _1, Int<QkStages>>{});
    wait_dma(&bar_k, phase);
    #pragma unroll
    for (int pos = 0; pos < preload; ++pos) {
        const int i = pos / 2;
        load_u16(&b(0, 0, pos), qk_units(sk_u, i, warp_n * 2 + (pos & 1)), 64, qk_stride(i));
    }
    cute::for_each(make_int_sequence<72>{}, [&](auto off) {
        constexpr int pos = decltype(off)::value;
        if constexpr (PV_LEAD != 36 && pos == 72 - 2 * PV_LEAD) {
            if (t >= 1) __ppu_barrier_arrive(1 + (AdvanceStage ? prev_slot : (t - 1) % Slots), 512, kTsmBarFc);
        }
        // The extra stages keep the lookahead load from overwriting GEMM's input.
        const auto load_next = [&] {
            if constexpr (pos + preload < 72) {
                constexpr int next_i = (pos + preload) / 2;
                load_u16(&b(0, 0, (pos + preload) % QkStages),
                         qk_units(sk_u, next_i, warp_n * 2 + (pos & 1)), 64, qk_stride(next_i));
            }
        };
        if constexpr (QkStages != 6) load_next();
        gemm(MmaQK{}, rQ(_, 0, Int<pos / 2>{}), b(_, 0, Int<pos % QkStages>{}), rP(_, 0, Int<pos & 1>{}));
        if constexpr (QkStages == 6) load_next();
    });
}

template<bool Mask, typename RP>
__device__ __forceinline__ void mask_scores(RP &scores, int warp_n, int lane, int k0, int e0, int e1) {
    if constexpr (Mask) {
        const int col0 = k0 + warp_n * 32 + (lane & 3) * 2;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int end = j == 0 ? e0 : e1;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = col0 + n * 8;
                const int a = (n % 2) * 4 + j * 2;
                if (col >= end) scores(a, 0, n / 2) = -INFINITY;
                if (col + 1 >= end) scores(a + 1, 0, n / 2) = -INFINITY;
            }
        }
    }
}

__device__ __forceinline__ uint32_t pack_bf162(float x, float y) {
    const auto raw = static_cast<__ppu_bfloat162_raw>(__floats2bfloat162_rn(x, y));
    uint32_t packed;
    __builtin_memcpy(&packed, &raw, 4);
    return packed;
}

template<typename RP>
__device__ __forceinline__ void wg0_online_softmax_lazy8(WipcAiuSmem &smem, RP &rP, int slot, int t,
                                                         float scale, int warp_m, int warp_n, int lane,
                                                         int row0, int row_pair, float (&rM)[2],
                                                         float (&rL)[2], uint32_t &exact_mode) {
    float lmax[2] = {-INFINITY, -INFINITY};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int a = (n & 1) * 4 + j * 2;
            lmax[j] = fmaxf(lmax[j], fmaxf(rP(a, 0, n / 2), rP(a + 1, 0, n / 2)));
        }
        lmax[j] = fmaxf(lmax[j], __shfl_xor_sync(0xffffffffu, lmax[j], 1));
        lmax[j] = fmaxf(lmax[j], __shfl_xor_sync(0xffffffffu, lmax[j], 2));
    }
    const int lane4 = lane & 3;
    auto &cross_n = smem.sCrossN[t & 1];
    if (lane4 == 0) cross_n[warp_n][row_pair] = make_float2(lmax[0], lmax[1]);
    __ppu_barrier_sync(8 + warp_m, 64, kTsmBarFc);
    const float2 peer = cross_n[1 - warp_n][row_pair];
    const int swz = (row0 & 7) << 3;
    const auto write_p = [&](float eff_sc, float eff_m0, float eff_m1) {
        float sum[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float center = j == 0 ? eff_m0 : eff_m1;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int a = (n & 1) * 4 + j * 2;
                const float e0 = exp2f(fmaf(rP(a, 0, n / 2), eff_sc, -center));
                const float e1 = exp2f(fmaf(rP(a + 1, 0, n / 2), eff_sc, -center));
                sum[j] += e0 + e1;
                const int c_n = (warp_n * 32 + lane4 * 2 + n * 8) ^ swz;
                *reinterpret_cast<uint32_t *>(smem.sP[slot] + row0 * 64 + c_n + j * 512) = pack_bf162(e0, e1);
            }
        }
        return make_float2(sum[0], sum[1]);
    };
    const float2 prov = write_p(scale, rM[0], rM[1]);
    const float cm0 = fmaxf(lmax[0], peer.x) * scale;
    const float cm1 = fmaxf(lmax[1], peer.y) * scale;
    const bool need0 = cm0 > rM[0] + 8.0f;
    const bool need1 = cm1 > rM[1] + 8.0f;
    const uint32_t warp_sc = __ppu_read_firstlane(__ballot_sync(0xffffffffu, need0 || need1) != 0u ? 1u : 0u);
    if (warp_n == 0 && lane == 0) {
        reinterpret_cast<uint8_t *>(&smem.sNeedScale[slot])[warp_m] = uint8_t(warp_sc);
    }
    const uint32_t slow_path = warp_sc | exact_mode;
    if (__builtin_expect(slow_path == 0u, 1)) {
        rL[0] += prov.x;
        rL[1] += prov.y;
        return;
    }
    float eff_sc = scale, eff_m0 = rM[0], eff_m1 = rM[1];
    if (__builtin_expect(slow_path != 0u, 0)) {
        if (warp_sc != 0u) {
            const float nm0 = need0 ? (fabsf(cm0) < 1e4f ? cm0 + 8.0f : cm0) : rM[0];
            const float nm1 = need1 ? (fabsf(cm1) < 1e4f ? cm1 + 8.0f : cm1) : rM[1];
            const float s0 = need0 ? exp2f(rM[0] - nm0) : 1.0f;
            const float s1 = need1 ? exp2f(rM[1] - nm1) : 1.0f;
            rL[0] *= s0;
            rL[1] *= s1;
            eff_m0 = rM[0] = nm0;
            eff_m1 = rM[1] = nm1;
            if (warp_n == 0 && lane4 == 0) {
                smem.sScale[slot][row0] = s0;
                smem.sScale[slot][row0 + 8] = s1;
            }
            exact_mode = __ppu_read_firstlane(__any_sync(0xffffffffu, !(fabsf(nm0) < 1e4f && fabsf(nm1) < 1e4f)) ? 1u : 0u);
        }
        if (__builtin_expect(exact_mode != 0u, 0)) {
            // An entirely masked row must produce zero probabilities, not NaNs.
            const float m0_sub = eff_m0 == -INFINITY ? 0.0f : eff_m0;
            const float m1_sub = eff_m1 == -INFINITY ? 0.0f : eff_m1;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int a = (n & 1) * 4;
                rP(a,     0, n / 2) = __fsub_rn(__fmul_rn(rP(a,     0, n / 2), scale), m0_sub);
                rP(a + 1, 0, n / 2) = __fsub_rn(__fmul_rn(rP(a + 1, 0, n / 2), scale), m0_sub);
                rP(a + 2, 0, n / 2) = __fsub_rn(__fmul_rn(rP(a + 2, 0, n / 2), scale), m1_sub);
                rP(a + 3, 0, n / 2) = __fsub_rn(__fmul_rn(rP(a + 3, 0, n / 2), scale), m1_sub);
            }
            eff_sc = 1.0f;
            eff_m0 = eff_m1 = 0.0f;
        }
    }
    const float2 sum = write_p(eff_sc, eff_m0, eff_m1);
    rL[0] += sum.x;
    rL[1] += sum.y;
}

template<typename Layout>
__device__ __forceinline__ auto convert_acc_rowcol(Layout acc_layout) {
    auto atom_div = logical_divide(acc_layout, Shape<_4>{});
    auto row_div = logical_divide(atom_div, Shape<Shape<_2>>{});
    return make_layout(make_layout(get<0, 0, 1>(row_div), get<1>(row_div)),
                       make_layout(get<0, 0, 0>(row_div), make_layout(get<0, 1>(row_div), get<2>(row_div))));
}

__device__ __forceinline__ int pv_row0(int tid_wg) {
    return ((tid_wg >> 5) & 1) * 16 + ((tid_wg & 31) >> 2);
}

template<bool DeepVPipe, typename RO, typename EarlyDma>
__device__ __forceinline__ void wg1_pv_full_512(uint32_t p_off, uint32_t v_off, const float *scale,
                                               uint32_t need_sc, RO &lo, RO &hi, int tid_wg,
                                               const EarlyDma &early_dma) {
    const auto make_ptr = [](uint32_t off) { return make_smem_ptr(reinterpret_cast<Bf16 *>(uintptr_t(off))); };
    const auto sp = make_mix_tensor(make_ptr(p_off), SmemLayoutP{});
    const auto sv_lo = make_mix_tensor(make_ptr(v_off), SmemLayoutVtHalf{});
    const auto sv_hi = make_mix_tensor(make_ptr(v_off + kHalfStride), SmemLayoutVtHalf{});
    const auto cp = make_tiled_copy_A(Copy_Atom<WipcAiuPUnit16, Bf16>{}, MmaPV{});
    const auto cv = make_tiled_copy_B(Copy_Atom<WipcAiuVtUnit16, Bf16>{}, MmaPV{});
    const int warp = __ppu_read_firstlane(tid_wg / 32);
    const auto tp = cp.get_thread_slice((warp & 1) * 32);
    const auto tv = cv.get_thread_slice(warp * 32);
    const auto src_p = tp.partition_S(sp);
    const auto src_lo = tv.partition_S(sv_lo);
    const auto src_hi = tv.partition_S(sv_hi);
    constexpr int pipe = DeepVPipe ? 4 : 3;
    auto val = make_tensor<Bf16>(Shape<_8, _4, Int<pipe>>{});
    auto prob = make_tensor<Bf16>(Shape<_8, _2, _2>{});
    auto dp = tp.retile_D(prob);
    auto dv = tv.retile_D(val);

    const auto load_p = [&](auto k) {
        constexpr int ki = decltype(k)::value;
        cute::copy(cp, src_p(_, _, k), dp(_, _, Int<ki % 2>{}));
    };
    const auto load_v = [&](auto stage) {
        constexpr int si = decltype(stage)::value;
        const auto &src = (si & 1) ? src_hi : src_lo;
        cute::copy(cv, src(_, _, Int<si / 2>{}), dv(_, _, Int<si % pipe>{}));
    };
    load_p(Int<0>{});
    load_v(Int<0>{});
    if constexpr (DeepVPipe) load_v(Int<1>{});
    if (__ppu_read_firstlane(need_sc) != 0u) {
        const uint32_t wm_lo = __ppu_read_firstlane((tid_wg >> 5) & 1);
        const uint32_t pair_mask = __ppu_read_firstlane((need_sc >> (wm_lo * 8)) & 0x00ff00ffu);
        const int r0 = wm_lo * 16 + ((tid_wg & 31) >> 2);
        auto rc_lo = make_tensor(lo.data(), convert_acc_rowcol(lo.layout()));
        auto rc_hi = make_tensor(hi.data(), convert_acc_rowcol(hi.layout()));
        auto scale_row_pk2 = [&](auto &rc, auto m_c, float2 s2) {
            constexpr int m = decltype(m_c)::value;
            #pragma unroll
            for (int n = 0; n < 16; n += 2) {
                const float2 v = __fmul2_rn(make_float2(rc(m, n), rc(m, n + 1)), s2);
                rc(m, n) = v.x;
                rc(m, n + 1) = v.y;
            }
        };
        if (__ppu_read_firstlane((pair_mask & 0xffu) != 0u)) {
            const float2 s0 = make_float2(scale[r0], scale[r0]);
            const float2 s1 = make_float2(scale[r0 + 8], scale[r0 + 8]);
            scale_row_pk2(rc_lo, Int<0>{}, s0);
            scale_row_pk2(rc_hi, Int<0>{}, s0);
            scale_row_pk2(rc_lo, Int<1>{}, s1);
            scale_row_pk2(rc_hi, Int<1>{}, s1);
        }
        if (__ppu_read_firstlane((pair_mask >> 16) != 0u)) {
            const float2 s2 = make_float2(scale[r0 + 32], scale[r0 + 32]);
            const float2 s3 = make_float2(scale[r0 + 40], scale[r0 + 40]);
            scale_row_pk2(rc_lo, Int<2>{}, s2);
            scale_row_pk2(rc_hi, Int<2>{}, s2);
            scale_row_pk2(rc_lo, Int<3>{}, s3);
            scale_row_pk2(rc_hi, Int<3>{}, s3);
        }
    }
    cute::for_each(make_int_sequence<4>{}, [&](auto k) {
        constexpr int ki = decltype(k)::value;
        if constexpr (DeepVPipe) {
            if constexpr (2 * ki + 2 < 8) load_v(Int<2 * ki + 2>{});
        } else {
            load_v(Int<2 * ki + 1>{});
        }
        if constexpr (ki == 3) {
            // Drain every warp's outstanding V reads before recycling the bank for DMA.
            __ppu_barrier_sync(7, 256, kTsmBarFc);
            early_dma();
        }
        gemm(MmaPV{}, prob(_, _, Int<ki & 1>{}), val(_, _, Int<(2 * ki) % pipe>{}), lo);
        constexpr int next_v = 2 * ki + (DeepVPipe ? 3 : 2);
        if constexpr (next_v < 8) load_v(Int<next_v>{});
        if constexpr (ki + 1 < 4) load_p(Int<ki + 1>{});
        gemm(MmaPV{}, prob(_, _, Int<ki & 1>{}), val(_, _, Int<(2 * ki + 1) % pipe>{}), hi);
    });
}

template<int ColOffset, typename RO>
__device__ __forceinline__ void store_o(RO &o, WipcAiuSmem &smem, const Flash_fwd_params &p,
                                       int tid_wg, int batch, int head, int m0, int64_t lse_base, bool whole) {
    const auto rc = make_tensor(o.data(), convert_acc_rowcol(o.layout()));
    const int st_row = pv_row0(tid_wg);
    const int st_col = (tid_wg >> 6) * 16 + (tid_wg & 3) * 2 + ColOffset;
    if (whole) {
        auto *dst = static_cast<Bf16 *>(p.o_ptr) + int64_t(batch) * p.o_batch_stride
                    + int64_t(head) * p.o_head_stride + int64_t(m0) * p.o_row_stride;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int row = st_row + (m & 1) * 8 + (m >> 1) * 32;
            if (m0 + row >= p.seqlen_q) continue;
            const float sf = smem.sFinalScale[row];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int n = (t >> 2) * 8 + (t & 1) * 4 + (t & 2);
                const int col = st_col + (t >> 1) * 64 + (t & 1) * 8;
                Bf16 *out = dst + int64_t(row) * p.o_row_stride + col;
                *reinterpret_cast<uint32_t *>(out) = pack_bf162(rc(m, n) * sf, rc(m, n + 1) * sf);
            }
        }
    } else {
        auto *dst = static_cast<float *>(p.oaccum_ptr) + lse_base * V;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int row = st_row + (m & 1) * 8 + (m >> 1) * 32;
            if (m0 + row < p.seqlen_q) {
                const float sf = smem.sFinalScale[row];
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int n = (t >> 2) * 8 + (t & 1) * 4 + (t & 2);
                    const int col = st_col + (t >> 1) * 64 + (t & 1) * 8;
                    *reinterpret_cast<float2 *>(dst + row * V + col) = make_float2(rc(m, n) * sf, rc(m, n + 1) * sf);
                }
            }
        }
    }
}

__device__ __forceinline__ void store_empty(const Flash_fwd_params &p, int wg, int tid_wg, int qrows,
                                            int batch, int head, int m0, int64_t lse_base, bool whole) {
    if (wg == 0) {
        if (tid_wg < qrows) {
            auto *lse = static_cast<float *>(whole ? p.softmax_lse_ptr : p.softmax_lseaccum_ptr);
            lse[lse_base + tid_wg] = whole ? INFINITY : -INFINITY;
        }
    } else if (whole) {
        auto *dst = static_cast<Bf16 *>(p.o_ptr) + int64_t(batch) * p.o_batch_stride
                    + int64_t(head) * p.o_head_stride + int64_t(m0) * p.o_row_stride;
        for (int i = tid_wg; i < qrows * V; i += 256) {
            dst[int64_t(i / V) * p.o_row_stride + i % V] = Bf16(0.0f);
        }
    } else {
        auto *dst = static_cast<float *>(p.oaccum_ptr) + lse_base * V;
        for (int i = tid_wg; i < qrows * V; i += 256) dst[i] = 0.0f;
    }
}
#endif

template<int DmaWarps, bool EARLY_P, int PV_LEAD, bool DEEP_V_PIPE, bool EARLY_V_SYNC,
         int QkStages, bool AdvanceStage>
__global__ void __launch_bounds__(512, 1, 1)
flash_fwd_splitkv_mla_kernel_wipc_m64n64(__grid_constant__ const Flash_fwd_params p) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ == 150
    static_assert(DmaWarps == 4 && EARLY_P && EARLY_V_SYNC);
    static_assert(PV_LEAD > 0 && PV_LEAD <= 36);
    extern __shared__ __align__(8192) char workspace[];
    auto &s = *reinterpret_cast<WipcAiuSmem *>(workspace);
    const int tid = threadIdx.x;
    const int warp = __ppu_read_firstlane(tid / 32);
    const int wg = warp / 8;
    const int tid_wg = tid % 256;
    const int local_warp = warp % 8;
    const int m0 = blockIdx.x * M;
    const int head = blockIdx.y;
    const int *metadata = p.tile_scheduler_metadata_ptr + blockIdx.z * TileSchedulerMetaDataSize;
    const int4 bounds = __ldg(reinterpret_cast<const int4 *>(metadata));
    const int b_start = __ppu_read_firstlane(bounds.x);
    const int b_end = __ppu_read_firstlane(bounds.z);
    if (b_start >= p.b) return;
    const int initial_split = __ppu_read_firstlane(metadata[4]);

    #pragma unroll 1
    for (int batch = b_start; batch <= b_end; ++batch) {
        const int len = __ppu_read_firstlane(__ldg(p.cu_seqlens_k + batch));
        const int total_pages = ceil_div(len, N);
        const bool first_batch = batch == b_start;
        const int first = first_batch ? __ppu_read_firstlane(bounds.y) / N : 0;
        const int first_u = __ppu_read_firstlane(first);
        int end = batch == b_end ? ceil_div(__ppu_read_firstlane(bounds.w), N) : total_pages;
        const bool whole = first_u == 0 && end == total_pages;
        const int split = first_batch ? initial_split : 0;
        const int qrows = min(M, p.seqlen_q - m0);
        const int right = p.is_causal ? len - p.q_orig + (m0 + qrows - 1) / p.ngroups + 1 : len;
        end = min(end, ceil_div(max(right, 0), N));
        const int left = p.is_causal ? len - p.q_orig + m0 / p.ngroups + 1 : len;
        const int num_blocks = __ppu_read_firstlane(max(0, end - first_u));
        const int base = whole ? batch : __ldg(p.num_splits_ptr + batch) + split;
        const int64_t lse_base = (int64_t(base) * p.h + head) * p.seqlen_q + m0;
        if (tid == 0) {
            FLASH_MLA_MBARRIER_INIT(&s.bar_q, 4 * 32);
            #pragma unroll
            for (int b = 0; b < Slots; ++b) {
                FLASH_MLA_MBARRIER_INIT(&s.bar_k[b], DmaWarps * 32);
            }
        }
        __syncthreads();
        if (num_blocks == 0) {
            store_empty(p, wg, tid_wg, qrows, batch, head, m0, lse_base, whole);
            if (batch < b_end) __syncthreads();
            continue;
        }

        const auto *table = p.block_table + int64_t(batch) * p.block_table_batch_stride;
        if (wg == 0) {
            const int warp_m = local_warp % 4, warp_n = local_warp / 4;
            const int lane = tid & 31, row_pair = warp_m * 8 + lane / 4;
            const int row0 = warp_m * 16 + lane / 4;
            const uint32_t bank0_u = unit16(s.bank[0]);
            const auto *q = static_cast<const Bf16 *>(p.q_ptr) + int64_t(batch) * p.q_batch_stride
                            + int64_t(m0) * p.q_row_stride + int64_t(head) * p.q_head_stride;
            dma_q_paired(s, q, p.q_row_stride, qrows, local_warp);
            wait_dma(&s.bar_q, false);
            auto rQ = make_tensor<Bf16>(Shape<_8, _1, Int<36>>{});
            #pragma unroll
            for (int i = 0; i < 36; ++i) {
                load_u16(&rQ(0, 0, i), qk_units(bank0_u + 2 * PageUnits, i, warp_m), qk_stride(i), 64);
            }
            __ppu_barrier_sync(6, 256, kTsmBarFc);
            if (num_blocks > 2) dma_k_paired<DmaWarps>(s, p, table, first_u + 2, 2, head, len, local_warp);

            uint32_t phase_k = 0;
            unsigned exact_mode = 1u;
            float rM[2] = {-INFINITY, -INFINITY};
            float rL[2] = {0.0f, 0.0f};
            auto rP = partition_fragment_C(MmaQK{}, Shape<_64, _64>{});
            int prev_slot = Slots - 1;
            #pragma unroll 1
            for (int t = 0; t < num_blocks; ++t) {
                const int slot = __ppu_read_firstlane(AdvanceStage ? adv_stage(prev_slot) : t % Slots);
                const bool phase = (phase_k >> slot) & 1u;
                phase_k ^= 1u << slot;
                clear(rP);
                wg0_qk_regQ<PV_LEAD, QkStages, AdvanceStage>(
                    rQ, bank0_u + slot * PageUnits, rP, warp_n, s.bar_k[slot], phase, t, prev_slot);
                if constexpr (AdvanceStage) prev_slot = slot;
                if ((first_u + t + 1) * N > left) {
                    const int row = m0 + row0;
                    const int e0 = p.is_causal ? len - p.q_orig + row / p.ngroups + 1 : len;
                    const int e1 = p.is_causal ? len - p.q_orig + (row + 8) / p.ngroups + 1 : len;
                    mask_scores<true>(rP, warp_n, lane, (first_u + t) * N, e0, e1);
                }
                wg0_online_softmax_lazy8(s, rP, slot, t, p.scale_softmax_log2, warp_m, warp_n,
                                                  lane, row0, row_pair, rM, rL, exact_mode);
                if constexpr (PV_LEAD == 36) __ppu_barrier_arrive(1 + slot, 512, kTsmBarFc);
            }
            if constexpr (PV_LEAD != 36) {
                const int last_s = AdvanceStage ? prev_slot : (num_blocks - 1) % Slots;
                // PPU1.5 reserves named barrier 0 for __syncthreads().
                __ppu_barrier_arrive(1 + last_s, 512, kTsmBarFc);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                rL[j] += __shfl_xor_sync(0xffffffffu, rL[j], 1);
                rL[j] += __shfl_xor_sync(0xffffffffu, rL[j], 2);
            }
            if ((lane & 3) == 0) s.sCrossN_L[warp_n][row_pair] = make_float2(rL[0], rL[1]);
            __ppu_barrier_sync(8 + warp_m, 64, kTsmBarFc);
            if ((lane & 3) == 0) {
                const int mr = warp_n, r = row0 + mr * 8;
                const float2 peer = s.sCrossN_L[1 - warp_n][row_pair];
                const float sum = mr == 0 ? rL[0] + peer.x : rL[1] + peer.y;
                const float m_val = mr == 0 ? rM[0] : rM[1];
                const bool empty = sum <= 0.0f || sum != sum || !isfinite(m_val);
                s.sFinalScale[r] = empty ? 0.0f : __fdividef(1.0f, sum);
                if (m0 + r < p.seqlen_q) {
                    auto *lse = static_cast<float *>(whole ? p.softmax_lse_ptr : p.softmax_lseaccum_ptr);
                    const float val = log2f(sum) + m_val;
                    lse[lse_base + r] = whole ? (empty ? INFINITY : val * 0.69314718056f)
                                              : (empty ? -INFINITY : val);
                }
            }
            __ppu_barrier_arrive(12, 512, kTsmBarFc);
        } else {
            #pragma unroll 1
            for (int b = 0; b < min(num_blocks, 2); ++b) {
                dma_k_paired<DmaWarps>(s, p, table, first_u + b, b, head, len, local_warp);
            }
            auto rO_lo = partition_fragment_C(MmaPV{}, Shape<_64, _256>{});
            auto rO_hi = partition_fragment_C(MmaPV{}, Shape<_64, _256>{});
            clear(rO_lo);
            clear(rO_hi);

            int stage = 0;
            #pragma unroll 1
            for (int t = 0; t < num_blocks; ++t) {
                const int slot = __ppu_read_firstlane(AdvanceStage ? stage : t % Slots);
                __ppu_barrier_sync(1 + slot, 512, kConsBarFc);
                const uint32_t need_sc = t != 0 ? s.sNeedScale[slot] : 0u;
                const auto early_dma = [&] {
                    if (t + Slots < num_blocks) {
                        dma_k_paired<DmaWarps>(s, p, table, first_u + t + Slots, slot, head, len, local_warp);
                    }
                };
                wg1_pv_full_512<DEEP_V_PIPE>(kSPBase + slot * kSPStride, slot * kBankStride,
                    s.sScale[slot], need_sc, rO_lo, rO_hi, tid_wg, early_dma);
                if constexpr (AdvanceStage) stage = adv_stage(slot);
            }

            __ppu_barrier_sync(12, 512, kConsBarFc);
            store_o<0>(rO_lo, s, p, tid_wg, batch, head, m0, lse_base, whole);
            store_o<256>(rO_hi, s, p, tid_wg, batch, head, m0, lse_base, whole);
        }
        if (batch < b_end) __syncthreads();
    }
#else
    (void)p;
#endif
}

} // namespace flashmla::dense::wipc
