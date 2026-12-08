/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/

#pragma once

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

#include <hggc_fp16.h>
#include <hggc_bf16.h>

#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include <cute/tensor.hpp>

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>
#if defined USE_PPU
#include "acc_vreg_fraga.h"
#include "ppu/cute/tensor_mix.hpp"
#endif
#include <cute/util/debug.hpp>
#include "params.h"
#include "kerutils/common/common.h"
#include "kerutils/host/hardware_info.h"
////////////////////////////////////////////////////////////////////////////////////////////////////

namespace flash {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

#define CUDA_DRIVER_CHECK(expr)                             \
    HGresult _r = (expr);                                   \
    if (_r != HGGC_SUCCESS) {                               \
        const char* _name = nullptr;                        \
        const char* _str = nullptr;                         \
        hgGetErrorName(_r, &_name);                         \
        hgGetErrorString(_r, &_str);                        \
        TORCH_CHECK(false, "HG driver error ",            \
        (_name ? _name : "?"), ": ", (_str ? _str : "?"));  \
    }


////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct MaxOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x > y ? x : y; }
};

template <>
struct MaxOp<float> {
// This is slightly faster
__device__ __forceinline__ float operator()(float const &x, float const &y) { return max(x, y); }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct SumOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x + y; }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<int THREADS>
struct Allreduce {
    static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
    template<typename T, typename Operator>
    static __device__ __forceinline__ T run(T x, Operator &op) {
        constexpr int OFFSET = THREADS / 2;
        x = op(x, __shfl_xor_sync(uint32_t(-1), x, OFFSET));
        return Allreduce<OFFSET>::run(x, op);
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<>
struct Allreduce<2> {
template<typename T, typename Operator>
static __device__ __forceinline__ T run(T x, Operator &op) {
    x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
    return x;
}
};

////////////////////////////////////////////////////////////////////////////////////////////////////
template<int kPagedLoad, int UpdateSmemSize, bool ifgemm0,
         bool A_in_regs=false, bool B_in_regs=false, typename Tensor0, typename Tensor1,
         typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm_pagedkv(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                            Tensor4 const& tCsB, TiledMma tiled_mma,
                            TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                            ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
    if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }

    if (!B_in_regs) {
        if (ifgemm0) {
            for (int i = 0; i < size<1>(tCrA); ++i) {
                auto tCsB_tile = tCsB(_, i, _);
                Tensor tCsB_temp = make_tensor(tCsB_tile.data(), tCsB_tile.layout());
                const int coord_h = cute::get<1>(tCsB_temp.data().coord_);
                const int paged_idx = coord_h / kPagedLoad;
                cute::get<1>(tCsB_temp.data().coord_) = coord_h % kPagedLoad;
                tCsB_temp.data().ptr_ = tCsB_temp.data().ptr_  + paged_idx * UpdateSmemSize;
                cute::copy(smem_tiled_copy_B, tCsB_temp, tCrB_copy_view(_, i, _));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < size<2>(tCrA); ++i) {
                auto tCsB_tile = tCsB(_, _, i);
                Tensor tCsB_temp = make_tensor(tCsB_tile.data(), tCsB_tile.layout());
                const int coord_h = cute::get<0>(tCsB_temp.data().coord_);
                const int paged_idx = coord_h / kPagedLoad;
                cute::get<0>(tCsB_temp.data().coord_) = coord_h % kPagedLoad;
                tCsB_temp.data().ptr_ = tCsB_temp.data().ptr_ + paged_idx * UpdateSmemSize;
                cute::copy(smem_tiled_copy_B, tCsB_temp, tCrB_copy_view(_, _, i));
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

template<bool A_in_regs=false, bool B_in_regs=false, typename Tensor0, typename Tensor1,
         typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                            Tensor4 const& tCsB, TiledMma tiled_mma,
                            TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                            ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
    // CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
    // CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N

    if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }
    if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{})); }
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
            if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1)); }
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename TiledCopyB, typename TensorSrc, typename TensorDst, typename N, typename K>
__forceinline__ __device__ void load_pv_v_m32_fragment(
    TiledCopyB const& smem_tiled_copy_B, TensorSrc const& src, TensorDst& dst,
    uint32_t v_warp_units, N n, K k) {
    auto fragment = dst(_, n, k);
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    CUTE_STATIC_ASSERT_V(size(fragment) == _8{});
    // Each N repeat advances one pair of D64 cubes. In the paired layout,
    // a K16 advances 32 physical rows. TSM addresses use 16-byte units.
    const uint32_t address = v_warp_units + 1024u * int(n) + 256u * int(k);
    cute::PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, true>()(
        reinterpret_cast<int*>(cute::raw_pointer_cast(fragment.data())),
        static_cast<int>(address), 1, 64, 0);
#else
    cute::copy(smem_tiled_copy_B, src(_, n, k), fragment);
#endif
}

#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
template<int Fragment, int Slot = Fragment % 6, typename TensorDst>
__forceinline__ __device__ void load_pv_v_m32_ring_slot(TensorDst& dst, uint32_t v_warp_units) {
    static_assert(Fragment >= 0 && Fragment < 16);
    static_assert(Slot >= 0 && Slot < 6);
    auto frag = dst(_, Int<Slot % 4>{}, Int<Slot / 4>{});
    CUTE_STATIC_ASSERT_V(size(frag) == _8{});
    const uint32_t address = v_warp_units + 1024u * (Fragment % 4) + 256u * (Fragment / 4);
    cute::PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, true>()(
        reinterpret_cast<int*>(cute::raw_pointer_cast(frag.data())),
        static_cast<int>(address), 1, 64, 0);
}
#endif

template<bool SixSlots = false, typename TensorB, typename TensorSrc, typename TiledCopyB, typename ThrCopyB>
__forceinline__ __device__ void prime_pv_v_m32(
    TensorB& tCrB, TensorSrc const& src, TiledCopyB smem_tiled_copy_B,
    ThrCopyB smem_thr_copy_B, uint32_t v_bank_units, int pv_warp) {
    auto copy_b = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(copy_b) == _4{});
    const uint32_t v_warp_units = v_bank_units + 128u * (pv_warp >> 2) + 2u * (pv_warp & 3);
    for_each(make_seq<4>{}, [&](auto n) {
        load_pv_v_m32_fragment(smem_tiled_copy_B, src, copy_b, v_warp_units, n, _0{});
    });
    if constexpr (SixSlots) {
        for_each(make_seq<2>{}, [&](auto n) {
            load_pv_v_m32_fragment(smem_tiled_copy_B, src, copy_b, v_warp_units, n, _1{});
        });
    }
}

template<typename TensorA, typename TensorSrc, typename TiledCopyA, typename ThrCopyA,
         typename PPanel, typename K>
__forceinline__ __device__ void load_pv_p_m32_step(
    TensorA& tCrA, const TensorSrc& tCsA, TiledCopyA const& smem_tiled_copy_A,
    ThrCopyA const& smem_thr_copy_A, PPanel const& p_panel, K k, int pv_head_repeat = 0) {
    auto copy_a = smem_thr_copy_A.retile_D(tCrA);
    constexpr int kRepeats = decltype(size<1>(tCrA))::value;
    static_assert(kRepeats == 1 || kRepeats == 2);
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    using PAtom = decltype(composition(Swizzle<3, 3, 3>{},
        Layout<Shape<_32, _64>, Stride<_64, _1>>{}));
    using PLayout = decltype(tile_to_shape(PAtom{}, Shape<_32, _64>{}));
    static_assert(std::is_same_v<std::decay_t<decltype(p_panel.layout())>, PLayout>);
    CUTE_STATIC_ASSERT_V(size<0>(copy_a) == _8{});
    CUTE_STATIC_ASSERT_V(size<1>(copy_a) == Int<kRepeats>{});
    CUTE_STATIC_ASSERT_V(size<2>(copy_a) == _4{});
    const uint32_t base = cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(p_panel.data())) >> 4;
    for_each(make_seq<kRepeats>{}, [&](auto m) {
        auto dst = copy_a(_, m, k);
        // Both head repeats are shared by all PV warps. TSM addresses
        // are in 16-byte units, with 128-byte rows and BF16 columns.
        const uint32_t address = base + 128 * (kRepeats == 1 ? pv_head_repeat : int(m)) + 2 * int(k);
        cute::PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, false>()(
            reinterpret_cast<int*>(cute::raw_pointer_cast(dst.data())),
            static_cast<int>(address), 1, 64, 0);
    });
#else
    if constexpr (kRepeats == 1)
        cute::copy(smem_tiled_copy_A, tCsA(_, pv_head_repeat, k), copy_a(_, _0{}, k));
    else
        cute::copy(smem_tiled_copy_A, tCsA(_, _, k), copy_a(_, _, k));
#endif
}

template<bool Rescale = true, bool FirstVPrimed = false, bool SkipIdentityWarp = false,
         bool SixVSlots = false,
         typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB, typename RowScale, typename PPanel,
         typename TailHook = decltype(nullptr)>
__forceinline__ __device__ void gemm_pv_rescale_m32(
    Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA, Tensor4 const& tCsB,
    TiledMma tiled_mma, TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
    ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, RowScale const& smem_row_scale,
    PPanel const& p_panel, uint32_t v_bank_units, int pv_warp, TailHook overlap_tail = nullptr,
    bool allow_identity_skip = true, bool first_p_primed = false, bool need_rescale = true,
    int pv_head_repeat = 0, int valid_k_steps = 4) {
    constexpr int kRepeats = decltype(size<1>(acc))::value;
    static_assert(kRepeats == 1 || kRepeats == 2);
    using NativeCLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2, _2>>,
        Stride<Stride<_32, _1>, Stride<_16, _8, _128>>>;
    static_assert(std::is_same_v<typename TiledMma::LayoutC_TV, NativeCLayout>);
    static_assert(std::is_same_v<TiledMma, TiledMMA<typename TiledMma::Atom,
        Layout<Shape<_1, _8, _1>>, Tile<_16, _128, _16>>>);
    CUTE_STATIC_ASSERT_V(size<0>(acc) == _8{});
    CUTE_STATIC_ASSERT_V(size<1>(acc) == Int<kRepeats>{});
    CUTE_STATIC_ASSERT_V(size<2>(acc) == _4{});
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == _4{});
    CUTE_STATIC_ASSERT_V(size<2>(tCrB) == _4{});

    auto copy_b = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(copy_b) == _4{});
    const uint32_t v_warp_units = v_bank_units + 128u * (pv_warp >> 2) + 2u * (pv_warp & 3);
    auto load_p = [&](auto k) {
        load_pv_p_m32_step(tCrA, tCsA, smem_tiled_copy_A, smem_thr_copy_A, p_panel, k, pv_head_repeat);
    };
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    if constexpr (SixVSlots && !FirstVPrimed) {
        // PV(B) reuses both operand stores after PV(A)'s final consumers.
        __ppu_sched_bound();
    }
#endif
    if (!first_p_primed) load_p(_0{});
    if constexpr (!FirstVPrimed) {
        for_each(make_seq<4>{}, [&](auto n) {
            load_pv_v_m32_fragment(smem_tiled_copy_B, tCsB, copy_b, v_warp_units, n, _0{});
        });
        if constexpr (SixVSlots) {
            for_each(make_seq<2>{}, [&](auto n) {
                load_pv_v_m32_fragment(smem_tiled_copy_B, tCsB, copy_b, v_warp_units, n, _1{});
            });
        }
    }
    const int scale_lane = (threadIdx.x % 32 / 4) * 2;
    if constexpr (Rescale && SkipIdentityWarp) {
        if (need_rescale) {
            const int row0 = scale_lane + (kRepeats == 1 ? 16 * pv_head_repeat : 0);
            const float scale00 = smem_row_scale(row0);
            const float scale01 = smem_row_scale(row0 + 1);
            const float scale10 = kRepeats == 1 ? 1.f : smem_row_scale(scale_lane + 16);
            const float scale11 = kRepeats == 1 ? 1.f : smem_row_scale(scale_lane + 17);
            const bool lane_identity = scale00 == 1.f && scale01 == 1.f && scale10 == 1.f && scale11 == 1.f;
            // All rows in this warp's PV tile must agree before bypassing MULs.
            const bool warp_identity = __all_sync(0xffffffffu, lane_identity);
            if (!allow_identity_skip || !warp_identity) {
                for_each(make_seq<kRepeats>{}, [&](auto m) {
                    constexpr bool kFirstRepeat = decltype(m)::value == 0;
                    const float scale0 = kFirstRepeat ? scale00 : scale10;
                    const float scale1 = kFirstRepeat ? scale01 : scale11;
                    for_each(make_seq<4>{}, [&](auto n) {
                        auto tile = acc(_, m, n);
                        #pragma unroll
                        for (int i = 0; i < size(tile); ++i) {
                            tile(i) *= (i & 2) ? scale1 : scale0;
                        }
                    });
                });
            }
        }
    }

    for_each(make_seq<4>{}, [&](auto k) {
        constexpr int next = decltype(k)::value + 1;
        if (next > valid_k_steps) return;
        constexpr bool rescale_step = Rescale && !SkipIdentityWarp && next == 1;
        constexpr bool has_tail_hook = !std::is_same_v<TailHook, decltype(nullptr)>;
        if constexpr (next < 4) {
            if (next < valid_k_steps) load_p(Int<next>{});
        }
        if constexpr (next < 4 || has_tail_hook || SixVSlots) {
            for_each(make_seq<kRepeats>{}, [&](auto m) {
                // At the second tail hook, the first repeat has consumed every final V fragment.
                if constexpr (has_tail_hook) {
                    if (next == valid_k_steps) overlap_tail(m);
                }
                // Each M16 repeat has two rows per lane with separate scales.
                const int row = scale_lane + (kRepeats == 1 ? pv_head_repeat : int(m)) * 16;
                const float scale0 = rescale_step ? smem_row_scale(row) : 1.f;
                const float scale1 = rescale_step ? smem_row_scale(row + 1) : 1.f;
                for_each(make_seq<4>{}, [&](auto n) {
                    auto tile = acc(_, m, n);
                    if constexpr (rescale_step) {
                        #pragma unroll
                        for (int i = 0; i < size(tile); ++i) {
                            tile(i) *= (i & 2) ? scale1 : scale0;
                        }
                    }
                    constexpr int fragment = 4 * decltype(k)::value + decltype(n)::value;
                    if constexpr (SixVSlots) {
                        constexpr int slot = fragment % 6;
                        cute::gemm(tiled_mma, tCrA(_, m, k), tCrB(_, Int<slot % 4>{}, Int<slot / 4>{}), tile);
                    } else {
                        cute::gemm(tiled_mma, tCrA(_, m, k), tCrB(_, n, k), tile);
                    }
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                    if constexpr (SixVSlots && !Rescale && FirstVPrimed && next == 1
                                  && decltype(m)::value == 0 && decltype(n)::value == 0) {
                        // Keep the first ready MMA ahead of the refill burst.
                        __ppu_sched_bound();
                    }
#endif
                    if constexpr (SixVSlots) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                        if constexpr (decltype(m)::value == kRepeats - 1 && fragment + 6 < 16) {
                            // Both M repeats have read f. Refill only its now
                            // free slot with the next fragment six positions ahead.
                            if (fragment + 6 < 4 * valid_k_steps) {
                                __ppu_sched_bound();
                                load_pv_v_m32_ring_slot<fragment + 6>(copy_b, v_warp_units);
                            }
                        }
#endif
                    } else if constexpr (next < 4 && decltype(m)::value == 0) {
                        // The second repeat still consumes the original V.
                        if (next < valid_k_steps)
                            load_pv_v_m32_fragment(smem_tiled_copy_B, tCsB, copy_b,
                                                  v_warp_units, n, Int<next>{});
                    }
                });
            });
            if constexpr (!std::is_same_v<TailHook, decltype(nullptr)> && kRepeats == 1) {
                // Keep the bank retirement after the single M16 repeat.
                if (next == valid_k_steps) overlap_tail(_1{});
            }
        } else {
            cute::gemm(tiled_mma, tCrA(_, _, k), tCrB(_, _, k), acc);
        }
    });
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// fp8: QK gemm with the first kKeepA k-steps of A (Q) held resident in registers
// across the whole n_block loop.
template<int kKeepA, typename Tensor0, typename Tensor1,
         typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm_qstep_keep(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                            Tensor4 const& tCsB, TiledMma tiled_mma,
                            TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                            ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N

    // A k-steps [0, kKeepA) are preloaded once before the mainloop; stream only the tail.
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            if (i + 1 >= kKeepA) {
                cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1));
            }
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<int start_kidx_A, typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB, typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm_rss(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                            Tensor4 const& tCsB, TiledMma tiled_mma,
                            TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                            ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
    // CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N

    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < start_kidx_A - 1; ++i) {
        cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }

    #pragma unroll
    for (int i = start_kidx_A - 1; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1));
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
         typename TiledMma, typename TiledCopy, typename ThrCopy>
__forceinline__ __device__ void gemm_rs(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsB,
                               TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
                               ThrCopy smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Convert acc_layout from (MMA=4, MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, MMA_N))
template<typename Layout>
__forceinline__ __device__ auto convert_layout_acc_rowcol(Layout acc_layout) {
#ifdef USE_PPU
    // acc is ppu c layout, size0 is 8, MMA_N size is A100 MMA_N/2
    // static_assert(decltype(size<0>(acc_layout))::value == 8);
    static_assert(decltype(rank(acc_layout))::value == 3);
#if ACOMPUTE_VERSION == 10000
    auto l = logical_divide(acc_layout, Shape<_4>{}); //((2, 4), MMA_M, MMA_N)
    return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
#else
    auto l = logical_divide(acc_layout, Shape<_4>{}); //((4, 2), MMA_M, MMA_N)
    auto midl = logical_divide(l, Shape<Shape<_2>>{}); //(((2, 2), 2), MMA_M, MMA_N)
    return make_layout(
        make_layout(get<0, 0, 1>(midl), get<1>(midl)),
        make_layout(get<0, 0, 0>(midl), make_layout(get<0, 1>(midl), get<2>(midl)))
    );
#endif
#else
    static_assert(decltype(size<0>(acc_layout))::value == 4);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(acc_layout, Shape<_2>{});  // ((2, 2), MMA_M, MMA_N)
    return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
#endif
};

template<bool A_in_regs=false, bool B_in_regs=false, typename Tensor0, typename Tensor1,
         typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm_pv_offset(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                            Tensor4 const& tCsB, TiledMma tiled_mma,
                            TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                            ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, int remain_k_offset) {

    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (cute::get<0>(tCsB(_, _, i).data().coord_) >= remain_k_offset) { // coord_h >= remain_k_offset
            break;
        }
        if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i), tCrA_copy_view(_, _, i)); }
        if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i), tCrB_copy_view(_, _, i)); }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Convert acc_layout from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
// if using m16n8k16, or to (4, MMA_M, MMA_N) if using m16n8k8.
template<typename MMA_traits, typename Layout>
__forceinline__ __device__ auto convert_layout_acc_Aregs(Layout acc_layout) {
#if ACOMPUTE_VERSION == 10500
    return acc_layout;
#else
    using X = Underscore;
    static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
    // static_assert(decltype(size<1, 0>(rowcol_layout))::value == 2);
    constexpr int mma_shape_K = get<2>(typename MMA_traits::Shape_MNK{});
    static_assert(mma_shape_K == 8 || mma_shape_K == 16);
    // constexpr int MMA_N_divisor = mma_shape_K == 8 ? 1 : 2;
    constexpr int MMA_N_divisor = 1;
    auto l = logical_divide(acc_layout, Shape<X, Shape<X, Int<MMA_N_divisor>>>{});  // ((2, MMA_M), (2, (2, MMA_N / 2)))

    return make_layout(make_layout(get<1, 0>(l), get<0, 0>(l), get<1, 1, 0>(l)),
                       get<0, 1>(l),
                       get<1, 1, 1>(l));
#endif
};


////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename To_type, typename Engine, typename Layout>
__forceinline__ __device__ auto convert_type(Tensor<Engine, Layout> const &tensor) {
    using From_type = typename Engine::value_type;
    constexpr int numel = decltype(size(tensor))::value;
    cutlass::NumericArrayConverter<To_type, From_type, numel> convert_op;
    // HACK: this requires tensor to be "contiguous"
    auto frag = convert_op(*reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()));
    return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
}

////////////////////////////////////////////////////////////////////////////////////////////////////
#if defined USE_PPU
template <typename To_type, typename Engine, typename Layout>
inline __device__ auto convert_acc(Tensor<Engine, Layout> const &tensor) {
    using From_type = typename Engine::value_type;
    constexpr int numel = decltype(size(tensor))::value;
    NumericArrayConverterPPU<To_type, From_type, numel> convert_op;
    auto frag = convert_op(*reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()));
    return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
}
#endif


////////////////////////////////////////////////////////////////////////////////////////////////////
//PPU: shared memory not support init by zero, need clear if not align.
#ifdef USE_PPU
template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=true, bool Clear_OOB_K=true,
#else
template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=false, bool Clear_OOB_K=true,
#endif
          typename TiledCopy, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
__forceinline__ __device__ void copy(TiledCopy tiled_copy, Tensor<Engine0, Layout0> const &S,
                            Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
                            Tensor<Engine3, Layout3> const &predicate_K, const int max_MN=0) {

    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
// support AIU on PPU
#if USE_AIU
    if constexpr (is_mix_iterator<typename Engine0::iterator>::value) {
        const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
        if (warp_idx == 0) {
            if constexpr (!Is_even_MN) {
                tiled_copy.desc_.dim_h = max_MN;
            }

            cute::copy(tiled_copy, S, D);
        }
        return;
    }
#endif

    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));                     // MMA
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));                     // MMA_K
    // There's no case where !Clear_OOB_K && Clear_OOB_MN
    static_assert(!(Clear_OOB_MN && !Clear_OOB_K));


    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        if (Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(S); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    cute::copy(tiled_copy, S(_, m, k), D(_, m, k));
                } else if (Clear_OOB_K) {
                    cute::clear(D(_, m, k));
                }
            }
        } else if (Clear_OOB_MN) {
            cute::clear(D(_, m, _));
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// PV gemm with register-direct V load: acc (MMA, MMA_M, MMA_N) fp32 in pi_n
// order; tCrA/tCsA: pi_k-ordered P fragment / smem view; tCrB: V assembly
// destination; smem_k/stage: raw sK base + kv stage. Tail rows of a partial
// chunk read as V stay zfill zeros (bounded gmem copy never overwrites them)
// with exact-0 P entries, contributing exactly 0 to acc.
template<typename Kernel_traits, typename Tensor0, typename Tensor1, typename Tensor2,
         typename Tensor3, typename TiledMma, typename TiledCopyA, typename ThrCopyA>
CUTLASS_DEVICE void gemm_pv_fp8_vdirect(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB,
                                        Tensor3 const& tCsA, void *smem_k, int stage,
                                        TiledMma tiled_mma, TiledCopyA smem_tiled_copy_A,
                                        ThrCopyA smem_thr_copy_A) {
#if defined(USE_PPU) && ACOMPUTE_VERSION >= 10500
    // ISA/layout constants, not tunables: atom dims come from the atom's
    // Shape_MNK; V is read as bf16 pairs (2 fp8 per 16-bit lane); TSM cube =
    // 64 rows x 64 bf16 cols (the 128B swizzle row); a TSM_LD covers 16 rows.
    using AtomShape = typename Kernel_traits::MMA_Atom_Arch::Shape_MNK;
    constexpr int kAtomK = get<2>(AtomShape{});    // 32
    constexpr int kAtomN = get<1>(AtomShape{});    // 16
    constexpr int kPairN = 2;              // paired n-tiles share one TSM strip
    constexpr int kCubeH = 64;             // TSM cube rows
    constexpr int kCubeW = 64;             // TSM cube cols, in bf16 lanes
    constexpr int kCubeWFp8 = 2 * kCubeW;  // fp8 elems per cube col-block (128B)
    constexpr int kTsmRows = 16;           // rows per TSM_LD issue
    // kHeadDim is fp8-padded to a 128-byte multiple (e.g., 576->640, 512->512, 384->384):
    // a kCubeH-row band spans kVTilesPerRow cubes.
    constexpr int kVTilesPerRow = Kernel_traits::kHeadDim / kCubeWFp8;
    using TsmOp = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, kCubeH, kCubeW,
                                            true /*Swap*/, true /*Trans*/,
                                            (Kernel_traits::kBlockN / kCubeH) * kVTilesPerRow>;
    constexpr int MMA_K = Kernel_traits::kBlockN / kAtomK;
    constexpr int NW_N  = Kernel_traits::kNWarps / Kernel_traits::AtomLayoutP;  // warps along N
    constexpr int MMA_N = Kernel_traits::kHeadDimV / (kAtomN * NW_N);           // n-tiles per warp
    static_assert(decltype(size<2>(tCrA))::value == MMA_K, "tCrA MMA_K mismatch");
    static_assert(decltype(size<1>(tCrB))::value == MMA_N, "tCrB MMA_N mismatch");
    static_assert(decltype(size<2>(tCrB))::value == MMA_K, "tCrB MMA_K mismatch");
    static_assert(MMA_N % kPairN == 0, "paired N tile needs even MMA_N");
    // V-direct reads V as the leading kHeadDimV columns of the sK (K) stage.
    static_assert(Kernel_traits::kHeadDimV <= Kernel_traits::kHeadDim,
                  "fp8 V-direct requires V to be a prefix of K");

    Tensor tCrB32 = cute::recast<uint32_t>(tCrB);
    CUTE_STATIC_ASSERT_V(size<0>(tCrB32) == Int<4>{});
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);

    const int n_w = (threadIdx.x / 32) / Kernel_traits::AtomLayoutP;

    // Pair-blocked N tile: warp n_w owns n_it = 2t+h <-> atom
    // mn = 2*(n_w + NW_N*t) + h, so one TSM pair (the 32-byte strip
    // at j0 = 32*(n_w + NW_N*t)) feeds both h halves.
    #pragma unroll
    for (int mk = 0; mk < MMA_K; ++mk) {
        // A side: sP is stored in pi_k order, the plain TSM load is exact.
        cute::copy(smem_tiled_copy_A, tCsA(_, _, mk), tCrA_copy_view(_, _, mk));
        #pragma unroll
        for (int t = 0; t < MMA_N / kPairN; ++t) {
            const int kv0 = kAtomK * mk;
            const int j0 = kAtomN * kPairN * (n_w + NW_N * t);  // fp8 elems = bytes
            const int cube = (kv0 / kCubeH) * kVTilesPerRow + j0 / kCubeWFp8;
            const int wcoord = (j0 % kCubeWFp8) / 2;            // bytes -> bf16 lanes
            uint32_t rA[4], rB[4];
            TsmOp::copy(rA, smem_k, (kv0 % kCubeH),            wcoord, cube, stage);
            TsmOp::copy(rB, smem_k, (kv0 % kCubeH) + kTsmRows, wcoord, cube, stage);
            #pragma unroll
            for (int h = 0; h < kPairN; ++h) {
                const int n_it = kPairN * t + h;
                // Zero-shfl pi_k/pi_n B-fragment assembly: byte pairs
                // (2t, 2t+1) of rows (kv0+2q, kv0+2q+1 | +8 | +16)
                // -> slots (w0..w3, kq0..3). The 0x6420/0x7531 byte_perm
                // selectors extract even/odd byte lanes {0,2,4,6}/{1,3,5,7}.
                tCrB32(0, n_it, mk) = __byte_perm(rA[2 * h + 0], rA[2 * h + 1], 0x6420u);
                tCrB32(1, n_it, mk) = __byte_perm(rB[2 * h + 0], rB[2 * h + 1], 0x6420u);
                tCrB32(2, n_it, mk) = __byte_perm(rA[2 * h + 0], rA[2 * h + 1], 0x7531u);
                tCrB32(3, n_it, mk) = __byte_perm(rB[2 * h + 0], rB[2 * h + 1], 0x7531u);
                // Emit this n-tile's MMAs immediately so the B slot dies here.
                #pragma unroll
                for (int m = 0; m < size<1>(acc); ++m) {
                    cute::gemm(tiled_mma, tCrA(_, m, mk), tCrB(_, n_it, mk), acc(_, m, n_it));
                }
            }
        }
    }
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// fp8 V-direct epilogue helper: swap d1<->d4 and d3<->d6 (v0<->v2 within each
// v1 row pair) of the pi_n-ordered acc ((2,2,2), MMA_M, MMA_N) fp32, obtaining
// the EpiPerm order n = 4q+v0+2*v2 (see gemm_pv_fp8_vdirect). PPU1.5-only body;
// ppu_10's bf16-atom acc is ((4,2),...) and gets an empty stub, so the call
// site dispatches on QKV_FP8 alone.
template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8(Fragment &out) {
#if defined(USE_PPU) && ACOMPUTE_VERSION >= 10500
    static_assert(decltype(size<0, 0>(out))::value == 2);
    static_assert(decltype(size<0, 1>(out))::value == 2);
    static_assert(decltype(size<0, 2>(out))::value % 2 == 0);
    static_assert(decltype(stride<0, 0>(out))::value == 1);
    static_assert(sizeof(typename Fragment::value_type) == 4);
    Tensor frag = group_modes<1, 3>(out);  // ((2, 2, 2), (MMA_M, MMA_N))
    #pragma unroll
    for (int mi = 0; mi < size<1>(frag); ++mi) {
        #pragma unroll
        for (int j = 0; j < size<0, 1>(frag); ++j) {
            #pragma unroll
            for (int i = 0; i < size<0, 2>(frag) / 2; ++i) {
                auto tmp = frag(make_coord(_1{}, j, 2 * i), mi);
                frag(make_coord(_1{}, j, 2 * i), mi) = frag(make_coord(_0{}, j, 2 * i + 1), mi);
                frag(make_coord(_0{}, j, 2 * i + 1), mi) = tmp;
            }
        }
    }
#endif
}

template<typename Kernel_traits, bool Split, bool CrossCut = false, bool IsSparse = false, bool UniqueLseWriter = false, bool AbsoluteSplitIndex = false, typename AccO, typename Softmax>
__forceinline__ __device__ void store(const Flash_fwd_params &params, const int bidb, const int bidh, const int m_block, const int n_split_idx,
                                      __shared__ char* smem_,  AccO acc_o, Softmax softmax) {

    using Element = typename Kernel_traits::ElementOutputType;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;
    using GmemTiledCopyO = std::conditional_t<
        !Split,
        typename Kernel_traits::GmemTiledCopyO,
        typename Kernel_traits::GmemTiledCopyOaccum
    >;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kBlockKSmemV = Kernel_traits::kBlockKSmemV; // 64
    constexpr int MMA_ATOM_M = Kernel_traits::USE_MMA_M8 ? 8 : 16;
    constexpr int MMA_ATOM_K_M = Kernel_traits::USE_MMA_M8 ? 1 : 2;
    const int tidx = threadIdx.x;

    // Epilogue
    const int split_offset = AbsoluteSplitIndex ? 0 : __ldg(params.num_splits_ptr + bidb);

    // fp8 V-direct: permute acc_o into the EpiPerm order that TiledMmaStoreEpiO below
    // maps back to natural columns; row-wise lse/normalization is unaffected by it.
    if constexpr (Kernel_traits::QKV_FP8) { permute_output_fp8(acc_o); }

    Tensor lse = softmax.template normalize_softmax_lse</*Is_dropout=*/false, Split>(acc_o, params.scale_softmax);

    using ElementO = std::conditional_t<!Split, Element, typename Kernel_traits::ElementAccum>;
    Tensor sOaccum = make_tensor(make_smem_ptr(reinterpret_cast<ElementO *>(smem_)), typename Kernel_traits::SmemLayoutO{});
                                                                                                                             // Partition sO to match the accumulator partitioning
    using SmemTiledCopyO = std::conditional_t<
        !Split,
        typename Kernel_traits::SmemCopyAtomO,
        typename Kernel_traits::SmemCopyAtomOaccum
    >;

    using TiledMmaStore = std::conditional_t<
        Kernel_traits::QKV_FP8,
        typename Kernel_traits::TiledMmaStoreEpiO,
        typename Kernel_traits::TiledMma
    >;

    TiledMmaStore tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    auto smem_tiled_copy_Oaccum = make_tiled_copy_C(SmemTiledCopyO{}, tiled_mma);
    auto smem_thr_copy_Oaccum = smem_tiled_copy_Oaccum.get_thread_slice(tidx);
    Tensor rO = flash::convert_type<ElementO>(acc_o);
    Tensor taccOrOaccum = smem_thr_copy_Oaccum.retile_S(rO);        // ((Atom,AtomNum), MMA_M, MMA_N)
    Tensor taccOsOaccum = smem_thr_copy_Oaccum.partition_D(sOaccum);     // ((Atom,AtomNum),PIPE_M,PIPE_N)

    // sOaccum is larger than sQ, so we need to syncthreads here
    // TODO: allocate enough smem for sOaccum
    if constexpr (Split) { __syncthreads(); }
    /// move: reg -> tsm
    cute::copy(smem_tiled_copy_Oaccum, taccOrOaccum, taccOsOaccum);

    const int h_k_idx = m_block % cute::ceil_div(params.ngroups, kBlockM); // s_q = s_q_ori * h_q
    const int s_q_idx = m_block / cute::ceil_div(params.ngroups, kBlockM);
    const int row_base = IsSparse ? h_k_idx * kBlockM + s_q_idx * params.ngroups : m_block * kBlockM;
    const int seqlen_q_max = IsSparse ? params.ngroups - h_k_idx * kBlockM : params.seqlen_q - m_block * kBlockM;

    const index_t row_offset_o = bidb * params.o_batch_stride + bidh * params.o_head_stride + row_base * params.o_row_stride;
    const index_t row_offset_oaccum = Split && !IsSparse && Kernel_traits::CvtGemm0SwzlLd && kBlockM == 64
        ? (index_t(split_offset) + n_split_idx) * params.o_batch_stride + bidh * params.oaccum_head_stride + row_base * params.o_head_stride
        : (((index_t(split_offset) + n_split_idx) * params.h + bidh) * params.seqlen_q + row_base) * params.d_v;
    const index_t row_offset_lse = (bidb * params.h + bidh) * params.seqlen_q + row_base;
    const index_t row_offset_lseaccum = ((split_offset + n_split_idx) * params.h + bidh) * params.seqlen_q + row_base;

    Tensor gOaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementO *>(Split ? params.oaccum_ptr : params.o_ptr) + (Split ? row_offset_oaccum : row_offset_o)),
                                 Shape<Int<kBlockM>, Int<kHeadDimV>>{},
                                 make_stride(Split ? kHeadDimV : params.o_row_stride, _1{}));
    Tensor gLSEaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum *>(Split ? params.softmax_lseaccum_ptr : params.softmax_lse_ptr) + (Split ? row_offset_lseaccum : row_offset_lse)),
                                   Shape<Int<kBlockM>>{}, Stride<_1>{});
    //
    /// move: tsm -> reg -> glboal
    GmemTiledCopyO gmem_tiled_copy_Oaccum;
    auto gmem_thr_copy_Oaccum = gmem_tiled_copy_Oaccum.get_thread_slice(tidx);
    Tensor tOsOaccum = gmem_thr_copy_Oaccum.partition_S(sOaccum);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
    Tensor tOgOaccum = gmem_thr_copy_Oaccum.partition_D(gOaccum);

    __syncthreads();

    Tensor tOrOaccum = make_tensor<ElementO>(shape(tOgOaccum));
    /// tsm -> reg
    cute::copy(gmem_tiled_copy_Oaccum, tOsOaccum, tOrOaccum);

    Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDimV>>{});    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    Tensor taccOcO = thr_mma.partition_C(caccO);                           // (MMA,MMA_M,MMA_K)
    if constexpr (CrossCut) {
        const int warp_id = tidx / 32;
        // const int line_id = tidx % 32;
        // const int warp_id_m = (tidx / 32) % Kernel_traits::AtomLayoutQ;
        const int row_lse_base = warp_id % Kernel_traits::AtomLayoutQ * MMA_ATOM_M + (tidx % 32) / 4;
        const int warp_stride = MMA_ATOM_M * Kernel_traits::AtomLayoutQ;
        if (UniqueLseWriter ? (warp_id < Kernel_traits::AtomLayoutQ && tidx % 4 == 0)
                            : (warp_id < Kernel_traits::kNWarps0 &&
                               (!IsSparse || params.oaccum_ptr != nullptr ||
                                (warp_id < Kernel_traits::AtomLayoutQ && tidx % 4 == 0)))) {
            #pragma unroll
            for (int mi = 0; mi < size(lse); ++mi) {
                const int row = row_lse_base + (mi / MMA_ATOM_K_M) * warp_stride + (mi % MMA_ATOM_K_M) *8;
                if (row < seqlen_q_max) { gLSEaccum(row) = lse(mi); }
            }
        }

    } else {
#ifdef USE_PPU
#if ACOMPUTE_VERSION == 10000
        static_assert(decltype(size<0>(taccOcO))::value == 4 * MMA_ATOM_K_M);
        // Convert to ((2, 4), MMA_M, MMA_K) then take only the row indices.
        Tensor taccOcO_row = logical_divide(taccOcO, Shape<_4>{})(make_coord(0, _), _, 0);
#else
        Tensor taccOcO_row = taccOcO(make_coord(0, _, 0), _, 0);
#endif
#else
        static_assert(decltype(size<0>(taccOcO))::value == 4);
        // Convert to ((2, 2), MMA_M, MMA_K) then take only the row indices.
        Tensor taccOcO_row = logical_divide(taccOcO, Shape<_2>{})(make_coord(0, _), _, 0);
#endif
        // CUTE_STATIC_ASSERT_V(size(lse) == size(taccOcO_row));                     // MMA_M
        if (get<1>(taccOcO_row(0)) == 0) {
            #pragma unroll
            for (int mi = 0; mi < size(lse); ++mi) {
                const int row = get<0>(taccOcO_row(mi));
                if (row < seqlen_q_max) { gLSEaccum(row) = lse(mi); }
            }
        }
    }

    // Construct identity layout for sO
    Tensor cO = make_identity_tensor(make_shape(size<0>(sOaccum), size<1>(sOaccum)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    // Repeat the partitioning with identity layouts
    Tensor tOcO = gmem_thr_copy_Oaccum.partition_D(cO);                           // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgOaccum)));

    // Clear_OOB_K must be false since we don't want to write zeros to gmem
    flash::copy<false, true, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
        gmem_tiled_copy_Oaccum, tOrOaccum, tOgOaccum, tOcO, tOpO, Kernel_traits::QKV_FP8 ? min((int)kBlockM, seqlen_q_max) : seqlen_q_max
    );
}

template<typename Kernel_traits>
void printf_show_log(const void* kernel, Flash_fwd_params &params, const size_t smem_size,
                     bool is_causal, bool is_sparse = false, bool is_fp8 = false) {
    char *pEnv_params = std::getenv("show_log");
    int num_m_block;
    if (pEnv_params && isdigit(*pEnv_params)) {
        int value = std::stoi(std::string(pEnv_params));
        if (value > 0) {
            int ctas_per_sm;
            hggcError status_ = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
                &ctas_per_sm, kernel, Kernel_traits::kNThreads, smem_size);
            if (is_sparse) {
                num_m_block = (params.seqlen_q / params.ngroups) * cute::ceil_div(params.ngroups, Kernel_traits::kBlockM);
                printf("[run_flash_sparse_decode_fwd_]: FP8 KVCache:%d\n", is_fp8);
            } else {
                num_m_block = cute::ceil_div(params.seqlen_q, Kernel_traits::kBlockM);
                printf("[run_flash_splitkv_fwd_]:\n");
            }
            printf("smem_size = %d, CTAs per SM = %d, ", int(smem_size), ctas_per_sm);

            hggcFuncAttributes attr;
            hggcFuncGetAttributes(&attr, kernel);
            auto dprops = at::cuda::getCurrentDeviceProperties();
            int sm_count = dprops->multiProcessorCount == 64 ? 20 : dprops->multiProcessorCount;
            printf("HeadDim:%d, HeadDimV:%d\n",Kernel_traits::kHeadDim, Kernel_traits::kHeadDimV);
            printf("blockM:%d, blockN:%d, threads:%d, params.num_splits:%d, block_size:%d\n",
                    Kernel_traits::kBlockM, Kernel_traits::kBlockN, Kernel_traits::kNThreads, params.num_splits, params.page_block_size);
            printf("CrossCut:%d, USE_MMA_M8:%d, kStages:%d, kBlockNPagedPerAiuLoad:%d\n",
                    Kernel_traits::CrossCut, Kernel_traits::USE_MMA_M8, Kernel_traits::kStages, Kernel_traits::kBlockNPagedPerAiuLoad);
            printf("kNWarps:%d, AtomLayoutQ:%d, AtomLayoutP:%d, kNWarps0:%d\n",
                    Kernel_traits::kNWarps, Kernel_traits::AtomLayoutQ, Kernel_traits::AtomLayoutP, Kernel_traits::kNWarps0);
            printf("Is_Q_in_regs:%d, Share_Q_K_smem:%d\n", Kernel_traits::Is_Q_in_regs, Kernel_traits::Share_Q_K_smem);
            printf("seq[%d, %d], grid_n[%d, %d, %d]\n",
                    params.seqlen_q, params.seqlen_k, num_m_block, params.h, params.num_sm_parts);
            printf("verg:%d, stack:%d, sm:%d, occpuancy:%0.3f\n", int(attr.numRegs), int(attr.localSizeBytes), sm_count,
                    float(num_m_block * params.h * params.num_sm_parts) / float(sm_count * ctas_per_sm));
        }
    }

}

template<typename Kernel_traits>
void printf_prefill_show_log(const void* kernel, SparsePrefillParams &params, const size_t smem_size) {
    char *pEnv_params = std::getenv("show_log");
    int num_m_block;
    if (pEnv_params && isdigit(*pEnv_params)) {
        int value = std::stoi(std::string(pEnv_params));
        if (value > 0) {
            int ctas_per_sm;
            hggcError status_ = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
                &ctas_per_sm, kernel, Kernel_traits::kNThreads, smem_size);

            num_m_block = params.s_q * cute::ceil_div(params.h_q, Kernel_traits::kBlockM);
            printf("[run_flash_sparse_prefill_fwd_]:\n");
            printf("smem_size = %d, CTAs per SM = %d,", int(smem_size), ctas_per_sm);
            hggcFuncAttributes attr;
            hggcFuncGetAttributes(&attr, kernel);
            auto dprops = at::cuda::getCurrentDeviceProperties();
            int sm_count = dprops->multiProcessorCount == 64 ? 20 : dprops->multiProcessorCount;
            printf("HeadDim:%d, HeadDimV:%d, blockM:%d, blockN:%d\n",
                    Kernel_traits::kHeadDim, Kernel_traits::kHeadDimV, Kernel_traits::kBlockM, Kernel_traits::kBlockN);
            printf("kNThreads:%d, CrossCut:%d, USE_MMA_M8:%d, kStages:%d\n",
                    Kernel_traits::kNThreads, Kernel_traits::CrossCut, Kernel_traits::USE_MMA_M8, Kernel_traits::kStages);
            printf("kNWarps:%d, AtomLayoutQ:%d, AtomLayoutP:%d, kNWarps0:%d\n",
                    Kernel_traits::kNWarps, Kernel_traits::AtomLayoutQ, Kernel_traits::AtomLayoutP, Kernel_traits::kNWarps0);
            printf("Is_Q_in_regs:%d, Share_Q_K_smem:%d, seq[%d, %d], grid[%d]\n",
                    Kernel_traits::Is_Q_in_regs, Kernel_traits::Share_Q_K_smem, params.s_q, params.s_kv, num_m_block);
            printf("verg:%d, stack:%d, sm:%d, occpuancy:%0.3f\n",
                    int(attr.numRegs), int(attr.localSizeBytes), sm_count, float(num_m_block) / float(sm_count * ctas_per_sm));
        }
    }
}

template <bool Is_even_MN=true, typename TiledCopy, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void aiu_copy_gemm0swzlld(TiledCopy tiled_copy, Tensor<Engine0, Layout0> const &S,
                                Tensor<Engine1, Layout1> &D, const int max_MN = 0){
    CUTE_STATIC_ASSERT_V(size<2>(D) - size<2>(S) == Int<1>{});
    // warp_idx have been set!
    if constexpr (!Is_even_MN) {
        tiled_copy.desc_.dim_h = max_MN;
    }
    #pragma unroll
    for (int k = 0; k < size<2>(S); k++) {
        cute::copy(tiled_copy, S(_, _, k), D(_, _, k));
    }
    cute::copy(tiled_copy, S(_, _, size<2>(S) - 1), D(_, _, size<2>(S)));
}

// Zero-fill one contiguous paged KV chunk with 16B vector stores.
// cute::clear() on the AIU gmem-copy partition scalarizes to per-byte tsm.st.b8 for fp8.
template <typename Element, int kChunkElems, int kNThreads>
__forceinline__ __device__ void zfill_smem_chunk(Element *chunk_base, int tidx) {
    static_assert(kChunkElems * (int)sizeof(Element) % 16 == 0);
    // int4 vector stores require a 16B-aligned chunk base pointer.
    assert((reinterpret_cast<uintptr_t>(chunk_base) & 0xF) == 0);
    int4 *dst = reinterpret_cast<int4 *>(chunk_base);
    constexpr int kVecs = kChunkElems * (int)sizeof(Element) / 16;
    for (int zi = tidx; zi < kVecs; zi += kNThreads) {
        dst[zi] = make_int4(0, 0, 0, 0);
    }
}
}  // namespace flash
