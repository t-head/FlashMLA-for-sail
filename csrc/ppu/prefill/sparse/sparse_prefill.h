/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/memory.h>
#include <cutlass/cutlass.h>
#include <type_traits>
#include <cute/util/debug.hpp>

#include "params.h"
#include "kernel_traits.h"
#include "utils.h"
#include "kerutils/host/host.h"
#include "prefill/sparse/config.h"
#include "prefill/sparse/sparse_prefill_wg.cuh"
#include "kerutils/device/ppu/softmax.cuh"
#include "kerutils/device/ppu/mask.cuh"
#include "kerutils/device/ppu/dequant.cuh"

#ifndef DSA_SIM_AIU
#define DSA_SIM_AIU 1
#endif

namespace flash {

// Match the paired 16x64 cube mapping used by sparse prefill WG.
// Offsets are in BF16 elements. The optional RoPE tile stays at the end.
template <int Rows>
CUTE_HOST_DEVICE constexpr int paired_k_offset(int tile, int row, int col) {
    static_assert(Rows % 16 == 0);
    if (tile == 8) {
        return tile * Rows * 64 + row * 64 + col;
    }
    return (tile & ~1) * Rows * 64 + (row / 16) * (16 * 128) +
           (tile & 1) * (16 * 64) + (row % 16) * 64 + col;
}

template <int Rows, int Tile, int End, typename Element, typename Source>
__forceinline__ __device__ void copy_paired_k(
        Source const& source, Element* base, int tid, bool valid) {
    static_assert(Tile < End && End <= 9);
    using Vector = cute::uint128_t;
    auto word = cute::recast<Vector>(source(cute::_, cute::_, cute::Int<Tile>{}));
    CUTE_STATIC_ASSERT_V(cute::size(word) == cute::Int<1>{});
    const int row = tid / 8;
    const int col = ((tid % 8) ^ (row % 8)) * 8;
    auto* destination = reinterpret_cast<Vector*>(base + paired_k_offset<Rows>(Tile, row, col));
    cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<Vector>::copy(word[0], *destination, valid);
    if constexpr (Tile + 1 < End) {
        copy_paired_k<Rows, Tile + 1, End>(source, base, tid, valid);
    }
}

// One issuing warp copies one eight-row slice in each Q tile.
template <int Rows, int Tiles, typename Copy, typename Source, typename Destination>
__forceinline__ __device__ void copy_paired_q(
        Copy const& copy, Source const& source, Destination const& destination, int warp) {
    static_assert(Rows % 16 == 0 && (Tiles == 8 || Tiles == 9));
    CUTLASS_PRAGMA_UNROLL
    for (int tile = 0; tile < Tiles; ++tile) {
        auto target = destination(cute::_, warp, tile);
        if (tile < 8) {
            // Swap the middle two 1 KiB blocks of each pair in the Q view.
            const int offset = (tile & ~1) * Rows * 64 +
                               ((warp << 1) + (tile & 1)) * (8 * 64);
            target.data() = destination.data() + offset;
        }
        cute::copy(copy, source(cute::_, warp, tile), target);
    }
}

} // namespace flash

#if USE_AIU && DSA_SIM_AIU && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150

namespace flash {

template <typename Element>
struct PairedVLoad {
    CUTE_HOST_DEVICE static void copy(void* fragment, Element* base, int row, int col, int tile) {
        const int address = reinterpret_cast<uintptr_t>(base + paired_k_offset<64>(tile, row, col)) / 16;
        // The fragment is wholly inside one 16x64 K cube. Keep the legacy
        // transposed load so the PV accumulators preserve output columns.
        cute::PPU0015_TSM_LD_SWZL_IMPL<Element, true>()(
            reinterpret_cast<int*>(fragment), address, 1, 64, 0);
    }
};

} // namespace flash

namespace cute {

template <typename Element>
struct Copy_Traits<flash::PairedVLoad<Element>> {
    using Legacy = Copy_Traits<PPU_TSM_LD_SWZL<Element, 64, 64, true, true, 8>>;
    using ThrID = typename Legacy::ThrID;
    using SrcLayout = typename Legacy::SrcLayout;
    using DstLayout = typename Legacy::DstLayout;
    using RefLayout = typename Legacy::RefLayout;

    template <class TS, class SLayout, class TD, class DLayout>
    CUTE_HOST_DEVICE friend constexpr void copy_unpack(
            Copy_Traits const&, Tensor<TS, SLayout> const& src, Tensor<TD, DLayout>& dst) {
        auto const& coord = src.data().coord_;
        flash::PairedVLoad<Element>::copy(
            cute::raw_pointer_cast(dst.data()), src.data().ptr_.get(),
            get<0>(coord), get<1>(coord), get<2>(coord));
    }
};

} // namespace cute

namespace flash {

template <typename Element>
struct PairedTileCopies {
    using AiuCopyQ = cute::PPU_AIU_LOAD<cute::C<8 * 64 * 16>, Element, false, 8, 64>;
    using GmemQ = decltype(cute::make_tiled_copy(cute::Copy_Atom<AiuCopyQ, Element>{},
        cute::Layout<cute::Shape<cute::_1, cute::_1>>{},
        cute::Layout<cute::Shape<cute::_8, cute::_64>>{}));
    using SmemQ = cute::Copy_Atom<
        cute::PPU0015_TSM_LD_SWZL_CVT<Element, 16, 64, 64, 128, false, false, 1, true, 8>, Element>;
    using SmemK = cute::Copy_Atom<
        cute::PPU0015_TSM_LD_SWZL_CVT<Element, 16, 64, 64, 128, true, false, 1, true, 8>, Element>;
    using SmemV = cute::Copy_Atom<PairedVLoad<Element>, Element>;
};

} // namespace flash

#endif

using namespace cute;

namespace flash {

// Whole-warp arrivals are matched by the other role's sync. QK retains the
// original intra-role split-D and softmax barriers.
struct SparsePrefillQkPvBarriers {
    static constexpr int kRoleThreads = 256;
    static constexpr int kThreads = 2 * kRoleThreads;
    static constexpr int kPFirstReady = 0;
    static constexpr int kAReleased = 8;
    static constexpr int kPairDone = 12;
    static constexpr int kNormReady = 13;
    static constexpr int kQkOnly = 14;
    static constexpr int kPvOnly = 15;
    static __forceinline__ __device__ int p_ready(int tile) {
        return tile & 2 ? 11 : 3;
    }
};

// The host pass has no device architecture macro. Only the SM89 host
// dispatch selects the role-split trait, whose device implementation is PPU15.
template<typename Traits, typename = void>
struct SparsePrefillLaunchShape {
    static constexpr bool kSeparateQkPv = false;
    static constexpr bool kResidentHeadGroups = false;
    static constexpr bool kOneResidentHeadGroup = false;
    static constexpr int kThreads = Traits::kNThreads;
};

#if defined(USE_PPU) && (!defined(__HGGC_ARCH__) \
    || (__HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500))
template<typename Traits>
struct SparsePrefillLaunchShape<Traits, std::void_t<decltype(Traits::kSeparateQkPv)>> {
    static constexpr bool kSeparateQkPv = Traits::kSeparateQkPv;
    static constexpr bool kResidentHeadGroups = Traits::kResidentHeadGroups;
    static constexpr bool kOneResidentHeadGroup = Traits::kOneResidentHeadGroup;
    static constexpr int kThreads = (kSeparateQkPv || (kResidentHeadGroups && !kOneResidentHeadGroup))
        ? SparsePrefillQkPvBarriers::kThreads : Traits::kNThreads;
    static_assert(!(kSeparateQkPv && kResidentHeadGroups));
    static_assert(!kSeparateQkPv || Traits::kNThreads == SparsePrefillQkPvBarriers::kRoleThreads);
};
#endif

template<int Row, int Panel, typename Scores, typename Owned>
__device__ __forceinline__ void sparse_pair_publish_rows(const Scores& scores, Owned& owned, float4* exchange) {
    constexpr int PeerRow = 2 - Row;
    const uint32_t addr = cute::cast_smem_ptr_to_uint(exchange);
    const float4 peer = {scores(Int<PeerRow>{}, _0{}, Int<Panel>{}),
                         scores(Int<PeerRow + 1>{}, _0{}, Int<Panel>{}),
                         scores(Int<PeerRow + 4>{}, _0{}, Int<Panel>{}),
                         scores(Int<PeerRow + 5>{}, _0{}, Int<Panel>{})};
    cutlass::arch::shared_store<16>(addr, &peer);
    owned(_0{}, Int<Panel>{}) = scores(Int<Row>{}, _0{}, Int<Panel>{});
    owned(_1{}, Int<Panel>{}) = scores(Int<Row + 1>{}, _0{}, Int<Panel>{});
    owned(_2{}, Int<Panel>{}) = scores(Int<Row + 4>{}, _0{}, Int<Panel>{});
    owned(_3{}, Int<Panel>{}) = scores(Int<Row + 5>{}, _0{}, Int<Panel>{});
}

template<int Row, int Panel, typename Owned>
__device__ __forceinline__ void sparse_pair_merge_rows(
    Owned& owned, const float4* exchange) {
    const uint32_t addr = cute::cast_smem_ptr_to_uint(exchange);
    float4 peer;
    cutlass::arch::shared_load<16>(&peer, addr);
    const auto sum = [](float own, float other) {
        return Row == 0 ? own + other : other + own;
    };
    owned(_0{}, Int<Panel>{}) = sum(owned(_0{}, Int<Panel>{}), peer.x);
    owned(_1{}, Int<Panel>{}) = sum(owned(_1{}, Int<Panel>{}), peer.y);
    owned(_2{}, Int<Panel>{}) = sum(owned(_2{}, Int<Panel>{}), peer.z);
    owned(_3{}, Int<Panel>{}) = sum(owned(_3{}, Int<Panel>{}), peer.w);
}

template<int Panel, typename Owned>
__device__ __forceinline__ void sparse_pair_mask_rows(Owned& owned, uint32_t mask) {
    for_each(make_seq<4>{}, [&](auto col) {
        constexpr int bit = 8 * (decltype(col)::value / 2) + decltype(col)::value % 2;
        float& score = owned(col, Int<Panel>{});
        score = ((mask >> bit) & 1u) != 0 ? score : -INFINITY;
    });
}

template<typename Kernel_traits, bool HAVE_TOPK_LENGTH, bool Is_causal = false, bool CrossCut = true,
         bool SINGLE_KV = false, typename PrefillParams = SparsePrefillParams, bool PAIRED_QK = false>
__device__ __forceinline__ void flash_sparse_prefill_fwd(
    const PrefillParams& params, char* smem_) {
#include "prefill/sparse/sparse_prefill_std.cuh"
}

template<typename Kernel_traits, bool HAVE_TOPK_LENGTH, bool Is_causal = false, bool CrossCut = true,
         bool SINGLE_KV = false, typename PrefillParams = SparsePrefillParams,
         bool SplitHeadWi = false, bool PAIRED_QK = false>
__global__ void __launch_bounds__(SparsePrefillLaunchShape<Kernel_traits>::kThreads, 1, 1)
flash_sparse_prefill_fwd_kernel(__grid_constant__ const PrefillParams params) {
    // Preserve HGGC code generation for the WI and compatibility instances.
    if constexpr (SplitHeadWi) {
        extern __shared__ char smem[];
        flash_sparse_prefill_fwd<Kernel_traits, HAVE_TOPK_LENGTH, Is_causal, CrossCut,
                                 SINGLE_KV, PrefillParams, PAIRED_QK>(params, smem);
    } else {
        extern __shared__ char smem_[];
#include "prefill/sparse/sparse_prefill_std.cuh"
    }
}

} // namespace flash

#ifdef __HGGCCC__
#include <hggc_ad.h>
#endif

template<typename Kernel_traits, bool HAVE_TOPK_LENGTH, bool SINGLE_KV = false, bool PAIRED_QK = false>
void run_flash_sparse_prefill_fwd(SparsePrefillParams &params) {
    constexpr size_t smem_size = (SINGLE_KV
        ? std::max(Kernel_traits::kSmemQSize + Kernel_traits::kSmemKVSize / 2 +
                   Kernel_traits::kSmemCrossCut, Kernel_traits::OSmemSize)
        : Kernel_traits::kSmemSize) + Kernel_traits::kBlockN * 2 * sizeof(bool);
    const int num_m_block = params.s_q*cute::ceil_div(params.h_q, Kernel_traits::kBlockM);

    auto kernel = &flash::flash_sparse_prefill_fwd_kernel<
        Kernel_traits, HAVE_TOPK_LENGTH, false, true, SINGLE_KV,
        SparsePrefillParams, false /*SplitHeadWi*/, PAIRED_QK>;
    flash::printf_prefill_show_log<Kernel_traits>(reinterpret_cast<const void*>(kernel), params, smem_size);
    CHECK_CUDA(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
#ifdef __HGGCCC__
       //TODO
        const void *flash_func = reinterpret_cast<const void*>(kernel);
        HGfunction func = static_cast<HGfunction>(NULL);
        hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&func), flash_func);

        void* kernel_args[] = {&params};
        HGlaunchAttributeAD LaunchAttr = {HGAD_LAUNCH_ATTRIBUTE_IGNORE}; //HGAD_LAUNCH_ATTRIBUTE_SCHED_PREFERENCE
        HGlaunchConfigAD LaunchCfg = {num_m_block, 1, 1, Kernel_traits::kNThreads, 1, 1, smem_size, params.stream, &LaunchAttr, 0};
        CUDA_DRIVER_CHECK(hgLaunchKernelExAD(&LaunchCfg, func, kernel_args, nullptr));
#else
        kernel<<<dim3(num_m_block, 1, 1), Kernel_traits::kNThreads, smem_size, params.stream>>>(params);
#endif
    CHECK_CUDA_KERNEL_LAUNCH();
}

namespace flashmla::dsa::hs64 {

// Implemented alongside decode to share the M64N64 attention pipeline.
template<int HeadDim, int Arch>
void run_flash_sparse_prefill_fwd_hs64(SparsePrefillParams &params);

} // namespace flashmla::dsa::hs64

namespace flashmla::sparse_prefill::wipc {

template<int HeadDim>
bool try_run_flash_sparse_prefill_fwd_wipc(SparsePrefillParams &params);

} // namespace flashmla::sparse_prefill::wipc

template<typename T>
void run_sparse_prefill_fwd_dispatch(SparsePrefillParams& params) {
    // constexpr int B_H = 64; // kBlockM
    constexpr int B_TOPK = 64;    // kBlockM
    // constexpr int NUM_THREADS = 128*4; // 16*32
    // static constexpr float MAX_INIT_VAL = -1e30;    // We use this number as the initial value for mi (max logits)

    FLASH_ASSERT(params.h_kv == 1);
    if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
        if (params.h_q == 8 && params.h_kv == 1 &&
            params.d_qk == 512 && params.d_v == 512 &&
            params.topk > 0 && params.topk % 64 == 0) {
            const auto *props = at::cuda::getCurrentDeviceProperties();
            if (props->major == 8 && props->minor == 9) {
                using H8Traits = Flash_fwd_kernel_traits<
                    512, 16, 32, 8, false, false, T, 512, true, false,
                    1, 1, 32, 2, 2>;
                DISPATCH_BOOLEAN_FLAG(params.topk_length != nullptr, HAVE_TOPK_LENGTH, [&]() {
                    run_flash_sparse_prefill_fwd<H8Traits, HAVE_TOPK_LENGTH>(params);
                });
                return;
            }
        }
    }
    if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
        const bool partial_v32 = flashmla::sparse_prefill::wipc::use_v32_partial_wipc(
            params.d_qk, params.h_q, params.topk, params.attn_sink != nullptr,
            params.topk_length != nullptr);
        if (is_sm89_or_newer() && (partial_v32 || (params.h_q >= 64 && params.h_q % 64 == 0)) &&
            params.h_kv == 1 && params.d_v == 512 &&
            (params.d_qk == 512 || params.d_qk == 576)) {
            bool launched = false;
            DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
                launched = flashmla::sparse_prefill::wipc::try_run_flash_sparse_prefill_fwd_wipc<HEAD_DIM_QK>(params);
            });
            if (launched) return;
        }
    }

    // D576 H16/H32 use the standard N64 loop below, which guards each
    // prefetch separately. It also handles an odd number of tiles when
    // WIPC declines the launch (e.g. a KV span requiring 64-bit offsets).
    const bool single_tile_ok = std::is_same_v<T, cutlass::bfloat16_t> &&
        params.d_qk == 576 && params.d_v == 512 &&
        flashmla::sparse_prefill::wipc::is_v32_swa_head_count(params.h_q);
    const int alignment = single_tile_ok ? B_TOPK : 2 * B_TOPK;
    TORCH_CHECK(params.topk > 0 && params.topk % alignment == 0,
                "Sparse prefill fallback requires a positive topk divisible by ", alignment);
    // FLASH_ASSERT(params.h_q % B_H == 0);

    // The double-warpgroup pipeline amortizes its setup on long topk;
    // retain the standard prefill kernel for short sparse rows.
    const bool use_hs64 = params.h_q % 128 == 64 && params.h_kv == 1 &&
        params.topk >= 512;
    // Query device properties only for the eligible short-query WI domain.
    bool short_query_wi = std::is_same_v<T, cutlass::bfloat16_t> &&
        params.d_qk == 512 && params.d_v == 512 &&
        params.h_q == 128 && params.h_kv == 1 &&
        (params.topk == 1152 || params.topk == 8320) && params.topk_length != nullptr &&
        params.s_q < 256 && params.s_kv >= params.topk;
    if (short_query_wi) {
        const auto *props = at::cuda::getCurrentDeviceProperties();
        short_query_wi = props->major == 8 && props->minor == 9 &&
            params.s_q >= 6 * props->multiProcessorCount;
    }
    const bool warp_interleave = (((params.s_q % 128 == 0) || (params.s_q > 256)) &&
        params.h_q == 128 && params.s_kv >= params.topk) || short_query_wi;

    if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
        if (use_hs64) {
            DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
                if (is_sm89_or_newer()) {
                    flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<HEAD_DIM_QK, 89>(params);
                } else {
                    flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<HEAD_DIM_QK, 80>(params);
                }
            });
            return;
        }
    }

    if (warp_interleave) {
        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            if (!is_sm89_or_newer()) {
                run_flash_sparse_prefill_fwd_wg<cutlass::bfloat16_t, 80, HEAD_DIM_QK>(params);
            } else {
                if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
                    if (params.topk == 128 && params.topk_length != nullptr) {
                        using ShortTraits = Flash_fwd_kernel_traits<
                            HEAD_DIM_QK, 64, 32, 8, false, false, T, 512, true, false,
                            4, 1, 32, 2, 8>;
                        run_flash_sparse_prefill_fwd<ShortTraits, true, true>(params);
                        return;
                    }
                }
                run_flash_sparse_prefill_fwd_wg<cutlass::bfloat16_t, 89, HEAD_DIM_QK>(params);
            }
        });
        return;
    }

    constexpr bool USE_MMA_M8 = 0;
    constexpr static int kBlockN = 64;
    SEQLENG_SWITCH_ALIGN(params.h_q, [&] {
        // constexpr static int kBlockM = 64;
        constexpr int AtomLayoutQ = kBlockM / 16;
        constexpr int AtomLayoutP = 1;
        constexpr int kNwarps = 16;
        constexpr bool Is_Q_in_regs = 0; //(kBlockM == 16) ? 1 : 0;

        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            DISPATCH_BOOLEAN_FLAG(params.topk_length != nullptr, HAVE_TOPK_LENGTH, [&]() {
                // Small query batches retain full QK parallelism to minimize latency.
                DISPATCH_BOOLEAN_FLAG(params.s_q >= 32, REDUCE_QK_WARPS, [&]() {
                    constexpr bool reduce_qk_warps = REDUCE_QK_WARPS && kBlockM == 64 &&
                        std::is_same_v<T, cutlass::bfloat16_t>;
                    if constexpr (HAVE_TOPK_LENGTH && reduce_qk_warps && HEAD_DIM_QK == 512) {
                        if (params.h_q == 64 && params.topk == 128) {
                            const auto *props = at::cuda::getCurrentDeviceProperties();
                            constexpr int kMinCtaWaves = 8;
                            if ((props->major > 8 || (props->major == 8 && props->minor >= 9)) &&
                                params.s_q >= kMinCtaWaves * props->multiProcessorCount) {
                                using ShortTraits = Flash_fwd_kernel_traits<
                                    512, 64, 32, 8, false, false, T, 512, true, false, 4, 1, 32, 2, 8>;
                                run_flash_sparse_prefill_fwd<ShortTraits, true, true>(params);
                                return;
                            }
                        }
                    }
                    constexpr int kNwarps0 = AtomLayoutQ * (reduce_qk_warps ? 2 : kBlockN / 16);
                    using StdTraits = Flash_fwd_kernel_traits<
                        HEAD_DIM_QK/*Headdim*/, kBlockM, kBlockN, kNwarps,
                        Is_Q_in_regs/*Is_Q_in_regs*/, Is_Q_in_regs/*Share_Q_K_smem*/, T, 512/*Headdim_V*/,
                        1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP,
                        kBlockN/*kBlockNPagedPerAiuLoad*/, 2/*kStages*/, kNwarps0
                        >;
                    if constexpr (reduce_qk_warps) {
                        const auto *props = at::cuda::getCurrentDeviceProperties();
                        if (props->major == 8 && props->minor == 9) {
                            // use PAIRED_QK to avoid group conflicts of QK mma.
                            run_flash_sparse_prefill_fwd<StdTraits, HAVE_TOPK_LENGTH,
                                false /*SINGLE_KV*/, true /*PAIRED_QK*/>(params);
                            return;
                        }
                    }
                    run_flash_sparse_prefill_fwd<StdTraits, HAVE_TOPK_LENGTH>(params);
                });
            });
        });
    });
}
