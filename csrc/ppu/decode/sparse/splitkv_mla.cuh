/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include "splitkv_mla.h"

#include <cute/tensor.hpp>
#include <cute/util/debug.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <type_traits>

#include <c10/cuda/CUDAException.h>

#include "kernel_traits.h"
#include "kerutils/common/static_switch.h"
#include "kerutils/device/ppu/softmax.cuh"
#include "kerutils/device/ppu/mask.cuh"
#include "kerutils/device/ppu/dequant.cuh"
#include "utils.h"
#include "ppuxx/decode/combine/combine.cuh"
#include "decode/sparse/sparse_decode_wg.h"
#include "decode/sparse/v32_compact.cuh"
#include "kerutils/host/host.h"

#include <hggc_ad.h>
#define DSA_SIM_AIU 1

namespace flash {
using namespace cute;

template<typename P, typename = void>
struct is_fused_splitkv : std::false_type {};
template<typename P>
struct is_fused_splitkv<P, std::void_t<decltype(P::kFusedSplitKV)>>
    : std::bool_constant<P::kFusedSplitKV> {};
template<typename P, typename = void>
struct is_fused_splitkv_norm : std::false_type {};
template<typename P>
struct is_fused_splitkv_norm<P, std::void_t<decltype(P::kEnableNorm)>>
    : std::bool_constant<is_fused_splitkv<P>::value && P::kEnableNorm> {};

template<typename KT, typename = void>
inline constexpr bool kNativeWideDequant = false;
template<typename KT>
inline constexpr bool kNativeWideDequant<KT, std::void_t<decltype(KT::kNativeWideDequant)>> =
    KT::kNativeWideDequant;

template<typename Kernel_traits, bool IsV41FP8, bool IsExtraFP4, bool CheckKvCapacity = false,
         bool AbsoluteSplitIndex = false, bool FloatKV = kDefaultV41FloatKv,
         bool V32Extra = false, bool RefinePV = false, typename Params>
__forceinline__ __device__ void compute_attn_fp8_sparse_splitkv(
    const Params &params, const int batch_id, const int bidh, const int m_block,
    const int n_split_idx, const int n_block_min, int n_block_max, const bool NoSplit,
    const int ori_klen, const int ori_block_max, const int ext_klen) {

    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps0 = Kernel_traits::kNWarps0;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    constexpr int AtomLayoutQ = Kernel_traits::AtomLayoutQ;
    constexpr int AtomLayoutP = Kernel_traits::AtomLayoutP;
    constexpr bool USE_MMA_M8 = Kernel_traits::USE_MMA_M8;
    constexpr int MMA_ATOM_M = USE_MMA_M8 ? 8 : 16;

    // Shared memory.
    extern __shared__ char smem_[];

    // The thread index.
    const int tidx = threadIdx.x;
    const int h_k_idx = m_block % cute::ceil_div(params.ngroups, kBlockM); // s_q = s_q_ori * h_q
    const int s_q_idx = m_block / cute::ceil_div(params.ngroups, kBlockM);
    const int row_base = h_k_idx * kBlockM + s_q_idx * params.ngroups;
    const int warp_idx = cutlass::canonical_warp_idx_sync();

    if (row_base >= params.seqlen_q) return;

    constexpr bool kFusedSplitKV = is_fused_splitkv<Params>::value;
    constexpr bool kFusedSplitKVNorm = is_fused_splitkv_norm<Params>::value;
    constexpr bool kV32FP8 = kHeadDim == 576 && FloatKV;
    constexpr bool kCompact = kV32FP8 && RefinePV;
    // A nonpositive scale can reverse the maximum or invalidate the -inf
    // mask. Apply it to the logits first and use unit scale thereafter.
    const bool prescale = !kCompact && kV32FP8 && params.scale_softmax <= 0.f;
    const float score_scale = prescale ? 1.f : params.scale_softmax;
    const float score_scale_log2 = prescale ? float(M_LOG2E) : params.scale_softmax_log2;
    constexpr bool RegisterFP4 = IsExtraFP4 && (kBlockM <= 32 || kFusedSplitKV);
    using KVCacheGmemFP4 = KVCacheG2SFP4<kBlockN, Kernel_traits::kNThreads, RegisterFP4, kFusedSplitKV>;
    uint32_t* fp4_lut = nullptr;
    if constexpr (IsExtraFP4 && !RegisterFP4) {
        fp4_lut = reinterpret_cast<uint32_t*>(
            smem_ + Kernel_traits::kSmemSizeAccum + kBlockN * 2 * sizeof(int));
        for (int i = tidx; i < KVCacheGmemFP4::kLutEntries; i += Kernel_traits::kNThreads) {
            fp4_lut[i] = fp4_pair_to_bf16x2_bits<FloatKV>(uint8_t(i / KVCacheGmemFP4::kLutReplicas));
        }
        __syncthreads();
    }

    using KVCacheGmem = KVCacheG2SFP8<kBlockN, Kernel_traits::kNThreads, kHeadDim, IsV41FP8>;

    using ElementKVCache = typename KVCacheGmem::ElementKVCache;
    using SmemLayoutKNoAiu = typename KVCacheGmem::SmemLayoutK;
    using SmemLayoutVtransposedNoAiu = typename KVCacheGmem::SmemLayoutVtransposed;
    using FragScale = typename KVCacheGmem::FragScale;

    ElementKVCache *gK_base = reinterpret_cast<ElementKVCache *>(params.k_ptr) +
        (bidh / params.h_h_k_ratio) * params.k_head_stride;
    ElementKVCache *gExK_base = reinterpret_cast<ElementKVCache *>(params.extra_k_ptr) +
        (bidh / params.h_h_k_ratio) * params.extra_k_head_stride;

    const int load_col_idx = tidx / 8; // + v * RowsPerGmem; // tidx/8,  0~64
    // One warps:[0 1 2 3], [5 6 7 8], ...., -> [0 16 32 48], [1 17 33 49]
    // col = col_x * 16 + col_y * 4 + col_z; -> col_in_indices = col_z * 16 + col_x * 4 + col_y;
    // (col_x, col_y, col_z) = (col_load / 16, (col_load % 16) / 4, col_load % 4)
    // -> (warp_idx/4 + v * RowsPerGmem/16, warp_idx%4, lane_idx/8)
    // convert to: col_in_indices = lane_idx/8 * 16 + warp_idx + v * RowsPerGmem/4
#if ACOMPUTE_VERSION ==10000
    const int lane_idx = tidx % 32;
    // const int col_in_indices = ((load_col_idx)% 8)*8 + (load_col_idx)/8;
    const int col_in_indices = (lane_idx / 8) * (kBlockN / 4) + warp_idx;
    // const int col_in_indices1 = (load_col_idx % 4) * 16 + (load_col_idx / 16) * 4 + (load_col_idx % 16) / 4;
    // const int col_in_indices = load_col_idx;
#else
    const int col_in_indices = load_col_idx; // + v * RowsPerGmem;
#endif
    index_t batch_stride = params.k_batch_stride;
    index_t row_stride = params.k_row_stride;
    int* __restrict__ gIndices = V32Extra && col_in_indices >= params.topk ? nullptr :
        params.indices_ptr + batch_id * params.indices_batch_stride + s_q_idx * params.indices_row_stride + col_in_indices;

    // extra info need only extra instance enabled.
    int extra_block_size = params.extra_page_block_size;
    index_t extra_batch_stride = params.extra_k_batch_stride;
    index_t extra_row_stride = params.extra_k_row_stride;
    int* __restrict__ gExIndices = V32Extra && col_in_indices >= params.extra_topk ? nullptr :
        params.extra_indices_ptr + batch_id * params.extra_indices_batch_stride + s_q_idx * params.extra_indices_row_stride + col_in_indices;

    // only supposed tile single column load.
    int* __restrict__ gIndices_ptr = gIndices;
    // FragScale tKrScale0, tKrScale1;
    FragScale tKrScale;
    int block_index = 0, rel_idx_in_block = 0;
    bool valid = true;
    int nxt_token_idx;
    int topk_len = ori_klen;
    int page_block_size = params.page_block_size;
    ElementKVCache* k_ptr = gK_base;
    int real_block = n_block_min;
    // V4 MTP can end either pool on a partial K64. The scheduler rounds
    // its work up to whole tiles, while the physical index rows stay short.
    constexpr bool kV4 = kHeadDim == 512 && !IsV41FP8;
    // V3.2 uses FP32 scales in both pools. Share the two-pool tile traversal
    // with V4, but keep the V3.2 dequantization format.
    constexpr bool kTwoPools = kHeadDim == 512 || V32Extra;
    constexpr bool kGuardIndex = kFusedSplitKV || kV4 || V32Extra;
    int idx_storage = kGuardIndex ? params.topk : 0;

    if constexpr (kTwoPools) {
        if (n_block_min >= ori_block_max) {
            gIndices_ptr = gExIndices;
            page_block_size = extra_block_size;
            topk_len = ext_klen;
            batch_stride = extra_batch_stride;
            row_stride = extra_row_stride;
            k_ptr = gExK_base;
            real_block = n_block_min - ori_block_max;
            if constexpr (kGuardIndex) { idx_storage = params.extra_topk; }
        }
    }

    // Skip masked tail tiles in this CTA's slice. Its original split ID and output contract
    // remain unchanged, including when every index in the slice is masked.
    constexpr bool kTrimTail = ACOMPUTE_VERSION >= 10500 && kHeadDim == 576 && FloatKV;
    int compact_count = 0;
    int* compact = reinterpret_cast<int*>(smem_ + Kernel_traits::kSmemSizeAccum) + 2 * kBlockN;
    if constexpr (kTrimTail && !kCompact) {
        const int begin = n_block_min * kBlockN;
        const int length = min(min(ori_klen, params.topk) - begin, (n_block_max - n_block_min) * kBlockN);
        // The scan only sees primary indices. Never truncate a split reaching the extra pool.
        if ((!V32Extra || n_block_max <= ori_block_max) && length > kBlockN && length <= kV32MaxIndices) {
            n_block_max = __builtin_ppu_to_uniform_b32(n_block_min + v32_live_tiles<Kernel_traits::kNThreads, kBlockN>(
                gIndices - col_in_indices + begin, length, compact, tidx));
        }
    }
    auto load_token = [&](const int block_idx) {
        if constexpr (kCompact) {
            nxt_token_idx = compact[block_idx * kBlockN + col_in_indices];
        } else if constexpr (kGuardIndex) {
            nxt_token_idx = block_idx * kBlockN + col_in_indices < idx_storage
                ? __ldg(gIndices_ptr + block_idx * kBlockN) : -1;
        } else {
            nxt_token_idx = __ldg(gIndices_ptr + block_idx * kBlockN);
        }
    };

    auto update_block = [&](const int block_idx, const bool extra_pool) {
        if constexpr (kCompact) {
            // Compaction already mapped logical indices to physical rows.
            valid = nxt_token_idx >= 0;
            batch_stride = 656;
            block_index = valid ? nxt_token_idx : 0;
            rel_idx_in_block = 0;
            return;
        }
        if constexpr (Kernel_traits::kPagePow2) {
            int kLog2 = __ffs(page_block_size) - 1;
            int kMask = page_block_size - 1;
            block_index      = nxt_token_idx >> kLog2;
            rel_idx_in_block = nxt_token_idx & kMask;
        } else {
            block_index      = nxt_token_idx / page_block_size;
            rel_idx_in_block = nxt_token_idx - block_index * page_block_size;
        }
        valid = (nxt_token_idx >= 0)
            & ((col_in_indices + block_idx * kBlockN) < topk_len);
        if constexpr (!kFusedSplitKV && !CheckKvCapacity && kHeadDim == 576 && kBlockM == 64) {
            // Check the page already computed for this KV row. Match the
            // direct H64 path even when the index is positive and out of range.
            valid &= uint32_t(block_index) < uint32_t(params.num_blocks);
            block_index = valid ? block_index : 0;
            rel_idx_in_block = valid ? rel_idx_in_block : 0;
        } else if constexpr (kFusedSplitKV || CheckKvCapacity) {
            // A secondary view can share the primary base but span fewer pages.
            const bool use_extra = V32Extra ? extra_pool : k_ptr == gExK_base;
            const int64_t capacity = use_extra
                ? int64_t(params.extra_num_blocks) * params.extra_page_block_size
                : int64_t(params.num_blocks) * params.page_block_size;
            valid = valid && int64_t(nxt_token_idx) < capacity;
            if (!valid) {
                block_index = 0;
                rel_idx_in_block = 0;
            }
        }
    };

    auto load_scale = [&](FragScale& scale) {
        if constexpr (kHeadDim == 512) {
            if constexpr (IsExtraFP4) {
                if (k_ptr == gExK_base) {
                    scale(0) = int64_t(0);
                    scale(1) = int64_t(0);
                    return;
                }
            }
            fp8_e8m0* gK_scale;
            if constexpr (IsV41FP8) {
                gK_scale = reinterpret_cast<fp8_e8m0*>(k_ptr + block_index * batch_stride
                    + index_t(rel_idx_in_block) * KVCacheGmem::BytesPerToken + kHeadDim);
            } else {
                gK_scale = reinterpret_cast<fp8_e8m0*>(k_ptr + block_index * batch_stride
                    + page_block_size * KVCacheGmem::BytesPerToken + rel_idx_in_block * 8);
            }
            scale(0) = valid ? __ldg((int64_t*)gK_scale) : int64_t(0);
            if constexpr (IsV41FP8) {
                scale(1) = valid ? __ldg((int64_t*)gK_scale + 1) : int64_t(0);
            }
        } else {
            float4* gK_scale = (float4*)(k_ptr + block_index * batch_stride + rel_idx_in_block * row_stride + kHeadDimV);
            if (valid) {
                float4 val = __ldg(gK_scale);
                scale(0) = val.x;
                scale(1) = val.y;
                scale(2) = val.z;
                scale(3) = val.w;
            } else {
                #pragma unroll
                for (int k = 0; k < 4; k ++) {
                    scale(k) = float(0.f);
                }
            }
        }

    };

    if constexpr (!kCompact) load_token(real_block);

    // never has n_block_min >= n_block_max in tile scheduler mode
    assert(n_block_min < n_block_max);

    // We iterate over the blocks in reverse order. This is because the last block is the only one
    // that needs masking when we read K and V from global memory. Moreover, iterating in reverse
    // might save us 1 register (we just need n_block instead of both n_block and n_block_max).
    using QOffset = std::conditional_t<kCompact || (kV4 && !kFusedSplitKV), index_t, int>;
    const QOffset row_offset_q = batch_id * params.q_batch_stride + bidh * params.q_head_stride
        + row_base * params.q_row_stride;
    Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q_ptr) + row_offset_q),
                            Shape<Int<kBlockM>, Int<kHeadDim>>{},
                            make_stride(params.q_row_stride, _1{}));

    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)), typename Kernel_traits::SmemLayoutQ{});
    Tensor sK = make_tensor(sQ.data() + (Kernel_traits::Share_Q_K_smem ? 0 : size(sQ)), SmemLayoutKNoAiu{});
    Tensor sVt = make_tensor(sK.data(), SmemLayoutVtransposedNoAiu{});
    Tensor sVtNoSwizzle = make_tensor(sK.data(), typename Kernel_traits::SmemLayoutVtransposedNoSwizzle{});

    // double shared memory for k/v cache.
    Tensor sK_double = make_tensor(sK.data() + size(sK), SmemLayoutKNoAiu{});
    Tensor sP = make_tensor(sK_double.data() + size(sK_double), typename Kernel_traits::SmemLayoutP{});

    Tensor smem_row_scale = make_tensor(make_smem_ptr(reinterpret_cast<float *>((sP.data() + size(sP)).get())),
        Shape<Int<kBlockM>>{}, Stride<_1>{});
    Tensor smem_row_via_warp = make_tensor(smem_row_scale.data() + size(smem_row_scale),
        Shape<Int<kBlockM>, Int<kNWarps0/AtomLayoutQ>>{}, Stride<Int<kNWarps0/AtomLayoutQ>, _1>{});
    Tensor smem_valid_indices = make_tensor(make_smem_ptr(
        reinterpret_cast<int*>((smem_row_via_warp.data() + ((kNWarps0==AtomLayoutQ) ? 0: size(smem_row_via_warp))).get())),
        Shape<_2, Int<kBlockN>>{}, Stride<Int<kBlockN>, _1>{});

    typename Kernel_traits::GmemTiledCopyQ gmem_tiled_copy_Q;

    auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);

    Tensor tQgQ = gmem_thr_copy_Q.partition_S(make_mix_tensor_like(gQ));
    Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);

    typename Kernel_traits::TiledMmaS tiled_mma_s;
    auto thr_mma_s = tiled_mma_s.get_thread_slice(tidx);
    Tensor tSrQ  = thr_mma_s.partition_fragment_A(sQ);                           // (MMA,MMA_M,MMA_K)
    Tensor tSrK  = thr_mma_s.partition_fragment_B(sK);                           // (MMA,MMA_N,MMA_K)

    typename Kernel_traits::TiledMma tiled_mma_o;
    auto thr_mma_o = tiled_mma_o.get_thread_slice(tidx);
    Tensor tOrP  = thr_mma_o.partition_fragment_A(sP);                           // (MMA,MMA_M,MMA_N)
    Tensor tOrVt  = thr_mma_o.partition_fragment_B(sVtNoSwizzle);                // (MMA, MMA_K,MMA_N)

    // Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K
    Tensor acc_o = partition_fragment_C(tiled_mma_o, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K

    //
    // Copy Atom retiling
    //

#if USE_AIU
#if ACOMPUTE_VERSION == 10000
    gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, kBlockM, params.q_row_stride, kBlockM, Kernel_traits::kBlockKSmem, 0};
#else
    gmem_tiled_copy_Q.desc_.init(nullptr, kBlockM, params.d, params.q_row_stride);
#endif
    const int tid_thread_slice = warp_idx * 32;
#else
    const int tid_thread_slice = tidx;
#endif

    // auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    // auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    // Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomQ{}, tiled_mma_s);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tid_thread_slice);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ));

    // PREDICATES
    //
    // Construct identity layout for sQ and sK
    Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    // Repeat the partitioning with identity layouts
    Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    // Allocate predicate tensors for k
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));

    if constexpr (kFusedSplitKV) {
        Params::template load_q<Kernel_traits, IsExtraFP4>(params, batch_id, h_k_idx, smem_, tidx);
    } else {
        flash::copy<false, true>(gmem_tiled_copy_Q, tQgQ, tQsQ, tQcQ, tQpQ,
                    params.ngroups - h_k_idx * kBlockM);
    }

    if constexpr (Kernel_traits::Is_Q_in_regs) { cute::cp_async_fence(); }

    if constexpr (kCompact) {
        // Stage Q first to overlap its transfer with the scan.
        static_assert(Kernel_traits::kNThreads == 512 && kBlockN == 64 && !V32Extra);
        compact_count = v32_compact_indices(gIndices - col_in_indices, compact, tidx,
                                            uint32_t(params.num_blocks) * 64u);
        n_block_max = max(1, (compact_count + kBlockN - 1) / kBlockN);
        load_token(0);
    }

    if constexpr (Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<0>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
        __syncthreads();
    }

    auto smem_tiled_copy_S = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomS{}, tiled_mma_s);
    auto smem_thr_copy_S = smem_tiled_copy_S.get_thread_slice(tidx);
    Tensor tSsS = smem_thr_copy_S.partition_D(sP);

#if ACOMPUTE_VERSION == 10000
    auto smem_tiled_copy_P = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomP{}, tiled_mma_o);
    auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tidx);
    Tensor tOsP = smem_thr_copy_P.partition_S(sP);
#else
    auto smem_tiled_copy_P = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomP_TLS{}, tiled_mma_o);
    auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tid_thread_slice);
    Tensor tOsP = smem_thr_copy_P.partition_S(make_mix_tensor_like(sP));
#endif

#if ACOMPUTE_VERSION == 10000
    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtom{}, tiled_mma_s);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    auto tSsK = smem_thr_copy_K.partition_S(sK);

    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomTransposed{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    auto tOsVt = smem_thr_copy_V.partition_S(sVt);
#else
    auto smem_tiled_copy_K = make_tiled_copy_B(typename KVCacheGmem::SmemCopyAtomK{}, tiled_mma_s);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tid_thread_slice);
    auto tSsK = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));

    auto smem_tiled_copy_V = make_tiled_copy_B(typename KVCacheGmem::SmemCopyAtomV{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tid_thread_slice);
    auto tOsVt = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt));
#endif

    KVCacheGmem kvload_gmem(tidx);
    KVCacheGmemFP4 fp4load_gmem(tidx, fp4_lut);

    update_block(real_block, n_block_min >= ori_block_max);
    load_scale(tKrScale);

    if constexpr (IsExtraFP4) {
        if (n_block_min >= ori_block_max) {
            fp4load_gmem.load_g2s_async(reinterpret_cast<const uint8_t*>(gExK_base), sK,
                block_index, rel_idx_in_block, extra_batch_stride, valid);
        } else {
            kvload_gmem.template load_g2s_async(k_ptr, sK, block_index, rel_idx_in_block,
                batch_stride, row_stride, valid);
        }
    } else {
        kvload_gmem.template load_g2s_async(k_ptr, sK, block_index, rel_idx_in_block,
            batch_stride, row_stride, valid);
    }


    real_block = n_block_min + 1;
    if (real_block < n_block_max) {
        if constexpr (kTwoPools) {
            if (real_block >= ori_block_max) {
                gIndices_ptr = gExIndices;
                real_block = n_block_min + 1 - ori_block_max;
                topk_len = ext_klen;
                page_block_size = extra_block_size;
                if constexpr (kGuardIndex) { idx_storage = params.extra_topk; }

            }
        }
        load_token(real_block);
    }

    if (Kernel_traits::Is_Q_in_regs && !Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<1>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
    }

    clear(acc_o);
    if constexpr (!kCompact) smem_valid_indices(0, col_in_indices) = valid;

    constexpr bool ForceUseTsm = (kNWarps0 != kNWarps) || (AtomLayoutQ != AtomLayoutP);
    flash::SoftmaxBetweenWarps<USE_MMA_M8, kBlockM, AtomLayoutQ, AtomLayoutP, kNWarps0/AtomLayoutQ,
                               ForceUseTsm, kV4 && FloatKV && ACOMPUTE_VERSION >= 10500> softmax;

    Tensor acc_s = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
    Tensor tSrRowScale = make_tensor<float>(Int<kFusedSplitKVNorm ? decltype(size(acc_s))::value : 1>{});
    if constexpr (kFusedSplitKVNorm) {
        Params::template load_row_scale<Kernel_traits, IsExtraFP4>(tSrRowScale, thr_mma_s, smem_);
    }
    // update_block(n_block_min + 1);

    struct IsOrigBlock {};
    struct IsExtraBlock {};
    struct IsFirstBlock {};
    struct IsMidBlock {};
    struct IsLastBlock {};
    struct IsIsoBlock {};

    auto  process_one_block = [&](int block_idx, auto nxt_is_extra_block_t, auto block_type_t) {
        static constexpr bool NXT_IS_EXTRA_BLOCK = std::is_same_v<decltype(nxt_is_extra_block_t), IsExtraBlock>;
        static constexpr bool IS_FIRST_BLOCK = std::is_same_v<decltype(block_type_t), IsFirstBlock> || std::is_same_v<decltype(block_type_t), IsIsoBlock>;
        static constexpr bool IS_LAST_BLOCK = std::is_same_v<decltype(block_type_t), IsLastBlock> || std::is_same_v<decltype(block_type_t), IsIsoBlock>;

        clear(acc_s);
        int buf_idx = (block_idx - n_block_min) % 2;
        int nxt_buf_idx = buf_idx ^ 0x1;
        int blk_update_idx = real_block;

        FragScale scale_load;
        real_block++;

        if constexpr (kCompact) {
            flash::cp_async_wait<0>();
        } else if constexpr (!IS_LAST_BLOCK) {
            k_ptr = gK_base;
            if constexpr (NXT_IS_EXTRA_BLOCK) {
                k_ptr = gExK_base;
                batch_stride = extra_batch_stride;
                row_stride = extra_row_stride;
                gIndices_ptr = gExIndices;
                page_block_size = extra_block_size;
                topk_len = ext_klen;
                real_block = block_idx + 2 - ori_block_max;
                if constexpr (kGuardIndex) { idx_storage = params.extra_topk; }
            } else {
                if constexpr (kTwoPools) {
                    if ((block_idx + 2) >= ori_block_max) {
                        gIndices_ptr = gExIndices;
                        real_block = block_idx + 2 - ori_block_max;
                        if constexpr (kGuardIndex) { idx_storage = params.extra_topk; }
                    }
                }
            }

            update_block(blk_update_idx, NXT_IS_EXTRA_BLOCK);

            auto sK_load = make_tensor(sK.data() + nxt_buf_idx * size(sK), layout(sK));
            if constexpr (IsExtraFP4 && NXT_IS_EXTRA_BLOCK) {
                fp4load_gmem.load_g2s_async(reinterpret_cast<const uint8_t*>(gExK_base), sK_load,
                    block_index, rel_idx_in_block, extra_batch_stride, valid);
            } else {
                kvload_gmem.template load_g2s_async(k_ptr, sK_load, block_index,
                    rel_idx_in_block, batch_stride, row_stride, valid);
            }

            if (block_idx < n_block_max - 2) {
                load_token(real_block);
            }

            flash::cp_async_wait<1>();
        } else {
            flash::cp_async_wait<0>();
            __syncthreads();
        }

        auto sK_cvt = make_tensor(sK.data() + buf_idx * size(sK), layout(sK));
        if constexpr (RefinePV && kHeadDim == 512 && ACOMPUTE_VERSION >= 10500) {
            auto src = make_tensor(make_smem_ptr(reinterpret_cast<ElementKVCache*>(sK_cvt.data().get())),
                                   typename KVCacheGmem::SmemLayoutKNopeFP8{});
            auto packed = kvload_gmem.s2r_tile_copy_K_nope.get_thread_slice(tidx).partition_D(src);
            auto output = kvload_gmem.r2s_tile_copy_K_nope.get_thread_slice(tidx).partition_D(sK_cvt);
            // Read the whole FP8 row before expanding in place. Each warp owns four rows.
            constexpr int groups = KVCacheGmem::kHeadDimNope / 64;
            uint2 data[groups];
            #pragma unroll
            for (int j = groups - 1; j >= 0; --j) data[j] = recast<uint2>(packed(_, _, j))(0);
            __syncwarp();
            const uint64_t scales = static_cast<uint64_t>(tKrScale(0));
            #pragma unroll
            for (int j = groups - 1; j >= 0; --j) {
                // Preserve the UE8M0 subnormal and NaN encodings when broadcasting the scale.
                const uint32_t code = uint8_t(scales >> (8 * j));
                const uint32_t bits = (code << 7) | (((code + 1u) >> 8) * 0x7fu) | (((256u - code) >> 8) << 6);
                const auto scale = cutlass::platform::bit_cast<__ppu_bfloat162>(bits | (bits << 16));
                recast<uint4>(output(_, _, j))(0) =
                    flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(data[j], scale);
            }
        } else if constexpr (IsExtraFP4) {
            if (block_idx < ori_block_max) {
                kvload_gmem.template cvt_fp8_store<!IsExtraFP4 || RegisterFP4, FloatKV>(
                    sK_cvt, sK_cvt, tKrScale);
            } else {
                fp4load_gmem.template cvt_fp4_store<FloatKV && kFusedSplitKV && kBlockM == 64, FloatKV>(sK_cvt);
            }
        } else {
            kvload_gmem.template cvt_fp8_store<
                !IsExtraFP4 || RegisterFP4, FloatKV,
                kNativeWideDequant<Kernel_traits> ||
                    (ACOMPUTE_VERSION >= 10500 && kHeadDim == 576 && FloatKV)>(
                sK_cvt, sK_cvt, tKrScale);
        }
        __syncthreads();
        // All warps have now retired the previous PV reads from the other
        // bank. Fill that bank while computing QK, softmax and PV.
        if constexpr (kCompact && !IS_LAST_BLOCK) {
            update_block(blk_update_idx, false);
            auto next = make_tensor(sK.data() + nxt_buf_idx * size(sK), layout(sK));
            kvload_gmem.template load_g2s_async(k_ptr, next, block_index, rel_idx_in_block,
                                                batch_stride, row_stride, valid);
            if (block_idx < n_block_max - 2) load_token(real_block);
        }

#if ACOMPUTE_VERSION == 10000
        // Short rows are sensitive to cancellation after rounding P to BF16.
        // A single KV tile leaves the second buffer free for the rounding error.
        constexpr bool kShortPV = kFusedSplitKV && IsV41FP8 && FloatKV &&
            !IsExtraFP4 && !kFusedSplitKVNorm && kBlockM == 64 && kBlockN == 64 && IS_FIRST_BLOCK && IS_LAST_BLOCK;
        bool refine_pv = false;
        // Guard fused-only fields independently of the generic lambda's block type.
        if constexpr (kFusedSplitKV) {
            refine_pv = kShortPV && Params::per_token_scale &&
                        params.output_format == decltype(params.output_format)::FP8 &&
                        params.real_heads == 64 && params.extra_topk <= 0 && ori_klen >= 2 && ori_klen <= 4;
        }
        auto sP_low = make_tensor(sK_double.data(), sP.layout());
#else
        constexpr bool refine_pv = RefinePV;
        // Q's first K64 panel stays in registers. Reuse its storage for P - bf16(P).
        static_assert(!RefinePV || (Kernel_traits::Is_Q_in_regs && !Kernel_traits::Share_Q_K_smem &&
                                   Kernel_traits::KEEP_Q_NUM * 16 >= kBlockN));
        auto sP_low = make_tensor(sQ.data(), sP.layout());
#endif

        auto qk_softmax_fused = [&]() {
            auto tSsk_curr = make_tensor(tSsK.data() + buf_idx * size(sK), layout(tSsK));
            if constexpr (Kernel_traits::Is_Q_in_regs) {
                flash::gemm_rss<Kernel_traits::KEEP_Q_NUM>(
                        acc_s, tSrQ, tSrK, tSsQ, tSsk_curr, tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K,
                        smem_thr_copy_Q, smem_thr_copy_K
                );
            } else {
                flash::gemm<false>(
                        acc_s, tSrQ, tSrK, tSsQ, tSsk_curr, tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K,
                        smem_thr_copy_Q, smem_thr_copy_K
                );
            }

            // scale load n+1
            if constexpr (!IS_LAST_BLOCK & kBlockM >= 64) {
                load_scale(scale_load);
            }

            constexpr int MMA_N_S = kBlockN / decltype(typename Kernel_traits::TiledMmaS{}.template tile_size_mnk<1>())::value;
            const int warpN_idx = (warp_idx / AtomLayoutQ) * MMA_N_S;
            if constexpr (kFusedSplitKVNorm) {
                #pragma unroll
                for (int i = 0; i < size(acc_s); ++i) {
                    acc_s(i) *= tSrRowScale(i);
                }
            }
            if (prescale) {
                #pragma unroll
                for (int i = 0; i < size(acc_s); ++i) {
                    acc_s(i) *= params.scale_softmax;
                }
            }
            if constexpr (kCompact) {
                // Only the final tile can contain invalid entries. Use the
                // same K16 lane mapping as apply_indices_mask on PPU 1.5.
                if constexpr (IS_LAST_BLOCK) {
                    auto scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
                    const int left = compact_count - block_idx * kBlockN;
#pragma unroll
                    for (int j = 0; j < size<1>(scores); ++j) {
                        const int col = warpN_idx * 16 + 2 * (tidx & 3) + 8 * (j / 2) + (j % 2);
#pragma unroll
                        for (int i = 0; i < size<0>(scores); ++i)
                            if (col >= left) scores(i, j) = -INFINITY;
                    }
                }
            } else {
                flash::apply_indices_mask<kBlockN / 4>(acc_s, smem_valid_indices, warpN_idx, buf_idx);
            }

            if constexpr (IS_FIRST_BLOCK) {
                softmax.template softmax_rescale_per_warp</*Is_first=*/true,  /*Check_inf=*/true>(acc_s, smem_row_via_warp, smem_row_scale, score_scale_log2);
            } else {
                softmax.template softmax_rescale_per_warp</*Is_first=*/false, /*Check_inf=*/true>(acc_s, smem_row_via_warp, smem_row_scale, score_scale_log2);
            }

            Tensor rS = flash::convert_type<Element>(acc_s);
            Tensor tSaS = smem_thr_copy_S.retile_S(rS);     // ((Atom,AtomNum), MMA_N, MMA_N)
            cute::copy(smem_tiled_copy_S, tSaS, tSsS);
            if (refine_pv) {
                #pragma unroll
                for (int i = 0; i < size(acc_s); ++i) acc_s(i) -= float(rS(i));
                Tensor low = flash::convert_type<Element>(acc_s);
                auto dst = smem_thr_copy_S.partition_D(sP_low);
                cute::copy(smem_tiled_copy_S, smem_thr_copy_S.retile_S(low), dst);
            }
        };

        if (warp_idx < kNWarps0) {
            qk_softmax_fused();
        }

        __syncthreads();
        if constexpr (!IS_LAST_BLOCK & kBlockM < 64) {
            load_scale(scale_load);
        }
        if constexpr (!IS_FIRST_BLOCK) {
            softmax.template softmax_rescale_o(acc_o, smem_row_scale);
        }

        auto tOsVt_curr = make_tensor(tOsVt.data() + buf_idx * size(sK), layout(tOsVt));
        if constexpr (RefinePV) {
            auto src = smem_thr_copy_P.partition_S(make_mix_tensor_like(sP_low));
            auto p = smem_thr_copy_P.retile_D(tOrP);
            auto v = smem_thr_copy_V.retile_D(tOrVt);
            #pragma unroll
            for (int i = 0; i < size<2>(tOrP); ++i) {
                cute::copy(smem_tiled_copy_P, tOsP(_, _, i), p(_, _, i));
                cute::copy(smem_tiled_copy_V, tOsVt_curr(_, _, i), v(_, _, i));
                cute::gemm(tiled_mma_o, tOrP(_, _, i), tOrVt(_, _, i), acc_o);
                cute::copy(smem_tiled_copy_P, src(_, _, i), p(_, _, i));
                cute::gemm(tiled_mma_o, tOrP(_, _, i), tOrVt(_, _, i), acc_o);
            }
        } else {
            flash::gemm(acc_o, tOrP, tOrVt, tOsP, tOsVt_curr, tiled_mma_o, smem_tiled_copy_P, smem_tiled_copy_V,
                        smem_thr_copy_P, smem_thr_copy_V);
        }
#if ACOMPUTE_VERSION == 10000
        if constexpr (kShortPV) {
            if (refine_pv) {
                // SM80 maps keys 0..3 to rows 0, 4, 8, 12 of the first K fragment.
                // Reuse its V registers and the existing FP32 accumulator.
                auto src = smem_thr_copy_P.partition_S(sP_low);
                auto dst = smem_thr_copy_P.retile_D(tOrP);
                cute::copy(smem_tiled_copy_P, src(_, _, _0{}), dst(_, _, _0{}));
                cute::gemm(tiled_mma_o, tOrP(_, _, _0{}), tOrVt(_, _, _0{}), acc_o);
            }
        }
#endif

        if constexpr (!IS_LAST_BLOCK && !kCompact) {
            smem_valid_indices(nxt_buf_idx, col_in_indices) = valid;
        }

        if constexpr (!IS_LAST_BLOCK) {
            tKrScale = scale_load;
        }
        if constexpr (!kCompact || IS_LAST_BLOCK) __syncthreads();
    };


    if constexpr (kTwoPools) {
        if ((n_block_max - n_block_min) > 1) {
            if (n_block_min < ori_block_max - 1) {
                process_one_block(n_block_min, IsOrigBlock{}, IsFirstBlock{});
            } else {
                process_one_block(n_block_min, IsExtraBlock{}, IsFirstBlock{});
            }

            int cur_ori_max = std::min(n_block_max, ori_block_max);
            for (int i = n_block_min + 1; i < cur_ori_max - 1; ++i) {
                process_one_block(i, IsOrigBlock{}, IsMidBlock{});
            }
            int cur_ext_min = std::max(cur_ori_max - 1, n_block_min + 1);
            for (int i = cur_ext_min; i < n_block_max - 1; ++i) {
                process_one_block(i, IsExtraBlock{}, IsMidBlock{});
            }
            process_one_block(n_block_max - 1, IsExtraBlock{}, IsLastBlock{});
        } else {
            process_one_block(n_block_min, IsOrigBlock{}, IsIsoBlock{});
        }
    } else {
        if ((n_block_max - n_block_min) == 1) {
            process_one_block(n_block_min, IsOrigBlock{}, IsIsoBlock{});
        } else {
            process_one_block(n_block_min, IsOrigBlock{}, IsFirstBlock{});
            for (int i = n_block_min + 1; i < n_block_max - 1; ++i) {
                process_one_block(i, IsOrigBlock{}, IsMidBlock{});
            }
            process_one_block(n_block_max - 1, IsOrigBlock{}, IsLastBlock{});
        }
    }

    if (warp_idx < kNWarps0) {
        if (NoSplit) {
            softmax.template normalize_softmax_lse_per_warp<false, /*UseTbSync=*/false>(
                smem_row_via_warp, smem_row_scale, score_scale, kCompact ? nullptr : params.attn_sink_ptr,
                score_scale_log2, h_k_idx, (V32Extra || kBlockM == 16) ? params.ngroups : INT_MAX);
        } else {
            softmax.template normalize_softmax_lse_per_warp<true, /*UseTbSync=*/false>(
                smem_row_via_warp, smem_row_scale, score_scale);
            if constexpr (kV32FP8) {
                // Generic split-K uses -inf for both empty and NaN sums.
                // Keep NaNs distinct so the final LSE matches unsplit decode.
                #pragma unroll
                for (int i = 0; i < size(softmax.lse); ++i) {
                    const float sum = softmax.row_sum(i);
                    if (isnan(sum)) softmax.lse(i) = sum;
                }
            }
        }
    }
    __syncthreads();
    softmax.template softmax_rescale_o(acc_o, smem_row_scale);

    // Epilogue
    // Packed V3.2 uses the cross-cut Q layout on the legacy path too. The
    // N-warps and lanes in each quad share an LSE row, so elect one writer.
    constexpr bool kUniqueLseWriter = kFusedSplitKV || kHeadDim == 576;
    if (NoSplit) {
        if constexpr (kFusedSplitKV) {
            Params::template store_output<Kernel_traits>(params, batch_id, h_k_idx, smem_, acc_o, softmax);
        } else {
            flash::store<Kernel_traits, false, true, true, kUniqueLseWriter>(params, batch_id, bidh, m_block, n_split_idx, smem_, acc_o, softmax);
        }
    } else {
        flash::store<Kernel_traits, true, true, true, kUniqueLseWriter, AbsoluteSplitIndex>(params, batch_id, bidh, m_block, n_split_idx, smem_, acc_o, softmax);
    }
}

template<typename Kernel_traits, typename Params>
__forceinline__ __device__ void compute_attn_bf16_sparse_splitkv(
    const Params &params, const int batch_id, const int bidh, const int m_block,
    const int n_split_idx, const int n_block_min, int n_block_max, const bool NoSplit,
    const int ori_klen, const int ori_block_max, const int ext_klen, char *smem_) {
    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    constexpr int AtomLayoutQ = Kernel_traits::AtomLayoutQ;
    constexpr int AtomLayoutP = Kernel_traits::AtomLayoutP;
    constexpr bool USE_MMA_M8 = Kernel_traits::USE_MMA_M8;
    constexpr int MMA_ATOM_M = USE_MMA_M8 ? 8 : 16;

    // The thread index.
    const int tidx = threadIdx.x;
    const int lane_idx = tidx % 32;
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int h_k_idx = m_block % cute::ceil_div(params.ngroups, kBlockM); // s_q = s_q_ori * h_q
    const int s_q_idx = m_block / cute::ceil_div(params.ngroups, kBlockM);
    const int row_base = h_k_idx * kBlockM + s_q_idx * params.ngroups;

#if DSA_SIM_AIU
    using KVCacheGmem = KVCacheGmemBf16SimAIU<Element, kBlockN, Kernel_traits::kNThreads, kHeadDim, kHeadDimV>;
    using SmemLayoutKSim = typename KVCacheGmem::SmemLayoutKSim;
#else
    using KVCacheGmem = KVCacheGmemBf16<Element, kBlockN, Kernel_traits::kNThreads, kHeadDim, kHeadDimV>;
#endif
    using SmemLayoutKNoAiu = typename KVCacheGmem::SmemLayoutK;
    using GmemTiledCopyKNoAiu = typename KVCacheGmem::GmemTiledCopy;
    using SmemLayoutVtNoAiu = typename KVCacheGmem::SmemLayoutVtransposed;
    using SmemLayoutVtNoSwizzle = typename KVCacheGmem::SmemLayoutVtransposedNoSwizzle;
    constexpr int RowsPerGmem = Kernel_traits::kNThreads / KVCacheGmem::kGmemThreadsPerRow;
    static_assert(RowsPerGmem % 16 == 0 && kBlockN % RowsPerGmem == 0);
    // 4warps: 16; 8warps: 32; 16 warps: 64
    constexpr int indices_per_load = kBlockN / RowsPerGmem;
    // kBlockN64: 1; kBlockN32: 2; kBlockN16: 16

    if (row_base >= params.seqlen_q) return;
    // never has n_block_min >= n_block_max in tile scheduler mode
    assert(n_block_min < n_block_max);

    const int load_col_idx = tidx/8; // + v * RowsPerGmem; // tidx/8,  0~64
    // One warps:[0 1 2 3], [5 6 7 8], ...., -> [0 16 32 48], [1 17 33 49]
    // col = col_x * 16 + col_y * 4 + col_z; -> col_in_indices = col_z * 16 + col_x * 4 + col_y;
    // (col_x, col_y, col_z) = (col_load / 16, (col_load % 16) / 4, col_load % 4)
    // -> (warp_idx/4 + v * RowsPerGmem/16, warp_idx%4, lane_idx/8)
    // convert to: col_in_indices = lane_idx/8 * 16 + warp_idx + v * RowsPerGmem/4
#if ACOMPUTE_VERSION ==10000
    const int col_in_indices = (lane_idx/8) * 16 + warp_idx; // + v * RowsPerGmem/4
#else
    const int col_in_indices = load_col_idx; // + v * RowsPerGmem;
#endif
    int* gIndices_ptr = params.indices_ptr + batch_id * params.indices_batch_stride
                      + s_q_idx * params.indices_row_stride;
    int* gExIndices_ptr = params.extra_indices_ptr + batch_id * params.extra_indices_batch_stride
                      + s_q_idx * params.extra_indices_row_stride;
    int nxt_token_idx1[indices_per_load];

    auto token_idx_update = [&](int* indices_ptr, const int block_idx_load, const int topk_len){
        #pragma unroll
        for (int v = 0; v < indices_per_load; v++) {
            index_t row_offset_indices = block_idx_load * kBlockN + v * RowsPerGmem + load_col_idx;
            nxt_token_idx1[v] = row_offset_indices < topk_len ? __ldg(indices_ptr + row_offset_indices) : -1;
        }
    };

    if constexpr (kHeadDim == 512) {
        int real_block = n_block_min;
        int topk_len = ori_klen;
        int* working_gIndices = gIndices_ptr;
        if (n_block_min >= ori_block_max) {
            real_block = n_block_min - ori_block_max;
            topk_len = ext_klen;
            working_gIndices = gExIndices_ptr;
        }
        token_idx_update(working_gIndices, real_block, topk_len);
    } else {
        token_idx_update(gIndices_ptr, n_block_min, ori_klen);
    }

    // We iterate over the blocks in reverse order. This is because the last block is the only one
    // that needs masking when we read K and V from global memory. Moreover, iterating in reverse
    // might save us 1 register (we just need n_block instead of both n_block and n_block_max).
    const int row_offset_q = batch_id * params.q_batch_stride + bidh * params.q_head_stride + row_base * params.q_row_stride;
    // q = q.view({batch_size, seqlen_q_ori, 1, ngroups, head_size}).transpose(2, 3)
    //     .reshape({batch_size,      seqlen_q_ori * ngroups, 1,             head_size});
    //               q_batch_stride,  q_row_stride,           q_head_stride, 1

    Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q_ptr) + row_offset_q),
                            Shape<Int<kBlockM>, Int<kHeadDim>>{},
                            make_stride(params.q_row_stride, _1{}));

    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr)),
                            Shape<Int<kBlockN>, Int<kHeadDim>>{},
                            make_stride(params.k_row_stride, _1{}));

    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)), typename Kernel_traits::SmemLayoutQ{});
    Tensor sK = make_tensor(sQ.data() + (Kernel_traits::Share_Q_K_smem ? 0 : size(sQ)), SmemLayoutKNoAiu{});
#if DSA_SIM_AIU
    Tensor sKSim = make_tensor(sK.data(), SmemLayoutKSim{});
#endif
    Tensor sVt = make_tensor(sK.data(), SmemLayoutVtNoAiu{});
    Tensor sVtNoSwizzle = make_tensor(sK.data(), SmemLayoutVtNoSwizzle{});

    // double shared memory for k/v cache.
    Tensor sK_double = make_tensor(sK.data() + size(sK), SmemLayoutKNoAiu{});
#if DSA_SIM_AIU
    Tensor sKSim_double = make_tensor(sK_double.data(), SmemLayoutKSim{});
#endif
    Tensor sVt_double = make_tensor(sK_double.data(), SmemLayoutVtNoAiu{});

    Tensor sP = make_tensor(sK_double.data() + size(sK_double), typename Kernel_traits::SmemLayoutP{});

    Tensor smem_row_scale = make_tensor(make_smem_ptr(reinterpret_cast<float *>((sP.data() + size(sP)).get())),
        Shape<Int<kBlockM>>{}, Stride<_1>{});
    Tensor smem_row_via_warp = make_tensor(smem_row_scale.data() + size(smem_row_scale),
        Shape<Int<kBlockM>, Int<kNWarps/AtomLayoutQ>>{}, Stride<Int<kNWarps/AtomLayoutQ>, _1>{});
    Tensor smem_valid_indices = make_tensor(make_smem_ptr(
        reinterpret_cast<int*>((smem_row_via_warp.data() + ((kNWarps==AtomLayoutQ) ? 0: size(smem_row_via_warp))).get())),
        Shape<_2, Int<kBlockN>>{}, Stride<Int<kBlockN>, _1>{});

    typename Kernel_traits::GmemTiledCopyQ gmem_tiled_copy_Q;

    auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);

    Tensor tQgQ = gmem_thr_copy_Q.partition_S(make_mix_tensor_like(gQ));
    Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);

    typename Kernel_traits::TiledMmaS tiled_mma_s;
    auto thr_mma_s = tiled_mma_s.get_thread_slice(tidx);
    Tensor tSrQ  = thr_mma_s.partition_fragment_A(sQ);                           // (MMA,MMA_M,MMA_K)
    Tensor tSrK  = thr_mma_s.partition_fragment_B(sK);                           // (MMA,MMA_N,MMA_K)

    typename Kernel_traits::TiledMma tiled_mma_o;
    auto thr_mma_o = tiled_mma_o.get_thread_slice(tidx);
    Tensor tOrP  = thr_mma_o.partition_fragment_A(sP);                           // (MMA,MMA_M,MMA_N)
    Tensor tOrVt  = thr_mma_o.partition_fragment_B(sVtNoSwizzle);                // (MMA, MMA_K,MMA_N)

    Tensor acc_o = partition_fragment_C(tiled_mma_o, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K

    //
    // Copy Atom retiling
    //

#if USE_AIU
#if ACOMPUTE_VERSION == 10000
    gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, kBlockM, params.q_row_stride, kBlockM, Kernel_traits::kBlockKSmem, 0};
#else
    gmem_tiled_copy_Q.desc_.init(nullptr, kBlockM, params.d, params.q_row_stride);
#endif
    const int tid_thread_slice = warp_idx * 32;
#else
    const int tid_thread_slice = tidx;
#endif

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomQ{}, tiled_mma_s);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tid_thread_slice);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ));

    // PREDICATES
    //
    // Construct identity layout for sQ and sK
    Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    // Repeat the partitioning with identity layouts
    Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    // Allocate predicate tensors for k
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));

    flash::copy<false, true>(gmem_tiled_copy_Q, tQgQ, tQsQ, tQcQ, tQpQ,
                params.ngroups - h_k_idx * kBlockM);

    if (Kernel_traits::Is_Q_in_regs) { cute::cp_async_fence(); }

    if (Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<0>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
        __syncthreads();
    }

    auto smem_tiled_copy_S = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomS{}, tiled_mma_s);
    auto smem_thr_copy_S = smem_tiled_copy_S.get_thread_slice(tidx);
    Tensor tSsS = smem_thr_copy_S.partition_D(sP);

#if ACOMPUTE_VERSION == 10000
    auto smem_tiled_copy_P = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomP{}, tiled_mma_o);
    auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tidx);
    Tensor tOsP = smem_thr_copy_P.partition_S(sP);
#else
    auto smem_tiled_copy_P = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomP_TLS{}, tiled_mma_o);
    auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tid_thread_slice);
    Tensor tOsP = smem_thr_copy_P.partition_S(make_mix_tensor_like(sP));
#endif

    // KV not use AIU copy
#if DSA_SIM_AIU
    auto smem_tiled_copy_K = make_tiled_copy_B(typename KVCacheGmem::SmemCopyAtomK{}, tiled_mma_s);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(warp_idx * 32);
    auto tSsK = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));

    auto smem_tiled_copy_V = make_tiled_copy_B(typename KVCacheGmem::SmemCopyAtomV{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(warp_idx * 32);
    auto tOsVt = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt));
#else
    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtom{}, tiled_mma_s);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    auto tSsK = smem_thr_copy_K.partition_S(sK);

    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomTransposed{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    auto tOsVt = smem_thr_copy_V.partition_S(sVt);
#endif

    GmemTiledCopyKNoAiu gmem_tiled_copy_K;
#if DSA_SIM_AIU && (ACOMPUTE_VERSION ==10000)
    int cross_tid_h = (tidx & 0xFFFFFFF8) >> 3;
    int cross_tid_l = tidx & 0x7;
    int cross_bias = (cross_tid_l / 2 == 1) ? 2 : ((cross_tid_l / 2 == 2) ? 1 : cross_tid_l / 2);
    cross_tid_h = (cross_tid_h & 0xFFFFFFFC) | (((cross_tid_h & 0x3) + cross_bias) & 0x3);
    int sim_cross_tid = (cross_tid_h << 3) | cross_tid_l;
    auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(sim_cross_tid);
#else
    auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(tidx);
#endif
    Tensor tKgK = gmem_thr_copy_K.partition_S(gK);  // (KCPY, KCPY_N, KCPY_K)
#if DSA_SIM_AIU
    Tensor tKsK = gmem_thr_copy_K.partition_D(sKSim);
    Tensor tKsK_double = gmem_thr_copy_K.partition_D(sKSim_double);
#else
    Tensor tKsK = gmem_thr_copy_K.partition_D(sK);
    Tensor tKsK_double = gmem_thr_copy_K.partition_D(sK_double);
#endif

    Element *gK_base = reinterpret_cast<Element *>(params.k_ptr) +
        (bidh / params.h_h_k_ratio) * params.k_head_stride;
    Element *gExK_base = reinterpret_cast<Element *>(params.extra_k_ptr) +
        (bidh / params.h_h_k_ratio) * params.extra_k_head_stride;

    static_assert(indices_per_load == size<1>(tKgK));
    auto KV_load = [&](int buf_idx, Element* gK_ptr, int block_size, index_t batch_stride,
        index_t row_stride) {
        #pragma unroll
        for (int v = 0; v < indices_per_load; v++) {
            auto tKgK_current = tKgK(_, v, _);
            auto tKsK_buf = make_tensor(tKsK.data() + buf_idx * size(sK), layout(tKsK));
            auto tKsK_current = tKsK_buf(_, v, _);
            int token_index = nxt_token_idx1[v];
            bool is_token_valid = token_index >= 0;
            int block_index = token_index / block_size;
            int rel_idx_in_block = (token_index + block_size) % block_size;
            tKgK_current.data() = gK_ptr + (int64_t) block_index * batch_stride
                        + rel_idx_in_block * row_stride + (tidx % 8) * 8;
            gmem_tiled_copy_K.pred = is_token_valid;
            cute::copy(gmem_tiled_copy_K, tKgK_current, tKsK_current);
#if ACOMPUTE_VERSION ==10000
            smem_valid_indices(buf_idx, col_in_indices + v * RowsPerGmem / 4) = is_token_valid;
# else
            smem_valid_indices(buf_idx, col_in_indices + v * RowsPerGmem) = is_token_valid;
#endif
        }
        cute::cp_async_fence();
    };

    if constexpr (kHeadDim == 512) {
        Element* working_gK = gK_base;
        int block_size = params.page_block_size;
        index_t batch_stride = params.k_batch_stride;
        index_t row_stride = params.k_row_stride;
        if (n_block_min >= ori_block_max) {
            working_gK = gExK_base;
            block_size = params.extra_page_block_size;
            batch_stride = params.extra_k_batch_stride;
            row_stride = params.extra_k_row_stride;
        }
        KV_load(0, working_gK, block_size, batch_stride, row_stride);
        if ((n_block_min + 1) < std::min(n_block_max, ori_block_max)) {
            token_idx_update(gIndices_ptr, n_block_min + 1, ori_klen);
        } else if ((n_block_min + 1) < n_block_max) {
            token_idx_update(gExIndices_ptr, n_block_min + 1 - ori_block_max, ext_klen);
        }
    } else {
        KV_load(0, gK_base, params.page_block_size, params.k_batch_stride, params.k_row_stride);
        if (n_block_min < n_block_max - 1) {
            token_idx_update(gIndices_ptr, n_block_min + 1, ori_klen);
        }
    }

    if (Kernel_traits::Is_Q_in_regs && !Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<1>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        #pragma unroll
        for (int i = 0; i < Kernel_traits::KEEP_Q_NUM; ++i) {
            cute::copy(smem_tiled_copy_Q, tSsQ(_, _, i), tSrQ_copy_view(_, _, i));
        }
    }

    clear(acc_o);

    flash::SoftmaxBetweenWarps<USE_MMA_M8, kBlockM, AtomLayoutQ, AtomLayoutP, kNWarps/AtomLayoutQ, 1/*ForceUseTsm*/> softmax;

    struct IsOrigBlock {};
    struct IsExtraBlock {};
    struct IsMidBlock {};
    struct IsLastBlock {};

    auto process_one_block = [&](int block_idx, auto nxt_is_extra_block_t, auto block_type_t) {
        static constexpr bool NXT_IS_EXTRA_BLOCK = std::is_same_v<decltype(nxt_is_extra_block_t), IsExtraBlock>;
        static constexpr bool IS_LAST_BLOCK = std::is_same_v<decltype(block_type_t), IsLastBlock> ;

        Tensor acc_s = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
        clear(acc_s);
        int buf_idx = (block_idx - n_block_min) % 2;

        if constexpr (!IS_LAST_BLOCK) {
            __syncthreads();
            if constexpr (NXT_IS_EXTRA_BLOCK) {
                KV_load(buf_idx ^ 0x1, gExK_base, params.extra_page_block_size, params.extra_k_batch_stride, params.extra_k_row_stride);
            } else {
                KV_load(buf_idx ^ 0x1, gK_base, params.page_block_size, params.k_batch_stride, params.k_row_stride);
            }
            if constexpr (kHeadDim == 512) {
                if ((block_idx + 2) < std::min(n_block_max, ori_block_max)) {
                    token_idx_update(gIndices_ptr, block_idx + 2, ori_klen);
                } else if ((block_idx + 2) < n_block_max) {
                    token_idx_update(gExIndices_ptr, block_idx + 2 - ori_block_max, ext_klen);
                }
            } else {
                if ((block_idx + 2) < n_block_max) {
                    token_idx_update(gIndices_ptr, block_idx + 2, ori_klen);
                }
            }
            flash::cp_async_wait<1>();
        } else {
            flash::cp_async_wait<0>();
        }
        __syncthreads();

        auto tSsk_curr = make_tensor(tSsK.data() + buf_idx * size(sK), layout(tSsK));
        if constexpr (Kernel_traits::Is_Q_in_regs) {
            flash::gemm_rss<Kernel_traits::KEEP_Q_NUM>(
                acc_s, tSrQ, tSrK, tSsQ, tSsk_curr, tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K,
                smem_thr_copy_Q, smem_thr_copy_K);
        } else {
            flash::gemm<false>(
                acc_s, tSrQ, tSrK, tSsQ, tSsk_curr, tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K,
                smem_thr_copy_Q, smem_thr_copy_K
            );
        }

        constexpr int MMA_N_S = kBlockN / decltype(typename Kernel_traits::TiledMmaS{}.template tile_size_mnk<1>())::value;
        const int warpN_idx = (warp_idx / AtomLayoutQ) * MMA_N_S;
        flash::apply_indices_mask(acc_s, smem_valid_indices, warpN_idx, buf_idx);

        block_idx == n_block_min
            ? softmax.template softmax_rescale_per_warp</*Is_first=*/true,  /*Check_inf=*/true>(acc_s, smem_row_via_warp, smem_row_scale, params.scale_softmax_log2)
            : softmax.template softmax_rescale_per_warp</*Is_first=*/false, /*Check_inf=*/true>(acc_s, smem_row_via_warp, smem_row_scale, params.scale_softmax_log2);

        Tensor rS = flash::convert_type<Element>(acc_s);
        Tensor tSaS = smem_thr_copy_S.retile_S(rS);
        cute::copy(smem_tiled_copy_S, tSaS, tSsS);

        __syncthreads();
        if (block_idx > n_block_min) {
            softmax.template softmax_rescale_o(acc_o, smem_row_scale);
        }

        auto tOsVt_curr = make_tensor(tOsVt.data() + buf_idx * size(sK), layout(tOsVt));
        flash::gemm(acc_o, tOrP, tOrVt, tOsP, tOsVt_curr, tiled_mma_o, smem_tiled_copy_P, smem_tiled_copy_V,
            smem_thr_copy_P, smem_thr_copy_V);
    };

    if constexpr (kHeadDim == 512) {
        int cur_ori_max = std::min(n_block_max, ori_block_max);
        for (int i = n_block_min; i < cur_ori_max - 1; ++i) {
            process_one_block(i, IsOrigBlock{}, IsMidBlock{});
        }
        int cur_ext_min = std::max(cur_ori_max - 1, n_block_min);
        for (int i = cur_ext_min; i < n_block_max - 1; ++i) {
            process_one_block(i, IsExtraBlock{}, IsMidBlock{});
        }
        process_one_block(n_block_max - 1, IsExtraBlock{}, IsLastBlock{});
    } else {
        for (int i = n_block_min; i < n_block_max - 1; ++i) {
            process_one_block(i, IsOrigBlock{}, IsMidBlock{});
        }
        process_one_block(n_block_max - 1, IsOrigBlock{}, IsLastBlock{});
    }

    if (NoSplit) {
        softmax.template normalize_softmax_lse_per_warp<false>(smem_row_via_warp, smem_row_scale, params.scale_softmax, params.attn_sink_ptr, params.scale_softmax_log2, h_k_idx);
    } else {
        softmax.template normalize_softmax_lse_per_warp<true>(smem_row_via_warp, smem_row_scale, params.scale_softmax);
    }

    __syncthreads();

    softmax.template softmax_rescale_o(acc_o, smem_row_scale);

    // Epilogue
    if (NoSplit) {
        flash::store<Kernel_traits, false, true, true>(params, batch_id, bidh, m_block, n_split_idx, smem_, acc_o, softmax);
    } else {
        flash::store<Kernel_traits, true, true, true>(params, batch_id, bidh, m_block, n_split_idx, smem_, acc_o, softmax);
    }
}

template<typename Kernel_traits, bool IsFP8 = false, bool IsV41FP8 = false,
         bool IsExtraFP4 = false, int MetadataBlockN = Kernel_traits::kBlockN,
         bool FloatKV = kDefaultV41FloatKv, bool V32Extra = false, bool RefinePV = false>
__global__ void __launch_bounds__(Kernel_traits::kNThreads, 1, 1)
flash_sparse_decode_fwd_kernel(__grid_constant__ const Flash_fwd_params params) {
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    extern __shared__ char smem_[];
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    // Isolate metadata-128 address inference to preserve PPU1.0 legacy codegen.
    extern __shared__ char smem_metadata128_[];
    char *const bf16_smem = MetadataBlockN == 128 ? smem_metadata128_ : smem_;
#else
    char *const bf16_smem = smem_;
#endif
    const int m_block = blockIdx.x;
    const int bidh = blockIdx.y;
    const int partition_idx = blockIdx.z;

    static_assert(Kernel_traits::CrossCut);
    static_assert(!Kernel_traits::USE_MMA_M8);

    //extern __shared__ char shared_memory[];
    //auto &shared_storage = *reinterpret_cast<SharedStorage *>(shared_memory);

    // This specialization always owns one complete H64 query per CTA.
    if constexpr (IsFP8 && kHeadDim == 576 && RefinePV && ACOMPUTE_VERSION >= 10500) {
        static_assert(FloatKV && !V32Extra && kBlockN == 64);
        constexpr int tiles = kV32MaxIndices / kBlockN;
        compute_attn_fp8_sparse_splitkv<Kernel_traits, false, false, false, false, true, false, true>(
            params, partition_idx, bidh, m_block, 0, 0, tiles, true, kV32MaxIndices, tiles, 0);
        return;
    }

    // Direct V3.2 uses a fixed topk. V4 computes both pool lengths per request below.
    constexpr bool kCanDirect = IsFP8 && ((kHeadDim == 576 && FloatKV) || (kHeadDim == 512 && !IsV41FP8));
    const bool direct = kCanDirect && !params.tile_scheduler_metadata_ptr;
    int4 tile_scheduler_metadata{partition_idx, 0, partition_idx, params.topk};
    int begin_n_split_idx = 0;
    if (!direct) {
        const int *metadata = params.tile_scheduler_metadata_ptr + partition_idx * TileSchedulerMetaDataSize;
        tile_scheduler_metadata = __ldg(reinterpret_cast<const int4 *>(metadata));
        begin_n_split_idx = __ldg(metadata + 4);
    }
    const int begin_idx = tile_scheduler_metadata.x;
    const int begin_seqlen = tile_scheduler_metadata.y;
    const int end_idx = tile_scheduler_metadata.z;
    const int end_seqlen = tile_scheduler_metadata.w;
    if (begin_idx >= params.b) return;

    #pragma unroll 1
    for (int batch_id = begin_idx; batch_id <= end_idx; ++batch_id) {
        if constexpr (kHeadDim == 512 || V32Extra) {
            const int n_split_idx = batch_id == begin_idx ? begin_n_split_idx : 0;
            int seqlen_k = params.topk_len_ptr ? params.topk_len_ptr[batch_id] : params.topk;
            if (direct || V32Extra) seqlen_k = min(max(seqlen_k, 0), params.topk);
            int seqlen_kpad = std::max(seqlen_k, 1);
            // int seqlen_kpad = seqlen_k;

            int extra_seqlen_k = 0;
            // Match metadata: an empty extra index array adds no padding.
            if (params.extra_topk > 0) {
                seqlen_kpad = cute::round_up(seqlen_kpad, MetadataBlockN);
                extra_seqlen_k = params.extra_topk_len_ptr ? params.extra_topk_len_ptr[batch_id] : params.extra_topk;
                if (direct || V32Extra) extra_seqlen_k = min(max(extra_seqlen_k, 0), params.extra_topk);
            }
            const int total_k = seqlen_kpad + extra_seqlen_k;
            int n_block_min = batch_id == begin_idx ? begin_seqlen / kBlockN : 0;
            int n_block_max = !direct && batch_id == end_idx ? cute::ceil_div(end_seqlen, kBlockN) : cute::ceil_div(total_k, kBlockN);
            bool NoSplit = n_block_min == 0 && n_block_max == cute::ceil_div(total_k, kBlockN);
            int ori_block_max = cute::ceil_div(seqlen_kpad, kBlockN);

            if constexpr (IsFP8) {
                compute_attn_fp8_sparse_splitkv<Kernel_traits, IsV41FP8, IsExtraFP4,
                                                 V32Extra, false, FloatKV, V32Extra, RefinePV && ACOMPUTE_VERSION >= 10500>(
                    params, batch_id, bidh, m_block, n_split_idx,
                    n_block_min, n_block_max, NoSplit, seqlen_k,
                    ori_block_max, extra_seqlen_k);
            } else {
                compute_attn_bf16_sparse_splitkv<Kernel_traits>(
                    params, batch_id, bidh, m_block, n_split_idx,
                    n_block_min, n_block_max, NoSplit, seqlen_k,
                    ori_block_max, extra_seqlen_k, bf16_smem);
            }

            __syncthreads();  // Barrier between two tiles.
        } else {
            const int n_split_idx = batch_id == begin_idx ? begin_n_split_idx : 0;
            const int seqlen_k = params.topk_len_ptr ? params.topk_len_ptr[batch_id] : params.topk;
            int ori_block_max = cute::ceil_div(std::max(seqlen_k, 1), kBlockN);
            int n_block_min = batch_id == begin_idx ? begin_seqlen / kBlockN : 0;
            int n_block_max = batch_id == end_idx ? cute::ceil_div(end_seqlen, kBlockN) : ori_block_max;
            bool NoSplit = n_block_min == 0 && n_block_max == ori_block_max;

            if constexpr (IsFP8) {
                compute_attn_fp8_sparse_splitkv<Kernel_traits, IsV41FP8, IsExtraFP4, false, false, FloatKV>(
                    params, batch_id, bidh, m_block, n_split_idx,
                    n_block_min, n_block_max, NoSplit, seqlen_k,
                    ori_block_max, 0);

            } else {
                compute_attn_bf16_sparse_splitkv<Kernel_traits>(
                    params, batch_id, bidh, m_block, n_split_idx,
                    n_block_min, n_block_max, NoSplit, seqlen_k,
                    ori_block_max, 0, bf16_smem);
            }

            __syncthreads();  // Barrier between two tiles.
        }
    }
}

} // namespace flash

////
template<typename Kernel_traits, bool IsFP8, bool IsV41FP8 = false,
         bool IsExtraFP4 = false, int MetadataBlockN = Kernel_traits::kBlockN, bool CompactV32 = false>
void run_flash_sparse_decode_fwd(Flash_fwd_params &params, hggcStream_t stream,
                                 bool trim_v32_tail = false, bool v32_extra = false) {
    constexpr size_t base_smem_size = Kernel_traits::kSmemSizeAccum
        + Kernel_traits::kBlockN * 2 * sizeof(int)
        + (IsExtraFP4 && Kernel_traits::kBlockM > 32 ? flash::kFp4LutEntries * sizeof(uint32_t) : 0);
    constexpr size_t trim_bytes = CompactV32 ? (flash::kV32MaxIndices + 64) * sizeof(int) :
        IsFP8 && Kernel_traits::kHeadDim == 576 ? flash::kV32IndexScratch : 0;
    static_assert(base_smem_size + trim_bytes <= 256 * 1024);
    const unsigned int smem_size = base_smem_size + (CompactV32 || trim_v32_tail ? trim_bytes : 0);
    const int num_m_block = (params.seqlen_q / params.ngroups) * cute::ceil_div(params.ngroups, Kernel_traits::kBlockM);

        auto kernel = &flash::flash_sparse_decode_fwd_kernel<Kernel_traits, IsFP8, IsV41FP8, IsExtraFP4, MetadataBlockN>;
        if constexpr (IsFP8) {
            if (params.v41_float_kv != kDefaultV41FloatKv) {
                kernel = &flash::flash_sparse_decode_fwd_kernel<
                    Kernel_traits, IsFP8, IsV41FP8, IsExtraFP4, MetadataBlockN, !kDefaultV41FloatKv>;
            }
        }
        if constexpr (IsFP8 && !IsV41FP8 && Kernel_traits::kHeadDim == 512 && Kernel_traits::kBlockM == 64) {
            if (params.ngroups == 64 && params.v41_float_kv && is_sm89_or_newer()) {
                kernel = &flash::flash_sparse_decode_fwd_kernel<
                    Kernel_traits, true, false, false, MetadataBlockN, true, false, true>;
            }
        }
        if constexpr (IsFP8 && Kernel_traits::kHeadDim == 576) {
            if (v32_extra) {
                kernel = &flash::flash_sparse_decode_fwd_kernel<
                    Kernel_traits, true, false, false, MetadataBlockN, true, true>;
            }
        }
        if constexpr (CompactV32) {
            kernel = &flash::flash_sparse_decode_fwd_kernel<
                Kernel_traits, true, false, false, MetadataBlockN, true, false, true>;
        }
        flash::printf_show_log<Kernel_traits>(reinterpret_cast<const void*>(kernel), params, smem_size, false, true, IsFP8);
        //CHECK_CUDA(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        if (smem_size >= 48 * 1024) {
            C10_CUDA_CHECK(hggcFuncSetAttribute(
                kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
#ifdef __HGGCCC__
       //TODO
        const void *flash_func = reinterpret_cast<const void*>(kernel);
        HGfunction func = static_cast<HGfunction>(NULL);
        hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&func), flash_func);

        void* kernel_args[] = {&params};
        HGlaunchAttributeAD LaunchAttr = {HGAD_LAUNCH_ATTRIBUTE_IGNORE}; //HGAD_LAUNCH_ATTRIBUTE_SCHED_PREFERENCE
        HGlaunchConfigAD LaunchCfg = {num_m_block, params.h,
        params.num_sm_parts, Kernel_traits::kNThreads, 1, 1, smem_size, stream, &LaunchAttr, 0};
        CUDA_DRIVER_CHECK(hgLaunchKernelExAD(&LaunchCfg, func, kernel_args, nullptr));
#else
        kernel<<<dim3(num_m_block, params.h, params.num_sm_parts), Kernel_traits::kNThreads, smem_size, stream>>>(params);
#endif
    CHECK_CUDA_KERNEL_LAUNCH();

    if (params.oaccum_ptr == nullptr) return;

    // Non-WG combine dispatch is fitted independently for FP8-KV and BF16-KV.
    // We exhaustively searched integer (batch, grid_size) AND rules on FP8 and
    // BF16 non-WG cases on M890. 
    // The split count is device-resident and unavailable here, so batch and grid_size
    // can only proxy the per-row reduction chain. 
    // TODO: The conservative rules still fall short of the per-case oracle, needs optimization
    constexpr int kWarpCombineBlockSizeM = 8;
    constexpr int kMinWarpGrid = IsFP8 ? 390 : 380;
    constexpr int kMinBatch = IsFP8 ? 14 : 4;
    const int grid_size = params.b * cute::ceil_div(
        params.h * params.seqlen_q, kWarpCombineBlockSizeM);

    if (grid_size >= kMinWarpGrid && params.b >= kMinBatch) {
        // The splitkv epilogue stores LSE in natural log, hence lse_in_log2=false.
        // InputT (not Element) is required here: Kernel_traits::Element resolves to
        // half_t on the host pass.
        run_flash_mla_combine_kernel<typename Kernel_traits::InputT>(
            params, stream, /*lse_in_log2=*/false);
    } else {
        // Small grids use the legacy block-per-row kernel.
        dim3 grid_combine(params.b * params.h * params.seqlen_q);
        MLA_NUM_SPLITS_SWITCH(params.num_sm_parts, kMaxSplits, [&] {
            auto combine_kernel =
                &flash::flash_fwd_splitkv_mla_combine_kernel<Kernel_traits, kMaxSplits>;
#ifdef __HGGCCC__
            const void *flash_func = reinterpret_cast<const void*>(combine_kernel);
            HGfunction func = static_cast<HGfunction>(NULL);
            hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&func), flash_func);

            void* kernel_args[] = {&params};
            HGlaunchAttributeAD LaunchAttr = {HGAD_LAUNCH_ATTRIBUTE_IGNORE};
            HGlaunchConfigAD LaunchCfg = {
                grid_combine.x, grid_combine.y, grid_combine.z,
                128, 1, 1, 0, stream, &LaunchAttr, 0};
            CUDA_DRIVER_CHECK(hgLaunchKernelExAD(&LaunchCfg, func, kernel_args, nullptr));
#else
            combine_kernel<<<grid_combine, 128, 0, stream>>>(params);
#endif
        });
        CHECK_CUDA_KERNEL_LAUNCH();
    }
}

template<typename T, bool IsFP8, int Headdim, int Headdim_V, bool IsV41FP8, bool IsExtraFP4>
void run_sparse_decode_fwd_dispatch(Flash_fwd_params& params, hggcStream_t stream) {
    static_assert(!IsV41FP8 || (IsFP8 && Headdim == 512));
    static_assert(!IsExtraFP4 || (IsV41FP8 && IsFP8 && Headdim == 512));
    if constexpr (IsV41FP8) {
        if (flashmla::dsa::sparse_decode_hs64_v41_supported(params, IsExtraFP4) &&
            is_sm89_or_newer()) {
            flashmla::dsa::hs64::run_flash_sparse_decode_wg_kernel_hs64(
                params, stream, true, IsExtraFP4);
            return;
        }
    }
    constexpr int TOPK_BLOCK_SIZE = 64;    // kBlockN
    // constexpr int NUM_THREADS = 128*4; // 16*32
    // static constexpr float MAX_INIT_VAL = -1e30;    // We use this number as the initial value for mi (max logits)
    FLASH_ASSERT(params.h == 1);
    const bool trim_v32_tail = IsFP8 && Headdim == 576 && params.v41_float_kv && is_sm89_or_newer();
    // -1 means no extra arguments. An explicitly empty extra row still needs
    // the guarded primary load for zero-width and partial K64 rows.
    const bool v32_extra = trim_v32_tail && params.extra_topk >= 0;
    if constexpr (!IsFP8 || IsV41FP8 || Headdim != 512) {
        FLASH_ASSERT(v32_extra || params.topk % TOPK_BLOCK_SIZE == 0);
    }

    if constexpr (IsFP8) {
        constexpr bool USE_MMA_M8 = 0;
        constexpr bool KeepQ = true;
        constexpr static int kBlockN = 64;
        // Select warp-interleave automatically for supported V4.1 FP8 and
        // FP4 extra-KV inputs, using architecture and shape guards like BF16.
        // Generic T2 WI supports Headdim=576/512 and extra_topk, but requires:
        //   - page_block_size > 0 and a power of two (kPagePow2 gate below)
        //   - each MTP query has complete head tiles, so a tile uses one index row
        // BlockM=128 path: ngroups >= 128 (MTP additionally needs ngroups % 128 == 0)
        // BlockM=64 path:  64 <= ngroups < 128 (MTP additionally needs ngroups == 64)
        // Other configurations fall back to non-WI splitkv path.
        const bool kCanWI = IsV41FP8 && is_sm89_or_newer();
        // blockM=128 path (original 8,1 atom layout)
        const bool wi_enable_m128 = kCanWI
            && (params.ngroups >= 128)
            && (params.seqlen_q == params.ngroups || params.ngroups % 128 == 0)
            && (params.page_block_size > 0);
        // blockM=64 path (cross-cut 4,2 atom layout, for h_q=64)
        const bool wi_enable_m64 = kCanWI
            && (params.ngroups >= 64)
            && (params.ngroups < 128)
            && (params.seqlen_q == params.ngroups || params.ngroups % 64 == 0)
            && (params.page_block_size > 0);
        // A CTA reads one index row. MTP queries are separate grid tiles.
        const int tile_rows = trim_v32_tail ? params.ngroups : params.seqlen_q;
        SEQLENG_SWITCH_ALIGN(tile_rows, [&] {
            IS_PAGE_POWER2(params.page_block_size, params.extra_page_block_size, [&] {
                constexpr int AtomLayoutQ = kBlockM / 16;
                constexpr int kNwarps0 = AtomLayoutQ * (kBlockN / 16);
                constexpr int kNwarps = 16;
                constexpr int AtomLayoutP = kBlockM == 64 ? 2 : 1;
                if constexpr (IsV41FP8 && kPagePow2) {
                    if (wi_enable_m128) {
                        return run_flash_sparse_decode_wg_kernel<T, 89, true, 128, true, IsExtraFP4>(params, stream);
                    }
                    if (wi_enable_m64) {
                        return run_flash_sparse_decode_wg_kernel<T, 89, true, 64, true, IsExtraFP4>(params, stream);
                    }
                }
                run_flash_sparse_decode_fwd<Flash_fwd_kernel_traits<
                    Headdim, kBlockM, kBlockN, kNwarps, KeepQ/*Is_Q_in_regs*/, USE_MMA_M8/*Share_Q_K_smem*/,
                    T, Headdim_V, 1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP,
                    kBlockN/*kBlockNPagedPerAiuLoad*/, 2/*kStages*/, kNwarps0, kPagePow2
                    >, IsFP8, IsV41FP8, IsExtraFP4>(params, stream, trim_v32_tail, v32_extra);
            });
        });
    } else {
        constexpr bool USE_MMA_M8 = 0;
        constexpr bool KeepQ = true;
        constexpr static int kBlockN = 64;
        // Align per-query grouped heads, not the folded query length.
        // M128 requires complete head tiles and supports multiple queries.
        // HS64 handles an odd number of complete M64 head tiles per query.
        // Both paths require power-of-two page sizes; other cases fall back.
        const bool kCanWI = is_sm89_or_newer();
        // Short split-KV partitions cannot amortize the M128 WI pipeline.
        // The legacy M64 kernel uses the same 64-token metadata quantum.
        const int64_t kv_tokens = int64_t(params.topk) + std::max(params.extra_topk, 0);
        const int min_kv_per_part = params.seqlen_q > params.ngroups ? 512 : 256;
        const bool m128_has_enough_work = params.oaccum_ptr == nullptr ||
            int64_t(params.b) * kv_tokens > int64_t(params.num_sm_parts) * min_kv_per_part;
        const bool wi_enable_m128 = kCanWI
            && m128_has_enough_work
            && (params.ngroups > 0 && params.ngroups % 128 == 0)
            && (params.page_block_size > 0)
            && flashmla::dsa::sparse_decode_m128_index_tiles_supported(params);
        const bool wi_enable_m64 = (params.ngroups % 128 == 64)
            && (params.page_block_size > 0)
            && flashmla::dsa::sparse_decode_hs64_addressing_supported(params);
        IS_PAGE_POWER2(params.page_block_size, params.extra_page_block_size, [&] {
            if (wi_enable_m128 && kPagePow2) {
                run_flash_sparse_decode_wg_kernel<T, 89, false, 128>(params, stream);
            } else if (wi_enable_m64 && kPagePow2) {
                flashmla::dsa::hs64::run_flash_sparse_decode_wg_kernel_hs64(
                    params, stream);
            } else {
                SEQLENG_SWITCH_ALIGN(params.seqlen_q, [&] {
                    constexpr int AtomLayoutQ = kBlockM / 16;
                    constexpr int kNwarps = AtomLayoutQ * (kBlockN / 16);
                    constexpr int AtomLayoutP = kBlockM == 64 ? 2 : 1;
                    using FallbackTraits = Flash_fwd_kernel_traits<
                        Headdim, kBlockM, kBlockN, kNwarps, KeepQ/*Is_Q_in_regs*/, USE_MMA_M8/*Share_Q_K_smem*/,
                        T, Headdim_V, 1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP
                        >;
                    if constexpr (kBlockM == 64) {
                        if (flashmla::dsa::sparse_decode_needs_128_token_quantum(
                                params.ngroups, false)) {
                            run_flash_sparse_decode_fwd<FallbackTraits, false, false, false, 128>(params, stream);
                            return;
                        }
                    }
                    run_flash_sparse_decode_fwd<FallbackTraits, false>(params, stream);
                });
            }
        });
    }
}
