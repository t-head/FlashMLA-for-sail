/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include <climits>
#include <cmath>

#include <cute/tensor.hpp>

#include <cutlass/arch/memory.h>
#include <cutlass/numeric_types.h>

#include "kerutils/common/api_compat.h"
#include "utils.h"

// File Path: /usr/local/cuda/include/math_constants.h
#define HGGCRT_INF_F __int_as_float(0x7f800000)
#define CUDART_L2E_F 1.4426950408889634f

// #define TSM_ROW_IDX(i, offset, stride) \
//     offset + (i / MMA_ATOM_K_M) * stride + (i % MMA_ATOM_K_M) * 8

#define SFT_ROW_IDX2(i, offset, stride, MMA_ATOM_K_M) \
    offset + (i / MMA_ATOM_K_M) * stride + i % MMA_ATOM_K_M

// Group-level barrier sync using PTX bar.sync (synchronizes only a subset of threads)
// barrier_id: named barrier number (1-15, 0 is reserved for __syncthreads)
// num_threads: number of threads in the group to synchronize
__device__ __forceinline__ void group_barrier_sync(int barrier_id, int num_threads) {
    asm volatile("ppu.bar.sync %0, %1;" : : "r"(barrier_id), "r"(num_threads));
}

namespace flash {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void thread_reduce_(Tensor<Engine0, Layout0> const &tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
    static_assert(Layout0::rank == 2, "Only support 2D Tensor");
    static_assert(Layout1::rank == 1, "Only support 1D Tensor");
    // CUTE_STATIC_ASSERT_V(size<0>(summary) == size<0>(tensor));
    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); mi++) {
        summary(mi) = zero_init ? tensor(mi, 0) : op(summary(mi), tensor(mi, 0));
        #pragma unroll
        for (int ni = 1; ni < size<1>(tensor); ni++) {
            summary(mi) = op(summary(mi), tensor(mi, ni));
        }
    }
}

template<typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void quad_allreduce_(Tensor<Engine0, Layout0> &dst, Tensor<Engine1, Layout1> &src, Operator &op) {
    CUTE_STATIC_ASSERT_V(size(dst) == size(src));
    #pragma unroll
    for (int i = 0; i < size(dst); i++){
        dst(i) = Allreduce<4>::run(src(i), op);
    }
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void reduce_(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
    thread_reduce_<zero_init>(tensor, summary, op);
    quad_allreduce_(summary, summary, op);
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_max(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &max){
    MaxOp<float> max_op;
    reduce_<zero_init>(tensor, max, max_op);
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &sum){
    SumOp<float> sum_op;
    thread_reduce_<zero_init>(tensor, sum, sum_op);
}

// Apply the exp to all the elements.
template <bool Scale_max=true, bool UnfuseFma=false, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_exp2(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> const &max, const float scale) {
    static_assert(Layout0::rank == 2, "Only support 2D Tensor");
    static_assert(Layout1::rank == 1, "Only support 1D Tensor");
    // CUTE_STATIC_ASSERT_V(size<0>(max) == size<0>(tensor));
    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); ++mi) {
        // If max is -inf, then all elements must have been -inf (possibly due to masking).
        // We don't want (-inf - (-inf)) since that would give NaN.
        // If we don't have float around M_LOG2E the multiplication is done in fp64.
        const float max_scaled = max(mi) == -INFINITY ? 0.f : max(mi) * (Scale_max ? scale : float(M_LOG2E));
        #pragma unroll
        for (int ni = 0; ni < size<1>(tensor); ++ni)  {
            // Instead of computing exp(x - max), we compute exp2(x * log_2(e) -
            // max * log_2(e)) This allows the compiler to use the ffma
            // instruction instead of fadd and fmul separately.
            // The following macro will disable the use of fma.
            // See: https://github.com/pytorch/pytorch/issues/121558 for more details
            // This macro is set in PyTorch and not FlashAttention
            #ifdef UNFUSE_FMA
                tensor(mi, ni) = exp2f(__fmul_rn(tensor(mi, ni), scale) - max_scaled);
            #else
                // Round both scaled operands before subtracting so the peak exponent is exactly zero.
                const float x = tensor(mi, ni) * scale;
                tensor(mi, ni) = exp2f(UnfuseFma ? __fsub_rn(x, max_scaled) : x - max_scaled);
            #endif
        }
    }
}

// Apply the exp to all the elements.
template <bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void max_scale_exp2_sum(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> &max, Tensor<Engine1, Layout1> &sum, const float scale) {
    static_assert(Layout0::rank == 2, "Only support 2D Tensor");
    static_assert(Layout1::rank == 1, "Only support 1D Tensor");
    CUTE_STATIC_ASSERT_V(size<0>(max) == size<0>(tensor));
    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); ++mi) {
        MaxOp<float> max_op;
        max(mi) = zero_init ? tensor(mi, 0) : max_op(max(mi), tensor(mi, 0));
        #pragma unroll
        for (int ni = 1; ni < size<1>(tensor); ni++) {
            max(mi) = max_op(max(mi), tensor(mi, ni));
        }
        max(mi) = Allreduce<4>::run(max(mi), max_op);
        // If max is -inf, then all elements must have been -inf (possibly due to masking).
        // We don't want (-inf - (-inf)) since that would give NaN.
        const float max_scaled = max(mi) == -INFINITY ? 0.f : max(mi) * scale;
        sum(mi) = 0;
        #pragma unroll
        for (int ni = 0; ni < size<1>(tensor); ++ni)  {
            // Instead of computing exp(x - max), we compute exp2(x * log_2(e) -
            // max * log_2(e)) This allows the compiler to use the ffma
            // instruction instead of fadd and fmul separately.
            tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);
            sum(mi) += tensor(mi, ni);
        }
        SumOp<float> sum_op;
        sum(mi) = Allreduce<4>::run(sum(mi), sum_op);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int kNRows>
struct Softmax {

    using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
    TensorT row_max, row_sum;

    __forceinline__ __device__ Softmax() {};

    template<bool Is_first, bool Check_inf=false, typename Tensor0, typename Tensor1>
    __forceinline__ __device__ void softmax_rescale_o(Tensor0 &acc_s, Tensor1 &acc_o, float softmax_scale_log2) {
        // Reshape acc_s from (MMA=4, MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(decltype(size<0>(scores))::value == kNRows);
        if (Is_first) {
            flash::template reduce_max</*zero_init=*/true>(scores, row_max);
            flash::scale_apply_exp2(scores, row_max, softmax_scale_log2);
            flash::reduce_sum</*zero_init=*/true>(scores, row_sum);
        } else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev);
            flash::template reduce_max</*zero_init=*/false>(scores, row_max);
            // Reshape acc_o from (MMA=4, MMA_M, MMA_K) to (nrow=(2, MMA_M), ncol=(2, MMA_K))
            Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
            static_assert(decltype(size<0>(acc_o_rowcol))::value == kNRows);
            #pragma unroll
            for (int mi = 0; mi < size(row_max); ++mi) {
                float scores_max_cur = !Check_inf
                    ? row_max(mi)
                    : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
                float scores_scale = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
                row_sum(mi) *= scores_scale;
                #pragma unroll
                for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= scores_scale; }
            }
            flash::scale_apply_exp2(scores, row_max, softmax_scale_log2);
            // We don't do the reduce across threads here since we don't need to use the row_sum.
            // We do that reduce at the end when we need to normalize the softmax.
            flash::reduce_sum</*zero_init=*/false>(scores, row_sum);
        }
    };

    template<bool Is_dropout=false, bool Split=false, typename Tensor0>
    __forceinline__ __device__ TensorT normalize_softmax_lse(Tensor0 &acc_o, float softmax_scale, float rp_dropout=1.0) {
        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);
        TensorT lse = make_fragment_like(row_sum);
        Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        static_assert(decltype(size<0>(acc_o_rowcol))::value == kNRows);

        #pragma unroll
        for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
            float sum = row_sum(mi);
            float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
            lse(mi) = (sum == 0.f || sum != sum) ? (Split ? -INFINITY : INFINITY) : row_max(mi) * softmax_scale + __logf(sum);
            float scale = !Is_dropout ? inv_sum : inv_sum * rp_dropout;
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= scale; }
        }
        return lse;
    };
};

///  reduce in warp ///

template<int kNRows, typename Operator, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_between_2warps(Operator &op, Tensor<Engine0, Layout0> &row,
    Tensor<Engine1, Layout1> &smem_row, const int row_idx_offset, const int warp_id_n,
    const int barrier_id, const int num_threads) {

    #pragma unroll
    for (int mi = 0; mi < kNRows; ++mi) {
        const int row_idx = row_idx_offset + mi * 8;
        smem_row(row_idx, warp_id_n) = row(mi);
    }
    // __syncthreads();
    group_barrier_sync(barrier_id, num_threads);

    #pragma unroll
    for (int mi = 0; mi < kNRows; ++mi) {
        const int row_idx = row_idx_offset + mi * 8;
        float tsm_ni = smem_row(row_idx, warp_id_n^1);
        row(mi) = op(row(mi), tsm_ni);
    }
}

template<int kNRows, int WarpsK, typename Operator, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_between_warps(Operator &op, Tensor<Engine0, Layout0> &row,
    Tensor<Engine1, Layout1> &smem_row, const int row_idx_offset,  const int warp_id_n,
    const int barrier_id, const int num_threads) {
    #pragma unroll
    for (int mi = 0; mi < kNRows; ++mi) {
        const int row_idx = row_idx_offset + mi * 8;
        smem_row(row_idx, warp_id_n) = row(mi);
    }
    // __syncthreads();
    group_barrier_sync(barrier_id, num_threads);

    #pragma unroll
    for (int mi = 0; mi < kNRows; ++mi) {
        const int row_idx = row_idx_offset + mi * 8;
        #pragma unroll
        for (int ni = 1; ni < WarpsK; ++ni) {
            float tsm_ni = smem_row(row_idx, (ni + warp_id_n) % WarpsK);
            row(mi) = op(row(mi), tsm_ni);
        }
    }
}

template<int kNRows, int WarpsK, bool UseTbSync = false, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum_via_warps(Tensor<Engine0, Layout0> &row_sum,
    Tensor<Engine1, Layout1> &smem_row_sum, const int row_idx_offset, const int warp_id_n,
    const int barrier_id, const int num_threads) {

    #pragma unroll
    for (int mi = 0; mi < kNRows; ++mi) {
        const int row_idx = row_idx_offset + mi * 8;
        smem_row_sum(row_idx, warp_id_n) = row_sum(mi);
    }
    if constexpr (UseTbSync) {
        // loop-outside reduce_sum: must use threadblock sync (PPU named-barrier phase residual otherwise)
        __syncthreads();
    } else {
        group_barrier_sync(barrier_id, num_threads);
    }

    #pragma unroll
    for (int mi = 0; mi < kNRows; ++mi) {
        const int row_idx = row_idx_offset + mi * 8;
        #pragma unroll
        for (int ni = 0; ni < WarpsK; ++ni) {
            if (warp_id_n != ni) {
                row_sum(mi) += smem_row_sum(row_idx, ni);
            }
        }
    }
}

template<int kNRows, int WarpsK, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_max_between_warps(
    Tensor<Engine0, Layout0> &row_max, Tensor<Engine1, Layout1> &smem_row_max,
    const int row_idx_offset, const int warp_id_n,
    const int barrier_id, const int num_threads) {
    MaxOp<float> max_op;
    if constexpr(WarpsK == 2) {
        reduce_between_2warps<kNRows>(max_op, row_max, smem_row_max,
            row_idx_offset, warp_id_n, barrier_id, num_threads);
    } else {
        reduce_between_warps<kNRows, WarpsK>(max_op, row_max, smem_row_max,
            row_idx_offset, warp_id_n, barrier_id, num_threads);
    }
}

template<int kNRows, int WarpsK, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum_between_warps(
    Tensor<Engine0, Layout0> &row_max, Tensor<Engine1, Layout1> &smem_row_max,
    const int row_idx_offset, const int warp_id_n,
    const int barrier_id, const int num_threads) {
    SumOp<float> max_op;
    if constexpr(WarpsK == 2) {
        reduce_between_2warps<kNRows>(max_op, row_max, smem_row_max,
            row_idx_offset, warp_id_n, barrier_id, num_threads);
    } else {
        reduce_between_warps<kNRows, WarpsK>(max_op, row_max, smem_row_max,
            row_idx_offset, warp_id_n, barrier_id, num_threads);
    }

}

template <bool USE_MMA_8, int kBlockM, int AtomLayoutQ, int AtomLayoutP, int WarpsK, bool ForceUseTsm = 0,
          bool UnfuseFma = false>
struct SoftmaxBetweenWarps {

    static constexpr int MMA_ATOM_M = USE_MMA_8 ? 8 : 16;
    static constexpr int MMA_ATOM_K_M = USE_MMA_8 ? 1 : 2;
    static constexpr int warp_row_strideQ = MMA_ATOM_M * AtomLayoutQ;
    static constexpr int kNRowsQ = MMA_ATOM_K_M * kBlockM / warp_row_strideQ;
    // static constexpr int warp_row_strideP = MMA_ATOM_M * AtomLayoutP;
    static constexpr int kNRowsP = MMA_ATOM_K_M * kBlockM / (MMA_ATOM_M * AtomLayoutP); // check
    static constexpr bool StoreScalesTSM = ForceUseTsm || (AtomLayoutP != AtomLayoutQ);

    using TensorT = decltype(make_tensor<float>(Shape<Int<kNRowsQ>>{}));
    TensorT row_max, row_sum, lse, scores_scale;

    const int warp_id = threadIdx.x / 32;
    // const int line_id = threadIdx.x % 32;
    // const int warp_id_m = warp_id % AtomLayoutQ;
    // const int warp_id_n = warp_id / AtomLayoutQ;
    // const int warp_id_p = warp_id % AtomLayoutP;

    const int row_idx_offsetQ = (warp_id % AtomLayoutQ) * MMA_ATOM_M + (threadIdx.x % 32 / 4) * MMA_ATOM_K_M;
    // const int row_idx_offsetP = (warp_id % AtomLayoutP) * MMA_ATOM_M + (threadIdx.x % 32 / 4) * 2;
    const int row_idx_offset_reduce = (warp_id % AtomLayoutQ) * (kBlockM / AtomLayoutQ) + (threadIdx.x % 32 /4);

    // Group barrier: each group of WarpsK warps uses a dedicated named barrier
    const int group_barrier_id = 1 + (warp_id % AtomLayoutQ);  // barriers 1-4 for 4 groups
    const int group_num_threads = WarpsK * 32;                  // threads per group

    __forceinline__ __device__ SoftmaxBetweenWarps() {};

    template<bool Is_first, bool Check_inf=false, typename Tensor0, typename Tensor1, typename Tensor2>
    __forceinline__ __device__ void softmax_rescale_per_warp(
        Tensor0 &acc_s, Tensor1 &smem_row_max, Tensor2 &smem_row_scale, float softmax_scale_log2) {
        // Reshape acc_s from (MMA=8, MMA_M, MMA_N) to (nrow=MMA_M, ncol=(4, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(decltype(size<0>(scores))::value == kNRowsQ);
        // rows of scores is (2, MMA_M), scores(make_coord(i, j), *) is row_max(i + j*2)

        if constexpr (Is_first) {
            flash::template reduce_max</*zero_init=*/true>(scores, row_max);

            if constexpr (WarpsK > 1) {
                flash::reduce_max_between_warps<kNRowsQ, WarpsK>(
                    row_max, smem_row_max, row_idx_offset_reduce,
                    warp_id / AtomLayoutQ /*warp_id_n*/,
                    group_barrier_id, group_num_threads);
            }

            flash::scale_apply_exp2<true, UnfuseFma>(scores, row_max, softmax_scale_log2);
            flash::reduce_sum</*zero_init=*/true>(scores, row_sum);
        } else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev); // TODO:copy smem_row_max from row_max
            flash::template reduce_max</*zero_init=*/false>(scores, row_max);
            if constexpr (WarpsK > 1) {
                flash::reduce_max_between_warps<kNRowsQ, WarpsK>(
                    row_max, smem_row_max, row_idx_offset_reduce,
                    warp_id / AtomLayoutQ /*warp_id_n*/,
                    group_barrier_id, group_num_threads);
            }

            if constexpr (!StoreScalesTSM) {
                // use fa4 for AtomLayoutP == AtomLayoutQ.
                #pragma unroll
                for (int mi = 0; mi < kNRowsQ; ++mi) {
                    float scores_max_cur = !Check_inf
                        ? row_max(mi)
                        : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
                    // scores_scale(mi) = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
                    float mid_scale = (scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2;
                    if (mid_scale >= -8.0) {
                        row_max(mi) = (row_max(mi) == -INFINITY) ? 0.0f : scores_max_prev(mi);
                        scores_scale(mi) = 1.0f;
                    } else {
                        scores_scale(mi) = exp2f(mid_scale);
                        row_sum(mi) *= scores_scale(mi);
                    }
                }
            } else {
                #pragma unroll
                for (int mi = 0; mi < kNRowsQ; ++mi) {
                    float scores_max_cur = !Check_inf
                        ? row_max(mi)
                        : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));

                    scores_scale(mi) = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
                    row_sum(mi) *= scores_scale(mi);
                    const int row_idx = SFT_ROW_IDX2(mi, row_idx_offsetQ, warp_row_strideQ, MMA_ATOM_K_M);
                    smem_row_scale(row_idx) = scores_scale(mi);
                }
            }

            flash::scale_apply_exp2<true, UnfuseFma>(scores, row_max, softmax_scale_log2);
            // We don't do the reduce across threads here since we don't need to use the row_sum.
            // We do that reduce at the end when we need to normalize the softmax.
            flash::reduce_sum</*zero_init=*/false>(scores, row_sum);
        }
    };

    template<typename Tensor0, typename Tensor1>
    __forceinline__ __device__ void softmax_rescale_o(Tensor0 &acc_o, Tensor1 &smem_row_scale) {
        Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        static_assert(decltype(size<0>(acc_o_rowcol))::value == kNRowsP);
        if constexpr (!StoreScalesTSM) {
            bool thread_need_rescale = false;
            #pragma unroll
            for (int mi = 0; mi < size(scores_scale); ++mi) {
                if (scores_scale(mi) < 1.0f) {
                    thread_need_rescale = true;
                    break;
                }
            }
            bool warp_need_rescale = __any_sync(0xffffffff, thread_need_rescale);
            if (warp_need_rescale) {
                #pragma unroll
                for (int mi = 0; mi < kNRowsQ; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) {
                        acc_o_rowcol(mi, ni) *= scores_scale(mi);
                    }
                }
            }
        } else {
            const int row_idx_offsetP = (warp_id % AtomLayoutP) * MMA_ATOM_M + (threadIdx.x % 32 / 4) * MMA_ATOM_K_M;
            #pragma unroll
            for (int mi = 0; mi < kNRowsP; ++mi) {
                const int row_idx = SFT_ROW_IDX2(mi, row_idx_offsetP, MMA_ATOM_M * AtomLayoutP, MMA_ATOM_K_M);
                float scale = smem_row_scale(row_idx);

                #pragma unroll
                for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) {
                    acc_o_rowcol(mi, ni) *= scale;
                }
            }
        }
    };


  template<bool Split, bool UseTbSync = true, typename Tensor0, typename Tensor1>
    __forceinline__ __device__ void normalize_softmax_lse_per_warp(
        Tensor0 &smem_row_sum, Tensor1 &smem_row_scale, float softmax_scale, const float* sink = nullptr,
        float sm_scale_div_log2 = 0, int m_block = 0, int sink_heads = INT_MAX) {

        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);
        if constexpr (WarpsK > 1) {
            flash::reduce_sum_via_warps<kNRowsQ, WarpsK, UseTbSync>(
                row_sum, smem_row_sum, row_idx_offset_reduce,
                warp_id / AtomLayoutQ,
                group_barrier_id, group_num_threads);
        }
        #pragma unroll
        for (int mi = 0; mi < kNRowsQ; ++mi) {
            float sum = row_sum(mi);
            float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;

            if (sink == nullptr) {
                scores_scale(mi) = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
            } else {
                scores_scale(mi) = (sum == 0.f || sum != sum) ? 1.f : sum;
                int q_row_idx = m_block * kBlockM + (warp_id % AtomLayoutQ) * MMA_ATOM_M + (mi % 2) * 8 + (threadIdx.x % 32 / 4) + (mi / 2) * AtomLayoutQ * MMA_ATOM_M;
                float attn_sink = q_row_idx < sink_heads ? sink[q_row_idx] * CUDART_L2E_F : -HGGCRT_INF_F;
                float cur_max = row_max(mi) == -INFINITY ? 0.0f : row_max(mi);
                scores_scale(mi) = 1.f / (scores_scale(mi) + exp2f(attn_sink - cur_max * sm_scale_div_log2));
            }
            lse(mi) = (sum == 0.f || sum != sum) ? (Split ? -INFINITY : INFINITY) : row_max(mi) * softmax_scale + __logf(sum);
        }

        if constexpr (StoreScalesTSM) {
            #pragma unroll
            for (int mi = 0; mi < kNRowsQ; ++mi) {
                const int row_idx = SFT_ROW_IDX2(mi, row_idx_offsetQ, warp_row_strideQ, MMA_ATOM_K_M);
                if (warp_id / AtomLayoutQ == 0) {
                    smem_row_scale(row_idx) = scores_scale(mi);
                }
            }
        }
    };


    template<bool Is_dropout=false, bool Split=false, typename Tensor0>
    __forceinline__ __device__ TensorT normalize_softmax_lse(Tensor0 &acc_o, float softmax_scale, float rp_dropout=1.0) {
        return lse;
    };

};

// The two D groups retain different eight-head halves of each QK fragment.
// Each lane owns one row, eight columns in each N64 panel, and a partial sum.
template<bool GuardedPv>
struct M32PairedSoftmax {
    float row_max = GuardedPv ? -0x1.fffffep+127f : -INFINITY;
    float row_sum = 0.f;
    float reference_log2 = -0x1.fffffep+127f;

    __forceinline__ __device__ float normalization_max_log2() const {
        if constexpr (GuardedPv) return reference_log2;
        else return row_max;
    }

    template<typename Scores>
    static __forceinline__ __device__ float panel_local_maximum(const Scores& scores_a, const Scores& scores_b) {
        MaxOp<float> max_op;
        const auto max_for_column = [&](auto col) {
            return max_op(max_op(scores_a(col, _0{}), scores_a(col, _1{})),
                          max_op(scores_b(col, _0{}), scores_b(col, _1{})));
        };
        const float max_01 = max_op(max_for_column(_0{}), max_for_column(_1{}));
        const float max_23 = max_op(max_for_column(_2{}), max_for_column(_3{}));
        return max_op(max_01, max_23);
    }

    template<typename Scores>
    static __forceinline__ __device__ float panel_local_minimum(const Scores& scores_a, const Scores& scores_b) {
        auto min_column = [&](auto col) {
            return fminf(fminf(scores_a(col, _0{}), scores_a(col, _1{})),
                         fminf(scores_b(col, _0{}), scores_b(col, _1{})));
        };
        float result = fminf(fminf(min_column(_0{}), min_column(_1{})),
                             fminf(min_column(_2{}), min_column(_3{})));
        if (result == -INFINITY) {
            // Masked scores contribute exactly zero in either reference.
            result = INFINITY;
            for_each(make_seq<8>{}, [&](auto i) {
                constexpr int v = decltype(i)::value;
                const float a = scores_a(Int<v % 4>{}, Int<v / 4>{});
                const float b = scores_b(Int<v % 4>{}, Int<v / 4>{});
                result = fminf(result, a == -INFINITY ? INFINITY : a);
                result = fminf(result, b == -INFINITY ? INFINITY : b);
            });
        }
        return result;
    }

    static __forceinline__ __device__ bool risks_headroom_underflow(float min_score, float scale, float reference) {
        // The BF16 tensor input can flush values below 2^-126. Leave
        // two log2 units of margin around score scaling and rounding.
        return fmaf(min_score, scale, -reference) < -124.f;
    }

    template<bool ContiguousN, bool ProbePackedRange = false, bool ParallelPanels = false,
             bool LimitPanelB = false, typename Scores, typename P, typename PublishFirstP>
    __forceinline__ __device__ float pack_probabilities(
        const Scores& scores_a, const Scores& scores_b, P& p_a, P& p_b, float max_scaled,
        float scale, int warp_idx, int lane_idx, PublishFirstP publish_first_p,
        uint32_t* packed_exponent_bound = nullptr, int panel_b_columns = 64) {
        const int m_warp = warp_idx & 1;
        const int n_warp = (warp_idx & 3) >> 1;
        const int d_group = warp_idx >> 2;
        const int row = 16 * m_warp + 8 * d_group + lane_idx / 4;
        // H16 can schedule the two panels independently and combine their sums at the end.
        float panel_sum = 0.f, other_sum = 0.f;
        constexpr int kWarpColumns = ContiguousN ? 32 : 16;
        constexpr int kRepeatColumns = ContiguousN ? 16 : 32;
        const int col_swizzled = (kWarpColumns * n_warp + 2 * (lane_idx & 3)) ^ ((row & 7) * 8);
        auto write_panel = [&](const Scores& scores, P& p, float& sum, auto repeats) {
            uint32_t exponent_bound = 0xffffffffu;
            auto* dst = reinterpret_cast<uint32_t*>(cute::raw_pointer_cast(p.data())) + row * 32;
            #pragma unroll
            for (int n = 0; n < decltype(repeats)::value; ++n) {
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int v = pair * 2;
                    #ifdef UNFUSE_FMA
                    const float low = exp2f(__fmul_rn(scores(v, n), scale) - max_scaled);
                    const float high = exp2f(__fmul_rn(scores(v + 1, n), scale) - max_scaled);
                    #else
                    const float low = exp2f(scores(v, n) * scale - max_scaled);
                    const float high = exp2f(scores(v + 1, n) * scale - max_scaled);
                    #endif
                    if constexpr (GuardedPv) {
                        sum += low + high;
                    } else {
                        row_sum += low;
                        row_sum += high;
                    }
                    const auto probability = FLASH_MLA_FLOAT22BF162_RN({low, high});
                    uint32_t packed;
                    __builtin_memcpy(&packed, &probability, sizeof(packed));
                    auto* word = dst + ((col_swizzled ^ (kRepeatColumns * n + 8 * pair)) >> 1);
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                    if constexpr (ProbePackedRange && !ParallelPanels) {
                        const uint32_t address = cute::cast_smem_ptr_to_uint(word);
                        cutlass::arch::shared_store<4>(address, &packed);
                    } else
#endif
                    {
                        *word = packed;
                    }
                    if constexpr (ProbePackedRange) exponent_bound &= packed;
                }
            }
            return exponent_bound;
        };
        const uint32_t bound_a = write_panel(scores_a, p_a, panel_sum, _2{});
        publish_first_p();
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        if constexpr (ProbePackedRange && !ParallelPanels) __ppu_sched_bound();
#endif
        if constexpr (LimitPanelB) {
            static_assert(ContiguousN && !GuardedPv && !ProbePackedRange && !ParallelPanels);
            // PV reads only K16 from a narrow B panel. The padded scores
            // would add zero to the already nonnegative first-panel sum.
            if (panel_b_columns == 16) {
                if (n_warp == 0) write_panel(scores_b, p_b, panel_sum, _1{});
            } else if (panel_b_columns == 64) {
                write_panel(scores_b, p_b, panel_sum, _2{});
            }
        } else {
            const uint32_t bound_b = write_panel(scores_b, p_b, ParallelPanels ? other_sum : panel_sum, _2{});
            if constexpr (ProbePackedRange) *packed_exponent_bound = bound_a & bound_b;
        }
        return ParallelPanels ? panel_sum + other_sum : panel_sum;
    }

    template<bool IsFirst, bool ContiguousN, bool LimitPanelB = false,
             typename Scores, typename WarpRows, typename RowScale,
             typename P, typename PublishFirstP>
    __forceinline__ __device__ void update(
        const Scores& scores_a, const Scores& scores_b, WarpRows& smem_row_via_warp,
        RowScale& smem_row_scale, P& p_a, P& p_b, float scale, int warp_idx, int lane_idx,
        PublishFirstP publish_first_p, int max_barrier = 1,
        float* min_scores = nullptr, float previous_local_max_log2 = -0x1.fffffep+127f,
        int panel_b_columns = 64) {
        CUTE_STATIC_ASSERT_V(size<0>(scores_a) == _4{});
        CUTE_STATIC_ASSERT_V(size<1>(scores_a) == _2{});
        using PAtom = decltype(composition(Swizzle<3, 3, 3>{},
            Layout<Shape<_32, _64>, Stride<_64, _1>>{}));
        using PLayout = decltype(tile_to_shape(PAtom{}, Shape<_32, _64>{}));
        static_assert(std::is_same_v<std::decay_t<decltype(p_a.layout())>, PLayout>);
        const int m_warp = warp_idx & 1;
        const int n_warp = (warp_idx & 3) >> 1;
        const int d_group = warp_idx >> 2;
        const int row = 16 * m_warp + 8 * d_group + lane_idx / 4;
        const bool quad_leader = lane_idx % 4 == 0;

        const float max_prev = row_max;
        MaxOp<float> max_op;
        float max_local = panel_local_maximum(scores_a, scores_b);
        if constexpr (!GuardedPv) max_local = max_op(max_local, IsFirst ? -INFINITY : max_prev);
        float min_local = INFINITY;
        if constexpr (GuardedPv) {
            // Fast pairs defer their exact maximum. A downward rebase must
            // see all earlier logits, not just the last published row max.
            max_local = max_op(max_local * scale, previous_local_max_log2);
            auto min_op = [](float a, float b) { return fminf(a, b); };
            min_local = Allreduce<4>::run(panel_local_minimum(scores_a, scores_b), min_op);
            if (quad_leader) min_scores[2 * row + n_warp] = min_local;
        }
        max_local = Allreduce<4>::run(max_local, max_op);
        if (quad_leader) smem_row_via_warp(row, n_warp) = max_local;
        __ppu_barrier_sync(max_barrier + m_warp, 128, 15u);
        const float panel_max = max_op(max_local, smem_row_via_warp(row, n_warp ^ 1));
        float correction = 1.f;
        float max_scaled;
        if constexpr (GuardedPv) {
            // A finite initializer keeps the correction and all-masked P well defined.
            row_max = max_op(max_prev, panel_max);
            const float previous_reference = reference_log2;
            if (row_max != row_max) {
                reference_log2 = row_max;
            } else if (row_max > previous_reference) {
                // Give ordinary finite rows room to grow before the next rescale.
                const float headroom = fabsf(row_max) <= 64.f ? 8.f : 0.f;
                reference_log2 = row_max + headroom;
            }
            if (reference_log2 > row_max) {
                const float row_min = fminf(min_local, min_scores[2 * row + (n_warp ^ 1)]);
                if (risks_headroom_underflow(row_min, scale, reference_log2)) {
                    reference_log2 = row_max;
                }
            }
            max_scaled = reference_log2;
            correction = exp2f(previous_reference - max_scaled);
        } else {
            row_max = panel_max;
            const float max_safe = row_max == -INFINITY ? 0.f : row_max;
            max_scaled = row_max == -INFINITY ? 0.f : row_max * scale;
            if constexpr (IsFirst) {
                row_sum = 0.f;
            } else {
                correction = exp2f((max_prev - max_safe) * scale);
                row_sum *= correction;
            }
        }
        if constexpr (GuardedPv || !IsFirst) {
            if (quad_leader && n_warp == 0) {
                const int scale_row = 16 * m_warp + 2 * (lane_idx / 4) + d_group;
                smem_row_scale(scale_row) = correction;
            }
        }
        const float panel_sum = pack_probabilities<ContiguousN, false, false, LimitPanelB>(
            scores_a, scores_b, p_a, p_b, max_scaled, scale, warp_idx, lane_idx, publish_first_p,
            nullptr, panel_b_columns);
        if constexpr (GuardedPv) row_sum = fmaf(row_sum, correction, panel_sum);
    }
};

} // namespace flash
