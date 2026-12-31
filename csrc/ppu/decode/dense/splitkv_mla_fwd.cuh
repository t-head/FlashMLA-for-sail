/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

namespace flash {

using namespace cute;

template<typename Kernel_traits, bool Is_causal, bool Is_even_MN, typename Params>
__forceinline__ __device__ void compute_attn_1rowblock_splitkv(const Params &params, const int bidb, const int bidh, const int m_block,
                                                               const int n_split_idx, const bool have_zero_seqlen_k,
                                                               const int n_block_min, int n_block_max, const bool NoSplit) {

    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;

    // Shared memory.
    extern __shared__ char smem_[];

    // The thread index.
    const int tidx = threadIdx.x;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    constexpr int MMA_ATOM_M = Kernel_traits::USE_MMA_M8 ? 8 : 16;
    constexpr int MMA_ATOM_K_M = Kernel_traits::USE_MMA_M8 ? 1 : 2;

    const BlockInfo</*Varlen=*/!Is_even_MN> binfo(params, bidb);
    // if (threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) { printf("Is_even_MN = %d, is_cumulativ = %d, seqlen_k_cache = %d, actual_seqlen_k = %d\n", Is_even_MN, params.is_seqlens_k_cumulative, binfo.seqlen_k_cache, binfo.actual_seqlen_k); }
    // if (threadIdx.x == 0 && blockIdx.y == 1 && blockIdx.z == 0) { printf("params.knew_ptr = %p, seqlen_k_cache + seqlen_knew = %d\n", params.knew_ptr, binfo.seqlen_k_cache + (params.knew_ptr == nullptr ? 0 : params.seqlen_knew)); }
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;

    //const int n_blocks_per_split = ((params.seqlen_k + kBlockN - 1) / kBlockN + num_n_splits - 1) / num_n_splits;
    //const int n_block_min = n_split_idx * n_blocks_per_split;
    //int n_block_max = std::min(cute::ceil_div(binfo.actual_seqlen_k, kBlockN), (n_split_idx + 1) * n_blocks_per_split);
    if (Is_causal) {
        n_block_max = std::min(n_block_max,
                               cute::ceil_div((m_block + 1) * kBlockM + binfo.actual_seqlen_k - binfo.actual_seqlen_q / params.ngroups, kBlockN));
    }
    // if (threadIdx.x == 0) {
    //     printf("block:%d, n_block_max:%d, n_block_min:%d, binfo.actual_seqlen_k:%d, kBlockN:%d, n_blocks_per_split:%d, num_n_splits:%d,\n",
    //         blockIdx.x, n_block_max, n_block_min, binfo.actual_seqlen_k, kBlockN, n_blocks_per_split, num_n_splits);
    // }

    // [deprecated] never has n_block_min >= n_block_max in tile scheduler mode
    // if have_zero_seqlen_k, n_block_max = n_block_min = 0
    if (have_zero_seqlen_k) n_block_max = max(1, n_block_max);
    assert(n_block_min < n_block_max);
    static_assert(Kernel_traits::kBlockNPagedPerAiuLoad == kBlockN);

    // We iterate over the blocks in reverse order. This is because the last block is the only one
    // that needs masking when we read K and V from global memory. Moreover, iterating in reverse
    // might save us 1 register (we just need n_block instead of both n_block and n_block_max).

    // We move K and V to the last block.
    const int bidb_cache = bidb;
    const int *block_table = params.block_table != nullptr ? params.block_table + bidb * params.block_table_batch_stride : nullptr ;
    const int64_t *hllm_block_table = params.block_table == nullptr ? params.hllm_block_table + bidb * params.block_table_batch_stride : nullptr;
    const int block_table_idx = (n_block_max - 1) * kBlockN / params.page_block_size;
    const int block_table_offset = (n_block_max - 1) * kBlockN - block_table_idx * params.page_block_size;
    const index_t row_offset_k = have_zero_seqlen_k ? (index_t)0 :
        (block_table != nullptr
            ? __ldg(block_table + block_table_idx) * params.k_batch_stride + block_table_offset * params.k_row_stride + (bidh / params.h_h_k_ratio) * params.k_head_stride
            : block_table_offset * params.k_row_stride + (bidh / params.h_h_k_ratio) * params.k_head_stride);
    // const index_t row_offset_v = block_table[block_table_idx] * params.v_batch_stride + block_table_offset * params.v_row_stride + (bidh / params.h_h_k_ratio) * params.v_head_stride;

    Tensor mQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.q_ptr)
                                          + binfo.q_offset(params.q_batch_stride, params.q_row_stride, bidb)),
                            make_shape(binfo.actual_seqlen_q, params.h, params.d),
                            make_stride(params.q_row_stride, params.q_head_stride, _1{}));
    Tensor gQ = local_tile(make_mix_tensor_like(mQ(_, bidh, _)), Shape<Int<kBlockM>, Int<kHeadDim>>{},
                           make_coord(m_block, 0));  // (kBlockM, kHeadDim)
    Tensor gK = make_tensor(make_gmem_ptr(
                                block_table != nullptr || have_zero_seqlen_k
                                    ? reinterpret_cast<Element *>(params.k_ptr)
                                    : reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx))) + row_offset_k,
                            Shape<Int<kBlockN>, Int<kHeadDim>>{},
                            make_stride(params.k_row_stride, _1{}));;

    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)),
                            typename Kernel_traits::SmemLayoutQ{});
    Tensor sK = make_tensor(sQ.data() + (Kernel_traits::Share_Q_K_smem ? 0 : size(sQ)), typename Kernel_traits::SmemLayoutK{});

    //use k/v shared
    Tensor sV = make_tensor(sK.data() + size(sK), typename Kernel_traits::SmemLayoutV{});

    Tensor sVtNoSwizzle = make_tensor(sV.data().get(), typename Kernel_traits::SmemLayoutVtransposedNoSwizzle{});

    // double shared memory for k/v cache.
    Tensor sK_double = make_tensor(sK.data() + size(sK), typename Kernel_traits::SmemLayoutK{});

    Tensor sVt = make_tensor(sK.data(), typename Kernel_traits::SmemLayoutVtransposed{});
    Tensor sVt_double = make_tensor(sK_double.data(), typename Kernel_traits::SmemLayoutVtransposed{});

    typename Kernel_traits::GmemTiledCopyQ gmem_tiled_copy_Q;
    typename Kernel_traits::GmemTiledCopyQK gmem_tiled_copy_K;

    auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);
    auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(tidx);

    Tensor tQgQ = gmem_thr_copy_Q.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);
    Tensor tKgK = gmem_thr_copy_K.partition_S(gK);  // (KCPY, KCPY_N, KCPY_K)
    Tensor tKsK = gmem_thr_copy_K.partition_D(sK);

    // Tensor tKsK_double = gmem_tiled_copy_K.partition_D(sK_double);

    typename Kernel_traits::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor tSrQ  = thr_mma.partition_fragment_A(sQ);                           // (MMA,MMA_M,MMA_K)
    Tensor tSrK  = thr_mma.partition_fragment_B(sK);                           // (MMA,MMA_N,MMA_K)
    Tensor tOrVt  = thr_mma.partition_fragment_B(sVtNoSwizzle);                // (MMA, MMA_K,MMA_N)

    // Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K
    Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K

    //
    // Copy Atom retiling
    //

#if USE_AIU
#if ACOMPUTE_VERSION == 10000
    int aiu_offset_q = 0;
    gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, binfo.actual_seqlen_q, params.q_row_stride, kBlockM, Kernel_traits::kBlockKSmem, aiu_offset_q};
#else
    gmem_tiled_copy_Q.desc_.init(nullptr, binfo.actual_seqlen_q, params.d, params.q_row_stride);
#endif
    const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
    const int tid_thread_slice = warp_idx * 32;
#else
    const int tid_thread_slice = tidx;
#endif

    // auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    // auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    // Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomQ{}, tiled_mma);
    // FIXME: the use of "tidx" causes v.mov.v2s, but the bugfix causes perf regression.
    // auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tid_thread_slice);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ));

    // PREDICATES
    //
    // Construct identity layout for sQ and sK
    Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    // Tensor cKV = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));    // (BLK_N,BLK_K) -> (blk_n,blk_k)
    Tensor cK = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));    // (BLK_N,BLK_K) -> (blk_n,blk_k)

    // Repeat the partitioning with identity layouts
    Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    // Tensor tKVcKV = gmem_tiled_copy_QKV.partition_S(cKV);   // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)
    Tensor tKcK = gmem_thr_copy_Q.partition_S(cK);   // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)

    // Allocate predicate tensors for k
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
    // Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsK)));
    Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));

    // Prologue
    // We don't need to clear the sQ smem tiles since we'll only write out the valid outputs
    // FIXME: Is_even_MN should be false ?
    flash::copy<true, true>(gmem_tiled_copy_Q, tQgQ, tQsQ, tQcQ, tQpQ,
                                        binfo.actual_seqlen_q - m_block * kBlockM);
    if (Kernel_traits::Is_Q_in_regs) {
        cute::cp_async_fence();
    }

    // load Q from tsm to verg and keep use.
    if (Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<0>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
        __syncthreads();
    }

    auto tKgK_data = tKgK.data();
    { // use new namespace to create mix tensor with the same name

    //////////////////////// switch to mix tensors start ////////////////////////

    typename Kernel_traits::GmemTiledCopyK gmem_tiled_copy_K;
    auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(tidx);

    Tensor tKgK = gmem_thr_copy_K.partition_S(make_mix_tensor_like(gK));  // (KCPY, KCPY_N, KCPY_K)
    Tensor tKsK = gmem_thr_copy_K.partition_D(sK);
    Tensor tKsK_double = gmem_thr_copy_K.partition_D(sK_double);

#if USE_AIU
#if ACOMPUTE_VERSION == 10000
    int aiu_offset_k = 0;
    gmem_tiled_copy_K.desc_ = AiuDesc{nullptr, kBlockN, params.k_row_stride, kBlockN, Kernel_traits::kBlockKSmem, aiu_offset_k};
#else
    gmem_tiled_copy_K.desc_.init(nullptr, kBlockN, params.d, params.k_row_stride);
#endif
    const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
    const int tid_thread_slice = warp_idx * 32;
#else
    const int tid_thread_slice = tidx;
#endif

    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomK{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tid_thread_slice);
    auto tSsK = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));

    auto tSsK_double = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK_double));

    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomVt{}, tiled_mma);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tid_thread_slice);

    auto tOsVt = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt));
    auto tOsVt_double = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt_double));

    int n_block = n_block_max - 1;

    // use kv_block_num to decide number.
    int kv_store_num = 0;
    int kv_load_num = 0;

    // We don't need to clear the sK smem tiles since we'll mask out the scores anyway.
    if (!have_zero_seqlen_k)
    flash::copy<Is_even_MN, true>(gmem_tiled_copy_K, tKgK, tKsK, tKcK, tKpK,
                                  binfo.actual_seqlen_k - n_block * kBlockN);
    kv_store_num++;
    cute::cp_async_fence();

    if (Kernel_traits::Is_Q_in_regs && !Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<1>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
    }

    clear(acc_o);

    flash::Softmax<MMA_ATOM_K_M * size<1>(acc_o)> softmax;
    flash::Mask mask(binfo.actual_seqlen_k, binfo.actual_seqlen_q);

    constexpr int n_masking_steps = (!Is_causal)
        ? 1
        : ((Is_even_MN && Is_causal) ? cute::ceil_div(kBlockM, kBlockN) : cute::ceil_div(kBlockM, kBlockN) + 1);

    #pragma unroll
    for (int masking_step = 0; masking_step < n_masking_steps; ++masking_step, --n_block) {
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
        clear(acc_s);

        // FIXME: bug: copy 0->wait 0->sync->copy 1->compute 0->wait 1->sync->copy 0->compute 1->...
        // bug perf regression in: copy 0->copy 1->wait 0->sync->compute 0->copy 0->wait 1->sync->compute 1 ->..., but
        flash::cp_async_wait<0>();
        __syncthreads();

        if (n_block > n_block_min) {
            auto tKsK_current = kv_store_num % 2 == 0 ? tKsK : tKsK_double;
            // Advance gK
            if (block_table == nullptr && hllm_block_table == nullptr) {
                tKgK.data() = tKgK.data() + (-int(kBlockN * params.k_row_stride));
            } else {
                const int block_table_idx_cur = n_block * kBlockN / params.page_block_size;
                const int block_table_offset_cur = n_block * kBlockN - block_table_idx_cur * params.page_block_size;
                const int block_table_idx_next = (n_block - 1) * kBlockN / params.page_block_size;
                const int block_table_offset_next =(n_block - 1) * kBlockN - block_table_idx_next * params.page_block_size;
                const index_t table_diff = block_table
                    ? (__ldg(block_table + block_table_idx_next) - __ldg(block_table +block_table_idx_cur)) * params.k_batch_stride
                    : reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx_next)) - reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx_cur));
                tKgK.data() = tKgK.data() + table_diff + (block_table_offset_next - block_table_offset_cur) * params.k_row_stride;
            }

            flash::copy</*Is_even_MN=*/true, true>(gmem_tiled_copy_K, tKgK, tKsK_current, tKcK, tKpK);
            // This cp_async_fence needs to be in the if block, otherwise the synchronization
            // isn't right and we get race conditions.
            cute::cp_async_fence();
            kv_store_num++;
            // flash::cp_async_wait<1>();
        // } else {
            // flash::cp_async_wait<0>();
        }
        // __syncthreads();


        // determine use kv buffer 0 or 1
        auto tSsK_current = kv_load_num % 2 == 0 ? tSsK : tSsK_double;
        auto tOsVt_current = kv_load_num % 2 == 0 ? tOsVt : tOsVt_double;

        if (!have_zero_seqlen_k)
        flash::gemm<Kernel_traits::Is_Q_in_regs>(
            acc_s, tSrQ, tSrK, tSsQ, tSsK_current, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
            smem_thr_copy_Q, smem_thr_copy_K
        );

        mask.template apply_mask<Is_causal, Is_even_MN>(
            acc_s, n_block * kBlockN, m_block * kBlockM + (tidx / 32) * MMA_ATOM_M + (tidx % 32) / 4, kNWarps * MMA_ATOM_M, params.ngroups
        );

        // We have key_padding_mask so we'll need to Check_inf
        masking_step == 0
            ? softmax.template softmax_rescale_o</*Is_first=*/true,  /*Check_inf=*/Is_causal || !Is_even_MN>(acc_s, acc_o, params.scale_softmax_log2)
            : softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/Is_causal || !Is_even_MN>(acc_s, acc_o, params.scale_softmax_log2);

#if defined(USE_PPU) && ACOMPUTE_VERSION == 10000
        Tensor rP = flash::convert_acc<Element>(acc_s);
        Tensor tOrP = make_tensor(rP.data(), make_layout(get<0>(tSrQ.layout()), get<1>(acc_s.layout()), get<2>(acc_s.layout())));
#else
        // Convert acc_s from fp32 to fp16/bf16
        Tensor rP = flash::convert_type<Element>(acc_s);
        // Reshape rP from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
        // if using m16n8k16 or (4, MMA_M, MMA_N) if using m16n8k8.
        Tensor tOrP = make_tensor(rP.data(), flash::convert_layout_acc_Aregs<Kernel_traits::TiledMma>(rP.layout()));
#endif
        if (!have_zero_seqlen_k)
        flash::gemm_rs(acc_o, tOrP, tOrVt, tOsVt_current, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
        kv_load_num++;

        // This check is at the end of the loop since we always have at least 1 iteration
        if (n_masking_steps > 1 && n_block <= n_block_min) {
            --n_block;
            break;
        }
    }

    // These are the iterations where we don't need masking on S
    for (; n_block >= n_block_min; --n_block) {
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
        clear(acc_s);

        // // FIXME: bug: copy 0->wait 0->sync->copy 1->compute 0->wait 1->sync->copy 0->compute 1->...
        // // bug perf regression in: copy 0->copy 1->wait 0->sync->compute 0->copy 0->wait 1->sync->compute 1 ->..., but
        flash::cp_async_wait<0>();
        __syncthreads();

        if (n_block > n_block_min) {
            // Advance gK
            auto tKsK_current = kv_store_num % 2 == 0 ? tKsK : tKsK_double;
            if (block_table == nullptr && hllm_block_table == nullptr) {
                tKgK.data() = tKgK.data() + (-int(kBlockN * params.k_row_stride));
            } else {
                const int block_table_idx_cur = n_block * kBlockN / params.page_block_size;
                const int block_table_offset_cur = n_block * kBlockN - block_table_idx_cur * params.page_block_size;
                const int block_table_idx_next = (n_block - 1) * kBlockN / params.page_block_size;
                const int block_table_offset_next =(n_block - 1) * kBlockN - block_table_idx_next * params.page_block_size;
                const index_t table_diff = block_table
                    ? (__ldg(block_table + block_table_idx_next) - __ldg(block_table +block_table_idx_cur)) * params.k_batch_stride
                    : reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx_next)) - reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx_cur));
                tKgK.data() = tKgK.data() + table_diff + (block_table_offset_next - block_table_offset_cur) * params.k_row_stride;
            }

            flash::copy</*Is_even_MN=*/true, true>(gmem_tiled_copy_K, tKgK, tKsK_current, tKcK, tKpK);
            // This cp_async_fence needs to be in the if block, otherwise the synchronization
            // isn't right and we get race conditions.
            cute::cp_async_fence();
            kv_store_num++;
        //     flash::cp_async_wait<1>();
        // } else {
        //     flash::cp_async_wait<0>();
        }
        // __syncthreads();
        // determine use kv buffer 0 or 1
        auto tSsK_current = kv_load_num % 2 == 0 ? tSsK : tSsK_double;
        auto tOsVt_current = kv_load_num % 2 == 0 ? tOsVt : tOsVt_double;

        flash::gemm<Kernel_traits::Is_Q_in_regs>(
            acc_s, tSrQ, tSrK, tSsQ, tSsK_current, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
            smem_thr_copy_Q, smem_thr_copy_K
        );

        softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/false>(acc_s, acc_o, params.scale_softmax_log2);
#if defined(USE_PPU) && ACOMPUTE_VERSION == 10000
        Tensor rP = flash::convert_acc<Element>(acc_s);
        Tensor tOrP = make_tensor(rP.data(), make_layout(get<0>(tSrQ.layout()), get<1>(acc_s.layout()), get<2>(acc_s.layout())));
#else
        // Convert acc_s from fp32 to fp16/bf16
        Tensor rP = flash::convert_type<Element>(acc_s);
        // Reshape rP from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
        // if using m16n8k16 or (4, MMA_M, MMA_N) if using m16n8k8.
        Tensor tOrP = make_tensor(rP.data(), flash::convert_layout_acc_Aregs<Kernel_traits::TiledMma>(rP.layout()));
#endif
        flash::gemm_rs(acc_o, tOrP, tOrVt, tOsVt_current, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
        kv_load_num++;
    }

    // sOaccum aliases the K/V smem: all warps must finish their last sVt reads
    // (final gemm_rs) before store() writes sOaccum. Same barrier as the
    // cross_cut path before its epilogue.
    __syncthreads();

    // Epilogue
    if (NoSplit) {
        store<Kernel_traits, false>(params, bidb, bidh, m_block, n_split_idx, smem_, acc_o, softmax);
    } else {
        store<Kernel_traits, true>(params, bidb, bidh, m_block, n_split_idx, smem_, acc_o, softmax);
    }
    } // new namespace end for the mix tensor
}

template<typename Kernel_traits, bool Is_causal, bool Is_even_MN, bool PageLargerThankBlockN, typename Params>
__forceinline__ __device__ void compute_attn_cross_cut_splitkv(const Params &params, const int bidb, const int bidh, const int m_block,
                                                               const int n_split_idx, const bool have_zero_seqlen_k,
                                                               const int n_block_min, int n_block_max,  const bool NoSplit) {

    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;

    // Shared memory.
    extern __shared__ char smem_[];

    // The thread index.
    const int tidx = threadIdx.x;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    constexpr int AtomLayoutQ = Kernel_traits::AtomLayoutQ;
    constexpr int AtomLayoutP = Kernel_traits::AtomLayoutP;
    constexpr bool USE_MMA_M8 = Kernel_traits::USE_MMA_M8;
    constexpr int MMA_ATOM_M = USE_MMA_M8 ? 8 : 16;
    constexpr int kStages = Kernel_traits::kStages;
    constexpr int kBlockMPagedPerAiuLoad = Kernel_traits::kBlockMPagedPerAiuLoad;
    constexpr int kBlockNPagedPerAiuLoad = Kernel_traits::kBlockNPagedPerAiuLoad;
    constexpr bool CvtGemm0SwzlLd = Kernel_traits::CvtGemm0SwzlLd;

    const BlockInfo</*Varlen=*/!Is_even_MN> binfo(params, bidb);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;

    //const int n_blocks_per_split = ((params.seqlen_k + kBlockN - 1) / kBlockN + num_n_splits - 1) / num_n_splits;
    //const int n_block_min = n_split_idx * n_blocks_per_split;
    //int n_block_max = std::min(cute::ceil_div(binfo.actual_seqlen_k, kBlockN), (n_split_idx + 1) * n_blocks_per_split);
    if (Is_causal) {
        n_block_max = std::min(n_block_max,
                               cute::ceil_div((m_block + 1) * kBlockM + binfo.actual_seqlen_k - binfo.actual_seqlen_q / params.ngroups, kBlockN));
    }

    // [deprecated] never has n_block_min >= n_block_max in tile scheduler mode
    // if have_zero_seqlen_k, n_block_max = n_block_min = 0
    if (have_zero_seqlen_k) n_block_max = max(1, n_block_max);
    assert(n_block_min < n_block_max);

    // We iterate over the blocks in reverse order. This is because the last block is the only one
    // that needs masking when we read K and V from global memory. Moreover, iterating in reverse
    // might save us 1 register (we just need n_block instead of both n_block and n_block_max).

    // We move K and V to the last block.
    const int bidb_cache = bidb;
    const int *block_table = params.block_table != nullptr ? params.block_table + bidb * params.block_table_batch_stride : nullptr ;
    const int64_t *hllm_block_table = params.block_table == nullptr ? params.hllm_block_table + bidb * params.block_table_batch_stride : nullptr;
    #define GET_BLOCK_INDEX(block_idx, table_idx) \
        ((block_idx) >= n_block_min && (block_table) ? __ldg(block_table + (table_idx)) : 0)

    int n_block = n_block_max - 1;
    // use kv_block_num to decide number.
    int kv_store_num = 0;
    int kv_load_num = 0;
    const int page_block_size = params.page_block_size;
    int block_table_idx = n_block * kBlockN / page_block_size;
    int block_table_offset = n_block * kBlockN - block_table_idx * page_block_size;
    int cur_block_table = have_zero_seqlen_k ? 0 : GET_BLOCK_INDEX(n_block, block_table_idx);

    index_t row_offset_k = cur_block_table * params.k_batch_stride
                         + block_table_offset * params.k_row_stride
                         + (bidh / params.h_h_k_ratio) * params.k_head_stride;

    const index_t row_offset_q = binfo.q_offset(params.q_batch_stride, params.q_row_stride, bidb)
        + m_block * kBlockM * params.q_row_stride + bidh * params.q_head_stride;
    Tensor gQ = make_mix_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q_ptr) + row_offset_q),
        Shape<Int<kBlockMPagedPerAiuLoad>, Int<Kernel_traits::kHeadDimRaw>>{}, make_stride(params.q_row_stride, _1{}));// (kBlockMPagedPerAiuLoad, kHeadDimRaw)

    Tensor gK = make_mix_tensor(make_gmem_ptr(block_table == nullptr && !have_zero_seqlen_k
                                ? reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx))
                                : reinterpret_cast<Element *>(params.k_ptr)) + row_offset_k,
                            Shape<Int<kBlockNPagedPerAiuLoad>, Int<Kernel_traits::kHeadDimRaw>>{},
                            make_stride(params.k_row_stride, _1{}));

    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)), typename Kernel_traits::SmemLayoutQ{});
    Tensor sQPagedforCopy = make_tensor(sQ.data(), typename Kernel_traits::SmemLayoutQPaged{});
    Tensor sK = make_tensor(sQ.data() + (Kernel_traits::Share_Q_K_smem ? 0 : size(sQPagedforCopy)), typename Kernel_traits::SmemLayoutKstages{});
    Tensor sKPagedforCopy = make_tensor(sK.data(), typename Kernel_traits::SmemLayoutKPagedstages{});
    Tensor sVt = make_tensor(sK.data(), typename Kernel_traits::SmemLayoutVtstage{});

    // sVtNoSwizzle
    Tensor sVtNoSwizzle = make_tensor(sK.data(), typename Kernel_traits::SmemLayoutVtransposedNoSwizzle{});

    Tensor sP = make_tensor(sKPagedforCopy.data() + size(sKPagedforCopy), typename Kernel_traits::SmemLayoutP{});
    // fp8-only non-swizzled view of sP (dead alias for bf16).
    Tensor sPNoSwizzle = make_tensor(sK.data() + size(sK), typename Kernel_traits::SmemLayoutPNoSwizzle{});

    Tensor smem_row_scale = make_tensor(make_smem_ptr(reinterpret_cast<float *>((sP.data() + size(sP)).get())),
        Shape<Int<kBlockM>>{}, Stride<_1>{});

    Tensor smem_row_via_warp = make_tensor(smem_row_scale.data() + size(smem_row_scale),
        Shape<Int<kBlockM>, Int<kNWarps/AtomLayoutQ>>{}, Stride<Int<kNWarps/AtomLayoutQ>, _1>{});

    typename Kernel_traits::GmemTiledCopyQ gmem_tiled_copy_Q;
    typename Kernel_traits::GmemTiledCopyK gmem_tiled_copy_K;

    auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);
    auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(tidx);

    Tensor tQgQ = gmem_thr_copy_Q.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);
    Tensor tQsQpaged = gmem_thr_copy_Q.partition_D(sQPagedforCopy);
    Tensor tKgK = gmem_thr_copy_K.partition_S(gK);  // (KCPY, KCPY_N, KCPY_K)
    Tensor tKsK = gmem_thr_copy_K.partition_D(sKPagedforCopy);

    typename Kernel_traits::TiledMmaS tiled_mma_s;
    auto thr_mma_s = tiled_mma_s.get_thread_slice(tidx);
    Tensor tSrQ  = thr_mma_s.partition_fragment_A(sQ);                           // (MMA,MMA_M,MMA_K)
    Tensor tSrK  = thr_mma_s.partition_fragment_B(sK(_, _, _0{}));               // (MMA,MMA_N,MMA_K)

    typename Kernel_traits::TiledMma tiled_mma_o;
    auto thr_mma_o = tiled_mma_o.get_thread_slice(tidx);
    Tensor tOrP = [&] {                                                         // (MMA,MMA_M,MMA_N)
        if constexpr (std::is_same_v<Element, cutlass::float_e4m3_t>) {
            return thr_mma_o.partition_fragment_A(sPNoSwizzle);
        } else {
            return thr_mma_o.partition_fragment_A(sP);
        }
    }();
    Tensor tOrVt  = thr_mma_o.partition_fragment_B(sVtNoSwizzle);                // (MMA, MMA_K,MMA_N)

    // Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K
    Tensor acc_o = partition_fragment_C(tiled_mma_o, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K

    //
    // Copy Atom retiling
    //
#if USE_AIU
#if ACOMPUTE_VERSION == 10000
    gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, binfo.actual_seqlen_q, params.q_row_stride, kBlockM, Kernel_traits::kBlockKSmem, 0};
    gmem_tiled_copy_K.desc_ = AiuDesc{nullptr, kBlockNPagedPerAiuLoad, params.k_row_stride, kBlockNPagedPerAiuLoad, Kernel_traits::kBlockKSmem, 0};
#else
    gmem_tiled_copy_Q.desc_.init(nullptr, binfo.actual_seqlen_q, params.d, params.q_row_stride);
    gmem_tiled_copy_K.desc_.init(nullptr, kBlockNPagedPerAiuLoad, params.d, params.k_row_stride);
#endif
    const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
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
    // Tensor cKV = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));    // (BLK_N,BLK_K) -> (blk_n,blk_k)
    Tensor cK = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));    // (BLK_N,BLK_K) -> (blk_n,blk_k)

    // Repeat the partitioning with identity layouts
    Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    // Tensor tKVcKV = gmem_tiled_copy_QKV.partition_S(cKV);   // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)
    Tensor tKcK = gmem_thr_copy_K.partition_S(cK);   // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)

    // Allocate predicate tensors for k
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
    // Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsK)));
    Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));

    auto smem_tiled_copy_S = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomS{},
                                               typename Kernel_traits::TiledMmaSPStore{});
    auto smem_thr_copy_S = smem_tiled_copy_S.get_thread_slice(tidx);
    Tensor tSsS = smem_thr_copy_S.partition_D(sP);

    auto smem_tiled_copy_P = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomP{}, tiled_mma_o);
    auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tidx);
    Tensor tOsP = [&] {
        if constexpr (std::is_same_v<Element, cutlass::float_e4m3_t>) {
            return smem_thr_copy_P.partition_S(make_mix_tensor_like(sPNoSwizzle));
        } else {
            return smem_thr_copy_P.partition_S(sP);
        }
    }();

    // Prologue
    // We don't need to clear the sQ smem tiles since we'll only write out the valid outputs
    if constexpr (CvtGemm0SwzlLd) {
        const int page_idx = warp_idx;
        const int seqlen_q_remain  = binfo.actual_seqlen_q - m_block * kBlockM - page_idx * kBlockMPagedPerAiuLoad;
        if (seqlen_q_remain > 0 && page_idx < size<3>(tQsQpaged)) { // size<2>(tQgQ) is 64/8
            int odd_pidx = page_idx & 1; // page_idx % 2;
            tQgQ.data() = tQgQ.data() + page_idx * params.q_row_stride * kBlockMPagedPerAiuLoad;
            auto tQsQ_current = tQsQpaged(_, _, 0, 0);
            gmem_tiled_copy_Q.desc_.dim_h = seqlen_q_remain;
            #pragma unroll
            for (int k = 0; k < size<2>(tQgQ); k += 2) { // size<2>(tQgQ) is 9
                // tQsQ_current.data() = tQsQpaged(_, _, 0, 0).data() + page_idx/2*(16*640) + (k+odd_pidx)*(16*64);
                int k_cvt = (2 * (k + odd_pidx)) % (size<2>(tQsQpaged));
                int page_idx_cvt = (page_idx & ~1) + (2 * (k + odd_pidx)) / (size<2>(tQsQpaged));
                tQsQ_current.data() = tQsQpaged(_, _, k_cvt, page_idx_cvt).data();
                cute::copy(gmem_tiled_copy_Q, tQgQ(_,_,k), tQsQ_current);
                // tQsQ_current.data() = tQsQ_current.data() + 8 * 64;
                tQsQ_current.data() = tQsQpaged(_, _, k_cvt + 1, page_idx_cvt).data();
                if (k + 1 < size<2>(tQgQ)) {
                    cute::copy(gmem_tiled_copy_Q, tQgQ(_,_,k+1), tQsQ_current);
                } else {
                    cute::copy(gmem_tiled_copy_Q, tQgQ(_,_,k), tQsQ_current);
                }
            }
        }
    } else {
        flash::copy<true, true>(gmem_tiled_copy_Q, tQgQ, tQsQ, tQcQ, tQpQ, binfo.actual_seqlen_q - m_block * kBlockM);
    }

    if (Kernel_traits::Is_Q_in_regs || Kernel_traits::QKV_FP8) { cute::cp_async_fence(); }

    if (Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<0>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
        __syncthreads();
    }

    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomK{}, tiled_mma_s);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tid_thread_slice);
    auto tSsK = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));

    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomVt{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tid_thread_slice);
    auto tOsVt = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt));

    int block_table_idx_nxt = block_table_idx;
    int block_table_offset_nxt = block_table_offset;
    index_t row_offset_k_nxt = row_offset_k;
    const int remain_k_offset = Is_even_MN ? kBlockN : binfo.actual_seqlen_k - (n_block_max - 1) * kBlockN;

    auto KV_load_kBlockN = [&](int const n_block_load, auto is_first_iter_type){
        static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
        auto tKsK_current = tKsK(_, _, _, 0, kv_store_num);
        if constexpr (Is_first_iter) {
            if (!have_zero_seqlen_k)
            flash::copy<Is_even_MN, true>(gmem_tiled_copy_K, tKgK, tKsK_current, tKcK, tKpK,
                                          binfo.actual_seqlen_k - n_block_load * kBlockN);
            kv_store_num = kv_store_num < kStages - 1 ? kv_store_num + 1 : 0;
        } else if (n_block_load >= n_block_min) {
            if (block_table) {
                tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr) + row_offset_k_nxt);
            } else if (hllm_block_table) {
                tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx_nxt)) + row_offset_k_nxt);
            } else {
                tKgK.data() = tKgK.data() + (-int(kBlockN * params.k_row_stride));
            }
            flash::copy</*Is_even_MN=*/true, true>(gmem_tiled_copy_K, tKgK, tKsK_current, tKcK, tKpK);
            kv_store_num = kv_store_num < kStages -1 ? kv_store_num + 1 : 0;
        }
        cute::cp_async_fence();
    };

    auto KV_load_Paged = [&](int const n_block_load, auto is_first_iter_type){
        static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
        if (n_block_load >= n_block_min) {
            for (int vv = 0; vv < size<3>(tKsK); vv ++) {
                auto tKsK_current = tKsK(_, _, _, vv, kv_store_num);
                const int seqlen_k_begin = n_block_load * kBlockN + vv * kBlockNPagedPerAiuLoad;
                if (Is_first_iter && seqlen_k_begin >= binfo.actual_seqlen_k) {
                    if constexpr (!Kernel_traits::QKV_FP8){
                        cute::clear(tKsK_current);
                    } else {
                        constexpr int kChunkElems = kBlockNPagedPerAiuLoad * kHeadDim;
                        zfill_smem_chunk<Element, kChunkElems, Kernel_traits::kNThreads>(
                          sK.data().get() + (kv_store_num * (kBlockN / kBlockNPagedPerAiuLoad) + vv) * kChunkElems,
                          tidx);
                    }
                    continue;
                }
                const int block_table_idx_paged = seqlen_k_begin / page_block_size;
                const int block_table_offset_paged = seqlen_k_begin - block_table_idx_paged * page_block_size;
                const index_t row_offset_k_page = block_table_offset_paged * params.k_row_stride
                                                + (bidh / params.h_h_k_ratio) * params.k_head_stride;
                if (block_table) {
                    tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr)
                        + GET_BLOCK_INDEX(n_block_load, block_table_idx_paged) * params.k_batch_stride + row_offset_k_page);
                } else if (hllm_block_table) {
                    tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx_paged))
                        + row_offset_k_page);
                } else {
                    tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr) + row_offset_k_page);
                }

                if (!have_zero_seqlen_k)
                flash::copy<!Is_first_iter || Is_even_MN, true>(gmem_tiled_copy_K, tKgK,
                    tKsK_current, tKcK, tKpK, binfo.actual_seqlen_k - seqlen_k_begin);
            }
            kv_store_num = kv_store_num < kStages -1 ? kv_store_num + 1 : 0;
        }
        cute::cp_async_fence();
    };

    auto KV_load_Gemm0SwzlLd = [&](int const n_block_load, auto is_first_iter_type){
        static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
        const int wid = warp_idx;
        if constexpr (Is_first_iter) {
            if (wid < size<3>(tKsK)) {
                auto tKsK_current = tKsK(_, _, _, wid, kv_store_num);
                if (block_table) {
                    tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr)
                        + row_offset_k_nxt + wid * kBlockNPagedPerAiuLoad * params.k_row_stride);
                } else if (hllm_block_table) {
                    tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx_nxt))
                         + row_offset_k_nxt + wid * kBlockNPagedPerAiuLoad * params.k_row_stride);
                } else {
                    tKgK.data() = tKgK.data() +  wid * kBlockNPagedPerAiuLoad * params.k_row_stride;
                }
                // FIXME: how to clear(tKsK_current) ?
                // if (remain_k_offset - wid * kBlockNPagedPerAiuLoad <= 0) {
                //     // cute::clear(tKsK_current);
                //     cute::clear(sKPagedforCopy(_, _, wid, kv_store_num));
                // } else
                if (!have_zero_seqlen_k && remain_k_offset - wid * kBlockNPagedPerAiuLoad > 0)
                flash::aiu_copy_gemm0swzlld<Is_even_MN>(gmem_tiled_copy_K, tKgK, tKsK_current, remain_k_offset - wid * kBlockNPagedPerAiuLoad);
            }
            kv_store_num = kv_store_num < kStages - 1 ? kv_store_num + 1 : 0;
        }  else if (n_block_load >= n_block_min) {
            if (wid < size<3>(tKsK)) {
                auto tKsK_current = tKsK(_, _, _, wid, kv_store_num);
                if (block_table) {
                    tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr)
                        + row_offset_k_nxt + wid * kBlockNPagedPerAiuLoad * params.k_row_stride);
                } else if (hllm_block_table) {
                    tKgK.data().ptr_ = make_gmem_ptr(reinterpret_cast<Element *>(__ldg(hllm_block_table + block_table_idx_nxt))
                         + row_offset_k_nxt + wid * kBlockNPagedPerAiuLoad * params.k_row_stride);
                } else {
                    tKgK.data() = tKgK.data() + (-int(kBlockN * params.k_row_stride) + wid * kBlockNPagedPerAiuLoad * params.k_row_stride);
                }
                flash::aiu_copy_gemm0swzlld<true>(gmem_tiled_copy_K, tKgK, tKsK_current);
            }
            kv_store_num = kv_store_num < kStages - 1 ? kv_store_num + 1 : 0;
        }
        cute::cp_async_fence();
    };

    auto KV_load = [&](int const n_block_load, auto is_first_iter_type){
        if constexpr (CvtGemm0SwzlLd) {
            KV_load_Gemm0SwzlLd(n_block_load, is_first_iter_type);
        } else if constexpr (PageLargerThankBlockN) {
            KV_load_kBlockN(n_block_load, is_first_iter_type);
        } else {
            KV_load_Paged(n_block_load, is_first_iter_type);
        }
    };

    KV_load(n_block, cute::true_type{});

    block_table_idx_nxt = (n_block - 1) * kBlockN / page_block_size;
    block_table_offset_nxt = (n_block - 1) * kBlockN - block_table_idx_nxt * page_block_size;
    int nxt_block_table = GET_BLOCK_INDEX((n_block - 1), block_table_idx_nxt);
    row_offset_k_nxt = nxt_block_table * params.k_batch_stride
                     + block_table_offset_nxt * params.k_row_stride
                     + (bidh / params.h_h_k_ratio) * params.k_head_stride;

    // fp8 - keep the first 9 of Q's MMA_K=20 (kHeadDim/32) k-steps in registers,
    // stream the rest. Cost: 4 regs/thread per kept step, avoiding register spills.
    // 0 = disabled: non-fp8 / paged-KV tiers stream all steps.
    constexpr int QKeepStepsInRegs = (Kernel_traits::QKV_FP8 && !Kernel_traits::Is_Q_in_regs && kBlockNPagedPerAiuLoad == kBlockN) ? 9 : 0;
    auto preload_q_steps = [&](auto k_steps) {
        Tensor tSrQ_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_view));
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < decltype(k_steps)::value; ++i) {
            cute::copy(smem_tiled_copy_Q, tSsQ(_, _, i), tSrQ_view(_, _, i));
        }
    };
    if (Kernel_traits::Is_Q_in_regs && !Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<1>();
        __syncthreads();
        preload_q_steps(size<2>(tSrQ));
    }

    // Same predicate as the mainloop gemm path -- gemm_pagedkv would clobber the preloaded Q slots.
    if constexpr (QKeepStepsInRegs > 0) {
        flash::cp_async_wait<1>();
        __syncthreads();
        preload_q_steps(Int<QKeepStepsInRegs>{});
    }

    // #pragma unroll
    // for(int stage = 1; stage < kStages-1; stage ++) {
    if constexpr (kStages == 3) {
        KV_load(n_block - 1, cute::false_type{});
        block_table_idx_nxt = (n_block - 2) * kBlockN / page_block_size;
        nxt_block_table = GET_BLOCK_INDEX((n_block - 2), block_table_idx_nxt);
        block_table_offset_nxt = (n_block - 2) * kBlockN - block_table_idx_nxt * page_block_size;
        row_offset_k_nxt = nxt_block_table * params.k_batch_stride
                         + block_table_offset_nxt * params.k_row_stride
                         + (bidh / params.h_h_k_ratio) * params.k_head_stride;
    }

    clear(acc_o);

    flash::SoftmaxBetweenWarps<USE_MMA_M8, kBlockM, AtomLayoutQ, AtomLayoutP, kNWarps/AtomLayoutQ> softmax;
    flash::Mask mask(binfo.actual_seqlen_k, binfo.actual_seqlen_q);

    constexpr int n_masking_steps = (!Is_causal)
        ? 1
        : ((Is_even_MN && Is_causal) ? cute::ceil_div(kBlockM, kBlockN) : cute::ceil_div(kBlockM, kBlockN) + 1);

    // fp8 keeps Q's leading k-steps in registers; bf16 streams Q as before.
    auto qk_gemm = [&](auto& acc_s, int kv_stage) {
        if constexpr (Kernel_traits::QKV_FP8 && QKeepStepsInRegs > 0) {
            flash::gemm_qstep_keep<QKeepStepsInRegs>(acc_s, tSrQ, tSrK, tSsQ, tSsK(_, _, _, kv_stage),
                tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K);
        } else {
            flash::gemm<Kernel_traits::Is_Q_in_regs>(acc_s, tSrQ, tSrK, tSsQ, tSsK(_, _, _, kv_stage),
                tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K);
        }
    };

    #pragma unroll
    for (int masking_step = 0; masking_step < n_masking_steps; ++masking_step, --n_block) {
        Tensor acc_s = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
        clear(acc_s);

        if (masking_step > 0){
            __syncthreads();
        }

        KV_load(n_block - kStages + 1, cute::false_type{});
        flash::cp_async_wait<kStages-1>();
        __syncthreads();

        block_table_idx_nxt = (n_block - kStages) * kBlockN / page_block_size;
        nxt_block_table = GET_BLOCK_INDEX((n_block - kStages), block_table_idx_nxt);
        block_table_offset_nxt = (n_block - kStages) * kBlockN - block_table_idx_nxt * page_block_size;

        if (!have_zero_seqlen_k)
        (CvtGemm0SwzlLd || PageLargerThankBlockN)
            ? qk_gemm(acc_s, kv_load_num)
            : flash::gemm_pagedkv<kBlockNPagedPerAiuLoad, kBlockNPagedPerAiuLoad*kHeadDim, 1,
                Kernel_traits::Is_Q_in_regs>(acc_s, tSrQ, tSrK, tSsQ, tSsK(_, _, _, kv_load_num),
                tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K);


        // const int warp_id = threadIdx.x  / 32;
        // const int line_id = threadIdx.x % 32;
        // const int warp_id_m = warp_id % AtomLayoutQ;
        // const int warp_id_n = warp_id / AtomLayoutQ;
        // const int warp_id_p = warp_id % AtomLayoutP;
        // MMA_N_S = 1

        constexpr int MMA_N_S = kBlockN / decltype(typename Kernel_traits::TiledMmaS{}.template tile_size_mnk<1>())::value;
        mask.template apply_mask<Is_causal, Is_even_MN>(
            acc_s, n_block * kBlockN + (tidx / 32 / AtomLayoutQ) * MMA_N_S * 16,
            m_block * kBlockM + (tidx / 32) % AtomLayoutQ * MMA_ATOM_M + (tidx % 32) / 4,
            AtomLayoutQ * MMA_ATOM_M, params.ngroups
        );

        masking_step == 0
            ? softmax.template softmax_rescale_per_warp</*Is_first=*/true,  /*Check_inf=*/Is_causal || !Is_even_MN>(acc_s, smem_row_via_warp, smem_row_scale, params.scale_softmax_log2)
            : softmax.template softmax_rescale_per_warp</*Is_first=*/false, /*Check_inf=*/Is_causal || !Is_even_MN>(acc_s, smem_row_via_warp, smem_row_scale, params.scale_softmax_log2);

        Tensor rS = flash::convert_type<Element>(acc_s);
        Tensor tSaS = smem_thr_copy_S.retile_S(rS);     // ((Atom,AtomNum), MMA_N, MMA_N)

        cute::copy(smem_tiled_copy_S, tSaS, tSsS);
        __syncthreads();

        // row_offset_k_nxt move here to avoid Stall Memory Dependency of  s.wait sldcnt(0).
        row_offset_k_nxt = nxt_block_table * params.k_batch_stride
                         + block_table_offset_nxt * params.k_row_stride
                         + (bidh / params.h_h_k_ratio) * params.k_head_stride;

        if (masking_step > 0) {
            softmax.template softmax_rescale_o(acc_o, smem_row_scale);
        }

        if (!have_zero_seqlen_k) {
            if constexpr (Kernel_traits::QKV_FP8) {
                flash::gemm_pv_fp8_vdirect<Kernel_traits>(acc_o, tOrP, tOrVt, tOsP,
                    sK.data().get(), kv_load_num, tiled_mma_o, smem_tiled_copy_P, smem_thr_copy_P);
            } else if (masking_step == 0 && CvtGemm0SwzlLd) {
                // FIXME: to avoid cute::clear(sK)
                flash::gemm_pv_offset(acc_o, tOrP, tOrVt, tOsP, tOsVt(_, _, _, kv_load_num), tiled_mma_o,
                    smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V, remain_k_offset);
            } else {
                (CvtGemm0SwzlLd || PageLargerThankBlockN)
                    ? flash::gemm(acc_o, tOrP, tOrVt, tOsP, tOsVt(_, _, _, kv_load_num),
                         tiled_mma_o, smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V)
                    : flash::gemm_pagedkv<kBlockNPagedPerAiuLoad, kBlockNPagedPerAiuLoad*kHeadDim, 0>(
                        acc_o, tOrP, tOrVt, tOsP, tOsVt(_, _, _, kv_load_num), tiled_mma_o,
                        smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V);
            }
        }
        kv_load_num = kv_load_num < kStages -1 ? kv_load_num + 1 : 0;

        // This check is at the end of the loop since we always have at least 1 iteration
        if (n_masking_steps > 1 && n_block <= n_block_min) {
            --n_block;
            break;
        }
    }

    // These are the iterations where we don't need masking on S
    for (; n_block >= n_block_min; --n_block) {
        Tensor acc_s = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
        clear(acc_s);
        __syncthreads();

        KV_load(n_block - kStages + 1, cute::false_type{});
        flash::cp_async_wait<kStages-1>();
        __syncthreads();

        block_table_idx_nxt = (n_block - kStages) * kBlockN / page_block_size;
        nxt_block_table = GET_BLOCK_INDEX((n_block - kStages), block_table_idx_nxt);
        // block_table_offset_nxt = (n_block - kStages) * kBlockN - block_table_idx_nxt * page_block_size;

        (CvtGemm0SwzlLd || PageLargerThankBlockN)
            ? qk_gemm(acc_s, kv_load_num)
            : flash::gemm_pagedkv<kBlockNPagedPerAiuLoad, kBlockNPagedPerAiuLoad*kHeadDim, 1,
                Kernel_traits::Is_Q_in_regs>(acc_s, tSrQ, tSrK, tSsQ, tSsK(_, _, _, kv_load_num),
                tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K);

        softmax.template softmax_rescale_per_warp</*Is_first=*/false,  /*Check_inf=*/false>(
            acc_s, smem_row_via_warp, smem_row_scale, params.scale_softmax_log2);
        Tensor rS = flash::convert_type<Element>(acc_s);
        Tensor tSaS = smem_thr_copy_S.retile_S(rS);
        cute::copy(smem_tiled_copy_S, tSaS, tSsS);
        __syncthreads();

        // row_offset_k_nxt = nxt_block_table * params.k_batch_stride
        //                  + block_table_offset_nxt * params.k_row_stride
        //                  + (bidh / params.h_h_k_ratio) * params.k_head_stride;

        softmax.template softmax_rescale_o(acc_o, smem_row_scale);
        if constexpr (Kernel_traits::QKV_FP8) {
            flash::gemm_pv_fp8_vdirect<Kernel_traits>(acc_o, tOrP, tOrVt, tOsP,
                sK.data().get(), kv_load_num, tiled_mma_o, smem_tiled_copy_P, smem_thr_copy_P);
        } else {
            (CvtGemm0SwzlLd || PageLargerThankBlockN)
                ? flash::gemm(acc_o, tOrP, tOrVt, tOsP, tOsVt(_, _, _, kv_load_num), tiled_mma_o,
                    smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V)
                : flash::gemm_pagedkv<kBlockNPagedPerAiuLoad, kBlockNPagedPerAiuLoad*kHeadDim, 0>(
                    acc_o, tOrP, tOrVt, tOsP, tOsVt(_, _, _, kv_load_num), tiled_mma_o,
                    smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V);
        }

        // FIXME: row_offset_k_nxt move here to avoid Stall Memory Dependency
        block_table_offset_nxt = (n_block - kStages) * kBlockN - block_table_idx_nxt * page_block_size;
        row_offset_k_nxt = nxt_block_table * params.k_batch_stride
                         + block_table_offset_nxt * params.k_row_stride
                         + (bidh / params.h_h_k_ratio) * params.k_head_stride;
        kv_load_num = kv_load_num < kStages -1 ? kv_load_num + 1 : 0;
    }

    if (NoSplit) {
        softmax.template normalize_softmax_lse_per_warp<false>(smem_row_via_warp, smem_row_scale, params.scale_softmax);
    } else {
        softmax.template normalize_softmax_lse_per_warp<true>(smem_row_via_warp, smem_row_scale, params.scale_softmax);
    }
    __syncthreads();
    softmax.template softmax_rescale_o(acc_o, smem_row_scale);

    // Epilogue
    if (NoSplit) {
        store<Kernel_traits, false, true>(params, bidb, bidh, m_block, n_split_idx, smem_, acc_o, softmax);
    } else {
        store<Kernel_traits, true, true>(params, bidb, bidh, m_block, n_split_idx, smem_, acc_o, softmax);
    }
}

template<typename Kernel_traits, bool CrossCut>
inline constexpr bool kUseSm80CpAsyncM16 =
    !CrossCut && !Kernel_traits::USE_MMA_M8 &&
    Kernel_traits::kBlockM == 16 && Kernel_traits::kBlockN == 16 &&
    Kernel_traits::kNWarps == 4 &&
    Kernel_traits::kHeadDimRaw == 576 && Kernel_traits::kHeadDimV == 512 &&
    std::is_same_v<typename Kernel_traits::InputT, cutlass::bfloat16_t>;

struct alignas(2048) CpAsyncM16N16Smem {
    cutlass::bfloat16_t sK[2][9][16 * 64]; // 36 KiB (2048B-aligned cubes for PPU0010_TSM_LD_SWZL)
    cutlass::bfloat16_t sP[16 * 16];       // 512 B
    float sS_k[4][16 * 20];                // 5 KiB (stride-20 -> 0 bank conflicts)
    float sScale[16];
    float sFinalScale[16];
    alignas(4) uint8_t sNeedScale[4];
};

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
__device__ __forceinline__ int cp16_aiu_swz_off(int row, int vec8) {
    const int slice_idx = vec8 >> 1;
    const int vec_in_slice = vec8 & 1;
    const int slice_start_vec = (((slice_idx & 1) << 1) + ((slice_idx & 2) >> 1)) * 2;
    const int line_idx = row >> 2;
    const int swz1 = ((row & 3) * 2 + vec_in_slice) ^ (line_idx & 1);
    const int swz2 = (swz1 + slice_start_vec) & 7;
    return (slice_idx * 32 + line_idx * 8 + swz2) * 8;
}

__device__ __forceinline__ int cp16_swz_p16(int row, int col) {
    return row * 16 + (col ^ ((row & 1) << 3));
}

__device__ __forceinline__ uint32_t cp16_pack_bf162(float x, float y) {
    const auto raw = FLASH_MLA_FLOATS2BF162_RN(x, y);
    uint32_t u;
    __builtin_memcpy(&u, &raw, 4);
    return u;
}

__device__ __forceinline__ void cp16_shuffle_c4_to_bf162_pairs(
    float e0, float e1, float e2, float e3, int lane4, uint32_t &pair0, uint32_t &pair1) {
    const uint32_t lo = cp16_pack_bf162(e0, e1);
    const uint32_t hi = cp16_pack_bf162(e2, e3);
    const bool odd = (lane4 & 1) != 0;
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd ? lo : hi, 1);
    const uint32_t a = odd ? peer : lo;
    const uint32_t b = odd ? hi : peer;
    pair0 = (a & 0xffffu) | ((b & 0xffffu) << 16);
    pair1 = (a >> 16) | (b & 0xffff0000u);
}

__device__ __forceinline__ void cp16_mma_16x16x16(float (&c)[8], const uint32_t (&a)[4], const uint32_t (&b)[4]) {
    asm volatile(
        "ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]));
}

__device__ __forceinline__ void cp16_async_16b(uint32_t smem_addr, const void *gmem_ptr) {
    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp16_ldsm_n(const cutlass::bfloat16_t *ptr, uint32_t (&dst)[4]) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ppu.tc01.ex.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]) : "r"(sa));
}

__device__ __forceinline__ void cp16_load_k_swzl(uint32_t (&dst)[4], cutlass::bfloat16_t *cube_base, int sub) {
    PPU0010_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, false, 4>()(
        reinterpret_cast<int *>(dst), cube_base, 0, 16, sub * 32);
}

__device__ __forceinline__ void cp16_load_vt_swzl(uint32_t (&dst)[4], cutlass::bfloat16_t *cube_base, int sub) {
    PPU0010_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, true, 4>()(
        reinterpret_cast<int *>(dst), cube_base, 0, 16, sub * 32);
}

// 810E high-occupancy 6-CTA/CU (4 warps, 43 KiB SMEM) M<=16 dense decode path.
// cp.async 16B writes directly into PPU0010 AIU-swizzle layout so QK and PV both use
// full-rate PPU0010_TSM_LD_SWZL instead of half-rate ex.ldmatrix.trans.
__device__ __forceinline__ void compute_attn_cpasync_m16n16_sm80(const Flash_fwd_params &p) {
    using Bf16 = cutlass::bfloat16_t;
    constexpr int kV = 512;
    constexpr int kThreads = 128;
    extern __shared__ __align__(2048) char workspace[];
    auto &s = *reinterpret_cast<CpAsyncM16N16Smem *>(workspace);

    const int tid = threadIdx.x;
    const int warp = __ppu_read_firstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane4 = lane & 3;
    const int g8 = lane >> 2;
    const int k_base = __ppu_read_firstlane(warp * 9);

    const int sm_row = tid >> 3;
    const int sm_l8 = tid & 7;
    const int sm_c0 = sm_l8 * 2;

    const int cp_row = tid >> 3;
    const int cp_vec8 = tid & 7;
    const int cp_c8 = cp_vec8 * 8;
    const int cp_swz_off = cp16_aiu_swz_off(cp_row, cp_vec8);

    const int head = __ppu_read_firstlane(blockIdx.y);
    const int *metadata = p.tile_scheduler_metadata_ptr + blockIdx.z * TileSchedulerMetaDataSize;
    const int4 bounds = __ldg(reinterpret_cast<const int4 *>(metadata));
    const int b_start = __ppu_read_firstlane(bounds.x);
    const int b_end = __ppu_read_firstlane(bounds.z);
    if (b_start >= p.b) return;
    const int initial_split = __ppu_read_firstlane(metadata[4]);
    const float sl2 = p.scale_softmax_log2;
    const int qrows = __ppu_read_firstlane(min(16, p.seqlen_q));

    #pragma unroll 1
    for (int batch = b_start; batch <= b_end; ++batch) {
        const int len = __ppu_read_firstlane(__ldg(p.cu_seqlens_k + batch));
        const int total_tiles = __ppu_read_firstlane(cute::ceil_div(len, 16));
        const bool first_batch = (batch == b_start);
        const int first_u = __ppu_read_firstlane(first_batch ? __ppu_read_firstlane(bounds.y) / 16 : 0);
        int end = __ppu_read_firstlane((batch == b_end) ? cute::ceil_div(__ppu_read_firstlane(bounds.w), 16) : total_tiles);
        const bool whole = __ppu_read_firstlane(first_u == 0 && end == total_tiles);
        const int right = __ppu_read_firstlane(p.is_causal ? len - p.q_orig + (qrows - 1) / p.ngroups + 1 : len);
        end = __ppu_read_firstlane(min(end, cute::ceil_div(max(right, 0), 16)));
        const int left = __ppu_read_firstlane(p.is_causal ? len - p.q_orig + 1 : len);
        const int num_tiles = __ppu_read_firstlane(max(0, end - first_u));

        if (num_tiles == 0) {
            const int split = __ppu_read_firstlane(first_batch ? initial_split : 0);
            const int base = __ppu_read_firstlane(whole ? batch : __ldg(p.num_splits_ptr + batch) + split);
            const int64_t lse_base = (int64_t(base) * p.h + head) * p.seqlen_q;
            if (tid < qrows) {
                auto *lse = static_cast<float *>(whole ? p.softmax_lse_ptr : p.softmax_lseaccum_ptr);
                lse[lse_base + tid] = whole ? INFINITY : -INFINITY;
            }
            if (whole) {
                auto *dst = static_cast<Bf16 *>(p.o_ptr) + int64_t(batch) * p.o_batch_stride
                            + int64_t(head) * p.o_head_stride;
                for (int i = tid; i < qrows * kV; i += kThreads) {
                    dst[int64_t(i / kV) * p.o_row_stride + (i % kV)] = Bf16(0.0f);
                }
            } else {
                auto *dst = static_cast<float *>(p.oaccum_ptr) + lse_base * kV;
                for (int i = tid; i < qrows * kV; i += kThreads) dst[i] = 0.0f;
            }
            if (batch < b_end) __syncthreads();
            continue;
        }

        const auto *table = p.block_table + int64_t(batch) * p.block_table_batch_stride;
        const auto *k_head_base = static_cast<const Bf16 *>(p.k_ptr) + int64_t(head) * p.k_head_stride;

        {
            const auto *q_base = static_cast<const Bf16 *>(p.q_ptr)
                                 + int64_t(batch) * p.q_batch_stride
                                 + int64_t(head) * p.q_head_stride;
            if (cp_row < qrows) {
                const Bf16 *q_src = q_base + int64_t(cp_row) * p.q_row_stride + cp_c8;
                #pragma unroll
                for (int d = 0; d < 9; ++d) {
                    cp16_async_16b(static_cast<uint32_t>(__cvta_generic_to_shared(&s.sK[0][d][cp_swz_off])),
                                   q_src + d * 64);
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int d = 0; d < 9; ++d) *reinterpret_cast<uint4 *>(&s.sK[0][d][cp_swz_off]) = z;
            }
        }
        asm volatile("ppu.cp.async.commit_group;\n ppu.cp.async.wait_group 0;\n");
        __syncthreads();

        uint32_t rQ[9][4];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int ka = k_base + i;
            cp16_load_k_swzl(rQ[i], s.sK[0][ka >> 2], ka & 3);
        }
        __syncthreads();

        const int64_t k_batch_stride = p.k_batch_stride;
        const int k_row_stride = __ppu_read_firstlane(int(p.k_row_stride));
        const int k_row_off = cp_row * k_row_stride + cp_c8;
        auto issue_k = [&](int tile16, int stg) {
            const int pg = __ppu_read_firstlane(__ldg(table + (tile16 >> 2)));
            const int tile_off = __ppu_read_firstlane((tile16 & 3) * 16 * k_row_stride);
            const Bf16 *src = k_head_base + int64_t(pg) * k_batch_stride + tile_off + k_row_off;
            if (__builtin_expect(__ppu_read_firstlane((tile16 + 1) * 16 <= len), 1)) {
                #pragma unroll
                for (int d = 0; d < 9; ++d) {
                    cp16_async_16b(static_cast<uint32_t>(__cvta_generic_to_shared(&s.sK[stg][d][cp_swz_off])),
                                   src + d * 64);
                }
            } else if (tile16 * 16 + cp_row < len) {
                #pragma unroll
                for (int d = 0; d < 9; ++d) {
                    cp16_async_16b(static_cast<uint32_t>(__cvta_generic_to_shared(&s.sK[stg][d][cp_swz_off])),
                                   src + d * 64);
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int d = 0; d < 9; ++d) *reinterpret_cast<uint4 *>(&s.sK[stg][d][cp_swz_off]) = z;
            }
            asm volatile("ppu.cp.async.commit_group;\n");
        };

        issue_k(first_u, 0);

        float rO[8][8];
        #pragma unroll
        for (int vt = 0; vt < 8; ++vt)
            #pragma unroll
            for (int j = 0; j < 8; ++j) rO[vt][j] = 0.0f;

        float rM_row = -INFINITY;
        float rL_row = 0.0f;
        int stg_r = 0;
        int stg_w = 1;

        #pragma unroll 1
        for (int t = 0; t < num_tiles; ++t) {
            asm volatile("ppu.cp.async.wait_group 0;\n");
            __syncthreads();

            if (t + 1 < num_tiles) {
                issue_k(first_u + t + 1, stg_w);
                stg_w ^= 1;
            }

            float rP[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            uint32_t rK[4];
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                const int ka = k_base + i;
                cp16_load_k_swzl(rK, s.sK[stg_r][ka >> 2], ka & 3);
                cp16_mma_16x16x16(rP, rQ[i], rK);
            }

            float *dst_sk = s.sS_k[warp];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                dst_sk[g8 * 20 + lane4 + c * 4]       = rP[c];
                dst_sk[(g8 + 8) * 20 + lane4 + c * 4] = rP[4 + c];
            }
            __syncthreads();

            const int off_sk = sm_row * 20 + sm_c0;
            const float2 v0 = *reinterpret_cast<const float2 *>(&s.sS_k[0][off_sk]);
            const float2 v1 = *reinterpret_cast<const float2 *>(&s.sS_k[1][off_sk]);
            const float2 v2 = *reinterpret_cast<const float2 *>(&s.sS_k[2][off_sk]);
            const float2 v3 = *reinterpret_cast<const float2 *>(&s.sS_k[3][off_sk]);
            float x0 = ((v0.x + v1.x) + (v2.x + v3.x)) * sl2;
            float x1 = ((v0.y + v1.y) + (v2.y + v3.y)) * sl2;
            if (__builtin_expect(__ppu_read_firstlane((first_u + t + 1) * 16 > left), 0)) {
                const int col_end_row = p.is_causal ? (len - p.q_orig + sm_row / p.ngroups + 1) : len;
                const int col_abs = (first_u + t) * 16 + sm_c0;
                if (col_abs >= col_end_row)     x0 = -INFINITY;
                if (col_abs + 1 >= col_end_row) x1 = -INFINITY;
            }
            float rm = fmaxf(x0, x1);
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 4));

            const bool need = (rm > -INFINITY) && ((rM_row == -INFINITY) || (rm > rM_row + 8.0f));
            const uint32_t wsc = __ppu_read_firstlane(__ballot_sync(0xffffffffu, need) != 0u ? 1u : 0u);
            if (lane == 0) s.sNeedScale[warp] = uint8_t(wsc);
            if (__builtin_expect(wsc != 0u, 0)) {
                const float nm = need ? (fabsf(rm) < 1e4f ? (rm + 8.0f) : rm) : rM_row;
                const float sc = need ? ((rM_row == -INFINITY) ? 0.0f : exp2f(rM_row - nm)) : 1.0f;
                rL_row *= sc;
                rM_row = nm;
                if (sm_l8 == 0) s.sScale[sm_row] = sc;
            }
            const float m_sub = (rM_row == -INFINITY) ? 0.0f : rM_row;
            const float e0 = exp2f(x0 - m_sub);
            const float e1 = exp2f(x1 - m_sub);
            rL_row += (e0 + e1);
            *reinterpret_cast<uint32_t *>(s.sP + cp16_swz_p16(sm_row, sm_c0)) = cp16_pack_bf162(e0, e1);
            __syncthreads();

            const uint32_t any_sc = __ppu_read_firstlane(*reinterpret_cast<const uint32_t *>(s.sNeedScale));
            if (t > 0 && __builtin_expect(any_sc != 0u, 0)) {
                const float sc0 = s.sNeedScale[g8 >> 2] ? s.sScale[g8] : 1.0f;
                const float sc1 = s.sNeedScale[(g8 + 8) >> 2] ? s.sScale[g8 + 8] : 1.0f;
                #pragma unroll
                for (int vt = 0; vt < 8; ++vt) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        rO[vt][j]     *= sc0;
                        rO[vt][4 + j] *= sc1;
                    }
                }
            }

            uint32_t rP_ld[4];
            {
                const int mat_id = lane >> 3;
                const int k_row = ((mat_id >> 1) * 8) + (lane & 7);
                const int k_col = (mat_id & 1) * 8;
                cp16_ldsm_n(s.sP + cp16_swz_p16(k_row, k_col), rP_ld);
            }
            uint32_t rV[4];
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) {
                const int va = warp * 8 + vt;
                cp16_load_vt_swzl(rV, s.sK[stg_r][va >> 2], va & 3);
                cp16_mma_16x16x16(rO[vt], rP_ld, rV);
            }

            stg_r ^= 1;
        }

        const int split = __ppu_read_firstlane(first_batch ? initial_split : 0);
        const int base = __ppu_read_firstlane(whole ? batch : __ldg(p.num_splits_ptr + batch) + split);
        const int64_t lse_base = (int64_t(base) * p.h + head) * p.seqlen_q;

        rL_row += __shfl_xor_sync(0xffffffffu, rL_row, 1);
        rL_row += __shfl_xor_sync(0xffffffffu, rL_row, 2);
        rL_row += __shfl_xor_sync(0xffffffffu, rL_row, 4);
        if (sm_l8 == 0) {
            const bool empty = (rL_row <= 0.0f || rL_row != rL_row || !isfinite(rM_row));
            s.sFinalScale[sm_row] = empty ? 0.0f : __fdividef(1.0f, rL_row);
            if (sm_row < qrows) {
                auto *lse = static_cast<float *>(whole ? p.softmax_lse_ptr : p.softmax_lseaccum_ptr);
                const float val = log2f(rL_row) + rM_row;
                lse[lse_base + sm_row] = whole ? (empty ? INFINITY : val * 0.69314718056f)
                                               : (empty ? -INFINITY : val);
            }
        }
        __syncthreads();

        if (whole) {
            const int col_a_local = (lane4 & 1) * 8 + (lane4 & 2);
            auto *dst = static_cast<Bf16 *>(p.o_ptr) + int64_t(batch) * p.o_batch_stride
                        + int64_t(head) * p.o_head_stride;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = g8 + j * 8;
                const bool valid = row < qrows;
                const float sf = valid ? s.sFinalScale[row] : 0.0f;
                Bf16 *row_dst = dst + int64_t(row) * p.o_row_stride;
                #pragma unroll
                for (int vt = 0; vt < 8; ++vt) {
                    uint32_t pair0, pair1;
                    cp16_shuffle_c4_to_bf162_pairs(
                        rO[vt][j * 4 + 0] * sf, rO[vt][j * 4 + 1] * sf,
                        rO[vt][j * 4 + 2] * sf, rO[vt][j * 4 + 3] * sf,
                        lane4, pair0, pair1);
                    if (valid) {
                        const int col_a = (warp * 8 + vt) * 16 + col_a_local;
                        *reinterpret_cast<uint32_t *>(row_dst + col_a) = pair0;
                        *reinterpret_cast<uint32_t *>(row_dst + col_a + 4) = pair1;
                    }
                }
            }
        } else {
            auto *dst = static_cast<float *>(p.oaccum_ptr) + lse_base * kV;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = g8 + j * 8;
                if (row < qrows) {
                    const float sf = s.sFinalScale[row];
                    float *row_dst = dst + row * kV;
                    #pragma unroll
                    for (int vt = 0; vt < 8; ++vt) {
                        const int col0 = (warp * 8 + vt) * 16 + lane4;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            row_dst[col0 + c * 4] = rO[vt][j * 4 + c] * sf;
                        }
                    }
                }
            }
        }
        if (batch < b_end) __syncthreads();
    }
}
#endif

template<typename Kernel_traits, bool Is_causal, bool CrossCut = false, bool PageLargerThankBlockN = true>
__global__ void __launch_bounds__(
    Kernel_traits::kNThreads,
    kUseSm80CpAsyncM16<Kernel_traits, CrossCut> ? 6 : 1)
flash_fwd_splitkv_mla_kernel(__grid_constant__ const Flash_fwd_params params) {
    if constexpr (kUseSm80CpAsyncM16<Kernel_traits, CrossCut>) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        compute_attn_cpasync_m16n16_sm80(params);
#else
        (void)params;
#endif
        return;
    } else {
    constexpr int kBlockN = Kernel_traits::kBlockN;
    const int m_block = blockIdx.x;
    const int bidh = blockIdx.y;
    const int partition_idx = blockIdx.z;

    static_assert(CrossCut == Kernel_traits::CrossCut);

    //extern __shared__ char shared_memory[];
    //auto &shared_storage = *reinterpret_cast<SharedStorage *>(shared_memory);

    int *tile_scheduler_metadata_ptr = params.tile_scheduler_metadata_ptr + partition_idx * TileSchedulerMetaDataSize;
    int4 tile_scheduler_metadata = __ldg(reinterpret_cast<int4 *>(tile_scheduler_metadata_ptr));
    int begin_idx = tile_scheduler_metadata.x;
    int begin_seqlen = tile_scheduler_metadata.y;
    int end_idx = tile_scheduler_metadata.z;
    int end_seqlen = tile_scheduler_metadata.w;
    if (begin_idx >= params.b) return;
    int begin_n_split_idx = __ldg(tile_scheduler_metadata_ptr + 4);

#pragma unroll 1
#pragma clang loop licm(disable)
    for (int batch_id = begin_idx; batch_id <= end_idx; ++batch_id) {
        const int n_split_idx = batch_id == begin_idx ? begin_n_split_idx : 0;
        const int seqlen_k = __ldg(params.cu_seqlens_k + batch_id);
        const int n_block_min = batch_id == begin_idx ? begin_seqlen / kBlockN : 0;
        int n_block_max = batch_id == end_idx ? cute::ceil_div(end_seqlen, kBlockN) : cute::ceil_div(seqlen_k, kBlockN);
        const bool NoSplit = n_block_min == 0 && n_block_max == cute::ceil_div(seqlen_k, kBlockN);
        if (batch_id > begin_idx) {
            __syncthreads();  // Barrier between two tiles.
        }
#if ACOMPUTE_VERSION != 10000
    if constexpr (!Kernel_traits::USE_MMA_M8)
#else
    if constexpr (!Kernel_traits::CvtGemm0SwzlLd)
#endif
    {
        if constexpr (CrossCut) {
            compute_attn_cross_cut_splitkv<Kernel_traits, Is_causal, false, PageLargerThankBlockN>(
                params, batch_id, bidh, m_block, n_split_idx, seqlen_k == 0,
                n_block_min, n_block_max, NoSplit);
        } else {
            if constexpr (!(std::is_same_v<typename Kernel_traits::Element, cutlass::float_e4m3_t>)){
                compute_attn_1rowblock_splitkv<Kernel_traits, Is_causal, false>(
                    params, batch_id, bidh, m_block, n_split_idx, seqlen_k == 0,
                    n_block_min, n_block_max, NoSplit);
            }
        }
    }
    }
    }
}

} // namespace flash

template<typename ElementOut, typename ElementAcc, typename IndexT, int HeadDimV>
struct DenseCombineTraits {
    using ElementOutputType = ElementOut;
    using ElementAccum = ElementAcc;
    using index_t = IndexT;
    static constexpr int kHeadDimV = HeadDimV;
};

template<typename Kernel_traits, bool CrossCut, bool PageLargerThankBlockN>
void run_flash_splitkv_fwd(Flash_fwd_params &params, hggcStream_t stream) {
    if constexpr (flash::kUseSm80CpAsyncM16<Kernel_traits, CrossCut>) {
        constexpr size_t smem_size = sizeof(flash::CpAsyncM16N16Smem);
        auto kernel = &flash::flash_fwd_splitkv_mla_kernel<Kernel_traits, false, false, false>;
        C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        flash::printf_show_log<Kernel_traits>(reinterpret_cast<const void*>(kernel), params, smem_size, params.is_causal);
        kernel<<<dim3(1, params.h, params.num_sm_parts), Kernel_traits::kNThreads, smem_size, stream>>>(params);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (params.oaccum_ptr) {
            run_flash_mla_combine_kernel<cutlass::bfloat16_t>(params, stream, /*lse_in_log2=*/true);
        }
    } else {
    //constexpr size_t smem_size = Kernel_traits::kSmemSize;
    constexpr size_t smem_size = Kernel_traits::kSmemSizeAccum;
    const int num_m_block = cute::ceil_div(params.seqlen_q, Kernel_traits::kBlockM);
    // FLASH_ASSERT(params.page_block_size % Kernel_traits::kBlockN == 0);
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        auto kernel = &flash::flash_fwd_splitkv_mla_kernel<Kernel_traits, Is_causal, CrossCut, PageLargerThankBlockN>;
        if (smem_size >= 48 * 1024) {
            hggcFuncSetAttribute(
                kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size);
        }
        flash::printf_show_log<Kernel_traits>(reinterpret_cast<const void*>(kernel), params, smem_size, Is_causal);
#ifdef __HGGCCC__
        const void *flash_func = reinterpret_cast<const void*>(kernel);
        HGfunction func = static_cast<HGfunction>(NULL);
        hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&func), flash_func);

        void* kernel_args[] = {&params};
        HGlaunchAttributeAD LaunchAttr = {HGAD_LAUNCH_ATTRIBUTE_IGNORE};
        HGlaunchConfigAD LaunchCfg = {num_m_block, params.h, params.num_sm_parts, Kernel_traits::kNThreads, 1, 1, smem_size, stream, &LaunchAttr, 0};
        CUDA_DRIVER_CHECK(hgLaunchKernelExAD(&LaunchCfg, func, kernel_args, nullptr));
#else
        kernel<<<dim3(num_m_block, params.h, params.num_sm_parts), Kernel_traits::kNThreads, smem_size, stream>>>(params);
#endif
    });
    CHECK_CUDA_KERNEL_LAUNCH();

    if (!params.oaccum_ptr) {
        return;
    }

    dim3 grid_combine(params.b * params.h * params.seqlen_q);
    MLA_NUM_SPLITS_SWITCH(params.num_sm_parts, kMaxSplits, [&] {
        using CombineTraits = DenseCombineTraits<
            typename Kernel_traits::ElementOutputType,
            typename Kernel_traits::ElementAccum,
            typename Kernel_traits::index_t,
            Kernel_traits::kHeadDimV>;
        auto combine_kernel = &flash::flash_fwd_splitkv_mla_combine_kernel<CombineTraits, kMaxSplits>;
#ifdef __HGGCCC__
        const void *flash_func = reinterpret_cast<const void*>(combine_kernel);
        HGfunction func = static_cast<HGfunction>(NULL);
        hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&func), flash_func);

        void* kernel_args[] = {&params};
        HGlaunchAttributeAD LaunchAttr = {HGAD_LAUNCH_ATTRIBUTE_IGNORE};
        HGlaunchConfigAD LaunchCfg = {grid_combine.x, grid_combine.y, grid_combine.z, 128, 1, 1, 0, stream, &LaunchAttr, 0};
        CUDA_DRIVER_CHECK(hgLaunchKernelExAD(&LaunchCfg, func, kernel_args, nullptr));
#else
        combine_kernel<<<grid_combine, 128, 0, stream>>>(params);
#endif
    });
    CHECK_CUDA_KERNEL_LAUNCH();
    }
}
