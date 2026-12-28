/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
// Included inside the sparse prefill entry and its force-inlined device function.
    constexpr bool kFusedSmallPrefill = !std::is_same_v<PrefillParams, SparsePrefillParams>;
    if constexpr (kFusedSmallPrefill) {
        static_assert(Kernel_traits::kFusedSmallPrefill && HAVE_TOPK_LENGTH && !SINGLE_KV);
    }
    constexpr bool kTwoPassK = kFusedSmallPrefill && Kernel_traits::kBlockM == 32
        && Kernel_traits::kBlockN == 64 && Kernel_traits::kNThreads == 256;
    constexpr bool kSplitQD = [] {
        if constexpr (kFusedSmallPrefill) return Kernel_traits::kSplitQD;
        else return false;
    }();
    static_assert(!kSplitQD || kTwoPassK);
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    constexpr bool kResidentHeadGroups = SparsePrefillLaunchShape<Kernel_traits>::kResidentHeadGroups;
    constexpr bool kOneResidentHeadGroup = SparsePrefillLaunchShape<Kernel_traits>::kOneResidentHeadGroup;
#else
    constexpr bool kResidentHeadGroups = false;
    constexpr bool kOneResidentHeadGroup = false;
#endif
    static_assert(!kResidentHeadGroups || kSplitQD);
    constexpr bool kSplitPvHeads = [] {
        if constexpr (kSplitQD) return Kernel_traits::kSplitPvHeads;
        return false;
    }();
    constexpr bool kGuardedPv = [] {
        if constexpr (kResidentHeadGroups || kSplitPvHeads) return Kernel_traits::kGuardedPv;
        else return false;
    }();
    constexpr bool kSingleQuery = [] {
        if constexpr (kResidentHeadGroups) return Kernel_traits::kSingleQuery;
        else return false;
    }();
    constexpr bool kResidentK128 = [] {
        if constexpr (kResidentHeadGroups) return Kernel_traits::kPairedTopK == 128;
        else return false;
    }();
    static_assert(!kOneResidentHeadGroup || (kResidentK128 && kSingleQuery));
    constexpr bool kQRoPEInRegisters = kResidentK128;
    constexpr int kFixedHeads = (kGuardedPv || kResidentK128) ? 64 : 0;
    const int num_heads = kFixedHeads == 0 ? params.h_q : kFixedHeads;
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    constexpr bool kQkPvRoles = [] {
        if constexpr (kSplitQD) {
            return SparsePrefillLaunchShape<Kernel_traits>::kSeparateQkPv
                && Kernel_traits::kNarrowSlotOffsets;
        }
        else return false;
    }();
#else
    constexpr bool kQkPvRoles = false;
#endif

    // Fused M8 is selected only for SM80; other targets use the M16 path.
    if constexpr ((!kFusedSmallPrefill || !Kernel_traits::USE_MMA_M8 || ACOMPUTE_VERSION == 10000)
                  && (!kTwoPassK || ACOMPUTE_VERSION >= 10500)) {
    static_assert(CrossCut);
    static_assert(!SINGLE_KV || (Kernel_traits::kStages == 2 && !Kernel_traits::Share_Q_K_smem));
    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kIndexGroupStride = kFusedSmallPrefill || (kBlockM == 16 && kBlockN == 32)
        ? kBlockN / 4 : 16;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    constexpr int kNWarps0 = Kernel_traits::kNWarps0;
    constexpr int AtomLayoutQ = Kernel_traits::AtomLayoutQ;
    constexpr int AtomLayoutP = Kernel_traits::AtomLayoutP;
    constexpr bool USE_MMA_M8 = Kernel_traits::USE_MMA_M8;
    constexpr int kBlockKSmemV = Kernel_traits::kBlockKSmemV; // 64
    constexpr int MMA_ATOM_K_M = Kernel_traits::USE_MMA_M8 ? 1 : 2;
    constexpr int MMA_ATOM_M = USE_MMA_M8 ? 8 : 16;

#if USE_AIU && DSA_SIM_AIU && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    constexpr bool kPairedQK = PAIRED_QK;
    static_assert(!kPairedQK || (kBlockM == 64 && kBlockN == 64 &&
        (kHeadDim == 512 || kHeadDim == 576) &&
        kHeadDimV == 512 && std::is_same_v<typename Kernel_traits::InputT, cutlass::bfloat16_t> &&
        !USE_MMA_M8 && !kFusedSmallPrefill && !SINGLE_KV && !Kernel_traits::Is_Q_in_regs &&
        !Kernel_traits::Share_Q_K_smem && Kernel_traits::kStages == 2));
    using PairedCopies = PairedTileCopies<Element>;
    using GmemCopyQ = std::conditional_t<kPairedQK, typename PairedCopies::GmemQ,
                                         typename Kernel_traits::GmemTiledCopyQ>;
    using SmemCopyQ = std::conditional_t<kPairedQK, typename PairedCopies::SmemQ,
                                         typename Kernel_traits::SmemCopyAtomQ>;
#else
    constexpr bool kPairedQK = false;
    using GmemCopyQ = typename Kernel_traits::GmemTiledCopyQ;
    using SmemCopyQ = typename Kernel_traits::SmemCopyAtomQ;
#endif

#if DSA_SIM_AIU
    using KVCacheGmem = KVCacheGmemBf16SimAIU<Element, kBlockN, Kernel_traits::kNThreads, kHeadDim>;
    using SmemLayoutKSim = typename KVCacheGmem::SmemLayoutKSim;
#else
    using KVCacheGmem = KVCacheGmemBf16<Element, kBlockN, Kernel_traits::kNThreads, kHeadDim>;
#endif
    using SmemLayoutKNoAiu = typename KVCacheGmem::SmemLayoutK;
    using GmemTiledCopyKNoAiu = typename KVCacheGmem::GmemTiledCopy;
    using SmemLayoutVtNoAiu = typename KVCacheGmem::SmemLayoutVtransposed;
    using SmemLayoutVtNoSwizzle = typename KVCacheGmem::SmemLayoutVtransposedNoSwizzle;

    using RoleBarriers = SparsePrefillQkPvBarriers;
    const unsigned physical_warp = cutlass::canonical_warp_idx_sync();
    const int tidx = (kQkPvRoles || kResidentHeadGroups)
        ? threadIdx.x % RoleBarriers::kRoleThreads : threadIdx.x;
    const int warp_idx = (kQkPvRoles || kResidentHeadGroups) ? physical_warp % kNWarps : physical_warp;
    const int head_group = kResidentHeadGroups && !kOneResidentHeadGroup ? physical_warp / kNWarps : 0;
    char* head_scratch = smem_;
    if constexpr (kResidentHeadGroups) {
        head_scratch += 3 * Kernel_traits::kKVBankBytes + head_group * Kernel_traits::kHeadGroupBytes;
    }
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    const bool pv_role = kQkPvRoles && __builtin_ppu_to_uniform_b32(physical_warp) >= kNWarps;
#else
    constexpr bool pv_role = false;
#endif

    constexpr bool kEarlyFirstB = kResidentHeadGroups && kGuardedPv;
    constexpr bool kLengthAwareCsa = [] {
        if constexpr (kEarlyFirstB && kSingleQuery) return Kernel_traits::kRuntimeTopKLength;
        return false;
    }();
    constexpr bool kStageRawSlots = [] {
        if constexpr (kEarlyFirstB) return Kernel_traits::kStageRawSlots;
        else return false;
    }();
    static_assert(!kSplitPvHeads || (!kResidentHeadGroups && kBlockM == 32));
    const int pv_head_repeat = kSplitPvHeads ? blockIdx.x & 1 : 0;
    const bool qk_owns_heads = !kSplitPvHeads || (warp_idx & 1) == pv_head_repeat;
    const int m_block = [&] {
        if constexpr (kSplitPvHeads) return int((blockIdx.x >> 1) & 1);
        if constexpr (kOneResidentHeadGroup) return int(blockIdx.x & 1);
        if constexpr (kResidentHeadGroups) return head_group;
        return int(blockIdx.x % cute::ceil_div(params.h_q, kBlockM));
    }();
    constexpr bool kFixedSwaBanks = [] {
        if constexpr (kResidentK128) return Kernel_traits::kFixedSwaBanks;
        return false;
    }();
    constexpr bool kPairAdjacentSwaQueries = [] {
        if constexpr (kResidentK128) return Kernel_traits::kRuntimeTopKLength && !kSingleQuery;
        return false;
    }();
    const int resident_ctas = [&] {
        if constexpr (kPairAdjacentSwaQueries) return Kernel_traits::kPersistentCtas;
        return 1;
    }();
    // Short inputs keep nearby queries on one CTA. Larger inputs distribute
    // long and short attention windows across the resident grid.
    constexpr bool adjacent_swa_queries = kPairAdjacentSwaQueries && !kFixedSwaBanks;
    const int queries_per_cta = adjacent_swa_queries ? params.s_q / resident_ctas : 0;
    const int extra_ctas = adjacent_swa_queries ? params.s_q % resident_ctas : 0;
    const int cta = int(blockIdx.x);
    const index_t first_query = [&]() -> index_t {
        if (adjacent_swa_queries) return cta * queries_per_cta + min(cta, extra_ctas);
        if constexpr (kOneResidentHeadGroup) return blockIdx.x >> 1;
        return kSplitPvHeads ? blockIdx.x >> 2
            : (kResidentHeadGroups ? blockIdx.x : blockIdx.x / cute::ceil_div(params.h_q, kBlockM));
    }();
    const index_t end_query = adjacent_swa_queries
        ? first_query + queries_per_cta + (cta < extra_ctas)
        : (kResidentHeadGroups && !kSingleQuery ? params.s_q : first_query + 1);
    const int query_step = [&] {
        if (adjacent_swa_queries) return 1;
        if constexpr (kResidentK128) return Kernel_traits::kPersistentCtas;
        return kResidentHeadGroups && !kSingleQuery ? int(gridDim.x) : 1;
    }();
    float* resident_sink = nullptr;
    if constexpr (kResidentK128) {
        constexpr size_t kSinkStart = Kernel_traits::kScratchOffset - 2 * kBlockM * sizeof(float);
        static_assert(kSinkStart >= 2 * Kernel_traits::kSmemPSize + 3 * kBlockM * sizeof(float));
        // This part of the legacy validity workspace is free in the K128 path.
        // The first prologue publishes the sink before the head groups read it.
        resident_sink = reinterpret_cast<float*>(head_scratch + kSinkStart);
        if (tidx < kBlockM && params.attn_sink != nullptr) {
            resident_sink[tidx] = __ldg(params.attn_sink + m_block * kBlockM + tidx) * CUDART_L2E_F;
        }
    }
    constexpr bool kTrimSwaTail = [] {
        if constexpr (kResidentK128) return Kernel_traits::kTrimSwaTail;
        return false;
    }();
    int resident_wave = 0;
    const auto next_swa_query = [&](index_t current) -> index_t {
        if constexpr (kTrimSwaTail) {
            // Reverse alternate waves to spread short and long windows
            // across the resident CTAs.
            const int step = (resident_wave & 1) ? 2 * cta + 1 : 2 * (resident_ctas - cta) - 1;
            return current + step;
        }
        return current + query_step;
    };
    int q_bank = 1;
    int resident_swa_a_bank = 0;
    int swa_rope_slot = 0;
    // The two head groups use the same position. Reuse their two RoPE
    // slots as CTA-wide buffers for the current and the following query.
    auto swa_rope = [&](int slot) -> float* {
        if constexpr (kFixedSwaBanks) {
            return reinterpret_cast<float*>(smem_ + 3 * Kernel_traits::kKVBankBytes
                + slot * Kernel_traits::kHeadGroupBytes + Kernel_traits::kStagedRoPEOffset);
        } else {
            return nullptr;
        }
    };
    #pragma unroll 1
    for (index_t s_q_idx = first_query;
         kOneResidentHeadGroup ? resident_wave == 0 : s_q_idx < end_query;
         s_q_idx = next_swa_query(s_q_idx), ++resident_wave) {
    const int lane_idx = tidx % 32;
    // Lane 0 of each eight-lane KV gather group writes the validity bit.
    const bool writes_valid_index = (lane_idx & 7) == 0;
    const int qk_warp_idx = kSplitQD ? warp_idx % kNWarps0 : warp_idx;
    const int qk_tidx = kSplitQD ? tidx % (kNWarps0 * 32) : tidx;

    const int load_col_idx = tidx/8; // 0~64
    constexpr int kRowsPerGatherPass = Kernel_traits::kNThreads / 8;
    // col = col_x * 16 + col_y * 4 + col_z; -> col_in_indices = col_z * 16 + col_x * 4 + col_y;
    // (col_x, col_y, col_z) = (col_load / 16, (col_load % 16) / 4, col_load % 4) ->
#if ACOMPUTE_VERSION ==10000
    const int col_in_indices = (lane_idx / 8) * kIndexGroupStride + warp_idx;
    // const int col_in_indices = (load_col_idx % 4) * 16 + (load_col_idx / 16) * 4 + (load_col_idx % 16) / 4;
    // const int col_in_indices = load_col_idx;
#else
    const int col_in_indices = load_col_idx;
#endif

    int* gIndices_ptr = params.indices + s_q_idx * params.stride_indices_s_q + load_col_idx;   // [topk]
    int nxt_token_idx = 0;
    int nxt_second_token_idx = 0;
    auto prefetch_indices = [&](int tile) {
        const int offset = tile * kBlockN;
        nxt_token_idx = __ldg(gIndices_ptr + offset);
        if constexpr (kTwoPassK)
            nxt_second_token_idx = __ldg(gIndices_ptr + offset + kRowsPerGatherPass);
    };
    if constexpr (!kSplitQD) prefetch_indices(0);

    // const int n_block_max = params.topk / kBlockN;

    const auto load_topk_length = [&](index_t query_idx) {
        if constexpr (kFixedHeads == 64) {
            static_assert(Kernel_traits::kPairedTopK == 640 || kResidentK128 ||
                          (kResidentHeadGroups && Kernel_traits::kPairedTopK == 1024) ||
                          (kSplitPvHeads && (Kernel_traits::kPairedTopK == 128 ||
                                             Kernel_traits::kPairedTopK == 512 ||
                                             Kernel_traits::kPairedTopK == 1024)));
            if constexpr (Kernel_traits::kRuntimeTopKLength)
                return max(0, min(Kernel_traits::kPairedTopK, __ldg(params.topk_length + query_idx)));
            return Kernel_traits::kPairedTopK;
        } else if constexpr (kFusedSmallPrefill) {
            return params.topk_length ? __ldg(params.topk_length + query_idx) : params.topk;
        } else {
            if constexpr (HAVE_TOPK_LENGTH && kHeadDim == 576 && kBlockM <= 32) {
                return max(0, min(params.topk, __ldg(params.topk_length + query_idx)));
            }
            return HAVE_TOPK_LENGTH ? __ldg(params.topk_length + query_idx) : params.topk;
        }
    };
    const int topk_length = load_topk_length(s_q_idx);
    const auto in_topk = [&](int slot) {
        if constexpr (kFixedHeads == 64) {
            if constexpr (Kernel_traits::kRuntimeTopKLength) return slot < topk_length;
        }
        return true;
    };
    constexpr bool kSkipEmptySwaPanel = [] {
        if constexpr (kResidentK128) return Kernel_traits::kRuntimeTopKLength;
        return false;
    }();
    constexpr bool kSplitHeadsSwa = [] {
        if constexpr (kSplitPvHeads) return Kernel_traits::kPairedTopK == 128;
        return false;
    }();
    // Two resident head groups can issue B during the Q prologue.
    constexpr bool kStageSingleQuerySwaSlots = kSkipEmptySwaPanel && kOneResidentHeadGroup;
    const bool has_second_panel = !(kSkipEmptySwaPanel || kSplitHeadsSwa) || topk_length > kBlockN;
    const bool narrow_swa_b = kSkipEmptySwaPanel && (kSingleQuery || kTrimSwaTail)
        && has_second_panel && topk_length <= kBlockN + 16;
    constexpr bool kInterleaveSwaPanels = [] {
        if constexpr (kOneResidentHeadGroup) return Kernel_traits::kInterleaveSwaPanels;
        return false;
    }();
    const bool prefetch_narrow_swa_b = kInterleaveSwaPanels && narrow_swa_b;
    // SWA H16 visits at most one pair, so no online rebase or headroom is needed.
    constexpr bool kGuardedOnline = kGuardedPv && !kSplitHeadsSwa;
    const int n_block_max = HAVE_TOPK_LENGTH ? cute::ceil_div(topk_length, (int)kBlockN) : (int)((unsigned int)params.topk/(unsigned int)kBlockN);

    const index_t row_offset_q = s_q_idx * params.stride_q_s_q + m_block * (kBlockM * params.stride_q_h_q);
    Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q) + row_offset_q),
                            Shape<Int<kBlockM>, Int<kHeadDim>>{},
                            make_stride(params.stride_q_h_q, _1{}));

    // Tensor mQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.q)),
    //                         make_shape(params.h_q, params.d_qk, params.s_q),
    //                         make_stride(params.stride_q_h_q, _1{}, params.stride_q_s_q));
    // Tensor gQ = local_tile(make_mix_tensor_like(mQ(_, _, s_q_idx)), Shape<Int<kBlockM>, Int<kHeadDim>>{},
    //                        make_coord(m_block, 0));  // (kBlockM, kHeadDim)

    // TODO: copy of gK, ignore s_q
    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.kv)),
                            Shape<Int<kBlockN>, Int<kHeadDim>>{},
                            make_stride(params.stride_kv_s_kv, _1{})); // may not used

    // smem
    char* q_storage = smem_;
    if constexpr (kResidentHeadGroups) {
        // Raw Q occupies the third logical slot until the first pair retires it.
        static_assert(2 * Kernel_traits::kSmemQSize == Kernel_traits::kKVBankBytes);
        q_storage += q_bank * Kernel_traits::kKVBankBytes + head_group * Kernel_traits::kSmemQSize;
    }
    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(q_storage)), typename Kernel_traits::SmemLayoutQ{});

    auto k_storage = kResidentHeadGroups ? make_smem_ptr(reinterpret_cast<Element*>(smem_))
        : sQ.data() + (Kernel_traits::Share_Q_K_smem ? 0 : size(sQ));
    Tensor sK = make_tensor(k_storage, SmemLayoutKNoAiu{});
#if DSA_SIM_AIU
    Tensor sKSim = make_tensor(sK.data(), SmemLayoutKSim{});
#endif
    Tensor sVt = make_tensor(sK.data(), SmemLayoutVtNoAiu{});
    Tensor sVtNoSwizzle = make_tensor(sK.data(), SmemLayoutVtNoSwizzle{}); // only for layout

    Tensor sK_double = make_tensor(sK.data() + (SINGLE_KV ? 0 : size(sK)), SmemLayoutKNoAiu{});
#if DSA_SIM_AIU
    Tensor sKSim_double = make_tensor(sK_double.data(), SmemLayoutKSim{});
#endif
    Tensor sVt_double = make_tensor(sK_double.data(), SmemLayoutVtNoAiu{});

    Tensor sK_third = make_tensor(sK_double.data() + (kSplitQD ? size(sK_double) : 0),
                                  SmemLayoutKNoAiu{});
#if DSA_SIM_AIU
    Tensor sKSim_third = make_tensor(sK_third.data(), SmemLayoutKSim{});
#endif
    Tensor sVt_third = make_tensor(sK_third.data(), SmemLayoutVtNoAiu{});

    auto p_storage = kResidentHeadGroups ? make_smem_ptr(reinterpret_cast<Element*>(head_scratch))
        : sK_third.data() + size(sK_third);
    Tensor sP = make_tensor(p_storage, typename Kernel_traits::SmemLayoutP{});
    Tensor sP_pair = make_tensor(sP.data() + (kSplitQD ? size(sP) : 0),
                                 typename Kernel_traits::SmemLayoutP{});
    Tensor smem_row_scale = make_tensor(make_smem_ptr(reinterpret_cast<ElementAccum*>((sP_pair.data() + size(sP_pair)).get())),
        Shape<Int<kBlockM>>{}, Stride<_1>{});
    Tensor smem_row_via_warp = make_tensor(smem_row_scale.data() + size(smem_row_scale),
        Shape<Int<kBlockM>, Int<kNWarps0/AtomLayoutQ>>{}, Stride<Int<kNWarps0/AtomLayoutQ>, _1>{});
    Tensor smem_valid_indices = make_tensor(make_smem_ptr(
        reinterpret_cast<bool*>((smem_row_via_warp.data() + ((kNWarps0==AtomLayoutQ) ? 0: size(smem_row_via_warp))).get())),
        Shape<Int<kSplitQD ? 3 : 2>, Int<kBlockN>>{}, Stride<Int<kBlockN>, _1>{});


    GmemCopyQ gmem_tiled_copy_Q;
    GmemTiledCopyKNoAiu gmem_tiled_copy_K;

    auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);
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

    Tensor tQgQ = gmem_thr_copy_Q.partition_S(make_mix_tensor_like(gQ));
    Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);
    Tensor tKgK = gmem_thr_copy_K.partition_S(gK);  // (KCPY, KCPY_N, KCPY_K)
#if DSA_SIM_AIU
    Tensor tKsK = gmem_thr_copy_K.partition_D(sKSim);
    Tensor tKsK_double = gmem_thr_copy_K.partition_D(sKSim_double);
    Tensor tKsK_third = gmem_thr_copy_K.partition_D(sKSim_third);
#else
    Tensor tKsK = gmem_thr_copy_K.partition_D(sK);
    Tensor tKsK_double = gmem_thr_copy_K.partition_D(sK_double);
    Tensor tKsK_third = gmem_thr_copy_K.partition_D(sK_third);
#endif

    auto gather_two_k_rows = [&](auto& dst, int bank, int tile) {
        if constexpr (kTwoPassK) {
            static_assert(kRowsPerGatherPass == 32);
            CUTE_STATIC_ASSERT_V(size<1>(tKgK) == _2{});
            CUTE_STATIC_ASSERT_V(size<1>(dst) == _2{});
            for_each(make_seq<2>{}, [&](auto pass) {
                // Slicing keeps the matching shared-memory row. Rebase each
                // input slice because the two sparse indices are unrelated.
                const int token = decltype(pass)::value == 0 ? nxt_token_idx : nxt_second_token_idx;
                const int col = load_col_idx + int(pass) * kRowsPerGatherPass;
                const bool live = token >= 0 && token < params.s_kv && tile * kBlockN + col < topk_length;
                auto src_row = tKgK(_, pass, _);
                src_row.data() = reinterpret_cast<Element*>(params.kv)
                    + index_t(live ? token : 0) * params.stride_kv_s_kv + (tidx % 8) * 8;
                auto dst_row = dst(_, pass, _);
                gmem_tiled_copy_K.pred = live;
                cute::copy(gmem_tiled_copy_K, src_row, dst_row);
                if (tidx % 8 == 0) smem_valid_indices(bank, col) = live;
            });
        }
    };

    constexpr bool kNarrowSlotOffsets = [] {
        if constexpr (kSplitQD) return Kernel_traits::kNarrowSlotOffsets;
        else return false;
    }();
    using SlotOffset = std::conditional_t<kNarrowSlotOffsets, int32_t, index_t>;
    constexpr SlotOffset kInvalidSlotOffset = kNarrowSlotOffsets ? INT32_MIN : INT64_MIN;
    constexpr int kWarpGatherColumns = 2 * kNWarps;
    int32_t* staged_slots = nullptr;
    SlotOffset* paired_slot_offsets = nullptr;
    uint32_t* paired_masks = nullptr;
    if constexpr (kSplitQD) {
        // The third KV bank is idle until the second panel's QK starts.
        staged_slots = reinterpret_cast<int32_t*>(cute::raw_pointer_cast(sK_third.data()));
        paired_slot_offsets = reinterpret_cast<SlotOffset*>(smem_ + Kernel_traits::kSlotCacheOffset);
        paired_masks = reinterpret_cast<uint32_t*>(smem_ + Kernel_traits::kSlotMaskOffset);
    }
    auto read_warp_panel_slots = [&](int tile, auto initial, int plane) {
        constexpr bool kCachedOffsets = decltype(initial)::value == 0;
        using Slot = std::conditional_t<kCachedOffsets, SlotOffset, int32_t>;
        cute::array<Slot, 4> tokens{};
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        if constexpr (kSplitQD) {
            constexpr bool kGlobalSlots = decltype(initial)::value == 1;
            const int copy_warp = __builtin_ppu_to_uniform_b32(warp_idx + plane * kNWarps);
            if constexpr (kCachedOffsets && kNarrowSlotOffsets) {
                const unsigned lane = unsigned(threadIdx.x) & 31u;
                const unsigned column = 2u * unsigned(warp_idx) + (lane >> 4);
                const auto* slots = paired_slot_offsets + tile * kBlockN + column + plane * kWarpGatherColumns;
                if constexpr (kResidentK128) {
                    const auto offset = [&](int token) -> SlotOffset {
                        return uint32_t(token) < uint32_t(params.s_kv)
                            ? token * params.stride_kv_s_kv : kInvalidSlotOffset;
                    };
                    const int slot = tile * kBlockN + column + plane * kWarpGatherColumns;
                    auto read = [&](int delta) {
                        if constexpr (kStageSingleQuerySwaSlots) {
                            return slots[delta];
                        } else if constexpr (kSkipEmptySwaPanel) {
                            if constexpr (kFixedSwaBanks) {
                                if (s_q_idx != first_query) return slots[delta];
                            }
                            const auto* indices = params.indices + s_q_idx * params.stride_indices_s_q;
                            return __ldg(indices + slot + delta);
                        } else {
                            return slots[delta];
                        }
                    };
                    tokens[0] = in_topk(slot) ? offset(read(0)) : kInvalidSlotOffset;
                    tokens[1] = in_topk(slot + 2 * kWarpGatherColumns)
                        ? offset(read(2 * kWarpGatherColumns)) : kInvalidSlotOffset;
                } else {
                    tokens[0] = slots[0];
                    tokens[1] = slots[2 * kWarpGatherColumns];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = copy_warp + i * kWarpGatherColumns;
                    if constexpr (kCachedOffsets) {
                        const uint64_t bits = static_cast<uint64_t>(paired_slot_offsets[tile * kBlockN + row]);
                        const auto lo = static_cast<uint32_t>(__builtin_ppu_to_uniform_b32(static_cast<uint32_t>(bits)));
                        const auto hi = static_cast<uint32_t>(__builtin_ppu_to_uniform_b32(static_cast<uint32_t>(bits >> 32)));
                        const uint64_t uniform_bits = (uint64_t(hi) << 32) | lo;
                        __builtin_memcpy(&tokens[i], &uniform_bits, sizeof(uniform_bits));
                    } else {
                        const int32_t* slots = kGlobalSlots ? params.indices + s_q_idx * params.stride_indices_s_q
                            : staged_slots + tile * kBlockN;
                        const int token = kGlobalSlots ? __ldg(slots + row) : slots[row];
                        tokens[i] = __builtin_ppu_to_uniform_b32(in_topk(tile * kBlockN + row) ? token : -1);
                    }
                }
            }
        }
#endif
        return tokens;
    };
    auto issue_warp_panel_plane_from_slots = [&](
        int bank, int tile, auto initial, int plane, const auto& tokens, bool commit = true,
        bool first_band_only = false) {
        if constexpr (kSplitQD) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            static_assert(sizeof(Element) == 2 && kBlockN == 64 && kHeadDim == 512 && kNWarps == 8);
            constexpr bool kCheckSlotRange = decltype(initial)::value != 0;
            constexpr int kCopyElems = 8;
            constexpr int kCubeWidth = 64;
            constexpr int kCopyWarps = 2 * kNWarps;
            constexpr int kRowsPerPlane = kBlockN / kCopyWarps;
            static_assert(kRowsPerPlane == 4);
            Element* bank_base = cute::raw_pointer_cast(sK.data() + bank * size(sK));
            if constexpr (!kCheckSlotRange && kNarrowSlotOffsets) {
                // Each half-warp keeps its two cached row offsets in VGPRs.
                // The second plane fills the remaining two 16-row bands.
                constexpr unsigned kRowsPerBand = 2 * kNWarps;
                const unsigned lane = unsigned(threadIdx.x) & 31u;
                const unsigned row = 2u * unsigned(warp_idx) + (lane >> 4);
                const unsigned col = ((lane ^ row) & 7u) * kCopyElems;
                const unsigned first_row = row + ((lane >> 3) & 1u) * kRowsPerBand
                    + unsigned(plane) * 2 * kRowsPerBand;
                auto* dst = bank_base + first_row * kCubeWidth + col;
                const auto* kv = static_cast<const Element*>(params.kv) + (lane & 15u) * kCopyElems;
                const bool live_a = kGuardedPv ? tokens[0] >= 0 : tokens[0] != kInvalidSlotOffset;
                const bool live_b = kGuardedPv ? tokens[1] >= 0 : tokens[1] != kInvalidSlotOffset;
                auto src = [&](SlotOffset offset, bool live, int slice) -> const void* {
                    if constexpr (kGuardedPv) {
                        static_assert(sizeof(Element) == 2 && kHeadDim == 512);
                        // The K640 selector bounds the last element in every row by INT32_MAX.
                        // INT32_MIN becomes a zero row offset when scaled to uint32_t bytes.
                        const uint32_t row_bytes = static_cast<uint32_t>(offset) * 2u;
                        const uint32_t lane_slice_bytes = (lane & 15u) * 16u
                            + static_cast<uint32_t>(slice) * 256u;
                        const uint32_t byte_offset = row_bytes + lane_slice_bytes;
                        return static_cast<const uint8_t*>(params.kv) + byte_offset;
                    } else {
                        return kv + (live ? offset : 0) + slice * 128;
                    }
                };
                #pragma unroll
                for (int slice = 0; slice < kHeadDim / 128; ++slice) {
                    constexpr int kSliceStride = 2 * kBlockN * kCubeWidth;
                    __ppu_pipeline_memcpy_async_zfill(dst + slice * kSliceStride,
                        src(tokens[0], live_a, slice), 16, live_a ? 0 : 16, 1);
                    if (!first_band_only) {
                        __ppu_pipeline_memcpy_async_zfill(dst + slice * kSliceStride + 4 * kRowsPerBand * kCubeWidth,
                            src(tokens[1], live_b, slice), 16, live_b ? 0 : 16, 1);
                    }
                }
                if (commit) cute::cp_async_fence();
                return;
            }
            const int copy_warp = __builtin_ppu_to_uniform_b32(warp_idx + plane * kNWarps);
            const int col_lo = lane_idx * kCopyElems;
            const int cube = col_lo / kCubeWidth;
            const int swizzled_col = (col_lo % kCubeWidth) ^ ((copy_warp % 8) * kCopyElems);
            // Interleave 16 rows from each adjacent D64 cube in a 32-row group.
            const int first_row = (cube / 2) * 2 * kBlockN + (cube % 2) * kCopyWarps + copy_warp;
            const int first_dst = first_row * kCubeWidth + swizzled_col;
            #pragma unroll
            for (int i = 0; i < kRowsPerPlane; ++i) {
                const auto entry = tokens[i];
                bool live;
                if constexpr (!kCheckSlotRange) {
                    live = entry != kInvalidSlotOffset;
                } else if constexpr (kNarrowSlotOffsets) {
                    // The narrow launcher guarantees a positive KV length and signed 32-bit offsets.
                    live = static_cast<uint32_t>(entry) < static_cast<uint32_t>(params.s_kv);
                } else {
                    live = entry >= 0 && entry < params.s_kv;
                }
                const int size_to_zero = live ? 0 : 16;
                SlotOffset offset = live ? entry : 0;
                if constexpr (kCheckSlotRange) offset *= params.stride_kv_s_kv;
                const Element* src = reinterpret_cast<const Element*>(params.kv) + offset + col_lo;
                Element* dst = bank_base + first_dst + i * 2 * kCopyWarps * kCubeWidth;
                __ppu_pipeline_memcpy_async_zfill(dst, src, 16, size_to_zero, 1);
                __ppu_pipeline_memcpy_async_zfill(dst + 4 * kBlockN * kCubeWidth,
                    src + 256, 16, size_to_zero, 1);
            }
            if (commit) cute::cp_async_fence();
#else
            if (plane == 0) {
                prefetch_indices(tile);
                auto dst = bank == 0 ? tKsK : (bank == 1 ? tKsK_double : tKsK_third);
                gather_two_k_rows(dst, bank, tile);
                cute::cp_async_fence();
            }
#endif
        }
    };
    auto issue_warp_panel_plane = [&](int bank, int tile, auto initial, int plane, bool commit = true) {
        issue_warp_panel_plane_from_slots(bank, tile, initial, plane,
                                         read_warp_panel_slots(tile, initial, plane), commit);
    };
    auto issue_warp_panel = [&](int bank, int tile, auto initial) {
        if constexpr (kResidentHeadGroups && !kOneResidentHeadGroup) {
            issue_warp_panel_plane(bank, tile, initial, head_group);
        } else {
            // The initial raw gather is drained as a whole before the first QK.
            constexpr bool kCommitFirstPlane = !kOneResidentHeadGroup
                && (!kNarrowSlotOffsets || decltype(initial)::value == 0);
            issue_warp_panel_plane(bank, tile, initial, 0, kCommitFirstPlane);
            issue_warp_panel_plane(bank, tile, initial, 1);
        }
    };

    auto issue_k128_a_band = [&](auto second, index_t query_idx, int length, int bank, int plane,
                                  auto panel_base) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        if constexpr (kResidentK128) {
            static_assert(kBlockN == 64 && kHeadDim == 512 && kNWarps == 8);
            constexpr unsigned kRowsPerBand = 2 * kNWarps;
            const unsigned lane = unsigned(lane_idx);
            const unsigned column = 2u * unsigned(warp_idx) + (lane >> 4);
            const unsigned col = ((lane ^ column) & 7u) * 8;
            constexpr int index = decltype(second)::value;
            const unsigned row = column + unsigned(plane) * kRowsPerBand
                + index * 2 * kRowsPerBand + decltype(panel_base)::value;
            const unsigned dst_row = column + ((lane >> 3) & 1u) * kRowsPerBand
                + unsigned(plane) * 2 * kRowsPerBand + index * 4 * kRowsPerBand;
            const int token = [&] {
                if constexpr (kSkipEmptySwaPanel)
                    return __ldg(params.indices + query_idx * params.stride_indices_s_q + row);
                else
                    return paired_slot_offsets[row];
            }();
            const bool live = (!kSkipEmptySwaPanel || row < unsigned(length))
                && uint32_t(token) < uint32_t(params.s_kv);
            const SlotOffset offset = live ? SlotOffset(token) * params.stride_kv_s_kv : 0;
            auto* dst = cute::raw_pointer_cast(sK.data() + bank * size(sK)) + dst_row * 64 + col;
            const auto* src = static_cast<const Element*>(params.kv) + offset + (lane & 15u) * 8;
            #pragma unroll
            for (int slice = 0; slice < kHeadDim / 128; ++slice) {
                __ppu_pipeline_memcpy_async_zfill(dst + slice * 2 * kBlockN * 64,
                    src + slice * 128, 16, live ? 0 : 16, 1);
            }
        }
#endif
    };

    auto issue_k128_a_panel = [&](index_t query_idx, int length, int bank) {
        issue_k128_a_band(_0{}, query_idx, length, bank, head_group, _0{});
        issue_k128_a_band(_1{}, query_idx, length, bank, head_group, _0{});
        if constexpr (kOneResidentHeadGroup) {
            issue_k128_a_band(_0{}, query_idx, length, bank, 1, _0{});
            issue_k128_a_band(_1{}, query_idx, length, bank, 1, _0{});
        }
    };

    auto issue_k128_b_panel = [&] {
        if (narrow_swa_b) {
            // B's valid prefix fits in its first N16 band. All
            // head groups still commit a group for the A wait.
            if (head_group == 0) {
                const auto slots = read_warp_panel_slots(1, _0{}, 0);
                issue_warp_panel_plane_from_slots(2 - resident_swa_a_bank, 1, _0{}, 0,
                                                 slots, false, true);
            }
            cute::cp_async_fence();
        } else if (has_second_panel) {
            issue_warp_panel(2 - resident_swa_a_bank, 1, _0{});
        } else {
            cute::cp_async_fence();
        }
    };

    typename Kernel_traits::TiledMmaS tiled_mma_s;
    auto thr_mma_s = tiled_mma_s.get_thread_slice(qk_tidx);
    Tensor tSrQ = [&] {
        if constexpr (kSplitQD) {
            return thr_mma_s.partition_fragment_A(
                local_tile(sQ, Shape<Int<kBlockM>, Int<kHeadDim / 2>>{}, Coord<_0, _0>{}));
        } else {
            return thr_mma_s.partition_fragment_A(sQ);
        }
    }();
    Tensor tSrK  = thr_mma_s.partition_fragment_B(sK);                           // (MMA,MMA_N,MMA_K)

    typename Kernel_traits::TiledMma tiled_mma_o;
    auto thr_mma_o = tiled_mma_o.get_thread_slice(tidx);
    constexpr int kPvRows = kSplitPvHeads ? 16 : kBlockM;
    Tensor tOrP = [&] {
        if constexpr (kSplitPvHeads) {
            return thr_mma_o.partition_fragment_A(
                local_tile(sP, Shape<_16, Int<kBlockN>>{}, Coord<_0, _0>{}));
        } else {
            return thr_mma_o.partition_fragment_A(sP);
        }
    }();
    Tensor tOrVt  = thr_mma_o.partition_fragment_B(sVtNoSwizzle);                // (MMA, MMA_K,MMA_N)

    Tensor acc_o = partition_fragment_C(tiled_mma_o, Shape<Int<kPvRows>, Int<kHeadDimV>>{});

#if USE_AIU
#if ACOMPUTE_VERSION == 10000
    gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, kBlockM, params.stride_q_h_q, kBlockM, Kernel_traits::kBlockKSmem, 0};
#else
    const int remaining_q_rows = params.h_q - m_block * kBlockM;
    const int q_rows = kPairedQK && remaining_q_rows < kBlockM ? remaining_q_rows : kBlockM;
    gmem_tiled_copy_Q.desc_.init(nullptr, q_rows, params.d_qk, params.stride_q_h_q);
#endif
    const int tid_thread_slice = qk_warp_idx * 32;
#else
    const int tid_thread_slice = qk_tidx;
#endif

    auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyQ{}, tiled_mma_s);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tid_thread_slice);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ));

    // Construct identity layout for sQ and sK
    Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    // Repeat the partitioning with identity layouts
    Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    // Tensor tKVcKV = gmem_thr_copy_QKV.partition_S(cKV);   // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)
    // Allocate predicate tensors for k
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));

    bool staged_q_inputs = false;
    if constexpr (kFusedSmallPrefill) {
        if (!pv_role) {
        static_assert(!Kernel_traits::Share_Q_K_smem && !Kernel_traits::Is_Q_in_regs);
        if constexpr (kResidentHeadGroups) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            static_assert(kNarrowSlotOffsets && Kernel_traits::kAssumeAlignedInputs);
            static_assert(kResidentK128 || Kernel_traits::kPairedTopK == 640 ||
                          Kernel_traits::kPairedTopK == 1024);
            static_assert(kResidentK128 ||
                          (Kernel_traits::kPairedTopK / (2 * kBlockN) - 1) % 3 == 1);
            const auto* query = reinterpret_cast<const Element*>(params.q) + s_q_idx * params.stride_q_s_q;
            const auto* indices = params.indices + s_q_idx * params.stride_indices_s_q;
            auto* rope = kFixedSwaBanks ? swa_rope(swa_rope_slot)
                : reinterpret_cast<float*>(head_scratch + Kernel_traits::kStagedRoPEOffset);
            const int thread = int(threadIdx.x);
            constexpr int kTailSlots = Kernel_traits::kPairedTopK - RoleBarriers::kThreads;
            constexpr bool kReadSmallTailFirst = kSingleQuery && kTailSlots == 128 && !kStageRawSlots;
            int tail_token = -1;
            if constexpr (kReadSmallTailFirst) {
                // The four tail warps issue their index read before the first
                // query and KV copies. Its result is consumed at slot publish.
                const int* tail_index = indices + RoleBarriers::kThreads + (thread & (kTailSlots - 1));
                if (thread < kTailSlots) tail_token = __ldg(tail_index);
            }
            if ((kFixedSwaBanks ? thread : tidx) < 16 && (!kResidentK128 || s_q_idx == first_query)) {
                const int position = __ldg(params.fused.token_positions + s_q_idx);
                const auto* rope_source = params.fused.cos_sin_cache + int64_t(position) * 64;
                __ppu_pipeline_memcpy_async_zfill(rope + 4 * tidx, rope_source + 4 * tidx, 16, 0, 1);
            }
            // Later queries have a committed Q copy from the previous output.
            if (kSingleQuery || s_q_idx == first_query)
                Kernel_traits::stage_splitd_q(sQ, query, num_heads, m_block, tidx);
            int32_t* raw_slots = nullptr;
            if constexpr (kStageRawSlots) {
                // The previous query retired both groups' scratch. The A
                // exchange plane remains free until the first QK(A).
                static_assert(std::is_same_v<SlotOffset, int32_t> && Kernel_traits::kScratchOffset % 16 == 0);
                static_assert(Kernel_traits::kPairedTopK * sizeof(int32_t) <= Kernel_traits::kSplitQDScoresBytes);
                raw_slots = reinterpret_cast<int32_t*>(smem_ + 3 * Kernel_traits::kKVBankBytes
                    + Kernel_traits::kScratchOffset);
                if (thread < Kernel_traits::kPairedTopK / 4) {
                    __ppu_pipeline_memcpy_async_zfill(raw_slots + 4 * thread, indices + 4 * thread, 16, 0, 1);
                }
            }
            if constexpr (kEarlyFirstB) {
                // Keep Q, RoPE and any raw indices in a group older than A.
                cute::cp_async_fence();
            }
            if constexpr (kResidentK128) {
                static_assert(Kernel_traits::kSlotCacheOffset % 16 == 0);
                if constexpr (kSkipEmptySwaPanel) {
                    if constexpr (kStageSingleQuerySwaSlots) {
                        if (thread < 32) {
                            __ppu_pipeline_memcpy_async_zfill(
                                paired_slot_offsets + 4 * thread, indices + 4 * thread, 16, 0, 1);
                        }
                    }
                    // Keep the metadata older than the first KV gather.
                    if (s_q_idx == first_query) cute::cp_async_fence();
                } else if (s_q_idx == first_query) {
                    if (thread < 32) {
                        __ppu_pipeline_memcpy_async_zfill(
                            paired_slot_offsets + 4 * thread, indices + 4 * thread, 16, 0, 1);
                    }
                    cute::cp_async_fence();
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __syncthreads();
                }
            }
            if constexpr (kResidentK128) {
                if (s_q_idx == first_query) {
                    issue_k128_a_panel(s_q_idx, topk_length, resident_swa_a_bank);
                    if (prefetch_narrow_swa_b) {
                        // A and the single B band share an async group and
                        // overlap both the Q visibility barrier and Q loads.
                        issue_k128_a_band(_0{}, s_q_idx, topk_length,
                            2 - resident_swa_a_bank, 0, Int<kBlockN>{});
                    }
                    cute::cp_async_fence();
                }
                if constexpr (kStageSingleQuerySwaSlots) {
                    // A can continue while the CTA prepares operands from Q.
                    FLASH_MLA_PIPE_WAIT_PRIOR(1);
                    __syncthreads();
                } else {
                    issue_k128_b_panel();
                }
            } else {
                issue_warp_panel(0, 0, _1{});
            }

            auto cache_slot = [&](int slot, int token) {
                if (!in_topk(slot)) token = -1;
                const bool valid = uint32_t(token) < uint32_t(params.s_kv);
                const uint32_t mask = __ballot_sync(0xffffffffu, valid);
                if constexpr (kReadSmallTailFirst) {
                    static_assert(kNarrowSlotOffsets && Kernel_traits::kPairedTopK == 640);
                    // Invalid tokens are multiplied modulo 2^32, then replaced
                    // with the same INT32_MIN sentinel without lane divergence.
                    const uint32_t product = uint32_t(token) * uint32_t(params.stride_kv_s_kv);
                    const uint32_t offset_bits = valid ? product : uint32_t(kInvalidSlotOffset);
                    SlotOffset offset;
                    __builtin_memcpy(&offset, &offset_bits, sizeof(offset));
                    paired_slot_offsets[slot] = offset;
                } else {
                    paired_slot_offsets[slot] = valid ? token * params.stride_kv_s_kv : kInvalidSlotOffset;
                }
                if (lane_idx == 0) paired_masks[slot / 32] = mask;
            };
            auto cache_slots = [&](auto staged) {
                auto read_slot = [&](int slot) {
                    if constexpr (decltype(staged)::value) return raw_slots[slot];
                    else return __ldg(indices + slot);
                };
                cache_slot(thread, read_slot(thread));
                if constexpr (kReadSmallTailFirst) {
                    if (thread < kTailSlots)
                        cache_slot(thread + RoleBarriers::kThreads, tail_token);
                } else {
                    const int slot = thread + RoleBarriers::kThreads;
                    if constexpr (kTailSlots == RoleBarriers::kThreads) {
                        cache_slot(slot, read_slot(slot));
                    } else if (thread < kTailSlots) {
                        cache_slot(slot, read_slot(slot));
                    }
                }
            };
            if constexpr (kResidentK128) {
                // The previous query staged raw slots. Only the validity
                // masks need to be published at this point.
                if (thread < Kernel_traits::kPairedTopK) {
                    const int token = [&] {
                        if constexpr (kStageSingleQuerySwaSlots) {
                            return paired_slot_offsets[thread];
                        } else if constexpr (kSkipEmptySwaPanel) {
                            if constexpr (kFixedSwaBanks) {
                                if (s_q_idx != first_query) return paired_slot_offsets[thread];
                            }
                            return __ldg(indices + thread);
                        } else {
                            return paired_slot_offsets[thread];
                        }
                    }();
                    const bool valid = in_topk(thread) && uint32_t(token) < uint32_t(params.s_kv);
                    const uint32_t mask = __ballot_sync(0xffffffffu, valid);
                    if (lane_idx == 0) paired_masks[thread / 32] = mask;
                }
            } else if constexpr (!kStageRawSlots) {
                cache_slots(_0{});
            }

            if constexpr (!kStageSingleQuerySwaSlots) {
                if constexpr (kEarlyFirstB || kResidentK128) {
                    // Allow the youngest KV copy to overlap with Q preparation.
                    FLASH_MLA_PIPE_WAIT_PRIOR(1);
                } else {
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                }
                __ppu_wait_tsmcnt(0);
                __syncthreads();
            }
            if constexpr (kStageRawSlots) {
                // B consumes two raw shared slots per half warp. Convert
                // them for the existing narrow gather before publishing the cache.
                const int column = 2 * warp_idx + (lane_idx >> 4);
                const int slot = kBlockN + column + head_group * kWarpGatherColumns;
                auto to_offset = [&](int row) -> SlotOffset {
                    const int raw = raw_slots[row];
                    return in_topk(row) && uint32_t(raw) < uint32_t(params.s_kv)
                        ? raw * params.stride_kv_s_kv : kInvalidSlotOffset;
                };
                cute::array<SlotOffset, 4> b_slots{};
                b_slots[0] = to_offset(slot);
                b_slots[1] = to_offset(slot + 2 * kWarpGatherColumns);
                issue_warp_panel_plane_from_slots(3 - q_bank, 1, _0{}, head_group, b_slots);
                cache_slots(_1{});
            } else if constexpr (kEarlyFirstB) {
                // Cached offsets are visible. A and B use different banks
                // and both copies can stay outstanding through RoPE.
                issue_warp_panel(3 - q_bank, 1, _0{});
            }
            if constexpr (!kQRoPEInRegisters) Kernel_traits::rotate_staged_splitd_q(sQ, rope, tidx);
            // Existing QK prologue loads the unrotated low fragment first and
            // synchronizes again before loading the final, rotated fragment.
            staged_q_inputs = true;
#endif
        } else if constexpr (kSplitQD) {
            const int32_t* indices = params.indices + s_q_idx * params.stride_indices_s_q;
            static_assert(Kernel_traits::kPairedTopK % 32 == 0 && Kernel_traits::kNThreads % 32 == 0);
            static_assert(kBlockN % 32 == 0);
            auto cache_slots = [&](auto already_staged) {
                constexpr bool kStaged = decltype(already_staged)::value;
                constexpr int kFullChunks = Kernel_traits::kPairedTopK / Kernel_traits::kNThreads;
                constexpr int kTailWarps = (Kernel_traits::kPairedTopK % Kernel_traits::kNThreads) / 32;
                const uint32_t token_limit = static_cast<uint32_t>(params.s_kv > 0 ? params.s_kv : 0);
                constexpr bool kPrefetchStaged = kStaged && kNarrowSlotOffsets
                    && Kernel_traits::kAssumeAlignedInputs && Kernel_traits::kNThreads == 256
                    && ((kFullChunks == 2 && (kTailWarps == 0 || kTailWarps == 4))
                        || (kFullChunks == 4 && kTailWarps == 0));
                cute::array<int32_t, kFullChunks + (kTailWarps > 0)> raw_slots;
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                if constexpr (kPrefetchStaged) {
                    const uint32_t base = cute::cast_smem_ptr_to_uint(staged_slots);
                    const uint32_t full = base + tidx * sizeof(int32_t);
                    cutlass::arch::shared_load<4>(&raw_slots[0], full);
                    cutlass::arch::shared_load<4>(&raw_slots[1], full + 1024);
                    if constexpr (kTailWarps == 4) {
                        // All lanes read an in-bounds tail entry; four warps publish it.
                        const uint32_t tail = base + (2 * Kernel_traits::kNThreads + (tidx & 127)) * sizeof(int32_t);
                        cutlass::arch::shared_load<4>(&raw_slots[2], tail);
                    } else if constexpr (kFullChunks == 4) {
                        cutlass::arch::shared_load<4>(&raw_slots[2], full + 2048);
                        cutlass::arch::shared_load<4>(&raw_slots[3], full + 3072);
                    }
                }
#endif
                auto cache_chunk = [&](auto chunk) {
                    constexpr int chunk_base = decltype(chunk)::value * Kernel_traits::kNThreads;
                    const int slot = chunk_base + tidx;
                    const int index = kPrefetchStaged ? raw_slots[chunk]
                        : (kStaged ? staged_slots[slot] : __ldg(indices + slot));
                    const bool live = in_topk(slot) && static_cast<uint32_t>(index) < token_limit;
                    const uint32_t bits = __ballot_sync(0xffffffffu, live);
                    paired_slot_offsets[slot] = live ? SlotOffset(index) * params.stride_kv_s_kv : kInvalidSlotOffset;
                    if (lane_idx == 0) paired_masks[chunk_base / 32 + warp_idx] = bits;
                };
                for_each(make_seq<kFullChunks>{}, cache_chunk);
                // The tail also enters in whole warps so each ballot has 32 lanes.
                if constexpr (kTailWarps > 0) {
                    if (warp_idx < kTailWarps) cache_chunk(Int<kFullChunks>{});
                }
            };
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            const auto* query = static_cast<const Element*>(params.q) + s_q_idx * params.stride_q_s_q;
            // Per-query bases and the RoPE table base are CTA-uniform. Its
            // 256-byte rows preserve alignment for every valid token position.
            if constexpr (Kernel_traits::kAssumeAlignedInputs) {
                static_assert(kNarrowSlotOffsets);
                staged_q_inputs = true;
            } else {
                staged_q_inputs = ((reinterpret_cast<uintptr_t>(query)
                    | reinterpret_cast<uintptr_t>(indices)
                    | reinterpret_cast<uintptr_t>(params.fused.cos_sin_cache)) & 15) == 0;
            }
            if (staged_q_inputs) {
                auto* rope = reinterpret_cast<float*>(smem_ + Kernel_traits::kStagedRoPEOffset);
                cute::array<int32_t, 4> first_a{};
                if constexpr (kSplitPvHeads) {
                    // Start the initial A index loads before issuing Q, RoPE
                    // and the bulk index copy. A keeps its own copy group.
                    const int half_warp_row = 2 * warp_idx + lane_idx / 16;
                    const int32_t* slots = indices + half_warp_row;
                    first_a[0] = __ldg(slots);
                    first_a[1] = __ldg(slots + 32);
                    first_a[2] = __ldg(slots + 16);
                    first_a[3] = __ldg(slots + 48);
                }
                if constexpr (kNarrowSlotOffsets) {
                    constexpr int kHeads = 64;
                    constexpr int kQCubeWidth = 64;
                    constexpr int kSourceCubeStride = kHeads * kQCubeWidth;
                    constexpr int kDestCubeStride = kBlockM * kQCubeWidth;
                    static_assert(kBlockM == 32 && kHeadDim == 512 && Kernel_traits::kSwizzle == 3);
                    constexpr auto q_layout = typename Kernel_traits::SmemLayoutQ{};
                    static_assert(q_layout(_0{}, Int<kQCubeWidth>{}) == kDestCubeStride);
                    const uint32_t warp = uint32_t(tidx) >> 5;
                    const uint32_t lane = uint32_t(tidx) & 31u;
                    const uint32_t row = ((warp & 1u) << 4) | (lane >> 1);
                    const uint32_t chunk = ((warp >> 1) << 4) | ((lane & 1u) << 3);
                    const uint32_t head = (uint32_t(m_block) << 5) | row;
                    const uint32_t src = (chunk >> 4) * kHeads * 16 + head * 16 + (chunk & 15u);
                    const auto dst = cute::Swizzle<3, 3, 3>{}(sQ.layout()(row, chunk));
                    // A whole Q cube advances above the bits used by the swizzle.
                    const Element* lane_src = query + src;
                    Element* lane_dst = cute::raw_pointer_cast(sQ.data()) + dst;
                    if (qk_owns_heads) {
                        #pragma unroll
                        for (int cube = 0; cube < kHeadDim / kQCubeWidth; ++cube) {
                            __ppu_pipeline_memcpy_async_zfill(lane_dst + cube * kDestCubeStride,
                                lane_src + cube * kSourceCubeStride, 16, 0, 1);
                        }
                    }
                } else {
                    Kernel_traits::stage_splitd_q(sQ, query, params.h_q, m_block, tidx);
                }
                if constexpr (kSplitHeadsSwa) {
                    cache_slots(_0{});
                } else if (tidx < Kernel_traits::kPairedTopK / 4) {
                    __ppu_pipeline_memcpy_async_zfill(staged_slots + tidx * 4, indices + tidx * 4, 16, 0, 1);
                }
                if (tidx < 16) {
                    const int position = __ldg(params.fused.token_positions + s_q_idx);
                    const float* src = params.fused.cos_sin_cache + int64_t(position) * 64;
                    __ppu_pipeline_memcpy_async_zfill(rope + tidx * 4, src + tidx * 4, 16, 0, 1);
                }
                if constexpr (kNarrowSlotOffsets) {
                    // Commit Q, RoPE and slots first. A uses global indices and
                    // lands in a separate bank, so its copy can run concurrently.
                    cute::cp_async_fence();
                    // A half-warp holds the D128 slice for one row. Each pair
                    // of raw slots is reused across the four D128 slices.
                    static_assert(kNWarps == 8 && kBlockN == 64 && kHeadDim == 512);
                    constexpr unsigned kCubeWidth = 64;
                    constexpr unsigned kRowsPerBand = 2 * kNWarps;
                    const unsigned lane = unsigned(threadIdx.x) & 31u;
                    const unsigned row = 2u * unsigned(warp_idx) + (lane >> 4);
                    const unsigned column = ((lane ^ row) & 7u) * 8u;
                    const unsigned first_row = row + ((lane >> 3) & 1u) * kRowsPerBand;
                    const auto* kv = static_cast<const Element*>(params.kv) + (lane & 15u) * 8u;
                    auto* bank = cute::raw_pointer_cast(sK.data()) + first_row * kCubeWidth + column;
                    const auto limit = static_cast<uint32_t>(params.s_kv);
                    for_each(make_seq<2>{}, [&](auto group) {
                        constexpr unsigned kFirst = decltype(group)::value * kRowsPerBand;
                        constexpr int kGroup = decltype(group)::value;
                        const int32_t a = kSplitPvHeads ? first_a[2 * kGroup]
                            : __ldg(indices + row + kFirst);
                        const int32_t b = kSplitPvHeads ? first_a[2 * kGroup + 1]
                            : __ldg(indices + row + kFirst + 2 * kRowsPerBand);
                        const bool live_a = in_topk(row + kFirst) && static_cast<uint32_t>(a) < limit;
                        const bool live_b = in_topk(row + kFirst + 2 * kRowsPerBand)
                            && static_cast<uint32_t>(b) < limit;
                        const int32_t a_offset = (live_a ? a : 0) * params.stride_kv_s_kv;
                        const int32_t b_offset = (live_b ? b : 0) * params.stride_kv_s_kv;
                        for_each(make_seq<4>{}, [&](auto slice) {
                            constexpr unsigned kD = 128 * decltype(slice)::value;
                            constexpr unsigned kDest = (kFirst + kBlockN * decltype(slice)::value)
                                * 2 * kCubeWidth;
                            __ppu_pipeline_memcpy_async_zfill(bank + kDest,
                                kv + a_offset + kD, 16, live_a ? 0 : 16, 1);
                            __ppu_pipeline_memcpy_async_zfill(bank + kDest + 4 * kRowsPerBand * kCubeWidth,
                                kv + b_offset + kD, 16, live_b ? 0 : 16, 1);
                        });
                    });
                    cute::cp_async_fence();
                    // The cache and RoPE rotation only need the first group.
                    FLASH_MLA_PIPE_WAIT_PRIOR(1);
                    __ppu_wait_tsmcnt(0);
                    __ppu_barrier_sync(14, Kernel_traits::kNThreads, 0u);
                } else {
                    cute::cp_async_fence();
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __syncthreads();
                    issue_warp_panel(0, 0, _2{});
                }
                if constexpr (!kSplitHeadsSwa) cache_slots(_1{});
                if (qk_owns_heads) Kernel_traits::rotate_staged_splitd_q(sQ, rope, tidx);
            } else
#endif
            {
                issue_warp_panel(0, 0, _1{});
                cache_slots(_0{});
                Kernel_traits::template load_fused_q<Kernel_traits>(params, sQ, smem_, tidx, m_block, s_q_idx);
            }
        } else {
            const bool live = nxt_token_idx >= 0 && nxt_token_idx < params.s_kv
                && load_col_idx < topk_length;
            tKgK.data() = reinterpret_cast<Element*>(params.kv)
                + nxt_token_idx * (index_t)params.stride_kv_s_kv + (tidx % 8) * 8;
            gmem_tiled_copy_K.pred = live;
            cute::copy(gmem_tiled_copy_K, tKgK, tKsK);
            if (writes_valid_index) {
                smem_valid_indices(0, col_in_indices) = live;
            }
            cute::cp_async_fence();
            if (n_block_max > 1) prefetch_indices(1);
            Kernel_traits::template load_fused_q<Kernel_traits>(params, sQ, smem_, tidx, m_block, s_q_idx);
        }
        }
    } else if constexpr (kPairedQK) {
        if (warp_idx < kBlockM / 8) {
            copy_paired_q<kBlockM, kHeadDim / 64>(
                gmem_tiled_copy_Q, tQgQ, tQsQ, warp_idx);
        }
    } else {
    copy<false, true>(gmem_tiled_copy_Q, tQgQ, tQsQ, tQcQ, tQpQ,
                             params.h_q - m_block * kBlockM);
    if (Kernel_traits::Is_Q_in_regs) { cute::cp_async_fence(); }
    }

    if constexpr (Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<0>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
        __syncthreads();
    }

    // KV not use AIU copy
#if DSA_SIM_AIU
#if USE_AIU && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    using SmemCopyK = std::conditional_t<kPairedQK, typename PairedCopies::SmemK,
                                        typename KVCacheGmem::SmemCopyAtomK>;
    using SmemCopyV = std::conditional_t<kPairedQK, typename PairedCopies::SmemV,
                                        typename KVCacheGmem::SmemCopyAtomV>;
#else
    using SmemCopyK = typename KVCacheGmem::SmemCopyAtomK;
    using SmemCopyV = typename KVCacheGmem::SmemCopyAtomV;
#endif
    auto smem_tiled_copy_K = make_tiled_copy_B(SmemCopyK{}, tiled_mma_s);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(qk_warp_idx * 32);
    auto tSsK = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));
    auto tSsK_double = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK_double));
    auto tSsK_third = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK_third));

    auto smem_tiled_copy_V = make_tiled_copy_B(SmemCopyV{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(warp_idx * 32);
    auto tOsVt = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt));
    auto tOsVt_double = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt_double));
    auto tOsVt_third = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt_third));
#else
    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtom{}, tiled_mma_s);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(qk_tidx);
    auto tSsK = smem_thr_copy_K.partition_S(sK);
    auto tSsK_double = smem_thr_copy_K.partition_S(sK_double);
    auto tSsK_third = smem_thr_copy_K.partition_S(sK_third);

    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomTransposed{}, tiled_mma_o);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    auto tOsVt = smem_thr_copy_V.partition_S(sVt);
    auto tOsVt_double = smem_thr_copy_V.partition_S(sVt_double);
    auto tOsVt_third = smem_thr_copy_V.partition_S(sVt_third);
#endif

    Tensor cK = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));    // (BLK_N,BLK_K) -> (blk_n,blk_k)
    Tensor tKcK = gmem_thr_copy_Q.partition_S(cK);   // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)
    Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));

    auto smem_tiled_copy_S = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomS{}, tiled_mma_s);
    auto smem_thr_copy_S = smem_tiled_copy_S.get_thread_slice(qk_tidx);
    Tensor tSsS = smem_thr_copy_S.partition_D(sP);

    auto smem_tiled_copy_P = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomP{}, tiled_mma_o);
    auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tidx);
    Tensor tOsP = smem_thr_copy_P.partition_S(sP);
    Tensor tOsP_pair = smem_thr_copy_P.partition_S(sP_pair);

    int n_block = 0;

    // use kv_block_num to decide number.
    int kv_store_num = 0;
    int kv_load_num = 0;

    // int* gIndices = params.indices + (int64_t)s_q_idx * params.stride_indices_s_q;   // [topk]
    Element *gK_base = reinterpret_cast<Element *>(params.kv);

    // row is threadIdx.x/8. error tKgK = gK_base + (threadIdx.x/8) * 576 +  8*(threadIdx.x%8)
    // real row is gIndices[threadIdx.x/8]
    // real tKgK= gK_base + indice_idx * 576 +  72*(threadIdx.x%8)
    int indice_idx = nxt_token_idx;

    bool is_token_valid = indice_idx >= 0 && indice_idx < params.s_kv;

    if constexpr (HAVE_TOPK_LENGTH) {
        is_token_valid &= (load_col_idx < topk_length);
    }

    if constexpr (!kFusedSmallPrefill) {
    tKgK.data() = gK_base + indice_idx * (index_t)params.stride_kv_s_kv + (tidx%8)*8;
    gmem_tiled_copy_K.pred = is_token_valid;
    if constexpr (kPairedQK) {
        copy_paired_k<kBlockN, 0, kHeadDim / 64>(
            tKgK, sK.data().get(), tidx, is_token_valid);
    } else {
        cute::copy(gmem_tiled_copy_K, tKgK, tKsK);
    }

    if (n_block < n_block_max - 1) {
        nxt_token_idx = __ldg(gIndices_ptr + (n_block + 1)* kBlockN);
    }

    if (writes_valid_index) {
        smem_valid_indices(kv_store_num%2, col_in_indices) = is_token_valid;
    }
    }

    kv_store_num++;
    if constexpr (!kFusedSmallPrefill) {
        cute::cp_async_fence();
    }

    if constexpr (Kernel_traits::Is_Q_in_regs && !Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<1>();
        __syncthreads();
        Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
        CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(tSrQ_copy_view));            // M
        cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
    }

    clear(acc_o);

    flash::SoftmaxBetweenWarps<USE_MMA_M8, kBlockM, AtomLayoutQ, AtomLayoutP, kNWarps0/AtomLayoutQ, 1/*ForceUseTsm*/> softmax;
    if constexpr (kFusedSmallPrefill || (kBlockM == 16 && kBlockN == 32) ||
                  (HAVE_TOPK_LENGTH && kHeadDim == 576 && kBlockM <= 32)) {
        // Empty lengths skip the first QK iteration that initializes these fragments.
        if (topk_length == 0) {
            cute::fill(softmax.row_max, -INFINITY);
            cute::clear(softmax.row_sum);
        }
    }

    float* split_qk_scores = nullptr;
    if constexpr (kSplitQD) {
        static_assert(kHeadDim == 512 && kNWarps == 8 && kNWarps0 == 4 && AtomLayoutQ == 2);
        split_qk_scores = reinterpret_cast<float*>(head_scratch + Kernel_traits::kScratchOffset);
    }

#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    constexpr int kTsmUnitBytes = 16;
    constexpr int kKCubeD = KVCacheGmem::kBlockKSmem;
    constexpr int kKRowUnits = kKCubeD * sizeof(Element) / kTsmUnitBytes;
    constexpr int kKCubeUnits = kBlockN * kKRowUnits;
    constexpr int kBankUnits = kHeadDim / kKCubeD * kKCubeUnits;
    constexpr int kRowsPerMma = 16;
    constexpr int kStepsPerCube = kKCubeD / kRowsPerMma;
    constexpr int kDStepUnits = kRowsPerMma * sizeof(Element) / kTsmUnitBytes;
    constexpr int kRowHalfUnits = (kRowsPerMma / 2) * kKRowUnits;
    uint32_t kv_tsm_base = 0;
    uint32_t split_k_base = 0;
    if constexpr (kSplitQD) {
        static_assert(std::is_same_v<Element, cutlass::bfloat16_t> && kKCubeD == 64);
        CUTE_STATIC_ASSERT_V(size(sK) == Int<kBlockN * kHeadDim>{});
        static_assert(kBankUnits * kTsmUnitBytes == Kernel_traits::kKVBankBytes);
        // Two adjacent N16 repeats per warp occupy separate 32-row bands.
        const int first_row = (qk_warp_idx / AtomLayoutQ) * kBlockN;
        const int first_d_cube = (warp_idx / kNWarps0) * (kHeadDim / (2 * kKCubeD));
        kv_tsm_base = cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(sK.data())) / kTsmUnitBytes;
        split_k_base = kv_tsm_base + first_d_cube * kKCubeUnits + first_row * kKRowUnits;
    }
#endif

    if constexpr (kSplitQD) {
        // The split QK/PV roles use a fixed TopK with two KV panels per iteration.
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        constexpr bool kPrefetchNextA = !kResidentK128 && kNarrowSlotOffsets
            && (Kernel_traits::kAssumeAlignedInputs || kQkPvRoles);
#else
        constexpr bool kPrefetchNextA = false;
#endif
        auto wait_panel = [] {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            // Drain both copy groups before the panel can be consumed.
            FLASH_MLA_PIPE_WAIT_PRIOR(0);
#else
            flash::cp_async_wait<0>();
#endif
        };
        // The single K128 pair can use the operand rings without issuing a
        // gather for a later pair.
        constexpr bool kUseQkOperandRing = kPrefetchNextA || kResidentK128;
        constexpr int kSteps = kHeadDim / (2 * 16);
        constexpr int kScoreThreads = kNWarps0 * 32;
        constexpr int kThreads = Kernel_traits::kNThreads;
        constexpr int kTiles = Kernel_traits::kPairedTopK / kBlockN;
        const int paired_tiles = [&] {
            if constexpr (kFixedHeads == 64 && kEarlyFirstB) {
                if constexpr (Kernel_traits::kRuntimeTopKLength)
                    return 2 * max(1, cute::ceil_div(topk_length, 2 * kBlockN));
            }
            return (kQkPvRoles || kResidentHeadGroups || kSplitHeadsSwa) ? kTiles : n_block_max;
        }();
        static_assert(!kQkPvRoles || (kThreads == RoleBarriers::kRoleThreads && Kernel_traits::kPairedTopK % kBlockN == 0
            && kTiles >= 2 && kTiles % 2 == 0));
        constexpr int kScoresPerThread = kBlockM * kBlockN / kScoreThreads;
        static_assert(kThreads == 2 * kScoreThreads && kScoresPerThread == 16);
        static_assert(Kernel_traits::kSplitQDScoresBytes == 2 * kThreads * sizeof(float4));
        static_assert(Kernel_traits::kScratchOffset % alignof(float4) == 0);
        static_assert(Kernel_traits::kSecondScoreOffset % alignof(float4) == 0);
        auto* exchange_a = reinterpret_cast<float4*>(split_qk_scores);
        auto* exchange_b = reinterpret_cast<float4*>(head_scratch + Kernel_traits::kSecondScoreOffset);
        CUTE_STATIC_ASSERT_V(size<2>(tSrQ) == Int<kSteps>{});
        CUTE_STATIC_ASSERT_V(size<2>(tSsQ) == Int<2 * kSteps>{});
        CUTE_STATIC_ASSERT_V(size<2>(tSsK) == Int<2 * kSteps>{});
        auto pv_bank_units = [&](int bank) -> uint32_t {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            return kv_tsm_base + bank * kBankUnits;
#else
            return 0;
#endif
        };
        auto final_o_scale = make_tensor(make_smem_ptr(
            reinterpret_cast<float*>(head_scratch + Kernel_traits::kFinalOScaleOffset)),
            Shape<Int<kBlockM>>{}, Stride<_1>{});
        // QK has retained Q in registers by the time the odd pair writes P.
        // Its alternate P(A), P(B) and rescale live in the released Q prefix.
        static_assert(!kQkPvRoles || (2 * Kernel_traits::kSmemPSize + kBlockM * sizeof(float)
            <= Kernel_traits::kSmemQSize));
        auto sP_alt = make_tensor(sQ.data(), sP.layout());
        auto sP_pair_alt = make_tensor(sP_alt.data() + size(sP_alt), sP_pair.layout());
        auto row_scale_alt = make_tensor(make_smem_ptr(
            reinterpret_cast<ElementAccum*>(cute::raw_pointer_cast(sP_pair_alt.data() + size(sP_pair_alt)))),
            smem_row_scale.layout());
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        if constexpr (kQkPvRoles) {
            if (pv_role) {
                int bank_a = 0, bank_b = 1, bank_c = 2;
                auto use_bank = [&](int bank) {
                    return bank == 0 ? tOsVt : (bank == 1 ? tOsVt_double : tOsVt_third);
                };
                #pragma unroll 1
                for (int tile = 0; tile < kTiles; tile += 2) {
                    __ppu_barrier_sync(RoleBarriers::kPFirstReady, RoleBarriers::kThreads, 15u);
                    auto p_a = tile & 2 ? sP_alt : sP;
                    auto p_b = tile & 2 ? sP_pair_alt : sP_pair;
                    auto row_scale = tile & 2 ? row_scale_alt : smem_row_scale;
                    auto source_p_a = smem_thr_copy_P.partition_S(p_a);
                    auto source_p_b = smem_thr_copy_P.partition_S(p_b);
                    auto v_a = use_bank(bank_a);
                    auto v_b = use_bank(bank_b);
                    const uint32_t v_a_units = pv_bank_units(bank_a);
                    flash::prime_pv_v_m32(tOrVt, v_a, smem_tiled_copy_V, smem_thr_copy_V, v_a_units, warp_idx);
                    auto release_a = [&](auto phase) {
                        if constexpr (decltype(phase)::value == (kSplitPvHeads ? 0 : 1)) {
                            if (tile + 2 < kTiles) {
                                // Final V fragments have all been issued into registers.
                                __ppu_wait_tsmcnt(0);
                                __ppu_barrier_arrive(RoleBarriers::kAReleased, RoleBarriers::kThreads, 15u);
                            }
                        }
                    };
                    if (tile == 0) {
                        flash::gemm_pv_rescale_m32<false, true>(acc_o, tOrP, tOrVt, source_p_a, v_a, tiled_mma_o,
                            smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V,
                            row_scale, p_a, v_a_units, warp_idx, release_a,
                            true, false, true, pv_head_repeat);
                    } else {
                        flash::gemm_pv_rescale_m32<true, true>(acc_o, tOrP, tOrVt, source_p_a, v_a, tiled_mma_o,
                            smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V,
                            row_scale, p_a, v_a_units, warp_idx, release_a,
                            true, false, true, pv_head_repeat);
                    }
                    // QK publishes P(B) separately while PV(A) runs.
                    __ppu_barrier_sync(RoleBarriers::p_ready(tile), RoleBarriers::kThreads, 15u);
                    flash::gemm_pv_rescale_m32<false, false>(acc_o, tOrP, tOrVt, source_p_b, v_b, tiled_mma_o,
                        smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V,
                        row_scale, p_b, pv_bank_units(bank_b), warp_idx,
                        nullptr, true, false, true, pv_head_repeat);
                    if (tile + 4 < kTiles) {
                        // This releases both the old B bank and the P parity
                        // that will be written two pairs later.
                        __ppu_wait_tsmcnt(0);
                        __ppu_barrier_arrive(RoleBarriers::kPairDone, RoleBarriers::kThreads, 15u);
                    }
                    const int retired_a = bank_a;
                    bank_a = bank_c;
                    bank_c = bank_b;
                    bank_b = retired_a;
                }
                __ppu_barrier_sync(RoleBarriers::kNormReady, RoleBarriers::kThreads, 15u);
                if constexpr (!kSplitPvHeads) {
                    softmax.template softmax_rescale_o(acc_o, final_o_scale);
                }
                Kernel_traits::template store_splitd_register_output<Kernel_traits, true>(
                    params, acc_o, smem_, tidx, m_block, s_q_idx, Kernel_traits::kAssumeAlignedInputs,
                    pv_head_repeat);
                return;
            }
        }
#endif
        auto qk_publish = [] {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            if constexpr (kResidentHeadGroups) __ppu_wait_tsmcnt(0);
            if constexpr (kQkPvRoles) {
                __ppu_wait_tsmcnt(0);
                __ppu_barrier_sync(RoleBarriers::kQkOnly, RoleBarriers::kRoleThreads, 15u);
            } else
#endif
            {
                __syncthreads();
            }
        };
        const int first_d_step = (warp_idx / kNWarps0) * kSteps;
        const int max_barrier = kResidentHeadGroups ? 1 + 2 * head_group : 1;
        const int m_warp = warp_idx & 1;
        const int n_warp = (warp_idx & 3) >> 1;
        const int d_group = warp_idx >> 2;
        const int row = 16 * m_warp + 8 * d_group + lane_idx / 4;
        const bool quad_leader = lane_idx % 4 == 0;
        constexpr bool kInlineOutputNorm = kGuardedPv || kResidentK128;
        float* final_partner_sum = nullptr;
        if constexpr (kResidentK128) {
            // This tail of the group workspace is past the P, row state and
            // legacy validity planes and before the split-QK score exchange.
            static_assert(Kernel_traits::kScratchOffset >=
                2 * Kernel_traits::kSmemPSize + 4 * kBlockM * sizeof(float)
                + 3 * kBlockN * sizeof(bool));
            final_partner_sum = reinterpret_cast<float*>(
                head_scratch + Kernel_traits::kScratchOffset - kBlockM * sizeof(float));
        }

        const int group_barrier = head_group == 0 ? 13 : 15;
        constexpr bool kEarlySwaV = kStageSingleQuerySwaSlots;
        auto qk_panel = [&](auto& owned_scores, int bank, float4* exchange,
                            auto prime_a, auto six_fragment_ring, auto before_first_mma, auto after_first_mma,
                            auto a_midpoint, auto one_n_fragment) {
            constexpr bool kOneNFragment = decltype(one_n_fragment)::value;
            auto scores = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});
            if constexpr (!kEarlySwaV) clear(scores);
            CUTE_STATIC_ASSERT_V(size(scores) == Int<kScoresPerThread>{});
            CUTE_STATIC_ASSERT_V(size<0>(scores) == _8{});
            CUTE_STATIC_ASSERT_V(size<1>(scores) == _1{});
            CUTE_STATIC_ASSERT_V(size<2>(scores) == _2{});
            auto k_copy_view = smem_thr_copy_K.retile_D(tSrK);
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            CUTE_STATIC_ASSERT_V(size<0>(k_copy_view) == _8{});
            CUTE_STATIC_ASSERT_V(size<1>(k_copy_view) == _2{});
            const uint32_t bank_base = split_k_base + bank * kBankUnits;
            constexpr bool kPrimeA = decltype(prime_a)::value;
            constexpr bool kSixFragmentRing = decltype(six_fragment_ring)::value;
            constexpr int kPrimedFragments = 9;
            auto load_k_fragment = [&](auto step, auto panel, auto slot) {
                constexpr int d_step = decltype(step)::value;
                constexpr int cube = d_step / kStepsPerCube;
                constexpr int side = cube & 1;
                // Each D16 combines one D8 from each cube in the pair.
                constexpr int d_offset = (cube & ~1) * kKCubeUnits
                    + (d_step % kStepsPerCube) * kDStepUnits + side;
                constexpr int sbo = kRowsPerMma * kKRowUnits + (side ? -1 : 1);
                constexpr int n_panel = decltype(panel)::value;
                constexpr int n_offset = n_panel * (kBlockN / 2) * kKRowUnits;
                const uint32_t address = bank_base + d_offset + n_offset;
                auto dst = k_copy_view(_, panel, slot);
                cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false>()(
                    reinterpret_cast<int*>(cute::raw_pointer_cast(dst.data())),
                    static_cast<int>(address), kRowHalfUnits, sbo, 0);
            };
            auto load_k_step = [&](auto step) {
                for_each(make_seq<2>{}, [&](auto panel) {
                    load_k_fragment(step, panel, step);
                });
            };
            if constexpr (kPrimeA) {
                constexpr int kRingFragments = 10;
                static_assert(kSteps == 16);
                static_assert(kRingFragments == kPrimedFragments + 1 && kRingFragments % 2 == 0);
                auto load_a_fragment = [&](auto index) {
                    constexpr int fragment = decltype(index)::value;
                    load_k_fragment(Int<fragment / 2>{}, Int<fragment % 2>{},
                        Int<(fragment % kRingFragments) / 2>{});
                };
                // Prime D0–D3 for both N panels and D4 for N0.
                for_each(make_seq<kPrimedFragments>{}, load_a_fragment);
                __ppu_sched_bound();
                if constexpr (kEarlySwaV) clear(scores);
                before_first_mma();
                for_each(make_seq<2 * kSteps>{}, [&](auto index) {
                    constexpr int fragment = decltype(index)::value;
                    auto panel = Int<fragment % 2>{};
                    auto score_tile = scores(_, _0{}, panel);
                    auto q = tSrQ(_, _0{}, Int<fragment / 2>{});
                    auto k = tSrK(_, panel, Int<(fragment % kRingFragments) / 2>{});
                    cute::gemm(tiled_mma_s, q, k, score_tile);
                    if constexpr (fragment == 1) after_first_mma();
                    if constexpr (fragment == 15) a_midpoint();
                    // Refill D4/N1 after D0/N0, then resume refilling
                    // one fragment per MMA at D1/N0.
                    constexpr int next = fragment == 0 ? kPrimedFragments : fragment + kPrimedFragments - 1;
                    if constexpr (fragment != 1 && next < 2 * kSteps) load_a_fragment(Int<next>{});
                });
            } else if constexpr (kSixFragmentRing) {
                constexpr int kRingFragments = 6;
                constexpr int kNFragments = kOneNFragment ? 1 : 2;
                constexpr int kFragments = kNFragments * kSteps;
                static_assert(!kOneNFragment || !kSplitPvHeads);
                static_assert(kSteps == 16 && kRingFragments % 2 == 0);
                auto load_ring_fragment = [&](auto index) {
                    constexpr int fragment = decltype(index)::value;
                    load_k_fragment(Int<fragment / kNFragments>{}, Int<fragment % kNFragments>{},
                        Int<(fragment % kRingFragments) / kNFragments>{});
                };
                for_each(make_seq<kRingFragments>{}, load_ring_fragment);
                __ppu_sched_bound();
                if constexpr (kEarlySwaV) clear(scores);
                before_first_mma();
                auto mma_ring_fragment = [&](auto index) {
                    constexpr int fragment = decltype(index)::value;
                    auto panel = Int<fragment % kNFragments>{};
                    auto score_tile = scores(_, _0{}, panel);
                    auto q = tSrQ(_, _0{}, Int<fragment / kNFragments>{});
                    auto k = tSrK(_, panel, Int<(fragment % kRingFragments) / kNFragments>{});
                    cute::gemm(tiled_mma_s, q, k, score_tile);
                };
                constexpr int kMainFragments = kFragments - (kSplitPvHeads ? 3 : 0);
                for_each(make_seq<kMainFragments>{}, [&](auto index) {
                    constexpr int fragment = decltype(index)::value;
                    constexpr int refill = fragment + kRingFragments;
                    mma_ring_fragment(index);
                    if constexpr (fragment == 1) after_first_mma();
                    // Each refill reuses the slot of its last MMA consumer.
                    if constexpr (refill < kFragments) load_ring_fragment(Int<refill>{});
                });
                if constexpr (kSplitPvHeads) {
                    auto finish_panel = [&](auto row) {
                        constexpr int kRow = decltype(row)::value;
                        // Both N fragments are resident. N0's exchange runs
                        // while the last two independent N1 MMAs complete.
                        mma_ring_fragment(Int<2 * kSteps - 2>{});
                        sparse_pair_publish_rows<kRow, 0>(scores, owned_scores, exchange + tidx);
                        __ppu_sched_bound();
                        mma_ring_fragment(Int<2 * kSteps - 3>{});
                        mma_ring_fragment(Int<2 * kSteps - 1>{});
                        sparse_pair_publish_rows<kRow, 1>(scores, owned_scores, exchange + kThreads + tidx);
                    };
                    if (warp_idx < kNWarps0) {
                        finish_panel(_0{});
                    } else {
                        finish_panel(_2{});
                    }
                    return;
                }
            } else
#else
            auto src = bank == 0 ? tSsK : (bank == 1 ? tSsK_double : tSsK_third);
            auto load_k_step = [&](auto step) {
                cute::copy(smem_tiled_copy_K, src(_, _, first_d_step + int(step)),
                           k_copy_view(_, _, step));
            };
#endif
            {
                load_k_step(_0{});
                load_k_step(_1{});
                if constexpr (kEarlySwaV) clear(scores);
                before_first_mma();
                cute::gemm(tiled_mma_s, tSrQ(_, _, _0{}), tSrK(_, _, _0{}), scores);
                after_first_mma();
                for_each(make_seq<kSteps - 1>{}, [&](auto remaining) {
                    constexpr int d_step = decltype(remaining)::value + 1;
                    auto step = Int<d_step>{};
                    constexpr int next_step = decltype(step)::value + 1;
                    if constexpr (next_step < kSteps) load_k_step(Int<next_step>{});
                    cute::gemm(tiled_mma_s, tSrQ(_, _, step), tSrK(_, _, step), scores);
                });
            }
            // The two D groups hold identical logical score coordinates. Each
            // gives the peer the row half it owns, in two vectors of four scores.
            if (warp_idx < kNWarps0) {
                sparse_pair_publish_rows<0, 0>(scores, owned_scores, exchange + tidx);
                if constexpr (!kOneNFragment)
                    sparse_pair_publish_rows<0, 1>(scores, owned_scores, exchange + kThreads + tidx);
            } else {
                sparse_pair_publish_rows<2, 0>(scores, owned_scores, exchange + tidx);
                if constexpr (!kOneNFragment)
                    sparse_pair_publish_rows<2, 1>(scores, owned_scores, exchange + kThreads + tidx);
            }
        };
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        constexpr bool kContiguousQkN = true;
        auto load_panel_mask = [&](int tile) {
            const int n_warp = qk_warp_idx / AtomLayoutQ;
            return static_cast<uint32_t>(__builtin_ppu_to_uniform_b32(paired_masks[tile * 2 + n_warp]));
        };
        auto apply_panel_mask = [&](auto& owned_scores, uint32_t mask) {
            const int first_col = 2 * (lane_idx % 4);
            sparse_pair_mask_rows<0>(owned_scores, mask >> first_col);
            sparse_pair_mask_rows<1>(owned_scores, mask >> (first_col + 16));
        };
#else
        constexpr bool kContiguousQkN = false;
#endif
        auto merge_panel = [&](auto& owned_scores, const float4* exchange, int tile,
                               int panel_warp = 0, bool merge_second_fragment = true) {
            const int peer = tidx ^ kScoreThreads ^ panel_warp;
            static_assert(kBlockN == 64);
            if (warp_idx < kNWarps0) {
                sparse_pair_merge_rows<0, 0>(owned_scores, exchange + peer);
                if (merge_second_fragment)
                    sparse_pair_merge_rows<0, 1>(owned_scores, exchange + kThreads + peer);
            } else {
                sparse_pair_merge_rows<2, 0>(owned_scores, exchange + peer);
                if (merge_second_fragment)
                    sparse_pair_merge_rows<2, 1>(owned_scores, exchange + kThreads + peer);
            }
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            if constexpr (!kNarrowSlotOffsets) {
                const uint32_t mask = load_panel_mask(tile);
                if (mask != 0xffffffffu) apply_panel_mask(owned_scores, mask);
            }
#else
            const int n_warp = qk_warp_idx / AtomLayoutQ;
            const int first_col = 2 * (lane_idx % 4);
            const uint32_t* masks = paired_masks + tile * 2;
            const uint32_t mask_lo = masks[0];
            const uint32_t mask_hi = masks[1];
            if ((mask_lo & mask_hi) != 0xffffffffu) {
                const int interleaved_col = first_col + 16 * n_warp;
                sparse_pair_mask_rows<0>(owned_scores, mask_lo >> interleaved_col);
                sparse_pair_mask_rows<1>(owned_scores, mask_hi >> interleaved_col);
            }
#endif
        };

        auto qk_narrow_pair = [&](auto& owned_a, auto& owned_b, auto with_b, uint32_t kv_address) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            if constexpr (kInterleaveSwaPanels) {
                constexpr bool kWithB = decltype(with_b)::value;
                constexpr int kPanels = kWithB ? 3 : 2;
                constexpr int kRing = kWithB ? 9 : 6;
                constexpr int kFragments = kSteps * kPanels;
                auto a = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});
                auto b = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});
                auto k_copy = smem_thr_copy_K.retile_D(tSrK);

                auto load_k = [&, kv_address](auto fragment_id) {
                    constexpr int fragment = decltype(fragment_id)::value;
                    constexpr int panel = fragment % kPanels;
                    constexpr int step = fragment / kPanels;
                    constexpr int cube = step / kStepsPerCube;
                    constexpr int side = cube & 1;
                    constexpr int stride = kRowsPerMma * kKRowUnits + (side ? -1 : 1);
                    constexpr int offset = (cube & ~1) * kKCubeUnits
                        + (step % kStepsPerCube) * kDStepUnits + side
                        + (panel == 2 ? 2 * kBankUnits : panel * (kBlockN / 2) * kKRowUnits);
                    constexpr int slot = fragment % kRing;
                    auto dst = k_copy(_, Int<slot % 2>{}, Int<slot / 2>{});
                    cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false>()(
                        reinterpret_cast<int*>(cute::raw_pointer_cast(dst.data())),
                        static_cast<int>(kv_address + offset), kRowHalfUnits, stride, 0);
                };
                for_each(make_seq<kRing>{}, load_k);
                __ppu_sched_bound();
                clear(a);
                if constexpr (kWithB) clear(b);
                for_each(make_seq<kFragments>{}, [&](auto index) {
                    constexpr int fragment = decltype(index)::value;
                    constexpr int slot = fragment % kRing;
                    constexpr int panel = fragment % kPanels;
                    auto q = tSrQ(_, _0{}, Int<fragment / kPanels>{});
                    auto k = tSrK(_, Int<slot % 2>{}, Int<slot / 2>{});
                    if constexpr (panel == 2) {
                        auto tile = b(_, _0{}, _0{});
                        cute::gemm(tiled_mma_s, q, k, tile);
                    } else {
                        auto tile = a(_, _0{}, Int<panel>{});
                        cute::gemm(tiled_mma_s, q, k, tile);
                    }
                    if constexpr (fragment + kRing < kFragments) load_k(Int<fragment + kRing>{});
                });
                auto publish = [&](auto row) {
                    constexpr int kRow = decltype(row)::value;
                    sparse_pair_publish_rows<kRow, 0>(a, owned_a, exchange_a + tidx);
                    sparse_pair_publish_rows<kRow, 1>(a, owned_a, exchange_a + kThreads + tidx);
                    if constexpr (kWithB)
                        sparse_pair_publish_rows<kRow, 0>(b, owned_b, exchange_b + tidx);
                };
                if (warp_idx < kNWarps0) publish(_0{});
                else publish(_2{});
            }
#endif
        };

        auto q_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        CUTE_STATIC_ASSERT_V(size<0>(q_copy_view) == _8{});
        CUTE_STATIC_ASSERT_V(size<1>(q_copy_view) == _1{});
        static_assert(kBlockM == 32 && Kernel_traits::kBlockKSmem == kKCubeD);
        constexpr int kQCubeUnits = kBlockM * kKRowUnits;
        const int first_q_row = (kSplitPvHeads ? pv_head_repeat : qk_warp_idx % AtomLayoutQ) * kRowsPerMma;
        const uint32_t q_base = cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(sQ.data())) / kTsmUnitBytes
            + (first_d_step / kStepsPerCube) * kQCubeUnits + first_q_row * kKRowUnits;
        auto load_q_step = [&](auto step) {
            constexpr int d_step = decltype(step)::value;
            constexpr int cube = d_step / kStepsPerCube;
            constexpr int side = cube & 1;
            constexpr int d_offset = (cube & ~1) * kQCubeUnits
                + (d_step % kStepsPerCube) * kDStepUnits + side;
            // Q keeps its 32-row cube layout. Its paired D8s match K's
            // operands, with a shorter stride between the two Q cubes.
            constexpr int lbo = kQCubeUnits + (side ? -1 : 1);
            auto dst = q_copy_view(_, _0{}, step);
            const uint32_t address = q_base + d_offset;
            cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false>()(
                reinterpret_cast<int*>(cute::raw_pointer_cast(dst.data())),
                static_cast<int>(address), lbo, kRowHalfUnits, 0);
        };
#else
        auto load_q_step = [&](auto step) {
            cute::copy(smem_tiled_copy_Q, tSsQ(_, _, first_d_step + int(step)),
                       q_copy_view(_, _, step));
        };
#endif

        constexpr int kEarlyQSteps = kSteps / 2;
        int bank_a = kResidentK128 ? resident_swa_a_bank : 0;
        int bank_b = kResidentK128 ? 2 - resident_swa_a_bank : (kResidentHeadGroups ? 3 - q_bank : 1);
        int bank_c = kResidentHeadGroups ? q_bank : 2;
        if constexpr (kQRoPEInRegisters) {
            constexpr int kRopeStepsPerCube = 4;
            static_assert(kSteps == 16);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
            static_assert(kRopeStepsPerCube == kStepsPerCube);
            static_assert(std::is_same_v<typename decltype(tiled_mma_s)::Atom,
                MMA_Atom<PPU0015_16x16x16_F32BF16BF16F32_TN>>);
#endif
            // The first fence made Q visible. For a single query, the
            // first KV panel can remain in flight through operand setup.
            for_each(make_seq<kEarlyQSteps>{}, [&](auto step) { load_q_step(step); });
            if constexpr (kStageSingleQuerySwaSlots) {
                if (!prefetch_narrow_swa_b) issue_k128_b_panel();
            }
            auto load_tail = [&](auto rotate) {
                const auto* rope = kFixedSwaBanks ? swa_rope(swa_rope_slot)
                    : reinterpret_cast<const float*>(head_scratch + Kernel_traits::kStagedRoPEOffset);
                for_each(make_seq<kSteps - kEarlyQSteps>{}, [&](auto remaining) {
                    constexpr int step = kEarlyQSteps + decltype(remaining)::value;
                    load_q_step(Int<step>{});
                    if constexpr (decltype(rotate)::value) {
                        constexpr int cube_side = (step / kRopeStepsPerCube) & 1;
                        constexpr int pair = 8 * (step % kRopeStepsPerCube) + 4 * (1 - cube_side);
                        auto operand = tSrQ(_, _0{}, Int<step>{});
                        Kernel_traits::rotate_splitd_q_operand(operand, rope, pair + (lane_idx & 3));
                    }
                });
            };
            constexpr bool kBatchSwaQLoads = [] {
                if constexpr (kOneResidentHeadGroup) return Kernel_traits::kBatchSwaQLoads;
                return false;
            }();
            if constexpr (kBatchSwaQLoads) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                // Issue all tail operands before RoPE consumes the first one.
                for_each(make_seq<kSteps - kEarlyQSteps>{}, [&](auto remaining) {
                    constexpr int step = kEarlyQSteps + decltype(remaining)::value;
                    load_q_step(Int<step>{});
                });
                __ppu_sched_bound();
                if (warp_idx >= kNWarps0) {
                    const auto* rope = reinterpret_cast<const float*>(
                        head_scratch + Kernel_traits::kStagedRoPEOffset);
                    for_each(make_seq<kSteps - kEarlyQSteps>{}, [&](auto remaining) {
                        constexpr int step = kEarlyQSteps + decltype(remaining)::value;
                        constexpr int cube_side = (step / kRopeStepsPerCube) & 1;
                        constexpr int pair = 8 * (step % kRopeStepsPerCube) + 4 * (1 - cube_side);
                        auto operand = tSrQ(_, _0{}, Int<step>{});
                        Kernel_traits::rotate_splitd_q_operand(operand, rope, pair + (lane_idx & 3));
                    });
                }
#endif
            } else {
                if (warp_idx >= kNWarps0) load_tail(_1{});
                else load_tail(_0{});
            }
            if constexpr (kStageSingleQuerySwaSlots) {
                if (prefetch_narrow_swa_b) {
                    // The early group contains both panels. Publish them at
                    // the first QK barrier without a second CTA copy fence.
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                } else {
                    FLASH_MLA_PIPE_WAIT_PRIOR(1);
                }
                qk_publish();
            }
        } else {
            if (staged_q_inputs) {
                // The first prologue barrier published staged Q. These fragments
                // cover D0–127 and D256–383, outside the final D64 RoPE writes.
                for_each(make_seq<kEarlyQSteps>{}, [&](auto step) { load_q_step(step); });
            }
            // Publish tile 0, the index cache and rotated Q before starting paired stages.
            if constexpr (kEarlyFirstB) {
                // A is older than B. Keep B in flight while computing A's scores.
                FLASH_MLA_PIPE_WAIT_PRIOR(1);
            } else if constexpr (!kResidentK128) {
                wait_panel();
            }
            qk_publish();
            if constexpr (!kEarlyFirstB && !kResidentK128) {
                if (has_second_panel) issue_warp_panel(bank_b, 1, _0{});
            }
            if (!staged_q_inputs) {
                for_each(make_seq<kEarlyQSteps>{}, [&](auto step) { load_q_step(step); });
            }
            for_each(make_seq<kSteps - kEarlyQSteps>{}, [&](auto remaining) {
                load_q_step(Int<kEarlyQSteps + decltype(remaining)::value>{});
            });
        }

#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        if constexpr (kSplitPvHeads) {
            // Retire all Q fragment loads before reusing that storage for B scores.
            __ppu_wait_tsmcnt(0);
        }
#endif
        constexpr bool kClassifyFullRow = kSplitPvHeads && kNarrowSlotOffsets;
        const bool row_needs_panel_masks = [&] {
            if constexpr (kClassifyFullRow) {
                // Published by the prologue CTA barrier. Use one vote rather
                // than reloading full-panel masks for each pair on fully live rows.
                constexpr int kMaskWords = Kernel_traits::kPairedTopK / 32;
                static_assert(kMaskWords > 0 && kMaskWords <= 32);
                const int word = min(lane_idx, kMaskWords - 1);
                return !__all_sync(0xffffffffu, paired_masks[word] == 0xffffffffu);
            } else {
                return true;
            }
        }();
        using PairedSoftmax = flash::M32PairedSoftmax<kGuardedOnline>;
        PairedSoftmax paired_softmax;
        const bool prefetch_next_swa_a_early = kSkipEmptySwaPanel && !kSingleQuery
            && !kFixedSwaBanks && !has_second_panel;
        auto prefetch_k128_q = [&] {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            if constexpr (kResidentK128) {
                const index_t next_query = next_swa_query(s_q_idx);
                if (next_query < end_query) {
                    char* raw_q = smem_ + q_bank * Kernel_traits::kKVBankBytes
                        + head_group * Kernel_traits::kSmemQSize;
                    auto next_sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(raw_q)), sQ.layout());
                    const auto* query = reinterpret_cast<const Element*>(params.q) + next_query * params.stride_q_s_q;
                    Kernel_traits::stage_splitd_q(next_sQ, query, num_heads, m_block, tidx);
                    const int thread = threadIdx.x;
                    if constexpr (!kSkipEmptySwaPanel || kFixedSwaBanks) {
                        if (thread < 32) {
                            const auto* indices = params.indices + next_query * params.stride_indices_s_q;
                            __ppu_pipeline_memcpy_async_zfill(
                                paired_slot_offsets + 4 * thread, indices + 4 * thread, 16, 0, 1);
                        }
                    }
                    if constexpr (kFixedSwaBanks) {
                        if (thread < 16) {
                            const int position = __ldg(params.fused.token_positions + next_query);
                            const auto* source = params.fused.cos_sin_cache + int64_t(position) * 64;
                            __ppu_pipeline_memcpy_async_zfill(
                                swa_rope(swa_rope_slot ^ 1) + 4 * thread, source + 4 * thread, 16, 0, 1);
                        }
                    }
                    cute::cp_async_fence();
                    if (prefetch_next_swa_a_early) {
                        // An empty B panel leaves its bank available while PV still reads A.
                        const int length = load_topk_length(next_query);
                        const int next_bank = 2 - resident_swa_a_bank;
                        issue_k128_a_panel(next_query, length, next_bank);
                        cute::cp_async_fence();
                    }
                }
            }
#endif
        };
        auto finalize_k128_norm = [&] {
            if constexpr (kResidentK128) {
                if (n_warp == 0) {
                    SumOp<float> sum_op;
                    const float quad_sum = Allreduce<4>::run(paired_softmax.row_sum, sum_op);
                    if (quad_leader) {
                        const float sum = quad_sum + final_partner_sum[row];
                        const float row_max = paired_softmax.row_max;
                        const float max_log2 = row_max * params.sm_scale_div_log2;
                        const bool empty_sum = sum == 0.f || sum != sum;
                        float denominator = empty_sum ? 1.f : sum;
                        if (params.attn_sink != nullptr) {
                            const float sink_log2 = resident_sink[row];
                            const float max_safe_log2 = row_max == -INFINITY ? 0.f : max_log2;
                            denominator += exp2f(sink_log2 - max_safe_log2);
                        }
                        const float norm = 1.f / denominator;
                        const float lse_log2 = empty_sum ? INFINITY : max_log2 + __log2f(sum);
                        const bool live = topk_length > 0 && (__float_as_uint(lse_log2) & 0x7f800000u) != 0x7f800000u;
                        const int head = m_block * kBlockM + row;
                        const index_t out_index = s_q_idx * num_heads + head;
                        params.fused.lse[out_index] = live ? lse_log2 * CUDART_LN2_F : INFINITY;
                        params.fused.max_logits[out_index] = live ? max_log2 * CUDART_LN2_F : -INFINITY;
                        const int packet_slot = 4 * (lane_idx / 4) + 2 * m_warp + d_group;
                        final_o_scale(packet_slot) = live ? norm : -1.f;
                    }
                }
            }
        };
        // The resident route gets masks from paired_masks. Its separate
        // legacy validity plane can hold eight independent warp flag bytes.
        auto* const p_guard_flags = reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(smem_valid_indices.data()));
        static_assert(!kGuardedPv || Kernel_traits::kScratchOffset >=
            2 * Kernel_traits::kSmemPSize + 5 * kBlockM * sizeof(float) + 16);
        auto* const min_scores = reinterpret_cast<float*>(p_guard_flags + 16);
        float speculative_max_log2 = -0x1.fffffep+127f;
        constexpr bool kFinalLaneStats = kEarlyFirstB && kSingleQuery && kTiles == 10;
        float2* final_peer_partials = nullptr;
        if constexpr (kFinalLaneStats) {
            static_assert(kTiles == 10 && kBlockM == 32 && std::is_same_v<SlotOffset, int32_t>);
            constexpr int kGroupPartials = kBlockM * 4;
            static_assert(2 * kGroupPartials * sizeof(float2) <= (kTiles - 2) * kBlockN * sizeof(SlotOffset));
            static_assert(Kernel_traits::kSlotCacheOffset % alignof(float4) == 0);
            // The final pair has retired the slot cache preceding its two panels.
            final_peer_partials = reinterpret_cast<float2*>(paired_slot_offsets) + head_group * kGroupPartials;
        }
        auto publish_final_peer = [&](float sum) {
            if (n_warp == 1) {
                const uint32_t address = cute::cast_smem_ptr_to_uint(final_peer_partials + 4 * row + (lane_idx & 3));
                const float2 stats = {sum, speculative_max_log2};
                cutlass::arch::shared_store<8>(address, &stats);
            }
        };
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        constexpr bool kPrefetchK1024C = kSplitPvHeads && kNarrowSlotOffsets && kTiles == 16;
#else
        constexpr bool kPrefetchK1024C = false;
#endif
        constexpr bool kPrefetchResidentC = kStageRawSlots && kTiles == 16;
        cute::array<SlotOffset, 4> c_plane0, c_plane1;
        auto prefetch_c_slots = [&](int next_c) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            if constexpr (kPrefetchK1024C) {
                static_assert(kThreads == 256 && kBlockN == 64 && std::is_same_v<SlotOffset, int32_t>);
                // These are the same two rows per half-warp and plane as
                // read_warp_panel_slots. The offset table is read-only here.
                const int row = 2 * warp_idx + (lane_idx >> 4);
                const uint32_t address = cute::cast_smem_ptr_to_uint(paired_slot_offsets + next_c * kBlockN + row);
                cutlass::arch::shared_load<4>(&c_plane0[0], address);
                cutlass::arch::shared_load<4>(&c_plane0[1], address + 128);
                cutlass::arch::shared_load<4>(&c_plane1[0], address + 64);
                cutlass::arch::shared_load<4>(&c_plane1[1], address + 192);
            } else if constexpr (kPrefetchResidentC) {
                static_assert(kNarrowSlotOffsets && std::is_same_v<SlotOffset, int32_t>);
                const int row = 2 * warp_idx + (lane_idx >> 4) + head_group * kWarpGatherColumns;
                const uint32_t address = cute::cast_smem_ptr_to_uint(paired_slot_offsets + next_c * kBlockN + row);
                cutlass::arch::shared_load<4>(&c_plane0[0], address);
                cutlass::arch::shared_load<4>(&c_plane0[1], address + 128);
            }
#endif
        };
        if constexpr (kPrefetchK1024C || kPrefetchResidentC) prefetch_c_slots(2);

        #pragma unroll 1
        for (int tile = 0; tile < paired_tiles; tile += 2) {
            auto s_a = make_tensor<float>(Shape<_4, _2>{});
            auto s_b = make_tensor<float>(Shape<_4, _2>{});
            const bool has_next_pair = !kResidentK128 && tile + 2 < paired_tiles;
            cute::array<SlotOffset, 4> next_a_slots;

            if constexpr (kSplitPvHeads) {
                static_assert(kThreads == 256 && kScoreThreads == 128);
                // Both warp groups read the selected H16 and compute different KV panels.
                // The full CTA rendezvous also retires the last pair's V readers.
                if (has_second_panel) {
                    wait_panel();
                    __ppu_barrier_sync(14, kThreads, 15u);
                }
                if (has_second_panel || qk_owns_heads) qk_panel(s_a, qk_owns_heads ? bank_a : bank_b,
                    qk_owns_heads ? exchange_a : exchange_b, _0{}, _1{},
                    [&] {
                        if (!has_next_pair) return;
                        if constexpr (kPrefetchK1024C)
                            issue_warp_panel_plane_from_slots(bank_c, tile + 2, _0{}, 0, c_plane0, false);
                        else
                            issue_warp_panel_plane(bank_c, tile + 2, _0{}, 0, false);
                    },
                    [&] {
                        if (!has_next_pair) return;
                        if constexpr (kPrefetchK1024C)
                            issue_warp_panel_plane_from_slots(bank_c, tile + 2, _0{}, 1, c_plane1);
                        else
                            issue_warp_panel_plane(bank_c, tile + 2, _0{}, 1);
                    }, [] {}, _0{});
            } else if (prefetch_narrow_swa_b) {
                // Both KV bands are already visible. Each N0 warp feeds A and
                // B accumulators through one register ring in increasing D order.
                clear(s_b);
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                if (n_warp == 0) qk_narrow_pair(s_a, s_b, _1{}, split_k_base);
                else qk_narrow_pair(s_a, s_b, _0{}, split_k_base);
                __ppu_wait_tsmcnt(0);
                __ppu_barrier_sync(5 + qk_warp_idx, 64, 15u);
#endif
                const auto& v_a_early = bank_a == 0 ? tOsVt : (bank_a == 1 ? tOsVt_double : tOsVt_third);
                flash::prime_pv_v_m32<true>(tOrVt, v_a_early, smem_tiled_copy_V, smem_thr_copy_V,
                                      pv_bank_units(bank_a), warp_idx);
                merge_panel(s_a, exchange_a, tile);
                if (n_warp == 0) merge_panel(s_b, exchange_b, tile + 1, 0, false);
            } else {
                if constexpr (kQkPvRoles) {
                    if (tile != 0) {
                        // Only the QK role issued the C panel that now becomes A.
                        wait_panel();
                        qk_publish();
                    }
                }
                constexpr bool kResidentSixA = (kEarlyFirstB && (!kSingleQuery || kLengthAwareCsa))
                    || (kResidentK128 && (kSingleQuery || kTrimSwaTail));
                qk_panel(s_a, bank_a, exchange_a,
                    std::bool_constant<kUseQkOperandRing && !kResidentSixA>{},
                    std::bool_constant<kResidentSixA>{}, [] {}, [&] {
                    if constexpr (kPrefetchNextA && !kPrefetchResidentC) {
                        // The last pair reads its own published offsets. The next
                        // panel copy below only consumes offsets for a live pair.
                        const int safe_tile = has_next_pair ? tile + 2 : tile;
                        next_a_slots = read_warp_panel_slots(safe_tile, _0{}, head_group);
                    }
                }, [&] {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                    if constexpr (kQkPvRoles) {
                        if (tile != 0) {
                            // B reuses the preceding A after that PV has read it.
                            __ppu_barrier_sync(RoleBarriers::kAReleased, RoleBarriers::kThreads, 15u);
                            issue_warp_panel(bank_b, tile + 1, _0{});
                        }
                    }
#endif
                }, _0{});
                // Publish B's KV and A's split-QK stores together. Previous PV(B)
                // readers have retired before the next A can recycle their bank.
                constexpr bool kShortSwaWait = kFixedSwaBanks || kStageSingleQuerySwaSlots;
                if (!kShortSwaWait || (has_second_panel && !prefetch_narrow_swa_b))
                    wait_panel();
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                if constexpr (kGuardedPv) {
                    __ppu_barrier_sync(14, SparsePrefillLaunchShape<Kernel_traits>::kThreads, 15u);
                } else
#endif
                {
                    if constexpr (kShortSwaWait) {
                        if (!has_second_panel || prefetch_narrow_swa_b) {
                            __ppu_wait_tsmcnt(0);
                            __ppu_barrier_sync(5 + 4 * head_group + qk_warp_idx, 64, 15u);
                        } else {
                            qk_publish();
                        }
                    } else {
                        qk_publish();
                    }
                }
                if constexpr (kEarlySwaV) {
                    const auto& v_a_early = bank_a == 0 ? tOsVt : (bank_a == 1 ? tOsVt_double : tOsVt_third);
                    flash::prime_pv_v_m32(tOrVt, v_a_early, smem_tiled_copy_V, smem_thr_copy_V,
                                          pv_bank_units(bank_a), warp_idx);
                }
                if (narrow_swa_b) {
                    clear(s_b);
                    if (n_warp == 0) qk_panel(s_b, bank_b, exchange_b, _0{}, _1{},
                        [] {}, [] {}, [] {}, _1{});
                    merge_panel(s_a, exchange_a, tile);
                } else if (has_second_panel) {
                    qk_panel(s_b, bank_b, exchange_b, _0{}, std::bool_constant<kUseQkOperandRing>{},
                        [&] {
                            merge_panel(s_a, exchange_a, tile);
                            if (has_next_pair) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                                if constexpr (kQkPvRoles) {
                                    if (tile != 0) {
                                        // C reuses the preceding B, once that entire PV pair is done.
                                        __ppu_barrier_sync(RoleBarriers::kPairDone, RoleBarriers::kThreads, 15u);
                                    }
                                }
#endif
                                if constexpr (kPrefetchResidentC) {
                                    issue_warp_panel_plane_from_slots(bank_c, tile + 2, _0{}, head_group, c_plane0);
                                } else if constexpr (kPrefetchNextA) {
                                    issue_warp_panel_plane_from_slots(bank_c, tile + 2, _0{}, head_group, next_a_slots);
                                } else {
                                    issue_warp_panel_plane(bank_c, tile + 2, _0{}, 0);
                                }
                            }
                        },
                        [&] {
                            if constexpr (!kResidentHeadGroups) {
                                if (has_next_pair) issue_warp_panel_plane(bank_c, tile + 2, _0{}, 1);
                            }
                        }, [] {}, _0{});
                } else {
                    merge_panel(s_a, exchange_a, tile);
                    // The empty panel's mask converts these score placeholders to -inf.
                    clear(s_b);
                }
            }
            auto v_a = bank_a == 0 ? tOsVt : (bank_a == 1 ? tOsVt_double : tOsVt_third);
            const uint32_t v_a_units = pv_bank_units(bank_a);
            if constexpr (kSplitPvHeads) {
                // Preload V from A while the panel groups exchange scores
                // and the selected head warps publish their probabilities.
                flash::prime_pv_v_m32<kGuardedPv>(
                    tOrVt, v_a, smem_tiled_copy_V, smem_thr_copy_V, v_a_units, warp_idx);
            }
            if constexpr (kSplitPvHeads) {
                // Q is resident in registers. Its old storage can carry B's
                // own D half while exchange_b still holds B's peer D half.
                static_assert(!Kernel_traits::Share_Q_K_smem && Kernel_traits::kSmemQSize >=
                              2 * kScoreThreads * sizeof(float4));
                auto* const b_self = reinterpret_cast<float4*>(q_storage)
                    + (warp_idx >> 1) * 32 + lane_idx;
                if (!qk_owns_heads && has_second_panel) {
                    for_each(make_seq<2>{}, [&](auto panel) {
                        const uint32_t address = cute::cast_smem_ptr_to_uint(b_self + panel * kScoreThreads);
                        const float4 score = {s_a(_0{}, panel), s_a(_1{}, panel),
                                              s_a(_2{}, panel), s_a(_3{}, panel)};
                        cutlass::arch::shared_store<16>(address, &score);
                    });
                }
                // One N group contains its two D peers for both A and B.
                __ppu_barrier_sync(4 + ((warp_idx & 3) >> 1), 128, 15u);
                if (qk_owns_heads) {
                    merge_panel(s_a, exchange_a, tile);
                    if (has_second_panel) {
                        for_each(make_seq<2>{}, [&](auto panel) {
                            const uint32_t address = cute::cast_smem_ptr_to_uint(b_self + panel * kScoreThreads);
                            float4 score;
                            cutlass::arch::shared_load<16>(&score, address);
                            s_b(_0{}, panel) = score.x;
                            s_b(_1{}, panel) = score.y;
                            s_b(_2{}, panel) = score.z;
                            s_b(_3{}, panel) = score.w;
                        });
                        merge_panel(s_b, exchange_b, tile + 1, 32);
                    } else {
                        clear(s_b);
                    }
                }
            } else {
                if (!prefetch_narrow_swa_b && has_second_panel && (!narrow_swa_b || n_warp == 0)) {
                    __ppu_barrier_sync((kResidentHeadGroups ? 5 + 4 * head_group : 4) + qk_warp_idx, 64, 15u);
                    merge_panel(s_b, exchange_b, tile + 1, 0, !narrow_swa_b);
                }
            }
            if (qk_owns_heads) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                if constexpr (kNarrowSlotOffsets) {
                    if (row_needs_panel_masks) {
                        const uint32_t mask_a = load_panel_mask(tile);
                        const uint32_t mask_b = load_panel_mask(tile + 1);
                        if ((mask_a & mask_b) != 0xffffffffu) {
                            apply_panel_mask(s_a, mask_a);
                            apply_panel_mask(s_b, mask_b);
                        }
                    }
                }
#endif
            }
            auto p_a = kQkPvRoles && (tile & 2) ? sP_alt : sP;
            auto p_b = kQkPvRoles && (tile & 2) ? sP_pair_alt : sP_pair;
            auto row_scale = kQkPvRoles && (tile & 2) ? row_scale_alt : smem_row_scale;
            auto publish_first_p = [] {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                if constexpr (kQkPvRoles) {
                    // Complete the first panel and rescale TSM stores before publishing.
                    __ppu_wait_tsmcnt(0);
                    __ppu_barrier_arrive(RoleBarriers::kPFirstReady, RoleBarriers::kThreads, 15u);
                    // Keep the second panel's exponentials after the first panel is visible.
                    __ppu_sched_bound();
                }
#endif
            };
            auto full_update = [&] {
                if (!qk_owns_heads) return;
                if constexpr (kGuardedOnline) {
                    paired_softmax.update<false, kContiguousQkN>(s_a, s_b, smem_row_via_warp, row_scale,
                        p_a, p_b, params.sm_scale_div_log2, warp_idx, lane_idx, publish_first_p, max_barrier,
                        min_scores, speculative_max_log2);
                } else if (tile == 0) {
                    constexpr bool kLimitSwaPanelB = [] {
                        if constexpr (kStageSingleQuerySwaSlots)
                            return Kernel_traits::kLimitSwaPanelB;
                        return false;
                    }();
                    const int panel_b_columns = !has_second_panel ? 0 : (narrow_swa_b ? 16 : 64);
                    paired_softmax.update<true, kContiguousQkN, kLimitSwaPanelB>(
                        s_a, s_b, smem_row_via_warp, row_scale, p_a, p_b, params.sm_scale_div_log2,
                        warp_idx, lane_idx, publish_first_p, max_barrier, nullptr, -0x1.fffffep+127f,
                        panel_b_columns);
                } else {
                    paired_softmax.update<false, kContiguousQkN>(s_a, s_b, smem_row_via_warp, row_scale,
                        p_a, p_b, params.sm_scale_div_log2, warp_idx, lane_idx, publish_first_p, max_barrier);
                }
            };
            const bool speculative_pair = kGuardedOnline && tile != 0;
            float trial_sum = 0.f;
            if (speculative_pair && !qk_owns_heads) {
                if (lane_idx == 0) p_guard_flags[warp_idx] = 0;
            } else if (speculative_pair) {
                static_assert(!kGuardedPv || kNWarps == 8);
                const float local_max_log2 = PairedSoftmax::panel_local_maximum(s_a, s_b)
                    * params.sm_scale_div_log2;
                speculative_max_log2 = MaxOp<float>{}(speculative_max_log2, local_max_log2);
                const float reference = paired_softmax.normalization_max_log2();
                // A finite supported anchor is at most 64 + 8 in magnitude.
                // Sentinel, huge and non-finite references use full_update.
                // Even a flagged warp writes provisional P. Test a lower
                // bound on all packed exponents before publishing the flags.
                // Bitwise AND cannot exceed either unsigned exponent field.
                // Masked zeros conservatively select full_update.
                uint32_t packed_exponent_bound;
                trial_sum = paired_softmax.template pack_probabilities<kContiguousQkN, kGuardedPv, kSplitPvHeads>(
                    s_a, s_b, p_a, p_b, reference, params.sm_scale_div_log2, warp_idx, lane_idx,
                    publish_first_p, &packed_exponent_bound);
                const uint32_t exponent = packed_exponent_bound & (packed_exponent_bound >> 16) & 0x7f80u;
                const bool unsafe_lane = !(fabsf(reference) <= 72.f) || !(local_max_log2 <= reference)
                    || (reference > paired_softmax.row_max && exponent <= 0x0180u);
                const bool warp_rebase = __any_sync(0xffffffffu, unsafe_lane);
                if (lane_idx == 0) p_guard_flags[warp_idx] = warp_rebase;
            } else {
                full_update();
            }
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            if constexpr (kQkPvRoles) {
                __ppu_barrier_arrive(RoleBarriers::p_ready(tile), RoleBarriers::kThreads, 15u);
            } else
#endif
            {
            // Only P and the O scale need this CTA rendezvous.
            if constexpr (!kSplitPvHeads && !kEarlySwaV) {
                flash::prime_pv_v_m32<kGuardedPv>(
                    tOrVt, v_a, smem_tiled_copy_V, smem_thr_copy_V, v_a_units, warp_idx);
            }
            if constexpr (kFinalLaneStats) {
                // The P-ready barrier publishes N1's FP32 lane partials as well.
                if (!has_next_pair) publish_final_peer(paired_softmax.row_sum + trial_sum);
            }
            if constexpr (kResidentK128) {
                // A one-pair row already has its final sum. Publish the
                // partner N-warp partial with the P tile before PV starts.
                if (n_warp == 1) {
                    SumOp<float> sum_op;
                    const float partial = Allreduce<4>::run(paired_softmax.row_sum, sum_op);
                    if (quad_leader) final_partner_sum[row] = partial;
                }
            }
            if constexpr (kResidentHeadGroups) {
                __ppu_barrier_sync(group_barrier, RoleBarriers::kRoleThreads, 15u);
            } else {
                __syncthreads();
            }

            bool rescale_o = tile != 0;
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            if (speculative_pair) {
                // All warps read the same eight disjoint bytes. Issue the
                // first two P(A) fragments while this status load returns.
                static_assert(kNWarps == 8 && Kernel_traits::kSmemPSize % 8 == 0);
                const uint32_t flags_address = cute::cast_smem_ptr_to_uint(p_guard_flags);
                uint2 flags;
                cutlass::arch::shared_load<8>(&flags, flags_address);
                flash::load_pv_p_m32_step(tOrP, tOsP, smem_tiled_copy_P, smem_thr_copy_P,
                                                sP, _0{}, pv_head_repeat);
                __ppu_sched_bound();
                const bool group_rebase = __builtin_ppu_to_uniform_b32(flags.x | flags.y) != 0;
                if (kSplitPvHeads ? __builtin_expect(group_rebase, false) : group_rebase) {
                    // Retire every warp's speculative P reads before any
                    // thread can overwrite the group-shared P tiles.
                    __ppu_wait_tsmcnt(0);
                    __ppu_barrier_sync(group_barrier, RoleBarriers::kRoleThreads, 0u);
                    full_update();
                    if constexpr (kFinalLaneStats) {
                        if (!has_next_pair) publish_final_peer(paired_softmax.row_sum);
                    }
                    __ppu_wait_tsmcnt(0);
                    __ppu_barrier_sync(group_barrier, RoleBarriers::kRoleThreads, 0u);
                } else {
                    paired_softmax.row_sum += trial_sum;
                    rescale_o = false;
                }
            }
#endif

            constexpr bool kOverlapNextB = kSplitPvHeads && Kernel_traits::kPairedTopK == 1024;
            constexpr bool kWaitNextAAfterFirstPv = kStageRawSlots
                || (kEarlyFirstB && Kernel_traits::kRuntimeTopKLength);
            cute::array<SlotOffset, 4> next_b_slots;
            auto retire_pv_a_bank = [] {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
                __ppu_wait_tsmcnt(0);
                __ppu_barrier_sync(14, SparsePrefillLaunchShape<Kernel_traits>::kThreads, 0u);
#else
                __syncthreads();
#endif
            };
            auto overlap_tail = [&](auto phase) {
                if constexpr (kResidentK128) {
                    if constexpr (decltype(phase)::value == 0) {
                        // The P publication made both N-warp sums visible.
                        finalize_k128_norm();
                    } else {
                        // QK has retired Q and the raw slots. The next query's
                        // copies can run while PV uses the two KV banks.
                        prefetch_k128_q();
                    }
                }
                if (has_next_pair) {
                    if constexpr (decltype(phase)::value == 0) {
                        // Slots are read-only. Fetch the first plane while the
                        // current A bank is still in use and next A is in flight.
                        next_b_slots = read_warp_panel_slots(tile + 3, _0{}, head_group);
                        // H16's C and next B fill distinct banks. The
                        // next QK entry drains both after PV(B).
                        if constexpr (!kWaitNextAAfterFirstPv && !kSplitPvHeads) wait_panel();
                        if constexpr (kOverlapNextB) {
                            // The single H16 repeat has issued all PV(A) V
                            // reads. Its last four MMAs use the retired bank's
                            // register fragments while the first B plane fills it.
                            retire_pv_a_bank();
                            issue_warp_panel_plane_from_slots(
                                bank_a, tile + 3, _0{}, head_group, next_b_slots, false);
                        }
                    } else {
                        // Let the first M16 repeat run while the next A copy is in flight.
                        if constexpr (kWaitNextAAfterFirstPv) wait_panel();
                        if constexpr (!kOverlapNextB) {
                            // Publish the old A bank after all V reads complete.
                            retire_pv_a_bank();
                            issue_warp_panel_plane_from_slots(
                                bank_a, tile + 3, _0{}, head_group, next_b_slots, !kSplitPvHeads);
                        }
                        if constexpr (!kResidentHeadGroups)
                            issue_warp_panel_plane(bank_a, tile + 3, _0{}, 1);
                    }
                }
            };
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
            if (prefetch_narrow_swa_b) {
                // The two panels form five K16 steps. Keep the six V slots
                // live across both banks and refill B during the tail of A.
                const uint32_t warp_units = 128u * (warp_idx >> 2) + 2u * (warp_idx & 3);
                const uint32_t v_a_warp_units = v_a_units + warp_units;
                const uint32_t v_b_warp_units = pv_bank_units(bank_b) + warp_units;
                auto v_slots = smem_thr_copy_V.retile_D(tOrVt);
                auto load_p = [&](auto step_tag) {
                    constexpr int step = decltype(step_tag)::value;
                    if constexpr (step == 4) {
                        flash::load_pv_p_m32_step(tOrP, tOsP_pair, smem_tiled_copy_P,
                            smem_thr_copy_P, sP_pair, _0{}, pv_head_repeat);
                    } else {
                        flash::load_pv_p_m32_step(tOrP, tOsP, smem_tiled_copy_P,
                            smem_thr_copy_P, sP, Int<step>{}, pv_head_repeat);
                    }
                };
                load_p(_0{});
                for_each(make_seq<5>{}, [&](auto step_tag) {
                    constexpr int step = decltype(step_tag)::value;
                    constexpr int kPSlot = step == 4 ? 0 : step;
                    if constexpr (step < 4) load_p(Int<step + 1>{});
                    if constexpr (step == 3) finalize_k128_norm();
                    for_each(make_seq<2>{}, [&](auto m) {
                        for_each(make_seq<4>{}, [&](auto n) {
                            constexpr int fragment = 4 * step + decltype(n)::value;
                            constexpr int slot = fragment % 6;
                            auto output = acc_o(_, m, n);
                            cute::gemm(tiled_mma_o, tOrP(_, m, Int<kPSlot>{}),
                                tOrVt(_, Int<slot % 4>{}, Int<slot / 4>{}), output);
                            if constexpr (decltype(m)::value == 1 && fragment + 6 < 20) {
                                constexpr int refill = fragment + 6;
                                if constexpr (refill < 16)
                                    flash::load_pv_v_m32_ring_slot<refill>(v_slots, v_a_warp_units);
                                else
                                    flash::load_pv_v_m32_ring_slot<refill - 16, refill % 6>(v_slots, v_b_warp_units);
                            }
                        });
                    });
                });
            } else
#endif
            {
            if constexpr (kSplitHeadsSwa) {
                auto pv_a = [&](auto steps) {
                    flash::gemm_pv_rescale_m32<false, true, false, kGuardedPv>(
                        acc_o, tOrP, tOrVt, tOsP, v_a, tiled_mma_o,
                        smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V,
                        smem_row_scale, sP, v_a_units, warp_idx, overlap_tail,
                        true, false, false, pv_head_repeat, decltype(steps)::value);
                };
                if (topk_length <= 32) pv_a(_2{});
                else pv_a(_4{});
            } else if constexpr (kGuardedOnline) {
                // Rebase only the accumulator on the rare branch. Both paths
                // then use the same P/V ring and the same MMA sequence.
                flash::gemm_pv_rescale_m32<true, true, true, kGuardedPv>(
                    acc_o, tOrP, tOrVt, tOsP, v_a, tiled_mma_o,
                    smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V,
                    smem_row_scale, sP, v_a_units, warp_idx, overlap_tail,
                    true, speculative_pair && !rescale_o, rescale_o, pv_head_repeat);
            } else if (!rescale_o) {
                auto pv_a = [&](auto steps) {
                    flash::gemm_pv_rescale_m32<false, true>(
                        acc_o, tOrP, tOrVt, tOsP, v_a, tiled_mma_o,
                        smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V,
                        smem_row_scale, sP, v_a_units, warp_idx, overlap_tail, true, speculative_pair, true,
                        pv_head_repeat, decltype(steps)::value);
                };
                if constexpr (kStageSingleQuerySwaSlots) {
                    if (topk_length <= 48) pv_a(_3{});
                    else pv_a(_4{});
                } else {
                    pv_a(_4{});
                }
            } else {
                flash::gemm_pv_rescale_m32<true, true>(
                    acc_o, tOrP, tOrVt, tOsP, v_a, tiled_mma_o,
                    smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V,
                    smem_row_scale, sP, v_a_units, warp_idx, overlap_tail, true, false, true,
                    pv_head_repeat);
            }

            auto v_b = bank_b == 0 ? tOsVt : (bank_b == 1 ? tOsVt_double : tOsVt_third);
            auto pv_b_tail = [&] {
                if constexpr (kPrefetchK1024C || kPrefetchResidentC) {
                    return [&](auto phase) {
                        if constexpr (decltype(phase)::value == 0) {
                            // K3 still has PV(B) arithmetic after this prefetch.
                            // The next pair reads these offsets for its own C.
                            if (tile + 4 < paired_tiles) prefetch_c_slots(tile + 4);
                        }
                    };
                } else {
                    return nullptr;
                }
            }();
            if (has_second_panel) {
                // A partial SWA tail has no live keys after its last K16
                // fragment, so PV can retire B without reading that padding.
                auto pv_b = [&](int steps) {
                    flash::gemm_pv_rescale_m32<false, false, false, kGuardedPv>(
                        acc_o, tOrP, tOrVt, tOsP_pair, v_b, tiled_mma_o,
                        smem_tiled_copy_P, smem_tiled_copy_V, smem_thr_copy_P, smem_thr_copy_V,
                        smem_row_scale, sP_pair, pv_bank_units(bank_b), warp_idx, pv_b_tail, true, false, true,
                        pv_head_repeat, steps);
                };
                if constexpr (kSplitHeadsSwa) {
                    if (topk_length <= kBlockN + 16) pv_b(1);
                    else pv_b(4);
                } else {
                    const int b_steps = narrow_swa_b ? 1
                        : (kTrimSwaTail && params.s_q <= 2 * resident_ctas
                            ? cute::ceil_div(topk_length - kBlockN, 16) : 4);
                    pv_b(b_steps);
                }
            }
            }
            }
            const int retired_a = bank_a;
            bank_a = bank_c;
            bank_c = bank_b;
            bank_b = retired_a;
        }

#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        if constexpr (kResidentHeadGroups && !kSingleQuery && !kResidentK128) {
            const index_t next_query = next_swa_query(s_q_idx);
            if (next_query < end_query) {
                // After five or eight pairs the other bank is already retired.
                const int next_q_bank = 3 - q_bank;
                char* next_raw_q = smem_ + next_q_bank * Kernel_traits::kKVBankBytes
                    + head_group * Kernel_traits::kSmemQSize;
                auto next_sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(next_raw_q)), sQ.layout());
                const auto* query = reinterpret_cast<const Element*>(params.q) + next_query * params.stride_q_s_q;
                Kernel_traits::stage_splitd_q(next_sQ, query, num_heads, m_block, tidx);
                cute::cp_async_fence();
            }
        }
#endif
        if constexpr (!kResidentK128) {
            // After the final pair, the D owners already have their lane partials.
            float quad_sum = 0.0f;
            float quad_max = -INFINITY;
            if (!kFinalLaneStats || n_warp == 0) {
                SumOp<float> sum_op;
                quad_sum = Allreduce<4>::run(paired_softmax.row_sum, sum_op);
                if constexpr (kGuardedOnline) {
                    MaxOp<float> max_op;
                    quad_max = Allreduce<4>::run(speculative_max_log2, max_op);
                }
            }
            // B score exchange retired at the last P publication. The first
            // kBlockM floats can hold the final O scales, so put maxima above.
            auto* const split_n_max = reinterpret_cast<float*>(
                head_scratch + Kernel_traits::kSecondScoreOffset + kBlockM * sizeof(float));
            if constexpr (!kFinalLaneStats) {
                if constexpr (kGuardedOnline) {
                    if (quad_leader && qk_owns_heads) split_n_max[2 * row + n_warp] = quad_max;
                }
                if (qk_owns_heads) {
                    if (quad_leader) smem_row_via_warp(row, n_warp) = quad_sum;
                    __ppu_barrier_sync((kResidentHeadGroups ? max_barrier : 9) + m_warp, 128, 15u);
                }
            }

            auto* valid_row = reinterpret_cast<bool*>(head_scratch + Kernel_traits::kScratchOffset);
            if (qk_owns_heads && quad_leader && n_warp == 0) {
                float other_sum;
                float row_max = paired_softmax.row_max;
                if constexpr (kFinalLaneStats) {
                    const uint32_t address = cute::cast_smem_ptr_to_uint(final_peer_partials + 4 * row);
                    float4 peer01, peer23;
                    cutlass::arch::shared_load<16>(&peer01, address);
                    cutlass::arch::shared_load<16>(&peer23, address + 16);
                    // Match the original XOR-2 then XOR-1 lane reduction tree.
                    other_sum = (peer01.x + peer23.x) + (peer01.z + peer23.z);
                    MaxOp<float> max_op;
                    const float other_max = max_op(max_op(peer01.y, peer23.y), max_op(peer01.w, peer23.w));
                    row_max = max_op(row_max, max_op(quad_max, other_max));
                } else {
                    other_sum = smem_row_via_warp(row, 1);
                    if constexpr (kGuardedOnline) {
                        MaxOp<float> max_op;
                        row_max = max_op(row_max, max_op(split_n_max[2 * row], split_n_max[2 * row + 1]));
                    }
                }
                const float sum = quad_sum + other_sum;
                const float normalization_max = paired_softmax.normalization_max_log2();
                const bool empty_sum = sum == 0.f || sum != sum;
                const int head = m_block * kBlockM + row;
                float norm, lse_log2;
                const float max_log2 = kGuardedOnline ? row_max : row_max * params.sm_scale_div_log2;
                if constexpr (kEarlyFirstB) {
                    float denominator = empty_sum ? 1.f : sum;
                    if (params.attn_sink != nullptr) {
                        const float sink = params.attn_sink[head] * CUDART_L2E_F;
                        const float max_safe_log2 = empty_sum ? 0.f : normalization_max;
                        denominator += exp2f(sink - max_safe_log2);
                    }
                    norm = 1.f / denominator;
                } else {
                    norm = empty_sum ? 1.f : 1.f / sum;
                    if (params.attn_sink != nullptr) {
                        const float sink = params.attn_sink[head] * CUDART_L2E_F;
                        const float max_safe_log2 = kGuardedOnline
                            ? (empty_sum ? 0.f : normalization_max)
                            : (row_max == -INFINITY ? 0.f : row_max) * params.sm_scale_div_log2;
                        norm = 1.f / ((empty_sum ? 1.f : sum) + exp2f(sink - max_safe_log2));
                    }
                }
                lse_log2 = empty_sum ? INFINITY : kGuardedOnline
                    ? normalization_max + __log2f(sum)
                    : (row_max * params.sm_scale + __logf(sum)) * float(M_LOG2E);
                const bool live = topk_length > 0 && (__float_as_uint(lse_log2) & 0x7f800000u) != 0x7f800000u;
                const index_t out_index = s_q_idx * num_heads + head;
                if (!kSplitPvHeads || m_warp == pv_head_repeat) {
                    params.fused.lse[out_index] = live ? lse_log2 * CUDART_LN2_F : INFINITY;
                    params.fused.max_logits[out_index] = live ? max_log2 * CUDART_LN2_F : -INFINITY;
                }
                if constexpr (kInlineOutputNorm) {
                    // The reciprocal denominator is nonnegative. Use -1 for an
                    // invalid row so the output pass can read scale and validity together.
                    const int packet_slot = 4 * (lane_idx / 4) + 2 * m_warp + d_group;
                    final_o_scale(packet_slot) = live ? norm : -1.f;
                } else {
                    valid_row[row] = live;
                    final_o_scale(16 * m_warp + 2 * (lane_idx / 4) + d_group) = norm;
                }
            }
        }
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        if constexpr (kQkPvRoles) {
            __ppu_barrier_arrive(RoleBarriers::kNormReady, RoleBarriers::kThreads, 15u);
            return;
        }
#endif
        // A separate scale plane keeps any late PV(A) reader on its old scale.
        if constexpr (kResidentHeadGroups) {
            __ppu_barrier_sync(group_barrier, RoleBarriers::kRoleThreads, 15u);
        } else {
            __syncthreads();
        }
        if constexpr (!kInlineOutputNorm && !kSplitPvHeads) {
            softmax.template softmax_rescale_o(acc_o, final_o_scale);
        }
        if constexpr (kResidentK128) {
            Kernel_traits::template store_splitd_register_output<Kernel_traits, false, kInlineOutputNorm, kFixedHeads>(
                params, acc_o, head_scratch, tidx, m_block, s_q_idx, staged_q_inputs, 0, [&] {
                    const index_t next_query = next_swa_query(s_q_idx);
                    if (next_query < end_query) {
                        if (!prefetch_next_swa_a_early) {
                            const int length = load_topk_length(next_query);
                            issue_k128_a_panel(next_query, length, resident_swa_a_bank);
                        }
                        if constexpr (!kFixedSwaBanks) {
                            if (tidx < 16) {
                                const int position = __ldg(params.fused.token_positions + next_query);
                                const auto* rope_src = params.fused.cos_sin_cache + int64_t(position) * 64;
                                auto* rope_dst = reinterpret_cast<float*>(head_scratch + Kernel_traits::kStagedRoPEOffset);
                                __ppu_pipeline_memcpy_async_zfill(rope_dst + 4 * tidx, rope_src + 4 * tidx, 16, 0, 1);
                            }
                        }
                        cute::cp_async_fence();
                    }
                }, swa_rope(swa_rope_slot));
        } else {
            Kernel_traits::template store_splitd_register_output<Kernel_traits, false, kInlineOutputNorm, kFixedHeads>(
                params, acc_o, head_scratch, tidx, m_block, s_q_idx, staged_q_inputs, pv_head_repeat);
        }
        if constexpr (kResidentHeadGroups && !kSingleQuery) {
            // Both groups must retire the final scratch consumers before the
            // next query reuses the shared RoPE, score and KV storage.
            if constexpr (!kResidentK128) {
                if (next_swa_query(s_q_idx) < end_query) {
                    __ppu_wait_tsmcnt(0);
                    __syncthreads();
                }
                q_bank = 3 - q_bank;
            } else {
                if constexpr (kFixedSwaBanks) swa_rope_slot ^= 1;
                if (prefetch_next_swa_a_early) resident_swa_a_bank = 2 - resident_swa_a_bank;
            }
            continue;
        } else {
            return;
        }
    } else {
    // These are the iterations where we don't need masking on S
    for (int n_block = 0; n_block < n_block_max; ++n_block) {
        Tensor acc_s = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
        clear(acc_s);

        flash::cp_async_wait<0>();
        __syncthreads();

        if (!SINGLE_KV && n_block < n_block_max -1) {
            auto tKsK_current = kv_store_num % 2 == 0 ? tKsK : tKsK_double;
            if constexpr (kTwoPassK) {
                gather_two_k_rows(tKsK_current, kv_store_num % 2, n_block + 1);
            } else {
                const int indice_idx = nxt_token_idx;
                bool is_token_valid = indice_idx >= 0 && indice_idx < params.s_kv;
                if constexpr (HAVE_TOPK_LENGTH) {
                    is_token_valid &= ((load_col_idx + (n_block + 1) * kBlockN) < topk_length);
                }
                tKgK.data() = gK_base + indice_idx * (index_t)params.stride_kv_s_kv + (tidx%8)*8;
                gmem_tiled_copy_K.pred = is_token_valid;
                if constexpr (kPairedQK) {
                    const auto& sK_current = kv_store_num % 2 == 0 ? sK : sK_double;
                    copy_paired_k<kBlockN, 0, kHeadDim / 64>(
                        tKgK, sK_current.data().get(), tidx, is_token_valid);
                } else {
                    cute::copy(gmem_tiled_copy_K, tKgK, tKsK_current);
                }
                if (writes_valid_index) {
                    smem_valid_indices(kv_store_num%2, col_in_indices) = is_token_valid;
                }
            }
            if (n_block < n_block_max - 2) {
                prefetch_indices(n_block + 2);
            }
            cute::cp_async_fence();
            kv_store_num++;
        }

        // determine use kv buffer 0 or 1
        auto tSsK_current = kv_load_num % 2 == 0 ? tSsK : tSsK_double;
        auto tOsVt_current = kv_load_num % 2 == 0 ? tOsVt : tOsVt_double;

        if (warp_idx < kNWarps0) {
            if constexpr (SINGLE_KV || kFusedSmallPrefill || (kBlockM == 16 && kBlockN == 32)) {
                constexpr int kKeepQSteps = SINGLE_KV ? 8 : (kBlockN == 32 || kTwoPassK ? 4 : 32);
                if (n_block == 0) {
                    Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
                    #pragma unroll
                    for (int k = 0; k < kKeepQSteps; ++k)
                        cute::copy(smem_tiled_copy_Q, tSsQ(_, _, k), tSrQ_copy_view(_, _, k));
                }
                flash::gemm_qstep_keep<kKeepQSteps>(
                    acc_s, tSrQ, tSrK, tSsQ, tSsK_current, tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K,
                    smem_thr_copy_Q, smem_thr_copy_K);
            } else {
                flash::gemm<Kernel_traits::Is_Q_in_regs>(
                    acc_s, tSrQ, tSrK, tSsQ, tSsK_current, tiled_mma_s, smem_tiled_copy_Q, smem_tiled_copy_K,
                    smem_thr_copy_Q, smem_thr_copy_K);
            }

            if constexpr (kFusedSmallPrefill) {
                Kernel_traits::template scale_scores<Kernel_traits>(acc_s, thr_mma_s, smem_);
            }

            constexpr int MMA_N_S = kBlockN / decltype(typename Kernel_traits::TiledMmaS{}.template tile_size_mnk<1>())::value;
            if constexpr (MMA_N_S == 1) {
                flash::apply_indices_mask<kIndexGroupStride>(acc_s, smem_valid_indices, (warp_idx / AtomLayoutQ) * MMA_N_S, kv_load_num % 2);
            } else {
                auto score_coords = thr_mma_s.partition_C(
                    make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{}));
                #pragma unroll
                for (int i = 0; i < size(acc_s); ++i) {
                    int col = get<1>(score_coords(i));
#if ACOMPUTE_VERSION == 10000
                    // Match col_in_indices used when storing valid indices.
                    col = (col % 4) * kIndexGroupStride + (col / 16) * 4 + (col % 16) / 4;
#endif
                    if (!smem_valid_indices(kv_load_num % 2, col))
                        acc_s(i) = -INFINITY;
                }
            }

            n_block == 0
                ? softmax.template softmax_rescale_per_warp</*Is_first=*/true,  /*Check_inf=*/true>(acc_s, smem_row_via_warp, smem_row_scale, params.sm_scale_div_log2)
                : softmax.template softmax_rescale_per_warp</*Is_first=*/false, /*Check_inf=*/true>(acc_s, smem_row_via_warp, smem_row_scale, params.sm_scale_div_log2);

            Tensor rS = flash::convert_type<Element>(acc_s);
            Tensor tSaS = smem_thr_copy_S.retile_S(rS);
            cute::copy(smem_tiled_copy_S, tSaS, tSsS);
        }
        __syncthreads();
        if (n_block > 0) {
            softmax.template softmax_rescale_o(acc_o, smem_row_scale);
        }
        flash::gemm(acc_o, tOrP, tOrVt, tOsP, tOsVt_current,
            tiled_mma_o, smem_tiled_copy_P, smem_tiled_copy_V,
            smem_thr_copy_P, smem_thr_copy_V);
        if (SINGLE_KV && n_block < n_block_max -1) {
            // Complete every PV reader before reusing the only KV buffer.
            __syncthreads();
            auto tKsK_current = kv_store_num % 2 == 0 ? tKsK : tKsK_double;
            int indice_idx = nxt_token_idx;
            bool is_token_valid = indice_idx >= 0 && indice_idx < params.s_kv;
            if constexpr (HAVE_TOPK_LENGTH) {
                is_token_valid &= ((load_col_idx + (n_block + 1) * kBlockN) < topk_length);
            }
            tKgK.data() = gK_base + indice_idx * (index_t)params.stride_kv_s_kv + (tidx%8)*8;

            gmem_tiled_copy_K.pred = is_token_valid;

            cute::copy(gmem_tiled_copy_K, tKgK, tKsK_current);

            if (writes_valid_index) {
                smem_valid_indices(kv_store_num%2, col_in_indices) = is_token_valid;
            }
            if (n_block < n_block_max - 2) {
                nxt_token_idx = __ldg(gIndices_ptr + (n_block + 2)* kBlockN);
            }
            cute::cp_async_fence();
            kv_store_num++;
        }
        kv_load_num++;
    }
    }

    if constexpr (!kSplitPvHeads) {
    if (warp_idx < kNWarps0) {
        softmax.template normalize_softmax_lse_per_warp<false, /*UseTbSync=*/false>(
            smem_row_via_warp, smem_row_scale, params.sm_scale, params.attn_sink,
            params.sm_scale_div_log2, m_block, kBlockM == 16 ? params.h_q : INT_MAX);
        if constexpr (kFusedSmallPrefill) {
            if constexpr (Kernel_traits::kPublishFusedOutputValidity)
                Kernel_traits::publish_fused_output_validity(softmax, smem_, tidx);
        }
    }
    __syncthreads();

    softmax.template softmax_rescale_o(acc_o, smem_row_scale);
    // store
    Tensor lse = make_tensor_like<ElementAccum>(softmax.lse);
    Tensor mlogits = make_tensor_like(lse);
    #pragma unroll
    for (int mi = 0; mi < size(lse); ++mi) {
        lse(mi) = softmax.lse(mi) * float(M_LOG2E);
        mlogits(mi) = softmax.row_max(mi) *  params.sm_scale_div_log2;
    }

    if constexpr (kFusedSmallPrefill) {
        Kernel_traits::template store_fused_output<Kernel_traits>(
            params, acc_o, lse, mlogits, smem_, tidx, m_block, s_q_idx, topk_length);
        return;
    }

    // Convert acc_o from fp32 to fp16/bf16
    Tensor rO = flash::convert_type<Element>(acc_o);

    Tensor sO = make_tensor(sQ.data(), typename Kernel_traits::SmemLayoutO{});    // (SMEM_M,SMEM_N)
    // Partition sO to match the accumulator partitioning
    auto smem_tiled_copy_O = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomO{}, tiled_mma_o);
    auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(tidx);
    Tensor taccOrO = smem_thr_copy_O.retile_S(rO);        // ((Atom,AtomNum), MMA_M, MMA_N)
    Tensor taccOsO = smem_thr_copy_O.partition_D(sO);     // ((Atom,AtomNum),PIPE_M,PIPE_N)

    // sO has the same size as sQ, so we don't need to sync here.
    if (Kernel_traits::Share_Q_K_smem) { __syncthreads(); }

    cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);

    const index_t row_offset_o = s_q_idx * (params.h_q * kHeadDimV) + m_block * (kBlockM * kHeadDimV);
    const index_t row_offset_lse = s_q_idx * params.h_q + m_block * kBlockM;
    Tensor gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.out) + row_offset_o),
                            Shape<Int<kBlockM>, Int<kHeadDimV>>{},
                            make_stride(kHeadDimV, _1{}));
    Tensor gLSE = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum *>(params.lse) + row_offset_lse),
                              Shape<Int<kBlockM>>{}, Stride<_1>{});
    Tensor gMLogits = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum *>(params.max_logits) + row_offset_lse),
                              Shape<Int<kBlockM>>{}, Stride<_1>{});

    typename Kernel_traits::GmemTiledCopyO gmem_tiled_copy_O;
    auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
    Tensor tOsO = gmem_thr_copy_O.partition_S(sO);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
    Tensor tOgO = gmem_thr_copy_O.partition_D(gO);

    __syncthreads();

    Tensor tOrO = make_tensor<Element>(shape(tOgO));
    cute::copy(gmem_tiled_copy_O, tOsO, tOrO);

    Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDimV>>{});    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    Tensor taccOcO = thr_mma_o.partition_C(caccO);                           // (MMA,MMA_M,MMA_K)

    const int row_lse_base = warp_idx % AtomLayoutQ * MMA_ATOM_M + (tidx % 32) / 4;
    const int warp_stride = MMA_ATOM_M * AtomLayoutQ;
    if (warp_idx < Kernel_traits::kNWarps0) {
        #pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
            const int row = row_lse_base + (mi / MMA_ATOM_K_M) * warp_stride + (mi % MMA_ATOM_K_M) *8;
            if (row < params.h_q - m_block * kBlockM) {
                gLSE(row) = lse(mi) * CUDART_LN2_F;
                gMLogits(row) = topk_length == 0 ? -INFINITY : mlogits(mi) * CUDART_LN2_F;
            }
        }
    }

    // Construct identity layout for sO
    Tensor cO = make_identity_tensor(make_shape(size<0>(sO), size<1>(sO)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    // Repeat the partitioning with identity layouts
    Tensor tOcO = gmem_thr_copy_O.partition_D(cO);                           // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
    // if (!Is_even_K) {
    //     #pragma unroll
    //     for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(0, 0, k)) < params.d_v; }
    // }
    // Clear_OOB_K must be false since we don't want to write zeros to gmem
    if constexpr (HAVE_TOPK_LENGTH) {
        // //  If h_q % kBlockM == 0, use the method as follow:
        // copy</*Is_even_MN=*/false, /*Is_even_K=*/true, /*Clear_OOB_MN=*/true, /*Clear_OOB_K=*/true>(
        //     gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, topk_length > 0 ? params.h_q - m_block * kBlockM : 0
        // );
        // If h_q % kBlockM != 0, use the method as follow:
        if (topk_length > 0) {
            copy</*Is_even_MN=*/false, /*Is_even_K=*/true, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, params.h_q - m_block * kBlockM
            );
        } else {
            #pragma unroll
            for (int m = 0; m < size<1>(tOgO); ++m) {
                if (get<0>(tOcO(0, m, 0)) < params.h_q - m_block * kBlockM) {
                    cute::clear(tOgO(_, m, _));
                }
            }
        }
    } else {
        copy</*Is_even_MN=*/false, /*Is_even_K=*/true, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
            gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, params.h_q - m_block * kBlockM
        );
    }

    } // Generic output path
    } // Query loop
    } // SM80 fused M8 target guard
