#include <hggc.h>
#include <cmath>
#include <math_constants.h>
#include <type_traits>

#include "api/common.h"
#include "sparse/fused_v41_wi.cuh"
#include "sparse/fused_v41_hs64.cuh"
#include "decode/sparse/fused_v41_splitkv.cuh"
#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

template<bool PerTokenScale>
struct FusedH128Params : SparsePrefillParams {
    OutputParams<PerTokenScale> fused;
};

template<bool Norm, bool PerTokenScale, bool Bf16Output>
struct FusedH128PrefillTraits : DSA_Traits<cutlass::bfloat16_t, 512, 89> {
    using Base = DSA_Traits<cutlass::bfloat16_t, 512, 89>;
    using FusedConfig = Config<FwdMode::Prefill, 128, Norm, false, 89, PerTokenScale>;
    using KernelParams = FusedH128Params<PerTokenScale>;
    static constexpr bool kFusedH128 = true;
    static constexpr bool kFusedNativeDecode = false;
    static constexpr bool kVectorOutputLoad = true;

    template<int Group>
    static __forceinline__ __device__ void sync_warpgroup() {
        // Use physical IDs: the user-ID overload adds five, so mGroup1 (11)
        // would become 16 and alias the CTA barrier used by fused Q/epilogue.
        cutlass::arch::NamedBarrier::arrive_and_wait(Base::NUM_THREADS / 2,
            static_cast<cutlass::arch::ReservedNamedBarriers>(Group + 1));
    }

    struct SharedMemoryPlan : Base::SharedMemoryPlan {
        cute::array_aligned<float, 512> q_sqr_partials;
        cute::array_aligned<float, 128> q_norm;
    };

    static_assert(Base::kUsePairedCubes);
    static_assert(Base::NUM_THREADS == 512 && Base::kBlockM == 128
                  && Base::kQRowsPerLoad == 8);
    static_assert(std::is_same_v<typename Base::SmemLayoutQ,
                                 typename FusedConfig::SmemLayoutQ>);
    static_assert(std::is_same_v<typename Base::SmemLayoutO,
                                 typename FusedConfig::SmemLayoutO>);
    static_assert(std::is_same_v<typename Base::SmemCopyAtomOaccum,
                                 typename FusedConfig::SmemCopyAtomOaccum>);
    static_assert(std::is_same_v<typename Base::TiledMma,
                                 typename FusedConfig::TiledMma>);
    static_assert(sizeof(SharedMemoryPlan) < 256 * 1024);

    static __forceinline__ __device__ float score_scale(float scale, int row) {
        if constexpr (Norm) {
            extern __shared__ char wksp_buf[];
            const auto& plan = *reinterpret_cast<const SharedMemoryPlan*>(wksp_buf);
            return scale * plan.q_norm[row];
        } else {
            return scale;
        }
    }

    static __forceinline__ __device__ TileParams make_tile(
        const FusedH128Params<PerTokenScale>& params, int token) {
        TileParams tile{};
        tile.fused = &params.fused;
        tile.token_idx = token;
        tile.real_heads = 128;
        tile.q = const_cast<cutlass::bfloat16_t*>(
            static_cast<const cutlass::bfloat16_t*>(params.fused.q))
            + int64_t(token) * params.fused.stride_q_s_q;
        return tile;
    }

    template<typename TensorQ>
    static __forceinline__ __device__ void load_q(
        const FusedH128Params<PerTokenScale>& params, int m_block_idx, TensorQ& q,
        int tidx, int warp_idx, __mbarrier_t* barrier) {
        const TileParams tile = make_tile(params, m_block_idx);
        FusedConfig::template load_q<FusedH128PrefillTraits>(
            tile, m_block_idx, q, tidx, warp_idx, barrier);
    }

    template<typename TensorQ>
    static __forceinline__ __device__ int issue_q(
        const FusedH128Params<PerTokenScale>& params, int m_block_idx, TensorQ& q,
        int tidx, int warp_idx, __mbarrier_t* barrier) {
        const TileParams tile = make_tile(params, m_block_idx);
        return FusedConfig::template issue_q<FusedH128PrefillTraits>(
            tile, m_block_idx, q, tidx, warp_idx, barrier);
    }

    template<typename TensorQ>
    static __forceinline__ __device__ void finish_q(
        const FusedH128Params<PerTokenScale>& params, int m_block_idx, TensorQ& q, int tidx, int position) {
        const TileParams tile = make_tile(params, m_block_idx);
        FusedConfig::template finish_q<FusedH128PrefillTraits>(tile, q, tidx, position);
    }

    template<typename TensorO>
    static __forceinline__ __device__ void store_output(
        const FusedH128Params<PerTokenScale>& params, TensorO& output, SharedMemoryPlan& plan,
        int warpgroup_idx, int idx_in_warpgroup) {
        const int m_block_idx = blockIdx.x;
        const TileParams tile = make_tile(params, m_block_idx);
        FusedConfig::template store_output<FusedH128PrefillTraits, false,
            Bf16Output ? OutputFormat::BF16 : OutputFormat::FP8>(
            tile, output, plan, warpgroup_idx, idx_in_warpgroup);
    }
};

template<bool EnableNorm, bool PerTokenScale, bool Bf16Output = false>
void run_fused_norm_rope_attn_rope_cast_prefill_h128_impl(const Params& p) {
    TORCH_CHECK(p.mode == FwdMode::Prefill && p.arch == 89 && p.h_q == 128);
    TORCH_CHECK(p.enable_q_norm == EnableNorm);
    TORCH_CHECK(p.wv_group_size == 8 && p.n_wv_group == 16);
    if (p.s_q == 0) return;

    at::Tensor clamped_length;
    const int32_t* topk_length = p.topk_length;
    if (topk_length) {
        const auto options = torch::TensorOptions().dtype(torch::kInt32)
            .device(torch::Device(torch::kCUDA, get_current_device()));
        clamped_length = torch::from_blob(const_cast<int32_t*>(topk_length), {p.s_q}, options)
            .clamp(0, p.topk);
        topk_length = clamped_length.data_ptr<int32_t>();
    }

    FusedH128Params<PerTokenScale> params{};
    params.s_q = p.s_q;
    params.s_kv = p.s_kv;
    params.h_q = 128;
    params.h_kv = 1;
    params.d_qk = params.d_v = 512;
    params.topk = p.topk;
    params.sm_scale = p.sm_scale;
    params.sm_scale_div_log2 = p.sm_scale_log2;
    params.q = const_cast<void*>(p.q);
    params.kv = const_cast<void*>(p.kv);
    params.indices = const_cast<int32_t*>(p.indices);
    params.attn_sink = const_cast<float*>(p.attn_sink);
    params.topk_length = const_cast<int32_t*>(topk_length);
    params.stride_q_s_q = int64_stride_to_int(p.stride_q_s_q);
    params.stride_q_h_q = 512;
    params.stride_kv_s_kv = int64_stride_to_int(p.stride_kv_s_kv);
    params.stride_kv_h_kv = 512;
    params.stride_indices_s_q = int64_stride_to_int(p.stride_indices_s_q);
    params.stride_indices_h_kv = p.topk;
    params.out = p.out_fp8;
    params.max_logits = p.max_logits;
    params.lse = p.lse;
    params.stream = p.stream;
    params.fused = OutputParams<PerTokenScale>{p};
    params.fused.topk_length = topk_length;

    using T = FusedH128PrefillTraits<EnableNorm, PerTokenScale, Bf16Output>;
    constexpr size_t bytes = std::max(sizeof(typename T::SharedMemoryPlan), sizeof(typename T::SharedMemoryOutPut));
    auto kernel = &::flash_sparse_prefill_fwd_wg_kernel<T, true, false, FusedH128Params<PerTokenScale>>;
    // Match the ordinary D512 launcher. Each CTA still validates its own row
    // before selecting the unmasked body.
    if (p.topk >= 4 * (2 * T::kBlockN))
        kernel = &::flash_sparse_prefill_fwd_wg_kernel<T, true, true, FusedH128Params<PerTokenScale>>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(
        kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    kernel<<<dim3(p.s_q, 1, 1), T::NUM_THREADS, bytes, p.stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<bool EnableNorm>
void run_fused_norm_rope_attn_rope_cast_prefill_h128(const Params& p) {
    if (p.per_token_scale) run_fused_norm_rope_attn_rope_cast_prefill_h128_impl<EnableNorm, true>(p);
    else if (p.output_format == OutputFormat::BF16)
        run_fused_norm_rope_attn_rope_cast_prefill_h128_impl<EnableNorm, false, true>(p);
    else run_fused_norm_rope_attn_rope_cast_prefill_h128_impl<EnableNorm, false>(p);
}

template<bool Norm, bool Channelwise, OutputFormat Format = OutputFormat::FP8, bool V32 = false>
static void launch_fused_prefill_small(const Params& p) {
    const bool split_h64 = !Norm && !Channelwise && p.arch == 80 && p.h_q == 64
        && p.s_q == 1 && p.topk == 640 && p.topk_length == nullptr;
    const bool use_h32n64 = !V32 && !Norm && Channelwise && Format == OutputFormat::FP8
        && use_h32n64_splitd_prefill(p);
    const bool use_resident_heads = !V32 && !Norm && Channelwise && Format == OutputFormat::FP8
        && use_h64_resident_head_prefill(p) && get_num_sm(get_current_device()) == 39;
    if (p.h_q == 8) {
        TORCH_CHECK(p.topk > 0 && p.topk % small_prefill::BaseTraits::kBlockN == 0,
                    "H8 fused prefill requires a positive top-k divisible by 64");
        TORCH_CHECK((reinterpret_cast<uintptr_t>(p.kv) & 15) == 0 && p.stride_kv_s_kv % 8 == 0,
                    "H8 fused prefill requires 16-byte-aligned KV rows");
    } else if (!split_h64 && !use_h32n64 && !use_resident_heads) {
        TORCH_CHECK((p.h_q == 64 || p.h_q == 128) && p.topk == 128);
    }
    TORCH_CHECK(p.enable_q_norm == Norm);
    TORCH_CHECK(p.wv_group_size == 8 && p.n_wv_group == p.h_q / 8);
    if (p.s_q == 0) return;

    at::Tensor clamped_length;
    const int32_t* topk_length = p.topk_length;
    if (topk_length) {
        const auto options = torch::TensorOptions().dtype(torch::kInt32)
            .device(torch::Device(torch::kCUDA, get_current_device()));
        clamped_length = torch::from_blob(const_cast<int32_t*>(topk_length), {p.s_q}, options)
            .clamp(0, p.topk);
        topk_length = clamped_length.data_ptr<int32_t>();
    }

    auto params = make_small_prefill_params<Channelwise>(p, V32 ? 576 : 512, topk_length);

    const auto launch = [&](auto* traits) {
        using T = std::remove_pointer_t<decltype(traits)>;
        constexpr size_t bytes = T::kSmallSmemBytes;
        auto kernel = &flash::flash_sparse_prefill_fwd_kernel<T, true, false, true, false,
                                                             typename T::PrefillParams>;
        if constexpr (T::kSplitHeads) {
            // The runtime symbol and its opt-in shared-memory limit both live
            // in the current context. Cache the resolved handle for this thread.
            struct ResolvedKernel {
                unsigned long long context_id = 0;
                HGfunction function = nullptr;
            };
            static thread_local ResolvedKernel resolved;
            HGcontext context = nullptr;
            unsigned long long context_id = 0;
            const bool have_id = hgCtxGetCurrent(&context) == HGGC_SUCCESS && context != nullptr
                && hgCtxGetId(context, &context_id) == HGGC_SUCCESS;
            HGfunction function = have_id && resolved.context_id == context_id ? resolved.function : nullptr;
            if (function == nullptr) {
                C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
                hggcFunction_t symbol = nullptr;
                C10_CUDA_CHECK(hggcGetFuncBySymbol(&symbol, reinterpret_cast<const void*>(kernel)));
                function = reinterpret_cast<HGfunction>(symbol);
                if (have_id) resolved = {context_id, function};
            }
            typename T::PrefillParams single{params};
            void* arguments[] = {&single};
            CUDA_DRIVER_CHECK(hgLaunchKernel(function, single.h_q / T::kBlockM, 1, 1,
                T::kNThreads, 1, 1, bytes, p.stream, arguments, nullptr));
            return;
        }
        static std::mutex attr_mutex;
        static std::set<int> configured_devices;
        const int device = get_current_device();
        {
            std::lock_guard<std::mutex> lock(attr_mutex);
            if (configured_devices.find(device) == configured_devices.end()) {
                C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
                configured_devices.insert(device);
            }
        }
        if constexpr (!T::kSplitHeads) {
            constexpr int launch_threads = flash::SparsePrefillLaunchShape<T>::kThreads;
            const int grid_q = T::kResidentHeadGroups ? std::min(p.s_q, 39)
                : p.s_q * cute::ceil_div(p.h_q, T::kBlockM);
            kernel<<<dim3(grid_q, 1, 1), launch_threads, bytes, p.stream>>>(
                typename T::PrefillParams{params});
            CHECK_CUDA_KERNEL_LAUNCH();
        }
    };
    if constexpr (V32) {
        if (p.s_q <= 16 && p.topk == 640 && p.topk_length == nullptr)
            launch(static_cast<FusedV32H8PrefillTraits<true, false>*>(nullptr));
        else if (p.s_q == 256 && p.topk == 640 && p.topk_length == nullptr)
            launch(static_cast<FusedV32H8PrefillTraits<false, true>*>(nullptr));
        else
            launch(static_cast<FusedV32H8PrefillTraits<false, false>*>(nullptr));
    } else {
        if constexpr (!Norm && Channelwise && Format == OutputFormat::FP8) {
            if (use_resident_heads) {
                if (p.topk == 1024)
                    launch(static_cast<FusedH64ResidentHeadK1024PrefillTraits*>(nullptr));
                else if (has_h64_prefill_u32_kv_byte_offsets(p))
                    run_fused_norm_rope_attn_rope_cast_prefill_h64_k640(p);
                else
                    launch(static_cast<FusedH64ResidentHeadPrefillTraits*>(nullptr));
                return;
            }
            if (use_h32n64) {
                // The other fixed TopK variants require aligned inputs and narrow KV offsets.
                if (p.topk == 512) {
                    launch(static_cast<FusedH32N64SplitDNarrowFixedKPrefillTraits<512>*>(nullptr));
                    return;
                }
                if (p.topk == 1024) {
                    launch(static_cast<FusedH32N64SplitDNarrowFixedKPrefillTraits<1024>*>(nullptr));
                    return;
                }
                // Slot offsets range between zero and the last KV row.
                // INT32_MIN is reserved for a masked slot in the narrow cache.
                if (p.stride_kv_s_kv == params.stride_kv_s_kv
                    && has_h32n64_narrow_kv_offsets(p)) {
                    // The bases and every per-query BF16/int32 row must support 16-byte copies.
                    if (has_h32n64_aligned_inputs(p)) {
                        launch(static_cast<FusedH32N64SplitDNarrowOffsetPrefillTraits*>(nullptr));
                    } else {
                        launch(static_cast<FusedH32N64SplitDNarrowOffsetUnalignedPrefillTraits*>(nullptr));
                    }
                } else {
                    launch(static_cast<FusedH32N64SplitDPrefillTraits*>(nullptr));
                }
                return;
            }
        }
        if constexpr (!Norm && !Channelwise) {
            if (split_h64) {
                launch(static_cast<FusedSmallPrefillTraits<Norm, true, true, true, Channelwise, Format>*>(nullptr));
                return;
            }
            if (p.arch == 80 && p.h_q == 8 && p.s_q <= 16) {
                launch(static_cast<FusedSmallPrefillTraits<Norm, true, true, false, Channelwise, Format>*>(nullptr));
                return;
            }
        }
        if (p.h_q == 8)
            launch(static_cast<FusedSmallPrefillTraits<Norm, true, false, false, Channelwise, Format>*>(nullptr));
        else
            launch(static_cast<FusedSmallPrefillTraits<Norm, false, false, false, Channelwise, Format>*>(nullptr));
    }
}

template<bool Norm>
void run_fused_norm_rope_attn_rope_cast_prefill_small(const Params& p) {
    if (p.d_qk == 576) {
        TORCH_CHECK(!Norm && p.arch == 89 && p.h_q == 8 && p.per_token_scale &&
                    p.output_format == OutputFormat::FP8);
        if constexpr (!Norm)
            launch_fused_prefill_small<false, true, OutputFormat::FP8, true>(p);
        return;
    }
    if (p.output_format == OutputFormat::BF16)
        launch_fused_prefill_small<Norm, false, OutputFormat::BF16>(p);
    else if (p.output_format == OutputFormat::INT8) {
        if (p.per_token_scale) launch_fused_prefill_small<Norm, true, OutputFormat::INT8>(p);
        else launch_fused_prefill_small<Norm, false, OutputFormat::INT8>(p);
    } else if (p.per_token_scale)
        launch_fused_prefill_small<Norm, true>(p);
    else
        launch_fused_prefill_small<Norm, false>(p);
}

template void run_fused_norm_rope_attn_rope_cast_prefill_small<false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Prefill, 128, false, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_prefill_h128<false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_prefill_small<true>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Prefill, 128, true, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_prefill_h128<true>(const Params&);

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
