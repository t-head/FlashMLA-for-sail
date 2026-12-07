#include <hggc.h>
#include <cmath>

#include "sparse/fused_v41_hs64.cuh"
#include "prefill/sparse/sparse_prefill_wipc.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

template<bool Norm, bool Group, bool WideOutput, bool PerTokenScale, int HeadDim = 512>
using FusedHs64PrefillTraits =
    FusedHs64Traits<Norm, flashmla::dsa::hs64::Hs64PrefillTraits<HeadDim, 89, Group, false>,
                     WideOutput, !Norm && Group && WideOutput, PerTokenScale>;

template<bool Norm, bool SkipNextKPrefetch, bool PerTokenScale>
struct FusedHs64PersistentPrefillTraits
    : FusedHs64Traits<Norm, flashmla::dsa::hs64::Hs64PrefillTraits<512, 89, true, false>,
                      true, SkipNextKPrefetch, PerTokenScale> {
    static constexpr bool kPersistentPrefillQueries = true;
    // Both resident routes exclude next-query K prefetch at dispatch.
    static constexpr bool kSkipNextKPrefetch = true;
    static constexpr bool kCachePrefillRope = !SkipNextKPrefetch;
    static constexpr bool kDeferPrefillSink = !Norm && kCachePrefillRope;
    static constexpr bool kCacheRms = Norm && !SkipNextKPrefetch;
    static constexpr int kQBarrierThreads = 512;
};

template<bool PerTokenScale>
struct FusedHs64Fixed128PrefillTraits : FusedHs64PersistentPrefillTraits<false, false, PerTokenScale> {
    static constexpr int kFixedPrefillBlocks = 2;
};

template<bool PerTokenScale>
struct FusedHs64Fixed256PrefillTraits : FusedHs64PersistentPrefillTraits<false, false, PerTokenScale> {
    static constexpr int kFixedPrefillBlocks = 4;
};

template<int FixedBlocks, bool Swa = false>
struct FusedV32PersistentPrefillTraits
    : FusedHs64PrefillTraits<false, true, true, true, 576> {
    static_assert(!Swa || FixedBlocks == 2);
    static constexpr bool kPersistentPrefillQueries = true;
    static constexpr bool kSkipNextKPrefetch = true;
    static constexpr bool kCachePrefillRope = true;
    static constexpr bool kDeferPrefillSink = true;
    static constexpr int kQBarrierThreads = 512;
    static constexpr int kFixedPrefillBlocks = FixedBlocks;
    static constexpr bool kSkipEmptyOddPrefill = Swa;
    static constexpr int kSwaQueryStride = Swa ? 39 : 0;
};

struct FusedV32AlignedFixed256PrefillTraits : FusedV32PersistentPrefillTraits<4> {
    template<typename T, typename TensorQ>
    static __forceinline__ __device__ void load_fused_q(
        const Flash_fwd_mla_params& params, int batch_idx, int, int,
        TensorQ& sQ, int tidx, int, __mbarrier_t* barrier_Q) {
        static_assert(T::NUM_THREADS == 512 && T::kQBarrierThreads == 512 &&
                      std::is_same_v<typename T::kv_offset_t, uint32_t>);
        // The resident launch checks alignment of the base and every Q row.
        const auto& fused = static_cast<const FusedParams&>(params);
        const auto* src = static_cast<const typename T::InputT*>(fused.q_ptr)
            + int64_t(batch_idx) * fused.stride_q_s_q;
        issue_v32_q<T>(src, cute::raw_pointer_cast(sQ.data()), tidx);
        prefetch_prefill_rope<T>(fused, batch_idx, tidx);
        cutlass::arch::cpasync_barrier_arrive_noinc(barrier_Q);
    }
};

template<typename T, bool Fixed128Body = false>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_hs64_wi_kernel(
    __grid_constant__ const typename T::FusedParams params) {
#if ACOMPUTE_VERSION >= 10500
    if constexpr (T::kPersistentPrefillQueries) {
        // Resident queries retain the native launcher's fixed geometry.
        typename T::FusedParams fixed = params;
        fixed.q_orig = 1;
        fixed.seqlen_q = fixed.h_q = fixed.ngroups = T::kBlockM;
        fixed.h = fixed.h_h_k_ratio = 1;
        fixed.d = T::kHeadDim;
        fixed.d_v = T::kHeadDimV;
        fixed.extra_topk = -1;
        fixed.page_block_size = 1;
        fixed.q_row_stride = fixed.k_row_stride = T::kHeadDim;
        fixed.o_batch_stride = fixed.o_row_stride = 0;
        if constexpr (T::kHeadDim == 576 && T::kFixedPrefillBlocks == 2) {
            fixed.topk = 128;
            if constexpr (!T::kSkipEmptyOddPrefill) fixed.topk_len_ptr = nullptr;
        } else if constexpr (T::kFixedPrefillBlocks == 4) {
            fixed.topk = 256;
            fixed.topk_len_ptr = nullptr;
        } else if constexpr (Fixed128Body) {
            // Keep the null-length call separate so its masks remain constant.
            if (fixed.topk == 128 && fixed.topk_len_ptr == nullptr) {
                fixed.topk = 128;
                fixed.topk_len_ptr = nullptr;
                const Flash_fwd_mla_params& short_base = fixed;
                flashmla::dsa::hs64::hs64_attention<FusedHs64Fixed128PrefillTraits<T::kPerTokenScale>, false>(
                    short_base, fixed.max_logits);
                return;
            }
            if (fixed.topk == 128) {
                fixed.topk = 128;
                const Flash_fwd_mla_params& short_base = fixed;
                flashmla::dsa::hs64::hs64_attention<FusedHs64Fixed128PrefillTraits<T::kPerTokenScale>, false>(
                    short_base, fixed.max_logits);
                return;
            }
        }
        const Flash_fwd_mla_params& base = fixed;
        flashmla::dsa::hs64::hs64_attention<T, false>(base, fixed.max_logits);
    } else {
        const Flash_fwd_mla_params& base = params;
        flashmla::dsa::hs64::hs64_attention<T, false>(base, params.max_logits);
    }
#endif
}

template<typename T, bool Fixed128Body = false>
void launch_fused_prefill_hs64_resident(const typename T::FusedParams& params, hggcStream_t stream) {
    constexpr size_t bytes = sizeof(typename T::SharedMemoryPlan);
    auto kernel = &fused_norm_rope_attn_rope_cast_prefill_hs64_wi_kernel<T, Fixed128Body>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const int grid_q = std::min(params.b, get_num_sm(get_current_device()));
    kernel<<<dim3(grid_q, 1, 1), T::NUM_THREADS, bytes, stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<bool Norm, bool SkipNextKPrefetch, bool PerTokenScale>
void launch_fused_prefill_hs64_persistent(const FusedHs64Params<PerTokenScale>& params, hggcStream_t stream) {
    using T = FusedHs64PersistentPrefillTraits<Norm, SkipNextKPrefetch, PerTokenScale>;
    launch_fused_prefill_hs64_resident<T, !Norm && !SkipNextKPrefetch>(params, stream);
}

template<bool Norm, bool Group, bool WideOutput = false, bool Isolated256 = false, bool PerTokenScale,
         int HeadDim = 512>
void launch_fused_prefill_hs64(const FusedHs64Params<PerTokenScale>& params, hggcStream_t stream) {
    static_assert(!Isolated256 || (!Norm && Group && WideOutput));
    using T = FusedHs64PrefillTraits<Norm, Group, WideOutput, PerTokenScale, HeadDim>;
    constexpr size_t bytes = sizeof(typename T::SharedMemoryPlan);
    auto kernel = [] {
        if constexpr (Isolated256) return &fused_norm_rope_attn_rope_cast_prefill_hs64_wi_kernel<FusedHs64Fixed256PrefillTraits<PerTokenScale>>;
        else return &fused_norm_rope_attn_rope_cast_prefill_hs64_wi_kernel<T>;
    }();
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const int grid_q = [&] {
        if constexpr (Isolated256) {
            return std::min(params.b, get_num_sm(get_current_device()));
        }
        return Group ? flashmla::dsa::hs64::hs64_grouped_prefill_grid_q(
            params.b, get_num_sm(get_current_device())) : params.b;
    }();
    kernel<<<dim3(grid_q, 1, 1), 512, bytes, stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<bool Channelwise>
struct FusedHs64Sm80PrefillTraits
    : FusedHs64Traits<false, flashmla::dsa::hs64::Hs64PrefillTraits<512, 80, false, false>,
                      true, false, Channelwise> {
    static constexpr int kQBarrierThreads = 256;
    // Compute one sink scale per head and publish it with staged output.
    static constexpr bool kDeferPrefillSink = !Channelwise;
};

struct FusedHs64Sm80AlignedPrefillTraits : FusedHs64Sm80PrefillTraits<false> {
    static constexpr bool kAlignedQWithSink = true;
};

template<bool AlignedQWithSink>
struct FusedHs64Sm80K128PrefillTraits : FusedHs64Sm80PrefillTraits<false> {
    static constexpr bool kSinglePrefillPair = true;
    static constexpr bool kAlignedQWithSink = AlignedQWithSink;
    // The SM80 block32 path already shares RoPE coefficients. This also
    // lets the epilogue reuse the swizzled address for each block32 load.
    static constexpr bool kCachePrefillRope = AlignedQWithSink;

    // Transpose columns within each 16-value group for four consecutive
    // PV stores. Rotate the low row bits so adjacent producer rows use
    // opposite bank halves and eight consumer rows retain distinct groups.
    using QuantRowShape = cute::Shape<cute::_2, cute::_4>;
    using QuantRowStride = cute::Stride<cute::_256, cute::_64>;
    using QuantColShape = cute::Shape<cute::_4, cute::_4, cute::_4>;
    using QuantColStride = cute::Stride<cute::_4, cute::_1, cute::_16>;
    using QuantOutputAtom = decltype(cute::composition(cute::Swizzle<3, 2, 4>{},
        cute::Layout<cute::Shape<QuantRowShape, QuantColShape>,
                     cute::Stride<QuantRowStride, QuantColStride>>{}));
    using QuantOutputHalf = decltype(cute::tile_to_shape(QuantOutputAtom{},
        cute::Shape<cute::_64, cute::_256>{}));
    using SmemLayoutO_Half64x256 = std::conditional_t<AlignedQWithSink, QuantOutputHalf,
        typename FusedHs64Sm80PrefillTraits<false>::SmemLayoutO_Half64x256>;
    static_assert(cute::cosize_v<SmemLayoutO_Half64x256> == 64 * 256);
};

struct FusedHs64Sm80MidQPrefillTraits : FusedHs64Sm80AlignedPrefillTraits {
    static constexpr bool kVectorPrefillOutput = true;
    static constexpr bool kMidQSaturatingPack = true;
    using SmemLayoutO_Half64x256 = FusedHs64Sm80K128PrefillTraits<true>::QuantOutputHalf;
};

#if ACOMPUTE_VERSION == 10000
template<typename T>
__forceinline__ __device__ void run_hs64_sm80_prefill(const typename T::FusedParams& params) {
    typename T::FusedParams fixed = params;
    if constexpr (T::kSinglePrefillPair) {
        fixed.topk = 128;
        fixed.topk_len_ptr = nullptr;
    }
    fixed.q_orig = 1;
    fixed.seqlen_q = fixed.h_q = fixed.ngroups = T::kBlockM;
    fixed.h = fixed.h_h_k_ratio = 1;
    fixed.d = T::kHeadDim;
    fixed.d_v = T::kHeadDimV;
    fixed.extra_topk = -1;
    fixed.page_block_size = 1;
    fixed.q_row_stride = fixed.k_row_stride = T::kHeadDim;
    fixed.o_batch_stride = fixed.o_row_stride = 0;
    const Flash_fwd_mla_params& base = fixed;
    flashmla::dsa::hs64::hs64_attention<T, false>(base, fixed.max_logits);
}
#endif

template<typename T, OutputFormat Format>
struct FusedHs64Sm80OutputTraits : T {
    static constexpr bool kFixedOutputFormat = true;
    static constexpr OutputFormat kOutputFormat = Format;
};

template<OutputFormat Format = OutputFormat::FP8>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_kernel(
    __grid_constant__ const FusedHs64Params<false> params) {
#if ACOMPUTE_VERSION == 10000
    run_hs64_sm80_prefill<FusedHs64Sm80OutputTraits<FusedHs64Sm80PrefillTraits<false>, Format>>(params);
#endif
}

template<OutputFormat Format = OutputFormat::FP8>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_channelwise_kernel(
    __grid_constant__ const FusedHs64Params<true> params) {
#if ACOMPUTE_VERSION == 10000
    run_hs64_sm80_prefill<FusedHs64Sm80OutputTraits<FusedHs64Sm80PrefillTraits<true>, Format>>(params);
#endif
}

template<OutputFormat Format = OutputFormat::FP8>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_aligned_kernel(
    __grid_constant__ const FusedHs64Params<false> params) {
#if ACOMPUTE_VERSION == 10000
    run_hs64_sm80_prefill<FusedHs64Sm80OutputTraits<FusedHs64Sm80AlignedPrefillTraits, Format>>(params);
#endif
}

template<OutputFormat Format = OutputFormat::FP8>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_midq_layout_kernel(
    __grid_constant__ const FusedHs64Params<false> params) {
#if ACOMPUTE_VERSION == 10000
    run_hs64_sm80_prefill<FusedHs64Sm80OutputTraits<FusedHs64Sm80MidQPrefillTraits, Format>>(params);
#endif
}

template<bool AlignedQWithSink, OutputFormat Format = OutputFormat::FP8>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_k128_kernel(
    __grid_constant__ const FusedHs64Params<false> params) {
#if ACOMPUTE_VERSION == 10000
    run_hs64_sm80_prefill<FusedHs64Sm80OutputTraits<FusedHs64Sm80K128PrefillTraits<AlignedQWithSink>, Format>>(params);
#endif
}

template<bool Channelwise, OutputFormat Format = OutputFormat::FP8>
void launch_fused_prefill_hs64_sm80(const FusedHs64Params<Channelwise>& params, hggcStream_t stream) {
    using T = FusedHs64Sm80PrefillTraits<Channelwise>;
    constexpr size_t bytes = sizeof(typename T::SharedMemoryPlan);
    auto kernel = [] {
        if constexpr (Channelwise)
            return &fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_channelwise_kernel<Format>;
        else
            return &fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_kernel<Format>;
    }();
    if constexpr (!Channelwise) {
        const bool aligned_q_with_sink = params.attn_sink_ptr != nullptr &&
            (reinterpret_cast<uintptr_t>(params.q_ptr) & 15u) == 0 &&
            params.stride_q_s_q % 8 == 0;
        if (params.topk == 128 && params.topk_len_ptr == nullptr) {
            kernel = aligned_q_with_sink
                ? &fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_k128_kernel<true, Format>
                : &fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_k128_kernel<false, Format>;
        } else if (aligned_q_with_sink && params.topk_len_ptr == nullptr) {
            if (params.topk == 640 && params.seqlen_k == 4096 && params.b >= 64 && params.b <= 512) {
                kernel = &fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_midq_layout_kernel<Format>;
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
                FusedHs64Params<Channelwise> launch_params = params;
                void* arguments[] = {&launch_params};
                CUDA_DRIVER_CHECK(hgLaunchKernel(function, params.b, 1, 1, T::NUM_THREADS, 1, 1,
                    bytes, stream, arguments, nullptr));
                return;
            } else {
                kernel = &fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_aligned_kernel<Format>;
            }
        }
    }
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    kernel<<<dim3(params.b, 1, 1), T::NUM_THREADS, bytes, stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

static void launch_fused_prefill_hs64_v32(const FusedHs64Params<true>& params, const Params& p) {
    using namespace flashmla::dsa::hs64;
    const bool use_resident_grid = get_num_sm(get_current_device()) == 39;
    const bool narrow_offsets = flashmla::dsa::sparse_decode_hs64_kv_offsets_fit_u32(params);

    if (use_resident_grid && p.s_q >= 512 && p.topk == 128 && p.topk_length &&
        std::isfinite(params.scale_softmax_log2) && MAX_INIT_VAL * params.scale_softmax_log2 < MAX_INIT_VAL_SM) {
        using T = FusedV32PersistentPrefillTraits<2, true>;
        if (narrow_offsets)
            launch_fused_prefill_hs64_resident<Hs64KvOffsetTraits<T, uint32_t>>(params, p.stream);
        else
            launch_fused_prefill_hs64_resident<T>(params, p.stream);
        return;
    }
    const bool medium_q = p.topk == 640 && p.s_q > 39 && p.s_q < 512;
    const bool long_q = p.s_q >= 512 && p.topk >= 128 && p.topk <= 1024;
    const bool aligned_q = (reinterpret_cast<uintptr_t>(p.q) & 15) == 0 && p.stride_q_s_q % 8 == 0;
    if (use_resident_grid && (medium_q || long_q) && !p.topk_length && narrow_offsets && aligned_q) {
        if (p.topk == 128)
            launch_fused_prefill_hs64_resident<Hs64KvOffsetTraits<FusedV32PersistentPrefillTraits<2>, uint32_t>>(
                params, p.stream);
        else if (p.topk == 256 && p.attn_sink)
            launch_fused_prefill_hs64_resident<Hs64KvOffsetTraits<FusedV32AlignedFixed256PrefillTraits, uint32_t>>(
                params, p.stream);
        else if (p.topk == 256)
            launch_fused_prefill_hs64_resident<Hs64KvOffsetTraits<FusedV32PersistentPrefillTraits<4>, uint32_t>>(
                params, p.stream);
        else
            launch_fused_prefill_hs64_resident<Hs64KvOffsetTraits<FusedV32PersistentPrefillTraits<0>, uint32_t>>(
                params, p.stream);
        return;
    }
    if (p.s_q >= 1024)
        launch_fused_prefill_hs64<false, true, true, false, true, 576>(params, p.stream);
    else
        launch_fused_prefill_hs64<false, false, true, false, true, 576>(params, p.stream);
}

template<bool EnableNorm, bool PerTokenScale>
static void run_fused_prefill_hs64_output(const OutputParams<PerTokenScale>& p) {
    TORCH_CHECK(p.mode == FwdMode::Prefill && (p.arch == 89 || (p.arch == 80 && !EnableNorm)) && p.h_q == 64);
    TORCH_CHECK(p.topk >= 128 && p.topk % 128 == 0 && p.enable_q_norm == EnableNorm);
    TORCH_CHECK(p.wv_group_size == 8 && p.n_wv_group == 8);
    if(p.s_q == 0) return;
    const int32_t* topk_length = p.topk_length;
    FusedHs64Params<PerTokenScale> params{};
    params.b = p.s_q;
    params.q_orig = 1;
    params.seqlen_q = params.h_q = params.ngroups = 64;
    params.h = params.h_h_k_ratio = 1;
    params.d = p.d_qk;
    params.d_v = 512;
    params.scale_softmax = p.sm_scale;
    params.scale_softmax_log2 = p.sm_scale_log2;
    params.q_ptr = const_cast<void*>(p.q);
    params.k_ptr = const_cast<void*>(p.kv);
    params.o_ptr = p.out_fp8;
    params.o_batch_stride = params.o_row_stride = 0;
    params.softmax_lse_ptr = p.lse;
    params.indices_ptr = const_cast<int32_t*>(p.indices);
    params.topk_len_ptr = const_cast<int32_t*>(topk_length);
    params.attn_sink_ptr = const_cast<float*>(p.attn_sink);
    params.topk = p.topk;
    params.extra_topk = -1;
    params.page_block_size = 1;
    params.num_blocks = params.seqlen_k = p.s_kv;
    params.q_batch_stride = p.stride_q_s_q;
    params.q_row_stride = p.d_qk;
    params.k_batch_stride = p.stride_kv_s_kv;
    params.k_row_stride = p.d_qk;
    params.indices_batch_stride = p.stride_indices_s_q;
    params.rms_norm_eps = p.rms_norm_eps;
    params.token_positions = p.token_positions;
    params.cos_sin_cache = p.cos_sin_cache;
    params.output_format = p.output_format;
    params.out_fp8 = p.out_fp8;
    params.out_sf = p.out_sf;
    params.max_logits = p.max_logits;
    params.stride_q_s_q = p.stride_q_s_q;
    params.stride_out_sf_token = p.stride_out_sf_token;
    params.stride_out_sf_group = p.stride_out_sf_group;
    params.stride_out_sf_word = p.stride_out_sf_word;
    if (p.d_qk == 576) {
        TORCH_CHECK(p.arch == 89 && !EnableNorm && PerTokenScale && p.output_format == OutputFormat::FP8);
        if constexpr (!EnableNorm && PerTokenScale) launch_fused_prefill_hs64_v32(params, p);
        return;
    }
    if (p.arch == 80) {
        if (p.output_format == OutputFormat::INT8)
            launch_fused_prefill_hs64_sm80<PerTokenScale, OutputFormat::INT8>(params, p.stream);
        else if (p.output_format == OutputFormat::BF16)
            launch_fused_prefill_hs64_sm80<PerTokenScale, OutputFormat::BF16>(params, p.stream);
        else launch_fused_prefill_hs64_sm80(params, p.stream);
        return;
    }
    if constexpr (!EnableNorm) {
        if (p.topk == 640 && p.s_q > 39 && p.s_q < 512 && topk_length == nullptr &&
            get_num_sm(get_current_device()) == 39) {
            launch_fused_prefill_hs64_persistent<false, false>(params, p.stream);
            return;
        }
    }
    if (((p.topk <= 1024 && p.s_q >= 512) || (p.topk == 2048 && p.s_q >= 1024)) &&
        get_num_sm(get_current_device()) == 39) {
        if constexpr (!EnableNorm && PerTokenScale) {
            if (p.topk == 256 && topk_length == nullptr) {
                launch_fused_prefill_hs64<false, true, true, true>(params, p.stream);
                return;
            }
        }
        if (p.topk == 2048) launch_fused_prefill_hs64_persistent<EnableNorm, true>(params, p.stream);
        else launch_fused_prefill_hs64_persistent<EnableNorm, false>(params, p.stream);
        return;
    }
    if(p.s_q >= 1024) {
        if constexpr (!EnableNorm) {
            if (p.topk == 2048 && topk_length == nullptr) {
                launch_fused_prefill_hs64<EnableNorm, true, true>(params, p.stream);
                return;
            }
        }
        if(p.topk < 2048) launch_fused_prefill_hs64<EnableNorm, true, true>(params, p.stream);
        else launch_fused_prefill_hs64<EnableNorm, true>(params, p.stream);
    } else {
        if constexpr (!EnableNorm) {
            if (p.topk < 2048) {
                launch_fused_prefill_hs64<EnableNorm, false, true>(params, p.stream);
                return;
            }
        }
        launch_fused_prefill_hs64<EnableNorm, false>(params, p.stream);
    }
}

template<bool EnableNorm>
bool try_run_fused_norm_rope_attn_rope_cast_prefill_h64_wipc(const Params& p) {
    namespace wipc = flashmla::sparse_prefill::wipc;
    if (p.arch != 89 || p.h_q != 64 || p.enable_q_norm != EnableNorm) return false;
    if (p.s_q == 0) return true;
    if (p.d_qk == 576) {
        if constexpr (!EnableNorm) {
            if (p.per_token_scale && p.output_format == OutputFormat::FP8 && wipc::can_launch_wipc_fused<576>(p)) {
                wipc::launch_fused_prefill_wipc<576, false, OutputFormat::FP8, true, 64>(p);
                return true;
            }
        }
        return false;
    }
    if (p.d_qk == 512 && wipc::can_launch_wipc_fused<512>(p)) {
        if (p.output_format == OutputFormat::FP8) {
            if (p.per_token_scale)
                wipc::launch_fused_prefill_wipc<512, EnableNorm, OutputFormat::FP8, true, 64>(p);
            else
                wipc::launch_fused_prefill_wipc<512, EnableNorm, OutputFormat::FP8, false, 64>(p);
            return true;
        }
        if (p.output_format == OutputFormat::BF16 && !p.per_token_scale) {
            wipc::launch_fused_prefill_wipc<512, EnableNorm, OutputFormat::BF16, false, 64>(p);
            return true;
        }
    }
    return false;
}

template<bool EnableNorm>
void run_fused_norm_rope_attn_rope_cast_prefill_hs64(const Params& p) {
    if (try_run_fused_norm_rope_attn_rope_cast_prefill_h64_wipc<EnableNorm>(p)) return;
    if (p.per_token_scale) {
        run_fused_prefill_hs64_output<EnableNorm>(OutputParams<true>{p});
    } else {
        run_fused_prefill_hs64_output<EnableNorm>(OutputParams<false>{p});
    }
}

template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Prefill, 64, false, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_prefill_hs64<false>(const Params&);
template bool try_run_fused_norm_rope_attn_rope_cast_prefill_h64_wipc<false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Prefill, 64, true, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_prefill_hs64<true>(const Params&);
template bool try_run_fused_norm_rope_attn_rope_cast_prefill_h64_wipc<true>(const Params&);

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
