#include <hggc.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <hggc_math_constants.h>
#include <mutex>
#include <set>
#include <type_traits>

#include "api/common.h"
#include "sparse/fused_v41_wi.cuh"
#include "sparse/fused_v41_hs64.cuh"
#include "decode/sparse/fused_v41_splitkv.cuh"
#include "prefill/sparse/sparse_prefill.h"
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

template<OutputFormat Format = OutputFormat::FP8,
         typename Traits = FusedHs64Sm80OutputTraits<FusedHs64Sm80PrefillTraits<true>, Format>>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_channelwise_kernel(
    __grid_constant__ const FusedHs64Params<true> params) {
#if ACOMPUTE_VERSION == 10000
    run_hs64_sm80_prefill<Traits>(params);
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

template<bool SinglePair>
struct Int8PrefillTraits : FusedHs64Sm80OutputTraits<FusedHs64Sm80PrefillTraits<true>, OutputFormat::INT8> {
    using SmemLayoutO_Half64x256 = typename FusedHs64Sm80K128PrefillTraits<true>::QuantOutputHalf;
    static constexpr bool kVectorInt8PrefillOutput = true;
    static constexpr bool kAlignedQWithSink = true;
    static constexpr bool kCachePrefillRope = true;
    static constexpr bool kSinglePrefillPair = SinglePair;
    static constexpr bool kDeferPrefillSink = true;
};

template<bool SinglePair>
using AlignedInt8PrefillTraits = flashmla::dsa::hs64::Hs64KvOffsetTraits<Int8PrefillTraits<SinglePair>, uint32_t>;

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
    if constexpr (Channelwise && Format == OutputFormat::INT8) {
        if (params.attn_sink_ptr && (reinterpret_cast<uintptr_t>(params.q_ptr) & 15u) == 0 &&
            params.stride_q_s_q % 8 == 0 && !params.topk_len_ptr &&
            flashmla::dsa::sparse_decode_hs64_kv_offsets_fit_u32(params)) {
            if (params.topk == 128)
                kernel = &fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_channelwise_kernel<Format, AlignedInt8PrefillTraits<true>>;
            else if (params.topk == 640)
                kernel = &fused_norm_rope_attn_rope_cast_prefill_hs64_sm80_channelwise_kernel<Format, AlignedInt8PrefillTraits<false>>;
        }
    }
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
static bool try_run_fused_norm_rope_attn_rope_cast_prefill_h64_wipc(const Params& p) {
    namespace wipc = flashmla::sparse_prefill::wipc;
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
    if (p.per_token_scale) {
        run_fused_prefill_hs64_output<EnableNorm>(OutputParams<true>{p});
    } else {
        run_fused_prefill_hs64_output<EnableNorm>(OutputParams<false>{p});
    }
}

template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Prefill, 64, false, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_prefill_hs64<false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Prefill, 64, true, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_prefill_hs64<true>(const Params&);

namespace small_prefill {

using BaseTraits = Flash_fwd_kernel_traits<
    512, 16, 64, 16, false, false, cutlass::bfloat16_t, 512,
    true, false, 1, 1, 64, 2, 4, false, false,
    Flash_kernel_traits<false, cutlass::bfloat16_t>>;

using H8BaseTraits = Flash_fwd_kernel_traits<
    512, 16, 32, 8, false, false, cutlass::bfloat16_t, 512,
    true, false, 1, 1, 32, 2, 2, false, false,
    Flash_kernel_traits<false, cutlass::bfloat16_t>>;

using H32N64SplitDBaseTraits = Flash_fwd_kernel_traits<
    512, 32, 64, 8, false, false, cutlass::bfloat16_t, 512,
    true, false, 2, 1, 64, 2, 4, false, false,
    Flash_kernel_traits<false, cutlass::bfloat16_t>>;

// N64 needs 64 independent gather rows: eight threads per row, 512 total.
// Keep four QK warps and use all sixteen warps for the PV columns.
using H8WideM8Traits = Flash_fwd_kernel_traits<
    512, 8, 64, 16, false, false, cutlass::bfloat16_t, 512,
    true, true, 1, 1, 64, 2, 4, false, false,
    Flash_kernel_traits<true, cutlass::bfloat16_t>>;

template<bool Wide>
using V32H8Traits = Flash_fwd_kernel_traits<
    576, 16, Wide ? 64 : 32, Wide ? 16 : 8, false, false, cutlass::bfloat16_t, 512,
    true, false, 1, 1, Wide ? 64 : 32, 2, Wide ? 4 : 2, false, false,
    Flash_kernel_traits<false, cutlass::bfloat16_t>>;

template<typename KT>
constexpr bool vector_q_layout() {
    typename KT::SmemLayoutAtomQ atom{};
    for (int row = 0; row < 8; ++row) {
        for (int dim = 0; dim < 64; dim += 8) {
            const int offset = atom(row, dim);
            if (offset % 8 != 0) return false;
            for (int i = 1; i < 8; ++i) {
                if (int(atom(row, dim + i)) != offset + i) return false;
            }
        }
    }
    return true;
}

template<typename KT>
constexpr bool unique_stat_rows() {
    int count[KT::kBlockM]{};
    constexpr int atom_m = KT::USE_MMA_M8 ? 8 : 16;
    constexpr int atom_k_m = KT::USE_MMA_M8 ? 1 : 2;
    constexpr int rows_per_lane = atom_k_m * KT::kBlockM / (atom_m * KT::AtomLayoutQ);
    for (int warp = 0; warp < KT::AtomLayoutQ; ++warp) {
        for (int lane = 0; lane < 32; lane += 4) {
            for (int mi = 0; mi < rows_per_lane; ++mi) {
                const int row = warp * atom_m + lane / 4
                    + (mi / atom_k_m) * (atom_m * KT::AtomLayoutQ)
                    + (mi % atom_k_m) * 8;
                if (row >= KT::kBlockM) return false;
                ++count[row];
            }
        }
    }
    for (int row = 0; row < KT::kBlockM; ++row) {
        if (count[row] != 1) return false;
    }
    return true;
}

using splitkv::apply_rope;
using splitkv::fp8_pair_from_float;

}

template<bool PerTokenScale>
struct FusedSmallPrefillParams : SparsePrefillParams {
    OutputParams<PerTokenScale> fused;
};

// Expose the geometry of the single-query SM80 H64 launch to the kernel.
template<bool PerTokenScale>
struct FusedH64SingleQueryPrefillParams : FusedSmallPrefillParams<PerTokenScale> {
    static constexpr int h_q = 64;
    static constexpr int topk = 640;
    static constexpr int stride_indices_s_q = 0;
    static constexpr int32_t* topk_length = nullptr;
};

// The D576 H8 direct-output route has one head tile and fixed TopK.
struct FusedV32H8FixedTopKPrefillParams : FusedSmallPrefillParams<true> {
    static constexpr int h_q = 8;
    static constexpr int topk = 640;
    static constexpr int32_t* topk_length = nullptr;
};
static_assert(sizeof(FusedV32H8FixedTopKPrefillParams) == sizeof(FusedSmallPrefillParams<true>));

template<typename Base, bool Norm, bool H8, bool Thin, bool SplitHeads,
         bool Channelwise, OutputFormat Format, bool DirectV32 = false, bool SplitQD = false>
struct FusedSmallPrefillCore : Base {
    using PrefillParams = std::conditional_t<SplitHeads,
        FusedH64SingleQueryPrefillParams<Channelwise>, std::conditional_t<DirectV32,
        FusedV32H8FixedTopKPrefillParams, FusedSmallPrefillParams<Channelwise>>>;
    static constexpr bool kFusedSmallPrefill = true;
    static constexpr bool kPerTokenScale = Channelwise;
    static constexpr bool kSplitHeads = SplitHeads;
    static constexpr bool kV32 = Base::kHeadDim == 576;
    static constexpr bool kM32 = Base::kBlockM == 32;
    static constexpr bool kSplitQD = SplitQD;
    static constexpr bool kSplitPvHeads = false;
    static constexpr bool kResidentHeadGroups = false;
    static constexpr bool kOneResidentHeadGroup = false;
    static constexpr bool kNarrowSlotOffsets = false;
    static constexpr bool kRuntimeTopKLength = false;
    static constexpr bool kAssumeAlignedInputs = false;
    static constexpr bool kPublishFusedOutputValidity = DirectV32 && ACOMPUTE_VERSION >= 10500;
    static constexpr size_t kKVBankBytes = Base::kSmemKVSize / 2;
    static constexpr size_t kStdSmemEnd = Base::kSmemSize
        + (kSplitQD ? kKVBankBytes + Base::kSmemPSize : 0)
        + (kSplitQD ? 3 : 2) * Base::kBlockN * sizeof(bool);
    static constexpr size_t kScratchOffset = (kStdSmemEnd + 15) / 16 * 16;
    static constexpr int kQParts = Base::kHeadDim / 16;
    static constexpr size_t kScratchBytes = (H8 ? 8 * 8 + Base::kBlockM : Base::kBlockM * (kQParts + 1)) * sizeof(float);
    static constexpr size_t kSplitQDScoresBytes = kSplitQD ? Base::kBlockM * Base::kBlockN * sizeof(float) : 0;
    static constexpr size_t kFinalOScaleOffset = kScratchOffset + Base::kBlockM * sizeof(bool)
        + (Base::kBlockM / 8) * Base::kNWarps * sizeof(float);
    static constexpr size_t kStageBytes = Base::kBlockM * Base::kHeadDimV * sizeof(float);
    static constexpr size_t kSmemBeforeSlotCache = std::max(
        kScratchOffset + std::max(H8 && !Norm ? Base::kBlockM * sizeof(bool) : kScratchBytes,
                                  kSplitQDScoresBytes), kStageBytes);
    static constexpr int kPairedTopK = 640;
    static constexpr size_t kSlotCacheOffset = kSmemBeforeSlotCache;
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int64_t);
    static constexpr size_t kSlotMaskEnd = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
    static constexpr size_t kSecondScoreOffset = (kSlotMaskEnd + 15) / 16 * 16;
    static constexpr size_t kStagedRoPEOffset = kSecondScoreOffset + kSplitQDScoresBytes;
    static constexpr size_t kSmallSmemBytes = kSplitQD
        ? kStagedRoPEOffset + 64 * sizeof(float) : kSmemBeforeSlotCache;

    static_assert(!Thin || (H8 && !Norm));
    static_assert(!SplitHeads || (Thin && !kPerTokenScale));
    static_assert(kM32 || Base::kBlockM == (Thin ? 8 : 16));
    static_assert(!kM32 || (!Norm && !H8 && !Thin && !SplitHeads && !kV32 &&
                  Channelwise && Format == OutputFormat::FP8 && Base::kBlockN == 64));
    static_assert(!kSplitQD || (kM32 && kKVBankBytes == 64 * 1024
        && Base::kSmemQSize % 1024 == 0));
    static_assert(!kSplitQD || kPairedTopK * sizeof(int32_t) <= kKVBankBytes);
    static_assert(!kSplitQD || (kSlotCacheOffset % 16 == 0 && kStagedRoPEOffset % 16 == 0));
    static_assert(!kSplitQD || (kFinalOScaleOffset % alignof(float) == 0 &&
        kFinalOScaleOffset + Base::kBlockM * sizeof(float) <= kScratchOffset + kSplitQDScoresBytes));
    static_assert(Base::kBlockN == 32 || Base::kBlockN == 64);
    static_assert(Base::kNThreads == (Base::kBlockN == 32 || kM32 ? 256 : 512));
    static_assert(!kV32 || (H8 && !Norm && !Thin && !SplitHeads && Channelwise));
    static_assert(!DirectV32 || (kV32 && Base::kBlockN == 32
                  && Base::kSmemQSize >= Base::kNWarps * sizeof(float) + 8 * sizeof(bool)));
    static_assert(!Base::Is_Q_in_regs && !Base::Share_Q_K_smem && !Base::QKV_FP8);
    static_assert(Base::AtomLayoutQ == (kSplitQD ? 2 : 1) && Base::AtomLayoutP == 1
                  && Base::kNWarps0 == (Base::kBlockN == 32 ? 2 : 4));
    static_assert((Base::kHeadDim == 512 || kV32) && Base::kHeadDimV == 512);
    static_assert(std::is_same_v<typename Base::SmemLayoutQ,
        decltype(cute::tile_to_shape(typename Base::SmemLayoutAtomQ{},
            cute::Shape<cute::Int<Base::kBlockM>, cute::Int<Base::kHeadDim>>{}))>);
    static_assert(small_prefill::vector_q_layout<Base>());
    static_assert(small_prefill::unique_stat_rows<Base>());
    static_assert(cute::cosize(typename Base::SmemLayoutO{}) * sizeof(float) == kStageBytes);
    static_assert(kV32 || kM32 || ((Thin || kStdSmemEnd == (H8 ? 83584 : 150720)) &&
                  kScratchOffset == kStdSmemEnd));
    static_assert(!kM32 || (kStageBytes == 64 * 1024 && kScratchOffset == kStdSmemEnd));
    static_assert(kM32 || kStageBytes == (Thin ? 16 : 32) * 1024);
    static_assert(kStageBytes <= Base::kSmemQSize + Base::kSmemKVSize / 2);
    static_assert(kScratchOffset >= kStageBytes
                  && (kV32 || kM32 || Thin || kSmallSmemBytes == (H8 ? (Norm ? 83904 : 83600) : 152832)));
    // Thin has 256 Q chunks and 512 threads; the upper half is idle only
    // during Q loading and joins every subsequent CTA barrier.
    static_assert(kV32 || Base::kBlockM * kQParts % Base::kNThreads == 0
                  || (Thin && Base::kBlockM * kQParts < Base::kNThreads));
    static_assert(!Thin || (Base::kNThreads / 8 == Base::kBlockN
                          && Base::kNWarps == 16 && Base::kNWarps0 == 4));
    static_assert(!Thin || (kStdSmemEnd == 140960 && kScratchOffset == 140960
                          && kSmallSmemBytes == 140968));
    static_assert(kSmallSmemBytes <= 256 * 1024);

#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    template<typename TensorQ>
    static __forceinline__ __device__ void stage_splitd_q(
        TensorQ& q, const typename Base::InputT* query, int heads, int m_block, int tidx) {
        static_assert(kSplitQD && !Norm && Base::kBlockM == 32 && Base::kHeadDim == 512);
        const int warp = tidx / 32;
        const int lane = tidx % 32;
        const int row = (warp & 1) * 16 + lane / 2;
        const int head = m_block * Base::kBlockM + row;
        const int chunk = (warp >> 1) * 16 + (lane & 1) * 8;
        auto* dst = cute::raw_pointer_cast(q.data());
        #pragma unroll
        for (int cube = 0; cube < Base::kHeadDim / 64; ++cube) {
            const int dim = cube * 64 + chunk;
            const int src = (dim / 16) * heads * 16 + head * 16 + dim % 16;
            const int offset = cute::Swizzle<Base::kSwizzle, 3, 3>{}(q.layout()(row, dim));
            __ppu_pipeline_memcpy_async_zfill(dst + offset, query + src, 16, 0, 1);
        }
    }

    template<typename TensorQ>
    static __forceinline__ __device__ void rotate_staged_splitd_q(
        TensorQ& q, const float* rope, int tidx) {
        using Element = typename Base::InputT;
        const int warp = tidx / 32;
        const int lane = tidx % 32;
        const int row = (warp & 1) * 16 + lane / 2;
        const int chunk = (warp >> 1) * 16 + (lane & 1) * 8;
        const int offset = cute::Swizzle<Base::kSwizzle, 3, 3>{}(
            q.layout()(row, Base::kHeadDim - 64 + chunk));
        auto* dst = reinterpret_cast<uint4*>(cute::raw_pointer_cast(q.data()) + offset);
        const uint4 raw = *dst;
        const auto* elements = reinterpret_cast<const Element*>(&raw);
        alignas(16) Element packed[8];
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const int pair = (chunk + j) / 2;
            const float2 x = small_prefill::apply_rope(
                float2{float(elements[j]), float(elements[j + 1])}, rope[pair], rope[32 + pair]);
            packed[j] = Element(x.x);
            packed[j + 1] = Element(x.y);
        }
        *dst = *reinterpret_cast<const uint4*>(packed);
    }
#endif

    template<typename KT, typename TensorQ>
    static __forceinline__ __device__ void load_fused_q(
        const PrefillParams& params, TensorQ& q, char* smem, int tidx,
        int m_block, int64_t query_idx) {
        const int64_t s_q_idx = SplitHeads ? 0 : query_idx;
        using Element = typename KT::InputT;
        float* partials = reinterpret_cast<float*>(smem + kScratchOffset);
        float* norm = partials + (H8 ? 8 * 8 : KT::kBlockM * kQParts);
        #pragma unroll
        for (int item = tidx; item < (H8 ? 8 : KT::kBlockM) * kQParts; item += KT::kNThreads) {
            const int row = H8 ? item % 8 : item % KT::kBlockM;
            const int part = H8 ? item / 8 : item / KT::kBlockM;
            const int head = m_block * KT::kBlockM + row;
            const int dim_begin = part * 16;
            const auto* src = static_cast<const Element*>(params.q)
                + s_q_idx * params.stride_q_s_q;
            auto* dst = reinterpret_cast<Element*>(cute::raw_pointer_cast(q.data()));
            const bool aligned = (reinterpret_cast<uintptr_t>(src) & 15) == 0;
            float sum = 0.0f;
            #pragma unroll 1
            for (int i = 0; i < 16; i += 8) {
                const int dim = dim_begin + i;
                uint4 raw{};
                if (H8 || head < params.h_q) {
                    const int offset = (dim / 16) * ((H8 && !SplitHeads ? 8 : params.h_q) * 16) + head * 16 + dim % 16;
                    if (aligned) {
                        raw = __ldg(reinterpret_cast<const uint4*>(src + offset));
                    } else {
                        auto* elements = reinterpret_cast<Element*>(&raw);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) elements[j] = src[offset + j];
                    }
                }
                const auto* elements = reinterpret_cast<const Element*>(&raw);
                if constexpr (Norm) {
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        sum = fmaf(float(elements[j]), float(elements[j]), sum);
                        sum = fmaf(float(elements[j + 1]), float(elements[j + 1]), sum);
                    }
                }
                const int offset = ACOMPUTE_VERSION == 10000
                    ? splitkv::native_offset<KT::kBlockM>(row, dim)
                    : cute::Swizzle<KT::kSwizzle, 3, 3>{}(q.layout()(row, dim));
                constexpr int rope_start = KT::kHeadDim - 64;
                if (dim < rope_start || (!H8 && head >= params.h_q)) {
                    *reinterpret_cast<uint4*>(dst + offset) = raw;
                } else {
                    const int position = __ldg(params.fused.token_positions + s_q_idx);
                    const float* rope = params.fused.cos_sin_cache + int64_t(position) * 64;
                    alignas(16) Element packed[8];
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        const int pair = (dim + j - rope_start) / 2;
                        const float2 x = small_prefill::apply_rope(float2{float(elements[j]), float(elements[j + 1])},
                            __ldg(rope + pair), __ldg(rope + 32 + pair));
                        packed[j] = Element(x.x);
                        packed[j + 1] = Element(x.y);
                    }
                    *reinterpret_cast<uint4*>(dst + offset) = *reinterpret_cast<const uint4*>(packed);
                }
                if constexpr (H8 && !Thin) {
                    const int dummy_offset = ACOMPUTE_VERSION == 10000
                        ? splitkv::native_offset<KT::kBlockM>(row + 8, dim)
                        : cute::Swizzle<KT::kSwizzle, 3, 3>{}(q.layout()(row + 8, dim));
                    *reinterpret_cast<uint4*>(dst + dummy_offset) = uint4{};
                }
            }
            if constexpr (Norm) {
                if constexpr (H8) {
                    // The warp holds four consecutive parts for each of eight heads.
                    const float pair = sum + __shfl_down_sync(0xffffffff, sum, 8);
                    const float group = pair + __shfl_down_sync(0xffffffff, pair, 16);
                    if (tidx % 32 < 8) partials[(tidx / 32) * 8 + row] = group;
                } else {
                    partials[row * kQParts + part] = sum;
                }
            }
        }
        if constexpr (Norm) {
            __syncthreads();
            if constexpr (H8) {
                if (tidx < 8) {
                    const float* groups = partials + tidx;
                    const float sqr = ((groups[0] + groups[8]) + (groups[16] + groups[24]))
                        + ((groups[32] + groups[40]) + (groups[48] + groups[56]));
                    norm[tidx] = rsqrtf(sqr / 512.0f + params.fused.rms_norm_eps);
                    norm[tidx + 8] = 1.0f;
                }
                // The first QK barrier publishes these factors before scale_scores.
            } else {
                if (tidx < KT::kBlockM) {
                    const float* row_partials = partials + tidx * kQParts;
                    const float s0 = (row_partials[0] + row_partials[1]) + (row_partials[2] + row_partials[3]);
                    const float s1 = (row_partials[4] + row_partials[5]) + (row_partials[6] + row_partials[7]);
                    const float s2 = (row_partials[8] + row_partials[9]) + (row_partials[10] + row_partials[11]);
                    const float s3 = (row_partials[12] + row_partials[13]) + (row_partials[14] + row_partials[15]);
                    const float s4 = (row_partials[16] + row_partials[17]) + (row_partials[18] + row_partials[19]);
                    const float s5 = (row_partials[20] + row_partials[21]) + (row_partials[22] + row_partials[23]);
                    const float s6 = (row_partials[24] + row_partials[25]) + (row_partials[26] + row_partials[27]);
                    const float s7 = (row_partials[28] + row_partials[29]) + (row_partials[30] + row_partials[31]);
                    const float sqr = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                    norm[tidx] = m_block * KT::kBlockM + tidx < params.h_q
                        ? rsqrtf(sqr / 512.0f + params.fused.rms_norm_eps) : 1.0f;
                }
                __syncthreads();
            }
        }
        // The first QK tile synchronizes Q before reading it.
    }

    template<typename KT, typename AccS, typename ThrMma>
    static __forceinline__ __device__ void scale_scores(AccS& acc_s, ThrMma& thr_mma_s, char* smem) {
        if constexpr (Norm) {
            const float* norm = reinterpret_cast<const float*>(smem + kScratchOffset) + (H8 ? 8 * 8 : KT::kBlockM * kQParts);
            auto identity = cute::make_identity_tensor(cute::Shape<cute::Int<KT::kBlockM>, cute::Int<KT::kBlockN>>{});
            auto coords = thr_mma_s.partition_C(identity);
            static_assert(decltype(cute::size(coords))::value == decltype(cute::size(acc_s))::value);
            #pragma unroll
            for (int i = 0; i < cute::size(acc_s); ++i) acc_s(i) *= norm[cute::get<0>(coords(i))];
        }
    }

    // The final QK barrier publishes validity after the last Q read.
    template<typename Softmax>
    static __forceinline__ __device__ void publish_fused_output_validity(
        const Softmax& softmax, char* smem, int tidx) {
        if (tidx < 32 && tidx % 4 == 0) {
            auto* valid = reinterpret_cast<bool*>(smem + Base::kNWarps * sizeof(float));
            valid[tidx / 4] = (__float_as_uint(softmax.lse(0)) & 0x7f800000u) != 0x7f800000u;
        }
    }

    template<typename KT, bool SeparatePvRole = false, bool InlineRowNorm = false,
             int FixedHeads = 0, typename AccO, typename AfterAmax = std::nullptr_t>
    static __forceinline__ __device__ void store_splitd_register_output(
        const PrefillParams& params, AccO& acc_o, char* smem, int tidx, int m_block,
        int64_t s_q_idx, bool use_staged_rope = false, int pv_head_repeat = 0,
        AfterAmax after_amax = nullptr, const float* staged_rope = nullptr) {
        using namespace cute;
        const auto& p = params.fused;
        constexpr auto format = Format;
        const auto* valid = reinterpret_cast<const bool*>(smem + KT::kScratchOffset);
        const int warp = tidx / 32;
        using Mma = typename KT::TiledMma;
        using NativeCLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2, _2>>,
            Stride<Stride<_32, _1>, Stride<_16, _8, _128>>>;
        using NativeMma = TiledMMA<typename Mma::Atom,
            Layout<Shape<_1, _8, _1>>, Tile<_16, _128, _16>>;
        static_assert(std::is_same_v<typename Mma::LayoutC_TV, NativeCLayout>);
        static_assert(std::is_same_v<Mma, NativeMma>);
        CUTE_STATIC_ASSERT_V(size<0>(acc_o) == _8{});
        constexpr bool kSplitPvHeads = KT::kSplitPvHeads;
        CUTE_STATIC_ASSERT_V(size<1>(acc_o) == Int<kSplitPvHeads ? 1 : 2>{});
        CUTE_STATIC_ASSERT_V(size<2>(acc_o) == _4{});
        constexpr int kGroups = kSplitPvHeads ? 2 : KT::kBlockM / 8;
        const int first_row = kSplitPvHeads ? pv_head_repeat * 16 : 0;
        const int first_group = m_block * (KT::kBlockM / 8) + first_row / 8;
        static_assert(KT::kBlockM == 32 && KT::kNWarps == 8);
        static_assert(KT::kBlockM * sizeof(bool) % alignof(float) == 0);
        static_assert(KT::kBlockM * sizeof(bool) + kGroups * KT::kNWarps * sizeof(float)
                      <= kSplitQDScoresBytes);
        // Retire the score exchange. Row validity stays at the start of its scratch.
        auto* partials = reinterpret_cast<float*>(smem + KT::kScratchOffset + KT::kBlockM * sizeof(bool));
        const int lane = tidx % 32;
        const int row_in_group = lane / 4;
        alignas(float4) float norm[kGroups]{};
        constexpr bool kNormalizeThenMask = [] {
            if constexpr (!InlineRowNorm) return false;
            if constexpr (kSplitPvHeads) return true;
            return KT::kOneResidentHeadGroup;
        }();
        bool all_rows_live;
        if constexpr (InlineRowNorm && kSplitPvHeads) {
            static_assert(kGroups == 2 && KT::kFinalOScaleOffset % alignof(float4) == 0);
            const auto* packets = reinterpret_cast<const float*>(smem + KT::kFinalOScaleOffset);
            const uint32_t address = cute::cast_smem_ptr_to_uint(packets + 4 * row_in_group + 2 * pv_head_repeat);
            cutlass::arch::shared_load<8>(norm, address);
        } else if constexpr (InlineRowNorm) {
            static_assert(kGroups == 4 && KT::kFinalOScaleOffset % alignof(float4) == 0);
            const auto* packets = reinterpret_cast<const float4*>(smem + KT::kFinalOScaleOffset);
            const uint32_t address = cute::cast_smem_ptr_to_uint(packets + row_in_group);
            cutlass::arch::shared_load<16>(norm, address);
            if constexpr (!kNormalizeThenMask) {
                const bool quad_live = __float_as_uint(norm[0]) != 0xbf800000u
                    && __float_as_uint(norm[1]) != 0xbf800000u
                    && __float_as_uint(norm[2]) != 0xbf800000u
                    && __float_as_uint(norm[3]) != 0xbf800000u;
                all_rows_live = __all_sync(0xffffffffu, quad_live);
            }
        } else if constexpr (kSplitPvHeads) {
            all_rows_live = __all_sync(0xffffffffu, lane >= 16 || valid[first_row + lane]);
            const auto* scales = reinterpret_cast<const float*>(smem + KT::kFinalOScaleOffset);
            norm[0] = scales[first_row + 2 * row_in_group];
            norm[1] = scales[first_row + 2 * row_in_group + 1];
        } else {
            all_rows_live = __ballot_sync(0xffffffffu, valid[lane]) == 0xffffffffu;
        }
        const int pair_in_atom = lane % 4;
        const bool has_rope = warp >= 4;
        float2 cos_pair{}, neg_sin_pair{};
        if (has_rope) {
            const int pair = (warp - 4) * 8 + pair_in_atom;
            if (use_staged_rope) {
                const auto* rope = staged_rope ? staged_rope
                    : reinterpret_cast<const float*>(smem + KT::kStagedRoPEOffset);
                cos_pair = {rope[pair], rope[pair + 4]};
                neg_sin_pair = {-rope[32 + pair], -rope[36 + pair]};
            } else {
                const int position = __ldg(p.token_positions + s_q_idx);
                const float* rope = p.cos_sin_cache + int64_t(position) * 64;
                cos_pair = {__ldg(rope + pair), __ldg(rope + pair + 4)};
                neg_sin_pair = {-__ldg(rope + 32 + pair), -__ldg(rope + 36 + pair)};
            }
        }

#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        constexpr bool kBatchWarpMax = KT::kNarrowSlotOffsets;
#else
        constexpr bool kBatchWarpMax = false;
#endif
        float group_amax[kGroups];
        const auto prepare_output = [&](auto all_live) {
            constexpr bool kAllRowsLive = decltype(all_live)::value;
            // An MMA accumulator has two row groups, each with a low/high pair.
            for_each(make_seq<kGroups>{}, [&](auto group) {
                constexpr int g = decltype(group)::value;
                constexpr int m = g / 2;
                constexpr int i = (g % 2) * 2;
                const bool live = kAllRowsLive || (InlineRowNorm
                    ? __float_as_uint(norm[g]) != 0xbf800000u
                    : valid[first_row + g * 8 + row_in_group]);
                float amax_low0 = 1e-4f, amax_low1 = 0.0f;
                float amax_high0 = 0.0f, amax_high1 = 0.0f;
                for_each(make_seq<4>{}, [&](auto n) {
                    const bool compute = kNormalizeThenMask || live;
                    float2 low = compute ? float2{acc_o(i, m, n), acc_o(i + 1, m, n)}
                                         : float2{0.0f, 0.0f};
                    float2 high = compute ? float2{acc_o(i + 4, m, n), acc_o(i + 5, m, n)}
                                          : float2{0.0f, 0.0f};
                    if constexpr (InlineRowNorm || kSplitPvHeads) {
                        if (compute) {
                            low = {__fmul_rn(low.x, norm[g]), __fmul_rn(low.y, norm[g])};
                            high = {__fmul_rn(high.x, norm[g]), __fmul_rn(high.y, norm[g])};
                        }
                    }
                    if constexpr (decltype(n)::value == 3) {
                        if (has_rope && compute) {
                            low = small_prefill::apply_rope(low, cos_pair.x, neg_sin_pair.x);
                            high = small_prefill::apply_rope(high, cos_pair.y, neg_sin_pair.y);
                        }
                    }
                    if constexpr (kNormalizeThenMask) {
                        // A masked accumulator may be NaN. Select positive zero
                        // before either the scale reduction or FP8 conversion.
                        low = live ? low : float2{0.0f, 0.0f};
                        high = live ? high : float2{0.0f, 0.0f};
                    }
                    acc_o(i, m, n) = low.x;
                    acc_o(i + 1, m, n) = low.y;
                    acc_o(i + 4, m, n) = high.x;
                    acc_o(i + 5, m, n) = high.y;
                    amax_low0 = fmaxf(amax_low0, fabsf(low.x));
                    amax_low1 = fmaxf(amax_low1, fabsf(low.y));
                    amax_high0 = fmaxf(amax_high0, fabsf(high.x));
                    amax_high1 = fmaxf(amax_high1, fabsf(high.y));
                });
                const float amax = fmaxf(fmaxf(amax_low0, amax_low1), fmaxf(amax_high0, amax_high1));
                if constexpr (kBatchWarpMax) {
                    group_amax[g] = amax;
                } else {
                    const float warp_max = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(amax)));
                    if (lane == 0) partials[g * KT::kNWarps + warp] = warp_max;
                }
            });
        };
        if constexpr (kNormalizeThenMask) {
            prepare_output(_0{});
        } else if (all_rows_live) {
            prepare_output(_1{});
        } else {
            prepare_output(_0{});
        }
        if constexpr (kBatchWarpMax) {
            // Reduce all groups with full warps, then publish from one lane per warp.
            for_each(make_seq<kGroups>{}, [&](auto group) {
                constexpr int g = decltype(group)::value;
                group_amax[g] = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(group_amax[g])));
            });
            if (lane == 0) {
                for_each(make_seq<kGroups>{}, [&](auto group) {
                    constexpr int g = decltype(group)::value;
                    partials[g * KT::kNWarps + warp] = group_amax[g];
                });
            }
        }
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
        if constexpr (SeparatePvRole) {
            __ppu_wait_tsmcnt(0);
            __ppu_barrier_sync(flash::SparsePrefillQkPvBarriers::kPvOnly, KT::kNThreads, 15u);
        } else if constexpr (KT::kResidentHeadGroups) {
            __ppu_wait_tsmcnt(0);
            if constexpr (KT::kPairedTopK == 128) {
                // Both groups have retired the current panels. Publish the
                // next Q and raw slots together with the current amax.
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                __syncthreads();
                if constexpr (!std::is_same_v<AfterAmax, std::nullptr_t>) after_amax();
            } else {
                __ppu_barrier_sync(m_block == 0 ? 13 : 15, KT::kNThreads, 15u);
            }
        } else
#endif
        {
            __syncthreads();
        }

        float amax = partials[lane % (kGroups * KT::kNWarps)];
        #pragma unroll
        for (int delta = KT::kNWarps / 2; delta > 0; delta /= 2)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta, KT::kNWarps));
        const float scale = output::quant_scale(amax, format);
        float inverse;
        constexpr bool kDirectFp8Inverse = KT::kResidentHeadGroups && format == OutputFormat::FP8
            && (KT::kPairedTopK == 128 || (KT::kPairedTopK == 640 && InlineRowNorm));
        if constexpr (kDirectFp8Inverse)
            inverse = 448.0f / amax;
        else
            inverse = 1.0f / scale;
        if (warp == 0 && lane < kGroups * KT::kNWarps && lane % KT::kNWarps == 0) {
            const int global_group = first_group + lane / KT::kNWarps;
            reinterpret_cast<float*>(p.out_sf)[s_q_idx * p.stride_out_sf_token
                + int64_t(global_group) * p.stride_out_sf_group] = scale;
        }

        for_each(make_seq<kGroups>{}, [&](auto group) {
            constexpr int g = decltype(group)::value;
            constexpr int m = g / 2;
            constexpr int i = (g % 2) * 2;
            const float group_inverse = __shfl_sync(0xffffffff, inverse, g * KT::kNWarps);
            const int num_heads = FixedHeads == 0 ? params.h_q : FixedHeads;
            const int64_t group_offset = s_q_idx * num_heads * 512
                + (first_group + g) * 4096 + row_in_group * 32;
            if constexpr (kSplitPvHeads && InlineRowNorm && FixedHeads == 64
                          && (KT::kPairedTopK == 128 || KT::kPairedTopK == 512)) {
                uint32_t packed[4];
                for_each(make_seq<4>{}, [&](auto n) {
                    const uint16_t low = small_prefill::fp8_pair_from_float(
                        acc_o(i, m, n) * group_inverse, acc_o(i + 1, m, n) * group_inverse);
                    const uint16_t high = small_prefill::fp8_pair_from_float(
                        acc_o(i + 4, m, n) * group_inverse, acc_o(i + 5, m, n) * group_inverse);
                    packed[decltype(n)::value] = uint32_t(low) | (uint32_t(high) << 16);
                });

                // Exchange the four lane pairs within one row. Each lane
                // writes one contiguous 16-byte segment in its own N tile.
                const bool bit0 = (pair_in_atom & 1) != 0;
                const bool bit1 = (pair_in_atom & 2) != 0;
                const uint32_t x0 = __shfl_xor_sync(0xffffffff,
                    bit0 ? packed[0] : packed[1], 1, 4);
                const uint32_t x1 = __shfl_xor_sync(0xffffffff,
                    bit0 ? packed[2] : packed[3], 1, 4);
                const uint32_t a0 = bit0 ? x0 : packed[0];
                const uint32_t a1 = bit0 ? packed[1] : x0;
                const uint32_t a2 = bit0 ? x1 : packed[2];
                const uint32_t a3 = bit0 ? packed[3] : x1;
                const uint32_t y0 = __shfl_xor_sync(0xffffffff, bit1 ? a0 : a2, 2, 4);
                const uint32_t y1 = __shfl_xor_sync(0xffffffff, bit1 ? a1 : a3, 2, 4);
                const uint32_t p0 = bit1 ? y0 : a0;
                const uint32_t p1 = bit1 ? y1 : a1;
                const uint32_t p2 = bit1 ? a2 : y0;
                const uint32_t p3 = bit1 ? a3 : y1;

                const int col = warp * 16 + pair_in_atom * 128;
                const int offset = (col / 32) * 256 + col % 32;
                auto* dst = reinterpret_cast<uint4*>(p.out_fp8 + group_offset + offset);
                *dst = {(p0 & 0xffffu) | (p1 << 16), (p2 & 0xffffu) | (p3 << 16),
                        (p0 >> 16) | (p1 & 0xffff0000u), (p2 >> 16) | (p3 & 0xffff0000u)};
            } else {
                for_each(make_seq<4>{}, [&](auto n) {
                    const int col = warp * 16 + decltype(n)::value * 128;
                    const int offset = (col / 32) * 256 + col % 32 + pair_in_atom * 2;
                    auto* dst = reinterpret_cast<uint16_t*>(p.out_fp8 + group_offset + offset);
                    dst[0] = small_prefill::fp8_pair_from_float(
                        acc_o(i, m, n) * group_inverse, acc_o(i + 1, m, n) * group_inverse);
                    dst[4] = small_prefill::fp8_pair_from_float(
                        acc_o(i + 4, m, n) * group_inverse, acc_o(i + 5, m, n) * group_inverse);
                });
            }
        });
    }

    template<typename KT, typename AccO, typename LSE, typename MLogits>
    static __forceinline__ __device__ void store_fused_output(
        const PrefillParams& params, AccO& acc_o, const LSE& lse, const MLogits& mlogits,
        char* smem, int tidx, int m_block, int64_t query_idx, int topk_length) {
        using namespace cute;
        const int64_t s_q_idx = SplitHeads ? 0 : query_idx;
        const auto& p = params.fused;
        constexpr auto format = Format;
        const bool int8_output = format == OutputFormat::INT8;
        constexpr bool kRegisterOutput = H8 && !Norm && kPerTokenScale
            && (!kV32 || DirectV32) && ACOMPUTE_VERSION >= 10500;
        constexpr bool kPublishedValidity = kPublishFusedOutputValidity;
        bool* valid = reinterpret_cast<bool*>(smem + (kPublishedValidity
            ? KT::kNWarps * sizeof(float) : kScratchOffset));
        constexpr int atom_m = KT::USE_MMA_M8 ? 8 : 16;
        constexpr int atom_k_m = KT::USE_MMA_M8 ? 1 : 2;
        static_assert(decltype(size(lse))::value == atom_k_m * KT::kBlockM / (atom_m * KT::AtomLayoutQ));
        const int warp = tidx / 32;
        const int row_lse_base = warp % KT::AtomLayoutQ * atom_m + (tidx % 32) / 4;
        if (warp < KT::kNWarps0 && warp / KT::AtomLayoutQ == 0 && tidx % 4 == 0) {
            #pragma unroll
            for (int mi = 0; mi < size(lse); ++mi) {
                const int row = row_lse_base + (mi / atom_k_m) * (atom_m * KT::AtomLayoutQ)
                    + (mi % atom_k_m) * 8;
                const int head = m_block * KT::kBlockM + row;
                const bool live = topk_length > 0 && (__float_as_uint(lse(mi)) & 0x7f800000u) != 0x7f800000u;
                if constexpr (!kPublishedValidity) valid[row] = live;
                if constexpr (!kRegisterOutput) {
                    if (head < (H8 && !SplitHeads ? 8 : params.h_q)) {
                        const int64_t index = s_q_idx * params.h_q + head;
                        p.lse[index] = live ? lse(mi) * CUDART_LN2_F : INFINITY;
                        p.max_logits[index] = live ? mlogits(mi) * CUDART_LN2_F : -INFINITY;
                    }
                }
            }
        }
        // A nonempty H8 row drained its final K group in the attention loop.
        // The staging barrier below also publishes the valid-row flags.
        if (!H8 || topk_length == 0) {
            flash::cp_async_wait<0>();
            __syncthreads();
        }

        if constexpr (kSplitQD && ACOMPUTE_VERSION >= 10500) {
            store_splitd_register_output<KT>(params, acc_o, smem, tidx, m_block, s_q_idx);
            return;
        }

        if constexpr (kRegisterOutput) {
            // Adjacent columns stay paired in the native M16 accumulator.
            // Keep the eight live rows in registers through scale reduction,
            // then store FP8 pairs directly without an output staging barrier.
            static_assert(KT::kBlockM == 16 && KT::kHeadDimV == 512
                          && KT::kNThreads == 256 && KT::AtomLayoutP == 1);
            typename KT::TiledMma mma;
            auto coords = mma.get_thread_slice(tidx).partition_C(
                make_identity_tensor(Shape<Int<KT::kBlockM>, Int<KT::kHeadDimV>>{}));
            static_assert(decltype(size(coords))::value == decltype(size(acc_o))::value);
            const float* rope = nullptr;
            if constexpr (!kV32) {
                const int position = __ldg(p.token_positions + s_q_idx);
                rope = p.cos_sin_cache + int64_t(position) * 64;
            }
            if constexpr (!kPublishedValidity) __syncthreads();
            float amax = 1e-4f;
            if constexpr (kV32) {
                // Each group of eight registers has two pairs for the live head.
                const bool live = valid[(tidx % 32) / 4];
                #pragma unroll
                for (int i = 0; i < size(acc_o); i += 8) {
                    #pragma unroll
                    for (int j = 0; j < 8; j += 4) {
                        const float2 values = live ? float2{acc_o(i + j), acc_o(i + j + 1)}
                                                  : float2{0.0f, 0.0f};
                        acc_o(i + j) = values.x;
                        acc_o(i + j + 1) = values.y;
                        amax = fmaxf(amax, fmaxf(fabsf(values.x), fabsf(values.y)));
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < size(acc_o); i += 2) {
                    const int row = get<0>(coords(i));
                    const int col = get<1>(coords(i));
                    if (row < 8) {
                        float2 values = valid[row] ? float2{acc_o(i), acc_o(i + 1)}
                                                  : float2{0.0f, 0.0f};
                        if (col >= 448) {
                            const int pair = (col - 448) / 2;
                            values = small_prefill::apply_rope(values,
                                __ldg(rope + pair), -__ldg(rope + 32 + pair));
                        }
                        acc_o(i) = values.x;
                        acc_o(i + 1) = values.y;
                        amax = fmaxf(amax, fmaxf(fabsf(values.x), fabsf(values.y)));
                    }
                }
            }
            amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(amax)));
            auto* partials = reinterpret_cast<float*>(smem + (kV32 ? 0 : 4096));
            if (tidx % 32 == 0) partials[tidx / 32] = amax;
            __syncthreads();
            float inverse = 0.0f;
            if constexpr (kV32) {
                const int lane = tidx % 32;
                const float partial = lane < KT::kNWarps ? partials[lane] : 1e-4f;
                amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(partial)));
                const float scale = amax / 448.0f;
                inverse = 1.0f / scale;
                if (tidx == 0)
                    reinterpret_cast<float*>(p.out_sf)[s_q_idx * p.stride_out_sf_token] = scale;
            } else if (tidx % 32 == 0) {
                #pragma unroll
                for (int warp = 0; warp < KT::kNThreads / 32; ++warp)
                    amax = fmaxf(amax, partials[warp]);
                const float scale = amax / 448.0f;
                inverse = 1.0f / scale;
                if (tidx == 0)
                    reinterpret_cast<float*>(p.out_sf)[s_q_idx * p.stride_out_sf_token] = scale;
            }
            if constexpr (!kV32) inverse = __shfl_sync(0xffffffff, inverse, 0);
#if defined(__HGGC_ARCH__) && ACOMPUTE_VERSION >= 10500
            using Mma = typename KT::TiledMma;
            using NativeCLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2, _2>>,
                Stride<Stride<_32, _1>, Stride<_16, _8, _128>>>;
            static_assert(std::is_same_v<typename Mma::LayoutC_TV, NativeCLayout>);
            using NativeMma = TiledMMA<typename Mma::Atom,
                Layout<Shape<_1, _8, _1>>, Tile<_16, _128, _16>>;
            static_assert(std::is_same_v<Mma, NativeMma>);
#endif
            static_assert(decltype(size(acc_o))::value == 32);
            #pragma unroll
            for (int i = 0; i < size(acc_o); i += 8) {
                const uint32_t low = small_prefill::fp8_pair_from_float(
                    acc_o(i) * inverse, acc_o(i + 1) * inverse);
                const uint32_t high = small_prefill::fp8_pair_from_float(
                    acc_o(i + 4) * inverse, acc_o(i + 5) * inverse);
                const uint32_t low_word = low | (__shfl_xor_sync(0xffffffff, low, 1) << 16);
                const uint32_t high_word = high | (__shfl_xor_sync(0xffffffff, high, 1) << 16);
                const uint4 packed{low_word, __shfl_xor_sync(0xffffffff, low_word, 2),
                    high_word, __shfl_xor_sync(0xffffffff, high_word, 2)};
                if (tidx % 4 == 0) {
                    const int row = get<0>(coords(i));
                    const int col = get<1>(coords(i));
                    const int offset = (col / 32) * (8 * 32) + row * 32 + col % 32;
                    *reinterpret_cast<uint4*>(p.out_fp8 + s_q_idx * 4096 + offset) = packed;
                }
            }
            // Publish independent global statistics after every CTA barrier.
            if (warp < KT::kNWarps0 && warp / KT::AtomLayoutQ == 0 && tidx % 4 == 0) {
                #pragma unroll
                for (int mi = 0; mi < size(lse); ++mi) {
                    const int row = row_lse_base + (mi / atom_k_m) * (atom_m * KT::AtomLayoutQ)
                        + (mi % atom_k_m) * 8;
                    if (row < 8) {
                        const int64_t index = s_q_idx * params.h_q + row;
                        p.lse[index] = valid[row] ? lse(mi) * CUDART_LN2_F : INFINITY;
                        p.max_logits[index] = valid[row] ? mlogits(mi) * CUDART_LN2_F : -INFINITY;
                    }
                }
            }
            return;
        }

        Tensor staged = make_tensor(make_smem_ptr(reinterpret_cast<float*>(smem)), typename KT::SmemLayoutO{});
        typename KT::TiledMma mma;
        auto copy_c = make_tiled_copy_C(typename KT::SmemCopyAtomOaccum{}, mma);
        auto copy_thr = copy_c.get_thread_slice(tidx);
        Tensor src = copy_thr.retile_S(acc_o);
        Tensor dst = copy_thr.partition_D(staged);
        cute::copy(copy_c, src, dst);
        __syncthreads();

        if constexpr (kPerTokenScale) {
            splitkv::store_per_token_output<KT, H8 && KT::kNThreads == 256, Norm>(
                p, s_q_idx, m_block * KT::kBlockM, smem, staged, acc_o, valid);
            return;
        }
        const int position = __ldg(p.token_positions + s_q_idx);
        const float* rope = p.cos_sin_cache + int64_t(position) * 64;
        if constexpr (H8) {
            // Each four-lane group owns one head's 32-channel quantization block.
            const int lane = tidx % 4;
            const int row = (tidx / 4) % 8;
            #pragma unroll
            for (int tile = tidx / 32; tile < 16; tile += KT::kNThreads / 32) {
                const int col = tile * 32 + lane * 8;
                alignas(16) float values[8]{};
                if (valid[row]) {
                    *reinterpret_cast<float4*>(values) = *reinterpret_cast<const float4*>(&staged(row, col));
                    *reinterpret_cast<float4*>(values + 4) = *reinterpret_cast<const float4*>(&staged(row, col + 4));
                }
                if (tile >= 14) {
                    #pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        const int pair = (col - 448 + i) / 2;
                        const float2 rotated = small_prefill::apply_rope(float2{values[i], values[i + 1]},
                            __ldg(rope + pair), -__ldg(rope + 32 + pair));
                        values[i] = rotated.x;
                        values[i + 1] = rotated.y;
                    }
                }
                const int64_t group = SplitHeads ? m_block : 0;
                const int64_t out_offset = s_q_idx * ((SplitHeads ? params.h_q : 8) * 512)
                    + group * (8 * 512) + tile * (8 * 32) + row * 32 + lane * 8;
                if (format == OutputFormat::BF16) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        output::store_bf16(p.out_fp8, out_offset + i, values[i]);
                    continue;
                }
                float amax = 1e-4f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(values[i]));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
                const float scale = int8_output ? output::quant_scale(amax, format) : amax / 448.0f;
                const int exponent = int((__float_as_uint(scale) - 1u) >> 23) + 1 - 127;
                const float scale_inv = __uint_as_float(uint32_t(127 - exponent) << 23);
                uint2 packed;
                #pragma unroll
                for (int i = 0; i < 8; i += 4) {
#if ACOMPUTE_VERSION == 10000
                    if (int8_output) {
                        uint32_t word = 0;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            word |= uint32_t(output::pack_int8(values[i + j] * scale_inv)) << (8 * j);
                        (i == 0 ? packed.x : packed.y) = word;
                    } else if constexpr (SplitHeads) {
                        uint32_t word = 0;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            word |= uint32_t(sm80_signed_fp8_from_float(values[i + j] * scale_inv)) << (8 * j);
                        }
                        (i == 0 ? packed.x : packed.y) = word;
                    } else
#endif
                    {
                        const uint32_t low = small_prefill::fp8_pair_from_float(values[i] * scale_inv, values[i + 1] * scale_inv);
                        const uint32_t high = small_prefill::fp8_pair_from_float(values[i + 2] * scale_inv, values[i + 3] * scale_inv);
                        (i == 0 ? packed.x : packed.y) = low | (high << 16);
                    }
                }
                *reinterpret_cast<uint2*>(p.out_fp8 + out_offset) = packed;
                const int sf_index = tile * 8 + row;
                auto* sf_word = p.out_sf + s_q_idx + group * p.stride_out_sf_group
                    + int64_t(sf_index / 4) * p.stride_out_sf_word;
                if constexpr (SplitHeads) {
                    // Four consecutive heads occupy a 16-lane group.
                    const uint32_t encoded = uint8_t(exponent + 127);
                    const uint32_t pair = encoded | (__shfl_down_sync(0xffffffff, encoded, 4, 16) << 8);
                    const uint32_t word = pair | (__shfl_down_sync(0xffffffff, pair, 8, 16) << 16);
                    if ((tidx & 15) == 0) *sf_word = word;
                } else if (lane == 0) {
                    reinterpret_cast<uint8_t*>(sf_word)[sf_index % 4] = uint8_t(exponent + 127);
                }
            }
            return;
        }

        #pragma unroll 1
        for (int item = tidx; item < KT::kBlockM * 16; item += KT::kNThreads) {
            const int row = item % KT::kBlockM;
            const int tile = item / KT::kBlockM;
            const int head = m_block * KT::kBlockM + row;
            if (head >= params.h_q) continue;
            alignas(16) float values[32];
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const float4 chunk = valid[row] ? *reinterpret_cast<const float4*>(&staged(row, tile * 32 + i))
                    : float4{0.0f, 0.0f, 0.0f, 0.0f};
                *reinterpret_cast<float4*>(values + i) = chunk;
            }
            if (tile >= 14) {
                #pragma unroll
                for (int i = 0; i < 32; i += 2) {
                    const int pair = (tile - 14) * 16 + i / 2;
                    const float2 rotated = small_prefill::apply_rope(float2{values[i], values[i + 1]},
                        __ldg(rope + pair), -__ldg(rope + 32 + pair));
                    values[i] = rotated.x;
                    values[i + 1] = rotated.y;
                }
            }
            const int group = head / 8;
            const int in_group = head & 7;
            const int64_t out_offset = s_q_idx * params.h_q * 512
                + group * (8 * 512) + tile * (8 * 32) + in_group * 32;
            if (format == OutputFormat::BF16) {
                #pragma unroll
                for (int i = 0; i < 32; ++i)
                    output::store_bf16(p.out_fp8, out_offset + i, values[i]);
                continue;
            }
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(values[i]));
            amax = fmaxf(1e-4f, amax);
            const float scale = int8_output ? output::quant_scale(amax, format) : amax / 448.0f;
            const int exponent = int((__float_as_uint(scale) - 1u) >> 23) + 1 - 127;
            const float scale_inv = __uint_as_float(uint32_t(127 - exponent) << 23);
            alignas(16) uint8_t packed[32];
            auto* pairs = reinterpret_cast<uint16_t*>(packed);
            #pragma unroll
            for (int i = 0; i < 32; i += 2) {
                const float low = values[i] * scale_inv;
                const float high = values[i + 1] * scale_inv;
                pairs[i / 2] = int8_output ? splitkv::pack_output_pair(format, low, high)
                                           : small_prefill::fp8_pair_from_float(low, high);
            }
            auto* out = reinterpret_cast<uint4*>(p.out_fp8 + out_offset);
            const auto* words = reinterpret_cast<const uint4*>(packed);
            out[0] = words[0];
            out[1] = words[1];
            const int sf_index = tile * 8 + in_group;
            auto* sf_word = p.out_sf + s_q_idx + int64_t(group) * p.stride_out_sf_group
                + int64_t(sf_index / 4) * p.stride_out_sf_word;
            reinterpret_cast<uint8_t*>(sf_word)[sf_index % 4] = uint8_t(exponent + 127);
        }
    }
};

template<bool Norm, bool H8, bool Thin, bool SplitHeads, bool Channelwise, OutputFormat Format>
struct FusedSmallPrefillTraits
    : FusedSmallPrefillCore<std::conditional_t<Thin, small_prefill::H8WideM8Traits,
          std::conditional_t<H8, small_prefill::H8BaseTraits, small_prefill::BaseTraits>>,
          Norm, H8, Thin, SplitHeads, Channelwise, Format> {};

template<bool Wide, bool Direct>
using FusedV32H8PrefillTraits = FusedSmallPrefillCore<
    small_prefill::V32H8Traits<Wide>, false, true, false, false, true, OutputFormat::FP8, Direct>;

using FusedH32N64SplitDPrefillTraits = FusedSmallPrefillCore<
    small_prefill::H32N64SplitDBaseTraits, false, false, false, false, true, OutputFormat::FP8, false, true>;

struct FusedH32N64SplitDNarrowOffsetPrefillTraits : FusedH32N64SplitDPrefillTraits {
    static constexpr bool kNarrowSlotOffsets = true;
    static constexpr bool kAssumeAlignedInputs = true;
    static constexpr bool kSeparateQkPv = true;
};

struct FusedH64ResidentHeadPrefillTraits : FusedH32N64SplitDNarrowOffsetPrefillTraits {
    static constexpr bool kStageRawSlots = false;
    static constexpr bool kSeparateQkPv = false;
    static constexpr bool kResidentHeadGroups = true;
    static constexpr bool kGuardedPv = false;
    static constexpr bool kSingleQuery = false;

    // Shared KV banks are followed by two independent group workspaces and
    // one CTA-wide cache of sparse KV offsets and masks.
    static constexpr size_t kScratchOffset = 8960;
    static constexpr size_t kSecondScoreOffset = kScratchOffset + kSplitQDScoresBytes;
    static constexpr size_t kStagedRoPEOffset = kSecondScoreOffset + kSplitQDScoresBytes;
    static constexpr size_t kHeadGroupBytes = kStagedRoPEOffset + 64 * sizeof(float);
    // After the last pair the B score exchange is retired. Keep final
    // normalization live while other warps start writing FP8 amax partials.
    static constexpr size_t kFinalOScaleOffset = kSecondScoreOffset;
    static constexpr size_t kSlotCacheOffset = 3 * kKVBankBytes + 2 * kHeadGroupBytes;
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int32_t);
    static constexpr size_t kSmallSmemBytes = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
    static_assert(kScratchOffset >= 2 * kSmemPSize
        + kBlockM * (3 * sizeof(float)) + 3 * kBlockN * sizeof(bool));
    static_assert(kSmallSmemBytes <= 256 * 1024);
};

struct FusedH64ResidentHeadK128PrefillTraits : FusedH64ResidentHeadPrefillTraits {
    static constexpr int kPairedTopK = 128;
    static constexpr int kPersistentCtas = 39;
    static constexpr bool kFixedSwaBanks = false;
    static constexpr bool kTrimSwaTail = false;
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    template<typename Operand>
    static __forceinline__ __device__ void rotate_splitd_q_operand(
        Operand& operand, const float* rope, int pair) {
        using Element = cutlass::bfloat16_t;
        using Atom = PPU0015_16x16x16_F32BF16BF16F32_TN;
        using ALayout = typename MMA_Traits<Atom>::ALayout;
        using ExpectedLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2, _2>>,
            Stride<Stride<_32, _1>, Stride<_16, _8, _128>>>;
        static_assert(std::is_same_v<ALayout, ExpectedLayout>);
        // The pinned CUTE traits use half_t register storage for
        // this BF16 instruction. Reinterpret the same 16-bit slots.
        auto bf16_operand = cute::recast<Element>(operand);
        CUTE_STATIC_ASSERT_V(size(bf16_operand) == _8{});
        const float cosine = rope[pair];
        const float sine = rope[32 + pair];
        // The second D8 is in words 2 and 3, one adjacent RoPE pair
        // at each of the two M rows carried by this lane.
        for_each(make_seq<2>{}, [&](auto row) {
            constexpr int v = 4 + 2 * decltype(row)::value;
            const float2 rotated = small_prefill::apply_rope(
                float2{float(bf16_operand(Int<v>{})), float(bf16_operand(Int<v + 1>{}))}, cosine, sine);
            auto words = cute::recast<uint32_t>(operand);
            const auto packed_pair = FLASH_MLA_FLOAT22BF162_RN(rotated);
            uint32_t packed;
            __builtin_memcpy(&packed, &packed_pair, sizeof(packed));
            words(Int<v / 2>{}) = packed;
        });
    }
#endif
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int32_t);
    static constexpr size_t kSmallSmemBytes = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
    static_assert(kSmallSmemBytes <= 256 * 1024);
};

struct FusedH64ResidentHeadGuardedPPrimePvABSixSlotsPrefillTraits : FusedH64ResidentHeadPrefillTraits {
    static constexpr bool kGuardedPv = true;
    static constexpr bool kSingleQuery = true;
    static_assert(kFinalOScaleOffset == kSecondScoreOffset);
    static_assert(3 * kBlockM * sizeof(float) <= kSplitQDScoresBytes);
    static_assert(kPairedTopK == 640);
};

struct FusedH64ResidentHeadK1024PrefillTraits : FusedH64ResidentHeadPrefillTraits {
    static constexpr int kPairedTopK = 1024;
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int32_t);
    static constexpr size_t kSmallSmemBytes = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
    static_assert(kSmallSmemBytes <= 256 * 1024);
};

template<int TopK>
struct FusedH32N64SplitDNarrowFixedKPrefillTraits : FusedH32N64SplitDNarrowOffsetPrefillTraits {
    static_assert(TopK == 128 || TopK == 512 || TopK == 1024);
    static constexpr int kPairedTopK = TopK;
    // Keep the validated K512 layout. K1024 needs the narrow allocation to fit in TSM.
    static constexpr size_t kSlotBytes = TopK == 512 ? sizeof(int64_t) : sizeof(int32_t);
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * kSlotBytes;
    static constexpr size_t kSlotMaskEnd = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
    static constexpr size_t kSecondScoreOffset = (kSlotMaskEnd + 15) / 16 * 16;
    static constexpr size_t kStagedRoPEOffset = kSecondScoreOffset + kSplitQDScoresBytes;
    static constexpr size_t kSmallSmemBytes = kStagedRoPEOffset + 64 * sizeof(float);
    static_assert(kPairedTopK * sizeof(int32_t) <= kKVBankBytes);
    static_assert(kStagedRoPEOffset % 16 == 0 && kSmallSmemBytes <= 256 * 1024);
};

struct FusedH32N64SplitDNarrowOffsetUnalignedPrefillTraits
    : FusedH32N64SplitDNarrowOffsetPrefillTraits {
    static constexpr bool kAssumeAlignedInputs = false;
};

template<bool Channelwise>
FusedSmallPrefillParams<Channelwise> make_small_prefill_params(
    const Params& p, int d_qk, const int32_t* topk_length) {
    FusedSmallPrefillParams<Channelwise> params{};
    params.s_q = p.s_q;
    params.s_kv = p.s_kv;
    params.h_q = p.h_q;
    params.h_kv = 1;
    params.d_qk = d_qk;
    params.d_v = 512;
    params.topk = p.topk;
    params.sm_scale = p.sm_scale;
    params.sm_scale_div_log2 = p.sm_scale_log2;
    params.q = const_cast<void*>(p.q);
    params.kv = const_cast<void*>(p.kv);
    params.indices = const_cast<int32_t*>(p.indices);
    params.attn_sink = const_cast<float*>(p.attn_sink);
    params.topk_length = const_cast<int32_t*>(topk_length);
    params.stride_q_s_q = int64_stride_to_int(p.stride_q_s_q);
    params.stride_q_h_q = params.d_qk;
    params.stride_kv_s_kv = int64_stride_to_int(p.stride_kv_s_kv);
    params.stride_kv_h_kv = params.d_qk;
    params.stride_indices_s_q = int64_stride_to_int(p.stride_indices_s_q);
    params.stride_indices_h_kv = p.topk;
    params.out = p.out_fp8;
    params.max_logits = p.max_logits;
    params.lse = p.lse;
    params.stream = p.stream;
    params.fused = OutputParams<Channelwise>{p};
    params.fused.topk_length = topk_length;
    return params;
}

template<bool Norm, bool Channelwise, OutputFormat Format = OutputFormat::FP8,
         bool V32 = false, bool WideOffsets = false>
static void launch_fused_prefill_small(const Params& p) {
    const bool split_h64 = !Norm && !Channelwise && p.arch == 80 && p.h_q == 64
        && p.s_q == 1 && p.topk == 640 && p.topk_length == nullptr;
    if (p.h_q == 8) {
        TORCH_CHECK(p.topk > 0 && p.topk % small_prefill::BaseTraits::kBlockN == 0,
                    "H8 fused prefill requires a positive top-k divisible by 64");
        TORCH_CHECK((reinterpret_cast<uintptr_t>(p.kv) & 15) == 0 && p.stride_kv_s_kv % 8 == 0,
                    "H8 fused prefill requires 16-byte-aligned KV rows");
    } else if (!split_h64 && !WideOffsets) {
        const bool short_h64 = p.h_q == 64 && p.arch == 89 && (p.topk == 64 || p.topk == 192);
        TORCH_CHECK(short_h64 || ((p.h_q == 64 || p.h_q == 128) && p.topk == 128));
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
            const int grid_q = p.s_q * cute::ceil_div(p.h_q, T::kBlockM);
            kernel<<<dim3(grid_q, 1, 1), launch_threads, bytes, p.stream>>>(
                typename T::PrefillParams{params});
            CHECK_CUDA_KERNEL_LAUNCH();
        }
    };
    if constexpr (WideOffsets) {
        launch(static_cast<FusedH32N64SplitDPrefillTraits*>(nullptr));
    } else if constexpr (V32) {
        if (p.s_q <= 16 && p.topk == 640 && p.topk_length == nullptr)
            launch(static_cast<FusedV32H8PrefillTraits<true, false>*>(nullptr));
        else if (p.s_q == 256 && p.topk == 640 && p.topk_length == nullptr)
            launch(static_cast<FusedV32H8PrefillTraits<false, true>*>(nullptr));
        else
            launch(static_cast<FusedV32H8PrefillTraits<false, false>*>(nullptr));
    } else {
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

void run_fused_prefill_hs64_wide_offsets(const Params& p) {
    launch_fused_prefill_small<false, true, OutputFormat::FP8, false, true>(p);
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
template void run_fused_norm_rope_attn_rope_cast_prefill_small<true>(const Params&);

// The H128 translation unit owns these compatibility instances.
extern template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Prefill, 128, false, false>(const Params&);
extern template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Prefill, 128, true, false>(const Params&);

namespace {

bool has_h32n64_aligned_inputs(const Params& p) {
    const auto addresses = reinterpret_cast<uintptr_t>(p.q)
        | reinterpret_cast<uintptr_t>(p.indices)
        | reinterpret_cast<uintptr_t>(p.cos_sin_cache);
    return (addresses & 15) == 0 && p.stride_q_s_q % 8 == 0 && p.stride_indices_s_q % 4 == 0;
}

bool has_h32n64_narrow_kv_offsets(const Params& p) {
    const int64_t last_offset = (int64_t(p.s_kv) - 1) * p.stride_kv_s_kv;
    return last_offset > std::numeric_limits<int32_t>::min()
        && last_offset <= std::numeric_limits<int32_t>::max();
}

bool has_h64_prefill_u32_kv_byte_offsets(const Params& p) {
    constexpr int64_t max_offset = std::numeric_limits<int32_t>::max();
    constexpr int64_t last_column = 511;
    return p.s_kv > 0 && p.stride_kv_s_kv >= 512 && p.stride_kv_s_kv <= max_offset
        && (int64_t(p.s_kv) - 1) * p.stride_kv_s_kv <= max_offset - last_column;
}

bool has_h32n64_supported_softmax_scale(const Params& p) {
    // The split-D softmax scales masked scores set to negative infinity.
    return p.sm_scale_log2 >= std::numeric_limits<float>::min()
        && p.sm_scale_log2 <= std::numeric_limits<float>::max();
}

bool has_h64_resident_head_prefill_inputs(const Params& p) {
    constexpr int max_stride = std::numeric_limits<int>::max();
    return p.arch == 89 && p.d_qk == 512 && p.h_q == 64
        && !p.enable_q_norm && p.per_token_scale && p.output_format == OutputFormat::FP8
        && has_h32n64_supported_softmax_scale(p)
        && p.s_kv > 0
        && has_h32n64_aligned_inputs(p) && (reinterpret_cast<uintptr_t>(p.kv) & 15) == 0
        && p.stride_q_s_q >= 64 * 512 && p.stride_q_s_q <= max_stride
        && p.stride_kv_s_kv >= 512 && p.stride_kv_s_kv <= max_stride && p.stride_kv_s_kv % 8 == 0
        && p.stride_indices_s_q >= p.topk && p.stride_indices_s_q <= max_stride
        && has_h32n64_narrow_kv_offsets(p);
}

bool use_h32n64_splitd_prefill(const Params& p) {
    // On the 39-SM M890P2, the split-head wave count and HS64's
    // persistent-launch threshold determine where Split-P wins for each TopK.
    int small_q_limit, persistent_q_limit;
    switch (p.topk) {
        case 512: small_q_limit = 19; persistent_q_limit = 58; break;
        case 640: small_q_limit = 19; persistent_q_limit = 56; break;
        case 1024: small_q_limit = 19; persistent_q_limit = 46; break;
        default: return false;
    }
    const bool supported_rows = (p.s_q > 0 && p.s_q <= small_q_limit)
        || (p.s_q >= 40 && p.s_q <= persistent_q_limit);
    constexpr int max_stride = std::numeric_limits<int>::max();
    const bool supported = p.arch == 89 && p.d_qk == 512 && p.h_q == 64
        && supported_rows && p.s_kv > 0
        && !p.enable_q_norm && p.per_token_scale && p.output_format == OutputFormat::FP8
        && has_h32n64_supported_softmax_scale(p)
        && p.topk_length == nullptr && (reinterpret_cast<uintptr_t>(p.kv) & 15) == 0
        && p.stride_kv_s_kv % 8 == 0 && p.stride_q_s_q <= max_stride
        && p.stride_kv_s_kv <= max_stride && p.stride_indices_s_q <= max_stride;
    if (!supported) return false;
    // Keep the wide-offset split-D fallback for K640/Q8.
    if (p.topk == 640 && p.s_q == 8) return true;
    return has_h32n64_narrow_kv_offsets(p) &&
        (has_h32n64_aligned_inputs(p) || (p.topk == 640 && p.s_q <= 19));
}

template<int TopK>
struct FusedH16SplitHeadWiTraits : std::conditional_t<TopK == 640,
    FusedH32N64SplitDNarrowOffsetPrefillTraits, FusedH32N64SplitDNarrowFixedKPrefillTraits<TopK>> {
    static constexpr bool kSeparateQkPv = false;
    static constexpr bool kSplitPvHeads = true;
    static constexpr bool kGuardedPv = true;
    static constexpr bool kRuntimeTopKLength = TopK == 128;
};

struct FusedH32PackedSwaParams : FusedSmallPrefillParams<true> {
    static constexpr int h_q = 64;
    static constexpr int d_qk = 512;
    static constexpr int stride_q_s_q = h_q * d_qk;
    static constexpr int stride_q_h_q = d_qk;
    static constexpr int stride_kv_s_kv = d_qk;
    static constexpr int stride_indices_s_q = 128;
};

template<bool CompactB, bool Packed>
struct FusedH32SplitHeadWiTraits : FusedH64ResidentHeadK128PrefillTraits {
    using PrefillParams = std::conditional_t<Packed, FusedH32PackedSwaParams, FusedSmallPrefillParams<true>>;
    static constexpr bool kRuntimeTopKLength = true;
    static constexpr bool kSingleQuery = true;
    static constexpr bool kOneResidentHeadGroup = true;
    static constexpr bool kLimitSwaPanelB = CompactB;
    static constexpr bool kInterleaveSwaPanels = Packed;
    static constexpr bool kBatchSwaQLoads = Packed;
    static constexpr size_t kSlotCacheOffset = 3 * kKVBankBytes + kHeadGroupBytes;
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int32_t);
    static constexpr size_t kSmallSmemBytes = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
};

template<bool SingleQuery, bool FixedBanks = false, bool TrimTail = false>
struct FusedH64RaggedSwaWiTraits : FusedH64ResidentHeadK128PrefillTraits {
    static constexpr bool kRuntimeTopKLength = true;
    static constexpr bool kSingleQuery = SingleQuery;
    static constexpr bool kFixedSwaBanks = FixedBanks;
    static constexpr bool kTrimSwaTail = TrimTail;
};

template<typename Base, bool SingleQuery, bool StageRawSlots = false, bool LengthAware = false>
struct FusedH64GuardedWiTraits : Base {
    static constexpr bool kGuardedPv = true;
    static constexpr bool kSingleQuery = SingleQuery;
    static constexpr bool kStageRawSlots = StageRawSlots;
    static constexpr bool kRuntimeTopKLength = LengthAware;
};

using K640Wi = FusedH64ResidentHeadGuardedPPrimePvABSixSlotsPrefillTraits;
using K1024Wi = FusedH64GuardedWiTraits<FusedH64ResidentHeadK1024PrefillTraits, true, true>;
using CsaWi = FusedH64GuardedWiTraits<K640Wi, true, false, true>;
using K640PersistentWi = FusedH64GuardedWiTraits<K640Wi, false>;
using K640StagedWi = FusedH64GuardedWiTraits<K640Wi, false, true>;

template<typename T>
bool launch_fused_h64_prefill_split_head_wi(const Params& p, int grid_q) {
    static_assert(T::kPerTokenScale && T::kSplitQD && T::kBlockM == 32);
    constexpr size_t bytes = T::kSmallSmemBytes;
    constexpr int threads = flash::SparsePrefillLaunchShape<T>::kThreads;
    auto kernel = &flash::flash_sparse_prefill_fwd_kernel<
        T, true, false, true, false, typename T::PrefillParams, true>;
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
    const auto params = make_small_prefill_params<true>(
        p, 512, T::kRuntimeTopKLength ? p.topk_length : nullptr);
    kernel<<<grid_q, threads, bytes, p.stream>>>(typename T::PrefillParams{params});
    CHECK_CUDA_KERNEL_LAUNCH();
    return true;
}

bool launch_swa(const Params& p) {
    constexpr int resident_ctas = FusedH64ResidentHeadK128PrefillTraits::kPersistentCtas;
    if (!p.topk_length)
        return launch_fused_h64_prefill_split_head_wi<FusedH64ResidentHeadK128PrefillTraits>(p, resident_ctas);

    // Use more CTAs per query until the query grid fills the device.
    if (p.s_q <= 9)
        return launch_fused_h64_prefill_split_head_wi<FusedH16SplitHeadWiTraits<128>>(p, 4 * p.s_q);
    if (p.s_q <= 19) {
        constexpr int panel_size = FusedH64ResidentHeadK128PrefillTraits::kBlockN;
        // Use compact B for pools that fit one panel, or one panel plus
        // a 16-row tail when the two-CTA query grid fills at least 32 SMs.
        if (p.s_kv <= panel_size || (p.s_q >= 16 && p.s_kv <= panel_size + 16))
            return launch_fused_h64_prefill_split_head_wi<FusedH32SplitHeadWiTraits<true, false>>(p, 2 * p.s_q);
        if (p.stride_q_s_q == FusedH32PackedSwaParams::stride_q_s_q
            && p.stride_kv_s_kv == FusedH32PackedSwaParams::stride_kv_s_kv
            && p.stride_indices_s_q == FusedH32PackedSwaParams::stride_indices_s_q)
            return launch_fused_h64_prefill_split_head_wi<FusedH32SplitHeadWiTraits<true, true>>(p, 2 * p.s_q);
        return launch_fused_h64_prefill_split_head_wi<FusedH32SplitHeadWiTraits<false, false>>(p, 2 * p.s_q);
    }
    if (p.s_q <= resident_ctas)
        return launch_fused_h64_prefill_split_head_wi<FusedH64RaggedSwaWiTraits<true>>(p, p.s_q);

    // Use alternating waves for the short-tail windows and fixed banks
    // on long inputs where each CTA can prefetch across many queries.
    if ((p.s_q >= 2 * resident_ctas - 2 && p.s_q <= 2 * resident_ctas)
        || (p.s_q > 9 * resident_ctas / 2 && p.s_q <= 5 * resident_ctas))
        return launch_fused_h64_prefill_split_head_wi<FusedH64RaggedSwaWiTraits<false, true, true>>(p, resident_ctas);
    if (p.s_q <= 9 * resident_ctas / 2)
        return launch_fused_h64_prefill_split_head_wi<FusedH64RaggedSwaWiTraits<false>>(p, resident_ctas);
    if (p.s_q <= 32768)
        return launch_fused_h64_prefill_split_head_wi<FusedH64RaggedSwaWiTraits<false, true>>(p, resident_ctas);
    return false;
}

bool launch_k640(const Params& p, int sm_count) {
    if (p.s_q <= sm_count)
        return launch_fused_h64_prefill_split_head_wi<K640Wi>(p, p.s_q);
    if (p.s_q < 512)
        return launch_fused_h64_prefill_split_head_wi<K640PersistentWi>(p, sm_count);
    return launch_fused_h64_prefill_split_head_wi<K640StagedWi>(p, sm_count);
}

bool try_fused_prefill_hs64_split_head_wi(const Params& p, int sm_count) {
    if (p.s_q <= 0) return false;
    const bool resident_inputs = has_h64_resident_head_prefill_inputs(p);
    const bool guarded_offsets = resident_inputs && has_h64_prefill_u32_kv_byte_offsets(p);
    if (p.topk_length) {
        if (resident_inputs && p.topk == 128 && sm_count == 39) return launch_swa(p);
        if (guarded_offsets && p.topk == 640 && p.s_q > sm_count / 2) {
            namespace wipc = flashmla::sparse_prefill::wipc;
            // On 39 CUs the ragged K640 OpForge cases consistently favor WIPC
            // from the first measured winning band (97 queries) onward.
            if (sm_count == 39 && p.s_q >= 97
                && !wipc::wipc_kv_needs_i64<512>(p.s_kv, p.stride_kv_s_kv)
                && try_run_fused_norm_rope_attn_rope_cast_prefill_h64_wipc<false>(p)) return true;
            return launch_fused_h64_prefill_split_head_wi<CsaWi>(p, p.s_q);
        }
        return false;
    }
    if (sm_count != 39) return false;

    if (resident_inputs) {
        if (p.topk == 128) return launch_swa(p);
        if (guarded_offsets && p.s_q <= 9) {
            if (p.topk == 512)
                return launch_fused_h64_prefill_split_head_wi<FusedH16SplitHeadWiTraits<512>>(p, 4 * p.s_q);
            if (p.topk == 640)
                return launch_fused_h64_prefill_split_head_wi<FusedH16SplitHeadWiTraits<640>>(p, 4 * p.s_q);
            if (p.topk == 1024)
                return launch_fused_h64_prefill_split_head_wi<FusedH16SplitHeadWiTraits<1024>>(p, 4 * p.s_q);
        }
        if (p.topk == 1024) {
            if (guarded_offsets && p.s_q >= 46 && p.s_q <= 50)
                return launch_fused_h64_prefill_split_head_wi<K1024Wi>(p, p.s_q);
            if (p.s_q == 48)
                return launch_fused_h64_prefill_split_head_wi<FusedH64ResidentHeadK1024PrefillTraits>(p, sm_count);
        }
        if (p.topk == 640 && p.s_q >= 20) {
            if (guarded_offsets) return launch_k640(p, sm_count);
            return launch_fused_h64_prefill_split_head_wi<FusedH64ResidentHeadPrefillTraits>(
                p, std::min(p.s_q, sm_count));
        }
    }

    if (!use_h32n64_splitd_prefill(p)) return false;
    const int grid = 2 * p.s_q;
    if (p.topk == 512)
        return launch_fused_h64_prefill_split_head_wi<FusedH32N64SplitDNarrowFixedKPrefillTraits<512>>(p, grid);
    if (p.topk == 1024)
        return launch_fused_h64_prefill_split_head_wi<FusedH32N64SplitDNarrowFixedKPrefillTraits<1024>>(p, grid);
    if (!has_h32n64_narrow_kv_offsets(p)) {
        run_fused_prefill_hs64_wide_offsets(p);
        return true;
    }
    if (!has_h32n64_aligned_inputs(p))
        return launch_fused_h64_prefill_split_head_wi<FusedH32N64SplitDNarrowOffsetUnalignedPrefillTraits>(p, grid);
    return launch_fused_h64_prefill_split_head_wi<FusedH32N64SplitDNarrowOffsetPrefillTraits>(p, grid);
}

template<bool EnableNorm>
void dispatch_fused_prefill_impl(const Params& p, int sm_count) {
    namespace wipc = flashmla::sparse_prefill::wipc;
    if (p.h_q == 8) {
        run_fused_norm_rope_attn_rope_cast_prefill_small<EnableNorm>(p);
        return;
    }
    if (p.d_qk == 576) {
        if (p.h_q == 128) {
            run_fused_norm_rope_attn_rope_cast_prefill_h128<false>(p);
            return;
        }
        if ((p.topk % 128 != 0 || wipc::prefer_wipc_fused<576>(p))
            && try_run_fused_norm_rope_attn_rope_cast_prefill_h64_wipc<false>(p)) return;
        run_fused_norm_rope_attn_rope_cast_prefill_hs64<false>(p);
        return;
    }

    if constexpr (!EnableNorm) {
        if (p.h_q == 64 && sm_count > 0
            && try_fused_prefill_hs64_split_head_wi(p, sm_count)) return;
    }
    if (p.arch == 89 && p.s_q < sm_count && p.s_kv > 0 && p.topk == 128) {
        run_fused_norm_rope_attn_rope_cast_prefill_small<EnableNorm>(p);
        return;
    }
    if (p.h_q == 128 && p.arch == 89) {
        run_fused_norm_rope_attn_rope_cast_prefill_h128<EnableNorm>(p);
        return;
    }

    if (p.h_q == 64) {
        const bool aligned_kv = (reinterpret_cast<uintptr_t>(p.kv) & 15) == 0 && p.stride_kv_s_kv % 8 == 0;
        if (p.arch == 89 && aligned_kv && p.per_token_scale && p.output_format == OutputFormat::FP8
            && p.s_q > 0 && p.s_kv > 0 && p.topk_length == nullptr && p.stride_kv_s_kv >= 512
            && p.stride_q_s_q >= 64 * 512 && p.stride_indices_s_q >= p.topk
            && has_h32n64_aligned_inputs(p) && has_h32n64_supported_softmax_scale(p)
            && ((p.topk == 64 && p.s_q <= 8) || (!EnableNorm && p.topk == 192 && p.s_q <= 16))) {
            run_fused_norm_rope_attn_rope_cast_prefill_small<EnableNorm>(p);
            return;
        }
        if constexpr (!EnableNorm) {
            // A bounded KV copy lets the existing vectorized K640 instance
            // serve rows with an unaligned base or stride.
            constexpr auto max_stride = std::numeric_limits<int32_t>::max();
            if (p.arch == 89 && sm_count == 39 && !aligned_kv && p.per_token_scale
                && p.output_format == OutputFormat::FP8 && p.topk == 640 && p.topk_length == nullptr
                && p.s_q >= 4 && p.s_q <= 128 && p.s_kv > 0 && p.s_kv <= 1024
                && p.stride_kv_s_kv >= 512 && has_h32n64_aligned_inputs(p)
                && p.stride_q_s_q >= 64 * 512 && p.stride_q_s_q <= max_stride
                && p.stride_indices_s_q >= p.topk && p.stride_indices_s_q <= max_stride
                && has_h32n64_supported_softmax_scale(p)) {
                const auto options = torch::TensorOptions().dtype(torch::kBFloat16)
                    .device(torch::Device(torch::kCUDA, get_current_device()));
                at::Tensor kv;
                try {
                    kv = torch::from_blob(const_cast<void*>(p.kv), {p.s_kv, 512},
                        {p.stride_kv_s_kv, 1}, options).clone(at::MemoryFormat::Contiguous);
                } catch (const c10::OutOfMemoryError&) {
                    // The legacy path can run without a KV copy.
                }
                if (kv.defined()) {
                    Params aligned = p;
                    aligned.kv = kv.data_ptr();
                    aligned.stride_kv_s_kv = 512;
                    launch_fused_h64_prefill_split_head_wi<K640Wi>(aligned, p.s_q);
                    return;
                }
            }
            if (p.arch == 80 && !p.per_token_scale && p.s_q == 1 && p.topk == 640
                && p.topk_length == nullptr && aligned_kv) {
                run_fused_norm_rope_attn_rope_cast_prefill_small<false>(p);
                return;
            }
        }
        if (p.arch == 89 && wipc::prefer_wipc_fused<512>(p)
            && try_run_fused_norm_rope_attn_rope_cast_prefill_h64_wipc<EnableNorm>(p)) return;
        if (aligned_kv && (p.arch == 89 || (p.arch == 80 && !EnableNorm))
            && p.topk >= 128 && p.topk % 128 == 0) {
            run_fused_norm_rope_attn_rope_cast_prefill_hs64<EnableNorm>(p);
            return;
        }
        run_fused_norm_rope_attn_rope_cast_fwd_kernel<
            FwdMode::Prefill, 64, EnableNorm, false>(p);
        return;
    }
    run_fused_norm_rope_attn_rope_cast_fwd_kernel<
        FwdMode::Prefill, 128, EnableNorm, false>(p);
}

} // namespace

void dispatch_fused_prefill(const Params& p, int sm_count) {
    if (p.s_q == 0) return;
    if (p.enable_q_norm) dispatch_fused_prefill_impl<true>(p, sm_count);
    else dispatch_fused_prefill_impl<false>(p, sm_count);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
