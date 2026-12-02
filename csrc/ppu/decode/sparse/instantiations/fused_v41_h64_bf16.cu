#include "sparse/fused_v41_hs64.cuh"
#include <mutex>
#include <set>

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

using V40Decode = flashmla::dsa::hs64::Hs64V40CompleteDecode<flashmla::dsa::hs64::Hs64Worklist::Single>;

struct FusedHs64V40SparseTraits : FusedHs64Traits<false, V40Decode, true, false, true> {
    // Each CTA owns a contiguous range, alternating the two RoPE slots.
    static constexpr bool kFusedDirectQueries = true;
    static constexpr bool kUseRowUnits = false;
    static constexpr bool kCachePrefillRope = true;
    static constexpr bool kV40PackedStaging = true;
};

struct FusedHs64V40SparseSinkTraits : FusedHs64V40SparseTraits {
    static constexpr bool kV40SwappedPages = true;
    static constexpr bool kDeferPrefillSink = true;
    static_assert(kPrefillSinkOffset + 64 * sizeof(float) <= offsetof(SharedMemoryPlan, smem_sP));
};

template<bool Norm, bool ExtraFP4, int MainCapacity, flashmla::dsa::hs64::Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale, bool Generic = false, bool HasExtra = true>
struct FusedHs64PackedTraits
    : FusedHs64Traits<Norm, std::conditional_t<ExtraFP4,
        flashmla::dsa::hs64::Hs64PackedDecode<MainCapacity, Worklist, Arch, FloatKV>,
        flashmla::dsa::hs64::Hs64PackedFp8ExtraWorklist<MainCapacity, Worklist>>,
        ExtraFP4 || (!Norm && MainCapacity == 128 &&
            Worklist != flashmla::dsa::hs64::Hs64Worklist::Batch), false, PerTokenScale> {
    static_assert(Arch == 89 || (!Norm && ExtraFP4 && MainCapacity == 128 && !PerTokenScale));
    static constexpr bool kGenericPacked = Generic;
    static constexpr bool kPackedHasExtra = HasExtra;
    static constexpr bool kPagedFixedRows =
        !Generic && HasExtra && Arch == 89 && !Norm && ExtraFP4 && PerTokenScale &&
        MainCapacity == 128 && Worklist == flashmla::dsa::hs64::Hs64Worklist::Flat;
    // Flat uses 39 CTAs, so its next query always selects the other RoPE slot.
    static constexpr bool kCachePrefillRope =
        Arch == 89 && !Norm && ExtraFP4 && (MainCapacity == 128 || !HasExtra) && PerTokenScale &&
        Worklist == flashmla::dsa::hs64::Hs64Worklist::Flat;
    static constexpr bool kFp8LeaderPrefetch =
        !Norm && !ExtraFP4 && MainCapacity == 128 && Worklist == flashmla::dsa::hs64::Hs64Worklist::Flat;
};

struct FusedHs64V4SwaK128Traits
    : FusedHs64Traits<false, flashmla::dsa::hs64::Hs64V40Traits, true, false, true> {
    using kv_offset_t = uint32_t;
    static constexpr bool kFusedDirectQueries = true;
    static constexpr bool kUseRowUnits = false;
    static constexpr bool kCachePrefillRope = true;
    static constexpr bool kV40FixedMain128 = true;
    static_assert(kPrefillRopeOffset + 128 * sizeof(float) <=
                  offsetof(SharedMemoryPlan, smem_sP));
};

}

namespace flashmla::dsa::hs64 {

template<>
inline constexpr bool kV40CompleteQueries<
    fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64V4SwaK128Traits> = true;

template<>
inline constexpr bool kV40CompleteQueries<fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64V40SparseTraits> = true;
template<>
inline constexpr bool kV40CompleteQueries<fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64V40SparseSinkTraits> = true;

template<bool Norm, bool ExtraFP4, int MainCapacity, Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale, bool Generic, bool HasExtra>
inline constexpr int kPackedMain<fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist, Arch, FloatKV, PerTokenScale, Generic, HasExtra>> = MainCapacity;

template<bool Norm, bool ExtraFP4, int MainCapacity, Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale, bool Generic, bool HasExtra>
inline constexpr Hs64Worklist kWorklist<fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist, Arch, FloatKV, PerTokenScale, Generic, HasExtra>> = Worklist;

}

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

template<typename T>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel(
    __grid_constant__ const typename T::FusedParams params) {
#if ACOMPUTE_VERSION == 10000 || ACOMPUTE_VERSION >= 10500
    if constexpr (T::kArch == (ACOMPUTE_VERSION == 10000 ? 80 : 89)) {
        if constexpr (T::kFusedPackedFp4) {
            // Query geometry is fixed, but index storage lengths remain runtime inputs.
            typename T::FusedParams fixed = params;
            fixed.q_orig = 1;
            fixed.seqlen_q = fixed.ngroups = T::kBlockM;
            fixed.h = 1;
            if constexpr (!T::kGenericPacked) {
                fixed.topk = flashmla::dsa::hs64::kPackedMain<T>;
                fixed.extra_topk = 512;
            }
            flashmla::dsa::hs64::hs64_attention<T, T::kPackedHasExtra>(fixed);
        } else if constexpr (flashmla::dsa::hs64::kV40PackedStaging<T>) {
            auto fixed = params;
            fixed.topk = 128;
            fixed.extra_topk = 512;
            fixed.page_block_size = flashmla::dsa::hs64::kV40PackedPageSize<T, false>;
            fixed.extra_page_block_size = flashmla::dsa::hs64::kV40PackedPageSize<T, true>;
            fixed.k_batch_stride = flashmla::dsa::hs64::kV40PackedPageSize<T, false> * 585;
            fixed.extra_k_batch_stride = flashmla::dsa::hs64::kV40PackedPageSize<T, true> * 585;
            fixed.topk_len_ptr = fixed.extra_topk_len_ptr = nullptr;
            if constexpr (!flashmla::dsa::hs64::kV40SwappedPages<T>)
                fixed.attn_sink_ptr = nullptr;
            flashmla::dsa::hs64::hs64_attention<T, true>(fixed);
        } else {
            flashmla::dsa::hs64::hs64_attention<T, T::kHeadDim == 512>(params);
        }
    }
#endif
}

template<typename T, auto Kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<T>,
         bool CacheSmemAttribute = false>
static void launch_fused_hs64_wi(
    const typename T::FusedParams& params, int grid_rows, hggcStream_t stream) {
    constexpr size_t bytes = sizeof(typename T::SharedMemoryPlan);
    auto kernel = Kernel;
    if constexpr (CacheSmemAttribute) {
        static std::mutex attr_mutex;
        static std::set<int> configured_devices;
        const int device = get_current_device();
        std::lock_guard<std::mutex> lock(attr_mutex);
        if (configured_devices.find(device) == configured_devices.end()) {
            C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
            configured_devices.insert(device);
        }
    } else {
        C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
    kernel<<<dim3(1, 1, grid_rows), T::NUM_THREADS, bytes, stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<int Arch>
inline constexpr int kFusedHs64PackedSmCount = Arch == 80 ? 20 : 39;

template<bool Norm, bool ExtraFP4, int MainCapacity, flashmla::dsa::hs64::Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale, bool Generic = false, bool HasExtra = true>
static void launch_fused_hs64_packed(const FusedHs64Params<PerTokenScale>& params, hggcStream_t stream) {
    using T = FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist,
                                  Arch, FloatKV, PerTokenScale, Generic, HasExtra>;
    const int grid_rows = Worklist == flashmla::dsa::hs64::Hs64Worklist::Single
        ? params.b : (Generic ? std::min(params.b, kFusedHs64PackedSmCount<Arch>) : kFusedHs64PackedSmCount<Arch>);
    if constexpr (Generic && Arch == 89 && !Norm && PerTokenScale) {
        if (!flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                params.num_blocks, params.page_block_size, 528, 8, params.k_batch_stride) ||
            (params.extra_topk > 0 && !flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                params.extra_num_blocks, params.extra_page_block_size,
                ExtraFP4 ? 288 : 528, ExtraFP4 ? 4 : 8, params.extra_k_batch_stride))) {
            using Wide = flashmla::dsa::hs64::Hs64KvOffsetTraits<T, uint64_t>;
            launch_fused_hs64_wi<Wide>(params, grid_rows, stream);
            return;
        }
    }
    launch_fused_hs64_wi<T>(params, grid_rows, stream);
}

template<bool ExtraFP4, bool PerTokenScale>
static FusedHs64Params<PerTokenScale> make_fused_hs64_decode_params(const OutputParams<PerTokenScale>& p) {
    FusedHs64Params<PerTokenScale> params{};
    // Fused decode already flattens [B, Sq] and repeats lengths per query.
    params.b = p.s_q;
    params.q_orig = 1;
    params.seqlen_q = params.h_q = params.ngroups = 64;
    params.h = params.h_h_k_ratio = 1;
    params.d = params.d_v = 512;
    params.scale_softmax = p.sm_scale;
    params.scale_softmax_log2 = p.sm_scale_log2;
    params.q_ptr = const_cast<void*>(p.q);
    params.q_batch_stride = p.stride_q_s_q;
    params.q_row_stride = 512;
    params.k_ptr = const_cast<void*>(p.kv);
    params.k_batch_stride = p.stride_kv_s_kv;
    params.k_row_stride = 528;
    params.page_block_size = p.page_block_size;
    params.num_blocks = p.num_blocks;
    params.indices_ptr = const_cast<int32_t*>(p.indices);
    params.indices_batch_stride = p.stride_indices_s_q;
    params.topk_len_ptr = const_cast<int32_t*>(p.topk_length);
    params.topk = p.topk;
    params.extra_k_ptr = const_cast<void*>(p.extra_kv);
    params.extra_k_batch_stride = p.stride_extra_kv_block;
    params.extra_k_row_stride = ExtraFP4 ? 288 : 528;
    params.extra_page_block_size = p.extra_page_block_size;
    params.extra_num_blocks = p.extra_num_blocks;
    params.extra_indices_ptr = const_cast<int32_t*>(p.extra_indices);
    params.extra_indices_batch_stride = p.stride_extra_indices_s_q;
    params.extra_topk_len_ptr = const_cast<int32_t*>(p.extra_topk_length);
    // An absent extra stream must also disable the generic loader's lookahead.
    params.extra_topk = p.extra_kv ? p.extra_topk : -1;
    params.attn_sink_ptr = const_cast<float*>(p.attn_sink);
    params.o_ptr = p.out_fp8;
    // The shared HS64 body expresses output strides in BF16 elements.
    params.o_row_stride = p.output_format == OutputFormat::BF16
        ? 512 : 512 / sizeof(cutlass::bfloat16_t);
    params.o_batch_stride = 64 * params.o_row_stride;
    params.softmax_lse_ptr = p.lse;
    params.rms_norm_eps = p.rms_norm_eps;
    params.output_format = p.output_format;
    params.token_positions = p.token_positions;
    params.cos_sin_cache = p.cos_sin_cache;
    params.out_fp8 = p.out_fp8;
    params.out_sf = p.out_sf;
    params.stride_q_s_q = p.stride_q_s_q;
    params.stride_out_sf_token = p.stride_out_sf_token;
    params.stride_out_sf_group = p.stride_out_sf_group;
    params.stride_out_sf_word = p.stride_out_sf_word;
    return params;
}

__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_decode_hs64_v4_swa_k128_kernel(
    __grid_constant__ const FusedHs64Params<true> params) {
#if ACOMPUTE_VERSION >= 10500
    auto fixed = params;
    fixed.b = 128;
    fixed.q_orig = fixed.h = fixed.h_h_k_ratio = 1;
    fixed.seqlen_q = fixed.h_q = fixed.ngroups = 64;
    fixed.d = fixed.d_v = fixed.q_row_stride = 512;
    fixed.topk = 128;
    fixed.page_block_size = 128;
    fixed.k_row_stride = 584;
    fixed.k_batch_stride = 74880;
    fixed.extra_topk = -1;
    fixed.extra_k_ptr = nullptr;
    fixed.topk_len_ptr = fixed.extra_topk_len_ptr = nullptr;
    fixed.attn_sink_ptr = nullptr;
    fixed.output_format = OutputFormat::FP8;
    fixed.o_row_stride = 256;
    fixed.o_batch_stride = 64 * 256;
    flashmla::dsa::hs64::hs64_attention<FusedHs64V4SwaK128Traits, false>(fixed);
#endif
}

struct Hs64V32NativeSwa : flashmla::dsa::hs64::Hs64Traits<576, true, 89> {
    using kv_offset_t = uint32_t;
    static constexpr bool kV32NativeSwa = true;
    static constexpr int kBytesPerToken = 656;
};

struct FusedHs64V32SwaK128Traits : FusedHs64Traits<false, Hs64V32NativeSwa, true, false, true> {
    static constexpr bool kFusedDirectQueries = true;
    static constexpr bool kUseRowUnits = false;
    static constexpr bool kCachePrefillRope = true;
    static_assert(kPrefillRopeOffset + 128 * sizeof(float) <= offsetof(SharedMemoryPlan, smem_sP));
};

__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_decode_hs64_v32_swa_k128_kernel(
    __grid_constant__ const FusedHs64Params<true> params) {
#if ACOMPUTE_VERSION >= 10500
    auto fixed = params;
    fixed.b = 128;
    fixed.q_orig = fixed.h = fixed.h_h_k_ratio = 1;
    fixed.seqlen_q = fixed.h_q = fixed.ngroups = 64;
    fixed.d = fixed.q_row_stride = 576;
    fixed.d_v = 512;
    fixed.topk = 128;
    fixed.page_block_size = 128;
    fixed.k_row_stride = 656;
    fixed.k_batch_stride = 129 * 656;
    fixed.extra_topk = -1;
    fixed.extra_k_ptr = nullptr;
    fixed.topk_len_ptr = fixed.extra_topk_len_ptr = nullptr;
    fixed.attn_sink_ptr = nullptr;
    fixed.output_format = OutputFormat::FP8;
    fixed.o_row_stride = 256;
    fixed.o_batch_stride = 64 * 256;
    flashmla::dsa::hs64::hs64_attention<FusedHs64V32SwaK128Traits, false>(fixed);
#endif
}

void run_fused_decode_hs64_native_swa_k128(const Params& p, int grid_rows) {
    const auto params = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
    if (p.cache_bytes == 656) {
        launch_fused_hs64_wi<FusedHs64V32SwaK128Traits,
            &fused_norm_rope_attn_rope_cast_decode_hs64_v32_swa_k128_kernel>(params, grid_rows, p.stream);
    } else {
        launch_fused_hs64_wi<FusedHs64V4SwaK128Traits,
            &fused_norm_rope_attn_rope_cast_decode_hs64_v4_swa_k128_kernel, true>(params, grid_rows, p.stream);
    }
}

struct FusedHs64V32MidTraits : FusedHs64V32SwaK128Traits {
    static constexpr bool kV32PackedEven = true;
    static constexpr auto kV32OddPolicy = flashmla::dsa::hs64::Hs64V32OddPolicy::CacheAll;
};

template<bool SyncEvenK8>
struct FusedHs64V32Page64SinkTraits : FusedHs64V32SwaK128Traits {
    static constexpr bool kV32PackedEven = true;
    static constexpr int kV32PaddedPageShift = 6;
    static constexpr bool kV32SyncEvenK8 = SyncEvenK8;
    static constexpr bool kDeferPrefillSink = true;
    static_assert(kPrefillSinkOffset + 64 * sizeof(float) <= offsetof(SharedMemoryPlan, smem_sP));
};

template<typename T>
static void launch_fused_decode_hs64_v32_k640(const Params& p, int grid_rows) {
    auto params = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
    params.d = params.q_row_stride = p.d_qk;
    params.k_row_stride = p.cache_bytes;
    params.extra_topk = -1;
    launch_fused_hs64_wi<T>(params, grid_rows, p.stream);
}

void run_fused_decode_hs64_v32_k640(const Params& p, int grid_rows) {
    if (!p.attn_sink)
        launch_fused_decode_hs64_v32_k640<FusedHs64V32MidTraits>(p, grid_rows);
    else if (p.s_q == 256 || p.s_q == 512)
        launch_fused_decode_hs64_v32_k640<FusedHs64V32Page64SinkTraits<true>>(p, grid_rows);
    else
        launch_fused_decode_hs64_v32_k640<FusedHs64V32Page64SinkTraits<false>>(p, grid_rows);
}

bool try_fused_decode_hs64_v40(const Params& p, int grid_rows) {
    auto params = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
    params.k_row_stride = params.extra_k_row_stride = p.cache_bytes;
    params.num_sm_parts = grid_rows;
    if (!flashmla::dsa::sparse_decode_hs64_v40_supported(params) ||
        !flashmla::dsa::sparse_decode_hs64_v40_kv_offsets_fit_u32(params)) {
        return false;
    }
    if (p.attn_sink) {
        using Sink = flashmla::dsa::hs64::Hs64KvOffsetTraits<FusedHs64V40SparseSinkTraits, uint32_t>;
        launch_fused_hs64_wi<Sink>(params, grid_rows, p.stream);
        return true;
    }
    using T = flashmla::dsa::hs64::Hs64KvOffsetTraits<FusedHs64V40SparseTraits, uint32_t>;
    launch_fused_hs64_wi<T>(params, grid_rows, p.stream);
    return true;
}

// Keep generic KV addressing (kPackedMain == 0); only query ownership differs.
template<int Arch, bool FloatKV, bool PerTokenScale, bool RowUnits = (Arch == 89), bool Sm89Bf16Output = false>
struct FusedHs64DirectTraits : FusedHs64Traits<false,
    flashmla::dsa::hs64::Hs64Traits<512, true, Arch, true, true>, true, false, PerTokenScale> {
    using Base = FusedHs64Traits<false,
        flashmla::dsa::hs64::Hs64Traits<512, true, Arch, true, true>, true, false, PerTokenScale>;
    using SharedMemoryPlan = typename Base::SharedMemoryPlan;
    static_assert(!PerTokenScale || Arch == 89);
    static_assert(!Sm89Bf16Output || (Arch == 89 && !PerTokenScale));
    static constexpr bool kFusedDirectQueries = true;
    static constexpr bool kSm89Bf16Output = Sm89Bf16Output;
    static constexpr bool kUseRowUnits = RowUnits;
    static constexpr bool kV41FloatKV = FloatKV;
    // Consecutive owned queries alternate the existing two RoPE slots.
    static constexpr bool kCachePrefillRope = PerTokenScale;
    static constexpr bool kDeferPrefillSink = true;
    static_assert(Base::kPrefillSinkOffset + 64 * sizeof(float) <= offsetof(SharedMemoryPlan, smem_sP));
};
template<int Arch, bool FloatKV, bool PerTokenScale, bool Sm89Bf16Output = false>
static void run_fused_hs64_direct_output(const OutputParams<PerTokenScale>& p, int grid_rows) {
    using T = FusedHs64DirectTraits<Arch, FloatKV, PerTokenScale, Arch == 89, Sm89Bf16Output>;
    static_assert(T::kQBarrierThreads == 512);
    const FusedHs64Params<PerTokenScale> params = make_fused_hs64_decode_params<true>(p);
    if constexpr (Arch == 89) {
        if (flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                p.num_blocks, p.page_block_size, 528, 8, p.stride_kv_s_kv) &&
            (!p.extra_kv || flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                p.extra_num_blocks, p.extra_page_block_size, 288, 4, p.stride_extra_kv_block))) {
            using Narrow = FusedHs64DirectTraits<Arch, FloatKV, PerTokenScale, false, Sm89Bf16Output>;
            launch_fused_hs64_wi<Narrow>(params, grid_rows, p.stream);
            return;
        }
    }
    launch_fused_hs64_wi<T>(params, grid_rows, p.stream);
}

template<bool Norm, bool ExtraFP4, int Arch, bool FloatKV, bool PerTokenScale, bool Generic = false>
static void run_fused_hs64_packed_output(const OutputParams<PerTokenScale>& p) {
    const FusedHs64Params<PerTokenScale> params = make_fused_hs64_decode_params<ExtraFP4>(p);
    using flashmla::dsa::hs64::Hs64Worklist;
    if constexpr (Generic && Arch == 89) {
        if (!p.extra_kv) {
            // Pure SWA keeps the existing packed output/RoPE pipeline while
            // removing the extra-cache loader at compile time.
            if (p.topk > 128)
                launch_fused_hs64_packed<Norm, true, 256, Hs64Worklist::Flat,
                    Arch, FloatKV, PerTokenScale, true, false>(params, p.stream);
            else
                launch_fused_hs64_packed<Norm, true, 128, Hs64Worklist::Flat,
                    Arch, FloatKV, PerTokenScale, true, false>(params, p.stream);
            return;
        }
    }
    if constexpr (Arch == 89) {
        if (p.topk == 256 || (Generic && p.topk > 128)) {
            launch_fused_hs64_packed<Norm, ExtraFP4, 256, Hs64Worklist::Batch, Arch, FloatKV, PerTokenScale, Generic>(
                params, p.stream);
            return;
        }
    }
    constexpr int flat_waves = ExtraFP4 && !Norm && PerTokenScale ? 2 :
        (ExtraFP4 && (Norm || PerTokenScale) ? 6 : 8);
    if (p.s_q >= flat_waves * kFusedHs64PackedSmCount<Arch>) {
        launch_fused_hs64_packed<Norm, ExtraFP4, 128, Hs64Worklist::Flat, Arch, FloatKV, PerTokenScale, Generic>(
            params, p.stream);
    } else {
        launch_fused_hs64_packed<Norm, ExtraFP4, 128, Hs64Worklist::Single, Arch, FloatKV, PerTokenScale, Generic>(
            params, p.stream);
    }
}

void run_fused_norm_rope_attn_rope_cast_decode_hs64_direct(const Params& p, int grid_rows) {
    if (p.arch == 89) {
        if (p.per_token_scale)
            run_fused_hs64_direct_output<89, true>(OutputParams<true>{p}, grid_rows);
        else if (p.output_format == OutputFormat::BF16)
            run_fused_hs64_direct_output<89, true, false, true>(OutputParams<false>{p}, grid_rows);
        else
            run_fused_hs64_direct_output<89, true>(OutputParams<false>{p}, grid_rows);
    } else if (p.v41_float_kv) {
        run_fused_hs64_direct_output<80, true>(OutputParams<false>{p}, grid_rows);
    } else {
        run_fused_hs64_direct_output<80, false>(OutputParams<false>{p}, grid_rows);
    }
}

template<bool Norm, bool ExtraFP4>
void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed(const Params& p) {
    if constexpr (!Norm && ExtraFP4) {
        if (p.arch == 80) {
            if (p.v41_float_kv)
                run_fused_hs64_packed_output<Norm, ExtraFP4, 80, true>(OutputParams<false>{p});
            else
                run_fused_hs64_packed_output<Norm, ExtraFP4, 80, false>(OutputParams<false>{p});
            return;
        }
    }
    const bool compact = (p.topk == 128 || p.topk == 256) && p.extra_topk == 512
        && p.stride_kv_s_kv == int64_t(p.page_block_size) * 528
        && p.stride_extra_kv_block == int64_t(p.extra_page_block_size) * (ExtraFP4 ? 288 : 528);
    const bool fixed_paged_rows = !Norm && ExtraFP4 && p.per_token_scale
        && p.s_q >= 2 * kFusedHs64PackedSmCount<89>
        && p.topk == 128 && p.extra_topk == 512 && !p.topk_length && !p.extra_topk_length;
    const bool use_fixed = (compact || fixed_paged_rows)
        && flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
            p.num_blocks, p.page_block_size, 528, 8, p.stride_kv_s_kv)
        && flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
            p.extra_num_blocks, p.extra_page_block_size, ExtraFP4 ? 288 : 528,
            ExtraFP4 ? 4 : 8, p.stride_extra_kv_block);
    if (p.per_token_scale) {
        if (use_fixed)
            run_fused_hs64_packed_output<Norm, ExtraFP4, 89, true, true>(OutputParams<true>{p});
        else
            run_fused_hs64_packed_output<Norm, ExtraFP4, 89, true, true, true>(OutputParams<true>{p});
    } else {
        if (use_fixed)
            run_fused_hs64_packed_output<Norm, ExtraFP4, 89, true, false>(OutputParams<false>{p});
        else
            run_fused_hs64_packed_output<Norm, ExtraFP4, 89, true, false, true>(OutputParams<false>{p});
    }
}

template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<false, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<true, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<false, true>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<true, true>(const Params&);

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
