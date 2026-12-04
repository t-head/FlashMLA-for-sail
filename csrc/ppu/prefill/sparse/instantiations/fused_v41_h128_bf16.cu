#include <hggc.h>
#include <cmath>
#include <math_constants.h>
#include <type_traits>

#include "api/common.h"
#include "sparse/fused_v41_wi.cuh"
#include "sparse/fused_v41_hs64.cuh"
#include "decode/sparse/fused_v41_splitkv.cuh"
#include "prefill/sparse/sparse_prefill_std.cuh"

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

__forceinline__ __device__ float2 apply_rope(float2 x, float c, float s) {
    return float2{fmaf(x.x, c, -x.y * s), fmaf(x.x, s, x.y * c)};
}

__forceinline__ __device__ uint16_t fp8_pair_from_float(float low, float high) {
#if ACOMPUTE_VERSION >= 10500
    uint16_t result;
    asm volatile("ppu.cvt.rtte.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(result) : "f"(high), "f"(low));
    return result;
#elif ACOMPUTE_VERSION == 10000
    return splitkv::fp8_pair_from_float(low, high);
#else
    return uint16_t(cutlass::float_e4m3_t::from_float(low).storage)
        | (uint16_t(cutlass::float_e4m3_t::from_float(high).storage) << 8);
#endif
}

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
    static constexpr bool kResidentHeadGroups = false;
    static constexpr bool kNarrowSlotOffsets = false;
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
             int FixedHeads = 0, typename AccO>
    static __forceinline__ __device__ void store_splitd_register_output(
        const PrefillParams& params, AccO& acc_o, char* smem, int tidx, int m_block,
        int64_t s_q_idx, bool use_staged_rope = false) {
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
        CUTE_STATIC_ASSERT_V(size<1>(acc_o) == _2{});
        CUTE_STATIC_ASSERT_V(size<2>(acc_o) == _4{});
        constexpr int kGroups = KT::kBlockM / 8;
        static_assert(KT::kBlockM == 32 && KT::kNWarps == 8);
        static_assert(KT::kBlockM * sizeof(bool) % alignof(float) == 0);
        static_assert(KT::kBlockM * sizeof(bool) + kGroups * KT::kNWarps * sizeof(float)
                      <= kSplitQDScoresBytes);
        // Retire the score exchange. Row validity stays at the start of its scratch.
        auto* partials = reinterpret_cast<float*>(smem + KT::kScratchOffset + KT::kBlockM * sizeof(bool));
        const int lane = tidx % 32;
        const int row_in_group = lane / 4;
        float norm[kGroups]{};
        bool all_rows_live;
        if constexpr (InlineRowNorm) {
            static_assert(kGroups == 4 && KT::kFinalOScaleOffset % alignof(float4) == 0);
            const auto* packets = reinterpret_cast<const float4*>(smem + KT::kFinalOScaleOffset);
            const uint32_t address = cute::cast_smem_ptr_to_uint(packets + row_in_group);
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                : "=f"(norm[0]), "=f"(norm[1]), "=f"(norm[2]), "=f"(norm[3])
                : "r"(address) : "memory");
            const bool quad_live = __float_as_uint(norm[0]) != 0xbf800000u
                && __float_as_uint(norm[1]) != 0xbf800000u
                && __float_as_uint(norm[2]) != 0xbf800000u
                && __float_as_uint(norm[3]) != 0xbf800000u;
            all_rows_live = __all_sync(0xffffffffu, quad_live);
        } else {
            all_rows_live = __ballot_sync(0xffffffffu, valid[lane]) == 0xffffffffu;
        }
        const int pair_in_atom = lane % 4;
        const bool has_rope = warp >= 4;
        float2 cos_pair{}, neg_sin_pair{};
        if (has_rope) {
            const int pair = (warp - 4) * 8 + pair_in_atom;
            if (use_staged_rope) {
                const auto* rope = reinterpret_cast<const float*>(smem + KT::kStagedRoPEOffset);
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
                    : valid[g * 8 + row_in_group]);
                float amax_low0 = 1e-4f, amax_low1 = 0.0f;
                float amax_high0 = 0.0f, amax_high1 = 0.0f;
                for_each(make_seq<4>{}, [&](auto n) {
                    float2 low = live ? float2{acc_o(i, m, n), acc_o(i + 1, m, n)}
                                      : float2{0.0f, 0.0f};
                    float2 high = live ? float2{acc_o(i + 4, m, n), acc_o(i + 5, m, n)}
                                       : float2{0.0f, 0.0f};
                    if constexpr (InlineRowNorm) {
                        if (live) {
                            low = {__fmul_rn(low.x, norm[g]), __fmul_rn(low.y, norm[g])};
                            high = {__fmul_rn(high.x, norm[g]), __fmul_rn(high.y, norm[g])};
                        }
                    }
                    if constexpr (decltype(n)::value == 3) {
                        if (has_rope && live) {
                            low = small_prefill::apply_rope(low, cos_pair.x, neg_sin_pair.x);
                            high = small_prefill::apply_rope(high, cos_pair.y, neg_sin_pair.y);
                        }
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
        if (all_rows_live) {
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
            __ppu_barrier_sync(m_block == 0 ? 13 : 15, KT::kNThreads, 15u);
        } else
#endif
        {
            __syncthreads();
        }

        float amax = partials[lane];
        #pragma unroll
        for (int delta = KT::kNWarps / 2; delta > 0; delta /= 2)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta, KT::kNWarps));
        const float scale = output::quant_scale(amax, format);
        const float inverse = 1.0f / scale;
        if (warp == 0 && lane % KT::kNWarps == 0) {
            const int global_group = m_block * kGroups + lane / KT::kNWarps;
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
                + (m_block * kGroups + g) * 4096 + row_in_group * 32;
            for_each(make_seq<4>{}, [&](auto n) {
                const int col = warp * 16 + decltype(n)::value * 128;
                const int offset = (col / 32) * 256 + col % 32 + pair_in_atom * 2;
                auto* dst = reinterpret_cast<uint16_t*>(p.out_fp8 + group_offset + offset);
                dst[0] = small_prefill::fp8_pair_from_float(
                    acc_o(i, m, n) * group_inverse, acc_o(i + 1, m, n) * group_inverse);
                dst[4] = small_prefill::fp8_pair_from_float(
                    acc_o(i + 4, m, n) * group_inverse, acc_o(i + 5, m, n) * group_inverse);
            });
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

struct FusedH64ResidentHeadGuardedPPrimePvABSixSlotsPrefillTraits : FusedH64ResidentHeadPrefillTraits {
    static constexpr bool kGuardedPv = true;
    static constexpr bool kSingleQuery = true;
    static_assert(kFinalOScaleOffset == kSecondScoreOffset);
    static_assert(3 * kBlockM * sizeof(float) <= kSplitQDScoresBytes);
    static_assert(kPairedTopK == 640);
};

struct FusedH64PersistentHeadPackedRangeStreamEpiloguePrefillTraits
    : FusedH64ResidentHeadGuardedPPrimePvABSixSlotsPrefillTraits {
    static constexpr bool kSingleQuery = false;
};

struct FusedH64ResidentHeadK1024PrefillTraits : FusedH64ResidentHeadPrefillTraits {
    static constexpr int kPairedTopK = 1024;
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int32_t);
    static constexpr size_t kSmallSmemBytes = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
    static_assert(kSmallSmemBytes <= 256 * 1024);
};

template<int TopK>
struct FusedH32N64SplitDNarrowFixedKPrefillTraits : FusedH32N64SplitDNarrowOffsetPrefillTraits {
    static_assert(TopK == 512 || TopK == 1024);
    static constexpr int kPairedTopK = TopK;
    // Keep the validated K512 layout. K1024 needs the narrow allocation to fit in TSM.
    static constexpr size_t kSlotBytes = TopK == 1024 ? sizeof(int32_t) : sizeof(int64_t);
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

    FusedSmallPrefillParams<Channelwise> params{};
    params.s_q = p.s_q;
    params.s_kv = p.s_kv;
    params.h_q = p.h_q;
    params.h_kv = 1;
    params.d_qk = V32 ? 576 : 512;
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
                else if (has_h64_prefill_u32_kv_byte_offsets(p)) {
                    if (p.s_q <= 39)
                        launch(static_cast<FusedH64ResidentHeadGuardedPPrimePvABSixSlotsPrefillTraits*>(nullptr));
                    else
                        launch(static_cast<FusedH64PersistentHeadPackedRangeStreamEpiloguePrefillTraits*>(nullptr));
                }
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
