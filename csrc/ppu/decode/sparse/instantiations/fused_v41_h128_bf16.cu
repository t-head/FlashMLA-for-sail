#include <type_traits>

#include "kerutils/common/api_compat.h"
#include "decode/sparse/sparse_decode_wg.cuh"
#include "sparse/fused_v41_wi.cuh"
#include "decode/sparse/fused_v41_params.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedNativeDecodeParams : Flash_fwd_params {
    core_attn::Params fused;
    bool v4_csa = false;
};

struct FusedNativeScheduler;

template<bool Norm, bool PerTokenScale>
struct FusedNativeDecodeTraits
    : flashmla::dsa::v41::SparseDecodeV41DirectScopeNarrowNativeFP4WG1PublishFirstRemotePVTraits {
    using Base = flashmla::dsa::v41::SparseDecodeV41DirectScopeNarrowNativeFP4WG1PublishFirstRemotePVTraits;
    using FusedConfig = Config<FwdMode::Decode, 128, Norm, true, 89, PerTokenScale>;
    using Scheduler = std::conditional_t<!Norm && PerTokenScale, FusedNativeScheduler, typename Base::Scheduler>;
    using KernelParams = FusedNativeDecodeParams;
    using Params = TileParams;
    using SharedMemoryPlan = typename Base::SharedMemoryPlan;
    static constexpr bool kFusedNativeDecode = true;
    static constexpr bool kTokenInterleavedCache = true;
    static constexpr bool kFusedQLoad = true;
    static constexpr bool kFusedEpilogue = true;
    static constexpr bool kVectorOutputLoad = true;
    static constexpr int kQNormOffset = flashmla::dsa::v41::V41_FP4_ASYNC_STAGE_BASE
        + Base::NUM_THREADS * flashmla::dsa::v41::V41_FP4_ASYNC_STAGE_STRIDE;

    static_assert(Base::kUsePairedCubes && Base::kSingleTaskCTA);
    static_assert(Base::NUM_THREADS == 512 && Base::kBlockM == 128 && Base::kQRowsPerLoad == 8);
    static_assert(!Base::kDecodeFP8ScopeRow32 && !Base::kDecodePageBase64);
    static_assert(std::is_same_v<typename Base::CacheAdapter, flashmla::dsa::v41::SparseDecodeV41CacheAdapter>);
    static_assert(std::is_same_v<typename Base::Scheduler, flashmla::dsa::v41::SparseDecodeV41DirectScheduler>);
    static_assert(std::is_same_v<typename Base::SmemLayoutQ, typename FusedConfig::SmemLayoutQ>);
    static_assert(std::is_same_v<typename Base::SmemLayoutO, typename FusedConfig::SmemLayoutO>);
    static_assert(std::is_same_v<typename Base::SmemCopyAtomOaccum, typename FusedConfig::SmemCopyAtomOaccum>);
    static_assert(std::is_same_v<typename Base::TiledMma, typename FusedConfig::TiledMma>);
    static_assert(sizeof(SharedMemoryPlan) == 248880);
    static_assert(sizeof(SharedMemoryPlan) < flashmla::dsa::v41::V41_FP4_ASYNC_STAGE_BASE);
    static_assert(flashmla::dsa::v41::V41_FP4_ASYNC_STAGE_BASE == 248960);
    static_assert(flashmla::dsa::v41::V41_FP4_ASYNC_STAGE_STRIDE == 24);
    static_assert(Base::NUM_THREADS * sizeof(float) == 2048);
    static_assert(cute::cosize_v<typename Base::SmemLayoutK> * sizeof(typename Base::InputT) >= 2048);
    static_assert(kQNormOffset == 261248);
    static_assert(kQNormOffset + Base::kBlockM * sizeof(float) == 261760);
    static_assert(kQNormOffset + Base::kBlockM * sizeof(float) < 262144);
    static_assert(sizeof(typename Base::SharedMemoryOutPut) == 262144);

    static __forceinline__ __device__ float score_scale(float scale, int row) {
        if constexpr(Norm) {
            extern __shared__ char wksp_buf[];
            const float* q_norm = reinterpret_cast<const float*>(wksp_buf + kQNormOffset);
            return scale * q_norm[row];
        } else {
            return scale;
        }
    }

    static __forceinline__ __device__ uint4 fp4_word_to_bf16x2_bits(uint32_t word) {
        const uint32_t hsel=((word>>1)&0x77777777u)|(word&0x11111111u);
        const uint32_t selectors0=word&0x7777u;
        const uint32_t selectors1=(word>>16)&0x7777u;
        const uint32_t low0=__byte_perm(0xc0800000u,0xc0804000u,selectors0);
        uint32_t high0;
        asm volatile("ppu.prmt.b32 %0, %1, %2, %3;\n"
            : "=r"(high0) : "n"(0x40403f00u), "n"(0xc0c0bf80u), "r"(hsel));
        const uint32_t low1=__byte_perm(0xc0800000u,0xc0804000u,selectors1);
        const uint32_t high1=__byte_perm(0x40403f00u,0xc0c0bf80u,hsel>>16);
        return uint4{__byte_perm(low0,high0,0x5140),__byte_perm(low0,high0,0x7362),
            __byte_perm(low1,high1,0x5140),__byte_perm(low1,high1,0x7362)};
    }

    static __forceinline__ __device__ uint4 fp8_words_to_scaled_bf16x8_bits(
        uint32_t first_word, uint32_t second_word, __nv_bfloat162 scale2) {
        const uint32_t words[2]={first_word,second_word};
        uint32_t out_bits[4]{};
        #pragma unroll
        for(int word=0;word<2;++word) {
            const __nv_fp8x4_e4m3 vals4=*reinterpret_cast<const __nv_fp8x4_e4m3*>(&words[word]);
            const float4 vals=(float4)vals4;
            const __nv_bfloat162 lo=__hmul2(FLASH_MLA_FLOAT22BF162_RN({vals.x,vals.y}),scale2);
            const __nv_bfloat162 hi=__hmul2(FLASH_MLA_FLOAT22BF162_RN({vals.z,vals.w}),scale2);
            out_bits[word*2]=*reinterpret_cast<const uint32_t*>(&lo);
            out_bits[word*2+1]=*reinterpret_cast<const uint32_t*>(&hi);
        }
        return uint4{out_bits[0],out_bits[1],out_bits[2],out_bits[3]};
    }
};


// Use V4 KV decoding and masking on rows rejected by the CSA fast path.
// Q and the output still follow the fused layout, including on empty rows.
struct V40CheckedRow : flashmla::dsa::v41::SparseDecodeV40PairedTraits {
    using KernelParams = FusedNativeDecodeParams;
    using Params = TileParams;
    using FusedConfig = Config<FwdMode::Decode, 128, false, false, 89, true>;
    static constexpr bool kFusedNativeDecode = true;
    static constexpr bool kTaskAllValidGuard = false;
    static constexpr bool kVectorOutputLoad = true;

    static __device__ __forceinline__ uint4 fp8_words_to_scaled_bf16x8_bits(
            uint32_t x, uint32_t y, __nv_bfloat162 scale) {
        // V4 has already expanded its UE8M0 scale. Share the V3.2 E4M3 conversion.
        return flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(uint2{x, y}, scale);
    }
};

namespace csa = flashmla::dsa::v41::v40_csa;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
// Keep the V4 K64 mainloop and its accumulator order. Only the query
// layout, RoPE and the channel4096 output differ from plain decode.
struct FusedRow : csa::Task {
    using Storage = csa::Storage;
    using Lane = csa::Lane;
    const Params* params;
    int token;

    __device__ __forceinline__ const float* rope() const {
        return params->cos_sin_cache + int64_t(__ldg(params->token_positions + token)) * 64;
    }

    __device__ __forceinline__ void start_q(Storage& s) const {
        // Packed input is [32,128,16]. Adjacent threads fetch one 16-D
        // vector per head. The last two D64 tiles borrow the empty K bank.
        const int tid = threadIdx.x;
        const int head = (tid >> 1) & 127;
        const int col = (tid >> 8) * 16 + (tid & 1) * 8;
        const auto* src = static_cast<const cutlass::bfloat16_t*>(q) + tid * 8;
        const int swizzle = (head & 7) * 8;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            auto* base = i < 12 ? s.q + (i / 2) * 8192 : s.k + 16384 + ((i - 12) / 2) * 8192;
            auto* dst = base + head * 64 + ((col + (i & 1) * 32) ^ swizzle);
            cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                *reinterpret_cast<const cute::uint128_t*>(src + i * 4096),
                *reinterpret_cast<cute::uint128_t*>(dst), true);
        }
        cute::cp_async_fence();
    }

    __device__ __forceinline__ void rotate_q(Storage& s) const {
        const float* r = rope();
        const int head = threadIdx.x / 4;
        auto* tile = s.k + 16384 + 8192;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int col = (threadIdx.x & 3) * 16 + g * 8;
            auto* ptr = tile + head * 64 + (col ^ ((head & 7) * 8));
            alignas(16) cutlass::bfloat16_t v[8];
            *reinterpret_cast<uint4*>(v) = *reinterpret_cast<const uint4*>(ptr);
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int pair = (col + j) / 2;
                const auto y = apply_rope(make_float2(float(v[j]), float(v[j+1])), __ldg(r + pair), __ldg(r + pair + 32));
                v[j] = cutlass::bfloat16_t(y.x);
                v[j+1] = cutlass::bfloat16_t(y.y);
            }
            *reinterpret_cast<uint4*>(ptr) = *reinterpret_cast<const uint4*>(v);
        }
        __syncthreads();
    }

    __device__ __forceinline__ void store(Storage& s, const Lane& t, const float* sums, float* acc) const {
        namespace paired = flashmla::dsa::paired;
        const float* r = rope();
        auto frag = paired::normalized_output<1>(acc, sums);
        // The last PV may omit its CTA fence. Only reuse this warp pair's
        // retired P slots after the denominator exchange.
        auto* peaks = reinterpret_cast<float2*>(s.prob);
        const int warp = t.tid / 32;
        paired::store_channel4096(frag, t, t.wg, peaks + warp * 64, peaks + (warp ^ 8) * 64,
            *params, int64_t(token) * 16 + 2 * t.w,
            [=](float2 x, int pair) { return apply_rope(x, r[pair], -r[pair + 32]); },
            [](float x, float y) { return fp8_pair_from_float(x, y); });
    }
};
#endif

// Reuse the existing no-norm H128 channel4096 kernel instance. V4.1
// keeps its split scheduler while V4 directly owns one token per CTA.
struct FusedNativeScheduler {
    template<class T>
    static __device__ __forceinline__ void run(const FusedNativeDecodeParams& p) {
        if (p.fused.cache_bytes != 584) {
            flashmla::dsa::v41::SparseDecodeV41DirectScheduler::run<T>(p);
            return;
        }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        const int token = blockIdx.z;
        if (p.v4_csa) {
            const FusedRow row{csa::row_task(p, token, 0), &p.fused, token};
            if (csa::try_run(row, -1)) return;
        }
        const auto row = flashmla::dsa::v41::make_sparse_decode_v41_task<V40CheckedRow>(
            p, make_int4(p.b, 0, p.b, 0), 0, token, 0);
        flashmla::dsa::v41::sparse_wi_tile_driver<V40CheckedRow>(row, 0);
#endif
    }
};

template<bool Norm, bool PerTokenScale>
bool run_fused_norm_rope_attn_rope_cast_decode_native_wi_impl(
    const Params& params, const SplitKVParams& split) {
    using T = FusedNativeDecodeTraits<Norm, PerTokenScale>;
    FusedNativeDecodeParams p{};
    init_fused_decode<128>(p, params, 528, 288, true, &split);
    init_direct_output<128>(p, params);
    p.fused = params;
    if constexpr (!Norm && PerTokenScale) {
        if (params.cache_bytes == 584) {
            if (p.b < 1 || p.b > 65535 || p.num_blocks <= 0 || p.q_batch_stride <= 0 ||
                (p.extra_k_ptr && (p.extra_num_blocks <= 0 || p.extra_topk <= 0)) ||
                int64_t(p.topk) + p.extra_topk > INT_MAX - 128 ||
                !(p.scale_softmax_log2 > 1e-3f && p.scale_softmax <= 1.f) ||
                !flashmla::dsa::sparse_decode_m128_index_tiles_supported(p) ||
                !flashmla::dsa::v41::sparse_decode_wg_v41_supported(
                    true, p.ngroups, p.page_block_size, p.extra_page_block_size)) return false;
            p.q_head_stride = 512;
            p.k_row_stride = p.extra_k_row_stride = 584;
            if (!p.extra_k_ptr) p.extra_topk = -1;
            p.num_sm_parts = p.b;
            // Output strides here count BF16 units, even for FP8 storage.
            p.v4_csa = csa::grid_size(p, 256) != 0;
            flashmla::dsa::v41::launch_sparse_decode_wg_v41_main<T>(p, params.stream);
            return true;
        }
    }

    if(!flashmla::dsa::v41::sparse_decode_v41_fp4_cache_offset32(p)
        || !flashmla::dsa::v41::sparse_decode_v41_direct_grid_gate(p)) return false;
    TORCH_CHECK(params.mode == FwdMode::Decode && params.arch == 89 && params.h_q == 128
        && params.enable_q_norm == Norm && params.extra_fp4);
    TORCH_CHECK(params.wv_group_size == 8 && params.n_wv_group == 16);
    TORCH_CHECK(params.stride_q_s_q % 8 == 0 && reinterpret_cast<uintptr_t>(params.q) % 16 == 0);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(params.out_fp8) % 16 == 0);

    flashmla::dsa::v41::launch_sparse_decode_wg_v41_main<T>(p, params.stream);

    const auto c = make_fused_combine<128, PerTokenScale>(params, split);
    combine::run_fused_norm_rope_attn_rope_cast_combine_kernel(c);
    return true;
}

template<bool Norm>
bool run_fused_norm_rope_attn_rope_cast_decode_native_wi(
    const Params& params, const SplitKVParams& split) {
    if (params.per_token_scale) {
        return run_fused_norm_rope_attn_rope_cast_decode_native_wi_impl<Norm, true>(params, split);
    }
    return run_fused_norm_rope_attn_rope_cast_decode_native_wi_impl<Norm, false>(params, split);
}

template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Decode, 128, false, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Decode, 128, true, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Decode, 128, false, true>(const Params&);
template bool run_fused_norm_rope_attn_rope_cast_decode_native_wi<false>(const Params&, const SplitKVParams&);
template void run_fused_norm_rope_attn_rope_cast_fwd_kernel<FwdMode::Decode, 128, true, true>(const Params&);
template bool run_fused_norm_rope_attn_rope_cast_decode_native_wi<true>(const Params&, const SplitKVParams&);

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
