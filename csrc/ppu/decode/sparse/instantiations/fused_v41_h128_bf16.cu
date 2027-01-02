#include <type_traits>

#include "kerutils/common/api_compat.h"
#include "decode/sparse/sparse_decode_wg.cuh"
#include "sparse/fused_v41_wi.cuh"
#include "decode/sparse/fused_v41_params.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedNativeDecodeParams : Flash_fwd_params {
    core_attn::Params fused;
    bool v4_csa = false;
    bool v4_swa = false;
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
            cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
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
        store_fp8_channel4096(reinterpret_cast<float2*>(s.prob), t, sums, acc, rope(), []() {});
    }

    template<int Rows>
    static __device__ __forceinline__ void copy_aiu_swzl(void* dst, const void* src) {
        const auto target = cute::cast_smem_ptr_to_uint(dst);
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl.b16"
            " [%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %7;"
            :: "r"(target), "l"(src), "r"(64), "r"(Rows), "r"(1),
               "l"(uint64_t(128)), "l"(uint64_t(128 * Rows)), "r"(0) : "memory");
    }

    __device__ __forceinline__ void start_q_lo(csa::SwaStorage& s) const {
        const int wp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
        if (wp < 7) {
            const auto* src = static_cast<const uint8_t*>(q) + wp * 16384;
            auto* dst = wp < 6 ? reinterpret_cast<uint8_t*>(s.q) + wp * 16384
                               : reinterpret_cast<uint8_t*>(s.q_hi);
            copy_aiu_swzl<128>(dst, src);
        }
        cute::cp_async_fence();
    }

    static __device__ __forceinline__ void start_q_hi_ptr(csa::SwaStorage& s, const void* q_ptr, int /*anchor*/ = 0) {
        const int wp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
        if (wp == 7) {
            const auto* src = static_cast<const uint8_t*>(q_ptr) + 112 * 1024;
            auto* dst = reinterpret_cast<uint8_t*>(s.q_hi + 8192);
            copy_aiu_swzl<128>(dst, src);
        }
        cute::cp_async_fence();
    }

    __device__ __forceinline__ void start_q_hi(csa::SwaStorage& s) const {
        start_q_hi_ptr(s, q, token);
    }

    static __device__ __forceinline__ void prefetch_rope(const float* r, const Lane& t,
                                                         float4& c0, float4& c1, float4& s0, float4& s1) {
        const int slice = t.wg * 2 + int(t.lane >> 4);
        c0 = __ldg(reinterpret_cast<const float4*>(r + slice * 8));
        c1 = __ldg(reinterpret_cast<const float4*>(r + slice * 8 + 4));
        s0 = __ldg(reinterpret_cast<const float4*>(r + 32 + slice * 8));
        s1 = __ldg(reinterpret_cast<const float4*>(r + 32 + slice * 8 + 4));
    }

    static __device__ __forceinline__ void rotate_q_hi(csa::SwaStorage& s, const Lane& t,
                                                       const float4& c0, const float4& c1,
                                                       const float4& s0, const float4& s1) {
        const int slice = t.wg * 2 + int(t.lane >> 4);
        const float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        const unsigned h = t.w * 16u + (t.lane & 15u);
        const unsigned idx0 = unsigned(slice) * 256u + ((h * 2u) ^ ((h >> 2) & 7u));
        const unsigned idx1 = idx0 ^ 1u;
        auto* base = reinterpret_cast<uint4*>(s.q_hi + 8192);
        uint4 raw0 = base[idx0];
        uint4 raw1 = base[idx1];
        unsigned* w0 = reinterpret_cast<unsigned*>(&raw0);
        unsigned* w1 = reinterpret_cast<unsigned*>(&raw1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto bf0 = cutlass::platform::bit_cast<__nv_bfloat162>(w0[j]);
            const auto y0 = apply_rope(FLASH_MLA_BF1622FLOAT2(bf0), cs[j], sn[j]);
            w0[j] = cutlass::platform::bit_cast<unsigned>(FLASH_MLA_FLOAT22BF162_RN(y0));
            const auto bf1 = cutlass::platform::bit_cast<__nv_bfloat162>(w1[j]);
            const auto y1 = apply_rope(FLASH_MLA_BF1622FLOAT2(bf1), cs[j + 4], sn[j + 4]);
            w1[j] = cutlass::platform::bit_cast<unsigned>(FLASH_MLA_FLOAT22BF162_RN(y1));
        }
        base[idx0] = raw0;
        base[idx1] = raw1;
        t.sync();
    }

    template<class OnHiFree>
    __device__ __forceinline__ void store_fp8_channel4096(float2* peaks, const Lane& t, const float* sums,
                                                          float* acc, const float* r, OnHiFree on_hi_free) const {
        namespace paired = flashmla::dsa::paired;
        namespace fused = flashmla::fused_norm_rope_attn_rope_cast_fwd;
        auto frag = paired::output_fragment(acc);
        if (t.wg == 1) {
            const float c_lane = __ldg(r + t.lane);
            const float s_lane = -__ldg(r + 32 + t.lane);
            #pragma unroll
            for (int c = 24; c < 32; ++c) {
                const int pair = (c - 24) * 4 + (t.lane & 3);
                const float cv = __shfl_sync(0xffffffffu, c_lane, pair);
                const float sv = __shfl_sync(0xffffffffu, s_lane, pair);
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const auto xy = apply_rope(make_float2(frag(0, g, c), frag(1, g, c)), cv, sv);
                    frag(0, g, c) = xy.x;
                    frag(1, g, c) = xy.y;
                }
            }
        }
        float peak[2];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            float h0 = 0.f, h1 = 0.f, h2 = 0.f, h3 = 0.f;
            #pragma unroll
            for (int c = 0; c < 32; c += 2) {
                h0 = fmaxf(h0, fabsf(frag(0, g, c)));
                h1 = fmaxf(h1, fabsf(frag(1, g, c)));
                h2 = fmaxf(h2, fabsf(frag(0, g, c + 1)));
                h3 = fmaxf(h3, fabsf(frag(1, g, c + 1)));
            }
            const float lp = fmaxf(1e-4f, fmaxf(fmaxf(h0, h1), fmaxf(h2, h3)) * sums[g]);
            peak[g] = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(lp)));
        }
        const int warp = t.tid / 32;
        if (t.lane == 0) peaks[warp * 64] = make_float2(peak[0], peak[1]);
        t.sync();
        const auto other = peaks[(warp ^ 8) * 64];
        __ppu_sched_bound();
        on_hi_free();
        __ppu_sched_bound();
        const int64_t first_group = int64_t(token) * 16 + 2 * t.w;
        auto* dst = reinterpret_cast<uint2*>(params->out_fp8) + first_group * 512 + t.wg * 256;
        const float scale0 = fused::output::quant_scale(
            fmaxf(peak[0], other.x), fused::core_attn::OutputFormat::FP8, params->round_sf);
        const float scale1 = fused::output::quant_scale(
            fmaxf(peak[1], other.y), fused::core_attn::OutputFormat::FP8, params->round_sf);
        if (t.wg == 0 && t.lane == 0) {
            *reinterpret_cast<uint2*>(params->out_sf + first_group) =
                make_uint2(__float_as_uint(scale0), __float_as_uint(scale1));
        }
        const float eff_inv[2] = {sums[0] * __fdividef(1.f, scale0), sums[1] * __fdividef(1.f, scale1)};
        const bool odd = (t.lane & 1u) != 0u;
        const bool hi2 = (t.lane & 2u) != 0u;
        const uint32_t prmt_sel = odd ? 0x3276u : 0x5410u;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            auto* dst_g = dst + g * 512;
            const float inv = eff_inv[g];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                __ppu_sched_bound();
                const uint32_t p0 = fp8_pair_from_float(frag(0, g, k * 4 + 0) * inv, frag(1, g, k * 4 + 0) * inv);
                const uint32_t p1 = fp8_pair_from_float(frag(0, g, k * 4 + 1) * inv, frag(1, g, k * 4 + 1) * inv);
                const uint32_t p2 = fp8_pair_from_float(frag(0, g, k * 4 + 2) * inv, frag(1, g, k * 4 + 2) * inv);
                const uint32_t p3 = fp8_pair_from_float(frag(0, g, k * 4 + 3) * inv, frag(1, g, k * 4 + 3) * inv);
                const uint32_t a = p0 | (p1 << 16);
                const uint32_t b = p2 | (p3 << 16);
                const uint32_t a1 = __shfl_xor_sync(0xffffffffu, a, 1);
                const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b, 1);
                const uint32_t lo = __byte_perm(a, a1, prmt_sel);
                const uint32_t hi = __byte_perm(b, b1, prmt_sel);
                const uint32_t recv = __shfl_xor_sync(0xffffffffu, hi2 ? lo : hi, 2);
                const uint2 packed = make_uint2(hi2 ? recv : lo, hi2 ? hi : recv);
                dst_g[unsigned(k * 32) + t.lane] = packed;
            }
        }
    }

    template<class OnHiFree>
    __device__ __forceinline__ void store_swa(csa::SwaStorage& s, const Lane& t, const float* sums,
                                              float* acc, const float* r, OnHiFree on_hi_free) const {
        // Place peaks in the upper 12 KiB of s.q_hi+8192 (disjoint from s.stats[0..1023]
        // and from s.q_hi[0..8191], which start_q_lo already preloads for the next row).
        store_fp8_channel4096(s.peaks, t, sums, acc, r, on_hi_free);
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
        if (p.v4_swa) {
            const int ctas = int(gridDim.z);
            const int cta = int(blockIdx.z);
            const int per = p.b / ctas;
            const int rem = p.b % ctas;
            const int begin = cta * per + min(cta, rem);
            const int end = begin + per + (cta < rem);
            csa::run_swa_range<FusedRow>(begin, end, [&](int tok) {
                return FusedRow{csa::swa_row_task(p, tok, 0), &p.fused, tok};
            });
            return;
        }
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
            if (!p.v4_csa) {
                if (const int swa_ctas = csa::swa_grid_size(p, 256, 1)) {
                    p.v4_swa = true;
                    p.num_sm_parts = swa_ctas;
                }
            }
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
