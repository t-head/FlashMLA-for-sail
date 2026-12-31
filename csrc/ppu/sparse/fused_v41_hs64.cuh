#pragma once

#include <cstddef>
#include <type_traits>
#include "api/common.h"
#include "fused_v41_output.cuh"
#include "fused_v41_wi.cuh"
#include "decode/sparse/fused_v41_splitkv.cuh"
#include "decode/sparse/sparse_decode_wg_hs64.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

#if ACOMPUTE_VERSION == 10000
struct Sm80SignedFp8Table {
    uint16_t words[1 << 13];

    static constexpr uint8_t encode(uint32_t bits) {
        const uint32_t magnitude = bits & 0x7fffffffu;
        const uint32_t sign = (bits >> 24) & 0x80u;
        if (magnitude > 0x7f800000u) return 0x7f;
        if (magnitude >= 0x43e00000u) return uint8_t(sign | 0x7e);
        if (magnitude >= 0x3c800000u) {
            const uint32_t rounded = magnitude - 0x3c000000u + 0x7ffffu
                + ((magnitude >> 20) & 1u);
            return uint8_t(sign | (rounded >> 20));
        }
        if (magnitude <= 0x3a800000u) return uint8_t(sign);
        // Scale by the E4M3 subnormal quantum (2^-9) and round to even.
        const uint32_t shift = 141 - (magnitude >> 23);
        const uint32_t mantissa = (magnitude & 0x7fffffu) | 0x800000u;
        const uint32_t rounded = mantissa + (1u << (shift - 1)) - 1u
            + ((mantissa >> shift) & 1u);
        return uint8_t(sign | (rounded >> shift));
    }

    constexpr Sm80SignedFp8Table(bool zero_nan = false) : words{} {
        for (uint32_t key = 0; key < (1u << 13); ++key) {
            const uint32_t boundary = key << 19;
            const uint16_t tie = encode(boundary);
            const uint16_t successor = encode(boundary | 1u);
            words[key] = uint16_t((zero_nan && tie == 0x7f ? 0 : tie)
                | ((zero_nan && successor == 0x7f ? 0 : successor) << 8));
        }
    }
};

inline __device__ const Sm80SignedFp8Table kSm80SignedFp8Table{};
inline __device__ const Sm80SignedFp8Table kSm80ZeroNanFp8Table{true};

__forceinline__ __device__ uint8_t sm80_signed_fp8_from_float(
    float value, const uint16_t* table = kSm80SignedFp8Table.words) {
    const uint32_t bits = __float_as_uint(value);
    // Issue the lookup without waiting for the sticky-bit calculation.
    const uint32_t entry = __ldg(table + (bits >> 19));
    const uint32_t shift = uint32_t((bits & 0x7ffffu) != 0) * 8;
    return uint8_t(entry >> shift);
}

__forceinline__ __device__ uint32_t sm80_pack_saturating_pair(
    uint32_t x, uint32_t y, uint32_t packed_offset) {
    const uint32_t original_pair = __byte_perm(x, y, 0x7632);
    // The midpoint-up offset has zero low bits. Saturating the two
    // magnitude halfwords yields a bounded approximation for subnormals.
    const uint32_t magnitude = __vsubus2(original_pair & 0x7fff7fffu, packed_offset);
    uint32_t signed_pair;
    asm("ppu.lop3.b32 %0, %1, %2, %3, 0xca;"
        : "=r"(signed_pair) : "r"(0x00800080u), "r"(original_pair >> 8), "r"(magnitude >> 4));
    return signed_pair;
}

__forceinline__ __device__ uint32_t sm80_pack_four_saturating(
    const float* values, uint32_t packed_offset) {
    const uint32_t low = sm80_pack_saturating_pair(
        __float_as_uint(values[0]), __float_as_uint(values[1]), packed_offset);
    const uint32_t high = sm80_pack_saturating_pair(
        __float_as_uint(values[2]), __float_as_uint(values[3]), packed_offset);
    return __byte_perm(low, high, 0x6420);
}
#endif

template<bool PerTokenScale>
struct FusedHs64Params : Flash_fwd_mla_params {
    float rms_norm_eps;
    OutputFormat output_format = OutputFormat::FP8;
    bool round_sf = false;
    const int32_t* token_positions;
    const float* cos_sin_cache;
    uint8_t* out_fp8;
    uint32_t* out_sf;
    static constexpr bool per_token_scale = PerTokenScale;
    float* max_logits;
    int64_t stride_q_s_q;
    int64_t stride_out_sf_token;
    int64_t stride_out_sf_group;
    int64_t stride_out_sf_word;
    bool enable_q_norm = false;
    bool channel_output = false;  // Runtime format for FP8 kernels sharing FusedHs64Params<false>.
};

template<bool Norm, typename Base, bool WideOutput = false, bool SkipNextKPrefetch = false,
         bool PerTokenScale = false>
struct FusedHs64Traits : Base {
    static constexpr bool kVectorInt8PrefillOutput = false;
    using FusedParams = FusedHs64Params<PerTokenScale>;
    static constexpr bool kPerTokenScale = PerTokenScale;
    static constexpr bool kV32Prefill = Base::kIsPrefill && Base::kHeadDim == 576;
    static constexpr bool kV32NativeSwa = flashmla::dsa::hs64::kHs64V32NativeSwa<Base>;
    static constexpr bool kV32Layout = kV32Prefill || kV32NativeSwa;
    using SharedMemoryPlan = typename Base::SharedMemoryPlan;
    using SmemLayoutO_Half64x256 = typename Base::SmemLayoutO_Half;
    static constexpr bool kFusedHs64 = true;
    static constexpr bool kGenericPacked = false;
    static constexpr bool kFusedDirectQueries = false;
    static constexpr bool kSm89Bf16Output = false;
    static constexpr bool kFixedOutputFormat = false;
    static constexpr OutputFormat kOutputFormat = OutputFormat::FP8;
    static constexpr bool kSkipNextKPrefetch = SkipNextKPrefetch;
    static constexpr bool kPersistentPrefillQueries = false;
    static constexpr bool kSinglePrefillPair = false;
    static constexpr bool kVectorPrefillOutput = false;
    static constexpr bool kAlignedQWithSink = false;
    static constexpr bool kMidQSaturatingPack = false;
    static constexpr int kFixedPrefillBlocks = 0;
    static constexpr bool kCachePrefillRope = false;
    static constexpr bool kDeferPrefillSink = false;
    static constexpr bool kSwaPairedSoftmax = false;
    static constexpr bool kSwaAllShort = false;
    static constexpr bool kFusedPackedFp4 =
        Base::kExtraFP4 && flashmla::dsa::hs64::kPackedMain<Base> != 0;
    // Native PV register coordinates differ; SM80 rotates adjacent columns
    // from the common output tile after staging its accumulators.
    static constexpr bool kRegisterOutputRope = kFusedPackedFp4 && Base::kArch == 89;
    static constexpr bool kCacheRms = Norm && kFusedPackedFp4 &&
        flashmla::dsa::hs64::kPackedMain<Base> == 128;
    static_assert(!kFusedPackedFp4 ||
                  (WideOutput && !Base::kIsPrefill && !Base::kHasExtraKTile && !Base::kParkQ5Fragment));
    static constexpr int kQBarrierThreads = Base::kIsPrefill ? Base::kQBarrierThreads : Base::NUM_THREADS;
    static constexpr size_t kNormScratchOffset = Base::kIsPrefill && Base::kParkQ5Fragment ? 200192
        : offsetof(SharedMemoryPlan, smem_cross_n_reduction)
            + sizeof(((SharedMemoryPlan*)nullptr)->smem_cross_n_reduction);
    static constexpr size_t kNormOffset = kNormScratchOffset + 512 * sizeof(float);
    static constexpr size_t kNormEnd = kNormOffset + 64 * sizeof(float);
    static constexpr size_t kPrefillRopeOffset = kNormEnd;
    static constexpr size_t kPrefillSinkOffset = kPrefillRopeOffset + 128 * sizeof(float);
    static_assert(sizeof(SharedMemoryPlan) == (kV32Layout ? 253952 : 262144));
    static_assert(!Base::kParkQ5Fragment || offsetof(SharedMemoryPlan, barriers_K1)
        + sizeof(((SharedMemoryPlan*)nullptr)->barriers_K1) <= kNormScratchOffset);
    static_assert(kNormEnd <= offsetof(SharedMemoryPlan, smem_sP));
    static_assert(!Base::kIsPrefill || kPrefillSinkOffset + 64 * sizeof(float)
                  <= offsetof(SharedMemoryPlan, smem_sP));
    static_assert(offsetof(SharedMemoryPlan, smem_sQ) == 0);
    static_assert(offsetof(SharedMemoryPlan, smem_sK) == (kV32Layout ? 73728 : 65536));
    static_assert(!Base::kIsPrefill || offsetof(SharedMemoryPlan, smem_valid_indices) ==
        (kV32Prefill ? offsetof(SharedMemoryPlan, smem_sP) + sizeof(((SharedMemoryPlan*)nullptr)->smem_sP)
                     : (Base::kParkQ5Fragment ? 199168 : 221184)));
    static_assert(offsetof(SharedMemoryPlan, smem_sP) == (kV32Layout ? 229376 : 204800));
    static_assert(kV32Layout || offsetof(SharedMemoryPlan, smem_even_high) == 229376);
    static_assert(cosize_v<SmemLayoutO_Half64x256> * sizeof(float) == 65536);
    static_assert(Base::kBlockM == 64 && Base::kBlockN == 64 && Base::NUM_THREADS == 512);
    static_assert(Base::kUsePairedCubes == ((Base::kIsPrefill || kV32NativeSwa) && Base::kArch == 89)
                  && Base::kUsePv2x4);

    static __forceinline__ __device__ int q_offset(int row, int dim) {
        if constexpr (kV32Layout) {
            // Only the first eight Q tiles belong to paired cubes.
            if (dim >= 512) return native_offset<64>(row, dim);
        }
        if constexpr (Base::kUsePairedCubes) return paired_q_offset<64>(row, dim);
        else return native_offset<64>(row, dim);
    }

    static __forceinline__ __device__ float* prefill_rope_slot(int batch_idx) {
        extern __shared__ char wksp_buf[];
        // The persistent CTA prefetches the following row before storing the
        // current row. Keep both coefficient rows available across that overlap.
        return reinterpret_cast<float*>(wksp_buf + kPrefillRopeOffset) + (batch_idx & 1) * 64;
    }

    static __forceinline__ __device__ void cache_prefill_sink(
        const Flash_fwd_mla_params& params, int tidx) {
        if (params.attn_sink_ptr != nullptr && tidx < 64) {
            extern __shared__ char wksp_buf[];
            auto* sink_logits = reinterpret_cast<float*>(wksp_buf + kPrefillSinkOffset);
            sink_logits[tidx] = __ldg(params.attn_sink_ptr + tidx);
        }
    }

    template<typename T>
    static constexpr bool kUsePrefillRopeCache = T::kCachePrefillRope
        || (Base::kIsPrefill && Base::kArch == 80 && !Norm && !kPerTokenScale);

    template<typename T>
    static __forceinline__ __device__ void prefetch_prefill_rope(
        const FusedParams& fused, int batch_idx, int tidx) {
        if constexpr (kUsePrefillRopeCache<T>) {
            static_assert(kPrefillRopeOffset + 128 * sizeof(float)
                          <= offsetof(SharedMemoryPlan, smem_sP));
            if (tidx < 64) {
                const int position = __ldg(fused.token_positions + batch_idx);
                const float* rope = fused.cos_sin_cache + int64_t(position) * 64;
                __ppu_pipeline_memcpy_async_zfill(prefill_rope_slot(batch_idx) + tidx,
                    rope + tidx, sizeof(float), 0, 1);
            }
        }
    }

    template<typename T>
    static __forceinline__ __device__ const float* q_rope(
        const FusedParams& fused, int batch_idx) {
        if constexpr (kUsePrefillRopeCache<T>) {
            return prefill_rope_slot(batch_idx);
        } else {
            const int position = __ldg(fused.token_positions + batch_idx);
            return fused.cos_sin_cache + int64_t(position) * 64;
        }
    }

    template<typename T>
    static __forceinline__ __device__ float rope_coeff(const float* rope, int i) {
        if constexpr (kUsePrefillRopeCache<T>) return rope[i];
        else return __ldg(rope + i);
    }

    template<typename T>
    static __forceinline__ __device__ void issue_v32_q(
        const typename T::InputT* src, typename T::InputT* dst, int tidx) {
        if constexpr (T::kQBarrierThreads == 512 && T::kUsePairedCubes) {
            // Four paired cubes and the native Q8 cube.
            constexpr int tile = 64 * 64;
            const int row = tidx % 64;
            const int col = (tidx / 64) * 8;
            const auto* src0 = src + (col / 16) * (64 * 16) + row * 16 + col % 16;
            auto* dst0 = dst + paired_q_offset<64>(row, col);
            auto issue_atom = [](const typename T::InputT* source, typename T::InputT* destination) {
                PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                    *reinterpret_cast<const cute::uint128_t*>(source),
                    *reinterpret_cast<cute::uint128_t*>(destination));
            };
            cute::for_each(cute::make_seq<4>{}, [&](auto pair) {
                constexpr int base = decltype(pair)::value * 2 * tile;
                issue_atom(src0 + base, dst0 + base);
                issue_atom(src0 + base + tile, dst0 + base + 512);
            });
            issue_atom(src0 + 8 * tile, dst + native_offset<64>(row, 512 + col));
        } else {
            #pragma unroll
            for (int chunk = tidx; chunk < 64 * (T::kHeadDim / 8); chunk += T::kQBarrierThreads) {
                const int row = chunk % 64;
                const int dim = (chunk / 64) * 8;
                PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                    *reinterpret_cast<const cute::uint128_t*>(src + (dim / 16) * (64 * 16) + row * 16 + dim % 16),
                    *reinterpret_cast<cute::uint128_t*>(dst + q_offset(row, dim)));
            }
        }
    }

    template<typename T, typename TensorQ>
    static __forceinline__ __device__ void load_fused_q(
        const Flash_fwd_mla_params& params, int batch_idx, int, int,
        TensorQ& sQ, int tidx, int, __mbarrier_t* barrier_Q) {
        extern __shared__ char wksp_buf[];
        const auto& fused = static_cast<const FusedParams&>(params);
        auto* partials = reinterpret_cast<float*>(wksp_buf + kNormScratchOffset);
        auto* norm = reinterpret_cast<float*>(wksp_buf + kNormOffset);
        const int row = tidx % 64;
        const int part = tidx / 64;
        const auto* src = static_cast<const typename T::InputT*>(fused.q_ptr)
            + int64_t(batch_idx) * fused.stride_q_s_q;
        auto* dst = cute::raw_pointer_cast(sQ.data());
        if constexpr (kV32NativeSwa) {
            issue_v32_q<T>(src, dst, tidx);
            prefetch_prefill_rope<T>(fused, batch_idx, tidx);
            cutlass::arch::cpasync_barrier_arrive_noinc(barrier_Q);
            return;
        } else if constexpr (!Base::kIsPrefill) {
            // The packed decode launcher checks alignment for every token.
            // Its unpaired Q tile uses the native swizzle of the FP8 decoder.
            const int head_pair = (tidx / 2) % 64;
            // Pair the source halves. Even then odd heads preserve the eight-lane bank spread.
            const int paired_head = (head_pair & ~7) | ((head_pair & 3) << 1) | ((head_pair & 4) >> 2);
            #pragma unroll
            for (int chunk = tidx; chunk < 64 * 64; chunk += Base::NUM_THREADS) {
                const int head = kFusedPackedFp4 ? paired_head : chunk % 64;
                const int dim = kFusedPackedFp4
                    ? (chunk / 128) * 16 + (chunk % 2) * 8 : (chunk / 64) * 8;
                PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                    *reinterpret_cast<const cute::uint128_t*>(src + (dim / 16) * (64 * 16) + head * 16 + dim % 16),
                    *reinterpret_cast<cute::uint128_t*>(dst + q_offset(head, dim)));
            }
            prefetch_prefill_rope<T>(fused, batch_idx, tidx);
            cutlass::arch::cpasync_barrier_arrive_noinc(barrier_Q);
            return;
        }
        if (T::kAlignedQWithSink || (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
            // The barrier counts the Q loaders. RMS and RoPE follow its wait
            // in finish_fused_q, so raw Q copy overlaps other work.
            if(tidx < T::kQBarrierThreads) {
                if constexpr (kV32Prefill) {
                    issue_v32_q<T>(src, dst, tidx);
                } else {
                    constexpr bool kCoalesceQ = WideOutput &&
                        (flashmla::dsa::hs64::kHs64PrefillGroupedQueries<T> || T::kAlignedQWithSink) &&
                        (!Norm || T::kPersistentPrefillQueries);
                    static_assert(!T::kPersistentPrefillQueries || kCoalesceQ);
                    constexpr int kCopyStep = T::kPersistentPrefillQueries ? 16 : 8;
                    const int head_pair = (tidx / 2) % 64;
                    // Pair the source halves. Even then odd heads preserve the eight-lane bank spread.
                    const int copy_row = kCoalesceQ
                        ? ((head_pair & ~7) | ((head_pair & 3) << 1) | ((head_pair & 4) >> 2)) : row;
                    const int dim_begin = kCoalesceQ ? (tidx / 128) * 16 + (tidx % 2) * 8 : (tidx / 64) * 128;
                    #pragma unroll
                    for(int i = 0; i < 128; i += kCopyStep) {
                        const int dim = dim_begin + (kCoalesceQ ? i * 4 : i);
                        PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                            *reinterpret_cast<const cute::uint128_t*>(src + (dim / 16) * (64 * 16) + copy_row * 16 + dim % 16),
                            *reinterpret_cast<cute::uint128_t*>(dst + q_offset(copy_row, dim)));
                    }
                }
                prefetch_prefill_rope<T>(fused, batch_idx, tidx);
                cutlass::arch::cpasync_barrier_arrive_noinc(barrier_Q);
            }
            return;
        }
        const int position = __ldg(fused.token_positions + batch_idx);
        const float* rope = fused.cos_sin_cache + int64_t(position) * 64;
        const bool aligned = (reinterpret_cast<uintptr_t>(src) & 15) == 0;
        float sum = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < cute::ceil_div(Base::kHeadDim, 128); ++k) {
            const int dim = (part + k * 8) * 16;
            if constexpr (kV32Prefill) {
                if (dim >= Base::kHeadDim) break;
            }
            const int offset = (dim / 16) * (64 * 16) + row * 16;
            uint4 raw[2]{};
            if(aligned) {
                raw[0] = __ldg(reinterpret_cast<const uint4*>(src + offset));
                raw[1] = __ldg(reinterpret_cast<const uint4*>(src + offset + 8));
            } else {
                auto* elements = reinterpret_cast<typename T::InputT*>(raw);
                #pragma unroll
                for(int j = 0; j < 16; ++j) elements[j] = src[offset + j];
            }
            const auto* elements = reinterpret_cast<const typename T::InputT*>(raw);
            alignas(16) typename T::InputT packed[16];
            #pragma unroll
            for(int j = 0; j < 16; j += 2) {
                float2 x{float(elements[j]), float(elements[j + 1])};
                if constexpr(Norm) {
                    sum = fmaf(x.x, x.x, sum);
                    sum = fmaf(x.y, x.y, sum);
                }
                constexpr int rope_start = Base::kHeadDim - 64;
                if(dim >= rope_start) {
                    const int pair = (dim + j - rope_start) / 2;
                    x = apply_rope(x, __ldg(rope + pair), __ldg(rope + 32 + pair));
                }
                packed[j] = typename T::InputT(x.x);
                packed[j + 1] = typename T::InputT(x.y);
            }
            #pragma unroll
            for(int half = 0; half < 2; ++half) {
                const int offset = q_offset(row, dim + half * 8);
                *reinterpret_cast<uint4*>(dst + offset) = reinterpret_cast<const uint4*>(packed)[half];
            }
        }
        if constexpr (T::kCacheRms) {
            partials[row * 8 + (part ^ (row & 7))] = sum;
        } else {
            if constexpr(Norm) partials[tidx] = sum;
            __syncthreads();
            if constexpr(Norm) {
                if(tidx < 64) {
                    const float s01 = partials[tidx] + partials[64 + tidx];
                    const float s23 = partials[128 + tidx] + partials[192 + tidx];
                    const float s45 = partials[256 + tidx] + partials[320 + tidx];
                    const float s67 = partials[384 + tidx] + partials[448 + tidx];
                    const float sqr = (s01 + s23) + (s45 + s67);
                    norm[tidx] = rsqrtf(sqr / 512.0f + fused.rms_norm_eps);
                }
            }
            __syncthreads();
        }
        prefetch_prefill_rope<T>(fused, batch_idx, tidx);
        if(tidx < T::kQBarrierThreads) cutlass::arch::cpasync_barrier_arrive_noinc(barrier_Q);
    }

    template<typename T, typename TensorQ>
    static __forceinline__ __device__ void finish_fused_q(
        const Flash_fwd_mla_params& params, int batch_idx, TensorQ& sQ, int tidx) {
        const auto& fused = static_cast<const FusedParams&>(params);
        const auto* src = static_cast<const typename T::InputT*>(fused.q_ptr)
            + int64_t(batch_idx) * fused.stride_q_s_q;
        if (!T::kAlignedQWithSink && (reinterpret_cast<uintptr_t>(src) & 15) != 0) return;
        extern __shared__ char wksp_buf[];
        auto* partials = reinterpret_cast<float*>(wksp_buf + kNormScratchOffset);
        auto* norm = reinterpret_cast<float*>(wksp_buf + kNormOffset);
        auto* dst = cute::raw_pointer_cast(sQ.data());
        const int row = tidx % 64;
        const int part = tidx / 64;
        const float* rope = q_rope<T>(fused, batch_idx);
        if constexpr (!Norm && (kV32Prefill || flashmla::dsa::hs64::kHs64PrefillGroupedQueries<T> ||
                                kFusedPackedFp4 || (Base::kIsPrefill && Base::kArch == 80) ||
                                (PerTokenScale && T::kFusedDirectQueries))) {
            // Split the 64 RoPE dimensions across both warpgroups.
            constexpr int rope_start = Base::kHeadDim - 64;
            const int dim = rope_start + part * 8;
            auto* chunk = reinterpret_cast<uint4*>(dst + q_offset(row, dim));
            const uint4 raw = *chunk;
            const auto* elements = reinterpret_cast<const typename T::InputT*>(&raw);
            alignas(16) typename T::InputT packed[8];
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int pair = (dim + j - rope_start) / 2;
                const float2 x = apply_rope(float2{float(elements[j]), float(elements[j + 1])},
                    rope_coeff<T>(rope, pair), rope_coeff<T>(rope, 32 + pair));
                packed[j] = typename T::InputT(x.x);
                packed[j + 1] = typename T::InputT(x.y);
            }
            *chunk = *reinterpret_cast<const uint4*>(packed);
            // Direct queries publish both warpgroups' rotated Q before MMA.
            if constexpr (T::kFusedDirectQueries) __syncthreads();
            return;
        }
        constexpr bool kDualRmsAccum = T::kCacheRms;
        // Split each 64-column slice across all 512 threads. Each thread
        // rotates the tail values it already loaded for the RMS sum.
        constexpr int kRmsChunk = T::kCacheRms ? 8 : 16;
        const int first = T::kCacheRms ? q_offset(row & 63, (part & 7) * 8) : 0;
        auto rms_offset = [&](int slice, int half) {
            if constexpr (T::kCacheRms) {
                static_assert(T::kBlockM == 64 && T::kHeadDim == 512);
                // All eight slices have the same column swizzle for this thread.
                if constexpr (T::kUsePairedCubes) {
                    return first + (slice & ~1) * (64 * 64) + (slice & 1) * 512;
                } else {
                    return first + slice * (64 * 64);
                }
            } else {
                return q_offset(row, (part + slice * 8) * 16 + half * 8);
            }
        };
        float sum = 0.0f;
        float odd_sum = 0.0f;
        #pragma unroll
        for(int k = 0; k < 64 / kRmsChunk; ++k) {
            const int dim = (part + k * 8) * kRmsChunk;
            alignas(16) typename T::InputT elements[kRmsChunk];
            #pragma unroll
            for(int half = 0; half < kRmsChunk / 8; ++half) {
                reinterpret_cast<uint4*>(elements)[half] = *reinterpret_cast<const uint4*>(
                    dst + rms_offset(k, half));
            }
            if constexpr(Norm) {
                #pragma unroll
                for(int j = 0; j < kRmsChunk; j += 2) {
                    const float2 x{float(elements[j]), float(elements[j + 1])};
                    sum = fmaf(x.x, x.x, sum);
                    if constexpr (kDualRmsAccum) odd_sum = fmaf(x.y, x.y, odd_sum);
                    else sum = fmaf(x.y, x.y, sum);
                }
            }
            if(T::kCacheRms ? k == 7 : dim >= 448) {
                alignas(16) typename T::InputT packed[kRmsChunk];
                #pragma unroll
                for(int j = 0; j < kRmsChunk; j += 2) {
                    const int pair = T::kCacheRms ? (part & 7) * 4 + j / 2 : (dim + j - 448) / 2;
                    const float2 x = apply_rope(float2{float(elements[j]), float(elements[j + 1])},
                        rope_coeff<T>(rope, pair), rope_coeff<T>(rope, 32 + pair));
                    packed[j] = typename T::InputT(x.x);
                    packed[j + 1] = typename T::InputT(x.y);
                }
                #pragma unroll
                for(int half = 0; half < kRmsChunk / 8; ++half) {
                    *reinterpret_cast<uint4*>(dst + rms_offset(k, half))
                        = reinterpret_cast<const uint4*>(packed)[half];
                }
            }
        }
        if constexpr (T::kCacheRms) {
            partials[row * 8 + (part ^ (row & 7))] = sum + odd_sum;
        } else if constexpr (Norm) {
            partials[tidx] = kDualRmsAccum ? sum + odd_sum : sum;
            __syncthreads();
            if(tidx < 64) {
                const float s01 = partials[tidx] + partials[64 + tidx];
                const float s23 = partials[128 + tidx] + partials[192 + tidx];
                const float s45 = partials[256 + tidx] + partials[320 + tidx];
                const float s67 = partials[384 + tidx] + partials[448 + tidx];
                const float sqr = (s01 + s23) + (s45 + s67);
                norm[tidx] = rsqrtf(sqr / 512.0f + fused.rms_norm_eps);
            }
        }
        // These paths publish Q and the RMS factors at the prolog barrier.
        if constexpr (!kFusedPackedFp4 && !T::kPersistentPrefillQueries) __syncthreads();
    }

    static __forceinline__ __device__ float q_rms_factor(
        const float4* partials, int head, float epsilon) {
        // XOR permutes the eight partials within the same balanced tree.
        const float4 low = partials[2 * head];
        const float4 high = partials[2 * head + 1];
        const float squared_sum = ((low.x + low.y) + (low.z + low.w))
                                + ((high.x + high.y) + (high.z + high.w));
        return rsqrtf(squared_sum / 512.0f + epsilon);
    }

    static __forceinline__ __device__ float2 load_rms(
        const Flash_fwd_mla_params& params, int idx_in_warpgroup) {
        extern __shared__ char wksp_buf[];
        const auto& fused = static_cast<const FusedParams&>(params);
        const auto* partials = reinterpret_cast<const float4*>(wksp_buf + kNormScratchOffset);
        const int row = flashmla::dsa::hs64::get_AorC_row_idx<Base::kAtomLayoutM>(0, idx_in_warpgroup);
        return {q_rms_factor(partials, row, fused.rms_norm_eps),
                q_rms_factor(partials, row + 8, fused.rms_norm_eps)};
    }

    template<typename T, typename TensorP>
    static __forceinline__ __device__ void scale_fused_scores(
        TensorP& rP, int idx_in_warpgroup, float2 q_norm) {
        if constexpr (T::kCacheRms) {
            #pragma unroll
            for (int i = 0; i < size(rP); ++i) {
                flashmla::dsa::hs64::hs64_acc<Base>(rP, i) *= (i & 2) ? q_norm.y : q_norm.x;
            }
        } else if constexpr (Norm) {
            extern __shared__ char wksp_buf[];
            const auto* norm = reinterpret_cast<const float*>(wksp_buf + kNormOffset);
            typename Base::TiledMma mma;
            auto thr = mma.get_slice(idx_in_warpgroup);
            Tensor identity = make_identity_tensor(Shape<_64, _64>{});
            Tensor coords = thr.partition_C(identity);
            static_assert(decltype(size(coords))::value == decltype(size(rP))::value);
            #pragma unroll
            for(int i = 0; i < size(rP); ++i) {
                const int row = get<0>(flashmla::dsa::hs64::hs64_acc<Base>(coords, i));
                flashmla::dsa::hs64::hs64_acc<Base>(rP, i) *= norm[row];
            }
        }
    }

    template<int Pairs, int Stride = 1, typename ReadPair>
    static __forceinline__ __device__ void store_fp8_pairs(
        uint16_t* dst, float inverse, ReadPair read_pair) {
        #pragma unroll
        for (int i = 0; i < Pairs; ++i) {
            const float2 value = read_pair(i);
            dst[i * Stride] = splitkv::fp8_pair_from_float(value.x * inverse, value.y * inverse);
        }
    }

#if ACOMPUTE_VERSION >= 10500
    // Each warpgroup owns all columns of its heads. Reuse the packed output
    // conversion and exchange only the scale partials needed by its layout.
    template<typename T, bool StoreScaleBytes = false, bool DirectPairs = false, bool BranchlessTranspose = false>
    static __forceinline__ __device__ void store_fused_output(
        const FusedParams& p, int query, const float* rope, float (&acc)[2][4][8],
        const float (&normalizers)[4], float* peaks, int pv_warp, int lane, int wg,
        bool publish_cta = false) {
        static_assert(T::kBlockM == 64 && T::kHeadDim == 512 && T::kArch == 89);
        using flashmla::dsa::hs64::hs64_scoped_barrier_sync;
        using flashmla::dsa::hs64::Hs64BarrierScope;
        constexpr int kRows = T::kBlockM;
        constexpr int kHeadDim = T::kHeadDim;
        constexpr unsigned full = 0xffffffffu;
        float cosine[4] = {}, sine[4] = {};
        // V3.2 applies RoPE to Q only. Its 512 value channels contain no RoPE suffix.
        const bool rotate = !kV32NativeSwa && pv_warp >= 6;
        if (rotate) {
            constexpr bool kWarpBlock32 = T::kHeadSplitWarpBlock32;
            const int first = (pv_warp & 1) * (kWarpBlock32 ? 16 : 4) + (lane & 3);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int pos = first + n * (kWarpBlock32 ? 4 : 8);
                cosine[n] = rope[pos];
                sine[n] = -rope[32 + pos];
            }
        }

        constexpr uint32_t kInfBits = 0x7f800000u;
        auto magnitude = [](float value) {
            return __float_as_int(value) & 0x7fffffff;
        };
        auto sanitize_magnitude = [&](float &value) {
            const int32_t abs_bits = magnitude(value);
            if (static_cast<uint32_t>(abs_bits) > kInfBits) {
                value = 0.f;
                return 0;
            }
            return abs_bits;
        };
        auto reduce_peak4 = [&](int32_t peak) {
            peak = max(peak, __shfl_xor_sync(full, peak, 1, 4));
            return max(peak, __shfl_xor_sync(full, peak, 2, 4));
        };

        if constexpr (T::kHeadSplitBf16Output) {
            // PV already owns disjoint adjacent pairs in the packed output layout.
            auto *out = reinterpret_cast<__ppu_bfloat162 *>(p.out_fp8) + int64_t(query) * kRows * kHeadDim / 2;
            const int lane_offset = 16 * (lane / 4) + (pv_warp / 2) * 512
                + (pv_warp & 1) * 4 + (lane & 3);
            auto store_bf16_groups = [&](auto rotate_group) {
                cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                    constexpr int group = decltype(group_id)::value;
                    constexpr int m = group / 2;
                    constexpr int row = 2 * (group % 2);
                    const float inv = normalizers[group];
                    auto *dst = out + (wg * 4 + group) * (8 * kHeadDim / 2) + lane_offset;
                    cute::for_each(cute::make_seq<4>{}, [&](auto column_id) {
                        constexpr int n = decltype(column_id)::value;
                        constexpr int offset = (n / 2) * 128 + (n & 1) * 8;
                        const float2 low{acc[m][n][row] * inv, acc[m][n][row + 1] * inv};
                        float2 high{acc[m][n][row + 4] * inv, acc[m][n][row + 5] * inv};
                        if constexpr (decltype(rotate_group)::value)
                            high = splitkv::apply_rope(high, cosine[n], sine[n]);
                        output::store_bf16(dst, offset, low);
                        output::store_bf16(dst, offset + 256, high);
                    });
                });
            };
            if (rotate) store_bf16_groups(std::true_type{});
            else store_bf16_groups(std::false_type{});
        } else if constexpr (T::kPerTokenScale) {
            const int32_t floor = magnitude(1e-4f);
            auto* group_peaks = peaks;
            using flashmla::dsa::hs64::hs64_warp_uniform;
            bool slow_path = false;
            if constexpr (T::kHeadSplitFusedNorm) {
                int32_t warp_raw_peak = 0;
                int32_t group_raw[4];
                bool norms_ok = true;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float nv = normalizers[g];
                    if (!(nv > 0.f && nv < 1e30f)) norms_ok = false;
                }
                const bool fast_norm = hs64_warp_uniform(__all_sync(full, norms_ok));
                auto scan_groups = [&](auto rotate_group) {
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        constexpr int m = group / 2;
                        constexpr int row = group % 2;
                        int32_t peak_x = 0, peak_y = 0, peak_u = 0, peak_v = 0;
                        cute::for_each(cute::make_seq<4>{}, [&](auto column_id) {
                            constexpr int n = decltype(column_id)::value;
                            const float lx = acc[m][n][row * 2];
                            const float ly = acc[m][n][row * 2 + 1];
                            float hx = acc[m][n][row * 2 + 4];
                            float hy = acc[m][n][row * 2 + 5];
                            if constexpr (decltype(rotate_group)::value) {
                                const float2 hi = splitkv::apply_rope(float2{hx, hy}, cosine[n], sine[n]);
                                hx = hi.x;
                                hy = hi.y;
                                acc[m][n][row * 2 + 4] = hx;
                                acc[m][n][row * 2 + 5] = hy;
                            }
                            peak_x = max(peak_x, magnitude(lx));
                            peak_y = max(peak_y, magnitude(ly));
                            peak_u = max(peak_u, magnitude(hx));
                            peak_v = max(peak_v, magnitude(hy));
                        });
                        const int32_t raw = max(max(peak_x, peak_y), max(peak_u, peak_v));
                        group_raw[group] = raw;
                        warp_raw_peak = max(warp_raw_peak, raw);
                    });
                };
                if (hs64_warp_uniform(rotate)) scan_groups(std::true_type{});
                else scan_groups(std::false_type{});

                const uint32_t warp_peak = __reduce_max_sync(full, static_cast<uint32_t>(warp_raw_peak));
                slow_path = !fast_norm || hs64_warp_uniform(warp_peak) >= kInfBits;
                if (__builtin_expect(slow_path, false)) {
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        constexpr int m = group / 2;
                        constexpr int row = group % 2;
                        const float inv = normalizers[group];
                        int32_t clean_peak = floor;
                        auto clean = [&](float &value) {
                            value *= inv;
                            clean_peak = max(clean_peak, sanitize_magnitude(value));
                        };
                        cute::for_each(cute::make_seq<4>{}, [&](auto column_id) {
                            constexpr int n = decltype(column_id)::value;
                            clean(acc[m][n][row * 2]);
                            clean(acc[m][n][row * 2 + 1]);
                            clean(acc[m][n][row * 2 + 4]);
                            clean(acc[m][n][row * 2 + 5]);
                        });
                        const uint32_t peak_bits = __reduce_max_sync(full, static_cast<uint32_t>(clean_peak));
                        if (lane == 0) group_peaks[(wg * 4 + group) * 8 + pv_warp] = __uint_as_float(peak_bits);
                    });
                } else {
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        const float scaled = __int_as_float(group_raw[group]) * normalizers[group];
                        const int32_t sp = max(floor, magnitude(scaled));
                        const uint32_t peak_bits = __reduce_max_sync(full, static_cast<uint32_t>(sp));
                        if (lane == 0) group_peaks[(wg * 4 + group) * 8 + pv_warp] = __uint_as_float(peak_bits);
                    });
                }
            } else {
                auto normalize_groups = [&](auto rotate_group) {
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        constexpr int m = group / 2;
                        constexpr int row = group % 2;
                        const float inv = normalizers[group];
                        int32_t peak_x = floor, peak_y = floor, peak_u = floor, peak_v = floor;
                        cute::for_each(cute::make_seq<4>{}, [&](auto column_id) {
                            constexpr int n = decltype(column_id)::value;
                            float2 lo{acc[m][n][row * 2] * inv, acc[m][n][row * 2 + 1] * inv};
                            float2 hi{acc[m][n][row * 2 + 4] * inv, acc[m][n][row * 2 + 5] * inv};
                            if constexpr (decltype(rotate_group)::value)
                                hi = splitkv::apply_rope(hi, cosine[n], sine[n]);
                            acc[m][n][row * 2] = lo.x;
                            acc[m][n][row * 2 + 1] = lo.y;
                            acc[m][n][row * 2 + 4] = hi.x;
                            acc[m][n][row * 2 + 5] = hi.y;
                            peak_x = max(peak_x, magnitude(lo.x));
                            peak_y = max(peak_y, magnitude(lo.y));
                            peak_u = max(peak_u, magnitude(hi.x));
                            peak_v = max(peak_v, magnitude(hi.y));
                        });
                        // Sign-cleared FP32 bits order magnitudes, with NaNs above infinity.
                        const int32_t peak = max(max(peak_x, peak_y), max(peak_u, peak_v));
                        uint32_t peak_bits = __reduce_max_sync(full, static_cast<uint32_t>(peak));
                        if (__builtin_expect(hs64_warp_uniform(peak_bits) > kInfBits, false)) {
                            int32_t clean_peak = floor;
                            auto clean = [&](float &value) {
                                clean_peak = max(clean_peak, sanitize_magnitude(value));
                            };
                            cute::for_each(cute::make_seq<4>{}, [&](auto column_id) {
                                constexpr int n = decltype(column_id)::value;
                                clean(acc[m][n][row * 2]);
                                clean(acc[m][n][row * 2 + 1]);
                                clean(acc[m][n][row * 2 + 4]);
                                clean(acc[m][n][row * 2 + 5]);
                            });
                            peak_bits = __reduce_max_sync(full, static_cast<uint32_t>(clean_peak));
                        }
                        if (lane == 0) group_peaks[(wg * 4 + group) * 8 + pv_warp] = __uint_as_float(peak_bits);
                    });
                };
                if (hs64_warp_uniform(rotate)) normalize_groups(std::true_type{});
                else normalize_groups(std::false_type{});
            }
            // A persistent SWA CTA can retire its shared operands here. Only
            // the peak buffer remains live until the next query's first barrier.
            if (publish_cta)
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, 512);
            else
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);

            float amax = group_peaks[wg * 32 + lane];
            #pragma unroll
            for (int distance = 1; distance <= 4; distance *= 2)
                amax = fmaxf(amax, __shfl_xor_sync(full, amax, distance, 8));
            const float scale = output::quant_scale(amax, OutputFormat::FP8, p.round_sf);
            const float inv = __fdividef(1.f, scale);
            if (pv_warp == 0 && (lane & 7) == 0) {
                const int group = wg * 4 + lane / 8;
                auto *scales = reinterpret_cast<float *>(p.out_sf);
                scales[int64_t(query) * p.stride_out_sf_token + group * p.stride_out_sf_group] = scale;
            }
            auto *out = p.out_fp8 + int64_t(query) * kRows * kHeadDim;
            if constexpr (T::kHeadSplitWarpBlock32) {
                const int head = lane / 4;
                const int t = lane & 3;
                const int base_block = (pv_warp / 2) * 32 + (pv_warp & 1) * 8 + head;
                cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                    constexpr int group = decltype(group_id)::value;
                    constexpr int m = group / 2;
                    constexpr int row = group % 2;
                    const float base_inv_scale = __shfl_sync(full, inv, group * 8);
                    const float inv_scale = (T::kHeadSplitFusedNorm && !slow_path)
                        ? (base_inv_scale * normalizers[group]) : base_inv_scale;
                    const int output_group = wg * 4 + group;
                    cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                        constexpr int side = decltype(side_id)::value;
                        constexpr int i = 2 * row + 4 * side;
                        const int block = base_block + 16 * side;
                        uint16_t packed[4];
                        store_fp8_pairs<4>(packed, inv_scale,
                            [&](int n) { return float2{acc[m][n][i], acc[m][n][i + 1]}; });
                        auto *pairs = reinterpret_cast<uint16_t *>(out + output_group * 4096 + block * 32) + t;
                        pairs[0] = packed[0];
                        pairs[4] = packed[1];
                        pairs[8] = packed[2];
                        pairs[12] = packed[3];
                    });
                });
            } else {
                const int lane_offset = 32 * (lane / 4) + (pv_warp / 2) * 1024
                    + (pv_warp & 1) * 8 + 2 * (lane & 3);
                cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                    constexpr int group = decltype(group_id)::value;
                    constexpr int m = group / 2;
                    constexpr int row = group % 2;
                    const float base_inv_scale = __shfl_sync(full, inv, group * 8);
                    const float inv_scale = (T::kHeadSplitFusedNorm && !slow_path)
                        ? (base_inv_scale * normalizers[group]) : base_inv_scale;
                    auto *base = reinterpret_cast<uint16_t *>(out + (wg * 4 + group) * 4096 + lane_offset);
                    cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                        constexpr int side = decltype(side_id)::value;
                        auto *dst = base + side * 256;
                        uint16_t packed[4];
                        constexpr int i = 2 * row + 4 * side;
                        store_fp8_pairs<4>(packed, inv_scale,
                            [&](int n) { return float2{acc[m][n][i], acc[m][n][i + 1]}; });
                        #pragma unroll
                        for (int n = 0; n < 4; ++n)
                            dst[(n / 2) * 128 + (n & 1) * 8] = packed[n];
                    });
                });
            }
        } else if constexpr (T::kHeadSplitWarpBlock32) {
            constexpr int kGroupElements = 8 * kHeadDim;
            auto *out = p.out_fp8 + int64_t(query) * kRows * kHeadDim;
            auto *scales = p.out_sf + int64_t(query) * p.stride_out_sf_token;
            const int head = lane / 4;
            const int t = lane & 3;
            const int base_block = (pv_warp / 2) * 32 + (pv_warp & 1) * 8 + head;
            const int32_t floor_bits = magnitude(1e-4f);
            int32_t local_peak[8];
            using flashmla::dsa::hs64::hs64_warp_uniform;
            float scale_inv[8];
            uint32_t exp_s0_all = 0;
            uint32_t exp_s1_all = 0;
            if constexpr (T::kHeadSplitFusedNorm) {
                int32_t warp_raw_peak = 0;
                bool norms_ok = true;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float nv = normalizers[g];
                    if (!(nv > 0.f && nv < 1e30f)) norms_ok = false;
                }
                const bool fast_norm = hs64_warp_uniform(__all_sync(full, norms_ok));
                // Fast path: fold positive finite normalizers into exact power-of-2 scale.inverse
                // (eliminates 64 FP32 FMULs/thread while staying bit-exact in IEEE-754).
                auto peak_blocks = [&](auto rotate_group) {
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        constexpr int m = group / 2;
                        cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                            constexpr int side = decltype(side_id)::value;
                            constexpr int slot = group * 2 + side;
                            constexpr int i = (group % 2) * 2 + side * 4;
                            int32_t peak0 = 0, peak1 = 0;
                            cute::for_each(cute::make_seq<4>{}, [&](auto column_id) {
                                constexpr int n = decltype(column_id)::value;
                                float x = acc[m][n][i];
                                float y = acc[m][n][i + 1];
                                if constexpr (decltype(rotate_group)::value && side == 1) {
                                    const float2 pair = splitkv::apply_rope(float2{x, y}, cosine[n], sine[n]);
                                    x = pair.x;
                                    y = pair.y;
                                    acc[m][n][i] = x;
                                    acc[m][n][i + 1] = y;
                                }
                                peak0 = max(peak0, magnitude(x));
                                peak1 = max(peak1, magnitude(y));
                            });
                            const int32_t peak = max(peak0, peak1);
                            local_peak[slot] = peak;
                            warp_raw_peak = max(warp_raw_peak, peak);
                        });
                    });
                };
                if (hs64_warp_uniform(rotate)) peak_blocks(std::true_type{});
                else peak_blocks(std::false_type{});

                uint32_t warp_peak = __reduce_max_sync(full, static_cast<uint32_t>(warp_raw_peak));
                const bool slow_path = !fast_norm || hs64_warp_uniform(warp_peak) >= kInfBits;
                if (__builtin_expect(slow_path, false)) {
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        constexpr int m = group / 2;
                        const float inv = normalizers[group];
                        cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                            constexpr int side = decltype(side_id)::value;
                            constexpr int slot = group * 2 + side;
                            constexpr int i = (group % 2) * 2 + side * 4;
                            int32_t clean = floor_bits;
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                acc[m][n][i] *= inv;
                                acc[m][n][i + 1] *= inv;
                                clean = max(clean, max(sanitize_magnitude(acc[m][n][i]),
                                                       sanitize_magnitude(acc[m][n][i + 1])));
                            }
                            local_peak[slot] = clean;
                        });
                    });
                }
                cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                    constexpr int group = decltype(group_id)::value;
                    const int output_group = wg * 4 + group;
                    const float g_norm = slow_path ? 1.f : normalizers[group];
                    cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                        constexpr int side = decltype(side_id)::value;
                        constexpr int slot = group * 2 + side;
                        const float raw_peak = __int_as_float(reduce_peak4(local_peak[slot]));
                        const float blk_peak = fmaxf(1e-4f, raw_peak * g_norm);
                        const auto scale = output::block32_scale(blk_peak, OutputFormat::FP8);
                        scale_inv[slot] = g_norm * scale.inverse;
                        if constexpr (StoreScaleBytes) {
                            if ((lane & 3) == 0) {
                                const int block = base_block + 16 * side;
                                auto *word = scales + int64_t(output_group) * p.stride_out_sf_group
                                    + int64_t(block / 4) * p.stride_out_sf_word;
                                reinterpret_cast<uint8_t*>(word)[head & 3] = static_cast<uint8_t>(scale.exponent);
                            }
                        } else {
                            const uint32_t exp_byte = static_cast<uint32_t>(static_cast<uint8_t>(scale.exponent));
                            if constexpr (side == 0) exp_s0_all |= exp_byte << (8 * group);
                            else                     exp_s1_all |= exp_byte << (8 * group);
                        }
                    });
                });
            } else {
                int32_t warp_raw_peak = floor_bits;
                auto normalize_blocks = [&](auto rotate_group) {
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        constexpr int m = group / 2;
                        const float inv = normalizers[group];
                        cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                            constexpr int side = decltype(side_id)::value;
                            constexpr int slot = group * 2 + side;
                            constexpr int i = (group % 2) * 2 + side * 4;
                            int32_t peak0 = floor_bits, peak1 = floor_bits;
                            cute::for_each(cute::make_seq<4>{}, [&](auto column_id) {
                                constexpr int n = decltype(column_id)::value;
                                float2 pair{acc[m][n][i] * inv, acc[m][n][i + 1] * inv};
                                if constexpr (decltype(rotate_group)::value && side == 1)
                                    pair = splitkv::apply_rope(pair, cosine[n], sine[n]);
                                acc[m][n][i] = pair.x;
                                acc[m][n][i + 1] = pair.y;
                                peak0 = max(peak0, magnitude(pair.x));
                                peak1 = max(peak1, magnitude(pair.y));
                            });
                            const int32_t peak = max(peak0, peak1);
                            local_peak[slot] = peak;
                            warp_raw_peak = max(warp_raw_peak, peak);
                        });
                    });
                };
                if (hs64_warp_uniform(rotate)) normalize_blocks(std::true_type{});
                else normalize_blocks(std::false_type{});

                uint32_t warp_peak = __reduce_max_sync(full, static_cast<uint32_t>(warp_raw_peak));
                if (__builtin_expect(hs64_warp_uniform(warp_peak) > kInfBits, false)) {
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        constexpr int m = group / 2;
                        cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                            constexpr int side = decltype(side_id)::value;
                            constexpr int slot = group * 2 + side;
                            constexpr int i = (group % 2) * 2 + side * 4;
                            int32_t clean = floor_bits;
                            #pragma unroll
                            for (int n = 0; n < 4; ++n)
                                clean = max(clean, max(sanitize_magnitude(acc[m][n][i]),
                                                       sanitize_magnitude(acc[m][n][i + 1])));
                            local_peak[slot] = clean;
                        });
                    });
                }
                cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                    constexpr int group = decltype(group_id)::value;
                    const int output_group = wg * 4 + group;
                    cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                        constexpr int side = decltype(side_id)::value;
                        constexpr int slot = group * 2 + side;
                        const int32_t blk_peak = reduce_peak4(local_peak[slot]);
                        const auto scale = output::block32_scale(__int_as_float(blk_peak), OutputFormat::FP8);
                        scale_inv[slot] = scale.inverse;
                        if constexpr (StoreScaleBytes) {
                            if ((lane & 3) == 0) {
                                const int block = base_block + 16 * side;
                                auto *word = scales + int64_t(output_group) * p.stride_out_sf_group
                                    + int64_t(block / 4) * p.stride_out_sf_word;
                                reinterpret_cast<uint8_t*>(word)[head & 3] = static_cast<uint8_t>(scale.exponent);
                            }
                        } else {
                            const uint32_t exp_byte = static_cast<uint32_t>(static_cast<uint8_t>(scale.exponent));
                            if constexpr (side == 0) exp_s0_all |= exp_byte << (8 * group);
                            else                     exp_s1_all |= exp_byte << (8 * group);
                        }
                    });
                });
            }
            if constexpr (!StoreScaleBytes) {
                // Pack 4 head exponents per word across h_local=0..3 for group=t using 4 shuffles total,
                // then issue all 16 packed scale words before the FP8 data stores to overlap traffic.
                const int h_local = head & 3;
                const int my_half = lane >> 4;
                uint32_t w0 = ((exp_s0_all >> (8 * t)) & 0xffu) << (8 * h_local);
                w0 |= __shfl_xor_sync(full, w0, 4, 16);
                w0 |= __shfl_xor_sync(full, w0, 8, 16);
                uint32_t w1 = ((exp_s1_all >> (8 * t)) & 0xffu) << (8 * h_local);
                w1 |= __shfl_xor_sync(full, w1, 4, 16);
                w1 |= __shfl_xor_sync(full, w1, 8, 16);
                if (h_local < 2) {
                    const int my_side = h_local;
                    const uint32_t out_word = my_side ? w1 : w0;
                    const int my_word = (pv_warp / 2) * 8 + (pv_warp & 1) * 2 + my_half + 4 * my_side;
                    scales[int64_t(wg * 4 + t) * p.stride_out_sf_group
                         + int64_t(my_word) * p.stride_out_sf_word] = out_word;
                }
            }
            cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                constexpr int group = decltype(group_id)::value;
                constexpr int m = group / 2;
                const int output_group = wg * 4 + group;
                cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                    constexpr int side = decltype(side_id)::value;
                    constexpr int slot = group * 2 + side;
                    constexpr int i = (group % 2) * 2 + side * 4;
                    const float inv_s = scale_inv[slot];
                    const int block = base_block + 16 * side;
                    const uint32_t p0 = splitkv::fp8_pair_from_float(acc[m][0][i] * inv_s, acc[m][0][i + 1] * inv_s);
                    const uint32_t p1 = splitkv::fp8_pair_from_float(acc[m][1][i] * inv_s, acc[m][1][i + 1] * inv_s);
                    const uint32_t p2 = splitkv::fp8_pair_from_float(acc[m][2][i] * inv_s, acc[m][2][i + 1] * inv_s);
                    const uint32_t p3 = splitkv::fp8_pair_from_float(acc[m][3][i] * inv_s, acc[m][3][i + 1] * inv_s);
                    if constexpr (DirectPairs) {
                        // Each lane already owns the two bytes at the same offset in each column group.
                        auto *pairs = reinterpret_cast<uint16_t*>(out + output_group * kGroupElements + block * 32) + t;
                        pairs[0] = p0;
                        pairs[4] = p1;
                        pairs[8] = p2;
                        pairs[12] = p3;
                    } else if constexpr (BranchlessTranspose) {
                        // Branchless 2x2 transpose across t = lane & 3: prevents compiler from splitting into divergent BBs.
                        const uint32_t m1 = 0u - static_cast<uint32_t>(t & 1);
                        const uint32_t m2 = 0u - static_cast<uint32_t>((t >> 1) & 1);
                        const uint32_t a02 = p0 | (p2 << 16);
                        const uint32_t a13 = p1 | (p3 << 16);
                        const uint32_t s1 = a13 ^ ((a02 ^ a13) & m1);
                        const uint32_t r1 = __shfl_xor_sync(full, s1, 1, 4);
                        const uint32_t r1_lo = r1 & 0xffffu;
                        const uint32_t r1_hi = r1 >> 16;
                        const uint32_t b0 = p0 | (r1_lo << 16);
                        const uint32_t c0 = r1_lo | (p1 << 16);
                        const uint32_t w0 = b0 ^ ((b0 ^ c0) & m1);
                        const uint32_t b1 = p2 | (r1_hi << 16);
                        const uint32_t c1 = r1_hi | (p3 << 16);
                        const uint32_t w1 = b1 ^ ((b1 ^ c1) & m1);
                        const uint32_t s2 = w1 ^ ((w0 ^ w1) & m2);
                        const uint32_t r2 = __shfl_xor_sync(full, s2, 2, 4);
                        const uint2 out64 = make_uint2(w0 ^ ((w0 ^ r2) & m2), r2 ^ ((r2 ^ w1) & m2));
                        reinterpret_cast<uint2*>(out + output_group * kGroupElements + block * 32)[t] = out64;
                    } else {
                        // 2x2 transpose across t = lane & 3 -> 4x fewer global stores (8x 64-bit uint2 instead of 32x 16-bit).
                        const uint32_t s1 = (t & 1) ? (p0 | (p2 << 16)) : (p1 | (p3 << 16));
                        const uint32_t r1 = __shfl_xor_sync(full, s1, 1, 4);
                        const uint32_t w0 = (t & 1) ? ((r1 & 0xffffu) | (p1 << 16)) : (p0 | ((r1 & 0xffffu) << 16));
                        const uint32_t w1 = (t & 1) ? ((r1 >> 16) | (p3 << 16)) : (p2 | ((r1 >> 16) << 16));
                        const uint32_t s2 = (t & 2) ? w0 : w1;
                        const uint32_t r2 = __shfl_xor_sync(full, s2, 2, 4);
                        const uint2 out64 = (t & 2) ? make_uint2(r2, w1) : make_uint2(w0, r2);
                        reinterpret_cast<uint2*>(out + output_group * kGroupElements + block * 32)[t] = out64;
                    }
                });
            });
        } else {
            auto* block_peaks = peaks;
            constexpr int kGroupElements = 8 * kHeadDim;
            constexpr int kBlocksPerGroup = kGroupElements / 32;
            const int head = lane / 4;
            const int warp_side = pv_warp & 1;
            const int first_block = (pv_warp / 2) * 32 + head;

            auto for_each_block = [&](auto body) {
                cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                    constexpr int group = decltype(group_id)::value;
                    cute::for_each(cute::make_seq<4>{}, [&](auto block_id) {
                        constexpr int part = decltype(block_id)::value;
                        constexpr int n = (part % 2) * 2;
                        constexpr int i = (group % 2) * 2 + (part / 2) * 4;
                        const int output_group = wg * 4 + group;
                        const int block = first_block + part * 8;
                        body(acc[group / 2][n] + i, acc[group / 2][n + 1] + i,
                             group, std::bool_constant<(part >= 2)>{}, n, output_group, block);
                    });
                });
            };

            auto publish_block_peaks = [&](auto rotate_group) {
                for_each_block([&](float *first, float *second, int group, auto high, int n,
                                   int output_group, int block) {
                    const float inv = normalizers[group];
                    float2 a{first[0] * inv, first[1] * inv};
                    float2 b{second[0] * inv, second[1] * inv};
                    if constexpr (decltype(rotate_group)::value && decltype(high)::value) {
                        a = splitkv::apply_rope(a, cosine[n], sine[n]);
                        b = splitkv::apply_rope(b, cosine[n + 1], sine[n + 1]);
                    }
                    // Missing magnitudes contribute zero, below the final Block32 floor.
                    const int32_t peak = max(max(sanitize_magnitude(a.x), sanitize_magnitude(a.y)),
                                             max(sanitize_magnitude(b.x), sanitize_magnitude(b.y)));
                    first[0] = a.x;
                    first[1] = a.y;
                    second[0] = b.x;
                    second[1] = b.y;
                    const float reduced = __int_as_float(reduce_peak4(peak));
                    if ((lane & 3) == 0)
                        block_peaks[2 * (output_group * kBlocksPerGroup + block) + warp_side] = reduced;
                });
            };
            if (rotate) publish_block_peaks(std::true_type{});
            else publish_block_peaks(std::false_type{});
            // Two PV warps contribute the two 16-byte halves of each output block.
            // The final PV barrier has retired all eight D-score rendezvous.
            if constexpr (T::kHeadSplitFixedWidth) {
                const int pair_barrier = 4 + flashmla::dsa::hs64::hs64_warp_uniform(threadIdx.x >> 6);
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(pair_barrier, 64);
            } else {
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            }

            auto *out = p.out_fp8 + int64_t(query) * kRows * kHeadDim;
            auto *scales = p.out_sf + int64_t(query) * p.stride_out_sf_token;
            for_each_block([&](const float *first, const float *second, int, auto, int,
                               int output_group, int block) {
                const float2 peaks = *reinterpret_cast<const float2 *>(
                    block_peaks + 2 * (output_group * kBlocksPerGroup + block));
                const float amax = fmaxf(1e-4f, fmaxf(peaks.x, peaks.y));
                const auto scale = output::block32_scale(amax, OutputFormat::FP8);
                auto *dst = reinterpret_cast<uint16_t *>(
                    out + output_group * kGroupElements + block * 32 + warp_side * 8 + 2 * (lane & 3));
                store_fp8_pairs<2, 8>(dst, scale.inverse, [&](int i) {
                    const auto* pair = i == 0 ? first : second;
                    return float2{pair[0], pair[1]};
                });
                if (warp_side == 0) {
                    // Four adjacent heads occupy the four scale bytes of an aligned word.
                    uint32_t word = scale.exponent << (8 * (head & 3));
                    word |= __shfl_xor_sync(full, word, 4, 16);
                    word |= __shfl_xor_sync(full, word, 8, 16);
                    if ((lane & 15) == 0)
                        scales[int64_t(output_group) * p.stride_out_sf_group
                            + int64_t(block / 4) * p.stride_out_sf_word] = word;
                }
            });
        }
    }
#endif

    template<typename T, typename TensorO>
    static __forceinline__ __device__ void store_fused_output(
        TensorO& rO, const float* rNorm, char* sO_addr,
        const Flash_fwd_mla_params& params, int batch_idx, int, int,
        int num_valid_seq_q, int warpgroup_idx, int idx_in_warpgroup) {
        static_assert(!WideOutput || kV32NativeSwa ||
            (Base::kIsPrefill && (Base::kGroupPrefillQueries || !Norm))
            || kFusedPackedFp4 || (!Norm && flashmla::dsa::hs64::kPackedMain<Base> == 128
                && flashmla::dsa::hs64::kWorklist<Base> != flashmla::dsa::hs64::Hs64Worklist::Batch)
            || (T::kFusedDirectQueries && !Norm && !Base::kIsPrefill
                && Base::kHeadDim == 512
                && Base::kV41FP8 && Base::kExtraFP4
                && !Base::kHasExtraKTile && !Base::kParkQ5Fragment));
        const auto& fused = static_cast<const FusedParams&>(params);
        const OutputFormat selected_format = T::kFixedOutputFormat ? T::kOutputFormat : fused.output_format;
        const bool bf16_output = !kPerTokenScale && (Base::kArch == 89 && T::kFusedDirectQueries
            ? T::kSm89Bf16Output : selected_format == OutputFormat::BF16);
        const OutputFormat output_format = Base::kArch == 80 ? selected_format : OutputFormat::FP8;
        const bool int8_output = output_format == OutputFormat::INT8;
        Tensor rowcol = make_tensor(rO.data(),
            flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<T>(rO.layout()));
        static_assert(decltype(size<0>(rowcol))::value == 4);
        static_assert(decltype(size<1>(rowcol))::value == 16);
        const bool deferred_sink = T::kDeferPrefillSink &&
            ((Base::kIsPrefill && Base::kArch == 89) || T::kAlignedQWithSink ||
             T::kSwaPairedSoftmax || params.attn_sink_ptr != nullptr);
        // The SM80 prefill caller already applies the sink scale and sets
        // all four rNorm entries to 1 before reaching this no-split hook.
        constexpr bool kSinkNormalizedInCaller =
            Base::kIsPrefill && Base::kArch == 80 && !Norm;
        if (!deferred_sink &&
            (!kSinkNormalizedInCaller || params.attn_sink_ptr == nullptr)) {
            #pragma unroll
            for(int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for(int ni = 0; ni < 16; ++ni) rowcol(mi, ni) /= rNorm[mi];
            }
        }
        typename T::TiledMmaPV mma;
        auto copy_c = make_tiled_copy_C(typename T::SmemCopyAtomOaccum{}, mma);
        auto thr = copy_c.get_slice(idx_in_warpgroup);
        Tensor src = thr.retile_S(rO);
        const int item = kFusedPackedFp4 ? idx_in_warpgroup : threadIdx.x;
        const int head = item % 64;
        const float* rope = nullptr;
        if constexpr (!kV32Layout) rope = q_rope<T>(fused, batch_idx);
        extern __shared__ char wksp_buf[];
        auto& plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);
        auto* sink_scales = T::kSwaPairedSoftmax
            ? reinterpret_cast<float*>(plan.smem_sP.data()) + warpgroup_idx * 64
            : reinterpret_cast<float*>(wksp_buf + kNormOffset);
        if constexpr (T::kDeferPrefillSink) {
            static_assert(!Norm && WideOutput);
            if (deferred_sink && item < 64) {
                // The prolog to the output epilogue published both WG sums.
                const float sum = plan.sL_reduction_wksp[head] + plan.sL_reduction_wksp[head + 128];
                float denominator = sum;
                if (params.attn_sink_ptr != nullptr) {
                    const auto* sink_logits = reinterpret_cast<const float*>(wksp_buf + kPrefillSinkOffset);
                    const float sink = sink_logits[head];
                    denominator += expf(sink - plan.smem_sM[head] * (float)M_LN2);
                }
                sink_scales[head] = sum == 0.0f || sum != sum ? __uint_as_float(0x7fc00000u)
                    : __fdividef(1.0f, denominator);
            }
        }
        if constexpr (kRegisterOutputRope) {
            static_assert(WideOutput && !T::kUsePairedCubes && T::kHeadDimV == 512 &&
                          T::kPvAtomLayoutM == 2 && T::kPvAtomLayoutN == 4);
            if (warpgroup_idx == 1) {
                // In the unpaired PV fragment, columns 448..511 occupy the
                // last four slots. Reuse each coefficient pair across four rows.
                const int pair = 8 * (idx_in_warpgroup / 64) + (idx_in_warpgroup & 3);
                const float cos0 = rope_coeff<T>(rope, pair);
                const float sin0 = -rope_coeff<T>(rope, 32 + pair);
                const float cos1 = rope_coeff<T>(rope, pair + 4);
                const float sin1 = -rope_coeff<T>(rope, 32 + pair + 4);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const float2 low = apply_rope(
                        float2{rowcol(mi, 12), rowcol(mi, 13)}, cos0, sin0);
                    const float2 high = apply_rope(
                        float2{rowcol(mi, 14), rowcol(mi, 15)}, cos1, sin1);
                    rowcol(mi, 12) = low.x;
                    rowcol(mi, 13) = low.y;
                    rowcol(mi, 14) = high.x;
                    rowcol(mi, 15) = high.y;
                }
            }
        }
        constexpr bool kNativeOutputLayout = WideOutput && T::kSinglePrefillPair
            && T::kAlignedQWithSink && Base::kIsPrefill && Base::kArch == 80
            && !Norm && !kPerTokenScale;
        // Keep the layout and packing choices independent for the multi-pair path.
        constexpr bool kVectorOutputLayout = kNativeOutputLayout || T::kVectorPrefillOutput || T::kVectorInt8PrefillOutput;
        static_assert(!T::kMidQSaturatingPack || (WideOutput && !T::kSinglePrefillPair &&
            T::kAlignedQWithSink && T::kDeferPrefillSink && Base::kIsPrefill &&
            Base::kArch == 80 && !Norm && !kPerTokenScale));
        static_assert(!T::kVectorPrefillOutput || (WideOutput && T::kAlignedQWithSink &&
            !T::kSinglePrefillPair && Base::kIsPrefill && Base::kArch == 80 &&
            !Norm && !kPerTokenScale));
        auto stage_half = [&](auto& half) {
            if constexpr (kVectorOutputLayout) {
                static_assert(!T::kUsePairedCubes && T::kPvAtomLayoutM == 2 && T::kPvAtomLayoutN == 4);
                const int h0 = flashmla::dsa::hs64::get_PV_row_idx<T>(0, idx_in_warpgroup);
                const int col0 = 32 * (idx_in_warpgroup >> 7)
                    + 16 * ((idx_in_warpgroup >> 6) & 1) + (idx_in_warpgroup & 3);
                auto* output_base = reinterpret_cast<float4*>(&half(h0, col0));
                // The rotated-row swizzle only uses h[2:0] and col[5:0].
                // Subsequent fragments advance in whole 8x64 atoms.
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int row_vectors = (mi & 1) * 128 + (mi >> 1) * 512;
                    #pragma unroll
                    for (int group = 0; group < 4; ++group) {
                        const float4 output{rowcol(mi, 4 * group), rowcol(mi, 4 * group + 1),
                                            rowcol(mi, 4 * group + 2), rowcol(mi, 4 * group + 3)};
                        output_base[row_vectors + group * 1024] = output;
                    }
                }
            } else if constexpr (T::kUsePairedCubes) {
                Tensor dst = thr.partition_D(half);
                #pragma unroll
                for(int j = 0; j < size<2>(dst); ++j) {
                    #pragma unroll
                    for(int i = 0; i < size<0>(dst); ++i) {
                        const int real_i = (i & 3) | ((j & 1) << 2);
                        const int real_j = (j & ~1) | (i >> 2);
                        cute::copy(copy_c, src(real_i, _, real_j), dst(i, _, j));
                    }
                }
            } else {
                Tensor dst = thr.partition_D(half);
                cute::copy(copy_c, src, dst);
            }
        };
        // P is retired after the final PV. Unlike RMS scratch, it cannot hold
        // the following query's prefetched norm partials during this epilogue.
        static_assert(sizeof(plan.smem_sP) >= (64 + 8) * sizeof(float));
        auto* group_partials = reinterpret_cast<float*>(plan.smem_sP.data());
        auto* group_scales = group_partials + 64;
        // The existing eight-lane Wv reduction also matches the channel4096
        // decode layout. Keep the inverse local and write each scale once.
        constexpr bool kLocalScale = kV32NativeSwa && kPerTokenScale && !Norm && WideOutput &&
            flashmla::dsa::hs64::kHs64V32PackedEven<T> && T::kFusedDirectQueries;
        auto flush_group_scales = [&] {
            if constexpr (kPerTokenScale && !Norm && !T::kVectorInt8PrefillOutput && !kLocalScale) {
                // Publish global SF with the final FP8 stores. The scale
                // publication barrier then has only shared-memory writes.
                if (threadIdx.x < 8)
                    reinterpret_cast<float*>(fused.out_sf)[int64_t(batch_idx) * fused.stride_out_sf_token
                        + int64_t(threadIdx.x) * fused.stride_out_sf_group] = group_scales[threadIdx.x];
            }
        };
        // Wide staging retires all 64 accumulator slots before either scan.
        constexpr bool kCacheProcessedOutput = PerTokenScale && WideOutput && !Norm &&
            !kFusedPackedFp4;
        constexpr bool kCacheOutputInverse = PerTokenScale && !Norm &&
            ((Base::kIsPrefill && T::kPersistentPrefillQueries) || T::kFusedDirectQueries);
        static_assert(!kCacheOutputInverse || WideOutput);
        float output_scale_inv;
        int output_cache_half = 0;
        auto quantize_half = [&](const auto& half, int tile_begin, auto scan_only) {
            if(item < 64 * 8 && head < num_valid_seq_q) {
                const int tile = item / 64 + tile_begin;
                alignas(16) float values[32];
                constexpr bool kZeroNanAtPack = (T::kSinglePrefillPair || T::kMidQSaturatingPack)
                    && T::kDeferPrefillSink && Base::kIsPrefill && Base::kArch == 80
                    && !Norm && !kPerTokenScale;
                const bool zero_nan_at_pack = kZeroNanAtPack && deferred_sink && tile < 14
                    && output_format == OutputFormat::FP8;
                if constexpr (kCacheProcessedOutput && !decltype(scan_only)::value) {
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) values[i] = rO(output_cache_half * 32 + i);
                } else {
                    if constexpr (WideOutput) {
                        // All load addresses can use the same 32-column tile start.
                        const int col = (tile & 7) * 32;
                        constexpr bool kReuseTileOffset = T::kCacheRms ||
                            (T::kCachePrefillRope && !kFusedPackedFp4) || T::kVectorPrefillOutput;
                        const int tile_offset = kReuseTileOffset
                            ? int(half.layout()(make_coord(head, col))) : 0;
                        if constexpr (kVectorOutputLayout) {
                            static_assert(kReuseTileOffset);
                            #pragma unroll
                            for (int i = 0; i < 32; i += 4) {
                                const float* chunk = cute::raw_pointer_cast(half.data()) + (tile_offset ^ i);
                                const float4 group = *reinterpret_cast<const float4*>(chunk);
                                const int first = (i & 16) + ((i & 15) / 4);
                                values[first] = group.x;
                                values[first + 4] = group.y;
                                values[first + 8] = group.z;
                                values[first + 12] = group.w;
                            }
                        } else {
                            #pragma unroll
                            for(int i = 0; i < 32; i += 4) {
                                const float* chunk;
                                if constexpr (kReuseTileOffset) {
                                    // The column increment changes no source bits of Swizzle<3,3,3>.
                                    chunk = cute::raw_pointer_cast(half.data()) + (tile_offset ^ i);
                                } else {
                                    chunk = &half(head, col + i);
                                }
                                *reinterpret_cast<float4*>(values + i) =
                                    *reinterpret_cast<const float4*>(chunk);
                            }
                        }
                    } else {
                        #pragma unroll
                        for(int i = 0; i < 32; ++i) values[i] = half(head, (tile & 7) * 32 + i);
                    }
                    if constexpr (T::kDeferPrefillSink) {
                        if (deferred_sink) {
                            const float factor = sink_scales[head];
                            if (zero_nan_at_pack) {
                                #pragma unroll
                                for (int i = 0; i < 32; ++i) values[i] *= factor;
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 32; ++i) {
                                    const float scaled = values[i] * factor;
                                    values[i] = scaled == scaled ? scaled : 0.0f;
                                }
                            }
                        }
                    }
                    if constexpr (!kV32Layout && !kRegisterOutputRope) {
                        if(tile >= 14) {
                            #pragma unroll
                            for(int i = 0; i < 32; i += 2) {
                                const int pair = (tile - 14) * 16 + i / 2;
                                const float2 rotated = apply_rope(float2{values[i], values[i + 1]},
                                    rope_coeff<T>(rope, pair), -rope_coeff<T>(rope, 32 + pair));
                                values[i] = rotated.x;
                                values[i + 1] = rotated.y;
                            }
                        }
                    }
                    if constexpr (kCacheProcessedOutput && decltype(scan_only)::value) {
                        #pragma unroll
                        for (int i = 0; i < 32; ++i) rO(output_cache_half * 32 + i) = values[i];
                    }
                }
                const int group = head / 8;
                const int in_group = head & 7;
                const int64_t out_offset = int64_t(batch_idx) * (64 * 512)
                    + group * 4096 + tile * 256 + in_group * 32;
                if constexpr (!decltype(scan_only)::value) {
                    if (bf16_output) {
                        #pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            output::store_bf16(fused.out_fp8, out_offset + i, values[i]);
                        }
                        return 0.0f;
                    }
                }
                constexpr bool kSaturatingPack = (kZeroNanAtPack && T::kAlignedQWithSink)
                    || T::kMidQSaturatingPack;
                float amax = 0.0f;
                bool bounded_finite = false;
                if constexpr (!kPerTokenScale || decltype(scan_only)::value) {
                    if constexpr (kSaturatingPack) {
                        // Unsigned abs-bit max also detects every Inf/NaN.
                        // fmax alone can hide NaN and cannot certify finiteness.
                        uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                        #pragma unroll
                        for (int i = 0; i < 32; i += 4) {
                            const uint32_t b0 = __float_as_uint(values[i]) & 0x7fffffffu;
                            const uint32_t b1 = __float_as_uint(values[i + 1]) & 0x7fffffffu;
                            const uint32_t b2 = __float_as_uint(values[i + 2]) & 0x7fffffffu;
                            const uint32_t b3 = __float_as_uint(values[i + 3]) & 0x7fffffffu;
                            m0 = max(m0, b0); m1 = max(m1, b1);
                            m2 = max(m2, b2); m3 = max(m3, b3);
                        }
                        const uint32_t magnitude_max = max(max(m0, m1), max(m2, m3));
                        bounded_finite = magnitude_max < 0x7f800000u;
                        if (bounded_finite) amax = __uint_as_float(magnitude_max);
                    }
                    if (!bounded_finite) {
                        if constexpr (WideOutput) {
                            float amax1 = 0.0f, amax2 = 0.0f, amax3 = 0.0f;
                            #pragma unroll
                            for(int i = 0; i < 32; i += 4) {
                                amax = fmaxf(amax, fabsf(values[i]));
                                amax1 = fmaxf(amax1, fabsf(values[i + 1]));
                                amax2 = fmaxf(amax2, fabsf(values[i + 2]));
                                amax3 = fmaxf(amax3, fabsf(values[i + 3]));
                            }
                            amax = fmaxf(fmaxf(amax, amax1), fmaxf(amax2, amax3));
                        } else {
                            #pragma unroll
                            for(int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(values[i]));
                        }
                    }
                    amax = fmaxf(1e-4f, amax);
                }
                if constexpr (decltype(scan_only)::value) return amax;
                int exponent = 0;
                float scale_inv;
                if constexpr (PerTokenScale) {
                    if constexpr ((kCacheOutputInverse || T::kVectorInt8PrefillOutput) && !decltype(scan_only)::value)
                        scale_inv = output_scale_inv;
                    else
                        scale_inv = __fdividef(1.0f, group_scales[head / 8]);
                } else {
                    const float scale = output::quant_scale(amax, output_format);
                    exponent = int((__float_as_uint(scale) - 1u) >> 23) + 1 - 127;
                    scale_inv = __uint_as_float(uint32_t(127 - exponent) << 23);
                }
                alignas(16) uint8_t packed[32];
                auto* pairs = reinterpret_cast<uint16_t*>(packed);
#if ACOMPUTE_VERSION == 10000
                const uint16_t* fp8_table = kSm80SignedFp8Table.words;
                if constexpr (kZeroNanAtPack) {
                    // The positive finite reciprocal sends a pruned NaN (+0)
                    // to FP8 +0. For infinite amax, the reference multiplier
                    // is -Inf and either the original NaN or +0 produces NaN.
                    if (zero_nan_at_pack && __float_as_uint(amax) < 0x7f800000u) {
                        fp8_table = kSm80ZeroNanFp8Table.words;
                    }
                }
#endif
                bool use_saturating_pack = false;
#if ACOMPUTE_VERSION == 10000
                if constexpr (kSaturatingPack) {
                    if (!int8_output && bounded_finite) {
                        auto* bytes_as_words = reinterpret_cast<uint32_t*>(packed);
                        const uint32_t half_offset = uint32_t(960 + 8 * exponent) * 16u - 8u;
                        const uint32_t paired_offset = half_offset | (half_offset << 16);
                        #pragma unroll
                        for (int i = 0; i < 32; i += 4)
                            bytes_as_words[i / 4] = sm80_pack_four_saturating(values + i, paired_offset);
                        use_saturating_pack = true;
                    }
                }
#endif
                if (int8_output) {
                    #pragma unroll
                    for (int i = 0; i < 32; ++i)
                        packed[i] = output::pack_int8(values[i] * scale_inv);
                } else if (!use_saturating_pack) {
                    #pragma unroll
                    for(int i = 0; i < 32; i += 2) {
#if ACOMPUTE_VERSION == 10000
                        if constexpr (Base::kIsPrefill && Base::kArch == 80 && !Norm && !kPerTokenScale) {
                            const uint32_t low = sm80_signed_fp8_from_float(values[i] * scale_inv, fp8_table);
                            const uint32_t high = sm80_signed_fp8_from_float(values[i + 1] * scale_inv, fp8_table);
                            pairs[i / 2] = uint16_t(low | (high << 8));
                        } else
#endif
                        {
                            // Keep the existing converters for the other paths.
                            pairs[i / 2] = splitkv::fp8_pair_from_float(
                                values[i] * scale_inv, values[i + 1] * scale_inv);
                        }
                    }
                }
                auto* out = reinterpret_cast<uint4*>(fused.out_fp8 + out_offset);
                const auto* words = reinterpret_cast<const uint4*>(packed);
                out[0] = words[0];
                out[1] = words[1];
                if constexpr (!kPerTokenScale) {
                    const int sf_index = tile * 8 + in_group;
                    auto* sf_word = fused.out_sf + batch_idx + int64_t(group) * fused.stride_out_sf_group
                        + int64_t(sf_index / 4) * fused.stride_out_sf_word;
                    if constexpr (Base::kIsPrefill && T::kArch == 80) {
                        if (num_valid_seq_q == 64) {
                            const uint32_t encoded = uint8_t(exponent + 127);
                            const uint32_t pair = encoded
                                | (__shfl_down_sync(0xffffffff, encoded, 1, 4) << 8);
                            const uint32_t word = pair
                                | (__shfl_down_sync(0xffffffff, pair, 2, 4) << 16);
                            if ((head & 3) == 0) *sf_word = word;
                        } else {
                            reinterpret_cast<uint8_t*>(sf_word)[sf_index % 4] = uint8_t(exponent + 127);
                        }
                    } else {
                        reinterpret_cast<uint8_t*>(sf_word)[sf_index % 4] = uint8_t(exponent + 127);
                    }
                }
            }
            return 0.0f;
        };
        auto publish_group_scales = [&](float amax) {
            // Eight adjacent lanes cover eight heads at the same V tile. Each
            // thread first combines both of its tiles, then the CTA combines
            // the eight tile-pair partials for each 4096-element WV group.
            #pragma unroll
            for (int offset = 4; offset >= 1; offset /= 2) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 8));
            }
            if ((threadIdx.x & 7) == 0) group_partials[threadIdx.x / 8] = amax;
            __syncthreads();
            if constexpr (T::kVectorInt8PrefillOutput || kLocalScale) {
                // Every subgroup independently reduces the eight partials for its Wv group.
                const int group = head / 8;
                float value = group_partials[(threadIdx.x & 7) * 8 + group];
                #pragma unroll
                for (int offset = 4; offset; offset >>= 1)
                    value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset, 8));
                const float scale = output::quant_scale(fmaxf(value, 1e-4f), output_format, fused.round_sf);
                output_scale_inv = __fdividef(1.0f, scale);
                if (threadIdx.x < 64 && !(head & 7))
                    reinterpret_cast<float*>(fused.out_sf)[int64_t(batch_idx) * fused.stride_out_sf_token
                        + int64_t(group) * fused.stride_out_sf_group] = scale;
                return;
            }
            if (threadIdx.x < 8) {
                const int group = threadIdx.x;
                float group_amax = 1e-4f;
                #pragma unroll
                for (int tile_pair = 0; tile_pair < 8; ++tile_pair) {
                    group_amax = fmaxf(group_amax, group_partials[tile_pair * 8 + group]);
                }
                const float scale = output::quant_scale(group_amax, output_format, fused.round_sf);
                group_scales[group] = scale;
                if constexpr (Norm) {
                    reinterpret_cast<float*>(fused.out_sf)[int64_t(batch_idx) * fused.stride_out_sf_token
                        + int64_t(group) * fused.stride_out_sf_group] = scale;
                }
            }
            __syncthreads();
        };
        using HalfLayout = typename T::SmemLayoutO_Half64x256;
        if constexpr (WideOutput) {
            // The next-Q copy uses sQ. Both retired K banks are reserved for O.
            constexpr int half_elements = cosize_v<HalfLayout>;
            static_assert(sizeof(plan.smem_sK) >= 2 * half_elements * sizeof(float));
            auto* staging = reinterpret_cast<float*>(plan.smem_sK.data());
            auto stage = make_tensor(make_smem_ptr(staging + warpgroup_idx * half_elements), HalfLayout{});
            stage_half(stage);
            if constexpr (kPerTokenScale) {
                // A WV scale spans both warpgroups, even when the old packed
                // output path needs only a warpgroup-local publication.
                if constexpr (kRegisterOutputRope && !Norm) {
                    // Each warp owns eight consecutive heads at one N tile.
                    // Reduce the normalized, inverse-rotated MMA registers
                    // directly, without scanning the staged FP32 image.
                    static_assert(T::kPvAtomLayoutM == 2 && T::kPvAtomLayoutN == 4);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        float amax = 1e-4f, amax1 = 0.0f, amax2 = 0.0f, amax3 = 0.0f;
                        #pragma unroll
                        for (int ni = 0; ni < 16; ni += 4) {
                            amax = fmaxf(amax, fabsf(rowcol(mi, ni)));
                            amax1 = fmaxf(amax1, fabsf(rowcol(mi, ni + 1)));
                            amax2 = fmaxf(amax2, fabsf(rowcol(mi, ni + 2)));
                            amax3 = fmaxf(amax3, fabsf(rowcol(mi, ni + 3)));
                        }
                        amax = fmaxf(fmaxf(amax, amax1), fmaxf(amax2, amax3));
                        amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(amax)));
                        const int row = flashmla::dsa::hs64::get_PV_row_idx<T>(mi, idx_in_warpgroup);
                        const int tile = warpgroup_idx * 4 + idx_in_warpgroup / 64;
                        if ((threadIdx.x & 31) == 0) group_partials[tile * 8 + row / 8] = amax;
                    }
                    __syncthreads();
                    if (threadIdx.x < 8) {
                        float amax = 1e-4f;
                        #pragma unroll
                        for (int tile = 0; tile < 8; ++tile)
                            amax = fmaxf(amax, group_partials[tile * 8 + threadIdx.x]);
                        const float scale = output::quant_scale(amax, OutputFormat::FP8, fused.round_sf);
                        group_scales[threadIdx.x] = scale;
                    }
                    __syncthreads();
                    const int first_tile = warpgroup_idx * 8;
                    quantize_half(stage, first_tile, std::false_type{});
                    quantize_half(stage, first_tile + 4, std::false_type{});
                    flush_group_scales();
                    __syncthreads();
                    return;
                }
                __syncthreads();
                float amax = 0.0f;
                if constexpr (kFusedPackedFp4) {
                    const int first_tile = warpgroup_idx * 8;
                    amax = quantize_half(stage, first_tile, std::true_type{});
                    amax = fmaxf(amax, quantize_half(stage, first_tile + 4, std::true_type{}));
                } else {
                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        auto half = make_tensor(make_smem_ptr(staging + pass * half_elements), HalfLayout{});
                        if constexpr (kCacheProcessedOutput) output_cache_half = pass;
                        amax = fmaxf(amax, quantize_half(half, pass * 8, std::true_type{}));
                    }
                }
                publish_group_scales(amax);
                if constexpr (kCacheOutputInverse && !kLocalScale) {
                    // The published FP32 scale stays unchanged across both halves.
                    output_scale_inv = __fdividef(1.0f, group_scales[head / 8]);
                }
                if constexpr (kFusedPackedFp4) {
                    const int first_tile = warpgroup_idx * 8;
                    quantize_half(stage, first_tile, std::false_type{});
                    quantize_half(stage, first_tile + 4, std::false_type{});
                } else {
                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        auto half = make_tensor(make_smem_ptr(staging + pass * half_elements), HalfLayout{});
                        if constexpr (kCacheProcessedOutput) output_cache_half = pass;
                        quantize_half(half, pass * 8, std::false_type{});
                    }
                }
                flush_group_scales();
                // The next attention iteration may reuse P for score tiles.
                __syncthreads();
            } else if constexpr (kFusedPackedFp4) {
                // The reductions have finished using barriers 8 and 9.
                // Each warpgroup reads only its own staged output half.
                __ppu_barrier_sync(8 + warpgroup_idx, T::NUM_THREADS / 2, 15u);
                const int first_tile = warpgroup_idx * 8;
                quantize_half(stage, first_tile, std::false_type{});
                if constexpr (T::kSwaPairedSoftmax && !T::kSwaAllShort) {
                    static_assert(HalfLayout{}(0, 128) * sizeof(float) == T::kBlockN * 512);
                    const int next = batch_idx + int(gridDim.z);
                    if (warpgroup_idx == 1 && next < params.b && (params.k_batch_stride & 15) == 0 &&
                        (reinterpret_cast<uintptr_t>(params.k_ptr) & 15) == 0) {
                        // Columns 0–127 are retired by this warpgroup before staging next K1.
                        __ppu_barrier_sync(9, T::NUM_THREADS / 2, 15u);
                        using namespace flashmla::dsa::hs64;
                        int tokens[T::kGmemPasses] = {};
                        hs64_prefetch_next_indices<false, T>(params, next, idx_in_warpgroup, -1, tokens, 1, 2);
                        const int next_len = params.topk_len_ptr ? __ldg(params.topk_len_ptr + next) : params.topk;
                        typename T::InputT* pointers[T::kGmemPasses];
                        bool valid[T::kGmemPasses];
                        auto indices = make_tensor(make_smem_ptr(plan.smem_valid_indices.data()),
                            Shape<_4, Int<T::kValidWords>>{}, Stride<Int<T::kValidWords>, _1>{});
                        compute_K_addr_bf16<0, false, T, false, false>(params, next, 1, next_len, idx_in_warpgroup,
                            -1, indices, 2, tokens, 0, pointers, valid);
                        auto* payload = reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(stage.data()));
                        auto* scales = reinterpret_cast<uint8_t*>(plan.smem_sP.data()) +
                            2 * T::kBlockM * sizeof(float) + T::kBlockN * 16;
                        hs64_stage_v41_fp8_even<T>(
                            payload, scales, idx_in_warpgroup, pointers, valid);
                    }
                }
                quantize_half(stage, first_tile + 4, std::false_type{});
            } else {
                __ppu_barrier_sync(0, T::NUM_THREADS, 15u);
                #pragma unroll
                for(int pass = 0; pass < 2; ++pass) {
                    auto half = make_tensor(make_smem_ptr(staging + pass * half_elements), HalfLayout{});
                    quantize_half(half, pass * 8, std::false_type{});
                }
            }
        } else {
            auto half = make_tensor(make_smem_ptr(reinterpret_cast<float*>(sO_addr)), HalfLayout{});
            if constexpr (kPerTokenScale) {
                float amax = 0.0f;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    if (warpgroup_idx == pass) stage_half(half);
                    __syncthreads();
                    amax = fmaxf(amax, quantize_half(half, pass * 8, std::true_type{}));
                    __syncthreads();
                }
                publish_group_scales(amax);
                // Half 1 is still staged. Quantize it before restoring half 0;
                // neither retired K bank nor a prefetched next Q is overwritten.
                quantize_half(half, 8, std::false_type{});
                __syncthreads();
                if (warpgroup_idx == 0) stage_half(half);
                __syncthreads();
                quantize_half(half, 0, std::false_type{});
                flush_group_scales();
                __syncthreads();
            } else {
                #pragma unroll
                for(int pass = 0; pass < 2; ++pass) {
                    if(warpgroup_idx == pass) stage_half(half);
                    __syncthreads();
                    quantize_half(half, pass * 8, std::false_type{});
                    __syncthreads();
                }
            }
        }
    }
};

}
