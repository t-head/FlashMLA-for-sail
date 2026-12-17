#include "fused_v41.h"

#include <cmath>
#include <cutlass/cutlass.h>
#include <cutlass/float8.h>

#include "kerutils/common/common.h"
#include "kerutils/common/static_switch.h"
#include "ppu/sparse/fused_v41_output.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::combine {

constexpr int kBlockM = 8;
constexpr int kNumThreads = kBlockM * 32;
constexpr int kHeadDimV = 512;
constexpr int kElemsPerLane = kHeadDimV / 32;
using core_attn::OutputFormat;

__forceinline__ __device__ float2 apply_rope(float2 x, float c, float s) {
    return float2{fmaf(x.x, c, -x.y * s), fmaf(x.x, s, x.y * c)};
}

__forceinline__ __device__ uint8_t fp8_from_float_sm80(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t magnitude = bits & 0x7fffffffu;
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t clipped = min(magnitude, 0x43e00000u);
    const uint32_t normal = (clipped - 0x3c000000u + 0x7ffffu + ((clipped >> 20) & 1u)) >> 20;
    const uint32_t subnormal = __float2uint_rn(__uint_as_float(clipped) * 512.0f);
    const uint32_t subnormal_mask = 0u - ((clipped - 0x3c800000u) >> 31);
    const uint32_t rounded = normal ^ ((normal ^ subnormal) & subnormal_mask);
    const uint32_t encoded = sign | rounded;
    const uint32_t nan_mask = 0u - ((0x7f800000u - magnitude) >> 31);
    return uint8_t(encoded ^ ((encoded ^ 0x7fu) & nan_mask));
}

__forceinline__ __device__ uint8_t pack_output(OutputFormat format, float scaled) {
#if ACOMPUTE_VERSION == 10000
    return format == OutputFormat::INT8 ? output::pack_int8(scaled) : fp8_from_float_sm80(scaled);
#else
    return cutlass::float_e4m3_t::from_float(scaled).storage;
#endif
}

template<bool PerTokenScale>
struct OutputParams : Params {
    static constexpr bool per_token_scale = PerTokenScale;
    const float* part_max;
    float* max_logits;
};

template<int kMaxSplits, bool PerTokenScale, bool Sm89Bf16Output = false, bool OutputRoPE = true>
__global__ void __launch_bounds__(kNumThreads)
fused_norm_rope_attn_rope_cast_combine_kernel(const OutputParams<PerTokenScale> params) {
    __shared__ float lse_scale[kBlockM][kMaxSplits + 1];
    const int token = blockIdx.x;
    const int m_block = blockIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const int start_split = __ldg(params.num_splits + token);
    const int num_splits = __ldg(params.num_splits + token + 1) - start_split;
    FLASH_DEVICE_ASSERT(num_splits <= kMaxSplits);
    if (num_splits == 1) return;

    const int heads = params.h_q;
    const int valid_rows = min(kBlockM, heads - m_block * kBlockM);
    for (int idx = threadIdx.x; idx < num_splits * kBlockM; idx += kNumThreads) {
        const int split = idx / kBlockM;
        const int row = idx % kBlockM;
        lse_scale[row][split] = row < valid_rows
            ? params.lse_accum[int64_t(start_split + split) * heads + m_block * kBlockM + row]
            : -INFINITY;
    }
    __syncthreads();
    if (warp >= valid_rows && !PerTokenScale) return;
    const int head = m_block * kBlockM + warp;

    // V3.2 prefill adds the true peak to decode's split output contract.
    // Each warp already owns a head and can reduce all its parts in parallel.
    if constexpr (!OutputRoPE && PerTokenScale && kMaxSplits == 32) {
        if (params.max_logits && warp < valid_rows) {
            float peak = -INFINITY;
            for (int i = lane; i < num_splits; i += 32)
                peak = fmaxf(peak, params.part_max[int64_t(start_split + i) * heads + head]);
            #pragma unroll
            for (int offset = 16; offset >= 1; offset /= 2)
                peak = fmaxf(peak, __shfl_xor_sync(uint32_t(-1), peak, offset));
            if (lane == 0) params.max_logits[int64_t(token) * heads + head] = peak;
        }
    }

    constexpr int kLsePerLane = (kMaxSplits + 31) / 32;
    float local_lse[kLsePerLane];
    #pragma unroll
    for (int i = 0; i < kLsePerLane; ++i) {
        const int split = i * 32 + lane;
        local_lse[i] = split < num_splits ? lse_scale[warp][split] * float(M_LOG2E) : -INFINITY;
    }
    float max_lse = -INFINITY;
    #pragma unroll
    for (int i = 0; i < kLsePerLane; ++i) max_lse = max(max_lse, local_lse[i]);
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        max_lse = max(max_lse, __shfl_xor_sync(uint32_t(-1), max_lse, offset));
    }
    max_lse = max_lse == -INFINITY ? 0.0f : max_lse;
    float sum_lse = 0.0f;
    #pragma unroll
    for (int i = 0; i < kLsePerLane; ++i) sum_lse = sum_lse + exp2f(local_lse[i] - max_lse);
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        sum_lse = sum_lse + __shfl_xor_sync(uint32_t(-1), sum_lse, offset);
    }
    const float global_lse = (sum_lse == 0.f || sum_lse != sum_lse)
        ? INFINITY : log2f(sum_lse) + max_lse;
    if (lane == 0 && warp < valid_rows)
        params.lse[int64_t(token) * heads + head] = global_lse / float(M_LOG2E);
    #pragma unroll
    for (int i = 0; i < kLsePerLane; ++i) {
        const int split = i * 32 + lane;
        if (split < num_splits) lse_scale[warp][split] = exp2f(local_lse[i] - global_lse);
    }
    __syncwarp();

    float result[kElemsPerLane];
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) result[i] = 0.0f;
    const float* o_accum = params.o_accum
        + (int64_t(start_split) * heads + head) * kHeadDimV + lane;
    #pragma unroll 2
    for (int split = 0; split < num_splits; ++split) {
        const float scale = lse_scale[warp][split];
        if (scale != 0.f) {
            const float* src = o_accum + int64_t(split) * heads * kHeadDimV;
            #pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) result[i] += scale * src[i * 32];
        }
    }

    if (params.attn_sink != nullptr && warp < valid_rows) {
        const float sink_log2 = __ldg(params.attn_sink + head) * float(M_LOG2E);
        const float factor = (global_lse != global_lse || global_lse == INFINITY)
            ? 1.0f : 1.0f / (1.0f + exp2f(sink_log2 - global_lse));
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) result[i] *= factor;
    }

    if constexpr (OutputRoPE) {
        const int position = __ldg(params.token_positions + token);
        const float* rope = params.cos_sin_cache + int64_t(position) * 64;
        const bool even = (lane & 1) == 0;
        #pragma unroll
        for (int i = 14; i < kElemsPerLane; ++i) {
            const float other = __shfl_xor_sync(uint32_t(-1), result[i], 1);
            const int pair = (i - 14) * 16 + lane / 2;
            const float2 x = even ? float2{result[i], other} : float2{other, result[i]};
            const float2 rotated = apply_rope(x, __ldg(rope + pair), -__ldg(rope + 32 + pair));
            result[i] = even ? rotated.x : rotated.y;
        }
    }

    const int group = head / 8;
    const int in_group = head % 8;
    const auto format = ACOMPUTE_VERSION == 10000 ? params.output_format : OutputFormat::FP8;
    const int64_t out_offset = int64_t(token) * heads * 512 + group * (8 * 512)
        + in_group * 32 + lane;
    if (Sm89Bf16Output || format == OutputFormat::BF16) {
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i)
            output::store_bf16(params.out_fp8, out_offset + i * (8 * 32), result[i]);
        return;
    }
    uint8_t* out = params.out_fp8 + out_offset;
    if constexpr (PerTokenScale) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) amax = fmaxf(amax, fabsf(result[i]));
        #pragma unroll
        for (int offset = 16; offset >= 1; offset /= 2) {
            amax = fmaxf(amax, __shfl_xor_sync(uint32_t(-1), amax, offset));
        }
        // Each warp has finished consuming its split weights before publishing
        // one head's maximum in the same, now-retired shared row.
        if (lane == 0) lse_scale[warp][0] = amax;
        __syncthreads();
        amax = 0.0f;
        #pragma unroll
        for (int row = 0; row < kBlockM; ++row) amax = fmaxf(amax, lse_scale[row][0]);
        const float scale = output::quant_scale(fmaxf(1e-4f, amax), format);
        const float scale_inv = __fdividef(1.0f, scale);
        if (threadIdx.x == 0) {
            reinterpret_cast<float*>(params.out_sf)[int64_t(token) * params.stride_out_sf_token
                + int64_t(m_block) * params.stride_out_sf_group] = scale;
        }
        if (warp < valid_rows) {
            #pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                out[i * (8 * 32)] = pack_output(format, result[i] * scale_inv);
            }
        }
        return;
    }
    uint32_t* sf_base = params.out_sf + token + int64_t(group) * params.stride_out_sf_group;
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        float amax = fabsf(result[i]);
        #pragma unroll
        for (int offset = 16; offset >= 1; offset /= 2) {
            amax = fmaxf(amax, __shfl_xor_sync(uint32_t(-1), amax, offset));
        }
        amax = fmaxf(1e-4f, amax);
        const float scale = output::quant_scale(amax, format);
        const int exponent = int((__float_as_uint(scale) - 1u) >> 23) + 1 - 127;
        const float scale_inv = __uint_as_float(uint32_t(127 - exponent) << 23);
        out[i * (8 * 32)] = pack_output(format, result[i] * scale_inv);
        if (lane == 0) {
            const int sf_index = i * 8 + in_group;
            auto* sf_word = sf_base + int64_t(sf_index / 4) * params.stride_out_sf_word;
            reinterpret_cast<uint8_t*>(sf_word)[sf_index % 4] = uint8_t(exponent + 127);
        }
    }
}

template<int kMaxSplits>
__global__ void __launch_bounds__(256)
fused_norm_rope_attn_rope_cast_combine_block32_sm80_kernel(const Params params) {
    constexpr int kHeadsPerBlock = 4;
    constexpr int kWarps = 8;
    __shared__ float lse_scale[kWarps][kMaxSplits + 1];
    const int token = blockIdx.x;
    const int m_block = blockIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int head_lane = threadIdx.x % 64;
    const int local_head = warp / 2;
    const int start_split = __ldg(params.num_splits + token);
    const int num_splits = __ldg(params.num_splits + token + 1) - start_split;
    FLASH_DEVICE_ASSERT(num_splits <= kMaxSplits);
    if (num_splits == 1) return;
    const int heads = params.h_q;
    const int valid_rows = min(kHeadsPerBlock, heads - m_block * kHeadsPerBlock);
    for (int idx = threadIdx.x; idx < num_splits * kWarps; idx += 256) {
        const int split = idx / kWarps;
        const int warp_row = idx % kWarps;
        const int row = warp_row / 2;
        lse_scale[warp_row][split] = row < valid_rows
            ? params.lse_accum[int64_t(start_split + split) * heads + m_block * kHeadsPerBlock + row]
            : -INFINITY;
    }
    __syncthreads();
    if (local_head >= valid_rows) return;
    const int head = m_block * kHeadsPerBlock + local_head;
    constexpr int kLsePerLane = (kMaxSplits + 31) / 32;
    float local_lse[kLsePerLane];
    #pragma unroll
    for (int i = 0; i < kLsePerLane; ++i) {
        const int split = i * 32 + lane;
        local_lse[i] = split < num_splits ? lse_scale[warp][split] * float(M_LOG2E) : -INFINITY;
    }
    float max_lse = -INFINITY;
    #pragma unroll
    for (int i = 0; i < kLsePerLane; ++i) max_lse = max(max_lse, local_lse[i]);
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2)
        max_lse = max(max_lse, __shfl_xor_sync(uint32_t(-1), max_lse, offset));
    max_lse = max_lse == -INFINITY ? 0.0f : max_lse;
    float sum_lse = 0.0f;
    #pragma unroll
    for (int i = 0; i < kLsePerLane; ++i) sum_lse = sum_lse + exp2f(local_lse[i] - max_lse);
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2)
        sum_lse = sum_lse + __shfl_xor_sync(uint32_t(-1), sum_lse, offset);
    const float global_lse = (sum_lse == 0.f || sum_lse != sum_lse)
        ? INFINITY : log2f(sum_lse) + max_lse;
    if (head_lane == 0)
        params.lse[int64_t(token) * heads + head] = global_lse / float(M_LOG2E);
    #pragma unroll
    for (int i = 0; i < kLsePerLane; ++i) {
        const int split = i * 32 + lane;
        if (split < num_splits) lse_scale[warp][split] = exp2f(local_lse[i] - global_lse);
    }
    __syncwarp();
    const int col = head_lane * 8;
    float result[8]{};
    const float* o_accum = params.o_accum
        + (int64_t(start_split) * heads + head) * kHeadDimV + col;
    #pragma unroll 2
    for (int split = 0; split < num_splits; ++split) {
        const float weight = lse_scale[warp][split];
        if (weight != 0.f) {
            const float* src = o_accum + int64_t(split) * heads * kHeadDimV;
            alignas(16) float values[8];
            *reinterpret_cast<float4*>(values) = __ldg(reinterpret_cast<const float4*>(src));
            *reinterpret_cast<float4*>(values + 4) = __ldg(reinterpret_cast<const float4*>(src + 4));
            #pragma unroll
            for (int i = 0; i < 8; ++i) result[i] += weight * values[i];
        }
    }
    if (params.attn_sink != nullptr) {
        const float sink_log2 = __ldg(params.attn_sink + head) * float(M_LOG2E);
        const float factor = (global_lse != global_lse || global_lse == INFINITY)
            ? 1.0f : 1.0f / (1.0f + exp2f(sink_log2 - global_lse));
        #pragma unroll
        for (int i = 0; i < 8; ++i) result[i] *= factor;
    }
    if (col >= 448) {
        const int position = __ldg(params.token_positions + token);
        const float* rope = params.cos_sin_cache + int64_t(position) * 64;
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int pair = (col + i - 448) / 2;
            const float2 rotated = apply_rope(float2{result[i], result[i + 1]},
                __ldg(rope + pair), -__ldg(rope + 32 + pair));
            result[i] = rotated.x;
            result[i + 1] = rotated.y;
        }
    }
    const int group = head / 8;
    const int in_group = head % 8;
    const int64_t offset = int64_t(token) * heads * 512 + group * (8 * 512)
        + (col / 32) * (8 * 32) + in_group * 32 + col % 32;
    const auto format = params.output_format;
    if (format == OutputFormat::BF16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            output::store_bf16(params.out_fp8, offset + i, result[i]);
        return;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(result[i]));
    amax = fmaxf(amax, __shfl_xor_sync(uint32_t(-1), amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(uint32_t(-1), amax, 2));
    const float scale = output::quant_scale(fmaxf(1e-4f, amax), format);
    const int exponent = int((__float_as_uint(scale) - 1u) >> 23) + 1 - 127;
    const float scale_inv = __uint_as_float(uint32_t(127 - exponent) << 23);
    uint2 packed{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float scaled = result[i] * scale_inv;
        const uint32_t value = format == OutputFormat::INT8 ? output::pack_int8(scaled)
                                                           : fp8_from_float_sm80(scaled);
        (i < 4 ? packed.x : packed.y) |= value << ((i % 4) * 8);
    }
    *reinterpret_cast<uint2*>(params.out_fp8 + offset) = packed;
    if (head_lane % 4 == 0) {
        const int sf_index = (col / 32) * 8 + in_group;
        auto* sf_word = params.out_sf + token + int64_t(group) * params.stride_out_sf_group
            + int64_t(sf_index / 4) * params.stride_out_sf_word;
        reinterpret_cast<uint8_t*>(sf_word)[sf_index % 4] = uint8_t(exponent + 127);
    }
}

__global__ void __launch_bounds__(kNumThreads)
fused_decode_h64_pair_combine(__grid_constant__ const Params params) {
    constexpr int heads = 64;
    constexpr int split_stride = heads * kHeadDimV;
    const int token = blockIdx.x;
    const int group = blockIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int head = group * kBlockM + warp;
    const int col = lane * kElemsPerLane;
    const int lse_offset = 2 * token * heads + head;

    float w0 = 0.f, w1 = 0.f;
    if (lane == 0) {
        const float lse0 = __ldg(params.lse_accum + lse_offset) * float(M_LOG2E);
        const float lse1 = __ldg(params.lse_accum + lse_offset + heads) * float(M_LOG2E);
        const float largest = max(max(-INFINITY, lse0), max(-INFINITY, lse1));
        const float center = largest == -INFINITY ? 0.f : largest;
        const float sum = exp2f(lse0 - center) + exp2f(lse1 - center);
        const float lse = (sum == 0.f || sum != sum) ? INFINITY : log2f(sum) + center;
        params.lse[token * heads + head] = lse / float(M_LOG2E);
        w0 = exp2f(lse0 - lse);
        w1 = exp2f(lse1 - lse);
    }
    const float weights[2] = {__shfl_sync(0xffffffffu, w0, 0), __shfl_sync(0xffffffffu, w1, 0)};

    // Each lane owns 16 consecutive channels in each FP32 partial.
    const float* first = params.o_accum + lse_offset * kHeadDimV + col;
    float values[kElemsPerLane]{};
    #pragma unroll
    for (int split = 0; split < 2; ++split) {
        const float weight = weights[split];
        if (weight != 0.f) {
            const float* src = first + split * split_stride;
            #pragma unroll
            for (int i = 0; i < kElemsPerLane; i += 4) {
                const float4 x = __ldg(reinterpret_cast<const float4*>(src + i));
                values[i + 0] = fmaf(weight, x.x, values[i + 0]);
                values[i + 1] = fmaf(weight, x.y, values[i + 1]);
                values[i + 2] = fmaf(weight, x.z, values[i + 2]);
                values[i + 3] = fmaf(weight, x.w, values[i + 3]);
            }
        }
    }
    constexpr int rope_start = kHeadDimV - 64;
    if (col >= rope_start) {
        const int position = __ldg(params.token_positions + token);
        const float* rope = params.cos_sin_cache + int64_t(position) * 64 + (col - rope_start) / 2;
#if ACOMPUTE_VERSION >= 10500
        alignas(16) float cosines[kElemsPerLane / 2];
        alignas(16) float sines[kElemsPerLane / 2];
        if ((reinterpret_cast<uintptr_t>(rope) & 15u) == 0) {
            *reinterpret_cast<float4*>(cosines) = __ldg(reinterpret_cast<const float4*>(rope));
            *reinterpret_cast<float4*>(cosines + 4) = __ldg(reinterpret_cast<const float4*>(rope + 4));
            *reinterpret_cast<float4*>(sines) = __ldg(reinterpret_cast<const float4*>(rope + 32));
            *reinterpret_cast<float4*>(sines + 4) = __ldg(reinterpret_cast<const float4*>(rope + 36));
        } else {
            #pragma unroll
            for (int i = 0; i < kElemsPerLane / 2; ++i) {
                cosines[i] = __ldg(rope + i);
                sines[i] = __ldg(rope + 32 + i);
            }
        }
#endif
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; i += 2) {
#if ACOMPUTE_VERSION >= 10500
            const float c = cosines[i / 2];
            const float s = -sines[i / 2];
#else
            const float c = __ldg(rope + i / 2);
            const float s = -__ldg(rope + 32 + i / 2);
#endif
            const auto rotated = apply_rope({values[i], values[i + 1]}, c, s);
            values[i] = rotated.x;
            values[i + 1] = rotated.y;
        }
    }

    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) amax = fmaxf(amax, fabsf(values[i]));
#if ACOMPUTE_VERSION >= 10500
    amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(amax)));
#else
    #pragma unroll
    for (int step = 16; step >= 1; step /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, step));
#endif
    __shared__ float head_max[kBlockM];
    if (lane == 0) head_max[warp] = amax;
    __syncthreads();
#if ACOMPUTE_VERSION >= 10500
    const float warp_head_max = lane < kBlockM ? head_max[lane] : 0.f;
    amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(warp_head_max)));
#else
    amax = 0.f;
    #pragma unroll
    for (int i = 0; i < kBlockM; ++i) amax = fmaxf(amax, head_max[i]);
#endif
    const float scale = output::quant_scale(fmaxf(1e-4f, amax), OutputFormat::FP8);
    const float inv = __fdividef(1.f, scale);
    if (threadIdx.x == 0)
        reinterpret_cast<float*>(params.out_sf)[int64_t(token) * params.stride_out_sf_token +
            int64_t(group) * params.stride_out_sf_group] = scale;

    uint32_t words[4]{};
#if ACOMPUTE_VERSION >= 10500
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; i += 2) {
        uint16_t pair;
        asm volatile("ppu.cvt.rtte.satfinite.e4m3x2.f32 %0, %1, %2;"
            : "=h"(pair) : "f"(values[i + 1] * inv), "f"(values[i] * inv));
        words[i / 4] |= uint32_t(pair) << (8 * (i % 4));
    }
#else
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i)
        words[i / 4] |= uint32_t(pack_output(OutputFormat::FP8, values[i] * inv)) << (8 * (i % 4));
#endif
    const int offset = token * split_stride + group * kBlockM * kHeadDimV
        + (col / 32 * kBlockM + warp) * 32 + col % 32;
    *reinterpret_cast<uint4*>(params.out_fp8 + offset) =
        make_uint4(words[0], words[1], words[2], words[3]);
}

void run_fused_decode_h64_pair_combine(const Params& params) {
    TORCH_CHECK(params.arch == 89 && params.per_token_scale && params.apply_output_rope &&
                params.output_format == OutputFormat::FP8 && params.s_q == 16 &&
                params.h_q == 64 && params.num_sm_parts == 2 * params.s_q && !params.attn_sink);
    fused_decode_h64_pair_combine<<<dim3(params.s_q, params.h_q / kBlockM),
        kNumThreads, 0, params.stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<bool PerTokenScale, bool OutputRoPE = true>
void launch_fused_combine(const Params& params, const float* part_max = nullptr, float* max_logits = nullptr) {
    if (params.s_q == 0) return;
    const OutputParams<PerTokenScale> kernel_params{params, part_max, max_logits};
    MLA_NUM_SPLITS_SWITCH(params.num_sm_parts, kMaxSplits, [&] {
        if constexpr (!PerTokenScale) {
            if (params.arch == 80) {
                fused_norm_rope_attn_rope_cast_combine_block32_sm80_kernel<kMaxSplits>
                    <<<dim3(params.s_q, (params.h_q + 3) / 4), 256, 0, params.stream>>>(params);
                return;
            }
            if (params.output_format == OutputFormat::BF16) {
                fused_norm_rope_attn_rope_cast_combine_kernel<kMaxSplits, false, true>
                    <<<dim3(params.s_q, (params.h_q + kBlockM - 1) / kBlockM), kNumThreads, 0, params.stream>>>(kernel_params);
                return;
            }
        }
        fused_norm_rope_attn_rope_cast_combine_kernel<kMaxSplits, PerTokenScale, false, OutputRoPE>
            <<<dim3(params.s_q, (params.h_q + kBlockM - 1) / kBlockM), kNumThreads, 0, params.stream>>>(kernel_params);
    });
    CHECK_CUDA_KERNEL_LAUNCH();
}

void run_fused_v32_prefill_combine(const Params& params, const float* part_max, float* max_logits) {
    TORCH_CHECK(params.num_sm_parts <= 32, "V3.2 prefill requires at most 32 splits");
    launch_fused_combine<true, false>(params, part_max, max_logits);
}

// Natural log LSE. One 64-thread block/head, vectorized BF16 partials.
template <int Parts> __global__ void combine_v32_bf16(Params p) {
    const int row = blockIdx.x, col = threadIdx.x * 8;
    const int ns = Parts ? Parts : p.num_sm_parts, first = (row / 64) * ns * 64 + row % 64;
    const auto* src = reinterpret_cast<const cutlass::bfloat16_t*>(p.o_accum);
    const int lane = threadIdx.x % 32;
    const float x = lane < ns ? p.lse_accum[first + lane * 64] : -INFINITY;
    float peak = x;
#pragma unroll
    for (int i = 16; i; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, i));
    const bool active = peak != -INFINITY;
    float weight = x == -INFINITY ? 0.f : exp2f((x - peak) * float(M_LOG2E));
    float sum = weight, acc[8] = {};
#pragma unroll
    for (int i = 16; i; i >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, i);
#pragma unroll
    for (int i = 0; i < ns; ++i) {
        const int r = first + i * 64;
        const float w = __shfl_sync(0xffffffffu, weight, i);
        {
            const uint4 packed = *reinterpret_cast<const uint4*>(src + int64_t(r) * 512 + col);
            const auto* v = reinterpret_cast<const cutlass::bfloat16_t*>(&packed);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                acc[k] += w * float(v[k]);
        }
    }
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    uint4 packed;
    auto* v = reinterpret_cast<cutlass::bfloat16_t*>(&packed);
#pragma unroll
    for (int k = 0; k < 8; ++k)
        v[k] = cutlass::bfloat16_t(acc[k] * inv);
    auto* out = reinterpret_cast<cutlass::bfloat16_t*>(p.out_fp8);
    *reinterpret_cast<uint4*>(out + int64_t(row) * 512 + col) = packed;
    if (col == 0) p.lse[row] = active ? peak + logf(sum) : INFINITY;
}

void run_fused_norm_rope_attn_rope_cast_combine_kernel(const Params& params) {
    if (params.per_token_scale && !params.apply_output_rope && params.output_format == OutputFormat::BF16) {
        TORCH_CHECK(!params.attn_sink && params.h_q == 64 && params.num_sm_parts > 1 &&
                        params.num_sm_parts <= 32 && params.s_q > 0,
                    "Invalid V3.2 BF16 split-KV shape");
        auto kernel = params.num_sm_parts == 12
                          ? combine_v32_bf16<12>
                          : (params.num_sm_parts == 8
                                 ? combine_v32_bf16<8>
                                 : (params.num_sm_parts == 16 ? combine_v32_bf16<16> : combine_v32_bf16<0>));
        kernel<<<params.s_q * 64, 64, 0, params.stream>>>(params);
        CHECK_CUDA_KERNEL_LAUNCH();
        return;
    }
    if (!params.per_token_scale) {
        launch_fused_combine<false>(params);
    } else if (params.apply_output_rope) {
        launch_fused_combine<true>(params);
    } else {
        launch_fused_combine<true, false>(params);
    }
}
}
