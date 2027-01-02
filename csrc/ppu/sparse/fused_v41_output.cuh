#pragma once

#include <cutlass/numeric_types.h>
#include "kerutils/common/api_compat.h"
#include "ppu/sparse/fused_v41.h"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::output {

// Channel4096 keeps FP32 scale storage. Round before computing the inverse
// so the FP8 payload and its dequantization scale always agree.
__forceinline__ __device__ float round_scale(float scale, bool round_sf) {
    return round_sf ? __uint_as_float((__float_as_uint(scale) + 0x7fffffu) & 0xff800000u) : scale;
}

__forceinline__ __device__ float quant_scale(float amax, core_attn::OutputFormat format, bool round_sf = false) {
    return format == core_attn::OutputFormat::INT8 ? amax / 127.0f : round_scale(amax / 448.0f, round_sf);
}

struct Block32Scale {
    uint32_t exponent;
    float inverse;
};

__forceinline__ __device__ Block32Scale block32_scale(float amax, core_attn::OutputFormat format) {
    const float scale = quant_scale(amax, format);
    const uint32_t exponent = ((__float_as_uint(scale) - 1u) >> 23) + 1u;
    return {exponent, __uint_as_float((254u - exponent) << 23)};
}

__forceinline__ __device__ uint8_t pack_int8(float scaled) {
    const uint32_t bits = __float_as_uint(scaled);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0;
    const int magnitude = __float2uint_rn(fminf(fabsf(scaled), 127.0f));
    return static_cast<uint8_t>(bits >> 31 ? -magnitude : magnitude);
}

__forceinline__ __device__ void store_bf16(uint8_t* out, int64_t element_offset, float value) {
    reinterpret_cast<cutlass::bfloat16_t*>(out)[element_offset] = cutlass::bfloat16_t(value);
}

#if ACOMPUTE_VERSION >= 10500
__forceinline__ __device__ void store_bf16(__ppu_bfloat162* out, int pair_offset, float2 value) {
    value.x = value.x == value.x ? value.x : 0.f;
    value.y = value.y == value.y ? value.y : 0.f;
    out[pair_offset] = FLASH_MLA_FLOAT22BF162_RN(value);
}
#endif

}
