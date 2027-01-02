#include "ppu/sparse/fused_v41.h"
#include <c10/cuda/CUDAException.h>
#include "ppu/sparse_native_fp8_attention.cuh"
#include <ppu/cute/arch/copy_ppu0015_aiu.hpp>
#include "kerutils/common/api_compat.h"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {
namespace {
using namespace cute;
using namespace flashmla_fp8_std;
constexpr int Threads = 256;
constexpr int BaseShared = 3 * 64 * 512 + 64 * 64 + 2176 * 4 + 11 * 64 * 4 + 256;
constexpr int Shared = 64 * 512 * sizeof(float);
constexpr int StreamingPhaseShift = 1024;
constexpr int StreamingPrefillShared = 73 * 1024 + StreamingPhaseShift;
// Streaming prefill rotates 8 KiB of KV between two slots. On PPU 1.5
// the slot holds rows 32..63, channels 256..511. Each PV warp then has
// two V packets that the main refill cannot overwrite.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
constexpr bool SplitKV = true;
#else
constexpr bool SplitKV = false;
#endif
constexpr int LeadPanel = 2;
constexpr int PanelBytes = 64 * 128;
constexpr int PipelineShared = StreamingPrefillShared + PanelBytes;
static_assert(3 * PipelineShared <= 256 * 1024);
// Three KV tiles, a compact Q tail, the probability tile, and row metadata.
constexpr int ResidentQChunks = 10;
constexpr int ThreeStageMaxIndices = 768;
// Both markers sort above finite scales in the existing unsigned retry scan.
constexpr unsigned RetryOverflow = 0x7f800000u;
constexpr unsigned RetryTail = 0x7fc00000u;
constexpr int ThreeStageBytes = 3 * 64 * 512 + 64 * (512 - ResidentQChunks * 32)
    + 64 * 64 + ThreeStageMaxIndices * sizeof(int) + 7 * 64 * sizeof(float)
    + sizeof(int) + (ThreeStageMaxIndices / 32) * sizeof(uint32_t);
constexpr int ThreeStageShared = (ThreeStageBytes + 255) / 256 * 256;
static_assert(ThreeStageShared <= Shared);
constexpr int ValidityWords = (2176 + 31) / 32;
static_assert(BaseShared + ValidityWords * sizeof(uint32_t) <= Shared);

// The native converter inserts a pair in the low half and shifts the
// preceding pair into the high half. Four BF16 values form one FP8 word.
__device__ __forceinline__ cute::uint128_t load_projected_q16(const void* source) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    const auto* input = static_cast<const uint4*>(source);
    const uint4 first = input[0], second = input[1];
    cute::uint128_t packed;
    auto* words = reinterpret_cast<uint32_t*>(&packed);
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
        const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(i < 2 ? &first : &second);
        const float2 lower = FLASH_MLA_BF1622FLOAT2(pairs[(i & 1) * 2]);
        const float2 upper = FLASH_MLA_BF1622FLOAT2(pairs[(i & 1) * 2 + 1]);
        const int high = __ppu_f322e4m3_rtte(upper.x, upper.y, 0, 0);
        words[i] = __ppu_f322e4m3_rtte(lower.x, lower.y, high, 0);
    }
    return packed;
#else
    return flashmla::sparse_native_fp8::load_bf16_as_fp8_16(source);
#endif
}

__device__ __forceinline__ float2 rotate(float2 x, float c, float s) {
    return {fmaf(x.x, c, -x.y * s), fmaf(x.x, s, x.y * c)};
}

// Each eight-lane group owns one head. The input is the same dim-16/head
// permutation produced by permute_q_b_proj for the BF16 Mega kernel.
template<bool Norm, bool PackedQ = false, class QTile>
__device__ __forceinline__ void prepare_q(const Params& p, int token, int group,
                                        QTile& sq, int thread) {
    if constexpr (PackedQ) {
        const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(token) * p.stride_q_s_q;
        CUTE_UNROLL
        for (int i = thread; i < 64 * 32; i += Threads)
            *reinterpret_cast<uint4*>(&sq(i % 64, i / 64 * 16)) =
                reinterpret_cast<const uint4*>(row)[i];
        return;
    }
    if constexpr (!Norm) {
        const auto* source = static_cast<const cutlass::bfloat16_t*>(p.q)
            + int64_t(token) * p.stride_q_s_q;
        if (p.q_scale == 1.f && (reinterpret_cast<uintptr_t>(source) & 15) == 0) {
            const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
            // Adjacent threads read adjacent dim-16 projection chunks. Keep the
            // BF16 input transactions coalesced before writing swizzled Q8.
            CUTE_UNROLL
            for (int chunk = thread; chunk < 64 * 32; chunk += Threads) {
                const int head = chunk % 64;
                const int dim = chunk / 64 * 16;
                const auto* src = source + (dim / 16) * p.h_q * 16 + (group * 64 + head) * 16;
                cute::uint128_t packed;
                if (dim < 448) {
                    packed = load_projected_q16(src);
                } else {
                    const cute::uint128_t lo = *reinterpret_cast<const cute::uint128_t*>(src);
                    const cute::uint128_t hi = *reinterpret_cast<const cute::uint128_t*>(src + 8);
                    auto* pairs = reinterpret_cast<uint16_t*>(&packed);
                    CUTE_UNROLL
                    for (int j = 0; j < 16; j += 2) {
                        const auto* half = reinterpret_cast<const cutlass::bfloat16_t*>(j < 8 ? &lo : &hi);
                        const int pair = (dim + j - 448) / 2;
                        float2 x{float(half[j & 7]), float(half[(j & 7) + 1])};
                        x = rotate(x, rope[pair], rope[32 + pair]);
                        const __ppu_bfloat162 bf = FLASH_MLA_FLOATS2BF162_RN(x.x, x.y);
                        pairs[j / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                            *reinterpret_cast<const __ppu_bfloat162_raw*>(&bf));
                    }
                }
                *reinterpret_cast<cute::uint128_t*>(&sq(head, dim)) = packed;
            }
            return;
        }
    }
    CUTE_UNROLL
    for (int tid = thread; tid < 512; tid += Threads) {
        const int head = tid / 8, lane = tid & 7;
        const int actual_head = group * 64 + head;
        const auto* q = static_cast<const cutlass::bfloat16_t*>(p.q) + int64_t(token) * p.stride_q_s_q;
        const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
        float values[64];
        float sum = 0.f;
        CUTE_UNROLL
        for (int j = 0; j < 64; j += 2) {
            const int dim = lane * 64 + j;
            const int offset = (dim / 16) * p.h_q * 16 + actual_head * 16 + dim % 16;
            float2 x{float(q[offset]), float(q[offset + 1])};
            if constexpr (Norm) {
                sum = fmaf(x.x, x.x, sum);
                sum = fmaf(x.y, x.y, sum);
            }
            if (dim >= 448) {
                const int pair = (dim - 448) / 2;
                x = rotate(x, rope[pair], rope[32 + pair]);
                // Match the BF16 rounding point of the existing Mega Q loader.
                x = {float(cutlass::bfloat16_t(x.x)), float(cutlass::bfloat16_t(x.y))};
            }
            values[j] = x.x;
            values[j + 1] = x.y;
        }
        CUTE_UNROLL
        for (int d = 1; d < 8; d *= 2) {
            if constexpr (Norm) sum += __shfl_xor_sync(0xffffffff, sum, d);
        }
        // Once a small Q rounds to zero in E4M3, scaling QK cannot recover it.
        const float inv = (Norm ? rsqrtf(sum / 512.f + p.rms_norm_eps) : 1.f) / p.q_scale;
        CUTE_UNROLL
        for (int j = 0; j < 64; j += 16) {
            uint4 packed;
            auto* pairs = reinterpret_cast<uint16_t*>(&packed);
            CUTE_UNROLL
            for (int i = 0; i < 16; i += 2)
                pairs[i / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                    make_float2(values[j + i] * inv, values[j + i + 1] * inv));
            *reinterpret_cast<uint4*>(&sq(head, lane * 64 + j)) = packed;
        }
    }
}

// Projected Q is independent of the optional sparse length. Start three
// 64-channel bands before that length can stall the first gather.
constexpr int StreamingQueryBands = 3;

// The row width is known before the optional per-token length arrives.
// Read only inside that width. Mask both copies by length before validating
// IDs so that arbitrary values in a padded suffix never address the KV pool.
struct StreamIndices {
    int rows[3];
    int first[2];

    __device__ __forceinline__ void load(const Params& p, int token, int tid) {
        static_assert(ThreeStageMaxIndices == 3 * Threads);
        const int* row = p.indices + int64_t(token) * p.stride_indices_s_q;
        // Keep each index load warp-wide. Slots beyond the physical
        // width alias element zero and are discarded by the length mask
        // before validating IDs, even for the separate first-tile copy.
        if (p.topk > 0) {
            auto read = [&](int i) { return row[i < p.topk ? i : 0]; };
            CUTE_UNROLL
            for (int r = 1; r >= 0; --r)
                first[r] = read((tid >> 3) + 32 * r);
            CUTE_UNROLL
            for (int j = 2; j >= 0; --j)
                rows[j] = read(tid + j * Threads);
        } else {
            rows[0] = rows[1] = rows[2] = first[0] = first[1] = -1;
        }
    }
};

__device__ __forceinline__ void publish_stream_indices(
        const Params& p, const int (&values)[3], int* ids, uint32_t* masks, int tid) {
    CUTE_UNROLL
    for (int j = 0; j < 3; ++j) {
        const int i = tid + j * Threads;
        const bool valid = unsigned(values[j]) < unsigned(p.s_kv);
        ids[i] = valid ? values[j] : -1;
        const uint32_t bits = __ballot_sync(0xffffffffu, valid);
        if ((tid & 31) == 0) masks[i / 32] = bits;
    }
}

template<bool LocalRows = false>
__device__ __forceinline__ void prepare_indices(const Params& p, int token, int* ids,
                                               int width, int tid, uint32_t* validity = nullptr) {
    const int main_width = (p.topk + 63) / 64 * 64;
    const int main_length = p.topk_length ? max(0, min(p.topk, p.topk_length[token])) : p.topk;
    const int extra_length = p.extra_topk_length
        ? max(0, min(p.extra_topk, p.extra_topk_length[token])) : p.extra_topk;
    const int main_rows = p.num_blocks * p.page_block_size;
    const int extra_rows = p.extra_num_blocks * p.extra_page_block_size;
    for (int i = tid; i < width; i += Threads) {
        int value = -1;
        if (i < main_length) {
            const int v = p.indices[int64_t(token) * p.stride_indices_s_q + i];
            if (unsigned(v) < unsigned(main_rows)) value = v;
        } else if (i >= main_width && i - main_width < extra_length) {
            const int v = p.extra_indices[int64_t(token) * p.stride_extra_indices_s_q + i - main_width];
            if (unsigned(v) < unsigned(extra_rows)) value = LocalRows ? v : v + main_rows;
        }
        ids[i] = value;
        if (validity) {
            // width is padded to64 rows, so each participating warp votes
            // with all32 lanes even for a ragged sparse-list tail.
            const uint32_t bits = __ballot_sync(0xffffffff, value >= 0);
            if ((i & 31) == 0) validity[i / 32] = bits;
        }
    }
}

// Streaming Q and KV each occupy four 128-byte bands. A band contains
// 64 rows, swizzled in 16-byte packets within each group of eight rows.
template<int Rows = 64>
struct PrefillTile128 {
    E4M3* data;
    __device__ __forceinline__ E4M3& operator()(int row, int dim) const {
        const int column = (dim % 128) ^ ((row & 7) * 16);
        return data[(dim / 128) * (Rows * 128) + row * 128 + column];
    }

    // A warp copies four rows in each 32-row half. All eight IDs have
    // already been range checked. A full warp can omit the zero-fill
    // predicate and reuse one swizzled destination across the four panels.
    enum class Part { All, Lead, Rest };

    // PPU 1.5 groups pairs of 128-channel bands by 32-row half.
    static constexpr int HalfBytes = SplitKV ? 8192 : 4096;
    __device__ __forceinline__ static int band_offset(int band) {
        if constexpr (SplitKV) return (band / 2) * 16384 + (band % 2) * 4096;
        return band * PanelBytes;
    }

    template<Part Which = Part::All>
    __device__ __forceinline__ void gather_next(const uint8_t* base, const int (&ids)[2],
                                               int tid, bool full, int delta = 0) const {
        static_assert(Rows == 64 && Threads == 256);
        const int col = (tid & 7) * 16;
        const int offset = (tid ^ ((tid >> 3) & 7)) * 16;
        using Packet = cute::uint128_t;
        // Issue panels 0, 2, 1, 3 while keeping the shared layout unchanged.
        if (full) {
            CUTE_UNROLL
            for (int r = 0; r < 2; ++r) {
                const auto* src = base + int64_t(ids[r]) * 512 + col;
                CUTE_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const int j = (i & 1) * 2 + (i >> 1);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
                    const bool rotating = r == 1 && j >= 2;
                    if constexpr (Which == Part::Lead) { if (!rotating) continue; }
                    if constexpr (Which == Part::Rest) { if (rotating) continue; }
                    const int extra = rotating ? delta : 0;
#else
                    if constexpr (Which == Part::Lead) { if (j != LeadPanel) continue; }
                    if constexpr (Which == Part::Rest) { if (j == LeadPanel) continue; }
                    const int extra = j == LeadPanel ? delta : 0;
#endif
                    cute::PPU_CP_ASYNC_CACHEGLOBAL<Packet>::copy(
                        *reinterpret_cast<const Packet*>(src + j * 128),
                        *reinterpret_cast<Packet*>(data + offset + r * HalfBytes + band_offset(j) + extra));
                }
            }
        } else {
            CUTE_UNROLL
            for (int r = 0; r < 2; ++r) {
                const auto* src = base + int64_t(max(ids[r], 0)) * 512 + col;
                CUTE_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const int j = (i & 1) * 2 + (i >> 1);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
                    const bool rotating = r == 1 && j >= 2;
                    if constexpr (Which == Part::Lead) { if (!rotating) continue; }
                    if constexpr (Which == Part::Rest) { if (rotating) continue; }
                    const int extra = rotating ? delta : 0;
#else
                    if constexpr (Which == Part::Lead) { if (j != LeadPanel) continue; }
                    if constexpr (Which == Part::Rest) { if (j == LeadPanel) continue; }
                    const int extra = j == LeadPanel ? delta : 0;
#endif
                    cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<Packet>::copy(
                        *reinterpret_cast<const Packet*>(src + j * 128),
                        *reinterpret_cast<Packet*>(data + offset + r * HalfBytes + band_offset(j) + extra), ids[r] >= 0);
                }
            }
        }
    }
};

template<bool FlatCache, bool LocalRows = false, bool CheckedSnapshot = false, class KTile>
__device__ __forceinline__ void issue_k(const Params& p, KTile& sk, const int* ids, int tid,
                                        const uint8_t* tile_base = nullptr, int pool_rows = 0) {
    constexpr int Repeats = 512 / Threads;
    const int lane = tid & 7;
    const int main_rows = p.num_blocks * p.page_block_size;
    CUTE_UNROLL
    for (int r = 0; r < Repeats; ++r) {
        const int row = (tid + r * Threads) / 8;
        const int token = ids[row];
        // A snapshot is a caller-owned tensor. Bounds also hold if its
        // contents were changed or it is used with a smaller pool.
        const bool valid = CheckedSnapshot ? static_cast<unsigned>(token) < static_cast<unsigned>(pool_rows)
                                           : token >= 0;
        const bool extra = !LocalRows && token >= main_rows;
        const int pos = valid ? token - (extra ? main_rows : 0) : 0;
        const auto* base = LocalRows ? tile_base : static_cast<const uint8_t*>(extra ? p.extra_kv : p.kv);
        int64_t offset;
        if constexpr (FlatCache) {
            // Contiguous native pages form one flat row array. Eliminate page
            // division/modulo from every token gather in the common case.
            offset = int64_t(pos) * 512;
        } else {
            // Native prefill passes a single pool with one row per page.
            // Its physical stride also covers padded workspaces.
            offset = int64_t(pos) * p.stride_kv_s_kv;
        }
        const uint8_t* source = base + offset;
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            const int dim = lane * 16 + j * 128;
            cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                *reinterpret_cast<const cute::uint128_t*>(source + dim),
                *reinterpret_cast<cute::uint128_t*>(&sk(row, dim)), valid);
        }
    }
}

template<int Heads = 64, class Output>
__device__ __forceinline__ void store_output(const Params& p, int token, int group,
                                            const Output& staged, int thread) {
    CUTE_UNROLL
    for (int tid = thread; tid < Heads * 8; tid += Threads) {
        const int head = tid % Heads, chunk = tid / Heads;
        const int actual_head = group * Heads + head;
        const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
        CUTE_UNROLL
        for (int step = 0; step < 2; ++step) {
            const int tile = chunk + step * 8;
            float values[32];
            float amax = 0.f;
            CUTE_UNROLL
            for (int i = 0; i < 32; i += 2) {
                float2 x{staged(head, tile * 32 + i), staged(head, tile * 32 + i + 1)};
                if (tile >= 14) {
                    const int pair = (tile - 14) * 16 + i / 2;
                    x = rotate(x, rope[pair], -rope[32 + pair]);
                }
                values[i] = x.x;
                values[i + 1] = x.y;
                amax = fmaxf(amax, fmaxf(fabsf(x.x), fabsf(x.y)));
            }
            const float raw = fmaxf(amax, 1e-4f) / 448.f;
            const int code = int((__float_as_uint(raw) - 1u) >> 23) + 1;
            const float inv = __uint_as_float(uint32_t(254 - code) << 23);
            alignas(16) uint16_t packed[16];
            CUTE_UNROLL
            for (int i = 0; i < 32; i += 2)
                packed[i / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                    make_float2(values[i] * inv, values[i + 1] * inv));
            const int wv_group = actual_head / 8, in_group = actual_head & 7;
            const int64_t offset = int64_t(token) * p.h_q * 512 + wv_group * 4096 + tile * 256 + in_group * 32;
            auto* dst = reinterpret_cast<uint4*>(p.out_fp8 + offset);
            const auto* words = reinterpret_cast<const uint4*>(packed);
            dst[0] = words[0];
            dst[1] = words[1];
            const int sf_index = tile * 8 + in_group;
            auto* word = p.out_sf + token + int64_t(wv_group) * p.stride_out_sf_group
                + int64_t(sf_index / 4) * p.stride_out_sf_word;
            reinterpret_cast<uint8_t*>(word)[sf_index % 4] = uint8_t(code);
        }
    }
}

template<int Heads, class Output>
__device__ __forceinline__ void store_block32_warp_output(
    const Params& p, int token, int group, const Output& staged, int thread) {
    const int warp = thread / 32, lane = thread & 31;
    const int actual_group = group * (Heads / 8) + warp;
    const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
        const int offset = step * 512 + lane * 16;
        const int head = warp * 8 + ((offset / 32) & 7);
        const int dim = (offset / 256) * 32 + (offset & 31);
        float values[16];
        float maximum = 0.f;
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2) {
            float2 x{staged(head, dim + i), staged(head, dim + i + 1)};
            if (dim >= 448) {
                const int pair = (dim - 448 + i) / 2;
                x = rotate(x, rope[pair], -rope[32 + pair]);
            }
            values[i] = x.x;
            values[i + 1] = x.y;
            maximum = fmaxf(maximum, fmaxf(fabsf(x.x), fabsf(x.y)));
        }
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1));
        const float raw = fmaxf(maximum, 1e-4f) / 448.f;
        const int code = int((__float_as_uint(raw) - 1u) >> 23) + 1;
        const float inverse = __uint_as_float(uint32_t(254 - code) << 23);
        alignas(16) uint16_t packed[8];
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2)
            packed[i / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(values[i] * inverse, values[i + 1] * inverse));
        const int64_t output = (int64_t(token) * p.n_wv_group + actual_group) * 4096 + offset;
        *reinterpret_cast<uint4*>(p.out_fp8 + output) = *reinterpret_cast<const uint4*>(packed);
        if ((lane & 1) == 0) {
            const int block = offset / 32;
            auto* word = p.out_sf + token + int64_t(actual_group) * p.stride_out_sf_group
                + int64_t(block / 4) * p.stride_out_sf_word;
            reinterpret_cast<uint8_t*>(word)[block % 4] = uint8_t(code);
        }
    }
}

template<int Heads, class Output>
__device__ __forceinline__ void store_channelwise_output(
    const Params& p, int token, int group, const Output& staged, int thread) {
    const int warp = thread / 32, lane = thread & 31;
    // A warp owns the complete eight-head WV contraction. Its maximum needs
    // no cross-warp scratch or CTA barrier, including the compact H32 tile.
    if (warp >= Heads / 8) return;
    const int actual_group = group * (Heads / 8) + warp;
    const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    float values[128];
    float maximum = 0.f;
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
        const int offset = step * 512 + lane * 16;
        const int head = warp * 8 + ((offset / 32) & 7);
        const int dim = (offset / 256) * 32 + (offset & 31);
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2) {
            float2 x{staged(head, dim + i), staged(head, dim + i + 1)};
            if (dim >= 448) {
                const int pair = (dim - 448 + i) / 2;
                x = rotate(x, rope[pair], -rope[32 + pair]);
            }
            values[step * 16 + i] = x.x;
            values[step * 16 + i + 1] = x.y;
            maximum = fmaxf(maximum, fmaxf(fabsf(x.x), fabsf(x.y)));
        }
    }
    CUTE_UNROLL
    for (int delta = 16; delta > 0; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
    const float scale = fmaxf(maximum, 1e-4f) / 448.f;
    const float inverse = 1.f / scale;
    if (lane == 0)
        reinterpret_cast<float*>(p.out_sf)[int64_t(token) * p.n_wv_group + actual_group] = scale;
    CUTE_UNROLL
    for (int step = 0; step < 8; ++step) {
        alignas(16) uint16_t packed[8];
        CUTE_UNROLL
        for (int i = 0; i < 16; i += 2)
            packed[i / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(
                values[step * 16 + i] * inverse, values[step * 16 + i + 1] * inverse));
        const int64_t offset = (int64_t(token) * p.n_wv_group + actual_group) * 4096
            + step * 512 + lane * 16;
        *reinterpret_cast<uint4*>(p.out_fp8 + offset) = *reinterpret_cast<const uint4*>(packed);
    }
}

// The QK N warps own complementary 16-column halves of a PV K32 atom.
// Pack the two half-fragments directly into the reader's lane order.
template<class Traits, int BM, int ScoreValues, bool CheckSaturation = false, bool SplitP = false, bool LaneSum = false, bool Residual = false, class Scores>
__device__ __forceinline__ unsigned publish_pv_fragments(
    Scores& scores, E4M3* shared_p, float* sums, int lane, int wm, int wn,
    int r0, int r1, float mx0, float mx1, float scale_log2, float2* lane_mass = nullptr) {
    static_assert((ScoreValues == 16 && Traits::QKWarpN == 2) ||
                  (ScoreValues == 8 && Traits::QKWarpN == 4));
    static_assert(!SplitP || (ScoreValues == 16 && Traits::QKWarpN == 2));
    unsigned clipped = 0;
    float partial[2] = {};
    uint16_t pairs[ScoreValues / 2];
    if constexpr (Residual) {
        // Below 2^-6 the E4M3 grid is spaced by 2^-9. Recover the signed
        // remainder from the original FP32 exponential, before packing. A
        // 2^18 boost maps the largest residual (2^-10) to 256 without clipping.
        auto residual = [&](float score, float mx) {
            const float weight = flashmla_fp8_std::probability_weight<true>(score, scale_log2, mx);
            const float units = fminf(weight, 0x1p-6f) * 512.f;
            return (units - rintf(units)) * 512.f;
        };
        CUTE_UNROLL
        for (int e = 0; e < ScoreValues; e += 2) {
            const float mx = Traits::score_row_offset(e) ? mx1 : mx0;
            pairs[e / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(residual(scores(e), mx), residual(scores(e + 1), mx)));
        }
    } else
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    if constexpr (LaneSum && CheckSaturation) {
        // Speculation reuses the two exponent biases. Pack each group
        // before starting the next, then sum the pairs in head order.
        static_assert(ScoreValues == 16 && SplitP);
        float subtotal[8];
        CUTE_UNROLL
        for (int base = 6; base >= 0; base -= 2) {
            float2 values[2];
            CUTE_UNROLL
            for (int j = 0; j < 2; ++j) {
                const int pair = base + j;
                const float bias = (pair & 1) ? mx1 : mx0;
                values[j].x = exp2f(fmaf(scores(2 * pair), scale_log2, bias));
                values[j].y = exp2f(fmaf(scores(2 * pair + 1), scale_log2, bias));
            }
            CUTE_UNROLL
            for (int j = 0; j < 2; ++j) {
                const int pair = base + j;
                const float2 value = values[j];
                pairs[pair] = flashmla::sparse_native_fp8::pack_e4m3_pair(value);
                subtotal[pair] = value.x + value.y;
            }
        }
        CUTE_UNROLL
        for (int pair = 0; pair < 8; ++pair) {
            if (pair < 2) partial[pair] = subtotal[pair];
            else partial[pair & 1] += subtotal[pair];
        }
    } else
#endif
    {
        auto save_pair = [&](int e, uint16_t word) { pairs[e / 2] = word; };
        flashmla_fp8_std::quantize_probability<Traits, ScoreValues, true>(
            scores, partial, mx0, mx1, scale_log2, save_pair);
    }
    CUTE_UNROLL
    for (int k = 0; k < ScoreValues / 8; ++k) {
        const int pair = Traits::QKWarpN == 4 ? wn / 2 : k;
        const uint2 fragment{
            uint32_t(pairs[k * 4]) | (uint32_t(pairs[k * 4 + 2]) << 16),
            uint32_t(pairs[k * 4 + 1]) | (uint32_t(pairs[k * 4 + 3]) << 16)};
        // Match the decode reference's separate 256-byte key-half planes.
        const int offset = SplitP
            ? (wm * 2 + pair) * 512 + (wn & 1) * 256 + lane * 8
            : ((wm * 2 + pair) * 32 + lane) * 16 + (wn & 1) * 8;
        *reinterpret_cast<uint2*>(shared_p + offset) = fragment;
        if constexpr (CheckSaturation) {
            // Positive E4M3 bytes cannot carry into their neighbor when adding two.
            // Codes 0x7e and 0x7f flag possible saturation or a NaN.
            clipped |= (fragment.x + 0x02020202u) | (fragment.y + 0x02020202u);
        }
    }
    if constexpr (Residual) return 0;
    if constexpr (LaneSum) {
        *lane_mass = make_float2(partial[0], partial[1]);
    } else {
        // FP32 recovery and long rows normalize PV by the same rounded
        // weights consumed by MMA. Keep the unrounded sum for the public LSE.
        if (lane_mass) {
            float mass[2] = {};
            CUTE_UNROLL
            for (int i = 0; i < ScoreValues / 2; ++i) {
                cutlass::Array<cutlass::float_e4m3_t, 2> packed;
                memcpy(&packed, pairs + i, sizeof(packed));
                const auto p = cutlass::NumericArrayConverter<float, cutlass::float_e4m3_t, 2>{}(packed);
                mass[i & 1] += p[0] + p[1];
            }
            *lane_mass = make_float2(mass[0], mass[1]);
        }
        CUTE_UNROLL
        for (int row = 0; row < 2; ++row) {
            partial[row] += __shfl_xor_sync(0xffffffff, partial[row], 1);
            partial[row] += __shfl_xor_sync(0xffffffff, partial[row], 2);
        }
        if ((lane & 3) == 0) {
            sums[wn * BM + r0] = partial[0];
            sums[wn * BM + r1] = partial[1];
        }
    }
    return clipped & 0x80808080u;
}

// On a potentially clipped tile all heads recompute their probabilities at
// the updated exponent and rescale the prior PV accumulator accordingly.
__device__ __forceinline__ float2 unpack_verify_half(uint32_t word) {
    return __half22float2(*reinterpret_cast<const __half2*>(&word));
}

__device__ __forceinline__ uint32_t scale_verify_half(uint32_t word, float factor) {
    const __half2 packed = *reinterpret_cast<const __half2*>(&word);
    if (factor == 0.f || factor >= 0x1p-24f) {
        const __half2 product = __hmul2(packed, __floats2half2_rn(factor, factor));
        return *reinterpret_cast<const uint32_t*>(&product);
    }
    const float2 a = __half22float2(packed);
    const __half2 product = __floats2half2_rn(a.x * factor, a.y * factor);
    return *reinterpret_cast<const uint32_t*>(&product);
}

template<class Output>
__device__ __forceinline__ void rescale_half_fragments(Output& acc, const float* factors, int row) {
    CUTE_UNROLL
    for (int m = 0; m < 4; ++m) {
        CUTE_UNROLL
        for (int h = 0; h < 2; ++h) {
            const float factor = factors[(2 * m + h) * 8 + row];
            const bool use_half = factor == 0.f || factor >= 0x1p-24f;
            const __half2 packed_factor = __floats2half2_rn(factor, factor);
            CUTE_UNROLL
            for (int n = 0; n < 4; ++n) {
                CUTE_UNROLL
                for (int pair = 0; pair < 2; ++pair) {
                    const int e = h + 2 * pair;
                    uint32_t word = acc(e, m, n);
                    if (use_half) {
                        const auto value = *reinterpret_cast<const __half2*>(&word);
                        const auto scaled = __hmul2(value, packed_factor);
                        word = *reinterpret_cast<const uint32_t*>(&scaled);
                    } else word = scale_verify_half(word, factor);
                    acc(e, m, n) = word;
                }
            }
        }
    }
}

template<class Traits, int BM, int ScoreValues, bool SplitP = false, bool LaneSum = false, bool FinalTile = false, class Scores, class Output, class PrefetchP>
__device__ __forceinline__ void guarded_probability_tile(
        Scores& scores, Output& output, E4M3* probabilities, float* partial_max,
        float* partial_sum, float* running_max, float& running_sum, float2& denominator, float* factors,
        int* rescale, unsigned* votes, int tile, int wm, int wn, int lane, int r0, int r1, float scale,
        float2& lane_max, float& pv_sum, PrefetchP prefetch_p, int live_tiles) {
    const int tid = threadIdx.x;
    const int warp = LaneSum ? UNIF(tid / 32) : tid / 32;
    static_assert(!LaneSum || Traits::QKWarpN == 2);
    float owner_factor = 1.f;
    float2 local = make_float2(0.f, 0.f);
    // Streaming can reuse the softmax sum. The wider shared layout of
    // FP32 kernels has two spare planes for the rounded PV mass.
    float* mass = partial_sum + (LaneSum ? 0 : 2 * BM);
    auto publish_denominator = [&](float2 sum) {
        sum.x += __shfl_xor_sync(0xffffffffu, sum.x, 1);
        sum.x += __shfl_xor_sync(0xffffffffu, sum.x, 2);
        sum.y += __shfl_xor_sync(0xffffffffu, sum.y, 1);
        sum.y += __shfl_xor_sync(0xffffffffu, sum.y, 2);
        if ((lane & 3) == 0) {
            mass[wn * BM + r0] = sum.x;
            mass[wn * BM + r1] = sum.y;
        }
    };
    // Streaming starts with zero PV and denominator, so the first tile
    // needs the guarded exponent but no rescaling of a previous fragment.
    if constexpr (LaneSum) {
        if (tile == 0) {
            // An interior tile has already published its partial maxima
            // at the KV refill barrier. A single-tile row has no refill.
            if constexpr (FinalTile) {
                flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(
                    scores, partial_max, lane, wn, r0, r1);
                __syncthreads();
            }
            // Four lanes share two heads. Compute one peak per lane and
            // broadcast the even/odd pair without another CTA barrier.
            const int row = (lane & 1) ? r1 : r0;
            // Keep one bit of headroom. Reserving four extra bits can round
            // hundreds of small, collectively significant weights to zero.
            const float peak = fmaxf(partial_max[row], partial_max[BM + row]);
            const float val = peak == NEG_INF ? NEG_INF : __fmul_rn(peak, scale) + 1.f;
            lane_max.x = __shfl_sync(0xffffffffu, val, lane & ~3);
            lane_max.y = __shfl_sync(0xffffffffu, val, (lane & ~3) + 1);
            // The vote barrier orders these stores before refresh or output.
            if (wn == 0 && (lane & 3) == 0) {
                running_max[r0] = lane_max.x;
                running_max[r1] = lane_max.y;
            }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
            // Shared state holds the peak. Cache the bias until refresh.
            lane_max.x = flashmla_fp8_std::LOG2_P_SCALE - lane_max.x;
            lane_max.y = flashmla_fp8_std::LOG2_P_SCALE - lane_max.y;
#endif
        }
    }
    bool refresh = !LaneSum && tile == 0;
    if (!refresh) {
        const unsigned clipped = publish_pv_fragments<Traits, BM, ScoreValues, true, SplitP, LaneSum>(
            scores, probabilities, partial_sum, lane, wm, wn, r0, r1,
            LaneSum ? lane_max.x : running_max[r0], LaneSum ? lane_max.y : running_max[r1], scale, &local);
        local.x += denominator.x;
        local.y += denominator.y;
        // This shared publication is consumed only after the vote barrier.
        if constexpr (FinalTile) publish_denominator(local);
        const unsigned bad = __ballot_sync(0xffffffffu, clipped != 0);
        if constexpr (LaneSum) {
            // Reserve one bit per tile. Only saturated warps write, and no
            // reset barrier is needed between successive tiles.
            static_assert(ThreeStageMaxIndices <= 32 * 64);
            const unsigned bit = 1u << tile;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
            if (clipped) atomicOr(votes, bit);
            __syncthreads();
            const unsigned seen = UNIF(*votes);
            // The max-reduction barrier precedes any repair stores.
            prefetch_p();
            // Tile zero already has its exact peak. Ignore its bit, even
            // if set. At tile t all earlier bits sum to less than 2^t.
            refresh = seen >= (bit < 2u ? 2u : bit);
#else
            if (lane == 0 && bad) atomicOr(votes, bit);
            __syncthreads();
            refresh = tile != 0 && (UNIF(*votes) & bit) != 0;
#endif
        } else {
            if (lane == 0) reinterpret_cast<uint8_t*>(votes)[warp] = bad != 0;
            __syncthreads();
            refresh = UNIF(votes[0] | votes[1]) != 0;
        }
    }
    if (refresh) {
        if (tid == 0) *rescale = 0;
        flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(
            scores, partial_max, lane, wn, r0, r1);
        __syncthreads();
        if (tid < BM) {
            const float old = running_max[tid];
            const float peak = fmaxf(partial_max[tid], partial_max[BM + tid]);
            const float scaled = __fmul_rn(peak, scale);
            const float next = peak != NEG_INF && scaled > old ? scaled + 1.f : old;
            const float factor = old == NEG_INF ? 1.f : exp2f(old - next);
            running_max[tid] = next;
            owner_factor = factor;
            factors[tid] = factor;
            if (factor != 1.f) *rescale = 1;
        }
        __syncthreads();
        // Streaming reuses the corrected exponents until another saturation.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (LaneSum) {
            lane_max = make_float2(flashmla_fp8_std::LOG2_P_SCALE - running_max[r0],
                                   flashmla_fp8_std::LOG2_P_SCALE - running_max[r1]);
        }
#else
        if constexpr (LaneSum) lane_max = make_float2(running_max[r0], running_max[r1]);
#endif
        publish_pv_fragments<Traits, BM, ScoreValues, false, SplitP, LaneSum>(
            scores, probabilities, partial_sum, lane, wm, wn, r0, r1,
            running_max[r0], running_max[r1], scale, &local);
        // Rescale the previous denominator just like the previous PV.
        local.x = fmaf(denominator.x, factors[r0], local.x);
        local.y = fmaf(denominator.y, factors[r1], local.y);
        if constexpr (FinalTile) publish_denominator(local);
        if (*rescale) {
            if constexpr (std::is_same_v<typename Output::value_type, uint32_t>)
                rescale_half_fragments(output, factors, lane / 4);
            else flashmla_fp8_std::rescale_output<Traits, BM>(output, factors, lane / 4);
        }
        __syncthreads();
        // Replace the provisional fragments with the corrected ones.
        if constexpr (SplitKV) prefetch_p();
    }
    if constexpr (FinalTile) {
        if constexpr (LaneSum) {
            // The FP32 partial for each head covers eight keys per lane
            // per tile. Check before the head reduction, where a second
            // peak could hide a tail near the E4M3 zero bin. Exclude empty
            // tiles so appending fully masked keys cannot change recovery.
            const float limit = live_tiles * (8.f * 0x1p-9f);
            const bool tiny = (local.x > 0.f && local.x <= limit)
                           || (local.y > 0.f && local.y <= limit);
            const unsigned mask = __ballot_sync(0xffffffffu, tiny);
            if (lane == 0 && mask) atomicOr(votes + 1, 2u);
        }
        if (tid < BM) {
            pv_sum = mass[tid] + mass[BM + tid];
            if constexpr (LaneSum) running_sum = pv_sum;
        }
    } else {
        denominator = local;
    }
    if constexpr (!LaneSum) {
        if (tid < BM) {
            const float tile_sum = partial_sum[tid] + partial_sum[BM + tid];
            running_sum = refresh ? running_sum * owner_factor + tile_sum : running_sum + tile_sum;
        }
    }
}

// b16 transpose returns two adjacent V channels. Arrange the K bytes in the
// same order as publish_pv_fragments. The n permutation is undone on output.
template<int Heads, bool PairColumns = false, class PFragment, class PVMma, class Output>
__device__ __forceinline__ void accumulate_pv_direct(
    E4M3* shared_k, const E4M3* shared_p, PFragment& rP, PVMma mpv, Output& acc_o) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    using VLoad = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, 64, 32, true, true, 8>;
    auto slice = mpv.get_slice(threadIdx.x);
    auto rV = slice.partition_fragment_B(
        make_tensor(make_smem_ptr(shared_k), Layout<Shape<_512, _64>, Stride<_1, _512>>{}));
    CUTE_UNROLL
    for (int k = 0; k < 2; ++k) {
        CUTE_UNROLL
        for (int m = 0; m < Heads / 16; ++m) {
            const auto* pp = reinterpret_cast<const uint4*>(shared_p);
            const uint4 words = pp[(m * 2 + k) * 32 + lane];
            auto* a = reinterpret_cast<uint32_t*>(&rP(0, m, k));
            a[0] = words.x;
            a[1] = words.y;
            a[2] = words.z;
            a[3] = words.w;
        }
        CUTE_UNROLL
        for (int pair = 0; pair < 2; ++pair) {
            uint32_t lower[4], upper[4];
            VLoad::copy(lower, shared_k, 32 * k, 16 * pair, warp);
            VLoad::copy(upper, shared_k, 32 * k + 16, 16 * pair, warp);
            CUTE_UNROLL
            for (int h = 0; h < 2; ++h) {
                const int n = 2 * pair + h;
                auto* b = reinterpret_cast<uint32_t*>(&rV(0, n, k));
                b[0] = __byte_perm(lower[h * 2], lower[h * 2 + 1], 0x6420);
                b[1] = __byte_perm(upper[h * 2], upper[h * 2 + 1], 0x6420);
                b[2] = __byte_perm(lower[h * 2], lower[h * 2 + 1], 0x7531);
                b[3] = __byte_perm(upper[h * 2], upper[h * 2 + 1], 0x7531);
                if constexpr (!PairColumns) {
                    CUTE_UNROLL
                    for (int m = 0; m < Heads / 16; ++m)
                        cute::gemm(mpv, rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
                }
            }
            if constexpr (PairColumns) {
                CUTE_UNROLL
                for (int m = 0; m < Heads / 16; ++m) {
                    CUTE_UNROLL
                    for (int h = 0; h < 2; ++h) {
                        const int n = 2 * pair + h;
                        cute::gemm(mpv, rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
                    }
                }
            }
        }
    }
}

template<class A, class B, class C>
__device__ __forceinline__ void verify_mma_half(A a, B b, C c) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    const auto* x = reinterpret_cast<const uint32_t*>(&a(0));
    const auto* y = reinterpret_cast<const uint32_t*>(&b(0));
    auto* out = reinterpret_cast<uint32_t*>(&c(0));
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3};"
                 : "+r"(out[0]), "+r"(out[1]), "+r"(out[2]), "+r"(out[3])
                 : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]),
                   "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]));
#else
    assert(false && "FP8 half accumulation requires M890P");
#endif
}

template<class PFragment, class PVMma, class Output>
__device__ __forceinline__ void accumulate_pv_64_heads(
    E4M3* shared_k, const E4M3* shared_p, PFragment& rP, PVMma mpv, Output& acc_o) {
    const int lane = threadIdx.x % 32;
    // Every lane consumes the same V column tile; keep its address scalar.
    const int warp = threadIdx.x / 32;
    constexpr int CubeWords = 32;
    using VLoad = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, 64, CubeWords, true, true, 256 / CubeWords>;
    const int cube = warp;
    constexpr int channel = 0;
    auto slice = mpv.get_slice(threadIdx.x);
    auto rV = slice.partition_fragment_B(
        make_tensor(make_smem_ptr(shared_k), Layout<Shape<_512, _64>, Stride<_1, _512>>{}));
    uint32_t lower[2][2][4], upper[2][2][4];
    // Each V load supplies a pair of columns. Visit both columns before
    // moving to the next head fragment, keeping their independent MMA chains live.
    // Start K32 panel 1 after twelve panel-0 updates. The four overlapping
    // chains target different head/column fragments and preserve each dot product's K order.
    auto scheduled_packet = [](int step) {
        if (step < 12 || step >= 20) return step;
        const int offset = step - 12;
        return ((offset & 1) ? 16 : 12) + offset / 2;
    };
    CUTE_UNROLL
    for (int step = -1; step < 32; ++step) {
        const int next = scheduled_packet(step + 1);
        if (next < 32 && next % 8 == 0) {
            const int k = next / 16, pair = (next / 8) % 2;
            VLoad::copy(lower[k][pair], shared_k, k * 32, channel + pair * 16, cube);
            VLoad::copy(upper[k][pair], shared_k, k * 32 + 16, channel + pair * 16, cube);
        }
        if (next < 32 && next % 16 < 8 && next % 2 == 0) {
            const int k = next / 16, m = (next % 8) / 2;
            *reinterpret_cast<uint4*>(&rP(0, m, k)) =
                reinterpret_cast<const uint4*>(shared_p)[(m * 2 + k) * 32 + lane];
        }
        if (step >= 0) {
            const int packet = scheduled_packet(step);
            const int k = packet / 16, m = (packet % 8) / 2, n = ((packet / 8) % 2) * 2 + packet % 2;
            if (m == 0) {
                const uint32_t* lo = lower[k][n / 2] + (n % 2) * 2;
                const uint32_t* hi = upper[k][n / 2] + (n % 2) * 2;
                auto* v = reinterpret_cast<uint32_t*>(&rV(0, n, k));
                v[0] = __byte_perm(lo[0], lo[1], 0x6420);
                v[1] = __byte_perm(hi[0], hi[1], 0x6420);
                v[2] = __byte_perm(lo[0], lo[1], 0x7531);
                v[3] = __byte_perm(hi[0], hi[1], 0x7531);
            }
            if constexpr (std::is_same_v<typename Output::value_type, uint32_t>) {
                verify_mma_half(rP(_, m, k), rV(_, n, k), acc_o(_, m, n));
            } else {
                // Keep a large running PV value out of the next K32 reduction.
                Tensor partial = make_tensor_like(acc_o(_, m, n));
                clear(partial);
                cute::gemm(mpv, rP(_, m, k), rV(_, n, k), partial);
                CUTE_UNROLL
                for (int i = 0; i < size(partial); ++i) acc_o(i, m, n) += partial(i);
            }
        }
    }
}

// Each PV warp owns two 32-channel stripes. With split KV they are
// 256 channels apart, so packet 6 and 7 are in the rotating slot.
struct CompactV {
    uint32_t packets[2][2][2][4];

    using Addresses = int[2][2][2];

    // Transposed 16-bit loads give pairs of adjacent channels. Split
    // each pair into the even and odd byte columns consumed by PV.
    __device__ __forceinline__ void pack_pair(int k, int pair) {
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
            auto& words = packets[k][pair][i];
            CUTE_UNROLL
            for (int h = 0; h < 2; ++h) {
                const uint32_t x = words[2 * h], y = words[2 * h + 1];
                words[2 * h] = __byte_perm(x, y, 0x6420);
                words[2 * h + 1] = __byte_perm(x, y, 0x7531);
            }
        }
    }

    __device__ __forceinline__ static void prepare(Addresses& addr, E4M3* keys, int warp) {
        // 64 rows by 128 bytes per panel, in 16-byte address units.
        // Each warp takes 64 channels, split into two 32-channel pairs.
        const int base = int(reinterpret_cast<uintptr_t>(keys) / 16) + (warp / 2) * 512 + (warp & 1) * 4;
        CUTE_UNROLL
        for (int k = 0; k < 2; ++k) {
            CUTE_UNROLL
            for (int pair = 0; pair < 2; ++pair) {
                CUTE_UNROLL
                for (int i = 0; i < 2; ++i)
                    addr[k][pair][i] = UNIF(base + (k * 32 + i * 16) * 8 + pair * 2);
            }
        }
    }

    template<int Begin, int End>
    __device__ __forceinline__ void load(const Addresses& addr, int delta) {
        static_assert(0 <= Begin && Begin < End && End <= 8);
        CUTE_UNROLL
        for (int packet = Begin; packet < End; ++packet) {
            const int k = packet / 4, pair = (packet / 2) & 1, i = packet & 1;
            PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, true>{}(
                reinterpret_cast<int*>(packets[k][pair][i]), addr[k][pair][i] + delta, 1, 64, 0);
        }
    }
};

template<int PrefetchQ, class Output, class LoadQ>
__device__ __forceinline__ void accumulate_pv_64_compact(
        CompactV& saved, const CompactV::Addresses& addr, int delta,
        const E4M3* probabilities, Output& output, LoadQ load_q, const uint2 (&early_p)[2]) {
    const int lane = threadIdx.x & 31;
    CUTE_UNROLL
    for (int k = 0; k < 2; ++k) {
        CUTE_UNROLL
        for (int pair = 0; pair < 2; ++pair) {
            // Interior tiles can overlap the last two V packets with
            // independent products for the first 32 rows.
            if constexpr (SplitKV && PrefetchQ > 0) {
                if (k == 0 && pair == 1) saved.load<6, 8>(addr, delta);
            }
            // Only interior tiles in the split layout packed k=0 early.
            if (!SplitKV || PrefetchQ == 0 || k != 0) saved.pack_pair(k, pair);
            const auto& lower = saved.packets[k][pair][0];
            const auto& upper = saved.packets[k][pair][1];
            auto value0 = make_tensor<uint32_t>(Shape<_4>{});
            auto value1 = make_tensor<uint32_t>(Shape<_4>{});
            value0(0) = lower[0];
            value0(1) = upper[0];
            value0(2) = lower[1];
            value0(3) = upper[1];
            value1(0) = lower[2];
            value1(1) = upper[2];
            value1(2) = lower[3];
            value1(3) = upper[3];
            CUTE_UNROLL
            for (int m = 0; m < 4; ++m) {
                auto packet = make_tensor<uint32_t>(Shape<_4>{});
                const auto* plane = reinterpret_cast<const uint2*>(probabilities) + (m * 2 + k) * 64 + lane;
                const bool use_early = SplitKV && PrefetchQ > 0 && k == 0 && m < 2;
                *reinterpret_cast<uint2*>(&packet(0)) = use_early ? early_p[m] : plane[0];
                *reinterpret_cast<uint2*>(&packet(2)) = plane[32];
                // Reload 0, 2, 4, 6, 9, 1, 3 during PV. Split KV keeps
                // 5, 7 and 8 across tiles, the other layout keeps only 8.
                if constexpr (PrefetchQ > 0) {
                    static_assert(PrefetchQ == 10);
                    constexpr int Keep = SplitKV ? 3 : 1;
                    const int q = (k * 2 + pair) * 4 + m - (16 - PrefetchQ + Keep);
                    if (q >= 0 && q < PrefetchQ - Keep) {
                        const int slice = (q % 5) * 2 + q / 5;
                        load_q(slice == 8 ? 9 : slice);
                    }
                }
                verify_mma_half(packet, value0, output(_, m, pair * 2));
                verify_mma_half(packet, value1, output(_, m, pair * 2 + 1));
            }
        }
    }
}

template<int Heads, class Output, class Stage>
__device__ __forceinline__ void normalize_direct_pv(
    const Output& output, Stage& stage, const float (&row_scales)[Heads / 8], int lane, int warp) {
    CUTE_UNROLL
    for (int n = 0; n < 4; ++n) {
        const int dim = warp * 64 + n * 16 + (lane & 3) * 4;
        CUTE_UNROLL
        for (int m = 0; m < Heads / 16; ++m) {
            CUTE_UNROLL
            for (int half = 0; half < 2; ++half) {
                const int head = 16 * m + lane / 4 + 8 * half;
                const float scale = row_scales[m * 2 + half];
                const int j = 2 * half;
                *reinterpret_cast<float4*>(&stage(head, dim)) = make_float4(
                    output(j, m, n) * scale, output(j + 4, m, n) * scale,
                    output(j + 1, m, n) * scale, output(j + 5, m, n) * scale);
            }
        }
    }
}


// The PV fragment owns contiguous four-channel pieces. Keep them in registers
// through normalization and inverse RoPE. Eight warps contribute to each
// scale for the following WO-A contraction (eight heads by 512 channels).
template<class Output>
__device__ __forceinline__ void store_channelwise_fragment(
    const Params& p, int token, int head_group, Output& acc, const float (&rs)[8],
    char* scratch, int warp, int lane) {
    auto* partial = reinterpret_cast<float*>(scratch);
    auto* inverses = partial + 64;
    const int tid = warp * 32 + lane;
    const auto* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    CUTE_UNROLL
    for (int g = 0; g < 8; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        float maximum = 0.f;
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
            float2 a{acc(j, m, n) * rs[g], acc(j + 4, m, n) * rs[g]};
            float2 b{acc(j + 1, m, n) * rs[g], acc(j + 5, m, n) * rs[g]};
            if (warp == 7) {
                const int pair = n * 8 + (lane & 3) * 2;
                a = rotate(a, rope[pair], -rope[32 + pair]);
                b = rotate(b, rope[pair + 1], -rope[33 + pair]);
            }
            acc(j, m, n) = a.x;
            acc(j + 4, m, n) = a.y;
            acc(j + 1, m, n) = b.x;
            acc(j + 5, m, n) = b.y;
            const float absolute = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                                         fmaxf(fabsf(b.x), fabsf(b.y)));
            maximum = fmaxf(maximum, absolute);
        }
        // Nonnegative FP32 values have the same ordering as unsigned bits.
        maximum = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(maximum)));
        if (lane == 0) partial[g * 8 + warp] = maximum;
    }
    __syncthreads();
    const int64_t group_base = int64_t(token) * p.n_wv_group + head_group * 8;
    if (tid < 64) {
        float maximum = partial[tid];
        CUTE_UNROLL
        for (int d = 4; d > 0; d /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        if ((lane & 7) == 0) {
            const float scale = fmaxf(maximum, 1e-4f) / 448.f;
            inverses[tid / 8] = 1.f / scale;
            reinterpret_cast<float*>(p.out_sf)[group_base + tid / 8] = scale;
        }
    }
    __syncthreads();
    auto* output = p.out_fp8 + group_base * 4096;
    CUTE_UNROLL
    for (int g = 0; g < 8; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        const float inv = inverses[g];
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
            const int dim = warp * 64 + n * 16 + (lane & 3) * 4;
            const int offset = g * 4096 + (dim / 32) * 256 + (lane / 4) * 32 + (dim & 31);
            const uint32_t low = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(acc(j, m, n) * inv, acc(j + 4, m, n) * inv));
            const uint32_t high = flashmla::sparse_native_fp8::pack_e4m3_pair(
                make_float2(acc(j + 1, m, n) * inv, acc(j + 5, m, n) * inv));
            *reinterpret_cast<uint32_t*>(output + offset) = low | (high << 16);
        }
    }
}

// PV warps produce disjoint channel ranges. Stage the normalized values in
// [8-head group, D/32, head within group, D%32] order. A reading warp then
// owns the complete WO-A scale and its lanes write consecutive four-byte words.
template<bool PackedHalf = false, bool Remap = false, class Output>
__device__ __forceinline__ void store_prepared_channelwise_output(
    const Params& p, int token, int head_group, const Output& acc,
    const float (&row_scales)[8], char* scratch, int warp, int lane,
    const float* shared_scales = nullptr, const float* score_max = nullptr,
    float log2_scale = 0.f, const unsigned* overflow = nullptr) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    constexpr bool PairStores = Remap;
#else
    constexpr bool PairStores = false;
#endif
    auto* staged = reinterpret_cast<float*>(scratch);
    const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    if constexpr (Remap) {
        static_assert(PackedHalf && std::is_same_v<typename Output::value_type, uint32_t>);
        // Each producer owns four channels per 16-channel fragment.
        // Stage both fragments of a 32-channel stripe in one aligned store.
        auto* raw = reinterpret_cast<uint4*>(scratch);
        CUTE_UNROLL
        for (int i = 0; i < 16; ++i) {
            const int group = (i / 8) * 4 + i % 4;
            const int stripe = (i / 4) & 1;
            const int m = group / 2, h = group & 1, n = stripe * 2;
            // Swap adjacent producers on odd stripes so a read of both
            // stripes still spans distinct low addresses across the warp.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
            const int slot = PairStores ? (lane ^ (warp & 1)) : lane;
            raw[group * 512 + warp * 32 + stripe * 256 + slot] = make_uint4(
#else
            const int slot = PairStores ? (lane ^ stripe) : lane;
            raw[group * 512 + warp * 64 + stripe * 32 + slot] = make_uint4(
#endif
                acc(h, m, n), acc(h + 2, m, n), acc(h, m, n + 1), acc(h + 2, m, n + 1));
        }
    } else {
        CUTE_UNROLL
        for (int group = 0; group < 8; ++group) {
            CUTE_UNROLL
            for (int n = 0; n < 4; ++n) {
                const int m = group / 2, j = 2 * (group & 1);
                const int dim = warp * 64 + n * 16 + (lane & 3) * 4;
                const int offset = group * 4096 + (dim / 32) * 256 + (lane / 4) * 32 +
                                   ((dim & 31) ^ ((lane & 4) << 2));
                if constexpr (PackedHalf) {
                    static_assert(std::is_same_v<typename Output::value_type, uint32_t>);
                    auto* raw = reinterpret_cast<uint16_t*>(scratch);
                    *reinterpret_cast<uint2*>(raw + offset) = make_uint2(acc(j / 2, m, n), acc(j / 2 + 2, m, n));
                } else {
                    *reinterpret_cast<float4*>(staged + offset) = make_float4(
                        acc(j, m, n) * row_scales[group], acc(j + 4, m, n) * row_scales[group],
                        acc(j + 1, m, n) * row_scales[group], acc(j + 5, m, n) * row_scales[group]);
                }
            }
        }
    }
    // Streaming publishes the maxima, row scales and overflow vote with
    // the packed output. All three live beyond the 64 KiB staging area.
    __syncthreads();
    if constexpr (Remap) {
        const int tid = threadIdx.x;
        if (tid < 64) {
            const float peak = fmaxf(score_max[tid], score_max[64 + tid]);
            p.max_logits[int64_t(token) * p.h_q + tid] = peak * log2_scale * float(M_LN2);
        }
        const unsigned flags = UNIF(*overflow);
        if (flags != 0) {
            if (tid < 8) p.out_sf[int64_t(token) * p.n_wv_group + tid] =
                (flags & 2u) ? RetryTail : RetryOverflow;
            return;
        }
    }
    const int64_t group = int64_t(token) * p.n_wv_group + head_group * 8 + warp;
    // With paired stores a lane reads two producers for the same head.
    // Bit 0 picks one of two adjacent stripes. Bit 1 picks channels
    // 0..7 or 8..15 in each half of that stripe.
    // Steps 28..31 need inverse RoPE before comparison. For the first
    // 28, take the maximum before scaling and expand only on writeback.
    constexpr int PackedSteps = Remap ? 28 : 0;
    static_assert(!Remap || (PackedHalf && PackedSteps == 28));
    float4 values[32];
    uint2 held[PackedSteps ? PackedSteps : 1];
    float maximum = 0.f;
    unsigned magnitude = 0;
    float scale0 = 0.f, scale1 = 0.f;
    if constexpr (Remap) {
        scale0 = scale1 = shared_scales[warp * 8 + lane / 4];
    } else if constexpr (PackedHalf) {
        scale0 = shared_scales[warp * 8 + lane / 8];
        scale1 = shared_scales[warp * 8 + lane / 8 + 4];
    }
    auto expand = [](uint2 both, float scale) {
        const float2 a = unpack_verify_half(both.x);
        const float2 b = unpack_verify_half(both.y);
        return make_float4(a.x * scale, b.x * scale, a.y * scale, b.y * scale);
    };
    // Two streaming steps consume one aligned uint4. For paired stores
    // the next two supply four adjacent channels for each 8-byte write.
    auto stripe_for = [&](int step) {
        if constexpr (PairStores) return (step / 4) * 2 + (lane & 1);
        return step / 2;
    };
    auto stage_offset = [&](int step) {
        if constexpr (PairStores) {
            const int producer = (lane & ~1) + ((step / 2) & 1);
            return stripe_for(step) * 256 + (producer ^ (lane & 1)) * 8 + (step & 1) * 4;
        }
        if constexpr (Remap) return (step / 2) * 256 + lane * 8 + (step & 1) * 4;
        return step * 128 + (lane ^ ((lane >> 1) & 4)) * 4;
    };
    auto channel = [&](int step) {
        if constexpr (PairStores) return (lane & 2) * 4 + ((step / 2) & 1) * 4 + (step & 1) * 16;
        if constexpr (Remap) return (lane & 3) * 4 + (step & 1) * 16;
        return (lane * 4) & 31;
    };
    auto read = [&](int step) {
        const int offset = stage_offset(step);
        float4 v;
        if constexpr (PackedHalf) {
            const auto* raw = reinterpret_cast<const uint16_t*>(scratch);
            const uint2 both = *reinterpret_cast<const uint2*>(raw + warp * 4096 + offset);
            v = expand(both, (step & 1) ? scale1 : scale0);
        } else {
            v = *reinterpret_cast<const float4*>(staged + warp * 4096 + offset);
        }
        // Only the last two stripes require inverse RoPE.
        if (step >= 28) {
            const int dim = stripe_for(step) * 32 + channel(step);
            const int pair = (dim - 448) / 2;
            const float2 a = rotate(make_float2(v.x, v.y), rope[pair], -rope[32 + pair]);
            const float2 b = rotate(make_float2(v.z, v.w), rope[pair + 1], -rope[33 + pair]);
            v = make_float4(a.x, a.y, b.x, b.y);
        }
        return v;
    };
    if constexpr (Remap) {
        // Sign-cleared half encodings are ordered by magnitude. Inf and
        // NaN sort above finite values and still trigger the full-row retry.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        // Keep both sign-cleared half encodings in one integer comparison.
        // The generic reduction can scalarize some of its packed maxima.
        auto packed_max = [](unsigned a, unsigned b) {
            unsigned result;
            asm("ppu.max.u16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
            return result;
        };
        constexpr int Groups = 8;
        unsigned maxima[Groups];
        CUTE_UNROLL
        for (int step = 0; step < PackedSteps; ++step) {
            const int offset = stage_offset(step);
            const auto* raw = reinterpret_cast<const uint16_t*>(scratch);
            const uint2 bits = *reinterpret_cast<const uint2*>(raw + warp * 4096 + offset);
            held[step] = bits;
            const unsigned peak = packed_max(bits.x & 0x7fff7fffu, bits.y & 0x7fff7fffu);
            const int g = step % Groups;
            maxima[g] = step < Groups ? peak : packed_max(maxima[g], peak);
        }
        CUTE_UNROLL
        for (int stride = 1; stride < Groups; stride *= 2) {
            CUTE_UNROLL
            for (int g = 0; g < Groups; g += 2 * stride)
                maxima[g] = packed_max(maxima[g], maxima[g + stride]);
        }
        const unsigned pair = maxima[0];
#else
        unsigned maxima[2][2] = {};
        CUTE_UNROLL
        for (int step = 0; step < PackedSteps; ++step) {
            const int offset = stage_offset(step);
            const auto* raw = reinterpret_cast<const uint16_t*>(scratch);
            const uint2 bits = *reinterpret_cast<const uint2*>(raw + warp * 4096 + offset);
            held[step] = bits;
            const unsigned a = bits.x & 0x7fff7fffu;
            const unsigned b = bits.y & 0x7fff7fffu;
            maxima[step & 1][0] = __vmaxu2(maxima[step & 1][0], a);
            maxima[step & 1][1] = __vmaxu2(maxima[step & 1][1], b);
        }
        const unsigned pair = __vmaxu2(__vmaxu2(maxima[0][0], maxima[0][1]),
                                       __vmaxu2(maxima[1][0], maxima[1][1]));
#endif
        const unsigned peak = max(pair >> 16, pair & 0x7fffu);
        magnitude = __float_as_uint(unpack_verify_half(peak).x * scale0) & 0x7fffffffu;
    }
    CUTE_UNROLL
    for (int step = PackedSteps; step < 32; ++step) {
        const float4 v = read(step);
        values[step] = v;
        if constexpr (PackedHalf) {
            const unsigned a = max(__float_as_uint(v.x) & 0x7fffffffu, __float_as_uint(v.y) & 0x7fffffffu);
            const unsigned b = max(__float_as_uint(v.z) & 0x7fffffffu, __float_as_uint(v.w) & 0x7fffffffu);
            magnitude = max(magnitude, max(a, b));
        } else {
            maximum = fmaxf(maximum, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    if constexpr (PackedHalf) {
        magnitude = __reduce_max_sync(0xffffffff, magnitude);
        if constexpr (Remap) {
            // The unsigned maximum covers every channel, including NaNs from
            // zero times infinity. One bad group retries the entire token.
            if (magnitude >= 0x7f800000u) {
                if (lane == 0) p.out_sf[group] = 0x7f800000u;
                return;
            }
        }
        maximum = __uint_as_float(min(magnitude, 0x7f800000u));
    } else {
        maximum = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(maximum)));
    }
    const float scale = fmaxf(maximum, 1e-4f) / 448.f;
    const float inverse = 1.f / scale;
    if (lane == 0) reinterpret_cast<float*>(p.out_sf)[group] = scale;

    // The held channels need no RoPE. Fold their per-head normalization
    // into the output scale once per lane. A zero accumulator and a large
    // KV scale can overflow the product, so keep zero times scale finite.
    const float packed_scale = fminf(scale0 * inverse, 0x1.fffffep127f);
    uint32_t words[2][2];
    CUTE_UNROLL
    for (int step = 0; step < 32; ++step) {
        float4 v;
        if (step < PackedSteps) {
            v = expand(held[step], packed_scale);
        } else {
            v = values[step];
            v.x *= inverse;
            v.y *= inverse;
            v.z *= inverse;
            v.w *= inverse;
        }
        const uint32_t lo = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v.x, v.y));
        const uint32_t hi = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v.z, v.w));
        if constexpr (PairStores) {
            const uint32_t word = lo | (hi << 16);
            const int half = step & 1;
            const int index = (step / 2) & 1;
            auto* pair = words[half];
            pair[index] = word;
            if (index == 1) {
                const int first = (lane & 1) * 256 + (lane / 4) * 32 + (lane & 2) * 4;
                const int offset = (step / 4) * 512 + half * 16;
                auto* dest = p.out_fp8 + group * 4096 + first + offset;
                *reinterpret_cast<uint2*>(dest) = make_uint2(pair[0], pair[1]);
            }
        } else {
            const int offset = Remap ? (step / 2) * 256 + (lane / 4) * 32 + channel(step)
                                     : step * 128 + lane * 4;
            *reinterpret_cast<uint32_t*>(p.out_fp8 + group * 4096 + offset) = lo | (hi << 16);
        }
    }
}

template<int Heads, int CTAThreads, bool NativePack = false, bool Streaming = false, bool PackedQ = false, class QTile>
__device__ __forceinline__ void prepare_q_unit_compact(const Params& p, int token, int group,
                                                QTile& sq, int thread, E4M3* first_kv = nullptr,
                                                int length = 0, const uint4* first_q = nullptr,
                                                int* checked = nullptr, uint32_t* validity = nullptr,
                                                const StreamIndices* indices = nullptr,
                                                int position = 0) {
    int ids[2], rows[3];
    if constexpr (Streaming) {
        CUTE_UNROLL
        for (int j = 0; j < 3; ++j)
            rows[j] = thread + j * CTAThreads < length ? indices->rows[j] : -1;
        CUTE_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int i = (thread >> 3) + 32 * r;
            const int id = i < length ? indices->first[r] : -1;
            ids[r] = unsigned(id) < unsigned(p.s_kv) ? id : -1;
        }
    }
    if constexpr (PackedQ) {
        static_assert(Streaming && Heads == 64 && CTAThreads == 256);
        publish_stream_indices(p, rows, checked, validity, thread);
        PrefillTile128<64> tile{first_kv};
        const bool full = __all_sync(0xffffffffu, (ids[0] | ids[1]) >= 0);
        tile.gather_next(static_cast<const uint8_t*>(p.kv), ids, thread, full);
        cute::cp_async_fence();
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i)
            *reinterpret_cast<uint4*>(&sq(thread & 63, (i * 4 + (thread >> 6)) * 16)) = first_q[i];
        return;
    }
    const auto* source = static_cast<const cutlass::bfloat16_t*>(p.q)
        + int64_t(token) * p.stride_q_s_q;
    const float* rope = p.cos_sin_cache + int64_t(Streaming ? position : p.token_positions[token]) * 64;
    // The streaming CTA owns one H64 token. Each lane reads one
    // contiguous BF16 packet in each of eight disjoint 64-channel bands.
    // Only the final band contains RoPE channels.
    static_assert(!Streaming || (Heads == 64 && CTAThreads == 256 && NativePack));
    static_assert(Heads * 32 % CTAThreads == 0);
    uint4 tail_q[4];
    float rotation[16];
    CUTE_UNROLL
    for (int step = 0; step < Heads * 32 / CTAThreads; ++step) {
        if constexpr (Streaming) {
            // Start the two remaining reads before issuing the first KV
            // gather. The final band needs the rotation coefficients too.
            if (step == 5) {
                CUTE_UNROLL
                for (int j = 0; j < 8; ++j) {
                    const int pair = (thread / 64) * 8 + j;
                    rotation[j] = rope[pair];
                    rotation[8 + j] = rope[32 + pair];
                }
                const auto* words = reinterpret_cast<const uint4*>(source) + thread * 2;
                CUTE_UNROLL
                for (int band = 7; band >= 6; --band) {
                    tail_q[2 * (band - 6)] = __ldg(words + 2 * band * CTAThreads);
                    tail_q[2 * (band - 6) + 1] = __ldg(words + 2 * band * CTAThreads + 1);
                }
            }
            // Overlap the first 32 KiB KV copy with the last two Q bands,
            // including RoPE. Q and KV have disjoint shared storage.
            if (step == 6) {
                publish_stream_indices(p, rows, checked, validity, thread);
                PrefillTile128<64> tile{first_kv};
                const bool full = __all_sync(0xffffffffu, (ids[0] | ids[1]) >= 0);
                tile.gather_next(static_cast<const uint8_t*>(p.kv), ids, thread, full);
                cute::cp_async_fence();
            }
        }
        const int chunk = thread + step * CTAThreads;
        const int head = Streaming ? (thread & 63) : chunk % Heads;
        const int dim = Streaming ? (step * 4 + (thread >> 6)) * 16 : chunk / Heads * 16;
        const auto* src = source + (Streaming ? chunk : (dim / 16) * p.h_q + group * Heads + head) * 16;
        uint4 packet[2];
        if constexpr (Streaming) {
            const auto* words = reinterpret_cast<const uint4*>(src);
            if (step >= 6) {
                packet[0] = tail_q[2 * (step - 6)];
                packet[1] = tail_q[2 * (step - 6) + 1];
            } else {
                packet[0] = step < StreamingQueryBands ? first_q[2 * step] : __ldg(words);
                packet[1] = step < StreamingQueryBands ? first_q[2 * step + 1] : __ldg(words + 1);
            }
            src = reinterpret_cast<const cutlass::bfloat16_t*>(packet);
        }
        cute::uint128_t packed;
        if (Streaming ? step < 7 : dim < 448) {
            if constexpr (NativePack) packed = load_projected_q16(src);
            else packed = flashmla::sparse_native_fp8::load_bf16_as_fp8_16(src);
        } else {
            const cute::uint128_t lo = *reinterpret_cast<const cute::uint128_t*>(src);
            const cute::uint128_t hi = *reinterpret_cast<const cute::uint128_t*>(src + 8);
            auto* pairs = reinterpret_cast<uint16_t*>(&packed);
            CUTE_UNROLL
            for (int j = 0; j < 16; j += 2) {
                const auto* half = reinterpret_cast<const cutlass::bfloat16_t*>(j < 8 ? &lo : &hi);
                const int pair = (dim + j - 448) / 2;
                float2 x{float(half[j & 7]), float(half[(j & 7) + 1])};
                if constexpr (Streaming) x = rotate(x, rotation[j / 2], rotation[8 + j / 2]);
                else x = rotate(x, rope[pair], rope[32 + pair]);
                const __ppu_bfloat162 bf = FLASH_MLA_FLOATS2BF162_RN(x.x, x.y);
                pairs[j / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                    *reinterpret_cast<const __ppu_bfloat162_raw*>(&bf));
            }
        }
        *reinterpret_cast<cute::uint128_t*>(&sq(head, dim)) = packed;
    }
}

// Q occupies the third KV stage only until every warp has retained its prefix.
template<int Prefix, class Tile>
struct SplitQueryTile {
    Tile front, tail;
    __device__ __forceinline__ E4M3& operator()(int row, int col) const {
        return col < Prefix * 32 ? front(row, col) : tail(row, col - Prefix * 32);
    }
};

// Both selected 64-key tiles fit simultaneously. Complete their QK products
// before allocating a live output accumulator, reusing the query operand.
template<bool Norm, bool FlatCache, bool Channelwise = false, bool ThreeStage = false, bool Prepared = false, bool RotatedQuery = false, bool Scheduled = false, bool Guarded = false, bool Prefill = false, bool HalfPV = false, bool StreamingPrefill = false, bool K32Prefill = false, bool PackedQ = false, bool Recovery = false>
__device__ __forceinline__ void mega_fp8_attention_body(Params p, int n_tiles, int retry_token = -1, bool rotated_retry = false) {
    static_assert(!HalfPV || (Prefill && Channelwise && FlatCache && !Norm && Guarded));
    static_assert(!StreamingPrefill || (HalfPV && !ThreeStage && !Prepared && !RotatedQuery && !Scheduled));
    static_assert(!K32Prefill || (Prefill && !HalfPV && !StreamingPrefill));
    constexpr int BM = 64, DQK = 512, DenseThreads = Threads, BlockN = 64;
    constexpr int LogicalHeads = 64, Prefix = StreamingPrefill ? 0 : ThreeStage ? ResidentQChunks : 4;
    constexpr int Stages = StreamingPrefill ? 1 : ThreeStage ? 3 : 2;
    constexpr bool EarlyKV = Scheduled && Prepared && RotatedQuery;
    constexpr bool AsyncShortQ = K32Prefill && PackedQ;
    constexpr bool PrefillEarlyKV = Prefill && !K32Prefill && Channelwise && FlatCache && !Norm && !StreamingPrefill;
    static_assert(!(Prepared || RotatedQuery) || ThreeStage);
    static_assert(!ThreeStage || (Channelwise && FlatCache && !Norm));
    static_assert(!Prefill || !Guarded || (Channelwise && FlatCache && !Norm),
                  "Guarded prefill requires the channelwise flat output path");
    const int h_q = p.h_q;
    const float qk_scale_log2 = p.sm_scale_log2;
    using Traits = Fp8SparsePrefillTraits<BM, DenseThreads, BlockN>;
    constexpr int BN = BlockN;
    constexpr bool SingleTile = BlockN == 128;
    constexpr bool COMPACT = Traits::Compact;
    static_assert(LogicalHeads == BM || (BM == 16 && LogicalHeads == 8),
        "supported partial head tile");
    constexpr int NTHR = Traits::Threads, QK_THREADS = Traits::QKThreads;
    using MmaQK = typename Traits::MmaQK;
    using MmaPV = typename Traits::MmaPV;
    using LayoutP8 = typename Traits::LayoutP;
    static_assert(DQK == 512 || DQK == 576, "supported q8 sparse head dims are 512 and 576");
    static constexpr int NK_QK = DQK / 32;
    static constexpr int NFrag = (BN / 16) / Traits::QKWarpN, ScoreValues = 8 * NFrag;
    static constexpr int QTILE = BM * DQK, KTILE = BN * DQK;
    using LayoutQ8 = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<DQK>>{}));
    using LayoutK8 = decltype(tile_to_shape(AtomS8{}, Shape<Int<BN>, Int<DQK>>{}));

    extern __shared__ char smem[];
    // Alternate the live operand buffers between two shared-memory group
    // offsets. The full-size output tile reuses the unshifted allocation.
    constexpr bool ShiftOperands = !StreamingPrefill && !ThreeStage && Channelwise && FlatCache && !Norm;
    constexpr int ShiftBytes = 2048;
    static_assert(BaseShared + ValidityWords * sizeof(uint32_t) + ShiftBytes <= Shared);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    constexpr bool RotateLead = StreamingPrefill;
    // Keep streaming operands at the same TSM origin for every CTA.
    // Use a uniform scalar base here to avoid spills on PPU 1.5.
    const int stream_shift = StreamingPrefill ? UNIF(0) * StreamingPhaseShift : 0;
#else
    constexpr bool RotateLead = false;
    // Rotate the physical TSM group origin while preserving every logical warp.
    const int stream_shift = StreamingPrefill ? UNIF(int(blockIdx.x & 1)) * StreamingPhaseShift : 0;
#endif
    char* operands = smem + (ShiftOperands ? int(blockIdx.x & 1) * ShiftBytes : stream_shift);
    auto* storage = reinterpret_cast<E4M3*>(operands);
    E4M3* pK = ThreeStage || StreamingPrefill ? storage : storage + QTILE;
    // Compact startup Q-prefix aliases KV0 until every warp has loaded it.
    E4M3* pQ = ThreeStage ? storage + 2 * KTILE : storage;
    E4M3* qTail = pK + Stages * KTILE + (StreamingPrefill ? PanelBytes : 0);
    E4M3* pP = ThreeStage || StreamingPrefill ? qTail + BM * (DQK - Prefix * 32) : pK + (SingleTile ? 1 : 2) * KTILE;
    int* sIdx = reinterpret_cast<int*>(pP + BM * BN);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    if constexpr (StreamingPrefill) {
        // Index and reduction buffers start after the reserved phase gap.
        constexpr int IndexOffset = Stages * KTILE + PanelBytes + BM * (DQK - Prefix * 32) + BM * BN;
        sIdx = reinterpret_cast<int*>(smem + IndexOffset + StreamingPhaseShift);
    }
#endif
    constexpr int PreparedCapacity = ThreeStageMaxIndices + 32;
    float* sf = reinterpret_cast<float*>(sIdx + (Prepared ? PreparedCapacity :
        ThreeStage || StreamingPrefill ? ThreeStageMaxIndices : Traits::MaxTopk));
    constexpr int ScoreParts = ThreeStage || StreamingPrefill ? Traits::QKWarpN : 4;
    static_assert(!Guarded || StreamingPrefill || ScoreParts >= 4);
    float *sPmax = sf, *sPsum = sf + ScoreParts * BM, *sRunMax = sf + 2 * ScoreParts * BM;
    float *sRunSum = sRunMax + BM, *sScale = sRunSum + BM;
    int *sFlag = reinterpret_cast<int *>(sScale + BM);
    constexpr int CompactBytes = Stages * KTILE + BM * (DQK - Prefix * 32) + BM * BN
        + ThreeStageMaxIndices * sizeof(int) + (2 * ScoreParts + 3) * BM * sizeof(float)
        + sizeof(int) + (ThreeStageMaxIndices / 32) * sizeof(uint32_t) + 2 * sizeof(unsigned);
    static_assert(!StreamingPrefill || CompactBytes + StreamingPhaseShift <= StreamingPrefillShared);

    const int tid = threadIdx.x, lane = tid % 32;
    const int wp = StreamingPrefill ? UNIF(tid / 32) : tid / 32;
    // Keep head groups adjacent to reuse KV, without the grid.y size limit.
    const int head_groups = COMPACT || StreamingPrefill ? 1 : h_q / BM;
    const int q_token = retry_token >= 0 ? retry_token : int(blockIdx.x) / head_groups;
    const int head_group = retry_token >= 0 ? 0 : int(blockIdx.x) % head_groups;
    // Keep recovery-only PV operands out of the wide-row kernel.
    bool recover_tail = false;
    if constexpr (Recovery)
        recover_tail = p.out_sf[int64_t(q_token) * p.n_wv_group] == RetryTail;

    StreamIndices indices;
    int metadata = 0;
    uint4 first_q[PackedQ ? 8 : 2 * StreamingQueryBands];
    if constexpr (StreamingPrefill) {
        if constexpr (PackedQ) {
            const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i)
                first_q[i] = __ldg(reinterpret_cast<const uint4*>(row) + tid + i * Threads);
        } else {
            const auto* row = static_cast<const cutlass::bfloat16_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
            const auto* words = reinterpret_cast<const uint4*>(row + tid * 16);
            CUTE_UNROLL
            for (int i = 0; i < StreamingQueryBands; ++i) {
                first_q[2 * i] = __ldg(words + 2 * i * Threads);
                first_q[2 * i + 1] = __ldg(words + 2 * i * Threads + 1);
            }
        }
        indices.load(p, q_token, tid);
        // Fetch the position and optional length in one warp instruction.
        // Lanes 0 and 1 supply the two broadcasts, respectively.
        const int* field = p.topk_length && (lane & 7) == 1 ? p.topk_length : p.token_positions;
        metadata = field[q_token];
    }
    const int topk_length = n_tiles * BN;
    const int* snapshot = Prepared ? p.indices + int64_t(q_token) * p.stride_indices_s_q : nullptr;
    int main_tiles, valid_tiles, main_length;
    if constexpr (!Prepared) {
        if constexpr (StreamingPrefill) {
            const int length = __shfl_sync(0xffffffffu, metadata, 1);
            main_length = p.topk_length ? max(0, min(p.topk, length)) : p.topk;
        } else {
            main_length = p.topk_length ? max(0, min(p.topk, p.topk_length[q_token])) : p.topk;
        }
        main_tiles = (main_length + BN - 1) / BN;
        if constexpr (StreamingPrefill) {
            valid_tiles = main_tiles;
        } else {
            const int extra_length = p.extra_topk_length
                ? max(0, min(p.extra_topk, p.extra_topk_length[q_token])) : p.extra_topk;
            valid_tiles = main_tiles + (extra_length + BN - 1) / BN;
        }
    }
    // The two key panels use head groups offset by two in streaming
    // prefill. The PV and output mappings still use the physical warp.
    const int qk_warp = [&] {
        if constexpr (StreamingPrefill) {
            const int panel = wp & 1;
            const int group = (wp >> 1) ^ (panel << 1);
            return (panel << 2) | group;
        }
        return (Prepared && RotatedQuery) || Scheduled || (Prefill && !K32Prefill && Channelwise && FlatCache && !Norm)
            ? (wp & 1) | ((wp & 2) << 1) | ((wp & 4) >> 1) : wp;
    }();
    const int wm = qk_warp % 4, wn = qk_warp / 4, mi = lane / 4;
    const int r0 = wm * 16 + mi, r1 = r0 + 8;
    Tensor sQt = make_tensor(make_smem_ptr(pQ), LayoutQ8{});
    Tensor sKt0 = make_tensor(make_smem_ptr(pK), LayoutK8{});
    Tensor sPt = make_tensor(make_smem_ptr(pP), LayoutP8{});
    uint32_t* validity = ThreeStage || StreamingPrefill ? reinterpret_cast<uint32_t*>(sFlag + 1)
                                    : reinterpret_cast<uint32_t*>(operands + BaseShared);
    if constexpr (Prepared) {
        // The prepared path receives its snapshot in the index pointer and
        // its pitch in stride_indices_s_q; the original lists were consumed
        // by the producer. Start DMA before BF16-to-FP8 Q packing.
        static_assert(PreparedCapacity == 800);
        const int pitch = int(p.stride_indices_s_q);
        const auto* source = snapshot;
        for (int i = tid; i < pitch / 4; i += Threads)
            PPU_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
                reinterpret_cast<const cute::uint128_t*>(source)[i],
                reinterpret_cast<cute::uint128_t*>(sIdx)[i]);
        cute::cp_async_fence();
        validity = reinterpret_cast<uint32_t*>(sIdx + topk_length);
    }
    if constexpr (StreamingPrefill) {
        // The Q-ready barrier initializes both words for the entire CTA.
        if (tid == 0) {
            validity[ThreeStageMaxIndices / 32] = 0;      // Saturation bitmap
            validity[ThreeStageMaxIndices / 32 + 1] = 0;  // Output overflow
        }
        static_assert(Prefix == 0 && BM == 64 && DQK == 512);
        PrefillTile128<BM> query{qTail};
        prepare_q_unit_compact<BM, Threads, true, true, PackedQ>(
            p, q_token, head_group, query, tid, pK, main_length, first_q, sIdx, validity, &indices,
            __shfl_sync(0xffffffffu, metadata, 0));
    } else if constexpr (ThreeStage) {
        Tensor tail = make_tensor(make_smem_ptr(qTail), LayoutQ8{});
        SplitQueryTile<Prefix, decltype(sQt)> query{sQt, tail};
        if constexpr (RotatedQuery) {
            // Input order is [dimension / 16, head, dimension % 16].
            const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
            CUTE_UNROLL
            for (int chunk = Prefix * 2 * BM + tid; chunk < BM * DQK / 16; chunk += Threads) {
                PPU_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
                    reinterpret_cast<const cute::uint128_t*>(row)[chunk],
                    *reinterpret_cast<cute::uint128_t*>(&query(chunk % BM, (chunk / BM) * 16)));
            }
            cute::cp_async_fence();
        } else {
            prepare_q_unit_compact<BM, Threads, true>(p, q_token, head_group, query, tid);
        }
    } else if constexpr (AsyncShortQ) {
        // Q_B already produced rotated E4M3 [32, 64, 16]. Keep the trip
        // count independent of tid so HGGC emits eight copies in one group.
        // Index validation below can run while Q is in flight.
        static_assert(Channelwise && FlatCache && !Norm && Threads == 256 && BM == 64 && DQK == 512);
        const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
        CUTE_UNROLL
        for (int band = 0; band < 8; ++band) {
            const int i = band * Threads + tid;
            PPU_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
                reinterpret_cast<const cute::uint128_t*>(row)[i],
                *reinterpret_cast<cute::uint128_t*>(&sQt(tid & 63, (band * 4 + (tid >> 6)) * 16)));
        }
        cute::cp_async_fence();
    } else if constexpr (!PrefillEarlyKV) {
        // The strided fallback shares its non-Q work across both norm
        // settings. Keep the packed and flat fast paths fully specialized.
        if constexpr (!FlatCache) {
            if (p.enable_q_norm) prepare_q<true>(p, q_token, head_group, sQt, tid);
            else prepare_q<false>(p, q_token, head_group, sQt, tid);
        } else {
            prepare_q<Norm, PackedQ>(p, q_token, head_group, sQt, tid);
        }
    }
    if constexpr (!Prepared && !StreamingPrefill) {
        if constexpr (Channelwise) prepare_indices<FlatCache>(p, q_token, sIdx, topk_length, tid, validity);
        else prepare_indices(p, q_token, sIdx, topk_length, tid);
    }

    MmaQK mqk;
    auto tqk = mqk.get_slice((qk_warp * 32 + lane) % QK_THREADS);
    MmaPV mpv;
    auto tpv = mpv.get_slice(tid);
    Tensor gOt = make_tensor(make_gmem_ptr(static_cast<cutlass::bfloat16_t*>(nullptr)), Shape<Int<BM>, Int<DV>>{}, GenRowMajor{});
    auto acc_o = [&] {
        if constexpr (HalfPV) return make_tensor<uint32_t>(Shape<_4, _4, _4>{});
        else return tpv.partition_fragment_C(gOt);
    }();
    if constexpr (!PrefillEarlyKV) clear(acc_o);

    // tile_to_shape(8x64 atom, (rows, cols)) puts cube (r/8, c/64) at
    //   ((c/64)*(rows/8) + r/8)*512 + (r%8)*64 + (c%64)
    // and for a 16-aligned row r%8 == 0, so the swizzle XOR key is 0.
    const int qk_lbo_a = 1, qk_sbo_a = 32;
    const int qk_lbo_b = 32, qk_sbo_b = 1;
    // Tile addresses are uniform within each warp; keep them in scalar registers.
    const int qtsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pQ) / 16) + wm * 64);
    const int ktsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pK) / 16) + wn * 64);
    const int ptsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pP) / 16));
    const int kstage = KTILE / 16;
    const int tail_tsm = UNIF(int(reinterpret_cast<uintptr_t>(qTail) / 16) + wm * 64);

    Tensor rQ = tqk.partition_fragment_A(sQt);
    Tensor rK = tqk.partition_fragment_B(sKt0);
    Tensor rP = tpv.partition_fragment_A(sPt);

    const int main_padded_tiles = (p.topk + BN - 1) / BN;
    int active_tiles;
    auto read_tile_counts = [&](const int* row) {
        if constexpr (Prepared) {
            const auto* count = row + p.stride_indices_s_q - 1;
            const unsigned descriptor = UNIF(static_cast<unsigned>(EarlyKV ? __ldg(count) : *count));
            main_tiles = min(int(descriptor & 255), main_padded_tiles);
            valid_tiles = main_tiles + min(int((descriptor >> 8) & 255), n_tiles - main_padded_tiles);
        }
        active_tiles = max(1, valid_tiles);
    };
    auto source_tile = [&](int tile) {
        if constexpr (StreamingPrefill) return tile;
        return valid_tiles == 0 ? 0
            : tile < main_tiles ? tile : main_padded_tiles + tile - main_tiles;
    };
    // Each lane copies two rows, 32 apart. Fetch both IDs before the
    // barrier releasing the KV slot to the next gather.
    static_assert(!StreamingPrefill || (Threads == 256 && BN == 64));
    int next_rows[2];
    bool next_full;
    auto issue_K = [&](int t) {
        auto stage = [&] {
            auto* data = pK + (t % Stages) * KTILE;
            if constexpr (StreamingPrefill) return PrefillTile128<BN>{data};
            else return make_tensor(make_smem_ptr(data), LayoutK8{});
        }();
        const int tile = source_tile(t);
        if constexpr (Channelwise && FlatCache) {
            // Lists start at separate tile boundaries. Every row in the tile
            // belongs to the same pool, even when some indices are invalid.
            const auto* base = static_cast<const uint8_t*>(
                !StreamingPrefill && p.extra_kv && tile >= main_padded_tiles ? p.extra_kv : p.kv);
            if constexpr (Prepared) {
                const int rows = tile < main_padded_tiles ? p.s_kv : p.extra_num_blocks * p.extra_page_block_size;
                const int* checked = EarlyKV && t == 0 ? snapshot : sIdx;
                issue_k<true, true, true>(p, stage, checked + tile * BN, tid, base, rows);
            } else {
                if constexpr (StreamingPrefill) {
                    stage.gather_next(base, next_rows, tid, next_full);
                } else issue_k<true, true>(p, stage, sIdx + tile * BN, tid, base);
            }
        } else {
            issue_k<FlatCache>(p, stage, sIdx + tile * BN, tid);
        }
    };
    if constexpr (PrefillEarlyKV) {
        // Checked row IDs are published before the first gather. Query
        // conversion/RoPE uses the separate Q arena while KV0 is in flight.
        __syncthreads();
        read_tile_counts(sIdx);
        issue_K(0);
        cute::cp_async_fence();
        // Retry shares its FP32 loop between both query formats. Only
        // the initial Q load depends on the uniform launch argument.
        if constexpr (Recovery) {
            if (rotated_retry) prepare_q<false, true>(p, q_token, head_group, sQt, tid);
            else prepare_q<false>(p, q_token, head_group, sQt, tid);
        } else {
            prepare_q<false, PackedQ>(p, q_token, head_group, sQt, tid);
        }
        clear(acc_o);
    }
    if constexpr (EarlyKV) {
        // Start the first gather directly from the checked row IDs. Its
        // transfer can overlap the register loads for the rotated Q prefix.
        read_tile_counts(snapshot);
        issue_K(0);
        cute::cp_async_fence();
    }
    if constexpr (RotatedQuery) {
        // Neighboring lanes read adjacent words of one projected 16-channel
        // slice. Each QK warp keeps its reusable K32 prefix in A registers
        // while the query tail and checked row IDs are copied into shared memory.
        const auto* row = static_cast<const uint8_t*>(p.q) + int64_t(q_token) * p.stride_q_s_q;
        const auto* words = reinterpret_cast<const uint32_t*>(row);
        CUTE_UNROLL
        for (int k = 0; k < Prefix; ++k) {
            auto* fragment = reinterpret_cast<uint32_t*>(&rQ(0, 0, k));
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int head = wm * 16 + mi + (j & 1) * 8;
                const int slice = k * 2 + j / 2;
                fragment[j] = words[(slice * BM + head) * 4 + (lane & 3)];
            }
        }
    }
    if (tid < BM) {
        sRunMax[tid] = NEG_INF;
        // Guarded streaming keeps the sum in registers. Even empty rows run
        // a final tile that publishes the denominator before its first read.
        if constexpr (!StreamingPrefill || !Guarded) sRunSum[tid] = 0.f;
    }
    if constexpr (EarlyKV) {
        // The earlier row and Q-tail copies must finish before priming tile 1.
        cute::cp_async_wait<1>();
    } else if constexpr (Prepared || RotatedQuery || StreamingPrefill || AsyncShortQ) {
        // Streaming also publishes the first KV tile at the Q-ready barrier.
        cute::cp_async_wait<0>();
    }
    __syncthreads();
    if constexpr (!EarlyKV && !PrefillEarlyKV) read_tile_counts(sIdx);
    // PV reads the same swizzled KV stage as QK for both head tiles.
    const int vrow = (lane & 3) * 4 + ((lane >> 2) & 3);
    const int vcol = wp * 16 + (lane >> 4) * 4;
    const int voff = (int)(reinterpret_cast<const uint8_t *>(&sKt0(vrow, vcol)) -
                           reinterpret_cast<const uint8_t *>(pK));
    if constexpr (ThreeStage) {
        if constexpr (!EarlyKV) {
            issue_K(0);
            cute::cp_async_fence();
        }
        if (active_tiles > 1) {
            issue_K(1);
            cute::cp_async_fence();
        }
    }
    if constexpr (Prefix > 0 && !RotatedQuery) {
        CUTE_UNROLL
        for (int k = 0; k < Prefix; ++k)
            PPU_LDM((uint32_t *)&rQ(0, 0, k), qtsm0 + (k >> 1) * (BM * 4) + (k & 1) * 2, qk_lbo_a,
                qk_sbo_a);
    }
    if constexpr (!ThreeStage && !StreamingPrefill) {
        if constexpr (PrefillEarlyKV) {
            cute::cp_async_wait<0>();
            __syncthreads();
        } else {
            flashmla_fp8_std::prime_kv_pipeline(issue_K);
        }
    }

    uint32_t full_tiles = 0;
    int live_tiles = 0;
    if constexpr (StreamingPrefill) {
        // The Q-ready barrier published both validity words per tile.
        // Reuse this ballot for the QK mask and the next async gather.
        constexpr int MaxTiles = ThreeStageMaxIndices / BN;
        static_assert(MaxTiles <= 32);
        const uint32_t lo = lane < MaxTiles ? validity[2 * lane] : 0;
        const uint32_t hi = lane < MaxTiles ? validity[2 * lane + 1] : 0;
        full_tiles = __ballot_sync(0xffffffffu, (lo & hi) == 0xffffffffu);
        live_tiles = __popc(__ballot_sync(0xffffffffu, (lo | hi) != 0));
    } else if constexpr (EarlyKV) {
        // Each lane examines one tile. Partial tiles continue to mask each
        // score against the two words copied from this same snapshot.
        const unsigned descriptor = Guarded ? __ldg(reinterpret_cast<const unsigned*>(
            snapshot + p.stride_indices_s_q - 1)) : 0;
        if (Guarded && (descriptor >> 31)) {
            full_tiles = (descriptor >> 16) & 0x3ffu;
        } else {
            const auto* masks = reinterpret_cast<const uint32_t*>(snapshot + topk_length);
            const uint32_t lo = lane < n_tiles ? __ldg(masks + 2 * lane) : 0;
            const uint32_t hi = lane < n_tiles ? __ldg(masks + 2 * lane + 1) : 0;
            full_tiles = __ballot_sync(0xffffffffu, (lo & hi) == 0xffffffffu);
        }
    }
    constexpr int Dynamic = 0, Interior = 1, Final = 2;
    float owner_sum = 0.f;
    float2 lane_denominator = make_float2(0.f, 0.f);
    float pv_sum = 0.f;
    float2 lane_max = make_float2(0.f, 0.f);
    float true_max = -INFINITY;
    // Keep the warp-uniform base addresses across tiles. Only the lead
    // panel needs an offset when it occupies the spare slot.
    int key_addr[2][NK_QK];
    CompactV::Addresses value_addr;
    if constexpr (StreamingPrefill) {
        static_assert(Prefix == 0 && NFrag == 2 && BN == 64);
        if constexpr (SplitKV) {
            // Offsets are in 16-byte units. A warp owns stripes wp and wp+8.
            const int origin = int(reinterpret_cast<uintptr_t>(pK) / 16);
            CUTE_UNROLL
            for (int k = 0; k < 2; ++k) {
                CUTE_UNROLL
                for (int pair = 0; pair < 2; ++pair) {
                    CUTE_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        value_addr[k][pair][i] = UNIF(origin + k * 512 + pair * 1024
                            + (wp / 4) * 256 + (wp % 4) * 2 + i * 128);
                    }
                }
            }
        } else {
            CompactV::prepare(value_addr, pK, wp);
        }
        const int base = int(reinterpret_cast<uintptr_t>(pK) / 16) + wn * 128;
        CUTE_UNROLL
        for (int panel = 0; panel < 2; ++panel) {
            CUTE_UNROLL
            for (int k = 0; k < NK_QK; ++k) {
                if constexpr (SplitKV) {
                    key_addr[panel][k] = UNIF(base + (k / 8) * 1024 + ((k / 4) % 2) * 256
                                              + (k % 4) * 2 + panel * 512);
                } else {
                    key_addr[panel][k] = UNIF(base + (k / 4) * (BN * 8) + (k % 4) * 2
                                              + panel * Traits::QKWarpN * 128);
                }
            }
        }
    }
    // Prime Q once. Each interior PV step primes the following tile
    // from the same read-only Q stage, independent of the KV refill.
    constexpr int EarlyQFragments = 10;
    auto load_q = [&](int k) {
        // The A operand advances by 16 heads within a 128-byte band.
        // Each K32 slice spans two 16-byte address units per head.
        const int addr = UNIF(int(reinterpret_cast<uintptr_t>(qTail) / 16)
                              + (k / 4) * (BM * 8) + wm * 128 + (k % 4) * 2);
        PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, false>{}(
            reinterpret_cast<int*>(&rQ(0, 0, k)), addr, 1, 64, 0);
    };
    if constexpr (StreamingPrefill) {
        static_assert(EarlyQFragments <= NK_QK);
        CUTE_UNROLL
        for (int k = 0; k < EarlyQFragments; ++k) load_q(k);
    }
    float stat_max[2] = {-INFINITY, -INFINITY};
    // Alternate the lead panel between the KV allocation and its spare.
    // Matrix loads count 16-byte units. Async copies use byte offsets.
    constexpr int LeadGap = SplitKV ? PanelBytes : (4 - LeadPanel) * PanelBytes;
    int read_delta = 0, write_delta = LeadGap;
    auto visit_tile = [&](int t, auto position) {
        constexpr int phase = decltype(position)::value;
        const bool has_next = phase == Interior || (phase == Dynamic && t + 1 < active_tiles);

        uint2 early_p[2];
        CompactV saved_v;
        int panel_delta = 0;
        if constexpr (StreamingPrefill) {
            using KV = PrefillTile128<64>;
            panel_delta = RotateLead ? read_delta : UNIF((t & 1) ? LeadGap / 16 : 0);
            if constexpr (phase == Interior) {
                // Fetch indices before waiting for the previous KV refill.
                const int* rows = sIdx + (t + 1) * BN;
                next_rows[0] = rows[tid / 8];
                next_rows[1] = rows[tid / 8 + 32];
                next_full = RotateLead ? ((full_tiles >> 1) & (1u << t)) != 0
                                       : (full_tiles & (1u << (t + 1))) != 0;
                const int next_delta = RotateLead ? write_delta : UNIF((t & 1) ? 0 : LeadGap);
                if constexpr (SplitKV) {
                    // Tile t-1 can read the rotating slot throughout PV.
                    // Drain tile t and retire all readers of t-1 before
                    // overwriting that slot with the lead for t+1.
                    if (t > 0) {
                        cute::cp_async_wait<0>();
                        __syncthreads();
                    }
                }
                KV{pK}.gather_next<KV::Part::Lead>(
                    static_cast<const uint8_t*>(p.kv), next_rows, tid, next_full, next_delta);
                cute::cp_async_fence();
            }
            if constexpr (!SplitKV || phase != Interior) {
                if (t > 0) {
                    // For the unsplit layout the next lead was issued above.
                    // A final tile has no pending successor in either layout.
                    if constexpr (phase == Interior) cute::cp_async_wait<1>();
                    else cute::cp_async_wait<0>();
                    __syncthreads();
                }
            }
        } else if constexpr (ThreeStage) {
            if (has_next) cute::cp_async_wait<1>();
            else cute::cp_async_wait<0>();
            // Retire every Q-prefix or V reader before reusing its KV stage.
            __syncthreads();
            if (phase != Final && t + 2 < active_tiles) {
                issue_K(t + 2);
                cute::cp_async_fence();
            }
        } else {
            flashmla_fp8_std::prefetch_next_kv(issue_K, t, active_tiles);
        }

        Tensor acc_s = tqk.partition_fragment_C(sPt);
        clear(acc_s);
        if (tid < QK_THREADS) {
            // The streaming specialization uses load_q and key_addr instead.
#define QADDR(kk) (qtsm0 + ((kk) >> 1) * (BM * 4) + ((kk) & 1) * 2)
#define KADDR(kk) (ktsm0 + ((t % Stages) * kstage) + ((kk) >> 1) * (BN * 4) + ((kk) & 1) * 2)
            if constexpr (K32Prefill) {
                // PPU E4M3 MMA exposes FP32 accumulators but a long dependent
                // MMA chain loses low score bits. Keep each K32 dot separate
                // and sum the partials with FP32 arithmetic, so the public
                // unrounded max_logits retains prefill statistics precision.
                static_assert(!ThreeStage && !Scheduled);
                auto load = [&](int k) {
                    if (k >= Prefix)
                        PPU_LDM((uint32_t *)&rQ(0, 0, k), QADDR(k), qk_lbo_a, qk_sbo_a);
                    CUTE_UNROLL
                    for (int n = 0; n < NFrag; ++n)
                        PPU_LDM((uint32_t *)&rK(0, n, k), KADDR(k) + n * Traits::QKWarpN * 64,
                            qk_lbo_b, qk_sbo_b);
                };
                Tensor partial = make_tensor_like(acc_s);
                load(0);
                load(1);
                CUTE_UNROLL
                for (int k = 0; k < NK_QK; ++k) {
                    if (k + 2 < NK_QK) load(k + 2);
                    clear(partial);
                    cute::gemm(mqk, rQ(_, _, k), rK(_, _, k), partial);
                    CUTE_UNROLL
                    for (int e = 0; e < ScoreValues; ++e) acc_s(e) += partial(e);
                }
            } else if constexpr (Prefill && !StreamingPrefill) {
                // Bound native-MMA accumulation chains to K64 and promote
                // eight partial scores with FP32 adds. Larger unnormalized
                // queries expose a public-max accuracy loss with K128.
                static_assert(!ThreeStage && !Scheduled);
                static_assert(NFrag == 2 && Traits::QKWarpN == 2);
                Tensor partial = make_tensor_like(acc_s);
                // Lead each K panel by two K32 steps and issue independent
                // score panels around the next operands' shared-memory loads.
                constexpr int OperandLead = 2;
                CUTE_UNROLL
                for (int step = -OperandLead; step < NK_QK; ++step) {
                    const int next = step + OperandLead;
                    if (next < NK_QK)
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rK(0, 0, next)),
                            KADDR(next), qk_lbo_b, qk_sbo_b);
                    if (step >= 0) {
                        if (step % 2 == 0) clear(partial);
                        cute::gemm(mqk, rQ(_, 0, step), rK(_, 0, step), partial(_, 0, 0));
                    }
                    if (next >= Prefix && next < NK_QK)
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rQ(0, 0, next)),
                            QADDR(next), qk_lbo_a, qk_sbo_a);
                    if (next < NK_QK)
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rK(0, 1, next)),
                            KADDR(next) + Traits::QKWarpN * 64, qk_lbo_b, qk_sbo_b);
                    if (step >= 0) {
                        cute::gemm(mqk, rQ(_, 0, step), rK(_, 1, step), partial(_, 0, 1));
                        if (step % 2 == 1) {
                            CUTE_UNROLL
                            for (int e = 0; e < ScoreValues; ++e) acc_s(e) += partial(e);
                        }
                    }
                }
            } else if constexpr (StreamingPrefill) {
                // The first ten Q fragments are already live from the PV tail.
                // On M890P prefetch the last four Q/K slices eight steps ahead.
                // Earlier K loads keep their six-step lead to limit live operands.
                constexpr int LateStart = SplitKV ? 12 : NK_QK;
                // Keep each score panel's accumulation in increasing K order.
                static_assert(NK_QK % 2 == 0 && EarlyQFragments % 2 == 0);
                auto load_keys = [&](int k) {
                    CUTE_UNROLL
                    for (int panel = 0; panel < 2; ++panel) {
                        // Read Q11, Q14 and Q15 between the two K panels.
                        if (SplitKV && panel == 1 && (k == 11 || k >= 14)) load_q(k);
                        PPU0015_TSM_LD_SWZL_IMPL<cute::bfloat16_t, false>{}(
                            reinterpret_cast<int*>(&rK(0, panel, k)),
                            key_addr[panel][k] + ((SplitKV ? panel == 1 && k >= 8 : k / 4 == LeadPanel) ? panel_delta : 0),
                            64, 1, 0);
                    }
                };
                CUTE_UNROLL
                for (int step = -6; step < NK_QK; step += 2) {
                    const int next = step + 6;
                    if (next < LateStart) load_keys(next);
                    // All K reads have been issued by the last two QK pairs.
                    // Overlap transposed V reads with the last QK pairs.
                    // In the split layout, fetch the first four packets for
                    // rows 0..31 together and stagger the next two reads.
                    static_assert(NK_QK == 16 && QK_THREADS == Threads);
                    if constexpr (SplitKV) {
                        if (step == NK_QK - 4) saved_v.load<0, 4>(value_addr, 0);
                        if (step == NK_QK - 2) saved_v.load<4, 5>(value_addr, 0);
                    } else {
                        const int value_delta = UNIF(wp / 2 == LeadPanel ? panel_delta : 0);
                        if (step == NK_QK - 4) saved_v.load<0, 2>(value_addr, value_delta);
                        if (step == NK_QK - 2) saved_v.load<2, 8>(value_addr, value_delta);
                    }
                    if (step >= 0)
                        cute::gemm(mqk, rQ(_, 0, step), rK(_, 0, step), acc_s(_, 0, 0));
                    if (next >= EarlyQFragments && next < LateStart) load_q(next);
                    if (next < LateStart) load_keys(next + 1);
                    if constexpr (!SplitKV) {
                        if (next >= EarlyQFragments && next < LateStart) load_q(next + 1);
                    }
                    // At the transition, step 4 issues both 10-11 and 12-13.
                    // Issue Q12 and Q13 before either K panel.
                    const int late = step + 8;
                    if (late >= LateStart && late < NK_QK) {
                        if (late < 14) load_q(late);
                        load_keys(late);
                        if (late + 1 < 14) load_q(late + 1);
                        load_keys(late + 1);
                    }
                    if (step >= 0) {
                        cute::gemm(mqk, rQ(_, 0, step), rK(_, 1, step), acc_s(_, 0, 1));
                        if (SplitKV && step == NK_QK - 2) {
                            saved_v.load<5, 6>(value_addr, 0);
                            // Interior tiles read the rotating packets during PV.
                            if constexpr (phase != Interior) saved_v.load<6, 8>(value_addr, panel_delta);
                        }
                        cute::gemm(mqk, rQ(_, 0, step + 1), rK(_, 0, step + 1), acc_s(_, 0, 0));
                        cute::gemm(mqk, rQ(_, 0, step + 1), rK(_, 1, step + 1), acc_s(_, 0, 1));
                    }
                }
            } else if constexpr (Scheduled) {
                static_assert(ThreeStage && Channelwise && FlatCache && !Norm && NFrag == 2);
                const int key_base = UNIF(ktsm0 + (t % Stages) * kstage);
                // Separate the two score panels so each K load leads its consumer by two K32 steps.
                CUTE_UNROLL
                for (int step = -2; step < NK_QK; ++step) {
                    const int next = step + 2;
                    if (next < NK_QK)
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rK(0, 0, next)), key_base + (next / 2) * 256 + (next & 1) * 2, 32, 1);
                    if (step >= 0)
                        cute::gemm(mqk, rQ(_, 0, step), rK(_, 0, step), acc_s(_, 0, 0));
                    if (next >= Prefix && next < NK_QK) {
                        const int j = next - Prefix;
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rQ(0, 0, next)), tail_tsm + (j / 2) * 256 + (j & 1) * 2, 1, 32);
                    }
                    if (next < NK_QK)
                        PPU_LDM(reinterpret_cast<uint32_t*>(&rK(0, 1, next)), key_base + (next / 2) * 256 + (next & 1) * 2 + 128, 32, 1);
                    if (step >= 0)
                        cute::gemm(mqk, rQ(_, 0, step), rK(_, 1, step), acc_s(_, 0, 1));
                }
            } else if constexpr (Prefix > 0) {
                auto load = [&](int k) {
                    if (k >= Prefix) {
                        const int j = k - Prefix;
                        const int addr = ThreeStage ? tail_tsm + (j >> 1) * (BM * 4) + (j & 1) * 2 : QADDR(k);
                        PPU_LDM((uint32_t *)&rQ(0, 0, k), addr, qk_lbo_a, qk_sbo_a);
                    }
                    CUTE_UNROLL
                    for (int n = 0; n < NFrag; ++n)
                        PPU_LDM((uint32_t *)&rK(0, n, k), KADDR(k) + n * Traits::QKWarpN * 64,
                            qk_lbo_b, qk_sbo_b);
                };
                load(0);
                load(1);
                CUTE_UNROLL
                for (int k = 0; k < NK_QK; ++k) {
                    if (k + 2 < NK_QK)
                        load(k + 2);
                    cute::gemm(mqk, rQ(_, _, k), rK(_, _, k), acc_s);
                }
            } else {
                auto load = [&](int k) {
                    PPU_LDM((uint32_t *)&rQ(0, 0, k), QADDR(k), qk_lbo_a, qk_sbo_a);
                    CUTE_UNROLL
                    for (int n = 0; n < NFrag; ++n) {
                        PPU_LDM((uint32_t *)&rK(0, n, k), KADDR(k) + n * Traits::QKWarpN * 64,
                            qk_lbo_b, qk_sbo_b);
                    }
                };
                load(0);
                load(1);
                load(2);
                CUTE_UNROLL
                for (int k = 0; k + 2 < NK_QK; k += 3) {
                    if (k + 3 < NK_QK)
                        load(k + 3);
                    if (k + 4 < NK_QK)
                        load(k + 4);
                    if (k + 5 < NK_QK)
                        load(k + 5);
                    cute::gemm(mqk, rQ(_, _, k), rK(_, _, k), acc_s);
                    cute::gemm(mqk, rQ(_, _, k + 1), rK(_, _, k + 1), acc_s);
                    cute::gemm(mqk, rQ(_, _, k + 2), rK(_, _, k + 2), acc_s);
                }
                constexpr int Tail = (NK_QK / 3) * 3;
                if constexpr (NK_QK % 3 >= 1)
                    cute::gemm(mqk, rQ(_, _, Tail), rK(_, _, Tail), acc_s);
                if constexpr (NK_QK % 3 == 2)
                    cute::gemm(mqk, rQ(_, _, Tail + 1), rK(_, _, Tail + 1), acc_s);
            }

#undef QADDR
#undef KADDR
            if constexpr (Channelwise) {
                static_assert(BN == 64 && Traits::QKWarpN == 2);
                const int tile = source_tile(t);
                uint32_t valid_low, valid_high;
                bool partial;
                if constexpr (EarlyKV || StreamingPrefill) {
                    partial = (full_tiles & (1u << tile)) == 0;
                } else {
                    valid_low = UNIF(validity[tile * 2]);
                    valid_high = UNIF(validity[tile * 2 + 1]);
                    partial = !UNIF((valid_low & valid_high) == 0xffffffffu);
                }
                // Full tiles need no per-score predicate. Invalid sparse slots
                // and partial tiles still follow the exact validity bitmap.
                if (partial) {
                    if constexpr (EarlyKV || StreamingPrefill) {
                        valid_low = UNIF(validity[tile * 2]);
                        valid_high = UNIF(validity[tile * 2 + 1]);
                    }
                    CUTE_UNROLL
                    for (int e = 0; e < ScoreValues; ++e) {
                        const int column_in_word = wn * 16 + (lane % 4) * 2 +
                                                   ((e >> 2) & 1) * 8 + (e & 1);
                        const uint32_t bits = e < 8 ? valid_low : valid_high;
                        acc_s(e) = ((bits >> column_in_word) & 1u) ? acc_s(e) : -INFINITY;
                    }
                }
            } else {
                CUTE_UNROLL
                for (int e = 0; e < ScoreValues; ++e) {
                    const int col = wn * 16 + (e / 8) * Traits::QKWarpN * 16 + (lane % 4) * 2 +
                                    ((e >> 2) & 1) * 8 + (e & 1);
                    const bool valid = sIdx[source_tile(t) * BN + col] >= 0;
                    acc_s(e) = valid ? acc_s(e) : -INFINITY;
                }
            }
        }
        // The lead panel is already in flight for the next tile. Retire
        // the current readers before refilling the other three panels.
        if constexpr (StreamingPrefill && phase == Interior) {
            // Publish the initial softmax maxima together with V retirement.
            // The two N warps write disjoint head planes. Later tiles keep
            // the guarded exponent until a saturation vote requests repair.
            if (t == 0) {
                flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(
                    acc_s, sPmax, lane, wn, r0, r1);
            }
            // Prepare the first 32 rows while the next KV tile is
            // being gathered. The rotating packets are still pending.
            if constexpr (SplitKV) {
                saved_v.pack_pair(0, 0);
                saved_v.pack_pair(0, 1);
            }
            // Retire all reads of the 24 KiB about to be overwritten.
            // Split KV retains the rotating 8 KiB through the PV step.
            __syncthreads();
            using KV = PrefillTile128<64>;
            KV{pK}.gather_next<KV::Part::Rest>(
                static_cast<const uint8_t*>(p.kv), next_rows, tid, next_full);
            cute::cp_async_fence();
        }
        if constexpr (Guarded) {
            static_assert((Scheduled || Prefill) && BM == 64 && QK_THREADS == Threads && !SingleTile);
            if constexpr (Prefill) {
                if (tid < QK_THREADS)
                    flashmla_fp8_std::accumulate_score_max<Traits, ScoreValues>(acc_s, stat_max);
            }
            // Prepared rows carry validity in their snapshot. Direct rows keep it
            // immediately after sFlag, so put their two vote words after the bitmap.
            auto* votes = reinterpret_cast<unsigned*>(sFlag + 1);
            if constexpr (StreamingPrefill) {
                votes = reinterpret_cast<unsigned*>(validity + ThreeStageMaxIndices / 32);
            } else if constexpr (Prefill && !ThreeStage) {
                static_assert(BaseShared + ValidityWords * sizeof(uint32_t)
                              + 2 * sizeof(unsigned) <= Shared);
                votes = reinterpret_cast<unsigned*>(validity + ValidityWords);
            } else if constexpr (!Prepared) {
                static_assert(ThreeStageBytes + 2 * sizeof(unsigned) <= 64 * 512 * sizeof(float));
                votes += ThreeStageMaxIndices / 32;
            }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
            // Read the low 16-column halves for the first two head groups
            // while testing the vote. The final tile keeps its short path.
            auto prefetch_p = [&]() {
                if constexpr (StreamingPrefill && SplitKV && phase == Interior) {
                    CUTE_UNROLL
                    for (int m = 0; m < 2; ++m) {
                        const auto* plane = reinterpret_cast<const uint2*>(pP) + (m * 2) * 64 + lane;
                        early_p[m] = plane[0];
                    }
                }
            };
#else
            constexpr auto prefetch_p = nullptr;
#endif
            guarded_probability_tile<Traits, BM, ScoreValues, StreamingPrefill, StreamingPrefill, phase == Final>(
                acc_s, acc_o, pP, sPmax, sPsum, sRunMax, owner_sum, lane_denominator, sScale, sFlag, votes,
                t, wm, wn, lane, r0, r1, qk_scale_log2, lane_max, pv_sum, prefetch_p, live_tiles);
        } else {
            if (tid < QK_THREADS) {
                if (tid == 0)
                    *sFlag = 0;

                if constexpr (Prefill) {
                    // The shared decode helper starts at a finite -1e30
                    // exponent sentinel. Public prefill statistics require
                    // an actual -infinity maximum for a fully masked row.
                    float maxima[2] = {-INFINITY, -INFINITY};
                    flashmla_fp8_std::accumulate_score_max<Traits, ScoreValues>(acc_s, maxima);
                    CUTE_UNROLL
                    for (int row = 0; row < 2; ++row) {
                        maxima[row] = fmaxf(maxima[row], __shfl_xor_sync(0xffffffff, maxima[row], 1));
                        maxima[row] = fmaxf(maxima[row], __shfl_xor_sync(0xffffffff, maxima[row], 2));
                    }
                    if ((lane & 3) == 0) {
                        sPmax[wn * BM + r0] = maxima[0];
                        sPmax[wn * BM + r1] = maxima[1];
                    }
                } else {
                    flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(acc_s, sPmax, lane, wn, r0, r1);
                }
            }
            __syncthreads();
            if constexpr (Prefill) {
                if (tid < BM) {
                    float peak = fmaxf(sPmax[tid], sPmax[BM + tid]);
                    if constexpr (Traits::QKWarpN == 4) {
                        peak = fmaxf(peak, fmaxf(sPmax[2 * BM + tid], sPmax[3 * BM + tid]));
                    }
                    // The public prefill maximum uses natural-log units.
                    true_max = fmaxf(true_max, peak * qk_scale_log2 * float(M_LN2));
                }
            }
            if constexpr (!SingleTile) {
                if (tid < BM)
                    flashmla_fp8_std::update_running_max<Traits, BM>(
                        sPmax, sRunMax, sScale, sFlag, tid, qk_scale_log2, /*exact_peak=*/true);
                __syncthreads();
            }
            if (tid < QK_THREADS) {
                float mx0, mx1;
                if constexpr (SingleTile) {
                    float m0 = fmaxf(sPmax[r0], sPmax[BM + r0]);
                    float m1 = fmaxf(sPmax[r1], sPmax[BM + r1]);
                    if constexpr (Traits::QKWarpN == 4) {
                        m0 = fmaxf(m0, fmaxf(sPmax[2 * BM + r0], sPmax[3 * BM + r0]));
                        m1 = fmaxf(m1, fmaxf(sPmax[2 * BM + r1], sPmax[3 * BM + r1]));
                    }
                    mx0 = fmaxf(NEG_INF, __fmul_rn(m0, qk_scale_log2));
                    mx1 = fmaxf(NEG_INF, __fmul_rn(m1, qk_scale_log2));
                    if (wn == 0 && (lane & 3) == 0) {
                        sRunMax[r0] = mx0;
                        sRunMax[r1] = mx1;
                    }
                } else {
                    mx0 = sRunMax[r0];
                    mx1 = sRunMax[r1];
                }
                if constexpr (Channelwise && FlatCache && !Norm) {
                    publish_pv_fragments<Traits, BM, ScoreValues>(
                        acc_s, pP, sPsum, lane, wm, wn, r0, r1, mx0, mx1, qk_scale_log2);
                } else {
                    flashmla_fp8_std::quantize_probability<Traits, BM, ScoreValues, false, false, false, true>(
                        acc_s, tqk, sPt, sPsum, lane, wn, r0, r1, mx0, mx1, qk_scale_log2);
                }
            }

            if (!SingleTile && *sFlag) {
                flashmla_fp8_std::rescale_output<Traits, BM>(acc_o, sScale, mi);
            }
            __syncthreads();

            if (tid < BM) {
                flashmla_fp8_std::update_running_sum<Traits, BM, SingleTile>(sPsum, sRunSum, sScale, tid);
            }
        }
        if (tid < BM) {
            if constexpr (Channelwise && FlatCache && !Norm) {
                if (!has_next) {
                    // Publish one normalization factor per head while the final PV runs.
                    const float sum = Guarded ? owner_sum : sRunSum[tid];
                    const float logmax = sRunMax[tid];
                    if constexpr (StreamingPrefill) {
                        // At 2^13 a float log2 bias has spacing 2^-10. Reuse
                        // the overflow vote to retry with centered FP32 weights.
                        if (logmax != NEG_INF && fabsf(logmax) >= 0x1p13f)
                            atomicOr(validity + ThreeStageMaxIndices / 32 + 1, 1u);
                    }
                    float denominator = Guarded ? pv_sum : sum;
                    if constexpr (Recovery) {
                        if (recover_tail) denominator = sum;
                    }
                    if (p.attn_sink) {
                        const float sink = p.attn_sink[head_group * BM + tid] * 1.4426950408889634f;
                        denominator += exp2f(sink - logmax + LOG2_P_SCALE);
                    }
                    sRunSum[tid] = denominator > 0.f && denominator == denominator ? p.kv_scale / denominator : 0.f;
                    p.lse[int64_t(q_token) * p.h_q + head_group * BM + tid] = sum > 0.f
                        ? (logmax + log2f(sum / P_SCALE)) * float(M_LN2) : INFINITY;
                }
            }
        }

        // Accumulate PV directly in the running output fragment.
        // Fragment storage follows the logical PV operand shape. Actual loads
        // transpose four-byte pieces from the swizzled KV stage into that shape.
        if constexpr (Channelwise && FlatCache && !Norm) {
            if constexpr (StreamingPrefill) {
                accumulate_pv_64_compact<phase == Interior ? EarlyQFragments : 0>(
                    saved_v, value_addr, panel_delta, pP, acc_o, load_q, early_p);
            } else if constexpr (Scheduled || (Prefill && !K32Prefill)) {
                auto* tile = pK + (t % Stages) * KTILE;
                accumulate_pv_64_heads(tile, pP, rP, mpv, acc_o);
                if constexpr (Recovery) {
                    if (recover_tail) {
                        // Retire every reader before reusing the P tile. Add
                        // the residual at its boosted scale in FP32, then undo
                        // the exact power-of-two shift before the next tile.
                        __syncthreads();
                        publish_pv_fragments<Traits, BM, ScoreValues, false, false, false, true>(
                            acc_s, pP, sPsum, lane, wm, wn, r0, r1,
                            sRunMax[r0], sRunMax[r1], qk_scale_log2);
                        __syncthreads();
                        CUTE_UNROLL
                        for (int e = 0; e < size(acc_o); ++e) acc_o(e) *= 0x1p18f;
                        accumulate_pv_64_heads(tile, pP, rP, mpv, acc_o);
                        CUTE_UNROLL
                        for (int e = 0; e < size(acc_o); ++e) acc_o(e) *= 0x1p-18f;
                    }
                }
            } else
                accumulate_pv_direct<BM, ThreeStage>(pK + (t % Stages) * KTILE, pP, rP, mpv, acc_o);
        } else {
            flashmla_fp8_std::accumulate_pv<Traits, BM, BN>(
                tpv, rP, mpv, acc_o, pK + (t % Stages) * KTILE, ptsm0, voff);
        }

        if constexpr (!StreamingPrefill && !ThreeStage) {
            flashmla_fp8_std::wait_next_kv(t, active_tiles);
        }
    };
    // Only the final tile drains all KV copies and publishes the denominator.
    if constexpr (Guarded || (Scheduled && !Prepared)) {
        for (int t = 0; t + 1 < active_tiles; ++t) {
            visit_tile(t, Int<Interior>{});
            if constexpr (RotateLead) {
                read_delta ^= LeadGap / 16;
                write_delta ^= LeadGap;
            }
        }
        visit_tile(active_tiles - 1, Int<Final>{});
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (StreamingPrefill) {
            // M890P runs 3 CTAs on each of 39 CUs. Hint the first 32 KiB
            // of a later H64 BF16 query while retiring this row. No CTA
            // depends on the scheduling order or consumes a hinted value.
            constexpr int QueryLead = 39 * 3;
            if (q_token < p.s_q - QueryLead) {
                using QueryElement = std::conditional_t<PackedQ, uint8_t, cutlass::bfloat16_t>;
                const auto* future = static_cast<const QueryElement*>(p.q)
                    + int64_t(q_token + QueryLead) * p.stride_q_s_q;
                __ppu_prefetch_nonebulk_LLC(const_cast<QueryElement*>(future + tid * (PackedQ ? 128 : 64)));
                // Have the last warp hint the index list for the same row.
                // Bound all addresses by the physical width, including short lists.
                if (tid >= 224 && p.topk > 0) {
                    const auto* ids = p.indices + int64_t(q_token + QueryLead) * p.stride_indices_s_q;
                    __ppu_prefetch_nonebulk_LLC(const_cast<int*>(ids + min(p.topk - 1, lane * 32)));
                }
            }
        }
#endif
    } else {
        for (int t = 0; t < active_tiles; ++t) visit_tile(t, Int<Dynamic>{});
    }
    if constexpr (Prefill && Guarded) {
        if (tid < QK_THREADS) {
            CUTE_UNROLL
            for (int row = 0; row < 2; ++row) {
                stat_max[row] = fmaxf(stat_max[row], __shfl_xor_sync(0xffffffff, stat_max[row], 1));
                stat_max[row] = fmaxf(stat_max[row], __shfl_xor_sync(0xffffffff, stat_max[row], 2));
            }
            if ((lane & 3) == 0) {
                sPmax[wn * BM + r0] = stat_max[0];
                sPmax[wn * BM + r1] = stat_max[1];
            }
        }
    }
    // Streaming consumes the final statistics only after output staging.
    if constexpr (!StreamingPrefill) {
        __syncthreads();
        if constexpr (Prefill && Guarded) {
            if (tid < BM)
                true_max = fmaxf(sPmax[tid], sPmax[BM + tid]) * qk_scale_log2 * float(M_LN2);
        }
    }
    float rs[BM / 8];
    if constexpr (Channelwise && FlatCache && !Norm) {
        if constexpr (!StreamingPrefill) {
            CUTE_UNROLL
            for (int j = 0; j < BM / 8; ++j) rs[j] = sRunSum[j * 8 + mi];
        }
    } else {
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) {
            float s = sRunSum[j * 8 + mi];
            if (p.attn_sink) {
                // s is P_SCALE * sum(exp2(logit - running_max)). attn_sink is in
                // natural-log space, matching sparse_prefill_fwd's public contract.
                const float sink_log2 = p.attn_sink[head_group * BM + j * 8 + mi] * 1.4426950408889634f;
                s += exp2f(sink_log2 - sRunMax[j * 8 + mi] + LOG2_P_SCALE);
            }
            rs[j] = (s > 0.f && s == s) ? (p.kv_scale / s) : 0.f;
        }

        if (tid < BM) {
            const float sum = sRunSum[tid];
            p.lse[int64_t(q_token) * p.h_q + head_group * BM + tid] = sum > 0.f
                ? (sRunMax[tid] + log2f(sum / P_SCALE)) * float(M_LN2) : INFINITY;
        }
    }
    if constexpr (Prefill && !StreamingPrefill) {
        if (tid < BM)
            p.max_logits[int64_t(q_token) * h_q + head_group * BM + tid] = true_max;
    }
    if constexpr (!StreamingPrefill) __syncthreads();
    if constexpr (HalfPV) {
        // Publish overflow for a separate FP32 recovery kernel on this stream.
        auto* failed = StreamingPrefill ? validity + ThreeStageMaxIndices / 32 + 1
                                         : reinterpret_cast<unsigned*>(smem);
        if constexpr (!StreamingPrefill) {
            if (tid == 0) *failed = 0;
            __syncthreads();
        }
        // A short early test catches widespread overflow before staging.
        // Streaming also checks all values at the output scale reduction.
        unsigned nonfinite = 0;
        CUTE_UNROLL
        for (int e = 0; e < (StreamingPrefill ? 2 : size(acc_o)); ++e) {
            const uint32_t word = acc_o(e);
            // Neither magnitude can carry out of its 16-bit half. Adding
            // 0x0400 sets the sign position exactly for FP16 inf/NaN codes.
            nonfinite |= (word & 0x7fff7fffu) + 0x04000400u;
        }
        const unsigned vote = __ballot_sync(0xffffffffu, nonfinite & 0x80008000u);
        if (lane == 0 && vote) atomicOr(failed, 1u);
        if constexpr (!StreamingPrefill) {
            __syncthreads();
            const bool failed_row = UNIF(*failed) != 0;
            __syncthreads();
            if (failed_row) {
                if (tid < 8) p.out_sf[int64_t(q_token) * p.n_wv_group + tid] = 0x7f800000u;
                return;
            }
        }
        store_prepared_channelwise_output<true, StreamingPrefill>(
            p, q_token, head_group, acc_o, rs, smem, wp, lane, sRunSum, sPmax, qk_scale_log2, failed);
    } else if constexpr (Channelwise && FlatCache && !Norm) {
        if constexpr (Prepared || Scheduled)
            store_prepared_channelwise_output(p, q_token, head_group, acc_o, rs, smem, wp, lane);
        else
            store_channelwise_fragment(p, q_token, head_group, acc_o, rs, smem, wp, lane);
    } else {
        using OutputAtom = decltype(composition(Swizzle<2, 2, 3>{},
            Layout<Shape<_8, _16>, Stride<_16, _1>>{}));
        using OutputLayout = decltype(tile_to_shape(OutputAtom{}, Shape<_64, _512>{}));
        Tensor staged = make_tensor(make_smem_ptr(reinterpret_cast<float*>(smem)), OutputLayout{});
        Tensor cO = tpv.partition_C(staged);
        CUTE_UNROLL
        for (int e = 0; e < size(acc_o); e += 2) {
            const float factor = rs[Traits::output_row(e) >> 3];
            *reinterpret_cast<float2*>(&cO(e)) = {acc_o(e) * factor, acc_o(e + 1) * factor};
        }
        __syncthreads();
        if constexpr (Channelwise) store_channelwise_output<64>(p, q_token, head_group, staged, tid);
        else store_block32_warp_output<64>(p, q_token, head_group, staged, tid);

    }
}

template<bool Norm, bool FlatCache, bool Channelwise, bool Guarded = false, bool HalfPV = false, bool K32Prefill = false, bool PackedQ = false>
__global__ __launch_bounds__(Threads, 2)
void mega_fp8_prefill_kernel(Params p, int n_tiles) {
    mega_fp8_attention_body<Norm, FlatCache, Channelwise, false, false, false, false, Guarded, true, HalfPV, false, K32Prefill, PackedQ>(p, n_tiles);
}

template<bool PackedQ>
__global__ __launch_bounds__(Threads, 3)
void mega_fp8_stream_prefill_kernel(Params p, int n_tiles) {
    mega_fp8_attention_body<false, true, true, false, false, false, false,
                           true, true, true, true, false, PackedQ>(p, n_tiles);
}

// A warp scans eight scales per token. Interleave tokens across blocks
// so adjacent overflows can be recovered in parallel.
template<int Rows>
__global__ __launch_bounds__(Threads, 2)
void retry_prefill_half_rows(Params p, int n_tiles, bool rotated_query) {
    extern __shared__ char smem[];
    auto* vote = reinterpret_cast<unsigned*>(smem);
    static_assert(Rows == 4 || Rows == 32);
    constexpr int Lanes = 32 / Rows;
    constexpr unsigned RowMask = (1u << Lanes) - 1;
    auto token_of = [&](int row) {
        const int stride = gridDim.x;
        int column = blockIdx.x;
        if constexpr (Rows == 32) {
            // Rotate block ownership on each pass. The grid has at least
            // 32 blocks, so a single wrap keeps periodic flags distributed.
            column += row;
            if (column >= stride) column -= stride;
        }
        return row * stride + column;
    };
    if (threadIdx.x < 32) {
        const int token = token_of(threadIdx.x / Lanes);
        unsigned peak = 0;
        if (token < p.s_q) {
            const auto* scales = p.out_sf + int64_t(token) * p.n_wv_group;
            CUTE_UNROLL
            for (int i = 0; i < 8 / Lanes; ++i)
                peak = max(peak, __ldg(scales + (threadIdx.x % Lanes) + i));
        }
        const bool bad = peak >= 0x7f800000u;
        const unsigned bits = __ballot_sync(0xffffffffu, bad);
        if (threadIdx.x == 0) *vote = bits;
    }
    __syncthreads();
    unsigned bits = UNIF(*vote);
    if (bits == 0) return;
    __syncthreads();
    do {
        const int row = (__ffs(static_cast<int>(bits)) - 1) / Lanes;
        const int token = token_of(row);
        mega_fp8_attention_body<false, true, true, false, false, false, false, true, true, false, false, false, false, true>(p, n_tiles, token, rotated_query);
        bits &= ~(RowMask << (Lanes * row));
        if (bits) __syncthreads();
    } while (bits);
}

} // namespace

template<bool Channelwise, bool PackedQ = false>
static void launch_prefill_fp8(const Params& p) {
    const bool flat = p.stride_kv_s_kv == int64_t(p.page_block_size) * 512;
    if constexpr (Channelwise) {
        const bool unit_q = p.q_scale == 1.f && (reinterpret_cast<uintptr_t>(p.q) & 15) == 0
            && p.stride_q_s_q % 8 == 0;
        if (p.h_q == 64 && !p.enable_q_norm && flat && unit_q) {
            if (p.topk == 128 && p.extra_topk == 0) {
                // The short window retains K32 partials and FP32 PV accumulation.
                auto kernel = mega_fp8_prefill_kernel<false, true, true, false, false, true, PackedQ>;
                C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared));
                kernel<<<p.s_q, Threads, Shared, p.stream>>>(p, (p.topk + 63) / 64);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return;
            }
            if (p.topk > ThreeStageMaxIndices) {
                // Accumulate long rows in FP32 with independent K32 partials.
                auto kernel = mega_fp8_prefill_kernel<false, true, true, true, false, false, PackedQ>;
                C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared));
                kernel<<<p.s_q, Threads, Shared, p.stream>>>(p, (p.topk + 63) / 64);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return;
            }
            auto kernel = mega_fp8_stream_prefill_kernel<PackedQ>;
            C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, PipelineShared));
            kernel<<<p.s_q, Threads, PipelineShared, p.stream>>>(p, (p.topk + 63) / 64);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            // Amortize the retry check on long streams. Keep enough blocks
            // for parallel recovery when an entire batch needs FP32.
            constexpr int Rows = 32;
            const bool batch = p.s_q >= 4096;
            auto retry = batch ? retry_prefill_half_rows<Rows> : retry_prefill_half_rows<4>;
            // Round up to full waves of two 128 KiB blocks per CU on M890P.
            constexpr int Wave = 39 * 2;
            const int blocks = batch ? ((p.s_q - 1) / (Rows * Wave) + 1) * Wave
                                     : (p.s_q - 1) / 4 + 1;
            C10_CUDA_CHECK(hggcFuncSetAttribute(retry, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared));
            retry<<<blocks, Threads, Shared, p.stream>>>(p, (p.topk + 63) / 64, PackedQ);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
    TORCH_CHECK(!PackedQ, "No matching rotated prefill kernel");
    auto kernel = mega_fp8_prefill_kernel<false, false, Channelwise>;
    if constexpr (Channelwise) {
        if (flat && !p.enable_q_norm) kernel = mega_fp8_prefill_kernel<false, true, true>;
    }
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared));
    kernel<<<int64_t(p.s_q) * (p.h_q / 64), Threads, Shared, p.stream>>>(p, (p.topk + 63) / 64);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run_fused_norm_rope_attn_rope_cast_prefill_fp8(const Params& p, bool rotated_query) {
    if (rotated_query) launch_prefill_fp8<true, true>(p);
    else if (p.per_token_scale) launch_prefill_fp8<true>(p);
    else launch_prefill_fp8<false>(p);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
