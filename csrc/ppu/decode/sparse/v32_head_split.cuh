/******************************************************************************
 * Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/
#pragma once

// Included after the V4.1 H64 implementation. Keep its paired matrix loads,
// MMA atom and fused parameter conversion in one translation unit.
#include "decode/sparse/v32_compact.cuh"

namespace flashmla::dsa::hs64::v32_split {
namespace wi = flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn;
namespace splitkv = wi::splitkv;
using View = wi::FusedHs64Params<true>;
using Element = cutlass::bfloat16_t;
constexpr int kSharedBytes = 256 * 1024;
#if ACOMPUTE_VERSION >= 10500
using namespace cute;
using head_split::bf16_mma;
using head_split::matrix_base;
using head_split::read_matrix;
using head_split::read_paired_matrix;

// q_base points at head 0 of this CTA's 64-head slice and q_row_stride is in
// BF16 elements. With 512 threads, each thread copies nine 16-byte chunks:
// one chunk from each of the nine 64-dim Q tiles for its (head, dim) position.
__device__ __forceinline__ void stage_v32_bf16_q_async(const cutlass::bfloat16_t* q_base, int64_t q_row_stride,
                                                       cutlass::bfloat16_t* sQ, int tid, int live_heads) {
    const int head = tid >> 3;
    const int dim = (tid & 7) << 3;
    const bool live = head < live_heads;
    const auto* src = q_base + int64_t(live ? head : 0) * q_row_stride + dim;
#pragma unroll
    for (int tile = 0; tile < 9; ++tile) {
        const auto* s = src + tile * 64;
        auto* d = sQ + wi::FusedHs64V32SwaK128Traits::q_offset(head, tile * 64 + dim);
        PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(*reinterpret_cast<const cute::uint128_t*>(s),
                                                              *reinterpret_cast<cute::uint128_t*>(d), live);
    }
    FLASH_MLA_PIPE_COMMIT();
}

// Warp decomposition:
//   wg = tid >> 8             selects 32-head half (0..31 or 32..63)
//   m  = (tid >> 5) & 1       selects 16-head block inside the half
//   n  = (tid >> 6) & 1       selects K N-half; does not affect Q load
//   d  = (tid >> 7) & 1       selects D half (256 nope + 32 RoPE dims)
//   first_head = wg * 32 + m * 16
// rQ[0..15] hold nope fragments; rQ[16..17] hold RoPE fragments.
__device__ __forceinline__ void load_v32_bf16_q_fragments(const cutlass::bfloat16_t* sQ, uint4 (&rQ)[18],
                                                          int tid) {
    const int wg = tid >> 8;
    const int m = (tid >> 5) & 1;
    const int d = (tid >> 7) & 1;
    const int first_head = wg * 32 + m * 16;
    const uint32_t qb = matrix_base(sQ);

    // Paired nope cubes: 64-row pair stride is 512 * 16-byte units
    // with the same row and in-pair offsets on both sides.
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int tile = d * 4 + (j >> 2);
        const int side = tile & 1;
        const int r = (j & 3) << 1;
        const uint32_t address =
            qb + 512u * uint32_t(tile & ~1) + 16u * uint32_t(first_head) + uint32_t(r + side);
        rQ[j] = read_paired_matrix<false>(address, 65 - 2 * side, 128);
    }

    // The trailing 64 BF16 dimensions start 4096 vectors into the Q bank.
#pragma unroll
    for (int j = 16; j < 18; ++j) {
        const int subfrag = d * 2 + (j - 16);
        const uint32_t address = qb + 4096u + 8u * uint32_t(first_head) + 2u * uint32_t(subfrag);
        rQ[j] = read_paired_matrix<false>(address, 1, 64);
    }
}

// Within each 32-row panel, the two groups of four lanes alternate
// every 16 rows. Each lane writes a pair of 16-byte BF16 vectors.
__device__ __forceinline__ int kv_pair_offset(unsigned row, unsigned lane) {
    using Rows = Shape<_16, _2>;
    using Lanes = Shape<_4, _2>;
    using PanelLayout = Layout<Shape<Rows, Lanes>, Stride<Stride<_8, _256>, Stride<_2, _128>>>;
    return composition(Swizzle<3, 0, 3>{}, PanelLayout{})(row, lane);
}

// One lane gathers 16 packed bytes for each of the four FP32 scales.
// Its FP8 vector lands in the first slot of its final BF16 pair. Both
// slots belong to that lane, so the expansion needs no CTA scratch copy.
struct Panel {
    bool ok;
    uint4* raw;
    uint4* banks;
    uint4* dst;
    int off;
    __device__ __forceinline__ void prefetch(const View& p, const int* ids, int block, int tid) {
        const int idx = __ldg(ids + block * 64 + tid / 8);
        ok = uint32_t(idx) < uint32_t(p.num_blocks) * p.page_block_size;
        uint32_t row = ok ? idx : 0;
        if (p.out_fp8)
            row += row >> __builtin_ctz(p.page_block_size);
        auto* ptr = static_cast<const uint8_t*>(p.k_ptr) + size_t(row) * 656;
        const int r = (tid & 255) >> 3, lane = tid & 7;
        dst = banks + (block % 3) * 4608 + (tid >> 8) * 2304;
        off = kv_pair_offset(r, lane);
        auto stage = [&](uint4* d, int k) {
            auto* s = reinterpret_cast<const cute::uint128_t*>(ptr + k);
            PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                *s, *reinterpret_cast<cute::uint128_t*>(d), ok);
        };
#pragma unroll
        for (int j = 0; j < 4; ++j)
            stage(dst + 512 * j + off, j * 128 + 16 * lane);
        stage(dst + 2048 + Swizzle<3, 0, 3>{}(tid & 255), 528 + lane * 16);
        if (!lane)
            stage(raw + tid / 8, 512);
        FLASH_MLA_PIPE_COMMIT();
    }
    __device__ __forceinline__ void publish(int* valid, int tid) {
        if (!(tid & 7))
            valid[tid / 8] = ok;
        FLASH_MLA_PIPE_WAIT_PRIOR(0);
        __syncwarp();
        const auto scales = reinterpret_cast<float4*>(raw)[tid / 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto a = dst[j * 512 + off];
            const float sc = reinterpret_cast<const float*>(&scales)[j];
            const __ppu_bfloat162 scale2 = FLASH_MLA_FLOAT22BF162_RN(make_float2(sc, sc));
            dst[j * 512 + off] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(uint2{a.x, a.y}, scale2);
            dst[j * 512 + (off ^ 1)] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(uint2{a.z, a.w}, scale2);
        }
    }
};

__device__ __forceinline__ unsigned pack_pair(float a, float b) {
    auto pair = FLASH_MLA_FLOAT22BF162_RN(make_float2(a, b));
    return *reinterpret_cast<unsigned*>(&pair);
}

template<int Heads = 64>
__device__ __forceinline__ void load_fused_q(const wi::FusedHs64Params<true>& p, int query,
                                             cutlass::bfloat16_t* sQ, int tid, Element* rope_dst = nullptr,
                                             int head_group = 0, int q_heads = Heads) {
    const bool rotate_rope = p.token_positions != nullptr && p.cos_sin_cache != nullptr;
    // Fused Q is packed as [dim / 16, head, 16]. A CTA reading one half
    // of H128 must still advance by all 128 heads between dimension tiles.
    const int head = (tid >> 1) & (Heads - 1);
    const int dim = ((tid / (2 * Heads)) << 4) + ((tid & 1) << 3);
    const auto* src = reinterpret_cast<const cutlass::bfloat16_t*>(p.q_ptr) + int64_t(query) * p.stride_q_s_q +
                      (dim >> 4) * (q_heads * 16) + (head_group * 64 + head) * 16 + (dim & 15);

#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        const auto* s = src + tile * 4 * (q_heads * 16);
        auto* d = sQ + (Heads == 128 ? tile * 128 * 64 + head * 64 + (dim ^ ((head & 7) << 3))
                                      : wi::FusedHs64V32SwaK128Traits::q_offset(head, tile * 64 + dim));
        PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(s),
            *reinterpret_cast<cute::uint128_t*>(d), true);
    }

    const auto* s8 = src + 8 * 4 * (q_heads * 16);
    auto* d8 = Heads == 128 ? rope_dst + head * 64 + (dim ^ ((head & 7) << 3))
                            : sQ + wi::FusedHs64V32SwaK128Traits::q_offset(head, 512 + dim);
    if (rotate_rope) {
        const int position = __ldg(p.token_positions + query);
        const float* rope = p.cos_sin_cache + int64_t(position) * 64;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(s8));
        const auto* elements = reinterpret_cast<const cutlass::bfloat16_t*>(&raw);
        alignas(16) cutlass::bfloat16_t rotated[8];
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const int pair = (dim + j) >> 1;
            const float2 x = splitkv::apply_rope(float2{float(elements[j]), float(elements[j + 1])},
                                                 __ldg(rope + pair), __ldg(rope + 32 + pair));
            rotated[j] = cutlass::bfloat16_t(x.x);
            rotated[j + 1] = cutlass::bfloat16_t(x.y);
        }
        *reinterpret_cast<uint4*>(d8) = *reinterpret_cast<const uint4*>(rotated);
    } else {
        PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(s8),
            *reinterpret_cast<cute::uint128_t*>(d8), true);
    }
    FLASH_MLA_PIPE_COMMIT();
}

// Three 64-row banks let the next gather start before the previous PV
// retires. Q occupies the last bank only until its 18 fragments are cached.
struct Storage {
    Element banks[6 * 32 * 576];
    float4 exchange[2 * 512];
    uint4 prob[64 * 64 / 8];
    int valid[2 * 64];
    float factors[64];
    float reduction[2 * 64];

    uint4 raw[64];
};
static_assert(sizeof(Storage) <= kSharedBytes);

__device__ __forceinline__ void store_peaks(float* peaks, int head, float maximum, float den) {
    // A NaN denominator must propagate even if another partition is finite.
    peaks[head] = den > 0.f ? maximum : -INFINITY;
    peaks[64 + head] = den;
}

// The 32- and 64-head warpgroups use the same vector layout for the combine kernel.
template <int Rows>
__device__ __forceinline__ void store_partial(float4* partial, float (&out)[Rows][4][8]) {
#pragma unroll
    for (int g = 0; g < 2 * Rows; ++g) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            auto* a = out[g / 2][n] + 2 * (g & 1);
            partial[(g * 4 + n) * 256] = make_float4(a[0], a[1], a[4], a[5]);
        }
    }
}

__device__ __forceinline__ void run(const View& p, char* storage, int prefix, int parts) {
    auto& plan = *reinterpret_cast<Storage*>(storage);
    const int tid = threadIdx.x, wg = tid >> 8, lane = tid & 31;
    const int m = (tid >> 5) & 1, n_pair = (tid >> 6) & 1, side = (tid >> 7) & 1;
    const int first_head = wg * 32 + m * 16;
    const int head = first_head + lane / 4 + side * 8;
    // A fused prefix occupies the first CTAs. Only the trailing rows have
    // scratch slots, but their inputs and outputs still use the full batch.
    const int tail_cta = int(blockIdx.z) - prefix;
    const int row = prefix ? tail_cta / parts : tail_cta;
    const int batch = prefix + row, query = blockIdx.x;
    // Split at 64-key boundaries. Each CTA still shares KV across all 64 heads.
    const int halves = p.ngroups > 64 ? 2 : 1;
    const int half = blockIdx.y / parts;
    const int part = prefix ? tail_cta - row * parts : int(blockIdx.y) % parts;
    const int first_slot = ((row * p.q_orig + query) * halves + half) * parts;
    const int total_blocks = p.topk >> 6;
    const int start = (part * total_blocks) / parts, end = ((part + 1) * total_blocks) / parts;
    const int* index = p.indices_ptr + int64_t(batch) * p.indices_batch_stride +
                       int64_t(query) * p.indices_row_stride + 64 * start;
    const int ntiles = flash::v32_live_tiles<512, 64>(index, (end - start) * 64, plan.valid, tid);
    const auto* q_base = static_cast<const Element*>(p.q_ptr) + int64_t(batch) * p.q_batch_stride +
                         int64_t(query * p.ngroups + half * 64) * p.q_row_stride;
    auto* valid = plan.valid;
    auto* exchange = plan.exchange;
    auto* prob = plan.prob;
    auto* factors = plan.factors;
    auto* reduction = plan.reduction;
    auto bank = [&](int slot) {
        auto base = plan.banks + slot * 32 * 576;
        return base;
    };
    Panel next;
    next.raw = plan.raw;
    next.banks = reinterpret_cast<uint4*>(plan.banks);
    next.prefetch(p, index, 0, tid);
    const bool fused = p.out_fp8 != nullptr;
    if (fused)
        load_fused_q(p, batch, bank(4), tid);
    else
        stage_v32_bf16_q_async(q_base, p.q_row_stride, bank(4), tid, p.ngroups - half * 64);
    float out[2][4][8]{};
    const int pv_warp = (tid >> 5) & 7;
    float maximum = -INFINITY, sum = 0.f;
    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    __ppu_barrier_sync(0, 512, 15u);
    uint4 qs[18];
    load_v32_bf16_q_fragments(bank(4), qs, tid);
    __ppu_barrier_sync(0, 512, 15u);
    next.publish(valid, tid);
    __ppu_barrier_sync(0, 512, 15u);
#pragma unroll 1
    for (int block = 0; block < ntiles; ++block) {
        if (block + 1 < ntiles)
            next.prefetch(p, index, block + 1, tid);
        const uint32_t base = matrix_base(bank(2 * (block % 3)));
        const uint32_t kb = base + n_pair * 2304;
        float scores[2][8]{};
        auto key = [&](int step) {
            const int j = step / 2, n = step & 1;
            const int cube = j < 16 ? side * 4 + j / 4 : 8;
            const int r = j < 16 ? 2 * (j & 3) : side * 4 + 2 * (j & 1);
            return j < 16 ? read_paired_matrix<false>(kb + 256 * (cube & ~1) + 256 * n + r + (cube & 1), 64,
                                                      129 - 2 * (cube & 1))
                          : read_paired_matrix<false>(kb + 2048 + 128 * n + r, 64, 1);
        };
        uint4 keys[6];
#pragma unroll
        for (int i = 0; i < 6; ++i)
            keys[i] = key(i);
#pragma unroll
        for (int i = 0; i < 36; ++i) {
            bf16_mma(scores[i & 1], qs[i / 2], keys[i % 6]);
            if (i >= 1 && i + 5 < 36)
                keys[(i - 1) % 6] = key(i + 5);
        }
        // Exchange the opposite eight heads with the peer D warp.
        float vals[8];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            float4 a;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int ix = (i & 1) + 4 * (i >> 1);
                vals[n * 4 + i] = side ? scores[n][ix + 2] : scores[n][ix];
                reinterpret_cast<float*>(&a)[i] = side ? scores[n][ix] : scores[n][ix + 2];
            }
            exchange[tid + n * 512] = a;
        }
        __ppu_barrier_sync(2 + wg, 256, 15u);
        float row_max = -INFINITY;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            auto a = exchange[(tid ^ 128) + n * 512];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = n * 16 + (lane & 3) * 2 + (i & 1) + 8 * (i >> 1);
                const int v = valid[(block & 1) * 64 + n_pair * 32 + key];
                float val = (vals[n * 4 + i] + reinterpret_cast<float*>(&a)[i]) * p.scale_softmax_log2;
                vals[n * 4 + i] = v ? val : -INFINITY;
                row_max = fmaxf(row_max, vals[n * 4 + i]);
            }
        }
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));
        if ((lane & 3) == 0)
            reduction[n_pair * 64 + head] = row_max;
        __ppu_barrier_sync(12 + 2 * wg + m, 128, 15u);
        row_max = fmaxf(row_max, reduction[(1 - n_pair) * 64 + head]);
        // The +4 margin amortizes rescaling when a later panel raises the max.
        const float upper = row_max > maximum ? row_max + 4.f : maximum;
        const float shift = upper == -INFINITY ? 0.f : upper;
        const float alpha = exp2f(maximum - shift);
        maximum = upper;
        sum *= alpha;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = exp2f(vals[i] - shift);
            sum += vals[i];
        }
        if (n_pair == 0 && (lane & 3) == 0)
            factors[head] = alpha;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            int k = 32 * n_pair + 2 * (lane & 3) + pair * 8;
            int col = k ^ ((head & 7) * 8);
            reinterpret_cast<unsigned*>(prob)[head * 32 + col / 2] =
                pack_pair(vals[2 * pair], vals[2 * pair + 1]);
        }
        if (block + 1 < ntiles) {
            next.publish(valid + ((block + 1) & 1) * 64, tid);
        }
        __ppu_barrier_sync(0, 512, 15u);
        float scale[4];
        bool changed = false;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            scale[g] = factors[32 * wg + 8 * g + lane / 4];
            changed |= scale[g] != 1.f;
        }
        if (__ballot_sync(0xffffffff, changed)) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        out[r][j][i] *= scale[r * 2 + ((i >> 1) & 1)];
                }
            }
        }
        // Stream the transposed V fragments through a three-slot ring.
        const auto pb = matrix_base(prob) + wg * 256;
        const auto vb = base + (pv_warp >> 1) * 512 + (pv_warp & 1);
        auto value = [&](int t) {
            return read_paired_matrix<true>(vb + 2304 * (t / 8) + 256 * ((t / 4) & 1) + 2 * (t & 3), 128, 64);
        };
        uint4 reg[3];
#pragma unroll
        for (int t = 0; t < 3; ++t)
            reg[t] = value(t);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint4 pa = read_matrix(pb + 2 * k), pc = read_matrix(pb + 128 + 2 * k);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = 4 * k + j;
                uint4 v = reg[t % 3];
                bf16_mma(out[0][j], pa, v);
                bf16_mma(out[1][j], pc, v);
                if (t + 3 < 16)
                    reg[t % 3] = value(t + 3);
            }
        }
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    if ((lane & 3) == 0)
        reduction[n_pair * 64 + head] = sum;
    __ppu_barrier_sync(0, 512, 15u);
    float* scratch = static_cast<float*>(p.oaccum_ptr);
    const int slot = first_slot + part;
    float* peaks = scratch + slot * 128;
    if (n_pair == 0 && (lane & 3) == 0)
        store_peaks(peaks, head, maximum, sum + reduction[64 + head]);
    // Keep the two PV pairs together for vector reads during reduction.
    float4* partial = reinterpret_cast<float4*>(scratch + 128 * parts * p.b * p.q_orig * halves) + 8192 * slot +
                      4096 * wg + (tid & 255);
    store_partial(partial, out);
}

// Rank short rows first so the split slots take the longer work. A sample
// only affects scheduling. All indices in each row are still checked.
__device__ __forceinline__ int query_row(const View& p, int prefix, int slot) {
    // The H128 mixed grid has at most 23 queries, so one warp ranks all rows.
    const int lane = threadIdx.x & 31, rows = prefix + p.b;
    const bool heavy = lane < rows && uint32_t(__ldg(
        p.indices_ptr + int64_t(lane) * p.indices_batch_stride + p.topk / 2 - 1)) <
        uint32_t(p.num_blocks) * p.page_block_size;
    const uint32_t hi = __ballot_sync(0xffffffffu, heavy), lo = ((1u << rows) - 1) ^ hi;
    const int rank = (heavy ? __popc(lo) : 0) + __popc((heavy ? hi : lo) & ((1u << lane) - 1));
    return __ffs(__ballot_sync(0xffffffffu, lane < rows && rank == slot)) - 1;
}

namespace whole {
__device__ __forceinline__ void run(const View& p, char* storage, int batch, int slot = -1);
}
#endif
// Keep the paired-panel pipeline out of the register budget for short grids.
template <bool H128Tail>
__global__ void __launch_bounds__(512, 1, 1) v32_h64_head_split_kernel(__grid_constant__ const View p, int prefix, int parts) {
#if ACOMPUTE_VERSION >= 10500
    extern __shared__ char buffer[];
    const int z = blockIdx.z;
    if constexpr (H128Tail) {
        // Each query occupies two H64 slices. Only the split rows use scratch.
        const int tail = z - prefix;
        const int row = tail < 0 ? z : prefix + tail / parts;
        const int slot = tail < 0 ? -1 : (2 * (row - prefix) + int(blockIdx.x)) * parts + tail % parts;
        whole::run(p, buffer, query_row(p, prefix, row), slot);
    } else if (z < prefix) {
        whole::run(p, buffer, z);
    } else {
        run(p, buffer, prefix, parts);
    }
#endif
}
// Keep the native BF16 reduction free of FP8 packing and its register cost.
template <bool NativeSplit, bool FusedH128 = false>
__global__ void __launch_bounds__(256) v32_h64_head_split_combine(__grid_constant__ const View p, int parts, int prefix = 0) {
#if ACOMPUTE_VERSION >= 10500
    const int halves = (NativeSplit || p.ngroups > 64) ? 2 : 1;
    const int row = prefix + blockIdx.z;
    const int batch = FusedH128 && !NativeSplit ? query_row(p, prefix, row) : row;
    const int query = blockIdx.x, half = blockIdx.y >> 3, g = blockIdx.y & 7;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // A warp computes weights for one head, then each lane reduces its
    // four PV vectors. Eight warps share one FP8 channel scale.
    const int first = ((int(blockIdx.z) * p.q_orig + query) * halves + half) * parts;
    const auto* scratch = static_cast<const float*>(p.oaccum_ptr);
    const float* peaks = scratch + 128 * first + 8 * g + warp;
    const float4* partial =
        reinterpret_cast<const float4*>(scratch + 128 * parts * p.b * p.q_orig * halves) + 8192 * first + 1024 * g + tid;
    __shared__ float weights[32][8];
    __shared__ unsigned group_peaks[8];
    constexpr unsigned full = 0xffffffffu;
    const float high = lane < parts ? peaks[128 * lane] : -INFINITY;
    float den = lane < parts ? peaks[128 * lane + 64] : 0.f;
    // Preserve the per-partition flag before the warp reduces den. Empty
    // partitions have no partial output, even when the total becomes NaN.
    const bool empty = NativeSplit && high == -INFINITY && den == 0.f;
    float mx = high;
#pragma unroll
    for (int step = 16; step; step >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(full, mx, step));
    const float w = high == -INFINITY ? 0.f : exp2f(high - mx);
    den *= w;
#pragma unroll
    for (int step = 16; step; step >>= 1)
        den += __shfl_xor_sync(full, den, step);
    weights[lane][warp] = empty || den == 0.f ? 0.f : w / den;
    if (lane == 0)
        static_cast<float*>(p.softmax_lse_ptr)[int64_t(batch) * p.seqlen_q + p.ngroups * query + half * 64 + 8 * g + warp] =
            den > 0.f ? logf(den) + mx * float(M_LN2) : INFINITY;
    __syncthreads();
    float4 acc[4]{};
#pragma unroll 2
    for (int i = 0; i < parts; ++i) {
        const float alpha = weights[i][lane / 4];
        if (NativeSplit && alpha == 0.f) continue;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const auto a = partial[i * 8192 + n * 256];
            acc[n].x = fmaf(alpha, a.x, acc[n].x);
            acc[n].y = fmaf(alpha, a.y, acc[n].y);
            acc[n].z = fmaf(alpha, a.z, acc[n].z);
            acc[n].w = fmaf(alpha, a.w, acc[n].w);
        }
    }
    const int offset = 128 * (warp / 2) + 8 * (warp & 1) + 2 * (lane & 3);
    if constexpr (NativeSplit && !FusedH128) {
        // Coalesce the four fragments of an H128 output into vector stores.
        auto* dst = static_cast<Element*>(p.o_ptr) + int64_t(batch) * p.o_batch_stride +
                    int64_t(query * p.ngroups + half * 64 + 8 * g + lane / 4) * p.o_row_stride +
                    (warp / 2) * 128 + (warp & 1) * 8 + (lane & 3) * 16;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t q[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const auto a = acc[n];
                q[n] = i == 0 ? pack_pair(a.x, a.y) : pack_pair(a.z, a.w);
            }
            paired::transpose4_lane(q, lane);
            *reinterpret_cast<uint4*>(dst + i * 64) = make_uint4(q[0], q[1], q[2], q[3]);
        }
    } else if (!FusedH128 && !p.out_fp8) {
        auto* ptr = static_cast<Element*>(p.o_ptr) + int64_t(batch) * p.o_batch_stride +
                    int64_t(query * p.ngroups + half * 64 + 8 * g + lane / 4) * p.o_row_stride + offset;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            *reinterpret_cast<unsigned*>(ptr + 16 * n) = pack_pair(acc[n].x, acc[n].y);
            *reinterpret_cast<unsigned*>(ptr + 16 * n + 64) = pack_pair(acc[n].z, acc[n].w);
        }
    } else {
        float peak = 1e-4f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            auto& x = reinterpret_cast<float*>(acc)[i];
            if (isnan(x))
                x = 0;
            peak = fmaxf(peak, fabsf(x));
        }
        unsigned amax = __reduce_max_sync(full, __float_as_uint(peak));
        if (lane == 0)
            group_peaks[warp] = amax;
        __syncthreads();
        amax = __reduce_max_sync(full, group_peaks[lane & 7]);
        const float scale = flashmla::fused_norm_rope_attn_rope_cast_fwd::output::quant_scale(
            __uint_as_float(amax), wi::OutputFormat::FP8);
        const int group = 8 * half + g;
        if (tid == 0)
            reinterpret_cast<float*>(
                p.out_sf)[int64_t(batch) * p.stride_out_sf_token + group * p.stride_out_sf_group] = scale;
        const float inv = __fdividef(1.f, scale);
        auto* ptr = p.out_fp8 + (int64_t(batch) * p.ngroups + 8 * group) * 512 +
                    1024 * (warp / 2) + 8 * (warp & 1) +
                    32 * (lane / 4) + 2 * (lane & 3);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            auto* dst = ptr + 256 * (n / 2) + 16 * (n & 1);
            *reinterpret_cast<uint16_t*>(dst) = splitkv::fp8_pair_from_float(inv * acc[n].x, inv * acc[n].y);
            *reinterpret_cast<uint16_t*>(dst + 512) =
                splitkv::fp8_pair_from_float(inv * acc[n].z, inv * acc[n].w);
        }
    }
#endif
}
// Defined with the H128 pipeline in v32_head_split_long.cuh.
inline void launch_h128_split(const View& p, hggcStream_t stream, int parts);

void launch(const View& p, hggcStream_t stream, int prefix = 0) {
    // Scratch is allocated in physical 64-head tiles. A combine CTA
    // writes eight logical heads, so omit all padded groups at launch.
    const int halves = p.ngroups > 64 ? 2 : 1;
    const int output_groups = p.ngroups / 8;
    const int queries = p.b * p.q_orig;
    const bool paired = prefix && halves == 2;
    const int parts = paired ? kV32TailParts : v32_head_split_parts(queries, p.topk, halves);
    if (!paired && v32_h128_native_split(queries, halves)) {
        launch_h128_split(p, stream, parts);
        v32_h64_head_split_combine<true><<<dim3(p.q_orig, output_groups, p.b), 256, 0, stream>>>(p, parts);
    } else {
        auto kernel = paired ? &v32_h64_head_split_kernel<true> : &v32_h64_head_split_kernel<false>;
        C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
        // Let idle SMs start tail partitions as soon as a short prefix row
        // finishes, without waiting for the longest row in the wave.
        const dim3 grid = prefix ? dim3(halves, 1, prefix + p.b * parts) : dim3(p.q_orig, parts * halves, p.b);
        kernel<<<grid, 512, kSharedBytes, stream>>>(p, prefix, parts);
        CHECK_CUDA_KERNEL_LAUNCH();
        auto combine = paired ? &v32_h64_head_split_combine<false, true> : &v32_h64_head_split_combine<false>;
        combine<<<dim3(p.q_orig, output_groups, p.b), 256, 0, stream>>>(p, parts, prefix);
    }
    CHECK_CUDA_KERNEL_LAUNCH();
}
} // namespace flashmla::dsa::hs64::v32_split
namespace flashmla::dsa::hs64 {
void run_v32_head_split(const Flash_fwd_params& p, hggcStream_t stream, float* scratch) {
    v32_split::View view{};
    static_cast<Flash_fwd_params&>(view) = p;
    view.oaccum_ptr = scratch;
    v32_split::launch(view, stream);
}
} // namespace flashmla::dsa::hs64
namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {
void run_v32_head_split(const Params& p, float* scratch, int prefix) {
    auto view = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
    view.d = view.q_row_stride = p.d_qk;
    view.k_row_stride = p.cache_bytes;
    view.seqlen_q = view.h_q = view.ngroups = p.h_q;
    view.oaccum_ptr = scratch;
    view.b -= prefix;
    flashmla::dsa::hs64::v32_split::launch(view, p.stream, prefix);
}
} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
