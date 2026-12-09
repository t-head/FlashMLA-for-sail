// H64, no-Q-norm prefill with a dense E4M3 KV workspace and per-WV-group scales.
// The operand and output fragment layouts follow native FP8 Mega verify in
// t-head/FlashMLA-for-sail#98. This specialization retains the prefill reduction
// order, after-RoPE rounding, and the two independent max/LSE outputs.
#pragma once
#include "ppu/sparse/fused_v41.h"
#include "ppu/sparse_native_fp8_attention.cuh"
#include <ppu/cute/arch/copy_ppu0015_aiu.hpp>
namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::prefill_pipeline {
using namespace cute;
using namespace flashmla_fp8_std;
using core_attn::Params;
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
        const float2 lower = __bfloat1622float2(pairs[(i & 1) * 2]);
        const float2 upper = __bfloat1622float2(pairs[(i & 1) * 2 + 1]);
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

// The b16 transpose supplies adjacent V channels in the same lane order as the
// packed probabilities below. The output store reverses the channel permutation.
template <class PFragment, class PVMma, class Output>
__device__ __forceinline__ void accumulate_pv_direct(E4M3* shared_k, const E4M3* shared_p, PFragment& rP,
                                                     PVMma mpv, Output& acc_o) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    using VLoad = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, 64, 32, true, true, 8>;
    auto slice = mpv.get_slice(threadIdx.x);
    auto rV = slice.partition_fragment_B(
        make_tensor(make_smem_ptr(shared_k), Layout<Shape<_512, _64>, Stride<_1, _512>>{}));
    CUTE_UNROLL
    for (int k = 0; k < 2; ++k) {
        CUTE_UNROLL
        for (int m = 0; m < 4; ++m) {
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
            }
            {
                CUTE_UNROLL
                for (int m = 0; m < 4; ++m) {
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

// The PV fragment owns contiguous four-channel pieces. Keep them in registers
// through normalization and inverse RoPE. Eight warps contribute to each
// scale for the following WO-A contraction (eight heads by 512 channels).
template <class Output>
__device__ __forceinline__ void store_channelwise_fragment(const Params& p, int token, Output& acc,
                                                           const float (&rs)[8], char* scratch, int warp,
                                                           int lane) {
    auto* partial = reinterpret_cast<float*>(scratch);
    auto* inverses = partial + 64;
    const int tid = warp * 32 + lane;
    const auto* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    // The last output warp rotates the same channels for all eight head groups.
    float2 cosines[4], sines[4];
    if (warp == 7) {
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
            const int pair = n * 8 + (lane & 3) * 2;
            cosines[n] = {rope[pair], rope[pair + 1]};
            sines[n] = {rope[32 + pair], rope[33 + pair]};
        }
    }
    CUTE_UNROLL
    for (int g = 0; g < 8; ++g) {
        const int m = g / 2, j = 2 * (g & 1);
        float maximum = 0.f;
        CUTE_UNROLL
        for (int n = 0; n < 4; ++n) {
            float2 a{acc(j, m, n) * rs[g], acc(j + 4, m, n) * rs[g]};
            float2 b{acc(j + 1, m, n) * rs[g], acc(j + 5, m, n) * rs[g]};
            if (warp == 7) {
                a = rotate(a, cosines[n].x, -sines[n].x);
                b = rotate(b, cosines[n].y, -sines[n].y);
            }
            acc(j, m, n) = a.x;
            acc(j + 4, m, n) = a.y;
            acc(j + 1, m, n) = b.x;
            acc(j + 5, m, n) = b.y;
            const float absolute = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
            maximum = fmaxf(maximum, absolute);
        }
        // Nonnegative FP32 values have the same ordering as unsigned bits.
        maximum = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(maximum)));
        if (lane == 0)
            partial[g * 8 + warp] = maximum;
    }
    __syncthreads();
    const int64_t group_base = int64_t(token) * p.n_wv_group;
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

template <class QTile>
__device__ __forceinline__ void prepare_query(const Params& p, int token, QTile& sq, int thread) {
    const auto* source = static_cast<const cutlass::bfloat16_t*>(p.q) + int64_t(token) * p.stride_q_s_q;
    const float* rope = p.cos_sin_cache + int64_t(p.token_positions[token]) * 64;
    // Adjacent threads read adjacent dim-16 projection chunks. Keep the
    // BF16 input transactions coalesced before writing swizzled Q8.
    CUTE_UNROLL
    for (int chunk = thread; chunk < 64 * 32; chunk += 256) {
        const int head = chunk % 64;
        const int dim = chunk / 64 * 16;
        const auto* src = source + (dim / 16) * p.h_q * 16 + head * 16;
        cute::uint128_t packed;
        if (dim < 448) {
            packed = load_projected_q16(src);
        } else {
            const cute::uint128_t lo = *reinterpret_cast<const cute::uint128_t*>(src);
            const cute::uint128_t hi = *reinterpret_cast<const cute::uint128_t*>(src + 8);
            // Each query chunk shares eight rotation angles across its warp.
            const int base = (dim - 448) / 2;
            float cosines[8], sines[8];
            if (reinterpret_cast<uintptr_t>(rope) % alignof(float2) == 0) {
                CUTE_UNROLL
                for (int i = 0; i < 8; i += 2) {
                    const float2 c = *reinterpret_cast<const float2*>(rope + base + i);
                    const float2 s = *reinterpret_cast<const float2*>(rope + 32 + base + i);
                    cosines[i] = c.x;
                    sines[i] = s.x;
                    cosines[i + 1] = c.y;
                    sines[i + 1] = s.y;
                }
            } else {
                CUTE_UNROLL
                for (int i = 0; i < 8; ++i) {
                    cosines[i] = rope[base + i];
                    sines[i] = rope[32 + base + i];
                }
            }
            auto* pairs = reinterpret_cast<uint16_t*>(&packed);
            CUTE_UNROLL
            for (int j = 0; j < 16; j += 2) {
                const auto* half = reinterpret_cast<const cutlass::bfloat16_t*>(j < 8 ? &lo : &hi);
                const int pair = j / 2;
                float2 x{float(half[j & 7]), float(half[(j & 7) + 1])};
                x = rotate(x, cosines[pair], sines[pair]);
                pairs[j / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(x);
            }
        }
        *reinterpret_cast<cute::uint128_t*>(&sq(head, dim)) = packed;
    }
}

// Q occupies the third KV stage only until every warp has retained its prefix.
template <int Prefix, class Tile> struct SplitQueryTile {
    Tile front, tail;
    __device__ __forceinline__ E4M3& operator()(int row, int col) const {
        return col < Prefix * 32 ? front(row, col) : tail(row, col - Prefix * 32);
    }
};

constexpr int QueryHeads = 64;
constexpr int KeyTile = 64;
constexpr int KeyDim = 512;
constexpr int Threads = 256;
constexpr int Slots = 2;
constexpr int Prefix = 2;
constexpr int Capacity = 640;
constexpr int TileBytes = KeyTile * KeyDim;
static_assert(Prefix % 2 == 0, "the swizzled query tail begins at a 64-channel boundary");
constexpr int SharedBytes = Slots * TileBytes + QueryHeads * (KeyDim - 32 * Prefix) + QueryHeads * KeyTile +
                            Capacity * sizeof(int) + 9 * QueryHeads * sizeof(float) +
                            (Capacity / 32) * sizeof(uint32_t);

__global__ __launch_bounds__(Threads, 2) void fused_prefill_fp8_pipeline(Params p) {
    using Traits = Fp8SparsePrefillTraits<QueryHeads, Threads, KeyTile>;
    constexpr int BN = KeyTile, BM = QueryHeads, DV = KeyDim;
    const int token = blockIdx.x;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp % 4, wn = warp / 4, mi = lane / 4;
    const int r0 = wm * 16 + mi, r1 = r0 + 8;
    const int length = p.topk_length ? max(0, min(p.topk, p.topk_length[token])) : p.topk;
    const int tiles = max(1, (length + BN - 1) / BN);
    extern __shared__ char smem[];
    auto* keys = reinterpret_cast<E4M3*>(smem);
    // KV1 temporarily holds the Q prefix. The first tile barrier retires all
    // prefix readers before prefetching KV1. The compressed tail lives separately.
    auto* front = keys + (Slots - 1) * TileBytes;
    auto* tail = keys + Slots * TileBytes;
    auto* probability = tail + BM * (DV - 32 * Prefix);
    auto* ids = reinterpret_cast<int*>(probability + BM * BN);
    auto* maxima = reinterpret_cast<float*>(ids + Capacity);
    auto* sums = maxima + 2 * BM;
    auto* running_max = sums + 4 * BM;
    auto* running_sum = running_max + BM;
    auto* factors = running_sum + BM;
    auto* valid = reinterpret_cast<uint32_t*>(factors + BM);

    using Layout = decltype(tile_to_shape(AtomS8{}, Shape<_64, _512>{}));
    Tensor q = make_tensor(make_smem_ptr(front), Layout{});
    Tensor qt = make_tensor(make_smem_ptr(tail), Layout{});
    Tensor sk = make_tensor(make_smem_ptr(keys), Layout{});
    Tensor sp = make_tensor(make_smem_ptr(probability), typename Traits::LayoutP{});
    SplitQueryTile<Prefix, decltype(q)> split{q, qt};
    // Start the first index load before rotating and packing Q.
    const int* row_indices = p.indices + int64_t(token) * p.stride_indices_s_q;
    const int first_index = tid < length ? row_indices[tid] : -1;
    prepare_query(p, token, split, tid);
    for (int i = tid; i < tiles * BN; i += Threads) {
        int index = first_index;
        if (i >= Threads)
            index = i < length ? row_indices[i] : -1;
        const bool in_range = unsigned(index) < unsigned(p.s_kv);
        ids[i] = in_range ? index : -1;
        const unsigned mask = __ballot_sync(0xffffffff, in_range);
        if (lane == 0)
            valid[i / 32] = mask;
    }
    __syncthreads();

    // Each group of eight lanes copies one checked 512-byte row per iteration.
    auto fetch = [&](int t) {
        using Vec = cute::uint128_t;
        constexpr int LanesPerRow = 8, VectorsPerRow = DV / sizeof(Vec);
        constexpr int VectorsPerGranule = 64 / sizeof(Vec);
        constexpr int GranuleStride = BN * VectorsPerGranule;
        auto* stage = reinterpret_cast<Vec*>(keys + (t % Slots) * TileBytes);
        const int lane_row = tid / LanesPerRow;
        const int lane_col = tid % LanesPerRow;
        CUTE_UNROLL
        for (int r = 0; r < BN * LanesPerRow / Threads; ++r) {
            const int row = lane_row + r * (Threads / LanesPerRow);
            const int id = ids[t * BN + row];
            const auto* src = static_cast<const Vec*>(p.kv) + int64_t(max(id, 0)) * VectorsPerRow + lane_col;
            // AtomS8 repeats every 64 channels. Row bits 1:2 swizzle the four
            // 16-byte vectors inside each granule. Later copies reuse this offset.
            const int swizzle = (row >> 1) & 3;
            const int offset = (lane_col / VectorsPerGranule) * GranuleStride + row * VectorsPerGranule +
                               ((lane_col % VectorsPerGranule) ^ swizzle);
            CUTE_UNROLL
            for (int j = 0; j < VectorsPerRow / LanesPerRow; ++j) {
                constexpr int Step = (LanesPerRow / VectorsPerGranule) * GranuleStride;
                cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<Vec>::copy(src[j * LanesPerRow], stage[offset + j * Step],
                                                               id >= 0);
            }
        }
        cp_async_fence();
    };
    typename Traits::MmaQK mqk;
    typename Traits::MmaPV mpv;
    auto tqk = mqk.get_slice(tid);
    auto tpv = mpv.get_slice(tid);
    auto a = tqk.partition_fragment_A(q);
    auto b = tqk.partition_fragment_B(sk);
    auto rp = tpv.partition_fragment_A(sp);
    auto output_shape =
        make_tensor(make_gmem_ptr(static_cast<float*>(nullptr)), Shape<_64, _512>{}, GenRowMajor{});
    auto out = tpv.partition_fragment_C(output_shape);
    clear(out);
    const int front_base = UNIF(int(reinterpret_cast<uintptr_t>(front) / 16) + wm * 64);
    const int tail_base = UNIF(int(reinterpret_cast<uintptr_t>(tail) / 16) + wm * 64);
    const int key_base = UNIF(int(reinterpret_cast<uintptr_t>(keys) / 16) + wn * 64);
    fetch(0);

    CUTE_UNROLL
    for (int k = 0; k < Prefix; ++k)
        PPU_LDM((uint32_t*)&a(0, 0, k), front_base + (k / 2) * 256 + (k & 1) * 2, 1, 32);

    float mx0 = NEG_INF, mx1 = NEG_INF;
    float denominator = 0.f;
    for (int t = 0; t < tiles; ++t) {
        // Complete the current gather and retire all prior PV and Q-prefix readers.
        cp_async_wait<0>();
        __syncthreads();
        if (t + 1 < tiles)
            fetch(t + 1);
        auto scores = tqk.partition_fragment_C(sp);
        auto alternate = tqk.partition_fragment_C(sp);
        clear(scores);
        clear(alternate);
        const int addr = key_base + (t % Slots) * (TileBytes / 16);
        auto load = [&](int k) {
            if (k >= Prefix) {
                const int j = k - Prefix;
                PPU_LDM((uint32_t*)&a(0, 0, k), tail_base + (j / 2) * 256 + (j & 1) * 2, 1, 32);
            }
            CUTE_UNROLL
            for (int n = 0; n < 2; ++n)
                PPU_LDM((uint32_t*)&b(0, n, k), addr + (k / 2) * 256 + (k & 1) * 2 + n * 128, 32, 1);
        };
        // Match the two prefill FP32 sums before taking the true row maximum.
        load(0);
        load(1);
        CUTE_UNROLL
        for (int k = 0; k < 16; ++k) {
            if (k + 2 < 16)
                load(k + 2);
            if (k % 3 == 1)
                cute::gemm(mqk, a(_, _, k), b(_, _, k), alternate);
            else
                cute::gemm(mqk, a(_, _, k), b(_, _, k), scores);
        }
        const unsigned low = UNIF(valid[2 * t]), high = UNIF(valid[2 * t + 1]);
        CUTE_UNROLL
        for (int e = 0; e < 16; ++e)
            scores(e) += alternate(e);
        if ((low & high) != 0xffffffffu) {
            CUTE_UNROLL
            for (int e = 0; e < 16; ++e) {
                const int bit = wn * 16 + (lane & 3) * 2 + ((e >> 2) & 1) * 8 + (e & 1);
                if (!((e < 8 ? low : high) & (1u << bit)))
                    scores(e) = -INFINITY;
            }
        }

        // Each pair of QK warps covers the same 16 heads and complementary keys.
        // Exchange their tile maxima, then keep both running maxima in the score lanes.
        float local[2] = {NEG_INF, NEG_INF};
        accumulate_score_max<Traits, 16>(scores, local);
        CUTE_UNROLL
        for (int j = 0; j < 2; ++j) {
            local[j] = fmaxf(local[j], __shfl_xor_sync(0xffffffff, local[j], 1));
            local[j] = fmaxf(local[j], __shfl_xor_sync(0xffffffff, local[j], 2));
        }
        auto* paired_maxima = reinterpret_cast<float2*>(maxima);
        if ((lane & 3) == 0)
            paired_maxima[warp * 8 + mi] = {local[0], local[1]};
        __syncthreads();
        const float2 other = paired_maxima[(warp ^ 4) * 8 + mi];
        const float old0 = mx0, old1 = mx1;
        mx0 = fmaxf(mx0, fmaxf(local[0], other.x) * p.sm_scale_log2);
        mx1 = fmaxf(mx1, fmaxf(local[1], other.y) * p.sm_scale_log2);
        const float previous = wn == 0 ? old0 : old1;
        const float next = wn == 0 ? mx0 : mx1;
        const int owned_row = wn == 0 ? r0 : r1;
        const float factor = previous == NEG_INF ? 1.f : exp2f(previous - next);
        if ((lane & 3) == 0) {
            factors[owned_row] = factor;
            if (t + 1 == tiles)
                running_max[owned_row] = next;
        }
        float totals[2][2];
        CUTE_UNROLL
        for (int strip = 0; strip < 2; ++strip) {
            auto panel = make_tensor(scores.data() + 8 * strip, Shape<_8>{});
            float partial[2] = {};
            uint16_t pairs[4];
            auto pack = [&](int e, uint16_t value) { pairs[e / 2] = value; };
            quantize_probability<Traits, 8>(panel, partial, mx0, mx1, p.sm_scale_log2, pack);
            const uint2 packet{uint32_t(pairs[0]) | (uint32_t(pairs[2]) << 16),
                               uint32_t(pairs[1]) | (uint32_t(pairs[3]) << 16)};
            reinterpret_cast<uint2*>(probability)[((wm * 2 + strip) * 32 + lane) * 2 + wn] = packet;
            CUTE_UNROLL
            for (int j = 0; j < 2; ++j) {
                partial[j] += __shfl_xor_sync(0xffffffff, partial[j], 1);
                partial[j] += __shfl_xor_sync(0xffffffff, partial[j], 2);
            }
            totals[0][strip] = partial[0];
            totals[1][strip] = partial[1];
        }
        // Store the two N strips together and combine all four in key order.
        if ((lane & 3) == 0) {
            auto* sum_pairs = reinterpret_cast<float2*>(sums);
            sum_pairs[wn * BM + r0] = {totals[0][0], totals[0][1]};
            sum_pairs[wn * BM + r1] = {totals[1][0], totals[1][1]};
        }
        __syncthreads();
        if (tid < BM) {
            auto* sum_pairs = reinterpret_cast<const float2*>(sums);
            const float2 lower = sum_pairs[tid], upper = sum_pairs[BM + tid];
            const float total = ((lower.x + upper.x) + lower.y) + upper.y;
            denominator = denominator * factors[tid] + total;
        }
        if (t != 0)
            rescale_output<Traits, BM>(out, factors, mi);
        accumulate_pv_direct(keys + (t % Slots) * TileBytes, probability, rp, mpv, out);
    }
    if (tid < BM) {
        const float sum = denominator, m = running_max[tid];
        const int64_t i = int64_t(token) * BM + tid;
        if (p.max_logits)
            p.max_logits[i] = sum > 0.f ? m * float(M_LN2) : -INFINITY;
        if (p.lse)
            p.lse[i] = sum > 0.f ? (m + log2f(sum * (1.f / P_SCALE))) * float(M_LN2) : INFINITY;
        float den = sum;
        if (p.attn_sink)
            den += exp2f(p.attn_sink[tid] * 1.4426950408889634f - m + LOG2_P_SCALE);
        running_sum[tid] = den > 0.f && den == den ? 1.f / den : 0.f;
    }
    // Publish row inverses and retire the KV stage reused as output scratch.
    __syncthreads();
    float scales[8];
    CUTE_UNROLL
    for (int g = 0; g < 8; ++g)
        scales[g] = running_sum[g * 8 + mi];
    store_channelwise_fragment(p, token, out, scales, smem, warp, lane);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::prefill_pipeline
