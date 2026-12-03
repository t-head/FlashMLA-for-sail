// Fused five-in-one FP8 prefill kernel: Q RMSNorm + Q RoPE + sparse attention
// (E4M3 compute) + O RoPE + O cast to FP8, for DeepSeek-V4.1 on PPU1.5 (sm89).
//
// The attention core is the validated FP8 sparse
// prefill pipeline of flash_fwd_sparse_prefill_fp8_kernel (csrc/ppu/prefill/
// sparse/native_fp8.cu -- the flashmla_sparse_quantized_fwd kernel,
// separately measured): one CTA per query token, E4M3 QK on the PPU0015
// 16x16x32 F32E4M3E4M3F32 atom, online softmax over double-buffered swizzled
// KV stages, P staged as E4M3 with P_SCALE, PV on the same atom reading the
// same KV stages through ppu_mat_trans_b8.
//
// The fused hooks follow the decode five-in-one's FP8 semantics
// (csrc/ppu/decode/sparse/fused_v41_splitkv.cuh):
//   * Q is quantized to E4M3 LAST, i.e. strictly after RoPE (and the optional
//     RMS norm is applied to the scores, like the decode kernel's
//     scale_fused_scores, which is exact because the norm is per-row scalar).
//   * K/V arrive as E4M3: the API quantizes the BF16 workspace once
//     (prepare_sparse_prefill_fp8_kv, the same deployment cost the sparse q8
//     arm pays) and the kernel stages E4M3 without dequantizing.
//   * The epilogue publishes per-WV-group FP32 scales (PerTokenScale) and the
//     fused WV output layout: out[token, group, tile*256 + in_group*32 + i]
//     holds O[head=group*8+in_group][col=tile*32+i] (verified against the
//     official fused test's dequant view).
//
// Output contract matches the BF16 five-in-one exactly (natural-log domain
// max_logits/lse, +inf lse / -inf max / zero out for empty rows, attn_sink
// folded into the denominator without touching lse/max).
#pragma once

#include "ppu/sparse_native_fp8_attention.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::fp8_prefill {

using namespace cute;
using flashmla_fp8_std::ScoreRows;

// The Q/K/V staging arithmetic below assumes 1-byte E4M3 codes.
static_assert(sizeof(E4M3) == 1, "fused FP8 staging assumes 1-byte E4M3");

static constexpr int FUSED_BN = 64, FUSED_DV = 512;
static constexpr float NEG_INF = -1e30f;
static constexpr float P_SCALE = 448.f;
static constexpr float LOG2_P_SCALE = 8.807354922f;
using FusedAtomS8 = decltype(composition(Swizzle<2, 4, 3>{}, Layout<Shape<_8, _64>, Stride<_64, _1>>{}));

__forceinline__ __device__ float2 fused_apply_rope(float2 x, float c, float s) {
    return float2{fmaf(x.x, c, -x.y * s), fmaf(x.x, s, x.y * c)};
}

template <int BlockM, bool TwoTiles> struct FusedFp8PrefillTraits : ScoreRows {
    static_assert(BlockM == 64, "the fused FP8 prefill path instantiates H64 only");
    static constexpr int Threads = 512;
    static constexpr int QKWarpN = TwoTiles ? 2 : 4;
    static constexpr int QKThreads = (BlockM / 16) * QKWarpN * 32;
    using MmaQK = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<Int<BlockM / 16>, Int<QKWarpN>, _1>>,
        Tile<Int<BlockM>, Int<16 * QKWarpN>, _32>>;
    using MmaPV = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_1, Int<Threads / 32>, _1>>, Tile<_16, Int<Threads / 2>, _32>>;
    using LayoutP = decltype(tile_to_shape(FusedAtomS8{}, Shape<Int<BlockM>, Int<FUSED_BN>>{}));
    using CopyA = Copy_Atom<PPU_TSM_LD_SWZL<E4M3, BlockM, 64, false, false, 1>, E4M3>;
    using CopyB = Copy_Atom<PPU_TSM_LD_SWZL<E4M3, FUSED_BN, 64, true, false, 1>, E4M3>;

    CUTE_HOST_DEVICE static constexpr int output_row(int e) {
        return ((e >> 3) % (BlockM / 16) * 16) + ((e >> 1) & 1) * 8;
    }
};

// Shared-memory bytes: Q tile + 2 KV stages + P + indices + softmax/norm scratch.
// Float scratch: sPmax/sPsum (4BM each), sRunMax/sRunSum/sScale/sInvDen,
// sGroupAmax (16 warps x BM/8), sGroupScale (BM/8), sFlag + pad, and for the
// norm arm sNorm (BM) + sNormPartial (BM*32 granule partials).
template <int BM, int MaxTopk, bool EnableNorm, bool TwoTiles>
constexpr size_t fused_fp8_prefill_smem() {
    constexpr size_t kQ = size_t(BM) * 512;
    constexpr size_t kK = 2 * size_t(FUSED_BN) * 512;
    constexpr size_t kP = (TwoTiles ? 2 : 1) * size_t(BM) * FUSED_BN;
    constexpr size_t kIdx = size_t(MaxTopk) * 4;
    constexpr size_t kFloats = 12 * size_t(BM) + 16 * (BM / 8) + (BM / 8) + 4
        + (EnableNorm ? size_t(BM) * 33 : 0);
    return kQ + kK + kP + kIdx + kFloats * 4;
}

template <int BM, bool EnableNorm, int MaxTopk, bool TwoTiles, bool VectorIO>
__global__ void __launch_bounds__(FusedFp8PrefillTraits<BM, TwoTiles>::Threads,
    (MaxTopk <= 2176 ? 2 : 1))
fused_norm_rope_attn_rope_cast_prefill_fp8_kernel(
    const void *__restrict__ gQRaw,          // [s_q, h_q=64, 512] bf16, row stride q_stride
    const E4M3 *__restrict__ gKV,            // [s_kv, 512] e4m3 (API-quantized workspace)
    const int *__restrict__ gIdx,            // [s_q, topk], row stride idx_stride
    const int *__restrict__ gTopkLength,    // [s_q] or null
    const float *__restrict__ gAttnSink,    // [h_q] or null
    const int *__restrict__ gTokenPositions, // [s_q]
    const float *__restrict__ gCosSinCache,  // [max_pos, 64]
    uint8_t *__restrict__ gOutFp8,          // [s_q, n_wv_group, 8*512]
    float *__restrict__ gOutSf,              // [s_q, n_wv_group, 1] fp32
    float *__restrict__ gMaxLogits,         // [s_q, h_q]
    float *__restrict__ gLse,                // [s_q, h_q]
    float sm_scale_log2, float rms_norm_eps, int topk, int s_kv, int n_wv_group,
    int64_t q_stride, int64_t idx_stride, uint8_t *__restrict__ gDump) {
    using Traits = FusedFp8PrefillTraits<BM, TwoTiles>;
    constexpr int NTHR = Traits::Threads, QK_THREADS = Traits::QKThreads;
    constexpr int BN = FUSED_BN, DV = FUSED_DV;
    using MmaQK = typename Traits::MmaQK;
    using MmaPV = typename Traits::MmaPV;
    using LayoutP8 = typename Traits::LayoutP;
    using CopyA8 = typename Traits::CopyA;
    using CopyB8 = typename Traits::CopyB;
    static constexpr int NK_QK = 512 / 32;
    static constexpr int QTILE = BM * 512, KTILE = BN * 512;
    static constexpr int P_TILE = BM * BN;
    static constexpr int QK_N_FRAGMENTS = BN / (16 * Traits::QKWarpN);
    static constexpr int SCORE_VALUES = 8 * QK_N_FRAGMENTS;
    using LayoutQ8 = decltype(tile_to_shape(FusedAtomS8{}, Shape<Int<BM>, Int<512>>{}));
    using LayoutK8 = decltype(tile_to_shape(FusedAtomS8{}, Shape<Int<BN>, Int<512>>{}));

    extern __shared__ char smem[];
    E4M3 *pQ = reinterpret_cast<E4M3 *>(smem);
    E4M3 *pK = pQ + QTILE;
    E4M3 *pP = pK + 2 * KTILE;
    int *sIdx = reinterpret_cast<int *>(pP + (TwoTiles ? 2 : 1) * P_TILE);
    float *sf = reinterpret_cast<float *>(sIdx + MaxTopk);
    float *sPmax = sf, *sPsum = sf + 4 * BM, *sRunMax = sf + 8 * BM;
    float *sRunSum = sRunMax + BM, *sScale = sRunSum + BM, *sInvDen = sScale + BM;
    float *sGroupAmax = sInvDen + BM;
    float *sGroupScale = sGroupAmax + 16 * (BM / 8);
    int *sFlag = reinterpret_cast<int *>(sGroupScale + (BM / 8));
    float *sNorm = sGroupScale + (BM / 8) + 4;  // one slot for sFlag, 3 padding
    float *sNormPartial = sNorm + BM;

    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32;
    const int q_token = blockIdx.x;
    const int h_q = BM;  // the H64 instantiation owns all heads in one tile
    int topk_length = gTopkLength ? gTopkLength[q_token] : topk;
    topk_length = topk_length < 0 ? 0 : topk_length;
    topk_length = topk_length > topk ? topk : topk_length;
    // Keep one all-invalid tile for length zero so output/auxiliary behavior
    // matches the BF16 five-in-one (empty rows: max=-inf, lse=+inf, out=0).
    const int active_tiles = TwoTiles ? 2 : (topk_length > 0 ? (topk_length + BN - 1) / BN : 1);
    const int wm = wp % (BM / 16), wn = (wp / (BM / 16)) % Traits::QKWarpN, mi = lane / 4;
    const int r0 = wm * 16 + mi, r1 = r0 + 8;

    Tensor sQt = make_tensor(make_smem_ptr(pQ), LayoutQ8{});
    Tensor sKt0 = make_tensor(make_smem_ptr(pK), LayoutK8{});
    Tensor sPt = make_tensor(make_smem_ptr(pP), LayoutP8{});

    MmaQK mqk;
    auto tqk = mqk.get_slice(tid % QK_THREADS);
    MmaPV mpv;
    auto tpv = mpv.get_slice(tid);
    Tensor gOt = make_tensor(make_gmem_ptr((float *)nullptr), Shape<Int<BM>, Int<DV>>{}, GenRowMajor{});
    Tensor acc_o = tpv.partition_fragment_C(gOt);
    clear(acc_o);

    auto tcQ = make_tiled_copy_A(CopyA8{}, mqk);
    auto thQ = tcQ.get_thread_slice(tid % QK_THREADS);
    auto tcK = make_tiled_copy_B(CopyB8{}, mqk);
    auto thK = tcK.get_thread_slice(tid % QK_THREADS);
    auto tcP = make_tiled_copy_A(CopyA8{}, mpv);
    auto thP = tcP.get_thread_slice(tid);

    Tensor srcQ = thQ.partition_S(make_mix_tensor_like(sQt));
    Tensor srcK_ = thK.partition_S(make_mix_tensor_like(sKt0));
    Tensor srcP = thP.partition_S(make_mix_tensor_like(sPt));

    const int qk_lbo_a = 1, qk_sbo_a = 32;
    const int qk_lbo_b = 32, qk_sbo_b = 1;
    const int qtsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pQ) / 16) + wm * 64);
    const int ktsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pK) / 16) + wn * 64);
    const int ptsm0 = UNIF((int)(reinterpret_cast<uintptr_t>(pP) / 16));
    const int kstage = KTILE / 16;

    Tensor rQ = tqk.partition_fragment_A(sQt);
    Tensor rK = tqk.partition_fragment_B(sKt0);
    Tensor rP = tpv.partition_fragment_A(sPt);
    Tensor dQ = thQ.retile_D(rQ);
    Tensor dK = thK.retile_D(rK);
    Tensor dP = thP.retile_D(rP);

    const int *gIdxRow = gIdx + (long)q_token * idx_stride;
    constexpr int GATHER_LANES = 8, GATHER_WIDTH = GATHER_LANES * 16;
    constexpr int KSEGS = 512 / GATHER_WIDTH;
    const int grow = tid / GATHER_LANES, col0 = tid % GATHER_LANES * 16;
    int kdst_off[KSEGS];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < KSEGS; ++j)
        kdst_off[j] = (int)(reinterpret_cast<const uint8_t *>(&sKt0(grow, col0 + j * GATHER_WIDTH)) -
                           reinterpret_cast<const uint8_t *>(pK));
    auto issue_K = [&](int t) {
        uint8_t *kdst = reinterpret_cast<uint8_t *>(pK + (t & 1) * KTILE);
        const int index = t * BN + grow;
        const int tok = (TwoTiles || (VectorIO && t == 0))
            ? (index < topk_length ? gIdxRow[index] : -1) : sIdx[index];
        const bool ok = (unsigned)tok < (unsigned)s_kv;
        const uint8_t *src = reinterpret_cast<const uint8_t *>(gKV) + (long)(ok ? tok : 0) * 512 + col0;
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < KSEGS; ++j)
            cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                *reinterpret_cast<const cute::uint128_t *>(src + j * GATHER_WIDTH),
                *reinterpret_cast<cute::uint128_t *>(kdst + kdst_off[j]), ok);
    };
    if constexpr (VectorIO) {
        // Start the first KV gather while Q is converted. The fixed two-tile
        // schedule can also issue the second half before computing QK.
        issue_K(0);
        if constexpr (TwoTiles) issue_K(1);
        cp_async_fence();
    }

    // ---- fused Q prologue: load BF16, (norm), RoPE, quantize to E4M3 ----
    //
    // Q ARRIVES IN THE permute_q_b_proj LAYOUT (csrc/ppu/sparse/
    // fused_v41_projection.cu:11), exactly like the BF16 five-in-one: the
    // caller's Q projection uses the permuted weight, so buffer position
    // (h1, d1) of the [s_q, 64, 512] view holds natural element (h0, d0) with
    //
    //     h1 = (d0 / 16) * 2 + h0 / 32        d1 = (h0 % 32) * 16 + d0 % 16
    //
    // (inverse: h0 = (h1 % 2) * 32 + d1 / 16, d0 = (h1 / 2) * 16 + d1 % 16).
    //
    // The BF16 five-in-one resolves the same contract, and so must this
    // prologue: the per-row RMS norm, the RoPE pairing and the head a score
    // belongs to are all *natural* (h0, d0) quantities.  Reading the view
    // coordinates as if they were logical silently shuffles heads (a one-hot
    // on natural dim 16 shows up on head 2) and drops RoPE dims out of the
    // rotated window.  The fix is a granule permutation: a logical 16-dim
    // granule (h0, g) is one *contiguous* 16-dim span in the permuted buffer at
    // view row (g*2 + h0/32), columns [(h0%32)*16, +16), so the staging keeps
    // its 16-byte granularity and only the source address changes.
    {
        const __ppu_bfloat16_raw *gQ = reinterpret_cast<const __ppu_bfloat16_raw *>(gQRaw)
            + (long)q_token * q_stride;
        const int position = __ldg(gTokenPositions + q_token);
        const float *rope = gCosSinCache + (long)position * 64;
        if constexpr (EnableNorm) {
            // First pass: row sums of squares, read through the same permuted
            // addressing so the norm sees the logical row.
            for (int i = tid; i < BM * 32; i += NTHR) {
                const int r = i / 32, g = i % 32;
                const int vsrc_row = g * 2 + r / 32;
                const int vsrc_col = (r % 32) * 16;
                const uint4 *src =
                    reinterpret_cast<const uint4 *>(gQ + (long)vsrc_row * 512 + vsrc_col);
                const uint4 lo = src[0], hi = src[1];
                const auto *e = reinterpret_cast<const cutlass::bfloat16_t *>(&lo);
                const auto *e2 = reinterpret_cast<const cutlass::bfloat16_t *>(&hi);
                float sumsq = 0.f;
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < 8; ++j) {
                    sumsq = fmaf(float(e[j]), float(e[j]), sumsq);
                    sumsq = fmaf(float(e2[j]), float(e2[j]), sumsq);
                }
                sNormPartial[i] = sumsq;  // 32 granule partials per logical row
            }
            __syncthreads();
            if (tid < BM) {
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < 32; ++j) s += sNormPartial[tid * 32 + j];
                sNorm[tid] = rsqrtf(s / 512.f + rms_norm_eps);
            }
            __syncthreads();
        }
        // Second pass: one 16-dim logical granule per thread iteration.  The
        // source granule is contiguous in the permuted buffer, the destination
        // is the swizzled natural (h0, g*16) slot, and RoPE is keyed on the
        // *logical* column so dims [448, 512) are the ones rotated.
        // The incoming layout places consecutive logical heads in consecutive
        // 16-value granules. Read them together on aligned vector paths.
        constexpr bool WideIO = VectorIO && !TwoTiles;
        constexpr int RowsPerStep = NTHR / 32;
        const int base_granule = VectorIO ? tid / 16 : tid % 32;
        const int first_row = VectorIO ? tid % 16 : tid / 32;
        // Wide rows read whole bands of BM adjacent heads at a time.
        for (int r = WideIO ? 0 : first_row; r < BM; r += RowsPerStep) {
            const int qrow = WideIO ? tid % BM : r;
            const int qg = WideIO ? tid / BM + (r / RowsPerStep) * (NTHR / BM) : base_granule;
            const int col = qg * 16;
            const int vsrc_row = qg * 2 + qrow / 32;
            const int vsrc_col = (qrow % 32) * 16;
            if constexpr (VectorIO) {
                const auto *source = gQ + (long)vsrc_row * 512 + vsrc_col;
                auto *dest = reinterpret_cast<uint128_t *>(&sQt(qrow, col));
                if (col < 448) {
                    *dest = flashmla::sparse_native_fp8::load_bf16_as_fp8_16(source);
                } else {
                    const uint128_t lo = reinterpret_cast<const uint128_t *>(source)[0];
                    const uint128_t hi = reinterpret_cast<const uint128_t *>(source)[1];
                    uint128_t result;
                    auto *packed = reinterpret_cast<uint16_t *>(&result);
                    const auto *a = reinterpret_cast<const cutlass::bfloat16_t *>(&lo);
                    const auto *b = reinterpret_cast<const cutlass::bfloat16_t *>(&hi);
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const int pair = (col - 448) / 2 + j;
                        packed[j] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                            fused_apply_rope({float(a[2 * j]), float(a[2 * j + 1])},
                                __ldg(rope + pair), __ldg(rope + 32 + pair)));
                        packed[j + 4] = flashmla::sparse_native_fp8::pack_e4m3_pair(
                            fused_apply_rope({float(b[2 * j]), float(b[2 * j + 1])},
                                __ldg(rope + pair + 4), __ldg(rope + 36 + pair)));
                    }
                    *dest = result;
                }
                continue;
            }
            const uint4 *src =
                reinterpret_cast<const uint4 *>(gQ + (long)vsrc_row * 512 + vsrc_col);
            const uint4 lo = src[0], hi = src[1];
            const auto *e = reinterpret_cast<const cutlass::bfloat16_t *>(&lo);
            const auto *e2 = reinterpret_cast<const cutlass::bfloat16_t *>(&hi);
            float x[16];
            // RoPE pairs adjacent logical channels across the two packed loads.
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < 8; ++j) {
                x[j] = float(e[j]);
                x[8 + j] = float(e2[j]);
            }
            // Apply the optional per-row RMS factor to QK scores after the MMA.
            if (col >= 448) {  // rope dims [448, 512) of the LOGICAL column
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < 16; j += 2) {
                    const int pair = (col + j - 448) / 2;
                    const float2 rotated = fused_apply_rope(float2{x[j], x[j + 1]},
                        __ldg(rope + pair), __ldg(rope + 32 + pair));
                    x[j] = rotated.x;
                    x[j + 1] = rotated.y;
                }
            }
            // Scalar E4M3 conversion + 8-code (8-byte) stores, the same
            // granularity the decode five-in-one's FP8 loader uses.
            CUTLASS_PRAGMA_UNROLL
            for (int h = 0; h < 2; ++h) {
                alignas(16) cutlass::float_e4m3_t codes[8];
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < 8; ++j)
                    codes[j] = cutlass::float_e4m3_t::from_float(x[h * 8 + j]);
                *reinterpret_cast<uint2 *>(&sQt(qrow, col + h * 8)) =
                    *reinterpret_cast<const uint2 *>(codes);
            }
        }
    }
    if (tid < BM) {
        sRunMax[tid] = NEG_INF;
        sRunSum[tid] = 0.f;
    }
    for (int i = tid; i < active_tiles * BN; i += NTHR)
        sIdx[i] = i < topk_length ? gIdxRow[i] : -1;
    if constexpr (VectorIO)
        cp_async_wait<0>();
    __syncthreads();

    const int vrow = (lane & 3) * 4 + ((lane >> 2) & 3);
    const int vcol = wp * 16 + (lane >> 4) * 4;
    const int voff = (int)(reinterpret_cast<const uint8_t *>(&sKt0(vrow, vcol)) -
                           reinterpret_cast<const uint8_t *>(pK));
    if constexpr (!VectorIO)
        flashmla_fp8_std::prime_kv_pipeline(issue_K);

    // Stage 0 is ready. Stage 1 is populated later, if the row has a second tile.
    if (gDump && q_token == 0) {
        const uint8_t *q8 = reinterpret_cast<const uint8_t *>(pQ);
        for (int i = tid; i < BM * 512; i += NTHR)
            gDump[i] = q8[i];
        const uint8_t *k8 = reinterpret_cast<const uint8_t *>(pK);
        for (int i = tid; i < KTILE; i += NTHR) {
            gDump[32768 + i] = k8[i];
            if (active_tiles == 1)
                gDump[32768 + KTILE + i] = 0;
        }
    }

    auto score_tile = [&](int t) {
        Tensor acc_s = tqk.partition_fragment_C(sPt);
        Tensor acc_s1 = tqk.partition_fragment_C(sPt);
        clear(acc_s);
        clear(acc_s1);
        // Each K step has its own Q and K operand slots.
        auto load = [&](int k) {
            PPU_LDM((uint32_t *)&rQ(0, 0, k), qtsm0 + (k >> 1) * (BM * 4) + (k & 1) * 2,
                qk_lbo_a, qk_sbo_a);
            const int kaddr = ktsm0 + (t & 1) * kstage + (k >> 1) * (BN * 4) + (k & 1) * 2;
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < QK_N_FRAGMENTS; ++n)
                PPU_LDM((uint32_t *)&rK(0, n, k), kaddr + n * Traits::QKWarpN * 64, qk_lbo_b, qk_sbo_b);
        };

        if (VectorIO && !TwoTiles && t != 0) {
            // The running output is live across steady tiles. Group the two
            // operand loads per step for two steps before issuing either MMA.
            // Keep each accumulator's original floating-point addition order.
            static_assert(NK_QK % 2 == 0);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < NK_QK; k += 2) {
                load(k);
                load(k + 1);
                __ppu_sched_bound();
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < 2; ++j) {
                    const int step = k + j;
                    if (step % 3 == 1)
                        cute::gemm(mqk, rQ(_, _, step), rK(_, _, step), acc_s1);
                    else
                        cute::gemm(mqk, rQ(_, _, step), rK(_, _, step), acc_s);
                }
            }
        } else {
            load(0);
            load(1);
            load(2);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k + 2 < NK_QK; k += 3) {
                if (k + 3 < NK_QK) load(k + 3);
                if (k + 4 < NK_QK) load(k + 4);
                if (k + 5 < NK_QK) load(k + 5);
                cute::gemm(mqk, rQ(_, _, k + 0), rK(_, _, k + 0), acc_s);
                cute::gemm(mqk, rQ(_, _, k + 1), rK(_, _, k + 1), acc_s1);
                cute::gemm(mqk, rQ(_, _, k + 2), rK(_, _, k + 2), acc_s);
            }
            static constexpr int K_TAIL = (NK_QK / 3) * 3;
            if constexpr (NK_QK % 3 >= 1)
                cute::gemm(mqk, rQ(_, _, K_TAIL), rK(_, _, K_TAIL), acc_s);
            if constexpr (NK_QK % 3 == 2)
                cute::gemm(mqk, rQ(_, _, K_TAIL + 1), rK(_, _, K_TAIL + 1), acc_s1);
        }

        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < SCORE_VALUES; ++e) {
            const int col = (wn + e / 8 * Traits::QKWarpN) * 16
                + (lane % 4) * 2 + ((e >> 2) & 1) * 8 + (e & 1);
            const bool valid = (unsigned)sIdx[t * BN + col] < (unsigned)s_kv;
            const float n = EnableNorm ? sNorm[r0 + Traits::score_row_offset(e)] : 1.f;
            acc_s(e) = valid ? (acc_s(e) + acc_s1(e)) * n : -INFINITY;
        }
        return acc_s;
    };

    auto row_max = [&](int row) {
        const float m0 = fmaxf(sPmax[row], sPmax[BM + row]);
        const float m1 = fmaxf(sPmax[2 * BM + row], sPmax[3 * BM + row]);
        return fmaxf(m0, m1) * sm_scale_log2;
    };

    float prior_max0 = NEG_INF, prior_max1 = NEG_INF;
    if constexpr (TwoTiles) {
        // Each half-CTA handles one 64-key tile, using the native FP8 H64
        // 256-thread QK layout. Both tiles use the same exact row maximum.
        const int tile = tid / QK_THREADS;
        const int partial = tile * Traits::QKWarpN * BM;
        auto scores = score_tile(tile);
        flashmla_fp8_std::reduce_score_max<Traits, BM, SCORE_VALUES>(
            scores, sPmax + partial, lane, wn, r0, r1);
        __syncthreads();
        const float mx0 = fmaxf(NEG_INF, row_max(r0));
        const float mx1 = fmaxf(NEG_INF, row_max(r1));
        if (tile == 0 && wn == 0 && (lane & 3) == 0) {
            sRunMax[r0] = mx0;
            sRunMax[r1] = mx1;
        }
        auto probability = make_tensor(make_smem_ptr(pP + tile * P_TILE), LayoutP8{});
        flashmla_fp8_std::quantize_probability<Traits, BM, SCORE_VALUES>(
            scores, tqk, probability, sPsum + partial, lane, wn, r0, r1, mx0, mx1, sm_scale_log2);
        __syncthreads();
        if (tid < BM)
            sRunSum[tid] = sPsum[tid] + sPsum[BM + tid] + sPsum[2 * BM + tid] + sPsum[3 * BM + tid];
        flashmla_fp8_std::accumulate_pv<Traits, BM, BN>(tpv, rP, mpv, acc_o, pK, ptsm0, voff);
        flashmla_fp8_std::accumulate_pv<Traits, BM, BN>(
            tpv, rP, mpv, acc_o, pK, ptsm0 + P_TILE / 16, voff, KTILE);
    } else for (int t = 0; t < active_tiles; ++t) {
        flashmla_fp8_std::prefetch_next_kv(issue_K, t, active_tiles);
        if (gDump && q_token == 0 && t == 1) {
            const uint8_t *stage1 = reinterpret_cast<const uint8_t *>(pK + KTILE);
            for (int i = tid; i < KTILE; i += NTHR)
                gDump[32768 + KTILE + i] = stage1[i];
        }
        auto acc_s = score_tile(t);
        if (!VectorIO && tid == 0)
            *sFlag = 0;
        flashmla_fp8_std::reduce_score_max<Traits, BM, SCORE_VALUES>(acc_s, sPmax, lane, wn, r0, r1);
        __syncthreads();
        float mx0, mx1;
        if constexpr (VectorIO) {
            // QK lanes keep the maxima of the same two rows across tiles.
            // Publish PV scales while the other lanes compute probabilities.
            mx0 = fmaxf(prior_max0, row_max(r0));
            mx1 = fmaxf(prior_max1, row_max(r1));
            if (wn == 0 && (lane & 3) == 0) {
                sScale[r0] = prior_max0 == NEG_INF ? 1.f : exp2f(prior_max0 - mx0);
                sScale[r1] = prior_max1 == NEG_INF ? 1.f : exp2f(prior_max1 - mx1);
                if (t + 1 == active_tiles) {
                    sRunMax[r0] = mx0;
                    sRunMax[r1] = mx1;
                }
            }
            prior_max0 = mx0;
            prior_max1 = mx1;
        } else {
            if (tid < BM) {
                // Exact running max (no ceil quantization): the fused contract's
                // max_logits tolerance is 1e-5 against the true scaled maximum.
                float m = row_max(tid);
                float mprev = sRunMax[tid];
                float mnew = fmaxf(mprev, m);
                sRunMax[tid] = mnew;
                float sc = (mprev == NEG_INF) ? 1.f : exp2f(mprev - mnew);
                sScale[tid] = sc;
                if (sc != 1.f)
                    *sFlag = 1;
            }
            __syncthreads();
            mx0 = sRunMax[r0];
            mx1 = sRunMax[r1];
        }

        // The current KV stage is already resident. Its first 32-key V
        // fragment can be transposed before softmax publishes P.
        const int stage_offset = (t & 1) * KTILE;
        constexpr int NTHR = Traits::Threads, NK_PV = BN / 32;
        const int qk_lbo_a = 1, qk_sbo_a = 32;
        Tensor rV = tpv.partition_fragment_B(
            make_tensor(make_smem_ptr(pK), Layout<Shape<Int<FUSED_DV>, Int<BN>>, Stride<_1, Int<FUSED_DV>>>{}));
        auto load_v = [&](int k) {
            CUTE_UNROLL
            for (int n = 0; n < FUSED_DV / (NTHR / 2); ++n) {
                const int ub = UNIF(stage_offset + n * (NTHR / 2 * BN) + k * (4 * 512));
                const auto *vb = reinterpret_cast<const uint8_t *>(pK) + ub;
                uint32_t a = *(const uint32_t *)(vb + voff);
                uint32_t b = *(const uint32_t *)(vb + voff + 1024);
                uint32_t c = *(const uint32_t *)(vb + voff + 8);
                uint32_t d = *(const uint32_t *)(vb + voff + 1032);
                auto *rv = (uint32_t *)&rV(0, n, k);
                rv[0] = ppu_mat_trans_b8(a);
                rv[1] = ppu_mat_trans_b8(b);
                rv[2] = ppu_mat_trans_b8(c);
                rv[3] = ppu_mat_trans_b8(d);
            }
        };
        if constexpr (VectorIO)
            load_v(0);

        if (tid < QK_THREADS) {
            flashmla_fp8_std::quantize_probability<Traits, BM, 8>(
                acc_s, tqk, sPt, sPsum, lane, wn, r0, r1, mx0, mx1, sm_scale_log2);
        }
        if (!VectorIO && *sFlag)
            flashmla_fp8_std::rescale_output<Traits, BM>(acc_o, sScale, mi);
        __syncthreads();  // P and the wide path's per-row PV scales are visible.
        if (VectorIO && t != 0)
            flashmla_fp8_std::rescale_output<Traits, BM>(acc_o, sScale, mi);
        if (tid < BM)
            flashmla_fp8_std::update_running_sum<Traits, BM, false>(sPsum, sRunSum, sScale, tid);

        if constexpr (VectorIO) {
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < NK_PV; ++k) {
                if (k != 0) load_v(k);
                CUTE_UNROLL
                for (int m2 = 0; m2 < BM / 16; ++m2)
                    PPU_LDM((uint32_t *)&rP(0, m2, k), ptsm0 + (k >> 1) * (BM * 4) + m2 * 64 + (k & 1) * 2,
                        qk_lbo_a, qk_sbo_a);
                // Once the last V and P fragments are in registers, the next
                // tile can reuse this KV stage while the final PV MMA runs.
                if (k + 1 == NK_PV)
                    flashmla_fp8_std::wait_next_kv(t, active_tiles);
                __ppu_sched_bound();
                cute::gemm(mpv, rP(_, _, k), rV(_, _, k), acc_o);
            }
        } else {
            flashmla_fp8_std::accumulate_pv<Traits, BM, BN>(
                tpv, rP, mpv, acc_o, pK, ptsm0, voff, stage_offset);
            flashmla_fp8_std::wait_next_kv(t, active_tiles);
        }
    }
    __syncthreads();

    // ---- diagnostic dump (2): the last tile's staged P (raw smem
    // byte order) and the final softmax scalars.  The barrier above makes
    // every warp's sPt/sPsum writes visible.  Float block = 11 * BM values
    // starting at byte 102400 (sPmax, sRunMax, sRunSum, sPsum, sScale).
    // Pure observation: no smem writes, no behavior change.
    if (gDump && q_token == 0) {
        const uint8_t *p8 = reinterpret_cast<const uint8_t *>(pP);
        for (int i = tid; i < BM * BN; i += NTHR)
            gDump[98304 + i] = p8[i];
        float *df = reinterpret_cast<float *>(gDump + 102400);
        for (int i = tid; i < 4 * BM; i += NTHR) df[i] = sPmax[i];
        for (int i = tid; i < BM; i += NTHR) df[4 * BM + i] = sRunMax[i];
        for (int i = tid; i < BM; i += NTHR) df[5 * BM + i] = sRunSum[i];
        for (int i = tid; i < 4 * BM; i += NTHR) df[6 * BM + i] = sPsum[i];
        for (int i = tid; i < BM; i += NTHR) df[10 * BM + i] = sScale[i];
    }

    // ---- per-row epilogue scalars (natural-log domain, sink-aware) ----
    if (tid < BM) {
        const float m = sRunMax[tid];
        const float s = sRunSum[tid];
        const bool empty = !(s > 0.f);
        if (gMaxLogits)
            gMaxLogits[(long)q_token * h_q + tid] = empty ? -INFINITY : m * 0.6931471805599453f;
        if (gLse)
            gLse[(long)q_token * h_q + tid] =
                empty ? INFINITY : (m + log2f(s * (1.f / P_SCALE))) * 0.6931471805599453f;
        float den = s;
        if (gAttnSink) {
            const float sink_log2 = gAttnSink[tid] * 1.4426950408889634f;
            den += exp2f(sink_log2 - m + LOG2_P_SCALE);
        }
        // 1/den collapses to 0 for the empty row and for a +inf sink, which
        // are both "all-zero output" per the fused contract.
        sInvDen[tid] = (den == den && den > 0.f) ? 1.f / den : 0.f;
    }
    __syncthreads();

    // ---- fused O epilogue: normalize, O-RoPE, per-group amax, E4M3 + sf ----
    Tensor idO = make_identity_tensor(Shape<Int<BM>, Int<DV>>{});
    Tensor cOid = tpv.partition_C(idO);
    const int position = __ldg(gTokenPositions + q_token);
    const float *rope = gCosSinCache + (long)position * 64;
    float amax8[BM / 8], inv_den[BM / 8];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < BM / 8; ++j) {
        amax8[j] = 1e-4f;
        if constexpr (VectorIO)
            inv_den[j] = sInvDen[j * 8 + mi];
    }
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < size(acc_o); e += 2) {
        const int row = get<0>(cOid(e)), col = get<1>(cOid(e));
        const int group = VectorIO ? Traits::output_row(e) / 8 : row / 8;
        const float inv = VectorIO ? inv_den[group] : sInvDen[row];
        float v0 = acc_o(e) * inv, v1 = acc_o(e + 1) * inv;
        if (col >= 448) {
            const int pair = (col - 448) >> 1;
            const float2 rotated = fused_apply_rope(float2{v0, v1},
                __ldg(rope + pair), -__ldg(rope + 32 + pair));
            v0 = rotated.x;
            v1 = rotated.y;
        }
        acc_o(e) = v0;
        acc_o(e + 1) = v1;
        const float mx = fmaxf(fabsf(v0), fabsf(v1));
        amax8[group] = fmaxf(amax8[group], mx);
    }
    // Reduce the per-group amax across the CTA (warp xor, then 16 warps).
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < BM / 8; ++j) {
        if constexpr (VectorIO) {
            // Magnitudes are nonnegative, so unsigned max orders their bits.
            amax8[j] = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(amax8[j])));
        } else {
#pragma unroll
            for (int offset = 16; offset; offset >>= 1)
                amax8[j] = fmaxf(amax8[j], __shfl_xor_sync(0xffffffff, amax8[j], offset));
        }
    }
    if (lane == 0)
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < BM / 8; ++j) sGroupAmax[wp * (BM / 8) + j] = amax8[j];
    __syncthreads();
    float group_inv_scale[BM / 8];
    if constexpr (VectorIO && !TwoTiles) {
        // Each warp reduces all eight groups. Four lanes per group split
        // the 16 warp maxima, then broadcast the scales directly to packing.
        const int group = lane & 7;
        const int part = lane >> 3;
        float mx = sGroupAmax[part * 8 + group];
        CUTLASS_PRAGMA_UNROLL
        for (int w = 4; w < 16; w += 4)
            mx = fmaxf(mx, sGroupAmax[(part + w) * 8 + group]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
        const float scale = mx / 448.f;
        const float inv = 1.f / scale;
        if (wp == 0 && part == 0)
            gOutSf[int64_t(q_token) * n_wv_group + group] = scale;
        CUTLASS_PRAGMA_UNROLL
        for (int g = 0; g < BM / 8; ++g)
            group_inv_scale[g] = __shfl_sync(0xffffffff, inv, g);
    } else {
        if (tid < BM / 8) {
            float amax = 1e-4f;
#pragma unroll
            for (int w = 0; w < 16; ++w) amax = fmaxf(amax, sGroupAmax[w * (BM / 8) + tid]);
            const float scale = amax / 448.f;
            sGroupScale[tid] = VectorIO ? 1.f / scale : scale;
            gOutSf[(long)q_token * n_wv_group + tid] = scale;
        }
        __syncthreads();
    }
    // Stagger adjacent output row groups across shared-memory banks while
    // preserving the 16-byte vectors used by the cooperative global store.
    auto wide_output_offset = [](int offset) { return offset ^ ((offset >> 3) & 16); };
    // Pack: out[token, group, tile*256 + in_group*32 + i] holds
    // O[head=group*8+in_group][col=tile*32+i] (fused WV layout).
    uint8_t *output = gOutFp8 + int64_t(q_token) * n_wv_group * 4096;
    uint8_t *packed_out = VectorIO ? reinterpret_cast<uint8_t *>(pQ) : output;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < size(acc_o); e += 2) {
        const int row = get<0>(cOid(e)), col = get<1>(cOid(e));
        const float scale = (VectorIO && !TwoTiles)
            ? group_inv_scale[Traits::output_row(e) / 8] : sGroupScale[row >> 3];
        const float mult = VectorIO ? scale : 1.f / scale;
        const uint16_t packed = flashmla::sparse_native_fp8::pack_e4m3_pair(
            float2{acc_o(e) * mult, acc_o(e + 1) * mult});
        const int off = (row >> 3) * 4096 + (col >> 5) * 256 + (row & 7) * 32 + (col & 31);
        if constexpr (VectorIO && !TwoTiles)
            *reinterpret_cast<uint16_t *>(packed_out + wide_output_offset(off)) = packed;
        else
            *reinterpret_cast<uint16_t *>(packed_out + off) = packed;
    }
    if constexpr (VectorIO) {
        // Q scratch is dead after the last QK and fits the full packed output.
        __syncthreads();
        CUTLASS_PRAGMA_UNROLL
        for (int i = tid; i < BM * DV / 16; i += NTHR)
            if constexpr (!TwoTiles) {
                reinterpret_cast<uint128_t *>(output)[i] =
                    *reinterpret_cast<const uint128_t *>(packed_out + wide_output_offset(i * 16));
            } else {
                reinterpret_cast<uint128_t *>(output)[i] =
                    reinterpret_cast<const uint128_t *>(packed_out)[i];
            }
    }
}

// Host launcher.  Q is [s_q, 64, 512] bf16; kv is the E4M3 workspace
// (the caller quantizes it once); indices are [s_q, topk] int32.
template <int BM, bool EnableNorm, int MaxTopk, bool TwoTiles = false, bool VectorIO = TwoTiles>
void launch_fused_prefill_fp8(
    const void *q, const void *kv, const int *idx, const int *lengths, const float *sink,
    const int *token_positions, const float *cos_sin_cache, uint8_t *out_fp8, float *out_sf,
    float *max_logits, float *lse, float sm_scale_log2, float rms_norm_eps, int topk, int s_kv,
    int s_q, int n_wv_group, int64_t q_stride, int64_t idx_stride, hggcStream_t stream,
    void *dump = nullptr) {
    constexpr int NTHR = FusedFp8PrefillTraits<BM, TwoTiles>::Threads;
    constexpr size_t smem = fused_fp8_prefill_smem<BM, MaxTopk, EnableNorm, TwoTiles>();
    static_assert(smem <= 256 * 1024);
    auto kernel = fused_norm_rope_attn_rope_cast_prefill_fp8_kernel<BM, EnableNorm, MaxTopk, TwoTiles, VectorIO>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
    kernel<<<dim3(s_q, 1), NTHR, smem, stream>>>(
        q, reinterpret_cast<const E4M3 *>(kv), idx, lengths, sink, token_positions, cos_sin_cache,
        out_fp8, out_sf, max_logits, lse, sm_scale_log2, rms_norm_eps, topk, s_kv, n_wv_group,
        q_stride, idx_stride, reinterpret_cast<uint8_t *>(dump));
    CHECK_CUDA_KERNEL_LAUNCH();
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::fp8_prefill
