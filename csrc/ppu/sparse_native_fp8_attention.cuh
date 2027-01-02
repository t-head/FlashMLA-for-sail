#pragma once

#include <hggc_runtime.h>

#include <algorithm>
#include <cstdint>

namespace flashmla::sparse_native_fp8 {

inline constexpr int ValueDim = 512;
inline constexpr int V32HeadSplitKeys = 256;
inline constexpr int TileKeys = 64;
inline constexpr int MaxTopk = 2048;
inline constexpr int MaxVerifyQueries = 32;
// L2 scales the cache-reuse heuristic; the measured 4x margin is conservative, not a hardware limit.
inline constexpr int GatherLocalityCacheFootprints = 4;

// Measured M890P reuse crossover for sparse FP8 gathers. This is a launch
// policy budget, not a claim about physical cache capacity. Pools below it
// benefit from narrower gathers and more resident CTAs; streaming pools favor
// wider transactions and fewer competing CTAs.
inline bool prefer_kv_reuse(int64_t working_bytes, int l2_bytes) {
    constexpr int ReuseBudgetL2Multiple = 16;
    return l2_bytes > 0 && working_bytes <= int64_t(l2_bytes) * ReuseBudgetL2Multiple;
}

// Keep at least four key tiles per partition while exposing roughly two
// query/head CTAs per CU. Power-of-two splits bound the merge overhead.
inline int choose_splits(int queries, int heads, int width, int compute_units) {
    constexpr int MaxSplits = 8;
    constexpr int MinTilesPerSplit = 4;
    const int head_tile = heads <= 16 ? 16 : 32;
    const int groups = (heads + head_tile - 1) / head_tile;
    const int budget = std::min(MaxSplits, std::max(1, width / TileKeys / MinTilesPerSplit));
    const int desired = std::min<int64_t>(
        budget, std::max<int64_t>(1, 2LL * compute_units / (int64_t(queries) * groups)));
    int splits = 1;
    while (splits * 2 <= desired)
        splits *= 2;
    return splits;
}

// Full-Q H16 pipelines amortize short sparse lists without the older decode
// schedule's partial-Q loads. Small grids still need independent key partitions:
// use one N128 tile at very low occupancy, then four N64 pipeline partitions.
inline int choose_short_h16_splits(int queries, int width, int compute_units) {
    constexpr int MinSplitTiles = 8;
    constexpr int PipelineSplits = 4;
    if (width < MinSplitTiles * TileKeys || int64_t(queries) * 2 > compute_units)
        return 1;
    if (int64_t(queries) * 8 <= compute_units)
        return (width + 2 * TileKeys - 1) / (2 * TileKeys);
    return PipelineSplits;
}

// Small head tiles fit three double-buffered or two triple-buffered CTAs per
// M890P CU. Compare complete waves using their measured relative tile costs.
inline bool prefer_two_stages(int queries, int splits, int heads, int compute_units) {
    const int64_t tasks = int64_t(queries) * splits;
    const int64_t two_stage_wave = 3LL * compute_units;
    const int64_t three_stage_wave = 2LL * compute_units;
    constexpr int TwoStageCost = 10;
    constexpr int ThreeStageCost = 8;
    return heads <= 16 && ((tasks + two_stage_wave - 1) / two_stage_wave) * TwoStageCost <=
                              ((tasks + three_stage_wave - 1) / three_stage_wave) * ThreeStageCost;
}

} // namespace flashmla::sparse_native_fp8

namespace flashmla::sparse_native_fp8 {

// One prepared request is passed through host routing to the final device launch.
// Views for split output or folded queries copy this contract and override only
// the affected fields; the original request remains available for merge/fallback.
struct V32IO {
    const void *q{};
    const int *positions{};
    const float *cos_sin{};
    float inv_q_scale{};
    uint8_t *wv{};
    float *sf{};
    bool direct_bf16{};
};

struct AttentionParams {
    const void *q{};
    const void *kv{};
    const int *idx{};
    const float *sink{};
    const int *lengths{};
    void *out{};
    float *lse{};
    float *maxima{};
    float scale{}; // Q/K dequantization and softmax scale, in base 2.
    float os{1.f}; // V dequantization scale.
    int dim{}, queries{}, heads{}, width{}, kvrows{};
    int qst{}, qsh{};
    bool qbf{}, trusted_full_topk{};
    hggcStream_t stream{};
    int lse_queries{}; // Zero: flat base-2 LSE; positive: paged natural LSE.

    const void *extra{};
    const int *extra_idx{};
    const int *extra_lengths{};
    int extra_width{}, extra_rows{};

    int splits{1};
    void *part{};
    float *plse{}, *partial_maxima{};
    bool two_stage{}, cache_resident{};
    int primary_width{}, primary_rows{}; // Original-pool bounds in a combined launch view.
    int compute_units{}, cache_bytes{};

    int batch{}, qpr{1}, padded_width{};
    int *united{}, *errors{};
    unsigned *masks{};
    const float *fold_sink{};

};

struct MergeParams {
    const void *part{};
    const float *plse{};
    void *out{};
    float *lse{};
    const float *sink{};
    int tokens{};
    int splits{};
    int heads{};
    hggcStream_t stream{};
    int lse_queries{};
    const float *partial_maxima{};
    float *maxima{};
    // Fused V3.2 stores unnormalized FP32 PV and (max, sum) pairs.
    bool unnormalized{};
    const int *lengths{};
    float kv_scale{1.f};
    MergeParams() = default;
    explicit MergeParams(const AttentionParams &p)
        : part(p.part), plse(p.plse), out(p.out), lse(p.lse), sink(p.sink), tokens(p.queries),
          splits(p.splits), heads(p.heads), stream(p.stream), lse_queries(p.lse_queries),
          partial_maxima(p.partial_maxima), maxima(p.maxima) {}
};

} // namespace flashmla::sparse_native_fp8

void prepare_sparse_prefill_fp8_kv(const void *input, void *output, int rows, int dim,
    int64_t row_stride, hggcStream_t stream, float inv_scale = 1.f);
void run_sparse_prefill_fp8_fwd(const flashmla::sparse_native_fp8::AttentionParams &params);
void run_native_fp8_attention_decode(const flashmla::sparse_native_fp8::AttentionParams &params);
void run_native_fp8_attention_ws(const flashmla::sparse_native_fp8::AttentionParams &params,
    flashmla::sparse_native_fp8::V32IO io = {});
bool try_sparse_fp8_short_decode(const flashmla::sparse_native_fp8::AttentionParams &params);
void run_native_fp8_attention_extra(const flashmla::sparse_native_fp8::AttentionParams &params);
void run_native_fp8_attention_verify(const flashmla::sparse_native_fp8::AttentionParams &params);
void run_native_fp8_attention_window(const flashmla::sparse_native_fp8::AttentionParams &params);
void run_native_fp8_attention_merge(const flashmla::sparse_native_fp8::MergeParams &params);

// Host C++ includes launch contracts and policy. Device implementation and the
// actlize version override belong to HGGC translation units only.
#ifdef __HGGCCC__

// Shared native FP8 sparse attention for prefill, decode and verification:
// E4M3 conversion, LSE storage, standard CTA kernels and WS pipeline components.

// Select native PPU0015 definitions before including any actlize headers.
// This override is local to native FP8 translation units; existing kernels
// retain the build's ACOMPUTE_VERSION=10000 configuration.
#ifdef ACOMPUTE_VERSION
#undef ACOMPUTE_VERSION
#endif
#define ACOMPUTE_VERSION 10500
#include <hgrt/hggc_extend_device_functions.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>
#include <cstring>
#include <type_traits>
#ifdef USE_PPU
#include "ppu/ppu_include.hpp"
#endif
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
#include <ppu/cute/arch/copy_ppu0015_aiu.hpp>
#endif
#include "kerutils/common/api_compat.h"

namespace flashmla::sparse_native_fp8 {

// Host launchers share one per-thread device cache. Return no capability on
// unsupported devices or runtime errors, so callers retain their fallback.
struct DeviceProperties {
    int id = -1, compute_units = 0, max_threads = 0, registers = 0, cache_bytes = 0;
    size_t shared_bytes = 0;
};

inline const DeviceProperties *device_properties() {
    int device = -1;
    if (hggcGetDevice(&device) != hggcSuccess)
        return nullptr;
    static thread_local DeviceProperties cached;
    if (cached.id != device) {
        hggcDeviceProp props;
        if (hggcGetDeviceProperties(&props, device) != hggcSuccess ||
            props.major != 8 || props.minor != 9)
            return nullptr;
        cached = {device, props.multiProcessorCount, props.maxThreadsPerBlock,
            props.regsPerMultiprocessor, props.l2CacheSize, props.sharedMemPerBlockOptin};
    }
    return &cached;
}

// Host qualification for the SM89 E4M3-Q AIU staging path shared by the
// fused prefill and unfused native attention entries.
inline bool aiu_q_eligible(int width, int kvrows, int heads, int dim,
                           const void *q, int64_t stride_q_s_q) {
    const DeviceProperties *device = device_properties();
    if (device == nullptr || device->compute_units != 39)
        return false;
    if (dim != 576 || heads != 64)
        return false;
    if (width <= 0 || (width & 127) != 0 || kvrows <= 0)
        return false;
    if (!(width <= 1024 || int64_t(kvrows) > 2LL * width))
        return false;
    if (q == nullptr || (reinterpret_cast<uintptr_t>(q) & 127u) != 0)
        return false;
    return (static_cast<uint64_t>(stride_q_s_q) & 127u) == 0;
}

// Round to nearest even and saturate finite overflow. The actlize pair
// converter packs adjacent P8 or FP8 output elements into one 16-bit value.
__device__ __forceinline__ uint16_t pack_e4m3_pair(float2 value) {
    cutlass::Array<float, 2> input;
    input[0] = value.x;
    input[1] = value.y;
    const auto packed = cutlass::NumericArrayConverter<cutlass::float_e4m3_t, float, 2>{}(input);
    uint16_t result;
    static_assert(sizeof(packed) == sizeof(result));
    memcpy(&result, &packed, sizeof(result));
    return result;
}

// Preserve the SDK's scalar packing for BF16 Q/KV compatibility inputs;
// changing this sequence also changes code generation in decode kernels.
__device__ __forceinline__ uint16_t pack_e4m3_pair(__ppu_bfloat162_raw value) {
    return __hg_fp8x2_e4m3(__ppu_bfloat162(value)).__x;
}

// Convert one aligned BF16 Q vector directly into the shared E4M3 tile.
// Use the same scalar-pair rounding as the compatibility prefill kernel.
__device__ __forceinline__ cute::uint128_t load_bf16_as_fp8_16(const void *source) {
    const auto *vectors = static_cast<const cute::uint128_t *>(source);
    const cute::uint128_t low = vectors[0], high = vectors[1];
    cute::uint128_t packed;
    auto *pairs = reinterpret_cast<__hg_fp8x2_storage_t *>(&packed);
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
        pairs[j] = pack_e4m3_pair(reinterpret_cast<const __ppu_bfloat162_raw *>(&low)[j]);
        pairs[j + 4] = pack_e4m3_pair(reinterpret_cast<const __ppu_bfloat162_raw *>(&high)[j]);
    }
    return packed;
}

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

// Shared by compact, resident-Q and warp-specialized V3.2 attention.
__device__ __forceinline__ float2 rotate(float2 x, float c, float s) {
    return {fmaf(x.x, c, -x.y * s), fmaf(x.x, s, x.y * c)};
}

__device__ __forceinline__ cute::uint128_t pack_v32_bf16_16(
    const cutlass::bfloat16_t* src, float inv_scale, const float* rope = nullptr, int first_pair = 0) {
    if (!rope && inv_scale == 1.f)
        return load_projected_q16(src);

    const auto* input = reinterpret_cast<const cute::uint128_t*>(src);
    const auto lo = input[0], hi = input[1];
    cute::uint128_t packed;
    auto* pairs = reinterpret_cast<uint16_t*>(&packed);
    CUTE_UNROLL
    for (int j = 0; j < 16; j += 2) {
        const auto* half = reinterpret_cast<const cutlass::bfloat16_t*>(j < 8 ? &lo : &hi);
        float2 x{float(half[j & 7]), float(half[(j & 7) + 1])};
        if (rope) {
            const int pair = first_pair + j / 2;
            x = rotate(x, rope[pair], rope[32 + pair]);
            x = {float(cutlass::bfloat16_t(x.x)), float(cutlass::bfloat16_t(x.y))};
        }
        pairs[j / 2] = flashmla::sparse_native_fp8::pack_e4m3_pair(
            make_float2(x.x * inv_scale, x.y * inv_scale));
    }
    return packed;
}

}  // namespace flashmla::sparse_native_fp8

namespace flashmla::sparse_native_fp8 {
// Flat APIs expose base-2 LSE. Paged APIs expose natural LSE as [B,H,S],
// with +inf for an empty row. Apply that contract at the final store.
__device__ __forceinline__ void store_lse(float *dst, int token, int head,
    int heads, int queries_per_request, float value) {
    if (queries_per_request) {
        const int request = token / queries_per_request;
        const int query = token % queries_per_request;
        dst[(static_cast<long>(request) * heads + head) * queries_per_request + query] =
            value == -INFINITY ? INFINITY : value * 0.6931471805599453f;
    } else {
        dst[static_cast<long>(token) * heads + head] = value;
    }
}
} // namespace flashmla::sparse_native_fp8

// Native FP8 standard CTA sparse attention shared by prefill, decode, and verify.
// QK, online softmax, and PV execute as CTA-synchronized stages.
// Full/compact head tiles, cached QK prefixes, and independent-query fallback
// share the QK/online-softmax/PV pipeline, including dual-KV variants.

extern "C" {
__device__ unsigned ppu_mat_trans_b8(unsigned) __asm("llvm.ppu.mat.trans.b8");
}

// Raw ldmatrix.swzl. Validated bit-exact against cute's PPU_TSM_LD_SWZL copy
// For CUBE_W = 64 e4m3: row_stride = 8*64/16 = 32,
// swzl_mode = 1; A is (lbo,sbo) = (1,32), B is (32,1).
#define PPU_LDM(v, tsm, LBO, SBO)                                                                  \
    asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 "                            \
                 "{%0, %1, %2, %3}, [%4], %5, %6, %7;"                                             \
        : "=r"((v)[0]), "=r"((v)[1]), "=r"((v)[2]), "=r"((v)[3])                                   \
        : "l"(tsm), "r"(LBO), "r"(SBO), "n"(1))
using namespace cute;
using E4M3 = cutlass::float_e4m3_t;

#define UNIF(x) ((int)__ppu_read_firstlane((unsigned)(x)))
namespace flashmla_fp8_std {
static constexpr int DV = 512;
static constexpr float NEG_INF = -1e30f;
static constexpr float P_SCALE = 448.f;
static constexpr float LOG2_P_SCALE = 8.807354922f;
using AtomS8 = decltype(composition(Swizzle<2, 4, 3>{}, Layout<Shape<_8, _64>, Stride<_64, _1>>{}));

// Logical row mapping of the E4M3 QK MMA accumulator. The same mapping
// applies to the compact, full-head and single-tile CTA schedules.
struct ScoreRows {
    CUTE_HOST_DEVICE static constexpr int score_row_offset(int e) {
        return ((e >> 1) & 1) * 8;
    }
};

// Keep the existing WI paired-byte layout for the standard PV loader.
struct StdPairedVLoad {
    __device__ __forceinline__ static int column(int value) {
        // Rotate bits [3:1] within each 16-column group. Bit 0 is preserved
        // so adjacent FP8 probabilities and packed BF16 output pairs stay together.
        return (value & ~14) | ((value & 6) << 1) | ((value & 8) >> 2);
    }

    template <int Half>
    __device__ __forceinline__ static void unpack(uint32_t *dst,
        const uint32_t (&lo)[4], const uint32_t (&hi)[4]) {
        static_assert(Half == 0 || Half == 1);
        // Separate even/odd bytes from the two transposed row blocks.
        dst[0] = __byte_perm(lo[2 * Half], lo[2 * Half + 1], 0x6420u);
        dst[1] = __byte_perm(hi[2 * Half], hi[2 * Half + 1], 0x6420u);
        dst[2] = __byte_perm(lo[2 * Half], lo[2 * Half + 1], 0x7531u);
        dst[3] = __byte_perm(hi[2 * Half], hi[2 * Half + 1], 0x7531u);
    }

    template <int KeyRows = 64, bool Raw = false>
    __device__ __forceinline__ static void load(uint32_t *first, uint32_t *second,
        const E4M3 *base, int col, int k) {
        static_assert(KeyRows >= 64 && KeyRows % 64 == 0);
        // Key rows use 8x64-byte swizzled atoms. Addresses are in
        // 16-byte units; the two loads cover K32 x N32, shared by two N16
        // fragments. col is a warp-uniform multiple of 32.
        const int address = UNIF(int(reinterpret_cast<uintptr_t>(base) / 16) +
            (col / 64) * KeyRows * 4 + (col % 64) / 16 + k * 128);
        uint32_t lo[4], hi[4];
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans "
                     "{%0,%1,%2,%3}, [%4], %5,%6,%7;"
            : "=r"(lo[0]), "=r"(lo[1]), "=r"(lo[2]), "=r"(lo[3])
            : "l"(address), "r"(1), "r"(32), "n"(1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans "
                     "{%0,%1,%2,%3}, [%4], %5,%6,%7;"
            : "=r"(hi[0]), "=r"(hi[1]), "=r"(hi[2]), "=r"(hi[3])
            : "l"(address + 64), "r"(1), "r"(32), "n"(1));
        if constexpr (Raw) {
            CUTE_UNROLL
            for (int i = 0; i < 4; ++i) {
                first[i] = lo[i];
                second[i] = hi[i];
            }
        } else {
            unpack<0>(first, lo, hi);
            unpack<1>(second, lo, hi);
        }
    }

    template <class Tensor>
    __device__ __forceinline__ static void restore_output(Tensor &acc) {
        // Restore adjacent output pairs before the packed BF16 stores.
        CUTE_UNROLL
        for (int i = 0; i < size(acc); i += 8) {
            const float a = acc(i + 1), b = acc(i + 3);
            acc(i + 1) = acc(i + 4);
            acc(i + 4) = a;
            acc(i + 3) = acc(i + 6);
            acc(i + 6) = b;
        }
    }
};

// Shared arithmetic components for CTA attention. Callers retain their QK
// participation scopes and barrier boundaries; these affect PPU code scheduling.
// Q loading, gather, tile shape and epilogue remain compile-time kernel policies.
template <class Traits, int ScoreValues, class Scores>
__device__ __forceinline__ void accumulate_score_max(const Scores &acc_s, float (&mx)[2]) {
    CUTE_UNROLL
    for (int e = 0; e < ScoreValues; ++e) {
        int s = Traits::score_row_offset(e) ? 1 : 0;
        mx[s] = fmaxf(mx[s], acc_s(e)); // raw; scaled once in the combine
    }
}

template <class Traits, int BM, int ScoreValues, class Scores>
__device__ __forceinline__ void reduce_score_max(
    const Scores &acc_s, float *sPmax, int lane, int wn, int r0, int r1) {
    float mx[2] = {NEG_INF, NEG_INF};
    accumulate_score_max<Traits, ScoreValues>(acc_s, mx);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        mx[s] = fmaxf(mx[s], __shfl_xor_sync(0xffffffff, mx[s], 1));
        mx[s] = fmaxf(mx[s], __shfl_xor_sync(0xffffffff, mx[s], 2));
    }
    if ((lane & 3) == 0) {
        sPmax[wn * BM + r0] = mx[0];
        sPmax[wn * BM + r1] = mx[1];
    }
}

template <class Traits, int BM>
__device__ __forceinline__ float update_running_max(
    float *sPmax, float *sRunMax, float *sScale, int *sFlag, int tid, float qk_scale_log2,
    bool exact_peak = false) {
    float m = fmaxf(sPmax[tid], sPmax[BM + tid]);
    if constexpr (Traits::QKWarpN == 4)
        m = fmaxf(m, fmaxf(sPmax[2 * BM + tid], sPmax[3 * BM + tid]));
    m *= qk_scale_log2;
    float mprev = sRunMax[tid];
    // Quantise the running max to whole exp2 steps: the correction factor
    // becomes an exact power of two and, more importantly, stays at 1 for
    // most tiles, so the 64-multiply acc_o rescale is skipped.
    // Fused H8 uses the true peak in both compact and WI schedules so
    // rows with only one live key have an exactly representable P8 weight.
    float mnew = fmaxf(mprev, exact_peak ? m : ceilf(m));
    sRunMax[tid] = mnew;
    float sc = (mprev == NEG_INF) ? 1.f : exp2f(mprev - mnew);
    sScale[tid] = sc;
    if (sc != 1.f)
        *sFlag = 1;
    // Fused prefill publishes the actual peak, before the exp2 rounding above.
    return m;
}

// Shared weight formula for the sparse softmax. The centered variant subtracts
// the running max before scaling so large logits do not saturate; the default
// keeps the legacy fused-multiply-add form for existing callers.
template <bool CenterBeforeScaling>
__device__ __forceinline__ float probability_weight(float score, float qk_scale_log2, float mx) {
    if constexpr (CenterBeforeScaling) {
        // Use the same rounded product as update_running_max.
        // Center before applying the P8 scale to keep weights at or below 448.
        return P_SCALE * exp2f(__fmul_rn(score, qk_scale_log2) - mx);
    } else {
        return exp2f(fmaf(score, qk_scale_log2, LOG2_P_SCALE - mx));
    }
}

template <class Traits, int ScoreValues, bool CenterBeforeScaling = false, class Scores, class StorePair>
__device__ __forceinline__ void quantize_probability(const Scores &acc_s, float (&sm)[2],
    float mx0, float mx1, float qk_scale_log2, StorePair store_pair) {
    // Shared exp2, FP8 packing and local denominator accumulation. Callers
    // retain their warp-reduction order and shared-memory lifetime boundaries.
    CUTE_UNROLL
    for (int e = 0; e < ScoreValues; e += 2) {
        int s = Traits::score_row_offset(e) ? 1 : 0;
        float mxs = s ? mx1 : mx0;
        const float v0 = probability_weight<CenterBeforeScaling>(acc_s(e), qk_scale_log2, mxs);
        const float v1 = probability_weight<CenterBeforeScaling>(acc_s(e + 1), qk_scale_log2, mxs);
        sm[s] += v0 + v1; // sums already carry P_SCALE
        const __hg_fp8x2_storage_t packed =
            flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v0, v1));
        store_pair(e, packed);
    }
}

template <class Traits, int BM, int ScoreValues, bool PairedV = false, bool WidePStore = PairedV,
    bool PrivateDenominator = false, bool CenterBeforeScaling = false,
    class Scores, class QKSlice, class PMatrix>
__device__ __forceinline__ void quantize_probability(Scores &acc_s, const QKSlice &tqk, PMatrix &sPt,
    float *sPsum, int lane, int wn, int r0, int r1, float mx0, float mx1, float qk_scale_log2,
    float *tile_partial = nullptr) {
    float sm[2] = {0.f, 0.f};
    Tensor cP = tqk.partition_C(sPt);
    uint16_t low_pair[2];
    auto store_pair = [&](int e, uint16_t packed) {
        if constexpr (WidePStore) {
            static_assert(BM == 64 && Traits::QKWarpN == 2 &&
                          (Traits::BN == 64 || Traits::BN == 128));
            const auto coordinates = tqk.partition_C(
                make_identity_tensor(Shape<Int<BM>, Int<Traits::BN>>{}));
            const int row_slot = (e >> 1) & 1;
            if ((e & 4) == 0) {
                low_pair[row_slot] = packed;
            } else {
                // The paired layout maps logical columns c and c+8 to
                // adjacent FP8 pairs belonging to this same thread.
                const auto origin = coordinates(0);
                const int first_col = StdPairedVLoad::column(int(get<1>(origin)));
                const int base = int(sPt.layout()(int(get<0>(origin)), first_col));
                // Within a 64-column slab the odd N fragment toggles
                // physical bit 5. Adjacent 8-row blocks are 512B apart.
                const int n = e / 8;
                const int offset = (base ^ ((n & 1) * 32)) +
                                   row_slot * 512 + (n / 2) * (BM * 64);
                const uint32_t word = uint32_t(low_pair[row_slot]) | (uint32_t(packed) << 16);
                *reinterpret_cast<uint32_t *>(&sPt(0, 0) + offset) = word;
            }
        } else if constexpr (PairedV) {
            const auto coordinates = tqk.partition_C(make_identity_tensor(Shape<Int<BM>, _64>{}));
            *reinterpret_cast<__hg_fp8x2_storage_t *>(&sPt(int(get<0>(coordinates(e))),
                StdPairedVLoad::column(int(get<1>(coordinates(e)))))) = packed;
        } else {
            // Adjacent probabilities share a 16-byte swizzle granule.
            *reinterpret_cast<__hg_fp8x2_storage_t *>(&cP(e)) = packed;
        }
    };
    quantize_probability<Traits, ScoreValues, CenterBeforeScaling>(
        acc_s, sm, mx0, mx1, qk_scale_log2, store_pair);
    if constexpr (PrivateDenominator) {
        tile_partial[0] = sm[0];
        tile_partial[1] = sm[1];
    } else {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            sm[s] += __shfl_xor_sync(0xffffffff, sm[s], 1);
            sm[s] += __shfl_xor_sync(0xffffffff, sm[s], 2);
        }
        if ((lane & 3) == 0) {
            sPsum[wn * BM + r0] = sm[0];
            sPsum[wn * BM + r1] = sm[1];
        }
    }
}

template <class Traits, int Heads, class Output>
__device__ __forceinline__ void rescale_output(Output &acc_o, const float *sScale, int mi) {
    float os[Heads / 8];
#pragma unroll
    for (int j = 0; j < Heads / 8; ++j)
        os[j] = sScale[j * 8 + mi];
    CUTE_UNROLL
    for (int e = 0; e < size(acc_o); ++e) {
        // The H48 fragment has three M tiles per N tile, not four.
        const int group = Heads == 48 ? 2 * ((e >> 3) % 3) + ((e >> 1) & 1) : Traits::output_row(e) >> 3;
        acc_o(e) *= os[group];
    }
}

template <class Traits, int BM, bool SingleTile>
__device__ __forceinline__ void update_running_sum(
    const float *sPsum, float *sRunSum, const float *sScale, int tid) {
    float tile_sum = sPsum[tid] + sPsum[BM + tid];
    if constexpr (Traits::QKWarpN == 4)
        tile_sum = tile_sum + sPsum[2 * BM + tid] + sPsum[3 * BM + tid];
    sRunSum[tid] = SingleTile ? tile_sum : sRunSum[tid] * sScale[tid] + tile_sum;
}

template <class Traits, int BM, int BN, bool PairedV = false, class PVSlice, class PFragment, class PVMma, class Output>
__device__ __forceinline__ void accumulate_pv(const PVSlice &tpv, PFragment &rP, PVMma &mpv, Output &acc_o,
    E4M3 *pK, int ptsm0, int voff, int stage_offset = 0) {
    constexpr int NTHR = Traits::Threads, NK_PV = BN / 32;
    const int qk_lbo_a = 1, qk_sbo_a = 32;
    Tensor rV = tpv.partition_fragment_B(
        make_tensor(make_smem_ptr(pK), Layout<Shape<Int<DV>, Int<BN>>, Stride<_1, Int<DV>>>{}));
    CUTE_UNROLL
    for (int k = 0; k < NK_PV; ++k) {
        if constexpr (PairedV) {
            static_assert(BM == 64 && BN == 64 && NTHR == 256);
            const int warp = UNIF(int(threadIdx.x) / 32);
            CUTE_UNROLL
            for (int n = 0; n < DV / (NTHR / 2); n += 2)
                StdPairedVLoad::load<BN>(reinterpret_cast<uint32_t *>(&rV(0, n, k)),
                    reinterpret_cast<uint32_t *>(&rV(0, n + 1, k)), pK + stage_offset,
                    warp * 32 + (n / 2) * NTHR, k);
        } else {
            CUTE_UNROLL
            for (int n = 0; n < DV / (NTHR / 2); ++n) {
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
        }
        CUTE_UNROLL
        for (int m2 = 0; m2 < BM / 16; ++m2)
            PPU_LDM((uint32_t *)&rP(0, m2, k), ptsm0 + (k >> 1) * (BM * 4) + m2 * 64 + (k & 1) * 2,
                qk_lbo_a, qk_sbo_a);
        __ppu_sched_bound();
        cute::gemm(mpv, rP(_, _, k), rV(_, _, k), acc_o);
    }
}

template <class Gather>
__device__ __forceinline__ void prime_kv_pipeline(Gather &&gather) {
    gather(0);
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
    __syncthreads();
}

template <class Gather>
__device__ __forceinline__ void prefetch_next_kv(Gather &&gather, int tile, int tiles) {
    if (tile + 1 < tiles) {
        gather(tile + 1);
        cute::cp_async_fence();
    }
}

__device__ __forceinline__ void wait_next_kv(int tile, int tiles) {
    if (tile + 1 < tiles) {
        cute::cp_async_wait<0>(); // Next KV stage has landed.
        __syncthreads();         // Current PV readers released the other stage.
    }
}

template <int BlockM, int DenseThreads, int BlockN = 64, bool PairedV = false, bool WideScan = false>
struct Fp8SparsePrefillTraits : ScoreRows {
    static constexpr int BN = BlockN;
    static_assert(BlockM == 16 || BlockM == 64, "unsupported head tile");
    static constexpr bool Compact = BlockM == 16;
    static constexpr int Threads = Compact ? 256 : DenseThreads;
    static constexpr int QKWarpN = Compact ? 4 : (DenseThreads == 256 ? 2 : 4);
    static constexpr int QKThreads = (BlockM / 16) * QKWarpN * 32;
    static constexpr int MaxTopk = BlockN == 128 && !WideScan ? 128 : 2176;
    using MmaQK = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<Int<BlockM / 16>, Int<QKWarpN>, _1>>,
        Tile<Int<BlockM>, Int<16 * QKWarpN>, _32>>;
    using MmaPV = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_1, Int<Threads / 32>, _1>>,
        Tile<_16, std::conditional_t<PairedV,
            Layout<Shape<_16, Int<Threads / 32>, _2>, Stride<_1, _32, _16>>,
            Int<Threads / 2>>, _32>>;
    using LayoutP = decltype(tile_to_shape(AtomS8{}, Shape<Int<BlockM>, Int<BN>>{}));

    CUTE_HOST_DEVICE static constexpr int output_row(int e) {
        return (Compact ? 0 : ((e >> 3) & 3) * 16) + ((e >> 1) & 1) * 8;
    }
};

// Isolated N128 QK geometry: two M warps, four N warps, with two
// M fragments and two N fragments per warp. PV and shared layouts are inherited.
struct ResidentQKReuseTraits : Fp8SparsePrefillTraits<64, 256, 128, true, true> {
    static constexpr int QKWarpN = 4;
    static constexpr int QKThreads = 256;
    using MmaQK = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_2, _4, _1>>, Tile<_32, _64, _32>>;
    CUTE_HOST_DEVICE static constexpr int row_from_partial_slot(int slot) {
        return ((slot >> 2) & 7) + (slot & 1) * 8 + ((slot >> 5) & 1) * 16 + ((slot >> 1) & 1) * 32;
    }
    CUTE_HOST_DEVICE static constexpr int score_row_group(int e) {
        return ((e >> 1) & 1) + ((e >> 3) & 1) * 2;
    }
};

// Each four-lane subgroup initially owns four rows per lane. Distribute
// the pair reductions in the first butterfly, then route one final row per lane.
// The lower-numbered lane supplies the first operand, matching the canonical tree.
template <bool Maximum>
__device__ __forceinline__ float reduce_four_rows_to_owners(const float (&values)[4], int lane) {
    auto combine = [](float a, float b) {
        if constexpr (Maximum) return fmaxf(a, b);
        else return a + b;
    };
    const bool odd = (lane & 1) != 0, upper = (lane & 2) != 0;
    float halves[2];
    CUTE_UNROLL
    for (int i = 0; i < 2; ++i) {
        const float mine = odd ? values[2 * i + 1] : values[2 * i];
        const float outgoing = odd ? values[2 * i] : values[2 * i + 1];
        const float peer = __shfl_xor_sync(0xffffffff, outgoing, 1);
        halves[i] = odd ? combine(peer, mine) : combine(mine, peer);
    }
    const float mine = upper ? halves[1] : halves[0];
    const float outgoing = upper ? halves[0] : halves[1];
    const float peer = __shfl_xor_sync(0xffffffff, outgoing, 2);
    return upper ? combine(peer, mine) : combine(mine, peer);
}

template <class Traits, int BM, int ScoreValues, int MFragments = 2, class Scores>
__device__ __forceinline__ float reduce_score_max_four_rows(
    const Scores &scores, float *maxima, int lane, int wn, int row0) {
    float mx[4] = {NEG_INF, NEG_INF, NEG_INF, NEG_INF};
    CUTE_UNROLL
    for (int i = 0; i < ScoreValues * MFragments / 2; ++i) {
        const int e = MFragments == 2 ? i : (i / 8) * 16 + i % 8;
        const int s = Traits::score_row_group(e);
        mx[s] = fmaxf(mx[s], scores(e));
    }
    const float local_max = reduce_four_rows_to_owners<true>(mx, lane);
    if (wn != 0) {
        const int slot = (row0 / 16) * 32 + lane;
        maxima[wn * BM + slot] = local_max;
    }
    return local_max;
}

template <class Traits, int BM, int ScoreValues, bool CenterBeforeScaling = false,
    bool MidpointVLoad = false, int MFragments = 2,
    class Scores, class QKSlice, class PMatrix, class MidpointHook>
__device__ __forceinline__ float quantize_probability_four_rows(const Scores &scores,
    const QKSlice &tqk, PMatrix &probability, float *sums, const float *running_max,
    int lane, int wn, int row0, float qk_scale_log2, MidpointHook &&midpoint_vload) {
    static_assert(!MidpointVLoad || (ScoreValues == 32 && MFragments == 2),
        "midpoint V load expects two 64-column key fragments");
    float mx[4], sm[4] = {0.f, 0.f, 0.f, 0.f};
    uint16_t low_pair[4];
    CUTE_UNROLL
    for (int s = 0; s < 2 * MFragments; ++s) {
        mx[s] = running_max[row0 + (s & 1) * 8 + (s >> 1) * 32];
    }
    const auto coordinates = tqk.partition_C(
        make_identity_tensor(Shape<Int<BM>, Int<Traits::BN>>{}));
    const auto origin = coordinates(0);
    const int first_col = StdPairedVLoad::column(int(get<1>(origin)));
    const int base = int(probability.layout()(row0, first_col));
    CUTE_UNROLL
    for (int i = 0; i < ScoreValues * MFragments / 2; i += 2) {
        const int e = MFragments == 2 ? i : (i / 8) * 16 + i % 8;
        if constexpr (MidpointVLoad) {
            if (e == ScoreValues / 2)
                midpoint_vload();
        }
        const int s = Traits::score_row_group(e);
        const float v0 = probability_weight<CenterBeforeScaling>(scores(e), qk_scale_log2, mx[s]);
        const float v1 = probability_weight<CenterBeforeScaling>(scores(e + 1), qk_scale_log2, mx[s]);
        sm[s] += v0 + v1;
        const auto packed = flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(v0, v1));
        if ((e & 4) == 0) {
            low_pair[s] = packed;
        } else {
            // Extra head fragments occupy 8- and 32-row strides. The second
            // key fragment starts in the next 64-column swizzle slab.
            const int offset = base + (s & 1) * 512 + (s >> 1) * 2048 + (e / 16) * BM * 64;
            *reinterpret_cast<uint32_t *>(&probability(0, 0) + offset) =
                uint32_t(low_pair[s]) | (uint32_t(packed) << 16);
        }
    }
    const float sum = reduce_four_rows_to_owners<false>(sm, lane);
    if (wn != 0) {
        // Lanes enumerate the packed slots in shared-memory order. The
        // first pair of warps already holds its partial for the row owner.
        const int slot = (row0 / 16) * 32 + lane;
        sums[wn * BM + slot] = sum;
    }
    return sum;
}

// An ordinary integral tile width selects immediate V unpack. The N128 tag
// keeps the same logical tile shape and selects the deferred register schedule.
enum class WideScanTile : int { DeferredVUnpack = 128, DeferredVUnpackResidentQ };

template <auto Tile>
struct KeyTilePolicy {
    static constexpr int Width = static_cast<int>(Tile);
    static constexpr bool DeferredV = false;
    static constexpr bool ResidentQ = false;
};

template <WideScanTile Tile>
struct KeyTilePolicy<Tile> {
    static constexpr int Width = 128;
    static constexpr bool DeferredV = true;
    static constexpr bool ResidentQ = Tile == WideScanTile::DeferredVUnpackResidentQ;
};

// Choose Q staging once per CTA. The resident scan and its tail share one
// instance for projected BF16, aligned AIU and ordinary E4M3 loads.
enum class WideQ { E4M3, Aiu, Bf16 };

template <int BM, int DQK, bool TRUSTED_FULL_TOPK,
    int DenseThreads = 512,
    int Prefix = 0, bool GuardRequests = false, int LogicalHeads = BM,
    auto KeyTile = 64, bool Dual = false, int GatherLanes = 8,
    bool SharedRequests = false, bool GuardGatherReuse = false,
    bool QBF16 = false, class Input = const void *, class Policy = void>
__global__ __launch_bounds__(Fp8SparsePrefillTraits<BM, DenseThreads, KeyTilePolicy<KeyTile>::Width>::Threads,
    2) void flash_fwd_sparse_fp8_std_kernel(Input gQRaw,
    const E4M3 *__restrict__ gKV, const int *__restrict__ gIdx, cutlass::bfloat16_t *__restrict__ gO,
    float qk_scale_log2, int n_tiles, int s_kv, float out_scale, int h_q, float *__restrict__ gMaxLogits, float *__restrict__ gLse,
    const float *__restrict__ gAttnSink, const int *__restrict__ gTopkLength,
    const int *request_errors, int lse_queries = 0, const E4M3 *extra_kv = nullptr,
    const int *extra_ids = nullptr, const int *extra_lengths = nullptr,
    int primary_width = 0, int primary_rows = 0, int request_queries = 1,
    int gather_cache_rows = 0, WideQ wide_q = WideQ::E4M3) {
    constexpr int BlockN = KeyTilePolicy<KeyTile>::Width;
    constexpr bool DeferredVUnpack = KeyTilePolicy<KeyTile>::DeferredV;
    constexpr bool ResidentQ = KeyTilePolicy<KeyTile>::ResidentQ;
    constexpr bool WideScan = BM == 64 && DQK == 576 && DenseThreads == 256 &&
        BlockN == 128 && Prefix == 0 && GatherLanes == 4 && !Dual &&
        !GuardRequests && (LogicalHeads == 64 || (ResidentQ && LogicalHeads == 48)) &&
        !SharedRequests && !GuardGatherReuse;
    constexpr bool Fused = !std::is_void_v<Policy>;
    constexpr bool ScanFusedTiles = Fused && WideScan && ResidentQ && !TRUSTED_FULL_TOPK;
    constexpr bool ResidentFp8 = WideScan && ResidentQ && DeferredVUnpack && !QBF16 &&
        !TRUSTED_FULL_TOPK;
    static_assert(!DeferredVUnpack || WideScan);
    static_assert(!Fused || (WideScan && ResidentQ),
        "fused policy needs the wide resident-Q schedule");
    [[maybe_unused]] const auto &fp = gQRaw;
    constexpr bool PrivateDenominator = WideScan && !DeferredVUnpack;
    constexpr bool UsePairedV = (BM == 64 && DQK == 576 && DenseThreads == 256 &&
        BlockN == 64 && Prefix == 12 && GatherLanes == 4 && !Dual && !QBF16) || WideScan;
    // Adaptive paired-PV and async startup use the owning thread's private sum.
    constexpr bool UseAdaptivePairedV = BM == 64 && DQK == 576 && DenseThreads == 256 &&
        BlockN == 64 && Prefix == 8 && GatherLanes == 0 && !Dual && !QBF16 &&
        !GuardRequests && LogicalHeads == 64 && !SharedRequests && !GuardGatherReuse;
    constexpr bool PairedPV = UsePairedV || UseAdaptivePairedV;
    using Traits = std::conditional_t<ResidentQ, ResidentQKReuseTraits,
        Fp8SparsePrefillTraits<BM, DenseThreads, BlockN, PairedPV, WideScan>>;
    constexpr int BN = BlockN;
    constexpr bool SingleTile = BlockN == 128 && !WideScan;
    constexpr bool COMPACT = Traits::Compact;
    constexpr bool WideH48 = WideScan && LogicalHeads == 48;
    constexpr bool SkipDeadHeads = Fused && WideH48;
    static_assert(LogicalHeads == BM || (BM == 16 && LogicalHeads == 8) || WideH48,
        "supported partial head tile");
    constexpr int NTHR = Traits::Threads, QK_THREADS = Traits::QKThreads;
    using MmaQK = typename Traits::MmaQK;
    using MmaPV = typename Traits::MmaPV;
    using LayoutP8 = typename Traits::LayoutP;
    static_assert(DQK == 512 || DQK == 576, "supported q8 sparse head dims are 512 and 576");
    static constexpr int NK_QK = DQK / 32;
    static constexpr int NFrag = (BN / 16) / Traits::QKWarpN;
    static constexpr int ScoreValues = (ResidentQ ? 16 : 8) * NFrag;
    static constexpr int QTILE = BM * DQK, KTILE = BN * DQK;
    using LayoutQ8 = decltype(tile_to_shape(AtomS8{}, Shape<Int<BM>, Int<DQK>>{}));
    using LayoutK8 = decltype(tile_to_shape(AtomS8{}, Shape<Int<BN>, Int<DQK>>{}));

    extern __shared__ char smem[];
    E4M3 *pQ = reinterpret_cast<E4M3 *>(smem);
    E4M3 *pK = pQ + QTILE; // Two alternating swizzled KV stages.
    E4M3 *pP = pK + ((SingleTile || WideScan) ? 1 : 2) * KTILE;
    int *sIdx = reinterpret_cast<int *>(pP + BM * BN);
    float *sf = reinterpret_cast<float *>(sIdx + Traits::MaxTopk);
    float *sPmax = sf, *sPsum = sf + 4 * BM, *sRunMax = sf + 8 * BM;
    float *sRunSum = sRunMax + BM, *sScale = sRunSum + BM;
    int *sFlag = reinterpret_cast<int *>(sScale + BM);

    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32;
    // Keep head groups adjacent to reuse KV, without the grid.y size limit.
    const int head_groups = COMPACT ? 1 : h_q / LogicalHeads;
    const int q_token = blockIdx.x / head_groups;
    const int head_group = blockIdx.x % head_groups;
    const int head_begin = head_group * LogicalHeads;

    if constexpr (GuardRequests) {
        if (bool(request_errors[q_token / request_queries]) == SharedRequests)
            return;
    }
    if constexpr (GuardGatherReuse) {
        static_assert(!Dual && (GatherLanes == 8 || GatherLanes == 16));
        // This agreement only selects gather width. Both kernels consume every
        // query's own indices, even when the sampled prefix agrees by chance.
        // The launcher supplies at least two queries per request. Keep the
        // choice per request so a batch may mix shared and independent histories.
        const int first_query = (q_token / lse_queries) * lse_queries;
        const int width = n_tiles * BN;
        const int first = !gTopkLength || gTopkLength[first_query] > 0
            ? gIdx[int64_t(first_query) * width] : -1;
        const int next = !gTopkLength || gTopkLength[first_query + 1] > 0
            ? gIdx[int64_t(first_query + 1) * width] : -1;
        const bool reused = (unsigned)first < (unsigned)s_kv && first == next;
        if (reused != (GatherLanes == 8))
            return;
    }
    using Query = std::conditional_t<QBF16, cutlass::bfloat16_t, E4M3>;
    [[maybe_unused]] const Query *gQ = nullptr;
    [[maybe_unused]] const int extra_width = Dual ? n_tiles * BN - primary_width : 0;
    // A 64-wide tail keeps the real index-row width instead of the padded scan.
    const int index_width = ResidentFp8 ? primary_width : n_tiles * BN;
    gIdx += (long)q_token * (Dual ? primary_width : index_width);
    if constexpr (Dual) extra_ids += (long)q_token * extra_width;
    if constexpr (!Fused) {
        const int64_t first_row = int64_t(q_token) * h_q + head_begin;
        gQ = static_cast<const Query *>(gQRaw) + first_row * DQK;
        gO += first_row * DV;
        if (gMaxLogits)
            gMaxLogits += first_row;
    }

    if (gAttnSink)
        gAttnSink += head_begin;
    int main_length = 0, secondary_length = 0;
    int topk_length;
    if constexpr (Dual) {
        main_length = gTopkLength ? max(0, min(primary_width, gTopkLength[q_token])) : primary_width;
        secondary_length = extra_lengths ? max(0, min(extra_width, extra_lengths[q_token])) : extra_width;
        topk_length = secondary_length > 0 ? primary_width + secondary_length : main_length;
    } else {
        topk_length = gTopkLength ? max(0, min(index_width, gTopkLength[q_token])) : index_width;
    }
    // Match the BF16 kernel's dynamic work bound. Keep one all-invalid tile for
    // length zero so output/auxiliary behavior remains identical to the old path.
    const int active_tiles = SingleTile ? 1 : (topk_length > 0 ? (topk_length + BN - 1) / BN : 1);
    const int wm = ResidentQ ? wp % 2 : wp % (BM / 16);
    const int wn = ResidentQ ? wp / 2 : (wp / (BM / 16)) % Traits::QKWarpN, mi = lane / 4;
    const int r0 = wm * 16 + mi, r1 = r0 + 8;

    Tensor sQt = make_tensor(make_smem_ptr(pQ), LayoutQ8{});
    Tensor sKt0 = make_tensor(make_smem_ptr(pK), LayoutK8{});
    Tensor sPt = make_tensor(make_smem_ptr(pP), LayoutP8{});

    MmaQK mqk;
    auto tqk = mqk.get_slice(tid % QK_THREADS);
    MmaPV mpv;
    auto tpv = mpv.get_slice(tid);
    constexpr int OutputHeads = SkipDeadHeads ? LogicalHeads : BM;
    Tensor gOt = make_tensor(make_gmem_ptr(gO), Shape<Int<OutputHeads>, Int<DV>>{}, GenRowMajor{});
    Tensor acc_o = tpv.partition_fragment_C(gOt);
    static_assert(!SkipDeadHeads || size(acc_o) == 96);
    clear(acc_o);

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

    Tensor rQ = tqk.partition_fragment_A(sQt);
    Tensor rK = tqk.partition_fragment_B(sKt0);
    Tensor rP = tpv.partition_fragment_A(sPt);

    auto stage_q = [&](const Query *src) {
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        if constexpr (ResidentFp8 && !WideH48) {
            static_assert(NTHR == 256);
            const auto *qsrc = reinterpret_cast<const uint8_t *>(src);
            const bool aiu_ok = wide_q == WideQ::Aiu &&
                ((reinterpret_cast<uintptr_t>(qsrc) | reinterpret_cast<uintptr_t>(pQ)) & 127u) == 0;
            if (aiu_ok) {
                // Contiguous 64x576 E4M3 Q, each warp fills one 64x64 AtomS8 cube.
                // Warp 0 also fills the ninth cube.
                AiuDesc desc;
                desc.init(qsrc, 64, 576, 576);
                using QCopy = cute::PPU0015_AIU_LOAD<Int<64 * 64 * 8>, uint8_t, false, 64, 64>;
                QCopy::copy(pQ + wp * 64 * 64, qsrc, desc, wp * 64, 0);
                if (wp == 0)
                    QCopy::copy(pQ + 8 * 64 * 64, qsrc, desc, 8 * 64, 0);
                return;
            }
        }
#endif
        constexpr int StagedHeads = SkipDeadHeads ? LogicalHeads : BM;
        Tensor gQt = make_tensor(make_gmem_ptr(src), Shape<Int<StagedHeads>, Int<DQK>>{}, GenRowMajor{});
        for (int i = tid; i < StagedHeads * (DQK / 16); i += NTHR) {
            int r = i / (DQK / 16), g = i % (DQK / 16);
            if constexpr (PairedPV && !QBF16) {
                static_assert((LogicalHeads == BM || WideH48) && !Dual);
                auto& dst = *reinterpret_cast<cute::uint128_t *>(&sQt(r, g * 16));
                if constexpr (WideH48 && !SkipDeadHeads) {
                    const bool valid = r < LogicalHeads;
                    cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                        *reinterpret_cast<const cute::uint128_t *>(&gQt(valid ? r : 0, g * 16)), dst, valid);
                } else {
                    // Q and full-width indices share one committed startup group.
                    cute::PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                        *reinterpret_cast<const cute::uint128_t *>(&gQt(r, g * 16)), dst);
                }
            } else {
                cute::uint128_t packed{};
                if (r < LogicalHeads) {
                    if constexpr (QBF16)
                        packed = flashmla::sparse_native_fp8::load_bf16_as_fp8_16(&gQt(r, g * 16));
                    else
                        packed = *reinterpret_cast<const cute::uint128_t *>(&gQt(r, g * 16));
                }
                *reinterpret_cast<cute::uint128_t *>(&sQt(r, g * 16)) = packed;
            }
        }
    };
    // Stage Q once, retain a short fragment prefix, and stream the remainder
    // through the QK loop to keep register use within two CTAs per CU.
    if constexpr (Fused) {
        static_assert(!QBF16 && PairedPV);
        if (fp.qbf) {
            Policy::prepare_q(fp, q_token, head_group, sQt, tid);
        } else {
            // E4M3 Q reuses the paired cp.async staging loop.
            stage_q(static_cast<const Query *>(fp.q) +
                int64_t(q_token) * fp.stride_q_s_q + int64_t(head_begin) * DQK);
        }
    } else if constexpr (ResidentFp8) {
        if (wide_q == WideQ::Bf16) {
            const auto *src = static_cast<const cutlass::bfloat16_t *>(gQRaw) +
                (int64_t(q_token) * h_q + head_begin) * DQK;
            for (int i = tid; i < BM * (DQK / 16); i += NTHR) {
                const int row = i / (DQK / 16), col = i % (DQK / 16) * 16;
                *reinterpret_cast<cute::uint128_t *>(&sQt(row, col)) = row < LogicalHeads
                    ? flashmla::sparse_native_fp8::load_projected_q16(src + row * DQK + col)
                    : cute::uint128_t{};
            }
        } else {
            stage_q(gQ);
        }
    } else {
        stage_q(gQ);
    }
    if (tid < BM) {
        sRunMax[tid] = NEG_INF;
        sRunSum[tid] = 0.f;
    }
    // The per-tile index load was a *dependent* gmem round-trip: the token id had
    // to arrive before any cp.async address could be formed, so nothing hid it.
    // Hoist only the prefix whose tiles can contain a valid index into smem once.
    if constexpr (PairedPV) {
        auto stage_scalar_indices = [&] {
            for (int i = tid; i < active_tiles * BN; i += NTHR) {
                if constexpr (TRUSTED_FULL_TOPK) {
                    // The final partial tile uses slot bounds rather than index validity.
                    sIdx[i] = i < topk_length ? gIdx[i] : (COMPACT ? -1 : 0);
                } else {
                    sIdx[i] = i < topk_length ? gIdx[i] : -1;
                }
            }
        };
        // Length masks and shifted int32 views keep their existing scalar path.
        // The padded tail must be filled with -1 rather than read past the row.
        const bool vector_indices = index_width == n_tiles * BN && !gTopkLength &&
            (reinterpret_cast<uintptr_t>(gIdx) & 15u) == 0;
        if (vector_indices) {
            for (int i = tid * 4; i < active_tiles * BN; i += NTHR * 4)
                cute::PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                    *reinterpret_cast<const cute::uint128_t *>(gIdx + i),
                    *reinterpret_cast<cute::uint128_t *>(sIdx + i));
        } else {
            stage_scalar_indices();
        }
        // Retire the whole startup group before any Q/index reader or KV group.
        cute::cp_async_fence();
        cute::cp_async_wait<0>();
    } else {
        for (int i = tid; i < active_tiles * BN; i += NTHR) {
            if constexpr (Dual) {
                int token = -1;
                if (i < primary_width) {
                    if (i < main_length) {
                        const int value = gIdx[i];
                        if ((unsigned)value < (unsigned)primary_rows) token = value;
                    }
                } else if (i - primary_width < secondary_length) {
                    const int value = extra_ids[i - primary_width];
                    if ((unsigned)value < (unsigned)(s_kv - primary_rows)) token = value + primary_rows;
                }
                sIdx[i] = token;
            } else if constexpr (TRUSTED_FULL_TOPK) {
                // The final partial tile uses slot bounds rather than index validity.
                sIdx[i] = i < topk_length ? gIdx[i] : (COMPACT ? -1 : 0);
            } else {
                sIdx[i] = i < topk_length ? gIdx[i] : -1;
            }
        }
    }
    __syncthreads();

    unsigned live_tiles = 0, full_tiles = 0;
    if constexpr (ScanFusedTiles) {
        constexpr int MaxTiles = Traits::MaxTopk / BN;
        static_assert(BN == 4 * 32 && Traits::MaxTopk == 2176 && MaxTiles <= 32);
        static_assert((1 + MaxTiles) * sizeof(int) <= 256); // existing wide-scan scratch tail
        int *tile_state = sFlag + 1;
        // Each warp classifies one N128 tile per pass, including padded slots.
        for (int t = wp; t < active_tiles; t += NTHR / 32) {
            const int4 ids = reinterpret_cast<const int4 *>(sIdx + t * BN)[lane];
            const bool a = unsigned(ids.x) < unsigned(s_kv), b = unsigned(ids.y) < unsigned(s_kv);
            const bool c = unsigned(ids.z) < unsigned(s_kv), d = unsigned(ids.w) < unsigned(s_kv);
            const bool any_valid = __any_sync(0xffffffffu, a || b || c || d);
            const bool all_valid = __all_sync(0xffffffffu, a && b && c && d);
            if (lane == 0) tile_state[t] = all_valid ? 2 : int(any_valid);
        }
        __syncthreads();
        const int state = lane < active_tiles ? tile_state[lane] : 0;
        live_tiles = unsigned(UNIF(__ballot_sync(0xffffffffu, state != 0)));
        full_tiles = unsigned(UNIF(__ballot_sync(0xffffffffu, state == 2)));
        if (live_tiles == 0) live_tiles = 1u; // preserve the all-invalid tile-0 path
    }

    bool wide_gather = false;
    if constexpr (GatherLanes == 0) {
        static_assert(BM == 64 && NTHR == 256 && BN == 64 && !Dual);
        // With cheap cache hits, eight lanes' extra row pass can outweigh wider transactions.
        if (wp == 0) {
            const int slot = lane * max(0, topk_length - 1) / 31;
            const int token = topk_length > 0 ? sIdx[slot] : -1;
            bool repeated = false;
            if (q_token > 0) {
                const int previous_length = gTopkLength
                    ? max(0, min(n_tiles * BN, gTopkLength[q_token - 1])) : n_tiles * BN;
                repeated = slot < previous_length && token == gIdx[slot - n_tiles * BN];
            }
            // Sample agreement favors KV reuse; each query still loads its own complete index list.
            const bool shared_history = __all_sync(0xffffffff, repeated);
            bool scattered_indices = false;
            // Shared histories choose four lanes without paying for the span reduction.
            if (!shared_history && gather_cache_rows > 0) {
                const bool valid = (unsigned)token < (unsigned)s_kv;
                int low = valid ? token : s_kv, high = valid ? token : 0;
                CUTE_UNROLL
                for (int offset = 16; offset > 0; offset >>= 1) {
                    low = min(low, __shfl_xor_sync(0xffffffff, low, offset));
                    high = max(high, __shfl_xor_sync(0xffffffff, high, offset));
                }
                // Address span is a locality hint, not a working-set size or cache-miss guarantee.
                scattered_indices = high - low > gather_cache_rows;
            }
            if (lane == 0)
                *sFlag = scattered_indices;
        }
        __syncthreads();
        wide_gather = *sFlag;
    }

    auto gather_K = [&](auto lanes, int t) {
        constexpr int GATHER_LANES = decltype(lanes)::value;
        constexpr int GATHER_ROWS = NTHR / GATHER_LANES;
        constexpr int GATHER_REPEATS = BN / GATHER_ROWS;
        constexpr int GATHER_WIDTH = GATHER_LANES * 16;
        constexpr int KSEGS = (DQK + GATHER_WIDTH - 1) / GATHER_WIDTH;
        int grow = tid / GATHER_LANES;
        const int col0 = (tid % GATHER_LANES) * 16;
        if constexpr (PrivateDenominator || ResidentQ)
            grow = (lane / GATHER_LANES) * (NTHR / 32) + wp;
        int gather_offsets[GATHER_REPEATS];
        CUTE_UNROLL
        for (int r = 0; r < GATHER_REPEATS; ++r)
            gather_offsets[r] = (int)(reinterpret_cast<const uint8_t *>(
                &sKt0(grow + r * GATHER_ROWS, col0)) - reinterpret_cast<const uint8_t *>(pK));
        uint8_t *kdst = reinterpret_cast<uint8_t *>(pK + (WideScan ? 0 : (t & 1) * KTILE));
        if constexpr (Fused) {
            if (Policy::interleave_gather(fp)) {
                static_assert(ResidentFp8 && GATHER_REPEATS == 2 && KSEGS == 9);
                // Keep both row addresses live and alternate 64-byte segments.
                // An array loop changes register allocation on PPU.
                const int row0 = grow;
                const int row1 = grow + GATHER_ROWS;
                const int tok0 = sIdx[t * BN + row0];
                const int tok1 = sIdx[t * BN + row1];
                const bool ok0 = (unsigned)tok0 < (unsigned)s_kv;
                const bool ok1 = (unsigned)tok1 < (unsigned)s_kv;
                const uint8_t *src0 = reinterpret_cast<const uint8_t *>(gKV) +
                    (long)(ok0 ? tok0 : 0) * DQK + col0;
                const uint8_t *src1 = reinterpret_cast<const uint8_t *>(gKV) +
                    (long)(ok1 ? tok1 : 0) * DQK + col0;
                const int kdst0 = gather_offsets[0];
                const int kdst1 = gather_offsets[1];
                CUTE_UNROLL
                for (int j = 0; j < KSEGS; ++j) {
                    if (col0 + j * GATHER_WIDTH < DQK) {
                        cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                            *reinterpret_cast<const cute::uint128_t *>(src0 + j * GATHER_WIDTH),
                            *reinterpret_cast<cute::uint128_t *>(
                                kdst + kdst0 + j * GATHER_WIDTH * BN),
                            ok0);
                        cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                            *reinterpret_cast<const cute::uint128_t *>(src1 + j * GATHER_WIDTH),
                            *reinterpret_cast<cute::uint128_t *>(
                                kdst + kdst1 + j * GATHER_WIDTH * BN),
                            ok1);
                    }
                }
                return;
            }
        }
        CUTE_UNROLL
        for (int r = 0; r < GATHER_REPEATS; ++r) {
            const int row = grow + r * GATHER_ROWS;
            const int kdst0 = gather_offsets[r];
            const int tok = sIdx[t * BN + row];
            if constexpr (TRUSTED_FULL_TOPK) {
                const bool full_tile = (t + 1) * BN <= topk_length;
                if (full_tile) {
                    const uint8_t *src =
                        reinterpret_cast<const uint8_t *>(gKV) + (long)tok * DQK + col0;
                    CUTE_UNROLL
                    for (int j = 0; j < KSEGS; ++j)
                        if (col0 + j * GATHER_WIDTH < DQK)
                            cute::PPU_CP_ASYNC_CACHEREADONLY<cute::uint128_t>::copy(
                                *reinterpret_cast<const cute::uint128_t *>(src + j * GATHER_WIDTH),
                                *reinterpret_cast<cute::uint128_t *>(
                                    kdst + kdst0 + j * GATHER_WIDTH * BN));
                } else {
                    const bool ok = t * BN + row < topk_length;
                    const uint8_t *src =
                        reinterpret_cast<const uint8_t *>(gKV) + (long)(ok ? tok : 0) * DQK + col0;
                    CUTE_UNROLL
                    for (int j = 0; j < KSEGS; ++j)
                        if (col0 + j * GATHER_WIDTH < DQK)
                            cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                                *reinterpret_cast<const cute::uint128_t *>(src + j * GATHER_WIDTH),
                                *reinterpret_cast<cute::uint128_t *>(
                                    kdst + kdst0 + j * GATHER_WIDTH * BN),
                                ok);
                }
            } else {
                // one unsigned compare: every invalid encoding production uses
                // (-1, INT_MIN, s_kv, INT_MAX) maps to an unsigned value >= s_kv.
                const bool ok = (unsigned)tok < (unsigned)s_kv;
                const bool secondary = Dual && ok && tok >= primary_rows;
                const E4M3 *base = secondary ? extra_kv : gKV;
                const int row = ok ? tok - (secondary ? primary_rows : 0) : 0;
                const uint8_t *src = reinterpret_cast<const uint8_t *>(base) + (long)row * DQK + col0;
                CUTE_UNROLL
                for (int j = 0; j < KSEGS; ++j)
                    if (col0 + j * GATHER_WIDTH < DQK)
                        cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                            *reinterpret_cast<const cute::uint128_t *>(src + j * GATHER_WIDTH),
                            *reinterpret_cast<cute::uint128_t *>(kdst + kdst0 + j * GATHER_WIDTH * BN),
                            ok);
            }
        }
    };
    auto issue_K = [&](int t) {
        if constexpr (GatherLanes == 0) {
            if (wide_gather)
                gather_K(Int<8>{}, t);
            else
                gather_K(Int<4>{}, t);
        } else {
            gather_K(Int<GatherLanes>{}, t);
        }
    };
    // PV reads the same swizzled KV stage as QK for both head tiles.
    const int vrow = (lane & 3) * 4 + ((lane >> 2) & 3);
    const int vcol = wp * 16 + (lane >> 4) * 4;
    const int voff = (int)(reinterpret_cast<const uint8_t *>(&sKt0(vrow, vcol)) -
                           reinterpret_cast<const uint8_t *>(pK));
    if constexpr (Prefix > 0) {
        CUTE_UNROLL
        for (int k = 0; k < Prefix; ++k)
            PPU_LDM((uint32_t *)&rQ(0, 0, k), qtsm0 + (k >> 1) * (BM * 4) + (k & 1) * 2, qk_lbo_a,
                qk_sbo_a);
    }
    // Stream Q through the three-slot window to free registers for early V loads.
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    constexpr bool MidpointVLoad = ResidentFp8 && !SkipDeadHeads;
#else
    constexpr bool MidpointVLoad = false;
#endif
    constexpr int ResidentQDepth = (Fused || MidpointVLoad) ? 0 : 2;
    if constexpr (ResidentQ) {
        CUTE_UNROLL
        for (int k = 0; k < ResidentQDepth; ++k) {
            const int qaddr = qtsm0 + (k >> 1) * (BM * 4) + (k & 1) * 2;
            PPU_LDM(reinterpret_cast<uint32_t *>(&rQ(0, 0, k)), qaddr, 1, 32);
            PPU_LDM(reinterpret_cast<uint32_t *>(&rQ(0, 1, k)), qaddr + 128, 1, 32);
        }
    }
    if constexpr (ScanFusedTiles) {
        flashmla_fp8_std::prime_kv_pipeline([&](int) { issue_K(__ffs(live_tiles) - 1); });
    } else {
        flashmla_fp8_std::prime_kv_pipeline(issue_K);
    }

    float register_running_sum = 0.f;
    float fused_peak = -INFINITY;
    float private_sum[2] = {0.f, 0.f};
    for (int t = 0; ScanFusedTiles ? live_tiles != 0 : t < active_tiles;) {
        if constexpr (ScanFusedTiles) {
            t = __ffs(live_tiles) - 1;
            live_tiles &= live_tiles - 1;
        }
        float tile_partial[2] = {0.f, 0.f};
        float owner_tile_max = 0.f;
        if constexpr (!WideScan)
            flashmla_fp8_std::prefetch_next_kv(issue_K, t, active_tiles);

        bool all_columns_valid = false;
        if constexpr (WideScan && !ResidentQ && !TRUSTED_FULL_TOPK) {
            static_assert(BN == 128 && QK_THREADS == NTHR && Traits::QKWarpN == 2);
            // An N128 QK warp covers four N16 stripes. The 32 lanes check
            // all 64 keys as contiguous pairs while the score fragment is still empty.
            const int pair_col = wn * 16 + (lane >> 3) * 32 + (lane & 7) * 2;
            const int2 tokens = *reinterpret_cast<const int2 *>(sIdx + t * BN + pair_col);
            all_columns_valid = __all_sync(0xffffffff,
                static_cast<unsigned>(tokens.x) < static_cast<unsigned>(s_kv) &&
                static_cast<unsigned>(tokens.y) < static_cast<unsigned>(s_kv));
        }
        Tensor acc_s = tqk.partition_fragment_C(sPt);
        clear(acc_s);
        if (tid < QK_THREADS) {
// Streamed QK: only a small window of Q/K fragments is live at once, so the
// per-thread register footprint drops far enough to run 2 CTAs/CU.
#define QADDR(kk) (qtsm0 + ((kk) >> 1) * (BM * 4) + ((kk) & 1) * 2)
#define KADDR(kk) (ktsm0 + (WideScan ? 0 : ((t & 1) * kstage)) + ((kk) >> 1) * (BN * 4) + ((kk) & 1) * 2)
            if constexpr (WideScan) {
                // These logical shapes only size the three-slot register rings.
                // Loads retain the real D576 swizzled shared-memory addresses.
                Tensor rQWindow = tqk.partition_fragment_A(make_tensor(make_smem_ptr(pQ),
                    Shape<Int<BM>, _96>{}, GenRowMajor{}));
                Tensor rKWindow = tqk.partition_fragment_B(make_tensor(make_smem_ptr(pK),
                    Shape<Int<BN>, _96>{}, GenRowMajor{}));
                static_assert(size(rQWindow) * sizeof(E4M3) == (ResidentQ ? 96 : 48));
                static_assert(size(rKWindow) * sizeof(E4M3) == (ResidentQ ? 96 : 192));
                if constexpr (ResidentQ && SkipDeadHeads) {
                    auto run_resident_qk = [&](auto fragments) {
                        constexpr int MFragments = decltype(fragments)::value;
                        auto load = [&](auto step) {
                            constexpr int k = decltype(step)::value, slot = k % 3;
                            auto load_key = [&](auto fragment) {
                                constexpr int n = decltype(fragment)::value;
                                auto *dst = reinterpret_cast<uint32_t *>(&rKWindow(0, n, slot));
                                const int address = KADDR(k) + n * Traits::QKWarpN * 64;
                                PPU_LDM(dst, address, 32, 1);
                            };
                            auto load_query = [&](auto fragment) {
                                constexpr int m = decltype(fragment)::value;
                                auto *qdst = reinterpret_cast<uint32_t *>(&rQWindow(0, m, slot));
                                const int qaddr = QADDR(k) + m * 128;
                                PPU_LDM(qdst, qaddr, 1, 32);
                            };
                            if constexpr (MidpointVLoad || k == 7) {
                                load_key(Int<0>{});
                                load_query(Int<0>{});
                                if constexpr (MFragments == 2) load_query(Int<1>{});
                                load_key(Int<1>{});
                            } else {
                                load_key(Int<0>{});
                                load_key(Int<1>{});
                                if constexpr (k >= ResidentQDepth) {
                                    load_query(Int<0>{});
                                    if constexpr (MFragments == 2) load_query(Int<1>{});
                                }
                            }
                        };
                        load(Int<0>{});
                        load(Int<1>{});
                        cute::for_each(make_int_sequence<NK_QK>{}, [&](auto step) {
                            constexpr int k = decltype(step)::value, slot = k % 3;
                            if constexpr (k + 2 < NK_QK)
                                load(Int<k + 2>{});
                            if constexpr (MFragments == 1) {
                                static_assert(ResidentQDepth == 0);
                                CUTE_UNROLL
                                for (int n = 0; n < NFrag; ++n)
                                    cute::gemm(mqk, rQWindow(_, 0, slot), rKWindow(_, n, slot), acc_s(_, 0, n));
                            } else if constexpr (k < ResidentQDepth) {
                                cute::gemm(mqk, rQ(_, _, k), rKWindow(_, _, slot), acc_s);
                            } else {
                                cute::gemm(mqk, rQWindow(_, _, slot), rKWindow(_, _, slot), acc_s);
                            }
                        });
                    };
                    if (UNIF(wm) == 0) run_resident_qk(Int<2>{});
                    else run_resident_qk(Int<1>{});
                } else if constexpr (ResidentQ) {
                    auto load = [&](auto step) {
                        constexpr int k = decltype(step)::value, slot = k % 3;
                        auto load_key = [&](auto fragment) {
                            constexpr int n = decltype(fragment)::value;
                            auto *dst = reinterpret_cast<uint32_t *>(&rKWindow(0, n, slot));
                            const int address = KADDR(k) + n * Traits::QKWarpN * 64;
                            PPU_LDM(dst, address, 32, 1);
                        };
                        auto load_query = [&](auto fragment) {
                            constexpr int m = decltype(fragment)::value;
                            auto *qdst = reinterpret_cast<uint32_t *>(&rQWindow(0, m, slot));
                            const int qaddr = QADDR(k) + m * 128;
                            PPU_LDM(qdst, qaddr, 1, 32);
                        };
                        if constexpr (MidpointVLoad || k == 7) {
                            load_key(Int<0>{});
                            load_query(Int<0>{});
                            load_query(Int<1>{});
                            load_key(Int<1>{});
                        } else {
                            load_key(Int<0>{});
                            load_key(Int<1>{});
                            if constexpr (k >= ResidentQDepth) {
                                load_query(Int<0>{});
                                load_query(Int<1>{});
                            }
                        }
                    };
                    load(Int<0>{});
                    load(Int<1>{});
                    cute::for_each(make_int_sequence<NK_QK>{}, [&](auto step) {
                        constexpr int k = decltype(step)::value, slot = k % 3;
                        if constexpr (k + 2 < NK_QK)
                            load(Int<k + 2>{});
                        if constexpr (k < ResidentQDepth)
                            cute::gemm(mqk, rQ(_, _, k), rKWindow(_, _, slot), acc_s);
                        else
                            cute::gemm(mqk, rQWindow(_, _, slot), rKWindow(_, _, slot), acc_s);
                    });
                } else {
                    auto load = [&](auto step) {
                        constexpr int k = decltype(step)::value, slot = k % 3;
                        auto *qdst = reinterpret_cast<uint32_t *>(&rQWindow(0, 0, slot));
                        const int qaddr = QADDR(k);
                        PPU_LDM(qdst, qaddr, 1, 32);
                        CUTE_UNROLL
                        for (int n = 0; n < NFrag; ++n) {
                            auto *kdst = reinterpret_cast<uint32_t *>(&rKWindow(0, n, slot));
                            const int kaddr = KADDR(k) + n * Traits::QKWarpN * 64;
                            PPU_LDM(kdst, kaddr, 32, 1);
                        }
                    };
                    load(Int<0>{});
                    load(Int<1>{});
                    cute::for_each(make_int_sequence<NK_QK>{}, [&](auto step) {
                        constexpr int k = decltype(step)::value, slot = k % 3;
                        if constexpr (k + 2 < NK_QK)
                            load(Int<k + 2>{});
                        cute::gemm(mqk, rQWindow(_, _, slot), rKWindow(_, _, slot), acc_s);
                    });
                }
            } else if constexpr (Prefix > 0) {
                auto load = [&](int k) {
                    if (k >= Prefix)
                        PPU_LDM((uint32_t *)&rQ(0, 0, k), QADDR(k), qk_lbo_a, qk_sbo_a);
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
                    for (int n = 0; n < NFrag; ++n)
                        PPU_LDM((uint32_t *)&rK(0, n, k), KADDR(k) + n * Traits::QKWarpN * 64,
                            qk_lbo_b, qk_sbo_b);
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
            if constexpr (ScanFusedTiles)
                all_columns_valid = ((full_tiles >> t) & 1u) != 0;
            if (!all_columns_valid) {
                if constexpr (SkipDeadHeads) {
                    auto mask_scores = [&](auto fragments) {
                        constexpr int MFragments = decltype(fragments)::value;
                        CUTE_UNROLL
                        for (int i = 0; i < ScoreValues * MFragments / 2; ++i) {
                            const int e = MFragments == 2 ? i : (i / 8) * 16 + i % 8;
                            const int col = wn * 16 + (e / 16) * Traits::QKWarpN * 16 + (lane % 4) * 2 +
                                            ((e >> 2) & 1) * 8 + (e & 1);
                            const bool valid = (unsigned)sIdx[t * BN + col] < (unsigned)s_kv;
                            acc_s(e) = valid ? acc_s(e) : -INFINITY;
                        }
                    };
                    if (UNIF(wm) == 0) mask_scores(Int<2>{});
                    else mask_scores(Int<1>{});
                } else {
                    CUTE_UNROLL
                    for (int e = 0; e < ScoreValues; ++e) {
                        const int col = wn * 16 + (e / (ResidentQ ? 16 : 8)) * Traits::QKWarpN * 16 + (lane % 4) * 2 +
                                        ((e >> 2) & 1) * 8 + (e & 1);
                        const bool valid = TRUSTED_FULL_TOPK
                                               ? t * BN + col < topk_length
                                               : (unsigned)sIdx[t * BN + col] < (unsigned)s_kv;
                        acc_s(e) = valid ? acc_s(e) : -INFINITY;
                    }
                }
            }
            if (tid == 0)
                *sFlag = 0;

            if constexpr (ResidentQ) {
                if constexpr (SkipDeadHeads) {
                    if (UNIF(r0 < 16))
                        owner_tile_max = flashmla_fp8_std::reduce_score_max_four_rows<Traits, BM, ScoreValues>(
                            acc_s, sPmax, lane, wn, r0);
                    else
                        owner_tile_max = flashmla_fp8_std::reduce_score_max_four_rows<Traits, BM, ScoreValues, 1>(
                            acc_s, sPmax, lane, wn, r0);
                } else {
                    owner_tile_max = flashmla_fp8_std::reduce_score_max_four_rows<Traits, BM, ScoreValues>(
                        acc_s, sPmax, lane, wn, r0);
                }
            } else {
                flashmla_fp8_std::reduce_score_max<Traits, BM, ScoreValues>(acc_s, sPmax, lane, wn, r0, r1);
            }
        } // All participating QK warps reconverge before the block barrier.
        __syncthreads();
        if constexpr (!SingleTile) {
            if (tid < BM) {
                if constexpr (ResidentQ) {
                    const int row = Traits::row_from_partial_slot(tid);
                    if (!SkipDeadHeads || row < LogicalHeads) {
                        const float first = fmaxf(owner_tile_max, sPmax[BM + tid]);
                        const float last = fmaxf(sPmax[2 * BM + tid], sPmax[3 * BM + tid]);
                        const float raw = fmaxf(first, last) * qk_scale_log2;
                        if constexpr (Fused) fused_peak = fmaxf(fused_peak, raw);
                        const float prev = sRunMax[row];
                        const float next = fmaxf(prev, ceilf(raw));
                        sRunMax[row] = next;
                        const float scale = prev == NEG_INF ? 1.f : exp2f(prev - next);
                        sScale[row] = scale;
                        if (scale != 1.f) *sFlag = 1;
                    } else {
                        sScale[row] = 1.f; // Leave the dead row's running max at NEG_INF.
                    }
                } else {
                    flashmla_fp8_std::update_running_max<Traits, BM>(sPmax, sRunMax, sScale, sFlag, tid, qk_scale_log2);
                }
            }
            __syncthreads();
        }
        // The max synchronization has already published this tile's rescale flag.
        // Fetch it before probability work so the later branch has no TSM load.
        const bool resident_rescale = ResidentQ && *static_cast<const volatile int *>(sFlag);
        // On the midpoint V path, overlap the first K32 read of V with
        // probability computation for the second half of the tile.
        constexpr int VFragments = DV / (NTHR / 2);
        constexpr int EarlyVCount = 2;
        constexpr bool EarlyVRescale = WideScan && ResidentQ && DeferredVUnpack && !SkipDeadHeads;
        uint32_t raw_v[BN / 32][VFragments][4];
        auto midpoint_vload = [&]() {
            if constexpr (MidpointVLoad) {
                CUTE_UNROLL
                for (int n = 0; n < VFragments; n += 2)
                    StdPairedVLoad::load<BN, true>(raw_v[0][n], raw_v[0][n + 1], pK,
                        wp * 32 + (n / 2) * NTHR, 0);
            }
        };
        float owner_tile_sum = 0.f;
        if constexpr (ResidentQ) {
            if constexpr (SkipDeadHeads) {
                if (UNIF(r0 < 16))
                    owner_tile_sum = flashmla_fp8_std::quantize_probability_four_rows<
                        Traits, BM, ScoreValues, Fused, MidpointVLoad>(
                        acc_s, tqk, sPt, sPsum, sRunMax, lane, wn, r0, qk_scale_log2, midpoint_vload);
                else
                    owner_tile_sum = flashmla_fp8_std::quantize_probability_four_rows<
                        Traits, BM, ScoreValues, Fused, MidpointVLoad, 1>(
                        acc_s, tqk, sPt, sPsum, sRunMax, lane, wn, r0, qk_scale_log2, midpoint_vload);
            } else {
                owner_tile_sum = flashmla_fp8_std::quantize_probability_four_rows<
                    Traits, BM, ScoreValues, Fused, MidpointVLoad>(
                    acc_s, tqk, sPt, sPsum, sRunMax, lane, wn, r0, qk_scale_log2, midpoint_vload);
            }
        } else if (tid < QK_THREADS) {
            float mx0, mx1;
            if constexpr (SingleTile) {
                float m0 = fmaxf(sPmax[r0], sPmax[BM + r0]);
                float m1 = fmaxf(sPmax[r1], sPmax[BM + r1]);
                if constexpr (Traits::QKWarpN == 4) {
                    m0 = fmaxf(m0, fmaxf(sPmax[2 * BM + r0], sPmax[3 * BM + r0]));
                    m1 = fmaxf(m1, fmaxf(sPmax[2 * BM + r1], sPmax[3 * BM + r1]));
                }
                mx0 = fmaxf(NEG_INF, ceilf(m0 * qk_scale_log2));
                mx1 = fmaxf(NEG_INF, ceilf(m1 * qk_scale_log2));
                if (wn == 0 && (lane & 3) == 0) {
                    sRunMax[r0] = mx0;
                    sRunMax[r1] = mx1;
                }
            } else {
                mx0 = sRunMax[r0];
                mx1 = sRunMax[r1];
            }
            if constexpr (PrivateDenominator) {
                static_assert(QK_THREADS == NTHR && Traits::QKWarpN == 2);
                flashmla_fp8_std::quantize_probability<Traits, BM, ScoreValues, PairedPV, UsePairedV, true>(
                    acc_s, tqk, sPt, sPsum, lane, wn, r0, r1, mx0, mx1, qk_scale_log2, tile_partial);
            } else {
                flashmla_fp8_std::quantize_probability<Traits, BM, ScoreValues, PairedPV, UsePairedV>(
                    acc_s, tqk, sPt, sPsum, lane, wn, r0, r1, mx0, mx1, qk_scale_log2);
            }
        }

        // Issue any outstanding reads of the first two K32 slices before
        // rescaling the output. Later slices keep their original schedule.
        if constexpr (EarlyVRescale) {
            CUTE_UNROLL
            for (int k = MidpointVLoad ? 1 : 0; k < EarlyVCount; ++k) {
                CUTE_UNROLL
                for (int n = 0; n < VFragments; n += 2)
                    StdPairedVLoad::load<BN, true>(raw_v[k][n], raw_v[k][n + 1], pK,
                        wp * 32 + (n / 2) * NTHR, k);
            }
        }

        if constexpr (PrivateDenominator) {
            if (*sFlag) {
                private_sum[0] *= sScale[r0];
                private_sum[1] *= sScale[r1];
                flashmla_fp8_std::rescale_output<Traits, BM>(acc_o, sScale, mi);
            }
            private_sum[0] += tile_partial[0];
            private_sum[1] += tile_partial[1];
            // The KV release barrier also publishes the probability tile.
        } else {
            if (!SingleTile && (ResidentQ ? resident_rescale : *sFlag)) {
                flashmla_fp8_std::rescale_output<Traits, OutputHeads>(acc_o, sScale, mi);
            }
            if constexpr (!ResidentQ)
                __syncthreads();

            if (!ResidentQ && tid < BM) {
                if constexpr (!ResidentQ && PairedPV) {
                    static_assert(Traits::QKWarpN == 2 && !SingleTile);
                    const float tile_sum = sPsum[tid] + sPsum[BM + tid];
                    register_running_sum = register_running_sum * sScale[tid] + tile_sum;
                } else {
                    flashmla_fp8_std::update_running_sum<Traits, BM, SingleTile>(sPsum, sRunSum, sScale, tid);
                }
            }
        }

        // Accumulate PV directly in the running output fragment.
        // Fragment storage follows the logical PV operand shape. Actual loads
        // transpose four-byte pieces from the swizzled KV stage into that shape.
        if constexpr (WideScan) {
            // Both schedules retain all transposed V reads before releasing the KV slot.
            Tensor rV = tpv.partition_fragment_B(make_tensor(make_smem_ptr(pK),
                Layout<Shape<Int<DV>, Int<BN>>, Stride<_1, Int<DV>>>{}));
            static_assert(size(rV) * sizeof(E4M3) == sizeof(raw_v));
            CUTE_UNROLL
            for (int k = EarlyVRescale ? EarlyVCount : 0; k < BN / 32; ++k) {
                CUTE_UNROLL
                for (int n = 0; n < VFragments; n += 2) {
                    if constexpr (DeferredVUnpack)
                        StdPairedVLoad::load<BN, true>(raw_v[k][n], raw_v[k][n + 1], pK,
                            wp * 32 + (n / 2) * NTHR, k);
                    else
                        StdPairedVLoad::load<BN>(reinterpret_cast<uint32_t *>(&rV(0, n, k)),
                            reinterpret_cast<uint32_t *>(&rV(0, n + 1, k)), pK,
                            wp * 32 + (n / 2) * NTHR, k);
                }
            }
            // The explicit TSM wait completes every register read; the CTA barrier
            // then releases the shared KV slot for all next-tile gather writers.
            __ppu_sched_bound();
            __ppu_wait_tsmcnt(0);
            __syncthreads();
            if constexpr (ScanFusedTiles) {
                if (live_tiles != 0) {
                    issue_K(__ffs(live_tiles) - 1);
                    cute::cp_async_fence();
                }
            } else {
                flashmla_fp8_std::prefetch_next_kv(issue_K, t, active_tiles);
            }
            if constexpr (ResidentQ) {
                // The KV release barrier published this tile's probability sums.
                if (tid < BM) {
                    const int row = Traits::row_from_partial_slot(tid);
                    const float tile_sum = (owner_tile_sum + sPsum[2 * BM + tid]) +
                                           (sPsum[BM + tid] + sPsum[3 * BM + tid]);
                    register_running_sum = register_running_sum * sScale[row] + tile_sum;
                }
            }
            CUTE_UNROLL
            for (int k = 0; k < BN / 32; ++k) {
                // Unpack each K32 slice into its PV operands while the gather runs.
                if constexpr (DeferredVUnpack) {
                    CUTE_UNROLL
                    for (int n = 0; n < VFragments; n += 2) {
                        StdPairedVLoad::unpack<0>(reinterpret_cast<uint32_t *>(&rV(0, n, k)),
                            raw_v[k][n], raw_v[k][n + 1]);
                        StdPairedVLoad::unpack<1>(reinterpret_cast<uint32_t *>(&rV(0, n + 1, k)),
                            raw_v[k][n], raw_v[k][n + 1]);
                    }
                }
                CUTE_UNROLL
                for (int m2 = 0; m2 < LogicalHeads / 16; ++m2)
                    PPU_LDM((uint32_t *)&rP(0, m2, k),
                        ptsm0 + (k >> 1) * (BM * 4) + m2 * 64 + (k & 1) * 2,
                        qk_lbo_a, qk_sbo_a);
                __ppu_sched_bound();
                if constexpr (WideH48) {
                    // Keep the BM64 shared layout but never read or multiply P for rows 48-63.
                    CUTE_UNROLL
                    for (int n = 0; n < VFragments; ++n) {
                        CUTE_UNROLL
                        for (int m2 = 0; m2 < LogicalHeads / 16; ++m2)
                            cute::gemm(mpv, rP(_, m2, k), rV(_, n, k), acc_o(_, m2, n));
                    }
                } else {
                    cute::gemm(mpv, rP(_, _, k), rV(_, _, k), acc_o);
                }
            }
        } else {
            flashmla_fp8_std::accumulate_pv<Traits, BM, BN, PairedPV>(
                tpv, rP, mpv, acc_o, pK + (t & 1) * KTILE, ptsm0, voff);
        }

        if constexpr (ScanFusedTiles) {
            if (live_tiles != 0) {
                cute::cp_async_wait<0>();
                __syncthreads();
            }
        } else {
            flashmla_fp8_std::wait_next_kv(t, active_tiles);
            ++t;
        }
    }
    if constexpr (PrivateDenominator) {
        // Each QK lane owns the same key subset of two rows across all tiles.
        // The final 4-lane/2-warp reduction publishes each denominator once.
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            private_sum[j] += __shfl_xor_sync(0xffffffff, private_sum[j], 1);
            private_sum[j] += __shfl_xor_sync(0xffffffff, private_sum[j], 2);
        }
        if ((lane & 3) == 0) {
            sPsum[wn * BM + r0] = private_sum[0];
            sPsum[wn * BM + r1] = private_sum[1];
        }
        __syncthreads();
        if (tid < BM)
            register_running_sum = sPsum[tid] + sPsum[BM + tid];
    }
    float rs[OutputHeads / 8];
    if constexpr (WideScan) {
        // Each row owner has its final sum in a register and publishes the scale
        // once for the output warps. Optional auxiliary output still reads the sum.
        if (tid < BM) {
            int row = tid;
            if constexpr (ResidentQ) row = Traits::row_from_partial_slot(tid);
            sRunSum[row] = register_running_sum;
            if constexpr (Fused) {
                if (fp.max_logits && row < LogicalHeads)
                    fp.max_logits[int64_t(q_token) * h_q + head_begin + row] =
                        register_running_sum > 0.f ? fused_peak * float(M_LN2) : -INFINITY;
            }
            float sum = register_running_sum;
            if (gAttnSink && row < LogicalHeads) {
                const float sink_log2 = gAttnSink[row] * 1.4426950408889634f;
                sum += exp2f(sink_log2 - sRunMax[row] + LOG2_P_SCALE);
            }
            sScale[row] = (sum > 0.f && sum == sum) ? (out_scale / sum) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < OutputHeads / 8; ++j)
            rs[j] = sScale[j * 8 + mi];
        if constexpr (Fused) {
            // Restoration permutes columns within each PV row; the policy normalizes
            // and stores only LogicalHeads rows, excluding any dead PV values.
            StdPairedVLoad::restore_output(acc_o);
            Policy::store_out(fp, q_token, head_group, acc_o, rs,
                reinterpret_cast<char *>(smem), wp, lane, sRunMax, sRunSum);
            return;
        }
    } else {
        // Publish the final running sum before any PV warp consumes it.
        if constexpr (PairedPV) {
            if (tid < BM)
                sRunSum[tid] = register_running_sum;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < BM / 8; ++j) {
            float s = sRunSum[j * 8 + mi];
            if (gAttnSink && j * 8 + mi < LogicalHeads) {
                // s is P_SCALE * sum(exp2(logit - running_max)). attn_sink is in
                // natural-log space, matching sparse_prefill_fwd's public contract.
                const float sink_log2 = gAttnSink[j * 8 + mi] * 1.4426950408889634f;
                s += exp2f(sink_log2 - sRunMax[j * 8 + mi] + LOG2_P_SCALE);
            }
            rs[j] = (s > 0.f && s == s) ? (out_scale / s) : 0.f;
        }
    }

    // Optional statistics follow the FP8 interface: a ceil-quantized maximum
    // and base-2 LSE of the quantized QK scores, before attention-sink scaling.
    if (tid < LogicalHeads && (gMaxLogits || gLse)) {
        const float m = sRunMax[tid], s = sRunSum[tid];
        if (gMaxLogits)
            gMaxLogits[tid] = m;
        if (gLse)
            flashmla::sparse_native_fp8::store_lse(gLse, q_token, head_begin + tid, h_q,
                lse_queries, (s > 0.f) ? (m + log2f(s * (1.f / P_SCALE))) : -INFINITY);
    }
    // bf16 output, matching the production kernel: fp32 would double the store
    // traffic and thrash L2 against the KV cache at realistic grid sizes.
    Tensor gObf = make_tensor(make_gmem_ptr(gO),
        Shape<Int<BM>, Int<DV>>{}, GenRowMajor{});
    Tensor cO = tpv.partition_C(gObf);
    if constexpr (PairedPV)
        StdPairedVLoad::restore_output(acc_o);
    if constexpr (PairedPV) {
        static_assert(BM == 64 && NTHR == 256 && DV == 512);
        if ((reinterpret_cast<uintptr_t>(gO) & 7u) == 0) {
            // Each lane writes four contiguous BF16 values in its 32-column warp.
            auto *lane_output = gO + mi * DV + wp * 32 + (lane & 3) * 4;
            CUTE_UNROLL
            for (int base = 0; base < size(acc_o); base += 8) {
                CUTE_UNROLL
                for (int pair = 0; pair < 2; ++pair) {
                    const int e = base + 2 * pair;
                    if constexpr (WideH48) {
                        // LogicalHeads is a multiple of eight, so mi cannot cross the boundary.
                        if (Traits::output_row(e) >= LogicalHeads) continue;
                    }
                    const float sc = rs[Traits::output_row(e) >> 3];
                    const cutlass::bfloat16_t a(acc_o(e) * sc), b(acc_o(e + 1) * sc);
                    const cutlass::bfloat16_t c(acc_o(e + 4) * sc), d(acc_o(e + 5) * sc);
                    const uint2 packed = make_uint2(
                        uint32_t(a.raw()) | (uint32_t(b.raw()) << 16),
                        uint32_t(c.raw()) | (uint32_t(d.raw()) << 16));
                    const int column_offset = ((e >> 5) & 1) * 16 + (e >> 6) * NTHR;
                    auto *dst = lane_output + Traits::output_row(e) * DV + column_offset;
                    *reinterpret_cast<uint2 *>(dst) = packed;
                }
            }
            return;
        }
    }
    // Pack adjacent BF16 elements into a single global store.
    CUTE_UNROLL
    for (int e = 0; e < size(acc_o); e += 2) {

        if constexpr (LogicalHeads < BM) {
            if (Traits::output_row(e) >= LogicalHeads)
                continue;
        }
        const float sc = rs[Traits::output_row(e) >> 3];
        const cutlass::bfloat16_t b0(acc_o(e) * sc), b1(acc_o(e + 1) * sc);
        const uint32_t packed = (uint32_t)reinterpret_cast<const uint16_t &>(b0) |
                                ((uint32_t)reinterpret_cast<const uint16_t &>(b1) << 16);
        if constexpr (PairedPV) {
            const auto coordinates = tpv.partition_C(make_identity_tensor(Shape<Int<BM>, Int<DV>>{}));
            *reinterpret_cast<uint32_t *>(gO + int(get<0>(coordinates(e))) * DV +
                StdPairedVLoad::column(int(get<1>(coordinates(e))))) = packed;
        } else {
            *reinterpret_cast<uint32_t *>(&cO(e)) = packed;
        }
    }

}

// ---------------------------------------------------------------------------

// Shared-memory bytes for the N128 wide scan; single source of truth for the
// unfused launcher and fused prefill so their footprint cannot drift.
constexpr int WideScanSharedBytes =
    64 * 576 + 128 * 576 + 64 * 128 + 2176 * 4 + 11 * 64 * 4 + 256;
static_assert(WideScanSharedBytes == 130560);

// For partial fused tiles, QK consumes only LogicalHeads rows, and
// Policy::store_out normalizes and writes only those rows (including LSE).
template <bool Trusted, class Input = const void *, class Policy = void, int LogicalHeads = 64>
inline auto resident_wide_scan_kernel() {
    return flash_fwd_sparse_fp8_std_kernel<64, 576, Trusted, 256, 0, false, LogicalHeads,
        WideScanTile::DeferredVUnpackResidentQ, false, 4, false, false, false, Input, Policy>;
}

// Instantiate the native wide scans in the prefill translation unit only.
void launch_decode_wide_scan(const flashmla::sparse_native_fp8::AttentionParams &params);

template <bool Trusted>
void launch_wide_scan(const flashmla::sparse_native_fp8::AttentionParams &params) {
    constexpr int Shared = WideScanSharedBytes;
    const int64_t grid = int64_t(params.queries) * (params.heads / 64);
    auto kernel = resident_wide_scan_kernel<Trusted>();
    WideQ mode = WideQ::E4M3;
    if constexpr (!Trusted) {
        if (params.qbf)
            mode = WideQ::Bf16;
        else if (params.width % 128 == 0 && params.cache_bytes > 0 && !params.maxima &&
                 params.lse && !params.lengths && params.qsh == 576 && params.qst == 64 * 576 &&
                 flashmla::sparse_native_fp8::aiu_q_eligible(
                     params.width, params.kvrows, params.heads, params.dim, params.q, params.qst))
            mode = WideQ::Aiu;
    }
    if (params.cache_bytes <= 0 && !params.qbf && params.width % 128 == 0) {
        kernel = grid <= 64LL * params.compute_units
            ? flash_fwd_sparse_fp8_std_kernel<64, 576, Trusted, 256, 0, false, 64,
                                             WideScanTile::DeferredVUnpack, false, 4>
            : flash_fwd_sparse_fp8_std_kernel<64, 576, Trusted, 256, 0, false, 64, 128, false, 4>;
    }
    const int n_tiles = (params.width + 127) / 128;
    hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared);
    kernel<<<dim3(grid), 256, Shared, params.stream>>>(
        params.q, static_cast<const E4M3 *>(params.kv), params.idx,
        static_cast<cutlass::bfloat16_t *>(params.out), params.scale, n_tiles,
        params.kvrows, params.os, params.heads, params.maxima, params.lse, params.sink,
        params.lengths, nullptr, params.lse_queries, nullptr, nullptr, nullptr,
        params.width, 0, 1, 0, mode);
}

template <int D, int Threads, bool Trusted, int Prefix = 0, int GatherLanes = 8,
          bool GuardGatherReuse = false, bool QBF16 = false>
void launch(const flashmla::sparse_native_fp8::AttentionParams &params) {
    constexpr int Shared = 3 * 64 * D + 64 * 64 + 2176 * 4 + 11 * 64 * 4 + 256;
    auto kernel = flash_fwd_sparse_fp8_std_kernel<64, D, Trusted, Threads, Prefix, false, 64, 64,
                                                  false, GatherLanes, false, GuardGatherReuse, QBF16>;
    hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, Shared);
    const int gather_cache_rows = GatherLanes == 0
        ? int(int64_t(params.cache_bytes) *
              flashmla::sparse_native_fp8::GatherLocalityCacheFootprints / D)
        : 0;
    kernel<<<dim3(int64_t(params.queries) * (params.heads / 64)), Threads, Shared, params.stream>>>(
        params.q, static_cast<const E4M3 *>(params.kv), params.idx,
        static_cast<cutlass::bfloat16_t *>(params.out), params.scale, (params.width / 64),
        params.kvrows, params.os, params.heads, params.maxima, params.lse, params.sink,
        params.lengths, nullptr, params.lse_queries, nullptr, nullptr, nullptr, 0, 0, 1,
        gather_cache_rows, WideQ::E4M3);
}
template <int Threads, int Prefix = 0, int GatherLanes = 8, bool GuardGatherReuse = false>
void dispatch(const flashmla::sparse_native_fp8::AttentionParams &params) {
    if (params.dim == 512 && params.qbf) {
        if (params.trusted_full_topk)
            launch<512, Threads, true, Prefix, GatherLanes, false, true>(params);
        else
            launch<512, Threads, false, Prefix, GatherLanes, false, true>(params);
    } else if (params.dim == 512) {
        if (params.trusted_full_topk)
            launch<512, Threads, true, Prefix, GatherLanes>(params);
        else
            launch<512, Threads, false, Prefix, GatherLanes>(params);
    } else {
        if (params.trusted_full_topk)
            launch<576, Threads, true, Prefix, GatherLanes, GuardGatherReuse>(params);
        else
            launch<576, Threads, false, Prefix, GatherLanes, GuardGatherReuse>(params);
    }
}
} // namespace flashmla_fp8_std

#define COOP_LDM(v, addr, lbo, sbo)                                                                \
    asm volatile(                                                                                  \
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4],%5,%6,%7;"        \
        : "=r"((v)[0]), "=r"((v)[1]), "=r"((v)[2]), "=r"((v)[3])                                   \
        : "l"(addr), "r"(lbo), "r"(sbo), "n"(1))
#define COOP_UNIF(x) ((int)__ppu_read_firstlane((unsigned)(x)))

// Shared native FP8 sparse WS pipeline for prefill, decode and verification.
// WI (Warp-Interleave) overlaps QK/softmax producers and PV consumers using
// two P/alpha slots and independently staged KV buffers.
// QK retains native Tensor Cell accumulation, without K32 FP32 promotion
// or a K16 repair pass, under the approximate Q8/KV8/P8 output contract.
namespace flashmla::sparse_native_fp8::ws {

using namespace cute;
using F8 = cutlass::float_e4m3_t;
constexpr int N = 64, V = 512;
constexpr float Neg = -1e30f, LogP = 8.807354922f;
using Atom = decltype(composition(Swizzle<2, 4, 3>{}, Layout<Shape<_8, _64>, Stride<_64, _1>>{}));
template <int D, int BM> using LQ = decltype(tile_to_shape(Atom{}, Shape<Int<BM>, Int<D>>{}));
template <int D> using LK = decltype(tile_to_shape(Atom{}, Shape<_64, Int<D>>{}));
template <int BM> using LP = decltype(tile_to_shape(Atom{}, Shape<Int<BM>, _64>{}));
template <int BM>
using MQ = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
    Layout<Shape<Int<BM / 16>, _4, _1>>, Tile<Int<BM>, _64, _32>>;
template <int BM, int Rows = 1, bool PairedV = false>
using MP = TiledMMA<MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
    Layout<Shape<Int<Rows>, Int<BM / (4 * Rows)>, _1>>,
    Tile<Int<16 * Rows>,
        std::conditional_t<PairedV,
            Layout<Shape<_16, Int<BM / (4 * Rows)>, _2>, Stride<_1, _32, _16>>,
            Int<BM * 4 / Rows>>, _32>>;

// A b16 transpose moves pairs of FP8 bytes, not individual FP8 elements.
// Keep its fragment order through PV instead of restoring the scalar-load
// layout with lane shuffles. P's reduction columns and the output columns
// must use the matching permutations below.
struct PairedVLoad {
    __device__ __forceinline__ static int column(int value) {
        // Rotate bits [3:1] within each 16-column group. Bit 0 is preserved
        // so adjacent FP8 probabilities and packed BF16 output pairs stay together.
        return (value & ~14) | ((value & 6) << 1) | ((value & 8) >> 2);
    }

    template <int Half>
    __device__ __forceinline__ static void unpack(uint32_t *dst,
        const uint32_t (&lo)[4], const uint32_t (&hi)[4]) {
        static_assert(Half == 0 || Half == 1);
        // Separate even/odd bytes from the two transposed row blocks.
        dst[0] = __byte_perm(lo[2 * Half], lo[2 * Half + 1], 0x6420u);
        dst[1] = __byte_perm(hi[2 * Half], hi[2 * Half + 1], 0x6420u);
        dst[2] = __byte_perm(lo[2 * Half], lo[2 * Half + 1], 0x7531u);
        dst[3] = __byte_perm(hi[2 * Half], hi[2 * Half + 1], 0x7531u);
    }

    template <int KeyRows = N>
    __device__ __forceinline__ static void load(uint32_t *first, uint32_t *second,
        const F8 *base, int col, int k) {
        static_assert(KeyRows >= N && KeyRows % N == 0);
        // Key rows use 8x64-byte swizzled atoms. Addresses are in
        // 16-byte units; the two loads cover K32 x N32, shared by two N16
        // fragments. col is a warp-uniform multiple of 32.
        const int address = COOP_UNIF(int(reinterpret_cast<uintptr_t>(base) / 16) +
            (col / 64) * KeyRows * 4 + (col % 64) / 16 + k * 128);
        uint32_t lo[4], hi[4];
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans "
                     "{%0,%1,%2,%3}, [%4], %5,%6,%7;"
            : "=r"(lo[0]), "=r"(lo[1]), "=r"(lo[2]), "=r"(lo[3])
            : "l"(address), "r"(1), "r"(32), "n"(1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans "
                     "{%0,%1,%2,%3}, [%4], %5,%6,%7;"
            : "=r"(hi[0]), "=r"(hi[1]), "=r"(hi[2]), "=r"(hi[3])
            : "l"(address + 64), "r"(1), "r"(32), "n"(1));
        unpack<0>(first, lo, hi);
        unpack<1>(second, lo, hi);
    }

    template <class Tensor>
    __device__ __forceinline__ static void restore_output(Tensor &acc) {
        // Restore adjacent output pairs before the packed BF16 stores.
        CUTE_UNROLL
        for (int i = 0; i < size(acc); i += 8) {
            const float a = acc(i + 1), b = acc(i + 3);
            acc(i + 1) = acc(i + 4);
            acc(i + 4) = a;
            acc(i + 3) = acc(i + 6);
            acc(i + 6) = b;
        }
    }
};
struct State {
    F8 *q, *k, *p;
    float *max, *sum, *alpha, *pmax, *psum;
    int *flag, *idx;
};
template <int BM> __device__ int role() {
    return threadIdx.x / ((BM / 16) * 4 * 32);
}
template <int BM> __device__ int role_lane() {
    return threadIdx.x % ((BM / 16) * 4 * 32);
}

template <int Group> __device__ void producer_sync() { __ppu_barrier_sync(12, Group, 15u); }

// Keep the validated arithmetic order, shared-memory layout and barrier lifecycle
// explicit. These policies are compile-time choices, not runtime branches.
struct PrefillPolicy {
    static constexpr bool SplitQk = true;
    static constexpr bool IndexBitmap = false;
    static constexpr bool DrainReleases = false;
    static constexpr bool FullHeadTile = true;
    static constexpr int IndexPadding = 0;
};
struct DecodePolicy {
    static constexpr bool SplitQk = false;
    static constexpr bool IndexBitmap = true;
    static constexpr bool DrainReleases = true;
    static constexpr bool FullHeadTile = false;
    static constexpr int IndexPadding = 4;
};

template <typename Policy, bool PairedV = false, bool ConsumerPrefetch = false>
struct Pipeline {
    static_assert(!ConsumerPrefetch || PairedV,
                  "Consumer prefetch requires paired V fragments");
    static constexpr bool AsyncInputStaging = ConsumerPrefetch;
    static constexpr int IndexPadding = Policy::IndexPadding + (AsyncInputStaging ? 2 : 0);

    // CTA-wide startup rendezvous. Q aliases KV slot 0 when ReuseQ is enabled.
    static constexpr int QueryReleased = 1, InitialKvReady = 2;
    // Each slot barrier counts both roles. PReady publishes P/alpha. In the
    // producer-prefetch schedule, VReleased permits KV reuse. In the consumer-
    // prefetch schedule, PrefetchedKvReady publishes KV(t+2) and releases P(t).
    static constexpr int PReady = 4, PrefetchedKvReady = 6, VReleased = 8;
    // Consumer-only rendezvous before overwriting KV; producer_sync uses 12.
    static constexpr int ConsumerGatherReady = 13;

    // Let PV issue the next KV gather after retaining V in registers. QK,
    // online softmax, P quantization and final normalization are shared with
    // the producer-prefetch schedule, including partial D576 head tiles.
    template <int D, int Stages, int BM, int GatherLanes>
    static __device__ __forceinline__ void gather_kv_tile(
        State s, const F8 *kv, int kvrows, int tile, int thread) {
        static_assert(BM == 16 && (D == 512 || D == 576) && Stages == 2 && GatherLanes > 0);
        constexpr int Group = (BM / 16) * 4 * 32;
        static_assert(GatherLanes % 4 == 0 && Group % GatherLanes == 0,
                      "Gather lanes must cover complete 64-byte swizzle atoms");
        constexpr int Rows = Group / GatherLanes, Repeats = N / Rows;
        constexpr int Width = GatherLanes * 16;
        static_assert(N % Rows == 0 && D % 64 == 0,
                      "Gather groups must cover every tile row and column");
        auto layout = make_tensor(make_smem_ptr(s.k), LK<D>{});
        const int row = thread / GatherLanes, col = (thread % GatherLanes) * 16;
        CUTE_UNROLL
        for (int r = 0; r < Repeats; ++r) {
            const int token = s.idx[tile * N + row + r * Rows];
            const bool valid = (unsigned)token < (unsigned)kvrows;
            const F8 *src = kv + int64_t(valid ? token : 0) * D + col;
            const int offset = int(reinterpret_cast<unsigned char *>(&layout(row + r * Rows, col)) -
                                   reinterpret_cast<unsigned char *>(s.k));
            F8 *dst = s.k + (tile % Stages) * N * D + offset;
            CUTE_UNROLL
            for (int j = 0; j < (D + Width - 1) / Width; ++j) {
                if (col + j * Width < D)
                    PPU_CP_ASYNC_CACHEREADONLY_ZFILL<uint128_t>::copy(
                        *reinterpret_cast<const uint128_t *>(src + j * Width),
                        *reinterpret_cast<uint128_t *>(dst + j * Width * N), valid);
            }
        }
    }

    template <int D, int Stages, int BM, bool ReuseQ> static constexpr int smem_bytes() {
        return (ReuseQ ? 0 : BM * D) + Stages * N * D + 2 * BM * N +
            12 * BM * 4 + (2 + IndexPadding) * 4 + 2176 * 4;
    }
    template <int D, int Stages, int BM, bool ReuseQ> static __device__ State shared_state(char *bytes) {
        constexpr int M = BM;
        State s;
        s.q = reinterpret_cast<F8 *>(bytes);
        s.k = s.q + (ReuseQ ? 0 : M * D);
        s.p = s.k + Stages * N * D;
        s.max = reinterpret_cast<float *>(s.p + 2 * M * N);
        s.sum = s.max + M;
        s.alpha = s.sum + M;
        s.pmax = s.alpha + 2 * M;
        s.psum = s.pmax + 4 * M;
        s.flag = reinterpret_cast<int *>(s.psum + 4 * M);
        // Decode's four padding words align the cached Q tail at s.idx + 2170
        // to a 512-byte shared-memory cube. H16 prefill adds two words for
        // 16-byte asynchronous index copies; other prefill layouts are unchanged.
        s.idx = s.flag + 2 + IndexPadding;
        return s;
    }

    // WI (Warp-Interleave) overlaps the QK/softmax producer and PV consumer.
    // The producer prefetches the next KV tile before computing the current QK;
    // the consumer releases shared slots after loading P/V into registers, so
    // the producer can advance while PV runs.
    template <int D, int Stages, int BM, bool ReuseQ, int Prefix = 0, bool Dual = false,
        bool Fold = false, int GatherLanes = 0, bool SharedMasks = false,
        bool TrackPeak = false, bool FusedH8 = false>
    static __device__ __forceinline__ void produce(State s, const F8 *kv, int length, int kvrows, float scale,
        const F8 *extra = nullptr, int primary_rows = 0, const unsigned *masks = nullptr,
        int mask_stride = 0, int logical_heads = 0, int head_offset = 0, int total_heads = 0,
        int first_mask_query = 0, bool fused_h8 = false) {
        constexpr int M = BM, G = (BM / 16) * 4 * 32, Threads = 2 * G;
        const int gt = role_lane<BM>(), lane = gt % 32, warp = COOP_UNIF(gt / 32);
        const int wm = warp % (M / 16), wn = warp / (M / 16), r0 = wm * 16 + lane / 4, r1 = r0 + 8;
        // Folded rows may cross a query boundary inside an eight-row fragment
        // (e.g. 12 heads). Each row keeps its own query mask in that case.
        const int mask_row0 = Fold ? (head_offset + r0) / logical_heads - first_mask_query : 0,
                  mask_row1 = Fold ? (head_offset + r1) / logical_heads - first_mask_query : 0;
        const int tiles = max(1, (length + N - 1) / N);
        MQ<BM> mq;
        auto tq = mq.get_slice(gt);
        auto rq = tq.partition_fragment_A(make_tensor(make_smem_ptr(s.q),
            Shape<Int<BM>, Int<Prefix ? Prefix * 32 : D>>{}, GenRowMajor{}));
        auto rk =
            tq.partition_fragment_B(make_tensor(make_smem_ptr(s.k), Shape<_64, _192>{}, GenRowMajor{}));
        const int qt = COOP_UNIF(int(reinterpret_cast<uintptr_t>(s.q) / 16) + wm * 64);
        auto *tail = reinterpret_cast<F8 *>(s.idx + 2170);
        auto rt = tq.partition_fragment_A(
            make_tensor(make_smem_ptr(s.q), Shape<Int<BM>, _64>{}, GenRowMajor{}));
        const int tailt = COOP_UNIF(int(reinterpret_cast<uintptr_t>(tail) / 16) + wm * 64);
        auto sk = make_tensor(make_smem_ptr(s.k), LK<D>{});
        constexpr int GL = GatherLanes ? GatherLanes : G / N, GW = GL * 16;
        constexpr int GatherRows = G / GL, GatherRepeats = N / GatherRows;
        const int grow = gt / GL, col0 = (gt % GL) * 16;
        int dst0[GatherRepeats], dst1[GatherRepeats];
        CUTE_UNROLL
        for (int r = 0; r < GatherRepeats; ++r) {
            dst0[r] = int(reinterpret_cast<unsigned char *>(&sk(grow + r * GatherRows, col0)) -
                         reinterpret_cast<unsigned char *>(s.k));
            dst1[r] = int(reinterpret_cast<unsigned char *>(&sk(grow + r * GatherRows, col0 + 32)) -
                         reinterpret_cast<unsigned char *>(s.k));
        }
        auto gather = [&](int t) {
            CUTE_UNROLL
            for (int r = 0; r < GatherRepeats; ++r) {
                const int token = s.idx[t * N + grow + r * GatherRows];
                const bool valid = (unsigned)token < (unsigned)kvrows;
                const F8 *pool = kv;
                int row = valid ? token : 0;
                if constexpr (Dual) {
                    if (valid && token >= primary_rows) {
                        pool = extra;
                        row = token - primary_rows;
                    }
                }
                const auto *src = pool + (long)row * D + col0;
                auto *dst = s.k + (t % Stages) * N * D;
                // Retain the full-head gather's base-address hoist. Reassociating
                // it with each column changes HGGC's prefetch register schedule.
                if constexpr (Policy::FullHeadTile)
                    dst += dst0[r];
                CUTE_UNROLL
                for (int j = 0; j < (D + GW - 1) / GW; j++)
                    if (col0 + j * GW < D)
                        PPU_CP_ASYNC_CACHEREADONLY_ZFILL<uint128_t>::copy(
                            *reinterpret_cast<const uint128_t *>(src + j * GW),
                            *reinterpret_cast<uint128_t *>(
                                dst + (Policy::FullHeadTile ? j * GW * N
                                    : GW == 32 ? ((j & 1) ? dst1[r] : dst0[r]) + (j >> 1) * 64 * N
                                               : dst0[r] + j * GW * N)),
                            valid);
            }
        };
        CUTE_UNROLL
        for (int k = 0; k < (Prefix ? Prefix : D / 32); k++)
            COOP_LDM(reinterpret_cast<uint32_t *>(&rq(0, 0, k)),
                qt + (k >> 1) * M * 4 + (k & 1) * 2, 1, 32);
        if constexpr (Prefix) {
            static_assert(BM == 32 && (Prefix == 14 || Prefix == 12 || Prefix == 8),
                "512-aligned compact tail fits two stage3 CTAs only for this prefix");
            auto fullq = make_tensor(make_smem_ptr(s.q), LQ<D, BM>{});
            auto tailq = make_tensor(make_smem_ptr(tail), LQ<D - Prefix * 32, BM>{});
            for (int i = gt; i < BM * ((D - Prefix * 32) / 16); i += G) {
                const int r = i / ((D - Prefix * 32) / 16), c = i % ((D - Prefix * 32) / 16) * 16;
                *reinterpret_cast<uint128_t *>(&tailq(r, c)) =
                    *reinterpret_cast<const uint128_t *>(&fullq(r, c + Prefix * 32));
            }
        }
        if constexpr (ReuseQ) {
            producer_sync<G>();
        }
        if constexpr (ConsumerPrefetch) {
            static_assert(ReuseQ && !Dual && !Fold);
            // Both roles may overwrite Q's shared storage only after every
            // producer has retained its complete Q fragment in registers.
            __ppu_barrier_sync(QueryReleased, Threads, 15u);
            gather_kv_tile<D, Stages, BM, GatherLanes>(s, kv, kvrows, 0, gt);
            cp_async_fence();
            cp_async_wait<0>();
            __ppu_barrier_sync(InitialKvReady, Threads, 15u);
        } else {
            gather(0);
            cp_async_fence();
            cp_async_wait<0>();
            producer_sync<G>();
        }
        // All N warps observe the same online maximum. Keep each warp's share of
        // the normalizer local and reduce it only after the final KV tile.
        float running_max0 = Neg, running_max1 = Neg, normalizer0 = 0.f, normalizer1 = 0.f;
        struct EmptyPeak {};
        struct TrackedPeak { float p0 = Neg, p1 = Neg; };
        std::conditional_t<TrackPeak, TrackedPeak, EmptyPeak> peak;
        for (int t = 0; t < tiles; t++) {
            const int slot = t & 1;
            if constexpr (ConsumerPrefetch) {
                // Ready(t) also proves the consumer has finished reading P(t-2).
                if (t >= 2)
                    __ppu_barrier_sync(PrefetchedKvReady + slot, Threads, 15u);
            } else {
                if constexpr (Stages == 3) {
                    if (t >= 2)
                        __ppu_barrier_sync(VReleased + slot, Threads, 15u);
                } else {
                    if (t > 0)
                        __ppu_barrier_sync(VReleased + ((t - 1) & 1), Threads, 15u);
                }
                if (t + 1 < tiles) {
                    gather(t + 1);
                    cp_async_fence();
                }
            }
            auto sp = make_tensor(make_smem_ptr(s.p + slot * M * N), LP<BM>{});
            auto scores = tq.partition_fragment_C(sp);
            auto scores1 = tq.partition_fragment_C(sp);
            clear(scores);
            if constexpr (Policy::SplitQk)
                clear(scores1);
            const int kt =
                COOP_UNIF(int(reinterpret_cast<uintptr_t>(s.k + (t % Stages) * N * D) / 16) + wn * 64);
            auto load = [&](int k) {
                COOP_LDM(reinterpret_cast<uint32_t *>(&rk(0, 0, k % 6)),
                    kt + (k >> 1) * N * 4 + (k & 1) * 2, 32, 1);
            };
            load(0);
            load(1);
            load(2);
            CUTE_UNROLL
            for (int k = 0; k < D / 32; k += 3) {
                CUTE_UNROLL
                for (int j = 0; j < 3; j++)
                    if (k + 3 + j < D / 32)
                        load(k + 3 + j);
                CUTE_UNROLL
                for (int j = 0; j < 3; j++)
                    if (k + j < D / 32) {
                        if constexpr (Policy::SplitQk) {
                            static_assert(Prefix == 0, "Split QK requires the full Q fragment");
                            if (j == 1)
                                gemm(mq, rq(_, _, k + j), rk(_, _, (k + j) % 6), scores1);
                            else
                                gemm(mq, rq(_, _, k + j), rk(_, _, (k + j) % 6), scores);
                        } else if constexpr (Prefix) {
                            if (k + j >= Prefix) {
                                const int local = k + j - Prefix;
                                COOP_LDM(reinterpret_cast<uint32_t *>(&rt(0, 0, (k + j) & 1)),
                                    tailt + (local >> 1) * M * 4 + (local & 1) * 2, 1, 32);
                                gemm(mq, rt(_, _, (k + j) & 1), rk(_, _, (k + j) % 6), scores);
                            } else
                                gemm(mq, rq(_, _, k + j), rk(_, _, (k + j) % 6), scores);
                        } else
                            gemm(mq, rq(_, _, k + j), rk(_, _, (k + j) % 6),
                                scores);
                    }
            }
            float mx0 = Neg, mx1 = Neg;
            if constexpr (Policy::IndexBitmap) {
                unsigned valid0, valid1;
                if constexpr (Fold) {
                    const int word = t * 2 + (wn >> 1);
                    const auto mask_at = [&](int row) {
                        const unsigned *address = masks + row * mask_stride + word;
                        if constexpr (SharedMasks)
                            return *address;
                        else
                            return __ldg(address);
                    };
                    valid0 = head_offset + r0 < total_heads ? mask_at(mask_row0) : 0u;
                    valid1 = head_offset + r1 < total_heads ? mask_at(mask_row1) : 0u;
                    if (logical_heads % 8 == 0) {
                        valid0 = COOP_UNIF(valid0);
                        valid1 = COOP_UNIF(valid1);
                    }
                } else
                    valid0 = valid1 = unsigned(COOP_UNIF(unsigned(s.idx[2048 + t * 2 + (wn >> 1)])));
                if (valid0 != 0xffffffffu || valid1 != 0xffffffffu) {
                    CUTE_UNROLL
                    for (int e = 0; e < 8; e++) {
                        const int bit = (wn & 1) * 16 + (lane & 3) * 2 + ((e >> 2) & 1) * 8 + (e & 1);
                        const unsigned valid = ((e >> 1) & 1) ? valid1 : valid0;
                        scores(e) = (valid & (1u << bit)) ? scores(e) : -INFINITY;
                    }
                }
            }
            CUTE_UNROLL
            for (int e = 0; e < 8; e++) {
                if constexpr (!Policy::IndexBitmap) {
                    const int col = wn * 16 + (lane & 3) * 2 + ((e >> 2) & 1) * 8 + (e & 1);
                    scores(e) = (unsigned)s.idx[t * N + col] < (unsigned)kvrows
                                    ? scores(e) + scores1(e) : -INFINITY;
                }
                if ((e >> 1) & 1)
                    mx1 = fmaxf(mx1, scores(e));
                else
                    mx0 = fmaxf(mx0, scores(e));
            }
            CUTE_UNROLL
            for (int delta = 1; delta <= 2; delta *= 2) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, delta));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, delta));
            }
            // For a full H16 tile, unconditional PV rescaling is cheaper than
            // maintaining an atomic change flag and branching in the consumer.
            // Multiplication by one preserves the existing output exactly.
            if constexpr (!(Policy::FullHeadTile && BM == 16)) {
                if (gt == 0)
                    s.flag[slot] = 0;
            }
            if ((lane & 3) == 0) {
                s.pmax[wn * M + r0] = mx0;
                s.pmax[wn * M + r1] = mx1;
            }
            producer_sync<G>();
            const float tile0 = fmaxf(fmaxf(s.pmax[r0], s.pmax[M + r0]),
                                    fmaxf(s.pmax[2 * M + r0], s.pmax[3 * M + r0])) *
                                scale;
            const float tile1 = fmaxf(fmaxf(s.pmax[r1], s.pmax[M + r1]),
                                    fmaxf(s.pmax[2 * M + r1], s.pmax[3 * M + r1])) *
                                scale;
            if constexpr (TrackPeak) {
                peak.p0 = fmaxf(peak.p0, tile0);
                peak.p1 = fmaxf(peak.p1, tile1);
            }
            float alpha0, alpha1;
            if constexpr (FusedH8) {
                const float next0 = fmaxf(running_max0, fused_h8 ? tile0 : ceilf(tile0)),
                            next1 = fmaxf(running_max1, ceilf(tile1));
                alpha0 = running_max0 == Neg ? 1.f : exp2f(running_max0 - next0);
                alpha1 = running_max1 == Neg ? 1.f : exp2f(running_max1 - next1);
                running_max0 = next0;
                running_max1 = next1;
            } else {
                const float next0 = fmaxf(running_max0, ceilf(tile0)), next1 = fmaxf(running_max1, ceilf(tile1));
                alpha0 = running_max0 == Neg ? 1.f : exp2f(running_max0 - next0);
                alpha1 = running_max1 == Neg ? 1.f : exp2f(running_max1 - next1);
                running_max0 = next0;
                running_max1 = next1;
            }
            if (wn == 0 && (lane & 3) == 0) {
                s.alpha[slot * M + r0] = alpha0;
                s.alpha[slot * M + r1] = alpha1;
                if constexpr (!(Policy::FullHeadTile && BM == 16)) {
                    if (alpha0 != 1.f || alpha1 != 1.f)
                        atomicOr(s.flag + slot, 1);
                }
            }
            float sums[2] = {0, 0};
            auto cp = tq.partition_C(sp);
            auto pxy = tq.partition_C(make_identity_tensor(Shape<Int<BM>, _64>{}));
            if constexpr (FusedH8) {
                CUTE_UNROLL
                for (int e = 0; e < 8; e += 2) {
                    const int which = (e >> 1) & 1;
                    const float bias = LogP - (which ? running_max1 : running_max0);
                    // Center first to preserve small differences between large logits.
                    const float a = fused_h8 && !which
                        ? flashmla_fp8_std::probability_weight<true>(scores(e), scale, running_max0)
                        : exp2f(fmaf(scores(e), scale, bias));
                    const float b = fused_h8 && !which
                        ? flashmla_fp8_std::probability_weight<true>(scores(e + 1), scale, running_max0)
                        : exp2f(fmaf(scores(e + 1), scale, bias));
                    sums[which] += a + b;
                    auto *dst = &cp(e);
                    if constexpr (PairedV)
                        dst = &sp(get<0>(pxy(e)), PairedVLoad::column(int(get<1>(pxy(e)))));
                    *reinterpret_cast<__hg_fp8x2_storage_t *>(dst) =
                        flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(a, b));
                }
            } else {
                CUTE_UNROLL
                for (int e = 0; e < 8; e += 2) {
                    const int which = (e >> 1) & 1;
                    const float bias = LogP - (which ? running_max1 : running_max0);
                    const float a = exp2f(fmaf(scores(e), scale, bias));
                    const float b = exp2f(fmaf(scores(e + 1), scale, bias));
                    sums[which] += a + b;
                    auto *dst = &cp(e);
                    if constexpr (PairedV)
                        dst = &sp(get<0>(pxy(e)), PairedVLoad::column(int(get<1>(pxy(e)))));
                    *reinterpret_cast<__hg_fp8x2_storage_t *>(dst) =
                        flashmla::sparse_native_fp8::pack_e4m3_pair(make_float2(a, b));
                }
            }
            CUTE_UNROLL
            for (int delta = 1; delta <= 2; delta *= 2) {
                sums[0] += __shfl_xor_sync(0xffffffff, sums[0], delta);
                sums[1] += __shfl_xor_sync(0xffffffff, sums[1], delta);
            }
            normalizer0 = normalizer0 * alpha0 + sums[0];
            normalizer1 = normalizer1 * alpha1 + sums[1];
            // The ready barrier counts every producer and consumer warp. Its completion
            // already orders the P/alpha stores before PV reads; no local group wait is
            // needed now that the per-tile denominator reduction is gone.
            __syncwarp();
            __ppu_barrier_arrive(PReady + slot, Threads, 15u);
            if constexpr (!ConsumerPrefetch) {
                if (t + 1 < tiles) {
                    cp_async_wait<0>();
                    producer_sync<G>();
                }
            }
        }
        // Consumer-prefetch publishes KV through PrefetchedKvReady instead of
        // VReleased. Drain only barriers actually used by this schedule.
        if constexpr (Policy::DrainReleases && !ConsumerPrefetch) {
            constexpr int Pending = (Stages == 3) ? 2 : 1;
            for (int t = max(0, tiles - Pending); t < tiles; ++t)
                __ppu_barrier_sync(VReleased + (t & 1), Threads, 15u);
        }
        if ((lane & 3) == 0) {
            s.psum[wn * M + r0] = normalizer0;
            s.psum[wn * M + r1] = normalizer1;
            if (wn == 0) {
                s.max[r0] = running_max0;
                s.max[r1] = running_max1;
            }
        }
        producer_sync<G>();
        if (gt < M)
            s.sum[gt] = s.psum[gt] + s.psum[M + gt] + s.psum[2 * M + gt] + s.psum[3 * M + gt];
        // All producer warps have finished reading the final tile's maxima.
        if constexpr (TrackPeak) {
            if (wn == 0 && (lane & 3) == 0) {
                s.pmax[r0] = peak.p0;
                s.pmax[r1] = peak.p1;
            }
        }
    }

    template <int D, int Stages, int BM, int Rows = 1, bool Late = false, int SinkHeads = 0,
        int GatherLanes = 0, bool FusedWV = false>
    static __device__ __forceinline__ void consume(State s, cutlass::bfloat16_t *out, const float *sink,
        int length, float outscale, int active_heads = BM, const F8 *kv = nullptr, int kvrows = 0,
        uint8_t *wv = nullptr, float *wv_scale = nullptr) {
        constexpr int M = BM, G = (BM / 16) * 4 * 32, Threads = 2 * G;
        const int gt = role_lane<BM>(), lane = gt % 32, warp = COOP_UNIF(gt / 32),
                  mi = lane / 4;
        const int tiles = max(1, (length + N - 1) / N);
        MP<BM, Rows, PairedV> mp;
        auto tp = mp.get_slice(gt);
        auto shape = make_tensor(make_smem_ptr(s.k), Shape<Int<BM>, _512>{}, GenRowMajor{});
        auto acc = tp.partition_fragment_C(shape);
        clear(acc);
        auto xy = tp.partition_C(make_identity_tensor(Shape<Int<BM>, _512>{}));
        auto row_group = [&](int e) {
            if constexpr (Policy::FullHeadTile) {
                static_assert(Rows == 1, "Full-head schedule uses the original PV row layout");
                return ((e >> 3) % (M / 16)) * 2 + ((e >> 1) & 1);
            } else
                return int(get<0>(xy(e))) / 8;
        };
        auto rp = tp.partition_fragment_A(
            make_tensor(make_smem_ptr(s.p), Shape<Int<BM>, Int<Late ? 32 : 64>>{}, GenRowMajor{}));
        auto rv = tp.partition_fragment_B(make_tensor(
            make_smem_ptr(s.k), Layout<Shape<_512, Int<Late ? 32 : 64>>, Stride<_1, _512>>{}));
        auto sk = make_tensor(make_smem_ptr(s.k), LK<D>{});
        const int vr = (lane & 3) * 4 + ((lane >> 2) & 3), vc = (warp / Rows) * 16 + (lane >> 4) * 4;
        const int voff = int(
            reinterpret_cast<unsigned char *>(&sk(vr, vc)) - reinterpret_cast<unsigned char *>(s.k));
        if constexpr (ConsumerPrefetch) {
            static_assert(PairedV && !Late && Rows == 1);
            // Slot 1 is disjoint from the Q/slot 0 alias. Start its copy while
            // the producer loads Q into registers, then publish both KV slots.
            if (tiles > 1) {
                gather_kv_tile<D, Stages, BM, GatherLanes>(s, kv, kvrows, 1, gt);
                cp_async_fence();
            }
            __ppu_barrier_sync(QueryReleased, Threads, 15u);
            if (tiles > 1)
                cp_async_wait<0>();
            __ppu_barrier_sync(InitialKvReady, Threads, 15u);
        }
        for (int t = 0; t < tiles; t++) {
            const int slot = t & 1;
            __ppu_barrier_sync(PReady + slot, Threads, 15u);
            // Consumer-prefetch rescales after the first (zero) accumulator;
            // producer-prefetch retains its existing maximum-change policy.
            const bool rescale = ConsumerPrefetch ? t > 0
                : (Policy::FullHeadTile && BM == 16) || COOP_UNIF(s.flag[slot]);
            if (rescale) {
                float factors[M / 8];
                CUTE_UNROLL
                for (int j = 0; j < M / 8; j++)
                    factors[j] = s.alpha[slot * M + j * 8 + mi];
                CUTE_UNROLL
                for (int e = 0; e < size(acc); e++)
                    acc(e) *= factors[row_group(e)];
            }
            const int pt = COOP_UNIF(
                int(reinterpret_cast<uintptr_t>(s.p + slot * M * N) / 16) + (warp % Rows) * 64);
            auto load = [&](int k) {
                if constexpr (PairedV) {
                    CUTE_UNROLL
                    for (int n = 0; n < V / (G / (2 * Rows)); n += 2) {
                        PairedVLoad::load(
                            reinterpret_cast<uint32_t *>(&rv(0, n, Late ? 0 : k)),
                            reinterpret_cast<uint32_t *>(&rv(0, n + 1, Late ? 0 : k)),
                            s.k + (t % Stages) * N * D,
                            (warp / Rows) * 32 + (n / 2) * (G / Rows), k);
                    }
                } else {
                    CUTE_UNROLL
                    for (int n = 0; n < V / (G / (2 * Rows)); n++) {
                        const auto *vp =
                            reinterpret_cast<const unsigned char *>(s.k + (t % Stages) * N * D) +
                            n * (G / (2 * Rows)) * N + k * 2048 + voff;
                        auto *r = reinterpret_cast<uint32_t *>(&rv(0, n, Late ? 0 : k));
                        r[0] = ppu_mat_trans_b8(*reinterpret_cast<const uint32_t *>(vp));
                        r[1] = ppu_mat_trans_b8(*reinterpret_cast<const uint32_t *>(vp + 1024));
                        r[2] = ppu_mat_trans_b8(*reinterpret_cast<const uint32_t *>(vp + 8));
                        r[3] = ppu_mat_trans_b8(*reinterpret_cast<const uint32_t *>(vp + 1032));
                    }
                }
                CUTE_UNROLL
                for (int m = 0; m < M / (16 * Rows); m++)
                    COOP_LDM(reinterpret_cast<uint32_t *>(&rp(0, m, Late ? 0 : k)),
                        pt + m * Rows * 64 + k * 2, 1, 32);
            };
            if constexpr (Late) {
                CUTE_UNROLL
                for (int k = 0; k < 2; k++) {
                    load(k);
                    __ppu_sched_bound();
                    if (k == 1)
                        __ppu_barrier_arrive(VReleased + slot, Threads, 15u);
                    gemm(mp, rp(_, _, 0), rv(_, _, 0), acc);
                    __ppu_sched_bound();
                }
            } else {
                load(0);
                load(1);
                __ppu_sched_bound();
                if constexpr (ConsumerPrefetch) {
                    constexpr int Fragments = V / (G / (2 * Rows));
                    CUTE_UNROLL
                    for (int n = 0; n < Fragments; ++n) {
                        gemm(mp, rp(_, 0, 0), rv(_, n, 0), acc(_, 0, n));
                        if (n == Fragments / 2 - 1 && t + 2 < tiles) {
                            // PV Cross-cut: release half of the first K32 V
                            // fragment before issuing the next KV gather. All
                            // consumer warps must finish their V reads before
                            // any warp overwrites the shared slot.
                            __ppu_barrier_sync(ConsumerGatherReady, G, 15u);
                            gather_kv_tile<D, Stages, BM, GatherLanes>(s, kv, kvrows, t + 2, gt);
                            cp_async_fence();
                        }
                    }
                    gemm(mp, rp(_, _, 1), rv(_, _, 1), acc);
                    if (t + 2 < tiles) {
                        cp_async_wait<0>();
                        __ppu_barrier_arrive(PrefetchedKvReady + slot, Threads, 15u);
                    }
                } else {
                    __ppu_barrier_arrive(VReleased + slot, Threads, 15u);
                    CUTE_UNROLL
                    for (int k = 0; k < 2; k++)
                        gemm(mp, rp(_, _, k), rv(_, _, k), acc);
                }
            }
        }
        __ppu_barrier_sync(0, Threads, 15u);
        float inv[M / 8];
        CUTE_UNROLL
        for (int j = 0; j < M / 8; j++) {
            const int row = j * 8 + mi;
            float sum = s.sum[row];
            if constexpr (Policy::FullHeadTile) {
                if (sink)
                    sum += exp2f(sink[row] * 1.4426950408889634f - s.max[row] + LogP);
            } else {
                if (sink && row < active_heads)
                    sum += exp2f(sink[SinkHeads ? row % SinkHeads : row] * 1.4426950408889634f - s.max[row] + LogP);
            }
            inv[j] = (sum > 0 && sum == sum) ? outscale / sum : 0.f;
        }
        if constexpr (PairedV)
            PairedVLoad::restore_output(acc);
        if constexpr (D == 576 && BM == 16 && PairedV && !Policy::FullHeadTile) {
            if (wv) {
                // One WV group per token. The four PV warps own all output
                // channels and can reuse the retired KV storage for reduction.
                float amax = 0.f;
                CUTE_UNROLL
                for (int e = 0; e < size(acc); ++e) {
                    if (get<0>(xy(e)) >= 8) continue;
                    acc(e) *= inv[0];
                    amax = fmaxf(amax, fabsf(acc(e)));
                }
                auto *partial = reinterpret_cast<unsigned *>(s.k);
                const unsigned local = __reduce_max_sync(0xffffffffu, __float_as_uint(amax));
                if (lane == 0) partial[warp] = local;
                __ppu_barrier_sync(ConsumerGatherReady, G, 15u);
                const float peak = __uint_as_float(__reduce_max_sync(0xffffffffu, partial[lane & 3]));
                const float sf = fmaxf(peak, 1.e-4f) / 448.f;
                if (gt == 0) *wv_scale = sf;
                const float inv_sf = 1.f / sf;
                CUTE_UNROLL
                for (int e = 0; e < size(acc); e += 2) {
                    const int row = get<0>(xy(e));
                    if (row >= 8) continue;
                    const int col = PairedVLoad::column(int(get<1>(xy(e))));
                    const int offset = (col / 32) * 256 + row * 32 + col % 32;
                    *reinterpret_cast<uint16_t *>(wv + offset) = pack_e4m3_pair(
                        make_float2(acc(e) * inv_sf, acc(e + 1) * inv_sf));
                }
                return;
            }
        }
        if constexpr (FusedWV && D == 576 && BM == 32 && PairedV && !Policy::FullHeadTile) {
            if (wv) {
                const int groups = active_heads >> 3;
                auto *partial = reinterpret_cast<unsigned *>(s.k);
                auto *inverses = reinterpret_cast<float *>(s.k + 128);
                for (int g = 0; g < groups; ++g) {
                    float amax = 0.f;
                    CUTE_UNROLL
                    for (int e = 0; e < size(acc); ++e) {
                        if (row_group(e) == g)
                            amax = fmaxf(amax, fabsf(acc(e) * inv[row_group(e)]));
                    }
                    const unsigned local = __reduce_max_sync(0xffffffffu, __float_as_uint(amax));
                    if (lane == 0) partial[g * 8 + warp] = local;
                }
                __ppu_barrier_sync(ConsumerGatherReady, G, 15u);
                if (warp < groups) {
                    const float peak = __uint_as_float(
                        __reduce_max_sync(0xffffffffu, partial[warp * 8 + (lane & 7)]));
                    if (lane == 0) {
                        const float sf = fmaxf(peak, 1.e-4f) / 448.f;
                        wv_scale[warp] = sf;
                        inverses[warp] = 1.f / sf;
                    }
                }
                __ppu_barrier_sync(ConsumerGatherReady, G, 15u);
                CUTE_UNROLL
                for (int e = 0; e < size(acc); e += 2) {
                    const int row = get<0>(xy(e));
                    if (row >= active_heads) continue;
                    const int col = PairedVLoad::column(int(get<1>(xy(e))));
                    const int g = row >> 3;
                    const int offset = g * 4096 + (col / 32) * 256 + (row & 7) * 32 + (col & 31);
                    const float f = inv[row_group(e)];
                    const float inv_sf = inverses[g];
                    *reinterpret_cast<uint16_t *>(wv + offset) = pack_e4m3_pair(
                        make_float2((acc(e) * f) * inv_sf, (acc(e + 1) * f) * inv_sf));
                }
                return;
            }
        }
        CUTE_UNROLL
        for (int e = 0; e < size(acc); e += 2) {
            if constexpr (!Policy::FullHeadTile) {
                if (get<0>(xy(e)) >= active_heads)
                    continue;
            }
            const float f = inv[row_group(e)];
            cutlass::bfloat16_t a(acc(e) * f), b(acc(e + 1) * f);
            uint32_t packed = uint32_t(reinterpret_cast<uint16_t &>(a)) |
                              (uint32_t(reinterpret_cast<uint16_t &>(b)) << 16);
            const int col = int(get<1>(xy(e)));
            *reinterpret_cast<uint32_t *>(out + get<0>(xy(e)) * V +
                (PairedV ? PairedVLoad::column(col) : col)) = packed;
        }
    }
};

} // namespace flashmla::sparse_native_fp8::ws

#endif // __HGGCCC__
