#pragma once

// Warp-specialized persistent sparse/fused MLA prefill kernel (+ single-wave small/mid-Q
// fast paths for H_Q == 64, topk <= 128) for ZW-M890P (ppu_15).
//
// Execution model (WIPC persistent engine: 512 threads = 2 warpgroups of 8 warps each,
// 1 CTA/CU, 3-bank TSM):
//   - WG0 (threads 0..255): Loads Q (plus 1-tile TSM Q-RoPE when FUSED) into registers,
//     issues initial KV[0..2], computes exact pre-RoPE Q-RMSNorm in registers via 14 Tensor-Cell
//     MMAs when ENABLE_NORM, runs QK GEMM + lazy8 online softmax, writes BF16 P tiles into
//     smem.sP[s], writes final lse/max_logits directly to GMEM, and publishes sSinkScale into
//     the 4-slot q_ring.
//   - WG1 (threads 256..511): Runs 1:1 interleaved PV GEMM into FP32 accumulators (rO_lo, rO_hi),
//     prefetches KV[t+3] and next-query KV[0]. FP8 channel4096, D512 H64/H128 sparse BF16
//     and long D576 sparse BF16 store directly from registers. Other epilogues use shared memory.
//
// Small/mid-Q & single-wave fast paths (H_Q == 64, HEAD_DIM == 512):
//   - smallq_kernel: single-wave H16 (256t) / H32 (512t) / H64 (512t) for s_q <= num_sm, topk <= 128.
//   - smallq_1b_kernel: single-bank H64 (512t, preloaded Q + 5-deep QK + 8-slot V/pa-primed PV)
//     for s_q <= num_sm and (s_kv <= 64 || topk <= 64), with compact cold dup-index fallback.
//   - wipc_swa_ctg_kernel: two-panel SWA with next-query Q prefetch for
//     mid-size grids and long variable-length 128-token windows.
//   - wipc_singleq_kernel: single-wave WIPC (512t, 28.2 KiB < 32 KiB) for s_q <= num_sm, topk > 128,
//     overlapping WG1 KV1 preload and WG0 KV2 preload behind startup & QK0.
//
// Pipeline synchronization:
//   - Barrier 13 locks WG0 and WG1 180 deg out of phase (WG0 SM(t) || WG1 PV(t-1),
//     WG0 QK(t+1) || WG1 issue_kv(t+3)). D512 and the narrow-offset D576 H64/H128
//     schedules use barrier 13 with kTsmBarFc for steady-state sP[s] visibility.
//     D512 H64/H128 and narrow D576 H128 can signal it near the end of QK after startup.
//     Other D576 schedules use non-blocking per-bank arrivals during QK.
//
// Named barrier allocation:
//   0..2  : WG0 -> WG1  sP[s] ready, including final scale unless using 12 (512 threads)
//   3..5  : WG1 -> WG0  bank[s] free / prefetched KV[t+3] or next-query KV[0] ready (512 threads)
//   6     : WG0 intra-WG TSM sync (256 threads)
//   7     : WG1 intra-WG TSM sync (256 threads)
//   8..11 : WG0 64-thread cross-N softmax / Q-norm reduction per warp_m (0..3)
//   12,14 : CTA initialization, then alternating output-scale ready barriers for overlapped final PV (512 threads)
//   13    : WG0 <-> WG1 180-deg anti-phase lock & steady-state sP[s] fence (512 threads)

#include <hggc.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <type_traits>
#include <unordered_set>

#include "kerutils/common/common.h"
#include "kerutils/host/hardware_info.h"
#include "prefill/sparse/config.h"
#include "sparse/fused_v41_hs64.cuh"
#include "kerutils/common/api_compat.h"

#if defined(TORCH_CHECK)
#define FLASH_MLA_WIPC_HGGC_CHECK(expr)                                             \
    do {                                                                            \
        const hggcError_t err_ = (expr);                                            \
        TORCH_CHECK(err_ == hggcSuccess, "HGGC error: ", hggcGetErrorString(err_)); \
    } while (0)
#else
#define FLASH_MLA_WIPC_HGGC_CHECK(expr) CHECK_CUDA(expr)
#endif

namespace cute {

#if ACOMPUTE_VERSION >= 10500
struct WipcTsmPUnit16 {
    CUTE_HOST_DEVICE static void copy(
        void* dst, void* base, unsigned coord_w, unsigned coord_h,
        unsigned cube = 0, unsigned stage = 0) {
#if defined(__HGGC_ARCH__) && ACOMPUTE_VERSION >= 10500
        const unsigned base_u = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base)) >> 4;
        const unsigned units = base_u + 512u * (cube + stage) + coord_h * 8u + (coord_w >> 3);
        PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, false, false>()(
            reinterpret_cast<int*>(dst), static_cast<int>(units), 1, 64, 0);
#else
        CUTE_RUNTIME_ASSERT("WipcTsmPUnit16 requires PPU1.5");
#endif
    }
};

template <>
struct Copy_Traits<WipcTsmPUnit16>
    : Copy_Traits<PPU_TSM_LD_SWZL<cutlass::bfloat16_t, 64, 64, false, false, 1>> {
    template <class Coord, int... Is>
    CUTE_HOST_DEVICE void unpack(void* dst, void* base, Coord const& coord, seq<Is...>) const {
        WipcTsmPUnit16::copy(dst, base, static_cast<unsigned>(get<Is>(coord))...);
    }
    template <class TS, class LS, class TD, class LD>
    CUTE_HOST_DEVICE friend void copy_unpack(
        Copy_Traits const& traits, Tensor<TS, LS> const& src, Tensor<TD, LD>& dst) {
        static_assert(is_mix_iterator<typename TS::iterator>::value);
        traits.unpack(raw_pointer_cast(dst.data()), src.data().ptr_.get(),
                      src.data().coord_, tuple_seq<decltype(src.data().coord_)>{});
    }
};

template <bool Swap, bool Trans, int OddTile>
struct WipcTsmPairedUnit16 {
    CUTE_HOST_DEVICE static void copy(
        void* dst, void* base, unsigned coord0, unsigned coord1,
        unsigned cube = 0, unsigned stage = 0) {
#if defined(__HGGC_ARCH__) && ACOMPUTE_VERSION >= 10500
        const unsigned h = Trans ? coord0 : coord1;
        const unsigned w = Trans ? coord1 : coord0;
        const unsigned stg = cube + stage;
        const unsigned base_u = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base)) >> 4;
        unsigned units = base_u + 512u * (stg & ~1u);
        int lbo, sbo;
        if constexpr (Trans) {
            units += (stg & 1u) + h * 16u + (w >> 3);
            lbo = 128;
            sbo = 64;
        } else if (stg == OddTile) {
            units += (stg & 1u) * 128u + h * 8u + (w >> 3);
            lbo = Swap ? 64 : 1;
            sbo = Swap ? 1 : 64;
        } else {
            units += (stg & 1u) + h * 16u + (w >> 3);
            lbo = 64;
            sbo = 128;
            if constexpr (Swap) sbo += (stg & 1u) ? -1 : 1;
            else                lbo += (stg & 1u) ? -1 : 1;
        }
        PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, Trans, false>()(
            reinterpret_cast<int*>(dst), static_cast<int>(units), lbo, sbo, 0);
#else
        CUTE_RUNTIME_ASSERT("WipcTsmPairedUnit16 requires PPU1.5");
#endif
    }
};

template <bool Swap, bool Trans, int OddTile>
struct Copy_Traits<WipcTsmPairedUnit16<Swap, Trans, OddTile>>
    : Copy_Traits<PPU0015_TSM_LD_SWZL_CVT<cutlass::bfloat16_t, 16, 64, 64, 128, Swap, Trans, 1, true, OddTile>> {
    template <class Coord, int... Is>
    CUTE_HOST_DEVICE void unpack(void* dst, void* base, Coord const& coord, seq<Is...>) const {
        WipcTsmPairedUnit16<Swap, Trans, OddTile>::copy(dst, base, static_cast<unsigned>(get<Is>(coord))...);
    }
    template <class TS, class LS, class TD, class LD>
    CUTE_HOST_DEVICE friend void copy_unpack(
        Copy_Traits const& traits, Tensor<TS, LS> const& src, Tensor<TD, LD>& dst) {
        static_assert(is_mix_iterator<typename TS::iterator>::value);
        traits.unpack(raw_pointer_cast(dst.data()), src.data().ptr_.get(),
                      src.data().coord_, tuple_seq<decltype(src.data().coord_)>{});
    }
};
#endif

} // namespace cute

namespace flashmla::sparse_prefill::wipc {

using InputT       = cutlass::bfloat16_t;
using FusedParams  = flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::Params;
using FusedFwdMode = flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::FwdMode;
using OutputFormat = flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::OutputFormat;

struct WipcParams {
    int s_q;
    int s_kv;
    int h_q;
    int topk;
    float scale_softmax_log2;
    float rms_norm_eps;
    const void* __restrict__ q_ptr;
    const void* __restrict__ k_ptr;
    const int32_t* __restrict__ indices_ptr;
    const int32_t* __restrict__ topk_len_ptr;
    const float* __restrict__ attn_sink_ptr;
    const int32_t* __restrict__ token_positions;
    const float* __restrict__ cos_sin_cache;
    uint8_t* __restrict__ out_ptr;
    uint32_t* __restrict__ out_sf;
    float* __restrict__ max_logits;
    float* __restrict__ lse;
    int64_t stride_q_s_q;
    int64_t stride_q_h_q;
    uint32_t stride_kv_u32;
    bool per_token_scale;
    int64_t stride_kv_bytes;
    int64_t stride_indices_s_q;
    int64_t stride_out_sf_token;
    int64_t stride_out_sf_group;
    int64_t stride_out_sf_word;
};

template <int HEAD_DIM, bool FUSED, bool ENABLE_NORM, bool PER_TOKEN_SCALE, int H_Q_STATIC>
struct alignas(8192) WipcSmemPlan {
    static_assert(HEAD_DIM == 512 || HEAD_DIM == 576);
    static constexpr uint32_t kBankElems  = 64u * HEAD_DIM;
    static constexpr uint32_t kBankStride = kBankElems * sizeof(InputT);
    static constexpr uint32_t kSPBase     = 3u * kBankStride;
    static constexpr int kHeadDim = HEAD_DIM;

    cute::array_aligned<InputT, 3 * kBankElems, 8192> bank;
    cute::array_aligned<InputT, 3 * 64 * 64, 8192> sP;
    alignas(16) float sScale[3][64];
    alignas(16) float sSinkScale[4][64];
    alignas(16) float sRope[4][64];
    alignas(16) float sSink[64];
    alignas(16) float2 sCrossN[2][32];
    alignas(16) float2 sCrossN_L[2][32];
    alignas(16) uint8_t sValid[3][64];
    alignas(16) uint64_t sHasInvalid[3];
    alignas(16) uint32_t sNeedScale[3];
    alignas(16) float sSinkHi[H_Q_STATIC == 128 ? 64 : 1];
    alignas(16) float sGroupPartials[PER_TOKEN_SCALE ? 32 : 1];
    alignas(16) float sQNorm[ENABLE_NORM ? 4 : 1][64];
};

static_assert(sizeof(WipcSmemPlan<512, false, false, false, 64>)  <= 262144);
static_assert(sizeof(WipcSmemPlan<512, true,  false, false, 64>)  <= 262144);
static_assert(sizeof(WipcSmemPlan<512, true,  true,  true,  128>) <= 262144);
static_assert(sizeof(WipcSmemPlan<576, false, false, false, 128>) <= 262144);
static_assert(sizeof(WipcSmemPlan<576, true,  false, true,  128>) <= 262144);
using WipcSmemPlan512Check = WipcSmemPlan<512, true, false, false, 128>;
using WipcSmemPlan576Check = WipcSmemPlan<576, true, false, true,  128>;
static_assert(offsetof(WipcSmemPlan512Check, sP) == WipcSmemPlan512Check::kSPBase);
static_assert(offsetof(WipcSmemPlan576Check, sP) == WipcSmemPlan576Check::kSPBase);

inline bool wipc_kv_fits_i32(int s_kv, int d_qk, uint64_t stride_kv_bytes) {
    const uint64_t row_bytes = static_cast<uint64_t>(d_qk) * sizeof(InputT);
    constexpr uint64_t kMaxI32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    if (row_bytes > kMaxI32) return false;
    if (s_kv <= 1 || stride_kv_bytes == 0) return true;
    return stride_kv_bytes <= (kMaxI32 - row_bytes) / static_cast<uint64_t>(s_kv - 1);
}

template <int HEAD_DIM>
inline bool wipc_kv_needs_i64(int s_kv, int64_t stride_kv_s_kv) {
    if (s_kv <= 1 || stride_kv_s_kv <= 0) return false;
    const uint64_t stride_kv_bytes = static_cast<uint64_t>(stride_kv_s_kv) * sizeof(InputT);
    return !wipc_kv_fits_i32(s_kv, HEAD_DIM, stride_kv_bytes);
}

inline bool wipc_scale_valid(float sm_scale_log2) {
    return std::isfinite(sm_scale_log2) && sm_scale_log2 > 0.0f;
}

template <auto KernelFn>
inline void launch_wipc_kernel(
    int grid, int block, size_t smem_bytes, int device, hggcStream_t stream, const WipcParams& wp)
{
    static std::atomic<uint64_t> configured_mask{0};
    auto fn = KernelFn;
    if (device >= 0 && device < 64) {
        const uint64_t bit = uint64_t(1) << device;
        if ((configured_mask.load(std::memory_order_acquire) & bit) == 0) {
            FLASH_MLA_WIPC_HGGC_CHECK(hggcFuncSetAttribute(fn, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
            configured_mask.fetch_or(bit, std::memory_order_release);
        }
    } else if (device >= 64) {
        static std::mutex attr_mutex;
        static std::unordered_set<int> configured_devices;
        std::lock_guard<std::mutex> lock(attr_mutex);
        if (configured_devices.insert(device).second) {
            FLASH_MLA_WIPC_HGGC_CHECK(hggcFuncSetAttribute(fn, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        }
    } else {
        FLASH_MLA_WIPC_HGGC_CHECK(hggcFuncSetAttribute(fn, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    }
    fn<<<dim3(grid, 1, 1), block, smem_bytes, stream>>>(wp);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template <int HEAD_DIM>
inline bool can_launch_wipc_fused(const FusedParams& p) {
    static_assert(HEAD_DIM == 512 || HEAD_DIM == 576);
    const bool fmt_ok = (p.output_format == OutputFormat::FP8)
        || (p.output_format == OutputFormat::BF16 && !p.per_token_scale);
    const bool aligned_q = (reinterpret_cast<uintptr_t>(p.q) & 15u) == 0
        && (p.s_q <= 1 || (p.stride_q_s_q >= 0 && (p.stride_q_s_q % 8) == 0));
    const bool aligned_kv = (p.s_kv == 0)
        || ((reinterpret_cast<uintptr_t>(p.kv) & 15u) == 0
            && (p.s_kv == 1 || (p.stride_kv_s_kv >= 0 && (p.stride_kv_s_kv % 8) == 0)));
    const bool aligned_rope = (reinterpret_cast<uintptr_t>(p.cos_sin_cache) & 15u) == 0;
    const bool aligned_out = (reinterpret_cast<uintptr_t>(p.out_fp8) & 15u) == 0;
    const bool tasks_ok = p.s_q >= 1 && (p.h_q == 64 || p.h_q == 128)
        && int64_t(p.s_q) * (p.h_q / 64) <= std::numeric_limits<int>::max();
    return p.arch == 89
        && p.mode == FusedFwdMode::Prefill
        && tasks_ok
        && p.s_kv >= 0
        && p.topk >= 0 && p.topk <= std::numeric_limits<int>::max() - 63
        && p.d_qk == HEAD_DIM
        && p.wv_group_size == 8
        && p.n_wv_group == p.h_q / 8
        && fmt_ok
        && aligned_q
        && aligned_kv
        && (aligned_rope || (HEAD_DIM == 576 && p.h_q == 64))
        && aligned_out
        && wipc_scale_valid(p.sm_scale_log2);
}

inline WipcParams make_wipc_fused_params(const FusedParams& p) {
    WipcParams wp{};
    wp.s_q                 = p.s_q;
    wp.s_kv                = p.s_kv;
    wp.h_q                 = p.h_q;
    wp.topk                = p.topk;
    wp.scale_softmax_log2  = p.sm_scale_log2;
    wp.rms_norm_eps        = p.rms_norm_eps;
    wp.q_ptr               = p.q;
    wp.k_ptr               = p.kv;
    wp.indices_ptr         = p.indices;
    wp.topk_len_ptr        = p.topk_length;
    wp.attn_sink_ptr       = p.attn_sink;
    wp.token_positions     = p.token_positions;
    wp.cos_sin_cache       = p.cos_sin_cache;
    wp.out_ptr             = p.out_fp8;
    wp.out_sf              = p.out_sf;
    wp.per_token_scale     = p.per_token_scale;
    wp.max_logits          = p.max_logits;
    wp.lse                 = p.lse;
    wp.stride_q_s_q        = p.stride_q_s_q;
    wp.stride_q_h_q        = p.d_qk;
    wp.stride_kv_bytes     = p.s_kv > 1 ? static_cast<int64_t>(p.stride_kv_s_kv) * sizeof(InputT) : int64_t(0);
    wp.stride_kv_u32       = p.s_kv > 1 ? static_cast<uint32_t>(wp.stride_kv_bytes) : 0u;
    wp.stride_indices_s_q  = p.stride_indices_s_q;
    wp.stride_out_sf_token = p.stride_out_sf_token;
    wp.stride_out_sf_group = p.stride_out_sf_group;
    wp.stride_out_sf_word  = p.stride_out_sf_word;
    return wp;
}

template <int HEAD_DIM>
inline bool can_launch_wipc_sparse(const SparsePrefillParams& p) {
    static_assert(HEAD_DIM == 512 || HEAD_DIM == 576);
    const bool aligned_q = (reinterpret_cast<uintptr_t>(p.q) & 15u) == 0
        && (p.s_q <= 1 || (p.stride_q_s_q >= 0 && (p.stride_q_s_q % 8) == 0))
        && p.stride_q_h_q >= 0 && (p.stride_q_h_q % 8) == 0;
    const bool aligned_kv = (p.s_kv == 0)
        || ((reinterpret_cast<uintptr_t>(p.kv) & 15u) == 0
            && (p.s_kv == 1 || (p.stride_kv_s_kv >= 0 && (p.stride_kv_s_kv % 8) == 0)));
    const bool aligned_out = (reinterpret_cast<uintptr_t>(p.out) & 15u) == 0;
    const bool partial_v32 = HEAD_DIM == 576 && p.topk == 2048 &&
        is_v32_partial_head_count(p.h_q) && !p.attn_sink && !p.topk_length;
    const bool tasks_ok = p.s_q >= 1 && (partial_v32 || (p.h_q >= 64 && p.h_q % 64 == 0))
        && int64_t(p.s_q) * ((int64_t(p.h_q) + 63) / 64) <= std::numeric_limits<int>::max();
    return tasks_ok
        && p.h_kv == 1
        && p.s_kv >= 0
        && p.topk >= 0 && p.topk <= std::numeric_limits<int>::max() - 63
        && p.d_qk == HEAD_DIM
        && p.d_v == 512
        && aligned_q
        && aligned_kv
        && aligned_out
        && wipc_scale_valid(p.sm_scale_div_log2);
}

inline WipcParams make_wipc_sparse_params(const SparsePrefillParams& p) {
    WipcParams wp{};
    wp.s_q                 = p.s_q;
    wp.s_kv                = p.s_kv;
    wp.h_q                 = p.h_q;
    wp.topk                = p.topk;
    wp.scale_softmax_log2  = p.sm_scale_div_log2;
    wp.rms_norm_eps        = 0.0f;
    wp.q_ptr               = p.q;
    wp.k_ptr               = p.kv;
    wp.indices_ptr         = p.indices;
    wp.topk_len_ptr        = p.topk_length;
    wp.attn_sink_ptr       = p.attn_sink;
    wp.token_positions     = nullptr;
    wp.cos_sin_cache       = nullptr;
    wp.out_ptr             = reinterpret_cast<uint8_t*>(p.out);
    wp.out_sf              = nullptr;
    wp.max_logits          = reinterpret_cast<float*>(p.max_logits);
    wp.lse                 = reinterpret_cast<float*>(p.lse);
    wp.stride_q_s_q        = p.stride_q_s_q;
    wp.stride_q_h_q        = p.stride_q_h_q;
    wp.stride_kv_bytes     = p.s_kv > 1 ? static_cast<int64_t>(p.stride_kv_s_kv) * sizeof(InputT) : int64_t(0);
    wp.stride_kv_u32       = p.s_kv > 1 ? static_cast<uint32_t>(wp.stride_kv_bytes) : 0u;
    wp.stride_indices_s_q  = p.stride_indices_s_q;
    wp.stride_out_sf_token = 0;
    wp.stride_out_sf_group = 0;
    wp.stride_out_sf_word  = 0;
    return wp;
}


#if ACOMPUTE_VERSION >= 10500

using namespace cute;

template <int HEAD_DIM>
using BaseT = flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64Traits<
    false, flashmla::dsa::hs64::Hs64PrefillTraits<HEAD_DIM, 89, true, false>, true, false, false>;

using Base512 = BaseT<512>;
using TiledMmaQK         = typename Base512::TiledMma;
using TiledMmaPV         = typename Base512::TiledMmaPV;
// A single partial head tile splits columns across all eight PV warps.
// Keep the 64-row QK layout, but round the PV work up only to the MMA height.
template <int Heads>
inline constexpr int kPvRowsFor = Heads > 0 && Heads <= 48 ? (Heads + 15) / 16 * 16 : 64;
using TiledMmaPV1x8      = TiledMMA<typename Base512::MMA_Atom_Arch,
    Layout<Shape<_1, _8, _1>>, Tile<_16, _128, _16>>;
using SmemCopyAtomQU16   = Copy_Atom<WipcTsmPairedUnit16<false, false, 8>, InputT>;
using SmemCopyAtomKU16   = Copy_Atom<WipcTsmPairedUnit16<true,  false, 8>, InputT>;
using SmemCopyAtomKTail  = Copy_Atom<WipcTsmPairedUnit16<true,  false, 0>, InputT>;
using SmemCopyAtomPU16   = Copy_Atom<WipcTsmPUnit16, InputT>;
using SmemCopyAtomVtU16  = Copy_Atom<WipcTsmPairedUnit16<true,  true, -1>, InputT>;
using SmemCopyAtomS      = typename Base512::SmemCopyAtomS;

template <int HEAD_DIM>
using SmemLayoutQ_T      = typename BaseT<HEAD_DIM>::SmemLayoutQ;
using SmemLayoutKHalf    = typename Base512::SmemLayoutKHigh4;
using SmemLayoutKTail    = decltype(tile_to_shape(
    typename Base512::SmemLayoutAtomK_Direct{}, Shape<_64, _64>{}));
using SmemLayoutVtHalf   = typename Base512::SmemLayoutVtHigh4;
using SmemLayoutP        = typename Base512::SmemLayoutP0;

using SmemLayoutAtomO_BCFree = decltype(
    composition(Swizzle<3, 2, 4>{},
                Layout<Shape<_8, _64>, Stride<_64, _1>>{}));
using SmemLayoutOHalf = decltype(tile_to_shape(
    SmemLayoutAtomO_BCFree{}, Shape<_64, _256>{}));

static constexpr unsigned int kTsmBarFc  = 1u;
static constexpr unsigned int kConsBarFc = 0u;
static constexpr uint32_t kHalfStride    = 32768u;
static constexpr uint32_t kSPStride      = 8192u;

__forceinline__ __device__ int load_seqlen_k(const WipcParams& params, int batch_idx) {
    return __ppu_read_firstlane(params.s_kv <= 0 ? 0 : max(0,
        params.topk_len_ptr != nullptr ? min(params.topk, __ldg(params.topk_len_ptr + batch_idx)) : params.topk));
}

__forceinline__ __device__ bool is_pos_finite(float x) {
    return static_cast<uint32_t>(__float_as_uint(x) - 1u) < 0x7f7fffffu;
}

__forceinline__ __device__ float2 wg1_orope_rot(float a, float b, float fac, float c, float s) {
    float2 sc = __fmul2_rn(float2{a, b}, float2{fac, fac});
    sc.x = (sc.x == sc.x) ? sc.x : 0.0f;
    sc.y = (sc.y == sc.y) ? sc.y : 0.0f;
    return {sc.x * c - sc.y * s, sc.x * s + sc.y * c};
}

struct Block32Multiplier {
    uint32_t exponent;
    float inverse;
    bool folded;
};

__forceinline__ __device__ Block32Multiplier block32_multiplier(float raw_amax, float sf_eff) {
    const bool finite_ok = (__float_as_uint(raw_amax) < 0x7f800000u);
    const float amax = fmaxf(1e-4f, raw_amax * sf_eff);

    const auto scale = flashmla::fused_norm_rope_attn_rope_cast_fwd::output::block32_scale(
        amax, OutputFormat::FP8);
    const uint32_t bits = __float_as_uint(sf_eff);
    // Scaling by 2^(127 - exponent) preserves the mantissa for normal inputs
    // and results. Otherwise retain the explicit multiply and NaN cleanup.
    const uint32_t folded = bits + ((127u - scale.exponent) << 23);
    const bool use_fold = (bits - 0x00800000u < 0x7f000000u) &&
        (folded - 0x00800000u < 0x7f000000u) && finite_ok && amax < INFINITY;
    const float scale_inv = use_fold ? __uint_as_float(folded) : scale.inverse;
    return {scale.exponent, scale_inv, use_fold};
}

__forceinline__ __device__ void wg1_quant_store_fp8_b32(
    float (&cur)[32], float sf_eff, uint4* out_lane, uint32_t* sf_dst, int in_group)
{
    float a0 = fabsf(cur[0]), a1 = fabsf(cur[1]), a2 = fabsf(cur[2]), a3 = fabsf(cur[3]);
    #pragma unroll
    for (int i = 4; i < 32; i += 4) {
        a0 = fmaxf(a0, fabsf(cur[i]));
        a1 = fmaxf(a1, fabsf(cur[i + 1]));
        a2 = fmaxf(a2, fabsf(cur[i + 2]));
        a3 = fmaxf(a3, fabsf(cur[i + 3]));
    }
    const float raw_amax = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
    const auto scale = block32_multiplier(raw_amax, sf_eff);
    const float scale_inv = scale.inverse;
    if (__builtin_expect(!scale.folded, 0)) {
        #pragma unroll
        for (int i = 0; i < 32; i += 2) {
            const float2 p = __fmul2_rn(float2{cur[i], cur[i + 1]}, float2{sf_eff, sf_eff});
            cur[i]     = (p.x == p.x) ? p.x : 0.0f;
            cur[i + 1] = (p.y == p.y) ? p.y : 0.0f;
        }
    }
    alignas(16) uint32_t packed_u32[8];
    #pragma unroll
    for (int i = 0; i < 32; i += 4) {
        const float2 m = {scale_inv, scale_inv};
        const float2 lo = __fmul2_rn(float2{cur[i], cur[i + 1]}, m);
        const float2 hi = __fmul2_rn(float2{cur[i + 2], cur[i + 3]}, m);
        const int upper = __ppu_f322e4m3_rtte(hi.x, hi.y, 0, 0);
        packed_u32[i >> 2] = static_cast<uint32_t>(__ppu_f322e4m3_rtte(lo.x, lo.y, upper, 1));
    }
    __stcs(out_lane + 0, reinterpret_cast<const uint4*>(packed_u32)[0]);
    __stcs(out_lane + 1, reinterpret_cast<const uint4*>(packed_u32)[1]);

    // Four adjacent lanes own distinct UE8M0 bytes of the same scale word.
    reinterpret_cast<uint8_t*>(sf_dst)[in_group & 3] = uint8_t(scale.exponent);
}

__forceinline__ __device__ int adv_stage(int s, int step_s) {
    int n = s + step_s;
    return __ppu_read_firstlane(n >= 3 ? (n - 3) : n);
}

__forceinline__ __device__ InputT* smem_ptr_u(uint32_t off) {
    extern __shared__ char smem_raw[];
    const uint32_t base = __ppu_read_firstlane(
        cute::cast_smem_ptr_to_uint(smem_raw) + __ppu_read_firstlane(off));
    return reinterpret_cast<InputT*>(__cvta_shared_to_generic(base));
}

__forceinline__ __device__ auto make_sK_half(uint32_t off) {
    return make_tensor(make_smem_ptr(smem_ptr_u(off)), SmemLayoutKHalf{});
}
__forceinline__ __device__ auto make_sK_tail(uint32_t off) {
    return make_tensor(make_smem_ptr(smem_ptr_u(off)), SmemLayoutKTail{});
}
__forceinline__ __device__ auto make_sV_half(uint32_t off) {
    return make_tensor(make_smem_ptr(smem_ptr_u(off)), SmemLayoutVtHalf{});
}
__forceinline__ __device__ auto make_sP_buf(uint32_t off) {
    return make_tensor(make_smem_ptr(smem_ptr_u(off)), SmemLayoutP{});
}

template <int HEAD_DIM, int H_Q_STATIC, int TILE_START, int TILE_COUNT, bool LOAD_ROPE,
          bool SCALAR_ROPE = false, typename SmemPlan>
__forceinline__ __device__ void issue_load_q_fused_tiles(
    const WipcParams& params, int batch_idx, int h_offset, int tok_pos, int q_ring,
    uint32_t bank_off, SmemPlan& smem, int tid_wg)
{
    if constexpr (LOAD_ROPE) {
        if constexpr (SCALAR_ROPE) {
            // A contiguous FP32 RoPE view may start between vector boundaries.
            if (tid_wg < 64) {
                const float* rope = params.cos_sin_cache + int64_t(tok_pos) * 64 + tid_wg;
                __ppu_pipeline_memcpy_async_zfill(smem.sRope[q_ring] + tid_wg, rope, 4, 0, 4);
            }
        } else if (tid_wg < 16) {
            const float* rope = params.cos_sin_cache + int64_t(tok_pos) * 64 + tid_wg * 4;
            __ppu_pipeline_memcpy_async_zfill(smem.sRope[q_ring] + tid_wg * 4, rope, 16, 0, 4);
        }
    }
    const auto* src = static_cast<const InputT*>(params.q_ptr)
                    + int64_t(batch_idx) * params.stride_q_s_q;
    InputT* dst = smem_ptr_u(bank_off);
    const int g = tid_wg >> 7;
    const int head_pair = (tid_wg >> 1) & 63;
    const int copy_row = (head_pair & ~7) | ((head_pair & 3) << 1) | ((head_pair & 4) >> 2);
    const int lane_lo = (tid_wg & 1) * 8;

    constexpr int kChunkStride = (H_Q_STATIC > 0) ? (H_Q_STATIC * 16) : 1024;
    const int chunk_stride = (H_Q_STATIC > 0) ? kChunkStride : (params.h_q * 16);

    auto* dst0 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::paired_q_offset<64>(
        copy_row, g * 16 + lane_lo);
    auto* dst1 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::paired_q_offset<64>(
        copy_row, (2 + g) * 16 + lane_lo);
    const auto* src0 = src + g * chunk_stride + (h_offset + copy_row) * 16 + lane_lo;

    if constexpr (HEAD_DIM == 576 && TILE_START == 8) {
        // The last 64 channels use the native layout and rotate independently.
        static_assert(TILE_COUNT == 1);
        auto* dst_t8_0 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(
            copy_row, 512 + g * 16 + lane_lo);
        auto* dst_t8_1 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(
            copy_row, 512 + (2 + g) * 16 + lane_lo);
        const int s_t8_off = 8 * (4 * chunk_stride);
        __ppu_pipeline_memcpy_async_zfill(dst_t8_0, src0 + s_t8_off,                    16, 0, 4);
        __ppu_pipeline_memcpy_async_zfill(dst_t8_1, src0 + s_t8_off + 2 * chunk_stride, 16, 0, 4);
    } else {
        cute::for_each(cute::make_int_sequence<TILE_COUNT>{}, [&](auto t_slot) {
            constexpr int tile = TILE_START + decltype(t_slot)::value;
            constexpr int d_tile_off = (tile & ~1) * 4096 + (tile & 1) * 512;
            const int s_tile_off = tile * (4 * chunk_stride);
            __ppu_pipeline_memcpy_async_zfill(dst0 + d_tile_off, src0 + s_tile_off,                    16, 0, 4);
            __ppu_pipeline_memcpy_async_zfill(dst1 + d_tile_off, src0 + s_tile_off + 2 * chunk_stride, 16, 0, 4);
        });
    }
}

// H6 and H12 share one 16-row PV tile. H12 is the compile-time upper
// bound for this pair. Tensor addresses and masks use the actual count.
template <int Heads>
__forceinline__ __device__ int logical_heads(const WipcParams& params) {
    return (Heads == 0 || Heads == 12) ? params.h_q : Heads;
}

template <int HEAD_DIM, int LOGICAL_HEADS = 0>
__forceinline__ __device__ void issue_load_q_unfused(
    const WipcParams& params, int batch_idx, int h_offset, uint32_t bank_off, int tid_wg)
{
    const auto* src_base = static_cast<const InputT*>(params.q_ptr)
                         + int64_t(batch_idx) * params.stride_q_s_q;
    InputT* dst = smem_ptr_u(bank_off);
    const int r0 = tid_wg >> 3;
    const int r1 = r0 + 32;
    const int col = (tid_wg & 7) * 8;

    // Both halves may contain padding. Even a zero-fill copy needs an
    // in-bounds source, including the RoPE columns of the last query.
    const int heads = logical_heads<LOGICAL_HEADS>(params);
    constexpr bool full_first_half = LOGICAL_HEADS % 64 == 0 || LOGICAL_HEADS % 64 >= 32;
    const bool valid0 = full_first_half || h_offset + r0 < heads;
    const bool valid1 = LOGICAL_HEADS % 64 == 0 || (kPvRowsFor<LOGICAL_HEADS> != 16 && h_offset + r1 < heads);
    const int safe_r0 = valid0 ? r0 : 0;
    const auto* src0 = src_base + int64_t(h_offset + safe_r0) * params.stride_q_h_q + col;
    const auto* src1 = src_base + int64_t(h_offset + (valid1 ? r1 : safe_r0)) * params.stride_q_h_q + col;
    auto* dst0 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::paired_q_offset<64>(r0, col);
    auto* dst1 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::paired_q_offset<64>(r1, col);

    cute::for_each(cute::make_int_sequence<8>{}, [&](auto t_slot) {
        constexpr int tile = decltype(t_slot)::value;
        constexpr int d_tile_off = (tile & ~1) * 4096 + (tile & 1) * 512;
        __ppu_pipeline_memcpy_async_zfill(dst0 + d_tile_off, src0 + tile * 64, 16, valid0 ? 0 : 16, 4);
        __ppu_pipeline_memcpy_async_zfill(dst1 + d_tile_off, src1 + tile * 64, 16, valid1 ? 0 : 16, 4);
    });
    if constexpr (HEAD_DIM == 576) {
        auto* dst_t8_0 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(r0, 512 + col);
        auto* dst_t8_1 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(r1, 512 + col);
        __ppu_pipeline_memcpy_async_zfill(dst_t8_0, src0 + 512, 16, valid0 ? 0 : 16, 4);
        __ppu_pipeline_memcpy_async_zfill(dst_t8_1, src1 + 512, 16, valid1 ? 0 : 16, 4);
    }
}

template <int HEAD_DIM, bool FUSED, int H_Q_STATIC, bool PART_ROPE_TILE,
          bool SCALAR_ROPE = false, typename SmemPlan>
__forceinline__ __device__ void issue_load_q_part_fast(
    const WipcParams& params, int batch_idx, int h_offset, int tok_pos, int q_ring,
    uint32_t bank_off, SmemPlan& smem, int tid_wg)
{
    static_assert(FUSED);
    constexpr int kMainTiles = HEAD_DIM / 64 - 1;
    issue_load_q_fused_tiles<HEAD_DIM, H_Q_STATIC, PART_ROPE_TILE ? kMainTiles : 0,
                             PART_ROPE_TILE ? 1 : kMainTiles, PART_ROPE_TILE, SCALAR_ROPE>(
        params, batch_idx, h_offset, tok_pos, q_ring, bank_off, smem, tid_wg);
}

template <bool PREDICATE = false>
__forceinline__ __device__ void prefetch_idx_row(
    const int* idx_row, int block_idx, int seqlen_k, int tid_wg, int (&pre_idx)[2])
{
    const int tok_in_pass = tid_wg >> 3;
    const int base = block_idx * 64 + tok_in_pass;
    if (!PREDICATE && __ppu_read_firstlane((block_idx + 1) * 64 <= seqlen_k)) {
        pre_idx[0] = __ldg(idx_row + base);
        pre_idx[1] = __ldg(idx_row + base + 32);
    } else {
        pre_idx[0] = (base < seqlen_k) ? __ldg(idx_row + base) : -1;
        pre_idx[1] = (base + 32 < seqlen_k) ? __ldg(idx_row + base + 32) : -1;
    }
}

#include "wipc_kv_native_address_tirx.inc"
#include "wipc_kv_prologue_wave_tirx.inc"
#include "wipc_kv_prologue_one_wait_tirx.inc"

template <int HEAD_DIM, bool KV_I64 = false, int KV_COPY_POLICY = 4, bool V32_NARROW = false, bool VOTE_INDEX = false>
__forceinline__ __device__ void issue_kv_from_idx(
    const WipcParams& params, uint32_t k_dst_lane, uint32_t k_dst_t8_lane,
    uint32_t bank_off, uint8_t* valid_slot, uint64_t* has_inv_ptr,
    int tid_wg, const int (&pre_idx)[2])
{
    extern __shared__ char smem_raw[];
    const int max_kv_rows = params.s_kv;
    const int tok_in_pass = tid_wg >> 3;
    const int lane8 = tid_wg & 7;
    const uint32_t smem_lo = __ppu_read_firstlane(
        cute::cast_smem_ptr_to_uint(smem_raw) + __ppu_read_firstlane(bank_off));
    const uint32_t smem_hi = __ppu_read_firstlane(smem_lo + kHalfStride);
    const char* const k_base = static_cast<const char*>(params.k_ptr);

    constexpr bool kV4Kv = HEAD_DIM == 512 && KV_COPY_POLICY == 1;
    constexpr bool kUnsignedKvAddress = !KV_I64 && (kV4Kv || V32_NARROW);
    using KvByteOffset = std::conditional_t<kUnsignedKvAddress, uint32_t, int32_t>;
    const int idx0 = pre_idx[0];
    const int idx1 = pre_idx[1];
    auto is_valid = [&](int idx) {
        if constexpr (kV4Kv || V32_NARROW) return tvm_wipc_kv_valid(uint32_t(idx), uint32_t(max_kv_rows));
        else return idx >= 0 && idx < max_kv_rows;
    };
    const bool ok0 = is_valid(idx0);
    const bool ok1 = is_valid(idx1);
    const int z0 = ok0 ? 0 : 16;
    const int z1 = ok1 ? 0 : 16;

    const char* row_ptr0 = nullptr;
    const char* row_ptr1 = nullptr;
    KvByteOffset off0 = 0;
    KvByteOffset off1 = 0;
    if constexpr (KV_I64 && kV4Kv) {
        // Mask the row index before widening. Invalid lanes still use zfill.
        const char* lane_base = k_base + lane8 * 16;
        const uint64_t stride = params.stride_kv_bytes;
        row_ptr0 = lane_base + uint32_t(ok0 ? idx0 : 0) * stride;
        row_ptr1 = lane_base + uint32_t(ok1 ? idx1 : 0) * stride;
    } else if constexpr (KV_I64) {
        const int64_t stride_i64 = params.stride_kv_bytes;
        const int64_t lane_off64 = static_cast<int64_t>(lane8) << 4;
        row_ptr0 = k_base + (ok0 ? (static_cast<int64_t>(idx0) * stride_i64 + lane_off64) : int64_t(0));
        row_ptr1 = k_base + (ok1 ? (static_cast<int64_t>(idx1) * stride_i64 + lane_off64) : int64_t(0));
    } else {
        const uint32_t stride_u32 = params.stride_kv_u32;
        const uint32_t lane_off = static_cast<uint32_t>(lane8) << 4;
        if constexpr (kUnsignedKvAddress) {
            off0 = ok0 ? tvm_wipc_kv_offset_bytes(uint32_t(idx0), stride_u32, lane8) : 0u;
            off1 = ok1 ? tvm_wipc_kv_offset_bytes(uint32_t(idx1), stride_u32, lane8) : 0u;
        } else {
            off0 = ok0 ? static_cast<int32_t>(static_cast<uint32_t>(idx0) * stride_u32 + lane_off) : 0;
            off1 = ok1 ? static_cast<int32_t>(static_cast<uint32_t>(idx1) * stride_u32 + lane_off) : 0;
        }
    }

    auto kv_addr0 = [&](int32_t toff) -> const char* {
        if constexpr (KV_I64) return row_ptr0 + toff;
        else if constexpr (kUnsignedKvAddress) return (k_base + toff) + off0;
        else return k_base + (off0 + toff);
    };
    auto kv_addr1 = [&](int32_t toff) -> const char* {
        if constexpr (KV_I64) return row_ptr1 + toff;
        else if constexpr (kUnsignedKvAddress) return (k_base + toff) + off1;
        else return k_base + (off1 + toff);
    };

    auto issue_half = [&](auto tile_base_tag, uint32_t smem_base) {
        constexpr int TILE_BASE = decltype(tile_base_tag)::value;
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto slot) {
            constexpr int lt = decltype(slot)::value;
            constexpr int p0 = (TILE_BASE + lt) & 1;
            constexpr int32_t toff = static_cast<int32_t>(TILE_BASE + lt) * 128;
            const uint32_t d0_u = __ppu_read_firstlane(smem_base + uint32_t((lt & ~1) + p0) * 0x2000u)
                                | (uint32_t(lt & 1) * 0x800u) | k_dst_lane;
            const uint32_t d1_u = __ppu_read_firstlane(smem_base + uint32_t((lt & ~1) + (p0 ^ 1)) * 0x2000u)
                                | (uint32_t(lt & 1) * 0x800u) | k_dst_lane;
            void* d0 = __cvta_shared_to_generic(d0_u);
            void* d1 = __cvta_shared_to_generic(d1_u);
            if constexpr (p0 == 0) {
                __ppu_pipeline_memcpy_async_zfill(d0, kv_addr0(toff), 16, z0, KV_COPY_POLICY);
                __ppu_pipeline_memcpy_async_zfill(d1, kv_addr1(toff), 16, z1, KV_COPY_POLICY);
            } else {
                __ppu_pipeline_memcpy_async_zfill(d0, kv_addr1(toff), 16, z1, KV_COPY_POLICY);
                __ppu_pipeline_memcpy_async_zfill(d1, kv_addr0(toff), 16, z0, KV_COPY_POLICY);
            }
        });
    };
    issue_half(Int<0>{}, smem_lo);
    issue_half(Int<4>{}, smem_hi);
    if constexpr (HEAD_DIM == 576) {
        const uint32_t smem_t8 = __ppu_read_firstlane(smem_lo + 65536u);
        void* d0 = __cvta_shared_to_generic(smem_t8 | k_dst_t8_lane);
        void* d1 = __cvta_shared_to_generic(__ppu_read_firstlane(smem_t8 + 0x1000u) | k_dst_t8_lane);
        __ppu_pipeline_memcpy_async_zfill(d0, kv_addr0(1024u), 16, z0, KV_COPY_POLICY);
        __ppu_pipeline_memcpy_async_zfill(d1, kv_addr1(1024u), 16, z1, KV_COPY_POLICY);
    }
    FLASH_MLA_PIPE_COMMIT();

    if constexpr (HEAD_DIM == 512) {
        // Eight lanes copy the same two keys. Each ballot byte repeats the
        // low and high key's invalid bit four times. Pick one bit per key
        // and sum the four disjoint bytes into a single mask for this warp.
        // For narrow H64 BF16 and block32, select the row before checking
        // its bounds. This keeps the ballot independent of the zfill predicates.
        bool invalid;
        if constexpr (VOTE_INDEX) {
            const int idx = lane8 < 4 ? idx0 : idx1;
            invalid = !tvm_wipc_kv_valid(uint32_t(idx), uint32_t(max_kv_rows));
        } else {
            invalid = lane8 < 4 ? !ok0 : !ok1;
        }
        const uint32_t votes = __ballot_sync(0xffffffffu, invalid);
        const uint32_t mask = ((votes & 0x88442211u) * 0x01010101u) >> 24;
        if ((tid_wg & 31) == 0) reinterpret_cast<uint8_t*>(has_inv_ptr)[tid_wg >> 5] = uint8_t(mask);
        return;
    }
    const uint32_t any_bad_u = __ppu_read_firstlane(__any_sync(0xffffffffu, !(ok0 && ok1)) ? 1u : 0u);
    if ((tid_wg & 31) == 0) {
        reinterpret_cast<uint8_t*>(has_inv_ptr)[tid_wg >> 5] = uint8_t(any_bad_u);
    }
    if (any_bad_u != 0u && lane8 == 0) {
        valid_slot[tok_in_pass]      = ok0 ? 1u : 0u;
        valid_slot[tok_in_pass + 32] = ok1 ? 1u : 0u;
    }
}

template <int HEAD_DIM, bool SAVE_T7_SQR, typename SmemPlan>
__forceinline__ __device__ void wg0_apply_q_rope_inplace(
    uint32_t bank_off, int q_ring, SmemPlan& smem, int tid_wg)
{
    InputT* dst = smem_ptr_u(bank_off);
    const float* rope_smem = smem.sRope[q_ring];

    const int g = tid_wg >> 7;
    const int head_pair = (tid_wg >> 1) & 63;
    const int copy_row = (head_pair & ~7) | ((head_pair & 3) << 1) | ((head_pair & 4) >> 2);
    const int lane_lo = (tid_wg & 1) * 8;
    const int pair_base0 = g * 8 + (lane_lo >> 1);

    const float4 c0v = *reinterpret_cast<const float4*>(rope_smem + pair_base0);
    const float4 s0v = *reinterpret_cast<const float4*>(rope_smem + 32 + pair_base0);
    const float4 c1v = *reinterpret_cast<const float4*>(rope_smem + 16 + pair_base0);
    const float4 s1v = *reinterpret_cast<const float4*>(rope_smem + 48 + pair_base0);

    const float c_arr[2][4] = {{c0v.x, c0v.y, c0v.z, c0v.w}, {c1v.x, c1v.y, c1v.z, c1v.w}};
    const float s_arr[2][4] = {{s0v.x, s0v.y, s0v.z, s0v.w}, {s1v.x, s1v.y, s1v.z, s1v.w}};

    float t7_sqr = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        uint4* chunk;
        if constexpr (HEAD_DIM == 512) {
            const int dim = ((14 + kk) * 2 + g) * 16 + lane_lo;
            chunk = reinterpret_cast<uint4*>(
                dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::paired_q_offset<64>(copy_row, dim));
        } else {
            const int dim = 512 + (kk * 2 + g) * 16 + lane_lo;
            chunk = reinterpret_cast<uint4*>(
                dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(copy_row, dim));
        }
        const uint4 raw = *chunk;
        const auto* elems = reinterpret_cast<const InputT*>(&raw);
        alignas(16) InputT packed[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float x0 = float(elems[p * 2]);
            const float x1 = float(elems[p * 2 + 1]);
            if constexpr (SAVE_T7_SQR) {
                t7_sqr = fmaf(x0, x0, fmaf(x1, x1, t7_sqr));
            }
            const __ppu_bfloat162 bf = FLASH_MLA_FLOAT22BF162_RN({x0 * c_arr[kk][p] - x1 * s_arr[kk][p],
                                                              x0 * s_arr[kk][p] + x1 * c_arr[kk][p]});
            reinterpret_cast<uint32_t*>(packed)[p] = *reinterpret_cast<const uint32_t*>(&bf);
        }
        *chunk = *reinterpret_cast<const uint4*>(packed);
    }

    if constexpr (SAVE_T7_SQR) {
        static_assert(HEAD_DIM == 512);
        t7_sqr += __shfl_xor_sync(0xffffffffu, t7_sqr, 1);
        if ((tid_wg & 1) == 0) {
            reinterpret_cast<float*>(smem.sCrossN)[g * 64 + copy_row] = t7_sqr;
        }
        __ppu_barrier_sync(6, 256, kTsmBarFc);
        if (tid_wg < 64) {
            const float* pt = reinterpret_cast<const float*>(smem.sCrossN);
            smem.sQNorm[q_ring][tid_wg] = pt[tid_wg] + pt[64 + tid_wg];
        }
    }
}

// Computes exact pre-RoPE Q-RMSNorm directly from register-resident rQ[0..7] using 14
// Tensor-Cell m16n16k16 MMAs per warp (reusing rP as dual accumulators, 0 extra VRegs).
// Tiles 0..5 are pure pre-RoPE; in paired cubes rQ[6]/rQ[7], a[0..1] of each ki-step hold
// pre-RoPE tile 6 (dims 384..447) while pre-RoPE tile 7 sums come from smem.sQNorm[q_ring].
template <int HEAD_DIM, typename FragQ, typename FragP, typename SmemPlan>
__forceinline__ __device__ void wg0_mma_qnorm_from_regs(
    const FragQ (&rQ)[HEAD_DIM / 64], FragP& rP,
    SmemPlan& smem, int q_ring, int tid_wg, float scale_log2, float eps,
    float& rSc0, float& rSc1)
{
    static_assert(HEAD_DIM == 512);
    const int warp_id  = __builtin_ppu_to_uniform_b32(tid_wg / 32);
    const int warp_m   = warp_id & 3;
    const int warp_n   = warp_id >> 2;
    const int lane     = tid_wg & 31;
    const int lane4    = lane & 3;
    const int r8       = lane >> 2;
    const int row0     = warp_m * 16 + r8;
    const int row_pair = warp_m * 8 + r8;

    float* d = rP.data();
    #pragma unroll
    for (int i = 0; i < 16; ++i) d[i] = 0.0f;

    auto mma_step = [&](const uint32_t* a, int ki, float* acc) {
        const int off = ki * 4;
        const uint32_t a0 = a[off + 0], a1 = a[off + 1], a2 = a[off + 2], a3 = a[off + 3];
        cute::PPU0015_16x16x16_F32BF16BF16F32_TN::fma(
            acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
            a0, a1, a2, a3,
            a0, a2, a1, a3,
            acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
    };

    auto run_3tiles = [&](auto t0_c) {
        constexpr int T0 = decltype(t0_c)::value;
        cute::for_each(cute::make_int_sequence<3>{}, [&](auto dt_c) {
            constexpr int ti = T0 + decltype(dt_c)::value;
            const auto* a = reinterpret_cast<const uint32_t*>(rQ[ti].data());
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) mma_step(a, ki, (ki & 1) ? (d + 8) : d);
        });
    };

    auto run_tile6_half = [&](const uint32_t* a) {
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const uint32_t x0 = a[(pair * 2) * 4 + 0],     x1 = a[(pair * 2) * 4 + 1];
            const uint32_t x2 = a[(pair * 2 + 1) * 4 + 0], x3 = a[(pair * 2 + 1) * 4 + 1];
            float* acc = pair ? (d + 8) : d;
            cute::PPU0015_16x16x16_F32BF16BF16F32_TN::fma(
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
                x0, x1, x2, x3,
                x0, x2, x1, x3,
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
        }
    };

    if (warp_n == 0) {
        run_3tiles(Int<0>{});
        run_tile6_half(reinterpret_cast<const uint32_t*>(rQ[6].data()));
    } else {
        run_3tiles(Int<3>{});
        run_tile6_half(reinterpret_cast<const uint32_t*>(rQ[7].data()));
    }

    const int diag_lane = (r8 << 2) | (r8 >> 1);
    float diag0 = (r8 & 1) ? (d[1] + d[9])  : (d[0] + d[8]);
    float diag1 = (r8 & 1) ? (d[7] + d[15]) : (d[6] + d[14]);
    diag0 = __shfl_sync(0xffffffffu, diag0, diag_lane);
    diag1 = __shfl_sync(0xffffffffu, diag1, diag_lane);

    if (lane4 == 0) smem.sCrossN[warp_n][row_pair] = make_float2(diag0, diag1);
    __ppu_barrier_sync(8 + warp_m, 64, kTsmBarFc);
    const float2 peer = smem.sCrossN[1 - warp_n][row_pair];
    __ppu_barrier_sync(8 + warp_m, 64, kConsBarFc);
    const float tot0 = diag0 + peer.x + smem.sQNorm[q_ring][row0];
    const float tot1 = diag1 + peer.y + smem.sQNorm[q_ring][row0 + 8];
    rSc0 = scale_log2 * rsqrtf(tot0 * (1.0f / 512.0f) + eps);
    rSc1 = scale_log2 * rsqrtf(tot1 * (1.0f / 512.0f) + eps);
}

template <int HEAD_DIM, typename FragQ>
__forceinline__ __device__ void wg0_load_all_q_regs(
    FragQ (&rQ)[HEAD_DIM / 64], uint32_t bank_off, int tid_wg)
{
    constexpr int kNumTiles = HEAD_DIM / 64;
    TiledMmaQK mma;
    const int warp_base = __ppu_read_firstlane(tid_wg / 32);
    const int cute_warp_Q = (warp_base & 3) * 32;
    auto copy_Q = make_tiled_copy_A(SmemCopyAtomQU16{}, mma);
    auto thr_Q = copy_Q.get_thread_slice(cute_warp_Q);
    Tensor sQ = make_tensor(make_smem_ptr(smem_ptr_u(bank_off)), SmemLayoutQ_T<HEAD_DIM>{});
    Tensor sQ_tiled = flat_divide(sQ, Shape<_64, _64>{})(_, _, _0{}, _);
    Tensor tQsQ = thr_Q.partition_S(make_mix_tensor_like(sQ_tiled));
    cute::for_each(cute::make_int_sequence<kNumTiles>{}, [&](auto t) {
        constexpr int ti = decltype(t)::value;
        Tensor dst = thr_Q.retile_D(rQ[ti]);
        cute::copy(copy_Q, tQsQ(_, _, _, Int<ti>{}), dst);
    });
}

template <int HEAD_DIM, int PV_LEAD = 0, int K_STAGES = 4, typename FragQ, typename FragP>
__forceinline__ __device__ void wg0_qk_full_regQ(
    const FragQ (&rQ)[HEAD_DIM / 64], uint32_t bank_off, FragP& rP, int tid_wg, bool publish_p = true)
{
    constexpr int kNumTiles = HEAD_DIM / 64;
    constexpr int kSteps    = kNumTiles * 4;
    TiledMmaQK mma;
    const int warp_base = __ppu_read_firstlane(tid_wg / 32);
    auto copy_K = make_tiled_copy_B(SmemCopyAtomKU16{}, mma);
    auto thr_K = copy_K.get_thread_slice(warp_base * 32);

    auto sK_lo = make_sK_half(bank_off);
    auto sK_hi = make_sK_half(bank_off + kHalfStride);
    Tensor sK_lo_t = flat_divide(sK_lo, Shape<_64, _64>{})(_, _, _0{}, _);
    Tensor sK_hi_t = flat_divide(sK_hi, Shape<_64, _64>{})(_, _, _0{}, _);
    Tensor tK_lo = thr_K.partition_S(make_mix_tensor_like(sK_lo_t));
    Tensor tK_hi = thr_K.partition_S(make_mix_tensor_like(sK_hi_t));

    auto copy_Kt = make_tiled_copy_B(SmemCopyAtomKTail{}, mma);
    auto thr_Kt  = copy_Kt.get_thread_slice(warp_base * 32);
    auto sK_tail = make_sK_tail(bank_off + 65536u);
    Tensor tK_tail = thr_Kt.partition_S(make_mix_tensor_like(sK_tail));

    auto thr_mma = mma.get_slice(tid_wg);
    auto k_seed = local_tile(sK_lo_t(_, _, _0{}), Shape<_64, _16>{}, Coord<_0, _0>{});
    using FragK1 = decltype(thr_mma.partition_fragment_B(k_seed));
    // Prime the K ring, then issue one new load per MMA.
    static_assert(K_STAGES > 0 && K_STAGES <= kSteps);
    cute::array<FragK1, K_STAGES> rK;

    auto load_k = [&](auto s) {
        constexpr int si = decltype(s)::value;
        constexpr int ti = si / 4;
        constexpr int ki = si % 4;
        if constexpr (ti < 4) {
            auto dst = thr_K.retile_D(rK[si % K_STAGES]);
            cute::copy(copy_K, tK_lo(_, _, Int<ki>{}, Int<ti>{}), dst(_, _, _0{}));
        } else if constexpr (ti < 8) {
            auto dst = thr_K.retile_D(rK[si % K_STAGES]);
            cute::copy(copy_K, tK_hi(_, _, Int<ki>{}, Int<ti - 4>{}), dst(_, _, _0{}));
        } else {
            auto dst = thr_Kt.retile_D(rK[si % K_STAGES]);
            cute::copy(copy_Kt, tK_tail(_, _, Int<ki>{}), dst(_, _, _0{}));
        }
    };

    cute::for_each(cute::make_int_sequence<K_STAGES - 1>{}, load_k);
    cute::for_each(cute::make_int_sequence<kSteps>{}, [&](auto s) {
        constexpr int si = decltype(s)::value;
        constexpr int ti = si / 4;
        constexpr int ki = si % 4;
        if constexpr (PV_LEAD > 0 && si == kSteps - PV_LEAD) {
            if (publish_p) __ppu_barrier_arrive(13, 512, kTsmBarFc);
        }
        if constexpr (si + K_STAGES - 1 < kSteps) load_k(Int<si + K_STAGES - 1>{});
        auto cK = thr_K.retile_D(rK[si % K_STAGES]);
        cute::gemm(mma, rQ[ti](_, _, Int<ki>{}), cK(_, _, _0{}), rP);
    });
}

template <uint32_t SP_BASE, bool ENABLE_NORM, bool EARLY_P = false, bool SPEC_BEFORE_BAR = false, typename SmemPlan, typename FragP>
__forceinline__ __device__ void wg0_online_softmax_lazy8_fast(
    FragP& rP, const uint8_t* valid_slot, uint64_t warp_bad_mask, SmemPlan& smem,
    int stage, float scale_log2, int tid_wg,
    float (&rM)[2], float (&rM_true)[2], float (&rL)[2], uint32_t& exact_mode,
    float hoisted_sc0 = 0.0f, float hoisted_sc1 = 0.0f)
{
    const int warp_id  = __builtin_ppu_to_uniform_b32(tid_wg / 32);
    const int warp_m   = warp_id & 3;
    const int warp_n   = warp_id >> 2;
    const int lane     = tid_wg & 31;
    const int lane4    = lane & 3;
    const int row0     = warp_m * 16 + (lane >> 2);
    const int row_pair = warp_m * 8 + (lane >> 2);

    if (__builtin_expect(__ppu_read_firstlane(uint32_t(warp_bad_mask | (warp_bad_mask >> 32))) != 0u, 0)) {
        const uint32_t bad_u32 = __ppu_read_firstlane(
            warp_n == 0 ? uint32_t(warp_bad_mask) : uint32_t(warp_bad_mask >> 32));
        const uint32_t b_lo = (bad_u32 >> ((lane4 >> 1) * 8)) & 0xffu;
        const uint32_t b_hi = (bad_u32 >> (((lane4 >> 1) + 2) * 8)) & 0xffu;
        #pragma unroll
        for (int cg = 0; cg < 4; ++cg) {
            const uint32_t bad = (cg & 1) ? b_hi : b_lo;
            bool v0, v1;
            if constexpr (SmemPlan::kHeadDim == 512) {
                const uint32_t pair = bad >> ((cg >> 1) * 4 + (lane4 & 1) * 2);
                v0 = !(pair & 1u);
                v1 = !(pair & 2u);
            } else {
                const uint32_t force_ok = bad == 0u ? 0x0101u : 0u;
                const int base = (cg >> 1) * 32 + warp_n * 16 + (cg & 1) * 8 + lane4 * 2;
                const uint32_t pair = uint32_t(*reinterpret_cast<const uint16_t*>(valid_slot + base)) | force_ok;
                v0 = (pair & 0xffu) != 0u;
                v1 = (pair >> 8) != 0u;
            }
            rP(cg * 4 + 0) = v0 ? rP(cg * 4 + 0) : -INFINITY;
            rP(cg * 4 + 1) = v1 ? rP(cg * 4 + 1) : -INFINITY;
            rP(cg * 4 + 2) = v0 ? rP(cg * 4 + 2) : -INFINITY;
            rP(cg * 4 + 3) = v1 ? rP(cg * 4 + 3) : -INFINITY;
        }
    }
    float lmax[2];
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
        float m0 = fmaxf(fmaxf(rP(mr * 2),      rP(mr * 2 + 1)),
                         fmaxf(rP(4 + mr * 2),  rP(4 + mr * 2 + 1)));
        float m1 = fmaxf(fmaxf(rP(8 + mr * 2),  rP(8 + mr * 2 + 1)),
                         fmaxf(rP(12 + mr * 2), rP(12 + mr * 2 + 1)));
        float mx = fmaxf(m0, m1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        lmax[mr] = mx;
    }

    if (lane4 == 0) smem.sCrossN[warp_n][row_pair] = make_float2(lmax[0], lmax[1]);
    const float sc0_log2 = ENABLE_NORM ? hoisted_sc0 : scale_log2;
    const float sc1_log2 = ENABLE_NORM ? hoisted_sc1 : scale_log2;
    auto probabilities = [&](auto& rPb, float& sum0, float& sum1,
                             float eff_sc0, float eff_sc1, float eff_m0, float eff_m1) {
        auto rPb_u32 = recast<uint32_t>(rPb);
        #pragma unroll
        for (int cg = 0; cg < 4; ++cg) {
            const int i0 = cg * 4;
            const int i1 = cg * 4 + 2;
            const float p00 = exp2f(fmaf(rP(i0),     eff_sc0, -eff_m0));
            const float p01 = exp2f(fmaf(rP(i0 + 1), eff_sc0, -eff_m0));
            const float p10 = exp2f(fmaf(rP(i1),     eff_sc1, -eff_m1));
            const float p11 = exp2f(fmaf(rP(i1 + 1), eff_sc1, -eff_m1));
            const __ppu_bfloat162 bf0 = FLASH_MLA_FLOAT22BF162_RN({p00, p01});
            const __ppu_bfloat162 bf1 = FLASH_MLA_FLOAT22BF162_RN({p10, p11});
            rPb_u32(i0 >> 1) = *reinterpret_cast<const uint32_t*>(&bf0);
            rPb_u32(i1 >> 1) = *reinterpret_cast<const uint32_t*>(&bf1);
            if (cg == 0) { sum0 = p00 + p01; sum1 = p10 + p11; }
            else         { sum0 += p00 + p01; sum1 += p10 + p11; }
        }
    };
    auto store_p = [&](auto& rPb) {
        TiledMmaQK mma;
        auto r2s = make_tiled_copy_C(SmemCopyAtomS{}, mma);
        auto thr = r2s.get_slice(tid_wg);
        auto sP = make_sP_buf(SP_BASE + __ppu_read_firstlane(stage) * kSPStride);
        cute::copy(r2s, thr.retile_S(rPb), thr.partition_D(sP));
    };
    float2 provisional;
    float2 peer;
    if constexpr (SPEC_BEFORE_BAR) {
        // Run speculative probabilities + sP store before waiting on the cross-warp
        // sCrossN barrier so exp2f and TSM writes overlap barrier arrival skew.
        if (EARLY_P && (SmemPlan::kHeadDim != 512 || !exact_mode)) {
            Tensor rPb = make_tensor<InputT>(rP.layout());
            float sum0, sum1;
            probabilities(rPb, sum0, sum1, sc0_log2, sc1_log2, rM[0], rM[1]);
            store_p(rPb);
            provisional = make_float2(sum0, sum1);
        }
        __ppu_barrier_sync(8 + warp_m, 64, kTsmBarFc);
        peer = smem.sCrossN[1 - warp_n][row_pair];
    } else {
        __ppu_barrier_sync(8 + warp_m, 64, kTsmBarFc);
        peer = smem.sCrossN[1 - warp_n][row_pair];
        // Use the previous shift while the peer maximum is in flight.
        // Only the final P is published to WG1. Recompute on a shift or
        // whenever the exact (non-FMA) path is active.
        if (EARLY_P && (SmemPlan::kHeadDim != 512 || !exact_mode)) {
            Tensor rPb = make_tensor<InputT>(rP.layout());
            float sum0, sum1;
            probabilities(rPb, sum0, sum1, sc0_log2, sc1_log2, rM[0], rM[1]);
            store_p(rPb);
            provisional = make_float2(sum0, sum1);
        }
    }
    const float raw_m0 = fmaxf(lmax[0], peer.x);
    const float raw_m1 = fmaxf(lmax[1], peer.y);
    const float cm0 = __fmul_rn(raw_m0, sc0_log2);
    const float cm1 = __fmul_rn(raw_m1, sc1_log2);
    rM_true[0] = fmaxf(rM_true[0], cm0);
    rM_true[1] = fmaxf(rM_true[1], cm1);

    const bool need0 = (cm0 > rM[0] + 8.0f);
    const bool need1 = (cm1 > rM[1] + 8.0f);
    const uint32_t warp_sc = __ppu_read_firstlane(__ballot_sync(0xffffffffu, need0 || need1) != 0u ? 1u : 0u);
    if (warp_n == 0 && lane == 0) {
        reinterpret_cast<uint8_t*>(&smem.sNeedScale[stage])[warp_m] = uint8_t(warp_sc);
    }
    const uint32_t slow_path = warp_sc | exact_mode;
    if constexpr (EARLY_P) {
        if (__builtin_expect(slow_path == 0u, 1)) {
            rL[0] += provisional.x;
            rL[1] += provisional.y;
            return;
        }
    }
    float sc0 = 1.0f, sc1 = 1.0f;
    float eff_sc0 = sc0_log2, eff_sc1 = sc1_log2;
    float eff_m0  = rM[0],    eff_m1  = rM[1];
    if (__builtin_expect(slow_path != 0u, 0)) {
        if (warp_sc != 0u) {
            const float nm0 = need0 ? cm0 : rM[0];
            const float nm1 = need1 ? cm1 : rM[1];
            sc0 = need0 ? exp2f(rM[0] - nm0) : 1.0f;
            sc1 = need1 ? exp2f(rM[1] - nm1) : 1.0f;
            rM[0] = nm0;
            rM[1] = nm1;
            // Track whether any lane in the warp holds -INFINITY or |m| >= 1e4 (where
            // 0.5 ULP can cause FMA rounding drift). Kept inside slow_path so the
            // steady-state warp_sc == 0 && exact_mode == 0 path jumps straight to FMA.
            exact_mode = __ppu_read_firstlane(
                __any_sync(0xffffffffu, !(fabsf(nm0) < 1e4f && fabsf(nm1) < 1e4f)) ? 1u : 0u);
            if (warp_n == 0 && lane4 == 0) {
                smem.sScale[stage][row0]     = sc0;
                smem.sScale[stage][row0 + 8] = sc1;
            }
            eff_m0 = nm0;
            eff_m1 = nm1;
        }
        if (__builtin_expect(exact_mode != 0u, 0)) {
            const float m0_sub = (eff_m0 == -INFINITY) ? 0.0f : eff_m0;
            const float m1_sub = (eff_m1 == -INFINITY) ? 0.0f : eff_m1;
            #pragma unroll
            for (int cg = 0; cg < 4; ++cg) {
                const int i0 = cg * 4;
                const int i1 = cg * 4 + 2;
                rP(i0)     = __fsub_rn(__fmul_rn(rP(i0),     sc0_log2), m0_sub);
                rP(i0 + 1) = __fsub_rn(__fmul_rn(rP(i0 + 1), sc0_log2), m0_sub);
                rP(i1)     = __fsub_rn(__fmul_rn(rP(i1),     sc1_log2), m1_sub);
                rP(i1 + 1) = __fsub_rn(__fmul_rn(rP(i1 + 1), sc1_log2), m1_sub);
            }
            eff_sc0 = 1.0f; eff_sc1 = 1.0f;
            eff_m0  = 0.0f; eff_m1  = 0.0f;
        }
    }

    Tensor rPb = make_tensor<InputT>(rP.layout());
    float sum0, sum1;
    probabilities(rPb, sum0, sum1, eff_sc0, eff_sc1, eff_m0, eff_m1);

    if (warp_sc != 0u) {
        rL[0] = rL[0] * sc0 + sum0;
        rL[1] = rL[1] * sc1 + sum1;
    } else {
        rL[0] += sum0;
        rL[1] += sum1;
    }

    store_p(rPb);
}

template <int H_Q_STATIC, typename SmemPlan>
__forceinline__ __device__ void wg0_finalize_stats_direct(
    const WipcParams& params, int batch_idx, int h_offset, int q_ring,
    SmemPlan& smem, int tid_wg, const float (&rM)[2], const float (&rM_true)[2], float (&rL)[2])
{
    const int warp_id  = __builtin_ppu_to_uniform_b32(tid_wg / 32);
    const int warp_m   = warp_id & 3;
    const int warp_n   = warp_id >> 2;
    const int lane     = tid_wg & 31;
    const int lane4    = lane & 3;
    const int row0     = warp_m * 16 + (lane >> 2);
    const int row_pair = warp_m * 8 + (lane >> 2);

    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
        rL[mr] += __shfl_xor_sync(0xffffffffu, rL[mr], 1);
        rL[mr] += __shfl_xor_sync(0xffffffffu, rL[mr], 2);
    }
    if (lane4 == 0) smem.sCrossN_L[warp_n][row_pair] = make_float2(rL[0], rL[1]);
    __ppu_barrier_sync(8 + warp_m, 64, kTsmBarFc);

    if (lane4 == 0) {
        const int mr = warp_n;
        const float2 peer = smem.sCrossN_L[1 - warp_n][row_pair];
        const bool has_sink = (params.attn_sink_ptr != nullptr);
        const int r = row0 + mr * 8;
        const int h_stride = logical_heads<H_Q_STATIC>(params);
        if constexpr (H_Q_STATIC % 64 != 0) {
            if (h_offset + r >= h_stride) return;
        }
        const float sum = (mr == 0) ? (rL[0] + peer.x) : (rL[1] + peer.y);
        const float m_val = (mr == 0) ? rM[0] : rM[1];
        const float m_true = (mr == 0) ? rM_true[0] : rM_true[1];
        const bool m_nan = ((__float_as_uint(m_val) & 0x7fffffffu) > 0x7f800000u);
        const bool no_valid = (m_true == -INFINITY);
        const bool empty = (no_valid || sum == 0.0f || sum != sum || m_nan);
        float denom = sum;
        if (has_sink) {
            float sink_v;
            if constexpr (H_Q_STATIC == 64)       sink_v = smem.sSink[r];
            else if constexpr (H_Q_STATIC == 128) sink_v = (h_offset == 0) ? smem.sSink[r] : smem.sSinkHi[r];
            else                                  sink_v = __ldg(params.attn_sink_ptr + h_offset + r);
            denom += expf(sink_v - m_val * (float)M_LN2);
        }
        smem.sSinkScale[q_ring][r] = empty ? __uint_as_float(0x7fc00000u) : __fdividef(1.0f, denom);
        const int64_t gidx = int64_t(batch_idx) * h_stride + h_offset + r;
        const float lse_v = empty ? INFINITY : fmaf(m_val, (float)M_LN2, logf(sum));
        const float max_v = (no_valid || m_nan) ? -INFINITY : m_true * (float)M_LN2;
        __stcs(params.lse + gidx, lse_v);
        __stcs(params.max_logits + gidx, max_v);
    }
}

template <bool FUSED, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE, int H_Q_STATIC>
__forceinline__ __device__ void write_empty_row(
    const WipcParams& params, int batch_idx, int h_offset, int tid_wg)
{
    const int h_stride = logical_heads<H_Q_STATIC>(params);
    const int h_group_base = h_offset >> 3;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

    if constexpr (!FUSED || OUT_FMT == OutputFormat::BF16) {
        auto* out_vec = reinterpret_cast<uint4*>(
            params.out_ptr + (int64_t(batch_idx) * h_stride + h_offset) * 512 * sizeof(InputT));
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (H_Q_STATIC % 64 == 0 || h_offset + i * 4 + tid_wg / 64 < h_stride)
                out_vec[i * 256 + tid_wg] = zero;
        }
    } else {
        auto* out_vec = reinterpret_cast<uint4*>(
            params.out_ptr + (int64_t(batch_idx) * h_stride + h_offset) * 512);
        #pragma unroll
        for (int i = 0; i < 8; ++i) out_vec[i * 256 + tid_wg] = zero;
        const float empty_scale = flashmla::fused_norm_rope_attn_rope_cast_fwd::output::quant_scale(
            1e-4f, OutputFormat::FP8);
        if constexpr (PER_TOKEN_SCALE) {
            if (tid_wg < 8) {
                reinterpret_cast<float*>(params.out_sf)[
                    int64_t(batch_idx) * params.stride_out_sf_token
                    + int64_t(h_group_base + tid_wg) * params.stride_out_sf_group] = empty_scale;
            }
        } else {
            const uint32_t enc = uint8_t(int((__float_as_uint(empty_scale) - 1u) >> 23) + 1);
            const uint32_t empty_sf = enc * 0x01010101u;
            const int group = tid_wg >> 5;
            const int word = tid_wg & 31;
            params.out_sf[int64_t(batch_idx) * params.stride_out_sf_token
                        + int64_t(h_group_base + group) * params.stride_out_sf_group
                        + int64_t(word) * params.stride_out_sf_word] = empty_sf;
        }
    }
    if (tid_wg < 64 && (H_Q_STATIC % 64 == 0 || h_offset + tid_wg < h_stride)) {
        const int64_t idx = int64_t(batch_idx) * h_stride + h_offset + tid_wg;
        params.lse[idx]        = INFINITY;
        params.max_logits[idx] = -INFINITY;
    }
}

template <bool DO_SCALE, bool DEEP_V_PIPE = false, bool EARLY_V_SYNC = false,
          int PV_ROWS = 64, typename FragO>
__forceinline__ __device__ void wg1_pv_full_512(
    uint32_t sP_off, uint32_t bank_off, const float* sScale_stage, uint32_t need_scale_mask,
    FragO& rO_lo, FragO& rO_hi, int tid_wg, int prefetched_bank = -1)
{
    static_assert(decltype(size(rO_lo))::value == PV_ROWS);
    constexpr bool kNarrowPv = PV_ROWS < 64;
    std::conditional_t<kNarrowPv, TiledMmaPV1x8, TiledMmaPV> mma;
    const int warp_P = __builtin_ppu_to_uniform_b32(tid_wg / 32);
    const int cute_warp_P = kNarrowPv ? 0 : (warp_P & 1) * 32;
    const int cute_warp_V = __ppu_read_firstlane(tid_wg / 32) * 32;

    auto copy_P  = make_tiled_copy_A(SmemCopyAtomPU16{}, mma);
    auto thr_P   = copy_P.get_thread_slice(cute_warp_P);
    auto copy_Vt = make_tiled_copy_B(SmemCopyAtomVtU16{}, mma);
    auto thr_Vt  = copy_Vt.get_thread_slice(cute_warp_V);

    auto sP   = make_sP_buf(sP_off);
    auto sVlo = make_sV_half(bank_off);
    auto sVhi = make_sV_half(bank_off + kHalfStride);
    auto tP   = thr_P.partition_S(make_mix_tensor_like(sP));
    auto tVlo = thr_Vt.partition_S(make_mix_tensor_like(sVlo));
    auto tVhi = thr_Vt.partition_S(make_mix_tensor_like(sVhi));

    auto thr_mma = mma.get_slice(tid_wg);
    auto sP_seed = local_tile(sP, Shape<Int<PV_ROWS>, _16>{}, Coord<_0, _0>{});
    auto sV_seed = local_tile(sVlo, Shape<_256, _16>{}, Coord<_0, _0>{});
    using FragP1 = decltype(thr_mma.partition_fragment_A(sP_seed));
    using FragV1 = decltype(thr_mma.partition_fragment_B(sV_seed));

    constexpr int kVDepth = DEEP_V_PIPE ? 4 : 3;
    cute::array<FragP1, 2> prob;
    cute::array<FragV1, kVDepth> val;

    auto load_p = [&](auto k) {
        constexpr int ki = decltype(k)::value;
        auto dst = thr_P.retile_D(prob[ki & 1]);
        if constexpr (kNarrowPv) {
            cute::for_each(cute::make_int_sequence<PV_ROWS / 16>{}, [&](auto m) {
                cute::copy(copy_P, tP(_, m, Int<ki>{}), dst(_, m, _0{}));
            });
        } else {
            cute::copy(copy_P, tP(_, _, Int<ki>{}), dst(_, _, _0{}));
        }
    };
    auto load_v = [&](auto s) {
        constexpr int si = decltype(s)::value;
        constexpr int ki = si >> 1;
        auto dst = thr_Vt.retile_D(val[si % kVDepth]);
        if constexpr ((si & 1) == 0) cute::copy(copy_Vt, tVlo(_, _, Int<ki>{}), dst(_, _, _0{}));
        else                         cute::copy(copy_Vt, tVhi(_, _, Int<ki>{}), dst(_, _, _0{}));
    };

    load_p(Int<0>{});
    load_v(Int<0>{});
    if constexpr (DEEP_V_PIPE) load_v(Int<1>{});

    if constexpr (DO_SCALE) {
        if (__ppu_read_firstlane(need_scale_mask) != 0u) {
            auto rc_lo = make_tensor(rO_lo.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_lo.layout()));
            auto rc_hi = make_tensor(rO_hi.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_hi.layout()));
            auto scale_row_pk2 = [&](auto& rc, auto m_c, float2 s2) {
                constexpr int m = decltype(m_c)::value;
                #pragma unroll
                for (int n = 0; n < (kNarrowPv ? 8 : 16); n += 2) {
                    const float2 v = __fmul2_rn(float2{rc(m, n), rc(m, n + 1)}, s2);
                    rc(m, n) = v.x; rc(m, n + 1) = v.y;
                }
            };
            if constexpr (kNarrowPv) {
                cute::for_each(cute::make_int_sequence<PV_ROWS / 16>{}, [&](auto tile) {
                    constexpr int t = decltype(tile)::value;
                    if (__ppu_read_firstlane((need_scale_mask >> (t * 8)) & 0xffu)) {
                        const int row = t * 16 + ((tid_wg & 31) >> 2);
                        const float2 x = {sScale_stage[row], sScale_stage[row]};
                        const float2 y = {sScale_stage[row + 8], sScale_stage[row + 8]};
                        scale_row_pk2(rc_lo, Int<2 * t>{}, x); scale_row_pk2(rc_hi, Int<2 * t>{}, x);
                        scale_row_pk2(rc_lo, Int<2 * t + 1>{}, y); scale_row_pk2(rc_hi, Int<2 * t + 1>{}, y);
                    }
                });
            } else {
                const uint32_t wm_lo = __ppu_read_firstlane((tid_wg >> 5) & 1);
                const uint32_t pair_mask = __ppu_read_firstlane((need_scale_mask >> (wm_lo * 8)) & 0x00ff00ffu);
                const int r0 = wm_lo * 16 + ((tid_wg & 31) >> 2);
                if (__ppu_read_firstlane((pair_mask & 0xffu) != 0u)) {
                    const float2 s0 = {sScale_stage[r0],     sScale_stage[r0]};
                    const float2 s1 = {sScale_stage[r0 + 8], sScale_stage[r0 + 8]};
                    scale_row_pk2(rc_lo, Int<0>{}, s0); scale_row_pk2(rc_hi, Int<0>{}, s0);
                    scale_row_pk2(rc_lo, Int<1>{}, s1); scale_row_pk2(rc_hi, Int<1>{}, s1);
                }
                if (__ppu_read_firstlane((pair_mask >> 16) != 0u)) {
                    const float2 s2 = {sScale_stage[r0 + 32], sScale_stage[r0 + 32]};
                    const float2 s3 = {sScale_stage[r0 + 40], sScale_stage[r0 + 40]};
                    scale_row_pk2(rc_lo, Int<2>{}, s2); scale_row_pk2(rc_hi, Int<2>{}, s2);
                    scale_row_pk2(rc_lo, Int<3>{}, s3); scale_row_pk2(rc_hi, Int<3>{}, s3);
                }
            }
        }
    }

    // 1:1 interleaved TSM swizzle loads and Tensor-Cell MMAs avoid saturating the TSM load queue before MMA #0.
    if constexpr (DEEP_V_PIPE) {
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto k) {
            constexpr int ki = decltype(k)::value;
            if constexpr (2 * ki + 2 < 8) load_v(Int<2 * ki + 2>{});
            if constexpr (kNarrowPv && !EARLY_V_SYNC && ki == 3) {
                // A pending refill targets a different bank. Let QK consume it
                // while this warp finishes the two register-only MMAs.
                if (prefetched_bank >= 0) {
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __ppu_barrier_arrive(__ppu_read_firstlane(3 + prefetched_bank), 512, kTsmBarFc);
                }
            }
            // All V loads are complete before the final pair of register MMAs.
            if constexpr (EARLY_V_SYNC && ki == 3) __ppu_barrier_sync(7, 256, kConsBarFc);
            cute::gemm(mma, prob[ki & 1](_, _, _0{}), val[(2 * ki) & 3](_, _, _0{}), rO_lo);
            if constexpr (2 * ki + 3 < 8) load_v(Int<2 * ki + 3>{});
            if constexpr (ki + 1 < 4) load_p(Int<ki + 1>{});
            cute::gemm(mma, prob[ki & 1](_, _, _0{}), val[(2 * ki + 1) & 3](_, _, _0{}), rO_hi);
        });
    } else {
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto k) {
            constexpr int ki = decltype(k)::value;
            load_v(Int<2 * ki + 1>{});
            if constexpr (ki == 3) {
                // Publish the previous KV copy before the final two register MMAs.
                // It targets a different bank than the V tile still in use.
                if (prefetched_bank >= 0) {
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __ppu_barrier_arrive(__ppu_read_firstlane(3 + prefetched_bank), 512, kTsmBarFc);
                }
            }
            // The three-stage pipeline issues its last V read here. The
            // final two MMAs use registers, so the bank can be fenced now.
            if constexpr (EARLY_V_SYNC && ki == 3) __ppu_barrier_sync(7, 256, kConsBarFc);
            cute::gemm(mma, prob[ki & 1](_, _, _0{}), val[(2 * ki) % 3](_, _, _0{}), rO_lo);
            if constexpr (2 * ki + 2 < 8) load_v(Int<2 * ki + 2>{});
            if constexpr (ki + 1 < 4) load_p(Int<ki + 1>{});
            cute::gemm(mma, prob[ki & 1](_, _, _0{}), val[(2 * ki + 1) % 3](_, _, _0{}), rO_hi);
        });
    }
}

template <bool APPLY_OROPE, typename FragO>
__forceinline__ __device__ void wg1_channel4096_pre_amax(
    const FragO& rO_lo, const FragO& rO_hi, float (&raw_max)[4])
{
    auto rc_lo = make_tensor(rO_lo.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_lo.layout()));
    auto rc_hi = make_tensor(rO_hi.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_hi.layout()));
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
        constexpr int m = decltype(m_slot)::value;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 16; n += 4) {
            a0 = fmaxf(a0, fabsf(rc_lo(m, n)));
            a1 = fmaxf(a1, fabsf(rc_lo(m, n + 1)));
            a2 = fmaxf(a2, fabsf(rc_lo(m, n + 2)));
            a3 = fmaxf(a3, fabsf(rc_lo(m, n + 3)));
        }
        #pragma unroll
        for (int n = 0; n < 16; n += 4) {
            if constexpr (APPLY_OROPE) {
                if (n == 8) {
                    a0 = fmaxf(a0, fabsf(rc_hi(m, 8)));
                    a1 = fmaxf(a1, fabsf(rc_hi(m, 9)));
                } else if (n == 12) {
                    a0 = fmaxf(a0, fabsf(rc_hi(m, 12)));
                    a1 = fmaxf(a1, fabsf(rc_hi(m, 13)));
                } else {
                    a0 = fmaxf(a0, fabsf(rc_hi(m, n)));
                    a1 = fmaxf(a1, fabsf(rc_hi(m, n + 1)));
                    a2 = fmaxf(a2, fabsf(rc_hi(m, n + 2)));
                    a3 = fmaxf(a3, fabsf(rc_hi(m, n + 3)));
                }
            } else {
                a0 = fmaxf(a0, fabsf(rc_hi(m, n)));
                a1 = fmaxf(a1, fabsf(rc_hi(m, n + 1)));
                a2 = fmaxf(a2, fabsf(rc_hi(m, n + 2)));
                a3 = fmaxf(a3, fabsf(rc_hi(m, n + 3)));
            }
        }
        raw_max[m] = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
    });
}

template <bool APPLY_OROPE, typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_channel4096_finish_prepare(
    FragO& rO_hi, const float (&raw_max)[4], int q_ring, SmemPlan& smem, int tid_wg)
{
    auto rc_hi = make_tensor(rO_hi.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_hi.layout()));
    const int w      = __ppu_read_firstlane(tid_wg >> 5);
    const int n_grp  = __ppu_read_firstlane(w >> 1);
    const int w_m    = __ppu_read_firstlane(w & 1);
    const int st_row = w_m * 16 + ((tid_wg & 31) >> 2);
    const float facs[4] = {
        smem.sSinkScale[q_ring][st_row],
        smem.sSinkScale[q_ring][st_row + 8],
        smem.sSinkScale[q_ring][st_row + 32],
        smem.sSinkScale[q_ring][st_row + 40]
    };

    if constexpr (APPLY_OROPE) {
        const float* rope = smem.sRope[q_ring];
        const unsigned lane = tid_wg & 3;
        const int pair = 16 * (tid_wg >> 7) + 8 * ((tid_wg >> 6) & 1) + lane;
        const float c0 = rope[pair],     s0 = -rope[32 + pair];
        const float c1 = rope[pair + 4], s1 = -rope[36 + pair];
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
            constexpr int m = decltype(m_slot)::value;
            const float2 r0 = wg1_orope_rot(rc_hi(m, 10), rc_hi(m, 11), facs[m], c0, s0);
            const float2 r1 = wg1_orope_rot(rc_hi(m, 14), rc_hi(m, 15), facs[m], c1, s1);
            rc_hi(m, 10) = r0.x; rc_hi(m, 11) = r0.y;
            rc_hi(m, 14) = r1.x; rc_hi(m, 15) = r1.y;
        });
    }

    float mxs[4];
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
        constexpr int m = decltype(m_slot)::value;
        const float fac = facs[m];
        const bool fac_ok = is_pos_finite(fac);
        float mx = fac_ok ? (raw_max[m] * fac) : 0.0f;
        if constexpr (APPLY_OROPE) {
            const float mr = fmaxf(fmaxf(fabsf(rc_hi(m, 10)), fabsf(rc_hi(m, 11))),
                                   fmaxf(fabsf(rc_hi(m, 14)), fabsf(rc_hi(m, 15))));
            mx = fmaxf(mx, mr);
        }
        mxs[m] = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
    });
    if ((tid_wg & 31) == 0) {
        const int base_g = n_grp * 8 + w_m * 2;
        smem.sGroupPartials[base_g + 0] = mxs[0];
        smem.sGroupPartials[base_g + 1] = mxs[1];
        smem.sGroupPartials[base_g + 4] = mxs[2];
        smem.sGroupPartials[base_g + 5] = mxs[3];
    }
}

template <bool APPLY_OROPE, typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_channel4096_prepare(
    FragO& rO_lo, FragO& rO_hi, int q_ring, SmemPlan& smem, int tid_wg)
{
    auto rc_lo = make_tensor(rO_lo.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_lo.layout()));
    auto rc_hi = make_tensor(rO_hi.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_hi.layout()));
    const int w      = __ppu_read_firstlane(tid_wg >> 5);
    const int n_grp  = __ppu_read_firstlane(w >> 1);
    const int w_m    = __ppu_read_firstlane(w & 1);
    const int st_row = w_m * 16 + ((tid_wg & 31) >> 2);
    const float facs[4] = {
        smem.sSinkScale[q_ring][st_row],
        smem.sSinkScale[q_ring][st_row + 8],
        smem.sSinkScale[q_ring][st_row + 32],
        smem.sSinkScale[q_ring][st_row + 40]
    };

    if constexpr (APPLY_OROPE) {
        const float* rope = smem.sRope[q_ring];
        const unsigned lane = tid_wg & 3;
        const int pair = 16 * (tid_wg >> 7) + 8 * ((tid_wg >> 6) & 1) + lane;
        const float c0 = rope[pair],     s0 = -rope[32 + pair];
        const float c1 = rope[pair + 4], s1 = -rope[36 + pair];
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
            constexpr int m = decltype(m_slot)::value;
            const float2 r0 = wg1_orope_rot(rc_hi(m, 10), rc_hi(m, 11), facs[m], c0, s0);
            const float2 r1 = wg1_orope_rot(rc_hi(m, 14), rc_hi(m, 15), facs[m], c1, s1);
            rc_hi(m, 10) = r0.x; rc_hi(m, 11) = r0.y;
            rc_hi(m, 14) = r1.x; rc_hi(m, 15) = r1.y;
        });
    }

    float mxs[4];
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
        constexpr int m = decltype(m_slot)::value;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 16; n += 4) {
            a0 = fmaxf(a0, fabsf(rc_lo(m, n)));
            a1 = fmaxf(a1, fabsf(rc_lo(m, n + 1)));
            a2 = fmaxf(a2, fabsf(rc_lo(m, n + 2)));
            a3 = fmaxf(a3, fabsf(rc_lo(m, n + 3)));
        }
        #pragma unroll
        for (int n = 0; n < 16; n += 4) {
            if constexpr (APPLY_OROPE) {
                if (n == 8) {
                    a0 = fmaxf(a0, fabsf(rc_hi(m, 8)));
                    a1 = fmaxf(a1, fabsf(rc_hi(m, 9)));
                } else if (n == 12) {
                    a0 = fmaxf(a0, fabsf(rc_hi(m, 12)));
                    a1 = fmaxf(a1, fabsf(rc_hi(m, 13)));
                } else {
                    a0 = fmaxf(a0, fabsf(rc_hi(m, n)));
                    a1 = fmaxf(a1, fabsf(rc_hi(m, n + 1)));
                    a2 = fmaxf(a2, fabsf(rc_hi(m, n + 2)));
                    a3 = fmaxf(a3, fabsf(rc_hi(m, n + 3)));
                }
            } else {
                a0 = fmaxf(a0, fabsf(rc_hi(m, n)));
                a1 = fmaxf(a1, fabsf(rc_hi(m, n + 1)));
                a2 = fmaxf(a2, fabsf(rc_hi(m, n + 2)));
                a3 = fmaxf(a3, fabsf(rc_hi(m, n + 3)));
            }
        }
        const float fac = facs[m];
        const bool fac_ok = is_pos_finite(fac);
        float mx = fac_ok ? (fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)) * fac) : 0.0f;
        if constexpr (APPLY_OROPE) {
            const float mr = fmaxf(fmaxf(fabsf(rc_hi(m, 10)), fabsf(rc_hi(m, 11))),
                                   fmaxf(fabsf(rc_hi(m, 14)), fabsf(rc_hi(m, 15))));
            mx = fmaxf(mx, mr);
        }
        mxs[m] = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
    });
    if ((tid_wg & 31) == 0) {
        const int base_g = n_grp * 8 + w_m * 2;
        smem.sGroupPartials[base_g + 0] = mxs[0];
        smem.sGroupPartials[base_g + 1] = mxs[1];
        smem.sGroupPartials[base_g + 4] = mxs[2];
        smem.sGroupPartials[base_g + 5] = mxs[3];
    }
}

// Zero-SMEM register-direct FP8 channel4096 epilogue: eliminates 128 KiB TSM staging +
// 2 epilogue barriers, releases bank[b_last] immediately after PV[N-1], and keeps the
// compiled binary under the 32 KiB L1 I-cache threshold via 7-inst packed FP8 quad stores.
template <bool APPLY_OROPE, int H_Q_STATIC, bool USE_CACHED_STORE = false, typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_epilogue_reg_direct_ch4k_body(
    FragO& rO_lo, FragO& rO_hi, int q_ring, SmemPlan& smem,
    const WipcParams& params, int batch_idx, int h_offset, int tid_wg)
{
    __ppu_barrier_sync(7, 256, kTsmBarFc);

    auto rc_lo = make_tensor(rO_lo.data(),
        flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_lo.layout()));
    auto rc_hi = make_tensor(rO_hi.data(),
        flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_hi.layout()));

    const int w      = __ppu_read_firstlane(tid_wg >> 5);
    const int n_grp  = __ppu_read_firstlane(w >> 1);
    const int w_m    = __ppu_read_firstlane(w & 1);
    const int lane   = tid_wg & 31;
    const int r8     = lane >> 2;
    const int c4     = lane & 3;
    const uint32_t perm_sel = ((c4 & 1) != 0) ? 0x3276u : 0x5410u;
    const int st_row = w_m * 16 + r8;

    const int64_t h_stride = (H_Q_STATIC > 0) ? int64_t(H_Q_STATIC) : int64_t(params.h_q);
    const int h_group_base = (H_Q_STATIC == 64) ? 0 : __ppu_read_firstlane(h_offset >> 3);

    const int groups[4] = {
        __ppu_read_firstlane(w_m * 2 + 0),
        __ppu_read_firstlane(w_m * 2 + 1),
        __ppu_read_firstlane(w_m * 2 + 4),
        __ppu_read_firstlane(w_m * 2 + 5)
    };
    const float facs[4] = {
        smem.sSinkScale[q_ring][st_row],
        smem.sSinkScale[q_ring][st_row + 8],
        smem.sSinkScale[q_ring][st_row + 32],
        smem.sSinkScale[q_ring][st_row + 40]
    };

    float g_inv[4], comb[4];
    uint32_t ok_masks[4];
    float* sf_base = reinterpret_cast<float*>(params.out_sf)
                   + int64_t(batch_idx) * params.stride_out_sf_token
                   + int64_t(h_group_base) * params.stride_out_sf_group;

    #pragma unroll 1
    for (int m = 0; m < 4; ++m) {
        const int g = groups[m];
        const float g_amax = fmaxf(1e-4f, fmaxf(
            fmaxf(smem.sGroupPartials[0 * 8 + g], smem.sGroupPartials[1 * 8 + g]),
            fmaxf(smem.sGroupPartials[2 * 8 + g], smem.sGroupPartials[3 * 8 + g])));
        const float g_scale = __uint_as_float(__ppu_read_firstlane(__float_as_uint(g_amax * (1.0f / 448.0f))));
        g_inv[m]    = __uint_as_float(__ppu_read_firstlane(__float_as_uint(__fdividef(1.0f, g_scale))));
        const bool ok = is_pos_finite(facs[m]);
        ok_masks[m] = ok ? 0xffffffffu : 0u;
        comb[m]     = ok ? (facs[m] * g_inv[m]) : 0.0f;
        if (n_grp == 0 && lane == 0) {
            if constexpr (USE_CACHED_STORE) {
                sf_base[int64_t(g) * params.stride_out_sf_group] = g_scale;
            } else {
                __stcs(sf_base + int64_t(g) * params.stride_out_sf_group, g_scale);
            }
        }
    }

    const int sub32_tile = __ppu_read_firstlane(n_grp >> 1);
    const int half16_off = __ppu_read_firstlane((n_grp & 1) * 16);
    const int lane_b_off = r8 * 32 + half16_off + ((c4 & 1) * 8) + ((c4 >> 1) * 4);
    uint8_t* const tok_out = params.out_ptr
                           + int64_t(batch_idx) * (h_stride * 512)
                           + int64_t(h_group_base) * 4096
                           + lane_b_off + sub32_tile * 256;

    auto emit_quad = [&](float a0, float a1, float a4, float a5, float mult, uint32_t om, uint8_t* dst_u8) {
        const float2 m2  = {mult, mult};
        const float2 x0  = __fmul2_rn(float2{a0, a1}, m2);
        const float2 x1  = __fmul2_rn(float2{a4, a5}, m2);
        const int hi     = __ppu_f322e4m3_rtte(x1.x, x1.y, 0, 0);
        const uint32_t q = uint32_t(__ppu_f322e4m3_rtte(x0.x, x0.y, hi, 1));
        const uint32_t r = __shfl_xor_sync(0xffffffffu, q, 1);
        const uint32_t p = __byte_perm(q, r, perm_sel) & om;
        if constexpr (USE_CACHED_STORE) {
            *reinterpret_cast<uint32_t*>(dst_u8) = p;
        } else {
            __stcs(reinterpret_cast<uint32_t*>(dst_u8), p);
        }
    };

    cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
        constexpr int m = decltype(m_slot)::value;
        uint8_t* const g_out = tok_out + int64_t(groups[m]) * 4096;
        const float cm    = comb[m];
        const uint32_t om = ok_masks[m];
        const float gi    = g_inv[m];
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto t_slot) {
            constexpr int tile = decltype(t_slot)::value;
            constexpr int n = (tile / 2) * 8 + (tile % 2) * 2;
            emit_quad(rc_lo(m, n), rc_lo(m, n + 1), rc_lo(m, n + 4), rc_lo(m, n + 5),
                      cm, om, g_out + (tile * 2) * 256);
        });
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto t_slot) {
            constexpr int tile = decltype(t_slot)::value;
            constexpr int n = (tile / 2) * 8 + (tile % 2) * 2;
            if constexpr (APPLY_OROPE && tile == 3) {
                emit_quad(rc_hi(m, n), rc_hi(m, n + 1), rc_hi(m, n + 4), rc_hi(m, n + 5),
                          gi, 0xffffffffu, g_out + (8 + tile * 2) * 256);
            } else {
                emit_quad(rc_hi(m, n), rc_hi(m, n + 1), rc_hi(m, n + 4), rc_hi(m, n + 5),
                          cm, om, g_out + (8 + tile * 2) * 256);
            }
        });
    });
}

template <bool APPLY_OROPE, int H_Q_STATIC, typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_epilogue_reg_direct_ch4k(
    FragO& rO_lo, FragO& rO_hi, int q_ring, SmemPlan& smem,
    const WipcParams& params, int batch_idx, int h_offset, int tid_wg)
{
    wg1_channel4096_prepare<APPLY_OROPE>(rO_lo, rO_hi, q_ring, smem, tid_wg);
    wg1_epilogue_reg_direct_ch4k_body<APPLY_OROPE, H_Q_STATIC, false>(
        rO_lo, rO_hi, q_ring, smem, params, batch_idx, h_offset, tid_wg);
}

template <bool APPLY_OROPE, int H_Q_STATIC, typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_epilogue_reg_direct_ch4k_pre(
    FragO& rO_lo, FragO& rO_hi, const float (&raw_max)[4], int q_ring, SmemPlan& smem,
    const WipcParams& params, int batch_idx, int h_offset, int tid_wg)
{
    wg1_channel4096_finish_prepare<APPLY_OROPE>(rO_hi, raw_max, q_ring, smem, tid_wg);
    wg1_epilogue_reg_direct_ch4k_body<APPLY_OROPE, H_Q_STATIC, true>(
        rO_lo, rO_hi, q_ring, smem, params, batch_idx, h_offset, tid_wg);
}

// The ordinary BF16 output is row-major. Store each adjacent pair from
// the PV accumulator directly, freeing the last KV bank before conversion.
template <int H_Q_STATIC, typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_store_bf16_half(
    FragO& rO, int col_offset, int q_ring, const SmemPlan& smem,
    const WipcParams& params, int batch_idx, int h_offset, int tid_wg)
{
    auto rc = make_tensor(rO.data(),
        flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO.layout()));
    constexpr bool kNarrowPv = kPvRowsFor<H_Q_STATIC> < 64;
    const int heads = logical_heads<H_Q_STATIC>(params);
    const int warp = tid_wg >> 5;
    const int st_row = (kNarrowPv ? 0 : (warp & 1) * 16) + ((tid_wg & 31) >> 2);
    // The paired V layout interleaves 8-column groups. With 1x8 PV,
    // warps 4..7 write the upper eight columns of each 16-column group.
    const int warp_col = kNarrowPv ? (warp & 3) * 16 + (warp >> 2) * 8 : (warp >> 1) * 16;
    const int st_col = warp_col + (tid_wg & 3) * 2 + col_offset;
    cute::for_each(cute::make_int_sequence<kNarrowPv ? (H_Q_STATIC + 7) / 8 : 4>{}, [&](auto m_slot) {
        constexpr int m = decltype(m_slot)::value;
        const int head = st_row + (m & 1) * 8 + (m >> 1) * (kNarrowPv ? 16 : 32);
        if constexpr (H_Q_STATIC % 64 != 0) {
            if (h_offset + head >= heads) return;
        }
        const float raw_sf = smem.sSinkScale[q_ring][head];
        const float sf = (__float_as_uint(raw_sf) < 0x7f800000u) ? raw_sf : 0.0f;
        InputT* dst = reinterpret_cast<InputT*>(params.out_ptr)
                    + (int64_t(batch_idx) * heads + h_offset + head) * 512 + st_col;
        cute::for_each(cute::make_int_sequence<kNarrowPv ? 4 : 8>{}, [&](auto pair) {
            constexpr int t = decltype(pair)::value;
            constexpr int n = (t >> 2) * 8 + (t & 1) * 4 + (t & 2);
            const float2 p = __fmul2_rn(float2{rc(m, n), rc(m, n + 1)}, float2{sf, sf});
            *reinterpret_cast<__ppu_bfloat162*>(dst + (t >> 1) * 64 + (t & 1) * (kNarrowPv ? 128 : 8)) =
                FLASH_MLA_FLOAT22BF162_RN({(p.x == p.x) ? p.x : 0.0f, (p.y == p.y) ? p.y : 0.0f});
        });
    });
}

template <bool APPLY_OROPE, typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_stage_ro_half(
    FragO& rO, float* base0, float* base1, int st_row, int q_ring, const SmemPlan& smem, int tid_wg)
{
    auto rowcol = make_tensor(rO.data(),
        flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO.layout()));
    constexpr int kPlainTiles = APPLY_OROPE ? 3 : 4;
    cute::for_each(cute::make_int_sequence<kPlainTiles>{}, [&](auto t_slot) {
        constexpr int tile = decltype(t_slot)::value;
        constexpr int n = (tile / 2) * 8 + (tile % 2) * 2;
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
            constexpr int m = decltype(m_slot)::value;
            constexpr int delta = (m & 1) * 512 + (m >> 1) * 2048 + tile * 4096;
            *reinterpret_cast<float2*>(base0 + delta) = float2{rowcol(m, n), rowcol(m, n + 1)};
            *reinterpret_cast<float2*>(base1 + delta) = float2{rowcol(m, n + 4), rowcol(m, n + 5)};
        });
    });
    if constexpr (APPLY_OROPE) {
        const float* rope = smem.sRope[q_ring];
        const int pair = 16 * (tid_wg >> 7) + 8 * ((tid_wg >> 6) & 1) + (tid_wg & 3);
        const float c0 = rope[pair],     s0 = -rope[32 + pair];
        const float c1 = rope[pair + 4], s1 = -rope[36 + pair];
        const float facs[4] = {
            smem.sSinkScale[q_ring][st_row],      smem.sSinkScale[q_ring][st_row + 8],
            smem.sSinkScale[q_ring][st_row + 32], smem.sSinkScale[q_ring][st_row + 40]};
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
            constexpr int m = decltype(m_slot)::value;
            constexpr int delta = (m & 1) * 512 + (m >> 1) * 2048 + 3 * 4096;
            *reinterpret_cast<float2*>(base0 + delta) = wg1_orope_rot(rowcol(m, 10), rowcol(m, 11), facs[m], c0, s0);
            *reinterpret_cast<float2*>(base1 + delta) = wg1_orope_rot(rowcol(m, 14), rowcol(m, 15), facs[m], c1, s1);
        });
    }
}

// Compact runtime half_id loop for ENABLE_NORM FP8-b32 (HEAD_DIM == 512) epilogue,
// keeping the kernel instruction footprint below the 32 KiB L1 I-cache threshold despite extra Q-norm code.
template <int H_Q_STATIC, typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_epilogue_fp8_b32_shared(
    FragO& rO_lo, FragO& rO_hi, uint32_t bank_off, int free_bar_id, int q_ring,
    SmemPlan& smem, const WipcParams& params, int batch_idx, int h_offset, int tid_wg)
{
    float* stage_ptr = reinterpret_cast<float*>(smem_ptr_u(bank_off));
    auto half = make_tensor(make_smem_ptr(stage_ptr), SmemLayoutOHalf{});
    const int st_row = ((tid_wg >> 5) & 1) * 16 + ((tid_wg & 31) >> 2);
    const int st_col = 32 * (tid_wg >> 7) + 16 * ((tid_wg >> 6) & 1) + 2 * (tid_wg & 3);
    float* const base0 = &half(st_row, st_col);
    float* const base1 = &half(st_row, st_col + 8);

    const int64_t h_stride = (H_Q_STATIC > 0) ? int64_t(H_Q_STATIC) : int64_t(params.h_q);
    const int group        = __ppu_read_firstlane(tid_wg >> 5);
    const int lane         = tid_wg & 31;
    const int in_group     = lane & 7;
    const int t_loc        = lane >> 3;
    const int head         = group * 8 + in_group;
    const int h_group_base = __ppu_read_firstlane(h_offset >> 3);
    const float raw_sf     = smem.sSinkScale[q_ring][head];
    const int col0         = t_loc * 32;
    const int off0         = int(half.layout()(make_coord(head, col0)));
    const int64_t out_elem_base = int64_t(batch_idx) * (h_stride * 512)
                                + int64_t(h_group_base + group) * 4096;
    const int64_t sf_word_stride = params.stride_out_sf_word;
    const int64_t sf_tile_stride = 2 * sf_word_stride;
    uint32_t* const sf_base = params.out_sf
        + int64_t(batch_idx) * params.stride_out_sf_token
        + int64_t(h_group_base + group) * params.stride_out_sf_group
        + int64_t(in_group >> 2) * sf_word_stride
        + int64_t(t_loc) * sf_tile_stride;

    #pragma unroll 1
    for (int half_id = 0; half_id < 2; ++half_id) {
        if (half_id == 0) wg1_stage_ro_half<false>(rO_lo, base0, base1, st_row, q_ring, smem, tid_wg);
        else              wg1_stage_ro_half<true>(rO_hi, base0, base1, st_row, q_ring, smem, tid_wg);
        __ppu_barrier_sync(7, 256, kTsmBarFc);

        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int off = off0 + pass * 8192;
            alignas(16) float cur[32];
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                *reinterpret_cast<float4*>(cur + i) = *reinterpret_cast<const float4*>(stage_ptr + (off ^ i));
            }
            if (pass == 1) {
                if (half_id == 0) __ppu_barrier_sync(7, 256, kTsmBarFc);
                else              __ppu_barrier_arrive(free_bar_id, 512, kTsmBarFc);
            }
            const float sf_eff = (half_id == 1 && pass == 1 && t_loc >= 2) ? 1.0f : raw_sf;
            uint8_t* warp_out = params.out_ptr + out_elem_base + (half_id * 8 + pass * 4) * 256;
            wg1_quant_store_fp8_b32(
                cur, sf_eff, reinterpret_cast<uint4*>(warp_out + lane * 32),
                sf_base + (half_id * 8 + pass * 4) * sf_tile_stride, in_group);
        }
    }
}

template <int HALF_ID, int HEAD_DIM, bool FUSED, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE, int H_Q_STATIC,
          typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_epilogue_half(
    FragO& rO, uint32_t bank_off, int free_bar_id, int q_ring,
    SmemPlan& smem, const WipcParams& params, int batch_idx, int h_offset,
    float& group_scale_inv, int tid_wg)
{
    constexpr bool kApplyORope = FUSED && (HEAD_DIM == 512);
    float* stage_ptr = reinterpret_cast<float*>(smem_ptr_u(bank_off));
    auto half = make_tensor(make_smem_ptr(stage_ptr), SmemLayoutOHalf{});
    const int st_row = ((tid_wg >> 5) & 1) * 16 + ((tid_wg & 31) >> 2);
    const int st_col = 32 * (tid_wg >> 7) + 16 * ((tid_wg >> 6) & 1) + 2 * (tid_wg & 3);
    float* const base0 = &half(st_row, st_col);
    float* const base1 = &half(st_row, st_col + 8);

    wg1_stage_ro_half<HALF_ID == 1 && kApplyORope && !PER_TOKEN_SCALE>(
        rO, base0, base1, st_row, q_ring, smem, tid_wg);

    __ppu_barrier_sync(7, 256, kTsmBarFc);

    const int64_t h_stride = (H_Q_STATIC > 0) ? int64_t(H_Q_STATIC) : int64_t(params.h_q);

    if constexpr (!FUSED) {
        const int w     = __ppu_read_firstlane(tid_wg >> 5);
        const int lane  = tid_wg & 31;
        const int h_loc = lane >> 3;
        const int c_loc = lane & 7;
        const int head0 = w * 4 + h_loc;
        const int head1 = head0 + 32;
        const int col_c = c_loc * 8;
        const int off0  = int(half.layout()(make_coord(head0, col_c)));
        const int off1  = int(half.layout()(make_coord(head1, col_c)));

        alignas(16) float vals[32];
        alignas(16) float pref[32];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int base = off0 + k * 4096;
            *reinterpret_cast<float4*>(vals + k * 8)     = *reinterpret_cast<const float4*>(stage_ptr + base);
            *reinterpret_cast<float4*>(vals + k * 8 + 4) = *reinterpret_cast<const float4*>(stage_ptr + (base ^ 4));
        }

        auto store_bf16_pass = [&](auto pass_tag) {
            constexpr int pass = decltype(pass_tag)::value;
            const int head = (pass == 0) ? head0 : head1;
            const float raw_sf = smem.sSinkScale[q_ring][head];
            const bool sf_ok = (__float_as_uint(raw_sf) < 0x7f800000u);
            const float sf = sf_ok ? raw_sf : 0.0f;
            float (&cur)[32] = (pass == 0) ? vals : pref;
            if constexpr (pass == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int base = off1 + k * 4096;
                    *reinterpret_cast<float4*>(pref + k * 8)     = *reinterpret_cast<const float4*>(stage_ptr + base);
                    *reinterpret_cast<float4*>(pref + k * 8 + 4) = *reinterpret_cast<const float4*>(stage_ptr + (base ^ 4));
                }
                __ppu_sched_bound();
            }
            InputT* dst_row = reinterpret_cast<InputT*>(params.out_ptr)
                            + (int64_t(batch_idx) * h_stride + h_offset + head) * 512
                            + HALF_ID * 256 + col_c;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                alignas(16) uint32_t packed[4];
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const float2 p = __fmul2_rn(float2{cur[k * 8 + i], cur[k * 8 + i + 1]}, float2{sf, sf});
                    const __ppu_bfloat162 bf = FLASH_MLA_FLOAT22BF162_RN({
                        (p.x == p.x) ? p.x : 0.0f,
                        (p.y == p.y) ? p.y : 0.0f});
                    packed[i >> 1] = *reinterpret_cast<const uint32_t*>(&bf);
                }
                *reinterpret_cast<uint4*>(dst_row + k * 64) = *reinterpret_cast<const uint4*>(packed);
            }
        };

        store_bf16_pass(Int<0>{});
        if constexpr (HALF_ID == 0) __ppu_barrier_sync(7, 256, kTsmBarFc);
        else                        __ppu_barrier_arrive(free_bar_id, 512, kTsmBarFc);
        store_bf16_pass(Int<1>{});
        return;
    }

    const int group        = __ppu_read_firstlane(tid_wg / 32);
    const int lane         = tid_wg & 31;
    if constexpr (OUT_FMT == OutputFormat::BF16) {
        const int in_group     = lane >> 2;
        const int c4           = lane & 3;
        const int head         = group * 8 + in_group;
        const int h_group_base = h_offset >> 3;
        const float raw_sf     = smem.sSinkScale[q_ring][head];
        const int col0         = c4 * 8;
        const int off0         = int(half.layout()(make_coord(head, col0)));
        const int off1         = off0 + 8192;
        const int64_t out_elem_base = int64_t(batch_idx) * (h_stride * 512)
                                    + int64_t(h_group_base + group) * 4096;
        alignas(16) float vals[32];
        alignas(16) float pref[32];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int base = (off0 + (t >> 1) * 4096) ^ ((t & 1) * 32);
            *reinterpret_cast<float4*>(vals + t * 8)     = *reinterpret_cast<const float4*>(stage_ptr + base);
            *reinterpret_cast<float4*>(vals + t * 8 + 4) = *reinterpret_cast<const float4*>(stage_ptr + (base ^ 4));
        }
        auto bf16_pass = [&](auto pass_tag) {
            constexpr int pass = decltype(pass_tag)::value;
            float (&cur)[32] = (pass == 0) ? vals : pref;
            if constexpr (pass == 0) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int base = (off1 + (t >> 1) * 4096) ^ ((t & 1) * 32);
                    *reinterpret_cast<float4*>(pref + t * 8)     = *reinterpret_cast<const float4*>(stage_ptr + base);
                    *reinterpret_cast<float4*>(pref + t * 8 + 4) = *reinterpret_cast<const float4*>(stage_ptr + (base ^ 4));
                }
                __ppu_sched_bound();
            }
            InputT* warp_out = reinterpret_cast<InputT*>(params.out_ptr)
                             + out_elem_base + (HALF_ID * 8 + pass * 4) * 256
                             + in_group * 32 + col0;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float sf_eff = (kApplyORope && HALF_ID == 1 && pass == 1 && t >= 2) ? 1.0f : raw_sf;
                const bool sf_ok = (__float_as_uint(sf_eff) < 0x7f800000u);
                const float sf = sf_ok ? sf_eff : 0.0f;
                alignas(16) uint32_t packed[4];
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const float2 p = __fmul2_rn(float2{cur[t * 8 + i], cur[t * 8 + i + 1]}, float2{sf, sf});
                    const __ppu_bfloat162 bf = FLASH_MLA_FLOAT22BF162_RN({
                        (p.x == p.x) ? p.x : 0.0f,
                        (p.y == p.y) ? p.y : 0.0f});
                    packed[i >> 1] = *reinterpret_cast<const uint32_t*>(&bf);
                }
                *reinterpret_cast<uint4*>(warp_out + t * 256) = *reinterpret_cast<const uint4*>(packed);
            }
        };
        bf16_pass(Int<0>{});
        if constexpr (HALF_ID == 0) __ppu_barrier_sync(7, 256, kTsmBarFc);
        else                        __ppu_barrier_arrive(free_bar_id, 512, kTsmBarFc);
        bf16_pass(Int<1>{});
        return;
    }
    const int in_group     = lane & 7;
    const int t_loc        = lane >> 3;
    const int head         = group * 8 + in_group;
    const int h_group_base = h_offset >> 3;
    const float raw_sf     = smem.sSinkScale[q_ring][head];

    if constexpr (PER_TOKEN_SCALE && HALF_ID == 0) {
        const float p0 = smem.sGroupPartials[0 * 8 + group];
        const float p1 = smem.sGroupPartials[1 * 8 + group];
        const float p2 = smem.sGroupPartials[2 * 8 + group];
        const float p3 = smem.sGroupPartials[3 * 8 + group];
        const float g_amax = fmaxf(1e-4f, fmaxf(fmaxf(p0, p1), fmaxf(p2, p3)));
        const float g_scale = g_amax / 448.0f;
        group_scale_inv = __fdividef(1.0f, g_scale);
        if (lane == 0) {
            reinterpret_cast<float*>(params.out_sf)[
                int64_t(batch_idx) * params.stride_out_sf_token
                + int64_t(h_group_base + group) * params.stride_out_sf_group] = g_scale;
        }
    }

    const int col0 = t_loc * 32;
    const int off0 = int(half.layout()(make_coord(head, col0)));
    const int64_t out_elem_base = int64_t(batch_idx) * (h_stride * 512)
                                + int64_t(h_group_base + group) * 4096;

    if constexpr (PER_TOKEN_SCALE) {
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int off = off0 + pass * 8192;
            alignas(16) float cur[32];
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                *reinterpret_cast<float4*>(cur + i) = *reinterpret_cast<const float4*>(stage_ptr + (off ^ i));
            }
            if (pass == 1) {
                if constexpr (HALF_ID == 0) __ppu_barrier_sync(7, 256, kTsmBarFc);
                else                        __ppu_barrier_arrive(free_bar_id, 512, kTsmBarFc);
            }
            const float sf_eff = (kApplyORope && HALF_ID == 1 && pass == 1 && t_loc >= 2) ? 1.0f : raw_sf;
            const bool sf_ok = is_pos_finite(sf_eff);
            const float mult = sf_ok ? (sf_eff * group_scale_inv) : 0.0f;
            if (__builtin_expect(__any_sync(0xffffffffu, !sf_ok), 0)) {
                if (!sf_ok) {
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) cur[i] = 0.0f;
                }
            }
            alignas(16) uint32_t packed_u32[8];
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const uint32_t hi = static_cast<uint32_t>(
                    __ppu_f322e4m3_rtte(cur[i + 2] * mult, cur[i + 3] * mult, 0, 0));
                packed_u32[i >> 2] = static_cast<uint32_t>(
                    __ppu_f322e4m3_rtte(cur[i] * mult, cur[i + 1] * mult, static_cast<int>(hi), 1));
            }
            uint8_t* warp_out = params.out_ptr + out_elem_base + (HALF_ID * 8 + pass * 4) * 256;
            auto* out_lane = reinterpret_cast<uint4*>(warp_out + lane * 32);
            __stcs(out_lane + 0, reinterpret_cast<const uint4*>(packed_u32)[0]);
            __stcs(out_lane + 1, reinterpret_cast<const uint4*>(packed_u32)[1]);
        }
    } else {
        const int64_t sf_word_stride = params.stride_out_sf_word;
        const int64_t sf_tile_stride = 2 * sf_word_stride;
        uint32_t* const sf_ptr0 = params.out_sf
            + int64_t(batch_idx) * params.stride_out_sf_token
            + int64_t(h_group_base + group) * params.stride_out_sf_group
            + int64_t(in_group >> 2) * sf_word_stride
            + int64_t(HALF_ID * 8 + t_loc) * sf_tile_stride;
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int off = off0 + pass * 8192;
            alignas(16) float cur[32];
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                *reinterpret_cast<float4*>(cur + i) = *reinterpret_cast<const float4*>(stage_ptr + (off ^ i));
            }
            if (pass == 1) {
                if constexpr (HALF_ID == 0) __ppu_barrier_sync(7, 256, kTsmBarFc);
                else                        __ppu_barrier_arrive(free_bar_id, 512, kTsmBarFc);
            }
            const float sf_eff = (kApplyORope && HALF_ID == 1 && pass == 1 && t_loc >= 2) ? 1.0f : raw_sf;
            uint8_t* warp_out = params.out_ptr + out_elem_base + (HALF_ID * 8 + pass * 4) * 256;
            wg1_quant_store_fp8_b32(
                cur, sf_eff, reinterpret_cast<uint4*>(warp_out + lane * 32),
                sf_ptr0 + pass * 4 * sf_tile_stride, in_group);
        }
    }
}

template <bool ENABLE_NORM, int HEAD_DIM = 512, typename FragQ, typename SmemPlan>
__forceinline__ __device__ void wg0_finish_q_to_regs(
    uint32_t q_off, int q_ring, SmemPlan& smem, FragQ (&rQ)[HEAD_DIM / 64], int tid_wg)
{
    __ppu_barrier_sync(6, 256, kTsmBarFc);
    wg0_apply_q_rope_inplace<HEAD_DIM, ENABLE_NORM>(q_off, q_ring, smem, tid_wg);
    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    __ppu_barrier_sync(6, 256, kTsmBarFc);
    wg0_load_all_q_regs<HEAD_DIM>(rQ, q_off, tid_wg);
    __ppu_barrier_sync(6, 256, kTsmBarFc);
}

template <int HEAD_DIM, bool KV_I64, uint32_t BANK1_OFF, typename SmemPlan>
__forceinline__ __device__ void wg1_preload_kv1(
    const WipcParams& params, const int* idx_row, int seqlen_k,
    uint32_t k_dst_lane, SmemPlan& smem, int tid_wg)
{
    int pre_idx1[2] = {-1, -1};
    prefetch_idx_row(idx_row, 1, seqlen_k, tid_wg, pre_idx1);
    issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, 0u, BANK1_OFF,
        smem.sValid[1], &smem.sHasInvalid[1], tid_wg, pre_idx1);
    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    __ppu_barrier_arrive(4, 512, kTsmBarFc);
}

// Select a loop in the narrow kernel without adding launch variants.
// A single wave has no cross-query prefetch and can peel the PV drain too.
enum class WipcSchedule { Default, SingleWave, Short, Peeled };

template <int HEAD_DIM, bool FUSED, bool ENABLE_NORM, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE,
          int H_Q_STATIC, bool KV_I64 = false, WipcSchedule SCHEDULE = WipcSchedule::Default,
          int LOGICAL_HEADS = H_Q_STATIC, bool V4_FP8_PTPC_OPT = false>
__forceinline__ __device__ void wipc_prefill_body(const WipcParams& params)
{
    using SmemPlan = WipcSmemPlan<HEAD_DIM, FUSED, ENABLE_NORM, PER_TOKEN_SCALE, H_Q_STATIC>;
    constexpr uint32_t kBankStride    = SmemPlan::kBankStride;
    constexpr uint32_t kSPBase        = SmemPlan::kSPBase;
    constexpr int      kNumKTiles     = HEAD_DIM / 64;
    constexpr bool     kApplyORope    = FUSED && (HEAD_DIM == 512);
    constexpr bool     kUseRegDirectCh4k = FUSED && OUT_FMT == OutputFormat::FP8 && PER_TOKEN_SCALE;
    // Reuse the H64 KV pipeline for each 64-head tile of V4 Pro.
    // H128 already pairs the tiles of a query within a CE.
    constexpr bool     kV4 = HEAD_DIM == 512 && (H_Q_STATIC == 64 || H_Q_STATIC == 128);
    constexpr bool     kSparseV4 = kV4 && !FUSED;
    constexpr bool     kV4Fp8 = kV4 && FUSED && !ENABLE_NORM && OUT_FMT == OutputFormat::FP8;
    constexpr bool     kV4Pipeline = kSparseV4 || kV4Fp8;
    constexpr bool     kGroupQueryRuns = kV4Pipeline && H_Q_STATIC == 64;
    constexpr bool     kSparseV4H64 = kSparseV4 && H_Q_STATIC == 64;
    constexpr bool     kV4Fp8PtpcH64 = V4_FP8_PTPC_OPT && kV4Fp8 && PER_TOKEN_SCALE && H_Q_STATIC == 64;
    constexpr bool     kV32Narrow = HEAD_DIM == 576 && !KV_I64 && (H_Q_STATIC == 64 || H_Q_STATIC == 128);
    constexpr bool     kV32H128 = kV32Narrow && H_Q_STATIC == 128;
    constexpr bool     kLongH64 = kV32Narrow && H_Q_STATIC == 64 && SCHEDULE == WipcSchedule::Peeled;
    constexpr bool     kLongV32 = kLongH64 || kV32H128;
    // Decide once per CTA. The H48 hot loop needs a different V fence
    // for large KV buffers with a substantial prefix.
    const bool long_h48 = LOGICAL_HEADS == 48 && params.s_kv >= 12 * params.topk &&
                          params.s_kv - params.s_q >= params.topk + params.topk / 2;
    constexpr bool     kDirectBf16 = kSparseV4 || (kLongV32 && !FUSED);
    static_assert(LOGICAL_HEADS == H_Q_STATIC ||
                  (kLongV32 && !FUSED && is_v32_partial_head_count(LOGICAL_HEADS) &&
                   (LOGICAL_HEADS + 63) / 64 * 64 == H_Q_STATIC));
    constexpr bool     kPartialHeads = LOGICAL_HEADS != H_Q_STATIC;
    constexpr int      kPvRows = kPvRowsFor<LOGICAL_HEADS>;
    constexpr bool     kNarrowPv = kPvRows < 64;
    // Partial tiles overlap the final PV with row statistics like H128.
    constexpr bool     kOverlapPv = kV32H128 || kPartialHeads;
    constexpr bool     kDirectOutput = kDirectBf16 || kUseRegDirectCh4k;
    constexpr bool     kShort = SCHEDULE == WipcSchedule::Short;
    constexpr bool     kPeeled = kV32H128 || SCHEDULE == WipcSchedule::Peeled
                                         || SCHEDULE == WipcSchedule::SingleWave;
    constexpr bool     kCompact = HEAD_DIM == 512 || (kV32Narrow && !kPeeled);
    // For V4 FP8 PTPC H64 (sparse prefill with L2 misses), deferring KV2 until after QK0
    // avoids blocking QK0 on the previous query's final PV bank release.
    constexpr bool     kPairStartup = ((kV4Pipeline && !kV4Fp8PtpcH64) && kDirectOutput) || kShort || kPeeled;
    constexpr bool     kDeepVPipe = kV32Narrow || (kV4Fp8 && !PER_TOKEN_SCALE);
    constexpr bool     kEarlyVSync = (kDeepVPipe && kCompact) || kSparseV4 || kV4Fp8PtpcH64;
    constexpr bool     kEarlyKvPub = kSparseV4H64 || kV4Fp8PtpcH64;
    static_assert(!kEarlyKvPub || !kDeepVPipe, "Early KV publication requires the three-stage PV loop");
    // Group four neighboring query waves for narrow V4 H64 BF16; keep two-query runs for
    // V4 FP8 PTPC to preserve variable-length CTA balance while carrying next-row length.
    // A fifth K slot hides a longer load latency without changing MMA order on V4 H64 BF16.
    constexpr bool     kNarrowH64 = (kSparseV4H64 || kV4Fp8PtpcH64) && !KV_I64;
    constexpr bool     kVoteIndex = (kGroupQueryRuns && !KV_I64) && (!PER_TOKEN_SCALE || kV4Fp8PtpcH64);
    constexpr int      kQueriesPerCu = (kSparseV4H64 && !KV_I64) ? 4 : 2;
    // The 16- and 32-row PV tiles leave less work to hide KV latency.
    constexpr int      kKvCopyPolicy = (kV4Pipeline || kPvRows <= 32) ? 1 : 4;
    constexpr int      kStartupPolicy = kShort ? 1 : kKvCopyPolicy;
    constexpr auto issue_startup_kv = issue_kv_from_idx<HEAD_DIM, KV_I64, kStartupPolicy, kV32Narrow, kVoteIndex>;

    extern __shared__ char smem_raw[];
    auto& smem = *reinterpret_cast<SmemPlan*>(smem_raw);

    const int tidx    = threadIdx.x;
    const int wg_id   = __ppu_read_firstlane(tidx >> 8);
    const int tid_wg  = tidx & 255;
    const int bid  = __ppu_read_firstlane(blockIdx.x);
    const int ncta = __ppu_read_firstlane(gridDim.x);

    const int grp = bid >> 2, cu = bid & 3;
    const int g0 = grp * 4, g1 = min(ncta, g0 + 4);
    const int g_sz = __ppu_read_firstlane(g1 - g0);
    // For CE-local schedules with variable topk_length, interleave
    // whole-query waves across CEs so all 39 CUs stay load-balanced while preserving lockstep
    // adjacent-query / paired-head CE L2 locality. H128 can also distribute individual tiles.
    const int s_q_u = __ppu_read_firstlane(params.s_q);
    int rem_t0_cu = 0, total_iters = 0;
    const int num_h_tiles = (H_Q_STATIC == 64) ? 1
                          : (H_Q_STATIC == 128) ? 2
                          : __ppu_read_firstlane(params.h_q >> 6);
    const bool pair_heads = kV32H128 && params.topk_len_ptr != nullptr && s_q_u >= ncta;
    if (kLongV32 && !pair_heads) {
        // Spread causal rows across all CUs. Trimming padding makes the
        // per-row work uneven even when topk_length is absent.
        // Both launchers bound s_q * num_h_tiles and cap ncta at that count.
        total_iters = 1 + (s_q_u * num_h_tiles - 1 - bid) / ncta;
    } else if constexpr (SCHEDULE == WipcSchedule::SingleWave) {
        total_iters = 1;
    } else if constexpr (H_Q_STATIC == 64) {
        const int q_div = __ppu_read_firstlane(s_q_u / ncta);
        const int q_rem = __ppu_read_firstlane(s_q_u - q_div * ncta);
        if (params.topk_len_ptr != nullptr && s_q_u >= ncta) {
            total_iters = q_div + (bid < q_rem ? 1 : 0);
        } else {
            const int t0 = q_div * g0 + (q_rem * g0) / ncta;
            const int t1 = q_div * g1 + (q_rem * g1) / ncta;
            rem_t0_cu = __ppu_read_firstlane(t0 + cu);
            const int dn = (rem_t0_cu < t1) ? (t1 - 1 - rem_t0_cu) : -1;
            total_iters = (dn >= 0) ? ((g_sz == 4 ? (dn >> 2) : (dn / g_sz)) + 1) : 0;
        }
        total_iters = __ppu_read_firstlane(total_iters);
    } else {
        // Overflow-free 32-bit startup division eliminates 3 software 64-bit divisions (~2.7 KiB)
        // and keeps total kernel binary size under the 32 KiB L1 I-cache threshold.
        const int64_t total_tasks = int64_t(s_q_u) * num_h_tiles;
        const int q_div = s_q_u / ncta;
        const int q_rem = s_q_u - q_div * ncta;
        int div_num = 0, base_iters = 0;
        if (params.topk_len_ptr != nullptr && s_q_u >= ncta) {
            const int rem_tasks = q_rem * num_h_tiles;
            const int ce_cap    = g_sz * num_h_tiles;
            const int ce_rem    = max(0, min(ce_cap, rem_tasks - g0 * num_h_tiles));
            div_num    = (cu < ce_rem) ? (ce_rem - 1 - cu) : -1;
            base_iters = q_div * num_h_tiles;
        } else {
            int t0, t1;
            if (num_h_tiles > 1 && s_q_u >= ncta) {
                // Align CE group boundaries to whole queries so paired CUs within each 4-CU CE
                // execute the same query in lockstep and share KV rows in CE-local L2.
                t0 = (q_div * g0 + (q_rem * g0) / ncta) * num_h_tiles;
                t1 = (q_div * g1 + (q_rem * g1) / ncta) * num_h_tiles;
            } else {
                const int td = int(total_tasks) / ncta;
                const int tr = int(total_tasks) - td * ncta;
                t0 = td * g0 + (tr * g0) / ncta;
                t1 = td * g1 + (tr * g1) / ncta;
            }
            rem_t0_cu = __ppu_read_firstlane(t0 + cu);
            div_num   = (rem_t0_cu < t1) ? (t1 - 1 - rem_t0_cu) : -1;
        }
        const int extra = (div_num >= 0)
            ? ((g_sz == 4 ? (div_num >> 2) : (div_num / g_sz)) + 1)
            : 0;
        total_iters = __ppu_read_firstlane(base_iters + extra);
    }
    if (total_iters <= 0) return;

    const int grouped_iters = kGroupQueryRuns && s_q_u >= 4096
                            ? ((s_q_u / ncta) / kQueriesPerCu) * kQueriesPerCu : 0;
    auto task_of_iter = [&](int it) -> int {
        if (kLongV32 && !pair_heads) return __ppu_read_firstlane(bid + it * ncta);
        if constexpr (SCHEDULE == WipcSchedule::SingleWave) return bid;
        if (params.topk_len_ptr != nullptr && s_q_u >= ncta) {
            if constexpr (H_Q_STATIC == 64) {
                if constexpr (kGroupQueryRuns) {
                    if (it < grouped_iters) {
                        // Keep a short run of neighboring queries in the same CE.
                        // Complete waves preserve the per-CU task count and leave the tail unchanged.
                        const int wave = it / kQueriesPerCu;
                        const int local = it % kQueriesPerCu;
                        return __ppu_read_firstlane(
                            wave * (ncta * kQueriesPerCu) + g0 * kQueriesPerCu + local * g_sz + cu);
                    }
                }
                return __ppu_read_firstlane(bid + it * ncta);
            } else if constexpr (H_Q_STATIC == 128) {
                const int r = it >> 1;
                const int k = it & 1;
                return __ppu_read_firstlane(((r * ncta + g0) << 1) + cu + k * g_sz);
            } else {
                const int r = it / num_h_tiles;
                const int k = it - r * num_h_tiles;
                return __ppu_read_firstlane((r * ncta + g0) * num_h_tiles + cu + k * g_sz);
            }
        }
        return __ppu_read_firstlane(rem_t0_cu + it * g_sz);
    };

    auto decode_task = [&](int task_id, int& batch_idx, int& h_offset) {
        if constexpr (H_Q_STATIC == 64) {
            batch_idx = task_id; h_offset = 0;
        } else if constexpr (H_Q_STATIC == 128) {
            batch_idx = task_id >> 1; h_offset = (task_id & 1) << 6;
        } else {
            batch_idx = task_id / num_h_tiles; h_offset = (task_id - batch_idx * num_h_tiles) << 6;
        }
    };

    if (params.attn_sink_ptr != nullptr && LOGICAL_HEADS == H_Q_STATIC) {
        if constexpr (H_Q_STATIC == 64) {
            if (tidx < 64) smem.sSink[tidx] = __ldg(params.attn_sink_ptr + tidx);
        } else if constexpr (H_Q_STATIC == 128) {
            if (tidx < 64) smem.sSink[tidx] = __ldg(params.attn_sink_ptr + tidx);
            else if (tidx < 128) smem.sSinkHi[tidx - 64] = __ldg(params.attn_sink_ptr + tidx);
        }
    }
    // In the V4 FP8 prologue only WG0 reads the sink. Its first Q fence
    // already publishes those writes, including after leading empty rows.
    if constexpr (!kV4Fp8) __ppu_barrier_sync(12, 512, kTsmBarFc);

    const float scale_log2 = params.scale_softmax_log2;
    const uint32_t k_dst_lane = flashmla::dsa::hs64::hs64_pair_k_dst<0, 0>(0u, tid_wg);
    const uint32_t k_dst_t8_lane = (HEAD_DIM == 576)
        ? (((static_cast<uint32_t>(tid_wg) & 0xf8u) << 4)
           | (((static_cast<uint32_t>(tid_wg) ^ (static_cast<uint32_t>(tid_wg) >> 3)) & 7u) << 4))
        : 0u;

    auto row_length = [&](int row) -> int {
        int length = load_seqlen_k(params, row);
        if constexpr (kLongV32) {
            // Without topk_length, skip only complete suffixes of -1. Each
            // warp checks every index, so arbitrary holes and unsorted keys
            // are safe and both workgroups agree without another barrier.
            if (!params.topk_len_ptr && length >= 1024) {
                const int* base = params.indices_ptr + int64_t(row) * params.stride_indices_s_q;
                if (__ldg(base + length - 1) != -1) return length;
                if constexpr (kOverlapPv || (kLongH64 && FUSED)) {
                    // Each lane tests two indices per 64-key PV block. The
                    // warp keeps through the last nonempty block and falls
                    // back to the smaller chunks below for a short prefix.
                    constexpr int kGroup = kV32H128 ? (FUSED ? 832 : 704) : 640;
                    #pragma unroll 1
                    while (length >= kGroup) {
                        int keep = 0;
                        const int* group = base + (length - kGroup) + (tid_wg & 31);
                        #pragma unroll
                        for (int i = 0; i < kGroup; i += 64) {
                            const int bits = __ldg(group + i) & __ldg(group + i + 32);
                            if (bits != -1) keep = i + 64;
                        }
                        keep = __reduce_max_sync(0xffffffffu, keep);
                        length -= kGroup;
                        if (keep) return __ppu_read_firstlane(length + keep);
                    }
                    // Preserve the masked path for an all-padding row.
                    if (length == 0) return 1;
                }
                constexpr int kChunk = kLongH64 && !kPartialHeads ? 128 : 64;
                #pragma unroll 1
                while (length > kChunk) {
                    int bits = -1;
                    #pragma unroll
                    for (int i = 0; i < kChunk; i += 32) {
                        bits &= __ldg(base + (length - kChunk) + i + (tid_wg & 31));
                    }
                    if (__any_sync(0xffffffffu, bits != -1)) break;
                    length -= kChunk;
                }
            }
            return __ppu_read_firstlane(length);
        }
        return length;
    };

    auto run_wg0 = [&]() __attribute__((always_inline)) {
        TiledMmaQK mma_qk;
        auto thr_qk = mma_qk.get_slice(tid_wg);
        Tensor sQ_proto = make_tensor(make_smem_ptr(smem.bank.data()), SmemLayoutQ_T<HEAD_DIM>{});
        auto q_tile_shape = local_tile(sQ_proto, Shape<_64, _64>{}, Coord<_0, _0>{});
        using FragQ = decltype(thr_qk.partition_fragment_A(q_tile_shape));
        FragQ rQ[kNumKTiles];
        cute::for_each(cute::make_int_sequence<kNumKTiles>{}, [&](auto ti) {
            rQ[decltype(ti)::value] = thr_qk.partition_fragment_A(q_tile_shape);
        });
        Tensor rP = partition_fragment_C(mma_qk, Shape<_64, _64>{});

        int base_stage = 0;
        uint32_t bank_in_use = 0;
        int q_ring_iter = 0;
        bool q_prefetched = false;
        int stats_parity = 0;

        auto acquire_bank = [&](int s) {
            const int su = __ppu_read_firstlane(s);
            if (bank_in_use & (1u << su)) {
                __ppu_barrier_sync(3 + su, 512, kConsBarFc);
                bank_in_use &= ~(1u << su);
            }
        };

        int b0_init, h0_init;
        decode_task(task_of_iter(0), b0_init, h0_init);
        b0_init = __ppu_read_firstlane(b0_init);
        int carried_sk = row_length(b0_init);
        int carried_pos = FUSED ? __ppu_read_firstlane(__ldg(params.token_positions + b0_init)) : 0;

        #pragma unroll 1
        #pragma clang loop licm(disable)
        for (int it = 0; it < total_iters; ++it) {
            const int cur_task  = task_of_iter(it);
            const bool has_next = __ppu_read_firstlane(it + 1 < total_iters);
            const int next_task = has_next ? task_of_iter(it + 1) : 0;
            int batch_idx, h_offset, next_b, next_h_off;
            decode_task(cur_task, batch_idx, h_offset);
            decode_task(next_task, next_b, next_h_off);
            batch_idx = __ppu_read_firstlane(batch_idx);
            h_offset  = __ppu_read_firstlane(h_offset);
            next_b    = __ppu_read_firstlane(next_b);

            const int seqlen_k = carried_sk;
            const int cur_tok_pos = carried_pos;
            const int num_blocks = __ppu_read_firstlane((seqlen_k + 63) >> 6);
            if (__builtin_expect(num_blocks == 0, 0)) {
                if (has_next) {
                    carried_sk = row_length(next_b);
                    carried_pos = FUSED ? __ppu_read_firstlane(__ldg(params.token_positions + next_b)) : 0;
                }
                continue;
            }

            const int* idx_row = params.indices_ptr + int64_t(batch_idx) * params.stride_indices_s_q;
            const int q_ring = __ppu_read_firstlane(q_ring_iter & 3);
            const int b0 = __ppu_read_firstlane(base_stage);
            const int b1 = adv_stage(b0, 1);
            const int b2 = adv_stage(b0, 2);
            const uint32_t b0_off = __ppu_read_firstlane(b0 * kBankStride);
            const uint32_t b1_off = __ppu_read_firstlane(b1 * kBankStride);
            const uint32_t b2_off = __ppu_read_firstlane(b2 * kBankStride);

            int pre_idx1[2] = {-1, -1}, pre_idx2[2] = {-1, -1};
            const bool was_pref = __ppu_read_firstlane(q_prefetched ? 1 : 0);
            int hoisted_next_sk = 0;
            int hoisted_next_pos = 0;

            if constexpr (FUSED || kSparseV4) {
                // Start Q before KV0. For ordinary BF16, overlap loading Q into
                // registers with the remaining KV0 transfer.
                const int tok_pos = cur_tok_pos;
                int pre_idx0[2] = {-1, -1};
                const bool need_kv0 = !was_pref;
                if (need_kv0) prefetch_idx_row(idx_row, 0, seqlen_k, tid_wg, pre_idx0);
                if (!(kSparseV4H64 || kV4Fp8PtpcH64) || !was_pref) {
                    if (was_pref) __ppu_barrier_sync(3 + b1, 512, kConsBarFc);
                    else          acquire_bank(b1);
                    if constexpr (FUSED) {
                        issue_load_q_part_fast<HEAD_DIM, true, H_Q_STATIC, true, HEAD_DIM == 576 && H_Q_STATIC == 64 && KV_I64>(
                            params, batch_idx, h_offset, tok_pos, q_ring, b1_off, smem, tid_wg);
                    } else {
                        issue_load_q_unfused<HEAD_DIM>(params, batch_idx, h_offset, b1_off, tid_wg);
                    }
                    FLASH_MLA_PIPE_COMMIT();
                }
                if (need_kv0) {
                    acquire_bank(b0);
                    issue_startup_kv(params, k_dst_lane, k_dst_t8_lane, b0_off,
                        smem.sValid[b0], &smem.sHasInvalid[b0], tid_wg, pre_idx0);
                }
                if constexpr (FUSED) {
                    if (!kV4Fp8PtpcH64 || !was_pref) {
                        issue_load_q_part_fast<HEAD_DIM, true, H_Q_STATIC, false>(
                            params, batch_idx, h_offset, tok_pos, q_ring, b1_off, smem, tid_wg);
                        FLASH_MLA_PIPE_COMMIT();
                    }
                }
                if (has_next) {
                    hoisted_next_sk = row_length(next_b);
                    if constexpr (FUSED) hoisted_next_pos = __ppu_read_firstlane(__ldg(params.token_positions + next_b));
                }
                carried_sk = hoisted_next_sk;
                carried_pos = hoisted_next_pos;
                if (num_blocks > 1) prefetch_idx_row(idx_row, 1, seqlen_k, tid_wg, pre_idx1);
                if (num_blocks > 2) prefetch_idx_row(idx_row, 2, seqlen_k, tid_wg, pre_idx2);
                if constexpr (FUSED) {
                    if (need_kv0) FLASH_MLA_PIPE_WAIT_PRIOR(2);
                    else          FLASH_MLA_PIPE_WAIT_PRIOR(1);
                    wg0_finish_q_to_regs<ENABLE_NORM, HEAD_DIM>(b1_off, q_ring, smem, rQ, tid_wg);
                } else {
                    if (need_kv0) FLASH_MLA_PIPE_WAIT_PRIOR(1);
                    else          FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    // For a prefetched wide H64 row, WG1 publishes KV0 in b0.
                    // Acquire it here so the same CTA fence makes the Q copy in
                    // b1 visible to all WG0 readers. Keep the fence after Q.
                    if (kSparseV4H64 && KV_I64 && was_pref) {
                        __ppu_barrier_sync(3 + b0, 512, kTsmBarFc);
                    } else {
                        __ppu_barrier_sync(6, 256, kTsmBarFc);
                    }
                    wg0_load_all_q_regs<HEAD_DIM>(rQ, b1_off, tid_wg);
                    if (need_kv0) FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __ppu_barrier_sync(6, 256, kTsmBarFc);
                }
            } else {
                if (was_pref) {
                    if constexpr (!kPartialHeads) {
                        __ppu_barrier_sync(3 + b1, 512, kConsBarFc);
                        issue_load_q_unfused<HEAD_DIM, LOGICAL_HEADS>(params, batch_idx, h_offset, b1_off, tid_wg);
                        FLASH_MLA_PIPE_COMMIT();
                    }
                    if (has_next) hoisted_next_sk = row_length(next_b);
                    if (num_blocks > 1) prefetch_idx_row(idx_row, 1, seqlen_k, tid_wg, pre_idx1);
                    if (num_blocks > 2) prefetch_idx_row(idx_row, 2, seqlen_k, tid_wg, pre_idx2);
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __ppu_barrier_sync(6, 256, kTsmBarFc);
                } else {
                    int pre_idx0[2];
                    prefetch_idx_row(idx_row, 0, seqlen_k, tid_wg, pre_idx0);
                    if (num_blocks > 1) prefetch_idx_row(idx_row, 1, seqlen_k, tid_wg, pre_idx1);
                    acquire_bank(b0);
                    issue_startup_kv(params, k_dst_lane, k_dst_t8_lane, b0_off,
                        smem.sValid[b0], &smem.sHasInvalid[b0], tid_wg, pre_idx0);
                    acquire_bank(b1);
                    issue_load_q_unfused<HEAD_DIM, LOGICAL_HEADS>(params, batch_idx, h_offset, b1_off, tid_wg);
                    FLASH_MLA_PIPE_COMMIT();
                    if (has_next) hoisted_next_sk = row_length(next_b);
                    if (num_blocks > 2) prefetch_idx_row(idx_row, 2, seqlen_k, tid_wg, pre_idx2);
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __ppu_barrier_sync(6, 256, kTsmBarFc);
                }
                carried_sk = hoisted_next_sk;
                wg0_load_all_q_regs<HEAD_DIM>(rQ, b1_off, tid_wg);
                __ppu_barrier_sync(6, 256, kTsmBarFc);
            }

            auto acquire_prologue_tile = [&](auto tile) {
                static_assert(decltype(tile)::value == 2);
                acquire_bank(b2);
            };
            auto issue_prologue_tile = [&](auto tile) {
                if constexpr (decltype(tile)::value == 1) {
                    issue_startup_kv(params, k_dst_lane, k_dst_t8_lane, b1_off,
                        smem.sValid[b1], &smem.sHasInvalid[b1], tid_wg, pre_idx1);
                } else {
                    static_assert(decltype(tile)::value == 2);
                    issue_startup_kv(params, k_dst_lane, k_dst_t8_lane, b2_off,
                        smem.sValid[b2], &smem.sHasInvalid[b2], tid_wg, pre_idx2);
                }
            };

            if constexpr (kPairStartup) {
                tvm_wipc_kv_prologue(num_blocks, acquire_prologue_tile, issue_prologue_tile);
            } else if (num_blocks > 1) {
                issue_startup_kv(params, k_dst_lane, k_dst_t8_lane, b1_off,
                    smem.sValid[b1], &smem.sHasInvalid[b1], tid_wg, pre_idx1);
            }

            float rSc0 = scale_log2, rSc1 = scale_log2;
            if constexpr (FUSED && ENABLE_NORM) {
                wg0_mma_qnorm_from_regs<HEAD_DIM>(rQ, rP, smem, q_ring, tid_wg, scale_log2, params.rms_norm_eps, rSc0, rSc1);
            }

            const bool do_xquery = (num_blocks >= 3 && has_next && hoisted_next_sk > 0);

            float rM[2] = {-INFINITY, -INFINITY};
            float rM_true[2] = {-INFINITY, -INFINITY};
            float rL[2] = {0.0f, 0.0f};
            uint32_t exact_mode = 1u;
            int stage = b0;

            if constexpr (kCompact) {
                // Single unified WG0 loop keeps the active code footprint under the 32 KiB L1 I-cache.
                #pragma unroll 1
                for (int t = 0; t < num_blocks; ++t) {
                    const int s = __ppu_read_firstlane(stage);
                    const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                    if (t >= 3) {
                        __ppu_barrier_sync(3 + s, 512, kConsBarFc);
                    } else if (t == 0) {
                        // Wide BF16 H64 already acquired KV0 before reading Q.
                        if (!(kSparseV4H64 && KV_I64) && was_pref) __ppu_barrier_sync(3 + s, 512, kConsBarFc);
                    } else if constexpr (kPairStartup) {
                        // Both copies were submitted before QK0. Draining them
                        // at tile 1 publishes tile 2 through the same fence.
                        tvm_wipc_kv_prologue_one_wait(
                            t,
                            [](auto pending) { FLASH_MLA_PIPE_WAIT_PRIOR(decltype(pending)::value); },
                            [](auto id) { __ppu_barrier_sync(decltype(id)::value, 256, kTsmBarFc); });
                    } else if (t == 1) {
                        if (num_blocks > 2) FLASH_MLA_PIPE_WAIT_PRIOR(1);
                        else                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                        __ppu_barrier_sync(6, 256, kTsmBarFc);
                    } else {
                        FLASH_MLA_PIPE_WAIT_PRIOR(0);
                        __ppu_barrier_sync(6, 256, kTsmBarFc);
                    }

                    cute::clear(rP);
                    // Past startup, waiting for the current KV bank already
                    // implies that WG1 consumed P[t-2]. Publish P[t-1] early.
                    constexpr int kPvLead = (kV4Pipeline && !kV4Fp8PtpcH64) ? 4 : 0;
                    constexpr int kKStages = (kSparseV4H64 && !KV_I64) ? 5 : (kV4Fp8PtpcH64 ? 3 : 4);
                    wg0_qk_full_regQ<HEAD_DIM, kPvLead, kKStages>(rQ, s_off, rP, tid_wg, t >= 3);
                    const uint64_t bad_mask = smem.sHasInvalid[s];
                    if (t >= 1 && (kPvLead == 0 || t < 3)) __ppu_barrier_sync(13, 512, kTsmBarFc);
                    wg0_online_softmax_lazy8_fast<kSPBase, ENABLE_NORM, kSparseV4 || kV4Fp8PtpcH64, kV4Fp8PtpcH64>(
                        rP, smem.sValid[s], bad_mask, smem, s, scale_log2, tid_wg,
                        rM, rM_true, rL, exact_mode, rSc0, rSc1);
                    if constexpr (!kPairStartup) {
                        if (t == 0 && num_blocks > 2) {
                            acquire_bank(b2);
                            issue_startup_kv(params, k_dst_lane, k_dst_t8_lane, b2_off,
                                smem.sValid[b2], &smem.sHasInvalid[b2], tid_wg, pre_idx2);
                        }
                    }
                    stage = adv_stage(s, 1);
                }
            } else {
                const int prolog_end = __ppu_read_firstlane(num_blocks < 3 ? num_blocks : 3);
                #pragma unroll 1
                for (int t = 0; t < prolog_end; ++t) {
                    const int s = __ppu_read_firstlane(stage);
                    const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                    if (t == 0) {
                        if (was_pref) __ppu_barrier_sync(3 + s, 512, kConsBarFc);
                    } else if constexpr (kPeeled) {
                        tvm_wipc_kv_prologue_one_wait(
                            t,
                            [](auto pending) { FLASH_MLA_PIPE_WAIT_PRIOR(decltype(pending)::value); },
                            [](auto id) { __ppu_barrier_sync(decltype(id)::value, 256, kTsmBarFc); });
                    } else if (t == 1) {
                        if (num_blocks > 2) FLASH_MLA_PIPE_WAIT_PRIOR(1);
                        else                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                        __ppu_barrier_sync(6, 256, kTsmBarFc);
                    } else {
                        FLASH_MLA_PIPE_WAIT_PRIOR(0);
                        __ppu_barrier_sync(6, 256, kTsmBarFc);
                    }

                    cute::clear(rP);
                    wg0_qk_full_regQ<HEAD_DIM>(rQ, s_off, rP, tid_wg);
                    if (t >= 1) __ppu_barrier_sync(13, 512, kPeeled ? kTsmBarFc : kConsBarFc);

                    const uint64_t bad_mask = smem.sHasInvalid[s];
                    wg0_online_softmax_lazy8_fast<kSPBase, ENABLE_NORM>(
                        rP, smem.sValid[s], bad_mask, smem, s, scale_log2, tid_wg,
                        rM, rM_true, rL, exact_mode, rSc0, rSc1);
                    if (!kPeeled && t + 1 < num_blocks) __ppu_barrier_arrive(s, 512, kTsmBarFc);
                    if (!kPeeled && t == 0 && num_blocks > 2) {
                        acquire_bank(b2);
                        issue_startup_kv(params, k_dst_lane, k_dst_t8_lane, b2_off,
                            smem.sValid[b2], &smem.sHasInvalid[b2], tid_wg, pre_idx2);
                    }
                    stage = adv_stage(s, 1);
                }
                #pragma unroll 1
                for (int t = 3; t < num_blocks; ++t) {
                    const int s = __ppu_read_firstlane(stage);
                    const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                    __ppu_barrier_sync(3 + s, 512, kConsBarFc);
                    cute::clear(rP);
                    // Publish P[t-1] before the last QK steps. WG1 reads a different
                    // bank, and the next KV wait depends on WG1 finishing PV[t-1],
                    // so WG0 cannot arrive twice on barrier 13 before WG1 joins.
                    constexpr int kPvLead = LOGICAL_HEADS == 24 ? 2 : (kOverlapPv ? 4 : 0);
                    wg0_qk_full_regQ<HEAD_DIM, kPvLead>(rQ, s_off, rP, tid_wg);
                    // The bank barrier above already published the validity mask.
                    uint64_t bad_mask;
                    if constexpr (kLongV32) bad_mask = smem.sHasInvalid[s];
                    if constexpr (!kOverlapPv) __ppu_barrier_sync(13, 512, kPeeled ? kTsmBarFc : kConsBarFc);
                    if constexpr (!kLongV32) bad_mask = smem.sHasInvalid[s];
                    wg0_online_softmax_lazy8_fast<kSPBase, ENABLE_NORM, kOverlapPv>(
                        rP, smem.sValid[s], bad_mask, smem, s, scale_log2, tid_wg,
                        rM, rM_true, rL, exact_mode, rSc0, rSc1);
                    if (!kPeeled && t + 1 < num_blocks) __ppu_barrier_arrive(s, 512, kTsmBarFc);
                    stage = adv_stage(s, 1);
                }
            }
            const int last_s = adv_stage(stage, 2);
            // PV can consume the last P tile while WG0 finishes the row
            // statistics. Join on barrier 12 before reading the output scale.
            // For wide H64, overlap as soon as all three KV banks are used,
            // including the final row or a row followed by an empty query.
            const bool overlap_stats = kOverlapPv || (kV4Fp8PtpcH64 && num_blocks >= 3)
                                     || (kSparseV4H64 && (KV_I64 ? num_blocks >= 3 : do_xquery));
            if (overlap_stats) __ppu_barrier_arrive(last_s, 512, kTsmBarFc);
            if constexpr (kSparseV4H64 || kPartialHeads) {
                // The penultimate PV frees the next Q bank before waiting for last_s.
                // The next H96 tile can start at head 64. Drain the copy in the next prologue.
                if (do_xquery) {
                    const int next_q_bank = adv_stage(stage, 1);
                    __ppu_barrier_sync(3 + next_q_bank, 512, kConsBarFc);
                    issue_load_q_unfused<HEAD_DIM, LOGICAL_HEADS>(
                        params, next_b, next_h_off, __ppu_read_firstlane(next_q_bank * kBankStride), tid_wg);
                    FLASH_MLA_PIPE_COMMIT();
                }
            } else if constexpr (kV4Fp8PtpcH64) {
                if (do_xquery) {
                    const int next_q_bank = adv_stage(stage, 1);
                    const uint32_t next_q_off = __ppu_read_firstlane(next_q_bank * kBankStride);
                    const int next_q_ring = __ppu_read_firstlane((q_ring_iter + 1) & 3);
                    __ppu_barrier_sync(3 + next_q_bank, 512, kConsBarFc);
                    issue_load_q_part_fast<HEAD_DIM, true, H_Q_STATIC, true>(
                        params, next_b, 0, hoisted_next_pos, next_q_ring, next_q_off, smem, tid_wg);
                    FLASH_MLA_PIPE_COMMIT();
                    issue_load_q_part_fast<HEAD_DIM, true, H_Q_STATIC, false>(
                        params, next_b, 0, hoisted_next_pos, next_q_ring, next_q_off, smem, tid_wg);
                    FLASH_MLA_PIPE_COMMIT();
                }
            }
            wg0_finalize_stats_direct<LOGICAL_HEADS>(params, batch_idx, h_offset, q_ring, smem, tid_wg, rM, rM_true, rL);
            if constexpr (kV4Fp8PtpcH64) {
                int done_bar = last_s;
                if (overlap_stats) {
                    done_bar = stats_parity ? 14 : 12;
                    stats_parity ^= 1;
                }
                __ppu_barrier_arrive(done_bar, 512, kTsmBarFc);
            } else {
                __ppu_barrier_arrive(overlap_stats ? 12 : last_s, 512, kTsmBarFc);
            }
            bank_in_use |= (1u << last_s);
            if (!do_xquery) {
                if (num_blocks >= 2) bank_in_use |= (1u << adv_stage(stage, 1));
                if (num_blocks >= 3) bank_in_use |= (1u << stage);
            }

            q_prefetched = do_xquery;
            base_stage = stage;
            q_ring_iter = __ppu_read_firstlane(q_ring_iter + 1);
        }
    };

    auto run_wg1 = [&]() __attribute__((always_inline)) {
        std::conditional_t<kNarrowPv, TiledMmaPV1x8, TiledMmaPV> mma_pv;
        Tensor rO_lo = partition_fragment_C(mma_pv, Shape<Int<kPvRows>, _256>{});
        Tensor rO_hi = partition_fragment_C(mma_pv, Shape<Int<kPvRows>, _256>{});

        int base_stage = 0, q_ring_iter = 0;
        int stats_parity = 0;
        // Carry the length already checked for the cross-query prefetch.
        // Empty rows skip prefetch, so invalidate the cached length on consumption.
        constexpr bool kCarryLength = (kLongH64 && FUSED) || kNarrowH64 || kPartialHeads;
        int cached_sk = -1;

        #pragma unroll 1
        #pragma clang loop licm(disable)
        for (int it = 0; it < total_iters; ++it) {
            const int cur_task  = task_of_iter(it);
            const bool has_next = __ppu_read_firstlane(it + 1 < total_iters);
            const int next_task = has_next ? task_of_iter(it + 1) : 0;
            int batch_idx, h_offset, next_b_val, next_h_off_val;
            decode_task(cur_task, batch_idx, h_offset);
            decode_task(next_task, next_b_val, next_h_off_val);
            batch_idx      = __ppu_read_firstlane(batch_idx);
            h_offset       = __ppu_read_firstlane(h_offset);
            next_b_val     = __ppu_read_firstlane(next_b_val);
            (void)next_h_off_val;

            const int seqlen_k = (kCarryLength && cached_sk >= 0) ? cached_sk : row_length(batch_idx);
            cached_sk = -1;
            const int num_blocks = __ppu_read_firstlane((seqlen_k + 63) >> 6);
            if (__builtin_expect(num_blocks == 0, 0)) {
                write_empty_row<FUSED, OUT_FMT, PER_TOKEN_SCALE, LOGICAL_HEADS>(params, batch_idx, h_offset, tid_wg);
                continue;
            }

            const int* idx_row = params.indices_ptr + int64_t(batch_idx) * params.stride_indices_s_q;
            const int q_ring = __ppu_read_firstlane(q_ring_iter & 3);
            int next_b = 0, next_sk = 0;
            bool do_xquery = false;
            const int* next_idx_row = nullptr;
            if (num_blocks >= 3 && has_next) {
                next_b = next_b_val;
                next_sk = row_length(next_b);
                if constexpr (kCarryLength) cached_sk = next_sk;
                do_xquery = (next_sk > 0);
                if (do_xquery) {
                    next_idx_row = params.indices_ptr + int64_t(next_b) * params.stride_indices_s_q;
                }
            }

            cute::fill(rO_lo, 0.0f);
            cute::fill(rO_hi, 0.0f);

            int stage = __ppu_read_firstlane(base_stage), b_last = stage;
            bool has_inflight = false;
            int inflight_s = 0;
            int pre_kv[2] = {-1, -1};

            if constexpr (kCompact) {
                // Separate fast t==0 (no rescaling, deduplicated KV prefetch) + merged t>=1 loop
                // keeps WG1 compact for the 32 KiB L1 I-cache.
                {
                    const int s = stage;
                    const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                    const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                    if (num_blocks > 3) prefetch_idx_row(idx_row, 3, seqlen_k, tid_wg, pre_kv);
                    else if (do_xquery) prefetch_idx_row(next_idx_row, 0, next_sk, tid_wg, pre_kv);
                    if (num_blocks == 1) __ppu_barrier_sync(s, 512, kConsBarFc);
                    else                 __ppu_barrier_sync(13, 512, kConsBarFc);
                    wg1_pv_full_512<false, kDeepVPipe, kEarlyVSync>(p_off, s_off, smem.sScale[s], 0u, rO_lo, rO_hi, tid_wg);
                    if (num_blocks > 3 || (do_xquery && num_blocks == 3)) {
                        if constexpr (!kEarlyVSync) __ppu_barrier_sync(7, 256, kConsBarFc);
                        issue_kv_from_idx<HEAD_DIM, KV_I64, kKvCopyPolicy, kV32Narrow, kVoteIndex>(params, k_dst_lane, k_dst_t8_lane, s_off,
                            smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                        has_inflight = true; inflight_s = s;
                    } else if (num_blocks > 1) {
                        __ppu_barrier_arrive(3 + s, 512, kTsmBarFc);
                    } else if constexpr (!kDirectOutput && !kEarlyVSync) {
                        __ppu_barrier_sync(7, 256, kConsBarFc);
                    }
                    b_last = s; stage = adv_stage(s, 1);
                }
                #pragma unroll 1
                #pragma clang loop licm(disable)
                for (int t = 1; t < num_blocks; ++t) {
                    const int s = __ppu_read_firstlane(stage);
                    const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                    const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                    const bool do_pref_cur = (t + 3 < num_blocks);
                    const bool do_pref_nxt = (!do_pref_cur) && do_xquery && (t + 3 == num_blocks);
                    if (do_pref_cur)      prefetch_idx_row<kV32Narrow && !kShort>(idx_row, t + 3, seqlen_k, tid_wg, pre_kv);
                    else if (do_pref_nxt) prefetch_idx_row(next_idx_row, 0, next_sk, tid_wg, pre_kv);
                    if (t + 1 == num_blocks) __ppu_barrier_sync(s, 512, kConsBarFc);
                    else                     __ppu_barrier_sync(13, 512, kConsBarFc);
                    const uint32_t need_sc = smem.sNeedScale[s];
                    wg1_pv_full_512<true, kDeepVPipe, kEarlyVSync>(p_off, s_off, smem.sScale[s], need_sc, rO_lo, rO_hi, tid_wg,
                        kEarlyKvPub && has_inflight ? inflight_s : -1);
                    if constexpr (!kDirectOutput && !kEarlyVSync) {
                        if (t + 1 == num_blocks) __ppu_barrier_sync(7, 256, kConsBarFc);
                    }
                    if (!kEarlyKvPub && has_inflight) {
                        FLASH_MLA_PIPE_WAIT_PRIOR(0);
                        __ppu_barrier_arrive(__ppu_read_firstlane(3 + inflight_s), 512, kTsmBarFc);
                    }
                    has_inflight = false;
                    if (do_pref_cur || do_pref_nxt) {
                        if constexpr (!kEarlyVSync) __ppu_barrier_sync(7, 256, kConsBarFc);
                        issue_kv_from_idx<HEAD_DIM, KV_I64, kKvCopyPolicy, kV32Narrow, kVoteIndex>(params, k_dst_lane, k_dst_t8_lane, s_off,
                            smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                        has_inflight = true; inflight_s = s;
                    } else if (t + 1 < num_blocks) {
                        __ppu_barrier_arrive(__ppu_read_firstlane(3 + s), 512, kTsmBarFc);
                    }
                    b_last = s; stage = adv_stage(s, 1);
                }
            } else {
                {
                    const int s = stage;
                    const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                    const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                    if (num_blocks > 3) prefetch_idx_row(idx_row, 3, seqlen_k, tid_wg, pre_kv);
                    else if (do_xquery) prefetch_idx_row(next_idx_row, 0, next_sk, tid_wg, pre_kv);
                    if (!kPeeled || num_blocks == 1) __ppu_barrier_sync(s, 512, kConsBarFc);
                    if (num_blocks > 1) __ppu_barrier_sync(13, 512, kConsBarFc);
                    wg1_pv_full_512<false, true, false, kPvRows>(p_off, s_off, smem.sScale[s], 0u, rO_lo, rO_hi, tid_wg);
                    if (num_blocks > 3 || (do_xquery && num_blocks == 3)) {
                        __ppu_barrier_sync(7, 256, kConsBarFc);
                        issue_kv_from_idx<HEAD_DIM, KV_I64, kKvCopyPolicy, kV32Narrow>(params, k_dst_lane, k_dst_t8_lane, s_off,
                            smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                        has_inflight = true; inflight_s = s;
                    } else if (num_blocks > 1) {
                        __ppu_barrier_arrive(3 + s, 512, kTsmBarFc);
                    } else {
                        __ppu_barrier_sync(kOverlapPv ? 12 : 7, kOverlapPv ? 512 : 256, kConsBarFc);
                    }
                    b_last = s; stage = adv_stage(s, 1);
                }

                const int hot_end = __ppu_read_firstlane(num_blocks > 4 ? (num_blocks - 3) : 1);
                // Keep the policy immediate and bank protocol static in steady state.
                auto run_pv = [&](auto prefix) {
                    constexpr bool kLongH48 = LOGICAL_HEADS == 48 && decltype(prefix)::value;
                    #pragma unroll 1
                    #pragma clang loop licm(disable)
                    for (int t = 1; t < hot_end; ++t) {
                        const int s = __ppu_read_firstlane(stage);
                        const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                        const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                        prefetch_idx_row(idx_row, t + 3, seqlen_k, tid_wg, pre_kv);
                        if constexpr (!kPeeled) __ppu_barrier_sync(s, 512, kConsBarFc);
                        __ppu_barrier_sync(13, 512, kConsBarFc);
                        const uint32_t need_sc = smem.sNeedScale[s];
                        // For long contexts fence V before the last register MMAs.
                        // Otherwise allow the previous KV bank to be published early.
                        wg1_pv_full_512<true, true, kLongH48, kPvRows>(
                            p_off, s_off, smem.sScale[s], need_sc, rO_lo, rO_hi, tid_wg,
                            kNarrowPv && !kLongH48 ? inflight_s : -1);
                        if constexpr (kLongH48 || !kNarrowPv) {
                            FLASH_MLA_PIPE_WAIT_PRIOR(0);
                            __ppu_barrier_arrive(__ppu_read_firstlane(3 + inflight_s), 512, kTsmBarFc);
                        }
                        if constexpr (!kLongH48) __ppu_barrier_sync(7, 256, kConsBarFc);
                        issue_kv_from_idx<HEAD_DIM, KV_I64, kKvCopyPolicy, kV32Narrow>(params, k_dst_lane, k_dst_t8_lane, s_off,
                            smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                        inflight_s = s;
                        b_last = s; stage = adv_stage(s, 1);
                    }
                };
                if constexpr (LOGICAL_HEADS == 48) {
                    if (long_h48) {
                        run_pv(Int<1>{});
                    } else {
                        run_pv(Int<0>{});
                    }
                } else {
                    run_pv(Int<0>{});
                }
                #pragma unroll 1
                #pragma clang loop licm(disable)
                for (int t = hot_end; t < num_blocks; ++t) {
                    const int s = __ppu_read_firstlane(stage);
                    const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                    const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                    if (do_xquery && t + 3 == num_blocks) prefetch_idx_row(next_idx_row, 0, next_sk, tid_wg, pre_kv);
                    if (!kPeeled || t + 1 == num_blocks) __ppu_barrier_sync(s, 512, kConsBarFc);
                    if (t + 1 < num_blocks) __ppu_barrier_sync(13, 512, kConsBarFc);
                    const uint32_t need_sc = smem.sNeedScale[s];
                    wg1_pv_full_512<true, true, false, kPvRows>(p_off, s_off, smem.sScale[s], need_sc, rO_lo, rO_hi, tid_wg);

                    if (t + 1 == num_blocks) __ppu_barrier_sync(kOverlapPv ? 12 : 7, kOverlapPv ? 512 : 256, kConsBarFc);
                    if (has_inflight) {
                        FLASH_MLA_PIPE_WAIT_PRIOR(0);
                        __ppu_barrier_arrive(__ppu_read_firstlane(3 + inflight_s), 512, kTsmBarFc);
                        has_inflight = false;
                    }
                    if (do_xquery && t + 3 == num_blocks) {
                        __ppu_barrier_sync(7, 256, kConsBarFc);
                        issue_kv_from_idx<HEAD_DIM, KV_I64, kKvCopyPolicy, kV32Narrow>(params, k_dst_lane, k_dst_t8_lane, s_off,
                            smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                        has_inflight = true; inflight_s = s;
                    } else if (t + 1 < num_blocks) {
                        __ppu_barrier_arrive(__ppu_read_firstlane(3 + s), 512, kTsmBarFc);
                    }
                    b_last = s; stage = adv_stage(s, 1);
                }
            }

            const int free_bar = __ppu_read_firstlane(3 + b_last);
            if constexpr (kDirectBf16) {
                // Match the H64 producer decision in overlap_stats.
                if (kSparseV4H64 && (KV_I64 ? num_blocks >= 3 : do_xquery)) {
                    __ppu_barrier_sync(12, 512, kConsBarFc);
                }
                __ppu_barrier_arrive(free_bar, 512, kTsmBarFc);
                wg1_store_bf16_half<LOGICAL_HEADS>(rO_lo, 0, q_ring, smem, params, batch_idx, h_offset, tid_wg);
                wg1_store_bf16_half<LOGICAL_HEADS>(rO_hi, 256, q_ring, smem, params, batch_idx, h_offset, tid_wg);
            } else if constexpr (kUseRegDirectCh4k) {
                if constexpr (kV4Fp8PtpcH64) {
                    // Release bank[b_last] immediately after PV[N-1]; alternating stats barriers
                    // (12/14) prevent WG0 from lapping WG1 on the same barrier before epilogue.
                    // Single epilogue instantiation keeps the kernel under the 32 KiB I-cache cliff.
                    __ppu_barrier_arrive(free_bar, 512, kTsmBarFc);
                    float raw_max[4];
                    wg1_channel4096_pre_amax<kApplyORope>(rO_lo, rO_hi, raw_max);
                    if (num_blocks >= 3) {
                        const int stats_bar = stats_parity ? 14 : 12;
                        stats_parity ^= 1;
                        __ppu_barrier_sync(stats_bar, 512, kConsBarFc);
                    }
                    wg1_epilogue_reg_direct_ch4k_pre<kApplyORope, H_Q_STATIC>(
                        rO_lo, rO_hi, raw_max, q_ring, smem, params, batch_idx, h_offset, tid_wg);
                } else {
                    // Release bank[b_last] immediately after PV[N-1] (zero TSM staging).
                    __ppu_barrier_arrive(free_bar, 512, kTsmBarFc);
                    wg1_epilogue_reg_direct_ch4k<kApplyORope, H_Q_STATIC>(
                        rO_lo, rO_hi, q_ring, smem, params, batch_idx, h_offset, tid_wg);
                }
            } else {
                if constexpr (FUSED && PER_TOKEN_SCALE) {
                    wg1_channel4096_prepare<kApplyORope>(rO_lo, rO_hi, q_ring, smem, tid_wg);
                }
                const uint32_t o_off = __ppu_read_firstlane(b_last * kBankStride);
                if constexpr (ENABLE_NORM && FUSED && OUT_FMT == OutputFormat::FP8 && HEAD_DIM == 512) {
                    wg1_epilogue_fp8_b32_shared<H_Q_STATIC>(
                        rO_lo, rO_hi, o_off, free_bar, q_ring, smem, params, batch_idx, h_offset, tid_wg);
                } else {
                    float group_scale_inv = 1.0f;
                    wg1_epilogue_half<0, HEAD_DIM, FUSED, OUT_FMT, PER_TOKEN_SCALE, H_Q_STATIC>(
                        rO_lo, o_off, free_bar, q_ring, smem, params, batch_idx, h_offset, group_scale_inv, tid_wg);
                    wg1_epilogue_half<1, HEAD_DIM, FUSED, OUT_FMT, PER_TOKEN_SCALE, H_Q_STATIC>(
                        rO_hi, o_off, free_bar, q_ring, smem, params, batch_idx, h_offset, group_scale_inv, tid_wg);
                }
            }

            base_stage = stage;
            q_ring_iter = __ppu_read_firstlane(q_ring_iter + 1);
        }
    };

    if (__builtin_expect(wg_id == 0, 1)) { run_wg0(); }
    else                                 { run_wg1(); }
}

// For long, ordered DSA lists, peel the QK startup and PV drain to
// shorten the steady-state loop. Scattered gathers favor compact loops.
// Sample the same row in all CTAs once per launch, including graph replay.
// This is only a scheduling hint. Both loops handle arbitrary index order.
__forceinline__ __device__ bool prefer_peeled_h64(const WipcParams& params) {
    if (params.topk < 1024 || params.s_kv <= 0) return false;
    const int sample = params.s_q / 2;
    const int length = params.topk_len_ptr ? min(params.topk, __ldg(params.topk_len_ptr + sample)) : params.topk;
    constexpr int kSamples = 8;
    if (length < kSamples) return false;

    const int* row = params.indices_ptr + int64_t(sample) * params.stride_indices_s_q;
    const int step = length / kSamples;
    bool ordered = true;
    #pragma unroll
    for (int i = 1; i < kSamples; ++i) {
        // Causal rows can end with -1 padding when topk_length is absent.
        const int next = __ldg(row + i * step);
        ordered &= next == -1 || __ldg(row + (i - 1) * step) < next;
    }
    return __ppu_read_firstlane(ordered);
}

#endif // ACOMPUTE_VERSION >= 10500

// =============================================================================
// Small-Q fused prefill fast paths (H_Q == 64, HEAD_DIM == 512,
// 1 <= topk <= 128, s_q <= num_sm). Shares WipcParams and validation/dispatch
// with WIPC while keeping separate __global__ entry points so WIPC stays under
// the 32 KiB L1 I-cache cliff and small-Q tiers stay within 11-21 KiB with
// 120-192 VRegs and 0 stack spills.
// =============================================================================
namespace smallq_detail {

template <int BLOCK_M, int NWARPS>
struct alignas(8192) SmallQSmem {
    static_assert((BLOCK_M == 16 || BLOCK_M == 32 || BLOCK_M == 64) && NWARPS == 16);
    static constexpr int kD_Warps = NWARPS / (BLOCK_M / 16);

    alignas(8192) InputT sKV[2][64 * 512];     // 128 KiB
    alignas(4096) InputT sQ[BLOCK_M * 512];    // 16 / 32 / 64 KiB
    alignas(1024) InputT sP[2][BLOCK_M * 64];  // 4 / 8 / 16 KiB
    alignas(16) float sPartS[BLOCK_M == 16 ? 8 : 1][2][BLOCK_M == 16 ? 32 : 1][4];
    alignas(16) float sCrossMax[BLOCK_M][8];
    alignas(16) float sCrossSum[BLOCK_M][8];
    alignas(16) float sRowM[BLOCK_M];
    alignas(16) float sSinkExp[BLOCK_M];
    alignas(16) float sRope[64];
    alignas(16) float sSink[BLOCK_M];
    alignas(16) float sQNorm[BLOCK_M];
    alignas(16) float sGrpPart[BLOCK_M / 8][kD_Warps];
    alignas(16) uint32_t sWarpBad[2][NWARPS];
};

static_assert(sizeof(SmallQSmem<16, 16>) <= 262144);
static_assert(sizeof(SmallQSmem<32, 16>) <= 262144);
static_assert(sizeof(SmallQSmem<64, 16>) <= 262144);

#if ACOMPUTE_VERSION >= 10500

template <int ROWS>
__forceinline__ __device__ int swz64_off(int row, int dim) {
    const int tile = dim >> 6;
    const int col  = dim & 63;
    return tile * (ROWS * 64) + row * 64 + (col ^ ((row & 7) << 3));
}

__forceinline__ __device__ void ld_A(uint32_t (&v)[4], int addr) {
    cute::PPU0015_TSM_LD_SWZL_IMPL<InputT, false, false>()(reinterpret_cast<int*>(v), addr, 1, 64, 0);
}

__forceinline__ __device__ void ld_K(uint32_t (&v)[4], int addr) {
    cute::PPU0015_TSM_LD_SWZL_IMPL<InputT, false, false>()(reinterpret_cast<int*>(v), addr, 64, 1, 0);
}

__forceinline__ __device__ void ld_Vt(uint32_t (&v)[4], int addr) {
    cute::PPU0015_TSM_LD_SWZL_IMPL<InputT, true, false>()(reinterpret_cast<int*>(v), addr, 1, 64, 0);
}

__forceinline__ __device__ void mma16(float (&c)[8], const uint32_t (&a)[4], const uint32_t (&b)[4]) {
    cute::PPU0015_16x16x16_F32BF16BF16F32_TN::fma(
        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
        a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
}

__forceinline__ __device__ float warp_reduce_max4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__forceinline__ __device__ float warp_reduce_sum4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

template <int BLOCK_M>
__forceinline__ __device__ float cross4_max(const float (&arr)[BLOCK_M][8], int base, int row) {
    const float4 v = *reinterpret_cast<const float4*>(&arr[row][base]);
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
}

template <int BLOCK_M>
__forceinline__ __device__ float cross4_sum(const float (&arr)[BLOCK_M][8], int base, int row) {
    const float4 v = *reinterpret_cast<const float4*>(&arr[row][base]);
    return (v.x + v.y) + (v.z + v.w);
}

template <int NTILES>
__forceinline__ __device__ void zero_ro(float (&rO)[NTILES][8]) {
    #pragma unroll
    for (int n = 0; n < NTILES; ++n)
        #pragma unroll
        for (int j = 0; j < 8; ++j) rO[n][j] = 0.0f;
}

// Compact branchless 4-lane warp-shuffle transpose + coalesced 256B FP8 streaming store.
__forceinline__ __device__ void pack_and_store_fp8_tile32(
    float a0, float a1, float a4, float a5,
    float b0, float b1, float b4, float b5,
    float comb_inv, bool odd, bool hi2, uint8_t* uniform_base, int lane_off,
    uint32_t ok_mask = 0xffffffffu)
{
    const float2 m2 = {comb_inv, comb_inv};
    const uint32_t perm_sel = odd ? 0x3276u : 0x5410u;
    const float2 fa0 = __fmul2_rn(float2{a0, a1}, m2);
    const float2 fa1 = __fmul2_rn(float2{a4, a5}, m2);
    const float2 fb0 = __fmul2_rn(float2{b0, b1}, m2);
    const float2 fb1 = __fmul2_rn(float2{b4, b5}, m2);
    const int hi_a = __ppu_f322e4m3_rtte(fa1.x, fa1.y, 0, 0);
    const uint32_t qa = uint32_t(__ppu_f322e4m3_rtte(fa0.x, fa0.y, hi_a, 1));
    const uint32_t ra = __shfl_xor_sync(0xffffffffu, qa, 1);
    const uint32_t p0 = __byte_perm(qa, ra, perm_sel);
    const int hi_b = __ppu_f322e4m3_rtte(fb1.x, fb1.y, 0, 0);
    const uint32_t qb = uint32_t(__ppu_f322e4m3_rtte(fb0.x, fb0.y, hi_b, 1));
    const uint32_t rb = __shfl_xor_sync(0xffffffffu, qb, 1);
    const uint32_t p1 = __byte_perm(qb, rb, perm_sel);
    const uint32_t s_lo = hi2 ? p0 : p1;
    const uint32_t s_hi = __shfl_xor_sync(0xffffffffu, s_lo, 2);
    // ok_mask is row-uniform across c4=0..3, so masking post-shuffle cleanly zeroes (+INF)*0 NaNs.
    const uint2 out = make_uint2((hi2 ? s_hi : p0) & ok_mask, (hi2 ? p1 : s_hi) & ok_mask);
    __stcs(reinterpret_cast<uint2*>(uniform_base + lane_off), out);
}

// Per-head 32-element UE8M0 block scale + 4-lane FP8 transpose + packed scale store.
__forceinline__ __device__ void quant_and_store_fp8_b32_tile32(
    float a0, float a1, float a4, float a5,
    float b0, float b1, float b4, float b5,
    float f, bool odd, bool hi2, int r8, int c4,
    uint8_t* g_base, int lane_off,
    uint32_t* sf_base, int64_t sf_word_stride, int64_t sf_tile_off)
{
    float raw_amax = fmaxf(
        fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a4), fabsf(a5))),
        fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b4), fabsf(b5))));
    raw_amax = warp_reduce_max4(raw_amax);

    const auto scale = block32_multiplier(raw_amax, f);
    if (__builtin_expect(!scale.folded, 0)) {
        auto mul_clean = [&](float x) -> float {
            const float y = __fmul_rn(x, f);
            return (y == y) ? y : 0.0f;
        };
        a0 = mul_clean(a0); a1 = mul_clean(a1); a4 = mul_clean(a4); a5 = mul_clean(a5);
        b0 = mul_clean(b0); b1 = mul_clean(b1); b4 = mul_clean(b4); b5 = mul_clean(b5);
    }
    pack_and_store_fp8_tile32(a0, a1, a4, a5, b0, b1, b4, b5, scale.inverse, odd, hi2, g_base, lane_off);

    // Each four-lane reduction owns one UE8M0 byte.
    if (c4 == 0) {
        uint32_t* word = sf_base + sf_tile_off + int64_t(r8 >> 2) * sf_word_stride;
        reinterpret_cast<uint8_t*>(word)[r8 & 3] = uint8_t(scale.exponent);
    }
}

// Branchless 4-XOR 4x4 transpose + coalesced 512B BF16 streaming store.
__forceinline__ __device__ void pack_and_store_bf16_tile32(
    float a0, float a1, float a4, float a5,
    float b0, float b1, float b4, float b5,
    float f, bool odd, bool hi2, InputT* uniform_base, int lane_elem_off)
{
    auto pack2 = [&](float u, float v) -> uint32_t {
        const float2 p = __fmul2_rn(float2{u, v}, float2{f, f});
        const __ppu_bfloat162 bf = FLASH_MLA_FLOAT22BF162_RN({
            (p.x == p.x) ? p.x : 0.0f,
            (p.y == p.y) ? p.y : 0.0f});
        return *reinterpret_cast<const uint32_t*>(&bf);
    };
    const uint32_t x0 = pack2(a0, a1);
    const uint32_t x1 = pack2(a4, a5);
    const uint32_t x2 = pack2(b0, b1);
    const uint32_t x3 = pack2(b4, b5);

    const uint32_t t0 = __shfl_xor_sync(0xffffffffu, odd ? x0 : x1, 1);
    const uint32_t m0 = odd ? t0 : x0;
    const uint32_t m1 = odd ? x1 : t0;

    const uint32_t t2 = __shfl_xor_sync(0xffffffffu, odd ? x2 : x3, 1);
    const uint32_t m2 = odd ? t2 : x2;
    const uint32_t m3 = odd ? x3 : t2;

    const uint32_t u0   = __shfl_xor_sync(0xffffffffu, hi2 ? m0 : m2, 2);
    const uint32_t out0 = hi2 ? u0 : m0;
    const uint32_t out2 = hi2 ? m2 : u0;

    const uint32_t u1   = __shfl_xor_sync(0xffffffffu, hi2 ? m1 : m3, 2);
    const uint32_t out1 = hi2 ? u1 : m1;
    const uint32_t out3 = hi2 ? m3 : u1;

    __stcs(reinterpret_cast<uint4*>(uniform_base + lane_elem_off), make_uint4(out0, out1, out2, out3));
}

template <int BLOCK_M, int NTHREADS, int H_Q>
__forceinline__ __device__ void issue_q_chunks(
    InputT* sQ, const InputT* q_src, int h_offset, int tid, int i_start, int i_end)
{
    constexpr int kHeadShift   = (BLOCK_M == 16) ? 5 : ((BLOCK_M == 32) ? 6 : 7);
    constexpr int kHeadMask    = BLOCK_M - 1;
    constexpr int kChunkStride = H_Q * 16;
    #pragma unroll
    for (int i = i_start; i < i_end; ++i) {
        const int idx16   = i * NTHREADS + tid;
        const int chunk   = idx16 >> kHeadShift;
        const int q_head  = (idx16 >> 1) & kHeadMask;
        const int q_half  = (idx16 & 1) << 3;
        const int q_dim   = (chunk << 4) + q_half;
        const int src_off = chunk * kChunkStride + (h_offset + q_head) * 16 + q_half;
        __ppu_pipeline_memcpy_async_zfill(sQ + swz64_off<BLOCK_M>(q_head, q_dim), q_src + src_off, 16, 0, 1);
    }
}

template <int BLOCK_M, int NTHREADS, int H_Q, int Q_COMMITS, typename Smem>
__forceinline__ __device__ void issue_q_and_rope(
    Smem& smem, const WipcParams& params, const InputT* q_src, int h_offset, int tok_pos, int tid)
{
    constexpr int kQChunks = (BLOCK_M * 512 / 8) / NTHREADS;
    auto issue_rope = [&]() {
        if (tid < 16) {
            const float* rope = params.cos_sin_cache + int64_t(__ppu_read_firstlane(tok_pos)) * 64 + tid * 4;
            __ppu_pipeline_memcpy_async_zfill(smem.sRope + tid * 4, rope, 16, 0, 1);
        }
    };
    if constexpr (Q_COMMITS == 2) {
        issue_q_chunks<BLOCK_M, NTHREADS, H_Q>(smem.sQ, q_src, h_offset, tid, kQChunks - 1, kQChunks);
        issue_rope();
        FLASH_MLA_PIPE_COMMIT();
        issue_q_chunks<BLOCK_M, NTHREADS, H_Q>(smem.sQ, q_src, h_offset, tid, 0, kQChunks - 1);
        FLASH_MLA_PIPE_COMMIT();
    } else {
        issue_q_chunks<BLOCK_M, NTHREADS, H_Q>(smem.sQ, q_src, h_offset, tid, 0, kQChunks);
        issue_rope();
        FLASH_MLA_PIPE_COMMIT();
    }
}

template <int BLOCK_M, int NTHREADS, typename Smem>
__forceinline__ __device__ void apply_q_rope_smem(Smem& smem, int tid) {
    constexpr int kRopeChunks = BLOCK_M * 8;
    if (kRopeChunks == NTHREADS || tid < kRopeChunks) {
        const int qh = tid >> 3, qc = tid & 7, dim = 448 + (qc << 3);
        uint4* ptr = reinterpret_cast<uint4*>(smem.sQ + swz64_off<BLOCK_M>(qh, dim));
        const uint4 raw = *ptr;
        const InputT* el = reinterpret_cast<const InputT*>(&raw);
        const int p0 = qc << 2;
        const float4 cv = *reinterpret_cast<const float4*>(smem.sRope + p0);
        const float4 sv = *reinterpret_cast<const float4*>(smem.sRope + 32 + p0);
        const float ca[4] = {cv.x, cv.y, cv.z, cv.w};
        const float sa[4] = {sv.x, sv.y, sv.z, sv.w};
        uint32_t out_u32[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float x0 = float(el[p * 2]), x1 = float(el[p * 2 + 1]);
            const __ppu_bfloat162 bf = FLASH_MLA_FLOAT22BF162_RN({x0 * ca[p] - x1 * sa[p], x0 * sa[p] + x1 * ca[p]});
            out_u32[p] = *reinterpret_cast<const uint32_t*>(&bf);
        }
        *ptr = *reinterpret_cast<const uint4*>(out_u32);
    }
}

template <bool UNROLL = true, typename Smem>
__forceinline__ __device__ void h64_issue_kv_u32(
    Smem& smem, const char* kv_base, uint32_t stride_kv_u32, int s_kv,
    int bank, int tok, int pv_rows_b, int kv_row0, int kv_col, int kv_swz0, int warp, int lane)
{
    const bool valid        = (uint32_t(tok) < uint32_t(s_kv));
    const uint32_t bad_mask = __ballot_sync(0xffffffffu, !valid);
    if (lane == 0) smem.sWarpBad[bank][warp] = bad_mask;
    if (kv_row0 < pv_rows_b) {
        const int zfill = valid ? 0 : 16;
        const char* src = valid
            ? (kv_base + (uint32_t(tok) * stride_kv_u32 + uint32_t(kv_col * 2)))
            : kv_base;
        InputT* dst = smem.sKV[bank];
        if constexpr (UNROLL) {
            #pragma unroll
            for (int cube = 0; cube < 8; ++cube) {
                __ppu_pipeline_memcpy_async_zfill(dst + cube * 4096 + kv_swz0, src + cube * 128, 16, zfill, 1);
            }
        } else {
            #pragma unroll 1
            for (int cube = 0; cube < 8; ++cube) {
                __ppu_pipeline_memcpy_async_zfill(dst + cube * 4096 + kv_swz0, src + cube * 128, 16, zfill, 1);
            }
        }
    }
    FLASH_MLA_PIPE_COMMIT();
}

// Fused 32-step QK0+QK1 with 3-deep K rings sharing rQ[ks] across both KV banks.
__forceinline__ __device__ void h64_qk_dual_bank(
    const uint32_t (&rQ)[32][4], int sKV0_u, int sKV1_u, int wn,
    float (&rS0)[8], float (&rS1)[8])
{
    uint32_t k0[3][4], k1[3][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int off = (ks >> 2) * 512 + wn * 128 + (ks & 3) * 2;
        ld_K(k0[ks], sKV0_u + off);
        ld_K(k1[ks], sKV1_u + off);
    }
    #pragma unroll
    for (int ks = 0; ks < 32; ++ks) {
        if (ks + 2 < 32) {
            const int nk  = ks + 2;
            const int off = (nk >> 2) * 512 + wn * 128 + (nk & 3) * 2;
            ld_K(k0[nk % 3], sKV0_u + off);
            ld_K(k1[nk % 3], sKV1_u + off);
        }
        mma16(rS0, rQ[ks], k0[ks % 3]);
        mma16(rS1, rQ[ks], k1[ks % 3]);
        if ((ks & 3) == 3) __ppu_sched_bound();
    }
}

template <int VSLOTS, int PRIME>
__forceinline__ __device__ void h64_prime_pv_v(int sV_u, int d_base_pv, uint32_t (&vb)[VSLOTS][4]) {
    #pragma unroll
    for (int i = 0; i < PRIME; ++i) {
        const int nd = d_base_pv + i * 16;
        ld_Vt(vb[i], sV_u + (nd >> 6) * 512 + ((nd & 63) >> 3));
    }
}

template <int NK>
__forceinline__ __device__ void h64_pv_bank_primed(
    int sP_u, int sV_u, int p_row_off_pv, int d_base_pv,
    uint32_t (&pa)[2][4], uint32_t (&vb)[8][4], float (&rO)[8][8])
{
    constexpr int kD_NTiles = 8;
    static_assert(NK >= 2);
    #pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int cur = k & 1;
        if (k >= 1 && k + 1 < NK) {
            ld_A(pa[(k + 1) & 1], sP_u + p_row_off_pv + (k + 1) * 2);
        }
        #pragma unroll
        for (int n = 0; n < kD_NTiles; ++n) {
            mma16(rO[n], pa[cur], vb[n]);
            if (k + 1 < NK) {
                const int nd = d_base_pv + n * 16;
                ld_Vt(vb[n], sV_u + (nd >> 6) * 512 + ((k + 1) * 16) * 8 + ((nd & 63) >> 3));
            }
        }
    }
}

template <bool CHECK_ANY = true, typename Smem>
__forceinline__ __device__ void h64_mask_bank(
    const Smem& smem, int bank, int wn, int c4, float (&rS)[8])
{
    const uint4 bw = *reinterpret_cast<const uint4*>(&smem.sWarpBad[bank][wn * 4]);
    auto apply_mask = [&]() {
        const uint32_t mA = (c4 < 2) ? bw.x : bw.y;
        const uint32_t mB = (c4 < 2) ? bw.z : bw.w;
        const int sh = (c4 & 1) * 16;
        if ((mA >> sh) & 1u)       { rS[0] = -INFINITY; rS[2] = -INFINITY; }
        if ((mA >> (sh + 8)) & 1u) { rS[1] = -INFINITY; rS[3] = -INFINITY; }
        if ((mB >> sh) & 1u)       { rS[4] = -INFINITY; rS[6] = -INFINITY; }
        if ((mB >> (sh + 8)) & 1u) { rS[5] = -INFINITY; rS[7] = -INFINITY; }
    };
    if constexpr (CHECK_ANY) {
        const uint32_t anyb = __ppu_read_firstlane((bw.x | bw.y) | (bw.z | bw.w));
        if (__builtin_expect(anyb != 0u, 0)) apply_mask();
    } else {
        apply_mask();
    }
}

template <int BLOCK_M, typename Smem>
__forceinline__ __device__ void smallq_exp_store_bank(
    Smem& smem, int p_bank, int row0, int row1, int colA, int colB,
    const float (&rS)[8], float sc0_l2, float sc1_l2, float nm0, float nm1,
    float& sum0, float& sum1)
{
    // Branchless exact mul+sub keeps all smallq kernels compact (<16-20 KiB) with zero FMA ULP drift.
    const float m0_sub = -nm0, m1_sub = -nm1;
    const float p00 = exp2f(__fsub_rn(__fmul_rn(rS[0], sc0_l2), m0_sub));
    const float p01 = exp2f(__fsub_rn(__fmul_rn(rS[1], sc0_l2), m0_sub));
    const float p10 = exp2f(__fsub_rn(__fmul_rn(rS[2], sc1_l2), m1_sub));
    const float p11 = exp2f(__fsub_rn(__fmul_rn(rS[3], sc1_l2), m1_sub));
    const float p02 = exp2f(__fsub_rn(__fmul_rn(rS[4], sc0_l2), m0_sub));
    const float p03 = exp2f(__fsub_rn(__fmul_rn(rS[5], sc0_l2), m0_sub));
    const float p12 = exp2f(__fsub_rn(__fmul_rn(rS[6], sc1_l2), m1_sub));
    const float p13 = exp2f(__fsub_rn(__fmul_rn(rS[7], sc1_l2), m1_sub));
    const __ppu_bfloat162 b0a = FLASH_MLA_FLOAT22BF162_RN({p00, p01}), b0b = FLASH_MLA_FLOAT22BF162_RN({p02, p03});
    const __ppu_bfloat162 b1a = FLASH_MLA_FLOAT22BF162_RN({p10, p11}), b1b = FLASH_MLA_FLOAT22BF162_RN({p12, p13});
    *reinterpret_cast<uint32_t*>(smem.sP[p_bank] + swz64_off<BLOCK_M>(row0, colA)) = *reinterpret_cast<const uint32_t*>(&b0a);
    *reinterpret_cast<uint32_t*>(smem.sP[p_bank] + swz64_off<BLOCK_M>(row0, colB)) = *reinterpret_cast<const uint32_t*>(&b0b);
    *reinterpret_cast<uint32_t*>(smem.sP[p_bank] + swz64_off<BLOCK_M>(row1, colA)) = *reinterpret_cast<const uint32_t*>(&b1a);
    *reinterpret_cast<uint32_t*>(smem.sP[p_bank] + swz64_off<BLOCK_M>(row1, colB)) = *reinterpret_cast<const uint32_t*>(&b1b);
    sum0 += (p00 + p01) + (p02 + p03);
    sum1 += (p10 + p11) + (p12 + p13);
}

template <int BLOCK_M, typename Smem>
__forceinline__ __device__ void zero_sp_tile(
    Smem& smem, int p_bank, int row0, int row1, int colA, int colB)
{
    *reinterpret_cast<uint32_t*>(smem.sP[p_bank] + swz64_off<BLOCK_M>(row0, colA)) = 0u;
    *reinterpret_cast<uint32_t*>(smem.sP[p_bank] + swz64_off<BLOCK_M>(row0, colB)) = 0u;
    *reinterpret_cast<uint32_t*>(smem.sP[p_bank] + swz64_off<BLOCK_M>(row1, colA)) = 0u;
    *reinterpret_cast<uint32_t*>(smem.sP[p_bank] + swz64_off<BLOCK_M>(row1, colB)) = 0u;
}

template <int NK>
__forceinline__ __device__ void h64_pv_bank(
    int sP_u, int sV_u, int p_row_off_pv, int d_base_pv, float (&rO)[8][8])
{
    constexpr int kD_NTiles = 8;
    constexpr int kTotal    = NK * kD_NTiles;
    constexpr int kPrime    = 3;
    uint32_t pa[2][4], vb[4][4];
    ld_A(pa[0], sP_u + p_row_off_pv);
    auto load_v = [&](int idx) {
        const int kk = idx / kD_NTiles, nn = idx % kD_NTiles;
        const int nd = d_base_pv + nn * 16;
        ld_Vt(vb[idx & 3], sV_u + (nd >> 6) * 512 + (kk * 16) * 8 + ((nd & 63) >> 3));
    };
    #pragma unroll
    for (int i = 0; i < kPrime; ++i) load_v(i);
    #pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int cur = k & 1, nxt = cur ^ 1;
        if (k + 1 < NK) ld_A(pa[nxt], sP_u + p_row_off_pv + (k + 1) * 2);
        #pragma unroll
        for (int n = 0; n < kD_NTiles; ++n) {
            const int idx = k * kD_NTiles + n;
            if (idx + kPrime < kTotal) load_v(idx + kPrime);
            mma16(rO[n], pa[cur], vb[idx & 3]);
        }
    }
}

template <bool SINK_IN_LOG2>
__forceinline__ __device__ float smallq_sink_scale(
    const float* sSink, bool has_sink, int r, float sum, float m_val)
{
    const bool m_nan = ((__float_as_uint(m_val) & 0x7fffffffu) > 0x7f800000u);
    const bool empty = (m_val == -INFINITY || sum == 0.0f || sum != sum || m_nan);
    float denom = sum;
    if (has_sink) {
        if constexpr (SINK_IN_LOG2) denom += exp2f(sSink[r] - m_val);
        else                        denom += expf(sSink[r] - m_val * (float)M_LN2);
    }
    return empty ? 0.0f : __fdividef(1.0f, denom);
}

template <int H_Q, bool USE_STCS>
__forceinline__ __device__ void smallq_finalize_row(
    const WipcParams& params, int batch_idx, int h_offset, int r, float sum, float m_val, float m_true)
{
    const bool m_nan   = ((__float_as_uint(m_val) & 0x7fffffffu) > 0x7f800000u);
    const bool no_val  = (m_val == -INFINITY);
    const bool empty   = (no_val || sum == 0.0f || sum != sum || m_nan);
    const int64_t gidx = int64_t(batch_idx) * H_Q + h_offset + r;
    const float lse_v  = empty ? INFINITY : fmaf(m_val, (float)M_LN2, logf(sum));
    const float max_v  = (no_val || m_nan) ? -INFINITY : m_true * (float)M_LN2;
    if constexpr (USE_STCS) {
        __stcs(params.lse + gidx, lse_v);
        __stcs(params.max_logits + gidx, max_v);
    } else {
        params.lse[gidx]        = lse_v;
        params.max_logits[gidx] = max_v;
    }
}

template <int H_Q, bool USE_STCS>
__forceinline__ __device__ void smallq_finalize_row(
    const WipcParams& params, int batch_idx, int h_offset, int r, float sum, float m_val)
{
    smallq_finalize_row<H_Q, USE_STCS>(params, batch_idx, h_offset, r, sum, m_val, m_val);
}

template <int D_WARPS, int D_NTILES>
__forceinline__ __device__ void smallq_apply_orope(
    const float* sRope, int wd_pv, int c4, float (&rO)[D_NTILES][8], float& f0, float& f1)
{
    const bool has_rope = D_NTILES == 2 ? wd_pv >= D_WARPS - 2 : wd_pv == D_WARPS - 1;
    if (!has_rope) return;
    const bool f0_ok = is_pos_finite(f0), f1_ok = is_pos_finite(f1);
    #pragma unroll
    for (int n = 0; n < D_NTILES; ++n) {
        rO[n][0] = f0_ok ? rO[n][0] * f0 : 0.0f;
        rO[n][1] = f0_ok ? rO[n][1] * f0 : 0.0f;
        rO[n][2] = f1_ok ? rO[n][2] * f1 : 0.0f;
        rO[n][3] = f1_ok ? rO[n][3] * f1 : 0.0f;
        rO[n][4] = f0_ok ? rO[n][4] * f0 : 0.0f;
        rO[n][5] = f0_ok ? rO[n][5] * f0 : 0.0f;
        rO[n][6] = f1_ok ? rO[n][6] * f1 : 0.0f;
        rO[n][7] = f1_ok ? rO[n][7] * f1 : 0.0f;
    }
    // The RoPE-owning warp is normalized once before rotation, not again in the epilogue.
    f0 = f0_ok ? 1.0f : 0.0f;
    f1 = f1_ok ? 1.0f : 0.0f;
    auto rot_tile = [&](int n, int pa) {
        const int pb = pa + 4;
        const float ca = sRope[pa], sa = -sRope[32 + pa];
        const float cb = sRope[pb], sb = -sRope[32 + pb];
        float t0 = rO[n][0] * ca - rO[n][1] * sa, t1 = rO[n][0] * sa + rO[n][1] * ca;
        rO[n][0] = t0; rO[n][1] = t1;
        t0 = rO[n][2] * ca - rO[n][3] * sa; t1 = rO[n][2] * sa + rO[n][3] * ca;
        rO[n][2] = t0; rO[n][3] = t1;
        t0 = rO[n][4] * cb - rO[n][5] * sb; t1 = rO[n][4] * sb + rO[n][5] * cb;
        rO[n][4] = t0; rO[n][5] = t1;
        t0 = rO[n][6] * cb - rO[n][7] * sb; t1 = rO[n][6] * sb + rO[n][7] * cb;
        rO[n][6] = t0; rO[n][7] = t1;
    };
    if constexpr (D_NTILES == 2) {
        if (wd_pv >= D_WARPS - 2) {
            const int p_base = (wd_pv - (D_WARPS - 2)) * 16;
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) rot_tile(rn, p_base + rn * 8 + c4);
        }
    } else {
        if (wd_pv == D_WARPS - 1) {
            constexpr int kN0 = D_NTILES - 4;
            #pragma unroll
            for (int rn = 0; rn < 4; ++rn) rot_tile(kN0 + rn, rn * 8 + c4);
        }
    }
}

template <int D_WARPS, int D_NTILES, int H_Q, bool USE_STCS, typename Smem>
__forceinline__ __device__ void smallq_epilogue_fp8_ch4k(
    Smem& smem, const WipcParams& params, int batch_idx,
    int wm_pv, int wd_pv, int g0, int tile32_base,
    int lane, int r8, int c4, float f0, float f1, const float (&rO)[D_NTILES][8])
{
    constexpr int kTile32s = D_NTILES / 2;
    const int g1           = g0 + 1;
    const bool odd         = (c4 & 1) != 0;
    const bool hi2         = (c4 & 2) != 0;
    const bool f0_ok       = is_pos_finite(f0);
    const bool f1_ok       = is_pos_finite(f1);
    float gm0 = 0.0f, gm1 = 0.0f;
    #pragma unroll
    for (int n = 0; n < D_NTILES; ++n) {
        gm0 = fmaxf(gm0, fmaxf(fmaxf(fabsf(rO[n][0]), fabsf(rO[n][1])), fmaxf(fabsf(rO[n][4]), fabsf(rO[n][5]))));
        gm1 = fmaxf(gm1, fmaxf(fmaxf(fabsf(rO[n][2]), fabsf(rO[n][3])), fmaxf(fabsf(rO[n][6]), fabsf(rO[n][7]))));
    }
    gm0 = f0_ok ? (gm0 * f0) : 0.0f;
    gm1 = f1_ok ? (gm1 * f1) : 0.0f;
    gm0 = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(gm0)));
    gm1 = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(gm1)));
    if (lane == 0) {
        smem.sGrpPart[wm_pv * 2][wd_pv]     = gm0;
        smem.sGrpPart[wm_pv * 2 + 1][wd_pv] = gm1;
    }
    __ppu_barrier_sync((D_WARPS == 16) ? 11 : (8 + wm_pv), D_WARPS * 32, kTsmBarFc);

    static_assert(D_WARPS == 4 || D_WARPS == 8 || D_WARPS == 16);
    float amax0 = 1e-4f, amax1 = 1e-4f;
    #pragma unroll
    for (int base = 0; base < D_WARPS; base += 4) {
        const float4 g0v = *reinterpret_cast<const float4*>(&smem.sGrpPart[wm_pv * 2][base]);
        const float4 g1v = *reinterpret_cast<const float4*>(&smem.sGrpPart[wm_pv * 2 + 1][base]);
        amax0 = fmaxf(amax0, fmaxf(fmaxf(g0v.x, g0v.y), fmaxf(g0v.z, g0v.w)));
        amax1 = fmaxf(amax1, fmaxf(fmaxf(g1v.x, g1v.y), fmaxf(g1v.z, g1v.w)));
    }
    const float g_scale0 = __uint_as_float(__ppu_read_firstlane(__float_as_uint(amax0 * (1.0f / 448.0f))));
    const float g_scale1 = __uint_as_float(__ppu_read_firstlane(__float_as_uint(amax1 * (1.0f / 448.0f))));
    const float g_inv0   = __uint_as_float(__ppu_read_firstlane(__float_as_uint(__fdividef(1.0f, g_scale0))));
    const float g_inv1   = __uint_as_float(__ppu_read_firstlane(__float_as_uint(__fdividef(1.0f, g_scale1))));
    const float comb0    = f0_ok ? (f0 * g_inv0) : 0.0f;
    const float comb1    = f1_ok ? (f1 * g_inv1) : 0.0f;
    const uint32_t ok0   = f0_ok ? 0xffffffffu : 0u;
    const uint32_t ok1   = f1_ok ? 0xffffffffu : 0u;

    if (wd_pv == 0 && lane == 0) {
        float* sf_base = reinterpret_cast<float*>(params.out_sf) + int64_t(batch_idx) * params.stride_out_sf_token;
        if constexpr (USE_STCS) {
            __stcs(sf_base + int64_t(g0) * params.stride_out_sf_group, g_scale0);
            __stcs(sf_base + int64_t(g1) * params.stride_out_sf_group, g_scale1);
        } else {
            sf_base[int64_t(g0) * params.stride_out_sf_group] = g_scale0;
            sf_base[int64_t(g1) * params.stride_out_sf_group] = g_scale1;
        }
    }

    const int lane_off = r8 * 32 + c4 * 8;
    uint8_t* g0_base = params.out_ptr + int64_t(batch_idx) * (H_Q * 512)
                     + int64_t(g0) * 4096 + int64_t(tile32_base) * 256;
    uint8_t* g1_base = g0_base + 4096;
    #pragma unroll
    for (int t = 0; t < kTile32s; ++t) {
        const int n0 = t * 2, n1 = n0 + 1;
        pack_and_store_fp8_tile32(
            rO[n0][0], rO[n0][1], rO[n0][4], rO[n0][5],
            rO[n1][0], rO[n1][1], rO[n1][4], rO[n1][5],
            comb0, odd, hi2, g0_base, lane_off + t * 256, ok0);
        pack_and_store_fp8_tile32(
            rO[n0][2], rO[n0][3], rO[n0][6], rO[n0][7],
            rO[n1][2], rO[n1][3], rO[n1][6], rO[n1][7],
            comb1, odd, hi2, g1_base, lane_off + t * 256, ok1);
    }
}

template <int BLOCK_M, int NWARPS, bool ENABLE_NORM, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE, int H_Q_STATIC = 64>
__forceinline__ __device__ void smallq_prefill_body(const WipcParams& params) {
    static_assert((BLOCK_M == 16 || BLOCK_M == 32 || BLOCK_M == 64) && NWARPS == 16);
    constexpr int NTHREADS  = NWARPS * 32;
    constexpr int kCtasPerQ = H_Q_STATIC / BLOCK_M;
    constexpr int kCtaShift = (kCtasPerQ == 4) ? 2 : ((kCtasPerQ == 2) ? 1 : 0);
    constexpr int kCtaMask  = kCtasPerQ - 1;
    constexpr int kM_Tiles  = BLOCK_M / 16;
    constexpr int kD_Warps  = NWARPS / kM_Tiles;
    constexpr int kD_NTiles = 32 / kD_Warps;
    constexpr int kTile32s  = kD_NTiles / 2;
    // Per-tier specialization (all 16-warp / 512-thread full-SM):
    //   H16 (BLOCK_M == 16): Split-K=2 QK (16w x 16 MMAs, rQ preloaded behind KV), 1-pass joint 128 softmax,
    //                        16w D=32 PV (2 N-tiles/w, 2-K-step lookahead), 2w ORoPE, 1 tile32/w epilogue.
    //   H32 (BLOCK_M == 32): 1-commit Q + rQ[0..27] preload behind KV, dual-acc QK, unrolled primed PV.
    //   H64 (BLOCK_M == 64): fused QK0+QK1 sharing rQ[ks], 3-way KV/PV pruning, 4-deep K/V rings,
    //                        4-word warp-bad masking, deferred post-PV finalize.
    constexpr bool kSplitK16 = (BLOCK_M == 16);
    constexpr bool kHide28   = (BLOCK_M == 32);
    constexpr int  kQCommits = (ENABLE_NORM || BLOCK_M < 64) ? 1 : 2;

    extern __shared__ __align__(8192) char smem_raw[];
    auto& smem = *reinterpret_cast<SmallQSmem<BLOCK_M, NWARPS>*>(smem_raw);

    const int tid  = threadIdx.x;
    const int warp = __ppu_read_firstlane(tid >> 5);
    const int lane = tid & 31;
    const int r8   = lane >> 2;
    const int c4   = lane & 3;

    const int bid        = __ppu_read_firstlane(blockIdx.x);
    const int batch_idx  = (kCtasPerQ == 1) ? bid : __ppu_read_firstlane(bid >> kCtaShift);
    const int h_offset   = (kCtasPerQ == 1) ? 0   : __ppu_read_firstlane((bid & kCtaMask) * BLOCK_M);
    const int h_grp_base = (kCtasPerQ == 1) ? 0   : (h_offset >> 3);

    const int topk_static = __ppu_read_firstlane(params.topk);
    // Issue metadata global loads as early as possible to hide latency behind setup & Q DMA.
    const int raw_tl      = (params.topk_len_ptr != nullptr) ? __ldg(params.topk_len_ptr + batch_idx) : topk_static;
    const int tok_pos     = __ldg(params.token_positions + batch_idx);

    const int sKV0_u = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sKV[0])) >> 4));
    const int sKV1_u = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sKV[1])) >> 4));
    const int sQ_u   = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sQ))     >> 4));
    const int sP0_u  = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sP[0]))  >> 4));
    const int sP1_u  = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sP[1]))  >> 4));

    const float scale_log2 = params.scale_softmax_log2;
    const bool has_sink    = (__ppu_read_firstlane(params.attn_sink_ptr != nullptr ? 1 : 0) != 0);
    const char* kv_base    = static_cast<const char*>(params.k_ptr);

    const InputT* q_src = static_cast<const InputT*>(params.q_ptr) + int64_t(batch_idx) * params.stride_q_s_q;
    const int* idx_row  = params.indices_ptr + int64_t(batch_idx) * params.stride_indices_s_q;

    if (has_sink && tid < BLOCK_M) {
        smem.sSink[tid] = __ldg(params.attn_sink_ptr + h_offset + tid) * 1.4426950408889634f;
    }

    const int kv_row0 = tid >> 3;
    int raw_tok0A = -1, raw_tok1A = -1;
    if (kv_row0 < topk_static) raw_tok0A = __ldg(idx_row + kv_row0);
    if (64 + kv_row0 < topk_static) raw_tok1A = __ldg(idx_row + 64 + kv_row0);

    issue_q_and_rope<BLOCK_M, NTHREADS, H_Q_STATIC, kQCommits>(smem, params, q_src, h_offset, tok_pos, tid);

    // Host guards p.s_kv > 0; runtime topk_length[q] == 0 falls through cleanly with all-invalid
    // zfill=16 KV rows, rS=-INF, sP=0, rO=0 -> exact out=0, empty scale, lse=+INF, max=-INF.
    const int seqlen_k = __ppu_read_firstlane(params.s_kv <= 0 ? 0 : max(0, min(topk_static, raw_tl)));
    const bool has_b1  = __ppu_read_firstlane(seqlen_k > 64 ? 1 : 0) != 0;
    const int rem0     = __ppu_read_firstlane(has_b1 ? 64 : seqlen_k);
    const int rem1     = __ppu_read_firstlane(has_b1 ? (seqlen_k - 64) : 0);
    const int pv_rows0 = __ppu_read_firstlane(
        (BLOCK_M == 64) ? ((rem0 <= 32) ? 32 : ((rem0 <= 48) ? 48 : 64))
                        : ((rem0 <= 32) ? 32 : 64));
    const int pv_rows1 = __ppu_read_firstlane(
        (BLOCK_M == 64) ? ((rem1 <= 16) ? 16 : ((rem1 <= 32) ? 32 : 64))
                        : ((rem1 <= 16) ? 16 : 64));
    {
        const int kv_col8 = tid & 7;
        const int kv_col  = kv_col8 << 3;
        const int kv_swz0 = kv_row0 * 64 + ((kv_col8 ^ (kv_row0 & 7)) << 3);
        auto issue_kv = [&](int bank, int tok, int pv_rows_b) {
            const bool valid        = (uint32_t(tok) < uint32_t(params.s_kv));
            const uint32_t bad_mask = __ballot_sync(0xffffffffu, !valid);
            // Skip KV copies for rows beyond the active PV K-tile window (warp-uniform).
            if (kv_row0 < pv_rows_b) {
                const int zfill = valid ? 0 : 16;
                const char* src = valid ? (kv_base + int64_t(tok) * params.stride_kv_bytes + kv_col * 2) : kv_base;
                InputT* dst = smem.sKV[bank];
                #pragma unroll
                for (int cube = 0; cube < 8; ++cube) {
                    __ppu_pipeline_memcpy_async_zfill(dst + cube * 4096 + kv_swz0, src + cube * 128, 16, zfill, 1);
                }
            }
            if (lane == 0) smem.sWarpBad[bank][warp] = bad_mask;
            FLASH_MLA_PIPE_COMMIT();
        };
        issue_kv(0, (kv_row0 < seqlen_k) ? raw_tok0A : -1, pv_rows0);
        if (has_b1) issue_kv(1, (64 + kv_row0 < seqlen_k) ? raw_tok1A : -1, pv_rows1);
    }

    if (has_b1) FLASH_MLA_PIPE_WAIT_PRIOR(kQCommits + 1);
    else        FLASH_MLA_PIPE_WAIT_PRIOR(kQCommits);
    __ppu_barrier_sync(0, NTHREADS, kTsmBarFc);

    if constexpr (ENABLE_NORM) {
        constexpr int kThrPerHead = NTHREADS / BLOCK_M;
        const int nh = tid / kThrPerHead;
        const int nl = tid % kThrPerHead;
        float sq = 0.0f;
        #pragma unroll
        for (int d = nl * 8; d < 512; d += kThrPerHead * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(smem.sQ + swz64_off<BLOCK_M>(nh, d));
            const InputT* el = reinterpret_cast<const InputT*>(&raw);
            #pragma unroll
            for (int p = 0; p < 8; ++p) { const float v = float(el[p]); sq = fmaf(v, v, sq); }
        }
        for (int off = kThrPerHead >> 1; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (nl == 0) smem.sQNorm[nh] = scale_log2 * rsqrtf(sq * (1.0f / 512.0f) + params.rms_norm_eps);
        // For BLOCK_M==64, thread tid owns exact (nh, 448+nl*8) modified by apply_q_rope_smem; sQNorm is read after bar 0.
        if constexpr (BLOCK_M < 64) __ppu_barrier_sync(0, NTHREADS, kTsmBarFc);
    }
    apply_q_rope_smem<BLOCK_M, NTHREADS>(smem, tid);

    const int wm        = (BLOCK_M == 16) ? 0
                        : ((BLOCK_M == 32) ? __ppu_read_firstlane(warp >> 3) : __ppu_read_firstlane(warp >> 2));
    const int wn        = (BLOCK_M == 16) ? __ppu_read_firstlane(warp >> 1)
                        : ((BLOCK_M == 32) ? __ppu_read_firstlane(warp & 7) : __ppu_read_firstlane(warp & 3));
    const int wk2       = (BLOCK_M == 16) ? __ppu_read_firstlane(warp & 1) : 0;
    const int q_row_off = (BLOCK_M == 16) ? 0 : __ppu_read_firstlane(wm * 16 * 8);
    uint32_t qa_ring[kHide28 ? 4 : 1][4];
    uint32_t rQ_pre[kHide28 ? 28 : (kSplitK16 ? 16 : 1)][4];
    if constexpr (BLOCK_M < 64) {
        const bool need_q_pre = __ppu_read_firstlane((((wn >> 2) == 0)
            ? ((wn & 3) * 16 < rem0)
            : (has_b1 && ((wn & 3) * 16 < rem1))) ? 1 : 0) != 0;
        if (need_q_pre) {
            if constexpr (kSplitK16) {
                if (wk2 == 0) {
                    #pragma unroll
                    for (int ks = 0; ks < 16; ++ks) {
                        ld_A(rQ_pre[ks], sQ_u + (ks >> 2) * (16 * 8) + (ks & 3) * 2);
                    }
                } else {
                    #pragma unroll
                    for (int ks = 0; ks < 12; ++ks) {
                        ld_A(rQ_pre[ks], sQ_u + ((ks + 16) >> 2) * (16 * 8) + (ks & 3) * 2);
                    }
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 28; ++ks) {
                    ld_A(rQ_pre[ks], sQ_u + (ks >> 2) * (BLOCK_M * 8) + q_row_off + (ks & 3) * 2);
                }
            }
        }
    }

    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    __ppu_barrier_sync(0, NTHREADS, kTsmBarFc);

    float f0_reg = 0.0f, f1_reg = 0.0f;
    float m0_def = -INFINITY, m1_def = -INFINITY;
    uint32_t vb_prime[BLOCK_M < 64 ? 4 : 1][4];

    if constexpr (BLOCK_M == 64) {
        uint32_t rQ[32][4];
        #pragma unroll
        for (int ks = 0; ks < 32; ++ks) {
            ld_A(rQ[ks], sQ_u + (ks >> 2) * (64 * 8) + q_row_off + (ks & 3) * 2);
        }
        __ppu_sched_bound();

        const bool do_b0 = (wn * 16 < rem0);
        const bool do_b1 = has_b1 && (wn * 16 < rem1);
        float rS0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float rS1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (do_b1) {
            h64_qk_dual_bank(rQ, sKV0_u, sKV1_u, wn, rS0, rS1);
        } else if (do_b0) {
            float rS_alt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t kb[4][4];
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                ld_K(kb[ks], sKV0_u + (ks >> 2) * 512 + wn * 128 + (ks & 3) * 2);
            }
            #pragma unroll
            for (int ks = 0; ks < 32; ++ks) {
                if (ks + 3 < 32) {
                    const int nk = ks + 3;
                    ld_K(kb[nk & 3], sKV0_u + (nk >> 2) * 512 + wn * 128 + (nk & 3) * 2);
                }
                mma16((ks & 1) ? rS_alt : rS0, rQ[ks], kb[ks & 3]);
                if ((ks & 3) == 3) __ppu_sched_bound();
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) rS0[j] += rS_alt[j];
        }

        const int row0 = wm * 16 + r8, row1 = row0 + 8;
        const int colA = wn * 16 + c4 * 2, colB = colA + 8;
        h64_mask_bank<true>(smem, 0, wn, c4, rS0);
        float mx0 = fmaxf(fmaxf(rS0[0], rS0[1]), fmaxf(rS0[4], rS0[5]));
        float mx1 = fmaxf(fmaxf(rS0[2], rS0[3]), fmaxf(rS0[6], rS0[7]));
        if (do_b1) {
            h64_mask_bank<true>(smem, 1, wn, c4, rS1);
            mx0 = fmaxf(mx0, fmaxf(fmaxf(rS1[0], rS1[1]), fmaxf(rS1[4], rS1[5])));
            mx1 = fmaxf(mx1, fmaxf(fmaxf(rS1[2], rS1[3]), fmaxf(rS1[6], rS1[7])));
        }
        mx0 = warp_reduce_max4(mx0);
        mx1 = warp_reduce_max4(mx1);
        if (c4 == 0) { smem.sCrossMax[row0][wn] = mx0; smem.sCrossMax[row1][wn] = mx1; }
        __ppu_barrier_sync(8 + wm, 128, kTsmBarFc);

        const float raw_m0 = cross4_max<BLOCK_M>(smem.sCrossMax, 0, row0);
        const float raw_m1 = cross4_max<BLOCK_M>(smem.sCrossMax, 0, row1);
        const float sc0_l2 = ENABLE_NORM ? smem.sQNorm[row0] : scale_log2;
        const float sc1_l2 = ENABLE_NORM ? smem.sQNorm[row1] : scale_log2;
        const float m0     = __fmul_rn(raw_m0, sc0_l2);
        const float m1     = __fmul_rn(raw_m1, sc1_l2);
        const float nm0    = (m0 == -INFINITY) ? 0.0f : -m0;
        const float nm1    = (m1 == -INFINITY) ? 0.0f : -m1;
        m0_def = m0;
        m1_def = m1;

        float sum0 = 0.0f, sum1 = 0.0f;
        smallq_exp_store_bank<64>(smem, 0, row0, row1, colA, colB, rS0, sc0_l2, sc1_l2, nm0, nm1, sum0, sum1);
        if (do_b1) {
            smallq_exp_store_bank<64>(smem, 1, row0, row1, colA, colB, rS1, sc0_l2, sc1_l2, nm0, nm1, sum0, sum1);
        } else if (has_b1 && wn * 16 < pv_rows1) {
            zero_sp_tile<64>(smem, 1, row0, row1, colA, colB);
        }
        sum0 = warp_reduce_sum4(sum0);
        sum1 = warp_reduce_sum4(sum1);
        if (c4 == 0) { smem.sCrossSum[row0][wn] = sum0; smem.sCrossSum[row1][wn] = sum1; }
        __ppu_barrier_sync(8 + wm, 128, kTsmBarFc);
    } else if constexpr (kSplitK16) {
        const int wn8       = wn;
        const int kv_bank   = wn8 >> 2;
        const int wn4       = wn8 & 3;
        const bool active_n = __ppu_read_firstlane(((kv_bank == 0) ? (wn4 * 16 < rem0) : (has_b1 && wn4 * 16 < rem1)) ? 1 : 0) != 0;

        // Symmetric Split-K=2 QK -> Split-M=2 16-warp parallel softmax (wk2==0 owns rows 0..7, wk2==1 owns rows 8..15).
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (active_n) {
            float rS[8]      = {0, 0, 0, 0, 0, 0, 0, 0};
            float rS_alt[8]  = {0, 0, 0, 0, 0, 0, 0, 0};
            const int sKV_u  = (kv_bank == 0) ? sKV0_u : sKV1_u;
            const int k0_off = (wk2 ? 4 * 512 : 0) + wn4 * 128;
            uint32_t kb[4][4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                ld_K(kb[p], sKV_u + k0_off + p * 2);
            }
            if (wk2) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    ld_A(rQ_pre[12 + p], sQ_u + 7 * (16 * 8) + p * 2);
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int slot = ks & 3;
                mma16((ks & 1) ? rS_alt : rS, rQ_pre[ks], kb[slot]);
                if (ks + 4 < 16) {
                    const int nk = ks + 4;
                    ld_K(kb[slot], sKV_u + k0_off + (nk >> 2) * 512 + (nk & 3) * 2);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) rS[j] += rS_alt[j];

            if (wk2 == 0) {
                *reinterpret_cast<float4*>(smem.sPartS[wn8][0][lane]) = make_float4(rS[2], rS[3], rS[6], rS[7]);
                __ppu_barrier_sync(1 + wn8, 64, kTsmBarFc);
                const float4 p = *reinterpret_cast<const float4*>(smem.sPartS[wn8][1][lane]);
                s0 = rS[0] + p.x; s1 = rS[1] + p.y; s2 = rS[4] + p.z; s3 = rS[5] + p.w;
            } else {
                *reinterpret_cast<float4*>(smem.sPartS[wn8][1][lane]) = make_float4(rS[0], rS[1], rS[4], rS[5]);
                __ppu_barrier_sync(1 + wn8, 64, kTsmBarFc);
                const float4 p = *reinterpret_cast<const float4*>(smem.sPartS[wn8][0][lane]);
                s0 = rS[2] + p.x; s1 = rS[3] + p.y; s2 = rS[6] + p.z; s3 = rS[7] + p.w;
            }
        }

        const int my_row = r8 + (wk2 ? 8 : 0);
        const int colA   = wn4 * 16 + c4 * 2;
        const int colB   = colA + 8;
        float mx = -INFINITY;
        if (active_n) {
            const uint4 bw = *reinterpret_cast<const uint4*>(&smem.sWarpBad[kv_bank][wn4 * 4]);
            const uint32_t anyb = __ppu_read_firstlane((bw.x | bw.y) | (bw.z | bw.w));
            if (__builtin_expect(anyb != 0u, 0)) {
                const uint32_t mA = (c4 < 2) ? bw.x : bw.y;
                const uint32_t mB = (c4 < 2) ? bw.z : bw.w;
                const int sh = (c4 & 1) * 16;
                if ((mA >> sh) & 1u)       s0 = -INFINITY;
                if ((mA >> (sh + 8)) & 1u) s1 = -INFINITY;
                if ((mB >> sh) & 1u)       s2 = -INFINITY;
                if ((mB >> (sh + 8)) & 1u) s3 = -INFINITY;
            }
            mx = warp_reduce_max4(fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        }
        if (c4 == 0) smem.sCrossMax[my_row][wn8] = mx;
        __ppu_barrier_sync(wk2 ? 12 : 9, 256, kTsmBarFc);

        float raw_m = cross4_max<BLOCK_M>(smem.sCrossMax, 0, my_row);
        if (has_b1) raw_m = fmaxf(raw_m, cross4_max<BLOCK_M>(smem.sCrossMax, 4, my_row));
        const float sc_l2 = ENABLE_NORM ? smem.sQNorm[my_row] : scale_log2;
        const float m_val = __fmul_rn(raw_m, sc_l2);
        const float nm    = (m_val == -INFINITY) ? 0.0f : -m_val;
        if (wn8 == 0 && c4 == 0) {
            smem.sRowM[my_row]    = m_val;
            smem.sSinkExp[my_row] = has_sink ? exp2f(smem.sSink[my_row] - m_val) : 0.0f;
        }

        float sum_row = 0.0f;
        if (active_n) {
            const float m_sub = -nm;
            const float p0 = exp2f(__fsub_rn(__fmul_rn(s0, sc_l2), m_sub));
            const float p1 = exp2f(__fsub_rn(__fmul_rn(s1, sc_l2), m_sub));
            const float p2 = exp2f(__fsub_rn(__fmul_rn(s2, sc_l2), m_sub));
            const float p3 = exp2f(__fsub_rn(__fmul_rn(s3, sc_l2), m_sub));
            const __ppu_bfloat162 ba = FLASH_MLA_FLOAT22BF162_RN({p0, p1});
            const __ppu_bfloat162 bb = FLASH_MLA_FLOAT22BF162_RN({p2, p3});
            *reinterpret_cast<uint32_t*>(smem.sP[kv_bank] + swz64_off<16>(my_row, colA)) = *reinterpret_cast<const uint32_t*>(&ba);
            *reinterpret_cast<uint32_t*>(smem.sP[kv_bank] + swz64_off<16>(my_row, colB)) = *reinterpret_cast<const uint32_t*>(&bb);
            sum_row = warp_reduce_sum4((p0 + p1) + (p2 + p3));
        } else if ((kv_bank == 0) ? (wn4 * 16 < pv_rows0) : (has_b1 && wn4 * 16 < pv_rows1)) {
            *reinterpret_cast<uint32_t*>(smem.sP[kv_bank] + swz64_off<16>(my_row, colA)) = 0u;
            *reinterpret_cast<uint32_t*>(smem.sP[kv_bank] + swz64_off<16>(my_row, colB)) = 0u;
        }
        if (c4 == 0) smem.sCrossSum[my_row][wn8] = sum_row;
        // Prime V[k=0..1] of bank 0 for all 16 warps (D=32/warp) before bar 10 (hidden behind softmax).
        {
            const int sV0_c = sKV0_u + __ppu_read_firstlane((warp >> 1) * 512 + (warp & 1) * 4);
            ld_Vt(vb_prime[0], sV0_c + 0);
            ld_Vt(vb_prime[1], sV0_c + 2);
            ld_Vt(vb_prime[2], sV0_c + 128 + 0);
            ld_Vt(vb_prime[3], sV0_c + 128 + 2);
        }
        __ppu_barrier_sync(10, 512, kTsmBarFc);
    } else {
        const int wn8       = wn;
        const int kv_bank   = wn8 >> 2;
        const int wn4       = wn8 & 3;
        const bool active_n = (kv_bank == 0) ? (wn4 * 16 < rem0) : (has_b1 && wn4 * 16 < rem1);

        float rS[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (active_n) {
            const int sKV_u = (kv_bank == 0) ? sKV0_u : sKV1_u;
            float rS_alt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t kb[4][4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                ld_K(kb[p], sKV_u + wn4 * 128 + p * 2);
            }
            #pragma unroll
            for (int ks = 0; ks < 28; ++ks) {
                const int slot = ks & 3;
                mma16((ks & 1) ? rS_alt : rS, rQ_pre[ks], kb[slot]);
                const int nk = ks + 4;
                if (nk >= 28) {
                    ld_A(qa_ring[slot], sQ_u + (nk >> 2) * (BLOCK_M * 8) + q_row_off + (nk & 3) * 2);
                }
                ld_K(kb[slot], sKV_u + (nk >> 2) * 512 + wn4 * 128 + (nk & 3) * 2);
            }
            #pragma unroll
            for (int ks = 28; ks < 32; ++ks) {
                const int slot = ks & 3;
                mma16((ks & 1) ? rS_alt : rS, qa_ring[slot], kb[slot]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) rS[j] += rS_alt[j];
        }

        const int row0 = wm * 16 + r8, row1 = row0 + 8;
        const int colA = wn4 * 16 + c4 * 2, colB = colA + 8;
        float mx0 = -INFINITY, mx1 = -INFINITY;
        if (active_n) {
            h64_mask_bank<true>(smem, kv_bank, wn4, c4, rS);
            mx0 = warp_reduce_max4(fmaxf(fmaxf(rS[0], rS[1]), fmaxf(rS[4], rS[5])));
            mx1 = warp_reduce_max4(fmaxf(fmaxf(rS[2], rS[3]), fmaxf(rS[6], rS[7])));
        }
        if (c4 == 0) { smem.sCrossMax[row0][wn8] = mx0; smem.sCrossMax[row1][wn8] = mx1; }
        __ppu_barrier_sync(8 + wm, 256, kTsmBarFc);

        float raw_m0 = cross4_max<BLOCK_M>(smem.sCrossMax, 0, row0);
        float raw_m1 = cross4_max<BLOCK_M>(smem.sCrossMax, 0, row1);
        if (has_b1) {
            raw_m0 = fmaxf(raw_m0, cross4_max<BLOCK_M>(smem.sCrossMax, 4, row0));
            raw_m1 = fmaxf(raw_m1, cross4_max<BLOCK_M>(smem.sCrossMax, 4, row1));
        }
        const float sc0_l2 = ENABLE_NORM ? smem.sQNorm[row0] : scale_log2;
        const float sc1_l2 = ENABLE_NORM ? smem.sQNorm[row1] : scale_log2;
        const float m0     = __fmul_rn(raw_m0, sc0_l2);
        const float m1     = __fmul_rn(raw_m1, sc1_l2);
        const float nm0    = (m0 == -INFINITY) ? 0.0f : -m0;
        const float nm1    = (m1 == -INFINITY) ? 0.0f : -m1;

        m0_def = m0;
        m1_def = m1;

        float sum0 = 0.0f, sum1 = 0.0f;
        if (active_n) {
            smallq_exp_store_bank<BLOCK_M>(smem, kv_bank, row0, row1, colA, colB, rS, sc0_l2, sc1_l2, nm0, nm1, sum0, sum1);
            sum0 = warp_reduce_sum4(sum0);
            sum1 = warp_reduce_sum4(sum1);
        } else if ((kv_bank == 0) ? (wn4 * 16 < pv_rows0) : (has_b1 && wn4 * 16 < pv_rows1)) {
            zero_sp_tile<BLOCK_M>(smem, kv_bank, row0, row1, colA, colB);
        }
        if (c4 == 0) { smem.sCrossSum[row0][wn8] = sum0; smem.sCrossSum[row1][wn8] = sum1; }
        // Prime V[k=0] of bank 0 before bar 8+wm to hide TSM V-load latency behind the softmax barrier.
        {
            const int sV0_cube = sKV0_u + __ppu_read_firstlane(wn8 * 512);
            #pragma unroll
            for (int n = 0; n < 4; ++n) ld_Vt(vb_prime[n], sV0_cube + n * 2);
        }
        __ppu_barrier_sync(8 + wm, 256, kTsmBarFc);
    }

    const int wm_pv        = wm;
    const int wd_pv        = (BLOCK_M == 16) ? warp : wn;
    const int d_base_pv    = __ppu_read_firstlane(wd_pv * (kD_NTiles * 16));
    const int p_row_off_pv = q_row_off;
    const int row0_pv      = wm_pv * 16 + r8;
    const int row1_pv      = row0_pv + 8;

    float rO[kD_NTiles][8];
    float l0_pv = 0.0f, l1_pv = 0.0f;

    auto compute_l_and_f = [&]() {
        if constexpr (kSplitK16) {
            m0_def = smem.sRowM[row0_pv];
            m1_def = smem.sRowM[row1_pv];
        }
        float l0 = cross4_sum<BLOCK_M>(smem.sCrossSum, 0, row0_pv);
        float l1 = cross4_sum<BLOCK_M>(smem.sCrossSum, 0, row1_pv);
        if constexpr (BLOCK_M < 64) {
            if (has_b1) {
                l0 += cross4_sum<BLOCK_M>(smem.sCrossSum, 4, row0_pv);
                l1 += cross4_sum<BLOCK_M>(smem.sCrossSum, 4, row1_pv);
            }
        }
        l0_pv = l0;
        l1_pv = l1;
        float d0 = l0, d1 = l1;
        if constexpr (kSplitK16) {
            d0 += smem.sSinkExp[row0_pv];
            d1 += smem.sSinkExp[row1_pv];
        } else if (has_sink) {
            d0 += exp2f(smem.sSink[row0_pv] - m0_def);
            d1 += exp2f(smem.sSink[row1_pv] - m1_def);
        }
        const bool m0_nan = ((__float_as_uint(m0_def) & 0x7fffffffu) > 0x7f800000u);
        const bool m1_nan = ((__float_as_uint(m1_def) & 0x7fffffffu) > 0x7f800000u);
        const bool e0     = (m0_def == -INFINITY || l0 == 0.0f || l0 != l0 || m0_nan);
        const bool e1     = (m1_def == -INFINITY || l1 == 0.0f || l1 != l1 || m1_nan);
        f0_reg = e0 ? 0.0f : __fdividef(1.0f, d0);
        f1_reg = e1 ? 0.0f : __fdividef(1.0f, d1);
    };

    if constexpr (BLOCK_M == 64) {
        zero_ro(rO);
        if      (rem0 <= 32) h64_pv_bank<2>(sP0_u, sKV0_u, p_row_off_pv, d_base_pv, rO);
        else if (rem0 <= 48) h64_pv_bank<3>(sP0_u, sKV0_u, p_row_off_pv, d_base_pv, rO);
        else                 h64_pv_bank<4>(sP0_u, sKV0_u, p_row_off_pv, d_base_pv, rO);
        if (has_b1) {
            if      (rem1 <= 16) h64_pv_bank<1>(sP1_u, sKV1_u, p_row_off_pv, d_base_pv, rO);
            else if (rem1 <= 32) h64_pv_bank<2>(sP1_u, sKV1_u, p_row_off_pv, d_base_pv, rO);
            else                 h64_pv_bank<4>(sP1_u, sKV1_u, p_row_off_pv, d_base_pv, rO);
        }
        compute_l_and_f();
    } else if constexpr (kSplitK16) {
        const int d_v_base = __ppu_read_firstlane((wd_pv >> 1) * 512 + (wd_pv & 1) * 4);
        const int sV0_c    = sKV0_u + d_v_base;
        const int sV1_c    = sKV1_u + d_v_base;
        uint32_t pa[2][4];
        ld_A(pa[0], sP0_u);
        ld_A(pa[1], sP0_u + 2);
        zero_ro(rO);

        auto run_pv16 = [&](int sP_u, int sV_c, auto nk_c, auto prime_b1_c, auto pa_primed_c) {
            constexpr int  NK        = decltype(nk_c)::value;
            constexpr bool PRIME_B1  = (decltype(prime_b1_c)::value != 0);
            constexpr bool PA_PRIMED = (decltype(pa_primed_c)::value != 0);
            if constexpr (!PA_PRIMED) {
                ld_A(pa[0], sP_u);
                if constexpr (NK >= 2) ld_A(pa[1], sP_u + 2);
            }
            cute::for_each(cute::make_int_sequence<NK>{}, [&](auto k_c) {
                constexpr int k   = decltype(k_c)::value;
                constexpr int cur = k & 1;
                constexpr int vb0 = cur * 2;
                mma16(rO[0], pa[cur], vb_prime[vb0]);
                mma16(rO[1], pa[cur], vb_prime[vb0 + 1]);
                if constexpr (k + 2 < NK) {
                    ld_A(pa[cur], sP_u + (k + 2) * 2);
                    ld_Vt(vb_prime[vb0],     sV_c + (k + 2) * 128 + 0);
                    ld_Vt(vb_prime[vb0 + 1], sV_c + (k + 2) * 128 + 2);
                } else if constexpr (PRIME_B1) {
                    constexpr int bk = k - (NK - 2);
                    ld_Vt(vb_prime[vb0],     sV1_c + bk * 128 + 0);
                    ld_Vt(vb_prime[vb0 + 1], sV1_c + bk * 128 + 2);
                }
            });
        };
        if (!has_b1) {
            if (rem0 <= 32) run_pv16(sP0_u, sV0_c, Int<2>{}, Int<0>{}, Int<1>{});
            else            run_pv16(sP0_u, sV0_c, Int<4>{}, Int<0>{}, Int<1>{});
        } else {
            run_pv16(sP0_u, sV0_c, Int<4>{}, Int<1>{}, Int<1>{});
            if (rem1 <= 16) run_pv16(sP1_u, sV1_c, Int<1>{}, Int<0>{}, Int<0>{});
            else            run_pv16(sP1_u, sV1_c, Int<4>{}, Int<0>{}, Int<0>{});
        }
        // Straight-line branchless compute_l_and_f (sSinkExp precomputed during softmax -> 0 exp2f, 0 branches).
        compute_l_and_f();
    } else {
        const int d_cube_pv = __ppu_read_firstlane(wd_pv * 512);
        const int sV0_c     = sKV0_u + d_cube_pv;
        const int sV1_c     = sKV1_u + d_cube_pv;
        uint32_t pa[2][4];
        ld_A(pa[0], sP0_u + p_row_off_pv);
        ld_A(pa[1], sP0_u + p_row_off_pv + 2);
        zero_ro(rO);
        compute_l_and_f();

        auto run_pv32 = [&](int sP_u, int sV_c, auto nk_c, auto prime_b1_c, auto pa_primed_c) {
            constexpr int  NK        = decltype(nk_c)::value;
            constexpr bool PRIME_B1  = (decltype(prime_b1_c)::value != 0);
            constexpr bool PA_PRIMED = (decltype(pa_primed_c)::value != 0);
            if constexpr (!PA_PRIMED) {
                ld_A(pa[0], sP_u + p_row_off_pv);
                if constexpr (NK >= 2) ld_A(pa[1], sP_u + p_row_off_pv + 2);
            }
            cute::for_each(cute::make_int_sequence<NK>{}, [&](auto k_c) {
                constexpr int k   = decltype(k_c)::value;
                constexpr int cur = k & 1;
                if constexpr (k >= 1 && k + 1 < NK) ld_A(pa[(k + 1) & 1], sP_u + p_row_off_pv + (k + 1) * 2);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma16(rO[n], pa[cur], vb_prime[n]);
                    if constexpr (k + 1 < NK) {
                        ld_Vt(vb_prime[n], sV_c + ((k + 1) * 16) * 8 + n * 2);
                    } else if constexpr (PRIME_B1) {
                        ld_Vt(vb_prime[n], sV1_c + n * 2);
                    }
                }
            });
        };
        if (!has_b1) {
            if (rem0 <= 32) run_pv32(sP0_u, sV0_c, Int<2>{}, Int<0>{}, Int<1>{});
            else            run_pv32(sP0_u, sV0_c, Int<4>{}, Int<0>{}, Int<1>{});
        } else {
            run_pv32(sP0_u, sV0_c, Int<4>{}, Int<1>{}, Int<1>{});
            if (rem1 <= 16) run_pv32(sP1_u, sV1_c, Int<1>{}, Int<0>{}, Int<0>{});
            else            run_pv32(sP1_u, sV1_c, Int<4>{}, Int<0>{}, Int<0>{});
        }
    }

    float f0 = f0_reg;
    float f1 = f1_reg;

    smallq_apply_orope<kD_Warps, kD_NTiles>(smem.sRope, wd_pv, c4, rO, f0, f1);

    const int g0          = h_grp_base + wm_pv * 2;
    const int tile32_base = __ppu_read_firstlane(d_base_pv >> 5);
    const bool odd        = (c4 & 1) != 0;
    const bool hi2        = (c4 & 2) != 0;

    if constexpr (OUT_FMT == OutputFormat::BF16) {
        const int lane_elem_off = r8 * 32 + c4 * 8;
        InputT* g0_base = reinterpret_cast<InputT*>(params.out_ptr)
                        + int64_t(batch_idx) * (H_Q_STATIC * 512)
                        + int64_t(g0) * 4096 + int64_t(tile32_base) * 256;
        InputT* g1_base = g0_base + 4096;
        #pragma unroll
        for (int t = 0; t < kTile32s; ++t) {
            const int n0 = t * 2, n1 = n0 + 1;
            pack_and_store_bf16_tile32(
                rO[n0][0], rO[n0][1], rO[n0][4], rO[n0][5],
                rO[n1][0], rO[n1][1], rO[n1][4], rO[n1][5],
                f0, odd, hi2, g0_base, lane_elem_off + t * 256);
            pack_and_store_bf16_tile32(
                rO[n0][2], rO[n0][3], rO[n0][6], rO[n0][7],
                rO[n1][2], rO[n1][3], rO[n1][6], rO[n1][7],
                f1, odd, hi2, g1_base, lane_elem_off + t * 256);
        }
    } else if constexpr (PER_TOKEN_SCALE) {
        smallq_epilogue_fp8_ch4k<kD_Warps, kD_NTiles, H_Q_STATIC, true>(
            smem, params, batch_idx, wm_pv, wd_pv, g0, tile32_base, lane, r8, c4, f0, f1, rO);
    } else {
        const int lane_off           = r8 * 32 + c4 * 8;
        const int64_t sf_word_stride = params.stride_out_sf_word;
        const int64_t sf_tile_stride = 2 * sf_word_stride;
        uint8_t* g0_base = params.out_ptr + int64_t(batch_idx) * (H_Q_STATIC * 512)
                         + int64_t(g0) * 4096 + int64_t(tile32_base) * 256;
        uint8_t* g1_base = g0_base + 4096;
        uint32_t* sf_g0 = params.out_sf
                        + int64_t(batch_idx) * params.stride_out_sf_token
                        + int64_t(g0) * params.stride_out_sf_group
                        + int64_t(tile32_base) * sf_tile_stride;
        uint32_t* sf_g1 = sf_g0 + params.stride_out_sf_group;

        #pragma unroll
        for (int t = 0; t < kTile32s; ++t) {
            const int n0 = t * 2, n1 = n0 + 1;
            const int64_t sf_toff = int64_t(t) * sf_tile_stride;
            quant_and_store_fp8_b32_tile32(
                rO[n0][0], rO[n0][1], rO[n0][4], rO[n0][5],
                rO[n1][0], rO[n1][1], rO[n1][4], rO[n1][5],
                f0, odd, hi2, r8, c4, g0_base, lane_off + t * 256,
                sf_g0, sf_word_stride, sf_toff);
            quant_and_store_fp8_b32_tile32(
                rO[n0][2], rO[n0][3], rO[n0][6], rO[n0][7],
                rO[n1][2], rO[n1][3], rO[n1][6], rO[n1][7],
                f1, odd, hi2, r8, c4, g1_base, lane_off + t * 256,
                sf_g1, sf_word_stride, sf_toff);
        }
    }

    // Write lse & max_logits after epilogue stores so logf/GMEM stores never stall the epilogue amax barrier.
    if (wd_pv == 0) {
        if (c4 == 0) smallq_finalize_row<H_Q_STATIC, true>(params, batch_idx, h_offset, row0_pv, l0_pv, m0_def);
    } else if (wd_pv == 1) {
        if (c4 == 0) smallq_finalize_row<H_Q_STATIC, true>(params, batch_idx, h_offset, row1_pv, l1_pv, m1_def);
    }
}

// Single-bank-optimized H64 SWA fast path for 1-wave Q (num_sm/2 < s_q <= num_sm,
// H_Q == 64, HEAD_DIM == 512, !ENABLE_NORM, FP8 channel4096, s_kv <= 64 || topk <= 64).
// Uses single-commit Q+RoPE, late sSink hidden behind DMA, 16-step Q preload behind KV0 DMA,
// 5-deep QK0 (lookahead 4) with active-warp pruning, 8-slot V ring fully primed before softmax
// barrier #4, hoisted pa[0..1] TSM loads hidden behind rO zeroing + l0/l1/f0/f1 + finalize_row,
// 2-way PV (32/64), and a single-branch cold fallback placed out of the hot I-cache footprint
// for adversarial duplicate-index callers (s_kv <= 64, seqlen_k > 64). (0 stack).
__forceinline__ __device__ void smallq_h64_1b_body(const WipcParams& params) {
    constexpr int BLOCK_M   = 64;
    constexpr int NWARPS    = 16;
    constexpr int NTHREADS  = 512;
    constexpr int H_Q       = 64;
    constexpr int kD_Warps  = 4;
    constexpr int kD_NTiles = 8;
    constexpr int kPreQ     = 16;
    constexpr int kQkPrime  = 4;
    constexpr int kQkRing   = kQkPrime + 1;

    extern __shared__ __align__(8192) char smem_raw[];
    auto& smem = *reinterpret_cast<SmallQSmem<BLOCK_M, NWARPS>*>(smem_raw);

    const int tid       = threadIdx.x;
    const int warp      = __ppu_read_firstlane(tid >> 5);
    const int lane      = tid & 31;
    const int r8        = lane >> 2;
    const int c4        = lane & 3;
    const int wm        = __ppu_read_firstlane(warp >> 2);
    const int wn        = __ppu_read_firstlane(warp & 3);
    const int q_row_off = __ppu_read_firstlane(wm * 16 * 8);

    const int batch_idx = __ppu_read_firstlane(blockIdx.x);
    const int sKV0_u = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sKV[0])) >> 4));
    const int sQ_u   = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sQ))     >> 4));
    const int sP0_u  = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sP[0]))  >> 4));

    const float scale_log2 = params.scale_softmax_log2;
    const bool has_sink    = (__ppu_read_firstlane(params.attn_sink_ptr != nullptr ? 1 : 0) != 0);
    const char* kv_base    = static_cast<const char*>(params.k_ptr);
    const int topk_static  = __ppu_read_firstlane(params.topk);

    const InputT* q_src = static_cast<const InputT*>(params.q_ptr) + int64_t(batch_idx) * params.stride_q_s_q;
    const int* idx_row  = params.indices_ptr + int64_t(batch_idx) * params.stride_indices_s_q;
    const int raw_tl    = (params.topk_len_ptr != nullptr) ? __ldg(params.topk_len_ptr + batch_idx) : topk_static;
    const int tok_pos   = __ldg(params.token_positions + batch_idx);

    const int kv_row0   = tid >> 3;
    const int raw_tok0A = (kv_row0 < topk_static) ? __ldg(idx_row + kv_row0) : -1;

    issue_q_and_rope<BLOCK_M, NTHREADS, H_Q, 1>(smem, params, q_src, 0, tok_pos, tid);

    const int seqlen_k = __ppu_read_firstlane(params.s_kv <= 0 ? 0 : max(0, min(topk_static, raw_tl)));
    const bool has_b1  = __ppu_read_firstlane(seqlen_k > 64 ? 1 : 0) != 0;
    const int rem0     = __ppu_read_firstlane(has_b1 ? 64 : seqlen_k);
    const int pv_rows0 = __ppu_read_firstlane((rem0 <= 32) ? 32 : 64);

    const int kv_col8 = tid & 7;
    const int kv_col  = kv_col8 << 3;
    const int kv_swz0 = kv_row0 * 64 + ((kv_col8 ^ (kv_row0 & 7)) << 3);
    h64_issue_kv_u32(smem, kv_base, params.stride_kv_u32, params.s_kv,
                     0, (kv_row0 < seqlen_k) ? raw_tok0A : -1, pv_rows0, kv_row0, kv_col, kv_swz0, warp, lane);

    if (has_sink && tid < BLOCK_M) {
        smem.sSink[tid] = __ldg(params.attn_sink_ptr + tid) * 1.4426950408889634f;
    }

    FLASH_MLA_PIPE_WAIT_PRIOR(1);
    __ppu_barrier_sync(0, NTHREADS, kTsmBarFc);

    apply_q_rope_smem<BLOCK_M, NTHREADS>(smem, tid);

    const int row0         = wm * 16 + r8, row1 = row0 + 8;
    const int colA         = wn * 16 + c4 * 2, colB = colA + 8;
    const int wm_pv        = wm;
    const int wd_pv        = wn;
    const int d_base_pv    = __ppu_read_firstlane(wd_pv * 128);
    const int p_row_off_pv = q_row_off;

    float m0 = -INFINITY, m1 = -INFINITY;
    float f0 = 0.0f, f1 = 0.0f;
    float rO[kD_NTiles][8];

    if (__builtin_expect(!has_b1, 1)) {
        const bool do_b0 = (wn * 16 < rem0);
        uint32_t rQ_pre[kPreQ][4];
        if (do_b0) {
            #pragma unroll
            for (int ks = 0; ks < kPreQ; ++ks) {
                ld_A(rQ_pre[ks], sQ_u + (ks >> 2) * (64 * 8) + q_row_off + (ks & 3) * 2);
            }
        }

        FLASH_MLA_PIPE_WAIT_PRIOR(0);
        __ppu_barrier_sync(0, NTHREADS, kTsmBarFc);

        float rS0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (do_b0) {
            float rS_alt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t qa[kQkRing][4], kb[kQkRing][4];
            #pragma unroll
            for (int ks = 0; ks < kQkPrime; ++ks) {
                ld_K(kb[ks], sKV0_u + (ks >> 2) * 512 + wn * 128 + (ks & 3) * 2);
            }
            #pragma unroll
            for (int ks = 0; ks < kPreQ; ++ks) {
                const int nk = ks + kQkPrime;
                if (nk < 32) {
                    ld_K(kb[nk % kQkRing], sKV0_u + (nk >> 2) * 512 + wn * 128 + (nk & 3) * 2);
                    if (nk >= kPreQ) {
                        ld_A(qa[nk % kQkRing], sQ_u + (nk >> 2) * (64 * 8) + q_row_off + (nk & 3) * 2);
                    }
                }
                mma16((ks & 1) ? rS_alt : rS0, rQ_pre[ks], kb[ks % kQkRing]);
            }
            #pragma unroll
            for (int ks = kPreQ; ks < 32; ++ks) {
                const int nk = ks + kQkPrime;
                if (nk < 32) {
                    ld_A(qa[nk % kQkRing], sQ_u + (nk >> 2) * (64 * 8) + q_row_off + (nk & 3) * 2);
                    ld_K(kb[nk % kQkRing], sKV0_u + (nk >> 2) * 512 + wn * 128 + (nk & 3) * 2);
                }
                mma16((ks & 1) ? rS_alt : rS0, qa[ks % kQkRing], kb[ks % kQkRing]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) rS0[j] += rS_alt[j];
        }

        float mx0 = -INFINITY, mx1 = -INFINITY;
        if (do_b0) {
            h64_mask_bank<true>(smem, 0, wn, c4, rS0);
            mx0 = warp_reduce_max4(fmaxf(fmaxf(rS0[0], rS0[1]), fmaxf(rS0[4], rS0[5])));
            mx1 = warp_reduce_max4(fmaxf(fmaxf(rS0[2], rS0[3]), fmaxf(rS0[6], rS0[7])));
        }
        if (c4 == 0) { smem.sCrossMax[row0][wn] = mx0; smem.sCrossMax[row1][wn] = mx1; }
        __ppu_barrier_sync(8 + wm, 128, kTsmBarFc);

        const float raw_m0 = cross4_max<BLOCK_M>(smem.sCrossMax, 0, row0);
        const float raw_m1 = cross4_max<BLOCK_M>(smem.sCrossMax, 0, row1);
        m0 = __fmul_rn(raw_m0, scale_log2);
        m1 = __fmul_rn(raw_m1, scale_log2);
        const float nm0 = (m0 == -INFINITY) ? 0.0f : -m0;
        const float nm1 = (m1 == -INFINITY) ? 0.0f : -m1;

        float sum0 = 0.0f, sum1 = 0.0f;
        if (do_b0) {
            smallq_exp_store_bank<64>(smem, 0, row0, row1, colA, colB, rS0, scale_log2, scale_log2, nm0, nm1, sum0, sum1);
            sum0 = warp_reduce_sum4(sum0);
            sum1 = warp_reduce_sum4(sum1);
        } else if (wn * 16 < pv_rows0) {
            zero_sp_tile<64>(smem, 0, row0, row1, colA, colB);
        }
        if (c4 == 0) { smem.sCrossSum[row0][wn] = sum0; smem.sCrossSum[row1][wn] = sum1; }

        uint32_t vb[8][4];
        h64_prime_pv_v<8, 8>(sKV0_u, d_base_pv, vb);

        __ppu_barrier_sync(8 + wm, 128, kTsmBarFc);

        // Issue pa[0..1] immediately after bar #4, hiding TSM load latency behind rO zeroing + l0/l1/f0/f1 + finalize_row.
        uint32_t pa[2][4];
        ld_A(pa[0], sP0_u + p_row_off_pv);
        ld_A(pa[1], sP0_u + p_row_off_pv + 2);
        zero_ro(rO);

        const float l0 = cross4_sum<BLOCK_M>(smem.sCrossSum, 0, row0);
        const float l1 = cross4_sum<BLOCK_M>(smem.sCrossSum, 0, row1);
        f0 = smallq_sink_scale<true>(smem.sSink, has_sink, row0, l0, m0);
        f1 = smallq_sink_scale<true>(smem.sSink, has_sink, row1, l1, m1);
        if (c4 == 0) {
            if (wn == 0)      smallq_finalize_row<H_Q, true>(params, batch_idx, 0, row0, l0, m0);
            else if (wn == 1) smallq_finalize_row<H_Q, true>(params, batch_idx, 0, row1, l1, m1);
        }

        if (rem0 <= 32) h64_pv_bank_primed<2>(sP0_u, sKV0_u, p_row_off_pv, d_base_pv, pa, vb, rO);
        else            h64_pv_bank_primed<4>(sP0_u, sKV0_u, p_row_off_pv, d_base_pv, pa, vb, rO);
    } else {
        // Cold fallback: s_kv <= 64 with runtime seqlen_k > 64 (duplicate KV indices).
        const int sKV1_u = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sKV[1])) >> 4));
        const int sP1_u  = __ppu_read_firstlane(int(static_cast<uint32_t>(__cvta_generic_to_shared(smem.sP[1]))  >> 4));
        const int tok1   = (64 + kv_row0 < seqlen_k) ? __ldg(idx_row + 64 + kv_row0) : -1;
        h64_issue_kv_u32<false>(smem, kv_base, params.stride_kv_u32, params.s_kv,
                                1, tok1, 64, kv_row0, kv_col, kv_swz0, warp, lane);
        FLASH_MLA_PIPE_WAIT_PRIOR(0);
        __ppu_barrier_sync(0, NTHREADS, kTsmBarFc);

        float rS0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float rS1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 1
        for (int ks = 0; ks < 32; ++ks) {
            uint32_t qa[4], k0[4], k1[4];
            ld_A(qa, sQ_u + (ks >> 2) * (64 * 8) + q_row_off + (ks & 3) * 2);
            const int koff = (ks >> 2) * 512 + wn * 128 + (ks & 3) * 2;
            ld_K(k0, sKV0_u + koff);
            ld_K(k1, sKV1_u + koff);
            mma16(rS0, qa, k0);
            mma16(rS1, qa, k1);
        }
        h64_mask_bank<false>(smem, 0, wn, c4, rS0);
        h64_mask_bank<false>(smem, 1, wn, c4, rS1);
        const float mx0 = warp_reduce_max4(fmaxf(fmaxf(fmaxf(rS0[0], rS0[1]), fmaxf(rS0[4], rS0[5])),
                                                 fmaxf(fmaxf(rS1[0], rS1[1]), fmaxf(rS1[4], rS1[5]))));
        const float mx1 = warp_reduce_max4(fmaxf(fmaxf(fmaxf(rS0[2], rS0[3]), fmaxf(rS0[6], rS0[7])),
                                                 fmaxf(fmaxf(rS1[2], rS1[3]), fmaxf(rS1[6], rS1[7]))));
        if (c4 == 0) { smem.sCrossMax[row0][wn] = mx0; smem.sCrossMax[row1][wn] = mx1; }
        __ppu_barrier_sync(8 + wm, 128, kTsmBarFc);

        const float raw_m0 = cross4_max<BLOCK_M>(smem.sCrossMax, 0, row0);
        const float raw_m1 = cross4_max<BLOCK_M>(smem.sCrossMax, 0, row1);
        m0 = __fmul_rn(raw_m0, scale_log2);
        m1 = __fmul_rn(raw_m1, scale_log2);
        const float nm0 = (m0 == -INFINITY) ? 0.0f : -m0;
        const float nm1 = (m1 == -INFINITY) ? 0.0f : -m1;

        float sum0 = 0.0f, sum1 = 0.0f;
        smallq_exp_store_bank<64>(smem, 0, row0, row1, colA, colB, rS0, scale_log2, scale_log2, nm0, nm1, sum0, sum1);
        smallq_exp_store_bank<64>(smem, 1, row0, row1, colA, colB, rS1, scale_log2, scale_log2, nm0, nm1, sum0, sum1);
        sum0 = warp_reduce_sum4(sum0);
        sum1 = warp_reduce_sum4(sum1);
        if (c4 == 0) { smem.sCrossSum[row0][wn] = sum0; smem.sCrossSum[row1][wn] = sum1; }

        zero_ro(rO);
        __ppu_barrier_sync(8 + wm, 128, kTsmBarFc);

        const float l0 = cross4_sum<BLOCK_M>(smem.sCrossSum, 0, row0);
        const float l1 = cross4_sum<BLOCK_M>(smem.sCrossSum, 0, row1);
        f0 = smallq_sink_scale<true>(smem.sSink, has_sink, row0, l0, m0);
        f1 = smallq_sink_scale<true>(smem.sSink, has_sink, row1, l1, m1);
        if (c4 == 0) {
            if (wn == 0)      smallq_finalize_row<H_Q, true>(params, batch_idx, 0, row0, l0, m0);
            else if (wn == 1) smallq_finalize_row<H_Q, true>(params, batch_idx, 0, row1, l1, m1);
        }

        #pragma unroll 1
        for (int b = 0; b < 2; ++b) {
            const int sPb = (b == 0) ? sP0_u : sP1_u;
            const int sVb = (b == 0) ? sKV0_u : sKV1_u;
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                uint32_t pa[4];
                ld_A(pa, sPb + p_row_off_pv + k * 2);
                #pragma unroll
                for (int n = 0; n < kD_NTiles; ++n) {
                    const int nd = d_base_pv + n * 16;
                    uint32_t v1[4];
                    ld_Vt(v1, sVb + (nd >> 6) * 512 + (k * 16) * 8 + ((nd & 63) >> 3));
                    mma16(rO[n], pa, v1);
                }
            }
        }
    }

    smallq_apply_orope<kD_Warps, kD_NTiles>(smem.sRope, wd_pv, c4, rO, f0, f1);
    smallq_epilogue_fp8_ch4k<kD_Warps, kD_NTiles, H_Q, true>(
        smem, params, batch_idx, wm_pv, wd_pv, wm_pv * 2, __ppu_read_firstlane(d_base_pv >> 5),
        lane, r8, c4, f0, f1, rO);
}

#endif // ACOMPUTE_VERSION >= 10500

template <int BLOCK_M, int NWARPS, bool ENABLE_NORM, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE>
__global__ void __launch_bounds__(NWARPS * 32, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_smallq_kernel(
    __grid_constant__ const WipcParams params) {
#if ACOMPUTE_VERSION >= 10500
    smallq_prefill_body<BLOCK_M, NWARPS, ENABLE_NORM, OUT_FMT, PER_TOKEN_SCALE, 64>(params);
#endif
}

// Templated on H_Q_STATIC so non-H64 translation units (H128 / sparse) do not instantiate it.
template <int H_Q_STATIC = 64>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_smallq_1b_kernel(
    __grid_constant__ const WipcParams params) {
    static_assert(H_Q_STATIC == 64);
#if ACOMPUTE_VERSION >= 10500
    smallq_h64_1b_body(params);
#endif
}

template <bool ENABLE_NORM, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE>
inline void launch_fused_prefill_smallq(const FusedParams& p, int device, int num_sm) {
    const WipcParams wp = make_wipc_fused_params(p);
    if (p.s_q * 4 <= num_sm) {
        launch_wipc_kernel<&fused_norm_rope_attn_rope_cast_prefill_smallq_kernel<
            16, 16, ENABLE_NORM, OUT_FMT, PER_TOKEN_SCALE>>(
            p.s_q * 4, 512, sizeof(SmallQSmem<16, 16>), device, p.stream, wp);
    } else if (p.s_q * 2 <= num_sm) {
        launch_wipc_kernel<&fused_norm_rope_attn_rope_cast_prefill_smallq_kernel<
            32, 16, ENABLE_NORM, OUT_FMT, PER_TOKEN_SCALE>>(
            p.s_q * 2, 512, sizeof(SmallQSmem<32, 16>), device, p.stream, wp);
    } else {
        if constexpr (!ENABLE_NORM && OUT_FMT == OutputFormat::FP8 && PER_TOKEN_SCALE) {
            if ((p.s_kv <= 64 || p.topk <= 64) && !wipc_kv_needs_i64<512>(p.s_kv, p.stride_kv_s_kv)) {
                launch_wipc_kernel<&fused_norm_rope_attn_rope_cast_prefill_smallq_1b_kernel<64>>(
                    p.s_q, 512, sizeof(SmallQSmem<64, 16>), device, p.stream, wp);
                return;
            }
        }
        launch_wipc_kernel<&fused_norm_rope_attn_rope_cast_prefill_smallq_kernel<
            64, 16, ENABLE_NORM, OUT_FMT, PER_TOKEN_SCALE>>(
            p.s_q, 512, sizeof(SmallQSmem<64, 16>), device, p.stream, wp);
    }
}

} // namespace smallq_detail

#if ACOMPUTE_VERSION >= 10500

// On long SWA inputs, keep bank 2 for Q and alternate banks 0/1
// for KV. After WG0 has copied Q into registers, it can fetch the next Q
// while both workgroups finish the current row. Stripe rows across the grid
// to distribute short and long causal windows over all CUs.
__forceinline__ __device__ void wipc_swa_ctg_body(const WipcParams& params, bool prefetch_q) {
    constexpr int HEAD_DIM = 512;
    constexpr bool FUSED = true;
    constexpr bool ENABLE_NORM = false;
    constexpr OutputFormat OUT_FMT = OutputFormat::FP8;
    constexpr bool PER_TOKEN_SCALE = true;
    constexpr int H_Q_STATIC = 64;
    constexpr bool KV_I64 = false;

    using SmemPlan = WipcSmemPlan<HEAD_DIM, FUSED, ENABLE_NORM, PER_TOKEN_SCALE, H_Q_STATIC>;
    constexpr uint32_t kBankStride = SmemPlan::kBankStride;
    constexpr uint32_t kSPBase     = SmemPlan::kSPBase;
    constexpr int kNumKTiles       = 8;

    extern __shared__ char smem_raw[];
    auto& smem = *reinterpret_cast<SmemPlan*>(smem_raw);

    const int tidx   = threadIdx.x;
    const int wg_id  = __ppu_read_firstlane(tidx >> 8);
    const int tid_wg = tidx & 255;
    const int bid    = __ppu_read_firstlane(blockIdx.x);
    const int ncta   = __ppu_read_firstlane(gridDim.x);
    const int s_q_u  = __ppu_read_firstlane(params.s_q);

    const int q_div = __ppu_read_firstlane(s_q_u / ncta);
    const int q_rem = __ppu_read_firstlane(s_q_u - q_div * ncta);
    const int total_iters = __ppu_read_firstlane(q_div + (bid < q_rem ? 1 : 0));
    if (total_iters <= 0) return;

    const float scale_log2 = params.scale_softmax_log2;
    const uint32_t k_dst_lane = flashmla::dsa::hs64::hs64_pair_k_dst<0, 0>(0u, tid_wg);

    // Short grids keep adjacent queries on one CTA to improve KV locality.
    const int q_step = prefetch_q ? ncta : 1;
    const int b0_init = prefetch_q ? bid : __ppu_read_firstlane(bid * q_div + min(bid, q_rem));
    const int sk0_init  = load_seqlen_k(params, b0_init);
    const int nb0_init  = __ppu_read_firstlane((sk0_init + 63) >> 6);
    const bool fast_kv1 = !prefetch_q && nb0_init > 1;

    // Only WG0 reads smem.sSink (after intra-WG bar 6), so startup barrier 12 is unnecessary.
    if (params.attn_sink_ptr != nullptr && tidx < 64) {
        smem.sSink[tidx] = __ldg(params.attn_sink_ptr + tidx);
    }

    if (__builtin_expect(wg_id == 0, 1)) {
        TiledMmaQK mma_qk;
        auto thr_qk = mma_qk.get_slice(tid_wg);
        Tensor sQ_proto = make_tensor(make_smem_ptr(smem.bank.data()), SmemLayoutQ_T<HEAD_DIM>{});
        auto q_tile_shape = local_tile(sQ_proto, Shape<_64, _64>{}, Coord<_0, _0>{});
        using FragQ = decltype(thr_qk.partition_fragment_A(q_tile_shape));
        FragQ rQ[kNumKTiles];
        cute::for_each(cute::make_int_sequence<kNumKTiles>{}, [&](auto ti) {
            rQ[decltype(ti)::value] = thr_qk.partition_fragment_A(q_tile_shape);
        });
        Tensor rP = partition_fragment_C(mma_qk, Shape<_64, _64>{});

        int base_stage = 0;
        uint32_t bank_in_use = 0;
        int q_ring_iter = 0;

        auto acquire_bank = [&](int s) {
            const int su = __ppu_read_firstlane(s);
            if (bank_in_use & (1u << su)) {
                __ppu_barrier_sync(3 + su, 512, kConsBarFc);
                bank_in_use &= ~(1u << su);
            }
        };

        bool q_primed = false;
        int carried_sk  = sk0_init;
        int carried_pos = __ppu_read_firstlane(__ldg(params.token_positions + b0_init));

        #pragma unroll 1
        #pragma clang loop licm(disable)
        for (int it = 0; it < total_iters; ++it) {
            const int batch_idx = __ppu_read_firstlane(b0_init + it * q_step);
            const bool has_next = __ppu_read_firstlane(it + 1 < total_iters);
            const int next_b    = has_next ? __ppu_read_firstlane(batch_idx + q_step) : 0;

            const int seqlen_k    = carried_sk;
            const int cur_tok_pos = carried_pos;
            const int num_blocks  = __ppu_read_firstlane((seqlen_k + 63) >> 6);
            if (__builtin_expect(num_blocks == 0, 0)) {
                if (has_next) {
                    carried_sk  = load_seqlen_k(params, next_b);
                    carried_pos = __ppu_read_firstlane(__ldg(params.token_positions + next_b));
                }
                continue;
            }

            const int* idx_row = params.indices_ptr + int64_t(batch_idx) * params.stride_indices_s_q;
            const int q_ring = __ppu_read_firstlane(q_ring_iter & 3);
            const int b0 = __ppu_read_firstlane(base_stage);
            const int b1 = prefetch_q ? b0 ^ 1 : adv_stage(b0, 1);
            const uint32_t b0_off = __ppu_read_firstlane(b0 * kBankStride);
            const uint32_t b1_off = __ppu_read_firstlane(b1 * kBankStride);

            const bool use_wg1_kv1 = (it == 0 && fast_kv1);
            const uint32_t q_off = prefetch_q ? 2 * kBankStride
                : (use_wg1_kv1 ? __ppu_read_firstlane(adv_stage(b0, 2) * kBankStride) : b1_off);
            auto issue_q = [&](int row, int pos, int ring) {
                issue_load_q_part_fast<512, true, H_Q_STATIC, true>(
                    params, row, 0, pos, ring, q_off, smem, tid_wg);
                FLASH_MLA_PIPE_COMMIT();
                issue_load_q_part_fast<512, true, H_Q_STATIC, false>(
                    params, row, 0, pos, ring, q_off, smem, tid_wg);
                FLASH_MLA_PIPE_COMMIT();
            };

            int pre_idx0[2] = {-1, -1}, pre_idx1[2] = {-1, -1};
            prefetch_idx_row(idx_row, 0, seqlen_k, tid_wg, pre_idx0);
            if (prefetch_q) {
                if (!q_primed) issue_q(batch_idx, cur_tok_pos, q_ring);
                acquire_bank(b0);
                issue_kv_from_idx<HEAD_DIM, KV_I64, 1>(params, k_dst_lane, 0u, b0_off,
                    smem.sValid[b0], &smem.sHasInvalid[b0], tid_wg, pre_idx0);
            } else {
                if (!use_wg1_kv1) acquire_bank(b1);
                issue_load_q_part_fast<512, true, H_Q_STATIC, true>(
                    params, batch_idx, 0, cur_tok_pos, q_ring, q_off, smem, tid_wg);
                FLASH_MLA_PIPE_COMMIT();
                acquire_bank(b0);
                issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, 0u, b0_off,
                    smem.sValid[b0], &smem.sHasInvalid[b0], tid_wg, pre_idx0);
                issue_load_q_part_fast<512, true, H_Q_STATIC, false>(
                    params, batch_idx, 0, cur_tok_pos, q_ring, q_off, smem, tid_wg);
                FLASH_MLA_PIPE_COMMIT();
            }
            if (has_next) {
                carried_sk  = load_seqlen_k(params, next_b);
                carried_pos = __ppu_read_firstlane(__ldg(params.token_positions + next_b));
            }
            if (!use_wg1_kv1 && num_blocks > 1) prefetch_idx_row(idx_row, 1, seqlen_k, tid_wg, pre_idx1);

            // Q's RoPE group precedes the rest of Q and the first KV panel,
            // even when it was issued by the preceding iteration.
            FLASH_MLA_PIPE_WAIT_PRIOR(2);
            wg0_finish_q_to_regs<ENABLE_NORM>(q_off, q_ring, smem, rQ, tid_wg);

            if (!use_wg1_kv1 && num_blocks > 1) {
                if (prefetch_q) {
                    acquire_bank(b1);
                    issue_kv_from_idx<HEAD_DIM, KV_I64, 1>(params, k_dst_lane, 0u, b1_off,
                        smem.sValid[b1], &smem.sHasInvalid[b1], tid_wg, pre_idx1);
                } else {
                    issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, 0u, b1_off,
                        smem.sValid[b1], &smem.sHasInvalid[b1], tid_wg, pre_idx1);
                }
            }

            q_primed = prefetch_q && has_next && carried_sk > 0;
            if (q_primed) issue_q(next_b, carried_pos, (q_ring_iter + 1) & 3);

            float rM[2] = {-INFINITY, -INFINITY};
            float rM_true[2] = {-INFINITY, -INFINITY};
            float rL[2] = {0.0f, 0.0f};
            uint32_t exact_mode = 1u;
            int stage = b0;

            #pragma unroll 1
            for (int t = 0; t < num_blocks; ++t) {
                const int s = __ppu_read_firstlane(stage);
                const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                if (t == 1) {
                    if (use_wg1_kv1) {
                        __ppu_barrier_sync(4, 512, kConsBarFc);
                    } else {
                        // Leave both groups of the next Q in flight.
                        if (q_primed) FLASH_MLA_PIPE_WAIT_PRIOR(2);
                        else FLASH_MLA_PIPE_WAIT_PRIOR(0);
                        __ppu_barrier_sync(6, 256, kTsmBarFc);
                    }
                }
                cute::clear(rP);
                wg0_qk_full_regQ<HEAD_DIM>(rQ, s_off, rP, tid_wg);
                if (t >= 1) {
                    if (prefetch_q) __ppu_barrier_arrive(13, 512, kTsmBarFc);
                    else __ppu_barrier_sync(13, 512, kTsmBarFc);
                }

                const uint64_t bad_mask = smem.sHasInvalid[s];
                wg0_online_softmax_lazy8_fast<kSPBase, ENABLE_NORM>(
                    rP, smem.sValid[s], bad_mask, smem, s, scale_log2, tid_wg,
                    rM, rM_true, rL, exact_mode, scale_log2, scale_log2);
                stage = prefetch_q ? s ^ 1 : adv_stage(s, 1);
            }
            const int last_s = prefetch_q ? stage ^ 1 : adv_stage(stage, 2);
            wg0_finalize_stats_direct<H_Q_STATIC>(params, batch_idx, 0, q_ring, smem, tid_wg, rM, rM_true, rL);
            __ppu_barrier_arrive(last_s, 512, kTsmBarFc);
            bank_in_use |= (1u << last_s);
            if (num_blocks >= 2) bank_in_use |= 1u << (prefetch_q ? stage : adv_stage(stage, 1));
            base_stage = stage;
            q_ring_iter = __ppu_read_firstlane(q_ring_iter + 1);
        }
    } else {
        if (fast_kv1) {
            const int* idx0 = params.indices_ptr + int64_t(b0_init) * params.stride_indices_s_q;
            wg1_preload_kv1<HEAD_DIM, KV_I64, kBankStride>(params, idx0, sk0_init, k_dst_lane, smem, tid_wg);
        }

        TiledMmaPV mma_pv;
        Tensor rO_lo = partition_fragment_C(mma_pv, Shape<_64, _256>{});
        Tensor rO_hi = partition_fragment_C(mma_pv, Shape<_64, _256>{});
        int base_stage = 0, q_ring_iter = 0;

        #pragma unroll 1
        #pragma clang loop licm(disable)
        for (int it = 0; it < total_iters; ++it) {
            const int batch_idx  = __ppu_read_firstlane(b0_init + it * q_step);
            const int seqlen_k   = (it == 0) ? sk0_init : load_seqlen_k(params, batch_idx);
            const int num_blocks = __ppu_read_firstlane((seqlen_k + 63) >> 6);
            if (__builtin_expect(num_blocks == 0, 0)) {
                write_empty_row<FUSED, OUT_FMT, PER_TOKEN_SCALE, H_Q_STATIC>(params, batch_idx, 0, tid_wg);
                continue;
            }
            const int q_ring = __ppu_read_firstlane(q_ring_iter & 3);
            cute::fill(rO_lo, 0.0f);
            cute::fill(rO_hi, 0.0f);

            int stage = __ppu_read_firstlane(base_stage), b_last = stage;
            {
                const int s = stage;
                const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                if (num_blocks == 1) __ppu_barrier_sync(s, 512, kConsBarFc);
                else                 __ppu_barrier_sync(13, 512, kConsBarFc);
                wg1_pv_full_512<false, false>(p_off, s_off, smem.sScale[s], 0u, rO_lo, rO_hi, tid_wg);
                if (num_blocks > 1) __ppu_barrier_arrive(3 + s, 512, kTsmBarFc);
                b_last = s; stage = prefetch_q ? s ^ 1 : adv_stage(s, 1);
            }
            if (num_blocks > 1) {
                const int s = __ppu_read_firstlane(stage);
                const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                __ppu_barrier_sync(s, 512, kConsBarFc);
                const uint32_t need_sc = smem.sNeedScale[s];
                wg1_pv_full_512<true, false>(p_off, s_off, smem.sScale[s], need_sc, rO_lo, rO_hi, tid_wg);
                b_last = s; stage = prefetch_q ? s ^ 1 : adv_stage(s, 1);
            }
            __ppu_barrier_arrive(__ppu_read_firstlane(3 + b_last), 512, kTsmBarFc);
            wg1_epilogue_reg_direct_ch4k<true, H_Q_STATIC>(
                rO_lo, rO_hi, q_ring, smem, params, batch_idx, 0, tid_wg);
            base_stage = stage;
            q_ring_iter = __ppu_read_firstlane(q_ring_iter + 1);
        }
    }
}

// Single-wave WIPC fast path for small-Q CSA (1 <= s_q <= num_sm, topk > 128,
// H_Q == 64, HEAD_DIM == 512, !ENABLE_NORM, FP8 channel4096, !KV_I64).
// WG0 loads Q into b2 + KV0 into b0 while WG1 simultaneously loads KV1 into b1 at t=0,
// then WG0 issues KV2 into b2 before QK0 — eliminating startup barrier 12 and hiding
// 100% of KV1 + KV2 DMA behind startup & QK0 (~28.2 KiB < 32 KiB, 0 stack spills).
__forceinline__ __device__ void wipc_singleq_body(const WipcParams& params) {
    constexpr int HEAD_DIM = 512;
    constexpr bool FUSED = true;
    constexpr bool ENABLE_NORM = false;
    constexpr OutputFormat OUT_FMT = OutputFormat::FP8;
    constexpr bool PER_TOKEN_SCALE = true;
    constexpr int H_Q_STATIC = 64;
    constexpr bool KV_I64 = false;

    using SmemPlan = WipcSmemPlan<HEAD_DIM, FUSED, ENABLE_NORM, PER_TOKEN_SCALE, H_Q_STATIC>;
    constexpr uint32_t kBankStride = SmemPlan::kBankStride;
    constexpr uint32_t kSPBase     = SmemPlan::kSPBase;
    constexpr int kNumKTiles       = 8;

    extern __shared__ char smem_raw[];
    auto& smem = *reinterpret_cast<SmemPlan*>(smem_raw);

    const int tidx      = threadIdx.x;
    const int wg_id     = __ppu_read_firstlane(tidx >> 8);
    const int tid_wg    = tidx & 255;
    const int batch_idx = __ppu_read_firstlane(blockIdx.x);
    const float scale_log2 = params.scale_softmax_log2;
    const uint32_t k_dst_lane = flashmla::dsa::hs64::hs64_pair_k_dst<0, 0>(0u, tid_wg);

    const int seqlen_k   = load_seqlen_k(params, batch_idx);
    const int num_blocks = __ppu_read_firstlane((seqlen_k + 63) >> 6);
    if (__builtin_expect(num_blocks == 0, 0)) {
        if (wg_id == 1) write_empty_row<FUSED, OUT_FMT, PER_TOKEN_SCALE, H_Q_STATIC>(params, batch_idx, 0, tid_wg);
        return;
    }
    const int* idx_row = params.indices_ptr + int64_t(batch_idx) * params.stride_indices_s_q;

    // Only WG0 reads smem.sSink (after intra-WG bar 6), so startup barrier 12 is unnecessary.
    if (params.attn_sink_ptr != nullptr && tidx < 64) {
        smem.sSink[tidx] = __ldg(params.attn_sink_ptr + tidx);
    }

    if (__builtin_expect(wg_id == 0, 1)) {
        TiledMmaQK mma_qk;
        auto thr_qk = mma_qk.get_slice(tid_wg);
        Tensor sQ_proto = make_tensor(make_smem_ptr(smem.bank.data()), SmemLayoutQ_T<HEAD_DIM>{});
        auto q_tile_shape = local_tile(sQ_proto, Shape<_64, _64>{}, Coord<_0, _0>{});
        using FragQ = decltype(thr_qk.partition_fragment_A(q_tile_shape));
        FragQ rQ[kNumKTiles];
        cute::for_each(cute::make_int_sequence<kNumKTiles>{}, [&](auto ti) {
            rQ[decltype(ti)::value] = thr_qk.partition_fragment_A(q_tile_shape);
        });
        Tensor rP = partition_fragment_C(mma_qk, Shape<_64, _64>{});

        const int tok_pos = __ppu_read_firstlane(__ldg(params.token_positions + batch_idx));
        int pre_idx0[2] = {-1, -1}, pre_idx2[2] = {-1, -1};
        prefetch_idx_row(idx_row, 0, seqlen_k, tid_wg, pre_idx0);

        constexpr uint32_t b0_off = 0u;
        constexpr uint32_t b2_off = 2u * kBankStride;

        issue_load_q_part_fast<512, true, H_Q_STATIC, true>(params, batch_idx, 0, tok_pos, 0, b2_off, smem, tid_wg);
        FLASH_MLA_PIPE_COMMIT();
        issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, 0u, b0_off,
            smem.sValid[0], &smem.sHasInvalid[0], tid_wg, pre_idx0);
        issue_load_q_part_fast<512, true, H_Q_STATIC, false>(params, batch_idx, 0, tok_pos, 0, b2_off, smem, tid_wg);
        FLASH_MLA_PIPE_COMMIT();

        if (num_blocks > 2) prefetch_idx_row(idx_row, 2, seqlen_k, tid_wg, pre_idx2);

        FLASH_MLA_PIPE_WAIT_PRIOR(2);
        wg0_finish_q_to_regs<ENABLE_NORM>(b2_off, 0, smem, rQ, tid_wg);

        if (num_blocks > 2) {
            issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, 0u, b2_off,
                smem.sValid[2], &smem.sHasInvalid[2], tid_wg, pre_idx2);
        }

        float rM[2] = {-INFINITY, -INFINITY};
        float rM_true[2] = {-INFINITY, -INFINITY};
        float rL[2] = {0.0f, 0.0f};
        uint32_t exact_mode = 1u;
        int stage = 0;

        #pragma unroll 1
        for (int t = 0; t < num_blocks; ++t) {
            const int s = __ppu_read_firstlane(stage);
            const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
            if (t == 1) {
                __ppu_barrier_sync(4, 512, kConsBarFc);
            } else if (t == 2) {
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                __ppu_barrier_sync(6, 256, kTsmBarFc);
            } else if (t >= 3) {
                __ppu_barrier_sync(3 + s, 512, kConsBarFc);
            }

            cute::clear(rP);
            wg0_qk_full_regQ<HEAD_DIM>(rQ, s_off, rP, tid_wg);
            if (t >= 1) __ppu_barrier_sync(13, 512, kTsmBarFc);

            const uint64_t bad_mask = smem.sHasInvalid[s];
            wg0_online_softmax_lazy8_fast<kSPBase, ENABLE_NORM>(
                rP, smem.sValid[s], bad_mask, smem, s, scale_log2, tid_wg,
                rM, rM_true, rL, exact_mode, scale_log2, scale_log2);
            stage = adv_stage(s, 1);
        }
        const int last_s = adv_stage(stage, 2);
        wg0_finalize_stats_direct<H_Q_STATIC>(params, batch_idx, 0, 0, smem, tid_wg, rM, rM_true, rL);
        __ppu_barrier_arrive(last_s, 512, kTsmBarFc);
    } else {
        if (num_blocks > 1) {
            wg1_preload_kv1<HEAD_DIM, KV_I64, kBankStride>(params, idx_row, seqlen_k, k_dst_lane, smem, tid_wg);
        }

        TiledMmaPV mma_pv;
        Tensor rO_lo = partition_fragment_C(mma_pv, Shape<_64, _256>{});
        Tensor rO_hi = partition_fragment_C(mma_pv, Shape<_64, _256>{});
        cute::fill(rO_lo, 0.0f);
        cute::fill(rO_hi, 0.0f);

        int stage = 0;
        bool has_inflight = false;
        int inflight_s = 0;
        int pre_kv[2] = {-1, -1};

        {
            const uint32_t s_off = 0u;
            const uint32_t p_off = kSPBase;
            if (num_blocks > 3) prefetch_idx_row(idx_row, 3, seqlen_k, tid_wg, pre_kv);
            if (num_blocks == 1) __ppu_barrier_sync(0, 512, kConsBarFc);
            else                 __ppu_barrier_sync(13, 512, kConsBarFc);
            wg1_pv_full_512<false, false>(p_off, s_off, smem.sScale[0], 0u, rO_lo, rO_hi, tid_wg);
            if (num_blocks > 3) {
                __ppu_barrier_sync(7, 256, kConsBarFc);
                issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, 0u, s_off,
                    smem.sValid[0], &smem.sHasInvalid[0], tid_wg, pre_kv);
                has_inflight = true; inflight_s = 0;
            }
            stage = 1;
        }
        #pragma unroll 1
        #pragma clang loop licm(disable)
        for (int t = 1; t < num_blocks; ++t) {
            const int s = __ppu_read_firstlane(stage);
            const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
            const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
            const bool do_pref_cur = (t + 3 < num_blocks);
            if (do_pref_cur) prefetch_idx_row(idx_row, t + 3, seqlen_k, tid_wg, pre_kv);
            if (t + 1 == num_blocks) __ppu_barrier_sync(s, 512, kConsBarFc);
            else                     __ppu_barrier_sync(13, 512, kConsBarFc);
            const uint32_t need_sc = smem.sNeedScale[s];
            wg1_pv_full_512<true, false>(p_off, s_off, smem.sScale[s], need_sc, rO_lo, rO_hi, tid_wg);
            if (has_inflight) {
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                __ppu_barrier_arrive(__ppu_read_firstlane(3 + inflight_s), 512, kTsmBarFc);
                has_inflight = false;
            }
            if (do_pref_cur) {
                __ppu_barrier_sync(7, 256, kConsBarFc);
                issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, 0u, s_off,
                    smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                has_inflight = true; inflight_s = s;
            }
            stage = adv_stage(s, 1);
        }
        wg1_epilogue_reg_direct_ch4k<true, H_Q_STATIC>(
            rO_lo, rO_hi, 0, smem, params, batch_idx, 0, tid_wg);
    }
}

#endif // ACOMPUTE_VERSION >= 10500

// Templated on H_Q_STATIC so non-H64 translation units (H128 / sparse) do not instantiate them.
template <int H_Q_STATIC = 64>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_wipc_swa_ctg_kernel(
    __grid_constant__ const WipcParams params) {
    static_assert(H_Q_STATIC == 64);
#if ACOMPUTE_VERSION >= 10500
    // Pass constants so each schedule keeps its own copy and barrier order.
    if (params.s_q <= 175) return wipc_swa_ctg_body(params, false);
    wipc_swa_ctg_body(params, true);
#endif
}

template <int H_Q_STATIC = 64>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_wipc_singleq_kernel(
    __grid_constant__ const WipcParams params) {
    static_assert(H_Q_STATIC == 64);
#if ACOMPUTE_VERSION >= 10500
    wipc_singleq_body(params);
#endif
}

// Keep the schedule branches in the kernel entry. An extra device call
// changes register allocation in the hot loops, including unrelated D512
// kernels. Only narrow D576 H64 samples indices to select a schedule.
#define FLASH_MLA_WIPC_DISPATCH(P, D, FUSED, NORM, FMT, SCALE, H, WIDE)                                 \
    if constexpr (D == 576 && H == 64 && !WIDE) {                                                       \
        if (P.s_q == int(gridDim.x)) {                                                                  \
            return wipc_prefill_body<D, FUSED, NORM, FMT, SCALE, H, WIDE, WipcSchedule::SingleWave>(P); \
        }                                                                                               \
        if (P.topk > 0 && P.topk <= 1024 && P.s_kv > 0) {                                               \
            return wipc_prefill_body<D, FUSED, NORM, FMT, SCALE, H, WIDE, WipcSchedule::Short>(P);      \
        }                                                                                               \
        if (prefer_peeled_h64(P)) {                                                                     \
            return wipc_prefill_body<D, FUSED, NORM, FMT, SCALE, H, WIDE, WipcSchedule::Peeled>(P);     \
        }                                                                                               \
    }                                                                                                   \
    wipc_prefill_body<D, FUSED, NORM, FMT, SCALE, H, WIDE>(P)

template<int HEAD_DIM, int H_Q_STATIC, bool KV_I64 = false>
__global__ void __launch_bounds__(512, 1, 1)
flash_sparse_prefill_fwd_kernel(__grid_constant__ const WipcParams params) {
#if ACOMPUTE_VERSION >= 10500
    if constexpr (HEAD_DIM == 512 && (H_Q_STATIC == 64 || H_Q_STATIC == 128)) {
        // Select the Q layout and scale format once per CTA, outside the
        // persistent loop. Only ordinary BF16 prefill omits positions.
        if (params.token_positions != nullptr) {
            if (!params.per_token_scale) {
                return wipc_prefill_body<512, true, false, OutputFormat::FP8, false, H_Q_STATIC, KV_I64>(params);
            }
            return wipc_prefill_body<512, true, false, OutputFormat::FP8, true, H_Q_STATIC, KV_I64>(params);
        }
    }
    if constexpr (is_v32_partial_head_count(H_Q_STATIC)) {
        // Only the QK schedule is rounded to 64. Global tensors keep logical strides.
        static_assert(HEAD_DIM == 576 && !KV_I64);
        constexpr int scheduled_heads = (H_Q_STATIC + 63) / 64 * 64;
        wipc_prefill_body<576, false, false, OutputFormat::BF16, false,
                          scheduled_heads, false, WipcSchedule::Peeled, H_Q_STATIC>(params);
    } else {
        FLASH_MLA_WIPC_DISPATCH(params, HEAD_DIM, false, false, OutputFormat::BF16, false, H_Q_STATIC, KV_I64);
    }
#endif
}

template<int H_Q_STATIC, bool KV_I64 = false>
__global__ void __launch_bounds__(512, 1, 1)
flash_sparse_prefill_v4_fp8_ptpc_kernel(__grid_constant__ const WipcParams params) {
#if ACOMPUTE_VERSION >= 10500
    wipc_prefill_body<512, true, false, OutputFormat::FP8, true, H_Q_STATIC, KV_I64,
                      WipcSchedule::Default, H_Q_STATIC, true>(params);
#endif
}

template <int HeadDim, bool EnableNorm, OutputFormat OutFmt,
          bool PerTokenScale, int Heads, bool KvI64 = false>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_wipc_kernel(
    __grid_constant__ const WipcParams params) {
#if ACOMPUTE_VERSION >= 10500
    FLASH_MLA_WIPC_DISPATCH(params, HeadDim, true, EnableNorm, OutFmt, PerTokenScale, Heads, KvI64);
#endif
}

#undef FLASH_MLA_WIPC_DISPATCH

// Keep both offset-width instances in wg_bf16_sm89.cu, shared with ordinary prefill.
template<int Heads>
void launch_d512_wipc(int grid, int device, hggcStream_t stream, const WipcParams& wp, bool kv_i64);

template <int HeadDim, bool EnableNorm, OutputFormat OutFmt, bool PerTokenScale, int Heads>
inline void launch_fused_prefill_wipc(const FusedParams& p) {
    const int device = get_current_device();
    const int num_sm = get_num_sm(device);
    const bool kv_i64 = wipc_kv_needs_i64<HeadDim>(p.s_kv, p.stride_kv_s_kv);
    if constexpr (HeadDim == 512 && Heads == 64) {
        if (p.s_q > 0 && p.s_kv > 0 && p.topk > 0) {
            if (p.topk <= 128) {
                if (p.s_q <= num_sm) {
                    smallq_detail::launch_fused_prefill_smallq<EnableNorm, OutFmt, PerTokenScale>(p, device, num_sm);
                    return;
                }
                if constexpr (!EnableNorm && OutFmt == OutputFormat::FP8 && PerTokenScale) {
                    const bool long_swa = p.topk == 128 && p.topk_length && p.s_q >= 512 && num_sm == 39;
                    if (!kv_i64 && (p.s_q <= 175 || long_swa)) {
                        using Plan = WipcSmemPlan<512, true, false, true, 64>;
                        launch_wipc_kernel<&fused_norm_rope_attn_rope_cast_prefill_wipc_swa_ctg_kernel<Heads>>(
                            std::min(p.s_q, num_sm), 512, sizeof(Plan), device, p.stream, make_wipc_fused_params(p));
                        return;
                    }
                }
            } else if constexpr (!EnableNorm && OutFmt == OutputFormat::FP8 && PerTokenScale) {
                if (p.s_q <= num_sm && !kv_i64) {
                    using Plan = WipcSmemPlan<512, true, false, true, 64>;
                    launch_wipc_kernel<&fused_norm_rope_attn_rope_cast_prefill_wipc_singleq_kernel<Heads>>(
                        p.s_q, 512, sizeof(Plan), device, p.stream, make_wipc_fused_params(p));
                    return;
                }
            }
        }
    }
    using Plan = WipcSmemPlan<HeadDim, true, EnableNorm, PerTokenScale, Heads>;
    const int grid_q = int(std::min<int64_t>(int64_t(p.s_q) * (Heads / 64), num_sm));
    const WipcParams wp = make_wipc_fused_params(p);
    // The wide H64 kernel also handles FP32-aligned RoPE views. Keep
    // vector loads in the common narrow-offset kernel.
    const bool scalar_rope = HeadDim == 576 && Heads == 64
        && (reinterpret_cast<uintptr_t>(p.cos_sin_cache) & 15u) != 0;
    if constexpr (HeadDim == 512 && !EnableNorm && OutFmt == OutputFormat::FP8) {
        launch_d512_wipc<Heads>(grid_q, device, p.stream, wp, kv_i64);
    } else if (kv_i64 || scalar_rope) {
        launch_wipc_kernel<&fused_norm_rope_attn_rope_cast_prefill_wipc_kernel<
            HeadDim, EnableNorm, OutFmt, PerTokenScale, Heads, true>>(
            grid_q, 512, sizeof(Plan), device, p.stream, wp);
    } else {
        launch_wipc_kernel<&fused_norm_rope_attn_rope_cast_prefill_wipc_kernel<
            HeadDim, EnableNorm, OutFmt, PerTokenScale, Heads, false>>(
            grid_q, 512, sizeof(Plan), device, p.stream, wp);
    }
}

template <bool EnableNorm, int Heads>
inline bool launch_fused_prefill_wipc_d512(const FusedParams& p) {
    if (p.output_format == OutputFormat::FP8) {
        if (p.per_token_scale)
            launch_fused_prefill_wipc<512, EnableNorm, OutputFormat::FP8, true, Heads>(p);
        else
            launch_fused_prefill_wipc<512, EnableNorm, OutputFormat::FP8, false, Heads>(p);
        return true;
    }
    if (p.output_format == OutputFormat::BF16 && !p.per_token_scale) {
        launch_fused_prefill_wipc<512, EnableNorm, OutputFormat::BF16, false, Heads>(p);
        return true;
    }
    return false;
}

} // namespace flashmla::sparse_prefill::wipc
