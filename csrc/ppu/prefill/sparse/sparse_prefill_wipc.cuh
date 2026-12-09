#pragma once

// Warp-specialized persistent sparse/fused MLA prefill kernel for ZW-M890P (ppu_15).
//
// Execution model (512 threads = 2 warpgroups of 8 warps each, 1 CTA/CU, 3-bank TSM):
//   - WG0 (threads 0..255): Loads Q (plus 1-tile TSM Q-RoPE when FUSED) into registers,
//     issues initial KV[0..2], computes exact pre-RoPE Q-RMSNorm in registers via 14 Tensor-Cell
//     MMAs when ENABLE_NORM, runs QK GEMM + lazy8 online softmax, writes BF16 P tiles into
//     smem.sP[s], and publishes final sSinkScale/sFinalLse/sFinalMax into the 4-slot q_ring.
//   - WG1 (threads 256..511): Runs 1:1 interleaved PV GEMM into FP32 accumulators (rO_lo, rO_hi),
//     prefetches steady-state KV[t+3] (and next-query KV[0]) via async copy, and runs the staged
//     BF16/FP8 (block32 or channel4096) + inverse O-RoPE epilogue + coalesced lse/max writeback.
//
// Pipeline synchronization (universal 180-deg anti-phase lock across all H_Q):
//   - Barrier 13 locks WG0 and WG1 180 deg out of phase (WG0 SM(t) || WG1 PV(t-1),
//     WG0 QK(t+1) || WG1 issue_kv(t+3)). For HEAD_DIM == 512, barrier 13 with kTsmBarFc
//     serves as the single steady-state sP[s] visibility fence; for HEAD_DIM == 576,
//     non-blocking arrive(s, kTsmBarFc) overlaps TSM release with the 18-tile QK GEMM.
//
// Named barrier allocation:
//   0..2  : WG0 -> WG1  sP[s] + final q_ring metadata ready (512 threads)
//   3..5  : WG1 -> WG0  bank[s] free / prefetched KV[t+3] or next-query KV[0] ready (512 threads)
//   6     : WG0 intra-WG TSM sync (256 threads)
//   7     : WG1 intra-WG TSM sync (256 threads)
//   8..11 : WG0 64-thread cross-N softmax / Q-norm reduction per warp_m (0..3)
//   12    : CTA initialization barrier after loading attn_sink (512 threads)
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
#include "sparse/fused_v41_hs64.cuh"
#if __has_include("kerutils/common/api_compat.h")
#include "kerutils/common/api_compat.h"
#else
#ifndef FLASH_MLA_PIPE_COMMIT
#define FLASH_MLA_PIPE_COMMIT()        __pipeline_commit()
#endif
#ifndef FLASH_MLA_PIPE_WAIT_PRIOR
#define FLASH_MLA_PIPE_WAIT_PRIOR(n)   __pipeline_wait_prior(n)
#endif
#ifndef FLASH_MLA_FLOAT22BF162_RN
#define FLASH_MLA_FLOAT22BF162_RN(...) __float22bfloat162_rn(__VA_ARGS__)
#endif
#endif

#if defined(TORCH_HGGC_CHECK)
#define FLASH_MLA_WIPC_HGGC_CHECK(expr) TORCH_HGGC_CHECK(expr)
#elif defined(C10_CUDA_CHECK)
#define FLASH_MLA_WIPC_HGGC_CHECK(expr) C10_CUDA_CHECK(expr)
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

    cute::array_aligned<InputT, 3 * kBankElems, 8192> bank;
    cute::array_aligned<InputT, 3 * 64 * 64, 8192> sP;
    alignas(16) float sScale[3][64];
    alignas(16) float sSinkScale[4][64];
    alignas(16) float sFinalLse[4][64];
    alignas(16) float sFinalMax[4][64];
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

template <int HEAD_DIM>
inline bool prefer_wipc_fused(const FusedParams& p) {
    // Long-query measurements cover s_q >= 4096. Keep the existing short-query
    // kernels unless the request needs WIPC's empty-row or wide-offset support.
    return p.s_q >= 4096 || p.s_kv == 0 || p.topk == 0
        || wipc_kv_needs_i64<HEAD_DIM>(p.s_kv, p.stride_kv_s_kv);
}

inline bool wipc_scale_valid(float sm_scale_log2) {
    return std::isfinite(sm_scale_log2) && sm_scale_log2 > 0.0f;
}

template <int HEAD_DIM, bool FUSED, bool ENABLE_NORM, OutputFormat OUT_FMT,
          bool PER_TOKEN_SCALE, int H_Q_STATIC, bool KV_I64, typename KernelFn>
inline void configure_wipc_smem_once(KernelFn kernel, size_t bytes, int device) {
    static std::atomic<uint64_t> configured_mask{0};
    if (device >= 0 && device < 64) {
        const uint64_t bit = uint64_t(1) << device;
        if ((configured_mask.load(std::memory_order_acquire) & bit) != 0) return;
        FLASH_MLA_WIPC_HGGC_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
        configured_mask.fetch_or(bit, std::memory_order_release);
    } else if (device >= 64) {
        static std::mutex attr_mutex;
        static std::unordered_set<int> configured_devices;
        std::lock_guard<std::mutex> lock(attr_mutex);
        if (configured_devices.find(device) == configured_devices.end()) {
            FLASH_MLA_WIPC_HGGC_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
            configured_devices.insert(device);
        }
    } else {
        FLASH_MLA_WIPC_HGGC_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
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
        && aligned_rope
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
    const bool tasks_ok = p.s_q >= 1 && p.h_q >= 64 && (p.h_q % 64) == 0
        && int64_t(p.s_q) * (p.h_q / 64) <= std::numeric_limits<int>::max();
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

template <int HEAD_DIM, bool FUSED, int H_Q_STATIC, typename SmemPlan>
__forceinline__ __device__ void issue_load_q_and_rope_fast(
    const WipcParams& params, int batch_idx, int h_offset, int tok_pos, int q_ring,
    uint32_t bank_off, SmemPlan& smem, int tid_wg)
{
    if constexpr (FUSED) {
        if (tid_wg < 16) {
            const float* rope = params.cos_sin_cache + int64_t(tok_pos) * 64 + tid_wg * 4;
            __ppu_pipeline_memcpy_async_zfill(smem.sRope[q_ring] + tid_wg * 4, rope, 16, 0, 4);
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

        cute::for_each(cute::make_int_sequence<8>{}, [&](auto t_slot) {
            constexpr int tile = decltype(t_slot)::value;
            constexpr int d_tile_off = (tile & ~1) * 4096 + (tile & 1) * 512;
            const int s_tile_off = tile * (4 * chunk_stride);
            __ppu_pipeline_memcpy_async_zfill(dst0 + d_tile_off, src0 + s_tile_off,                    16, 0, 4);
            __ppu_pipeline_memcpy_async_zfill(dst1 + d_tile_off, src0 + s_tile_off + 2 * chunk_stride, 16, 0, 4);
        });
        if constexpr (HEAD_DIM == 576) {
            auto* dst_t8_0 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(
                copy_row, 512 + g * 16 + lane_lo);
            auto* dst_t8_1 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(
                copy_row, 512 + (2 + g) * 16 + lane_lo);
            const int s_t8_off = 8 * (4 * chunk_stride);
            __ppu_pipeline_memcpy_async_zfill(dst_t8_0, src0 + s_t8_off,                    16, 0, 4);
            __ppu_pipeline_memcpy_async_zfill(dst_t8_1, src0 + s_t8_off + 2 * chunk_stride, 16, 0, 4);
        }
    } else {
        const auto* src_base = static_cast<const InputT*>(params.q_ptr)
                             + int64_t(batch_idx) * params.stride_q_s_q;
        InputT* dst = smem_ptr_u(bank_off);
        const int r0 = tid_wg >> 3;
        const int r1 = r0 + 32;
        const int col = (tid_wg & 7) * 8;

        const auto* src0 = src_base + int64_t(h_offset + r0) * params.stride_q_h_q + col;
        const auto* src1 = src_base + int64_t(h_offset + r1) * params.stride_q_h_q + col;
        auto* dst0 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::paired_q_offset<64>(r0, col);
        auto* dst1 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::paired_q_offset<64>(r1, col);

        cute::for_each(cute::make_int_sequence<8>{}, [&](auto t_slot) {
            constexpr int tile = decltype(t_slot)::value;
            constexpr int d_tile_off = (tile & ~1) * 4096 + (tile & 1) * 512;
            __ppu_pipeline_memcpy_async_zfill(dst0 + d_tile_off, src0 + tile * 64, 16, 0, 4);
            __ppu_pipeline_memcpy_async_zfill(dst1 + d_tile_off, src1 + tile * 64, 16, 0, 4);
        });
        if constexpr (HEAD_DIM == 576) {
            auto* dst_t8_0 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(r0, 512 + col);
            auto* dst_t8_1 = dst + flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn::native_offset<64>(r1, 512 + col);
            __ppu_pipeline_memcpy_async_zfill(dst_t8_0, src0 + 512, 16, 0, 4);
            __ppu_pipeline_memcpy_async_zfill(dst_t8_1, src1 + 512, 16, 0, 4);
        }
    }
}

__forceinline__ __device__ void prefetch_idx_row(
    const int* idx_row, int block_idx, int seqlen_k, int tid_wg, int (&pre_idx)[2])
{
    const int tok_in_pass = tid_wg >> 3;
    const int base = block_idx * 64 + tok_in_pass;
    if (__ppu_read_firstlane((block_idx + 1) * 64 <= seqlen_k)) {
        pre_idx[0] = __ldg(idx_row + base);
        pre_idx[1] = __ldg(idx_row + base + 32);
    } else {
        pre_idx[0] = (base < seqlen_k) ? __ldg(idx_row + base) : -1;
        pre_idx[1] = (base + 32 < seqlen_k) ? __ldg(idx_row + base + 32) : -1;
    }
}

template <int HEAD_DIM, bool KV_I64 = false>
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

    const int idx0 = pre_idx[0];
    const int idx1 = pre_idx[1];
    const bool ok0 = (idx0 >= 0 && idx0 < max_kv_rows);
    const bool ok1 = (idx1 >= 0 && idx1 < max_kv_rows);
    const int z0 = ok0 ? 0 : 16;
    const int z1 = ok1 ? 0 : 16;

    const char* row_ptr0 = nullptr;
    const char* row_ptr1 = nullptr;
    int32_t off0 = 0;
    int32_t off1 = 0;
    if constexpr (KV_I64) {
        const int64_t stride_i64 = params.stride_kv_bytes;
        const int64_t lane_off64 = static_cast<int64_t>(lane8) << 4;
        row_ptr0 = k_base + (ok0 ? (static_cast<int64_t>(idx0) * stride_i64 + lane_off64) : int64_t(0));
        row_ptr1 = k_base + (ok1 ? (static_cast<int64_t>(idx1) * stride_i64 + lane_off64) : int64_t(0));
    } else {
        const uint32_t stride_u32 = params.stride_kv_u32;
        const uint32_t lane_off = static_cast<uint32_t>(lane8) << 4;
        off0 = ok0 ? static_cast<int32_t>(static_cast<uint32_t>(idx0) * stride_u32 + lane_off) : 0;
        off1 = ok1 ? static_cast<int32_t>(static_cast<uint32_t>(idx1) * stride_u32 + lane_off) : 0;
    }

    auto kv_addr0 = [&](int32_t toff) -> const char* {
        if constexpr (KV_I64) return row_ptr0 + toff;
        else                  return k_base + (off0 + toff);
    };
    auto kv_addr1 = [&](int32_t toff) -> const char* {
        if constexpr (KV_I64) return row_ptr1 + toff;
        else                  return k_base + (off1 + toff);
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
                __ppu_pipeline_memcpy_async_zfill(d0, kv_addr0(toff), 16, z0, 4);
                __ppu_pipeline_memcpy_async_zfill(d1, kv_addr1(toff), 16, z1, 4);
            } else {
                __ppu_pipeline_memcpy_async_zfill(d0, kv_addr1(toff), 16, z1, 4);
                __ppu_pipeline_memcpy_async_zfill(d1, kv_addr0(toff), 16, z0, 4);
            }
        });
    };
    issue_half(Int<0>{}, smem_lo);
    issue_half(Int<4>{}, smem_hi);
    if constexpr (HEAD_DIM == 576) {
        const uint32_t smem_t8 = __ppu_read_firstlane(smem_lo + 65536u);
        void* d0 = __cvta_shared_to_generic(smem_t8 | k_dst_t8_lane);
        void* d1 = __cvta_shared_to_generic(__ppu_read_firstlane(smem_t8 + 0x1000u) | k_dst_t8_lane);
        __ppu_pipeline_memcpy_async_zfill(d0, kv_addr0(1024u), 16, z0, 4);
        __ppu_pipeline_memcpy_async_zfill(d1, kv_addr1(1024u), 16, z1, 4);
    }
    FLASH_MLA_PIPE_COMMIT();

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

template <int HEAD_DIM, typename FragQ, typename FragP>
__forceinline__ __device__ void wg0_qk_full_regQ(
    const FragQ (&rQ)[HEAD_DIM / 64], uint32_t bank_off, FragP& rP, int tid_wg)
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
    cute::array<FragK1, 4> rK;

    auto load_k = [&](auto s) {
        constexpr int si = decltype(s)::value;
        constexpr int ti = si / 4;
        constexpr int ki = si % 4;
        if constexpr (ti < 4) {
            auto dst = thr_K.retile_D(rK[si & 3]);
            cute::copy(copy_K, tK_lo(_, _, Int<ki>{}, Int<ti>{}), dst(_, _, _0{}));
        } else if constexpr (ti < 8) {
            auto dst = thr_K.retile_D(rK[si & 3]);
            cute::copy(copy_K, tK_hi(_, _, Int<ki>{}, Int<ti - 4>{}), dst(_, _, _0{}));
        } else {
            auto dst = thr_Kt.retile_D(rK[si & 3]);
            cute::copy(copy_Kt, tK_tail(_, _, Int<ki>{}), dst(_, _, _0{}));
        }
    };

    load_k(Int<0>{});
    load_k(Int<1>{});
    load_k(Int<2>{});
    cute::for_each(cute::make_int_sequence<kSteps>{}, [&](auto s) {
        constexpr int si = decltype(s)::value;
        constexpr int ti = si / 4;
        constexpr int ki = si % 4;
        if constexpr (si + 3 < kSteps) load_k(Int<si + 3>{});
        auto cK = thr_K.retile_D(rK[si & 3]);
        cute::gemm(mma, rQ[ti](_, _, Int<ki>{}), cK(_, _, _0{}), rP);
    });
}

template <uint32_t SP_BASE, bool ENABLE_NORM, bool HOIST_SCALE = false, typename SmemPlan, typename FragP>
__forceinline__ __device__ void wg0_online_softmax_lazy8_fast(
    FragP& rP, const uint8_t* valid_slot, uint64_t warp_bad_mask, SmemPlan& smem,
    int stage, int q_ring, float scale_log2, int tid_wg,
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

    float lmax[2];
    if (__ppu_read_firstlane(uint32_t(warp_bad_mask | (warp_bad_mask >> 32))) == 0u) {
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
    } else {
        const uint32_t bad_u32 = __ppu_read_firstlane(
            warp_n == 0 ? uint32_t(warp_bad_mask) : uint32_t(warp_bad_mask >> 32));
        const uint32_t b_lo = (bad_u32 >> ((lane4 >> 1) * 8)) & 0xffu;
        const uint32_t b_hi = (bad_u32 >> (((lane4 >> 1) + 2) * 8)) & 0xffu;
        uint8_t rv[8];
        #pragma unroll
        for (int cg = 0; cg < 4; ++cg) {
            const uint32_t force_ok = (((cg & 1) ? b_hi : b_lo) == 0u) ? 0x0101u : 0u;
            const int base = (cg >> 1) * 32 + warp_n * 16 + (cg & 1) * 8 + lane4 * 2;
            const uint32_t pair = uint32_t(*reinterpret_cast<const uint16_t*>(valid_slot + base)) | force_ok;
            rv[2 * cg]     = uint8_t(pair & 0xffu);
            rv[2 * cg + 1] = uint8_t(pair >> 8);
        }
        #pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
            float mx = -INFINITY;
            #pragma unroll
            for (int cg = 0; cg < 4; ++cg) {
                const int i = cg * 4 + mr * 2;
                float v0 = rv[2 * cg]     ? rP(i)     : -INFINITY;
                float v1 = rv[2 * cg + 1] ? rP(i + 1) : -INFINITY;
                rP(i) = v0; rP(i + 1) = v1;
                mx = fmaxf(mx, fmaxf(v0, v1));
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            lmax[mr] = mx;
        }
    }

    if (lane4 == 0) smem.sCrossN[warp_n][row_pair] = make_float2(lmax[0], lmax[1]);
    float sc0_log2 = scale_log2, sc1_log2 = scale_log2;
    if constexpr (ENABLE_NORM) {
        if constexpr (HOIST_SCALE) {
            sc0_log2 = hoisted_sc0;
            sc1_log2 = hoisted_sc1;
        } else {
            sc0_log2 = smem.sQNorm[q_ring][row0];
            sc1_log2 = smem.sQNorm[q_ring][row0 + 8];
        }
    }
    __ppu_barrier_sync(8 + warp_m, 64, kTsmBarFc);

    const float2 peer = smem.sCrossN[1 - warp_n][row_pair];
    const float raw_m0 = fmaxf(lmax[0], peer.x);
    const float raw_m1 = fmaxf(lmax[1], peer.y);
    const float cm0 = __fmul_rn(raw_m0, sc0_log2);
    const float cm1 = __fmul_rn(raw_m1, sc1_log2);
    rM_true[0] = fmaxf(rM_true[0], cm0);
    rM_true[1] = fmaxf(rM_true[1], cm1);

    const bool need0 = (cm0 > rM[0] + 8.0f);
    const bool need1 = (cm1 > rM[1] + 8.0f);
    const uint32_t warp_sc = __ppu_read_firstlane(__any_sync(0xffffffffu, need0 || need1) ? 1u : 0u);
    if (warp_n == 0 && lane == 0) {
        reinterpret_cast<uint8_t*>(&smem.sNeedScale[stage])[warp_m] = uint8_t(warp_sc);
    }
    const uint32_t slow_path = warp_sc | exact_mode;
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
    auto rPb_u32 = recast<uint32_t>(rPb);
    float sum0, sum1;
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

    if (warp_sc != 0u) {
        rL[0] = rL[0] * sc0 + sum0;
        rL[1] = rL[1] * sc1 + sum1;
    } else {
        rL[0] += sum0;
        rL[1] += sum1;
    }

    TiledMmaQK mma;
    auto r2s = make_tiled_copy_C(SmemCopyAtomS{}, mma);
    auto thr = r2s.get_slice(tid_wg);
    auto sP = make_sP_buf(SP_BASE + __ppu_read_firstlane(stage) * kSPStride);
    cute::copy(r2s, thr.retile_S(rPb), thr.partition_D(sP));
}

template <int H_Q_STATIC, typename SmemPlan>
__forceinline__ __device__ void wg0_finalize_stats_tsm(
    const WipcParams& params, int h_offset, int q_ring,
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

    if (lane4 == 0 && warp_n == 0) {
        const float2 peer = smem.sCrossN_L[1][row_pair];
        const bool has_sink = (params.attn_sink_ptr != nullptr);
        #pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
            const int r = row0 + mr * 8;
            const float sum = rL[mr] + (mr == 0 ? peer.x : peer.y);
            const float m_val = rM[mr];
            const float m_true = rM_true[mr];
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
            smem.sFinalLse[q_ring][r]  = empty ? INFINITY : fmaf(m_val, (float)M_LN2, logf(sum));
            smem.sFinalMax[q_ring][r]  = (no_valid || m_nan) ? -INFINITY : m_true * (float)M_LN2;
        }
    }
}

template <int H_Q_STATIC, typename SmemPlan>
__forceinline__ __device__ void write_lse_max_coalesced(
    const WipcParams& params, int batch_idx, int h_offset, int q_ring, const SmemPlan& smem, int tid_wg)
{
    if (tid_wg < 64) {
        const int64_t h_stride = (H_Q_STATIC > 0) ? int64_t(H_Q_STATIC) : int64_t(params.h_q);
        const int64_t idx = int64_t(batch_idx) * h_stride + h_offset + tid_wg;
        params.lse[idx]        = smem.sFinalLse[q_ring][tid_wg];
        params.max_logits[idx] = smem.sFinalMax[q_ring][tid_wg];
    }
}

template <bool FUSED, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE, int H_Q_STATIC>
__forceinline__ __device__ void write_empty_row(
    const WipcParams& params, int batch_idx, int h_offset, int tid_wg)
{
    const int64_t h_stride = (H_Q_STATIC > 0) ? int64_t(H_Q_STATIC) : int64_t(params.h_q);
    const int h_group_base = h_offset >> 3;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

    if constexpr (!FUSED || OUT_FMT == OutputFormat::BF16) {
        auto* out_vec = reinterpret_cast<uint4*>(
            params.out_ptr + (int64_t(batch_idx) * h_stride + h_offset) * 512 * sizeof(InputT));
        #pragma unroll
        for (int i = 0; i < 16; ++i) out_vec[i * 256 + tid_wg] = zero;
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
    if (tid_wg < 64) {
        const int64_t idx = int64_t(batch_idx) * h_stride + h_offset + tid_wg;
        params.lse[idx]        = INFINITY;
        params.max_logits[idx] = -INFINITY;
    }
}

template <bool DO_SCALE, typename FragO>
__forceinline__ __device__ void wg1_pv_full_512(
    uint32_t sP_off, uint32_t bank_off, const float* sScale_stage, uint32_t need_scale_mask,
    FragO& rO_lo, FragO& rO_hi, int tid_wg)
{
    TiledMmaPV mma;
    const int warp_P = __builtin_ppu_to_uniform_b32(tid_wg / 32);
    const int cute_warp_P = (warp_P & 1) * 32;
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
    auto sP_seed = local_tile(sP, Shape<_64, _16>{}, Coord<_0, _0>{});
    auto sV_seed = local_tile(sVlo, Shape<_256, _16>{}, Coord<_0, _0>{});
    using FragP1 = decltype(thr_mma.partition_fragment_A(sP_seed));
    using FragV1 = decltype(thr_mma.partition_fragment_B(sV_seed));

    cute::array<FragP1, 2> prob;
    cute::array<FragV1, 3> val;

    auto load_p = [&](auto k) {
        constexpr int ki = decltype(k)::value;
        auto dst = thr_P.retile_D(prob[ki & 1]);
        cute::copy(copy_P, tP(_, _, Int<ki>{}), dst(_, _, _0{}));
    };
    auto load_v = [&](auto s) {
        constexpr int si = decltype(s)::value;
        constexpr int ki = si >> 1;
        auto dst = thr_Vt.retile_D(val[si % 3]);
        if constexpr ((si & 1) == 0) cute::copy(copy_Vt, tVlo(_, _, Int<ki>{}), dst(_, _, _0{}));
        else                         cute::copy(copy_Vt, tVhi(_, _, Int<ki>{}), dst(_, _, _0{}));
    };

    load_p(Int<0>{});
    load_v(Int<0>{});

    if constexpr (DO_SCALE) {
        if (__ppu_read_firstlane(need_scale_mask) != 0u) {
            const uint32_t wm_lo = __ppu_read_firstlane((tid_wg >> 5) & 1);
            const uint32_t pair_mask = __ppu_read_firstlane((need_scale_mask >> (wm_lo * 8)) & 0x00ff00ffu);
            const int r0 = wm_lo * 16 + ((tid_wg & 31) >> 2);
            auto rc_lo = make_tensor(rO_lo.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_lo.layout()));
            auto rc_hi = make_tensor(rO_hi.data(), flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO_hi.layout()));
            if (__ppu_read_firstlane((pair_mask & 0xffu) != 0u)) {
                const float sf0 = sScale_stage[r0];
                const float sf1 = sScale_stage[r0 + 8];
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    rc_lo(0, n) *= sf0; rc_hi(0, n) *= sf0;
                    rc_lo(1, n) *= sf1; rc_hi(1, n) *= sf1;
                }
            }
            if (__ppu_read_firstlane((pair_mask >> 16) != 0u)) {
                const float sf2 = sScale_stage[r0 + 32];
                const float sf3 = sScale_stage[r0 + 40];
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    rc_lo(2, n) *= sf2; rc_hi(2, n) *= sf2;
                    rc_lo(3, n) *= sf3; rc_hi(3, n) *= sf3;
                }
            }
        }
    }

    // 1:1 interleaved TSM swizzle loads and Tensor-Cell MMAs avoid saturating the TSM load queue before MMA #0.
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto k) {
        constexpr int ki = decltype(k)::value;
        load_v(Int<2 * ki + 1>{});
        cute::gemm(mma, prob[ki & 1](_, _, _0{}), val[(2 * ki) % 3](_, _, _0{}), rO_lo);
        if constexpr (2 * ki + 2 < 8) load_v(Int<2 * ki + 2>{});
        if constexpr (ki + 1 < 4) load_p(Int<ki + 1>{});
        cute::gemm(mma, prob[ki & 1](_, _, _0{}), val[(2 * ki + 1) % 3](_, _, _0{}), rO_hi);
    });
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
        auto rot = [&](float a, float b, float fac, float c, float s) -> float2 {
            float2 sc = __fmul2_rn(float2{a, b}, float2{fac, fac});
            sc.x = (sc.x == sc.x) ? sc.x : 0.0f;
            sc.y = (sc.y == sc.y) ? sc.y : 0.0f;
            return {sc.x * c - sc.y * s, sc.x * s + sc.y * c};
        };
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
            constexpr int m = decltype(m_slot)::value;
            const float2 r0 = rot(rc_hi(m, 10), rc_hi(m, 11), facs[m], c0, s0);
            const float2 r1 = rot(rc_hi(m, 14), rc_hi(m, 15), facs[m], c1, s1);
            rc_hi(m, 10) = r0.x; rc_hi(m, 11) = r0.y;
            rc_hi(m, 14) = r1.x; rc_hi(m, 15) = r1.y;
        });
    }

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
        const bool fac_ok = (__float_as_uint(fac) < 0x7f800000u);
        float mx = fac_ok ? (fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)) * fac) : 0.0f;
        if constexpr (APPLY_OROPE) {
            const float mr = fmaxf(fmaxf(fabsf(rc_hi(m, 10)), fabsf(rc_hi(m, 11))),
                                   fmaxf(fabsf(rc_hi(m, 14)), fabsf(rc_hi(m, 15))));
            mx = fmaxf(mx, mr);
        }
        mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
        if ((tid_wg & 31) == 0) {
            const int g = (w_m * 2) + (m >> 1) * 4 + (m & 1);
            smem.sGroupPartials[n_grp * 8 + g] = mx;
        }
    });
}

template <int HALF_ID, int HEAD_DIM, bool FUSED, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE, int H_Q_STATIC,
          typename FragO, typename SmemPlan>
__forceinline__ __device__ void wg1_epilogue_half(
    FragO& rO, uint32_t bank_off, int free_bar_id, int q_ring,
    SmemPlan& smem, const WipcParams& params, int batch_idx, int h_offset,
    float& group_scale_inv, int tid_wg)
{
    constexpr bool kApplyORope = FUSED && (HEAD_DIM == 512);
    auto rowcol = make_tensor(rO.data(),
        flashmla::dsa::hs64::hs64_convert_layout_acc_rowcol<Base512>(rO.layout()));

    float* stage_ptr = reinterpret_cast<float*>(smem_ptr_u(bank_off));
    auto half = make_tensor(make_smem_ptr(stage_ptr), SmemLayoutOHalf{});
    const int st_row = ((tid_wg >> 5) & 1) * 16 + ((tid_wg & 31) >> 2);
    const int st_col = 32 * (tid_wg >> 7) + 16 * ((tid_wg >> 6) & 1) + 2 * (tid_wg & 3);
    float* const base0 = &half(st_row, st_col);
    float* const base1 = &half(st_row, st_col + 8);

    if constexpr (HALF_ID == 1 && kApplyORope && !PER_TOKEN_SCALE) {
        const float* rope = smem.sRope[q_ring];
        const unsigned lane = tid_wg & 3;
        const int pair = 16 * (tid_wg >> 7) + 8 * ((tid_wg >> 6) & 1) + lane;
        const float c0 = rope[pair],     s0 = -rope[32 + pair];
        const float c1 = rope[pair + 4], s1 = -rope[36 + pair];
        const float facs[4] = {smem.sSinkScale[q_ring][st_row], smem.sSinkScale[q_ring][st_row+8],
                               smem.sSinkScale[q_ring][st_row+32], smem.sSinkScale[q_ring][st_row+40]};
        cute::for_each(cute::make_int_sequence<3>{}, [&](auto t_slot) {
            constexpr int tile = decltype(t_slot)::value;
            constexpr int n = (tile / 2) * 8 + (tile % 2) * 2;
            cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
                constexpr int m = decltype(m_slot)::value;
                constexpr int delta = (m & 1) * 512 + (m >> 1) * 2048 + tile * 4096;
                *reinterpret_cast<float2*>(base0 + delta) = float2{rowcol(m, n), rowcol(m, n + 1)};
                *reinterpret_cast<float2*>(base1 + delta) = float2{rowcol(m, n + 4), rowcol(m, n + 5)};
            });
        });
        auto rot = [&](float a, float b, float fac, float c, float s) -> float2 {
            float2 sc = __fmul2_rn(float2{a, b}, float2{fac, fac});
            sc.x = (sc.x == sc.x) ? sc.x : 0.0f;
            sc.y = (sc.y == sc.y) ? sc.y : 0.0f;
            return {sc.x * c - sc.y * s, sc.x * s + sc.y * c};
        };
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
            constexpr int m = decltype(m_slot)::value;
            constexpr int delta = (m & 1) * 512 + (m >> 1) * 2048 + 3 * 4096;
            *reinterpret_cast<float2*>(base0 + delta) = rot(rowcol(m, 10), rowcol(m, 11), facs[m], c0, s0);
            *reinterpret_cast<float2*>(base1 + delta) = rot(rowcol(m, 14), rowcol(m, 15), facs[m], c1, s1);
        });
    } else {
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto t_slot) {
            constexpr int tile = decltype(t_slot)::value;
            constexpr int n = (tile / 2) * 8 + (tile % 2) * 2;
            cute::for_each(cute::make_int_sequence<4>{}, [&](auto m_slot) {
                constexpr int m = decltype(m_slot)::value;
                constexpr int delta = (m & 1) * 512 + (m >> 1) * 2048 + tile * 4096;
                *reinterpret_cast<float2*>(base0 + delta) = float2{rowcol(m, n), rowcol(m, n + 1)};
                *reinterpret_cast<float2*>(base1 + delta) = float2{rowcol(m, n + 4), rowcol(m, n + 5)};
            });
        });
    }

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
        if constexpr (HALF_ID == 1) write_lse_max_coalesced<H_Q_STATIC>(params, batch_idx, h_offset, q_ring, smem, tid_wg);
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
        if constexpr (HALF_ID == 1) write_lse_max_coalesced<H_Q_STATIC>(params, batch_idx, h_offset, q_ring, smem, tid_wg);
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

    alignas(16) float vals[32];
    alignas(16) float pref[32];
    const int col0 = t_loc * 32;
    const int off0 = int(half.layout()(make_coord(head, col0)));
    const int off1 = off0 + 8192;

    #pragma unroll
    for (int i = 0; i < 32; i += 4) {
        *reinterpret_cast<float4*>(vals + i) = *reinterpret_cast<const float4*>(stage_ptr + (off0 ^ i));
    }

    const int64_t sf_word_stride = params.stride_out_sf_word;
    const int64_t sf_tile_stride = 2 * sf_word_stride;
    uint32_t* const sf_ptr0 = params.out_sf
        + int64_t(batch_idx) * params.stride_out_sf_token
        + int64_t(h_group_base + group) * params.stride_out_sf_group
        + int64_t(in_group >> 2) * sf_word_stride
        + int64_t(HALF_ID * 8 + t_loc) * sf_tile_stride;
    const int64_t out_elem_base = int64_t(batch_idx) * (h_stride * 512)
                                + int64_t(h_group_base + group) * 4096;

    auto quant_pass = [&](auto pass_tag) {
        constexpr int pass = decltype(pass_tag)::value;
        const float sf_eff = (kApplyORope && HALF_ID == 1 && pass == 1 && t_loc >= 2) ? 1.0f : raw_sf;
        float (&cur)[32] = (pass == 0) ? vals : pref;

        if constexpr (PER_TOKEN_SCALE) {
            if constexpr (pass == 0) {
                #pragma unroll
                for (int i = 0; i < 32; i += 4) {
                    *reinterpret_cast<float4*>(pref + i) = *reinterpret_cast<const float4*>(stage_ptr + (off1 ^ i));
                }
                __ppu_sched_bound();
            }
            const bool sf_ok = (__float_as_uint(sf_eff) < 0x7f800000u);
            const float mult = sf_ok ? (sf_eff * group_scale_inv) : 0.0f;
            if (__builtin_expect(!sf_ok, 0)) {
                #pragma unroll
                for (int i = 0; i < 32; ++i) cur[i] = 0.0f;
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
            out_lane[0] = reinterpret_cast<const uint4*>(packed_u32)[0];
            out_lane[1] = reinterpret_cast<const uint4*>(packed_u32)[1];
        } else {
            float a0 = fabsf(cur[0]), a1 = fabsf(cur[1]), a2 = fabsf(cur[2]), a3 = fabsf(cur[3]);
            #pragma unroll
            for (int i = 4; i < 32; i += 4) {
                a0 = fmaxf(a0, fabsf(cur[i]));
                a1 = fmaxf(a1, fabsf(cur[i + 1]));
                a2 = fmaxf(a2, fabsf(cur[i + 2]));
                a3 = fmaxf(a3, fabsf(cur[i + 3]));
            }
            float raw_amax = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
            const bool finite_ok = (__float_as_uint(raw_amax) < 0x7f800000u);
            float amax = fmaxf(1e-4f, raw_amax * sf_eff);

            const float scale = flashmla::fused_norm_rope_attn_rope_cast_fwd::output::quant_scale(
                amax, OutputFormat::FP8);
            const int exponent = int((__float_as_uint(scale) - 1u) >> 23) + 1 - 127;
            float scale_inv = __uint_as_float(uint32_t(127 - exponent) << 23);

            const uint32_t bits = __float_as_uint(sf_eff);
            const int new_exp = static_cast<int>(bits >> 23) - exponent;
            const bool pos_norm = (bits >= 0x00800000u && bits < 0x7f800000u);
            const bool use_fold = pos_norm && new_exp > 0 && new_exp < 255
                                && finite_ok && amax < INFINITY;
            // Uniform warp fast-path: fold sf_eff into the power-of-two quantization
            // scale without touching cur[0..31] when all 32 lanes stay in normal range.
            if (__builtin_expect(__all_sync(0xffffffffu, use_fold) != 0, 1)) {
                scale_inv = __uint_as_float((bits & 0x7fffffu) | (uint32_t(new_exp) << 23));
            } else if (use_fold) {
                scale_inv = __uint_as_float((bits & 0x7fffffu) | (uint32_t(new_exp) << 23));
            } else {
                #pragma unroll
                for (int i = 0; i < 32; i += 2) {
                    const float2 p = __fmul2_rn(float2{cur[i], cur[i + 1]}, float2{sf_eff, sf_eff});
                    cur[i]     = (p.x == p.x) ? p.x : 0.0f;
                    cur[i + 1] = (p.y == p.y) ? p.y : 0.0f;
                }
            }

            if constexpr (pass == 0) {
                #pragma unroll
                for (int i = 0; i < 32; i += 4) {
                    *reinterpret_cast<float4*>(pref + i) = *reinterpret_cast<const float4*>(stage_ptr + (off1 ^ i));
                }
                __ppu_sched_bound();
            }

            alignas(16) uint32_t packed_u32[8];
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const uint32_t hi = static_cast<uint32_t>(
                    __ppu_f322e4m3_rtte(cur[i + 2] * scale_inv, cur[i + 3] * scale_inv, 0, 0));
                packed_u32[i >> 2] = static_cast<uint32_t>(
                    __ppu_f322e4m3_rtte(cur[i] * scale_inv, cur[i + 1] * scale_inv, static_cast<int>(hi), 1));
            }

            uint8_t* warp_out = params.out_ptr + out_elem_base + (HALF_ID * 8 + pass * 4) * 256;
            auto* out_lane = reinterpret_cast<uint4*>(warp_out + lane * 32);
            out_lane[0] = reinterpret_cast<const uint4*>(packed_u32)[0];
            out_lane[1] = reinterpret_cast<const uint4*>(packed_u32)[1];

            const uint32_t enc  = uint8_t(exponent + 127);
            const uint32_t p2   = enc | (__shfl_down_sync(0xffffffffu, enc, 1, 4) << 8);
            const uint32_t word = p2  | (__shfl_down_sync(0xffffffffu, p2,  2, 4) << 16);
            if ((in_group & 3) == 0) {
                sf_ptr0[pass * 4 * sf_tile_stride] = word;
            }
        }
    };

    quant_pass(Int<0>{});
    if constexpr (HALF_ID == 0) __ppu_barrier_sync(7, 256, kTsmBarFc);
    else                        __ppu_barrier_arrive(free_bar_id, 512, kTsmBarFc);
    quant_pass(Int<1>{});
    if constexpr (HALF_ID == 1) write_lse_max_coalesced<H_Q_STATIC>(params, batch_idx, h_offset, q_ring, smem, tid_wg);
}

template <int HEAD_DIM, bool FUSED, bool ENABLE_NORM, OutputFormat OUT_FMT, bool PER_TOKEN_SCALE,
          int H_Q_STATIC, bool KV_I64 = false>
__forceinline__ __device__ void wipc_prefill_body(const WipcParams& params)
{
    using SmemPlan = WipcSmemPlan<HEAD_DIM, FUSED, ENABLE_NORM, PER_TOKEN_SCALE, H_Q_STATIC>;
    constexpr uint32_t kBankStride    = SmemPlan::kBankStride;
    constexpr uint32_t kSPBase        = SmemPlan::kSPBase;
    constexpr int      kNumKTiles     = HEAD_DIM / 64;
    constexpr bool     kApplyORope    = FUSED && (HEAD_DIM == 512);
    // HEAD_DIM==512 uses a single bar(13, kTsmBarFc) steady-state fence; HEAD_DIM==576
    // keeps non-blocking arrive(s, kTsmBarFc) + bar(13, kConsBarFc) to overlap TSM release
    // with the longer 18-tile QK GEMM.
    constexpr bool     kNoRedundBarS  = (HEAD_DIM == 512);

    extern __shared__ char smem_raw[];
    auto& smem = *reinterpret_cast<SmemPlan*>(smem_raw);

    const int tidx    = threadIdx.x;
    const int wg_id   = __ppu_read_firstlane(tidx >> 8);
    const int tid_wg  = tidx & 255;
    const int bid  = blockIdx.x;
    const int ncta = gridDim.x;

    const int num_h_tiles = (H_Q_STATIC == 64) ? 1
                          : (H_Q_STATIC == 128) ? 2
                          : __ppu_read_firstlane(params.h_q >> 6);
    const int64_t total_tasks = int64_t(params.s_q) * num_h_tiles;

    const int grp = bid >> 2, cu = bid & 3;
    const int g0 = grp * 4, g1 = min(ncta, g0 + 4);
    const int g_sz = __ppu_read_firstlane(g1 - g0);
    // When topk_length is variable (e.g. causal prefill or mixed-length batches), interleave
    // whole-query waves across CEs so all 39 CUs stay load-balanced while preserving lockstep
    // adjacent-query / paired-head CE L2 locality. Uniform topk keeps contiguous CE ranges.
    const bool use_interleaved = __ppu_read_firstlane(
        (params.topk_len_ptr != nullptr && params.s_q >= ncta) ? 1 : 0) != 0;
    int rem_t0_cu = 0, total_iters = 0;
    if (use_interleaved) {
        const int64_t wave_tasks = int64_t(ncta) * num_h_tiles;
        const int full_rounds = int(total_tasks / wave_tasks);
        const int rem_tasks   = int(total_tasks - int64_t(full_rounds) * wave_tasks);
        const int ce_cap      = g_sz * num_h_tiles;
        const int ce_rem      = max(0, min(ce_cap, rem_tasks - g0 * num_h_tiles));
        const int tail_iters  = (cu < ce_rem) ? ((ce_rem - 1 - cu) / g_sz + 1) : 0;
        total_iters = __ppu_read_firstlane(full_rounds * num_h_tiles + tail_iters);
    } else {
        int t0, t1;
        if (num_h_tiles > 1 && params.s_q >= ncta) {
            // Align CE group boundaries to whole queries so paired CUs within each 4-CU CE
            // execute the same query in lockstep and share KV rows in CE-local L2.
            t0 = int((int64_t(params.s_q) * g0) / ncta) * num_h_tiles;
            t1 = int((int64_t(params.s_q) * g1) / ncta) * num_h_tiles;
        } else {
            t0 = int((total_tasks * g0) / ncta);
            t1 = int((total_tasks * g1) / ncta);
        }
        rem_t0_cu = __ppu_read_firstlane(t0 + cu);
        total_iters = __ppu_read_firstlane(rem_t0_cu < t1 ? ((t1 - 1 - rem_t0_cu) / g_sz + 1) : 0);
    }
    if (total_iters <= 0) return;

    auto task_of_iter = [&](int it) -> int {
        if (use_interleaved) {
            if constexpr (H_Q_STATIC == 64) {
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

    if (params.attn_sink_ptr != nullptr) {
        if constexpr (H_Q_STATIC == 64) {
            if (tidx < 64) smem.sSink[tidx] = __ldg(params.attn_sink_ptr + tidx);
        } else if constexpr (H_Q_STATIC == 128) {
            if (tidx < 64) smem.sSink[tidx] = __ldg(params.attn_sink_ptr + tidx);
            else if (tidx < 128) smem.sSinkHi[tidx - 64] = __ldg(params.attn_sink_ptr + tidx);
        }
    }
    __ppu_barrier_sync(12, 512, kTsmBarFc);

    const float scale_log2 = params.scale_softmax_log2;
    const uint32_t k_dst_lane = flashmla::dsa::hs64::hs64_pair_k_dst<0, 0>(0u, tid_wg);
    const uint32_t k_dst_t8_lane = ((static_cast<uint32_t>(tid_wg) & 0xf8u) << 4)
        | (((static_cast<uint32_t>(tid_wg) ^ (static_cast<uint32_t>(tid_wg) >> 3)) & 7u) << 4);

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

        auto acquire_bank = [&](int s) {
            const int su = __ppu_read_firstlane(s);
            if (bank_in_use & (1u << su)) {
                __ppu_barrier_sync(3 + su, 512, kConsBarFc);
                bank_in_use &= ~(1u << su);
            }
        };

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
            (void)next_h_off;

            const int seqlen_k = __ppu_read_firstlane(params.s_kv <= 0 ? 0 : max(0,
                params.topk_len_ptr != nullptr ? min(params.topk, __ldg(params.topk_len_ptr + batch_idx)) : params.topk));
            const int num_blocks = __ppu_read_firstlane((seqlen_k + 63) >> 6);
            if (__builtin_expect(num_blocks == 0, 0)) continue;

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

            if (was_pref) {
                const int tok_pos = FUSED ? __ppu_read_firstlane(__ldg(params.token_positions + batch_idx)) : 0;
                __ppu_barrier_sync(3 + b1, 512, kConsBarFc);
                issue_load_q_and_rope_fast<HEAD_DIM, FUSED, H_Q_STATIC>(
                    params, batch_idx, h_offset, tok_pos, q_ring, b1_off, smem, tid_wg);
                FLASH_MLA_PIPE_COMMIT();
                if (num_blocks > 1) prefetch_idx_row(idx_row, 1, seqlen_k, tid_wg, pre_idx1);
                if (num_blocks > 2) prefetch_idx_row(idx_row, 2, seqlen_k, tid_wg, pre_idx2);
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                __ppu_barrier_sync(6, 256, kTsmBarFc);
            } else {
                const int tok_pos = FUSED ? __ppu_read_firstlane(__ldg(params.token_positions + batch_idx)) : 0;
                int pre_idx0[2];
                prefetch_idx_row(idx_row, 0, seqlen_k, tid_wg, pre_idx0);
                if (num_blocks > 1) prefetch_idx_row(idx_row, 1, seqlen_k, tid_wg, pre_idx1);
                acquire_bank(b0);
                issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, k_dst_t8_lane, b0_off,
                    smem.sValid[b0], &smem.sHasInvalid[b0], tid_wg, pre_idx0);
                acquire_bank(b1);
                issue_load_q_and_rope_fast<HEAD_DIM, FUSED, H_Q_STATIC>(
                    params, batch_idx, h_offset, tok_pos, q_ring, b1_off, smem, tid_wg);
                FLASH_MLA_PIPE_COMMIT();
                if (num_blocks > 2) prefetch_idx_row(idx_row, 2, seqlen_k, tid_wg, pre_idx2);
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                __ppu_barrier_sync(6, 256, kTsmBarFc);
            }

            if constexpr (FUSED) {
                wg0_apply_q_rope_inplace<HEAD_DIM, ENABLE_NORM>(b1_off, q_ring, smem, tid_wg);
                __ppu_barrier_sync(6, 256, kTsmBarFc);
            }
            wg0_load_all_q_regs<HEAD_DIM>(rQ, b1_off, tid_wg);
            __ppu_barrier_sync(6, 256, kTsmBarFc);

            if (num_blocks > 1) {
                issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, k_dst_t8_lane, b1_off,
                    smem.sValid[b1], &smem.sHasInvalid[b1], tid_wg, pre_idx1);
            }

            float rSc0 = scale_log2, rSc1 = scale_log2;
            if constexpr (FUSED && ENABLE_NORM) {
                wg0_mma_qnorm_from_regs<HEAD_DIM>(rQ, rP, smem, q_ring, tid_wg, scale_log2, params.rms_norm_eps, rSc0, rSc1);
            }

            bool do_xquery = false;
            if (num_blocks >= 3 && has_next) {
                const int next_sk = __ppu_read_firstlane(params.s_kv <= 0 ? 0 : max(0,
                    params.topk_len_ptr != nullptr ? min(params.topk, __ldg(params.topk_len_ptr + next_b)) : params.topk));
                do_xquery = (next_sk > 0);
            }

            float rM[2] = {-INFINITY, -INFINITY};
            float rM_true[2] = {-INFINITY, -INFINITY};
            float rL[2] = {0.0f, 0.0f};
            uint32_t exact_mode = 1u;
            int stage = b0;

            const int prolog_end = __ppu_read_firstlane(num_blocks < 3 ? num_blocks : 3);
            #pragma unroll 1
            for (int t = 0; t < prolog_end; ++t) {
                const int s = __ppu_read_firstlane(stage);
                const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                if (t == 0) {
                    if (was_pref) __ppu_barrier_sync(3 + s, 512, kConsBarFc);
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
                if (t >= 1) __ppu_barrier_sync(13, 512, kNoRedundBarS ? kTsmBarFc : kConsBarFc);

                const uint64_t bad_mask = smem.sHasInvalid[s];
                wg0_online_softmax_lazy8_fast<kSPBase, ENABLE_NORM, ENABLE_NORM>(
                    rP, smem.sValid[s], bad_mask, smem, s, q_ring, scale_log2, tid_wg,
                    rM, rM_true, rL, exact_mode, rSc0, rSc1);
                if constexpr (!kNoRedundBarS) {
                    if (t + 1 < num_blocks) __ppu_barrier_arrive(s, 512, kTsmBarFc);
                }
                if (t == 0 && num_blocks > 2) {
                    acquire_bank(b2);
                    issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, k_dst_t8_lane, b2_off,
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
                wg0_qk_full_regQ<HEAD_DIM>(rQ, s_off, rP, tid_wg);
                __ppu_barrier_sync(13, 512, kNoRedundBarS ? kTsmBarFc : kConsBarFc);

                const uint64_t bad_mask = smem.sHasInvalid[s];
                wg0_online_softmax_lazy8_fast<kSPBase, ENABLE_NORM, ENABLE_NORM>(
                    rP, smem.sValid[s], bad_mask, smem, s, q_ring, scale_log2, tid_wg,
                    rM, rM_true, rL, exact_mode, rSc0, rSc1);
                if constexpr (!kNoRedundBarS) {
                    if (t + 1 < num_blocks) __ppu_barrier_arrive(s, 512, kTsmBarFc);
                }
                stage = adv_stage(s, 1);
            }
            const int last_s = adv_stage(stage, 2);
            wg0_finalize_stats_tsm<H_Q_STATIC>(params, h_offset, q_ring, smem, tid_wg, rM, rM_true, rL);
            __ppu_barrier_arrive(last_s, 512, kTsmBarFc);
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
        TiledMmaPV mma_pv;
        Tensor rO_lo = partition_fragment_C(mma_pv, Shape<_64, _256>{});
        Tensor rO_hi = partition_fragment_C(mma_pv, Shape<_64, _256>{});

        int base_stage = 0, q_ring_iter = 0;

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

            const int seqlen_k = __ppu_read_firstlane(params.s_kv <= 0 ? 0 : max(0,
                params.topk_len_ptr != nullptr ? min(params.topk, __ldg(params.topk_len_ptr + batch_idx)) : params.topk));
            const int num_blocks = __ppu_read_firstlane((seqlen_k + 63) >> 6);
            if (__builtin_expect(num_blocks == 0, 0)) {
                write_empty_row<FUSED, OUT_FMT, PER_TOKEN_SCALE, H_Q_STATIC>(params, batch_idx, h_offset, tid_wg);
                continue;
            }

            const int* idx_row = params.indices_ptr + int64_t(batch_idx) * params.stride_indices_s_q;
            const int q_ring = __ppu_read_firstlane(q_ring_iter & 3);
            int next_b = 0, next_sk = 0;
            bool do_xquery = false;
            const int* next_idx_row = nullptr;
            if (num_blocks >= 3 && has_next) {
                next_b = next_b_val;
                next_sk = __ppu_read_firstlane(params.s_kv <= 0 ? 0 : max(0,
                    params.topk_len_ptr != nullptr ? min(params.topk, __ldg(params.topk_len_ptr + next_b)) : params.topk));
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

            {
                const int s = stage;
                const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                if (num_blocks > 3) prefetch_idx_row(idx_row, 3, seqlen_k, tid_wg, pre_kv);
                else if (do_xquery) prefetch_idx_row(next_idx_row, 0, next_sk, tid_wg, pre_kv);
                if constexpr (kNoRedundBarS) {
                    if (num_blocks == 1) __ppu_barrier_sync(s, 512, kConsBarFc);
                    else                 __ppu_barrier_sync(13, 512, kConsBarFc);
                } else {
                    __ppu_barrier_sync(s, 512, kConsBarFc);
                    if (num_blocks > 1) __ppu_barrier_sync(13, 512, kConsBarFc);
                }
                wg1_pv_full_512<false>(p_off, s_off, smem.sScale[s], 0u, rO_lo, rO_hi, tid_wg);
                if (num_blocks > 3) {
                    __ppu_barrier_sync(7, 256, kConsBarFc);
                    issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, k_dst_t8_lane, s_off,
                        smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                    has_inflight = true; inflight_s = s;
                } else if (do_xquery && num_blocks == 3) {
                    __ppu_barrier_sync(7, 256, kConsBarFc);
                    issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, k_dst_t8_lane, s_off,
                        smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                    has_inflight = true; inflight_s = s;
                } else if (num_blocks > 1) {
                    __ppu_barrier_arrive(3 + s, 512, kTsmBarFc);
                } else {
                    __ppu_barrier_sync(7, 256, kConsBarFc);
                }
                b_last = s; stage = adv_stage(s, 1);
            }

            const int hot_end = __ppu_read_firstlane(num_blocks > 4 ? (num_blocks - 3) : 1);
            #pragma unroll 1
            #pragma clang loop licm(disable)
            for (int t = 1; t < hot_end; ++t) {
                const int s = __ppu_read_firstlane(stage);
                const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                prefetch_idx_row(idx_row, t + 3, seqlen_k, tid_wg, pre_kv);
                if constexpr (!kNoRedundBarS) __ppu_barrier_sync(s, 512, kConsBarFc);
                __ppu_barrier_sync(13, 512, kConsBarFc);
                const uint32_t need_sc = smem.sNeedScale[s];
                wg1_pv_full_512<true>(p_off, s_off, smem.sScale[s], need_sc, rO_lo, rO_hi, tid_wg);
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                __ppu_barrier_arrive(__ppu_read_firstlane(3 + inflight_s), 512, kTsmBarFc);
                __ppu_barrier_sync(7, 256, kConsBarFc);
                issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, k_dst_t8_lane, s_off,
                    smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                inflight_s = s;
                b_last = s; stage = adv_stage(s, 1);
            }
            #pragma unroll 1
            #pragma clang loop licm(disable)
            for (int t = hot_end; t < num_blocks; ++t) {
                const int s = __ppu_read_firstlane(stage);
                const uint32_t s_off = __ppu_read_firstlane(s * kBankStride);
                const uint32_t p_off = __ppu_read_firstlane(kSPBase + s * kSPStride);
                if (do_xquery && t + 3 == num_blocks) prefetch_idx_row(next_idx_row, 0, next_sk, tid_wg, pre_kv);
                if constexpr (kNoRedundBarS) {
                    if (t + 1 == num_blocks) __ppu_barrier_sync(s, 512, kConsBarFc);
                    else                     __ppu_barrier_sync(13, 512, kConsBarFc);
                } else {
                    __ppu_barrier_sync(s, 512, kConsBarFc);
                    if (t + 1 < num_blocks) __ppu_barrier_sync(13, 512, kConsBarFc);
                }
                const uint32_t need_sc = smem.sNeedScale[s];
                wg1_pv_full_512<true>(p_off, s_off, smem.sScale[s], need_sc, rO_lo, rO_hi, tid_wg);

                if (t + 1 == num_blocks) __ppu_barrier_sync(7, 256, kConsBarFc);
                if (has_inflight) {
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __ppu_barrier_arrive(__ppu_read_firstlane(3 + inflight_s), 512, kTsmBarFc);
                    has_inflight = false;
                }
                if (do_xquery && t + 3 == num_blocks) {
                    __ppu_barrier_sync(7, 256, kConsBarFc);
                    issue_kv_from_idx<HEAD_DIM, KV_I64>(params, k_dst_lane, k_dst_t8_lane, s_off,
                        smem.sValid[s], &smem.sHasInvalid[s], tid_wg, pre_kv);
                    has_inflight = true; inflight_s = s;
                } else if (t + 1 < num_blocks) {
                    __ppu_barrier_arrive(__ppu_read_firstlane(3 + s), 512, kTsmBarFc);
                }
                b_last = s; stage = adv_stage(s, 1);
            }

            if constexpr (FUSED && PER_TOKEN_SCALE) {
                wg1_channel4096_prepare<kApplyORope>(rO_lo, rO_hi, q_ring, smem, tid_wg);
            }

            const uint32_t o_off = __ppu_read_firstlane(b_last * kBankStride);
            const int free_bar   = __ppu_read_firstlane(3 + b_last);
            float group_scale_inv = 1.0f;

            wg1_epilogue_half<0, HEAD_DIM, FUSED, OUT_FMT, PER_TOKEN_SCALE, H_Q_STATIC>(
                rO_lo, o_off, free_bar, q_ring, smem, params, batch_idx, h_offset, group_scale_inv, tid_wg);
            wg1_epilogue_half<1, HEAD_DIM, FUSED, OUT_FMT, PER_TOKEN_SCALE, H_Q_STATIC>(
                rO_hi, o_off, free_bar, q_ring, smem, params, batch_idx, h_offset, group_scale_inv, tid_wg);

            base_stage = stage;
            q_ring_iter = __ppu_read_firstlane(q_ring_iter + 1);
        }
    };

    if (__builtin_expect(wg_id == 0, 1)) { run_wg0(); }
    else                                 { run_wg1(); }
}

#endif // ACOMPUTE_VERSION >= 10500

template <int HeadDim, bool EnableNorm, OutputFormat OutFmt,
          bool PerTokenScale, int Heads, bool KvI64 = false>
__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_prefill_wipc_kernel(
    __grid_constant__ const WipcParams params) {
#if ACOMPUTE_VERSION >= 10500
    wipc_prefill_body<HeadDim, true, EnableNorm, OutFmt, PerTokenScale, Heads, KvI64>(params);
#endif
}

template <int HeadDim, bool EnableNorm, OutputFormat OutFmt,
          bool PerTokenScale, int Heads, bool KvI64 = false>
inline void launch_fused_prefill_wipc_impl(const FusedParams& p) {
    using Plan = WipcSmemPlan<HeadDim, true, EnableNorm, PerTokenScale, Heads>;
    constexpr size_t bytes = sizeof(Plan);
    auto kernel = &fused_norm_rope_attn_rope_cast_prefill_wipc_kernel<
        HeadDim, EnableNorm, OutFmt, PerTokenScale, Heads, KvI64>;
    const int device = get_current_device();
    configure_wipc_smem_once<HeadDim, true, EnableNorm, OutFmt, PerTokenScale, Heads, KvI64>(
        kernel, bytes, device);
    const int grid_q = int(std::min<int64_t>(int64_t(p.s_q) * (Heads / 64), get_num_sm(device)));
    kernel<<<dim3(grid_q, 1, 1), 512, bytes, p.stream>>>(make_wipc_fused_params(p));
    CHECK_CUDA_KERNEL_LAUNCH();
}

template <int HeadDim, bool EnableNorm, OutputFormat OutFmt, bool PerTokenScale, int Heads>
inline void launch_fused_prefill_wipc(const FusedParams& p) {
    if (wipc_kv_needs_i64<HeadDim>(p.s_kv, p.stride_kv_s_kv))
        launch_fused_prefill_wipc_impl<HeadDim, EnableNorm, OutFmt, PerTokenScale, Heads, true>(p);
    else
        launch_fused_prefill_wipc_impl<HeadDim, EnableNorm, OutFmt, PerTokenScale, Heads, false>(p);
}

} // namespace flashmla::sparse_prefill::wipc
