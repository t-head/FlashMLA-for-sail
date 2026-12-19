// =============================================================================
// Based on the accepted C5.17 source:
//   commit: c6f41064b31305e21a94555a3e688192052b0acb
//   source MD5: 519cca234ec6cfff4de429ff7450fce5
// The BF16 M64 pipeline is retained, with D576 shared-memory lifetime fixes.
// sparse_decode_wg_hs64.cuh
//
// Sparse decode warp-interleave (T2) variant, forked from
// csrc/flash_splitkv/splitkv_mla.cu. Reuses the double-warpgroup ping-pong
// skeleton; sparse-specific parts are the Q/K-load layer (cp.async + indices
// indirection) and the indices-driven mask.
// =============================================================================

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <type_traits>
#include <hggc_runtime.h>
#include <hggc_pipeline.h>

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>

#include "decode/sparse/sparse_decode_wg.h"
#include "decode/sparse/v32_compact.cuh"
#include "kerutils/host/hardware_info.h"
#include "kerutils/common/common.h"
#include "kerutils/common/api_compat.h"
#include "decode/sparse/sparse_decode_wg_traits.h"
#include "kerutils/device/ppu/dequant.cuh"
#include "acc_vreg_fraga.h"
#include "ppuxx/decode/combine/combine.h"

namespace cute {
template<int CachePolicy, class Word = uint128_t>
struct HS64_CP_ASYNC_ZFILL {};

// D576 retains explicit L2 hints but omits the real-copy prefetch-size hint.
using HS64_CP_ASYNC_NO_PREF128_ZFILL = HS64_CP_ASYNC_ZFILL<1>;

template<int CachePolicy, class Word>
struct Copy_Traits<HS64_CP_ASYNC_ZFILL<CachePolicy, Word>>
    : Copy_Traits<PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<Word>> {
    CUTE_HOST_DEVICE constexpr Copy_Traits with(bool valid) const {
        Copy_Traits traits;
        traits.pred = valid;
        return traits;
    }

    template <class TS, class SLayout, class TD, class DLayout>
    CUTE_HOST_DEVICE friend void copy_unpack(
        Copy_Traits const& traits,
        Tensor<TS, SLayout> const& src, Tensor<TD, DLayout>& dst) {
        static_assert(is_gmem<TS>::value && is_smem<TD>::value);
        Tensor rS = recast<Word>(src);
        Tensor rD = recast<Word>(dst);
        CUTE_STATIC_ASSERT_V(size(rS) == Int<1>{});
        CUTE_STATIC_ASSERT_V(size(rD) == Int<1>{});
#if defined(CUTE_ARCH_CP_ASYNC_PPU_ENABLED) || defined(CUTE_ARCH_CP_ASYNC_SM80_ENABLED)
        // SDK zfill counts the bytes to clear, not the bytes to copy.
        __ppu_pipeline_memcpy_async_zfill(
            &rD[0], &rS[0], sizeof(Word),
            traits.pred ? 0 : sizeof(Word), CachePolicy);
#else
        CUTE_RUNTIME_ASSERT("HS64 async copy requires PPU support");
#endif
    }
};

// HS64 K-only atom: preserve the original descriptor and bit layouts.
struct HS64_TSM_K_UNIT16 {
    CUTE_HOST_DEVICE static void copy(
        void* dst, void* base, unsigned coord_w, unsigned coord_h,
        unsigned cube = 0, unsigned stage = 0) {
#if defined(__HGGC_ARCH__) && ACOMPUTE_VERSION >= 10500
        const uint32_t base_units = static_cast<uint32_t>(
            reinterpret_cast<uintptr_t>(base) >> 4);
        const uint32_t unit_offset =
            512u * (cube + stage) + coord_h * 8u + (coord_w >> 3);
        const uint32_t units = base_units + unit_offset;
        PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, false>()(
            reinterpret_cast<int*>(dst), static_cast<int>(units), 64, 1, 0);
#else
        CUTE_RUNTIME_ASSERT("HS64 K unit address requires PPU1.5");
#endif
    }
};

template <>
struct Copy_Traits<HS64_TSM_K_UNIT16>
    : Copy_Traits<PPU_TSM_LD_SWZL<cutlass::bfloat16_t, 64, 64, true, false, 1>> {
    template <class Coord, int... Is>
    CUTE_HOST_DEVICE void unpack(
        void* dst, void* base, Coord const& coord, seq<Is...>) const {
        HS64_TSM_K_UNIT16::copy(dst, base, static_cast<unsigned>(get<Is>(coord))...);
    }
    template <class TS, class LS, class TD, class LD>
    CUTE_HOST_DEVICE friend void copy_unpack(
        Copy_Traits const& traits, Tensor<TS, LS> const& src, Tensor<TD, LD>& dst) {
        static_assert(is_mix_iterator<typename TS::iterator>::value);
        traits.unpack(raw_pointer_cast(dst.data()), src.data().ptr_.get(),
                      src.data().coord_, tuple_seq<decltype(src.data().coord_)>{});
    }
};
}  // namespace cute

namespace flashmla::dsa::hs64 {

// Worklist ownership does not imply packed KV addressing.
enum class Hs64Worklist { Single, Batch, Flat };
template<int MainCapacity, Hs64Worklist Worklist, int Arch = 89, bool FloatKV = true>
struct Hs64PackedDecode : Hs64Traits<512, true, Arch, true, true> {
    static constexpr bool kV41FloatKV = FloatKV;
};
struct Hs64PackedFp8ExtraDecode : Hs64Traits<512, true, 89, true, false> {};
template<int MainCapacity, Hs64Worklist W>
struct Hs64PackedFp8ExtraWorklist : Hs64PackedFp8ExtraDecode {};
template<Hs64Worklist W>
struct Hs64V40CompleteDecode : Hs64V40Traits {};

template<typename T> inline constexpr bool kV40CompleteQueries = false;
template<Hs64Worklist W>
inline constexpr bool kV40CompleteQueries<Hs64V40CompleteDecode<W>> = true;
template<typename T, typename = void> inline constexpr bool kV40PackedStaging = false;
template<typename T>
inline constexpr bool kV40PackedStaging<T, std::void_t<decltype(T::kV40PackedStaging)>> = T::kV40PackedStaging;
template<typename T, typename = void> inline constexpr bool kV40SwappedPages = false;
template<typename T>
inline constexpr bool kV40SwappedPages<T, std::void_t<decltype(T::kV40SwappedPages)>> = T::kV40SwappedPages;

template<typename T, bool UseExtra>
inline constexpr unsigned kV40PackedPageShift = UseExtra != kV40SwappedPages<T> ? 6 : 7;
template<typename T, bool UseExtra>
inline constexpr unsigned kV40PackedPageSize = 1u << kV40PackedPageShift<T, UseExtra>;

template<typename T, typename = void>
inline constexpr bool kV40FixedMain128 = false;

template<typename T>
inline constexpr bool kV40FixedMain128<T, std::void_t<decltype(T::kV40FixedMain128)>> =
    T::kV40FixedMain128;

template<typename T> inline constexpr int kPackedMain = 0;
template<int MainCapacity, Hs64Worklist W, int Arch, bool FloatKV>
inline constexpr int kPackedMain<Hs64PackedDecode<MainCapacity, W, Arch, FloatKV>> = MainCapacity;
template<> inline constexpr int kPackedMain<Hs64PackedFp8ExtraDecode> = 128;
template<int MainCapacity, Hs64Worklist W>
inline constexpr int kPackedMain<Hs64PackedFp8ExtraWorklist<MainCapacity, W>> = MainCapacity;
template<typename T> inline constexpr Hs64Worklist kWorklist = Hs64Worklist::Single;
template<int MainCapacity, Hs64Worklist W, int Arch, bool FloatKV>
inline constexpr Hs64Worklist kWorklist<Hs64PackedDecode<MainCapacity, W, Arch, FloatKV>> = W;
template<> inline constexpr Hs64Worklist kWorklist<Hs64PackedFp8ExtraDecode> = Hs64Worklist::Flat;
template<int MainCapacity, Hs64Worklist W>
inline constexpr Hs64Worklist kWorklist<Hs64PackedFp8ExtraWorklist<MainCapacity, W>> = W;
template<Hs64Worklist W>
inline constexpr Hs64Worklist kWorklist<Hs64V40CompleteDecode<W>> = W;

template<typename T> struct Hs64PackedExtraStep : T {};
template<typename T> inline constexpr int kPackedMain<Hs64PackedExtraStep<T>> = kPackedMain<T>;
template<typename T> inline constexpr bool kPackedExtraStep = false;
template<typename T> inline constexpr bool kPackedExtraStep<Hs64PackedExtraStep<T>> = true;

using namespace cute;

// SM80 simulated AIU storage rotates the four rows of each 16-column slab.
// Match M128's sim_cross_tid mapping: slab 0/1/2/3 uses bias 0/2/1/3.
__forceinline__ __device__ int hs64_sm80_store_row(int row, int col) {
    const int slab = (col / 16) & 3;
    const int bias = ((slab & 1) << 1) | (slab >> 1);
    return (row & ~3) | ((row + bias) & 3);
}

template<typename T>
__forceinline__ __device__ int hs64_store_thread(int tid) {
    if constexpr (T::kArch == 80) {
        return hs64_sm80_store_row(tid / 8, (tid & 7) * 8) * 8 + (tid & 7);
    } else {
        return tid;
    }
}

template<typename T, typename = void>
struct Hs64HasFusedHooks : std::false_type {};

template<typename T>
struct Hs64HasFusedHooks<T, std::void_t<decltype(T::kFusedHs64)>>
    : std::bool_constant<T::kFusedHs64> {};

template<typename T, typename = void> inline constexpr bool kHs64LegacyInt8 = false;
template<typename T>
inline constexpr bool kHs64LegacyInt8<T, std::void_t<decltype(T::kLegacyInt8)>> = T::kLegacyInt8;

template<typename T, typename = void> inline constexpr bool kHs64V32NativeSwa = false;
template<typename T>
inline constexpr bool kHs64V32NativeSwa<T, std::void_t<decltype(T::kV32NativeSwa)>> =
    T::kV32NativeSwa;

template<typename T, typename = void> inline constexpr bool kHs64V32PackedEven = false;
template<typename T>
inline constexpr bool kHs64V32PackedEven<T, std::void_t<decltype(T::kV32PackedEven)>> =
    T::kV32PackedEven;

template<typename T, typename = void> inline constexpr int kHs64V32PaddedPageShift = 7;
template<typename T>
inline constexpr int kHs64V32PaddedPageShift<T, std::void_t<decltype(T::kV32PaddedPageShift)>> =
    T::kV32PaddedPageShift;

template<typename T, typename = void> inline constexpr bool kHs64V32SyncEvenK8 = false;
template<typename T>
inline constexpr bool kHs64V32SyncEvenK8<T, std::void_t<decltype(T::kV32SyncEvenK8)>> =
    T::kV32SyncEvenK8;

template<typename T>
inline constexpr bool kHs64EarlyPHandshake = T::kQuantizedCache ||
    (kHs64V32PackedEven<T> && T::kArch == 89 && T::kHeadDim == 576 &&
     !T::kIsPrefill && T::kUsePv2x4 && T::kUsePairedCubes &&
     !T::kParkQ5Fragment && !T::kExtraFP4);

enum class Hs64V32OddPolicy { Default, CacheAll };

template<typename T, typename = void>
inline constexpr Hs64V32OddPolicy kHs64V32OddPolicy = Hs64V32OddPolicy::Default;
template<typename T>
inline constexpr Hs64V32OddPolicy kHs64V32OddPolicy<T, std::void_t<decltype(T::kV32OddPolicy)>> =
    T::kV32OddPolicy;

template<typename T>
inline constexpr bool kHs64FusedDirectQueries = [] {
    if constexpr (Hs64HasFusedHooks<T>::value || kHs64V32NativeSwa<T>)
        return T::kFusedDirectQueries;
    return false;
}();

template<typename T, typename = void>
inline constexpr bool kHs64SkipEmptyOddPrefill = false;

template<typename T>
inline constexpr bool kHs64SkipEmptyOddPrefill<T, std::void_t<decltype(T::kSkipEmptyOddPrefill)>> =
    T::kSkipEmptyOddPrefill;

template<typename T, typename = void>
inline constexpr int kHs64SwaQueryStride = 0;

template<typename T>
inline constexpr int kHs64SwaQueryStride<T, std::void_t<decltype(T::kSwaQueryStride)>> =
    T::kSwaQueryStride;

template<typename T>
inline constexpr bool kHs64FlexiblePacked = [] {
    if constexpr (Hs64HasFusedHooks<T>::value && kPackedMain<T> != 0) return T::kGenericPacked;
    return false;
}();

template<typename T>
inline constexpr bool kHs64FusedPackedFp4 = [] {
    if constexpr (Hs64HasFusedHooks<T>::value) return T::kFusedPackedFp4;
    return false;
}();

// Expose the same two-row iteration on either native C fragment. The index
// permutation folds at compile time; no lane shuffle or format conversion.
template<typename T, typename Tensor>
__forceinline__ __device__ decltype(auto) hs64_acc(Tensor &acc, int i) {
    if constexpr (T::kArch == 80) {
        return acc((i & ~6) | ((i & 2) << 1) | ((i & 4) >> 1));
    } else {
        return acc(i);
    }
}

template<typename T, typename Layout>
__forceinline__ __device__ auto hs64_convert_layout_acc_rowcol(Layout acc_layout)
{
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto atom_div = logical_divide(acc_layout, Shape<_4>{});
    if constexpr (T::kArch == 80) {
        return make_layout(make_layout(get<0, 1>(atom_div), get<1>(atom_div)),
                           make_layout(get<0, 0>(atom_div), get<2>(atom_div)));
    } else {
    auto row_div = logical_divide(atom_div, Shape<Shape<_2>>{});
    return make_layout(
        make_layout(get<0, 0, 1>(row_div), get<1>(row_div)),
        make_layout(get<0, 0, 0>(row_div),
                    make_layout(get<0, 1>(row_div), get<2>(row_div))));
    }
}

// Build tag printed once per kernel launch, for log attribution.
inline constexpr char kHs64BuildTag[] = "HS64_BF16_LOCAL_K_PIPELINE";
inline constexpr char kHs64V41BuildTag[] = "HS64_V41_WI2_QUANT";
inline constexpr char kHs64V40BuildTag[] = "HS64_V40_WI2_QUANT";

// Three independent Prefill queries share one CTA. Their output staging
// uses the retired second K bank so the next Q copy can overlap the epilogue.
template <typename T>
inline constexpr bool kHs64PrefillGroupedQueries =
    T::kIsPrefill && T::kGroupPrefillQueries && T::kArch == 89 &&
    (T::kHeadDim == 512 || (T::kHeadDim == 576 && !T::kMultiPrefillHeadTiles)) &&
    T::kIsCrossCut && T::kUseQkWeave && T::kUseEvenHighBank;
inline constexpr int kHs64PrefillQueriesPerCta = 3;

inline int hs64_grouped_prefill_grid_q(int queries, int sm_count) {
    const int groups = cute::ceil_div(queries, kHs64PrefillQueriesPerCta);
    return std::min(cute::ceil_div(groups, sm_count) * sm_count,
                    queries / (kHs64PrefillQueriesPerCta - 1));
}

// Isolated C30 type: only the new six-to-seven-wave H64 D512 band opts in.
// Retain the old trait names and three-query mapping for every other route.
template<int HeadDim, int Arch>
struct Hs64PrefillFourQueryTraits
    : public Hs64PrefillTraits<HeadDim, Arch, true, false> {
    static_assert(HeadDim == 512 && Arch == 89);
};

template<typename T>
inline constexpr bool kHs64PrefillFourQueryGroups = false;

template<int HeadDim, int Arch>
inline constexpr bool kHs64PrefillFourQueryGroups<
    Hs64PrefillFourQueryTraits<HeadDim, Arch>> = true;

template<typename T, typename KvOffset>
struct Hs64KvOffsetTraits : T {
    using kv_offset_t = KvOffset;
};
template<typename T, typename KvOffset>
inline constexpr int kPackedMain<Hs64KvOffsetTraits<T, KvOffset>> = kPackedMain<T>;
template<typename T, typename KvOffset>
inline constexpr Hs64Worklist kWorklist<Hs64KvOffsetTraits<T, KvOffset>> = kWorklist<T>;
template<typename T, typename KvOffset>
inline constexpr bool kV40CompleteQueries<Hs64KvOffsetTraits<T, KvOffset>> = kV40CompleteQueries<T>;
template<typename T, typename KvOffset>
inline constexpr bool kPackedExtraStep<Hs64KvOffsetTraits<T, KvOffset>> = kPackedExtraStep<T>;
template<typename T, typename KvOffset>
inline constexpr bool kHs64PrefillFourQueryGroups<Hs64KvOffsetTraits<T, KvOffset>> =
    kHs64PrefillFourQueryGroups<T>;

template<typename T>
struct Hs64RowUnitOffsetTraits : Hs64KvOffsetTraits<T, uint32_t> {
    static_assert(T::kV41FP8 && !T::kIsPrefill && kPackedMain<T> == 0 &&
                  !Hs64HasFusedHooks<T>::value);
};
template<typename T>
inline constexpr bool kHs64RowUnitOffsets = false;
template<typename T>
inline constexpr bool kHs64RowUnitOffsets<Hs64RowUnitOffsetTraits<T>> = true;

template<typename T, typename = void>
inline constexpr bool kHs64HeadSplit = false;
template<typename T>
inline constexpr bool kHs64HeadSplit<T, std::void_t<decltype(T::kHeadSplit)>> =
    T::kHeadSplit;

template<typename Visit>
__device__ __forceinline__ int hs64_visit_packed_kv_pairs(int first, int end, Visit visit) {
    #pragma unroll 1
    for (; first + 2 < end; first += 2) visit(first);
    return first;
}

namespace head_split {
template<typename T, bool PreloadCaScales = false, bool AlignedQueryInputs = false,
         bool DeeperQkPipeline = false, bool SmallCaSingleTail = false>
__device__ __forceinline__ void run_query(
    const typename T::FusedParams &params, int query, char *workspace);
}

// WG1 owns both odd-K copy groups on SM89 D512 prefill and full-tile decode,
// and on D576. WG0 publishes completion of its old odd-low PV readers first.
template <typename T>
inline constexpr bool kHs64LocalOddLow =
    T::kHasExtraKTile || T::kQuantizedCache || ((T::kIsPrefill || !T::kGuardIndices) &&
                         T::kArch == 89 && T::kHeadDim == 512 &&
                         T::kIsCrossCut && T::kUseQkWeave && T::kUseEvenHighBank);

// Each lane reads its partner N-warp's maximum after the existing shared
// exchange, avoiding the lane-leader load and broadcast on these paths.
template <typename T>
inline constexpr bool kHs64DirectPeerMax =
    ((kHs64PrefillGroupedQueries<T> && !T::kMultiPrefillHeadTiles) ||
     ((!Hs64HasFusedHooks<T>::value || kHs64V32PackedEven<T>) &&
      !T::kIsPrefill && T::kArch == 89 && T::kHeadDim == 576));

enum class Hs64BarrierScope : unsigned { Rendezvous = 0, Shared = 15 };

template<Hs64BarrierScope Scope>
__forceinline__ __device__ void hs64_scoped_barrier_sync(int id, int count) {
    __ppu_barrier_sync(id, count, static_cast<unsigned>(Scope));
}

// TSM descriptors and uniform branches use a scalar register on PPU.
template<typename T>
__forceinline__ __device__ T hs64_warp_uniform(T value) {
    return __builtin_ppu_to_uniform_b32(value);
}

// Shared max/scale/P publication needs TSM ordering and the full rendezvous.
// D576 scopes these exchanges independently of pending VMEM operations;
// K completion, buffer-reader drains, and global-output barriers remain explicit.
template <typename T>
__forceinline__ __device__ void hs64_shared_exchange_sync(int id, int count) {
    if constexpr (T::kHasExtraKTile) {
        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(id, count);
    } else {
        cutlass::arch::NamedBarrier::sync(
            count, static_cast<cutlass::arch::ReservedNamedBarriers>(id));
    }
}


// Here we use MAX_INIT_VAL_SM to initialize sM, and MAX_INIT_VAL for masking
// The reason is that, we need to calculate new_max = max(sM(row_idx), cur_max*scale_softmax_log2)
// so we must guarantee that MAX_INIT_VAL*scale_softmax_log2 < MAX_INIT_VAL_SM
static constexpr float MAX_INIT_VAL_SM = -1e30f;
static constexpr float MAX_INIT_VAL = -1e33f;

// Grouped H64 D512 uses the same raw ballot layout as D576.
template <typename T>
inline constexpr bool kHs64RawValidGrouped =
    (kHs64PrefillGroupedQueries<T> && !T::kMultiPrefillHeadTiles && T::kHeadDim == 512)
    || kV40PackedStaging<T>;

template <typename T>
inline constexpr bool kHs64RawValidity =
    T::kHasExtraKTile || kHs64RawValidGrouped<T>;

template <typename T, typename TensorVI>
__forceinline__ __device__ int hs64_load_valid(
    TensorVI &smem_valid_indices, int valid_indices_buf, int token_idx) {
    if constexpr (kHs64RawValidity<T>) {
        const unsigned owner = (static_cast<unsigned>(token_idx) >> 2) & 7u;
        const unsigned bits = smem_valid_indices(valid_indices_buf, owner);
        const unsigned shift = (static_cast<unsigned>(token_idx) & 3u) * 8u
                             + (static_cast<unsigned>(token_idx) >> 5) * 4u;
        return (bits >> shift) & 1u;
    } else {
        unsigned int bits = smem_valid_indices(valid_indices_buf, token_idx >> 2);
        return (bits >> (token_idx & 3)) & 1u;
    }
}

template <typename T, typename TensorVI>
__forceinline__ __device__
void
hs64_load_valid_pair(
    TensorVI &smem_valid_indices, int valid_indices_buf, int token_idx,
    int &valid0, int &valid1) {
    if constexpr (T::kArch == 80) {
        valid0 = hs64_load_valid<T>(smem_valid_indices, valid_indices_buf, token_idx);
        valid1 = hs64_load_valid<T>(smem_valid_indices, valid_indices_buf, token_idx + 4);
    } else if constexpr (kHs64RawValidity<T>) {
        const unsigned owner = (static_cast<unsigned>(token_idx) >> 2) & 7u;
        const unsigned bits = smem_valid_indices(valid_indices_buf, owner);
        const unsigned shift = (static_cast<unsigned>(token_idx) & 3u) * 8u
                             + (static_cast<unsigned>(token_idx) >> 5) * 4u;
        valid0 = (bits >> shift) & 1u;
        valid1 = (bits >> (shift + 8)) & 1u;
    } else {
        unsigned int bits = smem_valid_indices(valid_indices_buf, token_idx >> 2);
        int shift = token_idx & 3;
        valid0 = (bits >> shift) & 1u;
        valid1 = (bits >> (shift + 1)) & 1u;
    }
}

// Natural warp order: two scalar ballots cover both copy waves.
template <typename T, typename TensorVI>
__forceinline__ __device__ void hs64_load_valid_quad(
    TensorVI &smem_valid_indices, int buf, int lane4, int warp_n, int (&valid)[8]) {
    static_assert(kHs64RawValidity<T> && T::kValidWords == 16);
    static_assert(offsetof(typename T::SharedMemoryPlan, smem_valid_indices) % 16 == 0);
    if constexpr (T::kArch == 80) {
        CUTLASS_PRAGMA_UNROLL
        for (int cg = 0; cg < 4; ++cg) {
            const int base = (cg / 2) * 32 + warp_n * 16 + (cg % 2) * 8 + lane4;
            hs64_load_valid_pair<T>(smem_valid_indices, buf, base,
                                   valid[2 * cg], valid[2 * cg + 1]);
        }
    } else {
    const unsigned first_word = static_cast<unsigned>(warp_n) * 4u
                              + (static_cast<unsigned>(lane4) >> 1);
    const unsigned words[2] = {smem_valid_indices(buf, first_word),
                               smem_valid_indices(buf, first_word + 2u)};
    const unsigned shift = (static_cast<unsigned>(lane4) & 1u) * 16u;
    CUTLASS_PRAGMA_UNROLL
    for (int cg = 0; cg < 4; ++cg) {
        valid[2 * cg] = (words[cg & 1] >> (shift + (cg / 2) * 4)) & 1u;
        valid[2 * cg + 1] = (words[cg & 1] >> (shift + (cg / 2) * 4 + 8)) & 1u;
    }
    }
}

template <int AtomLayoutM = 8>
__forceinline__ __device__ int get_AorC_row_idx(int local_row_idx, int idx_in_warpgroup)
{
    // In the layout of fragment A and fragment C during WGMMA, data each thread holds resides in two particular rows. This function converts the local_row_idx (0~2) to the actual row_idx
    // You may refer to this link for the detailed layout: https://docs.nvidia.com/cuda/parallel-thread-execution/#wgmma-64n16-a
    int row_idx = ((idx_in_warpgroup / 32) % AtomLayoutM) * 16 + local_row_idx * 8 + (idx_in_warpgroup % 32 / 4);
    return row_idx;
}

template <typename T>
__forceinline__ __device__ int get_PV_row_idx(int local_row_idx, int idx_in_warpgroup)
{
    const int warp_m = (idx_in_warpgroup / 32) % T::kPvAtomLayoutM;
    const int lane_row = (idx_in_warpgroup % 32) / 4;
    return warp_m * 16 + lane_row + (local_row_idx & 1) * 8
           + (local_row_idx / 2) * (16 * T::kPvAtomLayoutM);
}

template <typename To_type, typename Engine, typename Layout>
inline __device__ auto convert_acc(Tensor<Engine, Layout> const &tensor)
{
    using From_type = typename Engine::value_type;
    constexpr int numel = decltype(size(tensor))::value;
    NumericArrayConverterPPU<To_type, From_type, numel> convert_op;
    // convert_op returns frag from reinterpret_cast of tensor data
    auto frag = convert_op(*reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()));
    return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// PPU: shared memory not support init by zero, need clear if not align.
template <bool Is_even_MN = true, bool Is_even_K = true, bool Clear_OOB_MN = true, bool Clear_OOB_K = true,
          typename TiledCopy, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
__forceinline__ __device__ void copy(TiledCopy tiled_copy, Tensor<Engine0, Layout0> const &S,
                                     Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
                                     Tensor<Engine3, Layout3> const &predicate_K, const int max_MN = 0)
{

    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});

    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D)); // MMA
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D)); // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D)); // MMA_K
    // There's no case where !Clear_OOB_K && Clear_OOB_MN
    static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
#pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        if (Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN) {
#pragma unroll
            for (int k = 0; k < size<2>(S); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    cute::copy(tiled_copy, S(_, m, k), D(_, m, k));
                } else if (Clear_OOB_K) {
                    cute::clear(D(_, m, k));
                }
            }
        } else if (Clear_OOB_MN) {
            cute::clear(D(_, m, _));
        }
    }
}

// Adapted from https://github.com/Dao-AILab/flash-attention/blob/cdaf2de6e95cb05400959b5ab984f66e4c7df317/hopper/utils.h
// * Copyright (c) 2024, Tri Dao.
struct Wg1ScaleCache {
    float row0;
    float row1;
    float sum0;
    float sum1;
};

struct Wg0SoftmaxSums {
    float row0;
    float row1;
};

template <
    typename Tensor0, typename Tensor1,
    typename Tensor2, typename TiledMma>
__forceinline__ __device__ void gemm(Tensor2 &tCrC, Tensor0 const &tCrA, Tensor1 const &tCrB, TiledMma &tiled_mma)
{
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(tCrC)); // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB)); // MMA_K
#pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), tCrC);
    }
}

__forceinline__ __device__ void kernel_sleep_ns()
{
    __nanosleep(1);
}

template <typename T>
__forceinline__ __device__ void kernel_k_wait_sleep_ns()
{
    if constexpr (T::kIsCrossCut && T::kUseQkWeave) {
        __nanosleep(4);
        return;
    }
    __nanosleep(1);
}

// Save the exact paired-Q5 A-fragment image before raw Q4..Q7 is reused.
// WG0's first 128 threads own the stores; both WGs restore after bar3.
template <typename T, bool STORE, typename ER, typename LR, typename ES, typename LS>
__forceinline__ __device__ void hs64_park_q5_fragment(
    Tensor<ER, LR> &rQ, Tensor<ES, LS> const &sQ, int idx_in_warpgroup)
{
    static_assert(T::kParkQ5Fragment && T::kAtomLayoutM == 4);
    using Plan = typename T::SharedMemoryPlan;
    static_assert(offsetof(Plan, smem_sQ) == 0);
    static_assert(offsetof(Plan, smem_parked_q5) == 221184);
    CUTE_STATIC_ASSERT_V(size(rQ) == Int<32>{});
    auto words = recast<cute::uint128_t>(rQ);
    CUTE_STATIC_ASSERT_V(size(words) == Int<4>{});
    auto* image = reinterpret_cast<cute::uint128_t*>(
        cute::raw_pointer_cast(sQ.data()) +
        offsetof(Plan, smem_parked_q5) / sizeof(typename T::InputT));
    const int unique_thread = idx_in_warpgroup % 128;
    CUTLASS_PRAGMA_UNROLL
    for (int slice = 0; slice < 4; ++slice) {
        if constexpr (STORE) {
            cute::UniversalCopy<cute::uint128_t>::copy(
                words(slice), image[slice * 128 + unique_thread]);
        } else {
            cute::UniversalCopy<cute::uint128_t>::copy(
                image[slice * 128 + unique_thread], words(slice));
        }
    }
}

// Wait for one KV-tile to be ready, and then calculate P += Q K^T for one Q-tile (BLOCK_SIZE_Mx64) and one KV-tile (PAGE_BLOCK_SIZEx64)
// The Q-tile should be in shared memory
template <
    typename T,
    typename TiledMMA,
    typename TiledCopyA,
    typename TiledCopyB,
    typename ThrCopyA,
    typename ThrCopyB,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2,
    typename Engine3, typename Layout3,
    typename Engine4, typename Layout4>
__forceinline__ __device__ void qkt_gemm_one_tile_sQ(
    TiledMMA &tiled_mma,
    TiledCopyA &smem_tiled_copy_Q,
    TiledCopyB &smem_tiled_copy_K,
    ThrCopyA &smem_thr_copy_Q,
    ThrCopyB &smem_thr_copy_K,
    Tensor<Engine0, Layout0> const &sQ_tiled,         // (MMA, 1, 4)
    Tensor<Engine1, Layout1> const &thr_mma_sQ_tile,  // (MMA, 1, 4)
    Tensor<Engine2, Layout2> const &sKV_tiled,        // (MMA, 1, 4)
    Tensor<Engine3, Layout3> const &thr_mma_sKV_tile, // (MMA, 1, 4)
    Tensor<Engine4, Layout4> &rP,                     // ((2, 2, 8), 1, 1)
    int idx_in_warpgroup)
{
    ThrMMA thr_mma = tiled_mma.get_slice(idx_in_warpgroup);
    if constexpr (T::kIsCrossCut && T::kUseQkWeave) {
        constexpr int kReductionSlices = 4;
        auto sQ_seed = local_tile(
            sQ_tiled, Shape<Int<T::BLOCK_SIZE_M>, _16>{}, Coord<_0, _0>{});
        auto sK_seed = local_tile(
            sKV_tiled, Shape<Int<T::kBlockN>, _16>{}, Coord<_0, _0>{});
        Tensor rQ0 = thr_mma.partition_fragment_A(sQ_seed);
        Tensor rQ1 = thr_mma.partition_fragment_A(sQ_seed);
        Tensor rQ2 = thr_mma.partition_fragment_A(sQ_seed);
        Tensor rQ3 = thr_mma.partition_fragment_A(sQ_seed);
        Tensor rK0 = thr_mma.partition_fragment_B(sK_seed);
        Tensor rK1 = thr_mma.partition_fragment_B(sK_seed);
        Tensor rK2 = thr_mma.partition_fragment_B(sK_seed);
        Tensor rK3 = thr_mma.partition_fragment_B(sK_seed);
        Tensor cQ0 = smem_thr_copy_Q.retile_D(rQ0);
        Tensor cQ1 = smem_thr_copy_Q.retile_D(rQ1);
        Tensor cQ2 = smem_thr_copy_Q.retile_D(rQ2);
        Tensor cQ3 = smem_thr_copy_Q.retile_D(rQ3);
        Tensor cK0 = smem_thr_copy_K.retile_D(rK0);
        Tensor cK1 = smem_thr_copy_K.retile_D(rK1);
        Tensor cK2 = smem_thr_copy_K.retile_D(rK2);
        Tensor cK3 = smem_thr_copy_K.retile_D(rK3);
        CUTE_STATIC_ASSERT_V(size<0>(thr_mma_sQ_tile) == size<0>(cQ0));
        CUTE_STATIC_ASSERT_V(size<1>(thr_mma_sQ_tile) == size<1>(cQ0));
        CUTE_STATIC_ASSERT_V(size<2>(thr_mma_sQ_tile) == Int<kReductionSlices>{});
        CUTE_STATIC_ASSERT_V(size<2>(cQ0) == _1{});
        CUTE_STATIC_ASSERT_V(size<0>(thr_mma_sKV_tile) == size<0>(cK0));
        CUTE_STATIC_ASSERT_V(size<1>(thr_mma_sKV_tile) == size<1>(cK0));
        CUTE_STATIC_ASSERT_V(size<2>(thr_mma_sKV_tile) == Int<kReductionSlices>{});
        CUTE_STATIC_ASSERT_V(size<2>(cK0) == _1{});

        auto load0 = [&](auto k) {
            cute::copy(smem_tiled_copy_Q, thr_mma_sQ_tile(_, _, k), cQ0(_, _, _0{}));
            cute::copy(smem_tiled_copy_K, thr_mma_sKV_tile(_, _, k), cK0(_, _, _0{}));
        };
        auto load1 = [&](auto k) {
            cute::copy(smem_tiled_copy_Q, thr_mma_sQ_tile(_, _, k), cQ1(_, _, _0{}));
            cute::copy(smem_tiled_copy_K, thr_mma_sKV_tile(_, _, k), cK1(_, _, _0{}));
        };
        auto load2 = [&](auto k) {
            cute::copy(smem_tiled_copy_Q, thr_mma_sQ_tile(_, _, k), cQ2(_, _, _0{}));
            cute::copy(smem_tiled_copy_K, thr_mma_sKV_tile(_, _, k), cK2(_, _, _0{}));
        };
        auto load3 = [&](auto k) {
            cute::copy(smem_tiled_copy_Q, thr_mma_sQ_tile(_, _, k), cQ3(_, _, _0{}));
            cute::copy(smem_tiled_copy_K, thr_mma_sKV_tile(_, _, k), cK3(_, _, _0{}));
        };
        load0(_0{});
        load1(_1{});
        load2(_2{});
        load3(_3{});
        cute::gemm(tiled_mma, cQ0(_, _, _0{}), cK0(_, _, _0{}), rP);
        cute::gemm(tiled_mma, cQ1(_, _, _0{}), cK1(_, _, _0{}), rP);
        cute::gemm(tiled_mma, cQ2(_, _, _0{}), cK2(_, _, _0{}), rP);
        cute::gemm(tiled_mma, cQ3(_, _, _0{}), cK3(_, _, _0{}), rP);
        return;
    }
    Tensor rQ = thr_mma.partition_fragment_A(sQ_tiled);
    Tensor rK = thr_mma.partition_fragment_B(sKV_tiled);

    Tensor rQ_copy_view = smem_thr_copy_Q.retile_D(rQ);
    CUTE_STATIC_ASSERT_V(size<1>(thr_mma_sQ_tile) == size<1>(rQ_copy_view)); // M

    Tensor rK_copy_view = smem_thr_copy_K.retile_D(rK);
    CUTE_STATIC_ASSERT_V(size<1>(thr_mma_sKV_tile) == size<1>(rK_copy_view)); // M

    cute::copy(smem_tiled_copy_Q, thr_mma_sQ_tile, rQ_copy_view);

    cute::copy(smem_tiled_copy_K, thr_mma_sKV_tile, rK_copy_view);

    cute::gemm(tiled_mma, rQ_copy_view(_, _, _0{}), rK_copy_view(_, _, _0{}), rP);
    cute::gemm(tiled_mma, rQ_copy_view(_, _, _1{}), rK_copy_view(_, _, _1{}), rP);
    cute::gemm(tiled_mma, rQ_copy_view(_, _, _2{}), rK_copy_view(_, _, _2{}), rP);
    cute::gemm(tiled_mma, rQ_copy_view(_, _, _3{}), rK_copy_view(_, _, _3{}), rP);
}

template <
    typename TiledMMA,
    typename TiledCopy,
    typename ThrCopy,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2,
    typename Engine3, typename Layout3>
__forceinline__ __device__ void qkt_gemm_one_tile_rQ(
    TiledMMA &tiled_mma,
    TiledCopy &smem_tiled_copy_K,
    ThrCopy &smem_thr_copy_K,
    Tensor<Engine0, Layout0> const &thr_mma_rQ_tile,  // (MMA, 1, 4)
    Tensor<Engine1, Layout1> const &sKV_tiled,        // (MMA, 1, 4)
    Tensor<Engine2, Layout2> const &thr_mma_sKV_tile, // (MMA, 1, 4)
    Tensor<Engine3, Layout3> &rP,                     // ((2, 2, 8), 1, 1)
    int idx_in_warpgroup)
{
    ThrMMA thr_mma = tiled_mma.get_slice(idx_in_warpgroup);
    Tensor rK = thr_mma.partition_fragment_B(sKV_tiled);
    Tensor rK_copy_view = smem_thr_copy_K.retile_D(rK);
    CUTE_STATIC_ASSERT_V(size<1>(thr_mma_sKV_tile) == size<1>(rK_copy_view)); // M

    cute::copy(smem_tiled_copy_K, thr_mma_sKV_tile, rK_copy_view);

    cute::gemm(tiled_mma, thr_mma_rQ_tile(_, _, _0{}), rK_copy_view(_, _, _0{}), rP);
    cute::gemm(tiled_mma, thr_mma_rQ_tile(_, _, _1{}), rK_copy_view(_, _, _1{}), rP);
    cute::gemm(tiled_mma, thr_mma_rQ_tile(_, _, _2{}), rK_copy_view(_, _, _2{}), rP);
    cute::gemm(tiled_mma, thr_mma_rQ_tile(_, _, _3{}), rK_copy_view(_, _, _3{}), rP);
}

// Carry the four existing K=16 fragment slots across the already-ready low
// half-bank. Each slot is refilled only after its previous MMA has consumed it.
template <typename T, typename TiledMMA, typename CopyQ, typename CopyK,
          typename ThrQ, typename ThrK, typename SQ, typename SK,
          typename QSource, typename KSource, typename CachedQ, typename Accumulator>
__forceinline__ __device__ void qkt_gemm_low_tiles_sm80(
    TiledMMA &mma, CopyQ &copy_q, CopyK &copy_k, ThrQ &thr_q, ThrK &thr_k,
    SQ &sQ_tiled, SK &sK_tiled, QSource const &q_source,
    KSource const &k_source, CachedQ const &q_cached, Accumulator &rP, int tid)
{
    static_assert(T::kArch == 80);
    auto thread_mma = mma.get_slice(tid);
    auto q_seed = local_tile(sQ_tiled(_, _, _0{}),
        Shape<Int<T::kBlockM>, _16>{}, Coord<_0, _0>{});
    auto k_seed = local_tile(sK_tiled(_, _, _0{}),
        Shape<Int<T::kBlockN>, _16>{}, Coord<_0, _0>{});
    auto q_fragment = thread_mma.partition_fragment_A(q_seed);
    auto k_fragment = thread_mma.partition_fragment_B(k_seed);
    // Preserve two BF16 values per word across the loop backedge, avoiding
    // scalar half-word PHIs and the corresponding unpack/repack instructions.
    auto q_word_layout = recast<uint32_t>(q_fragment).layout();
    auto k_word_layout = recast<uint32_t>(k_fragment).layout();
    Tensor wQ0 = make_tensor<uint32_t>(q_word_layout);
    Tensor wQ1 = make_tensor<uint32_t>(q_word_layout);
    Tensor wQ2 = make_tensor<uint32_t>(q_word_layout);
    Tensor wQ3 = make_tensor<uint32_t>(q_word_layout);
    Tensor wK0 = make_tensor<uint32_t>(k_word_layout);
    Tensor wK1 = make_tensor<uint32_t>(k_word_layout);
    Tensor wK2 = make_tensor<uint32_t>(k_word_layout);
    Tensor wK3 = make_tensor<uint32_t>(k_word_layout);
    Tensor rQ0 = recast<typename T::InputT>(wQ0);
    Tensor rQ1 = recast<typename T::InputT>(wQ1);
    Tensor rQ2 = recast<typename T::InputT>(wQ2);
    Tensor rQ3 = recast<typename T::InputT>(wQ3);
    Tensor rK0 = recast<typename T::InputT>(wK0);
    Tensor rK1 = recast<typename T::InputT>(wK1);
    Tensor rK2 = recast<typename T::InputT>(wK2);
    Tensor rK3 = recast<typename T::InputT>(wK3);
    Tensor cQ0 = thr_q.retile_D(rQ0);
    Tensor cQ1 = thr_q.retile_D(rQ1);
    Tensor cQ2 = thr_q.retile_D(rQ2);
    Tensor cQ3 = thr_q.retile_D(rQ3);
    Tensor cK0 = thr_k.retile_D(rK0);
    Tensor cK1 = thr_k.retile_D(rK1);
    Tensor cK2 = thr_k.retile_D(rK2);
    Tensor cK3 = thr_k.retile_D(rK3);
    auto q_slot = [&](auto slot) -> decltype(auto) {
        if constexpr (decltype(slot)::value == 0) return (cQ0);
        else if constexpr (decltype(slot)::value == 1) return (cQ1);
        else if constexpr (decltype(slot)::value == 2) return (cQ2);
        else return (cQ3);
    };
    auto k_slot = [&](auto slot) -> decltype(auto) {
        if constexpr (decltype(slot)::value == 0) return (cK0);
        else if constexpr (decltype(slot)::value == 1) return (cK1);
        else if constexpr (decltype(slot)::value == 2) return (cK2);
        else return (cK3);
    };
    auto load = [&](auto step) {
        constexpr int i = decltype(step)::value;
        auto &q = q_slot(Int<i % 4>{});
        auto &k = k_slot(Int<i % 4>{});
        if constexpr (i >= 4) {
            cute::copy(copy_q, q_source(_, _, Int<i % 4>{}, Int<i / 4>{}), q(_, _, _0{}));
        }
        cute::copy(copy_k, k_source(_, _, Int<i % 4>{}, Int<i / 4>{}), k(_, _, _0{}));
    };
    for_each(make_int_sequence<4>{}, [&](auto i) { load(i); });
    for_each(make_int_sequence<4>{}, [&](auto step) {
        constexpr int i = decltype(step)::value;
        auto &k = k_slot(Int<i>{});
        cute::gemm(mma, q_cached(_, _, Int<i>{}), k(_, _, _0{}), rP);
    });
    auto load_tile_slice = [&](int tile, auto slice) {
        constexpr int i = decltype(slice)::value;
        auto &q = q_slot(Int<i % 2>{});
        auto &k = k_slot(Int<i % 2>{});
        cute::copy(copy_q, q_source(_, _, slice, tile), q(_, _, _0{}));
        cute::copy(copy_k, k_source(_, _, slice, tile), k(_, _, _0{}));
    };
    for_each(make_int_sequence<2>{}, [&](auto slice) { load_tile_slice(1, slice); });
    // Carry two slices across each K64 backedge. Refill the consumed slot
    // first from the current tile, then from the next already-ready tile.
    #pragma unroll 1
    for (int tile = 1; tile < 3; ++tile) {
        for_each(make_int_sequence<4>{}, [&](auto slice) {
            constexpr int i = decltype(slice)::value;
            auto &q = q_slot(Int<i % 2>{});
            auto &k = k_slot(Int<i % 2>{});
            cute::gemm(mma, q(_, _, _0{}), k(_, _, _0{}), rP);
            if constexpr (i < 2) load_tile_slice(tile, Int<i + 2>{});
            else load_tile_slice(tile + 1, Int<i - 2>{});
        });
    }
    for_each(make_int_sequence<4>{}, [&](auto slice) {
        constexpr int i = decltype(slice)::value;
        auto &q = q_slot(Int<i % 2>{});
        auto &k = k_slot(Int<i % 2>{});
        cute::gemm(mma, q(_, _, _0{}), k(_, _, _0{}), rP);
        if constexpr (i < 2) load_tile_slice(3, Int<i + 2>{});
    });
}

// Pipelined TMA wait and Q K^T gemm. Q and K are split into (BLOCK_SIZE_M, 64)
// and (BLOCK_N, 64) tiles; each tile is waited on and multiplied in turn, so
// later tiles get more time to arrive and the copy overlaps the computation.
template <typename T>
using Hs64MbarPhase =
    std::conditional_t<T::kHasExtraKTile, bool, uint32_t>;

// K1-high is issued and consumed by WG1. Wait every thread's committed
// async group, then publish completion across all eight producer warps.
__forceinline__ __device__ void hs64_wait_local_k1_high() {
    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    cutlass::arch::NamedBarrier::sync(
        256, static_cast<cutlass::arch::ReservedNamedBarriers>(15));
}

// A 129..144-token main row ends in the first 16 columns of block 2.
// With two N warps and two N repeats, these are N-warp 0, repeat 0.
template<typename T>
__forceinline__ __device__ bool hs64_narrow_main_tail(int block, int main_end, int length) {
    return kPackedMain<T> == 256 && block == 2 && main_end == 4 && length > 128 && length <= 144;
}

template<typename T, int TileOffset = 0, typename Mma, typename CopyK, typename ThreadK,
         typename SourceK, typename LoadQ, typename Scores>
__forceinline__ __device__ void hs64_qk_first_n16(
    Mma &mma, CopyK &copy_k, ThreadK &thread_k, SourceK &source_k,
    LoadQ load_q, Scores &scores, int lane)
{
    static_assert(T::kAtomLayoutM == 4 && T::kAtomLayoutN == 2 && T::kBlockN == 64);
    if (lane >= 128) return;
    auto thread_mma = mma.get_slice(lane);
    auto k_seed = make_tensor(make_rmem_ptr((typename T::InputT*)nullptr),
                              Shape<Int<T::kBlockN>, _64>{});
    auto k = thread_mma.partition_fragment_B(k_seed);
    auto k_dst = thread_k.retile_D(k);
    CUTE_STATIC_ASSERT_V(size<1>(k) == _2{});
    CUTE_STATIC_ASSERT_V(size<2>(scores) == _2{});
    for_each(make_int_sequence<4>{}, [&](auto tile) {
        decltype(auto) q = load_q(tile);
        constexpr int source_tile = TileOffset + decltype(tile)::value;
        cute::copy(copy_k, source_k(_, _0{}, _, Int<source_tile>{}), k_dst(_, _0{}, _));
        for_each(make_int_sequence<4>{}, [&](auto slice) {
            cute::gemm(mma, q(_, _0{}, slice), k(_, _0{}, slice), scores(_, _0{}, _0{}));
        });
    });
}

template <
    typename T,    // Traits
    int PHASE_IDX, // See comments in the code
    bool LOCAL_HIGH_GROUP = false,
    bool LOCAL_LOW_GROUP = false,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2,
    typename Engine3, typename Layout3,
    typename Engine4, typename Layout4,
    typename Engine5, typename Layout5,
    typename EngineQlow0, typename LayoutQlow0,
    typename BeforeQk>
__forceinline__ __device__ void warpgroup_cooperative_qkt_gemm(
    Tensor<Engine0, Layout0> &sQ,   // (BLOCK_SIZE_M, HEAD_DIM_K)
    Tensor<Engine1, Layout1> &sKV0, // (BLOCK_N, HEAD_DIM_K)
    Tensor<Engine1, Layout1> &sKV1, // (BLOCK_N, HEAD_DIM_K)
    Tensor<Engine2, Layout2> &rP,   // ((2, 2, 8), 1, 1)
    Tensor<Engine3, Layout3> &rQ8,  // The 8-th tile of Q. We store it separately to leave some room for storing sP1
    Tensor<Engine4, Layout4> &rQ6,  // Penultimate Q tile for the active d512 path
    Tensor<Engine5, Layout5> &rQ4,  // First high-half Q tile for the active d512 path
    Tensor<EngineQlow0, LayoutQlow0> &rQlow0,
    __mbarrier_t *barriers,
    Hs64MbarPhase<T> &cur_phase,
    int idx_in_warpgroup,
    BeforeQk before_qk, bool narrow_main_tail = false)
{
    typename T::TiledMma tiled_mma;
    const int cute_idx = idx_in_warpgroup % T::kMmaThreads;
    // Per-warp uniform index via read_firstlane (no register spill, unlike
    // __builtin_ppu_to_uniform_b32). Shared by the Q and K/V copy slices.
    using QkCopyIndex = std::conditional_t<
        T::kArch == 80 || kHs64V32PackedEven<T>, unsigned, int>;
    const QkCopyIndex warp_base = __ppu_read_firstlane(
        static_cast<QkCopyIndex>(idx_in_warpgroup) / QkCopyIndex(32));
    // Q is M-partitioned: fold the N-warp into kAtomLayoutM.
    const QkCopyIndex cute_warp_Q =
        (T::kIsPrefill && T::kArch == 89 && T::kHasExtraKTile
             ? (warp_base & QkCopyIndex(T::kAtomLayoutM - 1))
             : (warp_base % QkCopyIndex(T::kAtomLayoutM))) * QkCopyIndex(32);
    ThrMMA thr_mma = tiled_mma.get_slice(cute_idx);

    auto smem_tiled_copy_K = make_tiled_copy_B(
        std::conditional_t<T::kArch == 80 || T::kUsePairedCubes, typename T::SmemCopyAtomK,
            Copy_Atom<HS64_TSM_K_UNIT16, typename T::InputT>>{}, tiled_mma);

    // K/V slice keeps the full warp index (warp_base*32). M128's cute_warp_Q
    // coincides with this (kAtomLayoutM==8), but M64 crosscut needs the unfolded
    // value to distinguish the two N-warps. read_firstlane avoids the spill that
    // __builtin_ppu_to_uniform_b32 triggers (verg 256 spill 132 -> verg 248 stack 0).
    const QkCopyIndex cute_warp_kv = warp_base * QkCopyIndex(32);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(cute_warp_kv);

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename T::SmemCopyAtomQ{}, tiled_mma);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(cute_warp_Q);

    Tensor sQ_tiled = flat_divide(sQ, Shape<Int<T::BLOCK_SIZE_M>, _64>{})(_, _, _0{}, _); // (BLOCK_SIZE_M, 64, 9)
    Tensor sKV0_tiled = flat_divide(sKV0, Shape<Int<T::kBlockN>, _64>{})(_, _, _0{}, _);  // (BLOCK_N, 64, 9)
    Tensor sKV1_tiled = flat_divide(sKV1, Shape<Int<T::kBlockN>, _64>{})(_, _, _0{}, _);  // (BLOCK_N, 64, 9)
    Tensor thr_mma_sQ_tiled = smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ_tiled));
    Tensor thr_mma_sKV0_tiled = smem_thr_copy_K.partition_S(make_mix_tensor_like(sKV0_tiled));
    Tensor thr_mma_sKV1_tiled = smem_thr_copy_K.partition_S(make_mix_tensor_like(sKV1_tiled));

    // PHASE-2 and PHASE-6 wait for the high K half before consuming Q tile 5.
    // Load that Q fragment just before the poll so its TSM latency overlaps the
    // K wait, without extending the fragment lifetime into other QK phases.
    constexpr bool kPrefetchQ5BeforeHighWait =
        T::kIsCrossCut && T::kUseQkWeave &&
        (PHASE_IDX == 2 || PHASE_IDX == 6);
    constexpr int kPrefetchedQTile = kPrefetchQ5BeforeHighWait ? 5 : 0;
    Tensor rQ5_prefetch = thr_mma.partition_fragment_A(
        sQ_tiled(_, _, Int<kPrefetchedQTile>{}));
    if constexpr (kPrefetchQ5BeforeHighWait) {
        const QkCopyIndex warp_idx_Q_prefetch = __builtin_ppu_to_uniform_b32(
            static_cast<QkCopyIndex>(idx_in_warpgroup) / QkCopyIndex(32));
        const QkCopyIndex cute_warp_Q_prefetch =
            (T::kIsPrefill && T::kArch == 89 && T::kHasExtraKTile
                 ? (warp_idx_Q_prefetch & QkCopyIndex(T::kAtomLayoutM - 1))
                 : (warp_idx_Q_prefetch % QkCopyIndex(T::kAtomLayoutM))) * QkCopyIndex(32);
        auto smem_thr_copy_Q_prefetch =
            smem_tiled_copy_Q.get_thread_slice(cute_warp_Q_prefetch);
        Tensor sQ5_prefetch_src = [&]() {
            if constexpr (T::kUsePairedCubes) {
                return smem_thr_copy_Q_prefetch.partition_S(
                    make_mix_tensor_like(sQ_tiled))(_, _, _, Int<kPrefetchedQTile>{});
            } else {
                return smem_thr_copy_Q_prefetch.partition_S(
                    make_mix_tensor_like(sQ_tiled(_, _, Int<kPrefetchedQTile>{})));
            }
        }();
        Tensor rQ5_prefetch_copy =
            smem_thr_copy_Q_prefetch.retile_D(rQ5_prefetch);
        CUTE_STATIC_ASSERT_V(
            size<1>(sQ5_prefetch_src) == size<1>(rQ5_prefetch_copy));
        if constexpr (T::kParkQ5Fragment) {
            hs64_park_q5_fragment<T, false>(
                rQ5_prefetch, sQ, idx_in_warpgroup);
        } else {
            cute::copy(
                smem_tiled_copy_Q, sQ5_prefetch_src, rQ5_prefetch_copy);
        }
    }
    before_qk();

    #define QKT_GEMM_ONE_TILE(TILE_IDX) \
        if constexpr(kPrefetchQ5BeforeHighWait && TILE_IDX == kPrefetchedQTile) { \
            qkt_gemm_one_tile_rQ(tiled_mma, smem_tiled_copy_K, smem_thr_copy_K, \
                    rQ5_prefetch, sKV1_tiled(_, _, Int<TILE_IDX>{}), thr_mma_sKV1_tiled(_, _, _, Int<TILE_IDX>{}), \
                    rP, idx_in_warpgroup); \
        } else if constexpr(T::kCacheLastQTile && TILE_IDX == T::kCachedQTile) { \
            qkt_gemm_one_tile_rQ(tiled_mma, smem_tiled_copy_K, smem_thr_copy_K, \
                    rQ8, sKV1_tiled(_, _, Int<TILE_IDX>{}), thr_mma_sKV1_tiled(_, _, _, Int<TILE_IDX>{}), \
                    rP, idx_in_warpgroup); \
        } else if constexpr(T::kCachePrevQTile && TILE_IDX == T::kCachedPrevQTile) { \
            qkt_gemm_one_tile_rQ(tiled_mma, smem_tiled_copy_K, smem_thr_copy_K, \
                    rQ6, sKV1_tiled(_, _, Int<TILE_IDX>{}), thr_mma_sKV1_tiled(_, _, _, Int<TILE_IDX>{}), \
                    rP, idx_in_warpgroup); \
        } else if constexpr(T::kCacheFirstHighQTile && TILE_IDX == T::kCachedFirstHighQTile) { \
            qkt_gemm_one_tile_rQ(tiled_mma, smem_tiled_copy_K, smem_thr_copy_K, \
                    rQ4, sKV1_tiled(_, _, Int<TILE_IDX>{}), thr_mma_sKV1_tiled(_, _, _, Int<TILE_IDX>{}), \
                    rP, idx_in_warpgroup); \
        } else if constexpr(TILE_IDX < 4) { \
            qkt_gemm_one_tile_sQ<T>(tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K, \
                    smem_thr_copy_Q, smem_thr_copy_K, \
                    sQ_tiled(_, _, Int<TILE_IDX>{}), thr_mma_sQ_tiled(_, _, _, Int<TILE_IDX>{}), \
                    sKV0_tiled(_, _, Int<TILE_IDX>{}), thr_mma_sKV0_tiled(_, _, _, Int<TILE_IDX>{}), \
                    rP, idx_in_warpgroup); \
        } else  { \
            qkt_gemm_one_tile_sQ<T>(tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K, \
                    smem_thr_copy_Q, smem_thr_copy_K, \
                    sQ_tiled(_, _, Int<TILE_IDX>{}), thr_mma_sQ_tiled(_, _, _, Int<TILE_IDX>{}), \
                    sKV1_tiled(_, _, Int<TILE_IDX>{}), thr_mma_sKV1_tiled(_, _, _, Int<TILE_IDX>{}), \
                    rP, idx_in_warpgroup); \
        }

    constexpr bool kNarrowSwa = [] {
        if constexpr (Hs64HasFusedHooks<T>::value)
            return PHASE_IDX == 1 && LOCAL_HIGH_GROUP && T::kSwaPairedSoftmax;
        return false;
    }();
    auto qkt_gemm_low = [&]() {
        if constexpr ((kPackedMain<T> == 256 && PHASE_IDX == 5) || kNarrowSwa) {
            if (narrow_main_tail) {
                auto load_q = [&](auto tile) {
                    auto q = thr_mma.partition_fragment_A(sQ_tiled(_, _, tile));
                    auto dst = smem_thr_copy_Q.retile_D(q);
                    cute::copy(smem_tiled_copy_Q, thr_mma_sQ_tiled(_, _, _, tile), dst);
                    return q;
                };
                hs64_qk_first_n16<T>(tiled_mma, smem_tiled_copy_K, smem_thr_copy_K,
                    thr_mma_sKV0_tiled, load_q, rP, idx_in_warpgroup);
                return;
            }
        }
        if constexpr (T::kArch == 80) {
            qkt_gemm_low_tiles_sm80<T>(tiled_mma,
                smem_tiled_copy_Q, smem_tiled_copy_K,
                smem_thr_copy_Q, smem_thr_copy_K,
                sQ_tiled, sKV0_tiled, thr_mma_sQ_tiled, thr_mma_sKV0_tiled,
                rQlow0, rP, idx_in_warpgroup);
        } else {
            QKT_GEMM_ONE_TILE(0);
            QKT_GEMM_ONE_TILE(1);
            QKT_GEMM_ONE_TILE(2);
            QKT_GEMM_ONE_TILE(3);
        }
    };

    if constexpr (PHASE_IDX == 0) {
        // In PHASE-0, warpgroup 0 calculates Q K^T for the first 4 tiles
        while (!cutlass::arch::test_wait(&barriers[0], cur_phase, 1)) {
            kernel_k_wait_sleep_ns<T>();
        };

        qkt_gemm_low();
    } else if constexpr (PHASE_IDX == 1 || PHASE_IDX == 3) {
        // PHASE-1 computes the full WG1 QK. PHASE-3 computes only its high
        // half so independent PV/copy work can be woven before the low half.
        if constexpr (T::kUseEvenHighBank && LOCAL_LOW_GROUP) {
            // The even prologue publishes both halves through local groups.
            FLASH_MLA_PIPE_WAIT_PRIOR(0);
            cutlass::arch::NamedBarrier::sync(
                256, static_cast<cutlass::arch::ReservedNamedBarriers>(6));
        } else if constexpr (LOCAL_HIGH_GROUP) {
            hs64_wait_local_k1_high();
        } else {
            while (!cutlass::arch::test_wait(&barriers[1], cur_phase, 1)) {
                kernel_k_wait_sleep_ns<T>();
            }
        }

        auto qkt_gemm_high = [&]() {
            if constexpr (kNarrowSwa) {
                if (narrow_main_tail) {
                    auto load_q = [&](auto tile) -> decltype(auto) {
                        constexpr int qtile = 4 + decltype(tile)::value;
                        if constexpr (T::kCacheLastQTile && qtile == T::kCachedQTile) {
                            return (rQ8);
                        } else if constexpr (T::kCachePrevQTile && qtile == T::kCachedPrevQTile) {
                            return (rQ6);
                        } else if constexpr (T::kCacheFirstHighQTile && qtile == T::kCachedFirstHighQTile) {
                            return (rQ4);
                        } else {
                            auto q = thr_mma.partition_fragment_A(sQ_tiled(_, _, Int<qtile>{}));
                            auto dst = smem_thr_copy_Q.retile_D(q);
                            cute::copy(smem_tiled_copy_Q, thr_mma_sQ_tiled(_, _, _, Int<qtile>{}), dst);
                            return q;
                        }
                    };
                    hs64_qk_first_n16<T, 4>(tiled_mma, smem_tiled_copy_K, smem_thr_copy_K,
                        thr_mma_sKV1_tiled, load_q, rP, idx_in_warpgroup);
                    return;
                }
            }
            QKT_GEMM_ONE_TILE(4);
            QKT_GEMM_ONE_TILE(5);
            QKT_GEMM_ONE_TILE(6);
            QKT_GEMM_ONE_TILE(7);
        };
        qkt_gemm_high();
        // The K0 prologue consumes K8 from the low completion. Wait at the
        // same math boundary, before K8, preserving the original QK order.
        if constexpr (PHASE_IDX == 1 && LOCAL_LOW_GROUP && !T::kUseEvenHighBank) {
            FLASH_MLA_PIPE_WAIT_PRIOR(0);
            cutlass::arch::NamedBarrier::sync(
                256, static_cast<cutlass::arch::ReservedNamedBarriers>(6));
        }
        if constexpr (T::kHasExtraKTile) { QKT_GEMM_ONE_TILE(8); }

        if constexpr (PHASE_IDX == 1) {
            if constexpr (!LOCAL_LOW_GROUP) {
                while (!cutlass::arch::test_wait(&barriers[0], cur_phase, 1)) {
                    kernel_k_wait_sleep_ns<T>();
                }
            }
            qkt_gemm_low();
            if constexpr (T::kHasExtraKTile) {
                cur_phase = (cur_phase + 1) & 1;
            } else {
                cur_phase ^= 1u;
            }
        }
    } else if constexpr (PHASE_IDX == 4) {
        // Local low epochs do not complete the prologue's shared mbarrier.
        // Preserve its phase across unsplit batches when polling is omitted.
        if constexpr (LOCAL_LOW_GROUP) {
            // The high-only wait left this low group in flight during QK4..8.
            // Publish completion to every WG1 reader before QK0..3.
            FLASH_MLA_PIPE_WAIT_PRIOR(0);
            __ppu_barrier_sync(15, 256, 15u);
        } else {
            while (!cutlass::arch::test_wait(&barriers[0], cur_phase, 1)) {
                kernel_k_wait_sleep_ns<T>();
            }
        }
        qkt_gemm_low();
        if constexpr (!LOCAL_LOW_GROUP) {
            if constexpr (T::kHasExtraKTile) {
                cur_phase = (cur_phase + 1) & 1;
            } else {
                cur_phase ^= 1u;
            }
        }
    } else if constexpr (PHASE_IDX == 5) {
        // PHASE-5 consumes a K0-low epoch already polled by the caller.
        qkt_gemm_low();
    } else if constexpr (PHASE_IDX == 6) {
        // PHASE-6 consumes a K1-high epoch already polled by the caller.
        QKT_GEMM_ONE_TILE(4);
        QKT_GEMM_ONE_TILE(5);
        QKT_GEMM_ONE_TILE(6);
        QKT_GEMM_ONE_TILE(7);
        if constexpr (T::kHasExtraKTile) { QKT_GEMM_ONE_TILE(8); }
    } else {
        // In PHASE-2, warpgroup 0 calculates Q K^T for the last 5 tiles
        static_assert(PHASE_IDX == 2);

        while (!cutlass::arch::test_wait(&barriers[1], cur_phase, 1)) {
            kernel_k_wait_sleep_ns<T>();
        };

        QKT_GEMM_ONE_TILE(4);
        QKT_GEMM_ONE_TILE(5);
        QKT_GEMM_ONE_TILE(6);
        QKT_GEMM_ONE_TILE(7);
        if constexpr (T::kHasExtraKTile) { QKT_GEMM_ONE_TILE(8); }
        if constexpr (T::kHasExtraKTile) {
            cur_phase = (cur_phase + 1) & 1;
        } else {
            cur_phase ^= 1u;
        }
    }
}

template <
    typename T,
    int PHASE_IDX,
    bool LOCAL_HIGH_GROUP = false,
    bool LOCAL_LOW_GROUP = false,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2,
    typename Engine3, typename Layout3,
    typename Engine4, typename Layout4,
    typename Engine5, typename Layout5,
    typename EngineQlow0, typename LayoutQlow0>
__forceinline__ __device__ void warpgroup_cooperative_qkt_gemm(
    Tensor<Engine0, Layout0> &sQ,
    Tensor<Engine1, Layout1> &sKV0,
    Tensor<Engine1, Layout1> &sKV1,
    Tensor<Engine2, Layout2> &rP,
    Tensor<Engine3, Layout3> &rQ8,
    Tensor<Engine4, Layout4> &rQ6,
    Tensor<Engine5, Layout5> &rQ4,
    Tensor<EngineQlow0, LayoutQlow0> &rQlow0,
    __mbarrier_t *barriers,
    Hs64MbarPhase<T> &cur_phase,
    int idx_in_warpgroup)
{
    auto no_op = []() {};
    warpgroup_cooperative_qkt_gemm<T, PHASE_IDX, LOCAL_HIGH_GROUP, LOCAL_LOW_GROUP>(
        sQ, sKV0, sKV1, rP, rQ8, rQ6, rQ4, rQlow0,
        barriers, cur_phase, idx_in_warpgroup, no_op);
}

// D576 high-half QK over a selectable four-tile bank plus the fixed buf0/buf1
// tile8 tail. Q4..Q7 are persistent register fragments; Q8 remains in sQ.
// The caller owns the mbarrier wait/producer callback so WG1 can publish the
// following even block while computing the current odd block.
template <
    typename T,
    bool ADVANCE_PHASE,
    typename EngineQ, typename LayoutQ,
    typename EngineHigh, typename LayoutHigh,
    typename EngineTail, typename LayoutTail,
    typename EngineP, typename LayoutP,
    typename EngineQ4, typename LayoutQ4,
    typename EngineQ5, typename LayoutQ5,
    typename EngineQ6, typename LayoutQ6,
    typename EngineQ7, typename LayoutQ7,
    typename BeforeQk>
__forceinline__ __device__ void warpgroup_cooperative_qkt_gemm_high4_tail(
    Tensor<EngineQ, LayoutQ> &sQ,
    Tensor<EngineHigh, LayoutHigh> &sK_high4,
    Tensor<EngineTail, LayoutTail> &sK_tail_buf,
    Tensor<EngineP, LayoutP> &rP,
    Tensor<EngineQ4, LayoutQ4> &rQ4,
    Tensor<EngineQ5, LayoutQ5> &rQ5,
    Tensor<EngineQ6, LayoutQ6> &rQ6,
    Tensor<EngineQ7, LayoutQ7> &rQ7,
    Hs64MbarPhase<T> &cur_phase,
    int idx_in_warpgroup,
    BeforeQk before_qk, bool narrow_main_tail = false)
{
    static_assert(T::kUseEvenHighBank);
    typename T::TiledMma tiled_mma;
    const int cute_idx = idx_in_warpgroup % T::kMmaThreads;
    using QkCopyIndex = std::conditional_t<
        T::kArch == 80 || kHs64V32PackedEven<T>, unsigned, int>;
    const QkCopyIndex warp_base = __ppu_read_firstlane(
        static_cast<QkCopyIndex>(idx_in_warpgroup) / QkCopyIndex(32));
    const QkCopyIndex cute_warp_Q =
        (T::kIsPrefill && T::kArch == 89 && T::kHasExtraKTile
             ? (warp_base & QkCopyIndex(T::kAtomLayoutM - 1))
             : (warp_base % QkCopyIndex(T::kAtomLayoutM))) * QkCopyIndex(32);
    const QkCopyIndex cute_warp_kv = warp_base * QkCopyIndex(32);

    auto smem_tiled_copy_Q =
        make_tiled_copy_A(typename T::SmemCopyAtomQ{}, tiled_mma);
    auto smem_thr_copy_Q =
        smem_tiled_copy_Q.get_thread_slice(cute_warp_Q);
    auto smem_tiled_copy_K =
        make_tiled_copy_B(std::conditional_t<T::kArch == 80 || T::kUsePairedCubes, typename T::SmemCopyAtomK,
            Copy_Atom<HS64_TSM_K_UNIT16, typename T::InputT>>{}, tiled_mma);
    auto smem_thr_copy_K =
        smem_tiled_copy_K.get_thread_slice(cute_warp_kv);

    Tensor sQ_tiled =
        flat_divide(sQ, Shape<Int<T::BLOCK_SIZE_M>, _64>{})(_, _, _0{}, _);
    Tensor sK_high_tiled =
        flat_divide(sK_high4, Shape<Int<T::kBlockN>, _64>{})(_, _, _0{}, _);
    Tensor sK_tail_tiled =
        flat_divide(sK_tail_buf, Shape<Int<T::kBlockN>, _64>{})(_, _, _0{}, _);
    Tensor thr_mma_sQ_tiled =
        smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ_tiled));
    Tensor thr_mma_sK_high_tiled =
        smem_thr_copy_K.partition_S(make_mix_tensor_like(sK_high_tiled));
    Tensor thr_mma_sK_tail_tiled =
        smem_thr_copy_K.partition_S(make_mix_tensor_like(sK_tail_tiled));

    // Keep D512 Q5 transient, as in its original PHASE-2/6 helper. Fetch
    // before the callback so WG1 still overlaps Q5 with the local K1 wait.
    auto thr_mma = tiled_mma.get_slice(cute_idx);
    Tensor rQ5_transient = thr_mma.partition_fragment_A(
        sQ_tiled(_, _, Int<5>{}));
    if constexpr (!T::kHasExtraKTile) {
        const QkCopyIndex warp_q5 = __builtin_ppu_to_uniform_b32(
            static_cast<QkCopyIndex>(idx_in_warpgroup) / QkCopyIndex(32));
        auto copy_q5 = smem_tiled_copy_Q.get_thread_slice(
            (warp_q5 % QkCopyIndex(T::kAtomLayoutM)) * QkCopyIndex(32));
        Tensor src_q5 = [&]() {
            if constexpr (T::kUsePairedCubes) {
                return copy_q5.partition_S(make_mix_tensor_like(sQ_tiled))(_, _, _, Int<5>{});
            } else {
                return copy_q5.partition_S(make_mix_tensor_like(sQ_tiled(_, _, Int<5>{})));
            }
        }();
        Tensor dst_q5 = copy_q5.retile_D(rQ5_transient);
        if constexpr (T::kParkQ5Fragment) {
            hs64_park_q5_fragment<T, false>(
                rQ5_transient, sQ, idx_in_warpgroup);
        } else {
            cute::copy(smem_tiled_copy_Q, src_q5, dst_q5);
        }
    }

    before_qk();

    if constexpr (kPackedMain<T> == 256) {
        if (narrow_main_tail) {
            auto load_q = [&](auto tile) -> decltype(auto) {
                if constexpr (decltype(tile)::value == 0) return (rQ4);
                else if constexpr (decltype(tile)::value == 1) return (rQ5_transient);
                else if constexpr (decltype(tile)::value == 2) return (rQ6);
                else return (rQ7);
            };
            hs64_qk_first_n16<T>(tiled_mma, smem_tiled_copy_K, smem_thr_copy_K,
                thr_mma_sK_high_tiled, load_q, rP, idx_in_warpgroup);
            if constexpr (ADVANCE_PHASE) cur_phase ^= 1u;
            return;
        }
    }

    qkt_gemm_one_tile_rQ(
        tiled_mma, smem_tiled_copy_K, smem_thr_copy_K,
        rQ4, sK_high_tiled(_, _, _0{}),
        thr_mma_sK_high_tiled(_, _, _, _0{}), rP, idx_in_warpgroup);
    if constexpr (T::kHasExtraKTile) {
        qkt_gemm_one_tile_rQ(
            tiled_mma, smem_tiled_copy_K, smem_thr_copy_K,
            rQ5, sK_high_tiled(_, _, _1{}),
            thr_mma_sK_high_tiled(_, _, _, _1{}), rP, idx_in_warpgroup);
    } else {
        qkt_gemm_one_tile_rQ(
            tiled_mma, smem_tiled_copy_K, smem_thr_copy_K,
            rQ5_transient, sK_high_tiled(_, _, _1{}),
            thr_mma_sK_high_tiled(_, _, _, _1{}), rP, idx_in_warpgroup);
    }
    qkt_gemm_one_tile_rQ(
        tiled_mma, smem_tiled_copy_K, smem_thr_copy_K,
        rQ6, sK_high_tiled(_, _, _2{}),
        thr_mma_sK_high_tiled(_, _, _, _2{}), rP, idx_in_warpgroup);
    qkt_gemm_one_tile_rQ(
        tiled_mma, smem_tiled_copy_K, smem_thr_copy_K,
        rQ7, sK_high_tiled(_, _, _3{}),
        thr_mma_sK_high_tiled(_, _, _, _3{}), rP, idx_in_warpgroup);

    if constexpr (T::kHasExtraKTile) {
        qkt_gemm_one_tile_sQ<T>(
            tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
            smem_thr_copy_Q, smem_thr_copy_K,
            sQ_tiled(_, _, Int<8>{}), thr_mma_sQ_tiled(_, _, _, Int<8>{}),
            sK_tail_tiled(_, _, Int<8>{}),
            thr_mma_sK_tail_tiled(_, _, _, Int<8>{}),
            rP, idx_in_warpgroup);
    }

    if constexpr (ADVANCE_PHASE) {
        if constexpr (T::kHasExtraKTile) {
            cur_phase = (cur_phase + 1) & 1;
        } else {
            cur_phase ^= 1u;
        }
    }
}

// Compute O += PV, where P resides in register
template <
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2>
__forceinline__ __device__ void warpgroup_cooperative_pv_gemm_localP(
    Tensor<Engine0, Layout0> &rP,       // ((2, 2, 8), 1, 1), fragment A layout
    Tensor<Engine1, Layout1> &sKV_half, // (HEAD_DIM_V/2, BLOCK_N)
    Tensor<Engine2, Layout2> &rO,       // ((2, 2, 32), 1, 1)
    int idx_in_warpgroup,
    int warp_idx)
{
    // localP is only valid for non-cross-cut (BlockM=128, kAtomLayoutN==1).
    // Cross-cut (BlockM=64) routes P through SMEM via remoteP instead; early
    // return here prevents nvcc from eagerly instantiating the dead else-branch
    // whose K-tile count would mismatch.
    if constexpr (T::kIsCrossCut) { return; }
    typename T::TiledMma tiled_mma;
    ThrMMA thr_mma = tiled_mma.get_slice(idx_in_warpgroup);

    // Vt is the B operand: keep the N-warp dimension in the slice so each
    // N-warp reads its own half of the kBlockN tokens under (4,2).
    // localP is non-cross-cut only (early return above), so it always uses the
    // validated warp-folded slice used by the warp-cooperative TSM load.
    auto smem_tiled_copy_Vt = make_tiled_copy_B(typename T::SmemCopyAtomVt{}, tiled_mma);
    auto smem_thr_copy_Vt = smem_tiled_copy_Vt.get_thread_slice((warp_idx % T::kAtomLayoutM) * 32);
    Tensor rVt = thr_mma.partition_fragment_B(sKV_half);
    Tensor rVt_copy_view = smem_thr_copy_Vt.retile_D(rVt);
    auto tSsVt = smem_thr_copy_Vt.partition_S(make_mix_tensor_like(sKV_half));

    CUTE_STATIC_ASSERT_V(size<1>(tSsVt) == size<1>(rVt_copy_view)); // M
    cute::copy(smem_tiled_copy_Vt, tSsVt, rVt_copy_view);

    gemm(rO, rP, rVt, tiled_mma);
}

struct Hs64NoPvPrimedWork {
    __forceinline__ __device__ void operator()() const {}
};

struct Hs64NoPvPeer {};

// Compute O += PV, where P resides in shared memory
template <
    typename T,
    bool PRIME_FIRST_P = false,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2,
    typename AfterFirstP = Hs64NoPvPrimedWork,
    typename PeerP = Hs64NoPvPeer, typename PeerV = Hs64NoPvPeer>
__forceinline__ __device__ void warpgroup_cooperative_pv_gemm_remoteP(
    Tensor<Engine0, Layout0> &sP,
    Tensor<Engine1, Layout1> &sKV_half, // (HEAD_DIM_V/2, BLOCK_N)
    Tensor<Engine2, Layout2> &rO,       // ((2, 2, 32), 1, 1)
    int idx_in_warpgroup,
    int warp_idx,
    AfterFirstP after_first_p = {}, bool narrow_main_tail = false,
    PeerP* peer_p = nullptr, PeerV* peer_v = nullptr)
{
    typename T::TiledMmaPV tiled_mma;
    // P is the A operand (M x K only): fold the N-warp out with % kAtomLayoutM.
    // NOTE: P MUST use __builtin_ppu_to_uniform_b32 here; __ppu_read_firstlane
    // breaks M64 correctness for this A-operand slice (verified is_correct=False),
    // even though read_firstlane is correct+spill-free for the K/Vt B-operand slice.
    // (8,1) has a single N-warp, so it keeps the un-folded per-thread slice and
    // reads sP bare with Base's LDSM_N atom -- the pairing M128 was validated on.
    // All slice IDs are nonnegative. SM80 and D576 avoid CUTE's signed
    // correction chain; SM89 D512 preserves its existing code generation.
    using PvCopyIndex = std::conditional_t<T::kArch == 80 || T::kHasExtraKTile, unsigned, int>;
    const PvCopyIndex warp_idx_P = __builtin_ppu_to_uniform_b32(
        static_cast<PvCopyIndex>(idx_in_warpgroup) / PvCopyIndex(32));
    const PvCopyIndex cute_warp_P = T::kIsCrossCut
        ? (warp_idx_P % PvCopyIndex(T::kPvAtomLayoutM)) * PvCopyIndex(32)
        : static_cast<PvCopyIndex>(idx_in_warpgroup);
    auto smem_tiled_copy_P = make_tiled_copy_A(typename T::SmemCopyAtomP{}, tiled_mma);
    auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(cute_warp_P);
    // Vt is the B operand: keep the full warp index (warp*32) so each N-warp
    // reads its own half of the kBlockN tokens under (4,2). M128's folded
    // (warp%8)*32 coincides with warp*32 (kAtomLayoutM==8). read_firstlane here
    // is correct AND spill-free (unlike the builtin, which the K slice showed spills).
    auto smem_tiled_copy_Vt = make_tiled_copy_B(typename T::SmemCopyAtomVt{}, tiled_mma);
    const PvCopyIndex cute_warp_kv = __ppu_read_firstlane(
        static_cast<PvCopyIndex>(idx_in_warpgroup) / PvCopyIndex(32)) * PvCopyIndex(32);
    auto smem_thr_copy_Vt = smem_tiled_copy_Vt.get_thread_slice(cute_warp_kv);

    // TSM_LD_SWZL needs a mix tensor source; LDSM_N needs the bare tensor.
    auto tSsP = [&]() {
        if constexpr (T::kArch == 80) {
            auto descriptor_view = make_tensor(sP.data(), typename T::SmemLayoutPTsm{});
            return smem_thr_copy_P.partition_S(make_mix_tensor_like(descriptor_view));
        } else if constexpr (T::kIsCrossCut) {
            return smem_thr_copy_P.partition_S(make_mix_tensor_like(sP));
        } else {
            return smem_thr_copy_P.partition_S(sP);
        }
    }();
    auto tSsVt = smem_thr_copy_Vt.partition_S(make_mix_tensor_like(sKV_half));

    ThrMMA thr_mma = tiled_mma.get_slice(idx_in_warpgroup);
    if constexpr (T::kIsCrossCut && T::kUsePv2x4) {
        constexpr int kReductionSlices = T::kBlockN / 16;
        static_assert(kReductionSlices == 4);
        auto sP_seed = local_tile(
            sP, Shape<Int<T::BLOCK_SIZE_M>, _16>{}, Coord<_0, _0>{});
        auto sV_seed = local_tile(
            sKV_half, Shape<Int<T::kHeadDimV / 2>, _16>{}, Coord<_0, _0>{});
        Tensor rP0 = thr_mma.partition_fragment_A(sP_seed);
        Tensor rP1 = thr_mma.partition_fragment_A(sP_seed);
        Tensor rV0 = thr_mma.partition_fragment_B(sV_seed);
        Tensor rV1 = thr_mma.partition_fragment_B(sV_seed);
        Tensor cP0 = smem_thr_copy_P.retile_D(rP0);
        Tensor cP1 = smem_thr_copy_P.retile_D(rP1);
        Tensor cV0 = smem_thr_copy_Vt.retile_D(rV0);
        Tensor cV1 = smem_thr_copy_Vt.retile_D(rV1);
        CUTE_STATIC_ASSERT_V(size<0>(tSsP) == size<0>(cP0));
        CUTE_STATIC_ASSERT_V(size<1>(tSsP) == size<1>(cP0));
        CUTE_STATIC_ASSERT_V(size<2>(tSsP) == Int<kReductionSlices>{});
        CUTE_STATIC_ASSERT_V(size<2>(cP0) == _1{});
        CUTE_STATIC_ASSERT_V(size<0>(tSsVt) == size<0>(cV0));
        CUTE_STATIC_ASSERT_V(size<1>(tSsVt) == size<1>(cV0));
        CUTE_STATIC_ASSERT_V(size<2>(tSsVt) == Int<kReductionSlices>{});
        CUTE_STATIC_ASSERT_V(size<2>(cV0) == _1{});

        constexpr bool kLoadPFirst = T::kArch == 80 ||
            (kHs64V32PackedEven<T> && !Hs64HasFusedHooks<T>::value) ||
            (kHs64PrefillGroupedQueries<T> && T::kHasExtraKTile);
        auto load0 = [&](auto k) {
            if constexpr (kLoadPFirst) {
                cute::copy(smem_tiled_copy_P, tSsP(_, _, k), cP0(_, _, _0{}));
            }
            cute::copy(smem_tiled_copy_Vt, tSsVt(_, _, k), cV0(_, _, _0{}));
            if constexpr (!kLoadPFirst) {
                cute::copy(smem_tiled_copy_P, tSsP(_, _, k), cP0(_, _, _0{}));
            }
        };
        auto load1 = [&](auto k) {
            if constexpr (kLoadPFirst) {
                cute::copy(smem_tiled_copy_P, tSsP(_, _, k), cP1(_, _, _0{}));
            }
            cute::copy(smem_tiled_copy_Vt, tSsVt(_, _, k), cV1(_, _, _0{}));
            if constexpr (!kLoadPFirst) {
                cute::copy(smem_tiled_copy_P, tSsP(_, _, k), cP1(_, _, _0{}));
            }
        };
        if constexpr (!std::is_same_v<PeerP, Hs64NoPvPeer>) {
            static_assert(T::kArch == 80 && T::kIsPrefill && !PRIME_FIRST_P);
            auto peer_descriptor = make_tensor(peer_p->data(), typename T::SmemLayoutPTsm{});
            auto tSsPeerP = smem_thr_copy_P.partition_S(make_mix_tensor_like(peer_descriptor));
            auto tSsPeerV = smem_thr_copy_Vt.partition_S(make_mix_tensor_like(*peer_v));
            CUTE_STATIC_ASSERT_V(size(tSsPeerP) == size(tSsP));
            CUTE_STATIC_ASSERT_V(size(tSsPeerV) == size(tSsVt));

            auto load_next = [&](auto k, auto& cP, auto& cV) {
                constexpr int ki = decltype(k)::value;
                if constexpr (ki < kReductionSlices) {
                    cute::copy(smem_tiled_copy_P, tSsP(_, _, k), cP(_, _, _0{}));
                    cute::copy(smem_tiled_copy_Vt, tSsVt(_, _, k), cV(_, _, _0{}));
                } else {
                    auto offset = Int<ki - kReductionSlices>{};
                    cute::copy(smem_tiled_copy_P, tSsPeerP(_, _, offset), cP(_, _, _0{}));
                    cute::copy(smem_tiled_copy_Vt, tSsPeerV(_, _, offset), cV(_, _, _0{}));
                }
            };
            // Continue the existing K16 prefetch across the two P/V tiles.
            // Both tiles were published by the same CTA barrier. Keep the
            // local tile's four products before the peer tile's four products.
            load0(_0{});
            for_each(make_int_sequence<2 * kReductionSlices>{}, [&](auto k) {
                constexpr int ki = decltype(k)::value;
                if constexpr (ki + 1 < 2 * kReductionSlices) {
                    if constexpr ((ki & 1) == 0) {
                        load_next(Int<ki + 1>{}, cP1, cV1);
                    } else {
                        load_next(Int<ki + 1>{}, cP0, cV0);
                    }
                }
                if constexpr ((ki & 1) == 0) {
                    cute::gemm(tiled_mma, rP0(_, _, _0{}), rV0(_, _, _0{}), rO);
                } else {
                    cute::gemm(tiled_mma, rP1(_, _, _0{}), rV1(_, _, _0{}), rO);
                }
            });
            return;
        }
        constexpr bool kSwaPair = [] {
            if constexpr (Hs64HasFusedHooks<T>::value) return T::kSwaPairedSoftmax;
            return false;
        }();
        if constexpr ((kPackedMain<T> == 256 || kSwaPair) && !PRIME_FIRST_P) {
            if (narrow_main_tail) {
                load0(_0{});
                cute::gemm(tiled_mma, rP0(_, _, _0{}), rV0(_, _, _0{}), rO);
                return;
            }
        }
        if constexpr (PRIME_FIRST_P) {
            static_assert(T::kHasExtraKTile);
            CUTE_STATIC_ASSERT_V(size<1>(cP0) == Int<2>{});
            CUTE_STATIC_ASSERT_V(size(cP0(_, _0{}, _0{})) == Int<8>{});
            // Publish only the first 8-BF16 P operand into its existing slot.
            cute::copy(smem_tiled_copy_P,
                tSsP(_, _0{}, _0{}), cP0(_, _0{}, _0{}));
            after_first_p();
            cute::copy(smem_tiled_copy_Vt, tSsVt(_, _, _0{}), cV0(_, _, _0{}));
            cute::copy(smem_tiled_copy_P,
                tSsP(_, _1{}, _0{}), cP0(_, _1{}, _0{}));
        } else {
            load0(_0{});
        }
        if constexpr (kPackedMain<T> != 0 || kV40CompleteQueries<T>) {
            // V columns have separate output accumulators. Issue the next
            // V fragment between independent PV products in the current K slice.
            auto multiply_columns = [&](auto step, auto& current_p, auto& current_v,
                                        auto& next_p, auto& next_v) {
                constexpr int k = decltype(step)::value;
                if constexpr (k + 1 < kReductionSlices) {
                    cute::copy(smem_tiled_copy_P, tSsP(_, _, Int<k + 1>{}), next_p(_, _, _0{}));
                }
                for_each(make_int_sequence<decltype(size<1>(current_v))::value>{}, [&](auto n) {
                    if constexpr (k + 1 < kReductionSlices) {
                        cute::copy(smem_tiled_copy_Vt, tSsVt(_, n, Int<k + 1>{}), next_v(_, n, _0{}));
                    }
                    for_each(make_int_sequence<decltype(size<1>(current_p))::value>{}, [&](auto m) {
                        cute::gemm(tiled_mma, current_p(_, m, _0{}), current_v(_, n, _0{}), rO(_, m, n));
                    });
                });
            };
            for_each(make_int_sequence<kReductionSlices>{}, [&](auto k) {
                if constexpr (decltype(k)::value % 2 == 0)
                    multiply_columns(k, rP0, rV0, cP1, cV1);
                else
                    multiply_columns(k, rP1, rV1, cP0, cV0);
            });
            return;
        }
        for_each(make_int_sequence<kReductionSlices>{}, [&](auto k) {
            constexpr int ki = decltype(k)::value;
            if constexpr (ki + 1 < kReductionSlices) {
                if constexpr (((ki + 1) & 1) == 0) {
                    load0(Int<ki + 1>{});
                } else {
                    load1(Int<ki + 1>{});
                }
            }
            if constexpr ((ki & 1) == 0) {
                cute::gemm(tiled_mma, rP0(_, _, _0{}), rV0(_, _, _0{}), rO);
            } else {
                cute::gemm(tiled_mma, rP1(_, _, _0{}), rV1(_, _, _0{}), rO);
            }
        });
        return;
    }
    Tensor thr_mma_sP = thr_mma.partition_fragment_A(sP);
    Tensor thr_mma_sKV_half = thr_mma.partition_fragment_B(sKV_half); // (MMA, 1, 64/16=4)

    Tensor rP_copy_view = smem_thr_copy_P.retile_D(thr_mma_sP);
    Tensor rVt_copy_view = smem_thr_copy_Vt.retile_D(thr_mma_sKV_half);


    cute::copy(smem_tiled_copy_P, tSsP, rP_copy_view);
    cute::copy(smem_tiled_copy_Vt, tSsVt, rVt_copy_view);
    // gemm must consume the MMA fragments, not the copy views: retile_D reorders
    // for the copy and under (4,2) that layout is no longer isomorphic to the
    // MMA fragment layout (the N-atom adds a split that (8,1) does not have).
    gemm(rO, thr_mma_sP, thr_mma_sKV_half, tiled_mma);
}

template <
    typename T,
    bool DO_OOB_FILLING,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2,
    typename Engine3, typename Layout3,
    typename Engine4, typename Layout4,
    typename EngineVI, typename LayoutVI>
__forceinline__ __device__ Wg0SoftmaxSums wg0_bunch_0(
    Tensor<Engine0, Layout0> &rPb,	// ((2, 2, 8), 1, 1)
    Tensor<Engine1, Layout1> &rP0,     // ((2, 2, 8), 1, 1)
    Tensor<Engine2, Layout2> &rO0,     // ((2, 2, 32), 1, 1)
    Tensor<Engine3, Layout3> &sScale0, // (BLOCK_SIZE_M)
    Tensor<Engine4, Layout4> &sM,      // (BLOCK_SIZE_M)
    float rL[2],
    float scale_softmax_log2,
    int start_token_idx,
    int idx_in_warpgroup,
    Tensor<EngineVI, LayoutVI> &smem_valid_indices,
    int valid_indices_buf,
    float* smem_cross_n_reduction)
{
    Wg0SoftmaxSums sums;
    // D576 accumulates rL independently in both N-warps. Read both old row
    // maxima before either N-warp can publish an update; the existing cross-N
    // max barrier below completes this read-before-write handoff.
    float old_max[2];
    if constexpr (!T::kUsePv2x4) {
        CUTLASS_PRAGMA_UNROLL
        for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
            int row_idx = get_AorC_row_idx<T::kAtomLayoutM>(
                local_row_idx, idx_in_warpgroup);
            old_max[local_row_idx] = sM(row_idx);
        }
    }

    // Preload smem_valid_indices into registers to hide SMEM latency
    // from the __shfl_xor_sync critical path.
    // Cross-cut: each N-warp only needs its own 16 cols -> 2 groups of 2 = 4 values.
    // Non-cross-cut: full 32 cols -> 4 groups of 2 = 8 values.
    int lane4 = idx_in_warpgroup % 4;
    int r_valid[T::kIsCrossCut ? (T::kBlockN/16*2) : 8];
    if constexpr (T::kIsCrossCut) {
        int warp_n_idx = (idx_in_warpgroup / 32) / T::kAtomLayoutM;
        if constexpr (kHs64RawValidGrouped<T>) {
            hs64_load_valid_quad<T>(smem_valid_indices, valid_indices_buf,
                lane4, warp_n_idx, r_valid);
        } else {
            constexpr int NCG = T::kBlockN / 16;   // column groups: 2 (N32) / 4 (N64)
            #pragma unroll
            for (int cg = 0; cg < NCG; cg++) {
                int base = (cg / 2) * 32 + warp_n_idx * 16 + (cg % 2) * 8 + lane4 * T::kScoreLaneStride;
                hs64_load_valid_pair<T>(smem_valid_indices, valid_indices_buf, base,
                                      r_valid[cg*2], r_valid[cg*2+1]);
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int base = (k * 8 + lane4 * T::kScoreLaneStride) % T::kBlockN;
            hs64_load_valid_pair<T>(smem_valid_indices, valid_indices_buf, base,
                                  r_valid[k*2], r_valid[k*2+1]);
        }
    }
     // This piece of code is tightly coupled [Accumulate's layout](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/wgmma-64N16-D.png)
    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        int row_idx = get_AorC_row_idx<T::kAtomLayoutM>(local_row_idx, idx_in_warpgroup);

        // Mask, and get row-wise max
        float cur_max = MAX_INIT_VAL;
        if constexpr (T::kIsCrossCut) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rP0); i += 4) {
                int g = i / 4;
                int rv_base = g * 2;
                hs64_acc<T>(rP0, i)   = r_valid[rv_base]     ? hs64_acc<T>(rP0, i)   : MAX_INIT_VAL;
                hs64_acc<T>(rP0, i+1) = r_valid[rv_base + 1] ? hs64_acc<T>(rP0, i+1) : MAX_INIT_VAL;
                cur_max = max(cur_max, max(hs64_acc<T>(rP0, i), hs64_acc<T>(rP0, i+1)));
            }
        } else {
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rP0); i += 4) {
                int k_base = ((i/4) % 4) * 2;
                hs64_acc<T>(rP0, i)   = r_valid[k_base]     ? hs64_acc<T>(rP0, i)   : MAX_INIT_VAL;
                hs64_acc<T>(rP0, i+1) = r_valid[k_base + 1] ? hs64_acc<T>(rP0, i+1) : MAX_INIT_VAL;
                cur_max = max(cur_max, max(hs64_acc<T>(rP0, i), hs64_acc<T>(rP0, i+1)));
            }
        }
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));

        // Cross-N-warp max reduction (4,2): merge the two N-warps' partials.
        if constexpr (T::kIsCrossCut) {
            int warp_n_idx = (idx_in_warpgroup / 32) / T::kAtomLayoutM;
            if (idx_in_warpgroup % 4 == 0) {
                smem_cross_n_reduction[((int)(threadIdx.x >> 8) * 2 + warp_n_idx) * T::kBlockM + row_idx] = cur_max;
            }
            {
                int _wm = (idx_in_warpgroup / 32) % T::kAtomLayoutM;
                int _bar_id = 7 + (int)(threadIdx.x >> 8) * 4 + _wm;
                hs64_shared_exchange_sync<T>(_bar_id, 64);
            }
            if (kHs64DirectPeerMax<T> || idx_in_warpgroup % 4 == 0) {
                float partner_max = smem_cross_n_reduction[((int)(threadIdx.x >> 8) * 2 + (1 - warp_n_idx)) * T::kBlockM + row_idx];
                cur_max = max(cur_max, partner_max);
            }
            {
                int lane = threadIdx.x & 31;
                if constexpr (!kHs64DirectPeerMax<T>)
                    cur_max = __shfl_sync(0xffffffff, cur_max, (lane / 4) * 4);
            }
        }

        // Update sM and sL
        cur_max *= scale_softmax_log2;
        float new_max;
        float scale_for_old;
        if constexpr (T::kUsePv2x4) {
            new_max = max(sM(row_idx), cur_max);
            scale_for_old = exp2f(sM(row_idx) - new_max);
            __syncwarp();
        } else {
            new_max = max(old_max[local_row_idx], cur_max);
            scale_for_old = exp2f(old_max[local_row_idx] - new_max);
        }
        if (idx_in_warpgroup%4 == 0 && (idx_in_warpgroup / 32) < T::kAtomLayoutM) {
            sScale0(row_idx) = scale_for_old;
            sM(row_idx) = new_max;
        }

        // Scale, exp, and get row-wise expsum
        float cur_sum = 0;
        CUTLASS_PRAGMA_UNROLL
        for (int i = local_row_idx ? 2 : 0; i < size(rP0); i += 4) {
            hs64_acc<T>(rP0, i) = exp2f(hs64_acc<T>(rP0, i)*scale_softmax_log2 - new_max);
            hs64_acc<T>(rP0, i+1) = exp2f(hs64_acc<T>(rP0, i+1)*scale_softmax_log2 - new_max);
            hs64_acc<T>(rPb, i) = (typename T::InputT)hs64_acc<T>(rP0, i);
            hs64_acc<T>(rPb, i+1) = (typename T::InputT)hs64_acc<T>(rP0, i+1);
            cur_sum += hs64_acc<T>(rP0, i) + hs64_acc<T>(rP0, i+1);
        }
        if constexpr (T::kUsePv2x4) {
            if (local_row_idx == 0) {
                sums.row0 = cur_sum;
            } else {
                sums.row1 = cur_sum;
            }
        } else {
            rL[local_row_idx] = rL[local_row_idx]*scale_for_old + cur_sum;
        }
    }
    return sums;
}

template <
    typename T,
    bool DO_OOB_FILLING,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2,
    typename Engine3, typename Layout3,
    typename Engine4, typename Layout4,
    typename EngineVI, typename LayoutVI>
__forceinline__ __device__ Wg0SoftmaxSums wg0_bunch_0_uniform_geometry(
    Tensor<Engine0, Layout0> &rPb,	// ((2, 2, 8), 1, 1)
    Tensor<Engine1, Layout1> &rP0,     // ((2, 2, 8), 1, 1)
    Tensor<Engine2, Layout2> &rO0,     // ((2, 2, 32), 1, 1)
    Tensor<Engine3, Layout3> &sScale0, // (BLOCK_SIZE_M)
    Tensor<Engine4, Layout4> &sM,      // (BLOCK_SIZE_M)
    float rL[2],
    float scale_softmax_log2,
    int start_token_idx,
    int idx_in_warpgroup,
    int wg_idx,
    Tensor<EngineVI, LayoutVI> &smem_valid_indices,
    int valid_indices_buf,
    float* smem_cross_n_reduction)
{
    Wg0SoftmaxSums sums;
    // WG0 already has a warp-uniform index. Keep warp geometry scalar instead
    // of rebuilding it from vector thread indices in each softmax iteration.
    const int softmax_warp = [&]() {
        // The uniform builtin does not carry threadIdx's range into this helper.
        // A warpgroup has eight warps; preserve that bound for address folding.
        if constexpr (T::kHasExtraKTile) return wg_idx & 7;
        else return idx_in_warpgroup / 32;
    }();
    const int softmax_wg = T::kHasExtraKTile ? 0 : int(threadIdx.x >> 8);
    auto row_of = [&](int local_row_idx) {
        if constexpr (T::kHasExtraKTile) {
            return (softmax_warp % T::kAtomLayoutM) * 16
                 + local_row_idx * 8 + ((idx_in_warpgroup & 31) >> 2);
        } else {
            return get_AorC_row_idx<T::kAtomLayoutM>(local_row_idx, idx_in_warpgroup);
        }
    };
    // D576 accumulates rL independently in both N-warps. Read both old row
    // maxima before either N-warp can publish an update; the existing cross-N
    // max barrier below completes this read-before-write handoff.
    float old_max[2];
    if constexpr (!T::kUsePv2x4) {
        CUTLASS_PRAGMA_UNROLL
        for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
            int row_idx = row_of(local_row_idx);
            old_max[local_row_idx] = sM(row_idx);
        }
    }

    // Preload smem_valid_indices into registers to hide SMEM latency
    // from the __shfl_xor_sync critical path.
    // Cross-cut: each N-warp only needs its own 16 cols -> 2 groups of 2 = 4 values.
    // Non-cross-cut: full 32 cols -> 4 groups of 2 = 8 values.
    int lane4 = idx_in_warpgroup % 4;
    int r_valid[T::kIsCrossCut ? (T::kBlockN/16*2) : 8];
    if constexpr (T::kIsCrossCut) {
        int warp_n_idx = softmax_warp / T::kAtomLayoutM;
        if constexpr (kHs64RawValidity<T>) {
            hs64_load_valid_quad<T>(smem_valid_indices, valid_indices_buf,
                lane4, warp_n_idx, r_valid);
        } else {
            constexpr int NCG = T::kBlockN / 16;
            #pragma unroll
            for (int cg = 0; cg < NCG; cg++) {
                int base = (cg / 2) * 32 + warp_n_idx * 16 + (cg % 2) * 8 + lane4 * T::kScoreLaneStride;
                hs64_load_valid_pair<T>(smem_valid_indices, valid_indices_buf, base,
                                      r_valid[cg*2], r_valid[cg*2+1]);
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int base = (k * 8 + lane4 * T::kScoreLaneStride) % T::kBlockN;
            hs64_load_valid_pair<T>(smem_valid_indices, valid_indices_buf, base,
                                  r_valid[k*2], r_valid[k*2+1]);
        }
    }
    // SM89 D576 prefill and packed V3.2 decode can publish both rows
    // before a single cross-N rendezvous. Keep the two softmax updates
    // independent so score rounding and online rescaling stay unchanged.
    constexpr bool kFusedCrossNMax =
        (T::kIsPrefill || kHs64V32PackedEven<T>) && T::kArch == 89 && T::kHasExtraKTile &&
        T::kIsCrossCut;
    // Apply masking after score scaling on packed V3.2 decode so arbitrarily
    // small softmax scales cannot lift masked entries above MAX_INIT_VAL_SM.
    constexpr bool kPostScaleMask = kHs64V32PackedEven<T>;
    float fused_cur_max[2];
    if constexpr (kFusedCrossNMax) {
        const int warp_n_idx = softmax_warp / T::kAtomLayoutM;
        CUTLASS_PRAGMA_UNROLL
        for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
            const int row_idx = row_of(local_row_idx);
            float cur_max = kPostScaleMask ? -INFINITY : MAX_INIT_VAL;
            // Two independent max chains hide part of the local reduction
            // latency. Merge within this row before the existing shuffles.
            float cur_max_alt = kPostScaleMask ? -INFINITY : MAX_INIT_VAL;
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rP0); i += 4) {
                const int rv_base = (i / 4) * 2;
                if constexpr (kPostScaleMask) {
                    hs64_acc<T>(rP0, i) = r_valid[rv_base]
                        ? hs64_acc<T>(rP0, i) * scale_softmax_log2 : -INFINITY;
                    hs64_acc<T>(rP0, i + 1) = r_valid[rv_base + 1]
                        ? hs64_acc<T>(rP0, i + 1) * scale_softmax_log2 : -INFINITY;
                } else {
                    hs64_acc<T>(rP0, i) = r_valid[rv_base]
                        ? hs64_acc<T>(rP0, i) : MAX_INIT_VAL;
                    hs64_acc<T>(rP0, i + 1) = r_valid[rv_base + 1]
                        ? hs64_acc<T>(rP0, i + 1) : MAX_INIT_VAL;
                }
                float& acc = (kHs64V32PackedEven<T> && ((i / 4) & 1)) ? cur_max_alt : cur_max;
                acc = max(acc, max(hs64_acc<T>(rP0, i), hs64_acc<T>(rP0, i + 1)));
            }
            if constexpr (kHs64V32PackedEven<T>) cur_max = max(cur_max, cur_max_alt);
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));
            fused_cur_max[local_row_idx] = cur_max;
            if (idx_in_warpgroup % 4 == 0) {
                smem_cross_n_reduction[
                    (softmax_wg * 2 + warp_n_idx) * T::kBlockM + row_idx] =
                    cur_max;
            }
        }
        const int warp_m = softmax_warp % T::kAtomLayoutM;
        hs64_shared_exchange_sync<T>(7 + softmax_wg * 4 + warp_m, 64);
        CUTLASS_PRAGMA_UNROLL
        for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
            float cur_max = fused_cur_max[local_row_idx];
            if (kHs64DirectPeerMax<T> || idx_in_warpgroup % 4 == 0) {
                const int row_idx = row_of(local_row_idx);
                const float partner_max = smem_cross_n_reduction[
                    (softmax_wg * 2 + (1 - warp_n_idx)) * T::kBlockM + row_idx];
                cur_max = max(cur_max, partner_max);
            }
            const int lane = threadIdx.x & 31;
            if constexpr (!kHs64DirectPeerMax<T>)
                cur_max = __shfl_sync(0xffffffff, cur_max, (lane / 4) * 4);
            fused_cur_max[local_row_idx] = cur_max;
        }
    }
     // This piece of code is tightly coupled [Accumulate's layout](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/wgmma-64N16-D.png)
    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        int row_idx = row_of(local_row_idx);

        // Mask, and get row-wise max
        float cur_max = MAX_INIT_VAL;
        if constexpr (kFusedCrossNMax) {
            cur_max = fused_cur_max[local_row_idx];
        } else if constexpr (T::kIsCrossCut) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rP0); i += 4) {
                int g = i / 4;
                int rv_base = g * 2;
                hs64_acc<T>(rP0, i)   = r_valid[rv_base]     ? hs64_acc<T>(rP0, i)   : MAX_INIT_VAL;
                hs64_acc<T>(rP0, i+1) = r_valid[rv_base + 1] ? hs64_acc<T>(rP0, i+1) : MAX_INIT_VAL;
                cur_max = max(cur_max, max(hs64_acc<T>(rP0, i), hs64_acc<T>(rP0, i+1)));
            }
        } else {
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rP0); i += 4) {
                int k_base = ((i/4) % 4) * 2;
                hs64_acc<T>(rP0, i)   = r_valid[k_base]     ? hs64_acc<T>(rP0, i)   : MAX_INIT_VAL;
                hs64_acc<T>(rP0, i+1) = r_valid[k_base + 1] ? hs64_acc<T>(rP0, i+1) : MAX_INIT_VAL;
                cur_max = max(cur_max, max(hs64_acc<T>(rP0, i), hs64_acc<T>(rP0, i+1)));
            }
        }
        if constexpr (!kFusedCrossNMax) {
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));
        }

        // Cross-N-warp max reduction (4,2): merge the two N-warps' partials.
        if constexpr (T::kIsCrossCut && !kFusedCrossNMax) {
            int warp_n_idx = softmax_warp / T::kAtomLayoutM;
            if (idx_in_warpgroup % 4 == 0) {
                smem_cross_n_reduction[(softmax_wg * 2 + warp_n_idx) * T::kBlockM + row_idx] = cur_max;
            }
            {
                int _wm = softmax_warp % T::kAtomLayoutM;
                int _bar_id = 7 + softmax_wg * 4 + _wm;
                hs64_shared_exchange_sync<T>(_bar_id, 64);
            }
            if (idx_in_warpgroup % 4 == 0) {
                float partner_max = smem_cross_n_reduction[(softmax_wg * 2 + (1 - warp_n_idx)) * T::kBlockM + row_idx];
                cur_max = max(cur_max, partner_max);
            }
            {
                int lane = threadIdx.x & 31;
                cur_max = __shfl_sync(0xffffffff, cur_max, (lane / 4) * 4);
            }
        }

        // Update sM and sL
        if constexpr (!kPostScaleMask) {
            cur_max *= scale_softmax_log2;
        }
        float new_max;
        float scale_for_old;
        if constexpr (T::kUsePv2x4) {
            new_max = max(sM(row_idx), cur_max);
            scale_for_old = exp2f(sM(row_idx) - new_max);
            __syncwarp();
        } else {
            new_max = max(old_max[local_row_idx], cur_max);
            scale_for_old = exp2f(old_max[local_row_idx] - new_max);
        }
        if (idx_in_warpgroup%4 == 0 && softmax_warp < T::kAtomLayoutM) {
            sScale0(row_idx) = scale_for_old;
            sM(row_idx) = new_max;
        }

        // Scale, exp, and get row-wise expsum
        float cur_sum = 0;
        CUTLASS_PRAGMA_UNROLL
        for (int i = local_row_idx ? 2 : 0; i < size(rP0); i += 4) {
            if constexpr (kPostScaleMask) {
                hs64_acc<T>(rP0, i) = exp2f(hs64_acc<T>(rP0, i) - new_max);
                hs64_acc<T>(rP0, i+1) = exp2f(hs64_acc<T>(rP0, i+1) - new_max);
            } else {
                hs64_acc<T>(rP0, i) = exp2f(hs64_acc<T>(rP0, i)*scale_softmax_log2 - new_max);
                hs64_acc<T>(rP0, i+1) = exp2f(hs64_acc<T>(rP0, i+1)*scale_softmax_log2 - new_max);
            }
            hs64_acc<T>(rPb, i) = (typename T::InputT)hs64_acc<T>(rP0, i);
            hs64_acc<T>(rPb, i+1) = (typename T::InputT)hs64_acc<T>(rP0, i+1);
            cur_sum += hs64_acc<T>(rP0, i) + hs64_acc<T>(rP0, i+1);
        }
        if constexpr (T::kUsePv2x4) {
            if (local_row_idx == 0) {
                sums.row0 = cur_sum;
            } else {
                sums.row1 = cur_sum;
            }
        } else {
            rL[local_row_idx] = rL[local_row_idx]*scale_for_old + cur_sum;
        }
    }
    return sums;
}

template <
    typename T,
    bool IS_BLK0_LAST,
    bool IS_BLK1_LAST,
    bool IS_BLK2_LAST,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2,
    typename Engine3, typename Layout3,
    typename Engine4, typename Layout4,
    typename Engine5, typename Layout5,
    typename EngineVI, typename LayoutVI>
__forceinline__ __device__ auto wg1_bunch_0(
    Tensor<Engine0, Layout0> &rP1b,	// ((2, 2, 8), 1, 1)
    Tensor<Engine1, Layout1> &sScale1, // (BLOCK_SIZE_M)
    Tensor<Engine2, Layout2> &rO1,     // ((2, 2, 32), 1, 1)
    Tensor<Engine3, Layout3> &sM,      // (BLOCK_SIZE_M)
    float rL[2],
    Tensor<Engine4, Layout4> const &sScale0, // (BLOCK_SIZE_M)
    Tensor<Engine5, Layout5> &rP1,           // ((2, 2, 8), 1, 1)
    float scale_softmax_log2,
    int start_token_idx,
    int idx_in_warpgroup,
    Tensor<EngineVI, LayoutVI> &smem_valid_indices,
    int valid_indices_buf,
    float* smem_cross_n_reduction,
    float r_cur_max_in[2] = nullptr)  // if non-null, skip mask+max (pre-computed)
{
    Wg1ScaleCache cache;
    const bool is_primary_n_warp =
        (idx_in_warpgroup / 32) < T::kAtomLayoutM;
    // For D576, bar1 makes WG0's sM update visible. Snapshot both shared rows,
    // then make the paired N-warps rendezvous before the primary overwrites sM.
    float old_max[2];
    if constexpr (!T::kUsePv2x4) {
        CUTLASS_PRAGMA_UNROLL
        for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
            int row_idx = get_AorC_row_idx<T::kAtomLayoutM>(
                local_row_idx, idx_in_warpgroup);
            old_max[local_row_idx] = sM(row_idx);
        }
        int warp_m_idx = (idx_in_warpgroup / 32) % T::kAtomLayoutM;
        int bar_id = 7 + (int)(threadIdx.x >> 8) * 4 + warp_m_idx;
        cutlass::arch::NamedBarrier::sync(
            64, static_cast<cutlass::arch::ReservedNamedBarriers>(bar_id));
    }

    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        int row_idx = get_AorC_row_idx<T::kAtomLayoutM>(local_row_idx, idx_in_warpgroup);

        float cur_max;
        if (r_cur_max_in) {
            cur_max = r_cur_max_in[local_row_idx];
        } else {
            // Preload smem_valid_indices into registers.
            // Cross-cut: each N-warp only needs its own 16 cols -> 4 values.
            int lane4 = idx_in_warpgroup % 4;
            int r_valid[T::kIsCrossCut ? (T::kBlockN/16*2) : 8];
            if constexpr (T::kIsCrossCut) {
                int warp_n_idx = (idx_in_warpgroup / 32) / T::kAtomLayoutM;
                constexpr int NCG = T::kBlockN / 16;   // column groups: 2 (N32) / 4 (N64)
                #pragma unroll
                for (int cg = 0; cg < NCG; cg++) {
                    int base = (cg / 2) * 32 + warp_n_idx * 16 + (cg % 2) * 8 + lane4 * T::kScoreLaneStride;
                    hs64_load_valid_pair<T>(smem_valid_indices, valid_indices_buf, base,
                                          r_valid[cg*2], r_valid[cg*2+1]);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int base = (k * 8 + lane4 * T::kScoreLaneStride) % T::kBlockN;
                    hs64_load_valid_pair<T>(smem_valid_indices, valid_indices_buf, base,
                                          r_valid[k*2], r_valid[k*2+1]);
                }
            }
            // Mask, and get row-wise max
            constexpr bool kPostScaleMask = kHs64V32PackedEven<T>;
            cur_max = kPostScaleMask ? -INFINITY : MAX_INIT_VAL;
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rP1); i += 4) {
                if constexpr (IS_BLK0_LAST) {
                    hs64_acc<T>(rP1, i) = hs64_acc<T>(rP1, i+1) = kPostScaleMask ? -INFINITY : MAX_INIT_VAL;
                } else if constexpr (T::kIsCrossCut) {
                    int g = i / 4;
                    int rv_base = g * 2;
                    if constexpr (kPostScaleMask) {
                        hs64_acc<T>(rP1, i)   = r_valid[rv_base]     ? hs64_acc<T>(rP1, i) * scale_softmax_log2   : -INFINITY;
                        hs64_acc<T>(rP1, i+1) = r_valid[rv_base + 1] ? hs64_acc<T>(rP1, i+1) * scale_softmax_log2 : -INFINITY;
                    } else {
                        hs64_acc<T>(rP1, i)   = r_valid[rv_base]     ? hs64_acc<T>(rP1, i)   : MAX_INIT_VAL;
                        hs64_acc<T>(rP1, i+1) = r_valid[rv_base + 1] ? hs64_acc<T>(rP1, i+1) : MAX_INIT_VAL;
                    }
                } else {
                    int k_base = ((i/4) % 4) * 2;
                    if constexpr (kPostScaleMask) {
                        hs64_acc<T>(rP1, i)   = r_valid[k_base]     ? hs64_acc<T>(rP1, i) * scale_softmax_log2   : -INFINITY;
                        hs64_acc<T>(rP1, i+1) = r_valid[k_base + 1] ? hs64_acc<T>(rP1, i+1) * scale_softmax_log2 : -INFINITY;
                    } else {
                        hs64_acc<T>(rP1, i)   = r_valid[k_base]     ? hs64_acc<T>(rP1, i)   : MAX_INIT_VAL;
                        hs64_acc<T>(rP1, i+1) = r_valid[k_base + 1] ? hs64_acc<T>(rP1, i+1) : MAX_INIT_VAL;
                    }
                }
                cur_max = max(cur_max, max(hs64_acc<T>(rP1, i), hs64_acc<T>(rP1, i+1)));
            }

            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));

            // Cross-N-warp max reduction (4,2): merge the two N-warps' partials.
            if constexpr (T::kIsCrossCut) {
                int warp_n_idx = (idx_in_warpgroup / 32) / T::kAtomLayoutM;
                if (idx_in_warpgroup % 4 == 0) {
                    smem_cross_n_reduction[((int)(threadIdx.x >> 8) * 2 + warp_n_idx) * T::kBlockM + row_idx] = cur_max;
                }
                {
                    int _wm = (idx_in_warpgroup / 32) % T::kAtomLayoutM;
                    int _bar_id = 7 + (int)(threadIdx.x >> 8) * 4 + _wm;
                    cutlass::arch::NamedBarrier::sync(
                        64, static_cast<cutlass::arch::ReservedNamedBarriers>(_bar_id));
                }
                if (idx_in_warpgroup % 4 == 0) {
                    float partner_max = smem_cross_n_reduction[((int)(threadIdx.x >> 8) * 2 + (1 - warp_n_idx)) * T::kBlockM + row_idx];
                    cur_max = max(cur_max, partner_max);
                }
                {
                    int lane = threadIdx.x & 31;
                    cur_max = __shfl_sync(0xffffffff, cur_max, (lane / 4) * 4);
                }
            }
            if constexpr (!kPostScaleMask) {
                cur_max *= scale_softmax_log2;
            }
        }

        float new_max;
        float scale_for_old;
        if constexpr (T::kUsePv2x4) {
            float old_max_pv = sM(row_idx);
            new_max = max(old_max_pv, cur_max);
            scale_for_old = exp2f(old_max_pv - new_max);
            __syncwarp();
        } else {
            new_max = max(old_max[local_row_idx], cur_max);
            scale_for_old = exp2f(old_max[local_row_idx] - new_max);
        }
        // Only primary M-warps write sM/sScale (prevents aliased warp double-write).
        if (idx_in_warpgroup%4 == 0 && (idx_in_warpgroup / 32) < T::kAtomLayoutM) {
            sM(row_idx) = new_max;
            sScale1(row_idx) = scale_for_old;
        }

        // Scale, exp, and get row-wise expsum
        float cur_sum = 0;
        if constexpr (!IS_BLK0_LAST) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rP1); i += 4) {
                if constexpr (T::kUsePv2x4 || kHs64V32PackedEven<T>) {
                    hs64_acc<T>(rP1, i) = exp2f(hs64_acc<T>(rP1, i) - new_max);
                    hs64_acc<T>(rP1, i + 1) = exp2f(hs64_acc<T>(rP1, i + 1) - new_max);
                } else {
                    hs64_acc<T>(rP1, i) = exp2f(hs64_acc<T>(rP1, i) * scale_softmax_log2 - new_max);
                    hs64_acc<T>(rP1, i + 1) = exp2f(hs64_acc<T>(rP1, i + 1) * scale_softmax_log2 - new_max);
                }
                hs64_acc<T>(rP1b, i) = (typename T::InputT)hs64_acc<T>(rP1, i);
                hs64_acc<T>(rP1b, i+1) = (typename T::InputT)hs64_acc<T>(rP1, i+1);
                cur_sum += hs64_acc<T>(rP1, i) + hs64_acc<T>(rP1, i+1);
            }
        }

        float scale0_for_o1 = sScale0(row_idx);
        float cur_scale_for_o1 = scale_for_old * scale0_for_o1;
        // Only the primary N-warp owns the pre-update sM value. Secondary
        // N-warps cache stable scale0 and combine it with sScale1 after bar2.
        if (local_row_idx == 0) {
            cache.row0 = is_primary_n_warp ? cur_scale_for_o1 : scale0_for_o1;
        } else {
            cache.row1 = is_primary_n_warp ? cur_scale_for_o1 : scale0_for_o1;
        }
        if constexpr (!T::kUsePv2x4) {
            // Reuse the factor already live for rL instead of reloading both
            // shared scales after bar2.
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rO1); i += 4) {
                hs64_acc<T>(rO1, i) = hs64_acc<T>(rO1, i)*cur_scale_for_o1;
                hs64_acc<T>(rO1, i+1) = hs64_acc<T>(rO1, i+1)*cur_scale_for_o1;
            }
        }

        if constexpr (T::kUsePv2x4) {
            if (local_row_idx == 0) {
                cache.sum0 = cur_sum;
            } else {
                cache.sum1 = cur_sum;
            }
        } else {
            rL[local_row_idx] = rL[local_row_idx]*cur_scale_for_o1 + cur_sum;
        }
    }
    return cache;
}

// wg1_bunch_0_pre: compute cur_max before barrier (doesn't depend on sM)
// Masks rP1 and computes per-row cur_max via warp shuffle reduce.
template<
    typename T,
    bool IS_BLK0_LAST,
    typename Engine5, typename Layout5,
    typename EngineVI, typename LayoutVI>
__forceinline__ __device__ void wg1_bunch_0_pre(
    float r_cur_max[2],                // output: per-row cur_max * scale
    Tensor<Engine5, Layout5> &rP1,           // ((2, 2, 8), 1, 1)
    float scale_softmax_log2,
    int idx_in_warpgroup,
    Tensor<EngineVI, LayoutVI> &smem_valid_indices,
    int valid_indices_buf)
{
    int r_valid[8];
    int lane4 = idx_in_warpgroup % 4;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int base = (k * 8 + lane4 * T::kScoreLaneStride) % T::kBlockN;
        hs64_load_valid_pair<T>(smem_valid_indices, valid_indices_buf, base,
                              r_valid[k*2], r_valid[k*2+1]);
    }
    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        float cur_max = MAX_INIT_VAL;
        CUTLASS_PRAGMA_UNROLL
        for (int i = local_row_idx ? 2 : 0; i < size(rP1); i += 4) {
            if constexpr (IS_BLK0_LAST) {
                hs64_acc<T>(rP1, i) = hs64_acc<T>(rP1, i+1) = MAX_INIT_VAL;
            } else {
                int k_base = ((i/4) % 4) * 2;
                hs64_acc<T>(rP1, i)   = r_valid[k_base]     ? hs64_acc<T>(rP1, i)   : MAX_INIT_VAL;
                hs64_acc<T>(rP1, i+1) = r_valid[k_base + 1] ? hs64_acc<T>(rP1, i+1) : MAX_INIT_VAL;
            }
            cur_max = max(cur_max, max(hs64_acc<T>(rP1, i), hs64_acc<T>(rP1, i+1)));
        }
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));
        r_cur_max[local_row_idx] = cur_max * scale_softmax_log2;
    }
}

// Cross-cut variant of wg1_bunch_0_pre. The mask/max reduction is independent
// of sM/sScale0, so it can fill WG1's CTA-bar1 wait window.
template<
    typename T,
    bool IS_BLK0_LAST,
    bool PUBLISH_MAX = true,
    typename Engine5, typename Layout5,
    typename EngineVI, typename LayoutVI>
__forceinline__ __device__ void wg1_bunch_0_pre_crosscut(
    float r_cur_max[2],
    Tensor<Engine5, Layout5> &rP1,
    float scale_softmax_log2,
    int idx_in_warpgroup,
    Tensor<EngineVI, LayoutVI> &smem_valid_indices,
    int valid_indices_buf,
    float* smem_cross_n_reduction,
    const unsigned (&preloaded_valid_words)[2])
{
    static_assert(T::kIsCrossCut);
    constexpr int NCG = T::kBlockN / 16;
    int r_valid[NCG * 2];
    int lane4 = idx_in_warpgroup % 4;
    int warp_n_idx = (idx_in_warpgroup / 32) / T::kAtomLayoutM;

    if constexpr (T::kHasExtraKTile) {
        if constexpr (T::kIsPrefill && T::kArch == 89) {
            const unsigned shift = (static_cast<unsigned>(lane4) & 1u) * 16u;
            CUTLASS_PRAGMA_UNROLL
            for (int cg = 0; cg < 4; ++cg) {
                const unsigned bits = preloaded_valid_words[cg & 1];
                r_valid[2 * cg] = (bits >> (shift + (cg / 2) * 4)) & 1u;
                r_valid[2 * cg + 1] =
                    (bits >> (shift + (cg / 2) * 4 + 8)) & 1u;
            }
        } else {
            hs64_load_valid_quad<T>(smem_valid_indices, valid_indices_buf,
                lane4, warp_n_idx, r_valid);
        }
    } else if constexpr (kHs64RawValidGrouped<T>) {
        hs64_load_valid_quad<T>(smem_valid_indices, valid_indices_buf,
            lane4, warp_n_idx, r_valid);
    } else {
        #pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            int base = (cg / 2) * 32 + warp_n_idx * 16 + (cg % 2) * 8 + lane4 * T::kScoreLaneStride;
            hs64_load_valid_pair<T>(smem_valid_indices, valid_indices_buf, base,
                                  r_valid[cg * 2], r_valid[cg * 2 + 1]);
        }
    }

    // Publish both rows before the caller's existing CTA bar1.

    int row_idx0 = get_AorC_row_idx<T::kAtomLayoutM>(0, idx_in_warpgroup);
    constexpr bool kPostScaleMask = kHs64V32PackedEven<T>;
    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        int row_idx = row_idx0 + local_row_idx * 8;
        float cur_max = kPostScaleMask ? -INFINITY : MAX_INIT_VAL;
        CUTLASS_PRAGMA_UNROLL
        for (int i = local_row_idx ? 2 : 0; i < size(rP1); i += 4) {
            if constexpr (IS_BLK0_LAST) {
                hs64_acc<T>(rP1, i) = hs64_acc<T>(rP1, i + 1) = kPostScaleMask ? -INFINITY : MAX_INIT_VAL;
            } else {
                int rv_base = (i / 4) * 2;
                if constexpr (kPostScaleMask) {
                    hs64_acc<T>(rP1, i) = r_valid[rv_base] ? hs64_acc<T>(rP1, i) * scale_softmax_log2 : -INFINITY;
                    hs64_acc<T>(rP1, i + 1) = r_valid[rv_base + 1] ? hs64_acc<T>(rP1, i + 1) * scale_softmax_log2 : -INFINITY;
                } else {
                    hs64_acc<T>(rP1, i) = r_valid[rv_base] ? hs64_acc<T>(rP1, i) : MAX_INIT_VAL;
                    hs64_acc<T>(rP1, i + 1) = r_valid[rv_base + 1] ? hs64_acc<T>(rP1, i + 1) : MAX_INIT_VAL;
                }
            }
            cur_max = max(cur_max, max(hs64_acc<T>(rP1, i), hs64_acc<T>(rP1, i + 1)));
        }
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));
        // D512: move the existing score-scale multiplies ahead of CTA bar1 so
        // independent register work overlaps WG0's scale publication latency.
        if constexpr (T::kUsePv2x4 && !IS_BLK0_LAST && !kPostScaleMask) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rP1); i += 4) {
                hs64_acc<T>(rP1, i) *= scale_softmax_log2;
                hs64_acc<T>(rP1, i + 1) *= scale_softmax_log2;
            }
        }
        r_cur_max[local_row_idx] = cur_max;
        if constexpr (PUBLISH_MAX) {
            if (idx_in_warpgroup % 4 == 0) {
                smem_cross_n_reduction[((int)(threadIdx.x >> 8) * 2 + warp_n_idx) * T::kBlockM + row_idx] = cur_max;
            }
        }
    }

    // The caller immediately enters CTA bar1. Let that existing barrier
    // publish both cross-N halves and finish the partner reduction after it.
}

template<typename T>
__forceinline__ __device__ void wg1_bunch_0_pre_crosscut_finish(
    float r_cur_max[2],
    float scale_softmax_log2,
    int idx_in_warpgroup,
    float* smem_cross_n_reduction)
{
    static_assert(T::kIsCrossCut);
    int warp_n_idx = (idx_in_warpgroup / 32) / T::kAtomLayoutM;
    int row_idx0 = get_AorC_row_idx<T::kAtomLayoutM>(0, idx_in_warpgroup);
    float partner_max[2];
    if (kHs64DirectPeerMax<T> || idx_in_warpgroup % 4 == 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
            int row_idx = row_idx0 + local_row_idx * 8;
            partner_max[local_row_idx] =
                smem_cross_n_reduction[((int)(threadIdx.x >> 8) * 2 + (1 - warp_n_idx)) * T::kBlockM + row_idx];
        }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        float cur_max = r_cur_max[local_row_idx];
        if (kHs64DirectPeerMax<T> || idx_in_warpgroup % 4 == 0) {
            cur_max = max(cur_max, partner_max[local_row_idx]);
        }
        int lane = threadIdx.x & 31;
        if constexpr (!kHs64DirectPeerMax<T>)
            cur_max = __shfl_sync(0xffffffff, cur_max, (lane / 4) * 4);
        r_cur_max[local_row_idx] = kHs64V32PackedEven<T> ? cur_max : cur_max * scale_softmax_log2;
    }
}

// Save rPb (64x64, bfloat16/half) to sP using the stmatrix instruction
template<
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1
>
__forceinline__ __device__ void save_rP1_to_sP(
    Tensor<Engine0, Layout0> &rPb,
    Tensor<Engine1, Layout1> &sP,
    int idx_in_warpgroup
) {
    if constexpr (T::kArch == 80) {
        auto coords = typename T::TiledMma{}.get_slice(idx_in_warpgroup).partition_C(
            make_identity_tensor(Shape<Int<T::kBlockM>, Int<T::kBlockN>>{}));
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(rPb); ++i) {
            int row = get<0>(coords(i));
            int col = get<1>(coords(i));
            sP(hs64_sm80_store_row(row, col), col) = rPb(i);
        }
        return;
    }
    typename T::TiledMma tiled_mma;
    // C copy, same rationale as save_rP0_to_sP.
    auto r2s_copy = make_tiled_copy_C(typename T::SmemCopyAtomS{}, tiled_mma);
    ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
    Tensor thr_copy_rPb = thr_copy.retile_S(rPb);
    Tensor thr_copy_sP = thr_copy.partition_D(sP);

    cute::copy(r2s_copy, thr_copy_rPb, thr_copy_sP);
}

template <typename T, typename Engine, typename Layout>
__forceinline__ __device__ auto hs64_prepare_p_store(
    Tensor<Engine, Layout> &sP, int idx_in_warpgroup)
{
    if constexpr (T::kArch == 80) {
        auto coords = typename T::TiledMma{}.get_slice(idx_in_warpgroup).partition_C(
            make_identity_tensor(Shape<Int<T::kBlockM>, Int<T::kBlockN>>{}));
        cute::array<uint32_t, decltype(size(coords))::value> addresses;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(coords); ++i) {
            int row = get<0>(coords(i));
            int col = get<1>(coords(i));
            addresses[i] = cast_smem_ptr_to_uint(&sP(hs64_sm80_store_row(row, col), col));
        }
        return addresses;
    } else {
    auto r2s_copy = make_tiled_copy_C(typename T::SmemCopyAtomS{}, typename T::TiledMma{});
    auto thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
    auto dst = recast<typename T::PStoreWord>(thr_copy.partition_D(sP));
    cute::array<uint32_t, decltype(size(dst))::value> addresses;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(dst); ++i) {
        addresses[i] = cast_smem_ptr_to_uint(&dst(i));
        // Keep packed P destinations live across the source-level K-copy burst.
        asm volatile("" : "+r"(addresses[i]));
    }
    return addresses;
    }
}

template <typename T, typename Engine, typename Layout, size_t N>
__forceinline__ __device__ void hs64_save_prepared_p(
    Tensor<Engine, Layout> &rPb, cute::array<uint32_t, N> const &addresses,
    int idx_in_warpgroup)
{
    if constexpr (T::kArch == 80) {
        auto src = recast<uint16_t>(rPb);
        static_assert(decltype(size(src))::value == N);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            cutlass::arch::shared_store<2>(addresses[i], &src(i));
        }
        return;
    }
    auto r2s_copy = make_tiled_copy_C(typename T::SmemCopyAtomS{}, typename T::TiledMma{});
    auto thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
    auto src = recast<typename T::PStoreWord>(thr_copy.retile_S(rPb));
    static_assert(decltype(size(src))::value == N);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) {
        cutlass::arch::shared_store<sizeof(typename T::PStoreWord)>(addresses[i], &src(i));
    }
}

// Save rPb (64x64, bfloat16/half) to sP using the stmatrix instruction
template <
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1>
__forceinline__ __device__ void save_rP0_to_sP(
    Tensor<Engine0, Layout0> &rPb,
    Tensor<Engine1, Layout1> &sP,
    int idx_in_warpgroup)
{
    if constexpr (T::kArch == 80) {
        save_rP1_to_sP<T>(rPb, sP, idx_in_warpgroup);
        return;
    }
    typename T::TiledMma tiled_mma;
    // rPb is the QK GEMM's C fragment, so the write side is a C copy (matches
    // the non-WI kernel and FlashMLA HS64). rPb MUST be shaped from
    // partition_fragment_C -- a hard-coded (8,1) 16-element rPb makes retile_S
    // mis-map onto the 8-element (4,2) C slice (probe: sP read back all zeros).
    auto r2s_copy = make_tiled_copy_C(typename T::SmemCopyAtomS{}, tiled_mma);
    ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
    Tensor thr_copy_rPb = thr_copy.retile_S(rPb);
    Tensor thr_copy_sP = thr_copy.partition_D(sP);


    cute::copy(r2s_copy, thr_copy_rPb, thr_copy_sP);
}

// Retrieve rPb (64x64, bfloat16/half) from sP using the ldmatrix instruction
template <
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1>
__forceinline__ __device__ void retrieve_rP_from_sP(
    Tensor<Engine0, Layout0> &rPb,
    Tensor<Engine1, Layout1> const &sP,
    int idx_in_warpgroup)
{
    typename T::TiledMma tiled_mma;
    const int warp_idx = __builtin_ppu_to_uniform_b32(idx_in_warpgroup / 32);
    const int cute_warp = (warp_idx % T::kAtomLayoutM) * 32;

    auto thr_mma = tiled_mma.get_thread_slice(idx_in_warpgroup);
    auto smem_tiled_copy_Q = make_tiled_copy_A(typename T::SmemCopyAtomQ{}, tiled_mma);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(cute_warp);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(make_mix_tensor_like(sP));
    // retile the destination fragment into the copy TV-layout: under (4,2) the
    // A-fragment is not isomorphic to the copy view, so a direct copy into rPb
    // mis-orders the elements.
    Tensor rPb_copy_view = smem_thr_copy_Q.retile_D(rPb);
    CUTE_STATIC_ASSERT_V(size<1>(tSsQ) == size<1>(rPb_copy_view));
    cute::copy(smem_tiled_copy_Q, tSsQ, rPb_copy_view);
}


// Preserve the cube coordinate while loading a cached Q fragment. A standalone
// local_tile view loses its parity, which paired-cube descriptors need.
template<typename T, int Tile, typename ER, typename LR, typename ES, typename LS>
__forceinline__ __device__ void retrieve_q_tile(
    Tensor<ER, LR> &rQ, Tensor<ES, LS> const &sQ, int idx_in_warpgroup) {
    if constexpr (T::kUsePairedCubes) {
        typename T::TiledMma mma;
        const int warp = __builtin_ppu_to_uniform_b32(idx_in_warpgroup / 32);
        auto copy_op = make_tiled_copy_A(typename T::SmemCopyAtomQ{}, mma);
        auto thread_copy = copy_op.get_thread_slice((warp % T::kAtomLayoutM) * 32);
        auto tiles = flat_divide(sQ, Shape<Int<T::kBlockM>, _64>{})(_, _, _0{}, _);
        auto src = thread_copy.partition_S(make_mix_tensor_like(tiles));
        auto dst = thread_copy.retile_D(rQ);
        cute::copy(copy_op, src(_, _, _, Int<Tile>{}), dst);
    } else {
        retrieve_rP_from_sP<T>(rQ,
            local_tile(sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, Int<Tile>>{}),
            idx_in_warpgroup);
    }
}

struct Wg0ScaleFactors {
    float row0;
    float row1;
};

template<
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1
>
__forceinline__ __device__ void scale_rO_pv_one(
    Tensor<Engine0, Layout0> &rO,
    Tensor<Engine1, Layout1> const &sScale,
    int idx_in_warpgroup,
    Wg0ScaleFactors *qk_factors = nullptr
) {
    Tensor rO_rowcol = make_tensor(
        rO.data(), hs64_convert_layout_acc_rowcol<T>(rO.layout()));
    static_assert(decltype(size<0>(rO_rowcol))::value == 4);
    static_assert(decltype(size<1>(rO_rowcol))::value == 16);
    CUTLASS_PRAGMA_UNROLL
    for (int mi = 0; mi < 4; ++mi) {
        float scale = sScale(get_PV_row_idx<T>(mi, idx_in_warpgroup));
        if (qk_factors != nullptr) {
            const bool owns_low_repeat =
                ((idx_in_warpgroup / 32) % T::kAtomLayoutM) < T::kPvAtomLayoutM;
            if (mi == (owns_low_repeat ? 0 : 2)) {
                qk_factors->row0 = scale;
            } else if (mi == (owns_low_repeat ? 1 : 3)) {
                qk_factors->row1 = scale;
            }
        }
        CUTLASS_PRAGMA_UNROLL
        for (int ni = 0; ni < 16; ++ni) {
            rO_rowcol(mi, ni) *= scale;
        }
    }
}

template<
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2
>
__forceinline__ __device__ void scale_rO_pv_product(
    Tensor<Engine0, Layout0> &rO,
    Tensor<Engine1, Layout1> const &sScale0,
    Tensor<Engine2, Layout2> const &sScale1,
    int idx_in_warpgroup
) {
    Tensor rO_rowcol = make_tensor(
        rO.data(), hs64_convert_layout_acc_rowcol<T>(rO.layout()));
    static_assert(decltype(size<0>(rO_rowcol))::value == 4);
    static_assert(decltype(size<1>(rO_rowcol))::value == 16);
    CUTLASS_PRAGMA_UNROLL
    for (int mi = 0; mi < 4; ++mi) {
        int row = get_PV_row_idx<T>(mi, idx_in_warpgroup);
        float scale = sScale0(row) * sScale1(row);
        CUTLASS_PRAGMA_UNROLL
        for (int ni = 0; ni < 16; ++ni) {
            rO_rowcol(mi, ni) *= scale;
        }
    }
}

template<
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2
>
__forceinline__ __device__ void scale_rO_pv_product_with_cache(
    Tensor<Engine0, Layout0> &rO,
    Tensor<Engine1, Layout1> const &sScale0,
    Tensor<Engine2, Layout2> const &sScale1,
    Wg1ScaleCache const &cache,
    float rL[2],
    int idx_in_warpgroup,
    float peer_scale0_row0 = 0.0f,
    float peer_scale0_row1 = 0.0f
) {
    Tensor rO_rowcol = make_tensor(
        rO.data(), hs64_convert_layout_acc_rowcol<T>(rO.layout()));
    static_assert(decltype(size<0>(rO_rowcol))::value == 4);
    static_assert(decltype(size<1>(rO_rowcol))::value == 16);
    static_assert(T::kAtomLayoutM == 4 && T::kPvAtomLayoutM == 2);
    const int qk_m = (idx_in_warpgroup / 32) % 4;
    const bool is_primary_n_warp =
        (idx_in_warpgroup / 32) < T::kAtomLayoutM;
    const bool owns_low_repeat = qk_m < 2;
    const int qk_row0 = get_AorC_row_idx<4>(0, idx_in_warpgroup);
    float own0 = cache.row0;
    float own1 = cache.row1;
    if (!is_primary_n_warp) {
        const float scale1_row0 = sScale1(qk_row0);
        const float scale1_row1 = sScale1(qk_row0 + 8);
        own0 *= scale1_row0;
        own1 *= scale1_row1;
    }
    rL[0] = rL[0] * own0 + cache.sum0;
    rL[1] = rL[1] * own1 + cache.sum1;

    const int peer_row0 = qk_row0 + (owns_low_repeat ? 32 : -32);
    const float peer0 = [&]() {
        if constexpr (T::kParkQ5Fragment) {
            return peer_scale0_row0 * sScale1(peer_row0);
        } else {
            return sScale0(peer_row0) * sScale1(peer_row0);
        }
    }();
    const float scale0 = owns_low_repeat ? own0 : peer0;
    CUTLASS_PRAGMA_UNROLL
    for (int ni = 0; ni < 16; ++ni) {
        rO_rowcol(0, ni) *= scale0;
    }
    const float scale2 = owns_low_repeat ? peer0 : own0;
    CUTLASS_PRAGMA_UNROLL
    for (int ni = 0; ni < 16; ++ni) {
        rO_rowcol(2, ni) *= scale2;
    }

    const int peer_row1 = peer_row0 + 8;
    const float peer1 = [&]() {
        if constexpr (T::kParkQ5Fragment) {
            return peer_scale0_row1 * sScale1(peer_row1);
        } else {
            return sScale0(peer_row1) * sScale1(peer_row1);
        }
    }();
    const float scale1 = owns_low_repeat ? own1 : peer1;
    CUTLASS_PRAGMA_UNROLL
    for (int ni = 0; ni < 16; ++ni) {
        rO_rowcol(1, ni) *= scale1;
    }
    const float scale3 = owns_low_repeat ? peer1 : own1;
    CUTLASS_PRAGMA_UNROLL
    for (int ni = 0; ni < 16; ++ni) {
        rO_rowcol(3, ni) *= scale3;
    }
}

// Rescale rP0 and save the result to rPb
template<
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2
>
__forceinline__ __device__ Wg0ScaleFactors wg0_scale_rP0(
    Tensor<Engine0, Layout0> const &sScale1,	// (BLOCK_M)
    Tensor<Engine1, Layout1> const &rP0,		// ((2, 2, 8), 1, 1)
    Tensor<Engine2, Layout2> &rPb,		// ((2, 2, 8), 1, 1)
    int idx_in_warpgroup,
    Wg0ScaleFactors const *cached_factors = nullptr
) {
    Wg0ScaleFactors factors;
    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        int row_idx = get_AorC_row_idx<T::kAtomLayoutM>(local_row_idx, idx_in_warpgroup);
        float scale_factor;
        if constexpr (T::kUsePv2x4) {
            scale_factor = cached_factors != nullptr
                ? (local_row_idx == 0 ? cached_factors->row0 : cached_factors->row1)
                : sScale1(row_idx);
        } else {
            scale_factor = sScale1(row_idx);
        }
        if (local_row_idx == 0) {
            factors.row0 = scale_factor;
        } else {
            factors.row1 = scale_factor;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = local_row_idx ? 2 : 0; i < size(rP0); i += 4) {
            hs64_acc<T>(rPb, i) = (typename T::InputT)(hs64_acc<T>(rP0, i)*scale_factor);
            hs64_acc<T>(rPb, i+1) = (typename T::InputT)(hs64_acc<T>(rP0, i+1)*scale_factor);
        }
    }
    return factors;
}


// Rescale rO0 according to sScale1
template<
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1
>
__forceinline__ __device__ void wg0_rescale_rO0(
    Tensor<Engine0, Layout0> &rO0,
    Tensor<Engine1, Layout1> &sScale1,
    float rL[2],
    int idx_in_warpgroup
) {
    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        int row_idx = get_AorC_row_idx<T::kAtomLayoutM>(local_row_idx, idx_in_warpgroup);
        float scale_factor = sScale1(row_idx);
        CUTLASS_PRAGMA_UNROLL
        for (int i = local_row_idx ? 2 : 0; i < size(rO0); i += 4) {
            hs64_acc<T>(rO0, i) = hs64_acc<T>(rO0, i)*scale_factor;
            hs64_acc<T>(rO0, i+1) = hs64_acc<T>(rO0, i+1)*scale_factor;
        }
        rL[local_row_idx] *= scale_factor;
    }

}

template<
    typename T,
    typename Engine0, typename Layout0
>
__forceinline__ __device__ void wg0_rescale_rO0_with_factors(
    Tensor<Engine0, Layout0> &rO0,
    Wg0ScaleFactors const &factors,
    float rL[2]
) {
    CUTLASS_PRAGMA_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        float scale_factor = local_row_idx == 0 ? factors.row0 : factors.row1;
        CUTLASS_PRAGMA_UNROLL
        for (int i = local_row_idx ? 2 : 0; i < size(rO0); i += 4) {
            hs64_acc<T>(rO0, i) = hs64_acc<T>(rO0, i)*scale_factor;
            hs64_acc<T>(rO0, i+1) = hs64_acc<T>(rO0, i+1)*scale_factor;
        }
        rL[local_row_idx] *= scale_factor;
    }
}

// Rescale rO1 according to sScale0
template<
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1,
    typename Engine2, typename Layout2
>
__forceinline__ __device__ void wg1_scale0_rO1(
    Tensor<Engine0, Layout0> &rO1,
    Tensor<Engine1, Layout1> &sScale0,
    Tensor<Engine2, Layout2> &sScale1,
    int idx_in_warpgroup
) {
    if constexpr (T::kUsePv2x4) {
        scale_rO_pv_product<T>(rO1, sScale0, sScale1, idx_in_warpgroup);
    } else {
        CUTLASS_PRAGMA_UNROLL
        for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
            int row_idx = get_AorC_row_idx<T::kAtomLayoutM>(local_row_idx, idx_in_warpgroup);
            float scale_factor = sScale0(row_idx) * sScale1(row_idx);
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rO1); i += 4) {
                hs64_acc<T>(rO1, i) = (hs64_acc<T>(rO1, i)*scale_factor);
                hs64_acc<T>(rO1, i+1) = (hs64_acc<T>(rO1, i+1)*scale_factor);
            }
        }
    }
}

// Rescale rO0 according to local scale
template<
    typename T,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1
>
__forceinline__ __device__ void wg0_scale0_rO0(
    Tensor<Engine0, Layout0> &rO0,
    Tensor<Engine1, Layout1> &sScale0,
    int idx_in_warpgroup,
    Wg0SoftmaxSums const *sums = nullptr,
    float rL[2] = nullptr
) {
    if constexpr (T::kUsePv2x4) {
        Wg0ScaleFactors factors;
        scale_rO_pv_one<T>(rO0, sScale0, idx_in_warpgroup, &factors);
        rL[0] = rL[0] * factors.row0 + sums->row0;
        rL[1] = rL[1] * factors.row1 + sums->row1;
    } else {
        CUTLASS_PRAGMA_UNROLL
        for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
            int row_idx = get_AorC_row_idx<T::kAtomLayoutM>(local_row_idx, idx_in_warpgroup);
            float scale_factor = sScale0[row_idx];
            CUTLASS_PRAGMA_UNROLL
            for (int i = local_row_idx ? 2 : 0; i < size(rO0); i += 4) {
                hs64_acc<T>(rO0, i) *= scale_factor;
                hs64_acc<T>(rO0, i+1) *= scale_factor;
            }
        }
    }
}

// Store O / OAccum
template<
    typename T,
    bool IS_NO_SPLIT,
    typename Engine0, typename Layout0,
    typename Engine1, typename Layout1
>
__forceinline__ __device__ void store_o(
    Tensor<Engine0, Layout0> &rO,	// ((2, 2, 32), 1, 1)
    Tensor<Engine1, Layout1> &gOorAccum,	// (BLOCK_SIZE_M, HEAD_DIM_V)
    float const *rNorm,
    char* sO_addr,
    const Flash_fwd_mla_params &params,
    int batch_idx,
    int k_head_idx,
    int m_block_idx,
    int num_valid_seq_q,
    int warpgroup_idx,
    int idx_in_warpgroup
) {
    if constexpr (IS_NO_SPLIT && Hs64HasFusedHooks<T>::value) {
        T::template store_fused_output<T>(rO, rNorm, sO_addr, params,
            batch_idx, k_head_idx, m_block_idx, num_valid_seq_q,
            warpgroup_idx, idx_in_warpgroup);
        return;
    }
    using InputT = typename T::InputT;
    using ElementO = std::conditional_t<IS_NO_SPLIT, typename T::InputT, typename T::ElementAccum>;

    using SmemTiledCopyO = std::conditional_t<
        IS_NO_SPLIT,
        typename T::SmemCopyAtomO,
        typename T::SmemCopyAtomOaccum
    >;

    // (SMEM_M,SMEM_N) // Sw<3,3,3> o _0 o (_32,(_64,_8)):(_64,(_1,_2048))
    Tensor rOb = make_tensor_like<ElementO>(rO);

    if constexpr (T::kUsePv2x4) {
        Tensor rO_rowcol = make_tensor(
            rO.data(), hs64_convert_layout_acc_rowcol<T>(rO.layout()));
        Tensor rOb_rowcol = make_tensor(
            rOb.data(), hs64_convert_layout_acc_rowcol<T>(rOb.layout()));
        static_assert(decltype(size<0>(rO_rowcol))::value == 4);
        static_assert(decltype(size<1>(rO_rowcol))::value == 16);
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < 4; ++mi) {
            CUTLASS_PRAGMA_UNROLL
            for (int ni = 0; ni < 16; ++ni) {
                rOb_rowcol(mi, ni) = (ElementO)(rO_rowcol(mi, ni) / rNorm[mi]);
            }
        }
    } else {
        CUTLASS_PRAGMA_UNROLL
        for (int idx = 0; idx < size(rO); ++idx) {
            rOb(idx) = (ElementO)(rO(idx) / rNorm[idx%4 >= 2]);
        }
    }

    if constexpr (!IS_NO_SPLIT && T::kBlockM >= 128) {
        // Two-pass float32 output for BlockM>=128 to fit PPU M890P SMEM limit.
        using SmemLayoutO_Half = typename T::SmemLayoutO_Half;

        Tensor sHalfBuf = make_tensor(make_smem_ptr(reinterpret_cast<ElementO *>(sO_addr)),
            SmemLayoutO_Half{});  // (kBlockM, kHeadDimV/2) = 128x256 floats

        typename T::TiledMmaPV tiled_mma;
        auto r2s_tiled_copy = make_tiled_copy_C(SmemTiledCopyO{}, tiled_mma);
        ThrCopy r2s_thr_copy = r2s_tiled_copy.get_slice(idx_in_warpgroup);
        Tensor r2s_thr_copy_rOb = r2s_thr_copy.retile_S(rOb);
        Tensor r2s_thr_copy_sHalfBuf = r2s_thr_copy.partition_D(sHalfBuf);

        // GMEM copy infrastructure (partitioned over 128x256)
        using GmemTiledCopyOHalf = typename T::GmemTiledCopyOaccum;
        GmemTiledCopyOHalf gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(threadIdx.x);
        Tensor tOsO = gmem_thr_copy_O.partition_S(sHalfBuf);

        // Identity tensor for M-boundary check (reused across passes)
        Tensor cO = make_identity_tensor(make_shape(size<0>(sHalfBuf), size<1>(sHalfBuf)));
        Tensor tOcO = gmem_thr_copy_O.partition_D(cO);

        CUTLASS_PRAGMA_UNROLL
        for (int pass = 0; pass < 2; ++pass) {
            // r2s: only the WG whose data matches this pass writes
            if (warpgroup_idx == pass) {
                cute::copy(r2s_tiled_copy, r2s_thr_copy_rOb, r2s_thr_copy_sHalfBuf);
            }
            __syncthreads();

            // s2g: all threads copy 128x256 half to correct GMEM columns
            // gOorAccum has stride (kHeadDimV, 1); offset by pass*(kHeadDimV/2)
            Tensor gO_half = make_tensor(
                make_gmem_ptr(reinterpret_cast<ElementO *>(gOorAccum.data().get()) + pass * (T::kHeadDimV / 2)),
                Layout<Shape<Int<T::kBlockM>, Int<T::kHeadDimV / 2>>,
                       Stride<Int<T::kHeadDimV>, _1>>{});
            Tensor tOgO = gmem_thr_copy_O.partition_D(gO_half);
            Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
            Tensor tOrO_local = make_tensor<ElementO>(shape(tOgO));

            // smem -> reg
            cute::copy(gmem_tiled_copy_O, tOsO, tOrO_local);
            // reg -> gmem (with M-boundary mask)
            copy<false, true, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                gmem_tiled_copy_O, tOrO_local, tOgO, tOcO, tOpO, num_valid_seq_q);

            // Sync before next pass's r2s overwrites the buffer
            if (pass == 0) __syncthreads();
        }
    } else {
        // ==================================================================
        // Original single-pass path (BF16 output or BlockM<128)
        // ==================================================================
        Tensor sOutputBuf = make_tensor(make_smem_ptr(reinterpret_cast<ElementO *>(sO_addr)),
            typename T::SmemLayoutO{});

        Tensor sMyOutputBuf = local_tile(sOutputBuf, Shape<Int<T::kBlockM>, _256>{}, make_coord(_0{}, warpgroup_idx));

        typename T::TiledMmaPV tiled_mma;
        auto r2s_tiled_copy = make_tiled_copy_C(
            SmemTiledCopyO{}, tiled_mma);

        ThrCopy r2s_thr_copy = r2s_tiled_copy.get_slice(idx_in_warpgroup);
        Tensor r2s_thr_copy_rOb = r2s_thr_copy.retile_S(rOb);
        Tensor r2s_thr_copy_sMyOutputBuf = r2s_thr_copy.partition_D(sMyOutputBuf);
        if constexpr (T::kUsePairedCubes) {
            // PV uses four N-warps: the N-repeat stride is 64 columns, so
            // exchange the cube bit in j with the upper C-fragment bit in i.
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < size<2>(r2s_thr_copy_sMyOutputBuf); ++j) {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < size<0>(r2s_thr_copy_sMyOutputBuf); ++i) {
                    const int real_i = (i & 3) | ((j & 1) << 2);
                    const int real_j = (j & ~1) | (i >> 2);
                    cute::copy(r2s_tiled_copy, r2s_thr_copy_rOb(real_i, _, real_j),
                               r2s_thr_copy_sMyOutputBuf(i, _, j));
                }
            }
        } else {
            cute::copy(r2s_tiled_copy, r2s_thr_copy_rOb, r2s_thr_copy_sMyOutputBuf);
        }

        if constexpr (IS_NO_SPLIT && (kHs64PrefillGroupedQueries<T> || kWorklist<T> != Hs64Worklist::Single)) {
            // Publish sO while the next query's independent Q copy is in flight.
            __ppu_barrier_sync(0, T::NUM_THREADS, 15u);
        } else {
            __syncthreads();
        }

        const int64_t row_offset_o = batch_idx * params.o_batch_stride
            + m_block_idx * T::kBlockM * params.o_row_stride
            + k_head_idx * params.o_head_stride;

        using GmemTiledCopyO = std::conditional_t<
            IS_NO_SPLIT,
            typename T::GmemTiledCopyO,
            typename T::GmemTiledCopyOaccum>;
        GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(threadIdx.x);
        Tensor tOsO = gmem_thr_copy_O.partition_S(sOutputBuf); // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tOgO = gmem_thr_copy_O.partition_D(gOorAccum);

        Tensor tOrO = make_tensor<ElementO>(shape(tOgO));

        /// tsm -> reg
        cute::copy(gmem_tiled_copy_O, tOsO, tOrO);

        // Construct identity layout for sO
        Tensor cO = make_identity_tensor(make_shape(size<0>(sOutputBuf), size<1>(sOutputBuf))); // (BLK_M,BLK_K) -> (blk_m,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tOcO = gmem_thr_copy_O.partition_D(cO); // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));

        // Clear_OOB_K must be false since we don't want to write zeros to gmem
        copy<false, true, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
            gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, num_valid_seq_q);
    }
}


template <typename T, typename = void>
inline constexpr bool kHs64Fp8LeaderPrefetch = false;

template <typename T>
inline constexpr bool kHs64Fp8LeaderPrefetch<T, std::void_t<decltype(T::kFp8LeaderPrefetch)>> =
    T::kFp8LeaderPrefetch;

template<uint32_t UnitsPerRow>
__forceinline__ __device__ uint32_t hs64_paged_row_offset(
    uint32_t token, uint32_t page_size, uint32_t stride_units) {
    const uint32_t page_padding = stride_units - page_size * UnitsPerRow;
    uint32_t row = token * UnitsPerRow;
    if (page_padding != 0) {
        const uint32_t page = (page_size & (page_size - 1u)) == 0
            ? token >> __builtin_ctz(page_size) : token / page_size;
        row += page * page_padding;
    }
    return row;
}

// Phase 1: Compute the per-copy-wave token_ptr set and write
// smem_valid_indices. Does NOT issue cp.async, does NOT write to sK buffer.
// Can be placed anywhere (fills SIMT gaps during TC execution).
//
// M64 issues two physical copy waves of 32 tokens. XOR4 computes both waves'
// pointers from one metadata pass.
// Compile-time version: for mainloop (USE_EXTRA as template param)
template<int S, bool USE_EXTRA, typename T, bool PREFETCH_K = false, bool HintV41 = true,
         typename TensorVI>
__forceinline__ __device__ void compute_K_addr_bf16(
    const Flash_fwd_mla_params &params,
    int batch_idx,
    int block_idx_kv,
    int seqlen_k,
    int tidx,
    int ori_block_max,
    TensorVI &smem_valid_indices,
    int vi_buf,
    int *pre_token_idx,
    int extra_seqlen_k,
    typename T::InputT* (&token_ptr)[T::kGmemPasses],
    bool (&is_valid)[T::kGmemPasses]
) {
    using InputT = typename T::InputT;
    constexpr int kBlockN        = T::kBlockN;
    constexpr int kBytesPerToken = T::kV41FP8
        ? (USE_EXTRA && T::kExtraFP4 ? 288 : 528) : T::kBytesPerToken;
    constexpr int kAddressUnitBytes = T::kQuantizedCache
        ? (USE_EXTRA && T::kExtraFP4 ? 4 : 8) : 16;
    constexpr bool kFlexiblePacked = kHs64FlexiblePacked<T>;
    // Coarser units are only valid for the narrow, row-aligned non-packed path.
    constexpr bool kUseRowUnits = [] {
        if constexpr (kHs64FusedDirectQueries<T>) return T::kUseRowUnits;
        return kHs64RowUnitOffsets<T>;
    }();
    constexpr int kRowUnitBytes = kUseRowUnits
        ? (USE_EXTRA && T::kExtraFP4 ? kHs64V41Fp4RowUnitBytes : kHs64V41Fp8RowUnitBytes)
        : kAddressUnitBytes;
    static_assert(!T::kV41FP8 ||
                  (kBytesPerToken % kRowUnitBytes == 0 && kRowUnitBytes % kAddressUnitBytes == 0));

    // Use if constexpr to force compile-time branch elimination (PPU compiler doesn't optimize ternary with template params)
    int effective_block, page_block_size, valid_len;
    InputT* k_base_ptr;
    size_t k_stride_elems;
    if constexpr (USE_EXTRA) {
        effective_block = block_idx_kv - ori_block_max;
        page_block_size = params.extra_page_block_size;
        valid_len = extra_seqlen_k;
        k_base_ptr = reinterpret_cast<InputT*>(params.extra_k_ptr);
        k_stride_elems = static_cast<size_t>(params.extra_k_batch_stride) /
            (T::kQuantizedCache ? sizeof(InputT) : 1);
    } else {
        effective_block = block_idx_kv;
        page_block_size = params.page_block_size;
        valid_len = seqlen_k;
        k_base_ptr = reinterpret_cast<InputT*>(params.k_ptr);
        k_stride_elems = static_cast<size_t>(params.k_batch_stride) /
            (T::kQuantizedCache || kHs64LegacyInt8<T> ? sizeof(InputT) : 1);
    }
    int tile_valid = valid_len - effective_block * kBlockN;

    // Interleave the two metadata halves inside each 8-lane copy group. Lanes
    // 0..3 own pass 0 and lanes 4..7 own pass 1. XOR4 exchanges the two offsets.
    // The downstream 8 lanes x 16 B contiguous 128 B copy remains unchanged.
    static_assert(kBlockN == 64 && T::kGmemPasses == 2 && T::kGmemThrPerTok == 8,
                  "the one-pass offset mapping requires the M64 copy layout");
    static_assert(T::kGmemElemsPerLoad == 8 && sizeof(InputT) == 2,
                  "one-pass copy offsets are encoded in 16-byte atoms");
    using AtomOffset = typename T::kv_offset_t;
    constexpr AtomOffset kInvalidAtom = ~AtomOffset{0};
    const int lane = tidx & 31;
    const int warp = tidx >> 5;
    const int pair = lane >> 3;
    const bool owns_pass1 = (lane & 4) != 0;
    const int token_id = warp * 4 + pair + (owns_pass1 ? 32 : 0);
    const int t_idx = (token_id < tile_valid) ? pre_token_idx[0] : -1;
    bool meta_valid;
    if constexpr (kHs64V32NativeSwa<T>) {
        static_assert(!USE_EXTRA && kBytesPerToken == 656 && kRowUnitBytes == 16);
        if constexpr (!Hs64HasFusedHooks<T>::value) {
            meta_valid = static_cast<uint32_t>(t_idx) <
                static_cast<uint32_t>(params.num_blocks) *
                    static_cast<uint32_t>(params.page_block_size);
        } else {
            meta_valid = static_cast<uint32_t>(t_idx) <
                (static_cast<uint32_t>(params.num_blocks) << kHs64V32PaddedPageShift<T>);
        }
    } else if constexpr (kV40PackedStaging<T>) {
        constexpr int kPageShift = kV40PackedPageShift<T, USE_EXTRA>;
        const unsigned int page_count = USE_EXTRA ? params.extra_num_blocks : params.num_blocks;
        meta_valid = static_cast<unsigned int>(t_idx) < (page_count << kPageShift);
    } else if constexpr (kV40FixedMain128<T> && !USE_EXTRA) {
        // A full page contains the 576-byte payloads followed by 8-byte scales.
        meta_valid = static_cast<uint32_t>(t_idx) < (static_cast<uint32_t>(params.num_blocks) << 7);
    } else if constexpr (kHs64FusedDirectQueries<T> ||
                  (Hs64HasFusedHooks<T>::value && kPackedMain<T> != 0)) {
        const int page_count = USE_EXTRA ? params.extra_num_blocks : params.num_blocks;
        meta_valid = static_cast<uint32_t>(t_idx) < uint32_t(page_count) * page_block_size;
    } else if constexpr (kHs64LegacyInt8<T>) {
        meta_valid = static_cast<unsigned>(t_idx) <
                     static_cast<unsigned>(params.num_blocks) * T::kLegacyInt8PageSize;
    } else {
        // Prefill indices are token IDs and may include positive out-of-range
        // sentinels. Each KV token is mapped to a one-token page by the host.
        meta_valid = t_idx >= 0 && (!T::kIsPrefill || t_idx < params.num_blocks) &&
            (kPackedMain<T> == 0 || t_idx / (USE_EXTRA ? 64 : (kPackedMain<T> == 256 ? 256 : 128)) <
                                     (USE_EXTRA ? params.extra_num_blocks : params.num_blocks));
    }
    if constexpr (S == 0) {
        // Each physical token is represented by four lanes. Interleaving makes
        // pass0's consecutive tokens land at ballot bits 0/8/16/24 and pass1's
        // at 4/12/20/28; write the accepted packed-valid word layout directly.
        unsigned int valid_votes = __ballot_sync(0xffffffff, meta_valid);
        if (lane == 0) {
            if constexpr (kHs64RawValidity<T>) {
                smem_valid_indices(vi_buf, warp) = valid_votes;
            } else {
                unsigned int packed0 =
                    ((valid_votes >> 0)  & 1u) |
                    (((valid_votes >> 8)  & 1u) << 1) |
                    (((valid_votes >> 16) & 1u) << 2) |
                    (((valid_votes >> 24) & 1u) << 3);
                unsigned int packed1 =
                    ((valid_votes >> 4)  & 1u) |
                    (((valid_votes >> 12) & 1u) << 1) |
                    (((valid_votes >> 20) & 1u) << 2) |
                    (((valid_votes >> 28) & 1u) << 3);
                smem_valid_indices(vi_buf, warp) = packed0;
                smem_valid_indices(vi_buf, 8 + warp) = packed1;
            }
        }
    }

    AtomOffset meta_atom = kInvalidAtom;
    if constexpr (kHs64V32NativeSwa<T>) {
        const auto index = static_cast<uint32_t>(t_idx);
        if constexpr (!Hs64HasFusedHooks<T>::value) {
            meta_atom = static_cast<AtomOffset>(index) * 41u;
        } else {
            // Every page has one 656-byte padding row. Offsets use 16-byte atoms.
            meta_atom = (index + (index >> kHs64V32PaddedPageShift<T>)) * (656 / 16);
        }
        // Packed V3.2 consumes the owning lane's validity directly. The
        // pointer selection below still maps masked lanes to the safe base.
        if constexpr (!kHs64V32PackedEven<T>) {
            meta_atom |= AtomOffset{0} - static_cast<AtomOffset>(!meta_valid);
        }
    } else if constexpr (T::kIsPrefill && T::kArch == 89 && T::kHasExtraKTile &&
                  !T::kMultiPrefillHeadTiles) {
        // Unsigned arithmetic is safe for invalid indices; select the sentinel
        // afterward to avoid an execution-mask flush during pending K copies.
        const AtomOffset row_atom = static_cast<AtomOffset>(
            static_cast<size_t>(t_idx) * k_stride_elems / T::kGmemElemsPerLoad);
        meta_atom = row_atom | (AtomOffset{0} - static_cast<AtomOffset>(!meta_valid));
    } else if constexpr (kV40PackedStaging<T>) {
        constexpr unsigned kPageSize = kV40PackedPageSize<T, USE_EXTRA>;
        constexpr unsigned kPageStrideAtoms = kPageSize * 585 / 8;
        static_assert(kBytesPerToken == 576 && kRowUnitBytes == 8 && sizeof(AtomOffset) == 4);
        if (meta_valid) {
            const unsigned index = static_cast<unsigned>(t_idx);
            meta_atom = index / kPageSize * kPageStrideAtoms
                + (index % kPageSize) * (kBytesPerToken / 8);
        }
    } else if constexpr (kV40FixedMain128<T> && !USE_EXTRA) {
        static_assert(kBytesPerToken == 576 && kAddressUnitBytes == 8 &&
                      kRowUnitBytes == 8 && sizeof(AtomOffset) == 4);
        const uint32_t token = static_cast<uint32_t>(t_idx);
        const uint32_t offset = (token >> 7) * (74880 / 8) + (token & 127u) * (576 / 8);
        meta_atom = meta_valid ? offset : kInvalidAtom;
    } else if constexpr (kPackedMain<T> != 0 && !kFlexiblePacked) {
        if (meta_valid)
            meta_atom = static_cast<AtomOffset>(t_idx) * (kBytesPerToken / kAddressUnitBytes);
    } else if (meta_valid) {
        if constexpr (T::kIsPrefill) {
            // One-token pages: preserve the real padded row stride without
            // the decode page split or its packed-page runtime branch.
            meta_atom = static_cast<AtomOffset>(
                static_cast<size_t>(t_idx) * k_stride_elems * sizeof(InputT)
                / kRowUnitBytes);
        } else {
            const bool linear_pages = (kFlexiblePacked || !T::kQuantizedCache) && (page_block_size > 0)
                & (kFlexiblePacked || (static_cast<unsigned>(page_block_size)
                    & (static_cast<unsigned>(page_block_size) - 1u)) == 0)
                & (k_stride_elems == static_cast<size_t>(page_block_size)
                    * (kBytesPerToken / sizeof(InputT)));
            if (linear_pages) {
                meta_atom = static_cast<AtomOffset>(t_idx)
                    * (kBytesPerToken / kAddressUnitBytes);
            } else {
                constexpr bool kNarrowFusedFp4Extra = [] {
                    if constexpr (kFlexiblePacked && T::kArch == 89 && T::kExtraFP4 &&
                                  std::is_same_v<AtomOffset, uint32_t>)
                        return T::kPackedHasExtra;
                    return false;
                }();
                if constexpr (kNarrowFusedFp4Extra) {
                    static_assert(kRowUnitBytes == kAddressUnitBytes);
                    constexpr uint32_t kTokenUnits = kBytesPerToken / kRowUnitBytes;
                    const uint32_t token = static_cast<uint32_t>(t_idx);
                    const uint32_t page_size = static_cast<uint32_t>(page_block_size);
                    const uint32_t page = (page_size & (page_size - 1u)) == 0
                        ? token >> __builtin_ctz(page_size) : token / page_size;
                    const uint32_t stride_units = static_cast<uint32_t>(
                        k_stride_elems / (kRowUnitBytes / sizeof(InputT)));
                    // Work in the same narrow units exchanged by XOR4. Unsigned
                    // wrap also preserves zero/overlapping page strides: modulo
                    // 2^32, token*U + page*(stride-P*U) == page*stride + offset*U.
                    // The host range check keeps every valid start below the
                    // invalid sentinel; meta_valid still masks invalid indices.
                    const uint32_t padding_units = stride_units - page_size * kTokenUnits;
                    meta_atom = token * kTokenUnits + page * padding_units;
                } else {
                    int page_idx = t_idx >> __builtin_ctz(page_block_size);
                    int off_in_page = t_idx & ((page_block_size & (-page_block_size)) - 1);
                    if constexpr ((kHs64FusedDirectQueries<T> || kFlexiblePacked) && T::kArch == 89) {
                        if ((page_block_size & (page_block_size - 1)) != 0) {
                            page_idx = t_idx / page_block_size;
                            off_in_page = t_idx - page_idx * page_block_size;
                        }
                    }
                    size_t row_elem_offset =
                        static_cast<size_t>(page_idx) * k_stride_elems
                        + static_cast<size_t>(off_in_page) * (kBytesPerToken / sizeof(InputT));
                    meta_atom = static_cast<AtomOffset>(
                        row_elem_offset * sizeof(InputT) / kRowUnitBytes);
                }
            }
        }
    }

    // The packed D576 reader consumes only its owning pass in each lane.
    AtomOffset peer_atom = meta_atom;
    if constexpr (!kHs64V32NativeSwa<T>) {
        peer_atom = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(meta_atom), 4);
        if constexpr (sizeof(AtomOffset) > sizeof(uint32_t)) {
            const uint32_t high = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(meta_atom >> 32), 4);
            peer_atom |= static_cast<uint64_t>(high) << 32;
        }
    }
    const AtomOffset atom0 = owns_pass1 ? peer_atom : meta_atom;
    const AtomOffset atom1 = owns_pass1 ? meta_atom : peer_atom;
    static_assert(!kHs64V32PackedEven<T> || kHs64V32NativeSwa<T>);
    is_valid[0] = kHs64V32PackedEven<T> ? meta_valid : atom0 != kInvalidAtom;
    is_valid[1] = kHs64V32PackedEven<T> ? meta_valid : atom1 != kInvalidAtom;
    const size_t lane_atom = static_cast<size_t>(lane & 7);
    constexpr size_t kAtomScale = kRowUnitBytes / kAddressUnitBytes;
    token_ptr[0] = k_base_ptr
        + (is_valid[0] ? (static_cast<size_t>(atom0) * kAtomScale + lane_atom)
                       : lane_atom) * (kAddressUnitBytes / sizeof(InputT));
    token_ptr[1] = k_base_ptr
        + (is_valid[1] ? (static_cast<size_t>(atom1) * kAtomScale + lane_atom)
                       : lane_atom) * (kAddressUnitBytes / sizeof(InputT));

    if constexpr (T::kV41FP8 && HintV41) {
        // The next block's addresses are computed while the current block is
        // in MMA. Fetch one line per 128-byte data segment before its K buffer
        // becomes writable; conversion and stores remain at the old barrier.
        constexpr int kTileBytes = USE_EXTRA && T::kExtraFP4 ? 32 : 64;
        constexpr int kPrefetchTileStep = USE_EXTRA && T::kExtraFP4 ? 4 : 2;
        constexpr bool kPackedFp4ScaleHint = USE_EXTRA && kHs64FusedPackedFp4<T>;
        constexpr bool kFp8LeaderPrefetch = kHs64Fp8LeaderPrefetch<T> ||
            std::is_same_v<T, Hs64PackedFp8ExtraDecode> ||
            std::is_same_v<T, Hs64PackedExtraStep<Hs64PackedFp8ExtraDecode>> ||
            std::is_same_v<T, Hs64KvOffsetTraits<Hs64PackedFp8ExtraDecode, typename T::kv_offset_t>> ||
            std::is_same_v<T, Hs64KvOffsetTraits<Hs64PackedExtraStep<Hs64PackedFp8ExtraDecode>, typename T::kv_offset_t>>;
        if constexpr (T::kExtraFP4 || kFp8LeaderPrefetch) {
            // Four lanes share each metadata token. Its leader hints the
            // payload once using the original metadata address.
            if (meta_valid && (lane & 3) == 0) {
                char* row = reinterpret_cast<char*>(k_base_ptr)
                    + static_cast<size_t>(meta_atom) * kRowUnitBytes;
                CUTLASS_PRAGMA_UNROLL
                for (int tile = 0; tile < T::kNumKTiles;
                     tile += kPrefetchTileStep) {
                    __ppu_prefetch_nonebulk_L2(row + tile * kTileBytes);
                }
                if constexpr (kFp8LeaderPrefetch) {
                    // The final line contains the scales and any unaligned payload tail.
                    __ppu_prefetch_nonebulk_L2(row + 512);
                }
                if constexpr (kPackedFp4ScaleHint) {
                    // Packed FP4 pages place each scale immediately after its token payload.
                    __ppu_prefetch_nonebulk_L2(row + 256);
                }
            }
        } else {
            CUTLASS_PRAGMA_UNROLL
            for (int pass = 0; pass < T::kGmemPasses; ++pass) {
                if (is_valid[pass]) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int tile = 0; tile < T::kNumKTiles;
                         tile += kPrefetchTileStep) {
                        __ppu_prefetch_nonebulk_L2(
                            reinterpret_cast<char*>(token_ptr[pass])
                            + tile * kTileBytes);
                    }
                }
            }
        }
        if constexpr (USE_EXTRA && T::kExtraFP4 && !kPackedFp4ScaleHint) {
            // Four lanes hold the same sparse token, so one lane hints
            // its 32-byte scale row early.
            if (meta_valid && (lane & 3) == 0) {
                const size_t scale_offset =
                    static_cast<size_t>(meta_atom) * kRowUnitBytes + 256;
                __ppu_prefetch_nonebulk_L2(
                    reinterpret_cast<char*>(params.extra_k_ptr) + scale_offset);
            }
        }
    }

    if constexpr (PREFETCH_K && kHs64V32PackedEven<T>) {
        static_assert(!USE_EXTRA && kBytesPerToken == 656 && kRowUnitBytes == 16);
        const unsigned owner = lane & 3;
        if (meta_valid && owner < 3) {
            char* row = reinterpret_cast<char*>(k_base_ptr)
                + static_cast<size_t>(meta_atom) * 16 + owner * 128;
            __ppu_prefetch_nonebulk_L2(row);
            __ppu_prefetch_nonebulk_L2(row + 384);
        }
    }

    if constexpr (PREFETCH_K && !T::kIsPrefill && !T::kQuantizedCache &&
                  !kHs64V32NativeSwa<T> && !kHs64LegacyInt8<T>) {
        // The optional prefetch hint accepts a narrow byte offset.
        constexpr unsigned kAtomLimit = 0x0fffffffu
            - T::kNumKTiles * T::kGmemThrPerTok;
        CUTLASS_PRAGMA_UNROLL
        for (int pass = 0; pass < T::kGmemPasses; ++pass) {
            const AtomOffset atom = pass == 0 ? atom0 : atom1;
            if (static_cast<uint64_t>(atom) <= kAtomLimit) {
                CUTLASS_PRAGMA_UNROLL
                for (int tile = 0; tile < T::kNumKTiles; ++tile) {
                    const unsigned byte_offset =
                        (static_cast<unsigned>(atom) + static_cast<unsigned>(lane_atom)
                         + tile * T::kGmemThrPerTok) * 16u;
                    __ppu_prefetch_nonebulk_L2(
                        reinterpret_cast<char*>(k_base_ptr)
                        + static_cast<size_t>(byte_offset));
                }
            }
        }
    }
}

// Runtime version: for prolog (use_extra as runtime param)
template<int S, typename T, typename TensorVI>
__forceinline__ __device__ void compute_K_addr_bf16_dynamic(
    const Flash_fwd_mla_params &params,
    int batch_idx,
    int block_idx_kv,
    int seqlen_k,
    int tidx,
    int ori_block_max,
    TensorVI &smem_valid_indices,
    int vi_buf,
    int *pre_token_idx,
    int extra_seqlen_k,
    typename T::InputT* (&token_ptr)[T::kGmemPasses],
    bool (&is_valid)[T::kGmemPasses],
    bool use_extra
) {
    if (use_extra) {
        compute_K_addr_bf16<S, true, T>(params, batch_idx, block_idx_kv, seqlen_k, tidx, ori_block_max,
            smem_valid_indices, vi_buf, pre_token_idx, extra_seqlen_k, token_ptr, is_valid);
    } else {
        compute_K_addr_bf16<S, false, T>(params, batch_idx, block_idx_kv, seqlen_k, tidx, ori_block_max,
            smem_valid_indices, vi_buf, pre_token_idx, extra_seqlen_k, token_ptr, is_valid);
    }
}

// All K-buffer bases are 8-KiB aligned. Separate the buffer/tile prefix from
// lane bits so paired stores do not build a serial vector-address add chain.
// D576's unpaired ninth tile keeps its original layout.
template<int Tile, int P>
__forceinline__ __device__ uint32_t hs64_pair_k_dst(uint32_t base, int tidx) {
    const unsigned tid = static_cast<unsigned>(tidx) & 255u;
    const uint32_t swizzled_col = ((tid ^ (tid >> 3)) & 7u) << 4;
    if constexpr (Tile == 8) {
        const uint32_t prefix = base + Tile * 0x2000u + P * 0x1000u;
        return prefix | ((tid & 0xf8u) << 4) | swizzled_col;
    } else {
        const uint32_t prefix = base + (Tile & ~1) * 0x2000u + P * 0x2000u;
        const uint32_t lane = ((tid & 0x80u) << 5) | ((tid & 0x78u) << 4) | swizzled_col;
        return prefix | ((Tile & 1) * 0x800u) | lane;
    }
}

template<int Tile, int P, typename T, typename Copy, typename EG, typename LG,
         typename ES, typename LS>
__forceinline__ __device__ void hs64_copy_k_tile(
    Copy copy_op, Tensor<EG, LG> const &src, Tensor<ES, LS> &sKV,
    uint32_t base, int tidx) {
    if constexpr (T::kUsePairedCubes) {
        auto words = recast<cute::uint128_t>(src);
        CUTE_STATIC_ASSERT_V(size(words) == Int<1>{});
        auto dst = __cvta_shared_to_generic(hs64_pair_k_dst<Tile, P>(base, tidx));
        if constexpr (T::kHasExtraKTile) {
            __ppu_pipeline_memcpy_async_zfill(dst, &words[0], 16, copy_op.pred ? 0 : 16, 1);
        } else {
            PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                words[0], *static_cast<cute::uint128_t*>(dst), copy_op.pred);
        }
    } else {
        cute::copy(copy_op, src, sKV(_, Int<P>{}, Int<Tile>{}));
    }
}

template <int START, int END, int P, typename T,
          typename TiledCopy,
          typename Engine0, typename Layout0,
          typename Engine1, typename Layout1>
__forceinline__ __device__ void hs64_copy_k_tiles_pass_lookahead_impl(
    TiledCopy tiled_copy,
    Tensor<Engine0, Layout0> const &gKV,
    Tensor<Engine1, Layout1> &sKV,
    decltype(gKV(_, _0{}, Int<START>{})) g_cur, uint32_t base, int tidx)
{
    if constexpr (START + 1 < END) {
        auto g_next = gKV(_, _0{}, Int<START + 1>{});
        auto g_next_ptr = cute::raw_pointer_cast(g_next.data());
        unsigned long long g_next_addr =
            reinterpret_cast<unsigned long long>(g_next_ptr);
        unsigned int g_next_lo = static_cast<unsigned int>(g_next_addr);
        unsigned int g_next_hi = static_cast<unsigned int>(g_next_addr >> 32);

        // Materialize the next source address before issuing the current copy.
        // Split operands avoid an extra consecutive 64-bit register pair. Copy
        // order stays sequential within each pass, preserving 128 B requests.
        asm volatile("" :: "r"(g_next_lo), "r"(g_next_hi));
        hs64_copy_k_tile<START, P, T>(tiled_copy, g_cur, sKV, base, tidx);
        hs64_copy_k_tiles_pass_lookahead_impl<START + 1, END, P, T>(
            tiled_copy, gKV, sKV, g_next, base, tidx);
    } else {
        hs64_copy_k_tile<START, P, T>(tiled_copy, g_cur, sKV, base, tidx);
    }
}

template <int START, int END, int P, typename T,
          typename TiledCopy,
          typename Engine0, typename Layout0,
          typename Engine1, typename Layout1>
__forceinline__ __device__ void hs64_copy_k_tiles_pass(
    TiledCopy tiled_copy,
    Tensor<Engine0, Layout0> const &gKV,
    Tensor<Engine1, Layout1> &sKV, uint32_t base, int tidx)
{
    auto g_cur = gKV(_, _0{}, Int<START>{});
    hs64_copy_k_tiles_pass_lookahead_impl<START, END, P, T>(
        tiled_copy, gKV, sKV, g_cur, base, tidx);
}

// Form D512's four next-K0 low operands before issuing their copies. This
// preserves the SDK copy atom, byte destinations and local commit boundary.
template<int P, typename T, typename Copy, typename EG, typename LG,
         typename ES, typename LS>
__forceinline__ __device__ void hs64_copy_d512_low_bundle_pass(
    Copy copy_op, Tensor<EG, LG> const &gKV, Tensor<ES, LS> &sKV,
    uint32_t base, int tidx) {
    static_assert(T::kIsPrefill && T::kArch == 89 &&
                  !T::kHasExtraKTile && T::kUsePairedCubes);
    auto src0 = recast<cute::uint128_t>(gKV(_, _0{}, Int<0>{}));
    auto src1 = recast<cute::uint128_t>(gKV(_, _0{}, Int<1>{}));
    auto src2 = recast<cute::uint128_t>(gKV(_, _0{}, Int<2>{}));
    auto src3 = recast<cute::uint128_t>(gKV(_, _0{}, Int<3>{}));
    CUTE_STATIC_ASSERT_V(size(src0) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(src1) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(src2) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(src3) == Int<1>{});
    auto dst0 = __cvta_shared_to_generic(hs64_pair_k_dst<0, P>(base, tidx));
    auto dst1 = __cvta_shared_to_generic(hs64_pair_k_dst<1, P>(base, tidx));
    auto dst2 = __cvta_shared_to_generic(hs64_pair_k_dst<2, P>(base, tidx));
    auto dst3 = __cvta_shared_to_generic(hs64_pair_k_dst<3, P>(base, tidx));
    PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
        src0[0], *static_cast<cute::uint128_t*>(dst0), copy_op.pred);
    PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
        src1[0], *static_cast<cute::uint128_t*>(dst1), copy_op.pred);
    PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
        src2[0], *static_cast<cute::uint128_t*>(dst2), copy_op.pred);
    PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
        src3[0], *static_cast<cute::uint128_t*>(dst3), copy_op.pred);
}

// D512's lane/pass/tile/bank fields occupy disjoint address bits.
template<int TILE, int P, typename T, typename TiledCopy, typename EG, typename LG,
         typename EL, typename LL>
__forceinline__ __device__ void hs64_copy_even_full_or_pass(
    TiledCopy tiled_copy, Tensor<EG, LG> const &gKV, Tensor<EL, LL> &sLow,
    decltype(gKV(_, _0{}, Int<TILE>{})) g_cur, uint32_t high_bank_mask, int tidx)
{
    static_assert(!T::kHasExtraKTile && T::kNumKTiles == 8);
    using Plan = typename T::SharedMemoryPlan;
    static_assert(offsetof(Plan, smem_sK) + 4 * 8192 == 0x18000);
    static_assert(offsetof(Plan, smem_even_high) == 0x38000);
    if constexpr (TILE + 1 < 8) {
        auto g_next = gKV(_, _0{}, Int<TILE + 1>{});
        unsigned long long addr = reinterpret_cast<unsigned long long>(
            cute::raw_pointer_cast(g_next.data()));
        unsigned int lo = static_cast<unsigned int>(addr);
        unsigned int hi = static_cast<unsigned int>(addr >> 32);
        asm volatile("" :: "r"(lo), "r"(hi));
        if constexpr (TILE < 4) {
            hs64_copy_k_tile<TILE, P, T>(tiled_copy, g_cur, sLow,
                                        offsetof(Plan, smem_sK), tidx);
        } else {
            auto src = recast<cute::uint128_t>(g_cur);
            CUTE_STATIC_ASSERT_V(size(src) == Int<1>{});
            const uint32_t tid = static_cast<uint32_t>(hs64_store_thread<T>(tidx)) & 255u;
            const uint32_t lane_offset = typename T::SmemLayoutKHigh4Store{}(
                tid / 8 + (T::kArch == 80 ? P * 32 : 0), (tid % 8) * 8) * sizeof(typename T::InputT);
            const uint32_t dst = T::kUsePairedCubes
                ? hs64_pair_k_dst<TILE - 4, P>(0x18000u | high_bank_mask, tidx)
                : lane_offset | 0x18000u | (T::kArch == 80 ? 0u : P * 0x1000u) |
                    ((TILE - 4) * 0x2000u) | high_bank_mask;
            PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                src[0], *static_cast<cute::uint128_t*>(__cvta_shared_to_generic(dst)),
                tiled_copy.pred);
        }
        hs64_copy_even_full_or_pass<TILE + 1, P, T>(
            tiled_copy, gKV, sLow, g_next, high_bank_mask, tidx);
    } else {
        auto src = recast<cute::uint128_t>(g_cur);
        CUTE_STATIC_ASSERT_V(size(src) == Int<1>{});
        const uint32_t tid = static_cast<uint32_t>(hs64_store_thread<T>(tidx)) & 255u;
        const uint32_t lane_offset = typename T::SmemLayoutKHigh4Store{}(
            tid / 8 + (T::kArch == 80 ? P * 32 : 0), (tid % 8) * 8) * sizeof(typename T::InputT);
        const uint32_t dst = T::kUsePairedCubes
            ? hs64_pair_k_dst<TILE - 4, P>(0x18000u | high_bank_mask, tidx)
            : lane_offset | 0x18000u | (T::kArch == 80 ? 0u : P * 0x1000u) |
                ((TILE - 4) * 0x2000u) | high_bank_mask;
        PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
            src[0], *static_cast<cute::uint128_t*>(__cvta_shared_to_generic(dst)),
            tiled_copy.pred);
    }
}

// Hold four independent copy operands together without changing the stage.
template<int TILE, int P, typename T, typename EL, typename LL>
__forceinline__ __device__ uint32_t hs64_even_bundle_dst(
    Tensor<EL, LL> &sLow, uint32_t high_base, int tidx) {
    if constexpr (T::kUsePairedCubes) {
        if constexpr (TILE < 4 || TILE == 8) {
            return hs64_pair_k_dst<TILE, P>(offsetof(typename T::SharedMemoryPlan, smem_sK), tidx);
        } else {
            return hs64_pair_k_dst<TILE - 4, P>(high_base, tidx);
        }
    } else if constexpr (TILE < 4 || TILE == 8) {
        // Only the merged even loader uses this helper: low/tail always
        // target buf0. Encode its cube prefix independently of the lane.
        using Plan = typename T::SharedMemoryPlan;
        static_assert(T::kHasExtraKTile && T::kNumKTiles == 9);
        static_assert(offsetof(Plan, smem_sK) == 0x12000);
        const uint32_t tid = static_cast<uint32_t>(hs64_store_thread<T>(tidx)) & 255u;
        const uint32_t lane_offset = typename T::SmemLayoutKHigh4Store{}(
            tid / 8 + (T::kArch == 80 ? P * 32 : 0), (tid % 8) * 8) * sizeof(typename T::InputT);
        constexpr uint32_t prefix = offsetof(Plan, smem_sK)
            + TILE * 0x2000u + (T::kArch == 80 ? 0u : P * 0x1000u);
        return prefix | lane_offset;
    } else {
        const uint32_t tid = static_cast<uint32_t>(hs64_store_thread<T>(tidx)) & 255u;
        const uint32_t lane_offset = typename T::SmemLayoutKHigh4Store{}(
            tid / 8 + (T::kArch == 80 ? P * 32 : 0), (tid % 8) * 8) * sizeof(typename T::InputT);
        return (high_base + (TILE - 4) * 0x2000u + (T::kArch == 80 ? 0u : P * 0x1000u)) | lane_offset;
    }
}

template<int TILE, int P, typename T, typename TiledCopy, typename EG, typename LG,
         typename EL, typename LL>
__forceinline__ __device__ void hs64_copy_even_full_prefix_pass(
    TiledCopy tiled_copy, Tensor<EG, LG> const &gKV, Tensor<EL, LL> &sLow,
    decltype(gKV(_, _0{}, Int<TILE>{})) g_cur, uint32_t high_base, int tidx)
{
    static_assert(T::kHasExtraKTile && T::kNumKTiles == 9);
    static_assert(TILE == 0 || TILE == 4 || TILE == 8);
    if constexpr (TILE < 8) {
        auto src0 = recast<cute::uint128_t>(g_cur);
        auto src1 = recast<cute::uint128_t>(gKV(_, _0{}, Int<TILE + 1>{}));
        auto src2 = recast<cute::uint128_t>(gKV(_, _0{}, Int<TILE + 2>{}));
        auto src3 = recast<cute::uint128_t>(gKV(_, _0{}, Int<TILE + 3>{}));
        CUTE_STATIC_ASSERT_V(size(src0) == Int<1>{});
        CUTE_STATIC_ASSERT_V(size(src1) == Int<1>{});
        CUTE_STATIC_ASSERT_V(size(src2) == Int<1>{});
        CUTE_STATIC_ASSERT_V(size(src3) == Int<1>{});
        const uint32_t dst0 = hs64_even_bundle_dst<TILE, P, T>(sLow, high_base, tidx);
        const uint32_t dst1 = hs64_even_bundle_dst<TILE + 1, P, T>(sLow, high_base, tidx);
        const uint32_t dst2 = hs64_even_bundle_dst<TILE + 2, P, T>(sLow, high_base, tidx);
        const uint32_t dst3 = hs64_even_bundle_dst<TILE + 3, P, T>(sLow, high_base, tidx);
        auto g_next = gKV(_, _0{}, Int<TILE + 4>{});
        unsigned long long next_addr = reinterpret_cast<unsigned long long>(
            cute::raw_pointer_cast(g_next.data()));
        const unsigned lo = static_cast<unsigned>(next_addr);
        const unsigned hi = static_cast<unsigned>(next_addr >> 32);
        asm volatile("" :: "r"(lo), "r"(hi));
        const int zfill = tiled_copy.pred ? 0 : 16;
        __ppu_pipeline_memcpy_async_zfill(
            __cvta_shared_to_generic(dst0), &src0[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(
            __cvta_shared_to_generic(dst1), &src1[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(
            __cvta_shared_to_generic(dst2), &src2[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(
            __cvta_shared_to_generic(dst3), &src3[0], 16, zfill, 1);
        hs64_copy_even_full_prefix_pass<TILE + 4, P, T>(
            tiled_copy, gKV, sLow, g_next, high_base, tidx);
    } else {
        auto src = recast<cute::uint128_t>(g_cur);
        CUTE_STATIC_ASSERT_V(size(src) == Int<1>{});
        const uint32_t dst = hs64_even_bundle_dst<8, P, T>(sLow, high_base, tidx);
        __ppu_pipeline_memcpy_async_zfill(
            __cvta_shared_to_generic(dst), &src[0], 16, tiled_copy.pred ? 0 : 16, 1);
    }
}

// Bundle the four local high-K copy operands (tiles 4..7).
template<int P, typename T, typename TiledCopy, typename EG, typename LG,
         typename ES, typename LS>
__forceinline__ __device__ void hs64_copy_high_bundle_pass(
    TiledCopy tiled_copy, Tensor<EG, LG> const &gKV, Tensor<ES, LS> &sKV,
    uint32_t base, int tidx)
{
    auto src0 = recast<cute::uint128_t>(gKV(_, _0{}, Int<4>{}));
    auto src1 = recast<cute::uint128_t>(gKV(_, _0{}, Int<5>{}));
    auto src2 = recast<cute::uint128_t>(gKV(_, _0{}, Int<6>{}));
    auto src3 = recast<cute::uint128_t>(gKV(_, _0{}, Int<7>{}));
    auto dst0 = recast<cute::uint128_t>(sKV(_, Int<P>{}, Int<4>{}));
    auto dst1 = recast<cute::uint128_t>(sKV(_, Int<P>{}, Int<5>{}));
    auto dst2 = recast<cute::uint128_t>(sKV(_, Int<P>{}, Int<6>{}));
    auto dst3 = recast<cute::uint128_t>(sKV(_, Int<P>{}, Int<7>{}));
    CUTE_STATIC_ASSERT_V(size(src0) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(src1) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(src2) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(src3) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(dst0) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(dst1) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(dst2) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(dst3) == Int<1>{});
    auto g_next = gKV(_, _0{}, Int<8>{});
    const unsigned long long next_addr = reinterpret_cast<unsigned long long>(
        cute::raw_pointer_cast(g_next.data()));
    asm volatile("" :: "r"(static_cast<unsigned>(next_addr)),
                       "r"(static_cast<unsigned>(next_addr >> 32)));
    const int zfill = tiled_copy.pred ? 0 : 16;
    if constexpr (T::kUsePairedCubes) {
        auto d0 = __cvta_shared_to_generic(hs64_pair_k_dst<4, P>(base, tidx));
        auto d1 = __cvta_shared_to_generic(hs64_pair_k_dst<5, P>(base, tidx));
        auto d2 = __cvta_shared_to_generic(hs64_pair_k_dst<6, P>(base, tidx));
        auto d3 = __cvta_shared_to_generic(hs64_pair_k_dst<7, P>(base, tidx));
        __ppu_pipeline_memcpy_async_zfill(d0, &src0[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(d1, &src1[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(d2, &src2[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(d3, &src3[0], 16, zfill, 1);
    } else {
        __ppu_pipeline_memcpy_async_zfill(&dst0[0], &src0[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(&dst1[0], &src1[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(&dst2[0], &src2[0], 16, zfill, 1);
        __ppu_pipeline_memcpy_async_zfill(&dst3[0], &src3[0], 16, zfill, 1);
    }
    cute::copy(tiled_copy, g_next, sKV(_, Int<P>{}, Int<8>{}));
}

template<bool UseExtra>
__forceinline__ __device__ const int* hs64_query_indices(
    const Flash_fwd_mla_params &params)
{
    const int* indices = UseExtra ? params.extra_indices_ptr : params.indices_ptr;
    // grid.x is the query; its grid.y head tiles share the same sparse indices.
    const int row_stride = UseExtra
        ? params.extra_indices_row_stride : params.indices_row_stride;
    return indices + static_cast<int64_t>(blockIdx.x) * row_stride;
}

template<typename T, typename TensorDst, typename TensorValues>
__forceinline__ __device__ void hs64_store_v41_sm80_tile(
    TensorDst &dst, int token, int dim, TensorValues &values) {
    auto store = make_tensor(dst.data(), typename T::SmemLayoutKStore{});
    auto packed = recast<uint4>(values);
    *reinterpret_cast<uint4*>(&store(hs64_sm80_store_row(token, dim), dim)) = packed(0);
    *reinterpret_cast<uint4*>(&store(hs64_sm80_store_row(token, dim + 8), dim + 8)) = packed(1);
}

template<int S, int E, typename T, bool LocalCopy, bool MergeEvenHigh,
         bool OddLowOnly, bool EvenHighOnly, bool EvenLowOnly,
         typename TensorSK, typename TensorHigh>
__forceinline__ __device__ void hs64_store_legacy_int8(
    const Flash_fwd_mla_params &params, TensorSK &sK_buf, TensorHigh *even_high,
    const typename T::InputT *token_ptr, bool valid, int tidx) {
    constexpr bool kV32 = T::kHeadDim == 576;
    constexpr int kNopeDim = kV32 ? 512 : 448;
    constexpr int kRopeOffset = kV32 ? 528 : 448;
    constexpr int kRows = T::kLegacyInt8PageSize;
    const int lane = tidx & 3;
    const int token = (tidx >> 3) + ((tidx & 4) ? T::kGmemTokPerPass : 0);
    const uint8_t *row = reinterpret_cast<const uint8_t*>(token_ptr) - (tidx & 7) * 16;
    const uint8_t *v40_scales = nullptr;
    if constexpr (!kV32) {
        if (valid) {
            constexpr int kV40PagePitch = (T::kBytesPerToken + 8) * kRows;
            const auto *base = reinterpret_cast<const uint8_t*>(params.k_ptr);
            const auto offset = static_cast<uint32_t>(row - base);
            const auto page_offset = offset / kV40PagePitch * kV40PagePitch;
            const auto token_in_page = (offset - page_offset) / T::kBytesPerToken;
            v40_scales = base + page_offset + kRows * T::kBytesPerToken + token_in_page * 8;
        }
    }
    auto store_tile = [&](auto &dst, int tile, int dst_tile) {
        auto values = make_tensor<typename T::InputT>(Layout<Shape<_16>>{});
        if (!valid) {
            cute::clear(values);
        } else if (tile == kNopeDim / 64) {
            auto packed = recast<uint4>(values);
            const uint4 *rope = reinterpret_cast<const uint4*>(row + kRopeOffset) + lane * 2;
            packed(0) = __ldg(rope);
            packed(1) = __ldg(rope + 1);
        } else {
            auto codes = make_tensor<uint8_t>(Layout<Shape<_16>>{});
            recast<uint4>(codes)(0) = __ldg(reinterpret_cast<const uint4*>(row + tile * 64) + lane);
            auto output = make_tensor(values.data(), values.layout());
            if constexpr (kV32) {
                const float scale = __ldg(reinterpret_cast<const float*>(row + 512) + tile / 2);
                flash::int8_to_bf16_fp32_scale(codes, output, scale);
            } else {
                const uint8_t raw = __ldg(v40_scales + tile);
                const auto scale = *reinterpret_cast<const flash::fp8_e8m0*>(&raw);
                flash::int8_to_bf16(codes, output, float(scale));
            }
        }
        hs64_store_v41_sm80_tile<T>(dst, token, dst_tile * 64 + lane * 16, values);
    };
    if constexpr (MergeEvenHigh) {
        static_assert(LocalCopy && S == 0 && E == 4);
        if constexpr (!EvenHighOnly) {
            CUTLASS_PRAGMA_UNROLL
            for (int tile = 0; tile < 4; ++tile) store_tile(sK_buf, tile, tile);
        }
        if constexpr (!EvenLowOnly) {
            CUTLASS_PRAGMA_UNROLL
            for (int tile = 4; tile < 8; ++tile) store_tile(*even_high, tile, tile - 4);
            if constexpr (kV32) store_tile(sK_buf, 8, 8);
        }
    } else {
        CUTLASS_PRAGMA_UNROLL
        for (int tile = S; tile < E; ++tile) store_tile(sK_buf, tile, tile);
        if constexpr (kV32 && LocalCopy && S == 0 && !OddLowOnly) store_tile(sK_buf, 8, 8);
    }
}

enum class Hs64Fp8Scale { Float, BF16, PackedBF16 };

template<typename T, bool kSharedStore = false, Hs64Fp8Scale Scale = Hs64Fp8Scale::Float, typename TensorDst>
__forceinline__ __device__ void hs64_store_v41_fp8_from_stage(
    TensorDst &dst, int token, int lane, int dst_tile, uint4 packed, uint8_t raw, bool valid) {
    const int dst_dim = dst_tile * 64 + lane * 8;
    const flash::fp8_e8m0 e8m0 = *reinterpret_cast<const flash::fp8_e8m0*>(&raw);
    if constexpr (T::kArch == 80) {
        const float scale = valid ? float(e8m0) : 0.0f;
        auto codes = make_tensor<uint8_t>(Layout<Shape<_16>>{});
        recast<uint4>(codes)(0) = packed;
        auto values = make_tensor<typename T::InputT>(Layout<Shape<_16>>{});
        auto output = make_tensor(values.data(), values.layout());
        if constexpr (T::kV41FloatKV) flash::fp8_to_bf16(codes, output, scale);
        else flash::int8_to_bf16(codes, output, scale);
        hs64_store_v41_sm80_tile<T>(dst, token, dst_dim, output);
    } else {
        if constexpr (Scale == Hs64Fp8Scale::PackedBF16) {
            // Direct 7-op SIMD E4M3->BF16 bit unpack with UE8M0 scale pre-shifted by 2^120
            // (eliminates v.pcnvt FP8->FP16 latency while staying bit-exact for scales <= 2^7).
            const uint32_t scale = valid ? (uint32_t(raw + 120u) << 7) : 0u;
            const uint32_t packed_scale = scale | (scale << 16);
            const auto scale2 = *reinterpret_cast<const __ppu_bfloat162*>(&packed_scale);
            const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
            uint32_t output_words[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t w = words[i];
                const uint32_t lo_b = (w << 4) & 0xf0f0f0f0u;
                const uint32_t hi_b = (w & 0x80808080u) | ((w >> 4) & 0x07070707u);
                const uint32_t u0 = __byte_perm(lo_b, hi_b, 0x5140u);
                const uint32_t u1 = __byte_perm(lo_b, hi_b, 0x7362u);
                const __ppu_bfloat162 r0 = __hmul2(
                    *reinterpret_cast<const __ppu_bfloat162*>(&u0), scale2);
                const __ppu_bfloat162 r1 = __hmul2(
                    *reinterpret_cast<const __ppu_bfloat162*>(&u1), scale2);
                output_words[i * 2] = *reinterpret_cast<const uint32_t*>(&r0);
                output_words[i * 2 + 1] = *reinterpret_cast<const uint32_t*>(&r1);
            }
            const uint4 output0 = {output_words[0], output_words[1],
                                   output_words[2], output_words[3]};
            const uint4 output1 = {output_words[4], output_words[5],
                                   output_words[6], output_words[7]};
            if constexpr (kSharedStore) {
                cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&dst(token, dst_dim)), &output0);
                cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&dst(token, dst_dim + 8)), &output1);
            } else {
                *reinterpret_cast<uint4*>(&dst(token, dst_dim)) = output0;
                *reinterpret_cast<uint4*>(&dst(token, dst_dim + 8)) = output1;
            }
            return;
        }
        const auto scale2 = [&] {
            if constexpr (Scale == Hs64Fp8Scale::BF16) {
                if (valid && raw != 0xffu)
                    return __bfloat162bfloat162(static_cast<__ppu_bfloat16>(e8m0));
            }
            return FLASH_MLA_FLOAT2BF162_RN(valid ? float(e8m0) : 0.0f);
        }();
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        uint32_t output_words[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __hg_fp8x4_e4m3 vals4 =
                *reinterpret_cast<const __hg_fp8x4_e4m3*>(&words[i]);
            const float4 vals = (float4)vals4;
            const __ppu_bfloat162 lo = __hmul2(
                FLASH_MLA_FLOAT22BF162_RN({vals.x, vals.y}), scale2);
            const __ppu_bfloat162 hi = __hmul2(
                FLASH_MLA_FLOAT22BF162_RN({vals.z, vals.w}), scale2);
            output_words[i * 2] = *reinterpret_cast<const uint32_t*>(&lo);
            output_words[i * 2 + 1] = *reinterpret_cast<const uint32_t*>(&hi);
        }
        const uint4 output0 = {output_words[0], output_words[1],
                               output_words[2], output_words[3]};
        const uint4 output1 = {output_words[4], output_words[5],
                               output_words[6], output_words[7]};
        if constexpr (kSharedStore) {
            // A runtime-selected bank pointer would otherwise lower to generic stores.
            cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&dst(token, dst_dim)), &output0);
            cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&dst(token, dst_dim + 8)), &output1);
        } else {
            *reinterpret_cast<uint4*>(&dst(token, dst_dim)) = output0;
            *reinterpret_cast<uint4*>(&dst(token, dst_dim + 8)) = output1;
        }
    }
}

template<typename T, typename TensorDst>
__forceinline__ __device__ void hs64_store_v41_fp8_tile(
    TensorDst &dst, int token, int lane, int tile, int dst_tile,
    const uint8_t *data, const uint8_t *scales, bool valid) {
    uint4 packed{};
    uint8_t scale_raw = 0;
    if (valid) {
        packed = __ldg(reinterpret_cast<const uint4*>(data + tile * 64));
        scale_raw = __ldg(scales + tile * 2 + lane / 4);
    }
    hs64_store_v41_fp8_from_stage<T>(dst, token, lane, dst_tile, packed, scale_raw, valid);
}

template<typename TensorDst>
__forceinline__ __device__ void hs64_store_v40_raw_rope(
    TensorDst &dst, int token, int lane, int dst_tile,
    uint4 bits0, uint4 bits1) {
    const int dst_dim = dst_tile * 64 + lane * 8;
    cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&dst(token, dst_dim)), &bits0);
    cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&dst(token, dst_dim + 8)), &bits1);
}

template<typename T>
inline constexpr bool kV40High45RegPrefetch = T::kV40FP8 &&
    kV40CompleteQueries<T> && kWorklist<T> == Hs64Worklist::Flat &&
    std::is_same_v<typename T::kv_offset_t, uint32_t>;

struct Hs64V40High45Packet { uint4 tile4, tile5; };
struct Hs64EmptyV40High45Packet {};

__forceinline__ __device__ const uint8_t* hs64_v40_main128_scales(const uint8_t* base, int index) {
    const uint32_t token = static_cast<uint32_t>(index);
    const uint32_t offset = (token >> 7) * (74880 / 8) + (128 * 576 / 8) + (token & 127u);
    return base + static_cast<size_t>(offset) * 8;
}

template<typename T>
__forceinline__ __device__ Hs64V40High45Packet hs64_read_v40_high45(
    int tidx, typename T::InputT* (&ptr)[T::kGmemPasses],
    bool (&valid)[T::kGmemPasses]) {
    static_assert(kV40High45RegPrefetch<T> && T::kGmemPasses == 2);
    Hs64V40High45Packet packet{};
    const int pass = (tidx >> 2) & 1;
    if (valid[pass]) {
        const auto *row = reinterpret_cast<const uint8_t*>(ptr[pass]) - (tidx & 7) * 8;
        const int wide_lane = tidx & 3;
        packet.tile4 = __ldg(reinterpret_cast<const uint4*>(row + 256 + wide_lane * 16));
        packet.tile5 = __ldg(reinterpret_cast<const uint4*>(row + 320 + wide_lane * 16));
    }
    return packet; // No conversion, shared store, barrier, or forced load wait.
}

template<int S, int E, bool MergeHigh, bool EvenHighOnly, bool EvenLowOnly,
         typename T, typename TensorDst, typename TensorHigh>
__forceinline__ __device__ void hs64_store_v40_fp8_preloaded(
    TensorDst &dst, TensorHigh *high, int token, int wide_lane,
    const uint8_t *row, const uint8_t *scales, bool valid,
    const Hs64V40High45Packet *register_high45 = nullptr) {
    static_assert(S % 4 == 0 && E % 4 == 0 && S < E && E <= 8);
    static_assert(!MergeHigh || (S == 0 && E == 4));
    static_assert(!(EvenHighOnly && EvenLowOnly));
    static_assert((!EvenHighOnly && !EvenLowOnly) || MergeHigh);
    constexpr int FirstTile = EvenHighOnly ? 4 : S;
    constexpr int LastTile = MergeHigh && !EvenLowOnly ? 8 : E;
    uint4 packed[LastTile - FirstTile]{};
    uint4 rope0{}, rope1{};
    uint64_t scale_word = 0;
    if (valid) {
        scale_word = __ldg(reinterpret_cast<const uint64_t*>(scales));
        #pragma unroll
        for (int tile = FirstTile; tile < LastTile && tile < 7; ++tile) {
            if constexpr (kV40High45RegPrefetch<T> && S == 4 && E == 8 && !MergeHigh) {
                if (register_high45 != nullptr && (tile == 4 || tile == 5)) {
                    packed[tile - FirstTile] = tile == 4
                        ? register_high45->tile4 : register_high45->tile5;
                    continue;
                }
            }
            packed[tile - FirstTile] = __ldg(
                reinterpret_cast<const uint4*>(row + tile * 64 + wide_lane * 16));
        }
        if constexpr (LastTile == 8) {
            const auto *rope = row + 448 + wide_lane * 32;
            rope0 = __ldg(reinterpret_cast<const uint4*>(rope));
            rope1 = __ldg(reinterpret_cast<const uint4*>(rope + 16));
        }
    }
    const int lane = wide_lane * 2;
    auto store_tile = [&](auto &out, int tile, int dst_tile) {
        if (tile == 7) {
            hs64_store_v40_raw_rope(out, token, lane, dst_tile, rope0, rope1);
        } else {
            const uint8_t raw = static_cast<uint8_t>(scale_word >> (tile * 8));
            hs64_store_v41_fp8_from_stage<T, true>(out, token, lane, dst_tile,
                packed[tile - FirstTile], raw, valid);
        }
    };
    if constexpr (!EvenHighOnly) {
        #pragma unroll
        for (int tile = S; tile < E; ++tile) store_tile(dst, tile, tile);
    }
    if constexpr (MergeHigh && !EvenLowOnly) {
        #pragma unroll
        for (int tile = 4; tile < 8; ++tile) store_tile(*high, tile, tile - 4);
    }
}

template<int S, int E, bool MergeHigh, typename T, typename TensorDst, typename TensorHigh>
__forceinline__ __device__ void hs64_store_v41_fp8_preloaded(
    TensorDst &dst, TensorHigh *high, int token, int lane,
    const uint8_t *data, const uint8_t *scales, bool valid) {
    constexpr int LastTile = MergeHigh ? 8 : E;
    static_assert(S % 4 == 0 && E % 4 == 0 && S < E && E <= 8);
    uint4 packed[LastTile - S]{};
    uint2 scale_words[2]{};
    if (valid) {
        #pragma unroll
        for (int group = S / 4; group < LastTile / 4; ++group)
            scale_words[group] = __ldg(reinterpret_cast<const uint2*>(scales + group * 8));
        #pragma unroll
        for (int tile = S; tile < LastTile; ++tile)
            packed[tile - S] = __ldg(reinterpret_cast<const uint4*>(data + tile * 64));
    }
    #pragma unroll
    for (int tile = S; tile < E; ++tile) {
        const uint32_t word = tile % 4 < 2 ? scale_words[tile / 4].x : scale_words[tile / 4].y;
        const uint8_t raw = static_cast<uint8_t>(word >> (8 * ((tile % 2) * 2 + lane / 4)));
        hs64_store_v41_fp8_from_stage<T>(dst, token, lane, tile, packed[tile - S], raw, valid);
    }
    if constexpr (MergeHigh) {
        #pragma unroll
        for (int tile = 4; tile < 8; ++tile) {
            const uint32_t word = tile % 4 < 2 ? scale_words[tile / 4].x : scale_words[tile / 4].y;
            const uint8_t raw = static_cast<uint8_t>(word >> (8 * ((tile % 2) * 2 + lane / 4)));
            hs64_store_v41_fp8_from_stage<T>(*high, token, lane, tile - 4,
                                             packed[tile - S], raw, valid);
        }
    }
}

template<int Half>
__forceinline__ __device__ uint32_t hs64_broadcast_bf16_scale(uint32_t scales) {
    static_assert(Half == 0 || Half == 1);
    uint32_t scale;
    asm("ppu.prmt.b32 %0, %1, %1, %2;\n"
        : "=r"(scale) : "r"(scales), "n"(Half == 0 ? 0x1010 : 0x3232));
    return scale;
}

// Decode eight E2M1 values into four BF16 pairs.
template<bool PackedSelectors = false>
__forceinline__ __device__ uint4 hs64_fp4_word_shared_sign(uint32_t word) {
    const uint32_t high_selectors = ((word >> 1) & 0x77777777u) | (word & 0x11111111u);
    uint32_t low0, low1, high0;
    if constexpr (PackedSelectors) {
        // PRMT reads the low four selector nibbles.
        uint32_t selectors = word & 0x77777777u;
        asm("" : "+r"(selectors));
        asm("ppu.prmt.b32 %0, %1, %2, %3;"
            : "=r"(low0) : "n"(0xc0800000u), "n"(0xc0804000u), "r"(selectors));
        asm("ppu.prmt.b32 %0, %1, %2, %3;"
            : "=r"(low1) : "n"(0xc0800000u), "n"(0xc0804000u), "r"(selectors >> 16));
    } else {
        low0 = __byte_perm(0xc0800000u, 0xc0804000u, word & 0x7777u);
    }
    asm volatile("ppu.prmt.b32 %0, %1, %2, %3;\n"
        : "=r"(high0) : "n"(0x40403f00u), "n"(0xc0c0bf80u), "r"(high_selectors));
    if constexpr (!PackedSelectors)
        low1 = __byte_perm(0xc0800000u, 0xc0804000u, (word >> 16) & 0x7777u);
    const uint32_t high1 = __byte_perm(0x40403f00u, 0xc0c0bf80u, high_selectors >> 16);
    return uint4{__byte_perm(low0, high0, 0x5140), __byte_perm(low0, high0, 0x7362),
                 __byte_perm(low1, high1, 0x5140), __byte_perm(low1, high1, 0x7362)};
}

template<typename T, bool kSharedStore = false, typename TensorDst>
__forceinline__ __device__ void hs64_store_v41_fp4_tile(
    TensorDst &dst, int token, int lane, int tile, int dst_tile,
    uint64_t packed, uint8_t scale_raw, bool valid) {
    const int dst_dim = dst_tile * 64 + lane * 8;
    if constexpr (T::kArch == 80) {
        const float scale = valid ? flash::fp4_scale_to_float(scale_raw) : 0.0f;
        auto values = make_tensor<typename T::InputT>(Layout<Shape<_16>>{});
        auto output = make_tensor(values.data(), values.layout());
        flash::fp4x16_to_bf16<true, T::kV41FloatKV, true>(packed, output, scale, nullptr);
        hs64_store_v41_sm80_tile<T>(dst, token, dst_dim, output);
    } else {
        float scale = 0.0f;
        if (valid) {
            const __hg_fp8_e4m3 e4m3 =
                *reinterpret_cast<const __hg_fp8_e4m3*>(&scale_raw);
            scale = float(e4m3);
        }
        const __ppu_bfloat162 scale2 = FLASH_MLA_FLOAT2BF162_RN(scale);
        uint32_t output_words[8];
        const uint32_t words[2] = {uint32_t(packed), uint32_t(packed >> 32)};
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 word_bits = hs64_fp4_word_shared_sign(words[half]);
            const uint32_t decoded[4] = {word_bits.x, word_bits.y, word_bits.z, word_bits.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t values = decoded[i];
                const __ppu_bfloat162 scaled = __hmul2(
                    *reinterpret_cast<const __ppu_bfloat162*>(&values), scale2);
                output_words[half * 4 + i] = *reinterpret_cast<const uint32_t*>(&scaled);
            }
        }
        // The owner processes 16 values but each original CUTE chunk is
        // addressed separately: no assumption that the two chunks are contiguous.
        const uint4 output0 = {output_words[0], output_words[1],
                               output_words[2], output_words[3]};
        const uint4 output1 = {output_words[4], output_words[5],
                               output_words[6], output_words[7]};
        if constexpr (kSharedStore) {
            cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&dst(token, dst_dim)), &output0);
            cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&dst(token, dst_dim + 8)), &output1);
        } else {
            *reinterpret_cast<uint4*>(&dst(token, dst_dim)) = output0;
            *reinterpret_cast<uint4*>(&dst(token, dst_dim + 8)) = output1;
        }
    }
}

template<int S, int E, bool MERGE_EVEN_HIGH, typename T,
         typename TensorSK, typename TensorHigh>
__forceinline__ __device__ void hs64_store_v41_fp4_preloaded(
    TensorSK &sK_buf, TensorHigh *even_high, int token, int lane,
    const uint8_t *data, const uint8_t *scale, bool valid) {
    uint64_t packed_tiles[8]{};
    uint8_t raw_scales[8]{};
    constexpr int kPreloadEnd = MERGE_EVEN_HIGH ? 8 : E;
    if (valid) {
        #pragma unroll
        for (int tile = S; tile < kPreloadEnd; ++tile) {
            packed_tiles[tile] = __ldca(
                reinterpret_cast<const uint64_t*>(data + tile * 32));
            raw_scales[tile] = __ldca(scale + tile * 4 + (lane >> 1));
        }
    }
    #pragma unroll
    for (int tile = S; tile < E; ++tile) {
        hs64_store_v41_fp4_tile<T>(sK_buf, token, lane, tile, tile,
            packed_tiles[tile], raw_scales[tile], valid);
    }
    if constexpr (MERGE_EVEN_HIGH) {
        #pragma unroll
        for (int tile = 4; tile < 8; ++tile) {
            hs64_store_v41_fp4_tile<T>(*even_high, token, lane,
                tile, tile - 4, packed_tiles[tile], raw_scales[tile], valid);
        }
    }
}

// Completed packed stages are shared allocations, including the
// alternating even-high bank whose generic pointer can obscure that fact.
__forceinline__ __device__ uint4 hs64_load_quant_shared_u128(const void *ptr) {
    const uint32_t address = cute::cast_smem_ptr_to_uint(ptr);
    uint4 value;
    asm volatile("ppu.ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "r"(address) : "memory");
    return value;
}
__forceinline__ __device__ uint64_t hs64_load_quant_shared_u64(const void *ptr) {
    const uint32_t address = cute::cast_smem_ptr_to_uint(ptr);
    uint2 value;
    asm volatile("ppu.ld.shared.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(value.x), "=r"(value.y) : "r"(address) : "memory");
    return uint64_t(value.x) | (uint64_t(value.y) << 32);
}

__forceinline__ __device__ uint8_t hs64_load_quant_shared_u8(const void *ptr) {
    const uint32_t address = cute::cast_smem_ptr_to_uint(ptr);
    uint32_t value;
    asm volatile("ppu.ld.shared.u8 %0, [%1];\n"
        : "=r"(value) : "r"(address) : "memory");
    return static_cast<uint8_t>(value);
}

// Stage into the inactive even-high bank while WG0 consumes current low V.
// The packed block (16 KiB) and E4M3 scale plane (2 KiB) fit in this 32 KiB bank.
template<typename T>
__forceinline__ __device__ void hs64_stage_v41_fp4_even(
    const Flash_fwd_mla_params &params, uint8_t *stage, int tidx,
    typename T::InputT* (&token_ptr)[T::kGmemPasses],
    bool (&valid)[T::kGmemPasses], int *pre_token_idx) {
    static_assert(T::kExtraFP4 && T::kGmemPasses == 2);
    // The same four lanes own one token in both copy and conversion.
    // Keep the original raw-stage byte layout and copy exactly the same data.
    const int pass = (tidx >> 2) & 1;
    const int wide = tidx & 3;
    const int row = tidx >> 3;
    const bool own_valid = valid[pass];
    const auto *data = reinterpret_cast<const uint8_t*>(token_ptr[pass]) - (tidx & 7) * 4;
    const auto *scale = data + 256;
    const int stage_row = pass * 4096 + (row >> 4) * 8192 + (row & 15) * 256;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int byte = half * 128 + part * 64 + wide * 16;
            __ppu_pipeline_memcpy_async_zfill(stage + stage_row + byte,
                data + byte, 16, own_valid ? 0 : 16, 1);
        }
        __ppu_pipeline_memcpy_async_zfill(
            stage + 16384 + pass * 4096 + row * 32 + half * 16 + wide * 4,
            scale + half * 16 + wide * 4, 4, own_valid ? 0 : 4, 1);
    }
    FLASH_MLA_PIPE_COMMIT();
}

template<typename T, typename TensorLow, typename TensorHigh>
__forceinline__ __device__ void hs64_finish_v41_fp4_even(
    uint8_t *stage, TensorLow &low, TensorHigh &high, int tidx,
    bool (&valid)[T::kGmemPasses]) {
    static_assert(T::kGmemPasses == 2 && T::kGmemThrPerTok == 8 &&
        typename T::SmemLayoutKHigh4{}(32, 0) * sizeof(typename T::InputT) == 4096);
    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    hs64_shared_exchange_sync<T>(6, 256);
    // All 32 warp lanes are active: bit 2 selects the owner's original pass,
    // bits 0..1 select a 16-value pair, and upper bits select the row.
    const int pass = (tidx & 4) ? 1 : 0;
    const int wide_lane = tidx & 3;
    const int lane = wide_lane * 2;
    const int row = tidx >> 3;
    const int token = row + pass * T::kGmemTokPerPass;
    const int data_offset = pass * 4096 + (row >> 4) * 8192 + (row & 15) * 256;
    // Low output does not alias either stage plane.
    if constexpr (T::kArch == 80) {
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const uint64_t packed = hs64_load_quant_shared_u64(
                stage + data_offset + tile * 32 + wide_lane * 8);
            const uint8_t raw = hs64_load_quant_shared_u8(&stage[16384 + pass * 4096 + row * 32 + tile * 4 + wide_lane]);
            hs64_store_v41_fp4_tile<T>(low, token, lane, tile, tile, packed, raw, valid[pass]);
        }
        uint64_t packed_high[4];
        uint8_t raw_high[4];
        #pragma unroll
        for (int tile = 4; tile < 8; ++tile) {
            packed_high[tile - 4] = hs64_load_quant_shared_u64(
                stage + data_offset + tile * 32 + wide_lane * 8);
            raw_high[tile - 4] = hs64_load_quant_shared_u8(&stage[16384 + pass * 4096 + row * 32 + tile * 4 + wide_lane]);
        }
        // Owners from BOTH original passes have now captured all remaining
        // packed data and scales before any thread overwrites the high bank.
        hs64_shared_exchange_sync<T>(6, 256);
        #pragma unroll
        for (int tile = 4; tile < 8; ++tile) {
            hs64_store_v41_fp4_tile<T>(high, token, lane, tile, tile - 4,
                packed_high[tile - 4], raw_high[tile - 4], valid[pass]);
        }
    } else {
        const int scale_offset = 16384 + pass * 4096 + row * 32;
        uint64_t packed_low[4];
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            packed_low[tile] = hs64_load_quant_shared_u64(
                stage + data_offset + tile * 32 + wide_lane * 8);
        }
        const uint4 scales_low = hs64_load_quant_shared_u128(stage + scale_offset);
        const uint32_t low_words[4] = {scales_low.x, scales_low.y, scales_low.z, scales_low.w};
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const uint8_t raw = static_cast<uint8_t>(low_words[tile] >> (8 * wide_lane));
            hs64_store_v41_fp4_tile<T>(low, token, lane, tile, tile, packed_low[tile], raw, valid[pass]);
        }
        uint64_t packed_high[4];
        #pragma unroll
        for (int tile = 4; tile < 8; ++tile) {
            packed_high[tile - 4] = hs64_load_quant_shared_u64(
                stage + data_offset + tile * 32 + wide_lane * 8);
        }
        const uint4 scales_high = hs64_load_quant_shared_u128(stage + scale_offset + 16);
        const uint32_t high_words[4] = {scales_high.x, scales_high.y, scales_high.z, scales_high.w};
        // Owners from BOTH original passes have now captured all remaining
        // packed data and scales before any thread overwrites the high bank.
        hs64_shared_exchange_sync<T>(6, 256);
        #pragma unroll
        for (int tile = 4; tile < 8; ++tile) {
            const uint8_t raw = static_cast<uint8_t>(high_words[tile - 4] >> (8 * wide_lane));
            hs64_store_v41_fp4_tile<T, true>(high, token, lane, tile, tile - 4,
                packed_high[tile - 4], raw, valid[pass]);
        }
    }
    // Publish the expanded high bank to all readers.
    hs64_shared_exchange_sync<T>(6, 256);
    FLASH_MLA_PIPE_COMMIT();
}

template<typename T>
__forceinline__ __device__ const uint8_t* hs64_v40_fixed_scale_ptr(
    const Flash_fwd_mla_params &params, bool use_extra, unsigned index) {
    constexpr unsigned main_page = kV40PackedPageSize<T, false>;
    constexpr unsigned extra_page = kV40PackedPageSize<T, true>;
    const unsigned page_size = use_extra ? extra_page : main_page;
    const unsigned page = index >> (use_extra ? kV40PackedPageShift<T, true> : kV40PackedPageShift<T, false>);
    const unsigned scale_atom = page * (use_extra ? extra_page * 585 / 8 : main_page * 585 / 8)
        + page_size * (576 / 8) + (index & (page_size - 1u));
    const auto *cache = reinterpret_cast<const uint8_t*>(use_extra ? params.extra_k_ptr : params.k_ptr);
    return cache + size_t(scale_atom) * 8;
}

template<typename T, typename TensorQ>
__forceinline__ __device__ uint8_t* hs64_even_fp8_scales(TensorQ &sQ) {
    if constexpr (kHs64V32PackedEven<T>) {
        using Plan = typename T::SharedMemoryPlan;
        constexpr size_t bytes = T::kBlockN * 4 * sizeof(float);
        constexpr size_t offset = offsetof(Plan, smem_sP) - bytes;
        static_assert(kHs64V32NativeSwa<T> && T::kFusedDirectQueries && T::kHasExtraKTile);
        static_assert(sizeof(Plan) == 253952 && bytes == 1024 && offset % 16 == 0);
        static_assert(offsetof(Plan, smem_sQ) == 0);
        if constexpr (Hs64HasFusedHooks<T>::value) {
            static_assert(T::kPrefillSinkOffset + 64 * sizeof(float) <= offset);
        }
        static_assert(offsetof(Plan, smem_valid_indices) >= offset + bytes);
        static_assert(offsetof(Plan, barrier_Q) >= offset + bytes);
        return reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(sQ.data())) + offset;
    } else {
        auto scales = local_tile(sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, Int<4>>{}).data();
        return reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(scales));
    }
}

template<int DstTile>
__forceinline__ __device__ void hs64_finish_v32_fp8_tile(
    uint32_t base, int tidx, const uint4 &packed, float scale);

template<typename Tensor>
__forceinline__ __device__ void hs64_finish_v32_even_tiles(
    Tensor &dst, int tidx, const uint4 (&packed)[4], uint64_t scales) {
    const uint32_t base = cast_smem_ptr_to_uint(cute::raw_pointer_cast(dst.data()));
    const float2 pair = {__uint_as_float(static_cast<uint32_t>(scales)),
                         __uint_as_float(static_cast<uint32_t>(scales >> 32))};
    for_each(make_int_sequence<4>{}, [&](auto i) {
        constexpr int Tile = decltype(i)::value;
        hs64_finish_v32_fp8_tile<Tile>(base, tidx, packed[Tile],
            Tile < 2 ? pair.x : pair.y);
    });
}

// FP8 even staging uses the high bank retired by CTA bar1.
template<typename T>
__forceinline__ __device__ void hs64_stage_v41_fp8_even(
    const Flash_fwd_mla_params &params, uint8_t *stage, uint8_t *scale_stage,
    int tidx, bool use_extra,
    typename T::InputT* (&token_ptr)[T::kGmemPasses],
    bool (&valid)[T::kGmemPasses], int *pre_token_idx) {
    static_assert((kHs64V32PackedEven<T> || ((T::kV41FP8 || kV40PackedStaging<T>) && !T::kHasExtraKTile)) &&
                  T::kArch == 89 && T::kCacheFirstHighQTile && T::kCachedFirstHighQTile == 4);
    static_assert(!kHs64V32PackedEven<T> || T::kCacheD576MiddleQTiles);
    static_assert(T::kBlockN * 512 ==
                  cosize_v<typename T::SmemLayoutKHigh4> * sizeof(typename T::InputT));
    // The same four lanes own one token in both copy and conversion.
    // Keep the original raw-stage byte layout and copy exactly the same data.
    const int pass = (tidx >> 2) & 1;
    const int wide = tidx & 3;
    const int row = tidx >> 3;
    const bool own_valid = valid[pass];
    constexpr int atom_bytes = kHs64V32PackedEven<T> ? 16 : 8;
    const auto *data = reinterpret_cast<const uint8_t*>(token_ptr[pass]) - (tidx & 7) * atom_bytes;
    constexpr int raw_groups = kV40PackedStaging<T> ? 3 : 4;
    #pragma unroll
    for (int group = 0; group < raw_groups; ++group) {
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int within = part * 64 + wide * 16;
            __ppu_pipeline_memcpy_async_zfill(
                stage + group * 8192 + pass * 4096 + row * 128 + within,
                data + group * 128 + within, 16, own_valid ? 0 : 16, 1);
        }
    }
    if constexpr (kV40PackedStaging<T>) {
        static_assert(T::kV40FP8 && T::kUseEvenHighBank && !T::kUsePairedCubes &&
                      T::kGmemTokPerPass == 32 && 1024 + 64 * 64 < 64 * 64 * sizeof(typename T::InputT));
        const int token = pass * T::kGmemTokPerPass + row;
        const unsigned index = own_valid ? static_cast<unsigned>(pre_token_idx[0]) : 0u;
        const auto *scale = hs64_v40_fixed_scale_ptr<T>(params, use_extra, index);
        if (wide < 2) {
            __ppu_pipeline_memcpy_async_zfill(scale_stage + pass * 512 + row * 16 + wide * 4,
                scale + wide * 4, 4, own_valid ? 0 : 4, 1);
        }
        // Retired Q4 holds raw K6. The BF16 K7 RoPE fits its final high-bank tile.
        __ppu_pipeline_memcpy_async_zfill(scale_stage + 1024 + token * 64 + wide * 16,
            data + 384 + wide * 16, 16, own_valid ? 0 : 16, 1);
        auto high = make_tensor(make_smem_ptr(reinterpret_cast<typename T::InputT*>(stage)),
                                typename T::SmemLayoutKHigh4{});
        __ppu_pipeline_memcpy_async_zfill(&high(token, 192 + wide * 16),
            data + 448 + wide * 32, 16, own_valid ? 0 : 16, 1);
        __ppu_pipeline_memcpy_async_zfill(&high(token, 200 + wide * 16),
            data + 464 + wide * 32, 16, own_valid ? 0 : 16, 1);
    } else {
        __ppu_pipeline_memcpy_async_zfill(scale_stage + pass * 512 + row * 16 + wide * 4,
            data + 512 + wide * 4, 4, own_valid ? 0 : 4, 1);
    }
    FLASH_MLA_PIPE_COMMIT();
}

template<typename T, int Barrier = 6, bool InPlace = false, typename TensorLow, typename TensorHigh>
__forceinline__ __device__ void hs64_finish_v41_fp8_even_low(
    uint8_t *stage, uint8_t *scale_stage, TensorLow &low, TensorHigh &high,
    int tidx, bool (&valid)[T::kGmemPasses]) {
    static_assert(T::kGmemPasses == 2 && T::kGmemThrPerTok == 8 && T::kArch == 89);
    static_assert(kHs64V32PackedEven<T> ||
        ((T::kV41FP8 || kV40PackedStaging<T>) && !T::kHasExtraKTile &&
         typename T::SmemLayoutKHigh4{}(32, 0) * sizeof(typename T::InputT) == 4096));
    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    hs64_shared_exchange_sync<T>(Barrier, 256);
    const int pass = (tidx & 4) ? 1 : 0;
    const int wide_lane = tidx & 3;
    const int lane = wide_lane * 2;
    const int row = tidx >> 3;
    const int token = row + pass * T::kGmemTokPerPass;
    // Low output is disjoint from both staging banks.
    uint4 packed[4];
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        packed[tile] = hs64_load_quant_shared_u128(stage + (tile >> 1) * 8192
            + pass * 4096 + row * 128 + (tile & 1) * 64 + wide_lane * 16);
    }
    const uint64_t scales = hs64_load_quant_shared_u64(scale_stage + pass * 512 + row * 16);
    if constexpr (InPlace) hs64_shared_exchange_sync<T>(Barrier, 256);
    if constexpr (kHs64V32PackedEven<T>) {
        hs64_finish_v32_even_tiles(low, tidx, packed, scales);
    } else {
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int scale_lane = kV40PackedStaging<T> ? tile : tile * 2 + (wide_lane >> 1);
            const uint8_t raw = static_cast<uint8_t>(scales >> (8 * scale_lane));
            hs64_store_v41_fp8_from_stage<T>(low, token, lane, tile, packed[tile], raw, valid[pass]);
        }
    }
}

template<typename T, int Barrier = 6, typename TensorLow, typename TensorHigh>
__forceinline__ __device__ void hs64_finish_v41_fp8_even_high(
    uint8_t *stage, uint8_t *scale_stage, TensorLow &low, TensorHigh &high,
    int tidx, bool (&valid)[T::kGmemPasses]) {
    static_assert(T::kGmemPasses == 2 && T::kGmemThrPerTok == 8 && T::kArch == 89);
    static_assert(kHs64V32PackedEven<T> ||
        ((T::kV41FP8 || kV40PackedStaging<T>) && !T::kHasExtraKTile &&
         typename T::SmemLayoutKHigh4{}(32, 0) * sizeof(typename T::InputT) == 4096));
    const int pass = (tidx & 4) ? 1 : 0;
    const int wide_lane = tidx & 3;
    const int lane = wide_lane * 2;
    const int row = tidx >> 3;
    const int token = row + pass * T::kGmemTokPerPass;
    constexpr int first_scratch_tile = kV40PackedStaging<T> ? 6 : 8;
    constexpr int last_packed_tile = kV40PackedStaging<T> ? 7 : 8;
    uint4 packed_high[last_packed_tile - 4];
    #pragma unroll
    for (int tile = 4; tile < first_scratch_tile; ++tile) {
        packed_high[tile - 4] = hs64_load_quant_shared_u128(stage + (tile >> 1) * 8192
            + pass * 4096 + row * 128 + (tile & 1) * 64 + wide_lane * 16);
    }
    if constexpr (kV40PackedStaging<T>) {
        packed_high[2] = hs64_load_quant_shared_u128(scale_stage + 1024 + token * 64 + wide_lane * 16);
    }
    const uint64_t scales = hs64_load_quant_shared_u64(
        scale_stage + pass * 512 + row * 16 + (kV40PackedStaging<T> ? 0 : 8));
    // All owners (both passes) drain high input before in-place expansion.
    hs64_shared_exchange_sync<T>(Barrier, 256);
    if constexpr (kHs64V32PackedEven<T>) {
        hs64_finish_v32_even_tiles(high, tidx, packed_high, scales);
    } else {
        #pragma unroll
        for (int tile = 4; tile < last_packed_tile; ++tile) {
            const int scale_lane = kV40PackedStaging<T> ? tile : (tile - 4) * 2 + (wide_lane >> 1);
            const uint8_t raw = static_cast<uint8_t>(scales >> (8 * scale_lane));
            hs64_store_v41_fp8_from_stage<T, true>(high, token, lane, tile - 4,
                packed_high[tile - 4], raw, valid[pass]);
        }
    }
    // Publish the expanded high bank to all readers.
    hs64_shared_exchange_sync<T>(Barrier, 256);
    FLASH_MLA_PIPE_COMMIT();
}

// Odd FP8 halves are staged in the raw Q6/Q7 cubes, which D512 caches in registers.
// Each owner later converts only the bytes it copied, so no exchange is required.
template<typename T, int S>
__forceinline__ __device__ void hs64_stage_v41_fp8_odd(
    uint8_t *stage, uint8_t *scale_stage, int tidx,
    typename T::InputT* (&token_ptr)[T::kGmemPasses],
    bool (&valid)[T::kGmemPasses], const Flash_fwd_mla_params &params,
    bool use_extra, const int *pre_token_idx) {
    static_assert((T::kV41FP8 || kV40PackedStaging<T>) && !T::kExtraFP4 && !T::kHasExtraKTile && T::kArch == 89 &&
                  T::kGmemPasses == 2 && T::kGmemThrPerTok == 8 && (S == 0 || S == 4));
    const int pass = (tidx >> 2) & 1;
    const int wide = tidx & 3;
    const int row = tidx >> 3;
    const bool own_valid = valid[pass];
    const auto *data = reinterpret_cast<const uint8_t*>(token_ptr[pass]) - (tidx & 7) * 8;
    #pragma unroll
    for (int group = 0; group < 2; ++group) {
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            if constexpr (kV40PackedStaging<T> && S == 4) {
                if (group == 1 && part == 1) continue;
            }
            const int within = part * 64 + wide * 16;
            __ppu_pipeline_memcpy_async_zfill(
                stage + group * 8192 + pass * 4096 + row * 128 + within,
                data + (S / 2 + group) * 128 + within, 16, own_valid ? 0 : 16, 1);
        }
    }
    if constexpr (S == 4) {
        // The high half is staged first; its scale row also serves the low half.
        if constexpr (kV40PackedStaging<T>) {
            if (wide < 2) {
                const unsigned index = own_valid ? static_cast<unsigned>(pre_token_idx[0]) : 0u;
                const auto *scale = hs64_v40_fixed_scale_ptr<T>(params, use_extra, index);
                __ppu_pipeline_memcpy_async_zfill(scale_stage + pass * 512 + row * 16 + wide * 4,
                    scale + wide * 4, 4, own_valid ? 0 : 4, 1);
            }
        } else {
            __ppu_pipeline_memcpy_async_zfill(scale_stage + pass * 512 + row * 16 + wide * 4,
                data + 512 + wide * 4, 4, own_valid ? 0 : 4, 1);
        }
    }
    FLASH_MLA_PIPE_COMMIT();
}

template<typename T, int S, typename TensorDst>
__forceinline__ __device__ void hs64_finish_v41_fp8_odd(
    const uint8_t *stage, const uint8_t *scale_stage, TensorDst &dst, int tidx,
    bool (&valid)[T::kGmemPasses], typename T::InputT* (&token_ptr)[T::kGmemPasses]) {
    static_assert((T::kV41FP8 || kV40PackedStaging<T>) && !T::kExtraFP4 &&
                  T::kGmemPasses == 2 && (S == 0 || S == 4));
    const int pass = (tidx & 4) ? 1 : 0;
    const int wide_lane = tidx & 3;
    const int lane = wide_lane * 2;
    const int row = tidx >> 3;
    const int token = row + pass * T::kGmemTokPerPass;
    constexpr int kFp8Tiles = kV40PackedStaging<T> && S == 4 ? 3 : 4;
    uint4 packed[kFp8Tiles];
    #pragma unroll
    for (int tile = 0; tile < kFp8Tiles; ++tile) {
        packed[tile] = hs64_load_quant_shared_u128(stage + (tile >> 1) * 8192
            + pass * 4096 + row * 128 + (tile & 1) * 64 + wide_lane * 16);
    }
    const uint64_t scales = hs64_load_quant_shared_u64(
        scale_stage + pass * 512 + row * 16 + (kV40PackedStaging<T> ? 0 : S * 2));
    #pragma unroll
    for (int tile = 0; tile < kFp8Tiles; ++tile) {
        const int scale_lane = kV40PackedStaging<T> ? S + tile : tile * 2 + (wide_lane >> 1);
        const uint8_t raw = static_cast<uint8_t>(scales >> (8 * scale_lane));
        hs64_store_v41_fp8_from_stage<T>(dst, token, lane, S + tile,
                                        packed[tile], raw, valid[pass]);
    }
    if constexpr (kV40PackedStaging<T> && S == 4) {
        const auto *data = reinterpret_cast<const uint8_t*>(token_ptr[pass]) - (tidx & 7) * 8;
        // Bar3 retired the high bank. The following low copy commits these RoPE reads.
        __ppu_pipeline_memcpy_async_zfill(&dst(token, 448 + lane * 8),
            data + 448 + wide_lane * 32, 16, valid[pass] ? 0 : 16, 1);
        __ppu_pipeline_memcpy_async_zfill(&dst(token, 456 + lane * 8),
            data + 464 + wide_lane * 32, 16, valid[pass] ? 0 : 16, 1);
    }
}

// Cache only the next odd FP4 high half in registers until bar3 releases its destination.
struct Hs64OddHighPacket {
    uint64_t packed[4];
    uint8_t scales[4];
};

template<typename T>
__device__ __forceinline__ Hs64OddHighPacket hs64_read_odd_high(
    int tid, typename T::InputT* (&ptr)[T::kGmemPasses], bool (&valid)[T::kGmemPasses]) {
    static_assert(kPackedExtraStep<T> && T::kGmemPasses == 2);
    Hs64OddHighPacket packet{};
    const int pass = (tid >> 2) & 1;
    const int wide = tid & 3;
    if (valid[pass]) {
        const uint8_t *row = reinterpret_cast<const uint8_t*>(ptr[pass]) - (tid & 7) * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            packet.packed[k] = __ldca(reinterpret_cast<const uint64_t*>(row + (4 + k) * 32 + wide * 8));
            packet.scales[k] = __ldca(row + 256 + (4 + k) * 4 + wide);
        }
    }
    return packet;
}

// D576 retains HS64's two-wave ownership and native ninth tile.
template<int Tile>
__forceinline__ __device__ void hs64_store_v32_pair(
    uint32_t base, int tidx, const uint4 &lo, const uint4 &hi) {
    static_assert(Tile >= 0 && Tile <= 8);
    const int tid = (tidx & ~7) + (tidx & 3) * 2;
    // The second pass advances by 8 KiB per paired cube (4 KiB for K8).
    // Adjacent even/odd copy lanes differ only in the swizzled column bit.
    const uint32_t dst0 = hs64_pair_k_dst<Tile, 0>(base, tid) +
        (uint32_t(tidx & 4) << (Tile == 8 ? 10 : 11));
    const uint32_t dst1 = dst0 ^ 16u;
    cutlass::arch::shared_store<16>(dst0, &lo);
    cutlass::arch::shared_store<16>(dst1, &hi);
}

template<int DstTile>
__forceinline__ __device__ void hs64_finish_v32_fp8_tile(
    uint32_t base, int tidx, const uint4 &packed, float scale) {
    // Both loaders zero masked data and scales before conversion. Keep the
    // entire warp on the same path for partially populated tiles.
    const uint4 lo = flash::fp8_e4m3x8_to_scaled_bf16x8_bits(uint2{packed.x, packed.y}, scale);
    const uint4 hi = flash::fp8_e4m3x8_to_scaled_bf16x8_bits(uint2{packed.z, packed.w}, scale);
    hs64_store_v32_pair<DstTile>(base, tidx, lo, hi);
}

template<bool CacheAll, typename Value>
__forceinline__ __device__ Value hs64_read_v32_k(const Value* pointer) {
    if constexpr (CacheAll) return __ldca(pointer);
    else return __ldg(pointer);
}

template<int S, int E, typename T, bool LocalCopy, bool MergeEvenHigh,
         bool OddLowOnly, bool EvenHighOnly, bool EvenLowOnly,
         typename TensorSK, typename TensorHigh>
__forceinline__ __device__ void hs64_store_v32_preloaded(
    TensorSK &sK_buf, TensorHigh *even_high,
    const typename T::InputT *token_ptr, bool valid, int tidx) {
    static_assert(kHs64V32NativeSwa<T> && T::kArch == 89 && T::kHeadDim == 576 &&
                  T::kUsePairedCubes && T::kHasExtraKTile && !T::kV41FP8 && !T::kExtraFP4);
    static_assert(!MergeEvenHigh || (T::kUseEvenHighBank && LocalCopy && S == 0 && E == 4));
    constexpr int kFirst = MergeEvenHigh ? (EvenHighOnly ? 4 : 0) : S;
    constexpr int kLast = MergeEvenHigh ? (EvenLowOnly ? 4 : 8) : (E < 8 ? E : 8);
    // Low-only publication must not overwrite K8.
    constexpr bool kRope = MergeEvenHigh ? !EvenLowOnly
        : (E == 9 || (LocalCopy && S == 0 && !OddLowOnly));
    static_assert(kFirst % 4 == 0 && kLast % 4 == 0 && kFirst < kLast && E <= 9);
    const int owner = tidx & 3;
    const uint8_t *row = reinterpret_cast<const uint8_t*>(token_ptr) - (tidx & 7) * 16;
    constexpr bool cache_all = LocalCopy && !MergeEvenHigh &&
        ((S == 0 && E == 4 && OddLowOnly) || (S == 4 && E == 9)) &&
        kHs64V32OddPolicy<T> == Hs64V32OddPolicy::CacheAll;
    uint4 packed[kLast - kFirst]{};
    float2 scales[(kLast - kFirst) / 4]{};
    uint4 rope[2]{};
    if (valid) {
        #pragma unroll
        for (int group = kFirst / 4; group < kLast / 4; ++group)
            scales[group - kFirst / 4] = hs64_read_v32_k<cache_all>(reinterpret_cast<const float2*>(row + 512 + group * 8));
        #pragma unroll
        for (int tile = kFirst; tile < kLast; ++tile)
            packed[tile - kFirst] = hs64_read_v32_k<cache_all>(reinterpret_cast<const uint4*>(row + tile * 64 + owner * 16));
        if constexpr (kRope) {
            rope[0] = hs64_read_v32_k<cache_all>(reinterpret_cast<const uint4*>(row + 528 + owner * 32));
            rope[1] = hs64_read_v32_k<cache_all>(reinterpret_cast<const uint4*>(row + 544 + owner * 32));
        }
    }
    const uint32_t base = cast_smem_ptr_to_uint(cute::raw_pointer_cast(sK_buf.data()));
    uint32_t high_base = 0;
    if constexpr (MergeEvenHigh && !EvenLowOnly)
        high_base = cast_smem_ptr_to_uint(cute::raw_pointer_cast(even_high->data()));
    for_each(make_int_sequence<kLast - kFirst>{}, [&](auto i) {
        constexpr int Tile = kFirst + decltype(i)::value;
        const float2 pair = scales[(Tile - kFirst) / 4];
        const float scale = Tile % 4 < 2 ? pair.x : pair.y;
        if constexpr (MergeEvenHigh && Tile >= 4) {
            hs64_finish_v32_fp8_tile<Tile - 4>(high_base, tidx, packed[Tile - kFirst], scale);
        } else {
            hs64_finish_v32_fp8_tile<Tile>(base, tidx, packed[Tile - kFirst], scale);
        }
    });
    if constexpr (kRope) {
        // K8 stays in the original bank while K4–K7 can use the alternating high bank.
        hs64_store_v32_pair<8>(base, tidx, rope[0], rope[1]);
    }
}

template<typename T>
__forceinline__ __device__ void hs64_issue_v32_late_even_k8_zfill(
    uint32_t base, int tidx, const typename T::InputT* token_ptr, bool valid,
    const uint8_t* zero_source) {
    static_assert(kHs64V32PackedEven<T> && kHs64V32NativeSwa<T> &&
                  T::kUsePairedCubes && T::kNumKTiles == 9);
    const int owner = tidx & 3;
    const int copy_tid = (tidx & ~7) + owner * 2;
    const uint32_t first = hs64_pair_k_dst<8, 0>(base, copy_tid) + (uint32_t(tidx & 4) << 10);
    const uint32_t second = first ^ 16u;
    const auto* token = reinterpret_cast<const uint8_t*>(token_ptr);
    const int offset = owner * 32 - (tidx & 7) * 16;
    const auto* src0 = valid ? token + 528 + offset : zero_source;
    const auto* src1 = valid ? token + 544 + offset : zero_source;
    const int zfill = valid ? 0 : 16;
    __ppu_pipeline_memcpy_async_zfill(__cvta_shared_to_generic(first), src0, 16, zfill, 1);
    __ppu_pipeline_memcpy_async_zfill(__cvta_shared_to_generic(second), src1, 16, zfill, 1);
}

// Phase 2: Issue cp.async from token_ptr and prefetch the next token index.
// PREFETCH_USE_EXTRA selects the next block's index base.
template<int S, int E, bool PREFETCH_USE_EXTRA, typename T, bool DO_PREFETCH = true,
         bool LOCAL_COPY_GROUP = false, bool MERGE_EVEN_HIGH = false,
         bool ODD_LOW_ONLY = false, bool EVEN_HIGH_ONLY = false,
         bool EVEN_LOW_ONLY = false,
         typename TensorSK, typename TensorHigh = TensorSK>
__forceinline__ __device__ void issue_K_load_bf16(
    const Flash_fwd_mla_params &params,
    TensorSK &sK_buf,
    int batch_idx,
    int block_idx_kv,
    int seqlen_k,
    __mbarrier_t *barriers_K,
    int tidx,
    int ori_block_max,
    typename T::InputT* (&token_ptr)[T::kGmemPasses],
    bool (&is_valid)[T::kGmemPasses],
    int *pre_token_idx,
    int next_block_idx,
    int end_block_idx,
    int extra_seqlen_k,
    TensorHigh *even_high = nullptr,
    const Hs64OddHighPacket *packet = nullptr,
    const Hs64V40High45Packet *v40_high45 = nullptr
) {
    static_assert(!(EVEN_HIGH_ONLY && EVEN_LOW_ONLY));
    static_assert((!EVEN_HIGH_ONLY && !EVEN_LOW_ONLY) || MERGE_EVEN_HIGH);
    using InputT = typename T::InputT;
    constexpr int kBlockN = T::kBlockN;

    if constexpr (kHs64V32NativeSwa<T>) {
        static_assert(T::kGmemPasses == 2 && T::kGmemThrPerTok == 8);
        const int pass = (tidx >> 2) & 1;
        hs64_store_v32_preloaded<S, E, T, LOCAL_COPY_GROUP, MERGE_EVEN_HIGH,
                                ODD_LOW_ONLY, EVEN_HIGH_ONLY, EVEN_LOW_ONLY>(
            sK_buf, even_high, token_ptr[pass], is_valid[pass], tidx);
    } else if constexpr (kHs64LegacyInt8<T>) {
        static_assert(T::kArch == 80 && T::kGmemPasses == 2 && T::kGmemThrPerTok == 8);
        const int pass = (tidx >> 2) & 1;
        hs64_store_legacy_int8<S, E, T, LOCAL_COPY_GROUP, MERGE_EVEN_HIGH,
                             ODD_LOW_ONLY, EVEN_HIGH_ONLY, EVEN_LOW_ONLY>(
            params, sK_buf, even_high, token_ptr[pass], is_valid[pass], tidx);
    } else if constexpr (T::kV40FP8) {
        static_assert(T::kArch == 89 && !T::kUsePairedCubes && T::kGmemPasses == 2 &&
                      T::kGmemThrPerTok == 8 && T::kBytesPerToken == 576);
        const bool use_extra = !kV40FixedMain128<T> && ori_block_max >= 0 && block_idx_kv >= ori_block_max;
        const int page_size = use_extra ? params.extra_page_block_size : params.page_block_size;
        const size_t stride = static_cast<size_t>(
            use_extra ? params.extra_k_batch_stride : params.k_batch_stride);
        const auto *base = reinterpret_cast<const uint8_t*>(
            use_extra ? params.extra_k_ptr : params.k_ptr);
        const int pass = (tidx >> 2) & 1;
        const int token = (tidx >> 3) + pass * T::kGmemTokPerPass;
        const bool valid = is_valid[pass];
        const uint8_t *scales = base;
        if (valid) {
            if constexpr (kV40FixedMain128<T>) {
                scales = hs64_v40_main128_scales(base, pre_token_idx[0]);
            } else {
                const int index = pre_token_idx[0];
                const int page = index >> __builtin_ctz(page_size);
                const int offset = index & (page_size - 1);
                scales = base + static_cast<size_t>(page) * stride +
                    static_cast<size_t>(page_size) * T::kBytesPerToken +
                    static_cast<size_t>(offset) * 8;
            }
        }
        const auto *row = reinterpret_cast<const uint8_t*>(token_ptr[pass]) - (tidx & 7) * 8;
        hs64_store_v40_fp8_preloaded<S, E, MERGE_EVEN_HIGH, EVEN_HIGH_ONLY, EVEN_LOW_ONLY, T>(
            sK_buf, even_high, token, tidx & 3, row, scales, valid, v40_high45);
    } else if constexpr (T::kV41FP8) {
        const bool use_extra = kPackedExtraStep<T> ||
            (ori_block_max >= 0 && block_idx_kv >= ori_block_max);
        static_assert(T::kGmemPasses == 2 && T::kGmemThrPerTok == 8);
        const int old_lane = tidx & 7;
        const int wide_lane = tidx & 3;
        const int lane = wide_lane * 2;
        const int pass = (tidx & 4) ? 1 : 0;
        {
            const int token = (tidx >> 3) + pass * T::kGmemTokPerPass;
            const bool valid = is_valid[pass];
            const int old_bytes = (T::kExtraFP4 && use_extra) ? 4 : 8;
            const uint8_t *row = reinterpret_cast<const uint8_t*>(token_ptr[pass])
                - old_lane * old_bytes;
            const uint8_t *scale = row + ((T::kExtraFP4 && use_extra) ? 256 : 512);
            // token_ptr still uses the original eight-lane metadata layout.
            // Rebase its byte offset to this owner's adjacent two-lane pair.
            const uint8_t *data = row + wide_lane * (old_bytes * 2);
            if constexpr (T::kExtraFP4) {
                if (use_extra) {
                    if constexpr (kPackedExtraStep<T> && S == 4 && E == 8 && !MERGE_EVEN_HIGH) {
                        if (packet != nullptr) {
                            #pragma unroll
                            for (int tile = 4; tile < 8; ++tile)
                                hs64_store_v41_fp4_tile<T>(sK_buf, token, lane, tile, tile,
                                    packet->packed[tile - 4], packet->scales[tile - 4], valid);
                        } else {
                            hs64_store_v41_fp4_preloaded<S, E, MERGE_EVEN_HIGH, T>(
                                sK_buf, even_high, token, lane, data, scale, valid);
                        }
                    } else {
                        hs64_store_v41_fp4_preloaded<S, E, MERGE_EVEN_HIGH, T>(
                            sK_buf, even_high, token, lane, data, scale, valid);
                    }
                } else if (!hs64_narrow_main_tail<T>(block_idx_kv, ori_block_max, seqlen_k) || token < 16) {
                    #pragma unroll
                    for (int tile = S; tile < E; ++tile) {
                        hs64_store_v41_fp8_tile<T>(sK_buf, token, lane, tile, tile,
                                                data, scale, valid);
                    }
                    if constexpr (MERGE_EVEN_HIGH) {
                        #pragma unroll
                        for (int tile = 4; tile < 8; ++tile) {
                            hs64_store_v41_fp8_tile<T>(*even_high, token, lane,
                                tile, tile - 4, data, scale, valid);
                        }
                    }
                }
            } else {
                if constexpr (T::kArch == 89) {
                    hs64_store_v41_fp8_preloaded<S, E, MERGE_EVEN_HIGH, T>(
                        sK_buf, even_high, token, lane, data, scale, valid);
                } else {
                    #pragma unroll
                    for (int tile = S; tile < E; ++tile) {
                        hs64_store_v41_fp8_tile<T>(sK_buf, token, lane, tile, tile,
                                                data, scale, valid);
                    }
                    if constexpr (MERGE_EVEN_HIGH) {
                        #pragma unroll
                        for (int tile = 4; tile < 8; ++tile) {
                            hs64_store_v41_fp8_tile<T>(*even_high, token, lane,
                                tile, tile - 4, data, scale, valid);
                        }
                    }
                }
            }
        }
    } else {
    // Eight lanes cover one token's contiguous 128 B run. Each physical copy
    // wave owns 32 tokens, while the shared-memory partition covers all 64.
    using GmemLayoutAtomK = Layout<Shape<Int<T::kGmemTokPerPass>, Int<T::kGmemThrPerTok>>,
                                   Stride<Int<T::kGmemThrPerTok>, _1>>;
    using GmemTiledCopyKNoAiu = decltype(make_tiled_copy(
        Copy_Atom<std::conditional_t<T::kHasExtraKTile,
            HS64_CP_ASYNC_NO_PREF128_ZFILL,
            PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>>, InputT>{},
        GmemLayoutAtomK{},
        Layout<Shape<_1, Int<T::kGmemElemsPerLoad>>>{}));
    GmemTiledCopyKNoAiu gmem_tiled_copy_K;

    // Dummy k_base_ptr — actual address comes from token_ptr[p] (set per pass)
    InputT* k_base_ptr = reinterpret_cast<InputT*>(params.k_ptr);
    auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(tidx);
    Tensor tKsK = [&]() {
        if constexpr (T::kArch == 80) {
            auto store_view = make_tensor(sK_buf.data(), typename T::SmemLayoutKStore{});
            return gmem_tiled_copy_K.get_thread_slice(hs64_store_thread<T>(tidx)).partition_D(store_view);
        } else {
            return gmem_thr_copy_K.partition_D(sK_buf);
        }
    }();
    const uint32_t store_base = cast_smem_ptr_to_uint(cute::raw_pointer_cast(sK_buf.data()));
    Tensor gK_tok = make_tensor(make_gmem_ptr(k_base_ptr),
        Shape<Int<T::kGmemTokPerPass>, Int<T::kHeadDim>>{},
        make_stride(params.k_row_stride, _1{}));
    // Keep each pass sequential so adjacent 128 B tiles of one sparse row stay
    // contiguous in the request stream.
    GmemTiledCopyKNoAiu cp0 = gmem_tiled_copy_K;
    cp0.pred = is_valid[0];
    Tensor tKgK0 = gmem_thr_copy_K.partition_S(gK_tok);
    tKgK0.data() = token_ptr[0];
    if constexpr (MERGE_EVEN_HIGH) {
        static_assert(T::kUseEvenHighBank && LOCAL_COPY_GROUP && S == 0 && E == 4);
        if constexpr (EVEN_LOW_ONLY) {
            if constexpr (T::kIsPrefill && T::kArch == 89 &&
                          !T::kHasExtraKTile) {
                hs64_copy_d512_low_bundle_pass<0, T>(
                    cp0, tKgK0, tKsK, store_base, tidx);
            } else {
                hs64_copy_k_tiles_pass<0, 4, 0, T>(
                    cp0, tKgK0, tKsK, store_base, tidx);
            }
        } else if constexpr (T::kHasExtraKTile) {
            const uint32_t high_base = cast_smem_ptr_to_uint(
                cute::raw_pointer_cast(even_high->data()));
            if constexpr (EVEN_HIGH_ONLY) {
                hs64_copy_even_full_prefix_pass<4, 0, T>(
                    cp0, tKgK0, tKsK, tKgK0(_, _0{}, Int<4>{}), high_base, tidx);
            } else {
                hs64_copy_even_full_prefix_pass<0, 0, T>(
                    cp0, tKgK0, tKsK, tKgK0(_, _0{}, Int<0>{}), high_base, tidx);
            }
        } else {
            auto g_cur = tKgK0(_, _0{}, Int<0>{});
            const uint32_t high_bank_mask = cast_smem_ptr_to_uint(
                cute::raw_pointer_cast(even_high->data())) & 0x20000u;
            if constexpr (EVEN_HIGH_ONLY) {
                hs64_copy_even_full_or_pass<4, 0, T>(
                    cp0, tKgK0, tKsK, tKgK0(_, _0{}, Int<4>{}),
                    high_bank_mask, tidx);
            } else {
                hs64_copy_even_full_or_pass<0, 0, T>(
                    cp0, tKgK0, tKsK, g_cur, high_bank_mask, tidx);
            }
        }
    } else {
        if constexpr (T::kHasExtraKTile && LOCAL_COPY_GROUP && S == 4 && E == 9) {
            hs64_copy_high_bundle_pass<0, T>(cp0, tKgK0, tKsK, store_base, tidx);
        } else {
            hs64_copy_k_tiles_pass<S, E, 0, T>(cp0, tKgK0, tKsK, store_base, tidx);
        }
        if constexpr (T::kHasExtraKTile && LOCAL_COPY_GROUP && S == 0 && !ODD_LOW_ONLY) {
            hs64_copy_k_tiles_pass<8, 9, 0, T>(cp0, tKgK0, tKsK, store_base, tidx);
        }
    }
    if constexpr (T::kGmemPasses > 1) {
        static_assert(T::kGmemPasses == 2, "issue_K_load_bf16 handles 1 or 2 gather passes");
        GmemTiledCopyKNoAiu cp1 = gmem_tiled_copy_K;
        cp1.pred = is_valid[1];
        Tensor tKgK1 = gmem_thr_copy_K.partition_S(gK_tok);
        tKgK1.data() = token_ptr[1];
        if constexpr (MERGE_EVEN_HIGH) {
            if constexpr (EVEN_LOW_ONLY) {
                if constexpr (T::kIsPrefill && T::kArch == 89 &&
                              !T::kHasExtraKTile) {
                    hs64_copy_d512_low_bundle_pass<1, T>(
                        cp1, tKgK1, tKsK, store_base, tidx);
                } else {
                    hs64_copy_k_tiles_pass<0, 4, 1, T>(
                        cp1, tKgK1, tKsK, store_base, tidx);
                }
            } else if constexpr (T::kHasExtraKTile) {
                const uint32_t high_base = cast_smem_ptr_to_uint(
                    cute::raw_pointer_cast(even_high->data()));
                if constexpr (EVEN_HIGH_ONLY) {
                    hs64_copy_even_full_prefix_pass<4, 1, T>(
                        cp1, tKgK1, tKsK, tKgK1(_, _0{}, Int<4>{}), high_base, tidx);
                } else {
                    hs64_copy_even_full_prefix_pass<0, 1, T>(
                        cp1, tKgK1, tKsK, tKgK1(_, _0{}, Int<0>{}), high_base, tidx);
                }
            } else {
                auto g_cur = tKgK1(_, _0{}, Int<0>{});
                const uint32_t high_bank_mask = cast_smem_ptr_to_uint(
                    cute::raw_pointer_cast(even_high->data())) & 0x20000u;
                if constexpr (EVEN_HIGH_ONLY) {
                    hs64_copy_even_full_or_pass<4, 1, T>(
                        cp1, tKgK1, tKsK, tKgK1(_, _0{}, Int<4>{}),
                        high_bank_mask, tidx);
                } else {
                    hs64_copy_even_full_or_pass<0, 1, T>(
                        cp1, tKgK1, tKsK, g_cur, high_bank_mask, tidx);
                }
            }
        } else {
            if constexpr (T::kHasExtraKTile && LOCAL_COPY_GROUP && S == 4 && E == 9) {
                hs64_copy_high_bundle_pass<1, T>(cp1, tKgK1, tKsK, store_base, tidx);
            } else {
                hs64_copy_k_tiles_pass<S, E, 1, T>(cp1, tKgK1, tKsK, store_base, tidx);
            }
            if constexpr (T::kHasExtraKTile && LOCAL_COPY_GROUP && S == 0 && !ODD_LOW_ONLY) {
                hs64_copy_k_tiles_pass<8, 9, 1, T>(cp1, tKgK1, tKsK, store_base, tidx);
            }
        }
    }
    }
    // One completion after both copy waves. WG-local K1-high/K0-low use
    // the async group; cross-WG publications retain their shared mbarrier.
    if constexpr (LOCAL_COPY_GROUP) {
        static_assert(!ODD_LOW_ONLY || ((T::kHasExtraKTile || T::kQuantizedCache) && S == 0 && E == 4));
        static_assert((S == 0 && E == T::kStage1KTiles) ||
                      (S == T::kStage1KTiles &&
                       (E == T::kNumKTiles || (T::kHasExtraKTile && E == 8))));
        FLASH_MLA_PIPE_COMMIT();
    } else {
        cutlass::arch::cpasync_barrier_arrive_noinc(barriers_K);
    }

    if constexpr (DO_PREFETCH) {
        if (next_block_idx < end_block_idx) {
            int next_eff_block;
            const int *next_idx_base;
            if constexpr (PREFETCH_USE_EXTRA) {
                next_eff_block = next_block_idx - ori_block_max;
                next_idx_base = hs64_query_indices<true>(params) + static_cast<int64_t>(batch_idx) * params.extra_indices_batch_stride + next_eff_block * kBlockN;
            } else {
                next_eff_block = next_block_idx;
                next_idx_base = hs64_query_indices<false>(params) + static_cast<int64_t>(batch_idx) * params.indices_batch_stride + next_eff_block * kBlockN;
            }
            // Interleave copy-wave 0/1 token owners within each 8-lane pair.
            const int lane = tidx & 31;
            const int warp = tidx >> 5;
            const int pair = lane >> 3;
            const int pass = (lane >> 2) & 1;
            const int meta_token = warp * 4 + pair + pass * 32;
            if constexpr (T::kGuardIndices) {
                // Scheduler padding must not extend the physical index read.
                const int index_count = PREFETCH_USE_EXTRA ? params.extra_topk : params.topk;
                pre_token_idx[0] = next_eff_block * kBlockN + meta_token < index_count
                    ? __ldg(next_idx_base + meta_token) : -1;
            } else {
                pre_token_idx[0] = __ldg(next_idx_base + meta_token);
            }
        } else if constexpr (T::kGuardIndices) {
            // Address lookahead may cross main/extra after this partition ends.
            // It must not reinterpret the previous cache's stale token index.
            pre_token_idx[0] = -1;
        }
    }
}

// Preserve the next-index prefetch at the high-K readiness point.
// The actual even-K copy and completion are owned by WG0.
template <bool PREFETCH_USE_EXTRA, typename T>
__forceinline__ __device__ void hs64_prefetch_next_indices(
    const Flash_fwd_mla_params &params,
    int batch_idx, int tidx, int ori_block_max,
    int *pre_token_idx, int next_block_idx, int end_block_idx)
{
    constexpr int kBlockN = T::kBlockN;
    if (next_block_idx < end_block_idx) {
        int next_eff_block;
        const int *next_idx_base;
        if constexpr (PREFETCH_USE_EXTRA) {
            next_eff_block = next_block_idx - ori_block_max;
            next_idx_base = hs64_query_indices<true>(params) +
                static_cast<int64_t>(batch_idx) *
                    params.extra_indices_batch_stride +
                next_eff_block * kBlockN;
        } else {
            next_eff_block = next_block_idx;
            next_idx_base = hs64_query_indices<false>(params) +
                static_cast<int64_t>(batch_idx) *
                    params.indices_batch_stride +
                next_eff_block * kBlockN;
        }
        const int lane = tidx & 31;
        const int warp = tidx >> 5;
        const int pair = lane >> 3;
        const int pass = (lane >> 2) & 1;
        const int meta_token = warp * 4 + pair + pass * 32;
        if constexpr (T::kGuardIndices) {
            const int index_count = PREFETCH_USE_EXTRA ? params.extra_topk : params.topk;
            pre_token_idx[0] = next_eff_block * kBlockN + meta_token < index_count
                ? __ldg(next_idx_base + meta_token) : -1;
        } else {
            pre_token_idx[0] = __ldg(next_idx_base + meta_token);
        }
    } else if constexpr (T::kGuardIndices) {
        pre_token_idx[0] = -1;
    }
}

template<int S, int E, bool ALLOW_EXTRA, typename T,
         bool DO_PREFETCH = true, bool LOCAL_COPY_GROUP = false,
         typename TensorSK, typename TensorVI>
__forceinline__ __device__ void load_K_tiles_bf16(
    const Flash_fwd_mla_params &params,
    TensorSK &sK_buf,
    int batch_idx,
    int block_idx_kv,
    int seqlen_k,
    __mbarrier_t *barriers_K,
    int tidx,
    int ori_block_max,
    TensorVI &smem_valid_indices,
    int vi_buf,
    int *pre_token_idx,
    int next_block_idx,
    int end_block_idx,
    int extra_seqlen_k
) {
    typename T::InputT* token_ptr[T::kGmemPasses];
    bool is_valid[T::kGmemPasses];
    if constexpr (ALLOW_EXTRA) {
        // Dynamic wrapper for the general image: compute the current cache
        // address and select the next metadata prefetch cache.
        bool use_extra =
            (ori_block_max >= 0) && (block_idx_kv >= ori_block_max);
        bool prefetch_use_extra =
            (ori_block_max >= 0) && (next_block_idx >= ori_block_max);
        compute_K_addr_bf16_dynamic<S, T>(
            params, batch_idx, block_idx_kv, seqlen_k, tidx,
            ori_block_max, smem_valid_indices, vi_buf, pre_token_idx,
            extra_seqlen_k, token_ptr, is_valid, use_extra);

        if (prefetch_use_extra) {
            issue_K_load_bf16<S, E, true, T, DO_PREFETCH, LOCAL_COPY_GROUP>(
                params, sK_buf, batch_idx, block_idx_kv, seqlen_k,
                barriers_K, tidx, ori_block_max, token_ptr, is_valid,
                pre_token_idx, next_block_idx, end_block_idx,
                extra_seqlen_k);
        } else {
            issue_K_load_bf16<S, E, false, T, DO_PREFETCH, LOCAL_COPY_GROUP>(
                params, sK_buf, batch_idx, block_idx_kv, seqlen_k,
                barriers_K, tidx, ori_block_max, token_ptr, is_valid,
                pre_token_idx, next_block_idx, end_block_idx,
                extra_seqlen_k);
        }
    } else {
        compute_K_addr_bf16<S, false, T>(
            params, batch_idx, block_idx_kv, seqlen_k, tidx,
            ori_block_max, smem_valid_indices, vi_buf, pre_token_idx,
            extra_seqlen_k, token_ptr, is_valid);
        issue_K_load_bf16<S, E, false, T, DO_PREFETCH, LOCAL_COPY_GROUP>(
            params, sK_buf, batch_idx, block_idx_kv, seqlen_k, barriers_K,
            tidx, ori_block_max, token_ptr, is_valid, pre_token_idx,
            next_block_idx, end_block_idx, extra_seqlen_k);
    }
}

// High and low prologue tiles share token addresses and retain split completion signals.
template<bool kLowLocal, typename T, typename TensorSK, typename TensorVI>
__forceinline__ __device__ void hs64_load_packed_fp8_prolog(
    const Flash_fwd_mla_params &params, TensorSK &sK_buf, int batch_idx,
    int block_idx_kv, int seqlen_k, __mbarrier_t *barrier_low, int tidx,
    int ori_block_max, TensorVI &smem_valid_indices, int vi_buf,
    int *pre_token_idx, int next_block_idx, int end_block_idx, int extra_seqlen_k) {
    static_assert(T::kArch == 89 && !T::kExtraFP4 && !T::kHasExtraKTile &&
                  T::kGmemPasses == 2 && T::kGmemThrPerTok == 8 &&
                  ((T::kV41FP8 && kPackedMain<T> != 0) || kV40CompleteQueries<T>));
    typename T::InputT* token_ptr[T::kGmemPasses];
    bool is_valid[T::kGmemPasses];
    if constexpr (kV40FixedMain128<T>) {
        compute_K_addr_bf16<0, false, T>(
            params, batch_idx, block_idx_kv, seqlen_k, tidx, ori_block_max,
            smem_valid_indices, vi_buf, pre_token_idx, extra_seqlen_k, token_ptr, is_valid);
    } else {
        compute_K_addr_bf16_dynamic<0, T>(
            params, batch_idx, block_idx_kv, seqlen_k, tidx, ori_block_max,
            smem_valid_indices, vi_buf, pre_token_idx, extra_seqlen_k, token_ptr, is_valid,
            ori_block_max >= 0 && block_idx_kv >= ori_block_max);
    }
    const int pass = (tidx & 4) ? 1 : 0;
    const int wide_lane = tidx & 3;
    const uint8_t *row = reinterpret_cast<const uint8_t*>(token_ptr[pass]) - (tidx & 7) * 8;
    if constexpr (T::kV40FP8) {
        const bool use_extra = !kV40FixedMain128<T> && ori_block_max >= 0 && block_idx_kv >= ori_block_max;
        const int page_size = use_extra ? params.extra_page_block_size : params.page_block_size;
        const size_t stride = static_cast<size_t>(
            use_extra ? params.extra_k_batch_stride : params.k_batch_stride);
        const auto *base = reinterpret_cast<const uint8_t*>(
            use_extra ? params.extra_k_ptr : params.k_ptr);
        const int token = (tidx >> 3) + pass * T::kGmemTokPerPass;
        const bool valid = is_valid[pass];
        const uint8_t *scales = base;
        if (valid) {
            if constexpr (kV40FixedMain128<T>) {
                scales = hs64_v40_main128_scales(base, pre_token_idx[0]);
            } else {
                const int index = pre_token_idx[0];
                const int page = index >> __builtin_ctz(page_size);
                const int offset = index & (page_size - 1);
                scales = base + static_cast<size_t>(page) * stride +
                    static_cast<size_t>(page_size) * T::kBytesPerToken +
                    static_cast<size_t>(offset) * 8;
            }
        }
        hs64_store_v40_fp8_preloaded<0, 8, false, false, false, T>(
            sK_buf, static_cast<TensorSK*>(nullptr), token, wide_lane, row, scales, valid);
    } else {
        hs64_store_v41_fp8_preloaded<0, 8, false, T>(
            sK_buf, static_cast<TensorSK*>(nullptr), (tidx >> 3) + pass * T::kGmemTokPerPass,
            wide_lane * 2, row + wide_lane * 16, row + 512, is_valid[pass]);
    }
    FLASH_MLA_PIPE_COMMIT();
    if constexpr (kLowLocal) {
        FLASH_MLA_PIPE_COMMIT();
    } else {
        cutlass::arch::cpasync_barrier_arrive_noinc(barrier_low);
    }
    if constexpr (!kV40FixedMain128<T>) {
        if (ori_block_max >= 0 && next_block_idx >= ori_block_max) {
            hs64_prefetch_next_indices<true, T>(params, batch_idx, tidx, ori_block_max,
                pre_token_idx, next_block_idx, end_block_idx);
        } else {
            hs64_prefetch_next_indices<false, T>(params, batch_idx, tidx, ori_block_max,
                pre_token_idx, next_block_idx, end_block_idx);
        }
    }
}

template <
    typename T,
    typename Tensor0>
__forceinline__ __device__ void launch_q_copy(
    const Flash_fwd_mla_params &params,
    int batch_idx,
    int m_block_idx,
    int k_head_idx,
    Tensor0 &sQ,
    const int tidx,
    const int warp_idx,
    __mbarrier_t* barrier_Q
) {
    if constexpr (Hs64HasFusedHooks<T>::value) {
        T::template load_fused_q<T>(params, batch_idx, m_block_idx,
            k_head_idx, sQ, tidx, warp_idx, barrier_Q);
        return;
    }
    Tensor mQ = make_tensor(make_gmem_ptr(reinterpret_cast<typename T::InputT*>(params.q_ptr)
                                            + batch_idx * params.q_batch_stride),
                            make_shape(params.seqlen_q, params.h_h_k_ratio, params.d),
                            make_stride(params.q_row_stride, params.q_head_stride, _1{}));
    Tensor gQ = local_tile(make_mix_tensor_like(mQ(_, k_head_idx, _)), Shape<Int<T::kBlockM>, Int<T::kHeadDim>>{},
                            make_coord(m_block_idx, 0));  // (kBlockM, kHeadDim)
    typename T::GmemTiledCopyQ gmem_tiled_copy_Q;
    auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);

    Tensor tQgQ = gmem_thr_copy_Q.partition_S(gQ);

    if constexpr (T::kArch == 80) {
        gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, params.seqlen_q, params.q_row_stride,
                                       T::kBlockM, T::kBlockKSmem, 0};
    } else {
        gmem_tiled_copy_Q.desc_.init(nullptr, params.seqlen_q, params.d, params.q_row_stride);
    }
    Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);

    if constexpr (T::kUsePairedCubes) {
        if (warp_idx < T::kBlockM / T::kQRowsPerLoad) {
            CUTLASS_PRAGMA_UNROLL
            for (int tile = 0; tile < T::kNumKTiles; ++tile) {
                auto dst = tQsQ(_, warp_idx, tile);
                if (tile < 8) {
                    dst.data() = tQsQ.data() + (tile & ~1) * T::kBlockM * 64
                        + ((warp_idx << 1) + (tile & 1)) * T::kQRowsPerLoad * 64;
                }
                cute::copy(gmem_tiled_copy_Q, tQgQ(_, warp_idx, tile), dst);
            }
            cutlass::arch::cpasync_barrier_arrive_noinc(barrier_Q);
        }
    } else if (warp_idx == 0) {
        cute::copy(gmem_tiled_copy_Q, tQgQ, tQsQ);
        cutlass::arch::cpasync_barrier_arrive_noinc(barrier_Q);
    }
}

template <
    typename T,
    bool IS_R,
    typename Engine0, typename Layout0>
__forceinline__ __device__ auto get_half_V(
    Tensor<Engine0, Layout0> &sV_direct)
{
    // Use SmemLayoutVtDirect (swizzled composition) to read V transposed
    // from the independent V buffer. This produces a ComposedLayout that
    // make_mix_tensor_like can handle (rank 2, rank0=1, rank1=1).
    Tensor sVt = make_tensor(sV_direct.data(), (typename T::SmemLayoutVtDirect){});
    return flat_divide(sVt, Shape<Int<T::kHeadDimV / 2>, Int<T::kBlockN>>{})(_, _, Int<(int)IS_R>{}, _0{});
}

// The sQ tensor starts at SharedMemoryPlan byte zero (checked below).
// Preserve D576's raw-Q bank; D512 uses its separately allocated CUBE bank.
template <typename T, typename Engine, typename Layout>
__forceinline__ __device__ auto hs64_even_high_scratch(
    Tensor<Engine, Layout> &sQ)
{
    if constexpr (T::kHasExtraKTile) {
        return local_tile(sQ, Shape<Int<T::kBlockM>, _64>{},
                          Coord<_0, Int<4>>{}).data();
    } else {
        using Plan = typename T::SharedMemoryPlan;
        static_assert(offsetof(Plan, smem_sQ) == 0);
        static_assert(offsetof(Plan, smem_even_high) == 229376);
        static_assert(sizeof(Plan) == 262144);
        return sQ.data() + offsetof(Plan, smem_even_high) / sizeof(typename T::InputT);
    }
}

template <
    typename T,
    bool IS_BLK0_LAST,
    bool IS_BLK1_LAST,
    bool NEXT_EXTRA,
    typename Engine1, typename Layout1,
    typename Engine3, typename Layout3,
    typename Engine4, typename Layout4,
    typename Engine5, typename Layout5,
    typename Engine6, typename Layout6,
    typename Engine7, typename Layout7,
    typename Engine8, typename Layout8,
    typename Engine9, typename Layout9,
    typename Engine10, typename Layout10,
    typename Engine11, typename Layout11,
    typename Engine12, typename Layout12,
    typename Engine13, typename Layout13,
    typename EngineQ6, typename LayoutQ6,
    typename EngineQ4, typename LayoutQ4,
    typename EngineQ5, typename LayoutQ5,
    typename EngineQMid6, typename LayoutQMid6,
    typename EngineQlow0, typename LayoutQlow0,
    typename EngineVI, typename LayoutVI
>
__forceinline__ __device__ void wg0_subroutine(
    Tensor<Engine1, Layout1> &sQ,
    Tensor<Engine3, Layout3> &cur_sK0,
    Tensor<Engine4, Layout4> &cur_sK1,
    Tensor<Engine5, Layout5> &nxt_sK0,
    Tensor<Engine6, Layout6> &sP0,
    Tensor<Engine7, Layout7> &sP1,
    Tensor<Engine8, Layout8> &sM,
    Tensor<Engine9, Layout9> &sScale0,
    Tensor<Engine10, Layout10> &sScale1,
    Tensor<Engine11, Layout11> &rQ8,
    Tensor<EngineQ6, LayoutQ6> &rQ6,
    Tensor<EngineQ4, LayoutQ4> &rQ4,
    Tensor<EngineQ5, LayoutQ5> &rQ5,
    Tensor<EngineQMid6, LayoutQMid6> &rQmid6,
    Tensor<EngineQlow0, LayoutQlow0> &rQlow0,
    Tensor<Engine12, Layout12> &rP0,
    Tensor<Engine13, Layout13> &rO0,
    float rL[2],
    __mbarrier_t barriers_K0[9],
    __mbarrier_t barriers_K1[9],
    Hs64MbarPhase<T> &cur_phase_K0,
    uint32_t &even_high_in_scratch,
    const Flash_fwd_mla_params &params,
    float2 fused_q_norm,
    int seqlen_k,
    int block_idx,
    int end_block_idx,
    int idx_in_warpgroup,
    int wg_idx,
    int batch_idx,
    int ori_block_max,
    Tensor<EngineVI, LayoutVI> &smem_valid_indices,
    // Pre-fetch pipeline: token index for current block (in/out)
    int *pre_token_idx,
    int *pre_token_idx_b,
    int extra_seqlen_k,
    typename T::InputT* (&precomp_ptr0)[T::kGmemPasses],
    typename T::InputT* (&precomp_ptr1)[T::kGmemPasses],
    bool (&precomp_valid0)[T::kGmemPasses],
    bool (&precomp_valid1)[T::kGmemPasses],
    float* smem_cross_n_reduction
) {
    constexpr bool kEarlyNextK0Addr =
        T::kIsPrefill && T::kArch == 89;
    constexpr bool kSplitEvenHighCopy =
        T::kIsPrefill && T::kArch == 89 && T::kIsCrossCut &&
        T::kHasExtraKTile;
    constexpr bool kD512K0LowFirst =
        T::kIsPrefill && T::kArch == 89 && T::kIsCrossCut &&
        !T::kHasExtraKTile;
    constexpr bool kAltLow = kD512K0LowFirst && T::kParkQ5Fragment;
    constexpr bool kV32PackedEven = kHs64V32PackedEven<T>;
    static_assert(!kV32PackedEven || !NEXT_EXTRA);
    // Continuous rows need no page arithmetic. Keep their next index load
    // out of the live range of the high-bank conversion, as for padded P64.
    constexpr bool kV32LatePrefetch = kV32PackedEven &&
        (!Hs64HasFusedHooks<T>::value || kHs64V32PaddedPageShift<T> == 6);
    constexpr bool kFp8EvenPipeline = kV32PackedEven ||
        ((T::kV41FP8 || kV40PackedStaging<T>) && !T::kExtraFP4 && !T::kHasExtraKTile);
    int start_token_idx = block_idx * T::kBlockN;
    int nxt_block0 = block_idx+2;
    int nxt_block1 = block_idx+3;

    // Derive V directly from K buffers. cur_sK0 holds even block (local),
    // cur_sK1 holds odd block (remote). V = first 512 dims of each K buffer.
    // Cross-WG smem_valid_indices: 4 bufs, WG0 uses 0/1, WG1 uses 2/3 (alternating)
    int vi_softmax_wg0 = (block_idx / 2) % 2;       // 0 or 1
    auto raw_q4 = local_tile(
        sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, Int<4>>{});
    auto current_low_base = kAltLow && even_high_in_scratch
        ? raw_q4.data() : cur_sK0.data();
    auto next_low_base = kAltLow && !even_high_in_scratch
        ? raw_q4.data() : cur_sK0.data();
    Tensor next_sK0_low = make_tensor(
        next_low_base, (typename T::SmemLayoutVDirect){});
    auto sV_local = make_tensor(current_low_base, (typename T::SmemLayoutVDirect){});
    Tensor sV0L = get_half_V<T, 0>(sV_local);
    auto sV_remote = make_tensor(cur_sK1.data(), (typename T::SmemLayoutVDirect){});
    Tensor sV1L = get_half_V<T, 0>(sV_remote);

    auto issue_next_even_high = [&](int future_block) {
        if constexpr (kSplitEvenHighCopy && !IS_BLK0_LAST && !IS_BLK1_LAST) {
            auto scratch_base = hs64_even_high_scratch<T>(sQ);
            auto buf0_tile4 = local_tile(
                cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
            auto next_high_base = even_high_in_scratch
                ? buf0_tile4.data() : scratch_base;
            Tensor next_sK0_high4 = make_tensor(
                next_high_base, (typename T::SmemLayoutKHigh4){});
            issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T,
                             false, true, true, false, true>(
                params, cur_sK0, batch_idx, future_block, seqlen_k, &barriers_K0[0],
                idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
                pre_token_idx, future_block + 2, end_block_idx, extra_seqlen_k,
                &next_sK0_high4);
        }
    };
    // Calc P0 = softmax(P0) and signal sScale0Ready before K load
    // (WG1 is waiting for sScale0Ready — arriving earlier lets WG1 start sooner)
    // rPb must carry the TiledMma's own C-fragment layout: (8,1) gives 16
    // elements per thread, (4,2) only 8. Hard-coding the (8,1) shape leaves the
    // upper half uninitialized and mis-maps retile_S in save_rP*_to_sP.
    Tensor rPb = make_tensor<typename T::InputT>(
        partition_fragment_C(typename T::TiledMma{}, Shape<Int<T::BLOCK_SIZE_M>, Int<T::kBlockN>>{}).layout());
    if constexpr (Hs64HasFusedHooks<T>::value) {
        T::template scale_fused_scores<T>(rP0, idx_in_warpgroup, fused_q_norm);
    }
    Wg0SoftmaxSums wg0_softmax_sums;
    if constexpr (T::kHasExtraKTile) {
        wg0_softmax_sums = wg0_bunch_0_uniform_geometry<T, IS_BLK0_LAST || IS_BLK1_LAST>(
            rPb, rP0, rO0, sScale0, sM, rL, params.scale_softmax_log2,
            start_token_idx, idx_in_warpgroup, wg_idx,
            smem_valid_indices, vi_softmax_wg0, smem_cross_n_reduction);
    } else {
        wg0_softmax_sums = wg0_bunch_0<T, IS_BLK0_LAST || IS_BLK1_LAST>(rPb, rP0, rO0, sScale0, sM, rL, params.scale_softmax_log2, start_token_idx, idx_in_warpgroup, smem_valid_indices, vi_softmax_wg0, smem_cross_n_reduction);
    }


    auto nxt_sK1 = cur_sK1;
    Wg0ScaleFactors early_scale_factors;
    // Use the exact-ID NamedBarrier overload: cross-cut exchanges use IDs 7..14
    // and must not collide with the user overload's reserved-ID offset.
    // IDs 1..4 are reserved for these CTA-wide rendezvous.
    // M128 keeps the non-blocking producer arrival.
    if constexpr (T::kIsCrossCut) {
        hs64_shared_exchange_sync<T>(1, T::NUM_THREADS);  // sScale0Ready
    } else {
        cutlass::arch::NamedBarrier::arrive(
            T::NUM_THREADS, static_cast<cutlass::arch::ReservedNamedBarriers>(1));
    }

    // For M64, the CTA-wide bar.sync publishes sScale0/sM to WG1.

    if constexpr (kSplitEvenHighCopy && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        // Initial QK still reads raw Q4..Q7 in WG1. Keep the original CTA
        // retirement boundary for that first high-bank overwrite.
        if (block_idx == 0) issue_next_even_high(nxt_block0);
    }

    if constexpr (kAltLow && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        // Bar1 releases both WGs' previous-even remote-V readers before
        // this inactive low bank is overwritten. The first raw-Q5 readers
        // were already retired by the prologue's CTA bar3.
        issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T,
                         false, true, true, false, false, true>(
            params, next_sK0_low, batch_idx, nxt_block0, seqlen_k,
            &barriers_K0[0], idx_in_warpgroup, ori_block_max,
            precomp_ptr0, precomp_valid0, pre_token_idx,
            nxt_block0 + 2, end_block_idx, extra_seqlen_k);
    }

    // Issue rO0 += rPb @ sV0L
    wg0_scale0_rO0<T>(
        rO0, sScale0, idx_in_warpgroup, &wg0_softmax_sums, rL);

    if constexpr (T::kIsCrossCut) {
        // (4,2) layout: each N-warp only has 16/32 P columns, localP broken.
        // Save rPb to sP0 temporarily, per-WG barrier, then remoteP from SMEM.
        save_rP0_to_sP<T>(rPb, sP0, idx_in_warpgroup);
        { int _cbar = 6 + (int)(threadIdx.x >> 8); hs64_shared_exchange_sync<T>(_cbar, 256); }
        if constexpr (T::kV41FP8 && T::kExtraFP4 && T::kUseEvenHighBank &&
                      !IS_BLK0_LAST && !IS_BLK1_LAST) {
            if (ori_block_max >= 0 && nxt_block0 >= ori_block_max) {
                auto scratch_base = hs64_even_high_scratch<T>(sQ);
                auto buf0_tile4 = local_tile(
                    cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
                auto next_high_base = even_high_in_scratch ? buf0_tile4.data() : scratch_base;
                hs64_stage_v41_fp4_even<T>(params,
                    reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(next_high_base)),
                    idx_in_warpgroup, precomp_ptr0, precomp_valid0, pre_token_idx);
            }
        } else if constexpr (kFp8EvenPipeline && T::kUseEvenHighBank &&
                             !IS_BLK0_LAST && !IS_BLK1_LAST) {
            const bool use_extra = ori_block_max >= 0 && nxt_block0 >= ori_block_max;
            auto scratch_base = hs64_even_high_scratch<T>(sQ);
            auto buf0_tile4 = local_tile(
                cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
            auto next_high_base = even_high_in_scratch ? buf0_tile4.data() : scratch_base;
            hs64_stage_v41_fp8_even<T>(params,
                reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(next_high_base)),
                hs64_even_fp8_scales<T>(sQ),
                idx_in_warpgroup, use_extra, precomp_ptr0, precomp_valid0, pre_token_idx);
        }
        warpgroup_cooperative_pv_gemm_remoteP<T>(
            sP0, sV0L, rO0, idx_in_warpgroup, wg_idx, Hs64NoPvPrimedWork{},
            hs64_narrow_main_tail<T>(block_idx, ori_block_max, seqlen_k));
    } else {
        warpgroup_cooperative_pv_gemm_localP<T>(rPb, sV0L, rO0, idx_in_warpgroup, wg_idx);
    }

    // sScale1Ready also signals sP1 is ready (WG1 saves sP1 before arriving)
    { hs64_shared_exchange_sync<T>(2, T::NUM_THREADS); }  // sScale1Ready

    if constexpr (!IS_BLK0_LAST && T::kUsePv2x4) {
        scale_rO_pv_one<T>(
            rO0, sScale1, idx_in_warpgroup, &early_scale_factors);
    }

    auto p_store_addresses = [&]() {
        if constexpr (T::kIsPrefill && T::kHasExtraKTile) {
            return hs64_prepare_p_store<T>(sP0, idx_in_warpgroup);
        } else {
            return cute::array<uint32_t, 1>{};
        }
    }();

    Wg0ScaleFactors wg0_scale_factors;
    if constexpr (kHs64EarlyPHandshake<T>) {
        // WG1 consumes new P0 only after the unchanged bar3 rendezvous.
        // Publishing P0 here ends the old score/BF16 fragment live ranges
        // before the register-intensive quantized KV conversion.
        wg0_scale_factors = wg0_scale_rP0<T>(
            sScale1, rP0, rPb, idx_in_warpgroup,
            T::kUsePv2x4 && !IS_BLK0_LAST ? &early_scale_factors : nullptr);
        save_rP0_to_sP<T>(rPb, sP0, idx_in_warpgroup);
        // WG1 drains all shared scale reads before bar2. Publish P0 without
        // waiting for its local PV, so its remote PV can overlap even-K finish.
        // TSM ordering is explicit; this arrival does not release a KV bank.
        __ppu_barrier_arrive(3, T::NUM_THREADS, 15u);
    }

    if constexpr (T::kV40FP8 && !kV40PackedStaging<T> && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        // Retain this block's scale indices until even-high is supplied after remote PV.
        issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T,
                         false, true, true, false, false, true>(
            params, cur_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[0],
            idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
            pre_token_idx, nxt_block0 + 2, end_block_idx, extra_seqlen_k);
    } else if constexpr (kFp8EvenPipeline && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        static_assert(T::kUseEvenHighBank && (!T::kHasExtraKTile || kV32PackedEven));
        // Local PV has released even-low. Expand this half while WG1
        // supplies odd-high; keep high expansion after remote PV/bar4.
        auto scratch_base = hs64_even_high_scratch<T>(sQ);
        auto buf0_tile4 = local_tile(
            cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
        auto next_high_base = even_high_in_scratch ? buf0_tile4.data() : scratch_base;
        Tensor next_sK0_high4 = make_tensor(next_high_base, (typename T::SmemLayoutKHigh4){});
        hs64_finish_v41_fp8_even_low<T>(
            reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(next_high_base)),
            hs64_even_fp8_scales<T>(sQ),
            cur_sK0, next_sK0_high4, idx_in_warpgroup, precomp_valid0);
    }

    // [2-buffer] Reload tiles 0-3 only after localP consumes
    // sV0L=cur_sK0 and sScale1Ready releases the buffer.
    if constexpr (kSplitEvenHighCopy && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        // Low V reuses cur_sK0, so keep its existing reader-release point.
        // This second async group still completes at the existing wait.
        issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T,
                         true, true, true, false, false, true>(
            params, cur_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[0],
            idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
            pre_token_idx, nxt_block0 + 2, end_block_idx, extra_seqlen_k);
    }
    if constexpr (kV32PackedEven && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        if constexpr (!kV32LatePrefetch) {
            hs64_prefetch_next_indices<NEXT_EXTRA, T>(params, batch_idx,
                idx_in_warpgroup, ori_block_max, pre_token_idx, nxt_block0 + 2, end_block_idx);
        }
    } else if constexpr (!kSplitEvenHighCopy && (!T::kQuantizedCache || T::kExtraFP4) &&
                         !IS_BLK0_LAST && !IS_BLK1_LAST) {


        if constexpr (T::kUseEvenHighBank) {
            // Local PV has released K0-low. The quantized even block was
            // staged in the inactive high bank; publish both BF16 halves here.
            auto scratch_base = hs64_even_high_scratch<T>(sQ);
            auto buf0_tile4 = local_tile(
                cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
            auto next_high_base = even_high_in_scratch
                ? buf0_tile4.data() : scratch_base;
            Tensor next_sK0_high4 = make_tensor(
                next_high_base, (typename T::SmemLayoutKHigh4){});
            if constexpr (T::kV41FP8 && T::kExtraFP4) {
                if (ori_block_max >= 0 && nxt_block0 >= ori_block_max) {
                    hs64_finish_v41_fp4_even<T>(
                        reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(next_high_base)),
                        cur_sK0, next_sK0_high4, idx_in_warpgroup, precomp_valid0);
                    hs64_prefetch_next_indices<NEXT_EXTRA, T>(params, batch_idx,
                        idx_in_warpgroup, ori_block_max, pre_token_idx,
                        nxt_block0 + 2, end_block_idx);
                } else {
                    issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T, true, true, true>(
                        params, cur_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[0],
                        idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
                        pre_token_idx, nxt_block0 + 2, end_block_idx, extra_seqlen_k,
                        &next_sK0_high4);
                }
            } else if constexpr (kD512K0LowFirst) {
                // Publish the low and high copy groups separately. Both are
                // drained by the existing wait(0) before the WG0 bar6/QK.
                if constexpr (!kAltLow) {
                    issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T,
                                     false, true, true, false, false, true>(
                        params, cur_sK0, batch_idx, nxt_block0, seqlen_k,
                        &barriers_K0[0], idx_in_warpgroup, ori_block_max,
                        precomp_ptr0, precomp_valid0, pre_token_idx,
                        nxt_block0 + 2, end_block_idx, extra_seqlen_k,
                        &next_sK0_high4);
                }
                issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T,
                                 true, true, true, false, true>(
                    params, cur_sK0, batch_idx, nxt_block0, seqlen_k,
                    &barriers_K0[0], idx_in_warpgroup, ori_block_max,
                    precomp_ptr0, precomp_valid0, pre_token_idx,
                    nxt_block0 + 2, end_block_idx, extra_seqlen_k,
                    &next_sK0_high4);

            } else {
                issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T, true, true, true>(
                    params, cur_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[0],
                    idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
                    pre_token_idx, nxt_block0 + 2, end_block_idx, extra_seqlen_k,
                    &next_sK0_high4);
            }
        } else {
            issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T, true, true>(
                params, cur_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[0],
                idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
                pre_token_idx, nxt_block0 + 2, end_block_idx, extra_seqlen_k);
        }
    }

    // For M64, bar.sync(2) publishes WG1's sScale1/sM update to WG0.

    if constexpr (!kHs64EarlyPHandshake<T>) {
        wg0_scale_factors = wg0_scale_rP0<T>(
            sScale1, rP0, rPb, idx_in_warpgroup,
            T::kUsePv2x4 && !IS_BLK0_LAST ? &early_scale_factors : nullptr);
        if constexpr (T::kIsPrefill && T::kHasExtraKTile) {
            hs64_save_prepared_p<T>(rPb, p_store_addresses, idx_in_warpgroup);
        } else {
            save_rP0_to_sP<T>(rPb, sP0, idx_in_warpgroup);
        }
    }

    // Quantized P0 is published above; BF16 retains its upstream exchange.
    if constexpr (!kHs64EarlyPHandshake<T>) {
    // WG1 reads P0 after bar3; the next CTA bar1 retires that reader before
    // WG0 can overwrite P0 in the following iteration. On parked-Q5 Prefill,
    // WG1 also snapshots its peer scale0 before bar2, so WG0 need only publish.
    if constexpr (T::kIsCrossCut) {
        if constexpr (T::kParkQ5Fragment) {
            cutlass::arch::NamedBarrier::arrive(
                T::NUM_THREADS, static_cast<cutlass::arch::ReservedNamedBarriers>(3));
        } else {
            hs64_shared_exchange_sync<T>(3, T::NUM_THREADS);  // sP0Ready
        }
    } else {
        cutlass::arch::NamedBarrier::arrive(
            T::NUM_THREADS, static_cast<cutlass::arch::ReservedNamedBarriers>(3));  // M128 non-blocking producer
    }

    }

    // bar(3) proves WG1 has finished reading buf1[256, 512). Reuse WG0's
    // existing odd-block row base to issue that half before bar(5).
    if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST
                  && (!T::kIsCrossCut || !T::kUseQkWeave)
    ) {
        constexpr int kNumTiles = T::kNumKTiles;
        issue_K_load_bf16<T::kStage1KTiles, kNumTiles, NEXT_EXTRA, T, false>(
            params, nxt_sK1, batch_idx, nxt_block1, seqlen_k, &barriers_K1[1],
            idx_in_warpgroup, ori_block_max, precomp_ptr1, precomp_valid1,
            pre_token_idx_b, nxt_block1 + 2, end_block_idx, extra_seqlen_k);
    }

    // Fill WG0's existing bar(5) wait window with register rescaling, while
    // keeping remote PV after the blocking rendezvous to preserve WG staggering.
    if constexpr (!IS_BLK0_LAST) {
        if constexpr (T::kUsePv2x4) {
            rL[0] *= wg0_scale_factors.row0;
            rL[1] *= wg0_scale_factors.row1;
        } else {
            wg0_rescale_rO0_with_factors<T>(rO0, wg0_scale_factors, rL);
        }
    }

    // [2-buffer] buffer-free barrier (mirrors ref rO1sP0sV0RIssued).
    if constexpr (!T::kIsCrossCut || !T::kUseQkWeave || T::kKeepQkWeaveBar5) {
        cutlass::arch::NamedBarrier::sync(
            T::NUM_THREADS, static_cast<cutlass::arch::ReservedNamedBarriers>(5));
    }

    // sP1 ready via sScale1Ready. remote PV can proceed after sP0Ready sync.
    if constexpr (!IS_BLK0_LAST) {
        warpgroup_cooperative_pv_gemm_remoteP<T>(sP1, sV1L, rO0, idx_in_warpgroup, wg_idx);
        if constexpr (kHs64LocalOddLow<T> && !IS_BLK1_LAST) {

            // Publish old buf1-low reader completion, not K0 copy completion.
            // WG1 waits for all 256 readers before overwriting this low half.
            __ppu_barrier_arrive(4, T::NUM_THREADS, 15u);
        }
        if constexpr (T::kIsCrossCut && (!T::kQuantizedCache || T::kExtraFP4) && !kV32PackedEven) {
            // The following low-half reload writes the same buf1 image that
            // remote PV just read. Drain all WG0 readers before any warp starts
            // the asynchronous overwrite. The same rendezvous publishes the
            // earlier K0-low copy to every WG0 QK reader, without a new barrier.
            // For SM89 Prefill, the current K0 copy and softmax have
            // finished using this address and validity slot. Preparing the
            // next address here overlaps useful work with K completion.
            if constexpr (kEarlyNextK0Addr && !IS_BLK0_LAST && !IS_BLK1_LAST) {
                int next_nxt_block0 = block_idx + 4;
                compute_K_addr_bf16<0, NEXT_EXTRA, T, false>(
                    params, batch_idx, next_nxt_block0, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices,
                    vi_softmax_wg0, pre_token_idx, extra_seqlen_k,
                    precomp_ptr0, precomp_valid0);
            }
            if constexpr (!IS_BLK1_LAST) {
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
            }
            cutlass::arch::NamedBarrier::sync(
                256, static_cast<cutlass::arch::ReservedNamedBarriers>(6));
        }
    }

    if constexpr ((T::kQuantizedCache || kV32PackedEven) && !T::kExtraFP4) {
        // Publish the old odd-low reader release before expensive even
        // expansion. WG1 can now supply odd-low while WG0 expands even KV.
        // Current remote PV reads odd-low; both next-even banks are disjoint.
        // [2-buffer] Reload tiles 0-3 only after localP consumes
        // sV0L=cur_sK0 and sScale1Ready releases the buffer.
        if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST) {

            if constexpr (T::kUseEvenHighBank) {
                // Local PV has released K0-low. The quantized even block was
                // staged in the inactive high bank; publish both BF16 halves here.
                auto scratch_base = hs64_even_high_scratch<T>(sQ);
                auto buf0_tile4 = local_tile(
                    cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
                auto next_high_base = even_high_in_scratch
                    ? buf0_tile4.data() : scratch_base;
                Tensor next_sK0_high4 = make_tensor(
                    next_high_base, (typename T::SmemLayoutKHigh4){});
                if constexpr (T::kV40FP8 && !kV40PackedStaging<T>) {
                    issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T,
                                     true, true, true, false, true>(
                        params, cur_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[0],
                        idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
                        pre_token_idx, nxt_block0 + 2, end_block_idx, extra_seqlen_k,
                        &next_sK0_high4);
                } else if constexpr (kFp8EvenPipeline) {
                    if constexpr (kV32PackedEven) {
                        const int pass = (idx_in_warpgroup & 4) != 0;
                        const auto base = cast_smem_ptr_to_uint(cute::raw_pointer_cast(cur_sK0.data()));
                        if constexpr (kHs64V32SyncEvenK8<T>) {
                            static_assert(kV32LatePrefetch && kHs64V32PaddedPageShift<T> == 6);
                            uint4 rope[2]{};
                            if (precomp_valid0[pass]) {
                                const auto* row = reinterpret_cast<const uint8_t*>(precomp_ptr0[pass])
                                    - (idx_in_warpgroup & 7) * 16;
                                const int lane_bytes = (idx_in_warpgroup & 3) * 32;
                                rope[0] = __ldg(reinterpret_cast<const uint4*>(row + 528 + lane_bytes));
                                rope[1] = __ldg(reinterpret_cast<const uint4*>(row + 544 + lane_bytes));
                            }
                            hs64_store_v32_pair<8>(base, idx_in_warpgroup, rope[0], rope[1]);
                        } else {
                            hs64_issue_v32_late_even_k8_zfill<T>(base, idx_in_warpgroup, precomp_ptr0[pass],
                                precomp_valid0[pass], static_cast<const uint8_t*>(params.k_ptr));
                        }
                    }
                    hs64_finish_v41_fp8_even_high<T>(
                        reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(next_high_base)),
                        hs64_even_fp8_scales<T>(sQ),
                        cur_sK0, next_sK0_high4, idx_in_warpgroup, precomp_valid0);
                    if constexpr (!kV32PackedEven || kV32LatePrefetch) {
                        hs64_prefetch_next_indices<NEXT_EXTRA, T>(params, batch_idx,
                            idx_in_warpgroup, ori_block_max, pre_token_idx,
                            nxt_block0 + 2, end_block_idx);
                    }
                } else {
                    issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T, true, true, true>(
                        params, cur_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[0],
                        idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
                        pre_token_idx, nxt_block0 + 2, end_block_idx, extra_seqlen_k,
                        &next_sK0_high4);
                }
            } else {
                issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T, true, true>(
                    params, cur_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[0],
                    idx_in_warpgroup, ori_block_max, precomp_ptr0, precomp_valid0,
                    pre_token_idx, nxt_block0 + 2, end_block_idx, extra_seqlen_k);
            }
        }

        if constexpr (T::kIsCrossCut && !IS_BLK0_LAST) {
            // Keep the original publication after all next-even writes.
            if constexpr (!IS_BLK1_LAST) {
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
            }
            cutlass::arch::NamedBarrier::sync(
                256, static_cast<cutlass::arch::ReservedNamedBarriers>(6));
        }
    }

    // Keep the original pre-QK reload for all non-target paths.
    if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST &&
                  (!T::kIsCrossCut || !T::kUseQkWeave)) {

        issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T>(params, nxt_sK1, batch_idx, nxt_block1, seqlen_k, &barriers_K1[0],
            idx_in_warpgroup, ori_block_max, precomp_ptr1, precomp_valid1,
            pre_token_idx_b, nxt_block1 + 2, end_block_idx, extra_seqlen_k);

    }

    // WG0 QK computes scores for next_block0 (always exists when !BLK0 && !BLK1)
    // Split-buf GEMM reads nxt_sK0 (tiles 0-3) + nxt_sK1 (tiles 4-8).
    if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST) {
        cute::clear(rP0);
        if constexpr (T::kIsCrossCut && T::kUseQkWeave) {
            if constexpr (!kHs64LocalOddLow<T>) {

                issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T>(params, nxt_sK1, batch_idx, nxt_block1, seqlen_k, &barriers_K1[0],
                    idx_in_warpgroup, ori_block_max, precomp_ptr1, precomp_valid1,
                    pre_token_idx_b, nxt_block1 + 2, end_block_idx, extra_seqlen_k);
            } else if constexpr (!T::kHasExtraKTile) {
                // Keep WG0's next odd-mask producer while WG1 owns the data copy.
                hs64_prefetch_next_indices<NEXT_EXTRA, T>(
                    params, batch_idx, idx_in_warpgroup, ori_block_max,
                    pre_token_idx_b, nxt_block1 + 2, end_block_idx);
            }
            // K0-low readiness was published by the preceding WG0 bar6.
            warpgroup_cooperative_qkt_gemm<T, 5>(
                sQ, next_sK0_low, next_sK0_low, rP0, rQ8, rQ6, rQ4, rQlow0,
                barriers_K0, cur_phase_K0, idx_in_warpgroup, []() {},
                hs64_narrow_main_tail<T>(nxt_block0, ori_block_max, seqlen_k));
        } else {
            warpgroup_cooperative_qkt_gemm<T, 0>(sQ, cur_sK0, cur_sK0, rP0, rQ8, rQ6, rQ4, rQlow0, barriers_K0, cur_phase_K0, idx_in_warpgroup);
        }
    }

    // After QK: precompute addr for NEXT iteration's K loads
    if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST) {

        if constexpr (!kEarlyNextK0Addr) {
            int next_nxt_block0 = block_idx + 4;
            compute_K_addr_bf16<0, NEXT_EXTRA, T, kV32PackedEven>(
                params, batch_idx, next_nxt_block0, seqlen_k,
                idx_in_warpgroup, ori_block_max, smem_valid_indices, vi_softmax_wg0,
                pre_token_idx, extra_seqlen_k, precomp_ptr0, precomp_valid0);
        }
        if constexpr (!T::kHasExtraKTile && !T::kQuantizedCache) {

            int next_nxt_block1 = block_idx + 5;
            int next_vi_preload_wg1 = vi_softmax_wg0 + 2;
            compute_K_addr_bf16<0, NEXT_EXTRA, T>(
                params, batch_idx, next_nxt_block1, seqlen_k,
                idx_in_warpgroup, ori_block_max, smem_valid_indices, next_vi_preload_wg1,
                pre_token_idx_b, extra_seqlen_k, precomp_ptr1, precomp_valid1);
        }

    }

    // Issue P0 = Q @ K0^T (next_block0 always exists)
    if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST) {
        if constexpr (T::kUseEvenHighBank) {
            auto scratch_base = hs64_even_high_scratch<T>(sQ);
            auto buf0_tile4 = local_tile(
                cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
            auto next_high_base = even_high_in_scratch
                ? buf0_tile4.data() : scratch_base;
            Tensor next_sK0_high4 = make_tensor(
                next_high_base, (typename T::SmemLayoutKHigh4){});
            // The earlier WG0 group wait/bar6 already completed this bank.
            auto wait_k0_high = []() {};
            if constexpr (T::kHasExtraKTile) {
                warpgroup_cooperative_qkt_gemm_high4_tail<T, true>(
                    sQ, next_sK0_high4, cur_sK0, rP0,
                    rQ4, rQ5, rQmid6, rQ6,
                    cur_phase_K0, idx_in_warpgroup, wait_k0_high);
            } else {
                warpgroup_cooperative_qkt_gemm_high4_tail<T, true>(
                    sQ, next_sK0_high4, cur_sK0, rP0,
                    rQ4, rQ5, rQ6, rQ8,
                    cur_phase_K0, idx_in_warpgroup, wait_k0_high,
                    hs64_narrow_main_tail<T>(nxt_block0, ori_block_max, seqlen_k));
            }
            even_high_in_scratch ^= 1u;
            if constexpr (kSplitEvenHighCopy) {
                if (block_idx + 4 < end_block_idx) {
                    // Current tail QK is complete; WG1 releases the old high
                    // bank independently. Preload the following pair here.
                    __ppu_barrier_sync(5, T::NUM_THREADS, 15u);
                    issue_next_even_high(block_idx + 4);
                }
            }
        } else {
            warpgroup_cooperative_qkt_gemm<T, 2>(
                sQ, cur_sK0, cur_sK0, rP0, rQ8, rQ6, rQ4, rQlow0,
                barriers_K0, cur_phase_K0, idx_in_warpgroup);
        }
    }

    // [BlockM=64] CTA-wide barrier at the K-block iteration boundary: wg0's
    // next-iteration PV-remote reads a buffer wg1 loaded in this iteration
    // (sV1L = cur_sK1) without a per-buffer mbarrier wait on barriers_K1.

    // [2-buffer] no rotation: buf0=even, buf1=odd fixed

}

template <
    typename T,
    bool IS_BLK0_LAST,
    bool IS_BLK1_LAST,
    bool NEXT_EXTRA,
    typename Engine1, typename Layout1,
    typename Engine3, typename Layout3,
    typename Engine4, typename Layout4,
    typename Engine5, typename Layout5,
    typename Engine6, typename Layout6,
    typename Engine7, typename Layout7,
    typename Engine8, typename Layout8,
    typename Engine9, typename Layout9,
    typename Engine10, typename Layout10,
    typename Engine11, typename Layout11,
    typename Engine12, typename Layout12,
    typename Engine13, typename Layout13,
    typename EngineQ6, typename LayoutQ6,
    typename EngineQ4, typename LayoutQ4,
    typename EngineQ5, typename LayoutQ5,
    typename EngineQMid6, typename LayoutQMid6,
    typename EngineQlow0, typename LayoutQlow0,
    typename EngineVI, typename LayoutVI
>
__forceinline__ __device__ void wg1_subroutine(
    Tensor<Engine1, Layout1> &sQ,
    Tensor<Engine3, Layout3> &cur_sK1,
    Tensor<Engine4, Layout4> &cur_sK0,
    Tensor<Engine5, Layout5> &nxt_sK1,
    Tensor<Engine6, Layout6> &sP0,
    Tensor<Engine7, Layout7> &sP1,
    Tensor<Engine8, Layout8> &sM,
    Tensor<Engine9, Layout9> &sScale0,
    Tensor<Engine10, Layout10> &sScale1,
    Tensor<Engine11, Layout11> &rQ8,
    Tensor<EngineQ6, LayoutQ6> &rQ6,
    Tensor<EngineQ4, LayoutQ4> &rQ4,
    Tensor<EngineQ5, LayoutQ5> &rQ5,
    Tensor<EngineQMid6, LayoutQMid6> &rQmid6,
    Tensor<EngineQlow0, LayoutQlow0> &rQlow0,
    Tensor<Engine12, Layout12> &rP1,
    Tensor<Engine13, Layout13> &rO1,
    float rL[2],
    __mbarrier_t barriers_K0[9],
    __mbarrier_t barriers_K1[9],
    Hs64MbarPhase<T> &cur_phase_K1,
    uint32_t &even_high_in_scratch,
    const Flash_fwd_mla_params &params,
    float2 fused_q_norm,
    int seqlen_k,
    int block_idx,
    int end_block_idx,
    int idx_in_warpgroup,
    int wg_idx,
    int batch_idx,
    int ori_block_max,
    Tensor<EngineVI, LayoutVI> &smem_valid_indices,
    // Pre-fetch pipeline: token index for current block (in/out)
    int *pre_token_idx,
    int *pre_token_idx_b,
    int extra_seqlen_k,
    typename T::InputT* (&precomp_ptr0)[T::kGmemPasses],
    typename T::InputT* (&precomp_ptr1)[T::kGmemPasses],
    bool (&precomp_valid0)[T::kGmemPasses],
    bool (&precomp_valid1)[T::kGmemPasses],
    float* smem_cross_n_reduction,
    unsigned (&preloaded_valid_words)[2]
) {
    constexpr bool kEarlyNextOddAddr = T::kIsPrefill && T::kArch == 89 &&
        T::kHasExtraKTile && !T::kMultiPrefillHeadTiles && kHs64LocalOddLow<T>;
    constexpr bool kStageOddFp8 = ((T::kV41FP8 && kPackedExtraStep<T>) || kV40PackedStaging<T>) &&
        !T::kExtraFP4 && !T::kHasExtraKTile && T::kArch == 89 && !IS_BLK0_LAST && !IS_BLK1_LAST;
    static_assert(!kStageOddFp8 || cosize_v<typename T::SmemLayoutQ> * sizeof(typename T::InputT) == 65536);
    static_assert(!kStageOddFp8 || !kV40PackedStaging<T> ||
        (T::kCachedQTile == 7 && T::kCachedPrevQTile == 6 && T::kCachedFirstHighQTile == 4));
    [[maybe_unused]] uint8_t *odd_stage = reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(
        local_tile(sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, Int<6>>{}).data()));
    [[maybe_unused]] uint8_t *odd_scale_stage = reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(
        local_tile(sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, Int<4>>{}).data()))
        + (kV40PackedStaging<T> ? 5120 : 1024);
    int start_token_idx = block_idx * T::kBlockN;
    int nxt_block0 = block_idx+2;
    int nxt_block1 = block_idx+3;

    auto nxt_sK0 = cur_sK1;
    // Derive V directly from K buffers. In wg1_subroutine, due to
    // LAUNCH_WG1_SUBROUTINE arg-swap: cur_sK0 = odd block (local for wg1),
    // cur_sK1 = even block (remote from wg0). V = first 512 dims of each K buffer.
    // Cross-WG smem_valid_indices: 4 bufs, WG0 uses 0/1, WG1 uses 2/3 (alternating)
    int vi_softmax_wg1 = 2 + (block_idx / 2) % 2;    // 2 or 3
    auto sV_local = make_tensor(cur_sK0.data(), (typename T::SmemLayoutVDirect){});
    Tensor sV0R = get_half_V<T, 1>(sV_local);
    auto raw_q4_even = local_tile(
        sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, Int<4>>{});
    auto current_even_low_base = T::kParkQ5Fragment && even_high_in_scratch
        ? raw_q4_even.data() : cur_sK1.data();
    auto sV_remote = make_tensor(
        current_even_low_base, (typename T::SmemLayoutVDirect){});
    Tensor sV1R = get_half_V<T, 1>(sV_remote);


    // [2-buffer] Keep the nxt_block1 reload below the local remoteP that
    // consumes sV0R=cur_sK0.

    // Pre-compute cur_max before barrier because it does not depend on
    // sM/sScale0. The cross-cut path includes its cross-N exchange.
    if constexpr (Hs64HasFusedHooks<T>::value) {
        T::template scale_fused_scores<T>(rP1, idx_in_warpgroup, fused_q_norm);
    }
    float r_cur_max[2];
    if constexpr (T::kIsCrossCut) {
        wg1_bunch_0_pre_crosscut<T, IS_BLK0_LAST>(
            r_cur_max, rP1, params.scale_softmax_log2, idx_in_warpgroup,
            smem_valid_indices, vi_softmax_wg1, smem_cross_n_reduction,
            preloaded_valid_words);
    } else {
        wg1_bunch_0_pre<T, IS_BLK0_LAST>(r_cur_max, rP1, params.scale_softmax_log2, idx_in_warpgroup, smem_valid_indices, vi_softmax_wg1);
    }

    // Wait for WG0's sScale0/sM update after precomputing cur_max.
    { hs64_shared_exchange_sync<T>(1, T::NUM_THREADS); }  // sScale0Ready

    if constexpr (kStageOddFp8) {
        // bar1 follows both WGs' raw Q6/Q7 register loads.
        const bool use_extra = ori_block_max >= 0 && nxt_block1 >= ori_block_max;
        hs64_stage_v41_fp8_odd<T, 4>(odd_stage, odd_scale_stage, idx_in_warpgroup,
                                     precomp_ptr0, precomp_valid0, params, use_extra, pre_token_idx);
    }

    if constexpr (T::kIsCrossCut) {
        wg1_bunch_0_pre_crosscut_finish<T>(
            r_cur_max, params.scale_softmax_log2, idx_in_warpgroup,
            smem_cross_n_reduction);
    }

    // Same C-fragment layout requirement as rPb (see wg0 above).
    Tensor rP1b = make_tensor<typename T::InputT>(
        partition_fragment_C(typename T::TiledMma{}, Shape<Int<T::BLOCK_SIZE_M>, Int<T::kBlockN>>{}).layout());
    Wg1ScaleCache wg1_scale_cache =
        wg1_bunch_0<T, IS_BLK0_LAST, IS_BLK1_LAST, false>(rP1b, sScale1, rO1, sM, rL, sScale0, rP1, params.scale_softmax_log2, start_token_idx + T::kBlockN, idx_in_warpgroup, smem_valid_indices, vi_softmax_wg1, smem_cross_n_reduction, r_cur_max);

    // Save sP1 early (before sScale1Ready) so WG0 can read it without extra barrier
    if constexpr (!IS_BLK0_LAST) {
        save_rP1_to_sP<T>(rP1b, sP1, idx_in_warpgroup);
    }
    if constexpr (kHs64EarlyPHandshake<T> && T::kUsePv2x4) {
        // All primary N-warps must publish sScale1 before partner reads.
        // Complete every shared scale read before acknowledging bar2: WG0
        // may otherwise reach the next softmax after a nonblocking bar3.
        hs64_shared_exchange_sync<T>(7, 256);
        scale_rO_pv_product_with_cache<T>(
            rO1, sScale0, sScale1, wg1_scale_cache, rL, idx_in_warpgroup);
    } else if constexpr (T::kParkQ5Fragment) {
        // Scores are dead after producing rP1b. Reuse their registers for
        // the two peer scale0 values that WG1 would otherwise read after
        // bar2. The following WG-local barrier drains these reads before
        // WG1 signals CTA bar2 to WG0.
        static_assert(T::kAtomLayoutM == 4 && T::kPvAtomLayoutM == 2);
        const int qk_m = (idx_in_warpgroup / 32) % 4;
        const int qk_row0 = get_AorC_row_idx<4>(0, idx_in_warpgroup);
        const int peer_row0 = qk_row0 + (qk_m < 2 ? 32 : -32);
        hs64_acc<T>(rP1, 0) = sScale0(peer_row0);
        hs64_acc<T>(rP1, 1) = sScale0(peer_row0 + 8);

    }
    if constexpr (T::kIsCrossCut) {
        if constexpr (T::kParkQ5Fragment) {
            // PV's two M-groups independently consume the P1 rows written
            // by QK M-groups 0/2 and 1/3. Drain each four-warp producer
            // group separately; CTA bar2 still publishes every P1 store and
            // peer-scale read to WG0 before it can proceed. Reuse IDs 13/14
            // only after the preceding softmax exchanges have completed.
            const int pv_m = (idx_in_warpgroup / 32) & 1;
            hs64_shared_exchange_sync<T>(13 + pv_m, 128);
            cutlass::arch::NamedBarrier::arrive(
                T::NUM_THREADS,
                static_cast<cutlass::arch::ReservedNamedBarriers>(2));
        } else {
            hs64_shared_exchange_sync<T>(2, T::NUM_THREADS);  // sScale1Ready
        }
    } else {
        cutlass::arch::NamedBarrier::arrive(
            T::NUM_THREADS, static_cast<cutlass::arch::ReservedNamedBarriers>(2));  // M128 non-blocking producer
    }

    Hs64OddHighPacket packet{};
    if constexpr (kPackedExtraStep<T> && T::kExtraFP4) {
        packet = hs64_read_odd_high<T>(idx_in_warpgroup, precomp_ptr0, precomp_valid0);
        asm volatile("" :: "l"(packet.packed[0]), "l"(packet.packed[1]),
            "l"(packet.packed[2]), "l"(packet.packed[3]), "r"(unsigned(packet.scales[0])),
            "r"(unsigned(packet.scales[1])), "r"(unsigned(packet.scales[2])),
            "r"(unsigned(packet.scales[3])) : "memory");
    }

    std::conditional_t<kV40High45RegPrefetch<T>,
        Hs64V40High45Packet, Hs64EmptyV40High45Packet> v40_high45{};
    if constexpr (kV40High45RegPrefetch<T> && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        // WG1's argument swap makes precomp_ptr0 the next physical odd K1.
        // Read raw tiles 4/5 while local PV still consumes the old odd bank.
        v40_high45 = hs64_read_v40_high45<T>(idx_in_warpgroup, precomp_ptr0, precomp_valid0);
    }

    // Issue rO1 += rP1b @ sV1R
    if constexpr (T::kUsePv2x4 && !kHs64EarlyPHandshake<T>) {
        if constexpr (T::kParkQ5Fragment) {
            scale_rO_pv_product_with_cache<T>(
                rO1, sScale0, sScale1, wg1_scale_cache, rL, idx_in_warpgroup,
                hs64_acc<T>(rP1, 0), hs64_acc<T>(rP1, 1));
        } else {
            scale_rO_pv_product_with_cache<T>(
                rO1, sScale0, sScale1, wg1_scale_cache, rL, idx_in_warpgroup);
        }

    }
    if constexpr (!IS_BLK0_LAST) {
        if constexpr (T::kIsCrossCut) {
            // (4,2) layout: each N-warp only has 16/32 P columns, localP broken.
            warpgroup_cooperative_pv_gemm_remoteP<T>(sP1, sV0R, rO1, idx_in_warpgroup, wg_idx);
        } else {
            warpgroup_cooperative_pv_gemm_localP<T>(rP1b, sV0R, rO1, idx_in_warpgroup, wg_idx);
        }
    }

    // Sync with WG0: ensures WG0 doesn't overwrite sP0 before we read it.
    { hs64_shared_exchange_sync<T>(3, T::NUM_THREADS); }  // sP0Ready

    if constexpr (kStageOddFp8) {
        FLASH_MLA_PIPE_WAIT_PRIOR(0);
        hs64_finish_v41_fp8_odd<T, 4>(odd_stage, odd_scale_stage, cur_sK0,
                                      idx_in_warpgroup, precomp_valid0, precomp_ptr0);
        hs64_stage_v41_fp8_odd<T, 0>(odd_stage, odd_scale_stage, idx_in_warpgroup,
                                     precomp_ptr0, precomp_valid0, params, false, pre_token_idx);
    } else if constexpr (T::kIsCrossCut && T::kUseQkWeave &&
                  !IS_BLK0_LAST && !IS_BLK1_LAST && !T::kHasExtraKTile) {
        // bar3 already drains WG1's old local buf1-high reads. Reload the
        // disjoint high half here, avoiding a pre-bar async-copy fence.
        constexpr int kNumTiles = T::kNumKTiles;
        // Quantized low supply still needs this token's scale address.
        // Advance its sparse-index cache only after the low half is supplied.
        issue_K_load_bf16<T::kStage1KTiles, kNumTiles, NEXT_EXTRA, T, !T::kQuantizedCache, true>(
            params, cur_sK0, batch_idx, nxt_block1, seqlen_k,
            &barriers_K1[1], idx_in_warpgroup, ori_block_max,
            precomp_ptr0, precomp_valid0, pre_token_idx,
            nxt_block1 + 2, end_block_idx, extra_seqlen_k,
            static_cast<std::remove_reference_t<decltype(cur_sK0)>*>(nullptr), &packet,
            [&]() -> const Hs64V40High45Packet* {
                if constexpr (kV40High45RegPrefetch<T>) return &v40_high45;
                else return nullptr;
            }());
    }

    // Physical buffer ownership (wg1 arguments are swapped):
    //   buf0 = wg0 LOCAL PV (sV0L) + wg1 REMOTE PV (sV1R)
    //   buf1 = wg0 REMOTE PV (sV1L) + wg1 LOCAL PV (sV0R)

    // D576 alternates the even block's high V half between buf0 and the raw
    // sQ4..sQ7 cubes. The producer below always targets the opposite bank, so
    // no warp can overwrite another warp's current remote-PV source.
    if constexpr (T::kUseEvenHighBank) {
        auto scratch_base = hs64_even_high_scratch<T>(sQ);
        auto buf0_tile4 = local_tile(
            cur_sK1, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
        auto current_high_base = even_high_in_scratch
            ? scratch_base : buf0_tile4.data();
        Tensor current_sV1R = make_tensor(
            current_high_base, (typename T::SmemLayoutVtHigh4){});
        if constexpr (T::kHasExtraKTile && !IS_BLK0_LAST && !IS_BLK1_LAST) {
            auto issue_high_after_first_p = [&]() {
                constexpr int kNumTiles = T::kNumKTiles;
                issue_K_load_bf16<T::kStage1KTiles, kNumTiles, NEXT_EXTRA, T, true, true,
                                 false, false, false, false>(
                    params, cur_sK0, batch_idx, nxt_block1, seqlen_k,
                    &barriers_K1[1], idx_in_warpgroup, ori_block_max,
                    precomp_ptr0, precomp_valid0, pre_token_idx,
                    nxt_block1 + 2, end_block_idx, extra_seqlen_k);
            };
            warpgroup_cooperative_pv_gemm_remoteP<T, true>(
                sP0, current_sV1R, rO1, idx_in_warpgroup, wg_idx,
                issue_high_after_first_p);
        } else {
            warpgroup_cooperative_pv_gemm_remoteP<T>(
                sP0, current_sV1R, rO1, idx_in_warpgroup, wg_idx, Hs64NoPvPrimedWork{},
                hs64_narrow_main_tail<T>(block_idx, ori_block_max, seqlen_k));
        }
    } else {
        // D512 keeps the original fixed buf0 high-half source.
        warpgroup_cooperative_pv_gemm_remoteP<T>(
            sP0, sV1R, rO1, idx_in_warpgroup, wg_idx);
    }

    if constexpr (T::kIsPrefill && T::kArch == 89 && T::kIsCrossCut &&
                  T::kHasExtraKTile && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        if (block_idx + 4 < end_block_idx) {
            // Publish high-bank reader retirement without waiting for WG0's
            // next QK, which receives this phase before reusing the bank.
            static_assert(!T::kKeepQkWeaveBar5);
            __ppu_barrier_arrive(5, T::NUM_THREADS, 15u);
        }
    }

    if constexpr (kHs64LocalOddLow<T> && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        // Both WGs have issued their remote PV independently. Receive only
        // the old odd-low reader release, then cover low-copy latency with
        // high QK, whose separate local group was issued before remote PV.
        if constexpr (T::kQuantizedCache)
            hs64_shared_exchange_sync<T>(4, T::NUM_THREADS);
        else
            __ppu_barrier_sync(4, T::NUM_THREADS, 15u);
        if constexpr (kStageOddFp8) {
            FLASH_MLA_PIPE_WAIT_PRIOR(0);
            hs64_finish_v41_fp8_odd<T, 0>(odd_stage, odd_scale_stage, cur_sK0,
                                          idx_in_warpgroup, precomp_valid0, precomp_ptr0);
            hs64_prefetch_next_indices<NEXT_EXTRA, T>(params, batch_idx,
                idx_in_warpgroup, ori_block_max, pre_token_idx,
                nxt_block1 + 2, end_block_idx);
        } else {
            issue_K_load_bf16<0, T::kStage1KTiles, NEXT_EXTRA, T,
                             T::kQuantizedCache, true, false, (T::kHasExtraKTile || T::kQuantizedCache),
                             false, false>(

                params, cur_sK0, batch_idx, nxt_block1, seqlen_k,
                &barriers_K1[0], idx_in_warpgroup, ori_block_max,
                precomp_ptr0, precomp_valid0, pre_token_idx,
                nxt_block1 + 2, end_block_idx, extra_seqlen_k);
        }
    }

    if constexpr (kEarlyNextOddAddr && !IS_BLK0_LAST && !IS_BLK1_LAST) {
        // The low copy consumed the old pointers, and softmax retired this
        // validity slot. Cover the next address calculation with the K wait.
        compute_K_addr_bf16<0, NEXT_EXTRA, T, true>(
            params, batch_idx, block_idx + 5, seqlen_k,
            idx_in_warpgroup, ori_block_max, smem_valid_indices, vi_softmax_wg1,
            pre_token_idx, extra_seqlen_k, precomp_ptr0, precomp_valid0);
    }

    if constexpr (T::kIsPrefill && T::kArch == 89 &&
                  T::kHasExtraKTile && !IS_BLK1_LAST) {
        // The opposite validity slot is already complete. Read its two packed
        // words before QK so the TSM latency overlaps tensor work, then use
        // them at the next iteration's softmax entry.
        const int next_vi = 2 + ((block_idx / 2 + 1) & 1);
        const unsigned lane4 = static_cast<unsigned>(idx_in_warpgroup & 3);
        const unsigned warp_n = static_cast<unsigned>(idx_in_warpgroup / 32) /
                                static_cast<unsigned>(T::kAtomLayoutM);
        const unsigned first_word = warp_n * 4u + (lane4 >> 1);
        preloaded_valid_words[0] = smem_valid_indices(next_vi, first_word);
        preloaded_valid_words[1] = smem_valid_indices(next_vi, first_word + 2u);
    }

    if constexpr (T::kIsCrossCut && T::kUseQkWeave &&
                  !IS_BLK0_LAST && !IS_BLK1_LAST) {
        cute::clear(rP1);
        if constexpr (T::kUseEvenHighBank) {
            auto cur_k1_tile4 = local_tile(
                cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
            Tensor cur_sK1_high4 = make_tensor(
                cur_k1_tile4.data(), (typename T::SmemLayoutKHigh4){});
            auto phase6_wait_and_issue_k0 = [&]() {
                if constexpr (kHs64LocalOddLow<T>) {
                    FLASH_MLA_PIPE_WAIT_PRIOR(1);
                    // Do not flush the still-pending low VMEM group here.
                    __ppu_barrier_sync(15, 256, 15u);
                } else {
                    hs64_wait_local_k1_high();
                }
                // FP8 even K is entirely supplied by WG0. WG1 has no
                // consumer for this register-only even-index cache.
                // Keep FP4 hints: their removal regressed measured timing.
                if constexpr (!kHs64V32PackedEven<T> && (!T::kQuantizedCache || T::kExtraFP4)) {
                    hs64_prefetch_next_indices<NEXT_EXTRA, T>(
                        params, batch_idx, idx_in_warpgroup, ori_block_max,
                        pre_token_idx_b, nxt_block0 + 2, end_block_idx);
                }
            };
            if constexpr (T::kHasExtraKTile) {
                warpgroup_cooperative_qkt_gemm_high4_tail<T, false>(
                    sQ, cur_sK1_high4, cur_sK0, rP1,
                    rQ4, rQ5, rQmid6, rQ6,
                    cur_phase_K1, idx_in_warpgroup,
                    phase6_wait_and_issue_k0);
            } else {
                warpgroup_cooperative_qkt_gemm_high4_tail<T, false>(
                    sQ, cur_sK1_high4, cur_sK0, rP1,
                    rQ4, rQ5, rQ6, rQ8,
                    cur_phase_K1, idx_in_warpgroup,
                    phase6_wait_and_issue_k0);
            }
            even_high_in_scratch ^= 1u;
        } else {
            auto phase6_wait_and_issue_k0 = [&]() {
                hs64_wait_local_k1_high();
                constexpr int kNumTiles = T::kNumKTiles;
                issue_K_load_bf16<
                    T::kStage1KTiles, kNumTiles, NEXT_EXTRA, T>(
                    params, nxt_sK0, batch_idx, nxt_block0, seqlen_k,
                    &barriers_K0[1], idx_in_warpgroup, ori_block_max,
                    precomp_ptr1, precomp_valid1, pre_token_idx_b,
                    nxt_block0 + 2, end_block_idx, extra_seqlen_k);
            };
            warpgroup_cooperative_qkt_gemm<T, 6>(
                sQ, cur_sK0, cur_sK0, rP1, rQ8, rQ6, rQ4, rQlow0,
                barriers_K1, cur_phase_K1, idx_in_warpgroup,
                phase6_wait_and_issue_k0);
        }
    }

    // [2-buffer] buffer-free barrier (mirrors ref rO1sP0sV0RIssued): only after
    // BOTH warpgroups' remote PV is issued is any buffer free for reload.
    if constexpr (!T::kIsCrossCut || !T::kUseQkWeave || T::kKeepQkWeaveBar5) {
        cutlass::arch::NamedBarrier::sync(
            T::NUM_THREADS, static_cast<cutlass::arch::ReservedNamedBarriers>(5));
    }

    // [2-buffer] wg1 loads tiles 4-8 for nxt_block0 -> nxt_sK0 (= buf0)
    if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST &&
                  (!T::kIsCrossCut || !T::kUseQkWeave)) {
        constexpr int kNumTiles = T::kNumKTiles;

        issue_K_load_bf16<T::kStage1KTiles, kNumTiles, NEXT_EXTRA, T>(params, nxt_sK0, batch_idx, nxt_block0, seqlen_k, &barriers_K0[1],
            idx_in_warpgroup, ori_block_max, precomp_ptr1, precomp_valid1,
            pre_token_idx_b, nxt_block0 + 2, end_block_idx, extra_seqlen_k);

    }

    if constexpr (T::kIsCrossCut && T::kUseQkWeave &&
                  !IS_BLK0_LAST && !IS_BLK1_LAST) {
        warpgroup_cooperative_qkt_gemm<T, 4, false, kHs64LocalOddLow<T>>(

            sQ, cur_sK0, cur_sK0, rP1, rQ8, rQ6, rQ4, rQlow0,
            barriers_K1, cur_phase_K1, idx_in_warpgroup);
    }


    if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST
                  && (!T::kIsCrossCut || !T::kUseQkWeave)
    ) {
        cute::clear(rP1);
        warpgroup_cooperative_qkt_gemm<T, 1>(sQ, cur_sK0, cur_sK0, rP1, rQ8, rQ6, rQ4, rQlow0, barriers_K1, cur_phase_K1, idx_in_warpgroup);
    }

    // Precompute the next addresses after QK<1>, once the current loads have
    // consumed the previous iteration's precomp_ptr.
    if constexpr (!IS_BLK0_LAST && !IS_BLK1_LAST) {

        if constexpr (T::kIsCrossCut && T::kUseQkWeave) {
            int next_nxt_block1 = block_idx + 5;
            if constexpr (T::kHasExtraKTile || T::kQuantizedCache) {
                // This old validity slot has been consumed by this iteration's
                // softmax. The next odd epoch uses the other slot first.
                if constexpr (!kEarlyNextOddAddr) {
                    compute_K_addr_bf16<0, NEXT_EXTRA, T, true>(
                        params, batch_idx, next_nxt_block1, seqlen_k,
                        idx_in_warpgroup, ori_block_max, smem_valid_indices, vi_softmax_wg1,
                        pre_token_idx, extra_seqlen_k, precomp_ptr0, precomp_valid0);
                }
            } else {
                compute_K_addr_bf16<4, NEXT_EXTRA, T, true>(
                    params, batch_idx, next_nxt_block1, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices, 0,
                    pre_token_idx, extra_seqlen_k, precomp_ptr0, precomp_valid0);
            }
        }
        if constexpr (!kHs64V32PackedEven<T> &&
                      !(T::kQuantizedCache && !T::kExtraFP4 && T::kUseEvenHighBank &&
                        T::kIsCrossCut && T::kUseQkWeave)) {
            int next_nxt_block0 = block_idx + 4;
            compute_K_addr_bf16<4, NEXT_EXTRA, T, true>(
                params, batch_idx, next_nxt_block0, seqlen_k,
                idx_in_warpgroup, ori_block_max, smem_valid_indices, 0,
                pre_token_idx_b, extra_seqlen_k, precomp_ptr1, precomp_valid1);
        }

    }

    // [BlockM=64] Mirrors wg0's K-block boundary barrier: wg1's next-iteration
    // PV-remote must see the K data wg0 loaded in this iteration (sV1R).

    // [2-buffer] no rotation: buf0=even, buf1=odd fixed

}

// Both APIs express masking through their sparse indices. Prefill assigns
// one query per CTA; decode uses the split-KV scheduler described below.
template<typename T, bool ALLOW_EXTRA>
__forceinline__ __device__ void hs64_attention(
    const Flash_fwd_mla_params &params, float *max_logits_ptr = nullptr) {
    static_assert(!kHs64V32PackedEven<T> || !ALLOW_EXTRA);
    // grid shape: [
    // 	seqlen_q_ori,
    // 	ngroups / BLOCK_SIZE_M (decode requires one KV head),
    // 	num_sm_parts
    // ]
    // An "sm part" handles all BLOCK_SIZE_M q_heads of one m_block, under one
    // kv head, for the [start_block_idx, end_block_idx) segment of one request.
    // is_no_split means this request is exclusively ours, so write straight to
    // o_ptr / softmax_lse_ptr; otherwise write to the *accum buffers at split
    // idx (n_split_idx + num_splits_ptr[batch_idx]).

    const int m_block_idx = []() -> int {
        if constexpr (kHs64FusedPackedFp4<T>) {
            // The fused packed launcher uses a single head tile in X and Y.
            return 0;
        } else {
            return T::kIsPrefill
                ? (T::kMultiPrefillHeadTiles ? static_cast<int>(blockIdx.y) : 0)
                : blockIdx.x * gridDim.y + blockIdx.y;
        }
    }();
    const int k_head_idx = 0;
    const int partition_idx = blockIdx.z;
    const int warpgroup_idx = __builtin_ppu_to_uniform_b32(threadIdx.x / 256);
    const int idx_in_warpgroup = threadIdx.x % 256;
    const int warp_idx = __builtin_ppu_to_uniform_b32(threadIdx.x / 32);

    const int tidx = threadIdx.x;
    using InputT = typename T::InputT;
    typename T::TiledMma tiled_mma;

    // Define shared tensors
    extern __shared__ char wksp_buf[];
    using SharedMemoryPlan = typename T::SharedMemoryPlan;
    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan *>(wksp_buf);
    Tensor sQ = make_tensor(make_smem_ptr(plan.smem_sQ.data()), (typename T::SmemLayoutQ){});
    // Use a swizzled K layout compatible with TSM_LD_SWZL and SmemLayoutVDirect.
    Tensor sK = make_tensor(make_smem_ptr(plan.smem_sK.data()), (typename T::SmemLayoutKDirect){});
    // Each score tile has a dedicated CUBE; no Q/P shared-memory aliasing.
    typename T::InputT *sP0_base = plan.smem_sP.data();
    typename T::InputT *sP1_base =
        sP0_base + T::BLOCK_SIZE_M * T::kBlockN;
    Tensor sP0 = make_tensor(make_smem_ptr(sP0_base), (typename T::SmemLayoutP0){});
    Tensor sP1 = make_tensor(make_smem_ptr(sP1_base), (typename T::SmemLayoutP0){});
    Tensor sM = make_tensor(make_smem_ptr(plan.smem_sM.data()), make_shape(Int<T::BLOCK_SIZE_M>{}));
    Tensor sL_reduction_wksp = make_tensor(make_smem_ptr(plan.sL_reduction_wksp.data()), make_shape(Int<T::BLOCK_SIZE_M + 128>{}));
    Tensor sScale0 = make_tensor(make_smem_ptr(plan.smem_sScale0.data()), make_shape(Int<T::BLOCK_SIZE_M>{}));
    Tensor sScale1 = make_tensor(make_smem_ptr(plan.smem_sScale1.data()), make_shape(Int<T::BLOCK_SIZE_M>{}));
    // Cross-cut (4,2) cross-N-warp reduction scratch (max/sum partials exchange).
    float* smem_cross_n_reduction = plan.smem_cross_n_reduction.data();
    // Valid indices mask: 4 alternating buffers, four token flags per word.
    // Cross-WG: WG0 uses bufs 0/1, WG1 uses bufs 2/3 (alternating preload/softmax)
    Tensor smem_valid_indices = make_tensor(make_smem_ptr(plan.smem_valid_indices.data()),
        Shape<_4, Int<T::kValidWords>>{}, Stride<Int<T::kValidWords>, _1>{});
    constexpr bool kStageOutputInRetiredK =
        (kHs64PrefillGroupedQueries<T> && !ALLOW_EXTRA) || kWorklist<T> != Hs64Worklist::Single ||
        kHs64FusedDirectQueries<T>;
    static_assert(!kStageOutputInRetiredK ||
        (offsetof(SharedMemoryPlan, smem_sK) ==
             cosize_v<typename T::SmemLayoutQ> * sizeof(InputT) &&
         cosize_v<typename T::SmemLayoutO> * sizeof(InputT) <=
             cosize_v<typename T::SmemLayoutKDirect> * sizeof(InputT) / T::NUM_K_BUFS));
    char *sO_addr = kStageOutputInRetiredK
        ? (char *)cute::raw_pointer_cast(sK(_, _, 1).data())
        : (char *)plan.smem_sQ.data();

    __mbarrier_t *barrier_Q = &(plan.barrier_Q);
    __mbarrier_t *barriers_K0 = plan.barriers_K0;
    __mbarrier_t *barriers_K1 = plan.barriers_K1;

    if constexpr (!kHs64HeadSplit<T>) {
        static_assert(T::SharedMemoryPlan::kNumKBarriers == 2,
                      "HS64 expects exactly 2 K sub-stage barriers");
        if (threadIdx.x == 0) {
            FLASH_MLA_MBARRIER_INIT(barrier_Q, T::kQBarrierThreads);
            CUTLASS_PRAGMA_UNROLL
            // Initialize two sub-stage barriers per block:
            //   barriers_Kx[0] → tiles 0-3 (dims 0-255) readiness
            //   barriers_Kx[1] → tiles 4-8 (dims 256-575) readiness
            // Count = 256: each barrier is loaded by exactly ONE warpgroup, so the
            // consumer reads data it wrote itself and there is no double-arrive.
            for (int i = 0; i < 2; ++i) {
                FLASH_MLA_MBARRIER_INIT(&barriers_K0[i], 256);
                FLASH_MLA_MBARRIER_INIT(&barriers_K1[i], 256);
            }
        }
        __syncthreads();  // ensure all threads see initialized mbarriers
    }
    Hs64MbarPhase<T> cur_phase_Q = 0, cur_phase_K0 = 0, cur_phase_K1 = 0;

    int *tile_scheduler_metadata_ptr = nullptr;
    int begin_idx, begin_seqlen, end_idx, end_seqlen;
    if constexpr (T::kIsPrefill) {
        constexpr bool kPersistentQueries = [] {
            if constexpr (Hs64HasFusedHooks<T>::value) return T::kPersistentPrefillQueries;
            return false;
        }();
        if constexpr (kHs64PrefillGroupedQueries<T>) {
            if constexpr (!T::kMultiPrefillHeadTiles) {
                if constexpr (kHs64SwaQueryStride<T> != 0) {
                    constexpr int stride = kHs64SwaQueryStride<T>;
                    // Adjacent CTAs reuse overlapping SWA rows. The odd stride
                    // alternates the two shared RoPE slots.
                    static_assert(kPersistentQueries && kHs64SkipEmptyOddPrefill<T> && stride % 2 == 1);
                    begin_idx = static_cast<int>(blockIdx.x);
                    end_idx = begin_idx + ((params.b - 1 - begin_idx) / stride) * stride;
                } else if constexpr (kPersistentQueries) {
                    // Balanced contiguous ranges keep the next-Q pipeline
                    // active across every row owned by the resident CTA.
                    const int grid = static_cast<int>(gridDim.x);
                    const int block = static_cast<int>(blockIdx.x);
                    const int rows = params.b / grid;
                    const int remainder = params.b % grid;
                    begin_idx = block * rows + min(block, remainder);
                    end_idx = begin_idx + rows - 1 + (block < remainder);
                } else if constexpr (kHs64PrefillFourQueryGroups<T>) {
                    // Independent contiguous rows: three or four per CTA.
                    const int four_query_ctas = params.b - 3 * static_cast<int>(gridDim.x);
                    begin_idx = 3 * static_cast<int>(blockIdx.x) +
                        min(static_cast<int>(blockIdx.x), four_query_ctas);
                    end_idx = begin_idx + 2 +
                        (static_cast<int>(blockIdx.x) < four_query_ctas);
                } else {
                // The launch rounds toward full CU waves and bounds the grid
                // so each CTA owns two or three contiguous queries.
                const int three_query_ctas = params.b -
                    (kHs64PrefillQueriesPerCta - 1) * static_cast<int>(gridDim.x);
                begin_idx = static_cast<int>(blockIdx.x) * (kHs64PrefillQueriesPerCta - 1) +
                    min(static_cast<int>(blockIdx.x), three_query_ctas);
                end_idx = begin_idx + kHs64PrefillQueriesPerCta - 2 +
                    (static_cast<int>(blockIdx.x) < three_query_ctas);
                }
            } else {
                begin_idx = static_cast<int>(blockIdx.x) * kHs64PrefillQueriesPerCta;
                end_idx = min(begin_idx + kHs64PrefillQueriesPerCta - 1,
                              params.b - 1);
            }
        } else {
            begin_idx = end_idx = blockIdx.x;
        }
        begin_seqlen = end_seqlen = 0;
    } else if constexpr (kHs64FusedDirectQueries<T>) {
        // Each direct task owns complete queries, using the generic KV
        // loader. No split metadata or accumulation buffers are needed.
        const int grid = static_cast<int>(gridDim.z);
        const int block = static_cast<int>(blockIdx.z);
        const int rows = params.b / grid;
        const int remainder = params.b % grid;
        begin_idx = block * rows + min(block, remainder);
        end_idx = begin_idx + rows - 1 + (block < remainder);
        begin_seqlen = end_seqlen = 0;
    } else if constexpr (kHs64HeadSplit<T>) {
        static_assert(kWorklist<T> == Hs64Worklist::Single);
        const uint32_t query = blockIdx.x * gridDim.z + blockIdx.z;
        if (query >= static_cast<uint32_t>(params.b)) return;
        begin_idx = end_idx = static_cast<int>(query);
        begin_seqlen = end_seqlen = 0;
    } else if constexpr (kPackedMain<T> != 0 || kV40CompleteQueries<T>) {
        begin_idx = int(blockIdx.z);
        end_idx = kWorklist<T> == Hs64Worklist::Single ? begin_idx : params.b - 1;
        begin_seqlen = end_seqlen = 0;
    } else {
        tile_scheduler_metadata_ptr = params.tile_scheduler_metadata_ptr + partition_idx * TileSchedulerMetaDataSize;
        // Keep this load ordered with the programmatic launch dependency.
        int4 tile_scheduler_metadata = *(reinterpret_cast<int4 *>(tile_scheduler_metadata_ptr));
        begin_idx = tile_scheduler_metadata.x;
        begin_seqlen = tile_scheduler_metadata.y;
        end_idx = tile_scheduler_metadata.z;
        end_seqlen = tile_scheduler_metadata.w;
    }

    if (begin_idx >= params.b)
        return;
    int begin_n_split_idx = 0;
    if constexpr (!T::kIsPrefill && kPackedMain<T> == 0 &&
                  !kHs64FusedDirectQueries<T> && !kV40CompleteQueries<T>)
        begin_n_split_idx = *(tile_scheduler_metadata_ptr + 4);

    // KV-owned tiling pipelines Q across queries. Head-split tiling caches Q before recycling its bank.
    if constexpr (!kHs64HeadSplit<T>)
        launch_q_copy<T>(params, begin_idx, m_block_idx, k_head_idx, sQ, tidx, warp_idx, barrier_Q);
    constexpr bool kDeferPrefillSink = [] {
        if constexpr (Hs64HasFusedHooks<T>::value) return T::kDeferPrefillSink;
        return false;
    }();
    if constexpr (kDeferPrefillSink) {
        // Every query in the CTA uses the same head logits. The first prolog
        // CTA barrier publishes them before the query loop reaches output.
        T::cache_prefill_sink(params, tidx);
    }
    constexpr bool kAlignedQWithSink = [] {
        if constexpr (Hs64HasFusedHooks<T>::value) return T::kAlignedQWithSink;
        return false;
    }();
    constexpr bool kSwaPairedSoftmax = [] {
        if constexpr (Hs64HasFusedHooks<T>::value) return T::kSwaPairedSoftmax;
        return false;
    }();
    constexpr bool kSwaAllShort = [] {
        if constexpr (Hs64HasFusedHooks<T>::value) return T::kSwaAllShort;
        return false;
    }();
    const bool defer_prefill_sink = kDeferPrefillSink &&
        ((T::kIsPrefill && T::kArch == 89) || kAlignedQWithSink || kSwaPairedSoftmax ||
         params.attn_sink_ptr != nullptr);
    constexpr bool kSinglePrefillPair = [] {
        if constexpr (Hs64HasFusedHooks<T>::value) return T::kSinglePrefillPair;
        return false;
    }();
    static_assert(!kSinglePrefillPair || (T::kIsPrefill && T::kArch == 80 && !ALLOW_EXTRA
                  && !kHs64PrefillGroupedQueries<T> && !T::kV41FP8 && T::kBlockN == 64));
    static_assert(!kV40FixedMain128<T> || (!T::kIsPrefill && T::kV40FP8 && T::kArch == 89
                  && kV40CompleteQueries<T> && !ALLOW_EXTRA && T::kBlockN == 64));
    constexpr bool kSingleKPair = kSinglePrefillPair || kV40FixedMain128<T>;
    constexpr bool kSharedPairMax = (kSwaPairedSoftmax || (kSinglePrefillPair && kAlignedQWithSink)) &&
        kDeferPrefillSink && T::kIsCrossCut && T::kUsePv2x4;
    constexpr bool kWaitQBeforePrologBarrier =
        kHs64PrefillGroupedQueries<T> || kHs64FusedPackedFp4<T>
        || (Hs64HasFusedHooks<T>::value && T::kIsPrefill && T::kArch == 80);
    constexpr bool kSkipNextKPrefetch = [] {
        if constexpr (Hs64HasFusedHooks<T>::value) return T::kSkipNextKPrefetch;
        return false;
    }();
    constexpr int kFixedPrefillBlocks = [] {
        if constexpr (Hs64HasFusedHooks<T>::value) {
            return kSingleKPair ? 2 : T::kFixedPrefillBlocks;
        }
        return 0;
    }();
    static_assert(kV40FixedMain128<T> || kFixedPrefillBlocks == 0 || (T::kIsPrefill && !ALLOW_EXTRA &&
                  (kFixedPrefillBlocks == 2 || kFixedPrefillBlocks == 4)));
    static_assert(!kHs64SkipEmptyOddPrefill<T> || (T::kIsPrefill && T::kArch == 89 &&
                  T::kHeadDim == 576 && kSkipNextKPrefetch && kFixedPrefillBlocks == 2));
    const bool next_packed_even_active = kSwaPairedSoftmax && gridDim.z < params.b &&
        (params.k_batch_stride & 15) == 0 && (reinterpret_cast<uintptr_t>(params.k_ptr) & 15) == 0;
    const bool next_wg0_high_active = !kSkipNextKPrefetch && kHs64PrefillGroupedQueries<T> &&
        T::kHeadDim == 512 &&
        params.topk == 2048 && params.topk_len_ptr == nullptr &&
        params.extra_topk < 0;

    const int batch_step = kHs64SwaQueryStride<T> != 0 ? kHs64SwaQueryStride<T> :
        (kWorklist<T> == Hs64Worklist::Single ? 1 : int(gridDim.z));
#pragma unroll 1
#pragma clang loop licm(disable)
    for (int batch_idx = begin_idx; batch_idx <= end_idx; batch_idx += batch_step) {
        if constexpr (kHs64HeadSplit<T>) {
            head_split::run_query<T>(static_cast<const typename T::FusedParams&>(params), batch_idx, wksp_buf);
        } else {
        const int next_batch_idx = batch_idx + batch_step;
        const int length_row = kWorklist<T> == Hs64Worklist::Flat ? batch_idx / params.q_orig : batch_idx;
        constexpr int kBlockN = T::kBlockN;
        const int n_split_idx = batch_idx == begin_idx ? begin_n_split_idx : 0;
        int seqlen_k;
        if constexpr (kFixedPrefillBlocks != 0) {
            seqlen_k = kFixedPrefillBlocks * kBlockN;
            if (params.topk_len_ptr) {
                // Keep the fixed tile count while masking each query's tail.
                seqlen_k = min(max(__ldg(params.topk_len_ptr + length_row), 0), seqlen_k);
            }
        } else if (params.topk_len_ptr) {
            seqlen_k = __ldg(params.topk_len_ptr + length_row);
            // Complete-query paths clamp lengths inside their CTA.
            if constexpr ((T::kIsPrefill && Hs64HasFusedHooks<T>::value) ||
                          kHs64FusedDirectQueries<T> || kV40CompleteQueries<T>)
                seqlen_k = min(max(seqlen_k, 0), params.topk);
        } else {
            seqlen_k = params.topk;
        }
        if constexpr (kHs64V32NativeSwa<T> && kHs64V32PackedEven<T>) {
            if (seqlen_k >= 1024 && seqlen_k <= flash::kV32MaxIndices) {
                const int* row = hs64_query_indices<false>(params) + int64_t(batch_idx) * params.indices_batch_stride;
                seqlen_k = min(seqlen_k, 64 * flash::v32_live_tiles<512>(
                    row, seqlen_k, reinterpret_cast<int*>(smem_cross_n_reduction), tidx));
            }
        }
        // A short SWA row leaves the odd K stage and barrier phase untouched.
        const bool with_odd = !kSwaAllShort && (!kHs64SkipEmptyOddPrefill<T> || seqlen_k > kBlockN);
        if constexpr (kHs64PrefillGroupedQueries<T> && !T::kMultiPrefillHeadTiles && !ALLOW_EXTRA && T::kHasExtraKTile) {
            // Amortize the suffix scan and CTA barrier over at least 16 paired KV tiles.
            constexpr int kMinTrimTopk = 16 * 2 * T::kBlockN;
            if (seqlen_k >= kMinTrimTopk) {
                const int* row_indices = params.indices_ptr
                    + static_cast<int64_t>(batch_idx) * params.indices_batch_stride;
                // This scratch is retired between queries and is not reused
                // until softmax. Interior invalid indices remain masked.
                int* trim_scratch = reinterpret_cast<int*>(smem_cross_n_reduction);
                if (tidx < 32) {
                    int last = 0;
                    for (int end = seqlen_k; end > 0; end -= 32) {
                        const int pos = end - 32 + tidx;
                        const int token = pos >= 0 ? __ldg(row_indices + pos) : -1;
                        const unsigned valid = __ballot_sync(0xffffffffu,
                            token >= 0 && token < params.num_blocks);
                        if (valid != 0) {
                            last = end - __clz(valid);
                            break;
                        }
                    }
                    if (tidx == 0)
                        trim_scratch[0] = last;
                }
                __ppu_barrier_sync(15, T::NUM_THREADS, 15u);
                seqlen_k = trim_scratch[0];
            }
        }
        if constexpr (kPackedMain<T> != 0) {
            if constexpr (kHs64FlexiblePacked<T>)
                seqlen_k = min(max(seqlen_k, 0), min(params.topk, kPackedMain<T>));
            else
                seqlen_k = min(max(seqlen_k, 0), kPackedMain<T>);
        }
        int seqlen_kpad = max(seqlen_k, 1);
        // Always round main cache up to kBlockN*2 (128) so that:
        //   - the main/extra cache boundary is on an even block, keeping
        //     the mainloop's main/extra switch simple;
        //   - it matches the metadata kernel's block_size_n=128 tiling, so
        //     is_no_split (start==0 && end==total/kBlockN) stays accurate
        //     without an extra __ldg on num_splits_ptr.
        if constexpr (kPackedMain<T> == 128)
            seqlen_kpad = 128;
        else
            seqlen_kpad = cute::round_up(seqlen_kpad, kBlockN * 2);
        int extra_seqlen_k = 0;
        int ori_block_max = -1;
        if constexpr (ALLOW_EXTRA) {
            if (params.extra_topk >= 0) {
                if (params.extra_topk_len_ptr) {
                    extra_seqlen_k = __ldg(params.extra_topk_len_ptr + length_row);
                } else {
                    extra_seqlen_k = params.extra_topk;
                }
                if constexpr (kPackedMain<T> != 0) {
                    if constexpr (kHs64FlexiblePacked<T>)
                        extra_seqlen_k = min(max(extra_seqlen_k, 0), params.extra_topk);
                    else
                        extra_seqlen_k = min(max(extra_seqlen_k, 0), 512);
                }
                else if constexpr (kHs64FusedDirectQueries<T> || kV40CompleteQueries<T>)
                    extra_seqlen_k = min(max(extra_seqlen_k, 0), params.extra_topk);
            }
            // Packed 256 also serves SWA alone. Its second pair of tiles
            // belongs to the main cache even when no extra pool is present.
            if (kPackedMain<T> == 256 || params.extra_topk >= 0)
                ori_block_max = cute::ceil_div(seqlen_kpad, kBlockN);
        }
        const int total_k = seqlen_kpad + cute::round_up(extra_seqlen_k, kBlockN * 2);
        const int start_block_idx = kFixedPrefillBlocks != 0 ? 0
            : (batch_idx == begin_idx ? begin_seqlen / kBlockN : 0);
        int end_block_idx = batch_idx == end_idx
            ? cute::round_up(end_seqlen, kBlockN * 2) / kBlockN
            : total_k / kBlockN;
        if constexpr (kFixedPrefillBlocks != 0)
            end_block_idx = kFixedPrefillBlocks;
        else if constexpr (T::kIsPrefill || kPackedMain<T> != 0 ||
                           kHs64FusedDirectQueries<T> || kV40CompleteQueries<T>)
            end_block_idx = total_k / kBlockN;
        const bool is_no_split = T::kIsPrefill || kPackedMain<T> != 0 ||
            kHs64FusedDirectQueries<T> || kV40CompleteQueries<T> ||
            (start_block_idx == 0 && end_block_idx == (total_k / kBlockN));


        // Each physical copy wave has one prefetch slot. XOR4 uses slot zero for
        // its interleaved one-pass metadata and leaves slot one unused.
        // pre_token_idx0: for block0/nxt_block0 (even block)
        // pre_token_idx1: for block1/nxt_block1 (odd block)
        // Prolog initializes them, and each load call updates its own idx.
        int pre_token_idx0[T::kGmemPasses];   // for block0/nxt_block0 (even block)
        int pre_token_idx1[T::kGmemPasses];   // for block1/nxt_block1 (odd block)
        CUTLASS_PRAGMA_UNROLL
        for (int p = 0; p < T::kGmemPasses; ++p) {
            pre_token_idx0[p] = -1;
            pre_token_idx1[p] = -1;
        }

        // Explicit __ldg pre-fetch for the FIRST round (block 0 for wg0, block 1 for wg1).
        // Issue this __ldg before the initial K load so tensor setup and
        // cp.async can hide its latency.

        // Prefetch this thread's first-round token metadata.
        auto prefetch_tok = [&](int _blk, int (&_out)[T::kGmemPasses],
                                int prefetch_batch_idx) {
            if (_blk < 0 || _blk >= end_block_idx) {
                CUTLASS_PRAGMA_UNROLL
                for (int p = 0; p < T::kGmemPasses; ++p) _out[p] = -1;
                return;
            }
            int _eff;
            int _index_count;
            const int *_base;
            if constexpr (!ALLOW_EXTRA) {
                _eff = _blk;
                _index_count = params.topk;
                _base = hs64_query_indices<false>(params)
                    + static_cast<int64_t>(prefetch_batch_idx) *
                        params.indices_batch_stride
                    + _eff * T::kBlockN;
            } else {
                bool _use_extra =
                    (ori_block_max >= 0) && (_blk >= ori_block_max);
                _eff = _use_extra ? (_blk - ori_block_max) : _blk;
                _index_count = _use_extra ? params.extra_topk : params.topk;
                _base = _use_extra
                    ? (hs64_query_indices<true>(params)
                       + static_cast<int64_t>(prefetch_batch_idx) *
                           params.extra_indices_batch_stride
                       + _eff * T::kBlockN)
                    : (hs64_query_indices<false>(params)
                       + static_cast<int64_t>(prefetch_batch_idx) *
                           params.indices_batch_stride
                       + _eff * T::kBlockN);
            }
            static_assert(T::kBlockN == 64 && T::kGmemPasses == 2,
                          "WI_V2 XOR4 one-pass metadata requires M64");
            const int _lane = idx_in_warpgroup & 31;
            const int _warp = idx_in_warpgroup >> 5;
            const int _pair = _lane >> 3;
            const int _pass = (_lane >> 2) & 1;
            if constexpr (T::kGuardIndices) {
                const int _token = _warp * 4 + _pair + _pass * 32;
                _out[0] = _eff * kBlockN + _token < _index_count
                    ? __ldg(_base + _token) : -1;
            } else {
                _out[0] = __ldg(_base + _warp * 4 + _pair + _pass * 32);
            }
            _out[1] = -1;
        };
        const bool initial_tokens_ready = next_packed_even_active && batch_idx != begin_idx;
        if (initial_tokens_ready) {
            // Both token masks were published by the preceding row's raw copies.
        } else if constexpr (kSingleKPair) {
            if (warpgroup_idx == 0) prefetch_tok(0, pre_token_idx0, batch_idx);
            else prefetch_tok(1, pre_token_idx1, batch_idx);
        } else if (warpgroup_idx == 0) {
            // WG0: prolog loads block0 (uses idx0), main loop first loads nxt_block0=block2, nxt_block1=block3
            // idx0: prefetch block0 (prolog), will be updated to block2 by prolog load
            // idx1: prefetch block3 (first main loop nxt_block1)
            prefetch_tok(start_block_idx, pre_token_idx0, batch_idx);
            prefetch_tok(start_block_idx + 3, pre_token_idx1, batch_idx);
        } else {
            // WG1: prolog loads block1 (uses idx1), main loop first loads nxt_block1=block3, nxt_block0=block2
            // idx1: prefetch block1 (prolog), will be updated to block3 by prolog load
            // idx0: prefetch block2 (first main loop nxt_block0)
            if (with_odd) prefetch_tok(start_block_idx + 1, pre_token_idx1, batch_idx);
            if constexpr (!kHs64V32PackedEven<T>) {
                prefetch_tok(start_block_idx + 2, pre_token_idx0, batch_idx);
            }
        }


        // Sparse decode treats
        // every kv token in [0, seqlen_k) as candidate; mask is driven by
        // smem_valid_indices in wg{0,1}_bunch_0.

        Tensor cur_sK0 = sK(_, _, 0);
        Tensor cur_sK1 = sK(_, _, 1);
        Tensor nxt_sK0 = sK(_, _, 0);
        uint8_t* next_packed_even = nullptr;
        if constexpr (kSwaPairedSoftmax)
            next_packed_even = reinterpret_cast<uint8_t*>(plan.smem_even_high.data());
        // Retired P starts with the two warpgroup-local normalization slices.
        auto* next_packed_scales = reinterpret_cast<uint8_t*>(plan.smem_sP.data()) +
            2 * T::kBlockM * sizeof(float);

        // Cross-WG prolog: each block's K split across two sK buffers.
        // Block 0: tiles 0-3 → buf 0 (cur_sK0), tiles 4-8 → buf 1 (cur_sK1)
        // Block 1: tiles 0-3 → buf 1 (cur_sK1), tiles 4-8 → buf 0 (cur_sK0)
        // smem_valid_indices uses 4 bufs: WG0 bufs 0/1, WG1 bufs 2/3 (alternating)
        // Prolog blocks become "current" in first iteration, so use softmax bufs.
        int prolog_vi_wg0 = (start_block_idx / 2) % 2;       // 0 or 1
        int prolog_vi_wg1 = 2 + (start_block_idx / 2) % 2;    // 2 or 3
        constexpr int kNumTiles = T::kNumKTiles;
        constexpr bool kMergedPackedFp8Prolog = T::kArch == 89 && !T::kExtraFP4 &&
            !T::kHasExtraKTile &&
            ((T::kV41FP8 && kPackedMain<T> != 0) || kV40CompleteQueries<T>);
        if constexpr (kV40FixedMain128<T>) {
            static_assert(kMergedPackedFp8Prolog && T::kUseEvenHighBank && kNumTiles == 8);
            // Both halves are ready before the same two local commits (WG0)
            // or the local-high commit and low mbarrier arrival (WG1).
            if (warpgroup_idx == 0) {
                hs64_load_packed_fp8_prolog<true, T>(
                    params, cur_sK0, batch_idx, 0, 2 * kBlockN, &barriers_K0[0],
                    idx_in_warpgroup, -1, smem_valid_indices, prolog_vi_wg0,
                    pre_token_idx0, 2, 2, 0);
            } else {
                hs64_load_packed_fp8_prolog<false, T>(
                    params, cur_sK1, batch_idx, 1, 2 * kBlockN, &barriers_K1[0],
                    idx_in_warpgroup, -1, smem_valid_indices, prolog_vi_wg1,
                    pre_token_idx1, 2, 2, 0);
            }
        } else if constexpr (kSingleKPair) {
            static_assert(kNumTiles == 8);
            auto load_pair_half = [&](auto& buffer, auto even, int* tokens, int vi,
                                      __mbarrier_t* barriers) {
                constexpr bool kEven = decltype(even)::value;
                constexpr int kBlock = kEven ? 0 : 1;
                InputT* pointers[T::kGmemPasses];
                bool valid[T::kGmemPasses];
                // S=0 publishes validity. The high and low loads consume the
                // same two token pointers and retain their separate commits.
                compute_K_addr_bf16<0, false, T>(params, batch_idx, kBlock, 2 * kBlockN,
                    idx_in_warpgroup, -1, smem_valid_indices, vi, tokens, 0, pointers, valid);
                issue_K_load_bf16<T::kStage1KTiles, kNumTiles, false, T,
                                 false, !kEven || T::kUseEvenHighBank>(
                    params, buffer, batch_idx, kBlock, 2 * kBlockN, &barriers[1],
                    idx_in_warpgroup, -1, pointers, valid, tokens, 2, 2, 0);
                issue_K_load_bf16<0, T::kStage1KTiles, false, T, false, kEven>(
                    params, buffer, batch_idx, kBlock, 2 * kBlockN, &barriers[0],
                    idx_in_warpgroup, -1, pointers, valid, tokens, 2, 2, 0);
            };
            if (warpgroup_idx == 0) {
                load_pair_half(cur_sK0, std::true_type{}, pre_token_idx0, prolog_vi_wg0, barriers_K0);
            } else {
                load_pair_half(cur_sK1, std::false_type{}, pre_token_idx1, prolog_vi_wg1, barriers_K1);
            }
        } else {
            if (warpgroup_idx == 0) {
                if (start_block_idx < end_block_idx) {
                    // wg0 loads block 0: stage 1 (tiles 0-3 → buf 0) + stage 2 (tiles 4-8 → buf 1)

                    auto vi_wg0 = smem_valid_indices(prolog_vi_wg0, _);

                    bool used_prefetch = false;
                    if constexpr (kSwaPairedSoftmax) {
                        if (next_packed_even_active && batch_idx != begin_idx) {
                            // Invalid raw payloads and scales were zero-filled by the producer.
                            bool valid[T::kGmemPasses] = {true, true};
                            auto tile4 = local_tile(cur_sK0, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
                            auto high = make_tensor(tile4.data(), typename T::SmemLayoutKHigh4{});
                            hs64_finish_v41_fp8_even_low<T>(next_packed_even, next_packed_scales,
                                cur_sK0, high, idx_in_warpgroup, valid);
                            hs64_finish_v41_fp8_even_high<T>(next_packed_even, next_packed_scales,
                                cur_sK0, high, idx_in_warpgroup, valid);
                            FLASH_MLA_PIPE_COMMIT();
                            used_prefetch = true;
                        }
                    }
                    if constexpr (!ALLOW_EXTRA) {
                        if (!used_prefetch && (batch_idx == begin_idx || !next_wg0_high_active)) {
                            load_K_tiles_bf16<
                                T::kStage1KTiles, 8, false, T, false, T::kUseEvenHighBank>(
                                params, cur_sK0, batch_idx, start_block_idx,
                                seqlen_k, &barriers_K0[1], idx_in_warpgroup,
                                ori_block_max, smem_valid_indices, prolog_vi_wg0,
                                pre_token_idx0, start_block_idx + 2,
                                end_block_idx, extra_seqlen_k);
                        }
                        if (!used_prefetch) {
                            load_K_tiles_bf16<
                                0, T::kStage1KTiles, false, T, true, true>(
                                params, cur_sK0, batch_idx, start_block_idx,
                                seqlen_k, &barriers_K0[0], idx_in_warpgroup,
                                ori_block_max, smem_valid_indices, prolog_vi_wg0,
                                pre_token_idx0, start_block_idx + 2,
                                end_block_idx, extra_seqlen_k);
                        }
                    } else if constexpr (kMergedPackedFp8Prolog) {
                        hs64_load_packed_fp8_prolog<true, T>(
                            params, cur_sK0, batch_idx, start_block_idx,
                            seqlen_k, &barriers_K0[0], idx_in_warpgroup,
                            ori_block_max, smem_valid_indices, prolog_vi_wg0,
                            pre_token_idx0, start_block_idx + 2,
                            end_block_idx, extra_seqlen_k);
                    } else {
                        load_K_tiles_bf16<
                            T::kStage1KTiles, 8, true, T, false, T::kUseEvenHighBank>(
                            params, cur_sK0, batch_idx, start_block_idx,
                            seqlen_k, &barriers_K0[1], idx_in_warpgroup,
                            ori_block_max, smem_valid_indices, prolog_vi_wg0,
                            pre_token_idx0, start_block_idx + 2,
                            end_block_idx, extra_seqlen_k);
                        load_K_tiles_bf16<0, T::kStage1KTiles, true, T, true, true>(
                            params, cur_sK0, batch_idx, start_block_idx,
                            seqlen_k, &barriers_K0[0], idx_in_warpgroup,
                            ori_block_max, smem_valid_indices, prolog_vi_wg0,
                            pre_token_idx0, start_block_idx + 2,
                            end_block_idx, extra_seqlen_k);
                    }

                }
            } else {
                if (with_odd && start_block_idx + 1 < end_block_idx) {
                    // wg1 loads block 1: stage 1 (tiles 0-3 → buf 1) + stage 2 (tiles 4-8 → buf 0)

                    auto vi_wg1 = smem_valid_indices(prolog_vi_wg1, _);

                    if constexpr (!ALLOW_EXTRA) {
                        bool used_prefetch = false;
                        if constexpr (kSwaPairedSoftmax && !kSwaAllShort) {
                            if (next_packed_even_active && batch_idx != begin_idx) {
                                bool valid[T::kGmemPasses] = {true, true};
                                auto tile4 = local_tile(cur_sK1, Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
                                auto high = make_tensor(tile4.data(), typename T::SmemLayoutKHigh4{});
                                auto* packed = reinterpret_cast<uint8_t*>(cute::raw_pointer_cast(cur_sK1.data()));
                                auto* scales = next_packed_scales + T::kBlockN * 16;
                                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                                hs64_shared_exchange_sync<T>(7, 256);
                                // High input must retire before the low BF16 image overwrites raw bytes.
                                hs64_finish_v41_fp8_even_high<T, 7>(packed, scales, cur_sK1, high,
                                    idx_in_warpgroup, valid);
                                hs64_finish_v41_fp8_even_low<T, 7, true>(packed, scales, cur_sK1, high,
                                    idx_in_warpgroup, valid);
                                cutlass::arch::cpasync_barrier_arrive_noinc(&barriers_K1[0]);
                                used_prefetch = true;
                            }
                        }
                        if (!used_prefetch) {
                            load_K_tiles_bf16<
                                T::kStage1KTiles, kNumTiles, false, T, false, true>(
                                params, cur_sK1, batch_idx, start_block_idx + 1,
                                seqlen_k, &barriers_K1[1], idx_in_warpgroup,
                                ori_block_max, smem_valid_indices, prolog_vi_wg1,
                                pre_token_idx1, start_block_idx + 3,
                                end_block_idx, extra_seqlen_k);
                            load_K_tiles_bf16<
                                0, T::kStage1KTiles, false, T>(
                                params, cur_sK1, batch_idx, start_block_idx + 1,
                                seqlen_k, &barriers_K1[0], idx_in_warpgroup,
                                ori_block_max, smem_valid_indices, prolog_vi_wg1,
                                pre_token_idx1, start_block_idx + 3,
                                end_block_idx, extra_seqlen_k);
                        }
                    } else if constexpr (kMergedPackedFp8Prolog) {
                        hs64_load_packed_fp8_prolog<false, T>(
                            params, cur_sK1, batch_idx, start_block_idx + 1,
                            seqlen_k, &barriers_K1[0], idx_in_warpgroup,
                            ori_block_max, smem_valid_indices, prolog_vi_wg1,
                            pre_token_idx1, start_block_idx + 3,
                            end_block_idx, extra_seqlen_k);
                    } else {
                        load_K_tiles_bf16<
                            T::kStage1KTiles, kNumTiles, true, T, false, true>(
                            params, cur_sK1, batch_idx, start_block_idx + 1,
                            seqlen_k, &barriers_K1[1], idx_in_warpgroup,
                            ori_block_max, smem_valid_indices, prolog_vi_wg1,
                            pre_token_idx1, start_block_idx + 3,
                            end_block_idx, extra_seqlen_k);
                        load_K_tiles_bf16<0, T::kStage1KTiles, true, T>(
                            params, cur_sK1, batch_idx, start_block_idx + 1,
                            seqlen_k, &barriers_K1[0], idx_in_warpgroup,
                            ori_block_max, smem_valid_indices, prolog_vi_wg1,
                            pre_token_idx1, start_block_idx + 3,
                            end_block_idx, extra_seqlen_k);
                    }

                }
            }
        }

        if constexpr (kWaitQBeforePrologBarrier) {
            // The prolog barrier publishes the prepared Q and both K buffers.
            while(!cutlass::arch::test_wait(barrier_Q, cur_phase_Q, 1)) {
                kernel_sleep_ns();
            }
            cur_phase_Q ^= 1u;
            if constexpr (Hs64HasFusedHooks<T>::value) {
                T::template finish_fused_q<T>(params, batch_idx, sQ, tidx);
            }
        }

        // Initialize the CTA-owned softmax max state before the existing prolog
        // barrier so both warpgroups observe it before entering the mainloop.
        if (threadIdx.x < size(sM)) {
            sM[threadIdx.x] = MAX_INIT_VAL_SM;
        }

        // CTA-wide barrier after prolog loads and sM initialization.
        // Each warpgroup's prolog K load uses a warpgroup-internal sync: the
        // prolog K load only did a 256-thread bar.sync, which
        // covers intra-wg visibility. The remote PV GEMM below reads V from the
        // OTHER wg's K buffer, and on PPU only barrier 0 makes that visible
        // (__threadfence_block is a no-op), so skipping it races.
        __syncthreads();

        float2 fused_q_norm{};
        if constexpr (Hs64HasFusedHooks<T>::value) {
            if constexpr (T::kCacheRms) {
                // Q and all RMS partials were published by the prolog barrier.
                fused_q_norm = T::load_rms(params, idx_in_warpgroup);
            }
        }
        Tensor rO = partition_fragment_C((typename T::TiledMmaPV){}, Shape<Int<T::BLOCK_SIZE_M>, Int<T::kHeadDimV / 2>>{});	// ((2, 2, 32), 1, 1)
        float rL[2];
        rL[0] = rL[1] = 0.0f;

        // Clear buffers
        cute::fill(rO, 0.);
        if constexpr (!kWaitQBeforePrologBarrier) {
            while(!cutlass::arch::test_wait(barrier_Q, cur_phase_Q, 1)) {
                kernel_sleep_ns();
            }
            if constexpr (T::kHasExtraKTile) {
                cur_phase_Q = (cur_phase_Q + 1) & 1;
            } else {
                cur_phase_Q ^= 1u;
            }
            if constexpr (Hs64HasFusedHooks<T>::value) {
                T::template finish_fused_q<T>(params, batch_idx, sQ, tidx);
            }
        }


        // rQ8 holds the cached last Q tile. It must carry the TiledMma's
        // own A-fragment layout -- (8,1) gives 32 elements per thread, (4,2) only
        // 16 -- so allocate it from partition_fragment_A rather than hard-coding
        // the (8,1) shape.
        //
        // D512 caches tile7 here. D576 deliberately leaves Q8 in sQ because
        // its raw Q4..Q7 cubes are the alternate even-high K/V bank.
        typename T::TiledMma tiled_mma_rQ8;
        auto thr_mma_rQ8 = tiled_mma_rQ8.get_thread_slice(idx_in_warpgroup % T::kMmaThreads);
        auto make_rQ8 = [&]() {
            if constexpr (T::kCacheLastQTile) {
                return thr_mma_rQ8.partition_fragment_A(
                    local_tile(sQ, Shape<Int<T::kBlockM>, _64>{},
                               Coord<_0, Int<T::kCachedQTile>>{}));
            } else {
                return thr_mma_rQ8.partition_fragment_A(
                    local_tile(sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, _0>{}));
            }
        };
        Tensor rQ8 = make_rQ8();
        // Load once per batch and reuse it across every QK in both warpgroups.
        if constexpr (T::kCacheLastQTile) {
            retrieve_q_tile<T, T::kCachedQTile>(rQ8, sQ, idx_in_warpgroup);
        } else {
            cute::clear(rQ8);
        }

        // The active d512 path also keeps tile6 resident. The placeholder tensor
        // is never read on other paths, so it should compile away there.
        Tensor rQ6 = thr_mma_rQ8.partition_fragment_A(
            local_tile(sQ, Shape<Int<T::kBlockM>, _64>{},
                       Coord<_0, Int<T::kCachedPrevQTile>>{}));
        if constexpr (T::kCachePrevQTile) {
            retrieve_q_tile<T, T::kCachedPrevQTile>(rQ6, sQ, idx_in_warpgroup);
        }

        // Tile4 is the first high-half Q tile consumed after its K wait.
        Tensor rQ4 = thr_mma_rQ8.partition_fragment_A(
            local_tile(sQ, Shape<Int<T::kBlockM>, _64>{},
                       Coord<_0, Int<T::kCachedFirstHighQTile>>{}));
        if constexpr (T::kCacheFirstHighQTile) {
            retrieve_q_tile<T, T::kCachedFirstHighQTile>(rQ4, sQ, idx_in_warpgroup);
        }

        // D576 preserves all Q operands whose raw cubes become the alternate
        // high bank. These tensors compile away for D512, which retains its
        // existing transient Q5/shared-Q6 path.
        Tensor rQ5 = thr_mma_rQ8.partition_fragment_A(
            local_tile(sQ, Shape<Int<T::kBlockM>, _64>{},
                       Coord<_0, Int<5>>{}));
        Tensor rQmid6 = thr_mma_rQ8.partition_fragment_A(
            local_tile(sQ, Shape<Int<T::kBlockM>, _64>{},
                       Coord<_0, Int<6>>{}));
        if constexpr (T::kCacheD576MiddleQTiles) {
            retrieve_q_tile<T, 5>(rQ5, sQ, idx_in_warpgroup);
            retrieve_q_tile<T, 6>(rQmid6, sQ, idx_in_warpgroup);
        }

        // SM80 reuses Q0 across KV blocks rather than issuing four TSM loads
        // in every low-half QK. Other architectures eliminate this fragment.
        Tensor rQlow0 = thr_mma_rQ8.partition_fragment_A(
            local_tile(sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, _0>{}));
        if constexpr (T::kArch == 80) {
            retrieve_rP_from_sP<T>(rQlow0,
                local_tile(sQ, Shape<Int<T::kBlockM>, _64>{}, Coord<_0, _0>{}),
                idx_in_warpgroup);
        }

        if constexpr (T::kParkQ5Fragment && kFixedPrefillBlocks != 2) {
            // Initial QK still uses raw Q5. The first CTA bar3 publishes
            // this image and retires both WGs' remaining raw-Q readers.
            if (warpgroup_idx == 0 && idx_in_warpgroup < 128) {
                Tensor parked_q5 = thr_mma_rQ8.partition_fragment_A(
                    local_tile(sQ, Shape<Int<T::kBlockM>, _64>{},
                               Coord<_0, Int<5>>{}));
                retrieve_q_tile<T, 5>(parked_q5, sQ, idx_in_warpgroup);
                hs64_park_q5_fragment<T, true>(
                    parked_q5, sQ, idx_in_warpgroup);
            }
        }

        if constexpr (kSharedPairMax) {
            static_assert(T::kBlockM == 64 && T::kAtomLayoutM == 4 &&
                          T::kAtomLayoutN == 2 && T::kUseEvenHighBank &&
                          !T::kHasExtraKTile && !T::kParkQ5Fragment);
            constexpr bool kOdd = !kSwaAllShort;
            const bool narrow_swa_tail = kSwaPairedSoftmax && kOdd && seqlen_k <= T::kBlockN + 16;
            Tensor rP = partition_fragment_C(tiled_mma,
                Shape<Int<T::kBlockM>, Int<T::kBlockN>>{});
            cute::clear(rP);
            const bool active = kOdd || warpgroup_idx == 0;
            float partial_max[2] = {MAX_INIT_VAL, MAX_INIT_VAL};
            if (active) {
                if (warpgroup_idx == 0) {
                    warpgroup_cooperative_qkt_gemm<T, 1, false, true>(
                        sQ, cur_sK0, cur_sK0, rP, rQ8, rQ6, rQ4, rQlow0,
                        barriers_K0, cur_phase_K0, idx_in_warpgroup);
                } else {
                    warpgroup_cooperative_qkt_gemm<T, 1, true>(
                        sQ, cur_sK1, cur_sK1, rP, rQ8, rQ6, rQ4, rQlow0,
                        barriers_K1, cur_phase_K1, idx_in_warpgroup, [] {}, narrow_swa_tail);
                }

                T::template scale_fused_scores<T>(rP, idx_in_warpgroup, fused_q_norm);
                const unsigned no_valid_preload[2] = {};
                wg1_bunch_0_pre_crosscut<T, false, false>(
                    partial_max, rP, params.scale_softmax_log2, idx_in_warpgroup,
                    smem_valid_indices, warpgroup_idx == 0 ? prolog_vi_wg0 : prolog_vi_wg1,
                    smem_cross_n_reduction, no_valid_preload);
            }

            static_assert(offsetof(SharedMemoryPlan, smem_cross_n_reduction) % alignof(float2) == 0);
            constexpr int pairs_per_group = T::kBlockM / 2;
            const int lane = idx_in_warpgroup & 31;
            const int warp_m = (idx_in_warpgroup / 32) % T::kAtomLayoutM;
            const int warp_n = idx_in_warpgroup / (32 * T::kAtomLayoutM);
            const int row0 = get_AorC_row_idx<T::kAtomLayoutM>(0, idx_in_warpgroup);
            const int row_pair = 8 * warp_m + (lane >> 2);
            auto* max_pairs = reinterpret_cast<float2*>(smem_cross_n_reduction);
            const bool leader = (lane & 3) == 0;
            if (leader) {
                max_pairs[(2 * warpgroup_idx + warp_n) * pairs_per_group + row_pair] =
                    make_float2(partial_max[0], partial_max[1]);
            }
            if constexpr (kOdd) {
                __ppu_barrier_sync(0, T::NUM_THREADS, 15u);
            } else if (warpgroup_idx == 0) {
                __ppu_barrier_sync(7, T::NUM_THREADS / 2, 15u);
            }

            // The two rows of each group are adjacent in the published tile.
            if (active) {
                float row_max_pair[2] = {MAX_INIT_VAL_SM, MAX_INIT_VAL_SM};
                if (leader) {
                    const int peer_n = (2 * warpgroup_idx + (1 - warp_n)) * pairs_per_group + row_pair;
                    const int peer_wg = 2 * (1 - warpgroup_idx) * pairs_per_group + row_pair;
                    const float2 local_peer = max_pairs[peer_n];
                    const float scale = params.scale_softmax_log2;
                    const float local0 = max(partial_max[0], local_peer.x) * scale;
                    const float local1 = max(partial_max[1], local_peer.y) * scale;
                    if constexpr (kOdd) {
                        const float2 remote0 = max_pairs[peer_wg];
                        const float2 remote1 = max_pairs[peer_wg + pairs_per_group];
                        const float other0 = max(remote0.x, remote1.x) * scale;
                        const float other1 = max(remote0.y, remote1.y) * scale;
                        row_max_pair[0] = max(row_max_pair[0], max(local0, other0));
                        row_max_pair[1] = max(row_max_pair[1], max(local1, other1));
                    } else {
                        row_max_pair[0] = max(row_max_pair[0], local0);
                        row_max_pair[1] = max(row_max_pair[1], local1);
                    }
                    if (warpgroup_idx == 0 && warp_n == 0) {
                        sM(row0) = row_max_pair[0];
                        sM(row0 + 8) = row_max_pair[1];
                    }
                }
                Tensor rPb = make_tensor<InputT>(rP.layout());
                CUTLASS_PRAGMA_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    const int row = row0 + 8 * mi;
                    const float row_max = __shfl_sync(0xffffffff, row_max_pair[mi], lane & ~3);
                    float row_sum = 0.0f;
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 2 * mi; i < size(rP); i += 4) {
                        const float p0 = exp2f(hs64_acc<T>(rP, i) - row_max);
                        const float p1 = exp2f(hs64_acc<T>(rP, i + 1) - row_max);
                        hs64_acc<T>(rPb, i) = InputT(p0);
                        hs64_acc<T>(rPb, i + 1) = InputT(p1);
                        row_sum += p0 + p1;
                    }
                    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
                    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
                    if ((lane & 3) == 0) {
                        if (warp_n == 0) {
                            sL_reduction_wksp[128 * warpgroup_idx + row] = row_sum;
                        } else if (warpgroup_idx == 0) {
                            sScale0(row) = row_sum;
                        } else {
                            sScale1(row) = row_sum;
                        }
                    }
                }

                Tensor local_p = warpgroup_idx == 0 ? sP0 : sP1;
                save_rP1_to_sP<T>(rPb, local_p, idx_in_warpgroup);
            }
            // The CTA barrier publishes both BF16 P tiles and all sum
            // partials. Each WG can now issue its two PV products.
            __ppu_barrier_sync(0, T::NUM_THREADS, 15u);
            auto v0 = make_tensor(cur_sK0.data(), typename T::SmemLayoutVDirect{});
            auto v1 = make_tensor(cur_sK1.data(), typename T::SmemLayoutVDirect{});
            const int wg_idx = __builtin_ppu_to_uniform_b32(idx_in_warpgroup / 32);
            if (warpgroup_idx == 0) {
                auto v0_left = get_half_V<T, 0>(v0);
                auto v1_left = get_half_V<T, 0>(v1);
                if constexpr (kSwaPairedSoftmax) {
                    warpgroup_cooperative_pv_gemm_remoteP<T>(
                        sP0, v0_left, rO, idx_in_warpgroup, wg_idx);
                    if constexpr (kOdd) {
                        warpgroup_cooperative_pv_gemm_remoteP<T>(
                            sP1, v1_left, rO, idx_in_warpgroup, wg_idx,
                            Hs64NoPvPrimedWork{}, narrow_swa_tail);
                    }
                } else {
                    warpgroup_cooperative_pv_gemm_remoteP<T>(
                        sP0, v0_left, rO, idx_in_warpgroup, wg_idx,
                        Hs64NoPvPrimedWork{}, false, &sP1, &v1_left);
                }
            } else {
                auto v1_right = get_half_V<T, 1>(v1);
                auto v0_high = local_tile(cur_sK0,
                    Shape<Int<T::kBlockN>, _64>{}, Coord<_0, Int<4>>{});
                auto v0_right = make_tensor(v0_high.data(), typename T::SmemLayoutVtHigh4{});
                if constexpr (kSwaPairedSoftmax) {
                    if constexpr (kOdd) {
                        warpgroup_cooperative_pv_gemm_remoteP<T>(
                            sP1, v1_right, rO, idx_in_warpgroup, wg_idx,
                            Hs64NoPvPrimedWork{}, narrow_swa_tail);
                    }
                    warpgroup_cooperative_pv_gemm_remoteP<T>(
                        sP0, v0_right, rO, idx_in_warpgroup, wg_idx);
                } else {
                    warpgroup_cooperative_pv_gemm_remoteP<T>(
                        sP1, v1_right, rO, idx_in_warpgroup, wg_idx,
                        Hs64NoPvPrimedWork{}, false, &sP0, &v0_right);
                }
            }
            if (tidx < 2 * T::kBlockM) {
                const int row = tidx % T::kBlockM;
                const bool first_wg = tidx < T::kBlockM;
                const int sum_idx = row + (first_wg ? 0 : 128);
                if (!kOdd && !first_wg)
                    sL_reduction_wksp[sum_idx] = 0.0f;
                else
                    sL_reduction_wksp[sum_idx] += first_wg ? sScale0(row) : sScale1(row);
            }
        } else if (warpgroup_idx == 0) {
            // Warpgroup 0
            Tensor rP0 = partition_fragment_C(tiled_mma, Shape<Int<T::BLOCK_SIZE_M>, Int<T::kBlockN>>{});  // MMA, MMA_M, MMA_K
            const int wg_idx = __builtin_ppu_to_uniform_b32(idx_in_warpgroup / 32);

            // Issue P0 = Q @ K0^T, wait
            // Guard on block range, not seqlen_k.  When
            // seqlen_k=0 but extra blocks exist, block 0 is a valid extra
            // block that must participate in QK GEMM.
            if (start_block_idx < end_block_idx) {

                cute::clear(rP0);

                warpgroup_cooperative_qkt_gemm<T, 1, false, true>(sQ, cur_sK0, cur_sK0, rP0, rQ8, rQ6, rQ4, rQlow0, barriers_K0, cur_phase_K0, idx_in_warpgroup);

            }

            // Precomputed K addresses for SIMT/TC overlap
            InputT* precomp_ptr0[T::kGmemPasses] = {};
            InputT* precomp_ptr1[T::kGmemPasses] = {};
            bool precomp_valid0[T::kGmemPasses] = {};
            bool precomp_valid1[T::kGmemPasses] = {};

            // Precompute initial addresses for first iteration

            int first_vi_preload_wg0 = 1 - (start_block_idx / 2) % 2;
            int first_vi_preload_wg1 = 3 - (start_block_idx / 2) % 2;
            if constexpr (kFixedPrefillBlocks != 2) {
            if constexpr (!ALLOW_EXTRA) {
                compute_K_addr_bf16<0, false, T, kHs64V32PackedEven<T>>(
                    params, batch_idx, start_block_idx + 2, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices,
                    first_vi_preload_wg0, pre_token_idx0, extra_seqlen_k,
                    precomp_ptr0, precomp_valid0);
                compute_K_addr_bf16<0, false, T>(
                    params, batch_idx, start_block_idx + 3, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices,
                    first_vi_preload_wg1, pre_token_idx1, extra_seqlen_k,
                    precomp_ptr1, precomp_valid1);
            } else if constexpr (ALLOW_EXTRA) {
                bool init_load_extra =
                    (ori_block_max >= 0) &&
                    (start_block_idx + 2 >= ori_block_max);
                compute_K_addr_bf16_dynamic<0, T>(
                    params, batch_idx, start_block_idx + 2, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices,
                    first_vi_preload_wg0, pre_token_idx0, extra_seqlen_k,
                    precomp_ptr0, precomp_valid0, init_load_extra);
                compute_K_addr_bf16_dynamic<0, T>(
                    params, batch_idx, start_block_idx + 3, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices,
                    first_vi_preload_wg1, pre_token_idx1, extra_seqlen_k,
                    precomp_ptr1, precomp_valid1, init_load_extra);
            }

            }

            // The prolog even block always resides in buf0. Toggle only after a
            // normal iteration has produced and consumed a real next-even high.
            uint32_t even_high_in_scratch = 0;

            #define LAUNCH_WG0_SUBROUTINE(Step, IS_BLK0_LAST, IS_BLK1_LAST, NEXT_EXTRA)    \
                wg0_subroutine<Step, IS_BLK0_LAST, IS_BLK1_LAST, NEXT_EXTRA>(                \
                sQ, cur_sK0, cur_sK1, nxt_sK0, sP0, sP1, sM, sScale0, sScale1, rQ8, rQ6, rQ4, rQ5, rQmid6, rQlow0, \
                rP0, rO, rL,                                     \
                barriers_K0, barriers_K1, cur_phase_K0, even_high_in_scratch, params, fused_q_norm, \
                seqlen_k, block_idx, end_block_idx, idx_in_warpgroup, wg_idx, \
                batch_idx, ori_block_max, smem_valid_indices,                         \
                pre_token_idx0,                                \
                pre_token_idx1,                                \
                extra_seqlen_k,                                                      \
                precomp_ptr0, precomp_ptr1, precomp_valid0, precomp_valid1, smem_cross_n_reduction);          \

            int block_idx = start_block_idx;
            if constexpr (kFixedPrefillBlocks == 4) {
                LAUNCH_WG0_SUBROUTINE(T, false, false, false);
                block_idx = 2;
            } else {
            if constexpr (kPackedMain<T> != 0 && ALLOW_EXTRA) {
                // +2/+3 is still FP8 only for the first pair of a long main row.
                if constexpr (kPackedMain<T> == 256) {
                    if (ori_block_max == 4 && block_idx < end_block_idx - 2) {
                        LAUNCH_WG0_SUBROUTINE(T, false, false, true);
                        block_idx += 2;
                    }
                }
                block_idx = hs64_visit_packed_kv_pairs(block_idx, end_block_idx, [&](int block_idx) {
                    LAUNCH_WG0_SUBROUTINE(Hs64PackedExtraStep<T>, false, false, true);
                });
            } else if constexpr (!ALLOW_EXTRA) {
                #pragma unroll 1
                for (; block_idx < end_block_idx - 2; block_idx += 2) {
                    LAUNCH_WG0_SUBROUTINE(T, false, false, false);
                }
            } else {
                // 3-phase loop: NEXT_EXTRA controls prefetch/compute cache.
                int p1_end = min(
                    ori_block_max >= 0 ? ori_block_max - 4
                                       : end_block_idx - 2,
                    end_block_idx - 2);
                #pragma unroll 1
                for (; block_idx < p1_end; block_idx += 2) {
                    LAUNCH_WG0_SUBROUTINE(T, false, false, false);
                }
                #pragma unroll 1
                for (; block_idx < end_block_idx - 2; block_idx += 2) {
                    LAUNCH_WG0_SUBROUTINE(T, false, false, true);
                }
            }
            }
            // Both warpgroups still compute their half of P0's PV for a short row.
            if (with_odd) {
                LAUNCH_WG0_SUBROUTINE(T, false, true, false);
            } else if constexpr (kHs64SkipEmptyOddPrefill<T>) {
                LAUNCH_WG0_SUBROUTINE(T, true, true, false);
            }
        } else {
            // Warpgroup 1
            Tensor rP1 = partition_fragment_C(tiled_mma, Shape<Int<T::BLOCK_SIZE_M>, Int<T::kBlockN>>{});  // MMA, MMA_M, MMA_K
            const int wg_idx = __builtin_ppu_to_uniform_b32(idx_in_warpgroup / 32);

            if (with_odd && start_block_idx + 1 < end_block_idx) {

                warpgroup_cooperative_qkt_gemm<T, 1, true>(sQ, cur_sK1, cur_sK1, rP1, rQ8, rQ6, rQ4, rQlow0, barriers_K1, cur_phase_K1, idx_in_warpgroup);

            } else {
                // When wg1 has no initial K block, rP1 must be zero-
                // initialized.  Otherwise wg1_subroutine runs softmax on garbage
                // registers, producing corrupt rL that contaminates the final output
                // via the cross-warpgroup rL reduction.
                cute::clear(rP1);
            }

            // Precomputed K addresses for SIMT/TC overlap (WG1)
            InputT* precomp_ptr0_wg1[T::kGmemPasses] = {};
            InputT* precomp_ptr1_wg1[T::kGmemPasses] = {};
            bool precomp_valid0_wg1[T::kGmemPasses] = {};
            bool precomp_valid1_wg1[T::kGmemPasses] = {};

            // Precompute initial addresses for first iteration

            if constexpr (kFixedPrefillBlocks != 2) {
            if constexpr (!ALLOW_EXTRA) {
                compute_K_addr_bf16<4, false, T, kHs64V32PackedEven<T>>(
                    params, batch_idx, start_block_idx + 3, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices, 0,
                    pre_token_idx1, extra_seqlen_k, precomp_ptr0_wg1,
                    precomp_valid0_wg1);
                if constexpr (!kHs64V32PackedEven<T>) {
                    compute_K_addr_bf16<4, false, T>(
                        params, batch_idx, start_block_idx + 2, seqlen_k,
                        idx_in_warpgroup, ori_block_max, smem_valid_indices, 0,
                        pre_token_idx0, extra_seqlen_k, precomp_ptr1_wg1,
                        precomp_valid1_wg1);
                }
            } else if constexpr (ALLOW_EXTRA) {
                bool init_load_extra =
                    (ori_block_max >= 0) &&
                    (start_block_idx + 3 >= ori_block_max);
                compute_K_addr_bf16_dynamic<4, T>(
                    params, batch_idx, start_block_idx + 3, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices, 0,
                    pre_token_idx1, extra_seqlen_k, precomp_ptr0_wg1,
                    precomp_valid0_wg1, init_load_extra);
                compute_K_addr_bf16_dynamic<4, T>(
                    params, batch_idx, start_block_idx + 2, seqlen_k,
                    idx_in_warpgroup, ori_block_max, smem_valid_indices, 0,
                    pre_token_idx0, extra_seqlen_k, precomp_ptr1_wg1,
                    precomp_valid1_wg1, init_load_extra);
            }

            }

            // Kept independently in each warpgroup; identical loop control and
            // normal-iteration-only toggles keep both uniform states aligned.
            uint32_t even_high_in_scratch = 0;

            unsigned preloaded_valid_words[2] = {};
            if constexpr (T::kIsPrefill && T::kArch == 89 &&
                          T::kHasExtraKTile) {
                // Prolog bar0 publishes the first odd block's validity slot.
                const int first_vi = 2 + ((start_block_idx / 2) & 1);
                const unsigned lane4 = static_cast<unsigned>(idx_in_warpgroup & 3);
                const unsigned warp_n = static_cast<unsigned>(idx_in_warpgroup / 32) /
                                        static_cast<unsigned>(T::kAtomLayoutM);
                const unsigned first_word = warp_n * 4u + (lane4 >> 1);
                if (with_odd) {
                    preloaded_valid_words[0] = smem_valid_indices(first_vi, first_word);
                    preloaded_valid_words[1] = smem_valid_indices(first_vi, first_word + 2u);
                }
            }

            #define LAUNCH_WG1_SUBROUTINE(Step, IS_BLK0_LAST, IS_BLK1_LAST, NEXT_EXTRA)  \
                wg1_subroutine<Step, IS_BLK0_LAST, IS_BLK1_LAST, NEXT_EXTRA>(          \
                sQ, cur_sK0, cur_sK1, nxt_sK0, sP0, sP1, sM, sScale0, sScale1, rQ8, rQ6, rQ4, rQ5, rQmid6, rQlow0, \
                rP1, rO, rL,                                     \
                barriers_K0, barriers_K1, cur_phase_K1, even_high_in_scratch, params, fused_q_norm, \
                seqlen_k, block_idx, end_block_idx, idx_in_warpgroup, wg_idx, \
                batch_idx, ori_block_max, smem_valid_indices,                         \
                pre_token_idx1,                                \
                pre_token_idx0,                                \
                extra_seqlen_k,                                                      \
                precomp_ptr0_wg1, precomp_ptr1_wg1, precomp_valid0_wg1, precomp_valid1_wg1, smem_cross_n_reduction, preloaded_valid_words);  \

            int block_idx = start_block_idx;
            if constexpr (kFixedPrefillBlocks == 4) {
                LAUNCH_WG1_SUBROUTINE(T, false, false, false);
                block_idx = 2;
            } else {
            if constexpr (kPackedMain<T> != 0 && ALLOW_EXTRA) {
                // +2/+3 is still FP8 only for the first pair of a long main row.
                if constexpr (kPackedMain<T> == 256) {
                    if (ori_block_max == 4 && block_idx < end_block_idx - 2) {
                        LAUNCH_WG1_SUBROUTINE(T, false, false, true);
                        block_idx += 2;
                    }
                }
                block_idx = hs64_visit_packed_kv_pairs(block_idx, end_block_idx, [&](int block_idx) {
                    LAUNCH_WG1_SUBROUTINE(Hs64PackedExtraStep<T>, false, false, true);
                });
            } else if constexpr (!ALLOW_EXTRA) {
                #pragma unroll 1
                for (; block_idx < end_block_idx - 2; block_idx += 2) {
                    LAUNCH_WG1_SUBROUTINE(T, false, false, false);
                }
            } else {
                // 3-phase loop: same phase boundaries as WG0.
                int p1_end = min(
                    ori_block_max >= 0 ? ori_block_max - 4
                                       : end_block_idx - 2,
                    end_block_idx - 2);
                #pragma unroll 1
                for (; block_idx < p1_end; block_idx += 2) {
                    LAUNCH_WG1_SUBROUTINE(T, false, false, false);
                }
                #pragma unroll 1
                for (; block_idx < end_block_idx - 2; block_idx += 2) {
                    LAUNCH_WG1_SUBROUTINE(T, false, false, true);
                }
            }
            }
            if (with_odd) {
                LAUNCH_WG1_SUBROUTINE(T, false, true, false);
            } else if constexpr (kHs64SkipEmptyOddPrefill<T>) {
                LAUNCH_WG1_SUBROUTINE(T, true, true, false);
            }
        }

        // Reduce rL across threads within the same warp
        if constexpr (!kSharedPairMax) {
            rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 1);
            rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 2);
            rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 1);
            rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 2);
        }

        int my_row = get_AorC_row_idx<T::kAtomLayoutM>(0, idx_in_warpgroup);

        // Cross-N rL reduction: (4,2) splits the N columns across two N-warps,
        // so each row's rL is the sum of two partials.
        if constexpr (T::kIsCrossCut && !kSharedPairMax) {
            int warp_n_idx = (idx_in_warpgroup / 32) / T::kAtomLayoutM;
            int wg_idx_cn = (int)(threadIdx.x >> 8);
            if constexpr (T::kUsePv2x4) {
                // Each N-warp publishes to its own slot. One pair barrier is
                // sufficient before both sides read and add the partner value.
                int own_slot = (wg_idx_cn * 2 + warp_n_idx) * T::kBlockM + my_row;
                if (idx_in_warpgroup % 4 == 0) {
                    smem_cross_n_reduction[own_slot] = rL[0];
                    smem_cross_n_reduction[own_slot + 8] = rL[1];
                }
                {
                    int _wm = (idx_in_warpgroup / 32) % T::kAtomLayoutM;
                    int _bar_id = 7 + (int)(threadIdx.x >> 8) * 4 + _wm;
                    cutlass::arch::NamedBarrier::sync(
                        64, static_cast<cutlass::arch::ReservedNamedBarriers>(_bar_id));
                }
                if (idx_in_warpgroup % 4 == 0) {
                    int peer_slot = (wg_idx_cn * 2 + (1 - warp_n_idx)) * T::kBlockM + my_row;
                    rL[0] += smem_cross_n_reduction[peer_slot];
                    rL[1] += smem_cross_n_reduction[peer_slot + 8];
                }
            } else
            {
                // Generic path: two addends accumulate into one slot.
                if (idx_in_warpgroup % 4 == 0 && warp_n_idx == 0) {
                    smem_cross_n_reduction[wg_idx_cn * T::kBlockM + my_row] = 0.f;
                    smem_cross_n_reduction[wg_idx_cn * T::kBlockM + my_row + 8] = 0.f;
                }
                {
                    int _wm = (idx_in_warpgroup / 32) % T::kAtomLayoutM;
                    int _bar_id = 7 + (int)(threadIdx.x >> 8) * 4 + _wm;
                    cutlass::arch::NamedBarrier::sync(
                        64, static_cast<cutlass::arch::ReservedNamedBarriers>(_bar_id));
                }
                if (idx_in_warpgroup % 4 == 0) {
                    atomicAdd(&smem_cross_n_reduction[wg_idx_cn * T::kBlockM + my_row], rL[0]);
                    atomicAdd(&smem_cross_n_reduction[wg_idx_cn * T::kBlockM + my_row + 8], rL[1]);
                }
                {
                    int _wm = (idx_in_warpgroup / 32) % T::kAtomLayoutM;
                    int _bar_id = 7 + (int)(threadIdx.x >> 8) * 4 + _wm;
                    cutlass::arch::NamedBarrier::sync(
                        64, static_cast<cutlass::arch::ReservedNamedBarriers>(_bar_id));
                }
                if (idx_in_warpgroup % 4 == 0) {
                    rL[0] = smem_cross_n_reduction[wg_idx_cn * T::kBlockM + my_row];
                    rL[1] = smem_cross_n_reduction[wg_idx_cn * T::kBlockM + my_row + 8];
                }
            }
            {
                int lane = threadIdx.x & 31;
                rL[0] = __shfl_sync(0xffffffff, rL[0], (lane / 4) * 4);
                rL[1] = __shfl_sync(0xffffffff, rL[1], (lane / 4) * 4);
            }
        }

        // Reduce rL across warpgroups. Pre-issue sink loads before the CTA sync.
        float pre_sink0 = 0.0f, pre_sink1 = 0.0f;
        float pre_sink_pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_no_split && params.attn_sink_ptr != nullptr && !kDeferPrefillSink) {
            if constexpr (T::kUsePv2x4) {
                CUTLASS_PRAGMA_UNROLL
                for (int mi = 0; mi < 4; ++mi) {
                    int row = get_PV_row_idx<T>(mi, idx_in_warpgroup);
                    int q_head_idx =
                        (m_block_idx * T::BLOCK_SIZE_M + row) % params.ngroups;
                    pre_sink_pv[mi] = __ldg(params.attn_sink_ptr + q_head_idx);
                }
            } else {
                const int row0 = my_row;
                const int row1 = my_row + 8;
                const int q_head_idx_0 = (m_block_idx * T::BLOCK_SIZE_M + row0) % params.ngroups;
                const int q_head_idx_1 = (m_block_idx * T::BLOCK_SIZE_M + row1) % params.ngroups;
                pre_sink0 = __ldg(params.attn_sink_ptr + q_head_idx_0);
                pre_sink1 = __ldg(params.attn_sink_ptr + q_head_idx_1);
            }
        }
        if constexpr (!kSharedPairMax) {
            if (idx_in_warpgroup % 4 == 0 && (idx_in_warpgroup / 32) < T::kAtomLayoutM) {
                sL_reduction_wksp[my_row + warpgroup_idx * 128] = rL[0];
                sL_reduction_wksp[my_row + 8 + warpgroup_idx * 128] = rL[1];
            }
        }
        __syncthreads();

        // The final K readers have retired. Output no longer aliases sQ,
        // allowing this original next-Q async group to overlap the epilogue.
        if constexpr (kStageOutputInRetiredK) {
            if (next_batch_idx <= end_idx) {
                launch_q_copy<T>(params, next_batch_idx, m_block_idx,
                                 k_head_idx, sQ, tidx, warp_idx, barrier_Q);
            }
        }
        if constexpr (kSwaPairedSoftmax) {
            if (next_packed_even_active && next_batch_idx <= end_idx && warpgroup_idx == 0) {
                int tokens[T::kGmemPasses] = {};
                prefetch_tok(0, tokens, next_batch_idx);
                const int next_len = params.topk_len_ptr
                    ? __ldg(params.topk_len_ptr + next_batch_idx / params.q_orig) : params.topk;
                typename T::InputT* pointers[T::kGmemPasses];
                bool valid[T::kGmemPasses];
                compute_K_addr_bf16<0, false, T, false, false>(params, next_batch_idx, 0,
                    next_len, idx_in_warpgroup, -1, smem_valid_indices, 0, tokens, 0,
                    pointers, valid);
                hs64_stage_v41_fp8_even<T>(params, next_packed_even, next_packed_scales,
                    idx_in_warpgroup, false, pointers, valid, tokens);
            }
        }
        // WG0's retired bank is disjoint from the output staging bank. Keep
        // this issue path separate from the Q-copy branch to preserve the
        // independent scheduling window through the output epilogue.
        if constexpr (kStageOutputInRetiredK) {
            if (next_wg0_high_active && next_batch_idx <= end_idx &&
                warpgroup_idx == 0) {
                int next_first_idx[T::kGmemPasses] = {};
                constexpr int next_end_block_idx = 2048 / T::kBlockN;
                prefetch_tok(0, next_first_idx, next_batch_idx);
                load_K_tiles_bf16<
                    T::kStage1KTiles, 8, false, T, false, T::kUseEvenHighBank>(
                    params, cur_sK0, next_batch_idx, 0, 2048,
                    &barriers_K0[1], idx_in_warpgroup, -1,
                    smem_valid_indices, 0, next_first_idx, 2,
                    next_end_block_idx, 0);
            }
        }

        float rL_pv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        bool target_pv_empty[4] = {false, false, false, false};
        bool target_row0_empty = false, target_row1_empty = false;
        // The deferred epilogue reads both WG sums after their CTA publication.
        if (!defer_prefill_sink) {
            // Reduce rL across warpgroups.
            if constexpr (T::kIsCrossCut && T::kUsePv2x4 && T::kBlockM == 64) {
                if (warpgroup_idx == 0) {
                    rL[0] += sL_reduction_wksp[my_row + 128];
                    rL[1] += sL_reduction_wksp[my_row + 8 + 128];
                    if (is_no_split && idx_in_warpgroup % 4 == 0 &&
                        (idx_in_warpgroup / 32) < T::kAtomLayoutM) {
                        sL_reduction_wksp[T::kBlockM + my_row] = rL[0];
                        sL_reduction_wksp[T::kBlockM + my_row + 8] = rL[1];
                    }
                } else {
                    int _bar_id = 8 + (int)(threadIdx.x >> 8);
                    cutlass::arch::NamedBarrier::sync(
                        256, static_cast<cutlass::arch::ReservedNamedBarriers>(_bar_id));
                    rL[0] = sL_reduction_wksp[my_row] + rL[0];
                    rL[1] = sL_reduction_wksp[my_row + 8] + rL[1];
                }
            } else
            {
                if (warpgroup_idx == 0) {
                    rL[0] += sL_reduction_wksp[my_row + 128];
                    rL[1] += sL_reduction_wksp[my_row + 8 + 128];
                } else {
                    if (idx_in_warpgroup % 4 == 0 && (idx_in_warpgroup / 32) < T::kAtomLayoutM) {
                        sL_reduction_wksp[my_row] += rL[0];
                        sL_reduction_wksp[my_row + 8] += rL[1];
                    }
                    {
                        int _bar_id = 8 + (int)(threadIdx.x >> 8);
                        cutlass::arch::NamedBarrier::sync(
                            256, static_cast<cutlass::arch::ReservedNamedBarriers>(_bar_id));
                    }
                    rL[0] = sL_reduction_wksp[my_row];
                    rL[1] = sL_reduction_wksp[my_row + 8];
                }
            }

            if constexpr (T::kUsePv2x4) {
                const int pv_row0 = get_PV_row_idx<T>(0, idx_in_warpgroup);
                const bool owns_low_repeat =
                    ((idx_in_warpgroup / 32) % T::kAtomLayoutM) < T::kPvAtomLayoutM;
                if (owns_low_repeat) {
                    rL_pv[0] = rL[0];
                    rL_pv[1] = rL[1];
                    rL_pv[2] = sL_reduction_wksp[pv_row0 + 32]
                              + sL_reduction_wksp[pv_row0 + 32 + 128];
                    rL_pv[3] = sL_reduction_wksp[pv_row0 + 40]
                              + sL_reduction_wksp[pv_row0 + 40 + 128];
                } else {
                    rL_pv[0] = sL_reduction_wksp[pv_row0]
                              + sL_reduction_wksp[pv_row0 + 128];
                    rL_pv[1] = sL_reduction_wksp[pv_row0 + 8]
                              + sL_reduction_wksp[pv_row0 + 8 + 128];
                    rL_pv[2] = rL[0];
                    rL_pv[3] = rL[1];
                }
            }

            // Prune out when rL is 0.0f or NaN
            if constexpr (T::kUsePv2x4) {
                target_row0_empty = (rL[0] == 0.0f || rL[0] != rL[0]);
                target_row1_empty = (rL[1] == 0.0f || rL[1] != rL[1]);
                rL[0] = target_row0_empty ? 1.0f : rL[0];
                rL[1] = target_row1_empty ? 1.0f : rL[1];
                CUTLASS_PRAGMA_UNROLL
                for (int mi = 0; mi < 4; ++mi) {
                    target_pv_empty[mi] =
                        (rL_pv[mi] == 0.0f || rL_pv[mi] != rL_pv[mi]);
                    rL_pv[mi] = target_pv_empty[mi] ? 1.0f : rL_pv[mi];
                }
            } else
            {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < 2; ++i)
                    rL[i] = (rL[i] == 0.0f || rL[i] != rL[i]) ? 1.0f : rL[i];
            }

        }

        // The generic cross-WG reduction publishes its final sums through
        // sL_reduction_wksp. Make those writes visible before the split
        // epilogue reads the workspace from arbitrary CTA threads. The D512
        // PV2x4 specialization keeps the final sums in WG0 registers instead.
        if constexpr (T::kBlockM != 64 || !T::kUsePv2x4) {
            __syncthreads();
        }

        // Epilogue
        int num_valid_seq_q = min(params.seqlen_q - m_block_idx * T::BLOCK_SIZE_M, T::BLOCK_SIZE_M);
        if (is_no_split) {
            InputT *o_ptr = (InputT *)params.o_ptr + batch_idx * params.o_batch_stride + m_block_idx * T::BLOCK_SIZE_M * params.o_row_stride + k_head_idx * params.o_head_stride; // (BLOCK_SIZE_M, HEAD_DIM_V) : (params.o_row_stride, 1)
            float *softmax_lse_ptr = (float *)params.softmax_lse_ptr + (batch_idx * params.h + k_head_idx) * params.seqlen_q + m_block_idx * T::BLOCK_SIZE_M;                     // (BLOCK_SIZE_M) : (1)

            Tensor gO = make_tensor(make_gmem_ptr(o_ptr), make_layout(
                                                              Shape<Int<T::BLOCK_SIZE_M>, Int<T::kHeadDimV>>{},
                                                              make_stride(params.o_row_stride, _1{})));
            Tensor gSoftmaxLse = make_tensor(make_gmem_ptr(softmax_lse_ptr), Layout<
                                                                                 Shape<Int<T::BLOCK_SIZE_M>>,
                                                                                 Stride<_1>>{});

            // attn_sink: SM90-style combined scale (don't modify rL, preserve rO/rL error cancellation)
            if (params.attn_sink_ptr != nullptr && !kDeferPrefillSink) {
                if constexpr (T::kUsePv2x4) {
                    Tensor rO_rowcol = make_tensor(
                        rO.data(), hs64_convert_layout_acc_rowcol<T>(rO.layout()));
                    static_assert(decltype(size<0>(rO_rowcol))::value == 4);
                    static_assert(decltype(size<1>(rO_rowcol))::value == 16);
                    CUTLASS_PRAGMA_UNROLL
                    for (int mi = 0; mi < 4; ++mi) {
                        int row = get_PV_row_idx<T>(mi, idx_in_warpgroup);
                        float sink_exp =
                            expf(pre_sink_pv[mi] - sM(row) * (float)M_LN2);
                        float scale = target_pv_empty[mi]
                            ? 0.0f
                            : __fdividef(1.0f, rL_pv[mi] + sink_exp);
                        CUTLASS_PRAGMA_UNROLL
                        for (int ni = 0; ni < 16; ++ni) {
                            rO_rowcol(mi, ni) = target_pv_empty[mi]
                                ? 0.0f
                                : rO_rowcol(mi, ni) * scale;
                        }
                        rL_pv[mi] = 1.0f;
                    }
                } else {
                    const int row0 = my_row;
                    const int row1 = my_row + 8;
                    // Use pre-issued __ldg values (latency hidden by __syncthreads above)
                    const float sink_exp0 = expf(pre_sink0 - sM(row0) * (float)M_LN2);
                    const float sink_exp1 = expf(pre_sink1 - sM(row1) * (float)M_LN2);
                    bool row0_empty, row1_empty;
                    if constexpr (T::kIsCrossCut && T::kUsePv2x4 && T::kBlockM == 64) {
                        row0_empty = target_row0_empty;
                        row1_empty = target_row1_empty;
                    } else
                    {
                        // Read original pre-prune rL to detect empty attention.
                        const float orig_rL0 = sL_reduction_wksp[my_row];
                        const float orig_rL1 = sL_reduction_wksp[my_row + 8];
                        row0_empty = (orig_rL0 == 0.0f || orig_rL0 != orig_rL0);
                        row1_empty = (orig_rL1 == 0.0f || orig_rL1 != orig_rL1);
                    }
                    const float o_scale0 = row0_empty ? 0.0f : __fdividef(1.0f, rL[0] + sink_exp0);
                    const float o_scale1 = row1_empty ? 0.0f : __fdividef(1.0f, rL[1] + sink_exp1);
                    // Apply combined scale to rO (replaces rL division in store_o).
                    // When a row is empty rO may hold NaN, so zero it explicitly.
                    CUTLASS_PRAGMA_UNROLL
                    for (int idx = 0; idx < size(rO); ++idx) {
                        bool is_row0 = (idx % 4 < 2);
                        bool empty = is_row0 ? row0_empty : row1_empty;
                        float scale = is_row0 ? o_scale0 : o_scale1;
                        rO(idx) = empty ? 0.0f : (rO(idx) * scale);
                    }
                    // Set rL to 1.0 so store_o's division becomes a no-op
                    rL[0] = 1.0f;
                    rL[1] = 1.0f;
                }
            }

            // The deferred epilogue prunes after applying its scale, with or without a sink.
            if (!defer_prefill_sink) {
                CUTLASS_PRAGMA_UNROLL
                for (int idx = 0; idx < size(rO); ++idx) {
                    if (rO(idx) != rO(idx)) rO(idx) = 0.0f;
                }
            }

            store_o<T, true>(rO, gO, T::kUsePv2x4 ? rL_pv : rL,
                             sO_addr, params, batch_idx, k_head_idx,
                             m_block_idx, num_valid_seq_q, warpgroup_idx, idx_in_warpgroup);

            int i = threadIdx.x;
            if (i < num_valid_seq_q) {
                float cur_L;
                if (defer_prefill_sink) {
                    cur_L = sL_reduction_wksp[i] + sL_reduction_wksp[i + 128];
                } else if constexpr (T::kIsCrossCut && T::kUsePv2x4 && T::kBlockM == 64) {
                    cur_L = sL_reduction_wksp[T::kBlockM + i];
                } else {
                    cur_L = sL_reduction_wksp[i];
                }
                float sM_val = sM(i);
                bool sM_nan = ((__float_as_uint(sM_val) & 0x7FFFFFFFu) > 0x7F800000u);
                gSoftmaxLse(i) = (cur_L == 0.0f || cur_L != cur_L || sM_nan) ? INFINITY : logf(cur_L) + sM_val / (float)M_LOG2E;
                if constexpr (T::kIsPrefill) {
                    // Like LSE, max_logits excludes attn_sink. sM is in log2
                    // units; the prefill API returns natural-log scores.
                    max_logits_ptr[int64_t(batch_idx) * params.seqlen_q +
                                   m_block_idx * T::BLOCK_SIZE_M + i] =
                        (cur_L == 0.0f || cur_L != cur_L || sM_nan)
                        ? -INFINITY : sM_val * (float)M_LN2;
                }
            }

            if (next_batch_idx <= end_idx) {
                if constexpr (!kStageOutputInRetiredK) {
                    // The original path stages output in sQ. Its readers must
                    // finish before the next query overwrites that storage.
                    __syncthreads();
                    launch_q_copy<T>(params, next_batch_idx, m_block_idx,
                                     k_head_idx, sQ, tidx, warp_idx, barrier_Q);
                }
            } else {
                // Allow the next kernel (the combine kernel) to launch
                // The next kernel MUST be the combine kernel
                // PPU stream serialization orders the following combine launch.
            }
        } else {
            // Don't use __ldg because of PDL and instruction reordering
            int split_idx = params.num_splits_ptr[batch_idx] + n_split_idx;

            float *oaccum_ptr = (float *)params.oaccum_ptr + ((split_idx * params.h + k_head_idx) * params.seqlen_q + m_block_idx * T::BLOCK_SIZE_M) * T::kHeadDimV;    // (BLOCK_SIZE_M, HEAD_DIM_V) : (HEAD_DIM_V, 1)
            Tensor gOAccum = make_tensor(make_gmem_ptr(oaccum_ptr), Layout<
                                                                        Shape<Int<T::BLOCK_SIZE_M>, Int<T::kHeadDimV>>,
                                                                        Stride<Int<T::kHeadDimV>, _1>>{});

            if constexpr (T::kIsCrossCut && T::kUsePv2x4 && T::kBlockM == 64) {
                float *softmax_lseaccum_ptr = (float *)params.softmax_lseaccum_ptr + (split_idx * params.h + k_head_idx) * params.seqlen_q + m_block_idx * T::BLOCK_SIZE_M; // (BLOCK_SIZE_M) : (1)
                Tensor gSoftmaxLseAccum = make_tensor(make_gmem_ptr(softmax_lseaccum_ptr), Layout<
                                                                                               Shape<Int<T::BLOCK_SIZE_M>>,
                                                                                               Stride<_1>>{});
                if (warpgroup_idx == 0 && (idx_in_warpgroup / 32) < T::kAtomLayoutM &&
                    idx_in_warpgroup % 2 == 0) {
                    bool second_row = (idx_in_warpgroup & 2) != 0;
                    int row = my_row + (second_row ? 8 : 0);
                    if (row < num_valid_seq_q) {
                        float cur_L = second_row ? rL[1] : rL[0];
                        bool row_empty = second_row ? target_row1_empty : target_row0_empty;
                        float sM_val = sM(row);
                        bool sM_nan = ((__float_as_uint(sM_val) & 0x7FFFFFFFu) > 0x7F800000u);
                        gSoftmaxLseAccum(row) = (row_empty || sM_nan) ? -INFINITY : log2f(cur_L) + sM_val;
                    }
                }
            } else
            {
                float *softmax_lseaccum_ptr = (float *)params.softmax_lseaccum_ptr + (split_idx * params.h + k_head_idx) * params.seqlen_q + m_block_idx * T::BLOCK_SIZE_M; // (BLOCK_SIZE_M) : (1)
                Tensor gSoftmaxLseAccum = make_tensor(make_gmem_ptr(softmax_lseaccum_ptr), Layout<
                                                                                               Shape<Int<T::BLOCK_SIZE_M>>,
                                                                                               Stride<_1>>{});
                int i = threadIdx.x;
                if (i < num_valid_seq_q) {
                    float cur_L = sL_reduction_wksp[i];
                    float sM_val = sM(i);
                    bool sM_nan = ((__float_as_uint(sM_val) & 0x7FFFFFFFu) > 0x7F800000u);
                    gSoftmaxLseAccum(i) = (cur_L == 0.0f || cur_L != cur_L || sM_nan) ? -INFINITY : log2f(cur_L) + sM_val;
                }
            }

            // Prune NaN in rO (empty rows can leave NaN behind).
            CUTLASS_PRAGMA_UNROLL
            for (int idx = 0; idx < size(rO); ++idx) {
                if (rO(idx) != rO(idx)) rO(idx) = 0.0f;
            }

            store_o<T, false>(rO, gOAccum, T::kUsePv2x4 ? rL_pv : rL,
                              sO_addr, params, batch_idx, k_head_idx,
                              m_block_idx, num_valid_seq_q, warpgroup_idx, idx_in_warpgroup);

            if (next_batch_idx <= end_idx) {
                // Keep mbarrier reinit for split path (store_o<T,false> uses sO_addr)
                if (threadIdx.x == 0) {
                    FLASH_MLA_MBARRIER_INIT(barrier_Q, T::kQBarrierThreads);
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        FLASH_MLA_MBARRIER_INIT(&barriers_K0[i], 256);
                        FLASH_MLA_MBARRIER_INIT(&barriers_K1[i], 256);
                    }
                }
                __syncthreads();
                cur_phase_Q = 0, cur_phase_K0 = 0, cur_phase_K1 = 0;
                launch_q_copy<T>(params, next_batch_idx, m_block_idx, k_head_idx, sQ, tidx, warp_idx, barrier_Q);
            } else {
                // Allow the next kernel (the combine kernel) to launch
                // PPU stream serialization orders the following combine launch.
            }
        }
        if (next_batch_idx <= end_idx)
            __syncthreads();
        }
    }
}



template<typename T, bool ALLOW_EXTRA>
__global__ void __launch_bounds__(T::NUM_THREADS, 1, 1)
flash_sparse_decode_wg_kernel_hs64(__grid_constant__ const Flash_fwd_mla_params params) {
#if ACOMPUTE_VERSION == 10000
    if constexpr (T::kArch == 80)
#else
    if constexpr (T::kArch == 89)
#endif
    hs64_attention<T, ALLOW_EXTRA>(params);
}

template<typename T>
__global__ void __launch_bounds__(T::NUM_THREADS, 1, 1)
flash_sparse_prefill_fwd_hs64(__grid_constant__ const SparsePrefillParams params) {
#if ACOMPUTE_VERSION == 10000
    if constexpr (T::kArch == 80) {
#else
    if constexpr (T::kArch == 89) {
#endif
    // Specialize geometry here, where inlining can fold the fixed M64 and
    // one-token-page layout into Q copy, KV addressing and the epilogue.
    Flash_fwd_params p{};
    p.b = params.s_q;
    p.q_orig = 1;
    p.seqlen_q = p.h_q = p.ngroups =
        T::kMultiPrefillHeadTiles ? params.h_q : T::kBlockM;
    p.h = p.h_h_k_ratio = 1;
    p.d = T::kHeadDim;
    p.d_v = T::kHeadDimV;
    p.scale_softmax = params.sm_scale;
    p.scale_softmax_log2 = params.sm_scale_div_log2;
    p.q_ptr = params.q;
    p.k_ptr = params.kv;
    p.o_ptr = params.out;
    p.softmax_lse_ptr = params.lse;
    p.indices_ptr = params.indices;
    p.topk_len_ptr = params.topk_length;
    p.attn_sink_ptr = params.attn_sink;
    p.topk = params.topk;
    p.extra_topk = -1;
    p.page_block_size = 1;
    p.num_blocks = p.seqlen_k = params.s_kv;
    p.q_batch_stride = params.stride_q_s_q;
    p.q_row_stride = params.stride_q_h_q;
    p.k_batch_stride = params.stride_kv_s_kv;
    p.k_row_stride = T::kHeadDim;
    p.o_batch_stride = p.seqlen_q * T::kHeadDimV;
    p.o_row_stride = T::kHeadDimV;
    p.indices_batch_stride = params.stride_indices_s_q;
    hs64_attention<T, false>(p, static_cast<float *>(params.max_logits));
    }
}

template<typename T, bool AllowExtra>
static void launch_flash_sparse_decode_wg_hs64(Flash_fwd_params &params, hggcStream_t stream) {
    static_assert(T::kBlockM == 64 && T::kBlockN == 64);
    static_assert(T::kUsePv2x4,
                  "HS64 instances use the shared PV 2x4 layout");

    auto mla_kernel = &flash_sparse_decode_wg_kernel_hs64<Hs64KvOffsetTraits<T, uint32_t>, AllowExtra>;
    if constexpr (!kHs64LegacyInt8<T> && !kHs64V32NativeSwa<T>) {
        // Keep the original narrow encoding while it still fits, including padded pages.
        const bool narrow = T::kV40FP8
            ? sparse_decode_hs64_v40_kv_offsets_fit_u32(params)
            : (T::kV41FP8
                ? sparse_decode_hs64_v41_kv_offsets_fit_u32<true>(params, T::kExtraFP4)
                : sparse_decode_hs64_kv_offsets_fit_u32(params));
        if (!narrow) {
            // Wide FP8 rows reuse the batch kernel with or without extra KV.
            // With the single-row grid (grid.z == b), its loop runs once.
            constexpr bool single_fp8 = std::is_same_v<T,
                Hs64PackedFp8ExtraWorklist<128, Hs64Worklist::Single>>;
            using Wide = std::conditional_t<single_fp8,
                Hs64PackedFp8ExtraWorklist<128, Hs64Worklist::Batch>, T>;
            static_assert(sizeof(typename Wide::SharedMemoryPlan) == sizeof(typename T::SharedMemoryPlan));
            mla_kernel = &flash_sparse_decode_wg_kernel_hs64<
                Hs64KvOffsetTraits<Wide, typename T::index_t>, AllowExtra || single_fp8>;
            if constexpr (T::kV41FP8 && kPackedMain<T> == 0) {
                if (sparse_decode_hs64_v41_kv_offsets_fit_u32<false>(params, T::kExtraFP4)) {
                    mla_kernel = &flash_sparse_decode_wg_kernel_hs64<Hs64RowUnitOffsetTraits<T>, AllowExtra>;
                }
            }
        }
    }
    constexpr size_t smem_size =
        std::max(sizeof(typename T::SharedMemoryPlan),
                 sizeof(typename T::SharedMemoryOutPut));

    hggcFuncSetAttribute(
        mla_kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size);

    const int grid_rows = kPackedMain<T> == 0 && !kV40CompleteQueries<T> ? params.num_sm_parts :
        (kWorklist<T> == Hs64Worklist::Single ? params.b : std::min(39, params.b));
    const dim3 grid(kWorklist<T> == Hs64Worklist::Flat ? 1 : params.q_orig,
                    params.ngroups / T::kBlockM, grid_rows);

    int ctas_per_sm = 0;
    const hggcError occupancy_status =
        hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &ctas_per_sm, mla_kernel, T::NUM_THREADS, smem_size);
    (void)occupancy_status;

    char *show_log = std::getenv("show_log");
    if (show_log && std::isdigit(static_cast<unsigned char>(*show_log))) {
        static bool tag_printed = false;
        if (!tag_printed) {
            tag_printed = true;
            printf("[WG_HS64_TAG] %s blockM=64 d=%d no_extra=%d index_guard=%d v40_complete=%d worklist=%d\n",
                   T::kV40FP8 ? kHs64V40BuildTag :
                       (T::kV41FP8 ? kHs64V41BuildTag : kHs64BuildTag),
                   T::kHeadDim, int(!AllowExtra), int(T::kGuardIndices),
                   int(kV40CompleteQueries<T>), int(kWorklist<T>));
        }

        hggcFuncAttributes attr;
        hggcFuncGetAttributes(&attr, mla_kernel);
        int sm_count = get_num_sm(get_current_device());
        if (sm_count == 64) {
            sm_count = 20;
        }
        printf("[sparse_decode_wg_hs64]: smem_size=%d, CTAs per SM=%d\n",
               int(smem_size), ctas_per_sm);
        printf("blockM:%d, blockN:%d, threads:%d, block_size:%d\n",
               T::kBlockM, T::kBlockN, T::NUM_THREADS,
               params.page_block_size);
        printf("grid_n[%d, %d, %d]\n",
               int(grid.x), int(grid.y), int(grid.z));
        printf("vreg:%d, stack:%d, sm:%d, occupancy:%0.3f, Arch:%d\n",
               int(attr.numRegs), int(attr.localSizeBytes), sm_count,
               float(grid.x * grid.y * grid.z) /
                   float(sm_count * ctas_per_sm), T::kArch);
    }

    hggcLaunchAttribute kernel_attributes[1];
    kernel_attributes[0].id =
        hggcLaunchAttributeProgrammaticStreamSerialization;
    kernel_attributes[0].val.programmaticStreamSerializationAllowed = 1;
    hggcLaunchConfig_t kernel_config = {
        grid,
        dim3(T::NUM_THREADS, 1, 1),
        smem_size,
        stream,
        kernel_attributes,
        1
    };
    hggcLaunchKernelEx(&kernel_config, mla_kernel, params);
    CHECK_CUDA_KERNEL_LAUNCH();

    if constexpr (kPackedMain<T> == 0 && !kV40CompleteQueries<T> && !kHs64FusedDirectQueries<T>)
        ::run_flash_mla_combine_kernel<cutlass::bfloat16_t>(params, stream);
}

template<int HeadDim, bool AllowExtra = true, int Arch = 89,
         bool IsV41FP8 = false, bool IsExtraFP4 = false>
static void run_flash_sparse_decode_wg_kernel_hs64_hdim(Flash_fwd_params &params, hggcStream_t stream) {
    static_assert(HeadDim == 512 || HeadDim == 576);
    using T = Hs64Traits<HeadDim, AllowExtra, Arch, IsV41FP8, IsExtraFP4>;
    launch_flash_sparse_decode_wg_hs64<T, AllowExtra>(params, stream);
}

template<int Arch>
static void run_flash_sparse_decode_wg_kernel_hs64_arch(
    Flash_fwd_params &params,
    hggcStream_t stream)
{
    FLASH_ASSERT(params.ngroups % 128 == 64);
    // Without per-batch lengths or extra KV, 128-aligned topk makes every
    // scheduled tile physically complete. The existing block bounds suffice;
    // stale lookahead cannot switch caches and is never consumed by QK/PV.
    // Keep tails (including topk=0) and extra transitions on guarded images.
    constexpr int index_quantum = 2 * Hs64Traits<512>::kBlockN;
    const bool use_full_tile_indices =
        params.extra_topk < 0 && params.topk_len_ptr == nullptr &&
        params.topk > 0 && params.topk % index_quantum == 0;
    if (params.d == 512) {
        if (use_full_tile_indices) {
            run_flash_sparse_decode_wg_kernel_hs64_hdim<512, false, Arch>(
                params, stream);
        } else {
            run_flash_sparse_decode_wg_kernel_hs64_hdim<512, true, Arch>(params, stream);
        }
    } else {
        FLASH_ASSERT(params.d == 576);
        if (use_full_tile_indices) {
            run_flash_sparse_decode_wg_kernel_hs64_hdim<576, false, Arch>(params, stream);
        } else {
            run_flash_sparse_decode_wg_kernel_hs64_hdim<576, true, Arch>(params, stream);
        }
    }
}

template<int HeadDim, int Arch, bool GroupQueries, bool MultiHeadTiles>
static void launch_sparse_prefill_hs64(SparsePrefillParams &params) {
    using T = Hs64PrefillTraits<HeadDim, Arch, GroupQueries, MultiHeadTiles>;

    const bool narrow = sparse_decode_hs64_cache_range_supported(
        params.s_kv, 1, HeadDim, params.stride_kv_s_kv);
    auto kernel = narrow
        ? &flash_sparse_prefill_fwd_hs64<Hs64KvOffsetTraits<T, uint32_t>>
        : &flash_sparse_prefill_fwd_hs64<Hs64KvOffsetTraits<T, typename T::index_t>>;
    constexpr size_t smem_size =
        std::max(sizeof(typename T::SharedMemoryPlan),
                 sizeof(typename T::SharedMemoryOutPut));
    hggcFuncSetAttribute(
        kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    int grid_q = kHs64PrefillGroupedQueries<T>
        ? cute::ceil_div(params.s_q, kHs64PrefillQueriesPerCta)
        : params.s_q;
    if constexpr (kHs64PrefillGroupedQueries<T> && !MultiHeadTiles) {
        // Distribute a partial wave without discarding grouped-query overlap.
        const int sm_count = get_num_sm(get_current_device());
        grid_q = hs64_grouped_prefill_grid_q(params.s_q, sm_count);
    }
    const int grid_h = MultiHeadTiles ? params.h_q / T::kBlockM : 1;
    kernel<<<dim3(grid_q, grid_h), T::NUM_THREADS, smem_size, params.stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

// Isolated three/four-query instance; existing launchers retain their types.
template<int HeadDim, int Arch>
static void launch_sparse_prefill_hs64_four_queries(SparsePrefillParams &params) {
    using T = Hs64PrefillFourQueryTraits<HeadDim, Arch>;
    static_assert(kHs64PrefillGroupedQueries<T> && !T::kMultiPrefillHeadTiles);
    const bool narrow = sparse_decode_hs64_cache_range_supported(
        params.s_kv, 1, HeadDim, params.stride_kv_s_kv);
    auto kernel = narrow
        ? &flash_sparse_prefill_fwd_hs64<Hs64KvOffsetTraits<T, uint32_t>>
        : &flash_sparse_prefill_fwd_hs64<Hs64KvOffsetTraits<T, typename T::index_t>>;
    constexpr size_t smem_size =
        std::max(sizeof(typename T::SharedMemoryPlan),
                 sizeof(typename T::SharedMemoryOutPut));
    hggcFuncSetAttribute(
        kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    const int sm_count = get_num_sm(get_current_device());
    const int64_t four_query_grid = (static_cast<int64_t>(params.s_q) + 3) / 4;
    const int grid_q = static_cast<int>(std::min(
        ((four_query_grid + sm_count - 1) / sm_count) * sm_count,
        static_cast<int64_t>(params.s_q) / 3));
    kernel<<<dim3(grid_q, 1), T::NUM_THREADS, smem_size, params.stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<int HeadDim, int Arch>
void run_flash_sparse_prefill_fwd_hs64(SparsePrefillParams &params) {
    if constexpr (Arch == 89 && HeadDim == 512) {
        if (params.h_q == 64 && params.h_kv == 1 && params.d_v == 512 &&
            params.topk >= 512 && params.topk_length != nullptr && params.s_q < 1024) {
            const auto [major, minor] = get_compute_capability(get_current_device());
            const int sm_count = get_num_sm(get_current_device());
            // Only this six-to-seven-wave band changes the original dispatch.
            if (major == 8 && minor == 9 && params.s_q >= 6 * sm_count &&
                params.s_q < 7 * sm_count) {
                launch_sparse_prefill_hs64_four_queries<HeadDim, Arch>(params);
                return;
            }
        }
    }
    // Small packed query batches lose parallelism when three queries share a
    // CTA. Keep one query per CTA there and retain epilogue overlap on long Q.
    const bool group_queries = Arch == 89 && params.s_q >= 1024 &&
        (HeadDim == 512 || (HeadDim == 576 && params.h_q == 64));
    if (params.h_q == 64) {
        if (group_queries)
            launch_sparse_prefill_hs64<HeadDim, Arch, true, false>(params);
        else
            launch_sparse_prefill_hs64<HeadDim, Arch, false, false>(params);
    } else {
        if (group_queries)
            launch_sparse_prefill_hs64<HeadDim, Arch, true, true>(params);
        else
            launch_sparse_prefill_hs64<HeadDim, Arch, false, true>(params);
    }
}

}  // namespace flashmla::dsa::hs64
