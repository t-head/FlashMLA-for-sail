#pragma once

// Sparse decode WG traits. The HS64 base traits were copied from validated
// C5.17 commit c6f41064b31305e21a94555a3e688192052b0acb and remain independent
// from the evolving dense Traits so M64 retains its original layouts and copy
// atoms.

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <type_traits>

#include "params.h"
#include <cutlass/numeric_types.h>
#include <cutlass/barrier.h>

#include <hggc_pipeline.h>
#include <hggc_awbarrier.h>

#include "decode/dense/traits.h"

#ifdef USE_PPU
#include "ppu/ppu_include.hpp"
// setup.py defines ACOMPUTE_VERSION=10000 for the host pass, under which
// ppu_include.hpp omits PPU1.5 MMA declarations. HS64 deliberately retains
// the validated PPU1.5 atom, so include its arch and traits explicitly and
// compile that atom's fma body with the PPU1.5 ISA gate enabled. Restore the
// global value immediately afterward so the rest of FlashMLA keeps main's
// original FP8/PPU1.0 preprocessing behavior.
#pragma push_macro("ACOMPUTE_VERSION")
#undef ACOMPUTE_VERSION
#define ACOMPUTE_VERSION 10500
#include "ppu/cute/arch/mma_ppu0015.hpp"
#include "ppu/cute/atom/mma_traits_ppu0015.hpp"
#pragma pop_macro("ACOMPUTE_VERSION")
#include "ppu/cute/arch/mma_ppu.hpp"
#include "ppu/cute/atom/mma_traits_ppu.hpp"
#include "ppu/cute/swizzle_layout.hpp"
#endif

#if !USE_AIU
#define make_mix_tensor make_tensor
#define make_mix_tensor_like(x)  x
#endif

using namespace cute;

#if ACOMPUTE_VERSION >= 10500
namespace cute {
struct SparseTsmAddressUnit16 {
    uint32_t base_units;
    int leading_offset;
    int stride_offset;
};

// Keep the SDK paired-cube descriptor, but calculate offsets in its native
// 16-byte address units. All shared-memory bases are 16-byte aligned.
template<class Element, int BlockH, bool Swap, bool Trans, int OddTile>
struct SparsePairedTsmUnit16 {
    CUTE_HOST_DEVICE static void copy(
        void* dst, void* base, unsigned coord0, unsigned coord1,
        unsigned cube = 0, unsigned stage = 0) {
#if defined(__HGGC_ARCH__)
        static_assert(sizeof(Element) == 2);
        const unsigned h = Trans ? coord0 : coord1;
        const unsigned w = Trans ? coord1 : coord0;
        const unsigned stg = cube + stage;
        unsigned units = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base) >> 4)
            + BlockH * 8u * (stg & ~1u);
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
            else lbo += (stg & 1u) ? -1 : 1;
        }
        copy_units(dst, {units, lbo, sbo});
#else
        CUTE_RUNTIME_ASSERT("Paired TSM unit address requires PPU1.5");
#endif
    }

    CUTE_HOST_DEVICE static void copy_units(void* dst, const SparseTsmAddressUnit16& address) {
        PPU0015_TSM_LD_SWZL_IMPL<Element, Trans, false>{}(
            reinterpret_cast<int*>(dst), static_cast<int>(address.base_units),
            address.leading_offset, address.stride_offset, 0);
    }
};

template<class Element, int BlockH, bool Swap, bool Trans, int OddTile>
struct Copy_Traits<SparsePairedTsmUnit16<Element, BlockH, Swap, Trans, OddTile>>
    : Copy_Traits<PPU0015_TSM_LD_SWZL_CVT<Element, 16, 64, BlockH, 128,
                                        Swap, Trans, 1, true, OddTile>> {
    template<class Coord, int... Is>
    CUTE_HOST_DEVICE void unpack(void* dst, void* base, Coord const& coord, seq<Is...>) const {
        SparsePairedTsmUnit16<Element, BlockH, Swap, Trans, OddTile>::copy(
            dst, base, static_cast<unsigned>(get<Is>(coord))...);
    }
    template<class TS, class LS, class TD, class LD>
    CUTE_HOST_DEVICE friend void copy_unpack(
        Copy_Traits const& traits, Tensor<TS, LS> const& src, Tensor<TD, LD>& dst) {
        if constexpr (is_mix_iterator<typename TS::iterator>::value) {
            traits.unpack(raw_pointer_cast(dst.data()), src.data().ptr_.get(),
                          src.data().coord_, tuple_seq<decltype(src.data().coord_)>{});
        } else {
            // A caller can reuse an address across a sequence of MMA fragments.
            CUTE_STATIC_ASSERT_V(size(src) == _1{});
            CUTE_STATIC_ASSERT_V(size(dst) == _8{});
            auto words = recast<int>(dst);
            SparsePairedTsmUnit16<Element, BlockH, Swap, Trans, OddTile>::copy_units(
                raw_pointer_cast(words.data()), src(_0{}));
        }
    }
};
} // namespace cute
#endif

// =============================================================================
// Traits_v2<InputT>: inherits from splitkv Traits<InputT> and shadows
// SharedMemoryPlan to add FP8-specific K-barrier count. FP8 nope/scales and
// BF16 rope are read directly from global memory into registers and
// dequantized in-thread (see load_and_dequant_sparse_K).
// All other typedefs are inherited 1:1 from splitkv.
// =============================================================================
template<typename InputT_, int HeadDimK = 576, bool IsFP8_ = true, int BlockM_ = 128,
         bool IsV41FP8_ = false, bool IsExtraFP4_ = false>
struct Traits_v2 : public Traits<InputT_, !IsFP8_ && BlockM_ == 128 && (ACOMPUTE_VERSION >= 10500)> {
    using Base = Traits<InputT_, !IsFP8_ && BlockM_ == 128 && (ACOMPUTE_VERSION >= 10500)>;

    using InputT = typename Base::InputT;

    // Whether the KV cache stores FP8 (with dequant) or BF16 (direct read).
    static constexpr bool IsFP8 = IsFP8_;
    // Independent cache codec flag: V3.2 still uses the BF16 paired operands.
    static constexpr bool kV32FP8 = false;
    static constexpr bool kV41PairedPipeline = false;
    // Original metadata images process each parent's batch interval contiguously.
    static constexpr int kMetadataStripeFactor = 1;
    static constexpr bool kV41FP8 = IsV41FP8_;
    static constexpr bool kExtraFP4 = IsExtraFP4_;
    static_assert(!kV41FP8 || (IsFP8 && HeadDimK == 512));
    static_assert(!kExtraFP4 || kV41FP8);


    // Shadow Base::kHeadDim with template parameter
    static constexpr int kHeadDim = HeadDimK;

    // Shadow kBlockM for BlockM=64 Cross layout support
    static constexpr int kBlockM = BlockM_;
    static constexpr int BLOCK_SIZE_M = BlockM_;

    // (4,1) for BlockM=64; (8,1) original for BlockM=128
    static constexpr int kAtomLayoutM = (BlockM_ == 64) ? 4 : 8;
    static constexpr int kAtomLayoutN = 1;  // Always 1: all N columns in one warp
    static constexpr bool kIsCrossCut = false;  // No cross-N-warp split needed
    // Number of threads covered by TiledMMA; used for wrapping idx_in_warpgroup
    static constexpr int kMmaThreads = kAtomLayoutM * 32;

    using TiledMma = TiledMMA<
        typename Base::MMA_Atom_Arch,
        Layout<Shape<Int<kAtomLayoutM>, _1, _1>>,
        Tile<Int<16 * kAtomLayoutM>, _16, _16>>;

#if ACOMPUTE_VERSION >= 10500
    static constexpr bool kUsePv4x2 = !IsFP8 && BlockM_ == 128;
#else
    static constexpr bool kUsePv4x2 = false;
#endif
    static constexpr int kPvAtomLayoutM = kUsePv4x2 ? 4 : kAtomLayoutM;
    using TiledMmaPV = std::conditional_t<kUsePv4x2,
        TiledMMA<typename Base::MMA_Atom_Arch, Layout<Shape<_4, _2, _1>>,
                 Tile<_64, _32, _16>>, TiledMma>;
    using SmemCopyAtomPV = std::conditional_t<kUsePv4x2,
        Copy_Atom<PPU_TSM_LD_SWZL<InputT, kBlockM, Base::kBlockN, false, false, 1>, InputT>,
        typename Base::SmemCopyAtomP>;

    // Shadow SmemCopyOpQ/AtomQ for BlockM_ dimension
#if ACOMPUTE_VERSION >= 10500
    static constexpr bool kUseTsmUnit16 = kUsePv4x2 && HeadDimK == 512;
    using SmemCopyOpQ = std::conditional_t<kUseTsmUnit16,
        SparsePairedTsmUnit16<InputT, kBlockM, false, false, 8>,
        std::conditional_t<BlockM_ == 128, typename Base::SmemCopyOpQ,
            PPU_TSM_LD_SWZL<InputT, kBlockM, Base::kBlockKSmem, false, false, 1>>>;
    using SmemCopyAtomK = std::conditional_t<kUseTsmUnit16,
        Copy_Atom<SparsePairedTsmUnit16<InputT, Base::kBlockN, true, false, 8>, InputT>,
        typename Base::SmemCopyAtomK>;
    using SmemCopyAtomVt = std::conditional_t<kUseTsmUnit16,
        Copy_Atom<SparsePairedTsmUnit16<InputT, Base::kBlockN, true, true, -1>, InputT>,
        typename Base::SmemCopyAtomVt>;
#else
    using SmemCopyOpQ = std::conditional_t<BlockM_ == 128,
        typename Base::SmemCopyOpQ,
        PPU_TSM_LD_SWZL<typename Base::InputT, kBlockM, Base::kBlockKSmem, false, false, 1>>;
#endif
    using SmemCopyAtomQ = Copy_Atom<SmemCopyOpQ, typename Base::InputT>;

    // Shadow SmemLayoutP0 for BlockM_ dimension
    using SmemLayoutAtomP0 = decltype(
#if ACOMPUTE_VERSION == 10000
        composition(PPU_Swizzle<2, 3, 3>{},
#else
        composition(Swizzle<2, 3, 3>{},
#endif
        Layout<Shape<Int<kBlockM>, Int<Base::kBlockN>>,
                        Stride<Int<Base::kBlockN>, _1>>{}));
    using SmemLayoutP0 = decltype(tile_to_shape(
        SmemLayoutAtomP0{},
        Shape<Int<kBlockM>, Int<Base::kBlockN>>{}));

    // Shadow SmemLayoutO for BlockM_ dimension
    using SmemLayoutAtomO = decltype(
        composition(Swizzle<3, 3, 3>{},
                    Layout<Shape<Int<8>, Int<Base::kBlockKSmem>>,
                           Stride<Int<Base::kBlockKSmem>, _1>>{}));
    using SmemLayoutO = decltype(tile_to_shape(
        SmemLayoutAtomO{},
        Shape<Int<kBlockM>, Int<Base::kHeadDimV>>{}));

    // Half-V output layout for two-pass float32 epilogue (BlockM>=128).
    // Full SmemLayoutO (128×512×4 = 256KB) exceeds the PPU M890P SMEM ceiling;
    // 128×256 (128KB) keeps smem_size within device limit.
    using SmemLayoutO_Half = decltype(tile_to_shape(
        SmemLayoutAtomO{},
        Shape<Int<kBlockM>, Int<Base::kHeadDimV / 2>>{}));

    // Shadow SharedMemoryOutPut for BlockM_ dimension
    struct SharedMemoryOutPut {
        // For BlockM>=128: half-V float buffer (two-pass store_o).
        // For BlockM<128:  full float buffer (single-pass, fits easily).
        static constexpr int kOutBufElems = (kBlockM >= 128)
            ? cosize_v<SmemLayoutO_Half>   // 128×256 = 32768 floats = 131072 bytes
            : cosize_v<SmemLayoutO>;        // 64×512  = 32768 floats = 131072 bytes
        cute::array_aligned<float, kOutBufElems> smem_out;
    };

    // Shadow GmemTiledCopyQ for BlockM_ dimension
    static constexpr int kBlockMPerLoad = Base::CvtGemmSwzlLd ? 8 : kBlockM;
    static constexpr int bits_per_aiu_Q = kBlockMPerLoad * Base::kBlockKSmem * sizeof(typename Base::InputT) * 8;
    using Gmem_copy_struct_Q = PPU_AIU_LOAD<cute::C<bits_per_aiu_Q>, typename Base::InputT, false, kBlockMPerLoad, Base::kBlockKSmem>;
    using GmemTiledCopyQ = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_Q, typename Base::InputT>{},
                    Layout<Shape <_1,_1>,
                           Stride<_1,_1>>{},
                    Layout<Shape <Int<kBlockMPerLoad>, Int<Base::kBlockKSmem>>>{}));

    // -----------------------------------------------------------------------
    // FP8 KV cache layout constants.
    //
    // Two layouts are dispatched on HeadDimK:
    //
    //   * V3.2 (HeadDimK == 576):  per-token interleaved, 656 bytes/token
    //     [0,   512)  FP8 nope        (512 e4m3 bytes, 1 byte/elem)
    //     [512, 528)  FP32 scales     (4 floats; one per 128 nope dims)
    //     [528, 656)  BF16 rope       (64 elems * 2 bytes)
    //
    //   * MODEL1 (HeadDimK == 512):  block-level segmented FP8 cache.
    //     Per-token contiguous payload (576 bytes):
    //       [0,   448)  FP8 nope      (448 e4m3 bytes)
    //       [448, 576)  BF16 rope     (64 elems * 2 bytes)
    //     Block tail (page_block_size * 8 bytes) of e8m0 scales follows the
    //     per-token payload area:
    //       offset_in_block = page_block_size * 576 + off_in_page * 8;
    //       8 bytes per token = 7 used e8m0 scales (one per 64 nope dims) + 1 pad.
    //     PyTorch shape stride is bytes_per_token = 584 (= 576 + 8) per token.
    //
    //   * V4.1 (HeadDimK == 512):  each token has 512 FP8 E4M3 bytes followed
    //     by 16 UE8M0 scale bytes (528 bytes/token). Extra KV may instead have
    //     256 packed FP4 bytes followed by 32 E4M3 scales (288 bytes/token).
    // -----------------------------------------------------------------------
    static constexpr bool kModel1Layout         = (HeadDimK == 512);

    // -----------------------------------------------------------------------
    // KV cache layout constants -- conditioned on IsFP8.
    //
    // When IsFP8=true (existing FP8 path):
    //   Token is split into nope(FP8) + scales + rope(BF16), dequant required.
    //
    // When IsFP8=false (BF16 direct-read path):
    //   Token is HeadDimK contiguous BF16 values, no dequant/scales.
    //   kBytesPerToken = HeadDimK * 2 (all BF16).
    // -----------------------------------------------------------------------
    static constexpr int kFp8NopeBytesPerToken  = IsFP8
        ? (kV41FP8 ? 512 : (kModel1Layout ? 448 : 512))
        : 0;  // BF16 path: no FP8 nope segment
    static constexpr int kFp8ScaleBytesPerToken = IsFP8
        ? (kModel1Layout && !kV41FP8 ? 8 : 16)
        : 0;  // BF16 path: no scales
    static constexpr int kRopeElems             = 64;  // Legacy FP8 layouts only
    static constexpr int kBf16RopeBytesPerToken = IsFP8 && !kV41FP8 ? (kRopeElems * 2) : 0;
    static constexpr bool kHasRope              = IsFP8 && !kV41FP8;
    // Whether there is an EXTRA tile 8 beyond the first 8 tiles in the QK GEMM.
    // HeadDimK=576 (both FP8 V3.2 and BF16): tiles 0-7 cover dims [0,512), tile 8
    // covers dims [512,576) — needed for full dot-product. MODEL1 (512): only 8
    // tiles, no extra tile needed.
    static constexpr bool kHasExtraRopeTile      = !kModel1Layout;
    // Per-token contiguous-payload stride.
    // BF16 path: HeadDimK * sizeof(BF16) = HeadDimK * 2 bytes per token.
    static constexpr int kBytesPerToken = IsFP8
        ? (kV41FP8 ? 528 : (kModel1Layout
            ? (kFp8NopeBytesPerToken + kRopeElems * 2)                                     // 576 (MODEL1 FP8)
            : (kFp8NopeBytesPerToken + kFp8ScaleBytesPerToken + kRopeElems * 2)))          // 656 (V3.2 FP8)
        : (HeadDimK * 2);                                                                  // 1152 (BF16, 576*2)
    // Byte offset of BF16 rope inside the per-token payload (FP8 paths only).
    static constexpr int kRopeOffsetBytes = IsFP8 && !kV41FP8
        ? (kModel1Layout
            ? kFp8NopeBytesPerToken                                                          // 448 (rope right after nope)
            : (kFp8NopeBytesPerToken + kFp8ScaleBytesPerToken))                              // 528 (after nope + per-token scales)
        : 0;  // BF16 path: no separate rope offset
    // Number of nope elements per FP8 scale (one e8m0/fp32 entry covers a
    // contiguous tile of nope dims).  V3.2: 128 dims/scale (4 fp32 scales);
    // MODEL1: 64 dims/scale (7 e8m0 scales + 1 pad byte).
    static constexpr int kScaleTileSize = IsFP8 ? (kV41FP8 ? 32 : (kModel1Layout ? 64 : 128)) : 1;
    static constexpr int kNumScaleTiles = IsFP8 ? (kFp8NopeBytesPerToken / kScaleTileSize) : 0;

    // Shadow SmemLayoutQ to use the correct HeadDimK and kBlockM
    using SmemLayoutQ = decltype(tile_to_shape(
        typename Base::SmemLayoutAtom{},
        Shape<Int<kBlockM>, Int<HeadDimK>>{}));

    // Shadow SmemLayoutK to use the correct HeadDimK
    using SmemLayoutK = decltype(tile_to_shape(
        typename Base::SmemLayoutAtom{},
        Shape<Int<Base::kBlockN>, Int<HeadDimK>, Int<Base::NUM_K_BUFS>>{}));

    // Independent V buffer layout -- mirrors dequant.h's approach.
    // SmemLayoutAtomV uses Swizzle<3,3,3> so that scalar writes are compatible
    // with TSM_LD_SWZL hardware reads. The V buffer physically overlays sK buf 2
    // (unused for topk=32), so no extra SMEM is needed.
    static constexpr int kBlockKSmem_v = 64;
    static constexpr int kSwizzle_v    = 3;
    using SmemLayoutAtomV = decltype(composition(Swizzle<kSwizzle_v, 3, 3>{},
        Layout<Shape<_8, Int<kBlockKSmem_v>>, Stride<Int<kBlockKSmem_v>, _1>>{}));
    using SmemLayoutVDirect = decltype(tile_to_shape(
        SmemLayoutAtomV{},
        Shape<Int<Base::kBlockN>, Int<Base::kHeadDimV>>{}));  // (Base::kBlockN, Base::kHeadDimV)
    using SmemLayoutVtDirect = decltype(composition(
        SmemLayoutVDirect{},
        make_layout(Shape<Int<Base::kHeadDimV>, Int<Base::kBlockN>>{}, GenRowMajor{})));  // transposed V view

    // K scalar-store compatible layout -- same pattern as SmemLayoutAtomV.
    // Scalar stores address through Swizzle<kSwizzle_v,3,3> so that TSM_LD_SWZL reads
    // see correctly formatted data (same fix applied to V).
    using SmemLayoutAtomK_Direct = decltype(composition(Swizzle<kSwizzle_v, 3, 3>{},
        Layout<Shape<_8, Int<kBlockKSmem_v>>, Stride<Int<kBlockKSmem_v>, _1>>{}));
    using SmemLayoutKDirect = decltype(tile_to_shape(
        SmemLayoutAtomK_Direct{},
        Shape<Int<Base::kBlockN>, Int<HeadDimK>, Int<Base::NUM_K_BUFS>>{}));

    struct SharedMemoryPlan {
        cute::array_aligned<InputT, cosize_v<SmemLayoutQ>> smem_sQ;
        cute::array_aligned<InputT, cosize_v<SmemLayoutK>> smem_sK;
        cute::array_aligned<float, kBlockM>     smem_sM;
        cute::array_aligned<float, kBlockM + 128> sL_reduction_wksp;  // max index = my_row_max + 8 + 128
        cute::array_aligned<float, kBlockM>     smem_sScale0;
        cute::array_aligned<float, kBlockM>     smem_sScale1;

        // MODEL1 (d_qk=512): sQ has exactly 8 tiles (HeadDimK/64) — no spare
        // tile 8 to overlap sP0/sP1. Dedicate space for 2 × SmemLayoutP0.
        // V3.2 (d_qk=576): sP0/sP1 overlap with the consumed sQ tile 8 (rope).
        static constexpr int kSPModel1Elems = kModel1Layout
            ? (2 * kBlockM * Base::kBlockN) : 1;
        cute::array_aligned<InputT, kSPModel1Elems> smem_sP_model1;
        // Valid indices mask: (4 buffers, kBlockN tokens per block)
        // Cross-WG: each WG uses 2 buffers (alternating preload/softmax)
        //   WG0: bufs 0/1, WG1: bufs 2/3
        cute::array_aligned<int, 4 * Base::kBlockN> smem_valid_indices;
        static constexpr int kNumKBarriers = 2;  // Two sub-stages: tiles 0-3 and tiles 4-7/8
        __mbarrier_t barrier_Q;
        __mbarrier_t barriers_K0[kNumKBarriers];
        __mbarrier_t barriers_K1[kNumKBarriers];
    };
};

// Keep BF16 paired operands and PV4x2 while changing only the KV codec.
struct V32OptimizedDecodeTraits : Traits_v2<cutlass::bfloat16_t, 576, false, 128> {
    static constexpr bool kV32FP8 = true;
#if ACOMPUTE_VERSION >= 10500
    using SmemCopyAtomQ = Copy_Atom<SparsePairedTsmUnit16<InputT, kBlockM, false, false, 8>, InputT>;
    using SmemCopyAtomK = Copy_Atom<SparsePairedTsmUnit16<InputT, kBlockN, true, false, 8>, InputT>;
    using SmemCopyAtomVt = Copy_Atom<SparsePairedTsmUnit16<InputT, kBlockN, true, true, -1>, InputT>;
#endif
    static constexpr int kBytesPerToken = 656;
    static_assert(!IsFP8 && !kV41PairedPipeline && kHasExtraRopeTile &&
                  kBlockN == 32 && kHeadDimV == 512 && kMetadataStripeFactor == 1);
    // The host pass uses SDK 10000; only the M890 device image is launched.
#if ACOMPUTE_VERSION >= 10500
    static_assert(CvtGemmSwzlLd && kUsePv4x2);
#endif
};

// Two private CTAs process alternate batch atoms of one unchanged metadata row.
// Precision, layouts, K ranges and split-output slots are inherited from T.
template<typename T>
struct MetadataStripeTraits : public T {
    static_assert(!T::IsFP8 && T::kBlockM == 128 &&
                  (T::kHeadDim == 512 || T::kHeadDim == 576) &&
                  std::is_same_v<typename T::InputT, cutlass::bfloat16_t>,
                  "MetadataStripeTraits is BF16 D512/D576 M128 only");
    static constexpr int kMetadataStripeFactor = 2;
};

namespace flashmla::dsa::hs64 {

using namespace cute;

template<int Arch>
struct Hs64BaseTraits {
    static_assert(Arch == 80 || Arch == 89);
    static constexpr int kArch = Arch;
    using InputT = cutlass::bfloat16_t;
    using ElementAccum = float;
    using index_t = Flash_fwd_params::index_t;

    static constexpr int kBlockN = Config::BLOCK_SIZE_N;
    static constexpr int kHeadDimV = Config::HEAD_DIM_V;

    static constexpr int NUM_THREADS = 512;

    using MMA_Atom_Arch = MMA_Atom<std::conditional_t<Arch == 80,
        PPU_16x16x16_F32BF16BF16F32_TN,
        PPU0015_16x16x16_F32BF16BF16F32_TN>>;
    // Match the SM80 M128 simulated-AIU layout: four 16-column slabs.
    using SmemLayoutOperandAtom = std::conditional_t<Arch == 80,
        decltype(tile_to_shape(composition(Swizzle<1, 3, 3>{},
            Layout<Shape<_8, _16>, Stride<_16, _1>>{}), Shape<_64, _64>{})),
        decltype(composition(Swizzle<3, 3, 3>{},
            Layout<Shape<_8, _64>, Stride<_64, _1>>{}))>;
    static constexpr int kScoreLaneStride = Arch == 80 ? 1 : 2;
    using PStoreWord = std::conditional_t<Arch == 80, uint16_t, uint32_t>;

    static constexpr int kBlockKSmem = 64;

    using SmemLayoutAtom = Layout<Shape<_8, Int<kBlockKSmem>>, Stride<Int<kBlockKSmem>, _1>>;

    using SmemCopyAtomO = Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, InputT>;
    using SmemCopyAtomOaccum = Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<64>, ElementAccum>;

    using SmemCopyAtomS = Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, InputT>;

    using SmemCopyAtomP = Copy_Atom<PPU_U32x4_LDSM_N, InputT>;

    static constexpr int bits_per_aiu_KV = kBlockN * kBlockKSmem * sizeof(InputT) * 8;
    using Gmem_copy_struct_KV = PPU_AIU_LOAD<cute::C<bits_per_aiu_KV>, InputT, false, kBlockN, kBlockKSmem>;

    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(InputT);
    static constexpr int kGmemThreadsPerRow = kBlockKSmem / kGmemElemsPerLoad;
    static_assert(NUM_THREADS % kGmemThreadsPerRow == 0, "kNThreads must be a multiple of kGmemThreadsPerRow");
    using GmemLayoutAtom = Layout<Shape <Int<NUM_THREADS / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;

    using GmemTiledCopyKV = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_KV, InputT>{},
                    Layout<Shape <_1,_1>,
                           Stride<_1,_1>>{},
                    Layout<Shape <Int<kBlockN>, Int<kBlockKSmem>>>{}));

    using GmemTiledCopyO = decltype(
        make_tiled_copy(Copy_Atom<DefaultCopy, InputT>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, _8>>{}));  // Val layout, 8 vals per store

    using GmemLayoutAtomOaccum =
        Layout<Shape <Int<NUM_THREADS / 16>, _16>,  // Thread layout, 16 threads per row
               Stride< _16, _1>>;

    using GmemTiledCopyOaccum = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<32>, ElementAccum>{},
                        GmemLayoutAtomOaccum{},
                        Layout<Shape < _1, _1>>{}));  // Val layout, 4 vals per store
};

// HS64 uses BF16 MMA operands. The V4.1 instance converts FP8/FP4 cache
// values into BF16 in the load pipeline; other geometries keep their kernels.
template<int HeadDimK, bool GuardIndices = true, int Arch = 89,
         bool IsV41FP8 = false, bool IsExtraFP4 = false>
struct Hs64Traits : public Hs64BaseTraits<Arch> {
    static_assert(HeadDimK == 512 || HeadDimK == 576);
    static_assert(!IsV41FP8 || HeadDimK == 512);
    static_assert(!IsExtraFP4 || IsV41FP8);

    using Base = Hs64BaseTraits<Arch>;
    using InputT = typename Base::InputT;
    using kv_offset_t = std::conditional_t<IsV41FP8, uint32_t, typename Base::index_t>;

    // Unchecked prefetch is reserved for the host-selected full-tile path.
    static constexpr bool kGuardIndices = GuardIndices;
    static constexpr bool kIsPrefill = false;
    static constexpr bool kGroupPrefillQueries = false;
    static constexpr bool kMultiPrefillHeadTiles = false;
    static constexpr bool kParkQ5Fragment = false;
    static constexpr bool kV41FP8 = IsV41FP8;
    static constexpr bool kV40FP8 = false;
    static constexpr bool kQuantizedCache = IsV41FP8;
    static constexpr bool kExtraFP4 = IsExtraFP4;

    static constexpr int kHeadDim = HeadDimK;
    static constexpr int kBlockM = 64;
    static constexpr int BLOCK_SIZE_M = kBlockM;

    // Match dense PPU1.5's paired-cube storage; SM80 keeps its native layout.
    // Quantized loaders retain their validated unpaired BF16 staging layout.
    static constexpr bool kUsePairedCubes = Arch == 89 && !IsV41FP8;

    // The (4,2) cross-cut splits kBlockN columns across two N-warps, so their
    // per-row softmax max/sum must be merged (see wg*_bunch_0).
    static constexpr int kAtomLayoutM = 4;
    static constexpr int kAtomLayoutN = 2;
    static constexpr bool kIsCrossCut = true;
    // Keep QK on (4,2), but give PV twice as many N-warps. PV always has the
    // same P[64x64] x V[64x512] shape, independent of HeadDimK, so both HS64
    // instances use the deterministic sliced-load path.
    static constexpr bool kUsePv2x4 = true;
    // Both HS64 head dimensions use the split low/high QK weave. D576 carries
    // one extra high tile, but shares the same buffer hand-off schedule.
    static constexpr bool kUseQkWeave = true;
    // The per-warpgroup reader drains establish explicit ownership of all four
    // V-buffer halves, so the extra CTA-wide rendezvous is redundant.
    static constexpr bool kKeepQkWeaveBar5 = false;
    static constexpr int kPvAtomLayoutM = kUsePv2x4 ? 2 : kAtomLayoutM;
    static constexpr int kPvAtomLayoutN = 8 / kPvAtomLayoutM;
    // Number of threads covered by TiledMMA; used for wrapping idx_in_warpgroup
    static constexpr int kMmaThreads = kAtomLayoutM * kAtomLayoutN * 32;

    static constexpr int NUM_K_BUFS = 2;
    static constexpr int kBlockN = 64;

    // Eight lanes copy 16 B each, giving one contiguous 128 B request per sparse
    // token. A 256-thread warpgroup therefore covers 32 tokens per copy wave;
    // kBlockN=64 uses two waves while kBlockN=32 uses one.
    static constexpr int kGmemElemsPerLoad = 8;                       // uint128 / bf16
    static constexpr int kGmemThrPerTok    = 8;
    static constexpr int kGmemTokPerPass   = (Base::NUM_THREADS / 2) / kGmemThrPerTok;
    static constexpr int kGmemPasses       = kBlockN / kGmemTokPerPass;
    static constexpr int kGmemElemsPerTile = kGmemThrPerTok * kGmemElemsPerLoad;
    static constexpr int kNumKTiles        = HeadDimK / kGmemElemsPerTile;
    static constexpr int kValidTokensPerWord = 4;
    static constexpr int kValidWords = (kBlockN + kValidTokensPerWord - 1) / kValidTokensPerWord;
    static constexpr int kStage1KTiles     = 256 / kGmemElemsPerTile;  // dims [0,256)
    static_assert(kGmemTokPerPass * kGmemPasses == kBlockN,
                  "kBlockN must be a whole number of gather passes");
    static_assert(kNumKTiles * kGmemElemsPerTile == HeadDimK,
                  "kGmemElemsPerTile must divide HeadDimK");
    static_assert(kStage1KTiles * kGmemElemsPerTile == 256,
                  "kGmemElemsPerTile must divide the 256-dim stage boundary");

    using TiledMma = TiledMMA<
        typename Base::MMA_Atom_Arch,
        Layout<Shape<Int<kAtomLayoutM>, Int<kAtomLayoutN>, _1>>,
        Tile<Int<16 * kAtomLayoutM>, Int<16 * kAtomLayoutN>, _16>>;

    using TiledMmaPV = TiledMMA<
        typename Base::MMA_Atom_Arch,
        Layout<Shape<Int<kPvAtomLayoutM>, Int<kPvAtomLayoutN>, _1>>,
        Tile<Int<16 * kPvAtomLayoutM>, Int<16 * kPvAtomLayoutN>, _16>>;

    // Paired 16x64 cubes use the same SDK descriptors as dense MLA.
#if ACOMPUTE_VERSION >= 10500
    using SmemCopyOpQ = std::conditional_t<kUsePairedCubes,
        PPU0015_TSM_LD_SWZL_CVT<InputT, 16, 64, kBlockM, 128, false, false, 1, true, 8>,
        PPU_TSM_LD_SWZL<InputT, kBlockM, Base::kBlockKSmem, false, false, 1>>;
#else
    using SmemCopyOpQ = PPU_TSM_LD_SWZL<typename Base::InputT, kBlockM, Base::kBlockKSmem, false, false, 1>;
#endif
    using SmemCopyAtomQ = Copy_Atom<SmemCopyOpQ, typename Base::InputT>;

    // Shadow SmemCopyOpK/Vt on kBlockN. The TSM_LD_SWZL descriptor's row count
    // sets the CUBE stride the hardware uses to step between HeadDim tiles, so
    // it must match sK's actual row count. Base's 32 makes tile t land at
    // t*(32*64) instead of t*(kBlockN*64) -- with kBlockN=64 the rope tile 8
    // reads tile 4's nope data instead (probe: QK score 576 vs 8928).
#if ACOMPUTE_VERSION >= 10500
    using SmemCopyOpK = std::conditional_t<kUsePairedCubes,
        PPU0015_TSM_LD_SWZL_CVT<InputT, 16, 64, kBlockN, 128, true, false, 1, true, 8>,
        PPU_TSM_LD_SWZL<InputT, kBlockN, Base::kBlockKSmem, true, false, 1>>;
    using SmemCopyOpVt = std::conditional_t<kUsePairedCubes,
        PPU0015_TSM_LD_SWZL_CVT<InputT, 16, 64, kBlockN, 128, true, true, 1, true, -1>,
        PPU_TSM_LD_SWZL<InputT, kBlockN, Base::kBlockKSmem, true, true, 1>>;
#else
    using SmemCopyOpK = PPU_TSM_LD_SWZL<typename Base::InputT, kBlockN, Base::kBlockKSmem, true, false, 1>;
    using SmemCopyOpVt = PPU_TSM_LD_SWZL<typename Base::InputT, kBlockN, Base::kBlockKSmem, true, true, 1>;
#endif
    using SmemCopyAtomK = Copy_Atom<SmemCopyOpK, typename Base::InputT>;
    using SmemCopyAtomVt = Copy_Atom<SmemCopyOpVt, typename Base::InputT>;

    // The shared-P layout is specific to M64N64. A 64-element BF16 row needs
    // all three swizzle bits to match TSM_LD_SWZL, including m-bit-2 -> k-bit-5.
    static_assert(kBlockM == 64 && kBlockN == 64, "HS64 requires M64N64 tiles");
    static constexpr int kSwizzleP0 = 3;
    using SmemLayoutAtomP0 = std::conditional_t<Arch == 80,
        typename Base::SmemLayoutOperandAtom, decltype(
        composition(Swizzle<kSwizzleP0, 3, 3>{},
        Layout<Shape<Int<kBlockM>, Int<kBlockN>>,
                        Stride<Int<kBlockN>, _1>>{}))>;
    using SmemLayoutP0 = decltype(tile_to_shape(
        SmemLayoutAtomP0{},
        Shape<Int<kBlockM>, Int<kBlockN>>{}));
    using SmemLayoutPTsm = decltype(tile_to_shape(
        typename Base::SmemLayoutAtom{}, Shape<Int<kBlockM>, Int<kBlockN>>{}));

    // Shadow SmemCopyAtomP for the (4,2) cross-cut P read: Base's
    // PPU_U32x4_LDSM_N partition mis-maps the N-warp half of sP under (4,2)
    // (probe: K-tile 1 read back all zeros, PV lost 3/4). The verified non-WI
    // cross-cut kernel (flash_sparse_fwd_kernel.h, 10500 branch) reads sP with
    // PPU_TSM_LD_SWZL + mix tensor + N-warp-folded thread slice; match it.
    // (8,1) keeps Base's LDSM_N + bare sP, which is what M128 was validated on.
    using SmemCopyAtomP = std::conditional_t<
        kIsCrossCut,
        Copy_Atom<PPU_TSM_LD_SWZL<typename Base::InputT, kBlockM, kBlockN, false, false, 1>,
                  typename Base::InputT>,
        typename Base::SmemCopyAtomP>;

    // M64 output layout.
    using SmemLayoutAtomO = decltype(
        composition(Swizzle<3, 3, 3>{},
                    Layout<Shape<Int<8>, Int<Base::kBlockKSmem>>,
                           Stride<Int<Base::kBlockKSmem>, _1>>{}));
    using SmemLayoutO = decltype(tile_to_shape(
        SmemLayoutAtomO{},
        Shape<Int<kBlockM>, Int<Base::kHeadDimV>>{}));

    // Half-V output layout for two-pass float32 epilogue (BlockM>=128).
    // Full SmemLayoutO (128×512×4 = 256KB) exceeds the PPU M890P SMEM ceiling;
    // 128×256 (128KB) keeps smem_size within device limit.
    using SmemLayoutO_Half = decltype(tile_to_shape(
        SmemLayoutAtomO{},
        Shape<Int<kBlockM>, Int<Base::kHeadDimV / 2>>{}));

    // M64 output staging.
    struct SharedMemoryOutPut {
        // For BlockM>=128: half-V float buffer (two-pass store_o).
        // For BlockM<128:  full float buffer (single-pass, fits easily).
        static constexpr int kOutBufElems = (kBlockM >= 128)
            ? cosize_v<SmemLayoutO_Half>   // 128×256 = 32768 floats = 131072 bytes
            : cosize_v<SmemLayoutO>;        // 64×512  = 32768 floats = 131072 bytes
        cute::array_aligned<float, kOutBufElems> smem_out;
    };

    // M64 Q global-memory copy.
    static constexpr int kQRowsPerLoad = kUsePairedCubes ? 8 : kBlockM;
    static constexpr int kQBarrierThreads = 32 * (kBlockM / kQRowsPerLoad);
    static constexpr int bits_per_aiu_Q = kQRowsPerLoad * Base::kBlockKSmem * sizeof(typename Base::InputT) * 8;
    using Gmem_copy_struct_Q = PPU_AIU_LOAD<cute::C<bits_per_aiu_Q>, typename Base::InputT, false, kQRowsPerLoad, Base::kBlockKSmem>;
    using GmemTiledCopyQ = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_Q, typename Base::InputT>{},
                    Layout<Shape <_1,_1>,
                           Stride<_1,_1>>{},
                    Layout<Shape <Int<kQRowsPerLoad>, Int<Base::kBlockKSmem>>>{}));

    // D576 has a ninth QK tile covering dims [512,576); D512 has eight tiles.
    static constexpr bool kHasExtraKTile = HeadDimK == 576;
    // D512 keeps its last Q tile in the existing rQ8 fragment. D576 leaves Q8
    // in shared memory and instead keeps Q4..Q7 resident: their four contiguous
    // raw cubes form the alternate high-K/V bank used by the no-bar4 pipeline.
    static constexpr bool kUseEvenHighBank = true;
    static constexpr bool kCacheLastQTile = !kHasExtraKTile;
    static constexpr int kCachedQTile = kCacheLastQTile ? (kNumKTiles - 1) : 0;
    // Both HS64 instances reuse Q many times. Keep the adjacent high tile in
    // registers as well: tile 6 for D512 and tile 7 for D576.
    static constexpr bool kCachePrevQTile = true;
    static constexpr int kCachedPrevQTile = kCachePrevQTile ? (kNumKTiles - 2) : 0;
    // Tile 4 is the first high-half Q consumer after the K mbarrier wait. Keep it
    // resident alongside tiles 6 and 7 on the active d512 cross-cut path.
    static constexpr bool kCacheFirstHighQTile = true;
    static constexpr int kCachedFirstHighQTile = kCacheFirstHighQTile ? 4 : 0;
    static constexpr bool kCacheD576MiddleQTiles = kHasExtraKTile;
    static constexpr int kBytesPerToken = IsV41FP8 ? 528 : HeadDimK * sizeof(InputT);

    // Shadow SmemLayoutQ to use the correct HeadDimK and kBlockM
    using SmemLayoutQ = decltype(tile_to_shape(
        typename Base::SmemLayoutAtom{},
        Shape<Int<kBlockM>, Int<HeadDimK>>{}));

    // Shadow SmemLayoutK to use the correct HeadDimK
    using SmemLayoutK = decltype(tile_to_shape(
        typename Base::SmemLayoutAtom{},
        Shape<Int<kBlockN>, Int<HeadDimK>, Int<NUM_K_BUFS>>{}));

    // V view layout over each current K buffer.
    static constexpr int kBlockKSmem_v = 64;
    static constexpr int kSwizzle_v    = 3;
    // TSM descriptors use logical 64-column cubes, not the physical SM80
    // async-copy layout. M128 likewise separates sK from its sKSim write view.
    using SmemLayoutAtomV = decltype(composition(Swizzle<kSwizzle_v, 3, 3>{},
        Layout<Shape<_8, Int<kBlockKSmem_v>>, Stride<Int<kBlockKSmem_v>, _1>>{}));
    using SmemLayoutVDirect = decltype(tile_to_shape(
        SmemLayoutAtomV{},
        Shape<Int<kBlockN>, Int<Base::kHeadDimV>>{}));  // (kBlockN, Base::kHeadDimV)
    using SmemLayoutVtDirect = decltype(composition(
        SmemLayoutVDirect{},
        make_layout(Shape<Int<Base::kHeadDimV>, Int<kBlockN>>{}, GenRowMajor{})));  // transposed V view

    // K layout matching the TSM_LD_SWZL read pattern.
    using SmemLayoutAtomK_Direct = SmemLayoutAtomV;
    using SmemLayoutKDirect = decltype(tile_to_shape(
        SmemLayoutAtomK_Direct{},
        Shape<Int<kBlockN>, Int<HeadDimK>, Int<NUM_K_BUFS>>{}));
    using SmemLayoutKStore = decltype(tile_to_shape(
        typename Base::SmemLayoutOperandAtom{}, Shape<Int<kBlockN>, Int<HeadDimK>>{}));

    // Four contiguous 64-dim tiles. For D576 the same layout is rebound either
    // to buf0 tile4 or to the raw sQ4 base, allowing the even high half to
    // ping-pong without changing the QK/PV operand layouts.
    static constexpr int kHigh4Dim = 4 * kBlockKSmem_v;
    using SmemLayoutKHigh4 = decltype(tile_to_shape(
        SmemLayoutAtomK_Direct{},
        Shape<Int<kBlockN>, Int<kHigh4Dim>>{}));
    using SmemLayoutKHigh4Store = decltype(tile_to_shape(
        typename Base::SmemLayoutOperandAtom{}, Shape<Int<kBlockN>, Int<kHigh4Dim>>{}));
    using SmemLayoutVtHigh4 = decltype(composition(
        SmemLayoutKHigh4{},
        make_layout(Shape<Int<kHigh4Dim>, Int<kBlockN>>{}, GenRowMajor{})));

    struct SharedMemoryPlan {
        cute::array_aligned<InputT, cosize_v<SmemLayoutQ>> smem_sQ;
        cute::array_aligned<InputT, cosize_v<SmemLayoutK>> smem_sK;
        cute::array_aligned<float, kBlockM>     smem_sM;
        cute::array_aligned<float, kBlockM + 128> sL_reduction_wksp;  // max index = my_row_max + 8 + 128
        cute::array_aligned<float, kBlockM>     smem_sScale0;
        cute::array_aligned<float, kBlockM>     smem_sScale1;

        // Cross-cut (4,2) only: per-(WG,N-warp) partial softmax max/sum staging,
        // used to merge the two N-warps' partials. Layout: [WG*2 + n_warp][row].
        // 1 element placeholder on the non-cross-cut (8,1) path.
        cute::array_aligned<float, kIsCrossCut ? 4 * kBlockM : 1> smem_cross_n_reduction;

        // Two independent sP buffers are required by the cross-cut remote-P
        // path. In particular, d_qk=576 must not reuse sQ tile 8: both
        // warpgroups read that Q tile into registers, and a leading warpgroup
        // could otherwise overwrite it through sP0 before its peer has read it.
        // Each base remains CUBE-aligned for TSM_LD_SWZL addressing.
        static constexpr size_t kSPElems = size_t{2} * kBlockM * kBlockN;
        static constexpr size_t kSPAlign = size_t{kBlockM} * kBlockN * sizeof(InputT);
        cute::array_aligned<InputT, kSPElems, kSPAlign> smem_sP;
        // Four alternating valid-mask buffers: WG0 uses 0/1 and WG1 uses 2/3.
        // D512 packs four token-valid bits per word. D576 retains each warp's
        // raw ballot and decodes both copy waves from eight words per buffer.
        cute::array_aligned<unsigned int, 4 * kValidWords> smem_valid_indices;
        static constexpr int kNumKBarriers = 2;  // Two sub-stages: tiles 0-3 and tiles 4-7/8
        __mbarrier_t barrier_Q;
        __mbarrier_t barriers_K0[kNumKBarriers];
        __mbarrier_t barriers_K1[kNumKBarriers];

        // D512 cannot reuse raw Q4..Q7: Q5 remains live in shared memory.
        // The loader statically checks offset 229376 and 8192-byte alignment.
        // D576 keeps the existing cached-Q bank; its placeholder fits padding.
        struct EmptyEvenHighBank {};
        using EvenHighBank = std::conditional_t<
            kHasExtraKTile, EmptyEvenHighBank,
            cute::array_aligned<InputT, cosize_v<SmemLayoutKHigh4>, kSPAlign>>;
        EvenHighBank smem_even_high;
    };
};

struct Hs64V40Traits : Hs64Traits<512, true, 89, true, false> {
    static constexpr bool kV41FP8 = false;
    static constexpr bool kV40FP8 = true;
    static constexpr bool kQuantizedCache = true;
    static constexpr int kBytesPerToken = 576;
};

// Each CTA owns one M64 head tile, without split-KV. Query grouping is
// selected by the launcher only when enough independent CTAs remain.
template<int HeadDimK, int Arch = 89, bool GroupQueries = true,
         bool MultiHeadTiles = false>
struct Hs64PrefillTraits : public Hs64Traits<HeadDimK, false, Arch> {
    using Base = Hs64Traits<HeadDimK, false, Arch>;
    static constexpr bool kIsPrefill = true;
    static constexpr bool kGroupPrefillQueries = GroupQueries;
    static constexpr bool kMultiPrefillHeadTiles = MultiHeadTiles;
    static constexpr bool kParkQ5Fragment = HeadDimK == 512 && Arch == 89;

    // Keep the exact paired-Q5 register image after raw Q4..Q7 becomes an
    // alternating K0-low bank. Move metadata into the existing pre-P padding;
    // the total shared-memory allocation remains 256 KiB.
    struct ParkedQ5SharedMemoryPlan {
        using InputT = typename Base::InputT;
        cute::array_aligned<InputT, cosize_v<typename Base::SmemLayoutQ>> smem_sQ;
        cute::array_aligned<InputT, cosize_v<typename Base::SmemLayoutK>> smem_sK;
        cute::array_aligned<float, Base::kBlockM> smem_sM;
        cute::array_aligned<float, Base::kBlockM + 128> sL_reduction_wksp;
        cute::array_aligned<float, Base::kBlockM> smem_sScale0;
        cute::array_aligned<float, Base::kBlockM> smem_sScale1;
        cute::array_aligned<float, 4 * Base::kBlockM> smem_cross_n_reduction;
        cute::array_aligned<unsigned int, 4 * Base::kValidWords> smem_valid_indices;
        static constexpr int kNumKBarriers = 2;
        __mbarrier_t barrier_Q;
        __mbarrier_t barriers_K0[kNumKBarriers];
        __mbarrier_t barriers_K1[kNumKBarriers];
        static constexpr size_t kSPElems = size_t{2} * Base::kBlockM * Base::kBlockN;
        static constexpr size_t kSPAlign = size_t{Base::kBlockM} * Base::kBlockN * sizeof(InputT);
        cute::array_aligned<InputT, kSPElems, kSPAlign> smem_sP;
        cute::array_aligned<InputT, Base::kBlockM * 64, kSPAlign> smem_parked_q5;
        cute::array_aligned<InputT, cosize_v<typename Base::SmemLayoutKHigh4>, kSPAlign> smem_even_high;
    };
    using SharedMemoryPlan = std::conditional_t<
        kParkQ5Fragment, ParkedQ5SharedMemoryPlan, typename Base::SharedMemoryPlan>;
    static_assert(!kParkQ5Fragment || (
        offsetof(ParkedQ5SharedMemoryPlan, smem_sQ) == 0 &&
        offsetof(ParkedQ5SharedMemoryPlan, smem_sK) == 65536 &&
        offsetof(ParkedQ5SharedMemoryPlan, smem_valid_indices) == 199168 &&
        offsetof(ParkedQ5SharedMemoryPlan, smem_sP) == 204800 &&
        offsetof(ParkedQ5SharedMemoryPlan, smem_parked_q5) == 221184 &&
        offsetof(ParkedQ5SharedMemoryPlan, smem_even_high) == 229376 &&
        sizeof(ParkedQ5SharedMemoryPlan) == 262144));
#if ACOMPUTE_VERSION >= 10500
    // Match the paired Q descriptors using 16-byte-unit address arithmetic.
    using SmemCopyOpQ = std::conditional_t<Arch == 89 && HeadDimK == 576 && GroupQueries && !MultiHeadTiles,
        SparsePairedTsmUnit16<typename Base::InputT, Base::kBlockM, false, false, 8>,
        typename Base::SmemCopyOpQ>;
    using SmemCopyAtomQ = Copy_Atom<SmemCopyOpQ, typename Base::InputT>;
    using SmemCopyOpK = std::conditional_t<Arch == 89,
        SparsePairedTsmUnit16<typename Base::InputT, Base::kBlockN, true, false, 8>,
        typename Base::SmemCopyOpK>;
    using SmemCopyAtomK = Copy_Atom<SmemCopyOpK, typename Base::InputT>;
#endif
};

}  // namespace flashmla::dsa::hs64

namespace flashmla::dsa::v41 {

using namespace cute;

struct SparseDecodeV41CacheParams {
    void *__restrict__ kv;
    int quant_page_size;
    int64_t quant_block_stride;
};
static_assert(std::is_standard_layout_v<SparseDecodeV41CacheParams>);
static_assert(std::is_trivially_copyable_v<SparseDecodeV41CacheParams>);

struct SparseDecodeV41TileParams {
    int s_q, s_kv, h_q, d_qk, topk;
    float sm_scale_div_log2;
    void *q, *kv;
    int *indices;
    float *attn_sink;
    int64_t stride_q_s_q, stride_q_h_q;
    void *out, *lse;
    int quant_page_size;
    int64_t quant_block_stride;

    void *extra_kv;
    int *extra_indices;
    int extra_s_kv, extra_page_size;
    int64_t extra_block_stride;
    int main_length, extra_length, main_storage_topk, extra_storage_topk;
    int main_padded_length, start_block, end_block;
    bool partial_output;
};

struct SparseDecodeV41Scheduler;
struct V41RowAddress64;
struct V41RowAddress32;

struct SparseDecodeV41CacheAdapter {
    template<typename T>
    static __forceinline__ __device__ V41RowAddress32 prepare_scope_row32(
        const typename T::Params &, int token_idx, bool valid, int loaded_block);

    template<int S, int E, typename T>
    static __forceinline__ __device__ auto register_load_scope_row32(
        const typename T::Params &, int tidx, int token_idx, bool valid,
        int loaded_block, const V41RowAddress32 &row);

    template<int S, int E, typename T, bool FRONT_DRAIN, typename RawK>
    static __forceinline__ __device__ void load_scope_row32(
        const typename T::Params &, RawK &, int tidx, int token_idx,
        bool valid, int loaded_block, const V41RowAddress32 &row);

    template<typename T>
    static __forceinline__ __device__ typename T::InputT *prepare_page_base64(
        const typename T::Params &, int token_idx, bool valid, int loaded_block);

    template<int S, int E, typename T>
    static __forceinline__ __device__ auto register_load_page64(
        const typename T::Params &, int tidx, int token_idx, bool valid,
        int loaded_block, const typename T::InputT *page_base);

    template<int S, int E, typename T, bool FRONT_DRAIN, typename RawK>
    static __forceinline__ __device__ void load_page64(
        const typename T::Params &, RawK &, int tidx, int token_idx,
        bool valid, int loaded_block, const typename T::InputT *page_base);

    template<int S, int E, typename T>
    static __forceinline__ __device__ auto register_load(
        const typename T::Params &, int tidx, int token_idx, bool valid, int block_idx);

    template<int S, int E, typename T, bool FRONT_DRAIN, typename RawK, typename Packet>
    static __forceinline__ __device__ void register_finish(
        const typename T::Params &, RawK &, int tidx, int token_idx,
        bool valid, const Packet &packet);

    template<int S, int E, typename T, bool FRONT_DRAIN, typename RawK>
    static __forceinline__ __device__ void load(
        const typename T::Params &, RawK &, int tidx, int token_idx,
        bool valid, int block_idx, bool async_preissued=false);

    template<int S, int E, typename T>
    static __forceinline__ __device__ void async_issue(
        const typename T::Params &, int tidx, int token_idx, bool valid, int block_idx);
};

// Fixed BF16/D512/SM89 layout from the validated paired tile. Keep the
// AIU copy atoms, shared-memory member order, and full output tile unchanged.
struct SparseDecodeV41BaseTraits : Traits_v2<cutlass::bfloat16_t, 512, true> {
    // Reuse the existing WI geometry, MMA and P/O layouts. V4.1 changes the
    // paired Q/K copy descriptors, K staging view and shared-memory ownership.
    using PairedCopyTraits = Traits<cutlass::bfloat16_t, true>;
    static constexpr int HEAD_DIM = 512;
    static constexpr int Arch = 89;
    static constexpr int Arch_value = Arch;
    static constexpr int NUM_TILES = kHeadDim / 64;
    static constexpr bool kUsePairedCubes = true;
    static constexpr int kQRowsPerLoad = 8;
    static constexpr bool kCacheLastQ = false;

    using SmemCopyOpQ = typename PairedCopyTraits::SmemCopyOpQ;
    using SmemCopyOpK = typename PairedCopyTraits::SmemCopyOpK;
    using SmemCopyOpVt = typename PairedCopyTraits::SmemCopyOpVt;
    using SmemCopyAtomQ = typename PairedCopyTraits::SmemCopyAtomQ;
    using SmemCopyAtomK = typename PairedCopyTraits::SmemCopyAtomK;
    using SmemCopyAtomVt = typename PairedCopyTraits::SmemCopyAtomVt;
    static constexpr int bits_per_aiu_Q = PairedCopyTraits::bits_per_aiu_Q;
    using Gmem_copy_struct_Q = typename PairedCopyTraits::Gmem_copy_struct_Q;
    using GmemTiledCopyQ = typename PairedCopyTraits::GmemTiledCopyQ;

    using SmemLayoutAtomQ = SmemLayoutAtom;
    using SmemLayoutAtomK = SmemLayoutAtom;
#if ACOMPUTE_VERSION == 10000
    using SmemLayoutAtomKSim = decltype(tile_to_shape(
        composition(Swizzle<1, 3, 3>{}, Layout<Shape<_8, _16>, Stride<_16, _1>>{}),
        Shape<Int<kBlockN>, Int<kBlockKSmem>>{}));
#else
    using SmemLayoutAtomKSim = decltype(composition(
        Swizzle<kSwizzle, 3, 3>{},
        Layout<Shape<_8, Int<kBlockKSmem>>, Stride<Int<kBlockKSmem>, _1>>{}));
#endif
    using SmemLayoutKSim = decltype(tile_to_shape(
        SmemLayoutAtomKSim{},
        Shape<Int<kBlockN>, Int<kHeadDim>, Int<NUM_K_BUFS>>{}));
    using SmemLayoutV_ = decltype(tile_to_shape(
        SmemLayoutAtomK{}, Shape<Int<kBlockN>, Int<kHeadDimV>>{}));
    using SmemLayoutV = decltype(composition(
        SmemLayoutV_{},
        make_layout(Shape<Int<kHeadDimV>, Int<kBlockN>>{}, GenRowMajor{})));

    struct SharedMemoryPlanBase {
        cute::array_aligned<InputT, cosize_v<SmemLayoutQ>> smem_sQ;
        cute::array_aligned<InputT, cosize_v<SmemLayoutK>> smem_sK;
        cute::array_aligned<float, kBlockM> smem_sM;
        cute::array_aligned<float, 2*kBlockM> sL_reduction_wksp;
        cute::array_aligned<float, kBlockM> smem_sScale0;
        cute::array_aligned<float, kBlockM> smem_sScale1;
        // Keep barrier offsets ahead of validity storage: every iteration
        // accesses these members on the critical load/compute path.
        __mbarrier_t barrier_Q;
        __mbarrier_t barriers_K0[kHeadDim/256];
        __mbarrier_t barriers_K1[kHeadDim/256];
        // Per-token validity flags for the invalid-token mask in softmax; the
        // topk_length right border is folded into each flag at the write points
        // (absolute topk position < seqlen_k), so the flag is the single masking
        // criterion and no separate border mask exists.
        // 4 buffer slots: WG0 owns slots 0/1, WG1 owns slots 2/3.
        cute::array_aligned<int, 4*kBlockN> smem_valid_indices;
    };

    struct SharedMemoryPlanPaired : SharedMemoryPlanBase {
        // Paired D512 keeps all Q tiles in shared memory; P must not overwrite Q7.
        cute::array_aligned<InputT, 2 * kBlockM * kBlockN> smem_sP;
    };
    using SharedMemoryPlan = std::conditional_t<kUsePairedCubes && HEAD_DIM == 512,
        SharedMemoryPlanPaired, SharedMemoryPlanBase>;

    using SharedMemoryOutPut = typename PairedCopyTraits::SharedMemoryOutPut;

    static constexpr size_t kSmemBudgetBytes = 256 * 1024;  // 262144
    static_assert(sizeof(SharedMemoryPlan) <= kSmemBudgetBytes,
                  "SharedMemoryPlan exceeds the 256 KiB PPU SMEM budget");
    static_assert(sizeof(SharedMemoryOutPut) <= kSmemBudgetBytes,
                  "SharedMemoryOutPut exceeds the 256 KiB PPU SMEM budget");

};

struct SparseDecodeV41Traits : SparseDecodeV41BaseTraits {
    // Select the V4.1 paired pipeline without enabling the legacy QK/PV variants.
    static constexpr bool kV41PairedPipeline = true;
    static constexpr bool kFusedNativeDecode = false;
    static __forceinline__ __device__ float score_scale(float scale, int) {
        return scale;
    }
    static constexpr int kAtomLayoutM = 8;
    static constexpr int kMmaThreads = 256;
    static constexpr bool kIsCrossCut = false;
    static constexpr bool kUsePv4x2 = false;
    static constexpr int kPvAtomLayoutM = 8;
    using TiledMmaPV = TiledMma;
    using SmemCopyAtomPV = SmemCopyAtomP;
    static constexpr bool kHasExtraRopeTile = false;
    static constexpr int HEAD_DIM = 512;
    static constexpr int Arch = 89;
    static constexpr bool kCacheOffset32 = false;
    static constexpr bool kDecodeNativeFP4Steady = false;
    static constexpr bool kDecodeFixedExtraFP8Steady = false;
    static constexpr bool kDecodeFixedExtraIndex = false;
    static constexpr bool kDecodeFP8ScopeRow32 = false;
    static constexpr bool kDecodeFP8WG1EarlyPacket = false;
    static constexpr bool kDecodeFP4WG1RemotePVBeforeFinish = false;
    static constexpr bool kDecodeFP4WG1FirstFinishAfterScale1 = false;
    static constexpr bool kDecodeFP4WG0Scale0SchedBound = false;
    static constexpr bool kDecodeFP8WG1SupplyAfterScale1 = false;
    static constexpr bool kDecodeFP8WG0FinishAfterP0 = false;
    static constexpr bool kQuantCache = true;
    static constexpr bool kAllValidNoLengths = false;
    static constexpr bool kFP4Cache = false;
};

} // namespace flashmla::dsa::v41
