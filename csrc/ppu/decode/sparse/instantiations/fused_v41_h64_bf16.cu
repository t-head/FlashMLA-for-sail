#include "sparse/fused_v41_hs64.cuh"
#include "decode/sparse/sparse_decode_wg.h"
#include "decode/sparse/paired_decode.cuh"
#include "kerutils/common/api_compat.h"
#include <algorithm>
#include <mutex>
#include <map>
#include <set>
#include <type_traits>
#include <utility>

namespace flashmla::dsa::hs64::head_split {

struct Hs64SmallSplitScratch {
    float* acc;      // [kSmallSplitMaxSlots][16][512][4]
    float* lse_max;  // [kSmallSplitMaxSlots][64]
    float* lse_sum;  // [kSmallSplitMaxSlots][64]
    int*   arrived;  // [kSmallSplitMaxRows]
};

struct Hs64SmallSplitConfig {
    int start_pair;
    int end_pair;
    int part_idx;
    int num_parts;
    int slot_base;
    int tail_row;
};

namespace fused = flashmla::fused_norm_rope_attn_rope_cast_fwd;
namespace splitkv = fused::core_attn::splitkv;
using Element = cutlass::bfloat16_t;
constexpr int kRows = 64;
constexpr int kTile = 64;
constexpr int kHeadDim = 512;
constexpr int kThreads = 512;
constexpr int kBankBytes = kTile * kHeadDim * sizeof(Element);
constexpr int kRawFp4PayloadBytes = kTile * (kHeadDim / 2);
constexpr int kRawFp4ScaleBytes = kTile * 32;
constexpr int kFp4PassBytes = 64 * 64 * sizeof(Element);
constexpr uint32_t kInvalidRow = 0xffffffffu;
constexpr float kInitialCenter = -0x1.fffffep127f;
constexpr float kCenterHeadroom = 4.f;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

template<int CachePolicy, typename Word = cute::uint128_t>
__device__ __forceinline__ void copy_async(void *dst, const void *src, bool valid = true) {
#if ACOMPUTE_VERSION >= 10500
    using Atom = cute::Copy_Atom<cute::HS64_CP_ASYNC_ZFILL<CachePolicy, Word>, Word>;
    const auto layout = cute::make_layout(cute::_1{});
    const auto source = cute::make_tensor(cute::make_gmem_ptr(static_cast<const Word *>(src)), layout);
    auto destination = cute::make_tensor(cute::make_smem_ptr(static_cast<Word *>(dst)), layout);
    cute::copy(Atom{}.with(valid), source, destination);
#endif
}

template<int CachePolicy, int RowUnit>
__device__ __forceinline__ void copy_kv_vector(void *dst, const uint8_t *src, bool valid) {
    if constexpr (RowUnit >= 16) {
        copy_async<CachePolicy>(dst, src, valid);
    } else {
        static_assert(RowUnit == 8 || RowUnit == 4);
        using Word = std::conditional_t<RowUnit == 8, uint64_t, uint32_t>;
        auto *bytes = static_cast<uint8_t *>(dst);
        // Keep the shared vector layout and its copy group on padded legacy pages.
        #pragma unroll
        for (int i = 0; i < 16; i += RowUnit)
            copy_async<CachePolicy, Word>(bytes + i, src + i, valid);
    }
}

// Pair adjacent D64 cubes internally and keep the two token copy passes aligned.
template<int Tokens>
using PairedKvLayoutFor = decltype(composition(
    Swizzle<3, 3, 3>{},
    Layout<Shape<Shape<_16, _2, Int<Tokens / 32>>, Shape<_64, _2, _4>>,
           Stride<Stride<_64, Int<2048>, Int<4096>>, Stride<_1, Int<1024>, Int<128 * Tokens>>>>{}));
using PairedKvLayout = PairedKvLayoutFor<kTile>;
using PairedKvBank = decltype(make_tensor(make_smem_ptr(static_cast<Element*>(nullptr)), PairedKvLayout{}));
static_assert(cosize_v<PairedKvLayout> * sizeof(Element) == kBankBytes);
static_assert(PairedKvLayout{}(0, 64) == 1024 && PairedKvLayout{}(32, 0) == 4096);
static_assert(PairedKvLayout{}(7, 0) == 504);

__device__ __forceinline__ Element* kv_data(const PairedKvBank &bank) {
    return cute::raw_pointer_cast(bank.data());
}

// K32 keeps the last two Q cubes in registers after warmup. Their
// initial storage overlaps the second KV tile, which is published later.
struct alignas(128) HeadSplitK32Plan {
    static constexpr int kTokens = 32;
    static constexpr int kThreads = 256;
    static constexpr int kResident = 128;
    static constexpr int kBank = kTokens * kHeadDim;
    static constexpr int kQPrefix = kRows * (kHeadDim - kResident);
    Element tiles[kQPrefix + 2 * kBank];
    // The first two packets are consumed before the barrier that releases P.
    union {
        uint4 probabilities[kThreads];
        int2 first[64];
    };
    float stats[2 * kThreads];
    int2 offsets[256 - 64 + 1024];
    unsigned masks[(256 + 1024) / kTokens];
    float rope[64];
};
static_assert(sizeof(HeadSplitK32Plan) <= 128 * 1024);

// Masked rows must also have zero V, even when the pool contains NaNs.
__device__ __align__(128) const unsigned kMaskedKvRow[576 / sizeof(unsigned)] = {};

struct SwaStorePair {
    Element *base;
    uint32_t offset;

    // The FP8 unpacker writes two 8-element vectors at columns 0 and 8.
    __device__ __forceinline__ Element &operator()(int, int column) const {
        return base[offset ^ column];
    }
};

template<class T>
__device__ __forceinline__ void stage_plain_q(
    const typename T::FusedParams& p, int query, Element* q, int tid, int64_t row_stride) {
    // Q is already rotated and head-major. Each lane copies eight BF16
    // values per cube directly into the same swizzled Q tiles.
    const int head = tid / 8, dim = (tid % 8) * 8;
    const auto *input = static_cast<const Element*>(p.q_ptr) + int64_t(query) * p.q_batch_stride
        + int64_t(head) * row_stride + dim;
    auto *dst = q + T::q_offset(head, dim);
    #pragma unroll
    for (int cube = 0; cube < 8; ++cube)
        copy_async<7>(dst + cube * kRows * 64, input + cube * 64);
}

template<typename T, bool AlignedQ, bool AlignedRope>
__device__ __forceinline__ void stage_query(
    const typename T::FusedParams &p, int query, Element *dst, float *cached_rope,
    int tid, int q_head, int q_dim, int *ca_index_stage, const int *ca_indices, bool stage_ca_indices) {
    static_assert(!T::kUsePairedCubes);
    constexpr int kCubeElements = kRows * 64;
    const auto *q = reinterpret_cast<const Element *>(p.q_ptr) + int64_t(query) * p.stride_q_s_q;
    const bool aligned = AlignedQ || (reinterpret_cast<uintptr_t>(q) & 15) == 0;
    const auto *input = q + (q_dim / 16) * (kRows * 16) + q_head * 16 + (q_dim & 15);
    auto *output = dst + T::q_offset(q_head, q_dim);
    // Advancing by 64 channels preserves the per-head offset and swizzle.
    if (aligned) {
        #pragma unroll
        for (int cube = 0; cube < kHeadDim / 64; ++cube) {
            const int offset = cube * kCubeElements;
            // The Q payload is read globally once and reused from TSM.
            copy_async<7>(output + offset, input + offset);
        }
    } else {
        #pragma unroll
        for (int cube = 0; cube < kHeadDim / 64; ++cube) {
            const int offset = cube * kCubeElements;
            #pragma unroll
            for (int i = 0; i < 8; ++i) output[offset + i] = input[offset + i];
        }
    }
    if (tid < 64) {
        const int pos = __ldg(p.token_positions + query);
        const auto *rope = p.cos_sin_cache + int64_t(pos) * 64;
        if (AlignedRope || (reinterpret_cast<uintptr_t>(rope) & 15) == 0) {
            if (tid < 16)
                copy_async<1>(cached_rope + 4 * tid, rope + 4 * tid);
        } else {
            cached_rope[tid] = __ldg(rope + tid);
        }
    }
    constexpr int kIndicesPerCopy = 16 / sizeof(int);
    if (stage_ca_indices && tid < kThreads / kIndicesPerCopy) {
        const int i = kIndicesPerCopy * tid;
        copy_async<1>(ca_index_stage + i, ca_indices + i);
    }
    FLASH_MLA_PIPE_COMMIT();
}

template<typename T>
__device__ __forceinline__ void rotate_query(
    Element *q, const float *cached_rope, int head, int dim) {
    const uint32_t address = cute::cast_smem_ptr_to_uint(q + T::q_offset(head, kHeadDim - 64 + dim));
    alignas(16) uint32_t fragment[4];
    cutlass::arch::shared_load<16>(fragment, address);
    alignas(16) float cosine[4], sine[4];
    // Each thread rotates four consecutive pairs starting at a multiple of four.
    const auto *coefficients = cached_rope + dim / 2;
    cutlass::arch::shared_load<16>(cosine, cute::cast_smem_ptr_to_uint(coefficients));
    cutlass::arch::shared_load<16>(sine, cute::cast_smem_ptr_to_uint(coefficients + 32));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto input = *reinterpret_cast<const __ppu_bfloat162 *>(&fragment[i]);
        const auto value = splitkv::apply_rope(FLASH_MLA_BF1622FLOAT2(input), cosine[i], sine[i]);
        const auto output = FLASH_MLA_FLOAT22BF162_RN(value);
        fragment[i] = *reinterpret_cast<const uint32_t *>(&output);
    }
    cutlass::arch::shared_store<16>(address, fragment);
}

template<bool Extra, int RowUnit, bool ExtraFP4 = true, bool WideCa = false,
         bool Linear = false, typename Params>
__device__ __forceinline__ uint32_t row_for_index(const Params &p, int index) {
    const int page_size = Extra ? p.extra_page_block_size : p.page_block_size;
    const int pages = Extra ? p.extra_num_blocks : p.num_blocks;
    constexpr uint32_t kRowBytes = Extra && ExtraFP4 ? 288 : 528;
    constexpr uint32_t kRowUnits = kRowBytes / RowUnit;
    if constexpr (Linear) {
        static_assert(!WideCa && kRowUnits > 1);
        const uint32_t token = static_cast<uint32_t>(index);
        const uint32_t capacity = static_cast<uint32_t>(pages) * static_cast<uint32_t>(page_size);
        return token < capacity ? token * kRowUnits : kInvalidRow;
    } else {
        if constexpr (WideCa) {
            if (index < 0) return kInvalidRow;
        }
        const uint32_t token = static_cast<uint32_t>(index);
        if (uint64_t(token) >= uint64_t(pages) * page_size) return kInvalidRow;
        if constexpr (WideCa) {
            return token;
        } else {
            const auto page_pitch = Extra ? p.extra_k_batch_stride : p.k_batch_stride;
            // The launcher has checked the full cache range in RowUnit units.
            if (uint64_t(page_pitch) == uint64_t(page_size) * kRowBytes) return token * kRowUnits;
            return hs64_paged_row_offset<kRowUnits>(index, page_size, uint64_t(page_pitch) / RowUnit);
        }
    }
}

template<typename T>
__device__ __forceinline__ float query_rms_partial(const Element* q, int head, int dim) {
    const uint32_t base = cute::cast_smem_ptr_to_uint(q + T::q_offset(head, dim));
    float even = 0.f, odd = 0.f;
    #pragma unroll
    for (int cube = 0; cube < kHeadDim / 64; ++cube) {
        alignas(16) uint32_t values[4];
        cutlass::arch::shared_load<16>(values, base + cube * kRows * 64 * sizeof(Element));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto input = *reinterpret_cast<const __ppu_bfloat162*>(&values[i]);
            const auto pair = FLASH_MLA_BF1622FLOAT2(input);
            even = fmaf(pair.x, pair.x, even);
            odd = fmaf(pair.y, pair.y, odd);
        }
    }
    return even + odd;
}

constexpr int kMainHalfBytes = kTile * (kHeadDim / 2);
constexpr int kMainScaleBytes = 16;
// An A/B scale pair and the subsequent FP4 scale row share one warp owner.
constexpr int kMainScaleRowBytes = 2 * kMainScaleBytes;

enum class Fp8CopyPart { All, Low, LowToScratch, High, HighToScratch, FirstCaLow, FutureBoth };

// Native V4 rows are token IDs until the copy. Payloads are 576 bytes
// apart, with a separate 8-byte scale row per token at the end of each page.
// The QK/PV pipeline sees the same paired BF16 banks as for V4.1.
template<bool Extra, Fp8CopyPart Part, typename Params>
__device__ __forceinline__ void stage_v4(
    const Params &p, const PairedKvBank &dst, uint8_t *scales, uint2 rows,
    int tid, uint32_t lane_offset, bool main_tail) {
    static_assert(Part == Fp8CopyPart::All || Part == Fp8CopyPart::Low || Part == Fp8CopyPart::High);
    const bool extra = Extra && !main_tail;
    const auto *base = static_cast<const uint8_t *>(extra ? p.extra_k_ptr : p.k_ptr);
    const auto pitch = extra ? p.extra_k_batch_stride : p.k_batch_stride;
    const uint32_t size = extra ? p.extra_page_block_size : p.page_block_size;
    const int lane = tid & 15;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t index = pass ? rows.y : rows.x;
        const bool valid = index != kInvalidRow;
        const uint32_t row = valid ? index : 0;
        const uint32_t page = (size & (size - 1)) == 0 ? row >> __builtin_ctz(size) : row / size;
        const uint32_t slot = row - page * size;
        const auto *page_base = base + uint64_t(page) * pitch;
        const auto *data = page_base + uint64_t(slot) * 576;
        const uint32_t low = lane_offset + pass * kTile * 64;
        if constexpr (Part != Fp8CopyPart::High) {
            copy_async<1>(kv_data(dst) + low, data + lane * 16, valid);
            if (lane == 0) {
                const int token = (tid >> 4) + pass * (kTile / 2);
                copy_async<1, uint64_t>(scales + token * kMainScaleRowBytes,
                    page_base + uint64_t(size) * 576 + uint64_t(slot) * 8, valid);
            }
        }
        if constexpr (Part != Fp8CopyPart::Low) {
            const uint32_t high = low + kTile * kHeadDim / 2;
            // Only the BF16 RoPE lanes need a second 16-byte vector.
            const auto *src = data + 256 + (lane + max(lane - 12, 0)) * 16;
            copy_async<1>(kv_data(dst) + high, src, valid);
            if (lane >= 12)
                copy_async<1>(kv_data(dst) + (high ^ 8u), src + 16, valid);
        }
    }
    FLASH_MLA_PIPE_COMMIT();
}

template<int RowUnit, bool Extra = false, bool WideCa = false, bool StreamCa = WideCa,
         Fp8CopyPart Part = Fp8CopyPart::All, bool TightPitch = false, bool ScalesPreloaded = false,
         int CaCopyPol = (StreamCa ? 3 : 1), typename Params>
__device__ __forceinline__ void stage_main(
    const Params &p, const PairedKvBank &dst, uint8_t *scales,
    uint2 rows, int tid, uint32_t lane_offset, uint8_t* low_scratch = nullptr,
    bool main_tail = false, bool native_v4 = false) {
    if constexpr (Part == Fp8CopyPart::All || Part == Fp8CopyPart::Low || Part == Fp8CopyPart::High) {
        if (native_v4) {
            stage_v4<Extra, Part>(p, dst, scales, rows, tid, lane_offset, main_tail);
            return;
        }
    }
    const int lane = tid & 15;
    const uint8_t *rows_data[2];
    bool valid[2];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t row_offset = pass == 0 ? rows.x : rows.y;
        valid[pass] = row_offset != kInvalidRow;
        const uint32_t row = valid[pass] ? row_offset : 0;
        uint64_t byte_offset;
        if constexpr (WideCa && TightPitch) {
            byte_offset = uint64_t(row) * 528;
        } else if constexpr (WideCa) {
            // Wide CA exchanges token indices, keeping the existing 32-bit shared layout.
            const uint32_t page_size = p.extra_page_block_size;
            const uint64_t pitch = p.extra_k_batch_stride;
            if (pitch == uint64_t(page_size) * 528) {
                byte_offset = uint64_t(row) * 528;
            } else {
                const uint32_t page = (page_size & (page_size - 1u)) == 0
                    ? row >> __builtin_ctz(page_size) : row / page_size;
                const uint32_t token = row - page * page_size;
                byte_offset = uint64_t(page) * pitch + uint64_t(token) * 528;
            }
        } else {
            byte_offset = uint64_t(row) * RowUnit;
        }
        rows_data[pass] = reinterpret_cast<const uint8_t *>(Extra && !main_tail ? p.extra_k_ptr : p.k_ptr) + byte_offset;
        auto *low = kv_data(dst) + lane_offset + pass * kTile * 64;
        auto *high = low + kTile * kHeadDim / 2;
        constexpr bool kScratch = Part == Fp8CopyPart::LowToScratch ||
            Part == Fp8CopyPart::FirstCaLow || Part == Fp8CopyPart::FutureBoth;
        constexpr bool kHighOnly = Part == Fp8CopyPart::High || Part == Fp8CopyPart::HighToScratch;
        if constexpr (!kHighOnly) {
            constexpr bool kPlanar = Part == Fp8CopyPart::FirstCaLow;
            const int scratch_slot = kPlanar ? tid + pass * kThreads : tid * 2 + pass;
            auto* destination = kScratch
                ? low_scratch + scratch_slot * 16 : reinterpret_cast<uint8_t*>(low);
            copy_kv_vector<CaCopyPol, RowUnit>(destination, rows_data[pass] + lane * 16, valid[pass]);
        }
        if constexpr (!kScratch && Part != Fp8CopyPart::Low) {
            auto *destination = Part == Fp8CopyPart::HighToScratch
                ? low_scratch + (tid + pass * kThreads) * 16 : reinterpret_cast<uint8_t *>(high);
            copy_kv_vector<CaCopyPol, RowUnit>(
                destination, rows_data[pass] + kHeadDim / 2 + lane * 16, valid[pass]);
        }
    }
    if (!ScalesPreloaded && Part != Fp8CopyPart::High && Part != Fp8CopyPart::HighToScratch && lane == 0) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int token = (tid / 16) + pass * (kTile / 2);
            copy_kv_vector<Extra ? CaCopyPol : 1, RowUnit>(scales + token * kMainScaleRowBytes,
                rows_data[pass] + kHeadDim, valid[pass]);
        }
    }
    FLASH_MLA_PIPE_COMMIT();
}

template<bool Plain>
struct TileScale {
    uint32_t bits;
};

// The K32 copy assigns eight FP8 values to a lane, K64 assigns sixteen.
template<bool Plain, class Bank, class Packed>
__device__ __forceinline__ void store_fp8_packed_with_scale(
    const Bank &dst, uint32_t offset, Packed packed, TileScale<Plain> packed_scale) {
    static_assert(std::is_same_v<Packed, uint2> || std::is_same_v<Packed, uint4>);
    constexpr int kWords = sizeof(Packed) / sizeof(uint32_t);
    const auto scale2 = *reinterpret_cast<const __ppu_bfloat162 *>(&packed_scale.bits);
    auto unpack_pair = [&](uint32_t bits) {
        auto x = *reinterpret_cast<const __ppu_bfloat162 *>(&bits);
        if constexpr (Plain) {
            // Restore E4M3 before applying UE8M0. Folding 2^120 into a
            // scale >= 256 would overflow BF16 even for finite results.
            const uint32_t bias = 0x7b807b80u;
            x = __hmul2(x, *reinterpret_cast<const __ppu_bfloat162 *>(&bias));
        }
        return __hmul2(x, scale2);
    };
    const auto *words = reinterpret_cast<const uint32_t *>(&packed);
    uint32_t out_w[2 * kWords];
    #pragma unroll
    for (int i = 0; i < kWords; ++i) {
        const uint32_t w = words[i];
        uint32_t u0, u1;
        if constexpr (kWords == 2 && !Plain) {
            // One rotate feeds both byte permutations. Each pair keeps
            // the sign bit and shifts the seven magnitude bits by four.
            const uint32_t rotated = (w << 4) | (w >> 28);
            u0 = (__byte_perm(w, rotated, 0x6150u) << 4) & 0x87f087f0u;
            u1 = (__byte_perm(w, rotated, 0x4372u) << 4) & 0x87f087f0u;
        } else {
            const uint32_t lo_b = (w << 4) & 0xf0f0f0f0u;
            const uint32_t hi_b = (w & 0x80808080u) | ((w >> 4) & 0x07070707u);
            u0 = __byte_perm(lo_b, hi_b, 0x5140u);
            u1 = __byte_perm(lo_b, hi_b, 0x7362u);
        }
        const __ppu_bfloat162 r0 = unpack_pair(u0);
        const __ppu_bfloat162 r1 = unpack_pair(u1);
        out_w[i * 2] = *reinterpret_cast<const uint32_t *>(&r0);
        out_w[i * 2 + 1] = *reinterpret_cast<const uint32_t *>(&r1);
    }
    const uint4 o0{out_w[0], out_w[1], out_w[2], out_w[3]};
    auto *base = cute::raw_pointer_cast(dst.data());
    cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(base + offset), &o0);
    if constexpr (kWords == 4) {
        const uint4 o1{out_w[4], out_w[5], out_w[6], out_w[7]};
        cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(base + (offset ^ 8u)), &o1);
    }
}

template<bool Plain>
__device__ __forceinline__ TileScale<Plain> pack_ue8m0_bf16x2_scale(uint8_t raw) {
    const uint32_t s = Plain ? (raw == 0 ? 0x40u : uint32_t(raw) << 7) : uint32_t(raw + 120u) << 7;
    return {s | (s << 16)};
}

template<bool High, int Pass, typename T, bool CompactLow = false, bool PlanarScratch = false>
__device__ __forceinline__ void expand_main(
    const PairedKvBank &dst, const uint8_t *scales, int tid, uint32_t lane_offset,
    const uint8_t* low_scratch = nullptr, bool native_v4 = false) {
    const int lane = tid & 15;
    if (native_v4 && High && lane >= 12) return;
    const int token = (tid / 16) + Pass * (kTile / 2);
    const uint32_t offset = lane_offset + Pass * kTile * 64
        + (High ? kTile * kHeadDim / 2 : 0);
    uint4 packed;
    const auto* source = CompactLow ? low_scratch + ((High || PlanarScratch) ? tid + Pass * kThreads : 2 * tid + Pass) * 16
        : reinterpret_cast<const uint8_t*>(kv_data(dst) + offset);
    cutlass::arch::shared_load<16>(&packed, cute::cast_smem_ptr_to_uint(source));
    if (native_v4) {
        const uint8_t raw = scales[token * kMainScaleRowBytes + (High ? 4 : 0) + lane / 4];
        store_fp8_packed_with_scale(dst, offset, packed, pack_ue8m0_bf16x2_scale<true>(raw));
        return;
    }
    const uint8_t scale = scales[token * kMainScaleRowBytes + (High ? 8 : 0) + lane / 2];
    // stage_main zero-fills both sources for invalid rows. The score mask
    // still handles those rows and the unpacked FP8 zeros produce BF16 zeros.
    if constexpr (T::kHeadSplitVariableTopk && !T::kHeadSplitExtraFP4) {
        // As in the fast path, avoid overflowing the fused BF16 scale at 256.
        store_fp8_packed_with_scale(dst, offset, packed, pack_ue8m0_bf16x2_scale<true>(scale));
        return;
    }
    const SwaStorePair vectors{kv_data(dst), offset};
    constexpr Hs64Fp8Scale kScale = [] {
        if constexpr (!T::kPackedHasExtra || T::kHeadSplitFp8CaLookahead || !T::kHeadSplitExtraFP4)
            return Hs64Fp8Scale::PackedBF16;
        return Hs64Fp8Scale::Float;
    }();
    hs64_store_v41_fp8_from_stage<T, true, kScale>(vectors, 0, 0, 0, packed, scale, true);
}

template<bool Plain>
__device__ __forceinline__ void preload_tile_scales(
    const uint8_t *scales, int tid, TileScale<Plain> (&sc)[4]) {
    const int lane_half = (tid & 15) >> 1;
    const int tok0 = tid >> 4;
    const int tok1 = tok0 + (kTile / 2);
    const uint8_t r0 = scales[tok0 * kMainScaleRowBytes + lane_half];
    const uint8_t r1 = scales[tok1 * kMainScaleRowBytes + lane_half];
    const uint8_t r2 = scales[tok0 * kMainScaleRowBytes + 8 + lane_half];
    const uint8_t r3 = scales[tok1 * kMainScaleRowBytes + 8 + lane_half];
    sc[0] = pack_ue8m0_bf16x2_scale<Plain>(r0);
    sc[1] = pack_ue8m0_bf16x2_scale<Plain>(r1);
    sc[2] = pack_ue8m0_bf16x2_scale<Plain>(r2);
    sc[3] = pack_ue8m0_bf16x2_scale<Plain>(r3);
}

template<bool High, int Pass>
__device__ __forceinline__ void load_staged_fp8_vec(
    const PairedKvBank &dst, int tid, uint32_t lane_offset, uint4 &out,
    const uint8_t *scratch = nullptr, bool planar = false) {
    if (scratch) {
        const auto *src = scratch + ((High || planar) ? (tid + Pass * kThreads) : (2 * tid + Pass)) * 16;
        cutlass::arch::shared_load<16>(&out, cute::cast_smem_ptr_to_uint(src));
    } else {
        const uint32_t offset = lane_offset + Pass * kTile * 64 + (High ? kTile * kHeadDim / 2 : 0);
        cutlass::arch::shared_load<16>(&out, cute::cast_smem_ptr_to_uint(kv_data(dst) + offset));
    }
}

template<bool High, int Pass, bool Plain>
__device__ __forceinline__ void unpack_staged_fp8_vec(
    const PairedKvBank &dst, uint32_t lane_offset, uint4 packed, TileScale<Plain> packed_scale) {
    const uint32_t offset = lane_offset + Pass * kTile * 64 + (High ? kTile * kHeadDim / 2 : 0);
    store_fp8_packed_with_scale(dst, offset, packed, packed_scale);
}

template<int RowUnit, bool WideCa, bool TightPitch, bool High, bool UseCg = false, typename Params>
__device__ __forceinline__ void load_reg_fp8_half_cs(
    const Params &p, uint2 rows, int tid, uint4 (&dst)[2]) {
    const int lane = tid & 15;
    const auto *base = reinterpret_cast<const uint8_t *>(p.extra_k_ptr);
    constexpr int kHalfOff = High ? (kHeadDim / 2) : 0;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t row_offset = pass == 0 ? rows.x : rows.y;
        const bool valid = row_offset != kInvalidRow;
        const uint32_t row = valid ? row_offset : 0;
        const uint64_t byte_offset = (WideCa && TightPitch)
            ? uint64_t(row) * 528 : uint64_t(row) * RowUnit;
        const uint64_t addr = reinterpret_cast<uint64_t>(base + byte_offset + kHalfOff + lane * 16);
        uint4 v = {0u, 0u, 0u, 0u};
        if constexpr (UseCg) {
            asm(
                "{ .reg .pred p; ppu.setp.ne.u32 p, %4, %5; "
                "@p ppu.ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%6]; }"
                : "+&r"(v.x), "+&r"(v.y), "+&r"(v.z), "+&r"(v.w)
                : "r"(row_offset), "r"(kInvalidRow), "l"(addr));
        } else {
            asm(
                "{ .reg .pred p; ppu.setp.ne.u32 p, %4, %5; "
                "@p ppu.ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%6]; }"
                : "+&r"(v.x), "+&r"(v.y), "+&r"(v.z), "+&r"(v.w)
                : "r"(row_offset), "r"(kInvalidRow), "l"(addr));
        }
        dst[pass] = v;
    }
}

struct PackedSwaRow {
    uint4 values;
    uint32_t offset;
    uint32_t scale;
};

template<bool High, int Pass>
__device__ __forceinline__ PackedSwaRow load_swa_row(
    const PairedKvBank &bank, const uint8_t *scales, int tid, uint32_t lane_offset) {
    const uint32_t offset = lane_offset + Pass * kTile * 64 + (High ? kTile * kHeadDim / 2 : 0);
    const int token = (tid / 16) + Pass * (kTile / 2);
    const uint8_t code = scales[token * kMainScaleRowBytes + (High ? 8 : 0) + (tid & 15) / 2];
    // Pre-shift UE8M0 scale by 2^120 for direct 7-op SIMD E4M3->BF16 unpack (scales <= 2^7).
    const uint32_t bf16 = uint32_t(code + 120u) << 7;
    uint4 values;
    cutlass::arch::shared_load<16>(&values, cute::cast_smem_ptr_to_uint(kv_data(bank) + offset));
    return {values, offset, bf16 | (bf16 << 16)};
}

template<bool Second>
__device__ __forceinline__ void expand_swa_fragment(const PairedKvBank &bank, const PackedSwaRow &row) {
    const auto scale = *reinterpret_cast<const __ppu_bfloat162 *>(&row.scale);
    const auto decode_word = [&](uint32_t w) {
        const uint32_t lo_b = (w << 4) & 0xf0f0f0f0u;
        const uint32_t hi_b = (w & 0x80808080u) | ((w >> 4) & 0x07070707u);
        const uint32_t u_lo = __byte_perm(lo_b, hi_b, 0x5140u);
        const uint32_t u_hi = __byte_perm(lo_b, hi_b, 0x7362u);
        const auto low = __hmul2(*reinterpret_cast<const __ppu_bfloat162 *>(&u_lo), scale);
        const auto high = __hmul2(*reinterpret_cast<const __ppu_bfloat162 *>(&u_hi), scale);
        return make_uint2(*reinterpret_cast<const uint32_t *>(&low),
                          *reinterpret_cast<const uint32_t *>(&high));
    };
    const uint2 a = decode_word(Second ? row.values.z : row.values.x);
    const uint2 b = decode_word(Second ? row.values.w : row.values.y);
    const uint4 result = make_uint4(a.x, a.y, b.x, b.y);
    const uint32_t offset = row.offset ^ (Second ? 8 : 0);
    cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(kv_data(bank) + offset), &result);
}

template<int RowUnit, bool InPlace = false, typename Params>
__device__ __forceinline__ void stage_extra(
    const Params &p, uint8_t *raw, const uint32_t *tile_rows, int tid,
    uint32_t lane_offset = 0, uint8_t *scale_buffer = nullptr) {
    const int lane = tid & 15;
    auto *lane_data = raw + (InPlace ? lane_offset : tid * 32);
    auto *scales = InPlace ? scale_buffer : raw + kRawFp4PayloadBytes;
    constexpr int kPassStride = InPlace ? kFp4PassBytes : 16;
    const auto *kv = reinterpret_cast<const uint8_t *>(p.extra_k_ptr);
    uint2 offsets;
    cutlass::arch::shared_load<8>(&offsets,
        cute::cast_smem_ptr_to_uint(tile_rows + 2 * (tid >> 4)));
    const uint8_t *rows[2];
    bool valid[2];
    // Issue both payloads before entering the scale producers' lane mask.
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t offset = pass == 0 ? offsets.x : offsets.y;
        valid[pass] = offset != kInvalidRow;
        rows[pass] = kv
            + uint64_t(valid[pass] ? offset : 0) * RowUnit;
        copy_kv_vector<3, RowUnit>(lane_data + pass * kPassStride, rows[pass] + lane * 16, valid[pass]);
    }
    if (lane < 2) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int token = (tid >> 4) + pass * (kTile / 2);
            copy_kv_vector<3, RowUnit>(scales + token * 32 + lane * 16,
                rows[pass] + kHeadDim / 2 + lane * 16, valid[pass]);
        }
    }
    FLASH_MLA_PIPE_COMMIT();
}

struct Fp4Row {
    uint4 packed;
    uint32_t scales;
};

__device__ __forceinline__ uint32_t unpack_extra_scales(uint16_t codes) {
    const auto pair = *reinterpret_cast<const __hg_fp8x2_e4m3 *>(&codes);
    const __ppu_bfloat162 converted = FLASH_MLA_FLOAT22BF162_RN(static_cast<float2>(pair));
    return *reinterpret_cast<const uint32_t *>(&converted);
}

template<int Pass, bool InPlace = false, bool LaterCopyPending = InPlace>
__device__ __forceinline__ Fp4Row load_extra_row(
    const uint8_t *raw, int tid, uint32_t lane_offset = 0, const uint8_t *scale_buffer = nullptr) {
    if constexpr (Pass == 0) {
        FLASH_MLA_PIPE_WAIT_PRIOR(LaterCopyPending ? 1 : 0);
        // Scale producers share a warp with all consumers of their rows.
        __syncwarp();
    }
    uint4 packed;
    const int offset = InPlace ? lane_offset + Pass * kFp4PassBytes : tid * 32 + Pass * 16;
    cutlass::arch::shared_load<16>(&packed, cute::cast_smem_ptr_to_uint(raw + offset));
    const auto *scales = reinterpret_cast<const uint16_t *>(
        InPlace ? scale_buffer : raw + kRawFp4PayloadBytes);
    const uint16_t codes = scales[tid + Pass * (kTile / 2) * 16];
    return {packed, unpack_extra_scales(codes)};
}

struct PackedFp4Row {
    uint4 payload;
    uint16_t scale_codes;
};

template<int Pass, int RowUnit>
__device__ __forceinline__ PackedFp4Row gather_extra_row(
    const uint8_t *kv, const uint32_t *tile_rows, int tid) {
    const int lane = tid & 15;
    const uint32_t offset = tile_rows[2 * (tid >> 4) + Pass];
    const uint64_t row = reinterpret_cast<uint64_t>(kv) + uint64_t(offset) * RowUnit;
    PackedFp4Row packed{};
    asm volatile(
        "{ .reg .pred valid; .reg .b32 d<4>; .reg .b16 s; "
        "ppu.setp.ne.u32 valid, %5, %6; "
        "@valid ppu.ld.global.cg.v4.u32 {d0,d1,d2,d3}, [%7]; "
        "@valid ppu.ld.global.cg.u16 s, [%8]; "
        "@valid ppu.mov.b32 %0,d0; @valid ppu.mov.b32 %1,d1; "
        "@valid ppu.mov.b32 %2,d2; @valid ppu.mov.b32 %3,d3; @valid ppu.mov.b16 %4,s; }"
        : "+r"(packed.payload.x), "+r"(packed.payload.y), "+r"(packed.payload.z),
          "+r"(packed.payload.w), "+h"(packed.scale_codes)
        : "r"(offset), "r"(kInvalidRow), "l"(row + lane * 16),
          "l"(row + kHeadDim / 2 + lane * 2)
        : "memory");
    return packed;
}

template<bool FullTile>
__device__ __forceinline__ PackedFp4Row load_direct_ca_fp4_row(uint64_t row, int lane) {
    const uint64_t payload = row + lane * 16;
    const uint64_t scales = row + kHeadDim / 2 + lane * 2;
    PackedFp4Row packed;
    if constexpr (FullTile) {
        asm volatile("ppu.ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(packed.payload.x), "=r"(packed.payload.y), "=r"(packed.payload.z), "=r"(packed.payload.w)
            : "l"(payload) : "memory");
        asm volatile("ppu.ld.global.cg.u16 %0, [%1];"
            : "=h"(packed.scale_codes) : "l"(scales) : "memory");
    } else {
        packed = {};
        // The payload outputs must not overlap the scale address still in use.
        asm volatile(
            "{ .reg .pred present; ppu.setp.ne.u64 present, %5, 0; "
            "@present ppu.ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%6]; "
            "@present ppu.ld.global.cg.u16 %4, [%7]; }"
            : "+&r"(packed.payload.x), "+&r"(packed.payload.y), "+&r"(packed.payload.z),
              "+&r"(packed.payload.w), "+h"(packed.scale_codes)
            : "l"(row), "l"(payload), "l"(scales) : "memory");
    }
    return packed;
}

struct PackedFp8Half {
    uint4 payload;
    uint8_t scale_code;
};

template<bool FullTile, bool High>
__device__ __forceinline__ PackedFp8Half load_direct_ca_fp8_half(uint64_t row, int lane) {
    const uint64_t payload = row + (High ? kHeadDim / 2 : 0) + lane * 16;
    const uint64_t scale_addr = row + kHeadDim + (High ? 8 : 0) + (lane >> 1);
    PackedFp8Half packed;
    if constexpr (FullTile) {
        asm volatile("ppu.ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(packed.payload.x), "=r"(packed.payload.y),
              "=r"(packed.payload.z), "=r"(packed.payload.w)
            : "l"(payload) : "memory");
        packed.scale_code = __ldg(reinterpret_cast<const uint8_t *>(scale_addr));
    } else {
        packed = {};
        asm volatile(
            "{ .reg .pred present; ppu.setp.ne.u64 present, %4, 0; "
            "@present ppu.ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%5]; }"
            : "+&r"(packed.payload.x), "+&r"(packed.payload.y),
              "+&r"(packed.payload.z), "+&r"(packed.payload.w)
            : "l"(row), "l"(payload) : "memory");
        if (row != 0) packed.scale_code = __ldg(reinterpret_cast<const uint8_t *>(scale_addr));
    }
    return packed;
}

template<bool High, int Pass, bool Second>
__device__ __forceinline__ void expand_direct_ca_fp8_frag(
    const PairedKvBank &bank, const PackedFp8Half &half, uint32_t swa_lane_offset) {
    const uint32_t offset = swa_lane_offset + Pass * kTile * 64 + (High ? kTile * kHeadDim / 2 : 0);
    const uint32_t code = half.scale_code;
    const uint32_t bf16 = uint32_t(code + 120u) << 7;
    const PackedSwaRow row{half.payload, offset, bf16 | (bf16 << 16)};
    expand_swa_fragment<Second>(bank, row);
}

template<int Pass, int Word>
__device__ __forceinline__ void expand_extra_word(
    const PairedKvBank &dst, const Fp4Row &row, uint32_t lane_offset) {
    static_assert((Pass == 0 || Pass == 1) && Word >= 0 && Word < 4);
    const uint32_t word = Word == 0 ? row.packed.x : Word == 1 ? row.packed.y
        : Word == 2 ? row.packed.z : row.packed.w;
    const auto decoded = hs64_fp4_word_shared_sign<true>(word);
    // Broadcast the selected BF16 half without an integer multiply.
    const uint32_t scale = hs64_broadcast_bf16_scale<Word / 2>(row.scales);
    const auto scale2 = *reinterpret_cast<const __ppu_bfloat162 *>(&scale);
    auto apply = [&](uint32_t values) {
        const auto v = __hmul2(*reinterpret_cast<const __ppu_bfloat162 *>(&values), scale2);
        return *reinterpret_cast<const uint32_t *>(&v);
    };
    const uint4 output{apply(decoded.x), apply(decoded.y), apply(decoded.z), apply(decoded.w)};
    // Each word toggles the swizzled 8-element column. Pass 1 skips 64
    // physical rows, with the same column swizzle as pass 0.
    const uint32_t offset = (lane_offset ^ (Word * 16)) + Pass * kFp4PassBytes;
    cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(kv_data(dst)) + offset, &output);
}

// V3.2, V4 and V4.1 share the transposed BF16 output layout.
struct PlainOutput {
#if ACOMPUTE_VERSION >= 10500
    static __device__ __forceinline__ void store_plain_output(
        const Flash_fwd_params& p, int query, float (&acc)[2][4][8],
        const float (&normalizers)[4], int pv_warp, int lane, int wg,
        int first_row = 0, int live_heads = 64) {
        auto *row = static_cast<cutlass::bfloat16_t*>(p.o_ptr)
                  + int64_t(query) * p.o_batch_stride + int64_t(first_row) * p.o_row_stride;

        const int pv_base = (pv_warp >> 1) * 64 + (pv_warp & 1) * 4;
        const int lane_q = lane & 3;
        const int head_lane = lane >> 2;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int head = wg * 32 + g * 8 + head_lane;
            if (head >= live_heads) continue;  // Uniform for groups of eight heads.
            auto *dst = reinterpret_cast<__ppu_bfloat162*>(
                row + int64_t(head) * p.o_row_stride);
            const float inv = normalizers[g];

            #pragma unroll
            for (int off = 0; off < 2; ++off) {
                uint32_t q[4];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float *v = &acc[g / 2][n][2 * (g & 1)];
                    auto val = FLASH_MLA_FLOAT22BF162_RN(
                        {v[off * 4 + 0] * inv, v[off * 4 + 1] * inv});
                    q[n] = *reinterpret_cast<const uint32_t*>(&val);
                }

                paired::transpose4_lane(q, lane);

                const int pair_off = pv_base + lane_q * 8 + off * 32;
                *reinterpret_cast<uint4*>(dst + pair_off) =
                    make_uint4(q[0], q[1], q[2], q[3]);
            }
        }
    }
#endif
};

#if ACOMPUTE_VERSION >= 10500
__device__ __forceinline__ void bf16_mma(float (&o)[8], const uint4 &a, const uint4 &b) {
    paired::mma(o, &a, &b);
}

template<bool Transpose>
__device__ __forceinline__ uint4 read_paired_matrix(uint32_t address, int lbo, int sbo) {
    uint4 result;
    paired::read_matrix<Transpose>(&result, address, lbo, sbo);
    return result;
}

__device__ __forceinline__ uint4 read_matrix(uint32_t address) {
    return read_paired_matrix<false>(address, 1, 64);
}

__device__ __forceinline__ uint32_t matrix_base(const void *p) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) >> 4);
}

__device__ __forceinline__ uint32_t read_thread_index_late() {
    uint32_t tid;
    asm volatile("ppu.mov.u32 %0, %%tid.x;" : "=r"(tid) : : "memory");
    return tid;
}

__device__ __forceinline__ int head_from_thread_index(uint32_t tid) {
    return ((tid >> 3) & 32) | ((tid >> 1) & 16) | ((tid >> 4) & 8) | ((tid >> 2) & 7);
}

template<bool DeferLse, bool StrictOnline, bool SwizzledHeadInv, typename Params>
__device__ __forceinline__ void write_head_normalizer(
    const Params &p, int query, float maximum, float sum, const float *peer_sums,
    float *head_inv, int score_head, int n_pair, int lane, float &deferred_lse) {
    if (n_pair == 0 && (lane & 3) == 0) {
        const float den = sum + peer_sums[score_head];
        const bool live = den > 0.f && (StrictOnline || (den == den && maximum == maximum));
        float inverse = 0.f;
        if (live) {
            const float sink_delta = p.attn_sink_ptr
                ? __ldg(p.attn_sink_ptr + score_head) * kLog2E - maximum : -INFINITY;
            if (__builtin_expect(sink_delta > 126.f && isfinite(den), false)) {
                const float inverse_sink = exp2f(-sink_delta);
                inverse = __fdividef(inverse_sink, fmaf(den, inverse_sink, 1.f));
            } else {
                inverse = __fdividef(1.f, den + exp2f(sink_delta));
            }
        }
        if constexpr (SwizzledHeadInv) {
            const int slot = (score_head & ~31) + 4 * (score_head & 7) + ((score_head >> 3) & 3);
            head_inv[slot] = inverse;
        } else {
            head_inv[score_head] = inverse;
        }
        const float value = live ? (log2f(den) + maximum) * kLn2 : INFINITY;
        if constexpr (DeferLse) {
            deferred_lse = value;
        } else {
            auto *lse = reinterpret_cast<float *>(p.softmax_lse_ptr) + int64_t(query) * kRows;
            lse[score_head] = value;
        }
    }
}

// Stable partition into address regions while retaining every selected key.
// Locality matters when many wide CA pages cannot stay in cache.
__device__ __forceinline__ uint32_t bucket_wide_ca_row(
    uint32_t extra_row, uint32_t last_row, uint32_t* sorted, int tid, int warp, int lane) {
    constexpr unsigned full = 0xffffffffu;
    constexpr int kBits = 3;
    constexpr int kBins = 1 << kBits;
    constexpr int kWarps = kThreads / 32;
    constexpr int kPrefixWarps = kBins * kWarps / 32;
    auto* counts = sorted + kThreads;
    auto* prefix_totals = counts + kBins * kWarps;
    const float inv_span = __fdividef(float(kBins), float(last_row) + 1.f);
    const unsigned bin = extra_row == kInvalidRow
        ? kBins - 1 : min(unsigned(float(extra_row) * inv_span), unsigned(kBins - 1));
    unsigned peer_mask = full, count_mask = full;
    #pragma unroll
    for (int bit = 0; bit < kBits; ++bit) {
        const unsigned members = __ballot_sync(full, (bin >> bit) & 1);
        peer_mask &= (bin >> bit) & 1 ? members : ~members;
        count_mask &= (lane >> bit) & 1 ? members : ~members;
    }
    if (lane < kBins) counts[lane * kWarps + warp] = __popc(count_mask);
    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
    if (tid < kBins * kWarps) {
        const unsigned count = counts[tid];
        unsigned inclusive = count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const unsigned prior = __shfl_up_sync(full, inclusive, offset);
            if (lane >= offset) inclusive += prior;
        }
        counts[tid] = inclusive - count;
        if (lane == 31) prefix_totals[warp] = inclusive;
    }
    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
    const unsigned cell = bin * kWarps + warp;
    unsigned dest = counts[cell] + __popc(peer_mask & ((1u << lane) - 1u));
    #pragma unroll
    for (int preceding = 0; preceding < kPrefixWarps - 1; ++preceding)
        if (preceding < cell / 32) dest += prefix_totals[preceding];
    sorted[dest] = extra_row;
    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
    return sorted[tid];
}

__device__ __forceinline__ float hs64_ldcg_f32(const float* ptr) {
#if ACOMPUTE_VERSION >= 10500
    uint32_t bits;
    asm volatile("ppu.ld.global.cg.u32 %0, [%1];"
                 : "=r"(bits) : "l"(reinterpret_cast<uint64_t>(ptr)) : "memory");
    return __uint_as_float(bits);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 hs64_ldcg_f32x4(const float4* ptr) {
#if ACOMPUTE_VERSION >= 10500
    uint32_t x, y, z, w;
    asm volatile("ppu.ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "l"(reinterpret_cast<uint64_t>(ptr)) : "memory");
    return make_float4(__uint_as_float(x), __uint_as_float(y),
                       __uint_as_float(z), __uint_as_float(w));
#else
    return *ptr;
#endif
}

struct SwaRowState {
    uint32_t offset = 0;
    int end = 0;
    bool staged = false;
    int group_length = 0;
    int next_index = -1;
    int tiles = -1;  // Number of expanded N16 tiles in B, -1 invalidates both banks.
};

// All three stores consume the same paired-warp PV layout.
template<typename Base, bool Bf16, bool Channel = false>
struct PairedOutput : Base {
    static_assert(!Bf16 || !Channel);
    static constexpr bool kPerTokenScale = Channel;
    // Only the 256+512 fast path combines normalization with the group peak.
    static constexpr bool kHeadSplitFusedNorm = Channel ? Base::kDualPool256 : Base::kHeadSplitFusedNorm;
    static constexpr bool kHeadSplitBf16Output = Bf16;
};

// Two passes per D256 half. Each step issues the next shared load before
// expanding the previous vector. The SWA refill starts with the high half.
template<int Step, int First, int Count, bool Plain>
__device__ __forceinline__ void fp8_pipe_step(
    const PairedKvBank &dst, int tid, uint32_t offset, uint4 &pending,
    const TileScale<Plain> (&scales)[4], const uint8_t *scratch = nullptr, bool planar = false) {
    if constexpr (Step >= 0 && Step <= Count) {
        constexpr int next = (First + Step) % 4;
        constexpr int prev = (next + 3) % 4;
        uint4 value;
        if constexpr (Step > 0) value = pending;
        if constexpr (Step < Count)
            load_staged_fp8_vec<(next >= 2), next % 2>(dst, tid, offset, pending, scratch, planar);
        if constexpr (Step > 0)
            unpack_staged_fp8_vec<(prev >= 2), prev % 2>(dst, offset, value, scales[prev]);
    }
}

template<typename T, bool PreloadCaScales, bool AlignedQueryInputs, bool DeeperQkPipeline,
         bool SmallCaSingleTail, bool StrictOnline = false, bool SplitKv = false,
         bool TailWaveOnly = false>
__device__ __forceinline__ void run_query_impl(
    const typename T::FusedParams &p, int query, char *wksp_buf,
    const Hs64SmallSplitConfig* split_cfg = nullptr,
    const Hs64SmallSplitScratch* split_scratch = nullptr,
    SwaRowState* previous = nullptr) {
    static_assert(T::kBlockN == 64 && T::kBlockM == 64 && T::kHeadDim == 512 &&
                  T::kArch == 89 && T::NUM_THREADS == 512 && !T::kUsePairedCubes);
    constexpr int kSwaRowUnit = T::kPackedOffsets ? 8 : kHs64V41Fp8RowUnitBytes;
    constexpr bool kExtraFP4 = T::kHeadSplitExtraFP4;
    constexpr bool kPureSwa = !T::kPackedHasExtra;
    constexpr bool kSwaTail16 = T::kHeadSplitSwa256 && T::kPerTokenScale && !T::kPackedOffsets;
    constexpr bool kDeferLse = !StrictOnline &&
        (T::kHeadSplitFixedWidth || kPureSwa || kSwaTail16 || SmallCaSingleTail);
    constexpr bool kWideCa = T::kHeadSplitWideCa;
    // The second SWA pair aliases the FP8 extra stream. Stage its B-low
    // half during QK(B), before PV(A) retires the destination bank.
    constexpr bool kFp8CaLookahead = T::kHeadSplitFp8CaLookahead || kSwaTail16;
    constexpr bool kWideRowCopy = kWideCa && T::kHeadSplitTightPitch &&
        kFp8CaLookahead && AlignedQueryInputs;
    constexpr bool kRegBHigh = T::kHeadSplitRegBHigh && kFp8CaLookahead && AlignedQueryInputs;
    constexpr bool kPipeExpand = T::kHeadSplitPipeExpand && kFp8CaLookahead && AlignedQueryInputs;
    constexpr bool kSlimPre = T::kHeadSplitSlimPre && kFp8CaLookahead && AlignedQueryInputs;
    constexpr bool kMicroTune = T::kHeadSplitMicroTune && kFp8CaLookahead && AlignedQueryInputs;
    constexpr bool kEarlyRope = kMicroTune || (T::kHeadSplitRotateDirectEarly && AlignedQueryInputs);
    constexpr int  kCaPol = T::kHeadSplitCaPolicy > 0 ? T::kHeadSplitCaPolicy : (T::kHeadSplitStreamCa ? 3 : 1);
    constexpr bool kWarpRowCopy = !kPipeExpand && (kWideRowCopy ||
        (DeeperQkPipeline && (!PreloadCaScales || SmallCaSingleTail)));
    constexpr bool kUseScopedPublication = DeeperQkPipeline || kWideRowCopy;
    constexpr bool kCacheCa = DeeperQkPipeline && !PreloadCaScales && SmallCaSingleTail;
    constexpr bool kVariableTopk = T::kHeadSplitVariableTopk;
    constexpr bool kDirectFirstCaB = T::kHeadSplitDirectFirstCaB;
    constexpr bool kStrictOnline = StrictOnline;
    static_assert(!kStrictOnline || T::kHeadSplitStrictOnline);
    constexpr bool kDirectCaPipeline = kStrictOnline && T::kHeadSplitDirectCaPipeline;
    // Share the V4.1 length-aware FP8 instantiations. The specialized
    // lookahead kernels assume V4.1's contiguous payload/scale layout.
    constexpr bool kNativeCapable = !AlignedQueryInputs && T::kUseTopkLengths && !kExtraFP4 && !kWideCa &&
        !kFp8CaLookahead && !kDirectCaPipeline && !T::kPackedOffsets &&
        !kVariableTopk && T::kPerTokenScale;
    constexpr bool kPublishInPvTail = kWideRowCopy || T::kHeadSplitCaTailPublish ||
        (kNativeCapable && !kPureSwa);
    const bool native_v4 = kNativeCapable && p.k_row_stride == 584;
    const bool native_main_tail = native_v4 && p.topk == 256;
    constexpr float kActiveHeadroom = float(T::kHeadSplitExactHeadroom);
    constexpr bool kLinearDirectKv = kDirectCaPipeline && AlignedQueryInputs && !kWideCa;
    constexpr bool kChannelTail = TailWaveOnly && T::kPerTokenScale;
    constexpr bool kRegisterCaIndex = kChannelTail || kSwaTail16 || (kLinearDirectKv && T::kHeadSplitRegisterCaIndex);
    // FP8 CA and SWA can share the SWA copy timing with the fixed FP4 route.
    // Keep the initial SWA copies interleaved even when the second pair uses lookahead.
    constexpr bool kInterleaveSwaCopies = kSwaTail16 || kDirectCaPipeline || T::kHeadSplitInterleaveSwa ||
        (!kExtraFP4 && !kFp8CaLookahead && !kVariableTopk && !kStrictOnline);
    static_assert(!kDirectCaPipeline || (!kPureSwa && !DeeperQkPipeline && !PreloadCaScales));
    constexpr bool kUseHeadroom = kStrictOnline;
    static_assert(!kUseHeadroom || ((kDirectFirstCaB || kFp8CaLookahead || T::kHeadSplitSwa256) && !kVariableTopk && !T::kPackedOffsets));
    static_assert(!kFp8CaLookahead || (!kExtraFP4 && !kVariableTopk));
    static_assert(!DeeperQkPipeline || (kFp8CaLookahead && AlignedQueryInputs));
    static_assert(!PreloadCaScales || (kFp8CaLookahead && !kWideCa && !T::kPackedOffsets));
    constexpr int kCaRowUnit = kExtraFP4
        ? (T::kPackedOffsets ? 4 : kHs64V41Fp4RowUnitBytes)
        : kSwaRowUnit;
    using Plan = typename T::SharedMemoryPlan;
    auto &plan = *reinterpret_cast<Plan *>(wksp_buf);
    auto *q = plan.smem_sQ.data();
    auto sP = [&](bool second) {
        const size_t offset = second ? offsetof(Plan, smem_sP) : 3 * kBankBytes;
        auto *ptr = reinterpret_cast<Element *>(wksp_buf + offset);
        return cute::make_tensor(cute::make_smem_ptr(ptr), typename T::SmemLayoutP0{});
    };
    auto *raw = reinterpret_cast<uint8_t *>(plan.smem_even_high.data());
    // The CA indices and the first CA scale stage reuse this part of the scratch.
    constexpr int kRawBytes = kThreads * (32 + 16);
    constexpr int kCaIndexStageOffset = kRawFp4PayloadBytes + kRawFp4ScaleBytes;
    static_assert((offsetof(Plan, smem_even_high) + kCaIndexStageOffset) % 16 == 0);
    static_assert(kMainHalfBytes + kTile * kMainScaleRowBytes <= kCaIndexStageOffset);
    static_assert(kCaIndexStageOffset + kThreads * sizeof(int) <= kRawBytes);
    auto *ca_index_stage = reinterpret_cast<int *>(raw + kCaIndexStageOffset);
    constexpr size_t kExchangeOffset = offsetof(Plan, smem_sP) + 64 * 64 * sizeof(Element);
    constexpr size_t kReductionOffset = offsetof(Plan, smem_even_high) + kRawBytes + 64;
    static_assert(kReductionOffset % 16 == 0);
    // A second pair of 64-token SWA tiles can precede the four CA pairs.
    // It uses the wide FP8 copy path, with token IDs relative to the main pool.
    constexpr bool kMain256 = T::kDualPool256;
    static_assert(!kMain256 || (kWideRowCopy && kPipeExpand && !kWarpRowCopy &&
        !kRegBHigh && !PreloadCaScales && !kDirectCaPipeline && !SplitKv && !kVariableTopk));
    constexpr int kMainTiles = kMain256 ? 4 : 2;
    constexpr int kTiles = kMainTiles + 8;
    // The V4 path can stream more pairs through the same three banks.
    // Only the compact per-row directory and validity masks grow.
    constexpr int kDirectoryTiles = kNativeCapable && !kPureSwa ? 20 : kTiles;
    constexpr int kMaskWords = kDirectoryTiles * kTile / 32;
    constexpr size_t kMaskOffset = kReductionOffset + (5 * kRows + 64) * sizeof(float);
    constexpr size_t kRowAddressOffset = kMaskOffset + kMaskWords * sizeof(uint32_t);
    constexpr size_t kRowAddressBytes = kDirectoryTiles * kTile * sizeof(uint32_t);
    constexpr size_t kDirectCaOffset = kRowAddressOffset + 2 * kTile * sizeof(uint32_t);
    constexpr size_t kDirectCaBytes = (kTiles - 2) * kTile * sizeof(uint64_t);
    static_assert(!kDirectCaPipeline || kDirectCaOffset % 16 == 0);
    static_assert(!kDirectCaPipeline || kDirectCaOffset + kDirectCaBytes <= sizeof(Plan));
    static_assert(!kDirectCaPipeline || kRows * sizeof(float) <= kDirectCaOffset - kRowAddressOffset);
    static_assert(offsetof(Plan, smem_sP) == 3 * kBankBytes + 64 * 64 * sizeof(Element));
    static_assert(3 * kBankBytes + kMainHalfBytes == kExchangeOffset);
    static_assert(kExchangeOffset + kThreads * 32 <= offsetof(Plan, smem_even_high));
    static_assert(kMaskOffset % alignof(uint2) == 0);
    static_assert(kRowAddressOffset % alignof(uint32_t) == 0);
    constexpr size_t kResidualOffset = kRowAddressOffset + kRowAddressBytes;
    static_assert(kResidualOffset <= sizeof(Plan));
    static_assert(!kMain256 || (kResidualOffset % alignof(float2) == 0 &&
        kResidualOffset + kRows * sizeof(float2) <= sizeof(Plan)));
    auto *rebase_votes = raw + kRawBytes;
    auto *reduction = reinterpret_cast<float *>(wksp_buf + kReductionOffset);
    auto *cached_rope = reduction + 2 * kRows;
    auto *correction = cached_rope + 64;
    // The draft loop stages the next row during output conversion. Keep
    // both RoPE rows live until the current row's last output read.
    constexpr bool kDraftLoop = kSwaTail16 && !AlignedQueryInputs;
    constexpr size_t kRopeOffset = kRowAddressOffset + kRowAddressBytes;
    static_assert(!kDraftLoop || kRopeOffset + 64 * sizeof(float) <= sizeof(Plan));
    auto draft_rope = [&](int row) {
        return (row & 1) ? reinterpret_cast<float*>(wksp_buf + kRopeOffset) : reduction + 2 * kRows;
    };
    if constexpr (kDraftLoop) cached_rope = draft_rope(query);
    auto *group_peaks = reduction + 4 * kRows;
    auto *head_inv = group_peaks + 64;
    auto *valid_masks = reinterpret_cast<uint32_t *>(wksp_buf + kMaskOffset);
    auto *kv_rows = reinterpret_cast<uint32_t *>(wksp_buf + kRowAddressOffset);
    auto *direct_ca_addrs = reinterpret_cast<uint64_t *>(wksp_buf + kDirectCaOffset);
    const uint32_t exchange = cute::cast_smem_ptr_to_uint(wksp_buf + kExchangeOffset);
    const uint32_t first_exchange = cute::cast_smem_ptr_to_uint(wksp_buf + 3 * kBankBytes);
    const int tid = threadIdx.x;
    const int warp = hs64_warp_uniform(tid / 32);
    const int wg = warp / 8, m = warp & 1;
    const int n_pair = (warp >> 1) & 1;
    const int d_group = (warp >> 2) & 1;
    const int pv_warp = warp & 7;
    const int peer_lane = tid ^ 128;
    const int d_barrier = 4 + 4 * wg + 2 * n_pair + m;
    const int lane = tid & 31;
    const int m_head = wg * 32 + m * 16;
    const int score_head = m_head + 8 * d_group + lane / 4;
    const int first_exchange_lane = (2 * wg + m) * 128 + (2 * d_group + n_pair) * 32 + lane;
    const int token0 = n_pair * 32 + 2 * (lane & 3);
    const int q_head = (tid / 2) & 63;
    const int q_dim = 16 * (warp / 4) + 8 * (tid & 1);
    auto *direct_strict_votes = reinterpret_cast<uint32_t *>(rebase_votes);
    if constexpr (kStrictOnline && (kDirectCaPipeline || T::kHeadSplitDirectStrictVote)) {
        if (tid < kTiles - 2) direct_strict_votes[tid] = 0;
    }
    const int *ca_indices = nullptr;
    bool stage_ca_indices = false;
    if constexpr (!kVariableTopk && !kPureSwa) {
        if (p.extra_topk > 0)
            ca_indices = p.extra_indices_ptr + int64_t(query) * p.extra_indices_batch_stride;
        if constexpr (!kRegisterCaIndex) {
            stage_ca_indices = kLinearDirectKv || (p.extra_topk == kThreads &&
                (AlignedQueryInputs || (reinterpret_cast<uintptr_t>(ca_indices) & 15) == 0));
        }
    }
    static_assert(!T::kSupportsPlain || (AlignedQueryInputs && !kRegisterCaIndex && !kVariableTopk && !kPureSwa));
    // Plain queries are already rotated. Only the fused API supplies positions.
    const bool native_plain = native_v4 && !p.token_positions;
    const bool plain = native_plain || (T::kSupportsPlain && !T::kPerTokenScale &&
                       (!kMain256 || !p.token_positions));
    if (plain) {
        stage_plain_q<T>(p, query, q, tid, p.q_row_stride);
        if ((T::kSupportsPlain || stage_ca_indices) && tid < kThreads / 4)
            copy_async<1>(ca_index_stage + 4 * tid, ca_indices + 4 * tid);
        FLASH_MLA_PIPE_COMMIT();
    } else if (!kDraftLoop || !previous->staged) {
        // try_launch_hs64_decode_wi checks Q and its stride. For 128+16 the
        // two schedules are selected by row count, so both check RoPE here.
        stage_query<T, AlignedQueryInputs || kSwaTail16, AlignedQueryInputs && !kSwaTail16>(
            p, query, q, cached_rope, tid, q_head, q_dim, ca_index_stage, ca_indices, stage_ca_indices);
    }
    // Plain MTP uses one length per request. V4.1's 256 plain path requires q_orig == 1.
    const int length_row = (native_plain || (T::kSupportsPlain && !kMain256)) ? query / p.q_orig : query;
    auto effective_length = [&](int width, const int* lengths) {
        if constexpr (T::kUseTopkLengths) {
            if (lengths) return min(max(__ldg(lengths + length_row), 0), width);
        }
        return width;
    };
    const int main_length = [&] {
        if constexpr (kLinearDirectKv) {
            if constexpr (T::kUseTopkLengths)
                return min(max(__ldg(p.topk_len_ptr + query), 0), 2 * kTile);
            else
                return 2 * kTile;
        }
        return T::kUseTopkLengths ? effective_length(p.topk, p.topk_len_ptr) : 2 * kTile;
    }();
    const bool skip_swa_b = kPureSwa && main_length <= kTile;
    const int swa_b_tiles = kPureSwa ? min(4, (max(main_length - kTile, 0) + 15) / 16) : 4;
    const int extra_length = [&] {
        if constexpr (kLinearDirectKv) {
            if constexpr (T::kUseTopkLengths)
                return min(max(__ldg(p.extra_topk_len_ptr + query), 0), (kTiles - 2) * kTile);
            else
                return (kTiles - 2) * kTile;
        }
        if constexpr (T::kHeadSplitSwa256) {
            return (T::kUseTopkLengths && p.topk_len_ptr)
                ? min(max(__ldg(p.topk_len_ptr + query) - 2 * kTile, 0), p.extra_topk)
                : p.extra_topk;
        }
        if constexpr (kPureSwa) return 0;
        if constexpr (T::kUseTopkLengths) return effective_length(max(p.extra_topk, 0), p.extra_topk_len_ptr);
        return (kTiles - 2) * kTile;
    }();
    int registered_ca_index = -1;
    if constexpr (kSwaTail16) {
        // Overlap the short index gather with the first two SWA tiles.
        if (tid < extra_length) registered_ca_index = __ldg(ca_indices + tid);
    } else if constexpr (kRegisterCaIndex) {
        if (tid < extra_length) {
            const uint64_t address = reinterpret_cast<uint64_t>(ca_indices + tid);
            asm volatile("ppu.ld.global.cg.u32 %0, [%1];" : "=r"(registered_ca_index) : "l"(address) : "memory");
        }
    }
    const int active_tiles = [&] {
        if constexpr (kPureSwa) return 2;
        if constexpr (T::kUseTopkLengths) {
            constexpr int kPairTokens = 2 * kTile;
            if (native_v4) {
                const int tail = native_main_tail && (main_length > 128 || extra_length > 0) ? 2 : 0;
                return 2 + tail + 2 * ((extra_length + kPairTokens - 1) / kPairTokens);
            }
            const int length = min(max(extra_length, 0), (kTiles - kMainTiles) * kTile);
            return kMainTiles + 2 * ((length + kPairTokens - 1) / kPairTokens);
        }
        return kTiles;
    }();
    static_assert(offsetof(Plan, smem_sQ) == 0);
    auto k_bank = [&](int physical_bank) {
        auto *ptr = reinterpret_cast<Element *>(wksp_buf + physical_bank * kBankBytes);
        return make_tensor(make_smem_ptr(ptr), PairedKvLayout{});
    };
    auto legacy_physical_bank = [](int bank) { return bank == 2 ? 0 : bank + 1; };
    auto legacy_k_bank = [&](int bank) { return k_bank(legacy_physical_bank(bank)); };

    {
        // SWA occupies the two physical banks following Q.
        const auto main_a = k_bank(1);
        const auto main_b = k_bank(2);
        // Both token passes and both D halves retain the same column swizzle.
        // Calculate the lane's first vector once for the four fixed offsets.
        const auto token = make_coord((tid >> 4) & 15, tid >> 8, _0{});
        const auto swa_dim = make_coord(16 * (tid & 3), (tid >> 2) & 1, (tid >> 3) & 1);
        const uint32_t swa_lane_offset = PairedKvLayout{}(token, swa_dim);
        auto *main_scales_a = raw + kMainHalfBytes;
        auto *main_scales_b = main_scales_a + kMainScaleBytes;

        // The SWA prologue and a split starting on CA both issue low then high.
        auto stage_halves = [&](auto is_ca, const PairedKvBank &bank, uint8_t *scales, uint2 rows) {
            constexpr bool ca = decltype(is_ca)::value;
            cute::for_each(cute::make_seq<2>{}, [&](auto side) {
                constexpr auto part = decltype(side)::value ? Fp8CopyPart::High : Fp8CopyPart::Low;
                if constexpr (ca)
                    stage_main<kCaRowUnit, true, kWideCa, T::kHeadSplitStreamCa, part,
                               T::kHeadSplitTightPitch, PreloadCaScales, kCaPol>(
                        p, bank, scales, rows, tid, swa_lane_offset);
                else
                    stage_main<kSwaRowUnit, false, false, false, part>(
                        p, bank, scales, rows, tid, swa_lane_offset, nullptr, false, native_v4);
            });
        };

        // Four lanes in each copy group resolve its two A and two B rows.
        // The other lanes can issue SWA copies while the initial Q is in flight.
        constexpr unsigned full = 0xffffffffu;
        const bool split_ca_start = SplitKv && (split_cfg->start_pair >= 1);
        bool reuse_main = false;
        if (!split_ca_start) {
            const int copy_lane = lane & 15;
            uint32_t resolved_row = kInvalidRow;
            if (copy_lane < 4) {
                const int tile = copy_lane / 2;
                const int token = tid / 16 + (copy_lane & 1) * (kTile / 2);
                const int slot = tile * kTile + token;
                if ((!T::kUseTopkLengths && !kVariableTopk) || slot < main_length) {
                    const int index = kDraftLoop && previous->staged ? previous->next_index
                        : __ldg(p.indices_ptr + int64_t(query) * p.indices_batch_stride + slot);
                    resolved_row = native_v4 ? row_for_index<false, kSwaRowUnit, false, true>(p, index)
                        : row_for_index<false, kSwaRowUnit, true, false, kLinearDirectKv>(p, index);
                }
                kv_rows[slot] = resolved_row;
            }
            if ((kSwaTail16 || (kPureSwa && T::kPerTokenScale)) && previous != nullptr) {
                // Each warp owns the same A/B rows for both staging and unpacking.
                // Compare resolved offsets (including masked rows) before reusing
                // its two banks. On short windows only the active B tiles are
                // expanded. A tail beyond 16 tokens overwrites the main banks.
                const bool matched = !__any_sync(full, resolved_row != previous->offset);
                reuse_main = previous->tiles == swa_b_tiles && extra_length <= 16 && matched;
                previous->offset = resolved_row;
                previous->tiles = extra_length <= 16 ? swa_b_tiles : -1;
            }
            const uint2 rows_a = make_uint2(__shfl_sync(full, resolved_row, 0, 16),
                                          __shfl_sync(full, resolved_row, 1, 16));
            const uint2 rows_b = make_uint2(__shfl_sync(full, resolved_row, 2, 16),
                                          __shfl_sync(full, resolved_row, 3, 16));
            if constexpr (kInterleaveSwaCopies) {
                if (reuse_main) {
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                } else {
                    // Publish Q, RoPE and the indices with the SWA copy groups still in flight.
                    stage_halves(std::false_type{}, main_a, main_scales_a, rows_a);
                    if (!skip_swa_b) {
                        stage_halves(std::false_type{}, main_b, main_scales_b, rows_b);
                        FLASH_MLA_PIPE_WAIT_PRIOR(4);
                    } else {
                        FLASH_MLA_PIPE_WAIT_PRIOR(2);
                    }
                }
                __ppu_barrier_sync(0, kThreads, 1u);
            } else {
                stage_main<kSwaRowUnit>(p, main_a, main_scales_a, rows_a, tid, swa_lane_offset, nullptr, false, native_v4);
                if (!skip_swa_b) {
                    stage_main<kSwaRowUnit>(p, main_b, main_scales_b, rows_b, tid, swa_lane_offset, nullptr, false, native_v4);
                    FLASH_MLA_PIPE_WAIT_PRIOR(2);
                } else {
                    FLASH_MLA_PIPE_WAIT_PRIOR(1);
                }
                if constexpr (kUseScopedPublication)
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
                else
                    __syncthreads();
            }
        } else {
            FLASH_MLA_PIPE_WAIT_PRIOR(0);
            __ppu_barrier_sync(0, kThreads, 1u);
        }

        // Pair adjacent A/B masks for each N subgroup in an aligned uint2.
        auto mask_slot = [](int logical) {
            return (logical & ~3) | ((logical & 1) << 1) | ((logical >> 1) & 1);
        };
        auto publish_paired_row = [&](int i, uint32_t row) {
            constexpr int kHalfTile = kTile / 2;
            // Store the two CA copy passes as one aligned address pair.
            // The mask still uses logical token order.
            const int slot = (i / kTile) * kTile + 2 * (i % kHalfTile) + i % kTile / kHalfTile;
            const bool valid = row != kInvalidRow;
            if constexpr (kDirectCaPipeline) {
                // Expand CA byte addresses once (supports both narrow and 64-bit wide caches).
                constexpr int kSwaSlots = 2 * kTile;
                const uint64_t cache = reinterpret_cast<uint64_t>(p.extra_k_ptr);
                uint64_t addr = 0;
                if (valid) {
                    if constexpr (kWideCa) {
                        const uint32_t page_size = p.extra_page_block_size;
                        const uint64_t pitch = p.extra_k_batch_stride;
                        if (__builtin_expect(pitch == uint64_t(page_size) * 528, true)) {
                            addr = cache + uint64_t(row) * 528;
                        } else {
                            const uint32_t page = (page_size & (page_size - 1u)) == 0
                                ? row >> __builtin_ctz(page_size) : row / page_size;
                            addr = cache + uint64_t(page) * pitch + uint64_t(row - page * page_size) * 528;
                        }
                    } else {
                        addr = cache + uint64_t(row) * kCaRowUnit;
                    }
                }
                direct_ca_addrs[slot - kSwaSlots] = addr;
            } else {
                kv_rows[slot] = row;
            }
            const uint32_t mask = __ballot_sync(full, valid);
            if (lane == 0) valid_masks[mask_slot(i / 32)] = mask;
        };
        if (tid < 2 * kTile) {
            const uint32_t mask = __ballot_sync(full, kv_rows[tid] != kInvalidRow);
            if (lane == 0) valid_masks[mask_slot(tid / 32)] = mask;
        }

        if constexpr (kMain256) {
            if (tid < 2 * kTile) {
                const int slot = 2 * kTile + tid;
                uint32_t row = kInvalidRow;
                if (slot < main_length) {
                    const int index = __ldg(p.indices_ptr + int64_t(query) * p.indices_batch_stride + slot);
                    row = row_for_index<false, kSwaRowUnit, false, true>(p, index);
                }
                publish_paired_row(slot, row);
            }
        }
        const uint32_t q_base = matrix_base(q) + m_head * 8;
        uint4 q_cache[16];
        auto load_q_fragment = [&](int j) {
            const int cube = j / 4;
            const int side = cube & 1;
            const uint32_t address = q_base + 2048 * d_group + 512 * (cube & ~1)
                + 2 * (j & 3) + side;
            return read_paired_matrix<false>(address, 513 - 2 * side, 64);
        };
        if constexpr (kDraftLoop) {
            // Delay the primary CTA's vote until Q and the first KV pair are in flight.
            if (!previous->staged && !__all_sync(full, previous->group_length <= 144))
                previous->end = query + 1;
        }
        if (!plain && kEarlyRope) rotate_query<T>(q, cached_rope, q_head, q_dim);
        // In both D groups the first eight fragments are outside the RoPE tail.
        #pragma unroll
        for (int j = 0; j < 8; ++j) q_cache[j] = load_q_fragment(j);

        float q_norm = 1.f;
        if constexpr (kVariableTopk) {
            if (p.enable_q_norm) {
                // Reuse the row-address area beyond the current pair.
                auto* partials = reinterpret_cast<float*>(kv_rows + 2 * kTile);
                partials[q_head * 8 + ((q_dim / 8) ^ (q_head & 7))] =
                    query_rms_partial<T>(q, q_head, q_dim);
                __syncthreads();
                q_norm = T::q_rms_factor(
                    reinterpret_cast<const float4*>(partials), score_head, p.rms_norm_eps);
            }
        }

        uint4 cached_ca_scale{};
        if constexpr (!kVariableTopk && !kPureSwa) {
            // Resolve one extra key per thread as the first SWA pair streams in.
            static_assert((kTiles - kMainTiles) * kTile == kThreads);
            uint32_t extra_row = kInvalidRow;
            if (!T::kUseTopkLengths || tid < extra_length) {
                const int ca_index = kRegisterCaIndex ? registered_ca_index :
                    (stage_ca_indices ? ca_index_stage[tid] : __ldg(ca_indices + tid));
                extra_row = native_v4 ? row_for_index<true, kCaRowUnit, false, true>(p, ca_index)
                    : row_for_index<true, kCaRowUnit, kExtraFP4, kWideCa, kLinearDirectKv>(p, ca_index);
            }
            if constexpr (kWideCa && T::kHeadSplitWideBucketGiB > 0 && (kFp8CaLookahead || kDirectCaPipeline)) {
                constexpr int kMaxBucketQueries = 56 * 39;
                constexpr uint64_t kMinBucketCacheBytes = uint64_t{T::kHeadSplitWideBucketGiB} << 30;
                static_assert(kCaIndexStageOffset + (kThreads + 8 * 16 + 4)
                              * sizeof(uint32_t) <= kRawBytes);
                if ((!kMain256 || gridDim.z > 39) && extra_length == kThreads &&
                    (T::kHeadSplitWideBucketAll || p.b <= kMaxBucketQueries) &&
                    uint64_t(p.extra_num_blocks) * p.extra_k_batch_stride >= kMinBucketCacheBytes) {
                    const uint64_t rows = uint64_t(p.extra_num_blocks) * p.extra_page_block_size;
                    const auto last = static_cast<uint32_t>(min(rows - 1, uint64_t{0xffffffff}));
                    extra_row = bucket_wide_ca_row(extra_row, last,
                        reinterpret_cast<uint32_t*>(ca_index_stage), tid, warp, lane);
                }
            }
            const int ca_start = native_main_tail ? 4 * kTile : kMainTiles * kTile;
            if (!kSwaTail16 || extra_length > 0) publish_paired_row(ca_start + tid, extra_row);
            if (native_main_tail && tid < 2 * kTile) {
                const int slot = 2 * kTile + tid;
                const int index = slot < main_length
                    ? __ldg(p.indices_ptr + int64_t(query) * p.indices_batch_stride + slot) : -1;
                publish_paired_row(slot, row_for_index<false, kSwaRowUnit, false, true>(p, index));
            }
            if (native_v4 && extra_length > kThreads) {
                const int slot = tid + kThreads;
                const int index = slot < extra_length ? __ldg(ca_indices + slot) : -1;
                publish_paired_row(ca_start + slot, row_for_index<true, kCaRowUnit, false, true>(p, index));
            }
            if constexpr (PreloadCaScales) {
                if (extra_row != kInvalidRow) {
                    const auto* base = reinterpret_cast<const uint8_t*>(p.extra_k_ptr);
                    if constexpr (kPipeExpand) {
                        const uint64_t sc_addr = reinterpret_cast<uint64_t>(
                            base + uint64_t(extra_row) * kCaRowUnit + kHeadDim);
                        asm("ppu.ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(cached_ca_scale.x), "=r"(cached_ca_scale.y),
                              "=r"(cached_ca_scale.z), "=r"(cached_ca_scale.w)
                            : "l"(sc_addr));
                    } else {
                        cached_ca_scale = __ldg(reinterpret_cast<const uint4*>(
                            base + uint64_t(extra_row) * kCaRowUnit + kHeadDim));
                    }
                }
            }
        }
        if (!plain && !kEarlyRope) rotate_query<T>(q, cached_rope, q_head, q_dim);
        if constexpr ((!kDirectCaPipeline || (SplitKv && TailWaveOnly)) && !kPureSwa && !kWideRowCopy) {
            // Without extra rows, Q stays live until the pair-entry barrier.
            if (!kSwaTail16 || extra_length > 0) {
                if constexpr (kInterleaveSwaCopies || kDirectCaPipeline)
                    __ppu_barrier_sync(0, kThreads, 1u);
                else if constexpr (kUseScopedPublication)
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
                else
                    __syncthreads();
                #pragma unroll
                for (int j = 8; j < 16; ++j) q_cache[j] = load_q_fragment(j);
            }
        }

        auto publish_ca_scales = [&](int tile, uint8_t *a, uint8_t *b) {
            const int slot = tid - tile * kTile;
            if (slot >= 0 && slot < 2 * kTile) {
                auto *scales = slot < kTile ? a : b;
                cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(
                    scales + (slot % kTile) * kMainScaleRowBytes), &cached_ca_scale);
            }
        };
        auto expand_initial_a = [&](bool skip_b) {
            TileScale<T::kSupportsPlain> scales[4];
            preload_tile_scales(main_scales_a, tid, scales);
            uint4 pending;
            cute::for_each(cute::make_seq<3>{}, [&](auto step) {
                fp8_pipe_step<decltype(step)::value, 0, 2>(main_a, tid, swa_lane_offset, pending, scales);
            });
            if constexpr (kInterleaveSwaCopies) {
                if (skip_b) FLASH_MLA_PIPE_WAIT_PRIOR(0);
                else FLASH_MLA_PIPE_WAIT_PRIOR(2);
            }
            cute::for_each(cute::make_seq<3>{}, [&](auto step) {
                fp8_pipe_step<decltype(step)::value, 2, 2>(main_a, tid, swa_lane_offset, pending, scales);
            });
        };
        if (!split_ca_start && !reuse_main) {
            if constexpr (kInterleaveSwaCopies) {
                if (skip_swa_b) FLASH_MLA_PIPE_WAIT_PRIOR(1);
                else FLASH_MLA_PIPE_WAIT_PRIOR(3);
            } else {
                if (skip_swa_b) FLASH_MLA_PIPE_WAIT_PRIOR(0);
                else FLASH_MLA_PIPE_WAIT_PRIOR(1);
            }
            __syncwarp();
            if constexpr (kDirectCaPipeline) {
                auto expand_swa_a = [&](auto high, auto pass) {
                    const auto row = load_swa_row<decltype(high)::value, decltype(pass)::value>(
                        main_a, main_scales_a, tid, swa_lane_offset);
                    expand_swa_fragment<false>(main_a, row);
                    expand_swa_fragment<true>(main_a, row);
                };
                expand_swa_a(std::false_type{}, cute::Int<0>{});
                expand_swa_a(std::false_type{}, cute::Int<1>{});
                FLASH_MLA_PIPE_WAIT_PRIOR(2);
                expand_swa_a(std::true_type{}, cute::Int<0>{});
                expand_swa_a(std::true_type{}, cute::Int<1>{});
            } else if constexpr (kPipeExpand) {
                expand_initial_a(skip_swa_b);
            } else {
                expand_main<false, 0, T>(main_a, main_scales_a, tid, swa_lane_offset, nullptr, native_v4);
                expand_main<false, 1, T>(main_a, main_scales_a, tid, swa_lane_offset, nullptr, native_v4);
                if constexpr (kInterleaveSwaCopies) {
                    if (skip_swa_b) FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    else FLASH_MLA_PIPE_WAIT_PRIOR(2);
                }
                expand_main<true, 0, T>(main_a, main_scales_a, tid, swa_lane_offset, nullptr, native_v4);
                expand_main<true, 1, T>(main_a, main_scales_a, tid, swa_lane_offset, nullptr, native_v4);
            }
        } else if constexpr (SplitKv && !kDirectCaPipeline && !kExtraFP4 && kPipeExpand && kInterleaveSwaCopies) {
            const int init_first = 2 * split_cfg->start_pair;
            if constexpr (kWideRowCopy) {
                __ppu_barrier_sync(0, kThreads, 1u);
            }
            if constexpr (PreloadCaScales) {
                publish_ca_scales(init_first - 2, main_scales_a, main_scales_b);
                __ppu_barrier_sync(0, kThreads, 1u);
            }
            uint2 ca_rows_a, ca_rows_b;
            cutlass::arch::shared_load<8>(&ca_rows_a,
                cute::cast_smem_ptr_to_uint(kv_rows + init_first * kTile + 2 * (tid >> 4)));
            cutlass::arch::shared_load<8>(&ca_rows_b,
                cute::cast_smem_ptr_to_uint(kv_rows + (init_first + 1) * kTile + 2 * (tid >> 4)));
            stage_halves(std::true_type{}, main_a, main_scales_a, ca_rows_a);
            stage_halves(std::true_type{}, main_b, main_scales_b, ca_rows_b);
            FLASH_MLA_PIPE_WAIT_PRIOR(3);
            __syncwarp();
            expand_initial_a(false);
        }
        if constexpr (!kInterleaveSwaCopies) {
            if (!skip_swa_b) {
                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                __syncwarp();
                if (swa_b_tiles >= 2 || tid < 256)
                    expand_main<false, 0, T>(main_b, main_scales_b, tid, swa_lane_offset, nullptr, native_v4);
                if (swa_b_tiles == 4 || (swa_b_tiles == 3 && tid < 256))
                    expand_main<false, 1, T>(main_b, main_scales_b, tid, swa_lane_offset, nullptr, native_v4);
                if constexpr (kPureSwa) {
                    if (swa_b_tiles >= 2 || tid < 256)
                        expand_main<true, 0, T>(main_b, main_scales_b, tid, swa_lane_offset, nullptr, native_v4);
                    if (swa_b_tiles == 4 || (swa_b_tiles == 3 && tid < 256))
                        expand_main<true, 1, T>(main_b, main_scales_b, tid, swa_lane_offset, nullptr, native_v4);
                }
            }
        }
        float acc[2][4][8] = {};
        alignas(16) float output_normalizers[4];
        auto load_direct_head_inverses = [&] {
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            const uint32_t output_tid = read_thread_index_late();
            const auto *inverses = head_inv + wg * 32 + ((output_tid & 31) & ~3);
            cutlass::arch::shared_load<16>(output_normalizers, cute::cast_smem_ptr_to_uint(inverses));
        };
        float deferred_lse = INFINITY;
        float max_so_far = kUseHeadroom ? kInitialCenter : -INFINITY;
        float sum = 0.f;
        const float softmax_scale = kUseHeadroom ? p.scale_softmax * kLog2E : p.scale_softmax_log2;
        // Reuse the scaled V4 scores for both the maximum and the exponential.
        // A separately rounded maximum can leave a positive FMA residual.
        const bool scale_after_max = !native_v4 && (kUseHeadroom || (softmax_scale > 0.f && isfinite(softmax_scale)));
        const float exponent_scale = scale_after_max ? softmax_scale : 1.f;
        constexpr int kScorePlaneBytes = kThreads * 16;
        static_assert(2 * kScorePlaneBytes <= kRawBytes);
        const uint32_t retired_raw = cute::cast_smem_ptr_to_uint(raw);
        auto warpgroup_cooperative_qkt_gemm = [&](const auto &sK, auto &score, auto first_side,
                                  auto late_chunk, auto split_swa_b, uint32_t first_score_exchange,
                                  auto after_priming, auto stage_microchunk, int tail_tiles) {
            constexpr bool first_panel = decltype(first_side)::value;
            constexpr bool single_atom = sizeof(score) == 4 * sizeof(float);
            static_assert(single_atom || sizeof(score) == 8 * sizeof(float));
            constexpr bool direct_steady_a = kDirectCaPipeline && first_panel && decltype(late_chunk)::value;
            constexpr int chunk_stride = decltype(late_chunk)::value ? 8 : 4;
            constexpr int chunk_phase = decltype(late_chunk)::value ? 6 : 0;
            const uint32_t k_base = matrix_base(kv_data(sK));
            const uint32_t part_base = k_base + n_pair * 512 + 2048 * d_group;
            auto load_key = [&](int step) {
                const int j = step / 2;
                const int cube = j / 4;
                const int side = cube & 1;
                const uint32_t address = part_base + (step & 1) * 256
                    + 512 * (cube & ~1) + 2 * (j & 3) + side;
                return read_paired_matrix<false>(address, 64, 129 - 2 * side);
            };
            constexpr int kKeyLookahead = kDirectCaPipeline ? 4
                : (DeeperQkPipeline ? 6 : (kWideRowCopy ? 8 : 6));
            uint4 keys[kKeyLookahead];
            float score0[8] = {};
            float score1[8] = {};
            auto full_qk = [&] {
                cute::for_each(cute::make_seq<kKeyLookahead>{}, [&](auto i) {
                    constexpr int step = decltype(i)::value;
                    keys[step] = load_key(step);
                });
                after_priming();
                cute::for_each(cute::make_seq<32>{}, [&](auto i) {
                    constexpr int step = decltype(i)::value;
                    if constexpr (step & 1)
                        bf16_mma(score1, q_cache[step / 2], keys[step % kKeyLookahead]);
                    else
                        bf16_mma(score0, q_cache[step / 2], keys[step % kKeyLookahead]);
                    if constexpr (step >= 1 && step + kKeyLookahead - 1 < 32)
                        keys[(step - 1) % kKeyLookahead] = load_key(step + kKeyLookahead - 1);
                    if constexpr (decltype(split_swa_b)::value) {
                        if constexpr (step % 4 == 0 || step == 2 || step == 6 || step == 10 || step == 14)
                            stage_microchunk(cute::Int<step>{});
                    } else if constexpr (direct_steady_a) {
                        if constexpr (step >= 16 && step % 4 == 0)
                            stage_microchunk(cute::Int<(step - 16) / 4>{});
                    } else if constexpr (step % chunk_stride == chunk_phase) {
                        stage_microchunk(cute::Int<step / chunk_stride>{});
                    }
                });

            };
            if constexpr (single_atom) {
                // Only N pair zero participates in the final N16 atom.
                cute::for_each(cute::make_seq<16>{}, [&](auto i) {
                    constexpr int j = decltype(i)::value;
                    bf16_mma(score0, q_cache[j], load_key(2 * j));
                });
            } else if constexpr (kPureSwa && !first_panel) {
                const int pair_tiles = tail_tiles - 2 * n_pair;
                if (tail_tiles > 0 && pair_tiles < 2) {
                    // Last nonempty N pair may own only its even N16 atom.
                    if (pair_tiles == 1) {
                        constexpr int kDepth = 4;
                        cute::for_each(cute::make_seq<kDepth>{}, [&](auto i) {
                            constexpr int step = decltype(i)::value;
                            keys[step] = load_key(2 * step);
                        });
                        after_priming();
                        cute::for_each(cute::make_seq<16>{}, [&](auto i) {
                            constexpr int step = decltype(i)::value;
                            bf16_mma(score0, q_cache[step], keys[step % kDepth]);
                            if constexpr (step + kDepth < 16)
                                keys[step % kDepth] = load_key(2 * (step + kDepth));
                        });
                    } else {
                        after_priming();
                    }
                } else {
                    full_qk();
                }
            } else {
                full_qk();
            }

            // Exchange the other eight heads, so each D partner handles
            // 32 consecutive keys for eight heads after merging D256.
            alignas(16) float send[8];
            cute::for_each(cute::make_seq<4>{}, [&](auto i) {
                constexpr int index = decltype(i)::value;
                constexpr int row0 = 4 * (index / 2) + (index & 1);
                constexpr int row1 = row0 + 2;
                // Keep both fragment rows scalarized. A runtime subscript
                // materializes the scores in thread-local memory.
                send[index] = d_group ? score0[row0] : score0[row1];
                if constexpr (!single_atom)
                    send[index + 4] = d_group ? score1[row0] : score1[row1];
                score[index] = d_group ? score0[row1] : score0[row0];
                if constexpr (!single_atom)
                    score[index + 4] = d_group ? score1[row1] : score1[row0];
            });
            const uint32_t base = single_atom ? retired_raw : (first_panel ? first_score_exchange : exchange);
            const int write_lane = first_panel ? first_exchange_lane : tid;
            cutlass::arch::shared_store<16>(base + write_lane * 16, send);
            if constexpr (!single_atom)
                cutlass::arch::shared_store<16>(base + write_lane * 16 + kScorePlaneBytes, send + 4);
        };
        auto merge_scores = [&](auto &score, auto first_side, uint32_t first_score_exchange) {
            constexpr bool first_panel = decltype(first_side)::value;
            constexpr int count = sizeof(score) / sizeof(float);
            const uint32_t base = count == 4 ? retired_raw : (first_panel ? first_score_exchange : exchange);
            const int read_lane = first_panel ? first_exchange_lane ^ 64 : peer_lane;
            alignas(16) float peer[8];
            cutlass::arch::shared_load<16>(peer, base + read_lane * 16);
            if constexpr (count == 8)
                cutlass::arch::shared_load<16>(peer + 4, base + read_lane * 16 + kScorePlaneBytes);
            #pragma unroll
            for (int i = 0; i < count; ++i) score[i] += peer[i];
            if constexpr (kVariableTopk) {
                if (p.enable_q_norm) {
                    // Match the WI order by applying RMS before softmax scaling.
                    #pragma unroll
                    for (int i = 0; i < count; ++i) score[i] *= q_norm;
                }
            }
        };

        auto mask_fixed_scores = [&](uint32_t mask, float (&score)[8]) {
            const uint32_t valid = hs64_warp_uniform(mask);
            if (valid != full) {
                const uint32_t active = valid >> (2 * (lane & 3));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (!(active & (1u << ((i / 2) * 8 + (i & 1)))))
                        score[i] = -INFINITY;
                }
            }
        };
        auto mask_scores = [&](uint2 masks, float (&scores)[2][8]) {
            const uint32_t valid_a = hs64_warp_uniform(masks.x);
            const uint32_t valid_b = hs64_warp_uniform(masks.y);
            if (!scale_after_max) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scores[0][i] *= softmax_scale;
                    scores[1][i] *= softmax_scale;
                }
            }
            if ((valid_a & valid_b) != full) {
                const uint32_t active_a = valid_a >> (2 * (lane & 3));
                const uint32_t active_b = valid_b >> (2 * (lane & 3));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t bit = 1u << ((i / 2) * 8 + (i & 1));
                    if (!(active_a & bit)) scores[0][i] = -INFINITY;
                    if (!(active_b & bit)) scores[1][i] = -INFINITY;
                }
            }
        };

        auto pair_maximum = [&](const float (&scores)[2][8], float tail_max = -INFINITY) {
            float maxima[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                maxima[i] = fmaxf(fmaxf(scores[0][i], scores[0][i + 4]),
                                  fmaxf(scores[1][i], scores[1][i + 4]));
            float partial = fmaxf(tail_max,
                fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])));
            partial = fmaxf(partial, __shfl_xor_sync(full, partial, 1));
            partial = fmaxf(partial, __shfl_xor_sync(full, partial, 2));
            if ((lane & 3) == 0) reduction[n_pair * kRows + score_head] = partial;
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(12 + 2 * wg + m, 128);
            return fmaxf(partial, reduction[(1 - n_pair) * kRows + score_head]) * exponent_scale;
        };

        constexpr uint32_t kPRebaseMarker = 0x00008000u;
        struct PackedProbabilities {
            float sum;
            uint32_t first_a;
        };
        auto probability = [&](float score) {
            return exp2f(fmaf(score, exponent_scale, -max_so_far));
        };
        auto pack_fixed_probability_pair = [&](auto &panel, const float (&score)[8],
                                               int pair, float &pair_sum) {
            const float x = probability(score[2 * pair]);
            const float y = probability(score[2 * pair + 1]);
            pair_sum = __fadd_rn(pair_sum, __fadd_rn(x, y));
            const auto packed = FLASH_MLA_FLOAT22BF162_RN(make_float2(x, y));
            *reinterpret_cast<uint32_t *>(&panel(score_head, token0 + pair * 8)) =
                *reinterpret_cast<const uint32_t *>(&packed);
        };
        auto pack_probabilities = [&](const float (&scores)[2][8], auto &panel_a, auto &panel_b,
                                      auto zero_empty) {
            constexpr bool clear_empty = decltype(zero_empty)::value;
            PackedProbabilities result{};
            if constexpr (clear_empty) {
                if (max_so_far == -INFINITY) {
                    #pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const int key = token0 + pair * 8;
                        *reinterpret_cast<uint32_t *>(&panel_a(score_head, key)) = 0;
                        if (!skip_swa_b)
                            *reinterpret_cast<uint32_t *>(&panel_b(score_head, key)) = 0;
                    }
                    return result;
                }
            }
            auto pack = [&](auto &panel, const float (&score)[8], auto defer_first) {
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const float x = probability(score[2 * pair]);
                    const float y = probability(score[2 * pair + 1]);
                    result.sum += x + y;
                    const auto bf16_pair = FLASH_MLA_FLOAT22BF162_RN(make_float2(x, y));
                    const uint32_t values = *reinterpret_cast<const uint32_t *>(&bf16_pair);
                    if constexpr (decltype(defer_first)::value) {
                        if (pair == 0) {
                            result.first_a = values;
                            continue;
                        }
                    }
                    *reinterpret_cast<uint32_t *>(&panel(score_head, token0 + pair * 8)) = values;
                }
            };
            pack(panel_a, scores[0], std::bool_constant<!clear_empty && !kWideRowCopy && !kUseHeadroom>{});
            if (!skip_swa_b) pack(panel_b, scores[1], std::false_type{});
            return result;
        };

        auto pv_loader = [&](const auto &sK) {
            constexpr bool kWarpBlock32 = T::kHeadSplitWarpBlock32;
            const uint32_t v_base = matrix_base(kv_data(sK)) + (pv_warp / 2) * 1024
                + (pv_warp & 1) * (kWarpBlock32 ? 4 : 1);
            return [v_base](int fragment) {
                const uint32_t address = v_base + 256 * (fragment / 4)
                    + (fragment % 4) * (kWarpBlock32 ? 1 : 2);
                return read_paired_matrix<true>(address, 128, 64);
            };
        };
        auto warpgroup_cooperative_pv_gemm = [&](const auto &sK, const auto &panel, auto first_side,
                            auto check_markers, auto strict_ca, const uint32_t *direct_strict_vote,
                            auto on_rebase, auto after_publish, auto before_consume,
                            auto stage_microchunk, int tail_tiles,
                            const auto &prefix, auto prefix_count, auto direct_refill, auto finish_normalizer) {
            constexpr bool first_panel = decltype(first_side)::value;
            constexpr bool marked = decltype(check_markers)::value;
            const uint32_t p_base = matrix_base(cute::raw_pointer_cast(panel.data())) + wg * 32 * 8;
            const auto load_value = pv_loader(sK);
            uint4 p0, p1, p02, p12;
            constexpr bool kEarlyStrictSync = kStrictOnline && first_panel;
            constexpr bool kReadStrictVote = kEarlyStrictSync && decltype(strict_ca)::value;
            constexpr bool kPreloadFirstP = kReadStrictVote && (kDirectCaPipeline || kRegBHigh || T::kHeadSplitPreloadFirstP);
            if constexpr (kEarlyStrictSync) {
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
                if constexpr (kReadStrictVote) {
                    uint32_t vote;
                    uint2 votes;
                    constexpr bool kUseDirectVote = kDirectCaPipeline || T::kHeadSplitDirectStrictVote;
                    if constexpr (kUseDirectVote)
                        cutlass::arch::shared_load<4>(&vote, cute::cast_smem_ptr_to_uint(direct_strict_vote));
                    else
                        cutlass::arch::shared_load<8>(&votes, cute::cast_smem_ptr_to_uint(rebase_votes + 8 * wg));
                    if constexpr (kPreloadFirstP) p0 = read_matrix(p_base);
                    after_publish();
                    if constexpr (!kUseDirectVote) vote = votes.x | votes.y;
                    if (__builtin_expect(hs64_warp_uniform(vote) != 0u, false)) {
                        // Retire the speculative matrix load before rewriting the panel.
                        if constexpr (kPreloadFirstP)
                            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
                        on_rebase();
                        if constexpr (kPreloadFirstP) p0 = read_matrix(p_base);
                    }
                } else {
                    after_publish();
                }
                before_consume();
            }
            auto load_probabilities = [&] {
                if constexpr (first_panel && !kEarlyStrictSync) {
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
                    after_publish();
                }
                if constexpr (!kPreloadFirstP) p0 = read_matrix(p_base);
                p1 = read_matrix(p_base + 128);
                if constexpr (marked && !kWideRowCopy) {
                    p02 = read_matrix(p_base + 4);
                    p12 = read_matrix(p_base + 132);
                }
            };
            auto sync_marked_probabilities = [&] {
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
                if constexpr (kWideRowCopy) {
                    // Read the first probability slice while the rebase vote is in flight.
                    uint2 votes;
                    cutlass::arch::shared_load<8>(&votes, cute::cast_smem_ptr_to_uint(rebase_votes + 8 * wg));
                    load_probabilities();
                    after_publish();
                    if (__builtin_expect(hs64_warp_uniform(votes.x | votes.y) != 0, false)) {
                        // Retire every speculative reader before rewriting the P panel.
                        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
                        on_rebase();
                        load_probabilities();
                    }
                } else {
                    after_publish();
                    if (native_v4) {
                        // Both K64 panels use the same updated maximum.
                        on_rebase();
                        load_probabilities();
                        return;
                    }
                    load_probabilities();
                    // K0/K2 are the first columns of the two N32 score groups.
                    // In each M16 atom, lane 0 gets heads 0 and 8 at K%16==0
                    // in the low BF16 halves of the first two registers.
                    const uint32_t flags = p0.x | p0.y | p1.x | p1.y
                        | p02.x | p02.y | p12.x | p12.y;
                    const bool rebase = hs64_warp_uniform(flags & kPRebaseMarker) != 0;
                    if (__builtin_expect(rebase, false)) {
                        // Everyone reads both M16 groups. Retire those reads
                        // across the WG before either group can rewrite P.
                        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
                        on_rebase();
                        load_probabilities();
                    }
                }
            };
            if constexpr (marked && !kWideRowCopy) sync_marked_probabilities();
            constexpr bool kEarlyPvBLoad = kDirectCaPipeline || (T::kHeadSplitEarlyPvBLoadP && kStrictOnline);
            if constexpr (kEarlyPvBLoad && !first_panel) {
                static_assert(!marked);
                // A's WG publication also made B's probabilities visible.
                load_probabilities();
            }
            auto pv_tiles = [&](auto tile_count) {
                constexpr int kSlices = decltype(tile_count)::value;
                constexpr int kDepth = T::kHeadSplitSplitPvLoop
                    ? (kSlices == 1 ? 4 : T::kHeadSplitNarrowValueLead)
                    : (DeeperQkPipeline
                        ? (kStrictOnline && !kWideRowCopy ? T::kHeadSplitNarrowValueLead : 3)
                        : (kSlices == 1 ? 4 : (kDirectCaPipeline ? T::kHeadSplitDirectValueLead : 6)));
                uint4 values[kDepth];
                cute::for_each(cute::make_seq<kDepth>{}, [&](auto i) {
                    constexpr int fragment = decltype(i)::value;
                    if constexpr (fragment < decltype(prefix_count)::value)
                        values[fragment] = prefix[fragment];
                    else
                        values[fragment] = load_value(fragment);
                });
                if constexpr (marked && kWideRowCopy) sync_marked_probabilities();
                if constexpr (!marked && (!kEarlyPvBLoad || first_panel))
                    load_probabilities();

                if constexpr (DeeperQkPipeline && !T::kHeadSplitSplitPvLoop) {
                    // Use each value fragment for both head groups before refilling the ring.
                    cute::for_each(cute::make_seq<kSlices>{}, [&](auto kq) {
                        constexpr int k = decltype(kq)::value;
                        uint4 next_p0;
                        uint4 next_p1;
                        cute::for_each(cute::make_seq<4>{}, [&](auto ncol) {
                            constexpr int n = decltype(ncol)::value;
                            constexpr int fragment = 4 * k + n;
                            const auto &value = values[fragment % kDepth];
                            bf16_mma(acc[0][n], p0, value);
                            bf16_mma(acc[1][n], p1, value);
                            if constexpr (fragment + kDepth < kSlices * 4)
                                values[fragment % kDepth] = load_value(fragment + kDepth);
                            if constexpr (n == 0 && k + 1 < kSlices) {
                                if constexpr (marked && !kWideRowCopy && k + 1 == 2) {
                                    next_p0 = p02;
                                    next_p1 = p12;
                                } else {
                                    next_p0 = read_matrix(p_base + 2 * (k + 1));
                                    next_p1 = read_matrix(p_base + 128 + 2 * (k + 1));
                                }
                            }
                            if constexpr (n == 0 || n == 2)
                                stage_microchunk(cute::Int<2 * k + n / 2>{});
                        });
                        if constexpr (k + 1 < kSlices) {
                            p0 = next_p0;
                            p1 = next_p1;
                        }
                    });
                } else {
                    cute::for_each(cute::make_seq<kSlices>{}, [&](auto kq) {
                        constexpr int k = decltype(kq)::value;
                        cute::for_each(cute::make_seq<4>{}, [&](auto ncol) {
                            constexpr int n = decltype(ncol)::value;
                            constexpr int fragment = 4 * k + n;
                            bf16_mma(acc[0][n], p0, values[fragment % kDepth]);
                            if constexpr (n == 0) {
                                if constexpr (marked && !kWideRowCopy && k == 2)
                                    p1 = p12;
                                else if constexpr (k > 0)
                                    p1 = read_matrix(p_base + 128 + 2 * k);
                            }
                            // The callback writes the retired KV bank only.
                            if constexpr (n == 0 || n == 2) {
                                if constexpr (decltype(direct_refill)::value) {
                                    if constexpr (k > 0)
                                        stage_microchunk(cute::Int<(k == 1 ? 0 : 2 * k) + n / 2>{});
                                } else {
                                    stage_microchunk(cute::Int<2 * k + n / 2>{});
                                }
                            }
                        });

                        cute::for_each(cute::make_seq<4>{}, [&](auto ncol) {
                            constexpr int n = decltype(ncol)::value;
                            constexpr int fragment = 4 * k + n;
                            bf16_mma(acc[1][n], p1, values[fragment % kDepth]);
                            if constexpr (kDirectCaPipeline && !first_panel && k == 0 && n == 1)
                                finish_normalizer();
                            if constexpr (fragment >= 1 && fragment + kDepth - 1 < kSlices * 4)
                                values[(fragment - 1) % kDepth] = load_value(fragment + kDepth - 1);
                            if constexpr (n == 0 && k + 1 < kSlices) {
                                if constexpr (marked && !kWideRowCopy && k + 1 == 2)
                                    p0 = p02;
                                else
                                    p0 = read_matrix(p_base + 2 * (k + 1));
                            }
                            if constexpr (decltype(direct_refill)::value && k == 1 && (n == 0 || n == 2))
                                stage_microchunk(cute::Int<2 + n / 2>{});
                        });
                    });
                }
            };
            if constexpr (kPureSwa && !first_panel && !marked) {
                if (tail_tiles == 1) return pv_tiles(cute::Int<1>{});
                if (tail_tiles == 2) return pv_tiles(cute::Int<2>{});
                if (tail_tiles == 3) return pv_tiles(cute::Int<3>{});
            }
            pv_tiles(cute::Int<4>{});
        };

        const auto refine_pv = [&] {
            if constexpr (!T::kUseTopkLengths) return false;
            if constexpr (T::kHeadSplitFixedWidth)
                return max(main_length, 0) <= 2 && max(extra_length, 0) <= 2 &&
                    max(main_length, 0) + max(extra_length, 0) == 2;
            return main_length + extra_length == 2;
        };
        auto save_probability_residual = [&](float2 *residuals, const float (&score)[8]) {
            if (n_pair == 0 && (lane & 3) == 0) {
                const float2 exact = (max_so_far == -INFINITY || max_so_far == kInitialCenter)
                    ? make_float2(0.f, 0.f)
                    : make_float2(probability(score[0]), probability(score[1]));
                const auto rounded = FLASH_MLA_BF1622FLOAT2(FLASH_MLA_FLOAT22BF162_RN(exact));
                residuals[score_head - wg * 32] = {exact.x - rounded.x, exact.y - rounded.y};
            }
        };
        auto apply_probability_residual = [&](const auto &tile, const float2 *residuals) {
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            constexpr bool kWarpBlock32 = T::kHeadSplitWarpBlock32;
            const int column = (pv_warp / 2) * 128 + (pv_warp & 1) * (kWarpBlock32 ? 32 : 8)
                + (lane & 3) * 2;
            cute::for_each(cute::make_seq<4>{}, [&](auto column_id) {
                constexpr int n = decltype(column_id)::value;
                cute::for_each(cute::make_seq<2>{}, [&](auto side_id) {
                    constexpr int side = decltype(side_id)::value;
                    const int dim = column + n * (kWarpBlock32 ? 8 : 16) + side * 64;
                    const float2 first{float(tile(0, dim)), float(tile(0, dim + 1))};
                    const float2 second{float(tile(1, dim)), float(tile(1, dim + 1))};
                    cute::for_each(cute::make_seq<4>{}, [&](auto group_id) {
                        constexpr int group = decltype(group_id)::value;
                        constexpr int i = (group % 2) * 2 + side * 4;
                        const float2 low = residuals[group * 8 + lane / 4];
                        auto &out_x = acc[group / 2][n][i];
                        auto &out_y = acc[group / 2][n][i + 1];
                        out_x = fmaf(low.x, first.x, fmaf(low.y, second.x, out_x));
                        out_y = fmaf(low.x, first.y, fmaf(low.y, second.y, out_y));
                    });
                });
            });
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
        };

        // Compute the paired-bank offset for FP4 pass 0, word 0 once per lane.
        const auto fp4_dim = make_coord(32 * (tid & 1), (tid >> 1) & 1, (tid >> 2) & 3);
        const uint32_t fp4_lane_offset = PairedKvLayout{}(token, fp4_dim) * sizeof(Element);

        // FP8 CA uses the same physical bank and scale layout as a single SWA
        // tile. Its scale rows live below the still-live initial SWA scales.
        static_assert(kTile * kMainScaleRowBytes <= kMainHalfBytes);
        constexpr int kNextBScaleOffset = kTile * kMainScaleRowBytes;
        constexpr int kNextBLowOffset = 2 * kNextBScaleOffset;
        static_assert(kNextBLowOffset + kThreads * 32 <= kRawBytes);
        constexpr int kAlternateBScaleOffset = kNextBLowOffset + kThreads * 32;
        static_assert(kAlternateBScaleOffset + kNextBScaleOffset <= kRawBytes);
        auto* base_b_scales = raw + kNextBScaleOffset;
        auto* next_b_low = raw + kNextBLowOffset;
        constexpr std::integral_constant<Fp8CopyPart, Fp8CopyPart::All> copy_all{};
        constexpr std::integral_constant<Fp8CopyPart, Fp8CopyPart::LowToScratch> copy_low{};
        constexpr std::integral_constant<Fp8CopyPart, Fp8CopyPart::High> copy_high{};
        constexpr std::integral_constant<Fp8CopyPart, Fp8CopyPart::HighToScratch> copy_high_scratch{};
        auto *retired_scores = reinterpret_cast<uint8_t *>(wksp_buf + kExchangeOffset);
        constexpr std::integral_constant<Fp8CopyPart, Fp8CopyPart::FirstCaLow> copy_first_ca_low{};
        constexpr std::integral_constant<Fp8CopyPart, Fp8CopyPart::FutureBoth> copy_future{};
        auto stage_ca_fp8 = [&](const PairedKvBank &dst, int tile, auto copy_part, const uint2 *cached_rows = nullptr) {
            constexpr auto part = decltype(copy_part)::value;
            uint2 rows;
            const auto *tile_rows = kv_rows + tile * kTile;
            if constexpr (kWarpRowCopy && part == Fp8CopyPart::All) {
                constexpr int kRowBytes = kWideRowCopy ? 528 : kCaRowUnit;
                // Keep each payload copy within one CA row. Both half-warps
                // still own the same tokens when they expand the staged data.
                const int warp_lane = tid & 31;
                const int token_base = hs64_warp_uniform(tid / 32) * 2;
                uint4 row_pair;
                cutlass::arch::shared_load<16>(&row_pair,
                    cute::cast_smem_ptr_to_uint(tile_rows + 2 * token_base));
                const uint32_t rows_by_pass[4] = {row_pair.x, row_pair.z, row_pair.y, row_pair.w};
                const int vec = warp_lane & 15;
                const auto dim = make_coord(16 * (vec & 3), (vec >> 2) & 1, vec >> 3);
                const auto *base = reinterpret_cast<const uint8_t *>(p.extra_k_ptr);
                #pragma unroll
                for (int row_id = 0; row_id < 4; ++row_id) {
                    const int token = token_base + (row_id & 1);
                    const int pass = row_id / 2;
                    const uint32_t row = hs64_warp_uniform(rows_by_pass[row_id]);
                    const bool valid = row != kInvalidRow;
                    const auto *data = base + uint64_t(valid ? row : 0) * kRowBytes;
                    const auto layout_token = make_coord(token & 15, token / 16, _0{});
                    const uint32_t offset = PairedKvLayout{}(layout_token, dim) + pass * kTile * 64
                        + (warp_lane / 16) * kTile * kHeadDim / 2;
                    copy_kv_vector<kCacheCa ? 7 : 3, kCaRowUnit>(kv_data(dst) + offset, data + warp_lane * 16, valid);
                }
                if (!PreloadCaScales && warp_lane < 4) {
                    const int token = token_base + (warp_lane & 1);
                    const int pass = warp_lane / 2;
                    const uint32_t row = tile_rows[2 * token + pass];
                    const bool valid = row != kInvalidRow;
                    const auto *data = base + uint64_t(valid ? row : 0) * kRowBytes + kHeadDim;
                    copy_kv_vector<1, kCaRowUnit>(
                        raw + (token + pass * (kTile / 2)) * kMainScaleRowBytes, data, valid);
                }
                FLASH_MLA_PIPE_COMMIT();
                return;
            }
            if (cached_rows) rows = *cached_rows;
            else cutlass::arch::shared_load<8>(&rows,
                cute::cast_smem_ptr_to_uint(tile_rows + 2 * (tid >> 4)));
            stage_main<kCaRowUnit, true, kWideCa, T::kHeadSplitStreamCa, part,
                       T::kHeadSplitTightPitch, PreloadCaScales, kCaPol>(
                p, dst, (part == Fp8CopyPart::All || part == Fp8CopyPart::FirstCaLow ||
                         part == Fp8CopyPart::FutureBoth) ? raw : base_b_scales,
                rows, tid, swa_lane_offset, (part == Fp8CopyPart::HighToScratch ||
                    part == Fp8CopyPart::FirstCaLow) ? retired_scores : next_b_low,
                (kMain256 && tile < kMainTiles) || (native_main_tail && tile < 4), native_v4);
        };
        auto expand_ca_fp8 = [&](const PairedKvBank &dst, auto chunk, auto previous_low) {
            constexpr int c = decltype(chunk)::value;
            if constexpr (c == 0) {
                // In the lookahead schedule, B-low belongs to a later copy group.
                FLASH_MLA_PIPE_WAIT_PRIOR(kFp8CaLookahead ? 1 : 0);
                __syncwarp();
            }
            if constexpr (c % 2 == 0 && (!decltype(previous_low)::value || c >= 4))
                expand_main<(c >= 4), (c / 2) % 2, T>(dst, raw, tid, swa_lane_offset, nullptr, native_v4);
        };

        // The next CA tile remains packed in registers until its retired bank is available.
        PackedFp4Row direct_ca_rows[2];
        PackedFp8Half direct_fp8_low[2];
        PackedFp8Half direct_fp8_high[2];
        uint32_t direct_ca_live_tiles = 0;
        auto summarize_direct_ca_tiles = [&] {
            bool complete = false;
            if (lane < kTiles - 2) {
                const int tile = lane + 2;
                const int first_mask = 2 * tile - (tile & 1);
                complete = (valid_masks[first_mask] & valid_masks[first_mask + 2]) == full;
            }
            direct_ca_live_tiles = hs64_warp_uniform(__ballot_sync(full, complete));
        };
        auto direct_ca_tile_is_full = [&](int tile) {
            return ((direct_ca_live_tiles >> (tile - 2)) & 1u) != 0;
        };
        auto gather_direct_pair = [&](int tile, auto &dst, auto high_half) {
            const int ca_tile = tile - 2;
            const auto *row_pair = direct_ca_addrs + ca_tile * kTile + 2 * (tid >> 4);
            const uint32_t address = cute::cast_smem_ptr_to_uint(row_pair);
            uint64_t a, b;
            asm volatile("ppu.ld.shared.v2.u64 {%0,%1}, [%2];"
                : "=l"(a), "=l"(b) : "r"(address) : "memory");
            const int column_lane = tid & 15;
            auto load_pair = [&](auto full_tile) {
                constexpr bool complete = decltype(full_tile)::value;
                if constexpr (std::is_same_v<std::decay_t<decltype(dst[0])>, PackedFp4Row>) {
                    dst[0] = load_direct_ca_fp4_row<complete>(a, column_lane);
                    dst[1] = load_direct_ca_fp4_row<complete>(b, column_lane);
                } else {
                    constexpr bool high = decltype(high_half)::value;
                    dst[0] = load_direct_ca_fp8_half<complete, high>(a, column_lane);
                    dst[1] = load_direct_ca_fp8_half<complete, high>(b, column_lane);
                }
            };
            if (direct_ca_tile_is_full(tile)) load_pair(std::true_type{});
            else load_pair(std::false_type{});
        };
        auto gather_direct_ca_tile = [&](int tile) {
            gather_direct_pair(tile, direct_ca_rows, std::false_type{});
        };
        auto gather_direct_ca_fp8 = [&](int tile, auto high_half, PackedFp8Half (&dst)[2]) {
            gather_direct_pair(tile, dst, high_half);
        };
        auto unpack_direct_ca_row = [](const PackedFp4Row &packed) {
            return Fp4Row{packed.payload, unpack_extra_scales(packed.scale_codes)};
        };
        auto process_pair_banks = [&](int first, int bank_a, int bank_b, int bank_c,
                                      auto produce_next, auto first_pair,
                                      auto last_tile, auto correct_probability) {
            constexpr bool has_next = decltype(produce_next)::value;
            constexpr bool prefetch_next = has_next && !kVariableTopk;
            constexpr bool swa = decltype(first_pair)::value;
            constexpr bool tail16 = kSwaTail16 && std::is_same_v<decltype(last_tile), cute::Int<3>>;
            static_assert(!tail16 || (swa && !has_next && kInterleaveSwaCopies && !kStrictOnline));
            auto *direct_strict_vote = swa ? nullptr : direct_strict_votes + first - 2 + wg;
            constexpr bool kStrictResidual =
                kStrictOnline && T::kUseTopkLengths && !T::kHeadSplitSwa256 && !kPureSwa;
            const bool save_residual = kStrictResidual && (swa || first == kMainTiles) && refine_pv();
            // In a short 256-slot window, the first CA pair may also be the
            // last. Its residuals must survive the concurrent head_inv stores.
            auto *early_residuals = (kMain256
                ? reinterpret_cast<float2 *>(wksp_buf + kResidualOffset)
                : reinterpret_cast<float2 *>(group_peaks)) + wg * 32;
            constexpr bool early_fp4_refill = !kDirectCaPipeline && kDirectFirstCaB && !T::kPackedOffsets &&
                kExtraFP4 && prefetch_next && !swa;
            constexpr bool stage_b_high_early = ((kWideRowCopy && !swa) || kRegBHigh) && prefetch_next;
            constexpr bool use_reg_b_high = kRegBHigh && prefetch_next;
            const int tail_tiles_b = kPureSwa && swa ? swa_b_tiles : 0;
            constexpr bool use_retired_raw = !swa && (!has_next || kDirectCaPipeline);
            // Direct CA keeps packed payloads in registers, leaving retired raw
            // staging available for A's D scores and both P panels independent.
            const uint32_t first_score_exchange = use_retired_raw ? retired_raw : first_exchange;
            auto tile_a = k_bank(bank_a);
            auto tile_b = k_bank(bank_b);
            auto next_tile_a = k_bank(bank_c);
            auto* next_b_scales = base_b_scales;
            if constexpr (PreloadCaScales) {
                // The previous PV(B) can still be reading its scales.
                if (first & 2) next_b_scales = raw + kAlternateBScaleOffset;
                if constexpr (prefetch_next && (!kPublishInPvTail || !kPipeExpand || (swa && !kSlimPre))) {
                    publish_ca_scales(first, raw, next_b_scales);
                }
            }
            // One warp per extra row. The paired row table interleaves rows
            // 0..31 with 32..63. Invalid rows must also produce zero V.
            uint4 tail_payload{};
            uint8_t tail_scale = 0;
            if constexpr (tail16) {
                const uint32_t row = kv_rows[2 * kTile + 2 * warp];
                if (row != kInvalidRow) {
                    const auto *src = reinterpret_cast<const uint8_t *>(p.extra_k_ptr) + uint64_t(row) * kCaRowUnit;
                    tail_payload = __ldg(reinterpret_cast<const uint4 *>(src) + lane);
                    tail_scale = __ldg(src + kHeadDim + lane / 2);
                }
            }
            // When the previous PV tail publishes KV, no pair-entry
            // rendezvous is needed after the initial SWA pair.
            if constexpr ((!kPublishInPvTail && !kDirectCaPipeline) || swa) {
                if constexpr (kInterleaveSwaCopies && swa) {
                    // Publish A and retire the Q reads before starting in-place CA0 copies.
                    // B's copy groups are consumed by their producing warps during QK(A).
                    __ppu_barrier_sync(0, kThreads, 1u);
                } else if constexpr (kUseScopedPublication) {
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
                } else {
                    __syncthreads();
                }
            }
            uint2 next_b_rows;
            auto stage_next_b_low = [&] {
                if constexpr (stage_b_high_early) {
                    if constexpr (swa || !kPipeExpand) {
                        cutlass::arch::shared_load<8>(&next_b_rows,
                            cute::cast_smem_ptr_to_uint(kv_rows + (first + 3) * kTile + 2 * (tid >> 4)));
                    }
                    stage_ca_fp8(tile_a, first + 3, copy_low, &next_b_rows);
                } else {
                    stage_ca_fp8(tile_a, first + 3, copy_low);
                }
            };
            uint4 reg_b_high[2];
            uint4 pipe_buf;
            TileScale<T::kSupportsPlain> next_a_sc[4];
            TileScale<T::kSupportsPlain> next_b_sc[4];
            if constexpr (kWideRowCopy && swa && prefetch_next) {
                // Use the idle score exchange while the remaining Q fragments are live.
                stage_ca_fp8(next_tile_a, first + 2, copy_first_ca_low);
            }
            if constexpr ((kPureSwa || (kWideRowCopy && !kSlimPre) ||
                           (kSwaTail16 && !has_next && !tail16)) && swa) {
                // The pair-entry barrier also publishes the rotated Q tail.
                #pragma unroll
                for (int j = 8; j < 16; ++j) q_cache[j] = load_q_fragment(j);
            }
            auto *first_ca_raw = reinterpret_cast<uint8_t *>(kv_data(next_tile_a));
            constexpr int kFirstCaScales = kRawFp4PayloadBytes + kRawFp4ScaleBytes;
            static_assert(kFirstCaScales + kRawFp4ScaleBytes <= kRawBytes);
            auto *first_ca_scales = raw + kFirstCaScales;
            if constexpr (prefetch_next) {
                if constexpr (!kExtraFP4 && !kDirectCaPipeline) {
                    if constexpr (kWideRowCopy) {
                        if constexpr (!swa) stage_ca_fp8(next_tile_a, first + 2, copy_high);
                    } else {
                        stage_ca_fp8(next_tile_a, first + 2, copy_all);
                    }
                    if constexpr (kPipeExpand && !swa) {
                        cutlass::arch::shared_load<8>(&next_b_rows,
                            cute::cast_smem_ptr_to_uint(kv_rows + (first + 3) * kTile + 2 * (tid >> 4)));
                    }
                    if constexpr (kFp8CaLookahead && !swa && !PreloadCaScales &&
                                  !DeeperQkPipeline && !kWideRowCopy) {
                        if constexpr (kPipeExpand) stage_ca_fp8(tile_a, first + 3, copy_low, &next_b_rows);
                        else stage_ca_fp8(tile_a, first + 3, copy_low);
                    }
                } else if constexpr (kExtraFP4 && swa && !kDirectCaPipeline) {
                    // The original Q readers have retired. Each lane stages FP4
                    // in the first vector it will overwrite during BF16 expansion.
                    stage_extra<kCaRowUnit, true>(p, first_ca_raw, kv_rows + 2 * kTile, tid,
                                                 fp4_lane_offset, first_ca_scales);
                }
            }
            float scores[2][8];
            float tail_scores[4];
            // After expanding B, reuse its scratch for the tail D exchange
            // and a disjoint P panel in the normal swizzled layout.
            static_assert(2 * kScorePlaneBytes + kRows * kTile * sizeof(Element) <= kRawBytes);
            auto tail_panel = cute::make_tensor(cute::make_smem_ptr(
                reinterpret_cast<Element *>(raw + 2 * kScorePlaneBytes)), typename T::SmemLayoutP0{});
            auto panel_a = sP(false);
            auto panel_b = sP(true);
            float fixed_pair_sum = 0.f;
            Fp4Row next_a_low;
            Fp4Row next_a_high;
            PackedFp4Row first_ca_b[2];
            PackedSwaRow swa_b_row;
            // QK A occupies the two retired P panels; each M16 group only
            // reuses its own rows after the 128-thread softmax rendezvous.
            // Issue independent current-tile MMAs before waiting for next A's raw payload.
            warpgroup_cooperative_qkt_gemm(tile_a, scores[0], std::true_type{},
                           std::bool_constant<prefetch_next && !swa>{},
                           std::bool_constant<kDirectCaPipeline && swa>{}, first_score_exchange, [] {}, [&](auto chunk) {
                constexpr int c = decltype(chunk)::value;
                if constexpr (kDirectCaPipeline && !swa && prefetch_next && c == 0) {
                    // Publish B from the previous PV(B) and retire readers of the third bank.
                    __ppu_barrier_sync(0, kThreads, 1u);
                }
                if constexpr (kDirectCaPipeline && swa) {
                    constexpr int step = c;
                    if (!split_ca_start) {
                        if constexpr (!(SplitKv && TailWaveOnly) && step <= 12 && step % 4 == 0) {
                            constexpr int fragment = 8 + step / 2;
                            q_cache[fragment] = load_q_fragment(fragment);
                            q_cache[fragment + 1] = load_q_fragment(fragment + 1);
                        }
                        if constexpr (step == 2) {
                            FLASH_MLA_PIPE_WAIT_PRIOR(0);
                            __syncwarp();
                        }
                        if constexpr (step == 2 || step == 10 || step == 16 || step == 24) {
                            constexpr bool high = step < 16;
                            constexpr int pass = (step == 2 || step == 16) ? 0 : 1;
                            swa_b_row = load_swa_row<high, pass>(tile_b, main_scales_b, tid, swa_lane_offset);
                            expand_swa_fragment<false>(tile_b, swa_b_row);
                        }
                        if constexpr (step == 4 || step == 14 || step == 20 || step == 28)
                            expand_swa_fragment<true>(tile_b, swa_b_row);
                        if constexpr (prefetch_next && step == 6) summarize_direct_ca_tiles();
                    }
                    if constexpr (prefetch_next && step == 12) {
                        if constexpr (kExtraFP4) gather_direct_ca_tile(first + 2);
                        else gather_direct_ca_fp8(first + 2, std::false_type{}, direct_fp8_low);
                    }
                } else if constexpr (kInterleaveSwaCopies && swa) {
                    if constexpr (kSlimPre && kWideRowCopy && c < 4) {
                        q_cache[8 + 2 * c] = load_q_fragment(8 + 2 * c);
                        q_cache[9 + 2 * c] = load_q_fragment(9 + 2 * c);
                    }
                    if constexpr (kPipeExpand) {
                        if (!skip_swa_b) {
                            if constexpr (c == 0) {
                                FLASH_MLA_PIPE_WAIT_PRIOR(prefetch_next ? 1 : 0);
                                __syncwarp();
                                preload_tile_scales(main_scales_b, tid, next_b_sc);
                            }
                            fp8_pipe_step<c, 2, 4>(tile_b, tid, swa_lane_offset, pipe_buf, next_b_sc);
                        }
                    } else if constexpr (c == 0 || c == 2 || c == 4 || c == 6) {
                        if (!skip_swa_b && !reuse_main) {
                            if constexpr (c == 0) {
                                // Ordinary FP8 CA0, if present, is the sole newer copy group.
                                FLASH_MLA_PIPE_WAIT_PRIOR(prefetch_next ? 1 : 0);
                                __syncwarp();
                            }
                            constexpr bool high = c < 4;
                            constexpr int pass = (c / 2) % 2;
                            const bool tile_active = pass == 0 ? (swa_b_tiles >= 2 || tid < 256)
                                : (swa_b_tiles == 4 || (swa_b_tiles == 3 && tid < 256));
                            if (tile_active) expand_main<high, pass, T>(tile_b, main_scales_b, tid, swa_lane_offset, nullptr, native_v4);
                        }
                    }
                } else if constexpr (swa && (c == 0 || c == 4)) {
                    const bool tile_active = c == 0 ? (swa_b_tiles >= 2 || tid < 256)
                        : (swa_b_tiles == 4 || (swa_b_tiles == 3 && tid < 256));
                    if constexpr (!kPureSwa) {
                        if (!skip_swa_b && tile_active)
                            expand_main<true, c / 4, T>(tile_b, main_scales_b, tid, swa_lane_offset, nullptr, native_v4);
                    }
                    if constexpr (kExtraFP4 && prefetch_next && c == 4 && !kDirectFirstCaB) {
                        __syncwarp();
                        stage_extra<kCaRowUnit>(p, raw, kv_rows + 3 * kTile, tid);
                    }
                } else if constexpr ((PreloadCaScales || DeeperQkPipeline || kWideRowCopy) && prefetch_next && !swa) {
                    if constexpr (kWideRowCopy && T::kHeadSplitPipeWideQka && kPipeExpand) {
                        if constexpr (c == 0) {
                            FLASH_MLA_PIPE_WAIT_PRIOR(1);
                            __syncwarp();
                            preload_tile_scales(raw, tid, next_a_sc);
                        }
                        fp8_pipe_step<c, 0, 2>(next_tile_a, tid, swa_lane_offset, pipe_buf, next_a_sc, next_b_low);
                    } else if constexpr (kWideRowCopy && c < 2) {
                        if constexpr (c == 0) {
                            FLASH_MLA_PIPE_WAIT_PRIOR(1);
                            __syncwarp();
                        }
                        expand_main<false, c, T, true>(next_tile_a, raw, tid, swa_lane_offset, next_b_low);
                    }
                    // Let QK(A) run while the first CA copy group is in flight.
                    if constexpr (c == (PreloadCaScales && !kWideRowCopy ? 0 : 2)) {
                        if constexpr (kWideRowCopy) __syncwarp();
                        stage_next_b_low();
                    }
                } else if constexpr (kDirectCaPipeline && !kExtraFP4 && prefetch_next && !swa) {
                    if constexpr (c == 0)
                        gather_direct_ca_fp8(first + 2, std::true_type{}, direct_fp8_high);
                    expand_direct_ca_fp8_frag<false, c / 2, (c & 1) != 0>(
                        next_tile_a, direct_fp8_low[c / 2], swa_lane_offset);
                } else if constexpr (kExtraFP4 && prefetch_next && !swa) {
                    if constexpr (c == 0) {
                        if constexpr (kDirectCaPipeline)
                            next_a_low = unpack_direct_ca_row(direct_ca_rows[0]);
                        else
                            next_a_low = load_extra_row<0>(raw, tid);
                    }
                    expand_extra_word<0, c>(next_tile_a, next_a_low, fp4_lane_offset);
                    if constexpr (early_fp4_refill && c == 3) {
                        // The current raw tile has been captured before this warp reuses it.
                        next_a_high = load_extra_row<1>(raw, tid);
                        __syncwarp();
                        stage_extra<kCaRowUnit>(p, raw, kv_rows + (first + 3) * kTile, tid);
                    }
                }
            }, false);
            if constexpr (tail16) {
                // Q is retired. Publish its replacement with B below.
                const uint32_t offset = PairedKvLayout{}(warp, lane * 16);
                const SwaStorePair dst{kv_data(next_tile_a), offset};
                hs64_store_v41_fp8_from_stage<T, true, Hs64Fp8Scale::PackedBF16>(
                    dst, 0, 0, 0, tail_payload, tail_scale, true);
            }
            if constexpr (kDirectCaPipeline && (swa || !has_next))
                __ppu_barrier_sync(0, kThreads, 1u);
            if constexpr (swa && !kDirectCaPipeline) {
                if constexpr (PreloadCaScales && kSlimPre && prefetch_next) {
                    publish_ca_scales(first, raw, next_b_scales);
                }
                // Publish every B producer before QK(B) or consuming A's D exchange.
                if constexpr (kInterleaveSwaCopies) {
                    if (!skip_swa_b) __ppu_barrier_sync(0, kThreads, 1u);
                } else if constexpr (kUseScopedPublication)
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
                else if constexpr (!kPureSwa)
                    __syncthreads();
                if constexpr (kFp8CaLookahead && prefetch_next) {
                    // All Q fragments are resident in registers now.
                    if constexpr (kWideRowCopy) stage_ca_fp8(next_tile_a, first + 2, copy_high);
                    stage_next_b_low();
                }
            }
            uint4 prefix_a[kDirectCaPipeline ? 6 : 3], prefix_b[3];
            constexpr bool kPrefetchPV = (kWideRowCopy || kRegBHigh) && !swa;
            // Keep one V fragment in flight during Narrow's strict CA vote.
            constexpr int kPrefixA = kDirectCaPipeline ? ((kStrictOnline && !swa) ? T::kHeadSplitDirectCaValueLead : T::kHeadSplitDirectValueLead)
                : (T::kHeadSplitCustomPrefixA > 0 && !swa ? T::kHeadSplitCustomPrefixA : (kPrefetchPV ? ((kStrictOnline && !kWideRowCopy) ? 1 : 3) : 0));
            auto prime_pv_a = [&] {
                const auto load = pv_loader(tile_a);
                #pragma unroll
                for (int i = 0; i < kPrefixA; ++i) prefix_a[i] = load(i);
            };
            uint2 masks;
            // The V4 extra directory rounds up to pairs of K64 panels.
            // Reuse the single-panel path when the final B has no keys.
            const bool empty_ca_b = !swa && !has_next && native_v4 &&
                static_cast<unsigned>(extra_length - 1) < kTile;
            if (skip_swa_b || empty_ca_b) {
                masks = make_uint2(valid_masks[2 * first + 2 * n_pair], 0u);
                if constexpr (kPureSwa || (kNativeCapable && !swa && !has_next))
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(d_barrier, 64);
                merge_scores(scores[0], std::true_type{}, first_score_exchange);
                cute::for_each(cute::make_seq<8>{}, [&](auto i) { scores[1][i] = -INFINITY; });
            } else {
                warpgroup_cooperative_qkt_gemm(tile_b, scores[1], std::false_type{}, std::false_type{},
                        std::false_type{}, first_score_exchange, [&] {
                    if constexpr (!kDirectCaPipeline || swa) {
                        const auto *pair_masks = valid_masks + 2 * first + 2 * n_pair;
                        cutlass::arch::shared_load<8>(&masks, cute::cast_smem_ptr_to_uint(pair_masks));
                        if constexpr (kPipeExpand && PreloadCaScales && prefetch_next) {
                            preload_tile_scales(raw, tid, next_a_sc);
                        }
                    }
                    // The SWA pair-entry exchange is ready. Start the independent
                    // B key reads before consuming its peer score fragments.
                    if constexpr (swa || kDirectCaPipeline) {
                        if constexpr ((kPureSwa && !kInterleaveSwaCopies) ||
                                      (kDirectCaPipeline && !swa && has_next))
                            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(d_barrier, 64);
                        merge_scores(scores[0], std::true_type{}, first_score_exchange);
                        if constexpr (kDirectCaPipeline && !swa) {
                            if (!direct_ca_tile_is_full(first))
                                mask_fixed_scores(valid_masks[2 * first + 2 * n_pair], scores[0]);
                        }
                    }
                }, [&](auto chunk) {
                    constexpr int c = decltype(chunk)::value;
                    if constexpr (kDirectCaPipeline && !swa && (c & 1)) {
                        pack_fixed_probability_pair(panel_a, scores[0], c / 2, fixed_pair_sum);
                    }
                    if constexpr (!kExtraFP4 && prefetch_next) {
                        if constexpr (kDirectCaPipeline && swa) {
                            if constexpr (c == 0)
                                gather_direct_ca_fp8(2, std::true_type{}, direct_fp8_high);
                            if constexpr (c == 4)
                                gather_direct_ca_fp8(first + 3, std::false_type{}, direct_fp8_low);
                            if constexpr (c < 4)
                                expand_direct_ca_fp8_frag<false, c / 2, (c & 1) != 0>(
                                    next_tile_a, direct_fp8_low[c / 2], swa_lane_offset);
                            else
                                expand_direct_ca_fp8_frag<true, (c - 4) / 2, (c & 1) != 0>(
                                    next_tile_a, direct_fp8_high[(c - 4) / 2], swa_lane_offset);
                        } else if constexpr (kDirectCaPipeline && !swa) {
                            if constexpr (c == 0)
                                gather_direct_ca_fp8(first + 3, std::false_type{}, direct_fp8_low);
                            if constexpr (c % 2 == 0) {
                                constexpr int idx = c / 2;
                                expand_direct_ca_fp8_frag<true, idx / 2, (idx & 1) != 0>(
                                    next_tile_a, direct_fp8_high[idx / 2], swa_lane_offset);
                            }
                        } else if constexpr (kWideRowCopy && swa) {
                            if constexpr (kPipeExpand) {
                                if constexpr (c == 0) {
                                    FLASH_MLA_PIPE_WAIT_PRIOR(2);
                                    __syncwarp();
                                    preload_tile_scales(raw, tid, next_a_sc);
                                }
                                fp8_pipe_step<c, 0, 2>(next_tile_a, tid, swa_lane_offset, pipe_buf,
                                                       next_a_sc, retired_scores, true);
                                constexpr int high_start = T::kHeadSplitWideQkbShift > 0 ? 5 : 4;
                                if constexpr (c == high_start) {
                                    FLASH_MLA_PIPE_WAIT_PRIOR(1);
                                    __syncwarp();
                                }
                                fp8_pipe_step<c - high_start, 2, 2>(next_tile_a, tid, swa_lane_offset, pipe_buf, next_a_sc);
                            } else {
                                if constexpr (c == 0) {
                                    FLASH_MLA_PIPE_WAIT_PRIOR(2);
                                    __syncwarp();
                                }
                                if constexpr (c == 0 || c == 2)
                                    expand_main<false, c / 2, T, true, true>(next_tile_a, raw, tid,
                                        swa_lane_offset, retired_scores);
                                if constexpr (c == 5) {
                                    FLASH_MLA_PIPE_WAIT_PRIOR(1);
                                    __syncwarp();
                                }
                                if constexpr (c == 5 || c == 7)
                                    expand_main<true, (c == 7 ? 1 : 0), T>(next_tile_a, raw, tid, swa_lane_offset, nullptr, native_v4);
                            }
                        } else if constexpr ((kPipeExpand || kSwaTail16) && !kWideRowCopy) {
                            // Pipeline the first extra tile while QK consumes the second SWA tile.
                            constexpr int kS = T::kHeadSplitQkbShift;
                            if constexpr (c == kS) {
                                FLASH_MLA_PIPE_WAIT_PRIOR(1);
                                __syncwarp();
                                if constexpr (!PreloadCaScales) preload_tile_scales(raw, tid, next_a_sc);
                            }
                            fp8_pipe_step<c - kS, 0, 4>(next_tile_a, tid, swa_lane_offset, pipe_buf, next_a_sc);
                        } else if constexpr (kPipeExpand && kWideRowCopy && !swa) {
                            constexpr int kWS = T::kHeadSplitWideQkbShift;
                            if constexpr (c == kWS) {
                                FLASH_MLA_PIPE_WAIT_PRIOR(1);
                                __syncwarp();
                                if constexpr (!T::kHeadSplitPipeWideQka) preload_tile_scales(raw, tid, next_a_sc);
                            }
                            fp8_pipe_step<c - kWS, 2, 2>(next_tile_a, tid, swa_lane_offset, pipe_buf, next_a_sc);
                        } else {
                            expand_ca_fp8(next_tile_a, chunk, std::bool_constant<kWideRowCopy && !swa>{});
                        }
                    } else if constexpr (swa && prefetch_next) {
                        if constexpr (c == 0) {
                            if constexpr (kDirectCaPipeline) {
                                next_a_low = unpack_direct_ca_row(direct_ca_rows[0]);
                            } else {
                                // The direct B path leaves only A's async copy in flight.
                                next_a_low = load_extra_row<0, true, !kDirectFirstCaB>(
                                    first_ca_raw, tid, fp4_lane_offset, first_ca_scales);
                            }
                        }
                        if constexpr (c == 4) {
                            if constexpr (kDirectCaPipeline) {
                                next_a_high = unpack_direct_ca_row(direct_ca_rows[1]);
                                gather_direct_ca_tile(first + 3);
                            } else {
                                next_a_high = load_extra_row<1, true>(first_ca_raw, tid, fp4_lane_offset, first_ca_scales);
                            }
                        }
                        if constexpr (!kDirectCaPipeline && kDirectFirstCaB && (c == 2 || c == 6)) {
                            first_ca_b[c / 4] = gather_extra_row<c / 4, kCaRowUnit>(
                                reinterpret_cast<const uint8_t *>(p.extra_k_ptr),
                                kv_rows + 3 * kTile, tid);
                        }
                        if constexpr (c < 4)
                            expand_extra_word<0, c>(next_tile_a, next_a_low, fp4_lane_offset);
                        else
                            expand_extra_word<1, c - 4>(next_tile_a, next_a_high, fp4_lane_offset);
                    } else if constexpr (prefetch_next && (c % 2 == 0)) {
                        if constexpr (c == 0) {
                            if constexpr (kDirectCaPipeline) {
                                next_a_high = unpack_direct_ca_row(direct_ca_rows[1]);
                                gather_direct_ca_tile(first + 3);
                            } else if constexpr (!early_fp4_refill) {
                                next_a_high = load_extra_row<1>(raw, tid);
                                __syncwarp();
                                stage_extra<kCaRowUnit>(p, raw, kv_rows + (first + 3) * kTile, tid);
                            }
                        }
                        expand_extra_word<1, c / 2>(next_tile_a, next_a_high, fp4_lane_offset);
                    }
                    if constexpr (use_reg_b_high && c == T::kHeadSplitRegIssueC) {
                        load_reg_fp8_half_cs<kCaRowUnit, kWideCa, T::kHeadSplitTightPitch, true, T::kHeadSplitRegBHighCg>(p, next_b_rows, tid, reg_b_high);
                    }
                    if constexpr (!kDirectCaPipeline && kPrefixA > 0 && c == 7) prime_pv_a();
                }, tail_tiles_b);
                if constexpr (tail16) {
                    if (n_pair == 0)
                        warpgroup_cooperative_qkt_gemm(next_tile_a, tail_scores, std::false_type{},
                            std::false_type{}, std::false_type{}, retired_raw, [] {}, [](auto) {}, 1);
                }
                // The CA pair writes to two disjoint buffers, both published here.
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(d_barrier, 64);
                if constexpr (!swa && !kDirectCaPipeline)
                    merge_scores(scores[0], std::true_type{}, first_score_exchange);
                merge_scores(scores[1], std::false_type{}, first_score_exchange);
            }

            if constexpr (kDirectCaPipeline && !swa) {
                if (!direct_ca_tile_is_full(first + 1))
                    mask_fixed_scores(valid_masks[2 * first + 2 * n_pair + 1], scores[1]);
                prime_pv_a();
            } else {
                mask_scores(masks, scores);
            }
            // All row offsets are retired at the last pair. Keep these
            // denominators separate from the live online-max exchange.
            auto *final_peer_sums = reinterpret_cast<float *>(wksp_buf + kRowAddressOffset);
            auto finish_sum = [&](float value) {
                if constexpr (!has_next) {
                    value += __shfl_xor_sync(full, value, 1);
                    value += __shfl_xor_sync(full, value, 2);
                    if constexpr (kDirectCaPipeline) {
                        const uint32_t write_tid = read_thread_index_late();
                        if (n_pair == 1 && (write_tid & 3) == 0)
                            final_peer_sums[head_from_thread_index(write_tid)] = value;
                    } else if (n_pair == 1 && (lane & 3) == 0) {
                        final_peer_sums[score_head] = value;
                    }
                }
                return value;
            };
            auto pack_fixed_panels = [&](float &total, auto include_a) {
                if constexpr (decltype(include_a)::value) {
                    cute::for_each(cute::make_seq<4>{}, [&](auto index) {
                        pack_fixed_probability_pair(panel_a, scores[0], decltype(index)::value, total);
                    });
                }
                cute::for_each(cute::make_seq<4>{}, [&](auto index) {
                    pack_fixed_probability_pair(panel_b, scores[1], decltype(index)::value, total);
                });
            };
            const float old_sum = sum;
            if constexpr (kStrictOnline) {
                if constexpr (swa) {
                    const float peak = pair_maximum(scores);
                    max_so_far = peak > kInitialCenter ? peak + kActiveHeadroom : kInitialCenter;
                    pack_fixed_panels(fixed_pair_sum, std::true_type{});
                    sum = finish_sum(fixed_pair_sum);
                } else {
                    if constexpr (!use_retired_raw) {
                        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(12 + 2 * wg + m, 128);
                    }
                    pack_fixed_panels(fixed_pair_sum, std::bool_constant<!kDirectCaPipeline>{});
                    sum = finish_sum(__fadd_rn(sum, fixed_pair_sum));
                    // Positive FP32 sums bound every summand, and BF16 rounds 1 exactly.
                    // Check for a possible overshoot with the sum we already computed.
                    if constexpr (kDirectCaPipeline || T::kHeadSplitDirectStrictVote) {
                        if (__builtin_expect(__float_as_uint(fixed_pair_sum) > 0x3f800000u, false))
                            atomicOr(direct_strict_vote, 1u);
                    } else {
                        const bool warp_exceed = __any_sync(full, __float_as_uint(fixed_pair_sum) > 0x3f800000u);
                        if (lane == 0) rebase_votes[warp] = warp_exceed ? 1 : 0;
                    }
                }
            } else if constexpr (swa) {
                float tail_max = -INFINITY;
                if constexpr (tail16) {
                    if (n_pair == 0) {
                        merge_scores(tail_scores, std::false_type{}, retired_raw);
                        const uint32_t active = valid_masks[2 * kTile / 32] >> token0;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t bit = 1u << ((i / 2) * 8 + (i & 1));
                            if (!scale_after_max) tail_scores[i] *= softmax_scale;
                            if (!(active & bit)) tail_scores[i] = -INFINITY;
                            tail_max = fmaxf(tail_max, tail_scores[i]);
                        }
                    }
                }
                max_so_far = pair_maximum(scores, tail_max);
                if constexpr (has_next) {
                    if (!native_v4 && !refine_pv()) max_so_far += kCenterHeadroom;
                }
                float pair_sum = pack_probabilities(scores, panel_a, panel_b, std::true_type{}).sum;
                if constexpr (tail16) {
                    if (n_pair == 0) {
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const float x = max_so_far == -INFINITY ? 0.f : probability(tail_scores[2 * i]);
                            const float y = max_so_far == -INFINITY ? 0.f : probability(tail_scores[2 * i + 1]);
                            pair_sum += x + y;
                            const auto packed = FLASH_MLA_FLOAT22BF162_RN(make_float2(x, y));
                            *reinterpret_cast<uint32_t *>(&tail_panel(score_head, token0 + i * 8)) =
                                *reinterpret_cast<const uint32_t *>(&packed);
                        }
                    }
                }
                sum = finish_sum(pair_sum);
            } else {
                if constexpr (!use_retired_raw) {
                    // Finish the D exchange before reusing its P panels.
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(12 + 2 * wg + m, 128);
                }
                if (!native_v4) {
                    const auto provisional = pack_probabilities(scores, panel_a, panel_b, std::false_type{});
                    const float proposed = sum + provisional.sum;
                    sum = finish_sum(proposed);
                    const bool unsafe = !isfinite(max_so_far) || !(proposed <= 0x1p60f);
                    const bool rejected = __any_sync(full, unsafe);
                    if constexpr (kWideRowCopy) {
                        if (lane == 0) rebase_votes[warp] = rejected;
                    } else {
                        const uint32_t marker = lane == 0 && rejected ? kPRebaseMarker : 0u;
                        *reinterpret_cast<uint32_t *>(&panel_a(score_head, token0)) = provisional.first_a | marker;
                    }
                }
            }
            if constexpr (kDirectCaPipeline && swa)
                prime_pv_a();
            auto on_rebase = [&] {
                if constexpr (!swa) {
                    const float old_max = max_so_far;
                    const float peak = pair_maximum(scores);
                    float rescale, stable_pair;
                    if constexpr (kStrictOnline) {
                        if (peak > old_max) max_so_far = peak + kActiveHeadroom;
                        rescale = (old_max == kInitialCenter) ? 0.f : exp2f(old_max - max_so_far);
                        stable_pair = 0.f;
                        pack_fixed_panels(stable_pair, std::true_type{});
                    } else {
                        max_so_far = fmaxf(old_max, (native_v4 || refine_pv()) ? peak : peak + kCenterHeadroom);
                        rescale = old_max == -INFINITY ? 0.f : exp2f(old_max - max_so_far);
                        stable_pair = pack_probabilities(scores, panel_a, panel_b, std::true_type{}).sum;
                    }
                    sum = finish_sum(fmaf(old_sum, rescale, stable_pair));
                    if (n_pair == 0 && (lane & 3) == 0)
                        correction[wg * 32 + (lane / 4) * 4 + m * 2 + d_group] = rescale;
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
                    alignas(16) float scale[4];
                    const float *row = correction + wg * 32 + (lane / 4) * 4;
                    cutlass::arch::shared_load<16>(scale, cute::cast_smem_ptr_to_uint(row));
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[0][n][i] *= scale[(i >> 1) & 1];
                            acc[1][n][i] *= scale[2 + ((i >> 1) & 1)];
                        }
                    }
                }
            };
            auto finish_normalizer = [&] {
                if constexpr (!has_next) {
                    if constexpr (SplitKv) {
                        if (split_cfg->num_parts > 1) return;
                    }
                    int normalizer_head, normalizer_lane;
                    if constexpr (kDirectCaPipeline) {
                        const uint32_t write_tid = read_thread_index_late();
                        normalizer_head = head_from_thread_index(write_tid);
                        normalizer_lane = write_tid & 31;
                    } else {
                        normalizer_head = score_head;
                        normalizer_lane = lane;
                    }
                    write_head_normalizer<kDeferLse, kStrictOnline, kDirectCaPipeline>(
                        p, query, max_so_far, sum, final_peer_sums, head_inv,
                        normalizer_head, n_pair, normalizer_lane, deferred_lse);
                }
            };
            warpgroup_cooperative_pv_gemm(tile_a, panel_a, std::bool_constant<swa || kUseHeadroom>{},
                                        std::bool_constant<!swa && !kUseHeadroom>{}, std::bool_constant<!swa>{},
                                        direct_strict_vote, on_rebase, [&] {
                // The WG publication retires the B score exchange for these lanes.
                if constexpr (stage_b_high_early && !use_reg_b_high) stage_ca_fp8(tile_a, first + 3, copy_high_scratch, &next_b_rows);
            }, [&] {
                if constexpr (kStrictResidual) {
                    if (__builtin_expect(save_residual, false))
                        save_probability_residual(early_residuals, scores[0]);
                }
            }, [&](auto chunk) {
                // A's P-lane barrier also publishes the final partial sums.
                if constexpr (!kDirectCaPipeline && !has_next && decltype(chunk)::value == 1)
                    finish_normalizer();
                if constexpr (kDirectCaPipeline && !kExtraFP4 && prefetch_next && decltype(chunk)::value == 4) {
                    gather_direct_ca_fp8(first + 3, std::true_type{}, direct_fp8_high);
                }
                if constexpr (kPrefetchPV && decltype(chunk)::value == 5) {
                    const auto load = pv_loader(tile_b);
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) prefix_b[i] = load(i);
                }
            }, false, prefix_a, cute::Int<kPrefixA>{},
               std::false_type{}, [] {});
            if constexpr (kStrictResidual) {
                if (__builtin_expect(save_residual, false))
                    apply_probability_residual(tile_a, early_residuals);
            } else if constexpr (!kUseHeadroom && decltype(correct_probability)::value) {
                if (refine_pv()) {
                    auto *residuals = reinterpret_cast<float2 *>(
                        wksp_buf + kExchangeOffset + wg * 256 * 16);
                    save_probability_residual(residuals, scores[0]);
                    apply_probability_residual(tile_a, residuals);
                }
            }

            // The wide path retires A after priming PV(B), before writing
            // the next B fragments into A's old bank.
            if constexpr (prefetch_next) {
                if constexpr (!stage_b_high_early && !kDirectCaPipeline)
                    hs64_scoped_barrier_sync<Hs64BarrierScope::Rendezvous>(1, kThreads);
                if constexpr (!kExtraFP4 && !kDirectCaPipeline) {
                    // The next A scale rows have retired and the old A bank
                    // can now hold the next B payload.
                    if constexpr (!stage_b_high_early) {
                        if constexpr (kFp8CaLookahead)
                            stage_ca_fp8(tile_a, first + 3, copy_high);
                        else
                            stage_ca_fp8(tile_a, first + 3, copy_all);
                    }
                }
            }
            auto load_head_inverses = [&] {
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
                const int head = wg * 32 + lane / 4;
                #pragma unroll
                for (int group = 0; group < 4; ++group)
                    output_normalizers[group] = head_inv[head + group * 8];
            };
            if (skip_swa_b || empty_ca_b) {
                load_head_inverses();
                return;
            }
            if constexpr (kPipeExpand && PreloadCaScales && prefetch_next) {
                preload_tile_scales(next_b_scales, tid, next_b_sc);
            }
            Fp4Row next_b;
            Fp4Row next_b_high;
            warpgroup_cooperative_pv_gemm(tile_b, panel_b, std::false_type{}, std::false_type{}, std::false_type{},
                     nullptr, [] {}, [] {}, [] {},
                     [&](auto chunk) {
                if constexpr (!kExtraFP4 && prefetch_next) {
                    if constexpr (kDirectCaPipeline) {
                        constexpr int c = decltype(chunk)::value;
                        if constexpr (c == 0) {
                            // Publish the next A and retire PV(A) readers before refilling its bank.
                            __ppu_barrier_sync(1, kThreads, 1u);
                        }
                        if constexpr (c == 4) {
                            if (first + 4 < last_tile)
                                gather_direct_ca_fp8(first + 4, std::false_type{}, direct_fp8_low);
                        }
                        if constexpr (c < 4)
                            expand_direct_ca_fp8_frag<false, c / 2, (c & 1) != 0>(
                                tile_a, direct_fp8_low[c / 2], swa_lane_offset);
                        else
                            expand_direct_ca_fp8_frag<true, (c - 4) / 2, (c & 1) != 0>(
                                tile_a, direct_fp8_high[(c - 4) / 2], swa_lane_offset);
                    } else if constexpr (kFp8CaLookahead) {
                        constexpr int c = decltype(chunk)::value;
                        if constexpr (c == 0) {
                            if constexpr (stage_b_high_early)
                                hs64_scoped_barrier_sync<Hs64BarrierScope::Rendezvous>(1, kThreads);
                            FLASH_MLA_PIPE_WAIT_PRIOR(use_reg_b_high ? 0 : 1);
                            __syncwarp();
                            if constexpr (kPipeExpand && !PreloadCaScales)
                                preload_tile_scales(next_b_scales, tid, next_b_sc);
                        }
                        if constexpr (c == 4 && !use_reg_b_high) {
                            if constexpr (kWideRowCopy) {
                                if (first + 4 < last_tile) FLASH_MLA_PIPE_WAIT_PRIOR(1);
                                else FLASH_MLA_PIPE_WAIT_PRIOR(0);
                            } else {
                                FLASH_MLA_PIPE_WAIT_PRIOR(0);
                            }
                            __syncwarp();
                        }
                        if constexpr (PreloadCaScales && kPublishInPvTail && kPipeExpand && c == 5) {
                            if (first + 4 < last_tile) {
                                auto *scales = (first & 2) ? base_b_scales : (raw + kAlternateBScaleOffset);
                                publish_ca_scales(first + 2, raw, scales);
                            }
                        }
                        if constexpr (kPublishInPvTail && c == 7) {
                            // The next KV stores and the old B TSM reads are
                            // complete. The final MMA inputs are in registers.
                            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
                        }
                        if constexpr (kPipeExpand) {
                            fp8_pipe_step<c, 0, 2>(tile_a, tid, swa_lane_offset, pipe_buf, next_b_sc, next_b_low);
                            if constexpr (use_reg_b_high) {
                                if constexpr (c == 4 || c == 6) {
                                    constexpr int pass = (c - 4) / 2;
                                    unpack_staged_fp8_vec<true, pass>(tile_a, swa_lane_offset, reg_b_high[pass], next_b_sc[2 + pass]);
                                }
                            } else {
                                fp8_pipe_step<c - 4, 2, 2>(tile_a, tid, swa_lane_offset, pipe_buf, next_b_sc,
                                                          stage_b_high_early ? retired_scores : nullptr, stage_b_high_early);
                            }
                        } else if constexpr (c % 2 == 0) {
                            expand_main<(c >= 4), (c / 2) % 2, T, (c < 4) || stage_b_high_early>(
                                tile_a, next_b_scales, tid, swa_lane_offset,
                                c >= 4 && stage_b_high_early ? retired_scores : next_b_low);
                        }
                        if constexpr (kWideRowCopy && c == 2) {
                            if (first + 4 < last_tile) {
                                // Both old B-low passes have retired from the scratch.
                                __syncwarp();
                                stage_ca_fp8(next_tile_a, first + 4, copy_future);
                            }
                        }
                    } else {
                        expand_ca_fp8(tile_a, chunk, std::false_type{});
                        if constexpr (kPublishInPvTail && decltype(chunk)::value == 7) {
                            // Chunk 6 expanded the last B vector. All remaining
                            // PV operands are in registers, so publish both KV
                            // banks here as in the V4.1 lookahead pipeline.
                            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
                        }
                    }
                } else if constexpr (prefetch_next) {
                    constexpr int c = decltype(chunk)::value;
                    if constexpr (kDirectCaPipeline) {
                        if constexpr (c == 0) {
                            // Publish the next A and retire PV(A) readers before refilling its bank.
                            __ppu_barrier_sync(1, kThreads, 1u);
                            next_b = unpack_direct_ca_row(direct_ca_rows[0]);
                        }
                        if constexpr (c == 4) {
                            next_b = unpack_direct_ca_row(direct_ca_rows[1]);
                            if (first + 4 < last_tile) gather_direct_ca_tile(first + 4);
                        }
                    } else if constexpr (early_fp4_refill) {
                        if constexpr (c == 0) {
                            next_b = load_extra_row<0>(raw, tid);
                            next_b_high = load_extra_row<1>(raw, tid);
                            if (first + 4 < last_tile) {
                                __syncwarp();
                                stage_extra<kCaRowUnit>(p, raw, kv_rows + (first + 4) * kTile, tid);
                            }
                        }
                        if constexpr (c == 4) next_b = next_b_high;
                    } else {
                        if constexpr (swa && kDirectFirstCaB && (c == 0 || c == 4)) {
                            const auto &packed = first_ca_b[c / 4];
                            next_b = {packed.payload, unpack_extra_scales(packed.scale_codes)};
                        } else if constexpr (c == 0) {
                            next_b = load_extra_row<0>(raw, tid);
                        }
                        if constexpr (c == 4) {
                            if constexpr (!swa || !kDirectFirstCaB)
                                next_b = load_extra_row<1>(raw, tid);
                            if (first + 4 < last_tile) {
                                __syncwarp();
                                stage_extra<kCaRowUnit>(p, raw, kv_rows + (first + 4) * kTile, tid);
                            }
                        }
                    }
                    expand_extra_word<c / 4, c % 4>(tile_a, next_b, fp4_lane_offset);
                } else if constexpr (kStrictOnline && kDirectCaPipeline && !has_next &&
                                     decltype(chunk)::value == 6) {
                    if (!SplitKv || split_cfg->num_parts == 1) load_direct_head_inverses();
                } else if constexpr (!kDirectCaPipeline && !has_next &&
                                     decltype(chunk)::value == ((kStrictOnline && kRegBHigh) ? 6 : 0)) {
                    if (!SplitKv || split_cfg->num_parts == 1) load_head_inverses();
                }
            }, tail_tiles_b, prefix_b, cute::Int<kPrefetchPV ? 3 : 0>{},
               std::bool_constant<kDirectCaPipeline && prefetch_next>{}, finish_normalizer);
            if constexpr (tail16) {
                // PV(A)'s WG barrier already published the tail probabilities.
                const auto load_value = pv_loader(next_tile_a);
                const uint32_t p_base = matrix_base(cute::raw_pointer_cast(tail_panel.data())) + wg * 32 * 8;
                const uint4 p0 = read_matrix(p_base), p1 = read_matrix(p_base + 128);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const auto value = load_value(n);
                    bf16_mma(acc[0][n], p0, value);
                    bf16_mma(acc[1][n], p1, value);
                }
            }
        };
        auto process_pair = [&](int first, int bank, auto produce_next, auto first_pair,
                                auto last_tile, auto correct_probability) {
            const int bank_a = legacy_physical_bank(bank);
            const int bank_b = legacy_physical_bank(bank_a);
            process_pair_banks(first, bank_a, bank_b, bank,
                               produce_next, first_pair, last_tile, correct_probability);
        };
        using Refine = std::bool_constant<T::kUseTopkLengths>;
        // Both complete streams and splits start in physical banks 1 and 2.
        // Preserve the direct path's three rotating bank indices.
        auto process_ca = [&](auto tile_count, auto correct_probability, int start = 0) {
            process_pair(start, 0, std::true_type{}, std::true_type{}, tile_count, correct_probability);
            if constexpr (kDirectCaPipeline) {
                int bank_a = 0;
                int bank_b = 1;
                int bank_c = 2;
                hs64_visit_packed_kv_pairs(start + 2, tile_count, [&](int first) {
                    process_pair_banks(first, bank_a, bank_b, bank_c, std::true_type{}, std::false_type{},
                                       tile_count, std::false_type{});
                    // Next A was filled in C, and next B was filled in retired A.
                    const int retired_b = bank_b;
                    bank_b = bank_a;
                    bank_a = bank_c;
                    bank_c = retired_b;
                });
                process_pair_banks(tile_count - 2, bank_a, bank_b, bank_c, std::false_type{}, std::false_type{},
                                   tile_count, correct_probability);
            } else {
                int bank = 2;
                // Each channel tail part covers at most two pairs.
                if constexpr (!(SplitKv && kChannelTail)) {
                    hs64_visit_packed_kv_pairs(start + 2, tile_count, [&](int first) {
                        process_pair(first, bank, std::true_type{}, std::false_type{}, tile_count, std::false_type{});
                        bank = bank == 0 ? 2 : bank - 1;
                    });
                }
                process_pair(tile_count - 2, bank, std::false_type{}, std::false_type{},
                             tile_count, correct_probability);
            }
        };
        if constexpr (SplitKv) {
            const int first_tile = 2 * split_cfg->start_pair;
            const int end_tile = 2 * split_cfg->end_pair;
            const int num_pairs = split_cfg->end_pair - split_cfg->start_pair;
            if constexpr (kDirectCaPipeline && kExtraFP4) {
                if (split_ca_start) {
                    if constexpr (!TailWaveOnly) {
                        __ppu_barrier_sync(0, kThreads, 1u);
                    }
                    summarize_direct_ca_tiles();
                    if constexpr (!TailWaveOnly) {
                        #pragma unroll
                        for (int j = 8; j < 16; ++j) q_cache[j] = load_q_fragment(j);
                    }
                    cute::for_each(cute::make_seq<2>{}, [&](auto index) {
                        constexpr int i = decltype(index)::value;
                        gather_direct_ca_tile(first_tile + i);
                        const auto lo = unpack_direct_ca_row(direct_ca_rows[0]);
                        const auto hi = unpack_direct_ca_row(direct_ca_rows[1]);
                        cute::for_each(cute::make_seq<4>{}, [&](auto w) {
                            expand_extra_word<0, decltype(w)::value>(k_bank(1 + i), lo, fp4_lane_offset);
                            expand_extra_word<1, decltype(w)::value>(k_bank(1 + i), hi, fp4_lane_offset);
                        });
                    });
                }
            }
            if (num_pairs == 1) {
                process_pair(first_tile, 0, std::false_type{}, std::true_type{}, end_tile, std::false_type{});
            } else if constexpr (kDirectCaPipeline && TailWaveOnly) {
                if (num_pairs == 2) {
                    process_pair(first_tile, 0, std::true_type{}, std::true_type{}, end_tile, std::false_type{});
                    process_pair(first_tile + 2, 2, std::false_type{}, std::false_type{}, end_tile, std::false_type{});
                } else {
                    process_ca(cute::Int<kTiles>{}, std::false_type{});
                }
            } else {
                process_ca(end_tile, std::false_type{}, first_tile);
            }
        } else if constexpr (kStrictOnline) {
            if constexpr (kMain256) {
                process_ca(active_tiles, std::false_type{});
            } else if constexpr (T::kHeadSplitSwa256) {
                if (active_tiles == 2)
                    process_pair(0, 0, std::false_type{}, std::true_type{}, cute::Int<2>{}, std::false_type{});
                else
                    process_ca(cute::Int<4>{}, std::false_type{});
            } else {
                process_ca(cute::Int<kTiles>{}, std::false_type{});
            }
        } else if constexpr (kPureSwa) {
            process_pair(0, 0, std::false_type{}, std::true_type{}, cute::Int<2>{}, Refine{});
        } else if constexpr (kVariableTopk) {
            constexpr int kPairTokens = 2 * kTile;
            auto pair_count = [](int length) {
                return length / kPairTokens + (length % kPairTokens != 0);
            };
            const int main_pairs = max(pair_count(main_length), 1);
            const int extra_pairs = pair_count(extra_length);
            auto stage_pair = [&](int first, auto is_extra) {
                constexpr bool extra = decltype(is_extra)::value;
                constexpr int row_unit = extra ? kCaRowUnit : kSwaRowUnit;
                const int length = extra ? extra_length : main_length;
                // Retire the previous pair's B readers before replacing either bank.
                __syncthreads();
                if (tid < kPairTokens) {
                    const int logical = first + tid;
                    uint32_t row = kInvalidRow;
                    if (logical < length) {
                        const auto *indices = extra ? p.extra_indices_ptr : p.indices_ptr;
                        const auto stride = extra ? p.extra_indices_batch_stride : p.indices_batch_stride;
                        const int index = __ldg(indices + int64_t(query) * stride + logical);
                        row = row_for_index<extra, row_unit, kExtraFP4, extra && kWideCa>(p, index);
                    }
                    publish_paired_row(tid, row);
                }
                __syncthreads();
                if constexpr (extra && kExtraFP4) {
                    cute::for_each(cute::make_seq<2>{}, [&](auto tile_id) {
                        constexpr int tile = decltype(tile_id)::value;
                        const auto dst = legacy_k_bank(tile);
                        auto *payload = reinterpret_cast<uint8_t *>(kv_data(dst));
                        auto *scales = raw + tile * kRawFp4ScaleBytes;
                        stage_extra<row_unit, true>(p, payload, kv_rows + tile * kTile, tid,
                                                   fp4_lane_offset, scales);
                    });
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __syncwarp();
                    cute::for_each(cute::make_seq<2>{}, [&](auto tile_id) {
                        constexpr int tile = decltype(tile_id)::value;
                        const auto dst = legacy_k_bank(tile);
                        const auto *payload = reinterpret_cast<const uint8_t *>(kv_data(dst));
                        const auto *scales = raw + tile * kRawFp4ScaleBytes;
                        const auto pass0 = load_extra_row<0, true>(payload, tid, fp4_lane_offset, scales);
                        const auto pass1 = load_extra_row<1, true>(payload, tid, fp4_lane_offset, scales);
                        cute::for_each(cute::make_seq<4>{}, [&](auto word_id) {
                            constexpr int word = decltype(word_id)::value;
                            expand_extra_word<0, word>(dst, pass0, fp4_lane_offset);
                            expand_extra_word<1, word>(dst, pass1, fp4_lane_offset);
                        });
                    });
                } else {
                    cute::for_each(cute::make_seq<2>{}, [&](auto tile_id) {
                        constexpr int tile = decltype(tile_id)::value;
                        uint2 rows;
                        cutlass::arch::shared_load<8>(&rows,
                            cute::cast_smem_ptr_to_uint(kv_rows + tile * kTile + 2 * (tid >> 4)));
                        stage_main<row_unit, extra, extra && kWideCa>(p, legacy_k_bank(tile), raw + tile * kMainScaleBytes,
                                                    rows, tid, swa_lane_offset);
                    });
                    FLASH_MLA_PIPE_WAIT_PRIOR(0);
                    __syncwarp();
                    cute::for_each(cute::make_seq<2>{}, [&](auto tile_id) {
                        constexpr int tile = decltype(tile_id)::value;
                        const auto dst = legacy_k_bank(tile);
                        const auto *scales = raw + tile * kMainScaleBytes;
                        expand_main<false, 0, T>(dst, scales, tid, swa_lane_offset);
                        expand_main<false, 1, T>(dst, scales, tid, swa_lane_offset);
                        expand_main<true, 0, T>(dst, scales, tid, swa_lane_offset);
                        expand_main<true, 1, T>(dst, scales, tid, swa_lane_offset);
                    });
                }
            };
            if (main_pairs == 1 && extra_pairs == 0) {
                process_pair(0, 0, std::false_type{}, std::true_type{}, active_tiles, Refine{});
            } else {
                process_pair(0, 0, std::true_type{}, std::true_type{}, active_tiles, Refine{});
                auto run_stream = [&](int first_pair, int pairs, bool followed, auto extra) {
                    for (int pair = first_pair; pair < pairs; ++pair) {
                        stage_pair(pair * kPairTokens, extra);
                        if (pair + 1 < pairs || followed)
                            process_pair(0, 0, std::true_type{}, std::false_type{}, active_tiles, Refine{});
                        else
                            process_pair(0, 0, std::false_type{}, std::false_type{}, active_tiles, Refine{});
                    }
                };
                run_stream(1, main_pairs, extra_pairs > 0, std::false_type{});
                run_stream(0, extra_pairs, false, std::true_type{});
            }
        } else if constexpr (T::kUseTopkLengths) {
            if (active_tiles == 2) {
                process_pair(0, 0, std::false_type{}, std::true_type{}, active_tiles, Refine{});
            } else if constexpr (kSwaTail16) {
                // Both cases have more than two keys, so neither needs the two-key residual.
                if (extra_length > 16)
                    process_ca(active_tiles, std::false_type{});
                else
                    process_pair(0, 0, std::false_type{}, std::true_type{}, cute::Int<3>{}, std::false_type{});
            } else if constexpr (T::kHeadSplitFixedWidth) {
                // The original schedule has a constant terminal tile when the
                // caps leave all four CA pairs live.
                if (active_tiles == kTiles)
                    process_ca(cute::Int<kTiles>{}, std::false_type{});
                else
                    process_ca(active_tiles, Refine{});
            } else {
                process_ca(active_tiles, Refine{});
            }
        } else {
            process_ca(cute::Int<kTiles>{}, std::false_type{});
        }
        if constexpr (SplitKv) {
            if (split_cfg->num_parts > 1) {
                const auto& sc = *split_scratch;
                const int part_idx = split_cfg->part_idx;
                const int num_parts = split_cfg->num_parts;
                const int slot_base = split_cfg->slot_base;
                const int slot = slot_base + part_idx;
                auto *final_peer_sums = reinterpret_cast<float *>(wksp_buf + kRowAddressOffset);
                __syncthreads();
                if (n_pair == 0 && (lane & 3) == 0) {
                    const float den = sum + final_peer_sums[score_head];
                    const bool live = den > 0.f && isfinite(max_so_far);
                    sc.lse_max[slot * kRows + score_head] = live ? max_so_far : -INFINITY;
                    sc.lse_sum[slot * kRows + score_head] = live ? den : 0.f;
                }
                int* is_last_smem = reinterpret_cast<int*>(wksp_buf);
                bool did_fast_last = false;
                // Only Block32 defers SWA until after the full waves.
                if constexpr (TailWaveOnly && !kChannelTail) {
                    int* fast_last_smem = is_last_smem + 1;
                    __syncthreads();
                    if (tid == 0) {
                        const int cur = atomicAdd(&sc.arrived[split_cfg->tail_row], 0);
                        *fast_last_smem = (cur == num_parts - 1) ? 1 : 0;
                    }
                    __syncthreads();
                    did_fast_last = (*fast_last_smem) != 0;
                }
                if (did_fast_last) {
                    if (tid == 0) {
                        __threadfence();
                        sc.arrived[split_cfg->tail_row] = 0;
                    }
                    __syncthreads();
                } else {
                    float4* slot_acc4 = reinterpret_cast<float4*>(sc.acc) + int64_t(slot) * (16 * kThreads);
                    {
                        int vec = 0;
                        #pragma unroll
                        for (int g = 0; g < 2; ++g) {
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                slot_acc4[vec * kThreads + tid] = make_float4(
                                    acc[g][n][0], acc[g][n][1], acc[g][n][2], acc[g][n][3]);
                                ++vec;
                                slot_acc4[vec * kThreads + tid] = make_float4(
                                    acc[g][n][4], acc[g][n][5], acc[g][n][6], acc[g][n][7]);
                                ++vec;
                            }
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        __threadfence();
                        const int prev = atomicAdd(&sc.arrived[split_cfg->tail_row], 1);
                        *is_last_smem = (prev == num_parts - 1) ? 1 : 0;
                    }
                    __syncthreads();
                    if (!(*is_last_smem)) return;
                    if (tid == 0) sc.arrived[split_cfg->tail_row] = 0;
                }

                float* smem_w = reinterpret_cast<float*>(wksp_buf + 64);
                float* smem_inv = smem_w + 5 * kRows;
                if (tid < kRows) {
                    float m_arr[5], s_arr[5];
                    float M = -INFINITY;
                    #pragma unroll
                    for (int pr = 0; pr < 5; ++pr) {
                        if (pr < num_parts) {
                            const int sidx = (slot_base + pr) * kRows + tid;
                            m_arr[pr] = hs64_ldcg_f32(&sc.lse_max[sidx]);
                            s_arr[pr] = hs64_ldcg_f32(&sc.lse_sum[sidx]);
                            if (s_arr[pr] > 0.f) M = fmaxf(M, m_arr[pr]);
                        }
                    }
                    float S = 0.f;
                    #pragma unroll
                    for (int pr = 0; pr < 5; ++pr) {
                        if (pr < num_parts) {
                            const float w = (s_arr[pr] > 0.f && isfinite(M)) ? exp2f(m_arr[pr] - M) : 0.f;
                            smem_w[pr * kRows + tid] = w;
                            S = fmaf(s_arr[pr], w, S);
                        }
                    }
                    const bool live = S > 0.f && isfinite(M);
                    float inverse = 0.f;
                    if (live) {
                        const float sink_delta = p.attn_sink_ptr
                            ? __ldg(p.attn_sink_ptr + tid) * kLog2E - M : -INFINITY;
                        if (__builtin_expect(sink_delta > 126.f && isfinite(S), false)) {
                            const float inverse_sink = exp2f(-sink_delta);
                            inverse = __fdividef(inverse_sink, fmaf(S, inverse_sink, 1.f));
                        } else {
                            inverse = __fdividef(1.f, S + exp2f(sink_delta));
                        }
                    }
                    smem_inv[tid] = inverse;
                    auto* lse_out = reinterpret_cast<float*>(p.softmax_lse_ptr) + int64_t(query) * kRows;
                    lse_out[tid] = live ? (log2f(S) + M) * kLn2 : INFINITY;
                }
                __syncthreads();

                const int hbase = wg * 32 + (lane / 4);
                float w_self[4];
                #pragma unroll
                for (int gr = 0; gr < 4; ++gr)
                    w_self[gr] = smem_w[part_idx * kRows + hbase + gr * 8];
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        acc[g][n][0] *= w_self[2 * g];
                        acc[g][n][1] *= w_self[2 * g];
                        acc[g][n][2] *= w_self[2 * g + 1];
                        acc[g][n][3] *= w_self[2 * g + 1];
                        acc[g][n][4] *= w_self[2 * g];
                        acc[g][n][5] *= w_self[2 * g];
                        acc[g][n][6] *= w_self[2 * g + 1];
                        acc[g][n][7] *= w_self[2 * g + 1];
                    }
                }
                #pragma unroll 1
                for (int pr = 0; pr < num_parts; ++pr) {
                    if (pr == part_idx) continue;
                    float wp[4];
                    #pragma unroll
                    for (int gr = 0; gr < 4; ++gr)
                        wp[gr] = smem_w[pr * kRows + hbase + gr * 8];
                    const float4* other_acc4 = reinterpret_cast<const float4*>(sc.acc) + int64_t(slot_base + pr) * (16 * kThreads);
                    int vec = 0;
                    #pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float4 v0 = hs64_ldcg_f32x4(&other_acc4[vec * kThreads + tid]);
                            ++vec;
                            const float4 v1 = hs64_ldcg_f32x4(&other_acc4[vec * kThreads + tid]);
                            ++vec;
                            acc[g][n][0] = fmaf(wp[2 * g],     v0.x, acc[g][n][0]);
                            acc[g][n][1] = fmaf(wp[2 * g],     v0.y, acc[g][n][1]);
                            acc[g][n][2] = fmaf(wp[2 * g + 1], v0.z, acc[g][n][2]);
                            acc[g][n][3] = fmaf(wp[2 * g + 1], v0.w, acc[g][n][3]);
                            acc[g][n][4] = fmaf(wp[2 * g],     v1.x, acc[g][n][4]);
                            acc[g][n][5] = fmaf(wp[2 * g],     v1.y, acc[g][n][5]);
                            acc[g][n][6] = fmaf(wp[2 * g + 1], v1.z, acc[g][n][6]);
                            acc[g][n][7] = fmaf(wp[2 * g + 1], v1.w, acc[g][n][7]);
                        }
                    }
                }
                #pragma unroll
                for (int gr = 0; gr < 4; ++gr)
                    output_normalizers[gr] = smem_inv[hbase + gr * 8];
            }
        }
        int output_lane;
        if constexpr (kStrictOnline && kDirectCaPipeline && !SplitKv) {
            const uint32_t output_tid = read_thread_index_late();
            output_lane = output_tid & 31;
        } else {
            output_lane = lane;
        }
        if constexpr (kDraftLoop) {
            if (query + 1 < previous->end) {
                const int copy_lane = lane & 15;
                if (copy_lane < 4) {
                    const int slot = (copy_lane / 2) * kTile + tid / 16 + (copy_lane & 1) * (kTile / 2);
                    previous->next_index = __ldg(p.indices_ptr + int64_t(query + 1) * p.indices_batch_stride + slot);
                }
                // Retire the last PV readers before writing Q into the
                // recycled bank. The next row waits on this copy group
                // at exactly the same point as a locally staged query.
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, kThreads);
                stage_query<T, true, false>(p, query + 1, q, draft_rope(query + 1),
                    tid, q_head, q_dim, nullptr, nullptr, false);
                previous->staged = true;
            }
        }
        auto store_output = [&](auto output) {
            using Layout = std::remove_pointer_t<decltype(output)>;
            auto* output_peaks = Layout::kPerTokenScale ? group_peaks
                : reinterpret_cast<float*>(wksp_buf + kExchangeOffset);
            T::template store_fused_output<Layout, false, T::kDirectBlockPairs, T::kBranchlessBlock32>(
                p, query, cached_rope, acc, output_normalizers, output_peaks, pv_warp, output_lane, wg,
                kPureSwa && Layout::kPerTokenScale && previous != nullptr);
        };
        if (plain) {
            // Pure SWA still owes its deferred LSE store below.
            PlainOutput::store_plain_output(p, query, acc, output_normalizers, pv_warp, output_lane, wg);
        } else if constexpr ((kMain256 && !T::kPerTokenScale) || (kVariableTopk && !kExtraFP4)) {
            static_assert(!T::kHeadSplitWarpBlock32);
            if (p.output_format == fused::core_attn::OutputFormat::BF16)
                store_output(static_cast<PairedOutput<T, true>*>(nullptr));
            else if (kVariableTopk && p.channel_output)
                store_output(static_cast<PairedOutput<T, false, true>*>(nullptr));
            else
                store_output(static_cast<PairedOutput<T, false>*>(nullptr));
        } else {
            store_output(static_cast<T*>(nullptr));
        }
        if constexpr (kDeferLse) {
            // Keep the final PV and peak barriers independent of the LSE
            // global stores. The same score lanes still own each head.
            if (n_pair == 0 && (lane & 3) == 0) {
                auto* lse = reinterpret_cast<float*>(p.softmax_lse_ptr) + int64_t(query) * kRows;
                lse[score_head] = deferred_lse;
            }
        }
    }
}

// Two warps per 16 heads and K32 tile. Partner warps reduce
// the two K16 score fragments and own complementary D256 slices of O.
namespace k32 {
using Plan = HeadSplitK32Plan;
using KvLayout = PairedKvLayoutFor<Plan::kTokens>;
static_assert(cosize_v<KvLayout> == Plan::kBank);
static_assert(KvLayout{}(16, 0) == 2048 && KvLayout{}(0, 128) == 4096);

struct Lane {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = hs64_warp_uniform(tid / 32);
    const int group = warp / 4;
    const int m = warp & 3;
    const int row = tid / 8;
    const int head = m * 16 + lane / 4;
    const int peer = tid ^ 128;

    __device__ __forceinline__ void sync() const {
        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(1 + m, 64);
    }
};

// A packet holds one eighth of a row. Issue the global reads two
// iterations before its QK and expand it into the inactive bank during QK.
struct Packet {
    uint2 scale;
    uint2 data[7];
    uint4 rope;
};

template<int Page>
__device__ __forceinline__ void prepare(Plan &s, int start, int token, int i,
                                        int count, int length, int capacity) {
    const bool live = i < length && unsigned(token) < unsigned(capacity);
    const unsigned mask = __ballot_sync(0xffffffffu, live);
    if (i < count) {
        const int pos = start + i;
        const int2 addr = live ? paired::offsets<Page>(token) : make_int2(-1, 0);
        if (pos < 64) s.first[pos] = addr;
        else s.offsets[pos - 64] = addr;
        if ((i & 31) == 0) s.masks[pos / 32] = mask;
    }
}

__device__ __forceinline__ Packet fetch(const unsigned *pool, int2 offset, int vec) {
    const auto *row = offset.x < 0 ? kMaskedKvRow : pool + offset.x;
    const auto *scales = offset.x < 0 ? kMaskedKvRow : pool + offset.y;
    Packet p;
    cutlass::arch::global_load<uint2, 8>(p.scale, scales, true);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        uint4 v;
        cutlass::arch::global_load<uint4, 16>(v, row + 32 * i + vec * 4, true);
        p.data[2 * i] = make_uint2(v.x, v.y);
        p.data[2 * i + 1] = make_uint2(v.z, v.w);
    }
    cutlass::arch::global_load<uint2, 8>(p.data[6], row + 96 + vec * 2, true);
    cutlass::arch::global_load<uint4, 16>(p.rope, row + 112 + vec * 4, true);
    return p;
}

template<int I, bool Normalize>
__device__ __forceinline__ void publish(Element *dst, const Lane &t, const Packet &p) {
    const int vec = t.lane & 7;
    const int dim = I < 6 ? (I / 2) * 128 + vec * 16 + (I & 1) * 8 : I * 64 + vec * 8;
    auto tile = make_tensor(make_smem_ptr(dst), KvLayout{});
    if constexpr (I == 7) {
        const auto address = cute::cast_smem_ptr_to_uint(&tile(t.row, dim));
        cutlass::arch::shared_store<16>(address, &p.rope);
    } else {
        const uint8_t code = paired::scale_code(p.scale, I, vec / 4);
        if constexpr (Normalize) {
            // Above 134, folding the exponent bias into the scale overflows BF16.
            const auto scale = pack_ue8m0_bf16x2_scale<true>(code);
            const auto values = flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(
                p.data[I], cutlass::platform::bit_cast<__ppu_bfloat162>(scale.bits));
            cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(&tile(t.row, dim)), &values);
        } else {
            store_fp8_packed_with_scale(tile, tile.layout()(t.row, dim), p.data[I],
                                        pack_ue8m0_bf16x2_scale<false>(code));
        }
    }
}

template<bool Pro, class T, class Params>
__device__ __forceinline__ void mainloop(const Params &p, Plan &s, const Lane &t, float (&acc)[16][8],
                                         float (&maximum)[2], float (&sum)[2], int main_steps, int extra_len) {
    const int active_steps = main_steps + (extra_len + Plan::kTokens - 1) / Plan::kTokens;
    constexpr unsigned full = 0xffffffffu;
    const auto *main = static_cast<const unsigned *>(p.k_ptr);
    const auto *extra = static_cast<const unsigned *>(p.extra_k_ptr);
    auto *kv = s.tiles + Plan::kQPrefix;
    // Overlap K0+K1 global loads + publish_first(K0 -> kv[1]) with Q (64 KiB) cp.async!
    // Issue K0 (first) BEFORE K1 (next) so FIFO vldcnt lets publish_first(K0) run
    // without waiting for K1 to return from DRAM.
    const auto first = fetch(main, s.first[t.row], t.lane & 7);
    auto next = fetch(main_steps > 1 ? main : extra,
                      active_steps > 1 ? s.first[32 + t.row] : make_int2(-1, 0),
                      t.lane & 7);
    {
        auto publish_first = [&](auto normalize) {
            cute::for_each(cute::make_seq<8>{}, [&](auto i) {
                publish<decltype(i)::value, decltype(normalize)::value>(kv + Plan::kBank, t, first);
            });
        };
        if (__builtin_expect(paired::needs_normalization(first.scale), false))
            publish_first(std::true_type{});
        else
            publish_first(std::false_type{});
    }
    cute::cp_async_wait<0>();
    __syncthreads();
    if (p.token_positions) {
        // Partner warps (group=0,1 with same m) rotate their own 16 heads (t.m*16..t.m*16+15)
        // and synchronize via a 64-thread partner barrier t.sync() before loading resident[0..7],
        // keeping resident[0..7] unfragmented (0 register copies in mainloop, 128 SRegs)!
        const int rot_head = t.head + 8 * t.group;
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            rotate_query<T>(s.tiles, s.rope, rot_head, (t.lane & 3) * 16 + i * 8);
        t.sync();
    }
    // Copy the last 128 columns of Q out before reusing their bank for K/V.
    uint4 resident[8];
    const uint32_t q_base = matrix_base(s.tiles) + t.m * 128;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        resident[j] = read_paired_matrix<false>(q_base + Plan::kQPrefix / 8 + (j % 4) * 2 + j / 4,
                                                513 - 2 * (j / 4), 64);
    __syncthreads();

    #pragma unroll 1
    for (int step = 0; step < active_steps; ++step) {
        const unsigned mask = s.masks[step];
        const uint32_t base = matrix_base(kv) + (1 - (step & 1)) * (Plan::kBank / 8);
        alignas(16) float scores[8] = {};
        uint4 q[4], k[4];
        auto load_qk = [&](int j) {
            const int side = (j / 4) & 1;
            const int col = 2 * (j & 3) + side;
            if (j < 24)
                q[j % 4] = read_paired_matrix<false>(q_base + (j / 8) * 1024 + col, 513 - 2 * side, 64);
            k[j % 4] = read_paired_matrix<false>(base + t.group * 256 + (j / 8) * 512 + col, 64, 129 - 2 * side);
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) load_qk(j);
        // Spread the eight KV stores across 16 (Flash) or 24 (Pro)
        // QK operations. Keep the resident-Q tail outside the scale branch.
        constexpr int spacing = Pro ? 3 : 2;
        constexpr int interleaved = 8 * spacing;
        auto qk_first = [&](auto normalize) {
            cute::for_each(cute::make_seq<interleaved>{}, [&](auto index) {
                constexpr int j = decltype(index)::value;
                bf16_mma(scores, q[j % 4], k[j % 4]);
                if constexpr (j % spacing == 1) {
                    constexpr int order[] = {7, 6, 4, 5, 0, 1, 2, 3};
                    constexpr int part = Pro ? order[j / spacing] : j / spacing;
                    publish<part, decltype(normalize)::value>(kv + (step & 1) * Plan::kBank, t, next);
                }
                load_qk(j + 4);
            });
        };
        if constexpr (!Pro) {
            if (step + 1 >= active_steps) {
                cute::for_each(cute::make_seq<interleaved>{}, [&](auto index) {
                    constexpr int j = decltype(index)::value;
                    bf16_mma(scores, q[j % 4], k[j % 4]);
                    load_qk(j + 4);
                });
            } else if (__builtin_expect(__any_sync(full, paired::needs_normalization(next.scale)), false)) {
                qk_first(std::true_type{});
            } else {
                qk_first(std::false_type{});
            }
        } else {
            if (__builtin_expect(__any_sync(full, paired::needs_normalization(next.scale)), false))
                qk_first(std::true_type{});
            else
                qk_first(std::false_type{});
        }
        #pragma unroll
        for (int j = interleaved; j < 32; ++j) {
            if (j < 24)
                bf16_mma(scores, q[j % 4], k[j % 4]);
            else
                bf16_mma(scores, resident[j - 24], k[j % 4]);
            if (j + 4 < 32) load_qk(j + 4);
        }

        const int2 addr = s.offsets[(step + 2 < active_steps ? step : 0) * Plan::kTokens + t.row];
        if (__builtin_expect(mask != full, false)) {
            const unsigned valid = mask >> (16 * t.group + 2 * (t.lane & 3));
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                if (!(valid & (1u << (8 * (i / 4) + (i & 1))))) scores[i] = -INFINITY;
        }
        alignas(8) float peak[2], peer[2];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i = 2 * g;
            float v = fmaxf(fmaxf(scores[i], scores[i + 1]), fmaxf(scores[i + 4], scores[i + 5]));
            v = fmaxf(v, __shfl_xor_sync(full, v, 1));
            peak[g] = fmaxf(v, __shfl_xor_sync(full, v, 2));
        }
        cutlass::arch::shared_store<8>(cute::cast_smem_ptr_to_uint(s.stats + 2 * t.tid), peak);
        t.sync();
        cutlass::arch::shared_load<8>(peer, cute::cast_smem_ptr_to_uint(s.stats + 2 * t.peer));
        // The final two iterations have no successor. Reuse a masked
        // row so all lanes can issue the same six vector loads.
        next = fetch(step + 2 < main_steps ? main : extra,
                     step + 2 < active_steps ? addr : make_int2(-1, 0), t.lane & 7);

        constexpr int depth = 7;
        uint4 v[depth];
        auto load_v = [&](int j) {
            const int row = (t.group * 2 + (j / 8) % 2) * 64 + (t.group ^ (j / 16)) * 32;
            v[j % depth] = read_paired_matrix<true>(base + 8 * row + (j % 4) * 2 + (j / 4) % 2, 128, 64);
        };
        // Issue V while the partner's peak and exponentials are pending.
        constexpr int early = Pro ? 3 : 0;
        #pragma unroll
        for (int j = 0; j < early; ++j) load_v(j);

        // Strict online softmax over the full K32. The finite initial center
        // yields zero probabilities even for a completely masked prefix.
        float alpha[2];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const float m = fmaxf(maximum[g], fmaxf(peak[g], peer[g]) * p.scale_softmax_log2);
            alpha[g] = exp2f(maximum[g] - m);
            maximum[g] = m;
            sum[g] *= alpha[g];
        }
        uint4 prob[2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = exp2f(__fmul_rn(scores[2 * j], p.scale_softmax_log2) - maximum[j % 2]);
            const float y = exp2f(__fmul_rn(scores[2 * j + 1], p.scale_softmax_log2) - maximum[j % 2]);
            reinterpret_cast<__ppu_bfloat162 *>(prob)[j] = FLASH_MLA_FLOAT22BF162_RN(make_float2(x, y));
            sum[j % 2] += x + y;
        }
        cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(s.probabilities + t.tid), prob);
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[n][i] *= alpha[(i / 2) % 2];
        }

        #pragma unroll
        for (int j = early; j < depth; ++j) load_v(j);
        cute::for_each(cute::make_seq<32>{}, [&](auto index) {
            constexpr int j = decltype(index)::value;
            if constexpr (j == (Pro ? 12 : 9)) {
                t.sync();
                cutlass::arch::shared_load<16>(prob + 1, cute::cast_smem_ptr_to_uint(s.probabilities + t.peer));
            }
            bf16_mma(acc[j % 16], prob[j / 16], v[j % depth]);
            // All remaining V operands are resident. Only the two shared
            // banks need ordering here. Keep the global prefetch in flight.
            if constexpr (j == 32 - depth)
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, Plan::kThreads);
            if constexpr (j + depth < 32) load_v(j + depth);
        });
    }
}

template<class Params>
__device__ __forceinline__ void store(const Params &p, int query, const Lane &t, Plan &s,
                                      float (&acc)[16][8], float (&maximum)[2], float (&sum)[2]) {
    constexpr unsigned full = 0xffffffffu;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        sum[g] += __shfl_xor_sync(full, sum[g], 1);
        sum[g] += __shfl_xor_sync(full, sum[g], 2);
        if (t.group == 1 && (t.lane & 3) == 0) s.stats[t.head + 8 * g] = sum[g];
    }
    t.sync();
    auto frag = paired::output_fragment(&acc[0][0]);
    if (t.group == 0) {
        float unused;
        #pragma unroll
        for (int g = 0; g < 2; ++g)
            write_head_normalizer<false, true, false>(p, query, maximum[g], sum[g], s.stats,
                s.stats + kRows, t.head + 8 * g, 0, t.lane, unused);
    } else if (p.token_positions) {
        // Overlap group==1 inverse O-RoPE with group==0 write_head_normalizer (linear in inv_sum).
        #pragma unroll
        for (int c = 24; c < 32; ++c) {
            const int pair = (c - 24) * 4 + (t.lane & 3);
            const float cos_v = s.rope[pair];
            const float sin_v = -s.rope[pair + 32];
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const auto xy = splitkv::apply_rope(make_float2(frag(0, g, c), frag(1, g, c)), cos_v, sin_v);
                frag(0, g, c) = xy.x;
                frag(1, g, c) = xy.y;
            }
        }
    }
    t.sync();

    const float inv_sum[2] = {s.stats[kRows + t.head], s.stats[kRows + t.head + 8]};
    if (!p.token_positions) {
        auto *dst = reinterpret_cast<uint32_t *>(
            static_cast<Element *>(p.o_ptr) + int64_t(query) * p.o_batch_stride);
        const int base_word = t.head * 256 + t.group * 128 + (t.lane & 3) * 4;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const float inv = inv_sum[g];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
                __ppu_sched_bound();
#endif
                uint32_t v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = k * 4 + j;
                    const auto bf2 = FLASH_MLA_FLOAT22BF162_RN(
                        make_float2(frag(0, g, c) * inv, frag(1, g, c) * inv));
                    v[j] = cutlass::platform::bit_cast<uint32_t>(bf2);
                }
                paired::transpose4_lane(v, t.lane);
                *reinterpret_cast<uint4 *>(dst + base_word + g * 2048 + k * 16) =
                    make_uint4(v[0], v[1], v[2], v[3]);
            }
        }
        return;
    }
    float peak[2];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        float hmax = 0.f;
        #pragma unroll
        for (int c = 0; c < 32; ++c)
            hmax = fmaxf(hmax, fmaxf(fabsf(frag(0, g, c)), fabsf(frag(1, g, c))));
        float lp = fmaxf(1e-4f, hmax * inv_sum[g]);
        lp = fmaxf(lp, __shfl_xor_sync(full, lp, 1));
        lp = fmaxf(lp, __shfl_xor_sync(full, lp, 2));
        lp = fmaxf(lp, __shfl_xor_sync(full, lp, 4));
        lp = fmaxf(lp, __shfl_xor_sync(full, lp, 8));
        lp = fmaxf(lp, __shfl_xor_sync(full, lp, 16));
        peak[g] = lp;
    }
    auto *peaks = reinterpret_cast<float2 *>(s.stats + 2 * kRows);
    if (t.lane == 0) peaks[t.warp] = make_float2(peak[0], peak[1]);
    t.sync();
    const float2 other = peaks[t.warp ^ 4];
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    __ppu_sched_bound();
#endif
    const unsigned first_group = unsigned(query) * 8 + 2 * t.m;
    auto *dst = reinterpret_cast<uint16_t *>(p.out_fp8) + first_group * 2048;
    const int head_off = (t.lane / 4) * 16 + (t.lane & 3) * 4;
    const float scale0 = fused::output::quant_scale(
        fmaxf(peak[0], other.x), fused::core_attn::OutputFormat::FP8, p.round_sf);
    const float scale1 = fused::output::quant_scale(
        fmaxf(peak[1], other.y), fused::core_attn::OutputFormat::FP8, p.round_sf);
    if (t.group == 0 && t.lane == 0) {
        *reinterpret_cast<uint2 *>(p.out_sf + first_group) =
            make_uint2(__float_as_uint(scale0), __float_as_uint(scale1));
    }
    const float inv[2] = {__fdividef(inv_sum[0], scale0), __fdividef(inv_sum[1], scale1)};
    // Pack g=0 (lo16) and g=1 (hi16) FP8 pairs into one 32-bit word before transpose4_lane
    // to halve shuffles (64->32), halve csel (192->96), and eliminate u16->u32 zero-extends!
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
        __ppu_sched_bound();
#endif
        uint32_t w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = k * 4 + j;
            uint32_t packed;
            asm("{ .reg .b16 lo, hi; "
                "ppu.cvt.rtte.satfinite.e4m3x2.f32 lo, %1, %2; "
                "ppu.cvt.rtte.satfinite.e4m3x2.f32 hi, %3, %4; "
                "ppu.mov.b32 %0, {lo, hi}; }"
                : "=r"(packed)
                : "f"(frag(1, 0, c) * inv[0]), "f"(frag(0, 0, c) * inv[0]),
                  "f"(frag(1, 1, c) * inv[1]), "f"(frag(0, 1, c) * inv[1]));
            w[j] = packed;
        }
        paired::transpose4_lane(w, t.lane);
        const uint2 out0 = make_uint2(__byte_perm(w[0], w[1], 0x5410u), __byte_perm(w[2], w[3], 0x5410u));
        const uint2 out1 = make_uint2(__byte_perm(w[0], w[1], 0x7632u), __byte_perm(w[2], w[3], 0x7632u));
        const int off = (t.group * 8 + k) * 128 + head_off;
        *reinterpret_cast<uint2 *>(dst + off) = out0;
        *reinterpret_cast<uint2 *>(dst + 2048 + off) = out1;
    }
}
} // namespace k32

template<class T>
__device__ __forceinline__ void run_query_k32(const typename T::FusedParams &p, int query, char *storage) {
    auto &s = *reinterpret_cast<HeadSplitK32Plan *>(storage);
    const k32::Lane t{};
    // Issue the main index and per-request lengths before staging Q.
    const int token = t.tid < p.topk
        ? __ldg(p.indices_ptr + int64_t(query) * p.indices_batch_stride + t.tid) : -1;
    const int batch = query / p.q_orig;
    const int len = p.topk_len_ptr ? __ldg(p.topk_len_ptr + batch) : p.topk;
    const bool has_extra = p.extra_topk > 0;
    const int extra = has_extra ? (p.extra_topk_len_ptr ? __ldg(p.extra_topk_len_ptr + batch) : p.extra_topk) : 0;
    const bool plain = !p.token_positions;
    // Stage ALL 64 KiB of Q FIRST (without stalling on token_positions!), then RoPE, then single commit.
    if (plain) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass)
            stage_plain_q<T>(p, query, s.tiles, t.tid + pass * T::NUM_THREADS, kHeadDim);
    } else {
        const auto *q = reinterpret_cast<const Element *>(p.q_ptr) + int64_t(query) * p.stride_q_s_q;
        const int q_head = (t.tid >> 1) & 63;
        const int sub_lo = (t.tid >> 7) * 16 + (t.tid & 1) * 8;
        auto *out_lo = s.tiles + T::q_offset(q_head, sub_lo);
        auto *out_hi = s.tiles + T::q_offset(q_head, sub_lo + 32);
        const auto *in_base = q + t.tid * 8;
        #pragma unroll
        for (int cube = 0; cube < kHeadDim / 64; ++cube) {
            const int off = cube * (kRows * 64);
            copy_async<7>(out_lo + off, in_base + off);
            copy_async<7>(out_hi + off, in_base + off + 2048);
        }
        if (t.tid < 64) {
            const int pos = __ldg(p.token_positions + query);
            const auto *rope = p.cos_sin_cache + int64_t(pos) * 64;
            if ((reinterpret_cast<uintptr_t>(rope) & 15) == 0) {
                if (t.tid < 16) copy_async<1>(s.rope + 4 * t.tid, rope + 4 * t.tid);
            } else {
                s.rope[t.tid] = __ldg(rope + t.tid);
            }
        }
    }
    FLASH_MLA_PIPE_COMMIT();

    const int clamped_len = min(max(len, 0), p.topk);
    const int main_steps = !has_extra
        ? max(1, (clamped_len + 31) / 32)
        : (p.topk == 128 ? 4 : (min(max(len, 128), 256) + 31) / 32);
    if (p.page_block_size == 128)
        k32::prepare<128>(s, 0, token, t.tid, max(64, main_steps * 32), clamped_len, p.num_blocks * 128);
    else
        k32::prepare<256>(s, 0, token, t.tid, max(64, main_steps * 32), clamped_len, p.num_blocks * 256);
    int extra_len = 0;
    if (has_extra) {
        const auto *extra_ids = p.extra_indices_ptr + int64_t(query) * p.extra_indices_batch_stride;
        int tokens[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = t.tid + i * T::NUM_THREADS;
            tokens[i] = slot < p.extra_topk ? __ldg(extra_ids + slot) : -1;
        }
        extra_len = min(max(extra, 0), p.extra_topk);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = t.tid + i * T::NUM_THREADS;
            if (p.extra_page_block_size == 2)
                k32::prepare<2>(s, main_steps * 32, tokens[i], slot, p.extra_topk, extra_len, p.extra_num_blocks * 2);
            else
                k32::prepare<64>(s, main_steps * 32, tokens[i], slot, p.extra_topk, extra_len, p.extra_num_blocks * 64);
        }
    }
    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, T::NUM_THREADS);
    alignas(16) float acc[16][8] = {};
    float maximum[2] = {kInitialCenter, kInitialCenter}, sum[2] = {};
    if (p.extra_topk > 512)
        k32::mainloop<true, T>(p, s, t, acc, maximum, sum, main_steps, extra_len);
    else
        k32::mainloop<false, T>(p, s, t, acc, maximum, sum, main_steps, extra_len);
    k32::store(p, query, t, s, acc, maximum, sum);
}

template<typename T, bool PreloadCaScales, bool AlignedQueryInputs, bool DeeperQkPipeline,
         bool SmallCaSingleTail>
__device__ __forceinline__ void run_query(
    const typename T::FusedParams &p, int query, char *wksp_buf) {
    run_query_impl<T, PreloadCaScales, AlignedQueryInputs, DeeperQkPipeline,
                   SmallCaSingleTail, false>(p, query, wksp_buf);
}
#endif

}  // namespace flashmla::dsa::hs64::head_split

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

template<bool Norm, bool ExtraFP4, int MainCapacity, flashmla::dsa::hs64::Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale, bool Generic = false,
         bool HasExtra = true, bool SwaPairedSoftmax = false>
struct FusedHs64PackedTraits
    : FusedHs64Traits<Norm, std::conditional_t<ExtraFP4,
        flashmla::dsa::hs64::Hs64PackedDecode<MainCapacity, Worklist, Arch, FloatKV>,
        flashmla::dsa::hs64::Hs64PackedFp8ExtraWorklist<MainCapacity, Worklist>>,
        ExtraFP4 || (!Norm && MainCapacity == 128 &&
            Worklist != flashmla::dsa::hs64::Hs64Worklist::Batch), false, PerTokenScale> {
    static_assert(Arch == 89 || (!Norm && ExtraFP4 && MainCapacity == 128 && !PerTokenScale));
    static constexpr bool kGenericPacked = Generic;
    static constexpr bool kPackedHasExtra = HasExtra;
    static constexpr bool kSwaPairedSoftmax = SwaPairedSoftmax;
    static constexpr bool kDeferPrefillSink = SwaPairedSoftmax;
    static_assert(!SwaPairedSoftmax || (Arch == 89 && !Norm && ExtraFP4 && FloatKV &&
                  !PerTokenScale && Generic && !HasExtra && MainCapacity == 128 &&
                  Worklist == flashmla::dsa::hs64::Hs64Worklist::Flat));
    // Flat uses 39 CTAs, so its next query always selects the other RoPE slot.
    static constexpr bool kCachePrefillRope =
        Arch == 89 && !Norm && ExtraFP4 && (MainCapacity == 128 || !HasExtra) && PerTokenScale &&
        Worklist == flashmla::dsa::hs64::Hs64Worklist::Flat;
    static constexpr bool kFp8LeaderPrefetch =
        !Norm && !ExtraFP4 && MainCapacity == 128 && Worklist == flashmla::dsa::hs64::Hs64Worklist::Flat;
};


template<typename Packed>
struct FusedHs64ShortSwaTraits : Packed {
    static constexpr bool kSwaAllShort = true;
};

template<typename Packed, bool UseLengths, bool PackedOffsets = false, bool Bf16Output = false,
         bool ExtraFP4 = true, bool VariableTopk = false, bool FixedWidth = false, bool WideCa = false,
         bool StreamCa = WideCa, bool Fp8CaLookahead = false, bool TightPitch = false>
struct FusedHs64HeadSplitWiTraits : Packed {
    static constexpr bool kHeadSplit = true;
    static constexpr bool kSupportsPlain = false;
    static constexpr bool kDualPool256 = false;
    static constexpr bool kUseTopkLengths = UseLengths;
    static constexpr bool kPackedOffsets = PackedOffsets;
    static constexpr bool kHeadSplitBf16Output = Bf16Output;
    static constexpr bool kHeadSplitExtraFP4 = ExtraFP4;
    static constexpr bool kHeadSplitVariableTopk = VariableTopk;
    static constexpr bool kHeadSplitFixedWidth = FixedWidth;
    static constexpr bool kHeadSplitWarpBlock32 =
        FixedWidth || (!ExtraFP4 && !Bf16Output && !Packed::kPerTokenScale && !VariableTopk);
    static constexpr bool kHeadSplitWideCa = WideCa;
    static constexpr bool kHeadSplitStreamCa = StreamCa;
    static constexpr bool kHeadSplitFp8CaLookahead = Fp8CaLookahead;
    static constexpr bool kHeadSplitTightPitch = TightPitch;
    static constexpr bool kHeadSplitCaTailPublish = false;
    static constexpr bool kHeadSplitDirectFirstCaB = false;
    static constexpr bool kHeadSplitDirectCaPipeline = false;
    static constexpr bool kHeadSplitStrictOnline = false;
    static constexpr bool kHeadSplitRegisterCaIndex = false;
    static constexpr bool kHeadSplitRotateDirectEarly = false;
    static constexpr int kNeighborCtas = 1;
    static constexpr bool kDirectBlockPairs = false;
    static constexpr bool kBranchlessBlock32 = false;
    static constexpr int kHeadSplitDirectValueLead = 6;
    static constexpr int kHeadSplitDirectCaValueLead = 4;
    static constexpr int kHeadSplitNarrowValueLead = 3;
    static constexpr bool kHeadSplitSplitPvLoop = false;
    static constexpr int kHeadSplitCustomPrefixA = 0;
    static constexpr bool kHeadSplitDirectStrictVote = false;
    static constexpr bool kHeadSplitPreloadFirstP = false;
    static constexpr bool kHeadSplitEarlyPvBLoadP = false;
    static constexpr bool kHeadSplitRegBHighCg = false;
    static constexpr int  kHeadSplitExactHeadroom = 4;
    static constexpr bool kHeadSplitSwa256 = false;
    static constexpr bool kHeadSplitPreloadCa = false;
    static constexpr bool kHeadSplitInterleaveSwa = false;
    static constexpr bool kHeadSplitRegBHigh = false;
    static constexpr bool kHeadSplitPipeExpand = false;
    static constexpr bool kHeadSplitSlimPre = false;
    static constexpr bool kHeadSplitWideDeeper = false;
    static constexpr int  kHeadSplitWideBucketGiB = 80;
    static constexpr bool kHeadSplitWideBucketAll = false;
    static constexpr int  kHeadSplitCaPolicy = 0;
    static constexpr bool kHeadSplitMicroTune = false;
    static constexpr int  kHeadSplitQkbShift = 0;
    static constexpr int  kHeadSplitRegIssueC = 5;
    static constexpr bool kHeadSplitScopedInterQuery = false;
    static constexpr bool kHeadSplitFusedNorm = false;
    static constexpr bool kHeadSplitPipeWideQka = false;
    static constexpr int  kHeadSplitWideQkbShift = 0;
    static_assert(!TightPitch || WideCa);
    static_assert(!Bf16Output || !Packed::kPerTokenScale);
};

template<typename Base>
struct FusedHs64DirectFirstCaBTraits : Base {
    static constexpr bool kHeadSplitDirectFirstCaB = true;
    static constexpr bool kHeadSplitDirectCaPipeline = !Base::kPackedOffsets;
    static constexpr bool kHeadSplitScopedInterQuery = true;
};

template<typename Base>
struct FusedHs64CaTailPublishTraits : Base {
    static constexpr bool kHeadSplitCaTailPublish = true;
};

template<typename Base>
struct FusedHs64SplitSwa256Traits : Base {
    static constexpr bool kHeadSplitSwa256 = true;
};

template<typename Base>
struct FusedHs64Fp8NarrowTraits : Base {
    static constexpr bool kHeadSplitPreloadCa = true;
    static constexpr bool kHeadSplitInterleaveSwa = true;
    static constexpr bool kHeadSplitRegBHigh = true;
    static constexpr bool kHeadSplitPipeExpand = true;
    static constexpr bool kHeadSplitSlimPre = true;
    static constexpr int  kHeadSplitCaPolicy = 3;
    static constexpr bool kHeadSplitMicroTune = true;
    static constexpr int  kHeadSplitQkbShift = 3;
    static constexpr int  kHeadSplitRegIssueC = 0;
    static constexpr bool kHeadSplitScopedInterQuery = true;
    static constexpr bool kHeadSplitFusedNorm = false;
};

template<typename Base, int CaPolicy = 7, int BucketGiB = 0,
         bool SplitPvLoop = false, int PvDepth = 3, int QkbShift = 4,
         bool RegBHigh = false, bool RegBHighCg = false>
struct FusedHs64Fp8WideTraits : Base {
    static constexpr bool kHeadSplitPreloadCa = false;
    static constexpr bool kHeadSplitInterleaveSwa = true;
    static constexpr bool kHeadSplitRegBHigh = RegBHigh;
    static constexpr bool kHeadSplitRegBHighCg = RegBHighCg;
    static constexpr int  kHeadSplitRegIssueC = RegBHigh ? 0 : 5;
    static constexpr bool kHeadSplitPipeExpand = true;
    static constexpr bool kHeadSplitSlimPre = true;
    static constexpr bool kHeadSplitWideDeeper = true;
    static constexpr int  kHeadSplitWideBucketGiB = BucketGiB;
    static constexpr bool kHeadSplitWideBucketAll = false;
    static constexpr int  kHeadSplitCaPolicy = CaPolicy;
    static constexpr bool kHeadSplitMicroTune = true;
    static constexpr bool kHeadSplitScopedInterQuery = true;
    static constexpr bool kHeadSplitFusedNorm = !Base::kPerTokenScale && !Base::kHeadSplitBf16Output;
    static constexpr bool kHeadSplitPipeWideQka = true;
    static constexpr int  kHeadSplitWideQkbShift = QkbShift;
    static constexpr bool kHeadSplitSplitPvLoop = SplitPvLoop;
    static constexpr int  kHeadSplitNarrowValueLead = PvDepth;
    static constexpr int  kHeadSplitCustomPrefixA = SplitPvLoop ? 3 : 0;
    static constexpr bool kHeadSplitDirectStrictVote = SplitPvLoop;
    static constexpr bool kHeadSplitPreloadFirstP = SplitPvLoop;
    static constexpr bool kHeadSplitEarlyPvBLoadP = SplitPvLoop;
};

template<typename Base, int Headroom = 4>
struct FusedHs64ExactOnlineTraits : Base {
    static constexpr bool kHeadSplitStrictOnline = true;
    static constexpr int  kHeadSplitExactHeadroom = Headroom;
    static constexpr bool kHeadSplitFusedNorm = !Base::kPerTokenScale && !Base::kHeadSplitBf16Output;
};

template<typename Base, int ValLead = 6, bool FusedNorm = Base::kHeadSplitFusedNorm>
struct FusedHs64PeakValueLeadTraits : Base {
    static constexpr int kHeadSplitDirectValueLead = ValLead;
    static constexpr int kHeadSplitDirectCaValueLead = ValLead;
    static constexpr bool kHeadSplitRotateDirectEarly = true;
    static constexpr bool kHeadSplitFusedNorm = FusedNorm;
};

template<typename Base>
struct FusedHs64FusedNormTraits : Base {
    static constexpr bool kHeadSplitFusedNorm = true;
};

template<typename Base>
struct FusedHs64RegisterCaIndexTraits : Base {
    static constexpr bool kHeadSplitRegisterCaIndex = true;
};

template<typename Base>
struct FusedHs64DirectBlockPairTraits : Base {
    static constexpr bool kDirectBlockPairs = true;
};

template<typename Base>
struct FusedHs64BranchlessBlock32Traits : Base {
    static constexpr bool kBranchlessBlock32 = true;
};

template<typename Base>
struct FusedHs64UnfusedNormTraits : Base {
    static constexpr bool kHeadSplitFusedNorm = false;
};

template<typename Base, int Width = 3>
struct FusedHs64NeighborCtaTraits : Base {
    static constexpr int kNeighborCtas = Width;
};

}

namespace flashmla::dsa::hs64 {

template<typename Packed>
inline constexpr int kPackedMain<
    fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64ShortSwaTraits<Packed>> = kPackedMain<Packed>;

template<typename Base>
inline constexpr int kPackedMain<
    fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64DirectFirstCaBTraits<Base>> = kPackedMain<Base>;

template<typename Packed>
inline constexpr Hs64Worklist kWorklist<
    fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64ShortSwaTraits<Packed>> = kWorklist<Packed>;

template<bool Norm, bool ExtraFP4, int MainCapacity, Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale, bool Generic, bool HasExtra, bool SwaPairedSoftmax>
inline constexpr int kPackedMain<fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist, Arch, FloatKV, PerTokenScale, Generic, HasExtra, SwaPairedSoftmax>> = MainCapacity;

template<bool Norm, bool ExtraFP4, int MainCapacity, Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale, bool Generic, bool HasExtra, bool SwaPairedSoftmax>
inline constexpr Hs64Worklist kWorklist<fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist, Arch, FloatKV, PerTokenScale, Generic, HasExtra, SwaPairedSoftmax>> = Worklist;
template<typename Packed, bool UseLengths, bool PackedOffsets, bool Bf16Output,
         bool ExtraFP4, bool VariableTopk, bool FixedWidth, bool WideCa, bool StreamCa, bool Fp8CaLookahead, bool TightPitch>
inline constexpr int kPackedMain<
    fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64HeadSplitWiTraits<
        Packed, UseLengths, PackedOffsets, Bf16Output, ExtraFP4, VariableTopk, FixedWidth, WideCa, StreamCa, Fp8CaLookahead, TightPitch>> =
        kPackedMain<Packed>;
template<typename Packed, bool UseLengths, bool PackedOffsets, bool Bf16Output,
         bool ExtraFP4, bool VariableTopk, bool FixedWidth, bool WideCa, bool StreamCa, bool Fp8CaLookahead, bool TightPitch>
inline constexpr Hs64Worklist kWorklist<
    fused_norm_rope_attn_rope_cast_fwd::core_attn::FusedHs64HeadSplitWiTraits<
        Packed, UseLengths, PackedOffsets, Bf16Output, ExtraFP4, VariableTopk, FixedWidth, WideCa, StreamCa, Fp8CaLookahead, TightPitch>> =
        Hs64Worklist::Single;


}

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

template<int Arch>
inline constexpr int kFusedHs64PackedSmCount = Arch == 80 ? 20 : 39;
inline constexpr int kFusedHs64MediumQueriesPerCta = 22;

// Both V4 entry points pass the same length-aware head-split parameters.
using V4Hs64WithExtra = FusedHs64HeadSplitWiTraits<
    FusedHs64PackedTraits<false, true, 128, flashmla::dsa::hs64::Hs64Worklist::Flat, 89, true, true>,
    true, false, false, false>;

struct V4Hs64K32 : V4Hs64WithExtra {
    using SharedMemoryPlan = flashmla::dsa::hs64::head_split::HeadSplitK32Plan;
    static constexpr int NUM_THREADS = SharedMemoryPlan::kThreads;

    static bool supports(const FusedParams &p, int grid_rows) {
        // The 256-thread schedule is specific to V4 CSA and HCA two-token
        // pages. Small grids and V4.1 keep their original 512-thread code.
        const bool csa = p.extra_page_block_size == 64;
        const bool hca = p.extra_page_block_size == 2;
        if ((!csa && !hca) || (p.topk != 128 && p.topk != 256) || p.page_block_size != p.topk ||
            p.k_row_stride != 584 || p.extra_k_row_stride != 584)
            return false;
        if (csa ? (p.extra_topk != 512 && p.extra_topk != 1024)
                : (p.extra_topk < 64 || p.extra_topk > 1024 || (p.extra_topk & 63) != 0))
            return false;
        const int main_pitch = p.topk * 585;
        const int extra_pitch = hca ? 1728 : 64 * 585;
        const auto alignment = reinterpret_cast<uintptr_t>(p.q_ptr) |
            reinterpret_cast<uintptr_t>(p.k_ptr) | reinterpret_cast<uintptr_t>(p.extra_k_ptr);
        const bool packed = p.token_positions
            ? p.output_format == OutputFormat::FP8 && !p.enable_q_norm && p.cos_sin_cache &&
              p.out_sf && p.stride_out_sf_token == 8 && p.stride_out_sf_group == 1 &&
              p.stride_out_sf_word == 1
            : p.o_row_stride == 512 && p.o_batch_stride == 64 * 512;
        return p.k_batch_stride == main_pitch && p.extra_k_batch_stride == extra_pitch &&
            p.num_blocks > 0 && p.num_blocks <= INT_MAX / (main_pitch / 4) &&
            p.extra_num_blocks > 0 && p.extra_num_blocks <= INT_MAX / (extra_pitch / 4) &&
            p.k_ptr && p.extra_k_ptr && p.indices_ptr && p.extra_indices_ptr && p.q_orig > 0 &&
            p.q_row_stride == 512 && p.q_batch_stride == 64 * 512 && (alignment & 15) == 0 &&
            p.b >= 8 * kFusedHs64PackedSmCount<89> && p.b <= 65535 && p.b == grid_rows && packed;
    }

    static bool supports_swa(const FusedParams &p) {
        if (p.extra_topk > 0 || (p.topk != 128 && p.topk != 256) ||
            (p.page_block_size != 128 && p.page_block_size != 256) ||
            p.k_row_stride != 584)
            return false;
        const int main_pitch = p.page_block_size * 585;
        if (p.k_batch_stride != main_pitch ||
            p.num_blocks <= 0 || p.num_blocks > INT_MAX / (main_pitch / 4) ||
            !p.k_ptr || !p.indices_ptr || p.q_orig <= 0 ||
            p.b < 1 || p.b > 65535 ||
            (p.topk == 128 && p.b <= kFusedHs64PackedSmCount<89>))
            return false;
        const auto alignment = reinterpret_cast<uintptr_t>(p.q_ptr) |
            reinterpret_cast<uintptr_t>(p.k_ptr);
        if ((alignment & 15) != 0) return false;
        if (p.token_positions) {
            return p.output_format == OutputFormat::FP8 && !p.enable_q_norm && p.cos_sin_cache &&
                p.out_sf && p.stride_out_sf_token == 8 && p.stride_out_sf_group == 1 &&
                p.stride_out_sf_word == 1 && (p.stride_q_s_q % 8) == 0 &&
                (reinterpret_cast<uintptr_t>(p.out_fp8) & 15) == 0;
        }
        return p.q_row_stride == 512 && p.o_row_stride == 512 &&
            (p.q_batch_stride % 8) == 0 && (p.o_batch_stride % 8) == 0 &&
            (reinterpret_cast<uintptr_t>(p.o_ptr) & 15) == 0;
    }

    static int swa_grid_rows(const FusedParams &p) {
        return p.b;
    }
};

enum class Hs64QueryOrder { Linear, FullStripe, TwoWaveStripe, FourWaveStripe, FullStripeWithCaScales, ClusteredWithCaScales, PairedFourWaveStripe, QuadFourWaveStripe, PairedLinear, CaScalesWithSingleTail, LongBalancedQueryRanges, MediumTwoWaveStripe, BalancedQueryRanges, UpperTwoWaveRanges, UpperFourWaveRanges, WidePairedWithSingleTail, SmallCaTwoWaveRanges, WaveStrided8W };

template<typename T, Hs64QueryOrder Order = Hs64QueryOrder::Linear, bool AlignedQueryInputs = false>
__global__ void __launch_bounds__((std::is_same_v<T, V4Hs64K32> ? 256 : 512), 1, 1)
fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel(
    __grid_constant__ const typename T::FusedParams params) {
#if ACOMPUTE_VERSION == 10000 || ACOMPUTE_VERSION >= 10500
    if constexpr (std::is_same_v<T, V4Hs64K32>) {
#if ACOMPUTE_VERSION >= 10500
        extern __shared__ char storage[];
        flashmla::dsa::hs64::head_split::run_query_k32<T>(params, blockIdx.z, storage);
#endif
    } else if constexpr (T::kArch == (ACOMPUTE_VERSION == 10000 ? 80 : 89)) {
#if ACOMPUTE_VERSION >= 10500
        if constexpr (flashmla::dsa::hs64::kHs64HeadSplit<T>) {
            constexpr bool kWindowRange = !T::kPackedHasExtra && Order == Hs64QueryOrder::UpperTwoWaveRanges;
            constexpr bool kDraftRange = T::kHeadSplitSwa256 && Order == Hs64QueryOrder::Linear;
            if constexpr ((kWindowRange || kDraftRange) && T::kPerTokenScale && !T::kPackedOffsets) {
                // Assign contiguous ranges so adjacent queries can share decoded KV.
                extern __shared__ char wksp_buf[];
                constexpr int kCores = kFusedHs64PackedSmCount<T::kArch>;
                const int block = blockIdx.z;
                const int rows = params.b / kCores;
                const int remainder = params.b % kCores;
                int begin = block * rows + min(block, remainder);
                flashmla::dsa::hs64::head_split::SwaRowState previous;
                previous.end = begin + rows + (block < remainder);
                if constexpr (kDraftRange) {
                    if (params.b <= 3 * kCores) {
                        int first, span, role;
                        if (params.b % 3 == 0) {
                            const int requests = params.b / 3;
                            const int stripe = block < requests ? 0 : (block < 2 * requests ? 1 : 2);
                            first = 3 * (block - stripe * requests);
                            span = params.b < 2 * kCores ? 2 : 3;
                            role = span == 2 && stripe ? 3 - stripe : stripe;
                        } else {
                            // 2 * kCores < b <= 3 * kCores (b % 3 != 0): 39 contiguous balanced groups
                            // of 2 or 3 rows so q_len=4/5 batches reuse KV without crossing the 39-CU wave.
                            const int rem = params.b - 2 * kCores;
                            const int stripe = block < kCores ? 0 : (block < 2 * kCores ? 1 : 2);
                            const int group = block - stripe * kCores;
                            first = group * 2 + min(group, rem);
                            span = 2 + (group < rem);
                            role = stripe;
                        }
                        begin = first + role;
                        previous.end = begin + (role == 0 ? span : 1);
                        // Spare CTAs own individual rows only when a wide row
                        // in the group would prevent reuse of the two KV banks.
                        if (role < span && params.topk_len_ptr && params.extra_topk > 16) {
                            const int offset = min(int(threadIdx.x & 31), span - 1);
                            previous.group_length = __ldg(params.topk_len_ptr + first + offset);
                            if (role != 0 && __all_sync(0xffffffffu, previous.group_length <= 144)) return;
                        }
                    }
                }
                #pragma unroll 1
                for (int row = begin; row < previous.end; ++row) {
                    flashmla::dsa::hs64::head_split::run_query_impl<T, false, AlignedQueryInputs, false, kWindowRange>(
                        params, row, wksp_buf, nullptr, nullptr, &previous);
                }
                return;
            } else if constexpr (Order == Hs64QueryOrder::WaveStrided8W ||
                          Order == Hs64QueryOrder::PairedFourWaveStripe ||
                          Order == Hs64QueryOrder::LongBalancedQueryRanges ||
                          Order == Hs64QueryOrder::MediumTwoWaveStripe ||
                          Order == Hs64QueryOrder::BalancedQueryRanges ||
                          Order == Hs64QueryOrder::UpperTwoWaveRanges ||
                          Order == Hs64QueryOrder::UpperFourWaveRanges ||
                          Order == Hs64QueryOrder::QuadFourWaveStripe || Order == Hs64QueryOrder::PairedLinear ||
                          Order == Hs64QueryOrder::WidePairedWithSingleTail ||
                          Order == Hs64QueryOrder::SmallCaTwoWaveRanges) {
                extern __shared__ char wksp_buf[];
                constexpr int kCores = kFusedHs64PackedSmCount<T::kArch>;
                constexpr bool strided = Order == Hs64QueryOrder::WaveStrided8W;
                int first, last;
                if constexpr (strided) {
                    static_assert(T::kHeadSplitStrictOnline);
                    const int waves = max(1, int(gridDim.z) / kCores);
                    const int wave = blockIdx.z / kCores;
                    first = (params.b * wave) / waves + blockIdx.z % kCores;
                    last = (params.b * (wave + 1)) / waves;
                } else if constexpr (Order == Hs64QueryOrder::BalancedQueryRanges ||
                              Order == Hs64QueryOrder::LongBalancedQueryRanges ||
                              Order == Hs64QueryOrder::UpperTwoWaveRanges ||
                              Order == Hs64QueryOrder::UpperFourWaveRanges ||
                              Order == Hs64QueryOrder::SmallCaTwoWaveRanges) {
                    constexpr int kWaves = Order == Hs64QueryOrder::UpperFourWaveRanges ? 4
                        : (Order == Hs64QueryOrder::LongBalancedQueryRanges ? 3
                           : (Order == Hs64QueryOrder::UpperTwoWaveRanges ||
                              Order == Hs64QueryOrder::SmallCaTwoWaveRanges ? 2 : 1));
                    constexpr int kGroups = kWaves * kCores;
                    const int core = blockIdx.z;
                    constexpr int width = T::kNeighborCtas;
                    static_assert(kGroups % width == 0);
                    constexpr int clusters = kGroups / width;
                    const int cluster = core / width;
                    const int rows = params.b / clusters;
                    const int remainder = params.b % clusters;
                    const int start = cluster * rows + min(cluster, remainder);
                    // Neighboring CTAs visit adjacent queries simultaneously. Each
                    // CTA advances only a few rows, retaining request-local KV reuse.
                    first = start + core % width;
                    last = start + rows + (cluster < remainder);
                } else if constexpr (Order == Hs64QueryOrder::WidePairedWithSingleTail) {
                    const uint32_t cta = blockIdx.x * gridDim.z + blockIdx.z;
                    const uint32_t full_pairs = params.b / (2 * kCores) * kCores;
                    const bool tail = cta >= full_pairs;
                    const uint32_t first_row = tail ? cta + full_pairs : 2 * cta;
                    if (first_row >= static_cast<uint32_t>(params.b)) return;
                    first = first_row;
                    last = first + (tail ? 1 : 2);
                } else {
                    constexpr bool kMediumTile = Order == Hs64QueryOrder::MediumTwoWaveStripe;
                    constexpr int kQueries = kMediumTile ? kFusedHs64MediumQueriesPerCta
                        : (Order == Hs64QueryOrder::QuadFourWaveStripe ? 4 : 2);
                    const int index = blockIdx.z;
                    const int task = [&] {
                        if constexpr (Order == Hs64QueryOrder::PairedLinear) {
                            return static_cast<int>(blockIdx.x * gridDim.z + blockIdx.z);
                        } else {
                            constexpr int kGroup = (kMediumTile ? 2 : 4) * kCores;
                            const int tasks = (params.b + kQueries - 1) / kQueries;
                            const int start = index / kGroup * kGroup;
                            const int rows = min(kGroup, tasks - start);
                            const int local = index - start;
                            const int stripe = local % kCores;
                            const int step = local / kCores;
                            return start + stripe * (rows / kCores) + min(stripe, rows % kCores) + step;
                        }
                    }();
                    if constexpr (Order == Hs64QueryOrder::PairedLinear) {
                        if (task > (params.b - 1) / kQueries) return;
                    }
                    first = task * kQueries;
                    last = first + min(kQueries, params.b - first);
                }
                constexpr bool kDeeperPipeline = T::kHeadSplitFp8CaLookahead && (!T::kHeadSplitWideCa || T::kHeadSplitWideDeeper) && !T::kHeadSplitDirectCaPipeline;
                constexpr bool kPreloadCaScales = Order == Hs64QueryOrder::SmallCaTwoWaveRanges || T::kHeadSplitPreloadCa;
                constexpr bool kDeferLse = Order == Hs64QueryOrder::UpperTwoWaveRanges && !T::kHeadSplitDirectCaPipeline && !T::kHeadSplitPipeExpand;
                // Reuse the same HeadSplit pipeline for a stripe or a contiguous
                // range. Only the next-query stride and barrier scope differ.
                constexpr int step = strided ? kCores : (T::kHeadSplitStrictOnline ? T::kNeighborCtas : 1);
                #pragma unroll 1
                for (int query = first; query < last; query += step) {
                    flashmla::dsa::hs64::head_split::run_query_impl<
                        T, kPreloadCaScales, true, kDeeperPipeline, kDeferLse, T::kHeadSplitStrictOnline>(
                            params, query, wksp_buf);
                    if (query + step < last) {
                        if constexpr (strided || Order == Hs64QueryOrder::UpperTwoWaveRanges || T::kHeadSplitScopedInterQuery)
                            flashmla::dsa::hs64::hs64_scoped_barrier_sync<
                                flashmla::dsa::hs64::Hs64BarrierScope::Shared>(0, T::NUM_THREADS);
                        else
                            __syncthreads();
                    }
                }
                return;
            } else if constexpr (Order == Hs64QueryOrder::ClusteredWithCaScales ||
                                 Order == Hs64QueryOrder::CaScalesWithSingleTail) {
                extern __shared__ char wksp_buf[];
                // When the last wave fills all SMs, assign one query per CTA in that wave.
                constexpr int kCores = kFusedHs64PackedSmCount<T::kArch>;
                const int task = blockIdx.z;
                const int full_pairs = params.b / (2 * kCores) * kCores;
                constexpr bool kSingleTail = Order == Hs64QueryOrder::CaScalesWithSingleTail;
                const bool tail = kSingleTail && task >= full_pairs;
                const int first = tail ? task + full_pairs : task * 2;
                const int last = min(first + (tail ? 1 : 2), params.b);
                for (int query = first; query < last; ++query) {
                    flashmla::dsa::hs64::head_split::run_query<T, true, AlignedQueryInputs, true, kSingleTail>(
                        params, query, wksp_buf);
                    if (query + 1 < last) __syncthreads();
                }
                return;
            } else if constexpr (Order == Hs64QueryOrder::Linear &&
                                 (AlignedQueryInputs || T::kHeadSplitStrictOnline)) {
                extern __shared__ char wksp_buf[];
                const uint32_t query = blockIdx.x * gridDim.z + blockIdx.z;
                if (query < static_cast<uint32_t>(params.b)) {
                    if constexpr (T::kHeadSplitStrictOnline) {
                        constexpr bool kDeeperPipeline = AlignedQueryInputs && T::kHeadSplitFp8CaLookahead &&
                            (!T::kHeadSplitWideCa || T::kHeadSplitWideDeeper) && !T::kHeadSplitDirectCaPipeline;
                        flashmla::dsa::hs64::head_split::run_query_impl<
                            T, T::kHeadSplitPreloadCa, AlignedQueryInputs, kDeeperPipeline, false, true>(
                            params, query, wksp_buf);
                    } else {
                        constexpr bool kDeeperPipeline = T::kHeadSplitFp8CaLookahead && !T::kHeadSplitWideCa;
                        flashmla::dsa::hs64::head_split::run_query<T, false, true, kDeeperPipeline>(
                            params, query, wksp_buf);
                    }
                }
                return;
            } else if constexpr (!T::kPackedHasExtra || Order != Hs64QueryOrder::Linear) {
                extern __shared__ char wksp_buf[];
                constexpr int kCores = kFusedHs64PackedSmCount<T::kArch>;
                const int block = blockIdx.z;
                const int query = [&] {
                    int start = 0;
                    int rows = params.b;
                    if constexpr (Order == Hs64QueryOrder::TwoWaveStripe || Order == Hs64QueryOrder::FourWaveStripe) {
                        constexpr int kGroupRows = (Order == Hs64QueryOrder::TwoWaveStripe ? 2 : 4) * kCores;
                        start = block / kGroupRows * kGroupRows;
                        rows = min(kGroupRows, params.b - start);
                    }
                    const int local = block - start;
                    const int stripe = local % kCores;
                    const int step = local / kCores;
                    return start + stripe * (rows / kCores) + min(stripe, rows % kCores) + step;
                }();
                constexpr bool kPreloadCaScales = Order == Hs64QueryOrder::FullStripeWithCaScales;
                constexpr bool kDeeperPipeline = AlignedQueryInputs && !T::kHeadSplitDirectCaPipeline &&
                    (kPreloadCaScales || Order == Hs64QueryOrder::FourWaveStripe ||
                     Order == Hs64QueryOrder::TwoWaveStripe);
                flashmla::dsa::hs64::head_split::run_query<T, kPreloadCaScales,
                    AlignedQueryInputs, kDeeperPipeline>(params, query, wksp_buf);
                return;
            }
        }
#endif
        if constexpr (T::kFusedPackedFp4 && !flashmla::dsa::hs64::kHs64HeadSplit<T>) {
            // Query geometry is fixed, but index storage lengths remain runtime inputs.
            typename T::FusedParams fixed = params;
            fixed.q_orig = 1;
            fixed.seqlen_q = fixed.ngroups = T::kBlockM;
            fixed.h = 1;
            if constexpr (!T::kGenericPacked) {
                fixed.topk = flashmla::dsa::hs64::kPackedMain<T>;
                fixed.extra_topk = 512;
            }
            if constexpr (T::kSwaPairedSoftmax) {
                extern __shared__ char wksp_buf[];
                auto* has_long = reinterpret_cast<int*>(wksp_buf);
                if (threadIdx.x < 32) {
                    bool long_row = fixed.topk > T::kBlockN && fixed.topk_len_ptr == nullptr;
                    if (fixed.topk_len_ptr) {
                        const int stride = gridDim.z;
                        for (int q = blockIdx.z + threadIdx.x * stride; q < fixed.b; q += 32 * stride)
                            long_row |= __ldg(fixed.topk_len_ptr + q) > T::kBlockN;
                    }
                    const unsigned votes = __ballot_sync(0xffffffffu, long_row);
                    if (threadIdx.x == 0) *has_long = votes != 0;
                }
                __syncthreads();
                if (*has_long == 0) {
                    using Short = FusedHs64ShortSwaTraits<T>;
                    flashmla::dsa::hs64::hs64_attention<Short, false>(fixed);
                    return;
                }
            }
            flashmla::dsa::hs64::hs64_attention<T, T::kPackedHasExtra>(fixed);
        } else {
            flashmla::dsa::hs64::hs64_attention<T, T::kHeadDim == 512>(params);
        }
    }
#endif
}

template<typename FusedParams>
static bool has_aligned_hs64_query_inputs(const FusedParams& params) {
    const uint64_t alignment = reinterpret_cast<uintptr_t>(params.q_ptr)
        | (uint64_t(params.stride_q_s_q) * sizeof(cutlass::bfloat16_t))
        | reinterpret_cast<uintptr_t>(params.cos_sin_cache)
        | reinterpret_cast<uintptr_t>(params.extra_indices_ptr)
        | (uint64_t(params.extra_indices_batch_stride) * sizeof(int));
    return params.extra_topk == 512 && (alignment & 15) == 0;
}

template<typename T>
static auto two_wave_fp8_range_kernel(const typename T::FusedParams& params) {
    using TailPublish = FusedHs64CaTailPublishTraits<T>;
    // Use early KV publication with smaller CA pages, where the next
    // async group spans more pages for the same number of tokens.
    if (params.extra_page_block_size <= 128)
        return &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
            TailPublish, Hs64QueryOrder::UpperTwoWaveRanges, true>;
    return &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
        T, Hs64QueryOrder::UpperTwoWaveRanges, true>;
}

template<int Cores>
static bool use_two_wave_fp8_ranges(int queries) {
    const int rows_per_core = (queries + Cores - 1) / Cores;
    const int two_wave_rows = (rows_per_core + 1) / 2 * 2;
    if (queries >= 64 * Cores && queries < 128 * Cores) {
        // Keep nearby queries on the same CTA without adding a row to the longest wave.
        return two_wave_rows == rows_per_core;
    }
    // Two ranges add at most one query per SM over a single range
    // and launch fewer CTAs than the 22-query tiles.
    if (queries >= 128 * Cores && queries < 256 * Cores) return true;
    // At high Q, two waves reduce CTA starts if they leave no more queries on
    // the busiest SM than either of the existing range schedules.
    return queries >= 256 * Cores && two_wave_rows <= (rows_per_core + 2) / 3 * 3;
}

template<int Cores>
static bool use_two_wave_fp8_large_cache(int queries, int page_size, int grouped_stripe_rows) {
    if (page_size > 128) return false;
    const int pair_tail = queries % (2 * Cores);
    // Contiguous ranges distribute a partial paired wave across all cores.
    return (queries < grouped_stripe_rows && pair_tail > 0 && pair_tail <= Cores) ||
        (queries >= 128 * Cores && queries < 256 * Cores);
}

template<typename T, auto Kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<T>,
         bool CacheSmemAttribute = false>
static void launch_fused_hs64_wi(
    const typename T::FusedParams& params, int grid_rows, hggcStream_t stream) {
    if constexpr (std::is_same_v<T, V4Hs64WithExtra>) {
        if (V4Hs64K32::supports(params, grid_rows)) {
            launch_fused_hs64_wi<V4Hs64K32>(params, grid_rows, stream);
            return;
        }
    }
    // Keep the second resident K32 CTA on the same TSM group boundary.
    // Only round the allocation stride, leaving all CuTe tile offsets intact.
    constexpr size_t plan_bytes = sizeof(typename T::SharedMemoryPlan);
    constexpr size_t bytes = std::is_same_v<T, V4Hs64K32>
        ? ((plan_bytes + 2047) / 2048) * 2048 : plan_bytes;
    auto kernel = Kernel;
    if constexpr (flashmla::dsa::hs64::kHs64HeadSplit<T> && !CacheSmemAttribute) {
        if constexpr (T::kHeadSplitFp8CaLookahead && !T::kHeadSplitWideCa) {
            constexpr int kCores = kFusedHs64PackedSmCount<T::kArch>;
            constexpr int kMinFp8StripeRows = 2 * kCores;
            constexpr int kFp8PairBaseRows = 16 * kCores;
            constexpr int kMaxStripeRows = 65535;
            constexpr uint64_t kFullStripeCacheBytes = uint64_t{8} << 30;
            constexpr uint64_t kTwoWaveStripeCacheBytes = uint64_t{64} << 30;
            const uint64_t cache_bytes = uint64_t(params.extra_num_blocks) * params.extra_k_batch_stride;
            if (params.b >= kMinFp8StripeRows && params.b <= kMaxStripeRows &&
                cache_bytes <= kTwoWaveStripeCacheBytes && has_aligned_hs64_query_inputs(params)) {
                if constexpr (T::kUseTopkLengths) {
                    if (cache_bytes <= kFullStripeCacheBytes && params.b < 2 * kFp8PairBaseRows) {
                        kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            T, Hs64QueryOrder::FullStripeWithCaScales, true>;
                    } else if (cache_bytes > kFullStripeCacheBytes && params.b < 2 * kFp8PairBaseRows) {
                        kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            T, Hs64QueryOrder::Linear, true>;
                    } else if constexpr (!T::kPerTokenScale && !T::kHeadSplitBf16Output) {
                        kernel = cache_bytes > kFullStripeCacheBytes
                            ? two_wave_fp8_range_kernel<T>(params)
                            : &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                                T, Hs64QueryOrder::UpperTwoWaveRanges, true>;
                        grid_rows = 2 * kCores;
                    } else {
                        kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            T, Hs64QueryOrder::UpperTwoWaveRanges, true>;
                        grid_rows = 2 * kCores;
                    }
                } else {
                    if (cache_bytes <= kFullStripeCacheBytes) {
                        kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            T, Hs64QueryOrder::FullStripe, true>;
                    } else {
                        kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            T, Hs64QueryOrder::UpperTwoWaveRanges, true>;
                        grid_rows = 2 * kCores;
                    }
                }
            } else if (has_aligned_hs64_query_inputs(params)) {
                kernel = &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<T, Hs64QueryOrder::Linear, true>;
            }
        }
    }
    if constexpr (CacheSmemAttribute) {
        static std::mutex attr_mutex;
        static std::set<int> configured_devices;
        const int device = get_current_device();
        std::lock_guard<std::mutex> lock(attr_mutex);
        if (configured_devices.find(device) == configured_devices.end()) {
            C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
            configured_devices.insert(device);
        }
    } else {
        C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
    dim3 grid(1, 1, grid_rows);
    if constexpr (flashmla::dsa::hs64::kHs64HeadSplit<T>) {
        constexpr int kMaxGridZ = 65535;
        const int columns = 1 + (grid_rows - 1) / kMaxGridZ;
        grid = dim3(columns, 1, 1 + (grid_rows - 1) / columns);
    }
    kernel<<<grid, T::NUM_THREADS, bytes, stream>>>(params);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<bool Norm, bool ExtraFP4, int MainCapacity, flashmla::dsa::hs64::Hs64Worklist Worklist,
         int Arch, bool FloatKV, bool PerTokenScale, bool Generic = false, bool HasExtra = true>
static void launch_fused_hs64_packed(const FusedHs64Params<PerTokenScale>& params, hggcStream_t stream) {
    using T = FusedHs64PackedTraits<Norm, ExtraFP4, MainCapacity, Worklist,
                                  Arch, FloatKV, PerTokenScale, Generic, HasExtra>;
    const int grid_rows = Worklist == flashmla::dsa::hs64::Hs64Worklist::Single
        ? params.b : (Generic ? std::min(params.b, kFusedHs64PackedSmCount<Arch>) : kFusedHs64PackedSmCount<Arch>);
    if constexpr (Generic && Arch == 89 && !Norm && PerTokenScale) {
        if (!flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                params.num_blocks, params.page_block_size, 528, 8, params.k_batch_stride) ||
            (params.extra_topk > 0 && !flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
                params.extra_num_blocks, params.extra_page_block_size,
                ExtraFP4 ? 288 : 528, ExtraFP4 ? 4 : 8, params.extra_k_batch_stride))) {
            using Wide = flashmla::dsa::hs64::Hs64KvOffsetTraits<T, uint64_t>;
            launch_fused_hs64_wi<Wide>(params, grid_rows, stream);
            return;
        }
    }
    launch_fused_hs64_wi<T>(params, grid_rows, stream);
}

template<bool ExtraFP4, bool PerTokenScale>
static FusedHs64Params<PerTokenScale> make_fused_hs64_decode_params(const OutputParams<PerTokenScale>& p) {
    FusedHs64Params<PerTokenScale> params{};
    init_fused_decode<64>(params, p, 528, ExtraFP4 ? 288 : 528, true);
    // An absent extra stream must also disable the generic loader's lookahead.
    if (!p.extra_kv) params.extra_topk = -1;
    init_direct_output<64>(params, p);
    init_fused_quantization(params, p);
    params.enable_q_norm = p.enable_q_norm;
    params.stride_q_s_q = p.stride_q_s_q;
    return params;
}

struct Hs64V32NativeSwa : flashmla::dsa::hs64::Hs64Traits<576, true, 89> {
    using kv_offset_t = uint32_t;
    static constexpr bool kV32NativeSwa = true;
    static constexpr int kBytesPerToken = 656;
};

struct FusedHs64V32SwaK128Traits : FusedHs64Traits<false, Hs64V32NativeSwa, true, false, true> {
    static constexpr bool kFusedDirectQueries = true;
    static constexpr bool kUseRowUnits = false;
    static constexpr bool kCachePrefillRope = true;
    static_assert(kPrefillRopeOffset + 128 * sizeof(float) <= offsetof(SharedMemoryPlan, smem_sP));
};

__global__ void __launch_bounds__(512, 1, 1)
fused_norm_rope_attn_rope_cast_decode_hs64_v32_swa_k128_kernel(
    __grid_constant__ const FusedHs64Params<true> params) {
#if ACOMPUTE_VERSION >= 10500
    auto fixed = params;
    fixed.b = 128;
    fixed.q_orig = fixed.h = fixed.h_h_k_ratio = 1;
    fixed.seqlen_q = fixed.h_q = fixed.ngroups = 64;
    fixed.d = fixed.q_row_stride = 576;
    fixed.d_v = 512;
    fixed.topk = 128;
    fixed.page_block_size = 128;
    fixed.k_row_stride = 656;
    fixed.k_batch_stride = 129 * 656;
    fixed.extra_topk = -1;
    fixed.extra_k_ptr = nullptr;
    fixed.topk_len_ptr = fixed.extra_topk_len_ptr = nullptr;
    fixed.attn_sink_ptr = nullptr;
    fixed.output_format = OutputFormat::FP8;
    fixed.o_row_stride = 256;
    fixed.o_batch_stride = 64 * 256;
    flashmla::dsa::hs64::hs64_attention<FusedHs64V32SwaK128Traits, false>(fixed);
#endif
}

void run_fused_decode_hs64_v32_swa_k128(const Params& p, int grid_rows) {
    const auto params = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
    launch_fused_hs64_wi<FusedHs64V32SwaK128Traits,
        &fused_norm_rope_attn_rope_cast_decode_hs64_v32_swa_k128_kernel>(params, grid_rows, p.stream);
}

struct FusedHs64V32MidTraits : FusedHs64V32SwaK128Traits {
    static constexpr bool kV32PackedEven = true;
    static constexpr auto kV32OddPolicy = flashmla::dsa::hs64::Hs64V32OddPolicy::CacheAll;
};

template<bool SyncEvenK8>
struct FusedHs64V32Page64SinkTraits : FusedHs64V32SwaK128Traits {
    static constexpr bool kV32PackedEven = true;
    static constexpr int kV32PaddedPageShift = 6;
    static constexpr bool kV32SyncEvenK8 = SyncEvenK8;
    static constexpr auto kV32OddPolicy = flashmla::dsa::hs64::Hs64V32OddPolicy::CacheAll;
    static constexpr bool kDeferPrefillSink = true;
    static_assert(kPrefillSinkOffset + 64 * sizeof(float) <= offsetof(SharedMemoryPlan, smem_sP));
};

template<typename T>
static void launch_fused_decode_hs64_v32_paged(const Params& p, int grid_rows) {
    auto params = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
    params.d = params.q_row_stride = p.d_qk;
    params.k_row_stride = p.cache_bytes;
    params.extra_topk = -1;
    launch_fused_hs64_wi<T>(params, grid_rows, p.stream);
}

void run_fused_decode_hs64_v32_paged(const Params& p, int grid_rows) {
    if (p.page_block_size == 128)
        launch_fused_decode_hs64_v32_paged<FusedHs64V32MidTraits>(p, grid_rows);
    else if (p.attn_sink && (p.s_q == 256 || p.s_q == 512))
        launch_fused_decode_hs64_v32_paged<FusedHs64V32Page64SinkTraits<true>>(p, grid_rows);
    else
        launch_fused_decode_hs64_v32_paged<FusedHs64V32Page64SinkTraits<false>>(p, grid_rows);
}

// Keep generic KV addressing (kPackedMain == 0); only query ownership differs.
template<bool FloatKV>
struct FusedHs64DirectTraits : FusedHs64Traits<false,
    flashmla::dsa::hs64::Hs64Traits<512, true, 80, true, true>, true, false, false> {
    using Base = FusedHs64Traits<false,
        flashmla::dsa::hs64::Hs64Traits<512, true, 80, true, true>, true, false, false>;
    using SharedMemoryPlan = typename Base::SharedMemoryPlan;
    static constexpr bool kFusedDirectQueries = true;
    static constexpr bool kUseRowUnits = false;
    static constexpr bool kV41FloatKV = FloatKV;
    static constexpr bool kDeferPrefillSink = true;
    static_assert(Base::kPrefillSinkOffset + 64 * sizeof(float) <= offsetof(SharedMemoryPlan, smem_sP));
};
template<bool FloatKV>
static void run_fused_hs64_direct_output(const OutputParams<false>& p, int grid_rows) {
    using T = FusedHs64DirectTraits<FloatKV>;
    static_assert(T::kQBarrierThreads == 512);
    const FusedHs64Params<false> params = make_fused_hs64_decode_params<true>(p);
    launch_fused_hs64_wi<T>(params, grid_rows, p.stream);
}


constexpr int kSmallSplitMaxRows = 19;
constexpr int kSmallSplitMaxSlots = 40;

static bool get_hs64_small_split_scratch(
    int device, hggcStream_t stream,
    flashmla::dsa::hs64::head_split::Hs64SmallSplitScratch& out) {
    using Scratch = flashmla::dsa::hs64::head_split::Hs64SmallSplitScratch;
    static std::mutex mu;
    static std::map<std::pair<int, uintptr_t>, Scratch> cache;
    const auto key = std::make_pair(device, reinterpret_cast<uintptr_t>(stream));
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
        out = it->second;
        return true;
    }
    hggcStreamCaptureStatus capture_status = hggcStreamCaptureStatusNone;
    if (hggcStreamIsCapturing(stream, &capture_status) != hggcSuccess ||
        capture_status != hggcStreamCaptureStatusNone) {
        return false;
    }
    const size_t acc_bytes = size_t(kSmallSplitMaxSlots) * 16 * 512 * sizeof(float4);
    const size_t lse_bytes = size_t(kSmallSplitMaxSlots) * 64 * sizeof(float);
    const size_t arr_bytes = size_t(kSmallSplitMaxRows + 1) * sizeof(int);
    const size_t total = acc_bytes + 2 * lse_bytes + 256 + arr_bytes;
    void* raw = nullptr;
    C10_CUDA_CHECK(hggcMalloc(&raw, total));
    uint8_t* base = reinterpret_cast<uint8_t*>(raw);
    Scratch sc{};
    sc.acc = reinterpret_cast<float*>(base);
    sc.lse_max = reinterpret_cast<float*>(base + acc_bytes);
    sc.lse_sum = reinterpret_cast<float*>(base + acc_bytes + lse_bytes);
    sc.arrived = reinterpret_cast<int*>(base + acc_bytes + 2 * lse_bytes + 256);
    C10_CUDA_CHECK(hggcMemsetAsync(sc.arrived, 0, arr_bytes, stream));
    cache[key] = sc;
    out = sc;
    return true;
}

template<typename T>
__global__ void __launch_bounds__(512, 1, 1)
fused_hs64_small_split_wi_kernel(
    __grid_constant__ const typename T::FusedParams params,
    __grid_constant__ const flashmla::dsa::hs64::head_split::Hs64SmallSplitScratch scratch) {
#if ACOMPUTE_VERSION >= 10500
    extern __shared__ char wksp_buf[];
    constexpr int kCores = kFusedHs64PackedSmCount<89>;
    constexpr bool kDeeperPipeline = T::kHeadSplitFp8CaLookahead && (!T::kHeadSplitWideCa || T::kHeadSplitWideDeeper) && !T::kHeadSplitDirectCaPipeline;
    const int P = min(5, kCores / params.b);
    const int tr = blockIdx.z / P;
    const int part_idx = blockIdx.z % P;
    flashmla::dsa::hs64::head_split::Hs64SmallSplitConfig cfg{};
    cfg.start_pair = (part_idx * 5) / P;
    cfg.end_pair = ((part_idx + 1) * 5) / P;
    cfg.part_idx = part_idx;
    cfg.num_parts = P;
    cfg.slot_base = tr * P;
    cfg.tail_row = tr;
    flashmla::dsa::hs64::head_split::run_query_impl<
        T, T::kHeadSplitPreloadCa, true, kDeeperPipeline, false, true, true, false>(
        params, tr, wksp_buf, &cfg, &scratch);
#endif
}

template<typename T>
__global__ void __launch_bounds__(512, 1, 1)
fused_hs64_tail_wave_split_wi_kernel(
    __grid_constant__ const typename T::FusedParams params,
    __grid_constant__ const flashmla::dsa::hs64::head_split::Hs64SmallSplitScratch scratch) {
#if ACOMPUTE_VERSION >= 10500
    extern __shared__ char wksp_buf[];
    constexpr int kCores = kFusedHs64PackedSmCount<89>;
    constexpr bool kDeeperPipeline = T::kHeadSplitFp8CaLookahead && (!T::kHeadSplitWideCa || T::kHeadSplitWideDeeper) && !T::kHeadSplitDirectCaPipeline;
    const int c = blockIdx.z;
    const int w = params.b / kCores;
    const int r = params.b % kCores;
    const int F = w * kCores;
    // The launcher limits r to 1..13 on 39 cores, so P is 3, 4 or 5.
    constexpr bool kChannel = T::kPerTokenScale;
    const int P = kChannel ? (r <= kCores / 5 ? 5 : r <= kCores / 4 ? 4 : 3)
                           : min(5, kCores / max(1, r));
    const int n_tasks = (kChannel ? 0 : w) + (c < r * P ? 1 : 0);

    #pragma unroll 1
    for (int t = 0; t < n_tasks; ++t) {
        int query;
        flashmla::dsa::hs64::head_split::Hs64SmallSplitConfig cfg{0, 5, 0, 1, 0, 0};
        if constexpr (kChannel) {
            const int row = c / P;
            const int part = c % P;
            query = F + row;
            const int begin = P == 3 && part ? 2 * part - 1 : part;
            const int end = part + 1 == P ? 5 : (P == 3 && part ? 3 : part + 1);
            cfg = {begin, end, part, P, row * P, row};
        } else if (c < r) {
            if (t < w) {
                query = c * w + t;
            } else {
                query = F + c;
                cfg.start_pair = 0; cfg.end_pair = 1;
                cfg.part_idx = 0; cfg.num_parts = P;
                cfg.slot_base = c * P; cfg.tail_row = c;
            }
        } else if (c < r * P) {
            if (t == 0) {
                const int tq = (c - r) / (P - 1);
                const int sub = (c - r) % (P - 1);
                query = F + tq;
                cfg.start_pair = 1 + (sub * 4) / (P - 1);
                cfg.end_pair = 1 + ((sub + 1) * 4) / (P - 1);
                cfg.part_idx = sub + 1; cfg.num_parts = P;
                cfg.slot_base = tq * P; cfg.tail_row = tq;
            } else {
                query = c * w + (t - 1);
            }
        } else {
            query = c * w + t;
        }
        flashmla::dsa::hs64::head_split::run_query_impl<
            T, T::kHeadSplitPreloadCa, true, kDeeperPipeline, false, true, true, true>(
            params, query, wksp_buf, &cfg, &scratch);
        if (kChannel || t + 1 < n_tasks) {
            flashmla::dsa::hs64::hs64_scoped_barrier_sync<
                flashmla::dsa::hs64::Hs64BarrierScope::Shared>(0, T::NUM_THREADS);
        }
    }

    // Keep split state out of the Channel full waves. The launcher guarantees w >= 1.
    if constexpr (kChannel) {
        int query = c * w;
        const int last = query + w;
        #pragma unroll 1
        do {
            flashmla::dsa::hs64::head_split::run_query_impl<
                T, T::kHeadSplitPreloadCa, true, kDeeperPipeline, false, true, false, true>(
                params, query, wksp_buf);
            if (++query == last) break;
            flashmla::dsa::hs64::hs64_scoped_barrier_sync<
                flashmla::dsa::hs64::Hs64BarrierScope::Shared>(0, T::NUM_THREADS);
        } while (true);
    }
#endif
}

template<typename T>
static bool try_launch_fused_hs64_tail_wave_split(
    const typename T::FusedParams& params, hggcStream_t stream, int min_r, int max_w) {
    constexpr int kCores = kFusedHs64PackedSmCount<89>;
    const int w = params.b / kCores;
    const int r = params.b % kCores;
    if (w < 1 || w > max_w || r < min_r || r > 13) return false;
    constexpr size_t bytes = sizeof(typename T::SharedMemoryPlan);
    const int device = get_current_device();
    flashmla::dsa::hs64::head_split::Hs64SmallSplitScratch sc{};
    if (!get_hs64_small_split_scratch(device, stream, sc)) return false;
    static std::mutex attr_mutex;
    static std::set<int> configured_devices;
    auto kernel = &fused_hs64_tail_wave_split_wi_kernel<T>;
    {
        std::lock_guard<std::mutex> lock(attr_mutex);
        if (configured_devices.find(device) == configured_devices.end()) {
            C10_CUDA_CHECK(hggcFuncSetAttribute(
                kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
            configured_devices.insert(device);
        }
    }
    kernel<<<dim3(1, 1, kCores), T::NUM_THREADS, bytes, stream>>>(params, sc);
    CHECK_CUDA_KERNEL_LAUNCH();
    return true;
}

template<typename T>
static bool try_launch_fused_hs64_small_split(
    const typename T::FusedParams& params, hggcStream_t stream) {
    if (params.b < 1 || params.b > kSmallSplitMaxRows) return false;
    constexpr int kCores = kFusedHs64PackedSmCount<89>;
    constexpr size_t bytes = sizeof(typename T::SharedMemoryPlan);
    const int device = get_current_device();
    flashmla::dsa::hs64::head_split::Hs64SmallSplitScratch sc{};
    if (!get_hs64_small_split_scratch(device, stream, sc)) return false;
    static std::mutex attr_mutex;
    static std::set<int> configured_devices;
    auto kernel = &fused_hs64_small_split_wi_kernel<T>;
    {
        std::lock_guard<std::mutex> lock(attr_mutex);
        if (configured_devices.find(device) == configured_devices.end()) {
            C10_CUDA_CHECK(hggcFuncSetAttribute(
                kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
            configured_devices.insert(device);
        }
    }
    const int parts = std::min(5, kCores / params.b);
    kernel<<<dim3(1, 1, parts * params.b), T::NUM_THREADS, bytes, stream>>>(params, sc);
    CHECK_CUDA_KERNEL_LAUNCH();
    return true;
}

template<typename T>
static bool try_launch_direct_first_ca_b(
    const Params& p, const FusedHs64Params<T::kPerTokenScale>& params) {
    if constexpr (T::kPackedOffsets) {
        constexpr int kMinPackedRows = 8192;
        const bool linear_ca =
            uint64_t(params.extra_k_batch_stride) == uint64_t(params.extra_page_block_size) * 288;
        if (p.topk != 128 || p.extra_topk != 512 || params.b < kMinPackedRows || !linear_ca ||
            !params.topk_len_ptr || !params.extra_topk_len_ptr ||
            !flashmla::dsa::sparse_decode_hs64_v41_kv_offsets_fit_u32<true>(params, true)) return false;
        launch_fused_hs64_wi<FusedHs64DirectFirstCaBTraits<T>>(params, params.b, p.stream);
        return true;
    } else {
        if (!(p.sm_scale > 0.f && p.sm_scale <= 1.f)) return false;
        using Direct = FusedHs64DirectFirstCaBTraits<T>;
        const bool linear_kv =
            uint64_t(params.k_batch_stride) == uint64_t(params.page_block_size) * 528 &&
            uint64_t(params.extra_k_batch_stride) == uint64_t(params.extra_page_block_size) * 288;
        if (linear_kv && p.topk == 128 && p.extra_topk == 512 && has_aligned_hs64_query_inputs(params)) {
            constexpr int kCores = kFusedHs64PackedSmCount<89>;
            constexpr uint64_t kFp4OneWaveMaxCacheBytes = uint64_t{4} << 30;
            constexpr uint64_t kFp4MidNeighbor2MaxCacheBytes = uint64_t{36} << 30;
            constexpr uint64_t kFp4MidNeighbor2MaxBytesPerQuery = uint64_t{6} << 20;
            const uint64_t cache_bytes =
                uint64_t(params.extra_num_blocks) * params.extra_k_batch_stride;
            if (params.topk_len_ptr && params.extra_topk_len_ptr) {
                using DirectExact = FusedHs64ExactOnlineTraits<Direct, 4>;
                if constexpr (!T::kHeadSplitBf16Output) {
                    using DirectPeakBase = FusedHs64RegisterCaIndexTraits<
                        FusedHs64PeakValueLeadTraits<
                            DirectExact,
                            T::kPerTokenScale ? 5 : 6,
                            T::kPerTokenScale ? true : DirectExact::kHeadSplitFusedNorm>>;
                    using DirectCand = std::conditional_t<
                        T::kPerTokenScale, DirectPeakBase, FusedHs64DirectBlockPairTraits<DirectPeakBase>>;
                    using DirectLinear = std::conditional_t<
                        T::kPerTokenScale,
                        FusedHs64RegisterCaIndexTraits<FusedHs64PeakValueLeadTraits<DirectExact, 6, true>>,
                        DirectCand>;
                    using DirectNeighbor2 = FusedHs64NeighborCtaTraits<DirectCand, 2>;
                    using DirectNeighbor3 = FusedHs64NeighborCtaTraits<DirectCand, 3>;
                    if (params.b <= kSmallSplitMaxRows &&
                        try_launch_fused_hs64_small_split<DirectCand>(params, p.stream)) {
                    } else if (params.b < kCores) {
                        launch_fused_hs64_wi<DirectLinear, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            DirectLinear, Hs64QueryOrder::Linear, true>, true>(params, params.b, p.stream);
                    } else if (cache_bytes <= kFp4OneWaveMaxCacheBytes || params.b < 24 * kCores) {
                        launch_fused_hs64_wi<DirectNeighbor3, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            DirectNeighbor3, Hs64QueryOrder::BalancedQueryRanges, true>, true>(params, kCores, p.stream);
                    } else if (cache_bytes <= kFp4MidNeighbor2MaxCacheBytes &&
                        cache_bytes < uint64_t(params.b) * kFp4MidNeighbor2MaxBytesPerQuery) {
                        launch_fused_hs64_wi<DirectNeighbor2, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            DirectNeighbor2, Hs64QueryOrder::UpperTwoWaveRanges, true>, true>(params, 2 * kCores, p.stream);
                    } else {
                        launch_fused_hs64_wi<DirectNeighbor3, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                            DirectNeighbor3, Hs64QueryOrder::UpperTwoWaveRanges, true>, true>(params, 2 * kCores, p.stream);
                    }
                } else {
                    launch_fused_hs64_wi<DirectExact, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                        DirectExact, Hs64QueryOrder::Linear, true>, true>(params, params.b, p.stream);
                }
                return true;
            }
            if (!params.topk_len_ptr && !params.extra_topk_len_ptr) {
                using PackedNoLen = FusedHs64PackedTraits<false, true, 128,
                    flashmla::dsa::hs64::Hs64Worklist::Flat, 89, true, T::kPerTokenScale>;
                using DirectNoLen = FusedHs64ExactOnlineTraits<FusedHs64DirectFirstCaBTraits<
                    FusedHs64HeadSplitWiTraits<PackedNoLen, false, false, T::kHeadSplitBf16Output,
                        T::kHeadSplitExtraFP4, false, T::kHeadSplitFixedWidth>>, 4>;
                launch_fused_hs64_wi<DirectNoLen, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                    DirectNoLen, Hs64QueryOrder::Linear, true>, true>(params, params.b, p.stream);
                return true;
            }
        }
        return false;
    }
}

template<bool PerTokenScale, bool Bf16Output, bool ExtraFP4, bool VariableTopk>
static bool launch_fused_hs64_head_split_wi(const Params& p) {
    using namespace flashmla::dsa::hs64;
    using Packed = FusedHs64PackedTraits<false, true, 128, Hs64Worklist::Flat, 89, true, PerTokenScale>;
    using WithLengths = FusedHs64HeadSplitWiTraits<
        Packed, true, false, Bf16Output, ExtraFP4, VariableTopk>;
    const bool full_width = p.topk == 128 && p.extra_topk == 512;
    constexpr int kFp8LookaheadMinRows = 2 * kFusedHs64PackedSmCount<89>;
    auto params = make_fused_hs64_decode_params<ExtraFP4>(OutputParams<PerTokenScale>{p});
    if constexpr (VariableTopk && !ExtraFP4) params.channel_output = p.per_token_scale;
    if constexpr (!ExtraFP4 && !Bf16Output && !VariableTopk && PerTokenScale) {
        if (p.cache_bytes == 584) {
            // V4 exchanges checked token IDs and forms 64-bit addresses at
            // copy time, so it needs neither packed nor wide V4.1 offsets.
            params.k_row_stride = params.extra_k_row_stride = p.cache_bytes;
            launch_fused_hs64_wi<WithLengths>(params, params.b, p.stream);
            return true;
        }
    }
    const bool narrow_offsets =
        flashmla::dsa::sparse_decode_hs64_v41_kv_offsets_fit_u32<false>(params, ExtraFP4);
    if constexpr (ExtraFP4 && !VariableTopk) {
        if (narrow_offsets) {
            using Direct = FusedHs64HeadSplitWiTraits<Packed, true, false, Bf16Output, true,
                                                       false, !Bf16Output>;
            if (try_launch_direct_first_ca_b<Direct>(p, params)) return true;
        } else if constexpr (PerTokenScale) {
            using PackedDirect = FusedHs64HeadSplitWiTraits<Packed, true, true, false, true>;
            if (try_launch_direct_first_ca_b<PackedDirect>(p, params)) return true;
        }
    }
    if (!narrow_offsets) {
        if (!flashmla::dsa::sparse_decode_hs64_v41_kv_offsets_fit_u32<true>(params, ExtraFP4)) {
            if constexpr (!ExtraFP4) {
                using flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported;
                if (p.extra_topk > 0 && params.extra_k_batch_stride % flashmla::dsa::kHs64V41Fp8RowUnitBytes == 0 &&
                    sparse_decode_hs64_v41_cache_range_supported(params.num_blocks,
                        params.page_block_size, 528, flashmla::dsa::kHs64V41Fp8RowUnitBytes, params.k_batch_stride)) {
                    if constexpr (!VariableTopk) {
                        constexpr int kWideFp8LookaheadMinRows = 2 * kFusedHs64PackedSmCount<89>;
                        constexpr int kWideCores = kFusedHs64PackedSmCount<89>;
                        const bool wide_tail_split_eligible = full_width && !Bf16Output &&
                            params.b > kWideCores && params.b < 5 * kWideCores &&
                            (params.b % kWideCores) >= 1 && (params.b % kWideCores) <= 13;
                        if ((params.b >= kWideFp8LookaheadMinRows || (full_width && params.b <= kSmallSplitMaxRows) || wide_tail_split_eligible) &&
                            p.sm_scale > 0.f && p.sm_scale <= 1.f &&
                            uint64_t(params.extra_k_batch_stride) == uint64_t(params.extra_page_block_size) * 528 &&
                            has_aligned_hs64_query_inputs(params)) {
                            if constexpr (!Bf16Output) {
                                if (full_width && (params.b <= kSmallSplitMaxRows || wide_tail_split_eligible)) {
                                    using TightWideLookahead = FusedHs64HeadSplitWiTraits<
                                        Packed, true, false, false, false, false, false, true, true, true, true>;
                                    using WideBase7 = FusedHs64ExactOnlineTraits<
                                        FusedHs64Fp8WideTraits<TightWideLookahead, 7, 0>, 4>;
                                    using WideOpt7 = std::conditional_t<
                                        PerTokenScale, WideBase7, FusedHs64DirectBlockPairTraits<WideBase7>>;
                                    if (params.b <= kSmallSplitMaxRows &&
                                        try_launch_fused_hs64_small_split<WideOpt7>(params, p.stream))
                                        return true;
                                    if (wide_tail_split_eligible &&
                                        try_launch_fused_hs64_tail_wave_split<WideOpt7>(params, p.stream, 1, 4))
                                        return true;
                                }
                            }
                            using TightWideLookahead = FusedHs64HeadSplitWiTraits<
                                Packed, true, false, Bf16Output, false, false, false, true, true, true, true>;
                            constexpr int kCores = kFusedHs64PackedSmCount<89>;
                            constexpr uint64_t kWideNeighborMaxBytesPerQuery = uint64_t{15} << 20;
                            constexpr uint64_t kWideBucketBytesPerQuery = uint64_t{40} << 20;
                            constexpr uint64_t kWideBucketTwoWaveBytesPerQuery = uint64_t{65} << 20;
                            const uint64_t cache_bytes =
                                uint64_t(params.extra_num_blocks) * params.extra_k_batch_stride;
                            const int waves = params.b >= 8 * kCores
                                ? 4 : std::max(1, params.b / (2 * kCores));
                            if (params.b >= 1024 && cache_bytes < uint64_t(params.b) * kWideNeighborMaxBytesPerQuery) {
                                using WidePeakBase = FusedHs64ExactOnlineTraits<
                                    FusedHs64Fp8WideTraits<TightWideLookahead, 7, 80, true, 5, 0, true, true>, 6>;
                                using WidePeakOpt = std::conditional_t<
                                    PerTokenScale || Bf16Output,
                                    WidePeakBase,
                                    FusedHs64DirectBlockPairTraits<FusedHs64UnfusedNormTraits<WidePeakBase>>>;
                                using WidePeakN3 = FusedHs64NeighborCtaTraits<WidePeakOpt, 3>;
                                launch_fused_hs64_wi<WidePeakN3,
                                    &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                                        WidePeakN3, Hs64QueryOrder::BalancedQueryRanges, true>, true>(
                                    params, kCores, p.stream);
                            } else if (cache_bytes >= uint64_t(params.b) * kWideBucketBytesPerQuery) {
                                using WideBase7Bkt = FusedHs64ExactOnlineTraits<
                                    FusedHs64Fp8WideTraits<TightWideLookahead, 7, 80, true, 6, 2>, 4>;
                                using WideOpt7Bkt = std::conditional_t<
                                    PerTokenScale || Bf16Output,
                                    WideBase7Bkt,
                                    FusedHs64DirectBlockPairTraits<WideBase7Bkt>>;
                                const int bkt_waves = (cache_bytes >= uint64_t(params.b) * kWideBucketTwoWaveBytesPerQuery)
                                    ? std::min(waves, 2) : waves;
                                launch_fused_hs64_wi<WideOpt7Bkt,
                                    &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                                        WideOpt7Bkt, Hs64QueryOrder::WaveStrided8W, true>, true>(
                                    params, bkt_waves * kCores, p.stream);
                            } else {
                                using WideBase7 = FusedHs64ExactOnlineTraits<
                                    FusedHs64Fp8WideTraits<TightWideLookahead, 7, 0>, 4>;
                                using WideOpt7 = std::conditional_t<
                                    PerTokenScale || Bf16Output,
                                    WideBase7,
                                    FusedHs64DirectBlockPairTraits<WideBase7>>;
                                launch_fused_hs64_wi<WideOpt7,
                                    &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                                        WideOpt7, Hs64QueryOrder::WaveStrided8W, true>, true>(
                                    params, waves * kCores, p.stream);
                            }
                            return true;
                        }
                    }
                    using WideCa = FusedHs64HeadSplitWiTraits<
                        Packed, true, false, Bf16Output, false, VariableTopk, false, true>;
                    launch_fused_hs64_wi<WideCa>(params, params.b, p.stream);
                    return true;
                }
            }
            return false;
        }
        if constexpr (!PerTokenScale && !Bf16Output && ExtraFP4 && !VariableTopk) {
            if (full_width) {
                using FixedWidth = FusedHs64HeadSplitWiTraits<
                    Packed, true, true, false, true, false, true>;
                launch_fused_hs64_wi<FixedWidth>(params, params.b, p.stream);
                return true;
            }
        }
        using WithPackedOffsets = FusedHs64HeadSplitWiTraits<
            Packed, true, true, Bf16Output, ExtraFP4, VariableTopk>;
        launch_fused_hs64_wi<WithPackedOffsets>(params, params.b, p.stream);
        return true;
    }
    if constexpr (!ExtraFP4 && !VariableTopk) {
        if (p.extra_topk > 0 && (params.b >= kFp8LookaheadMinRows || full_width) &&
            p.sm_scale > 0.f && p.sm_scale <= 1.f &&
            has_aligned_hs64_query_inputs(params)) {
            using StreamWithLengths = FusedHs64HeadSplitWiTraits<
                Packed, true, false, Bf16Output, false, false, false, false, true, true>;
            using TightWideLookahead = FusedHs64HeadSplitWiTraits<
                Packed, true, false, Bf16Output, false, false, false, true, true, true, true>;
            using WideBase7 = FusedHs64ExactOnlineTraits<
                FusedHs64Fp8WideTraits<TightWideLookahead, 7, 0>, 4>;
            using WideOpt7 = std::conditional_t<
                PerTokenScale || Bf16Output,
                WideBase7,
                FusedHs64DirectBlockPairTraits<WideBase7>>;
            using WidePeakBase = FusedHs64ExactOnlineTraits<
                FusedHs64Fp8WideTraits<TightWideLookahead, 7, 80, true, 5, 0, true, true>, 6>;
            using WidePeakOpt = std::conditional_t<
                PerTokenScale || Bf16Output,
                WidePeakBase,
                FusedHs64DirectBlockPairTraits<FusedHs64UnfusedNormTraits<WidePeakBase>>>;
            using WidePeakN3 = FusedHs64NeighborCtaTraits<WidePeakOpt, 3>;
            using NarrowOpt = FusedHs64ExactOnlineTraits<
                FusedHs64Fp8NarrowTraits<FusedHs64CaTailPublishTraits<StreamWithLengths>>, 4>;
            using NarrowPeak = std::conditional_t<
                PerTokenScale || Bf16Output,
                FusedHs64NeighborCtaTraits<NarrowOpt, 3>,
                FusedHs64NeighborCtaTraits<
                    FusedHs64BranchlessBlock32Traits<FusedHs64UnfusedNormTraits<NarrowOpt>>, 3>>;
            constexpr int kCores = kFusedHs64PackedSmCount<89>;
            constexpr uint64_t kMidWideMinCacheBytes = uint64_t{2} << 30;
            constexpr uint64_t kWideStridedBytesPerQuery = uint64_t{15} << 20;
            const uint64_t cache_bytes =
                uint64_t(params.extra_num_blocks) * params.extra_k_batch_stride;
            const bool tight_pitch =
                uint64_t(params.extra_k_batch_stride) == uint64_t(params.extra_page_block_size) * 528;
            if (params.b < kCores) {
                if constexpr (!Bf16Output) {
                    if (tight_pitch) {
                        if (full_width && params.b <= kSmallSplitMaxRows &&
                            try_launch_fused_hs64_small_split<WideOpt7>(params, p.stream)) {
                            return true;
                        }
                        launch_fused_hs64_wi<WideOpt7,
                            &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                                WideOpt7, Hs64QueryOrder::Linear, true>, true>(
                            params, params.b, p.stream);
                        return true;
                    }
                }
            }
            if constexpr (!Bf16Output) {
                if (full_width && tight_pitch &&
                    try_launch_fused_hs64_tail_wave_split<WideOpt7>(params, p.stream, 1, 4)) {
                    return true;
                }
            }
            if (params.b < kCores) {
                // Non-tight-pitch or BF16 output falls through below.
            } else if (params.b < kFp8LookaheadMinRows) {
                if constexpr (!PerTokenScale && !Bf16Output) {
                    if (tight_pitch) {
                        launch_fused_hs64_wi<WideOpt7,
                            &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                                WideOpt7, Hs64QueryOrder::Linear, true>, true>(
                            params, params.b, p.stream);
                        return true;
                    }
                }
                launch_fused_hs64_wi<NarrowPeak,
                    &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                        NarrowPeak, Hs64QueryOrder::BalancedQueryRanges, true>, true>(
                    params, kCores, p.stream);
                return true;
            } else if (tight_pitch && cache_bytes >= kMidWideMinCacheBytes &&
                cache_bytes >= uint64_t(params.b) * kWideStridedBytesPerQuery) {
                const int waves = std::max(1, std::min(8, params.b / (8 * kCores)));
                launch_fused_hs64_wi<WideOpt7,
                    &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                        WideOpt7, Hs64QueryOrder::WaveStrided8W, true>, true>(
                    params, waves * kCores, p.stream);
                return true;
            } else if (tight_pitch) {
                launch_fused_hs64_wi<WidePeakN3,
                    &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                        WidePeakN3, Hs64QueryOrder::BalancedQueryRanges, true>, true>(
                    params, kCores, p.stream);
                return true;
            } else {
                launch_fused_hs64_wi<NarrowPeak,
                    &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                        NarrowPeak, Hs64QueryOrder::BalancedQueryRanges, true>, true>(
                    params, kCores, p.stream);
                return true;
            }
        }
    }
    if constexpr (Bf16Output && ExtraFP4 && !VariableTopk) {
        // Keep the existing SplitKV route for small batches outside the packed range.
        if (p.s_q < 8 && !flashmla::dsa::sparse_decode_hs64_v41_kv_offsets_fit_u32<true>(params, true))
            return false;
    }
    if constexpr (!VariableTopk) {
        if (full_width && !params.topk_len_ptr && !params.extra_topk_len_ptr) {
            using WithoutLengths = FusedHs64HeadSplitWiTraits<
                Packed, false, false, Bf16Output, ExtraFP4>;
            launch_fused_hs64_wi<WithoutLengths>(params, params.b, p.stream);
            return true;
        }
    }
    if constexpr (!PerTokenScale && !Bf16Output && ExtraFP4 && !VariableTopk) {
        if (full_width) {
            using FixedWidth = FusedHs64HeadSplitWiTraits<
                Packed, true, false, false, true, false, true>;
            launch_fused_hs64_wi<FixedWidth>(params, params.b, p.stream);
            return true;
        }
    }
    launch_fused_hs64_wi<WithLengths>(params, params.b, p.stream);
    return true;
}

template<bool PerTokenScale, bool Bf16Output, bool ExtraFP4>
static bool launch_head_split_shape(const Params& p) {
    if (p.extra_topk > 0 && p.topk <= 128 && p.extra_topk <= 512 && !p.enable_q_norm)
        return launch_fused_hs64_head_split_wi<PerTokenScale, Bf16Output, ExtraFP4, false>(p);
    // Variable-topk FP8 uses identical PV coordinates for all three stores.
    // Share each of the three addressing modes across output formats.
    return launch_fused_hs64_head_split_wi<PerTokenScale && ExtraFP4, Bf16Output && ExtraFP4, ExtraFP4, true>(p);
}

template<bool ExtraFP4>
static bool launch_head_split_output(const Params& p) {
    if (p.output_format == OutputFormat::BF16) return launch_head_split_shape<false, true, ExtraFP4>(p);
    if (p.output_format != OutputFormat::FP8) return false;
    if (p.per_token_scale) return launch_head_split_shape<true, false, ExtraFP4>(p);
    return launch_head_split_shape<false, false, ExtraFP4>(p);
}

template<typename FusedParams>
static bool has_aligned_hs64_main_query_inputs(const FusedParams& params) {
    const uint64_t alignment = reinterpret_cast<uintptr_t>(params.q_ptr)
        | (uint64_t(params.stride_q_s_q) * sizeof(cutlass::bfloat16_t))
        | reinterpret_cast<uintptr_t>(params.cos_sin_cache);
    return (alignment & 15) == 0;
}

template<bool PerTokenScale, bool Bf16Output>
static bool launch_pure_swa_output(const Params& p) {
    using namespace flashmla::dsa::hs64;
    using flashmla::dsa::kHs64V41Fp8RowUnitBytes;
    using flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported;
    if (p.enable_q_norm || !p.v41_float_kv || p.topk <= 0 || p.topk > 256 || p.s_q > 65535)
        return false;
    if (!sparse_decode_hs64_v41_cache_range_supported(
            p.num_blocks, p.page_block_size, 528, 8, p.stride_kv_s_kv))
        return false;
    const bool narrow = sparse_decode_hs64_v41_cache_range_supported(
        p.num_blocks, p.page_block_size, 528, kHs64V41Fp8RowUnitBytes, p.stride_kv_s_kv);
    if (p.topk <= 128) {
        using Packed = FusedHs64PackedTraits<false, true, 128, Hs64Worklist::Flat,
                                            89, true, PerTokenScale, false, false>;
        const auto params = make_fused_hs64_decode_params<false>(OutputParams<PerTokenScale>{p});
        const bool aligned = has_aligned_hs64_main_query_inputs(params);
        constexpr int kCores = kFusedHs64PackedSmCount<89>;
        if (narrow) {
            using T = FusedHs64HeadSplitWiTraits<Packed, true, false, Bf16Output, false>;
            const int groups = PerTokenScale ? kCores : 2 * kCores;
            if (aligned && params.b >= 2 * kCores) {
                launch_fused_hs64_wi<T, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                    T, Hs64QueryOrder::UpperTwoWaveRanges, true>, true>(params, groups, p.stream);
            } else if (aligned) {
                launch_fused_hs64_wi<T, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                    T, Hs64QueryOrder::FullStripe, true>, true>(params, params.b, p.stream);
            } else {
                launch_fused_hs64_wi<T>(params, params.b, p.stream);
            }
        } else {
            using T = FusedHs64HeadSplitWiTraits<Packed, true, true, Bf16Output, false>;
            launch_fused_hs64_wi<T>(params, params.b, p.stream);
        }
        return true;
    }
    // Pipelined 4-tile Pure SWA (128 < topk <= 256): alias tiles 2..3 onto the extra FP8 stream.
    using Packed = FusedHs64PackedTraits<false, true, 128, Hs64Worklist::Flat,
                                        89, true, PerTokenScale, false, true>;
    auto params = make_fused_hs64_decode_params<false>(OutputParams<PerTokenScale>{p});
    params.topk = 128;
    params.extra_topk = p.topk - 128;
    params.extra_k_ptr = params.k_ptr;
    params.extra_k_batch_stride = params.k_batch_stride;
    params.extra_k_row_stride = 528;
    params.extra_page_block_size = params.page_block_size;
    params.extra_num_blocks = params.num_blocks;
    params.extra_indices_ptr = params.indices_ptr + 128;
    params.extra_indices_batch_stride = params.indices_batch_stride;
    params.extra_topk_len_ptr = params.topk_len_ptr;
    const bool aligned = has_aligned_hs64_main_query_inputs(params);
    if (narrow) {
        using T = FusedHs64SplitSwa256Traits<
            FusedHs64HeadSplitWiTraits<Packed, true, false, Bf16Output, false, false, false, false, true, false>>;
        constexpr int kCores = kFusedHs64PackedSmCount<89>;
        // Pair gw=3 queries only if a pair and a singleton per request fit
        // in one wave. Above two waves use contiguous ranges for KV reuse across
        // all group widths (q_len=3/4/5 and general multi-token decode).
        const bool can_reuse = p.topk_length || p.topk <= 144;
        const bool draft = params.b % 3 == 0 && can_reuse;
        const bool pairs = params.b > kCores && 2 * (params.b / 3) <= kCores;
        const bool ranges = params.b >= 8 * kCores
            || (can_reuse && params.b > 2 * kCores)
            || (draft && pairs);
        if (PerTokenScale ? !ranges : aligned) {
            launch_fused_hs64_wi<T, &fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel<
                T, Hs64QueryOrder::FullStripe, true>, true>(params, params.b, p.stream);
        } else {
            const int blocks = !PerTokenScale ? params.b
                : params.b > 3 * kCores ? kCores
                : p.topk > 144 ? params.b
                : params.b % 3 == 0 ? (pairs ? 2 : 1) * (params.b / 3)
                : kCores;
            launch_fused_hs64_wi<T>(params, blocks, p.stream);
        }
    } else {
        using T = FusedHs64SplitSwa256Traits<
            FusedHs64HeadSplitWiTraits<Packed, true, true, Bf16Output, false, false, false, false, true, false>>;
        launch_fused_hs64_wi<T>(params, params.b, p.stream);
    }
    return true;
}

static bool try_shared_fp8_decode(const Params& p);

bool try_fused_decode_hs64_head_split_wi(const Params& p, bool extra_fp4) {
    if (p.cache_bytes == 584) {
        if (p.num_blocks <= 0 || (p.extra_topk > 0 && p.extra_num_blocks <= 0)) return false;
        if (p.extra_topk <= 0 && (p.topk <= 128 || p.topk == 256)) {
            auto params = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
            params.k_row_stride = p.cache_bytes;
            if (V4Hs64K32::supports_swa(params)) {
                launch_fused_hs64_wi<V4Hs64K32>(params, V4Hs64K32::swa_grid_rows(params), p.stream);
                return true;
            }
            if (p.topk <= 128) {
                using Packed = FusedHs64PackedTraits<false, true, 128, flashmla::dsa::hs64::Hs64Worklist::Flat,
                                                    89, true, true, false, false>;
                using T = FusedHs64HeadSplitWiTraits<Packed, true, false, false, false>;
                launch_fused_hs64_wi<T>(params, params.b, p.stream);
                return true;
            }
        }
        return launch_fused_hs64_head_split_wi<true, false, false, false>(p);
    }
    if (!extra_fp4 && p.topk == 256 && try_shared_fp8_decode(p)) return true;
    if (!p.extra_kv || p.extra_topk <= 0) {
        if (p.output_format == OutputFormat::BF16) {
            if (launch_pure_swa_output<false, true>(p)) return true;
        } else if (p.output_format == OutputFormat::FP8) {
            if (p.per_token_scale) {
                if (launch_pure_swa_output<true, false>(p)) return true;
            } else {
                if (launch_pure_swa_output<false, false>(p)) return true;
            }
        }
        return launch_head_split_output<false>(p);
    }
    return extra_fp4 ? launch_head_split_output<true>(p) : launch_head_split_output<false>(p);
}

template<bool Norm, bool ExtraFP4, int Arch, bool FloatKV, bool PerTokenScale>
static void run_fused_hs64_packed_output(const OutputParams<PerTokenScale>& p) {
    const FusedHs64Params<PerTokenScale> params = make_fused_hs64_decode_params<ExtraFP4>(p);
    using flashmla::dsa::hs64::Hs64Worklist;
    constexpr bool Generic = Arch == 89;
    if constexpr (Generic) {
        if (!p.extra_kv) {
            // Pure SWA keeps the existing packed output/RoPE pipeline while
            // removing the extra-cache loader at compile time.
            if (p.topk > 128)
                launch_fused_hs64_packed<Norm, true, 256, Hs64Worklist::Flat,
                    Arch, FloatKV, PerTokenScale, true, false>(params, p.stream);
            else
                launch_fused_hs64_packed<Norm, true, 128, Hs64Worklist::Flat,
                    Arch, FloatKV, PerTokenScale, true, false>(params, p.stream);
            return;
        }
        if (p.topk > 128) {
            launch_fused_hs64_packed<Norm, ExtraFP4, 256, Hs64Worklist::Batch, Arch, FloatKV, PerTokenScale, Generic>(
                params, p.stream);
            return;
        }
    }
    constexpr int flat_waves = ExtraFP4 && !Norm && PerTokenScale ? 2 :
        (ExtraFP4 && (Norm || PerTokenScale) ? 6 : 8);
    if (p.s_q >= flat_waves * kFusedHs64PackedSmCount<Arch>) {
        launch_fused_hs64_packed<Norm, ExtraFP4, 128, Hs64Worklist::Flat, Arch, FloatKV, PerTokenScale, Generic>(
            params, p.stream);
    } else {
        launch_fused_hs64_packed<Norm, ExtraFP4, 128, Hs64Worklist::Single, Arch, FloatKV, PerTokenScale, Generic>(
            params, p.stream);
    }
}

void run_fused_norm_rope_attn_rope_cast_decode_hs64_direct(const Params& p, int grid_rows) {
    if (p.v41_float_kv) {
        run_fused_hs64_direct_output<true>(OutputParams<false>{p}, grid_rows);
    } else {
        run_fused_hs64_direct_output<false>(OutputParams<false>{p}, grid_rows);
    }
}

template<bool Norm, bool ExtraFP4>
void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed(const Params& p) {
    if constexpr (!Norm && ExtraFP4) {
        if (p.arch == 80) {
            if (p.v41_float_kv)
                run_fused_hs64_packed_output<Norm, ExtraFP4, 80, true>(OutputParams<false>{p});
            else
                run_fused_hs64_packed_output<Norm, ExtraFP4, 80, false>(OutputParams<false>{p});
            return;
        }
    }
    // On SM89, try_launch_hs64_decode_wi tries head split first. It covers
    // both fixed widths whenever the packed offsets fit, including FP4 CA.
    // Keep the generic fallback for other layouts and wide offsets.
    if (p.per_token_scale)
        run_fused_hs64_packed_output<Norm, ExtraFP4, 89, true>(OutputParams<true>{p});
    else
        run_fused_hs64_packed_output<Norm, ExtraFP4, 89, true>(OutputParams<false>{p});
}

template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<false, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<true, false>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<false, true>(const Params&);
template void run_fused_norm_rope_attn_rope_cast_decode_hs64_packed<true, true>(const Params&);

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn

namespace flashmla::dsa::hs64 {
namespace wi = flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn;

// Share the length-aware HeadSplit schedules with fused V4.
// A null positions pointer selects head-major Q and the plain BF16 store.
template<bool PureSwa>
static void launch_v40_head_split(const Flash_fwd_params& p, hggcStream_t stream) {
    using Packed = wi::FusedHs64PackedTraits<false, true, 128, Hs64Worklist::Flat,
                                             89, true, true, false, !PureSwa>;
    using T = wi::FusedHs64HeadSplitWiTraits<Packed, true, false, false, false>;
    typename T::FusedParams view{};
    static_cast<Flash_fwd_params&>(view) = p;
    // Flatten only the tasks. Length vectors are still indexed by request.
    view.b *= p.q_orig;
    view.seqlen_q = 64;
    if (p.q_orig > 1) {
        view.q_batch_stride = 64 * p.q_row_stride;
        view.o_batch_stride = 64 * p.o_row_stride;
        view.indices_batch_stride = p.indices_row_stride;
        view.extra_indices_batch_stride = p.extra_indices_row_stride;
    }
    wi::launch_fused_hs64_wi<T>(view, view.b, stream);
}

void run_v40_head_split(const Flash_fwd_params& p, hggcStream_t stream) {
    const bool extra = p.extra_topk > 0;
    if (!extra && (p.topk <= 128 || p.topk == 256)) {
        typename wi::V4Hs64K32::FusedParams view{};
        static_cast<Flash_fwd_params&>(view) = p;
        view.b *= p.q_orig;
        view.seqlen_q = 64;
        if (p.q_orig > 1) {
            view.q_batch_stride = 64 * p.q_row_stride;
            view.o_batch_stride = 64 * p.o_row_stride;
            view.indices_batch_stride = p.indices_row_stride;
        }
        if (wi::V4Hs64K32::supports_swa(view)) {
            wi::launch_fused_hs64_wi<wi::V4Hs64K32>(view, wi::V4Hs64K32::swa_grid_rows(view), stream);
            return;
        }
        if (p.topk <= 128) {
            launch_v40_head_split<true>(p, stream);
            return;
        }
    }
    launch_v40_head_split<false>(p, stream);
}

// Share the paired-warp PV layout across plain, BF16, block32 and channelwise stores.
using SharedPacked = wi::FusedHs64PackedTraits<false, true, 128, Hs64Worklist::Flat, 89, true, false>;
using SharedWide = wi::FusedHs64HeadSplitWiTraits<
    SharedPacked, true, false, true, false, false, false, true, true, true, true>;
template<bool Main256, bool Strided = false>
struct SharedHs64Decode : head_split::PlainOutput, wi::FusedHs64ExactOnlineTraits<
        std::conditional_t<Main256, wi::FusedHs64Fp8WideTraits<SharedWide, 7, 80>,
            std::conditional_t<Strided, wi::FusedHs64Fp8WideTraits<SharedWide, 7, 80, true, 6, 2>,
                               wi::FusedHs64Fp8WideTraits<SharedWide, 7, 0>>>, 4> {
    static constexpr bool kSupportsPlain = true;
    static constexpr bool kDualPool256 = Main256;
};

template<bool Main256, bool Strided = false, bool Channel = false>
__global__ void __launch_bounds__(512, 1, 1) flash_sparse_decode_wg_kernel_hs64_head_split(
    __grid_constant__ const wi::FusedHs64Params<false> p) {
#if ACOMPUTE_VERSION >= 10500
    static_assert(!Channel || Main256);
    using Base = SharedHs64Decode<Main256, Strided>;
    using Layout = std::conditional_t<Channel, head_split::PairedOutput<Base, false, true>, Base>;
    // With large compressed pools, run consecutive queries across a full
    // wave. Otherwise keep neighboring requests local to three CTAs.
    constexpr int cores = 39;
    const bool strided = Main256 ? gridDim.z > cores : Strided;
    const int neighbors = strided ? cores : 3;
    const int groups = strided ? 4 : cores / 3;
    const int group = blockIdx.z / neighbors;
    const int rows = p.b / groups, tail = p.b % groups;
    const int start = group * rows + min(group, tail);
    const int end = start + rows + (group < tail);
    extern __shared__ char storage[];
    #pragma unroll 1
    for (int query = start + blockIdx.z % neighbors; query < end; query += neighbors) {
        head_split::run_query_impl<Layout, false, true, true, false, true>(p, query, storage);
        if (query + neighbors < end) __syncthreads();
    }
#endif
}

static bool launch_shared_fp8_decode(const wi::FusedHs64Params<false>& view, hggcStream_t stream) {
    const int rows = view.b;
    constexpr size_t bytes = sizeof(SharedHs64Decode<false>::SharedMemoryPlan);
    static_assert(bytes == sizeof(SharedHs64Decode<true>::SharedMemoryPlan));
    const uint64_t pool_bytes = uint64_t(view.extra_num_blocks) * view.extra_k_batch_stride;
    const bool strided = rows >= 8 * 39 && pool_bytes >= uint64_t(rows) * (15u << 20);
    // Keep the 8-warp channel reduction out of the plain/BF16/block32 hot loop.
    auto kernel = view.channel_output ? &flash_sparse_decode_wg_kernel_hs64_head_split<true, false, true>
                : view.topk == 256 ? &flash_sparse_decode_wg_kernel_hs64_head_split<true>
                : strided ? &flash_sparse_decode_wg_kernel_hs64_head_split<false, true>
                          : &flash_sparse_decode_wg_kernel_hs64_head_split<false>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    kernel<<<dim3(1, 1, strided ? 4 * 39 : 39), 512, bytes, stream>>>(view);
    CHECK_CUDA_KERNEL_LAUNCH();
    return true;
}

bool try_v41_fp8_head_split(const Flash_fwd_params& p, hggcStream_t stream) {
    // Called only for packed FP8/FP8 on SM89 with 39 CUs. Both pools
    // have contiguous 528-byte rows and the CA index copy is vectorized.
    const int sq = p.q_orig;
    const int rows = p.b * sq;
    if ((p.topk != 128 && p.topk != 256) || rows < 2 * 39 || !(p.scale_softmax > 0.f && p.scale_softmax <= 1.f) ||
        p.o_batch_stride <= 0 || p.o_batch_stride % 8 != 0 ||
        (reinterpret_cast<uintptr_t>(p.extra_indices_ptr) & 15) ||
        (p.extra_indices_batch_stride / sq) % 4 != 0 ||
        int64_t(p.extra_num_blocks) * p.extra_page_block_size > std::numeric_limits<int>::max() ||
        !sparse_decode_hs64_v41_cache_range_supported(p.num_blocks, p.page_block_size, 528,
            kHs64V41Fp8RowUnitBytes, p.k_batch_stride))
        return false;

    wi::FusedHs64Params<false> view{};
    static_cast<Flash_fwd_params&>(view) = p;
    view.b = rows;
    view.seqlen_q = 64;
    view.q_batch_stride /= sq;
    view.o_batch_stride /= sq;
    view.indices_batch_stride /= sq;
    view.extra_indices_batch_stride /= sq;
    return launch_shared_fp8_decode(view, stream);
}
} // namespace flashmla::dsa::hs64

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {
static bool try_shared_fp8_decode(const Params& p) {
    using namespace flashmla::dsa;
    if (p.enable_q_norm || !p.extra_kv || p.extra_topk != 512 ||
        (p.output_format != OutputFormat::BF16 && p.output_format != OutputFormat::FP8) ||
        p.page_block_size != 256 || p.extra_page_block_size != 64 ||
        p.stride_kv_s_kv != 256 * 528 || p.stride_extra_kv_block != 64 * 528 ||
        !(p.sm_scale > 0.f && p.sm_scale <= 1.f) ||
        !sparse_decode_hs64_v41_cache_range_supported(p.num_blocks, p.page_block_size, 528,
            kHs64V41Fp8RowUnitBytes, p.stride_kv_s_kv))
        return false;
    auto view = make_fused_hs64_decode_params<false>(OutputParams<false>{p});
    // The shared launcher uses one parameter type for all output formats.
    view.channel_output = p.per_token_scale;
    return has_aligned_hs64_query_inputs(view) && hs64::launch_shared_fp8_decode(view, p.stream);
}
} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn

#include "decode/sparse/v32_head_split.cuh"
#include "decode/sparse/v32_head_split_long.cuh"
