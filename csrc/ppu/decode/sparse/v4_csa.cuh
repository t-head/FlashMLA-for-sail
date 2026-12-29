// SPDX-License-Identifier: Apache-2.0
// Unsplit CSA and HCA rows of the V4 paired instance on PPU15.
// Adapted from the TIRx bp23_0 and ts406 schedules.
// Included from sparse_decode_wg.cuh in namespace flashmla::dsa::v41.
#pragma once
#include "kerutils/common/api_compat.h"
namespace v40_csa {
constexpr int kCUs = 39; // V40 paired host gate checks M890P2.
constexpr int kExtraPitch = 37440;
constexpr int kExtraTokens = 1024;

inline int grid_size(const Flash_fwd_params& p, int output_stride = 512) {
    const int64_t rows = int64_t(p.b) * p.q_orig;
    if ((p.topk != 128 && p.topk != 256) || p.page_block_size != p.topk) return 0;
    const int main_pitch = p.topk * 585;
    const bool hca = p.extra_page_block_size == 2;
    const int extra_pitch = hca ? 1728 : kExtraPitch;
    const bool extra_topk_ok = hca ? (p.extra_topk >= 64 && p.extra_topk <= kExtraTokens && p.extra_topk % 64 == 0)
                                   : (p.extra_topk == kExtraTokens);
    if (!p.extra_k_ptr || !p.extra_indices_ptr || p.tile_scheduler_metadata_ptr || p.b < 2 || p.h != 1 ||
        p.ngroups != 128 || p.q_orig <= 0 || rows < 8 * kCUs || rows > INT_MAX - kCUs || p.d != 512 ||
        p.d_v != 512 || p.q_head_stride != 512 || p.o_row_stride != output_stride ||
        (reinterpret_cast<uintptr_t>(p.o_ptr) & 15) || p.o_batch_stride % 8 != 0 ||
        !extra_topk_ok ||
        (p.extra_page_block_size != 64 && p.extra_page_block_size != 2) ||
        p.k_batch_stride != main_pitch || p.extra_k_batch_stride != extra_pitch || p.num_blocks <= 0 ||
        p.extra_num_blocks <= 0 || p.num_blocks > INT_MAX / (main_pitch / 4) ||
        p.extra_num_blocks > INT_MAX / (extra_pitch / 4))
        return 0;
    // Split a thin final wave by head, with no partial sums or combine.
    const int tail = int(rows % kCUs);
    return int(rows) + ((!hca && p.topk == 128 && rows < 1024 && 4 * tail <= kCUs) ? 3 * tail : 0);
}

inline int swa_grid_size(const Flash_fwd_params& p, int output_stride = 512, int min_rows = 2) {
    const int64_t rows = int64_t(p.b) * p.q_orig;
    if (p.extra_k_ptr || p.extra_indices_ptr || p.extra_topk > 0 || p.tile_scheduler_metadata_ptr)
        return 0;
    if ((p.topk != 128 && p.topk != 256) || (p.page_block_size != 128 && p.page_block_size != 256)) return 0;
    const int main_pitch = p.page_block_size * 585;
    if (p.b < 1 || p.h != 1 || p.ngroups != 128 || p.q_orig <= 0 ||
        rows < min_rows || rows > INT_MAX || p.d != 512 || p.d_v != 512 ||
        p.q_head_stride != 512 || (reinterpret_cast<uintptr_t>(p.q_ptr) & 15) ||
        p.q_batch_stride % 8 != 0 || p.q_row_stride % 8 != 0 ||
        p.o_row_stride != output_stride || (reinterpret_cast<uintptr_t>(p.o_ptr) & 15) ||
        p.o_batch_stride % 8 != 0 || !(p.scale_softmax_log2 > 1e-3f && p.scale_softmax <= 1.f) ||
        p.k_batch_stride != main_pitch || p.num_blocks <= 0 ||
        p.num_blocks > INT_MAX / (main_pitch / 4))
        return 0;
    return rows < kCUs ? int(rows) : kCUs;
}

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
__device__ __forceinline__ unsigned pack_pair(float lo, float hi) {
    return cutlass::platform::bit_cast<unsigned>(FLASH_MLA_FLOATS2BF162_RN(lo, hi));
}

template <int Rows>
__device__ __forceinline__ void copy_q(void* dst, const void* src, int row, int column) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        using Copy = cute::PPU0015_AIU_LOAD<cute::Int<Rows * 64 * 16>, cutlass::bfloat16_t, false, Rows, 64>;
        cute::AiuDesc desc;
        desc.init(static_cast<const uint8_t*>(src), 128, 512, 512);
        Copy::copy(dst, src, desc, column, row);
    }
}

// Ldmatrix consumes 16-byte units. Shift only the aligned base.
__device__ __forceinline__ unsigned tile_address(const void* p) {
    return cute::cast_smem_ptr_to_uint(p) >> 4;
}

using paired::mma;
using paired::needs_normalization;
using paired::offsets;
using paired::read_matrix;

// Expand a pair of E4M3 words to the four packed BF16 pairs consumed by a K tile.
// prepare_row() routes exponents above 134 to the checked converter. For the
// remaining rows we can fold the E4M3-to-BF16 exponent bias (127 - 7) into scale.
template <bool PermuteFirst>
__device__ __forceinline__ uint4 expand_kv(uint2 words, uint8_t scale_byte) {
    using cutlass::platform::bit_cast;
    const auto scale = bit_cast<__nv_bfloat162>((scale_byte + 120u) * 0x00800080u);
    auto scale_pair = [&](unsigned bits) {
        const auto x = bit_cast<__nv_bfloat162>(bits);
        if constexpr (PermuteFirst) {
            // Preserve signed zero on the FMA path.
            return bit_cast<unsigned>(__hfma2(x, scale, bit_cast<__nv_bfloat162>(0x80008000u)));
        } else {
            return bit_cast<unsigned>(__hmul2(x, scale));
        }
    };
    auto pairs = cute::make_tensor<unsigned>(cute::Shape<cute::_2, cute::_2>{});
    cute::for_each(cute::make_seq<2>{}, [&](auto i) {
        const unsigned word = i == 0 ? words.x : words.y;
        if constexpr (PermuteFirst) {
            // Only the first word needs a rotated copy. The second can
            // sign-extend in PRMT and leave the next Q fragment live.
            const unsigned rot = (word << 4) | (word >> 28);
            const unsigned lo = i == 0 ? __byte_perm(word, rot, 0x6150u) : __prmt(word, word, 0x9180u);
            const unsigned hi = i == 0 ? __byte_perm(word, rot, 0x4372u) : __prmt(word, word, 0xb3a2u);
            pairs(0, i) = scale_pair((lo & 0x087f087fu) << 4);
            pairs(1, i) = scale_pair((hi & 0x087f087fu) << 4);
        } else {
            // Interleave the low and high bytes of each BF16 lane.
            const unsigned rot = (word >> 4) | (word << 28);
            const unsigned lo = rot & 0xf0f0f0f0u;
            const unsigned hi = (word & 0x80808080u) | (rot & 0x07070707u);
            pairs(0, i) = scale_pair(__byte_perm(lo, hi, 0x5043u));
            pairs(1, i) = scale_pair(__byte_perm(lo, hi, 0x7261u));
        }
    });
    return make_uint4(pairs(0, 0), pairs(1, 0), pairs(0, 1), pairs(1, 1));
}

using BF = __nv_bfloat16;
struct Packet {
    uint2 sc;
    unsigned lo[7], hi[7];
    uint4 rope;
};
struct alignas(16) Frag {
    unsigned x[4];
};
struct alignas(128) Storage {
    BF q[6 * 128 * 64];
    BF k[1024 * 64];
    unsigned prob[4096];
    float stats[1024];
    // First two main packets are in registers. Stage later main and extra addresses here.
    int offs[2 * (128 + kExtraTokens)];
};
// The two planes of P share one per-thread base. Encode the second
// plane as an immediate, keeping two address registers free for QK.
constexpr int kPlaneBytes = sizeof(Storage::prob) / 2;
static_assert(kPlaneBytes == 8192);
static_assert(sizeof(Storage) <= sizeof(SparseDecodeV40PairedTraits::SharedMemoryOutPut));

__device__ __forceinline__ Packet fetch(const int* pool, int2 address, int lane) {
    Packet p;
    const int data = address.x + (lane % 8) * 4;
    p.sc = __ldg(reinterpret_cast<const uint2*>(pool + address.y));
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(pool + (data + i * 32)));
        p.lo[2 * i] = x.x;
        p.hi[2 * i] = x.y;
        p.lo[2 * i + 1] = x.z;
        p.hi[2 * i + 1] = x.w;
    }
    // Keep the word offset 32-bit so the vector load can use the pool base directly.
    const int tail = address.x + 96 + (lane % 8) * 2;
    const uint2 last = __ldg(reinterpret_cast<const uint2*>(pool + tail));
    p.lo[6] = last.x;
    p.hi[6] = last.y;
    p.rope = __ldg(reinterpret_cast<const uint4*>(pool + (data + 112)));
    return p;
}

template <bool Tail>
__device__ __forceinline__ void start_q(Storage& s, const SparseDecodeV40PairedTraits::Params& a, int hbase) {
    if constexpr (!Tail) {
        // Borrow the empty K bank until Q columns 384..511 are resident.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            copy_q<64>(s.k + (256 + j * 64) * 64, a.q, (j % 2) * 64, 384 + (j / 2) * 64);
        }
    }
#pragma unroll
    for (int j = 0; j < (Tail ? 8 : 6); ++j) {
        constexpr int height = Tail ? 64 : 128;
        copy_q<height>(s.q + j * height * 64, a.q, (hbase / 64) * 64, j * 64);
    }
    cute::cp_async_fence();
}

// grid_size() admits unsplit K rows with fixed page sizes and storage lengths.
__device__ __forceinline__ SparseDecodeV40PairedTraits::Params row_task(
        const Flash_fwd_params& p, int64_t batch, int64_t query) {
    auto a = make_sparse_decode_v41_row<SparseDecodeV40PairedTraits, true>(p, batch, query);
    a.out = static_cast<cutlass::bfloat16_t*>(p.o_ptr) + batch * p.o_batch_stride + query * 65536;
    a.lse = static_cast<float*>(p.softmax_lse_ptr) + batch * p.seqlen_q + query * 128;
    return a;
}

// Check one row before publishing any addresses to the steady loop.
// Invalid rows use the regular masked paired path. Codes above 134 take
// its two-step conversion, so no BF16 exponent bias can overflow.
using Task = SparseDecodeV40PairedTraits::Params;
template <bool Dense, class Row>
__device__ __forceinline__ bool prepare_row(const Row& a, bool full,
                                            Packet& init, Packet& second) {
    extern __shared__ char wksp_buf[];
    auto& s = *reinterpret_cast<Storage*>(wksp_buf);
    if (a.main_length < 128 || a.main_length > a.quant_page_size ||
        a.extra_length <= 0 || a.extra_length > a.extra_storage_topk) return false;
    if (!full && (a.extra_length != kExtraTokens || a.extra_page_size != 64)) return false;
    const unsigned t = threadIdx.x;
    const int im0 = __ldg(a.indices + t / 8);
    const int im1 = __ldg(a.indices + t / 8 + 64);
    const bool live0 = Dense || int(t) < a.extra_length;
    const bool live1 = Dense || int(t) + 512 < a.extra_length;
    // Duplicate a live key in padded lanes. Its score is masked before softmax.
    const int i0 = __ldg(a.extra_indices + (live0 ? t : 0));
    const int i1 = __ldg(a.extra_indices + (live1 ? t + 512 : 0));
    const int prefix = Dense ? 0 : ((a.main_length - 128 + 63) / 64) * 64;
    const int im2 = int(t) < prefix ? __ldg(a.indices + (int(t) + 128 < a.main_length ? t + 128 : 0)) : 0;
    // Let the Q transfer overlap the index checks and the first two KV reads.
    // The rejected path drains it before the paired kernel can reuse the buffer.
    if constexpr (std::is_same_v<Row, Task>) {
        if (full) start_q<false>(s, a, 0);
    } else {
        a.start_q(s);
    }
    const bool m0 = unsigned(im0) < unsigned(a.s_kv);
    const bool m1 = unsigned(im1) < unsigned(a.s_kv);
    const bool e0 = unsigned(i0) < unsigned(a.extra_s_kv);
    const bool e1 = unsigned(i1) < unsigned(a.extra_s_kv);
    // In the dense path one predicate guards all four addresses.
    const bool valid = m0 & m1 & e0 & e1;
    auto extra_address = [&](int idx) {
        return !Dense && a.extra_page_size == 2 ? offsets<2>(idx) : offsets<64>(idx);
    };
    const int2 a0 = extra_address((Dense ? valid : e0) ? i0 : 0);
    const int2 a1 = extra_address((Dense ? valid : e1) ? i1 : 0);
    auto large = [](const int* kv, int2 off) {
        return needs_normalization(__ldg(reinterpret_cast<const uint2*>(kv + off.y)));
    };
    const auto* extra = reinterpret_cast<const int*>(a.extra_kv);
    const auto* main = reinterpret_cast<const int*>(a.kv);
    // Eight threads cover one main key. Reuse the scale words fetched with
    // its payload. The host guard ensures slot zero exists for rejected lanes.
    auto main_address = [&](int idx) {
        return Dense || a.quant_page_size == 128 ? offsets<128>(idx) : offsets<256>(idx);
    };
    init = fetch(main, main_address((Dense ? valid : m0) ? im0 : 0), t);
    second = fetch(main, main_address((Dense ? valid : m1) ? im1 : 0), t);
    int bad = !valid;
    // For a full extra pool both loads are unconditional and independent.
    if (Dense || a.extra_length == kExtraTokens) {
        bad |= large(extra, a0);
        bad |= large(extra, a1);
    } else {
        if (live0) bad |= large(extra, a0);
        if (live1) bad |= large(extra, a1);
    }
    bad |= needs_normalization(init.sc);
    bad |= needs_normalization(second.sc);
    auto store = [&](int pos, int2 address) {
        cutlass::arch::shared_store<8>(cute::cast_smem_ptr_to_uint(s.offs + pos * 2), &address);
    };
    if (int(t) < prefix) {
        const bool ok = unsigned(im2) < unsigned(a.s_kv);
        const int2 addr = offsets<256>(ok ? im2 : 0);
        bad |= !ok;
        bad |= large(main, addr);
        store(t, addr);
    }
    store(prefix + t, a0);
    store(prefix + t + 512, a1);
    const unsigned vote = __any_sync(0xffffffffu, bad);
    if (!(t & 31)) s.prob[t / 32] = vote;
    __syncthreads();
    const int reject = __any_sync(0xffffffffu, s.prob[t % 16]);
    // Accepted rows only touch Q, K and offsets before the next CTA
    // barrier in run_row(). Only fallback can reuse the vote slots earlier.
    if (__builtin_ppu_to_uniform_b32(reject)) {
        __syncthreads();
        if (full) {
            cute::cp_async_wait<0>();
            __syncthreads();
        }
        return false;
    }
    return true;
}

__device__ __forceinline__ bool dense_csa(const SparseDecodeV40PairedTraits::Params& a) {
    return a.quant_page_size == 128 && a.main_length == 128 &&
           a.extra_page_size == 64 && a.extra_length == kExtraTokens;
}

template <bool PermuteFirst = false>
__device__ __forceinline__ void publish(BF* ks, int bank, unsigned row, unsigned lane, const Packet& p, int i) {
    const int half = (lane % 8) / 4;
    const int base = (row / 32) * 512 + (row / 16 % 2) * 32 + row % 16;
    const int column = i < 6 ? (lane % 4) * 16 + (i % 2) * 8 : (lane % 8) * 8;
    const int tile = i < 6 ? (i / 2) * 64 : 192 + (i - 6) * 16;
    const int anchor = base * 64 + (i < 6 ? half * 1024 : 0) + (column ^ ((row % 8) * 8));
    // The per-row anchor never sets bit 14. Leave the tile as a store immediate.
    const int offset = anchor | (bank * 16384);
    BF* dst = ks + (offset + tile * 64);
    uint4 value;
    if (i == 7) {
        value = p.rope;
    } else {
        const auto scale = paired::scale_code(p.sc, i, half);
        value = expand_kv<PermuteFirst>(make_uint2(p.lo[i], p.hi[i]), scale);
    }
    cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(dst), &value);
}

__device__ __forceinline__ void decode(BF* ks, int bank, unsigned row, unsigned lane, const Packet& p) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
        publish(ks, bank, row, lane, p, i);
}

// Store the data and scale offsets of keys r and r+32 together. Each
// producer can then read both halves of the next K64 tile in one load.
__device__ __forceinline__ void init_tail_offsets(int* offs, const int* ex, int tid) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int key = tid + j * 512;
        const int2 addr = offsets<64>(ex[key]);
        const int pair = (key / 64) * 32 + key % 32;
        const int half = (key / 32) % 2;
        cutlass::arch::shared_store<8>(cute::cast_smem_ptr_to_uint(offs + pair * 4 + half * 2), &addr);
    }
}

// Physical warps 8..15 produce both K32 halves while the consumers run
// QK and PV on the current bank. The caller synchronizes the whole CTA.
__device__ __forceinline__ void prefetch_tail(int step, int row, int lane, const int* ix, const int* main,
                                              const int* extra, const int* offs, BF* ks) {
    if (step >= 17) return;

    Packet low, high;
    if (step == 0) {
        // The prologue already decoded the first 64 main keys.
        const int2 lo = offsets<128>(ix[row + 32]);
        const int2 hi = offsets<128>(ix[row + 64]);
        low = fetch(main, lo, lane);
        high = fetch(main, hi, lane);
    } else {
        const int pair = (step - 1) * 32 + (row - 32);
        int4 pair_offsets;
        cutlass::arch::shared_load<16>(&pair_offsets, cute::cast_smem_ptr_to_uint(offs + pair * 4));
        low = fetch(extra, make_int2(pair_offsets.x, pair_offsets.y), lane);
        high = fetch(extra, make_int2(pair_offsets.z, pair_offsets.w), lane);
    }
    const int bank = 1 - step % 2;
    decode(ks, bank, row - 32, lane, low);
    decode(ks, bank, row, lane, high);
}

// Eight pairs of warps. A pair shares 16 heads, partitions K64 into
// two K32 halves for QK, then partitions the 512 output columns for PV.
struct Lane {
    unsigned phys, lane, tid, wg, w, row, qw;
    __device__ __forceinline__ explicit Lane(int hbase) {
        phys = __shfl_sync(0xffffffffu, unsigned(threadIdx.x) >> 5, 0) & 15u;
        lane = threadIdx.x % 32;
        wg = (phys / 4) % 2;
        w = (phys / 8) * 4 + phys % 4;
        tid = wg * 256 + w * 32 + lane;
        row = phys * 4 + lane / 8;
        qw = (w + hbase / 16) % 4;
    }
    __device__ __forceinline__ void sync() const {
        group_barrier_sync(1 + w, 64);
    }
    __device__ __forceinline__ void exchange(const void* write, const void* read,
                                             const float* src, float* dst) const {
        const uint2 pair = make_uint2(__float_as_uint(src[0]), __float_as_uint(src[1]));
        cutlass::arch::shared_store<8>(cute::cast_smem_ptr_to_uint(write), &pair);
        sync();
        uint2 peer;
        cutlass::arch::shared_load<8>(&peer, cute::cast_smem_ptr_to_uint(read));
        dst[0] = __uint_as_float(peer.x);
        dst[1] = __uint_as_float(peer.y);
    }
    __device__ __forceinline__ void exchange(float* ss, const float* src, float* dst) const {
        exchange(ss + tid * 2, ss + (tid ^ 256) * 2, src, dst);
    }
};

template <bool Tail, bool Publish = true, bool First16 = false>
__device__ __forceinline__ void qk(Storage& s, const Lane& t, int bank, const Packet& next,
                                   const Frag* resident, float* scores) {
    // Both warp groups must publish the following packet, even when
    // only the first K16 contributes to the current window.
    constexpr int parts = First16 ? 1 : 2;
    Frag q[2], k[2][parts];
    const unsigned kbase = __builtin_ppu_to_uniform_b32(tile_address(s.k) + bank * 2048 + t.wg * 4096);
    auto fill = [&](int j) {
        const int side = j / 4 % 2;
        const int col = (j % 4) * 16 + side * 8;
        if (Tail || j < 24) {
            const int qr = (j / 8) * (Tail ? 128 : 256) + (Tail ? t.qw : t.w) * 16;
            const unsigned row_base = tile_address(s.q) + qr * 8;
            // Use a warp-uniform base for the final streamed Q tile (j = 16..23).
            // The remaining Q fragments are already resident in registers.
            const unsigned qb = !Tail && j >= 16 ? __builtin_ppu_to_uniform_b32(row_base) : row_base;
            read_matrix<false>(q + j % 2, qb + col / 8, (Tail ? 513 : 1025) - 2 * side, 64);
        }
#pragma unroll
        for (int r = 0; r < parts; ++r) {
            // Issue the other K half first at the three packet boundaries.
            // Keep its original fragment slot and the MMA accumulation order.
            const int n = r ^ int(!First16 && !Tail && (j == 16 || j == 19 || j == 22));
            const int kr = (j / 8) * 64 + n * 32;
            read_matrix<false>(&k[j % 2][n], kbase + kr * 8 + col / 8, 64, 129 - 2 * side);
        }
    };
    fill(0);
    fill(1);
    // Resolve resident indices before scalar replacement. A runtime select
    // here makes HGGC address the Q array through thread-local memory.
    cute::for_each(cute::make_seq<32>{}, [&](auto jj) {
        constexpr int j = decltype(jj)::value;
#pragma unroll
        for (int n = 0; n < parts; ++n) {
            if constexpr (Tail || j < 24)
                mma(scores + n * 8, q + j % 2, &k[j % 2][n]);
            else
                mma(scores + n * 8, resident + (j - 24), &k[j % 2][n]);
        }
        if constexpr (j + 2 < 32) fill(j + 2);
        // Drain the next packet between QK MMAs, freeing register pairs early.
        if constexpr (!Tail && Publish) {
            if (j == 0) publish(s.k, 1 - bank, t.row, t.lane, next, 7);
            if (j == 3) publish(s.k, 1 - bank, t.row, t.lane, next, 6);
            if (j == 6) publish(s.k, 1 - bank, t.row, t.lane, next, 4);
            if (j == 9) publish(s.k, 1 - bank, t.row, t.lane, next, 5);
            // Use BF16 FMA for the last four FP8 stores to overlap scaling with QK.
            if (j == 13) publish<true>(s.k, 1 - bank, t.row, t.lane, next, 2);
            if (j == 16) publish<true>(s.k, 1 - bank, t.row, t.lane, next, 3);
            if (j == 19) publish<true>(s.k, 1 - bank, t.row, t.lane, next, 0);
            if (j == 22) publish<true>(s.k, 1 - bank, t.row, t.lane, next, 1);
        }
    });
}

template <bool Tail, bool Last = false>
__device__ __forceinline__ void normalize(Storage& s, const Lane& t, int offset_step, bool prefetch,
                                          float scale, const int* pool,
                                          Packet& next, float* scores, float* maxima, float* sums,
                                          unsigned* pack, float* acc) {
    float r[2], peer[2], alpha[2];
    int2 addr;
    if constexpr (!Tail && !Last) {
        const int offset = offset_step * 64 + t.row;
        cutlass::arch::shared_load<8>(&addr, cute::cast_smem_ptr_to_uint(s.offs + 2 * offset));
    }
    // The host gate guarantees a positive scale. Reduce the rounded logits
    // directly so the peak contributes exp2(0) without another multiply.
#pragma unroll
    for (int i = 0; i < 16; ++i)
        scores[i] = __fmul_rn(scores[i], scale);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        float partial[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = j * 8 + 2 * g;
            partial[j] = fmaxf(fmaxf(scores[i], scores[i + 1]), fmaxf(scores[i + 4], scores[i + 5]));
        }
        r[g] = fmaxf(partial[0], partial[1]);
        r[g] = fmaxf(r[g], __shfl_xor_sync(0xffffffffu, r[g], 1));
        r[g] = fmaxf(r[g], __shfl_xor_sync(0xffffffffu, r[g], 2));
    }
    if constexpr (Tail) t.exchange(s.stats, r, peer);
    else {
        // The preceding CTA barrier retired all reads of the old P tile.
        // Write to the peer so each lane reads and then replaces its own slot.
        t.exchange(s.prob + (t.tid ^ 256) * 4, s.prob + t.tid * 4, r, peer);
    }
    if constexpr (!Tail && !Last) {
        if (prefetch) next = fetch(pool, addr, t.lane);
    }
    // Each warp holds 32 keys. Merge both halves before updating the
    // running max and denominator. The ballot only controls the O multiply.
    unsigned rescale[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        r[g] = fmaxf(r[g], peer[g]);
        if constexpr (!Tail) rescale[g] = __ballot_sync(0xffffffffu, r[g] > maxima[g]);
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        r[g] = fmaxf(r[g], maxima[g]);
        alpha[g] = exp2f(maxima[g] - r[g]);
        maxima[g] = r[g];
        sums[g] *= alpha[g];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const int i = 2 * j + a;
            const float x = scores[i] - maxima[j % 2];
            scores[i] = __exp2f(x);
        }
        pack[j] = pack_pair(scores[2 * j], scores[2 * j + 1]);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto base = cute::cast_smem_ptr_to_uint(s.prob + t.tid * 4);
        cutlass::arch::shared_store<16>(base + j * kPlaneBytes, pack + j * 4);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
        sums[j % 2] += scores[j * 2] + scores[j * 2 + 1];
    if constexpr (Tail) {
        rescale[0] = rescale[1] = __ballot_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f);
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        if (rescale[g]) {
#pragma unroll
            for (int i = 0; i < 64; ++i)
                acc[(i / 2) * 4 + 2 * g + i % 2] *= alpha[g];
        }
    }
}

// A short tail has only one live K16 fragment. The two output halves
// read the same P plane, retaining the full tile's PV accumulation order.
template <bool Tail, bool Last, bool First16 = false>
__device__ __forceinline__ void pv(Storage& s, const Lane& t, int bank, unsigned* pack, float* acc) {
    constexpr int depth = First16 ? 6 : 9;
    constexpr int count = First16 ? 16 : 64;
    Frag v[depth];
    const unsigned vbase0 = __builtin_ppu_to_uniform_b32(
        tile_address(s.k) + bank * 2048 + t.wg * (First16 ? 1024 : 5120));
    const unsigned vbase1 = __builtin_ppu_to_uniform_b32(tile_address(s.k) + bank * 2048 + 4096 - t.wg * 3072);
    auto fill = [&](int j) {
        const unsigned vbase = j < 32 ? vbase0 : vbase1;
        const int row = (j / 8 % 2) * 64 + (j / 16 % 2) * 32;
        read_matrix<true>(v + j % depth, vbase + row * 8 + (j % 4) * 2 + (j / 4 % 2), 128, 64);
    };
#pragma unroll
    for (int j = 0; j < depth; ++j)
        fill(j);
    auto peer = [&]() { return cute::cast_smem_ptr_to_uint(s.prob + (t.tid ^ 256) * 4); };
    if constexpr (First16) {
        t.sync();
        if (t.wg) cutlass::arch::shared_load<16>(pack, peer());
    }
#pragma unroll
    for (int j = 0; j < count; ++j) {
        if (j == 26) t.sync();
        if (j == 26 || j == 37) {
            const int side = j == 37;
            cutlass::arch::shared_load<16>(pack + 8 + side * 4, peer() + side * kPlaneBytes);
        }
        mma(acc + (j % 16) * 8, pack + (j / 16) * 4, v + j % depth);
        // All readers have issued their last shared V load by this point.
        if (!Tail && !Last && j == 55) __syncthreads();
        if (j + depth < count) fill(j + depth);
    }
    if constexpr (First16) __syncthreads();
}

template <bool Tail, class Row>
__device__ __forceinline__ void finish(const Row& a, Storage& s, const Lane& t, int hbase, float* sums,
                                      float* maxima, float* acc) {
    // Each warp covers 16 heads. Both half-warps read the same contiguous
    // 16 sinks before the denominator exchange. A missing sink has zero mass.
    float raw = -INFINITY;
    if (a.attn_sink) {
        const float* addr = a.attn_sink + hbase + t.w * 16 + (t.lane % 16);
        raw = __ldg(addr);
    }
    const int h = hbase + t.w * 16 + t.lane / 4;
    float peer[2], deltas[2], totals[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        sums[g] += __shfl_xor_sync(0xffffffffu, sums[g], 1);
        sums[g] += __shfl_xor_sync(0xffffffffu, sums[g], 2);
    }
    t.exchange(s.stats, sums, peer);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int head = h + g * 8;
        const float total = sums[g] + peer[g];
        if (t.wg == 0 && t.lane % 4 == 0)
            static_cast<float*>(a.lse)[head] = (maxima[g] + log2f(total)) * 0.6931471805599453f;
        const float delta = __shfl_sync(0xffffffffu, raw, t.lane / 4 + g * 8) * float(M_LOG2E) - maxima[g];
        totals[g] = total;
        deltas[g] = delta;
    }
    // Test both heads together and keep the original overflow-safe formula.
    if (__builtin_expect(deltas[0] > 126.f || deltas[1] > 126.f, false)) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            if (deltas[g] > 126.f) {
                const float inv = exp2f(-deltas[g]);
                sums[g] = inv / fmaf(totals[g], inv, 1.f);
            } else {
                sums[g] = 1.f / (totals[g] + exp2f(deltas[g]));
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g)
            sums[g] = 1.f / (totals[g] + exp2f(deltas[g]));
    }
    if constexpr (!std::is_same_v<Row, Task>) {
        static_assert(!Tail);
        a.store(s, t, sums, acc);
        return;
    }
    auto frag = paired::output_fragment(acc);
    auto* out = reinterpret_cast<unsigned*>(a.out);
    // Keep the compact scalar stores on the split tail. Only four of
    // the sixteen warps write output on this path.
    if constexpr (Tail) {
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            const int g = i / 32, c = i % 32;
            const int col = t.wg * 128 + c * 4 + t.lane % 4;
            out[(h + g * 8) * 256 + col] = pack_pair(frag(0, g, c) * sums[g], frag(1, g, c) * sums[g]);
        }
        return;
    }
    // Transpose a 4x4 tile of BF16 pairs in registers so each lane
    // writes four contiguous words to the same head with one 16-byte store.
    const int word = h * 256 + t.wg * 128 + (t.lane % 4) * 4;
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
        // Keep normalization, packing and shuffles close to this store.
        __ppu_sched_bound();
        const int g = i / 32;
        const int c = i % 32;
        unsigned p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = pack_pair(frag(0, g, c + j) * sums[g], frag(1, g, c + j) * sums[g]);
        }
        paired::transpose4_lane(p, t.lane);
        *reinterpret_cast<uint4*>(out + (word + g * 2048 + c * 4)) = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

template <bool Tail, bool Dense, class Row>
__device__ __forceinline__ void run_row(const Row& a, const Packet& initial, Packet next, int hbase) {
    extern __shared__ char wksp_buf[];
    auto& s = *reinterpret_cast<Storage*>(wksp_buf);
    const Lane t(hbase);
    const auto* main = reinterpret_cast<const int*>(a.kv);
    const auto* extra = reinterpret_cast<const int*>(a.extra_kv);
    if constexpr (Tail) {
        start_q<true>(s, a, hbase);
        init_tail_offsets(s.offs, a.extra_indices, t.tid);
    }
    alignas(16) float acc[128] = {};
    float maxima[2] = {kV4InitialMax, kV4InitialMax};
    float sums[2] = {};
    // Full rows keep Q columns 384..511 in registers across all K64 steps.
    // The final barrier releases their temporary slots in the second K bank.
    Frag resident[8];
    decode(s.k, 0, t.row, t.lane, initial);
    cute::cp_async_wait<0>();
    __syncthreads();
    if constexpr (!std::is_same_v<Row, Task>) a.rotate_q(s);
    if constexpr (!Tail) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            read_matrix<false>(resident + j, tile_address(s.k) + (256 + t.w * 16) * 8 + (j % 4) * 2 + j / 4,
                               1025 - 2 * (j / 4), 64);
        }
    }
    __syncthreads();
    // Only pool ends need a mask. Never combine keys from different K64
    // updates. A peeled final iteration can omit the next packet and fence.
    constexpr cute::Int<64> full{};
    constexpr cute::Int<16> short_k{};
    constexpr cute::Int<0> masked{};
    auto tile = [&](auto last, auto width, int step, int live, const int* pool, bool prefetch, int offset) {
        constexpr bool final_tile = decltype(last)::value;
        constexpr bool first16 = decltype(width)::value == 16;
        const int bank = step & 1;
        alignas(16) float scores[16] = {};
        alignas(16) unsigned pack[16];
        // Both groups publish the next KV packet on an interior K16 tile.
        if (!first16 || !final_tile || !t.wg)
            qk<Tail, !final_tile, first16>(s, t, bank, next, resident, scores);
        if constexpr (decltype(width)::value != 64) {
            if (first16 || live) {
#pragma unroll
                for (int i = 0; i < (first16 ? 8 : 16); ++i) {
                    const int key = t.wg * 32 + (i / 4) * 8 + 2 * (t.lane % 4) + i % 2;
                    if (key >= live) scores[i] = -INFINITY;
                    if constexpr (first16) scores[i + 8] = -INFINITY;
                }
            }
        }
        normalize<Tail, final_tile>(s, t, offset, prefetch, a.sm_scale_div_log2,
                                    pool, next, scores, maxima, sums, pack, acc);
        if constexpr (decltype(width)::value == 0 && !final_tile) {
            if (a.extra_page_size == 64 && live && live <= 16) {
                pv<Tail, final_tile, true>(s, t, bank, pack, acc);
                return;
            }
        }
        pv<Tail, final_tile, first16>(s, t, bank, pack, acc);
    };
    constexpr std::true_type yes{};
    constexpr std::false_type no{};
    if constexpr (Tail) {
#pragma unroll 1
        for (int step = 0; step < 18; ++step) {
            if (t.w < 2) tile(no, full, step, 0, extra, false, 0);
            if (t.phys >= 8) prefetch_tail(step, t.row, t.lane, a.indices, main, extra, s.offs, s.k);
            __syncthreads();
        }
    } else if constexpr (Dense) {
        // The window is already resident or in flight. All remaining
        // packets use the extra pool and all 18 tiles are complete.
#pragma unroll 1
        for (int step = 0; step < 17; ++step)
            tile(no, full, step, 0, extra, step < 16, step % 16);
        // The last PV has no successor. Do not decode or publish a stale packet.
        tile(yes, full, 17, 0, extra, false, 0);
    } else if (a.extra_page_size == 2 && a.main_length > 144) {
        // With short compressed pools around a wide window a single
        // loop avoids the separate main, steady and drain phases.
        const int main_steps = (a.main_length + 63) / 64;
        const int steps = main_steps + (a.extra_length + 63) / 64;
#pragma unroll 1
        for (int step = 0; step < steps; ++step) {
            const int live = step == main_steps - 1 ? (a.main_length & 63)
                           : step == steps - 1 ? (a.extra_length & 63) : 0;
            const bool prefetch = step + 2 < steps;
            tile(no, masked, step, live, step + 2 < main_steps ? main : extra, prefetch, prefetch ? step : 0);
        }
    } else {
        const int main_steps = (a.main_length + 63) / 64;
        const int steps = main_steps + (a.extra_length + 63) / 64;
        int first = 0;
        // Only wide main pools can require another main packet or a
        // partial main tile after the two packets staged by prepare_row().
        if (main_steps > 2) {
            const bool short_window = a.main_length <= 144;
#pragma unroll 1
            for (int step = 0; step < main_steps - int(short_window); ++step) {
                const int live = step == main_steps - 1 ? a.main_length & 63 : 0;
                tile(no, masked, step, live, step + 2 < main_steps ? main : extra, step + 2 < steps, step);
            }
            if (short_window) {
                const bool prefetch = a.extra_length > 64;
                tile(no, short_k, 2, a.main_length - 128, extra, prefetch, prefetch ? 2 : 0);
            }
            first = main_steps;
        }
        // The steady loop always prefetches from the extra pool. Each
        // iteration is a complete K64. The penultimate iteration has
        // no future load and must still address a valid offset slot.
#pragma unroll 1
        for (int step = first; step < steps - 1; ++step) {
            const bool prefetch = step + 2 < steps;
            tile(no, full, step, 0, extra, prefetch, prefetch ? step : 0);
        }
        const int tail = a.extra_length & 63;
        if (tail && tail <= 16)
            tile(yes, short_k, steps - 1, tail, extra, false, 0);
        else
            tile(yes, masked, steps - 1, tail, extra, false, 0);
    }
    if (!Tail || t.w < 2) finish<Tail>(a, s, t, hbase, sums, maxima, acc);
}

// Keep the fixed 18-step schedule independent of the variable-length
// address calculations, from the first packet through the final store.
template <class Row>
__device__ __forceinline__ bool try_run(const Row& a, int head_tile) {
    Packet init, second;
    if (head_tile < 0 && dense_csa(a)) {
        if (!prepare_row<true>(a, true, init, second)) return false;
        run_row<false, true>(a, init, second, 0);
    } else {
        if (!prepare_row<false>(a, head_tile < 0, init, second)) return false;
        if (head_tile < 0) run_row<false, false>(a, init, second, 0);
        else if constexpr (std::is_same_v<Row, Task>) run_row<true, false>(a, init, second, head_tile * 32);
        else return false;
    }
    return true;
}

// Persistent pure-SWA H128 schedule (39 CTAs, exact 256 KiB non-clobbering SMEM).
// Preserves both 64-key main banks across consecutive queries of a request,
// packs 129..144 tails into 16 KiB without evicting either bank, and overlaps
// the next row's Q[0..383] transfer with output normalization and stores.
struct alignas(128) SwaStorage {
    BF q[6 * 128 * 64];
    BF k[1024 * 64];
    union {
        BF q_hi[2 * 128 * 64];
        struct {
            unsigned prob[4096];
            union {
                BF tail_k[16 * 512];
                struct {
                    float stats[1024];
                    float2 peaks[1024];
                };
            };
        };
    };
};
static_assert(sizeof(SwaStorage) == 262144);
static_assert(offsetof(SwaStorage, q) == 0);
static_assert(offsetof(SwaStorage, k) == sizeof(Storage::q));

__device__ __forceinline__ Task swa_row_task(const Flash_fwd_params& p, int64_t batch, int64_t query) {
    auto a = make_sparse_decode_v41_row<SparseDecodeV40PairedTraits, false>(p, batch, query);
    a.out = static_cast<cutlass::bfloat16_t*>(p.o_ptr) + batch * p.o_batch_stride + query * 65536;
    a.lse = static_cast<float*>(p.softmax_lse_ptr) + batch * p.seqlen_q + query * 128;
    return a;
}

__device__ __forceinline__ void start_q_lo(SwaStorage& s, const Task& a) {
#pragma unroll 1
    for (int j = 0; j < 7; ++j)
        copy_q<128>(j < 6 ? (s.q + j * 128 * 64) : s.q_hi, a.q, 0, j * 64);
    cute::cp_async_fence();
}

__device__ __forceinline__ void start_q_hi_ptr(SwaStorage& s, const void* q_ptr) {
    copy_q<128>(s.q_hi + 8192, q_ptr, 0, 448);
    cute::cp_async_fence();
}

__device__ __forceinline__ void start_q_hi(SwaStorage& s, const Task& a) {
    start_q_hi_ptr(s, a.q);
}

__device__ __forceinline__ uint4 expand_kv_checked(uint2 words, uint8_t scale_byte) {
    using cutlass::platform::bit_cast;
    const unsigned s = scale_byte == 0 ? 0x40u : (unsigned(scale_byte) << 7);
    const auto scale = bit_cast<__nv_bfloat162>(s | (s << 16));
    const auto bias = bit_cast<__nv_bfloat162>(0x7b807b80u);
    auto scale_pair = [&](unsigned bits) {
        const auto x = __hmul2(bit_cast<__nv_bfloat162>(bits), bias);
        return bit_cast<unsigned>(__hmul2(x, scale));
    };
    auto pairs = cute::make_tensor<unsigned>(cute::Shape<cute::_2, cute::_2>{});
    cute::for_each(cute::make_seq<2>{}, [&](auto i) {
        const unsigned word = i == 0 ? words.x : words.y;
        const unsigned rot = (word >> 4) | (word << 28);
        const unsigned lo = rot & 0xf0f0f0f0u;
        const unsigned hi = (word & 0x80808080u) | (rot & 0x07070707u);
        pairs(0, i) = scale_pair(__byte_perm(lo, hi, 0x5043u));
        pairs(1, i) = scale_pair(__byte_perm(lo, hi, 0x7261u));
    });
    return make_uint4(pairs(0, 0), pairs(1, 0), pairs(0, 1), pairs(1, 1));
}

template <bool Checked>
__device__ __forceinline__ void swa_publish(BF* ks, int bank, unsigned row, unsigned lane,
                                            const Packet& p, int i) {
    const int half = (lane % 8) / 4;
    const int base = (row / 32) * 512 + (row / 16 % 2) * 32 + row % 16;
    const int column = i < 6 ? (lane % 4) * 16 + (i % 2) * 8 : (lane % 8) * 8;
    const int tile = i < 6 ? (i / 2) * 64 : 192 + (i - 6) * 16;
    const int anchor = base * 64 + (i < 6 ? half * 1024 : 0) + (column ^ ((row % 8) * 8));
    const int offset = anchor | (bank * 16384);
    BF* dst = ks + (offset + tile * 64);
    uint4 value;
    if (i == 7) {
        value = p.rope;
    } else {
        const auto scale = paired::scale_code(p.sc, i, half);
        value = Checked ? expand_kv_checked(make_uint2(p.lo[i], p.hi[i]), scale)
                        : expand_kv<false>(make_uint2(p.lo[i], p.hi[i]), scale);
    }
    cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(dst), &value);
}

template <bool PinAnchor = false>
__device__ __forceinline__ void swa_decode(BF* ks, int bank, unsigned row, unsigned lane,
                                           const Packet& p, int anchor = 0) {
    if constexpr (PinAnchor) {
        const unsigned ua = unsigned(anchor);
        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(row) : "r"(row), "r"(ua));
        row -= ua;
        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(lane) : "r"(lane), "r"(ua));
        lane -= ua;
    } else {
        asm volatile("" : "+r"(row), "+r"(lane));
    }
    if (__builtin_expect(needs_normalization(p.sc), false)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) swa_publish<true>(ks, bank, row, lane, p, i);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) swa_publish<false>(ks, bank, row, lane, p, i);
    }
}

template <bool PinAnchor = false>
__device__ __forceinline__ void swa_decode_zero(BF* ks, int bank, unsigned row, unsigned lane,
                                                int anchor = 0) {
    if constexpr (PinAnchor) {
        const unsigned ua = unsigned(anchor);
        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(row) : "r"(row), "r"(ua));
        row -= ua;
        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(lane) : "r"(lane), "r"(ua));
        lane -= ua;
    } else {
        asm volatile("" : "+r"(row), "+r"(lane));
    }
    const uint4 zero{0u, 0u, 0u, 0u};
    const int half = (lane % 8) / 4;
    const int base = (row / 32) * 512 + (row / 16 % 2) * 32 + row % 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int column = i < 6 ? (lane % 4) * 16 + (i % 2) * 8 : (lane % 8) * 8;
        const int tile = i < 6 ? (i / 2) * 64 : 192 + (i - 6) * 16;
        const int anchor_off = base * 64 + (i < 6 ? half * 1024 : 0) + (column ^ ((row % 8) * 8));
        BF* dst = ks + ((anchor_off | (bank * 16384)) + tile * 64);
        cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(dst), &zero);
    }
}

template <bool PinAnchor = false>
__device__ __forceinline__ void swa_decode_tail(BF* tail_k, unsigned row, unsigned lane,
                                                const Packet& p, bool valid, int anchor = 0) {
    if constexpr (PinAnchor) {
        const unsigned ua = unsigned(anchor);
        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(row) : "r"(row), "r"(ua));
        row -= ua;
        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(lane) : "r"(lane), "r"(ua));
        lane -= ua;
    } else {
        asm volatile("" : "+r"(row), "+r"(lane));
    }
    const int half = (lane % 8) / 4;
    const bool checked = valid && needs_normalization(p.sc);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int column = i < 6 ? (lane % 4) * 16 + (i % 2) * 8 : (lane % 8) * 8;
        const int tile = i < 6 ? (i / 2) * 2 + half : i;
        BF* dst = tail_k + tile * 1024 + row * 64 + (column ^ ((row & 7) * 8));
        uint4 value{0u, 0u, 0u, 0u};
        if (valid) {
            if (i == 7) {
                value = p.rope;
            } else {
                const auto scale = paired::scale_code(p.sc, i, half);
                value = checked ? expand_kv_checked(make_uint2(p.lo[i], p.hi[i]), scale)
                                : expand_kv<false>(make_uint2(p.lo[i], p.hi[i]), scale);
            }
        }
        cutlass::arch::shared_store<16>(cute::cast_smem_ptr_to_uint(dst), &value);
    }
}

template <bool First16, bool LinearQ = false>
__device__ __forceinline__ void swa_qk(SwaStorage& s, const Lane& t, int bank, bool compact_tail,
                                       const Frag* resident, float* scores, int step = 0) {
    constexpr int parts = First16 ? 1 : 2;
    constexpr int depth = 3;
    Frag q[depth], k[depth][parts];
    const unsigned kbase = __builtin_ppu_to_uniform_b32(
        (First16 && compact_tail) ? tile_address(s.tail_k)
                                  : (tile_address(s.k) + bank * 2048 + t.wg * 4096));
    const unsigned d128_step = (First16 && compact_tail) ? 256u : 512u;
    const auto* q_u128 = reinterpret_cast<const cute::uint128_t*>(s.q);
    const unsigned is_hi = t.lane >> 4;
    const unsigned q_h = t.w * 16u + (t.lane & 15u);
    unsigned q_idx0 = LinearQ ? (is_hi * 1024u + ((q_h * 2u + is_hi) ^ ((q_h >> 2) & 7u))) : 0u;
    if constexpr (LinearQ) {
        const unsigned us = unsigned(step);
        asm volatile("ppu.add.u32 %0, %1, %2;" : "=r"(q_idx0) : "r"(q_idx0), "r"(us));
        q_idx0 -= us;
    }
    const unsigned q_idx1 = LinearQ ? (q_idx0 ^ 1u) : 0u;
    auto fill = [&](int j) {
        const int side = j / 4 % 2;
        const int col = (j % 4) * 16 + side * 8;
        if (j < 24) {
            if constexpr (LinearQ) {
                const unsigned slice_off = unsigned((j / 8) * 8 + (j % 4)) * 256u;
                auto* dst = q[j % depth].x;
                cute::PPU_U32x4_LDSM_N::copy(q_u128[(side ? q_idx1 : q_idx0) + slice_off],
                                             dst[0], dst[1], dst[2], dst[3]);
            } else {
                const int qr = (j / 8) * 256 + t.w * 16;
                const unsigned row_base = tile_address(s.q) + qr * 8;
                const unsigned qb = j >= 16 ? __builtin_ppu_to_uniform_b32(row_base) : row_base;
                read_matrix<false>(q + j % depth, qb + col / 8, 1025 - 2 * side, 64);
            }
        }
#pragma unroll
        for (int n = 0; n < parts; ++n) {
            const unsigned k_off = (j / 8) * d128_step + unsigned(n) * 256u;
            read_matrix<false>(&k[j % depth][n], kbase + k_off + col / 8, 64, 129 - 2 * side);
        }
    };
#pragma unroll
    for (int j = 0; j < depth; ++j) fill(j);
    cute::for_each(cute::make_seq<32>{}, [&](auto jj) {
        constexpr int j = decltype(jj)::value;
#pragma unroll
        for (int n = 0; n < parts; ++n) {
            if constexpr (j < 24)
                mma(scores + n * 8, q + j % depth, &k[j % depth][n]);
            else
                mma(scores + n * 8, resident + (j - 24), &k[j % depth][n]);
        }
        if constexpr (j + depth < 32) fill(j + depth);
    });
}

__device__ __forceinline__ void swa_normalize(SwaStorage& s, const Lane& t, float scale, bool first_step,
                                              float* scores, float* maxima, float* sums,
                                              unsigned* pack, float* acc) {
    float r[2], peer[2], alpha[2];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        scores[i] = __fmul_rn(scores[i], scale);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        float partial[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = j * 8 + 2 * g;
            partial[j] = fmaxf(fmaxf(scores[i], scores[i + 1]), fmaxf(scores[i + 4], scores[i + 5]));
        }
        r[g] = fmaxf(partial[0], partial[1]);
        r[g] = fmaxf(r[g], __shfl_xor_sync(0xffffffffu, r[g], 1));
        r[g] = fmaxf(r[g], __shfl_xor_sync(0xffffffffu, r[g], 2));
    }
    t.exchange(s.prob + (t.tid ^ 256) * 4, s.prob + t.tid * 4, r, peer);
    unsigned rescale[2] = {0u, 0u};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        r[g] = fmaxf(r[g], peer[g]);
        if (!first_step) rescale[g] = __ballot_sync(0xffffffffu, r[g] > maxima[g]);
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        r[g] = fmaxf(r[g], maxima[g]);
        if (!first_step) {
            alpha[g] = exp2f(maxima[g] - r[g]);
            sums[g] *= alpha[g];
        }
        maxima[g] = r[g];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const int i = 2 * j + a;
            scores[i] = __exp2f(scores[i] - maxima[j % 2]);
        }
        pack[j] = pack_pair(scores[2 * j], scores[2 * j + 1]);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto base = cute::cast_smem_ptr_to_uint(s.prob + t.tid * 4);
        cutlass::arch::shared_store<16>(base + j * kPlaneBytes, pack + j * 4);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
        sums[j % 2] += scores[j * 2] + scores[j * 2 + 1];
    if (!first_step) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            if (rescale[g]) {
#pragma unroll
                for (int i = 0; i < 64; ++i)
                    acc[(i / 2) * 4 + 2 * g + i % 2] *= alpha[g];
            }
        }
    }
}

// Mode: 0 = full K64 on s.k, 1 = First16 (on s.k or compact s.tail_k), 2 = First32 on s.k
template <int Mode>
__device__ __forceinline__ void swa_pv(SwaStorage& s, const Lane& t, int bank, bool compact_tail,
                                       unsigned* pack, float* acc) {
    constexpr bool kFirst16 = Mode == 1;
    constexpr bool kFirst32 = Mode == 2;
    constexpr int depth = kFirst16 ? 6 : 9;
    constexpr int count = kFirst16 ? 16 : (kFirst32 ? 32 : 64);
    Frag v[depth];
    const unsigned vbase0 = __builtin_ppu_to_uniform_b32(
        (kFirst16 && compact_tail)
            ? (tile_address(s.tail_k) + t.wg * 512)
            : (tile_address(s.k) + bank * 2048 + t.wg * ((kFirst16 || kFirst32) ? 1024 : 5120)));
    const unsigned vbase1 = __builtin_ppu_to_uniform_b32(
        tile_address(s.k) + bank * 2048 + 4096 - t.wg * 3072);
    const unsigned d128_step = (kFirst16 && compact_tail) ? 256u : 512u;
    auto fill = [&](int j) {
        const unsigned vbase = (Mode == 0 && j >= 32) ? vbase1 : vbase0;
        const unsigned row_off = ((j / 8) % 2) * d128_step + ((j / 16) % 2) * 256u;
        read_matrix<true>(v + j % depth, vbase + row_off + (j % 4) * 2 + (j / 4 % 2), 128, 64);
    };
#pragma unroll
    for (int j = 0; j < depth; ++j)
        fill(j);
    auto peer = [&]() { return cute::cast_smem_ptr_to_uint(s.prob + (t.tid ^ 256) * 4); };
    if constexpr (kFirst16 || kFirst32) {
        t.sync();
        if (t.wg) {
            cutlass::arch::shared_load<16>(pack, peer());
            if constexpr (kFirst32)
                cutlass::arch::shared_load<16>(pack + 4, peer() + kPlaneBytes);
        }
    }
#pragma unroll
    for (int j = 0; j < count; ++j) {
        if constexpr (Mode == 0) {
            if (j == 26) t.sync();
            if (j == 26 || j == 37) {
                const int side = j == 37;
                cutlass::arch::shared_load<16>(pack + 8 + side * 4, peer() + side * kPlaneBytes);
            }
        }
        mma(acc + (j % 16) * 8, pack + (j / 16) * 4, v + j % depth);
        if (j + depth < count) fill(j + depth);
    }
}

template <class Row, class OnHiFree>
__device__ __forceinline__ void swa_finish(const Row& a, SwaStorage& s, const Lane& t,
                                           float* sums, float* maxima, float* acc,
                                           const float* rope_ptr, OnHiFree on_hi_free) {
    float raw = -INFINITY;
    if (a.attn_sink) {
        const float* addr = a.attn_sink + t.w * 16 + (t.lane % 16);
        raw = __ldg(addr);
    }
    const int h = t.w * 16 + t.lane / 4;
    float peer[2], deltas[2], totals[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        sums[g] += __shfl_xor_sync(0xffffffffu, sums[g], 1);
        sums[g] += __shfl_xor_sync(0xffffffffu, sums[g], 2);
    }
    t.exchange(s.stats, sums, peer);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int head = h + g * 8;
        const float total = sums[g] + peer[g];
        const bool live = total > 0.f && isfinite(maxima[g]);
        if (t.wg == 0 && t.lane % 4 == 0)
            static_cast<float*>(a.lse)[head] = live ? (maxima[g] + log2f(total)) * 0.6931471805599453f : INFINITY;
        const float delta = __shfl_sync(0xffffffffu, raw, t.lane / 4 + g * 8) * float(M_LOG2E) - maxima[g];
        totals[g] = live ? total : 0.f;
        deltas[g] = delta;
    }
    if (__builtin_expect(deltas[0] > 126.f || deltas[1] > 126.f, false)) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            if (totals[g] <= 0.f) {
                sums[g] = 0.f;
            } else if (deltas[g] > 126.f) {
                const float inv = exp2f(-deltas[g]);
                sums[g] = __fdividef(inv, fmaf(totals[g], inv, 1.f));
            } else {
                sums[g] = __fdividef(1.f, totals[g] + exp2f(deltas[g]));
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g)
            sums[g] = totals[g] > 0.f ? __fdividef(1.f, totals[g] + exp2f(deltas[g])) : 0.f;
    }
    if constexpr (!std::is_same_v<Row, Task>) {
        a.store_swa(s, t, sums, acc, rope_ptr, on_hi_free);
        return;
    }
    // s.stats is retired once all warps finish t.exchange(); overlap Q_next[384..511]
    // with the BF16 transpose and global stores.
    on_hi_free();
    auto frag = paired::output_fragment(acc);
    auto* out = reinterpret_cast<unsigned*>(a.out);
    const int word = h * 256 + t.wg * 128 + (t.lane % 4) * 4;
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
        __ppu_sched_bound();
        const int g = i / 32;
        const int c = i % 32;
        unsigned p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            p[j] = pack_pair(frag(0, g, c + j) * sums[g], frag(1, g, c + j) * sums[g]);
        paired::transpose4_lane(p, t.lane);
        *reinterpret_cast<uint4*>(out + (word + g * 2048 + c * 4)) = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

template <class Row, class MakeRow>
__device__ __forceinline__ void run_swa_range(int begin, int end, MakeRow make_row) {
    extern __shared__ char wksp_buf[];
    auto& s = *reinterpret_cast<SwaStorage*>(wksp_buf);
    const Lane t(0);
    int cached_k0 = -2;
    int cached_k1 = -2;

    if (begin >= end) return;
    {
        const Row first = make_row(begin);
        if constexpr (std::is_same_v<Row, Task>) {
            start_q_lo(s, first);
            start_q_hi(s, first);
        } else {
            first.start_q_lo(s);
            first.start_q_hi(s);
        }
    }

#pragma unroll 1
    for (int row = begin; row < end; ++row) {
        const Row cur = make_row(row);

        const int main_len = min(max(cur.main_length, 0), cur.main_storage_topk);
        const auto* main = reinterpret_cast<const int*>(cur.kv);
        auto main_addr = [&](int idx) {
            return cur.quant_page_size == 128 ? offsets<128>(idx) : offsets<256>(idx);
        };
        auto read_idx = [&](int pos) {
            if (pos >= main_len) return -1;
            const int idx = __ldg(cur.indices + pos);
            return unsigned(idx) < unsigned(cur.s_kv) ? idx : -1;
        };

        const float* rope_ptr = nullptr;
        float4 rc0{}, rc1{}, rs0{}, rs1{};
        if constexpr (!std::is_same_v<Row, Task>) {
            rope_ptr = cur.rope();
            Row::prefetch_rope(rope_ptr, t, rc0, rc1, rs0, rs1);
        }

        constexpr bool kPinDecode = !std::is_same_v<Row, Task>;
        const int im0 = read_idx(int(t.row));
        const int im1 = main_len > 64 ? read_idx(int(t.row) + 64) : cached_k1;
        const bool miss0 = im0 != cached_k0;
        const bool miss1 = main_len > 64 && im1 != cached_k1;
        Packet p0{}, p1{};
        if (miss0 && im0 >= 0) p0 = fetch(main, main_addr(im0), t.lane);
        if (miss1 && im1 >= 0) p1 = fetch(main, main_addr(im1), t.lane);
        if (miss0) {
            if (im0 < 0) swa_decode_zero<kPinDecode>(s.k, 0, t.row, t.lane, row);
            else swa_decode<kPinDecode>(s.k, 0, t.row, t.lane, p0, row);
            cached_k0 = im0;
        }
        if (miss1) {
            if (im1 < 0) swa_decode_zero<kPinDecode>(s.k, 1, t.row, t.lane, row);
            else swa_decode<kPinDecode>(s.k, 1, t.row, t.lane, p1, row);
            cached_k1 = im1;
        }

        cute::cp_async_wait<0>();
        __syncthreads();
        if constexpr (!std::is_same_v<Row, Task>) Row::rotate_q_hi(s, t, rc0, rc1, rs0, rs1);

        Frag resident[8];
        if constexpr (std::is_same_v<Row, Task>) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                read_matrix<false>(resident + j, tile_address(s.q_hi) + (t.w * 16) * 8 + (j % 4) * 2 + j / 4,
                                   1025 - 2 * (j / 4), 64);
            }
        } else {
            const auto* hi_u128 = reinterpret_cast<const cute::uint128_t*>(s.q_hi);
            const unsigned is_hi = t.lane >> 4;
            const unsigned hi_h = t.w * 16u + (t.lane & 15u);
            const unsigned hi_idx0 = is_hi * 1024u + ((hi_h * 2u + is_hi) ^ ((hi_h >> 2) & 7u));
            const unsigned hi_idx1 = hi_idx0 ^ 1u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                cute::PPU_U32x4_LDSM_N::copy(
                    hi_u128[((j / 4) ? hi_idx1 : hi_idx0) + unsigned(j % 4) * 256u],
                    resident[j].x[0], resident[j].x[1], resident[j].x[2], resident[j].x[3]);
            }
        }
        __syncthreads();

        const bool compact_tail = main_len > 128 && main_len <= 144;
        if (compact_tail && t.row < 16) {
            const int im_tail = read_idx(128 + int(t.row));
            Packet pt{};
            if (im_tail >= 0) pt = fetch(main, main_addr(im_tail), t.lane);
            swa_decode_tail<kPinDecode>(s.tail_k, t.row, t.lane, pt, im_tail >= 0, row);
        }

        alignas(16) float acc[128] = {};
        float maxima[2] = {kV4InitialMax, kV4InitialMax};
        float sums[2] = {};

        const int steps = main_len <= 0 ? 1 : (main_len + 63) / 64;
        int step = 0;
#pragma unroll 1
        do {
            const int base_key = step * 64;
            const int rem = main_len - base_key;
            const int bank = step & 1;
            const bool is_tail = compact_tail && step == 2;
            if (step > 0) {
                if (step < 2) {
                    t.sync();
                } else if (is_tail) {
                    __syncthreads();
                } else {
                    __syncthreads();
                    const int im_ext = read_idx(base_key + int(t.row));
                    const int ext_anchor = row ^ step;
                    if (im_ext < 0) swa_decode_zero<kPinDecode>(s.k, bank, t.row, t.lane, ext_anchor);
                    else swa_decode<kPinDecode>(s.k, bank, t.row, t.lane, fetch(main, main_addr(im_ext), t.lane), ext_anchor);
                    if (bank == 0) cached_k0 = -2;
                    else cached_k1 = -2;
                    __syncthreads();
                }
            }
            const int pos = base_key + int(t.wg) * 32 + int(t.lane);
            const bool valid = pos < main_len && unsigned(__ldg(cur.indices + pos)) < unsigned(cur.s_kv);
            const unsigned mask = __ballot_sync(0xffffffffu, valid);

            alignas(16) float scores[16] = {};
            alignas(16) unsigned pack[16];
            constexpr bool kLinearQ = !std::is_same_v<Row, Task>;
            if (rem <= 16) {
                if (!t.wg) {
                    swa_qk<true, kLinearQ>(s, t, bank, is_tail, resident, scores, step);
#pragma unroll
                    for (int i = 8; i < 16; ++i) scores[i] = -INFINITY;
                    if (mask != 0xffffffffu) {
                        const unsigned m = mask >> ((t.lane & 3u) * 2u);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (!((m >> ((i / 4) * 8 + (i & 1))) & 1u)) scores[i] = -INFINITY;
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) scores[i] = -INFINITY;
                }
                swa_normalize(s, t, cur.sm_scale_div_log2, step == 0, scores, maxima, sums, pack, acc);
                swa_pv<1>(s, t, bank, is_tail, pack, acc);
            } else if (rem <= 32) {
                if (!t.wg) {
                    swa_qk<false, kLinearQ>(s, t, bank, false, resident, scores, step);
                    if (mask != 0xffffffffu) {
                        const unsigned m = mask >> ((t.lane & 3u) * 2u);
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            if (!((m >> ((i / 4) * 8 + (i & 1))) & 1u)) scores[i] = -INFINITY;
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) scores[i] = -INFINITY;
                }
                swa_normalize(s, t, cur.sm_scale_div_log2, step == 0, scores, maxima, sums, pack, acc);
                swa_pv<2>(s, t, bank, false, pack, acc);
            } else {
                swa_qk<false, kLinearQ>(s, t, bank, false, resident, scores, step);
                if (mask != 0xffffffffu) {
                    const unsigned m = mask >> ((t.lane & 3u) * 2u);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        if (!((m >> ((i / 4) * 8 + (i & 1))) & 1u)) scores[i] = -INFINITY;
                    }
                }
                swa_normalize(s, t, cur.sm_scale_div_log2, step == 0, scores, maxima, sums, pack, acc);
                swa_pv<0>(s, t, bank, false, pack, acc);
            }
        } while (++step < steps);

        __syncthreads();
        const void* next_q = nullptr;
        if (row + 1 < end) {
            const Row next_row = make_row(row + 1);
            next_q = next_row.q;
            if constexpr (std::is_same_v<Row, Task>) start_q_lo(s, next_row);
            else next_row.start_q_lo(s);
        }
        const int next_row_id = row + 1;
        swa_finish(cur, s, t, sums, maxima, acc, rope_ptr, [&s, next_q, next_row_id]() {
            if (next_q) {
                __syncthreads();
                if constexpr (std::is_same_v<Row, Task>) start_q_hi_ptr(s, next_q);
                else Row::start_q_hi_ptr(s, next_q, next_row_id);
            }
        });
    }
}
#endif
} // namespace v40_csa
