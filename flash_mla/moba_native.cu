#include <hggc_runtime.h>
#include <hggc_pipeline_primitives.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <hggc_fp16.h>
#include <stdint.h>

using U4 = unsigned __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
extern "C" __device__ F8 __ppu_mma_m16n16k16_mma_f32_bf16(U4, U4, F8, int);

extern "C" __device__ U4 __ppu_ldmatrix_sync_m8n8_x4_trans_shared_b16(const int*);
extern "C" __device__ U4 __ppu_ldmatrix_sync_m8n8_x4_shared_b16(const int*);

#define DEVICE __device__ __forceinline__

namespace moba_fa {
using Byte = unsigned char;

DEVICE unsigned pair(float a, float b) {
    __ppu_bfloat162_raw v = __floats2bfloat162_rn(a, b);
    return unsigned(v.x) | (unsigned(v.y) << 16);
}

// Multiplying by sparse E2M1 identities extracts 16 of 64 columns.
// Use 2^-3 and 1 for the two E8M0 operands. This reserves headroom for
// max(E2M1) * max(E4M3FN) / 8 = 336. The actual NVFP4 scales are E4M3,
// vary every 16 channels, and are applied to the FP32 projections below.
DEVICE F8 project(U4 a, U4 b) {
    float d[8];
    asm("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%16,%16,%16,%16,%16,%16,%16,%16}, {%17,%18}, %19, %19, 0;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(0.f),
          "r"(0x7c7c7c7cu), "r"(0x7f7f7f7fu), "r"(0u));
    return F8{d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
}

// Each lane chooses two of the four words of its identity fragment.
template <int Slice> DEVICE U4 mx_identity(int lane) {
    unsigned h = lane / 4, t = lane % 4;
    // One lane per row group supplies both nibbles. The other half of
    // the identity follows by shifting four E2M1 values.
    unsigned a = t == h / 2 ? 2u << (4 * (h & 1u) + 16 * (Slice % 2)) : 0u;
    unsigned b = a << 8;
    return Slice < 2 ? U4{a, 0, b, 0} : U4{0, a, 0, b};
}

// CVT output ordering matches the B operands of the next TC02 dot.
DEVICE unsigned pack_fp8(float x, float y, float z, float w) {
    unsigned v;
    asm("{ .reg .b16 lo,hi; ppu.cvt.rtte.satfinite.e4m3x2.f32 lo,%2,%1; "
        "ppu.cvt.rtte.satfinite.e4m3x2.f32 hi,%4,%3; ppu.mov.b32 %0,{lo,hi}; }"
        : "=r"(v)
        : "f"(x), "f"(y), "f"(z), "f"(w));
    return v;
}

extern "C" __device__ F8 __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(U4, U4, F8, int);

DEVICE float bf(unsigned a) {
    return __uint_as_float(a << 16);
}

DEVICE unsigned qpart(unsigned ab, unsigned cd) {
    return pack_fp8(bf(ab), bf(ab >> 16), bf(cd), bf(cd >> 16));
}

template <int Half> DEVICE U4 operand(U4 a, int lane, float2 scale, U4& v0, U4& v1) {
    F8 x = project(a, mx_identity<Half * 2>(lane));
    F8 y = project(a, mx_identity<Half * 2 + 1>(lane));
#pragma unroll
    for (int i = 0; i < 8; i++) {
        x[i] *= i & 2 ? scale.y : scale.x;
        y[i] *= i & 2 ? scale.y : scale.x;
    }
    U4 b = {pack_fp8(x[0], x[1], x[4], x[5]), pack_fp8(x[2], x[3], x[6], x[7]), pack_fp8(y[0], y[1], y[4], y[5]),
            pack_fp8(y[2], y[3], y[6], y[7])};
    v0 = U4{pair(x[0], x[1]), pair(x[4], x[5]), pair(y[0], y[1]), pair(y[4], y[5])};
    v1 = U4{pair(x[2], x[3]), pair(x[6], x[7]), pair(y[2], y[3]), pair(y[6], y[7])};
    // B fragments are ordered by K half, then by token group.
    return U4{b[0], b[2], b[1], b[3]};
}

// The caller guarantees 4-byte Q alignment. A non-vectorized fallback
// preserves that ABI and handles large page strides with 64-bit offsets.
template <bool Fast> DEVICE uint4 load_q(const unsigned* ptr) {
    if constexpr (Fast) return __ldg(reinterpret_cast<const uint4*>(ptr));
    return make_uint4(__ldg(ptr), __ldg(ptr + 1), __ldg(ptr + 2), __ldg(ptr + 3));
}

struct Fragments {
    U4 a, b, data[4];
};

DEVICE Fragments fetch(const Byte* key0, const Byte* key1, int t) {
    const unsigned* a = reinterpret_cast<const unsigned*>(key0);
    const unsigned* b = reinterpret_cast<const unsigned*>(key1);
    auto sa = __ldg(reinterpret_cast<const uint4*>(a + 32));
    auto sb = __ldg(reinterpret_cast<const uint4*>(b + 32));
    Fragments x;
    x.a = U4{sa.x, sa.y, sa.z, sa.w};
    x.b = U4{sb.x, sb.y, sb.z, sb.w};
#pragma unroll
    for (int i = 0; i < 4; i++)
        x.data[i] =
            U4{__ldg(a + i * 8 + t), __ldg(b + i * 8 + t), __ldg(a + i * 8 + t + 4), __ldg(b + i * 8 + t + 4)};
    return x;
}

// Decode scratch is private to this launch. In units of float2 its
// order is [row, part/4, head, col/8, part%4, col%8]. Each four-split
// group shares a contiguous 256-byte span without widening the 8B ABI.
DEVICE unsigned partial_index(unsigned head, unsigned part, unsigned col) {
    return ((head >> 5) << 17) | ((part >> 2) << 14) | ((head & 31) << 9) | ((col >> 3) << 5) | ((part & 3) << 3) |
           (col & 7);
}

struct Payload {
    uint4 bytes[2];
    unsigned short scales[2];
};

DEVICE Payload prefetch(const Byte* addr, int lane) {
    Payload data;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int col = lane + i * 4;
        data.bytes[i] = __ldg(reinterpret_cast<const uint4*>(addr) + col);
        data.scales[i] = __ldg(reinterpret_cast<const unsigned short*>(addr + 128) + col);
    }
    return data;
}

// A lane owns 32 consecutive D channels in each half of a token. The two
// E4M3 scale bytes apply to 16 values each, including their sign bits.
struct HalfTile {
    uint4 bytes;
    float2 scales;

    DEVICE void store(unsigned* ptr, int j) const {
        unsigned words[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
        unsigned word = words[j];
        float s = j < 2 ? scales.x : scales.y;
        // Shared-sign selector. Each nibble selects the
        // BF16 high byte from (00,3f,40,40,80,bf,c0,c0). The low
        // byte depends only on the magnitude. Decode eight values
        // with one pair of selectors and a common per-16 scale.
        unsigned hsel = ((word >> 1) & 0x77777777u) | (word & 0x11111111u);
        unsigned sel = word & 0x77777777u;
        unsigned low0 = __prmt(0xc0800000u, 0xc0804000u, sel);
        unsigned low1 = __prmt(0xc0800000u, 0xc0804000u, sel >> 16);
        unsigned high0 = __prmt(0x40403f00u, 0xc0c0bf80u, hsel);
        unsigned high1 = __byte_perm(0x40403f00u, 0xc0c0bf80u, hsel >> 16);
        unsigned bits[4] = {__byte_perm(low0, high0, 0x5140), __byte_perm(low0, high0, 0x7362),
                            __byte_perm(low1, high1, 0x5140), __byte_perm(low1, high1, 0x7362)};
        U4 v;
        __ppu_bfloat162 scale2 = __floats2bfloat162_rn(s, s);
#pragma unroll
        for (int m = 0; m < 4; m++) {
            // Keep the bit-cast source scalar on HGGC.
            unsigned b = bits[m];
            __ppu_bfloat162 val = __builtin_bit_cast(__ppu_bfloat162_raw, b);
            __ppu_bfloat162_raw y = __hmul2(val, scale2);
            v[m] = unsigned(y.x) | (unsigned(y.y) << 16);
        }
        *reinterpret_cast<U4*>(ptr + 4 * j) = v;
    }
};

DEVICE HalfTile expand(const Payload& p, int half, int token, int length) {
    __hg_fp8x2_e4m3 sf;
    // Unwritten tail positions may contain NaN scales. Mask before conversion.
    sf.__x = p.scales[half] & ((token - length) >> 31);
    return {p.bytes[half], float2(sf)};
}

// QK warps produce one 16-head x 16-token panel. PV warps read
// both head groups and use each transposed V fragment twice.
template <int T> struct BfTile {
    static_assert(T == 32);
    alignas(16) unsigned kv[64][136];
    unsigned prob[32][20];
    float2 reduce[32], sums[32], gain[16];

    DEVICE static int index(int group, int panel) { return panel * 16 + group; }
};

template <> struct BfTile<64> {
    alignas(16) unsigned kv[64][136];
    float2 reduce[64], sums[64];
    // Store the A operand in MMA order. Each consumer reads the same lane.
    U4 prob[8][32];

    DEVICE static int index(int group, int panel) { return group * 4 + panel; }
};

template <bool Last> struct Tail {
    static constexpr bool value = Last;
};

// Return before any page lookup. The following merge reads every split,
// so clear both numerator and mass even when reusing poisoned scratch.
template <int T, int S, int W>
DEVICE bool empty_split(unsigned row, int part, int tid, int length, float* partial, float* stats) {
    if constexpr (S == 1) return false;
    if (part * T < length) return false;
    if (tid < 32) {
        int ix = ((row * 32 + tid) * S + part) * 2;
        stats[ix] = -__int_as_float(0x7f800000);
        stats[ix + 1] = 0.f;
    }
#pragma unroll 1
    for (int i = tid; i < 32 * 128; i += W * 32) {
        int ix = partial_index(row * 32 + i / 128, part, i % 128);
        reinterpret_cast<float2*>(partial)[ix] = make_float2(0.f, 0.f);
    }
    return true;
}

// Addresses are measured in 16-byte units. A page holds 16 four-token
// blocks. Pad speculative loads with the mapped current block.
template <typename Offset, int S, int Units = 9, int Shift = 4> struct BlockMap {
    const Byte* cache;
    const int* pages;
    const int* ids;
    Offset* blocks;
    int64_t pitch;
    int hist, current;

    // Raw E4M3 uses one 256-byte unit per token when pitch permits.
    static_assert(Shift == 4 || (Shift == 8 && Units == 16));
    static constexpr int Step = (Units * 16) >> Shift;

    DEVICE int id(int j) const { return j < hist ? __ldg(ids + j) : current; }

    DEVICE Offset offset(int block) const {
        return Offset(__ldg(pages + (block >> 4))) * Offset(pitch >> Shift) + Offset((block & 15) * (4 * Step));
    }

    DEVICE const Byte* operator()(unsigned token) const {
        int j = token / 4;
        Offset base;
        if constexpr (S == 1)
            base = blocks[j];
        else
            base = offset(id(j));
        return cache + (uint64_t(base + (token % 4) * Step) << Shift);
    }
};

template <int T, int S, typename Offset>
DEVICE void bf16_attention(const unsigned* __restrict__ q, const Byte* __restrict__ cache,
                           const int* __restrict__ pages, const int* __restrict__ ids, const int* __restrict__ pos,
                           unsigned* out, float* partial, float* stats, int64_t pitch, float scale) {
    constexpr bool Decode = S > 1, Fast = sizeof(Offset) == 4;
    static_assert((Decode && T == 64 && S == 32) || (!Decode && T == 32 && S == 1));
    constexpr int W = T / 8, Pairs = 16 / W;
    __shared__ BfTile<T> sm;
    __shared__ Offset blocks[512];
    unsigned row = blockIdx.x;
    int part = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int g = lane / 4, t = lane % 4, panel = warp / 2, n = panel * 16;
    int h = (warp & 1) * 16;
    // QK splits heads by warp parity. PV stripes the output dimension
    // across all warps. Each stripe covers 16 channels and all 32 heads.
    auto column = [&](int j) {
        if constexpr (Decode) return panel * 4 + j * 2 + (warp & 1);
        return warp + 4 * j;
    };
    int p = pos[row], hist = min(p / 4, 511), length = hist * 4 + (p % 4) + 1;

    if (empty_split<T, S, W>(row, part, tid, length, partial, stats)) return;
    BlockMap<Offset, S> address{cache, pages, ids + row * 511, blocks, pitch, hist, p / 4};
    if constexpr (S == 1) {
        // Issue sparse ID loads before the dependent page lookups.
        // Padding uses the current block so every prefetch is mapped.
        constexpr int NT = W * 32, N = 512 / NT;
        int slot[N];
#pragma unroll
        for (int i = 0; i < N; i++) slot[i] = address.id(tid + i * NT);
#pragma unroll
        for (int i = 0; i < N; i++) blocks[tid + i * NT] = address.offset(slot[i]);
        __syncthreads();
    }
    // Stage the whole query once. In prefill, Q borrows the second KV slot
    // until the first QK and both head-group reductions have completed.
    __shared__ __align__(16) unsigned decode_q[32][136];
    auto qbuf = Decode ? decode_q : sm.kv + 32;
#pragma unroll 8
    for (int f = 0; f < 1024 / (W * 32); f++) {
        int i = tid + f * (W * 32);
        auto src = q + row * 4096 + i * 4;
        auto dst = qbuf[i / 32] + i % 32 * 4;
        if constexpr (Fast)
            __ppu_pipeline_memcpy_async_zfill(dst, src, 16, 0, 1);
        else
            *reinterpret_cast<uint4*>(dst) = load_q<false>(src);
    }
    if constexpr (Fast) __pipeline_commit();

    // Start independent register loads before waiting for Q. Going through
    // a separate async KV slot would add a second shared-memory round trip.
    Payload next = prefetch(address(part * T + tid / 4), t);
    if constexpr (Fast) __pipeline_wait_prior(0);
    __syncthreads();
    U4 qf[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        auto ptr = qbuf[h + lane % 16] + i * 8 + lane / 16 * 4;
        qf[i] = __ppu_ldmatrix_sync_m8n8_x4_shared_b16(reinterpret_cast<const int*>(ptr));
    }

    auto qk = [&](auto tile, int i, F8 dot) {
        auto ptr = tile[n + lane % 8 + lane / 16 * 8] + i * 8 + (lane / 8 % 2) * 4;
        auto k = __ppu_ldmatrix_sync_m8n8_x4_shared_b16(reinterpret_cast<const int*>(ptr));
        return __ppu_mma_m16n16k16_mma_f32_bf16(qf[i], k, dot, 0);
    };
    // Prefill synchronizes K within each 16-token warp pair. Decode
    // uses CTA barriers. Both paths publish P to all warps before PV.
    const int kv_barrier = 1 + panel, head_barrier = 5 + (warp & 1);
    F8 dot = {}, accum[2 * Pairs] = {};
    if constexpr (Decode) {
        auto lo = expand(next, 0, part * T + tid / 4, length);
#pragma unroll
        for (int j = 0; j < 4; j++) lo.store(sm.kv[tid / 4] + t * 16, j);
        __syncthreads();
        // Interleave the remaining 128 channels with the first eight QK MMAs.
        auto hi = expand(next, 1, part * T + tid / 4, length);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            dot = qk(sm.kv, 2 * j, dot);
            hi.store(sm.kv[tid / 4] + (t + 4) * 16, j);
            dot = qk(sm.kv, 2 * j + 1, dot);
        }
        __syncthreads();
#pragma unroll
        for (int i = 8; i < 16; i++) dot = qk(sm.kv, i, dot);
    } else {
#pragma unroll
        for (int a = 0; a < 2; a++) {
            auto half = expand(next, a, tid / 4, length);
#pragma unroll
            for (int j = 0; j < 4; j++) half.store(sm.kv[tid / 4] + (t + 4 * a) * 16, j);
        }
        __ppu_barrier_sync(kv_barrier, 64);
#pragma unroll
        for (int i = 0; i < 16; i++) dot = qk(sm.kv, i, dot);
    }

    float prev[2] = {-__int_as_float(0x7f800000), -__int_as_float(0x7f800000)};
    float denom[2] = {};
    // Last is a compile-time tag. Only that tile masks its trailing logits,
    // and only non-final tiles prefetch and expand another 32 tokens.
    auto attend = [&](int start, auto last) {
        auto tile = sm.kv + (Decode ? 0 : (start & 32));
        if constexpr (!Decode && !decltype(last)::value) {
            // A following tile exists, and the page table maps its padded lanes.
            next = prefetch(address(start + T + tid / 4), t);
        }
        U4 self;
        float local[2], peak[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float m = prev[r];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int k = n + t * 2 + (j & 1) + (j / 2) * 8;
                int i = 2 * r + (j & 1) + (j / 2) * 4;
                dot[i] *= scale;
                if (decltype(last)::value && start + k >= length) dot[i] = -__int_as_float(0x7f800000);
                if constexpr (Decode) m = fmaxf(m, dot[i]);
            }
            if constexpr (!Decode) {
                // Reduce independent pairs before folding in the running maximum.
                m = fmaxf(fmaxf(dot[2 * r], dot[2 * r + 1]), fmaxf(dot[2 * r + 4], dot[2 * r + 5]));
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            local[r] = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
        }
        int group = h / 2 + g;
        if (!t) sm.reduce[BfTile<T>::index(group, panel)] = make_float2(local[0], local[1]);
        if constexpr (Decode)
            __syncthreads();
        else
            __ppu_barrier_sync(head_barrier, 64);
        if constexpr (Decode) {
            auto m = sm.reduce[BfTile<T>::index(group, 0)];
#pragma unroll
            for (int i = 1; i < T / 16; i++) {
                auto x = sm.reduce[BfTile<T>::index(group, i)];
                m.x = fmaxf(m.x, x.x);
                m.y = fmaxf(m.y, x.y);
            }
            peak[0] = m.x;
            peak[1] = m.y;
        } else {
            auto peer = sm.reduce[BfTile<T>::index(group, 1 - panel)];
            peak[0] = fmaxf(prev[0], fmaxf(local[0], peer.x));
            peak[1] = fmaxf(prev[1], fmaxf(local[1], peer.y));
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float den = 0.f;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int i = 2 * r + 4 * j;
                float x = __expf(dot[i] - peak[r]), y = __expf(dot[i + 1] - peak[r]);
                den += x + y;
                if constexpr (Decode)
                    self[2 * j + r] = pair(x, y);
                else
                    sm.prob[h + g + r * 8][n / 2 + t + 4 * j] = pair(x, y);
            }
            den += __shfl_xor_sync(0xffffffff, den, 1);
            local[r] = den + __shfl_xor_sync(0xffffffff, den, 2);
        }
        // Issue the probability exponentials first. Both old maxima must
        // remain available until the rescale factors have been computed.
#pragma unroll
        for (int r = 0; r < 2; r++) alpha[r] = Decode ? 0.f : __expf(prev[r] - peak[r]);
#pragma unroll
        for (int r = 0; r < 2; r++) prev[r] = peak[r];
        if constexpr (Decode) sm.prob[warp][lane] = self;
        if (!t) {
            sm.sums[BfTile<T>::index(group, panel)] = make_float2(local[0], local[1]);
            if constexpr (!Decode) {
                if (panel == 0) sm.gain[group] = make_float2(alpha[0], alpha[1]);
            }
        }
        __syncthreads();
        float2 gain[2];
        if constexpr (!Decode) {
            gain[0] = sm.gain[g];
            gain[1] = sm.gain[g + 8];
        }
        // Only panel zero owns the running denominator of each head.
        if (!t && panel == 0) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float den = denom[r] * alpha[r];
// Keep the original FP32 order, including the old denominator.
#pragma unroll
                for (int x = 0; x < T / 16; x++)
                    den += r ? sm.sums[BfTile<T>::index(group, x)].y : sm.sums[BfTile<T>::index(group, x)].x;
                if constexpr (Decode) {
                    int ix = ((row * 32 + h + g + r * 8) * S + part) * 2;
                    stats[ix] = peak[r];
                    stats[ix + 1] = den;
                } else
                    denom[r] = den;
            }
        }

        if constexpr (Decode) {
#pragma unroll
            for (int a = 0; a < 4; a++) {
                U4 prob[2] = {sm.prob[2 * a][lane], sm.prob[2 * a + 1][lane]};
#pragma unroll
                for (int j = 0; j < Pairs; j++) {
                    auto ptr = tile[a * 16 + lane % 16] + column(j) * 8 + lane / 16 * 4;
                    auto v = __ppu_ldmatrix_sync_m8n8_x4_trans_shared_b16(reinterpret_cast<const int*>(ptr));
#pragma unroll
                    for (int z = 0; z < 2; z++)
                        accum[2 * j + z] = __ppu_mma_m16n16k16_mma_f32_bf16(prob[z], v, accum[2 * j + z], 0);
                }
            }
        } else {
#pragma unroll
            for (int z = 0; z < 2; z++) {
                if (gain[z].x != 1.f || gain[z].y != 1.f) {
#pragma unroll
                    for (int j = 0; j < Pairs; j++)
#pragma unroll
                        for (int i = 0; i < 8; i++) accum[2 * j + z][i] *= (i & 2) ? gain[z].y : gain[z].x;
                }
            }
            // Read both panels before the final warp-pair barrier. The next
            // iteration can reuse prob after the parity-group reduction.
            U4 prob[2][2];
            auto read = [&](int a) {
#pragma unroll
                for (int z = 0; z < 2; z++) {
                    auto pr = sm.prob[z * 16 + lane % 16] + a * 8 + lane / 16 * 4;
                    prob[a][z] = __ppu_ldmatrix_sync_m8n8_x4_shared_b16(reinterpret_cast<const int*>(pr));
                }
            };
            auto pv = [&](int a, int j) {
                auto ptr = tile[a * 16 + lane % 16] + column(j) * 8 + lane / 16 * 4;
                auto v = __ppu_ldmatrix_sync_m8n8_x4_trans_shared_b16(reinterpret_cast<const int*>(ptr));
#pragma unroll
                for (int z = 0; z < 2; z++) {
                    int i = 2 * j + z;
                    accum[i] = __ppu_mma_m16n16k16_mma_f32_bf16(prob[a][z], v, accum[i], 0);
                }
            };
            if constexpr (decltype(last)::value) {
// No future query-key product is consumed after the final panel.
#pragma unroll
                for (int a = 0; a < 2; a++) {
                    read(a);
#pragma unroll
                    for (int j = 0; j < 4; j++) pv(a, j);
                }
            } else {
                auto other = sm.kv + ((start + T) & 32);
                F8 future = {};
                auto advance = [&](int i) { future = qk(other, i, future); };

                // Publish low K while consuming the previous V tile.
                auto lo = expand(next, 0, start + T + tid / 4, length);
                read(0);
                lo.store(other[tid / 4] + t * 16, 0);
                lo.store(other[tid / 4] + t * 16, 1);
                pv(0, 0);
                lo.store(other[tid / 4] + t * 16, 2);
                read(1);
                pv(1, 0);
                lo.store(other[tid / 4] + t * 16, 3);
                pv(0, 1);
                __ppu_barrier_sync(kv_barrier, 64);

                // Overlap low QK with the high K stores.
                auto hi = expand(next, 1, start + T + tid / 4, length);
                advance(0);
                advance(1);
                hi.store(other[tid / 4] + (t + 4) * 16, 0);
                advance(2);
                pv(1, 1);
                advance(3);
                hi.store(other[tid / 4] + (t + 4) * 16, 1);
                advance(4);
                advance(5);
                pv(0, 3);
                hi.store(other[tid / 4] + (t + 4) * 16, 2);
                advance(6);
                advance(7);
                hi.store(other[tid / 4] + (t + 4) * 16, 3);
                pv(1, 3);
                __ppu_barrier_sync(kv_barrier, 64);

                // Overlap high QK with the remaining PV stripes.
                advance(8);
                advance(9);
                advance(10);
                advance(11);
                advance(12);
                pv(0, 2);
                advance(13);
                advance(14);
                advance(15);
                pv(1, 2);
                dot = future;
            }
        }
    };
    if constexpr (Decode) {
        attend(part * T, Tail<true>{});
    } else {
        int last = (length - 1) & ~(T - 1);
        for (int start = 0; start < last; start += T) attend(start, Tail<false>{});
        attend(last, Tail<true>{});
    }

    // The probability barrier retired all reads of reduce. Keep gain
    // separate because other warps can still be scaling their accumulators.
    if constexpr (!Decode) {
        if (!t && panel == 0) sm.reduce[h / 2 + g] = make_float2(1.f / denom[0], 1.f / denom[1]);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < Pairs; j++) {
#pragma unroll
        for (int z = 0; z < 2; z++) {
            auto v = accum[2 * j + z];
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                int head = 16 * z + g + (i & 2) * 4, col = column(j) * 8 + t + (i & 4);
                if constexpr (Decode) {
                    int idx = partial_index(row * 32 + head, part, col);
                    reinterpret_cast<float2*>(partial)[idx] = make_float2(v[i], v[i + 1]);
                } else {
                    auto inv = sm.reduce[z * 8 + g];
                    float w = (i & 2) ? inv.y : inv.x;
                    out[(row * 32 + head) * 128 + col] = pair(v[i] * w, v[i + 1] * w);
                }
            }
        }
    }
}

template <int T> struct MixedTile {
    alignas(16) unsigned kv[64][132];
    unsigned prob[32][T / 2 + 4];
    // Distinct arrays let the denominator start before the last peak read.
    float reduce[32][4], sums[32][4];
};

template <int T, int S, typename Offset>
DEVICE void mixed_attention(const unsigned* __restrict__ q, const Byte* __restrict__ cache,
                            const int* __restrict__ pages, const int* __restrict__ ids, const int* __restrict__ pos,
                            unsigned* out, float* partial, float* stats, int64_t pitch, float scale) {
    // FP8 QK uses a separate warp layout and a single shared V tile.
    constexpr int W = T / 16, Dtiles = 32 / W;
    constexpr int R = 4;
    constexpr float restore = 8.f;
    __shared__ MixedTile<T> sm;
    // 16-byte units permit addressing up to 64 GiB with 32-bit offsets.
    __shared__ Offset blocks[512];
    constexpr bool Fast = sizeof(Offset) == 4;
    unsigned row = blockIdx.x;
    int part = blockIdx.y;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    int h = (warp & 1) * 16, d0 = (warp / 2) * Dtiles;
    int p = pos[row], hist = min(p / 4, 511);
    int length = hist * 4 + (p % 4) + 1;
    int n = warp * 16;

    if (empty_split<T, S, W>(row, part, tid, length, partial, stats)) return;
    BlockMap<Offset, S> address{cache, pages, ids + row * 511, blocks, pitch, hist, p / 4};
    if constexpr (S == 1) {
#pragma unroll
        for (int j = tid; j < 512; j += 32 * W) blocks[j] = address.offset(address.id(j));
        __syncthreads();
    }

    int first = part * T + n + g;
    Fragments pending = fetch(address(first), address(first + 8), t);
    U4 qf[16];
    {
#pragma unroll
        for (int a = 0; a < 2; a++) {
            const unsigned* qp = q + row * 4096 + (a * 16 + g) * 128;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                auto v = load_q<Fast>(qp + i * 16 + t * 4);
                auto w = load_q<Fast>(qp + i * 16 + t * 4 + 1024);
                qf[a * 8 + i] = U4{qpart(v.x, v.y), qpart(w.x, w.y), qpart(v.z, v.w), qpart(w.z, w.w)};
            }
        }
    }
    F8 accum[Dtiles] = {};
    float prev[R], denom[2] = {};
#pragma unroll
    for (int r = 0; r < R; r++) prev[r] = -__int_as_float(0x7f800000);
    for (int start = part * T; start < length; start += T * S) {
        auto tile = sm.kv;
        F8 dot[R / 2] = {};
        {
            // Reuse a single V tile. The previous PV must finish before
            // overwriting it. The next packed K is already in registers.
            if (S == 1 && start > 0) __syncthreads();
            int ta = start + n + g, tb = ta + 8;
#pragma unroll
            for (int f = 0; f < 4; f++) {
                U4 packed = pending.data[f];
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    int j = 2 * f + u;
                    unsigned c = 2 * u + t / 2;
                    __hg_fp8x2_e4m3 sf;
                    sf.__x = __byte_perm(pending.a[f], pending.b[f], 0x40 + c * 17);
                    sf.__x &= (ta < length ? 255 : 0) | (tb < length ? 0xff00 : 0);
                    float2 sc = float2(sf);
                    U4 a, b, k;
                    if (!u)
                        k = operand<0>(packed, lane, sc, a, b);
                    else
                        k = operand<1>(packed, lane, sc, a, b);
#pragma unroll
                    for (int i = 0; i < 2; i++)
                        dot[i] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(qf[8 * i + j], k, dot[i], 0);
                    *reinterpret_cast<U4*>(tile[n + g] + j * 16 + t * 4) = a;
                    *reinterpret_cast<U4*>(tile[n + g + 8] + j * 16 + t * 4) = b;
                }
            }
            // Overlap the next tile's loads with softmax and the BF16 PV.
            if constexpr (S == 1) {
                int token = ((start + T) & 2047) + n + g;
                pending = fetch(address(token), address(token + 8), t);
            }
        }
        // Each group of four lanes holds a complete row of 16 scores.
        // Share the maxima and denominators between key panels.
        constexpr int Panels = T / 16;
        int panel = n / 16, base = 0;
        float peak[R], alpha[2];
#pragma unroll
        for (int r = 0; r < R; r++) {
            int head = base + g + r * 8;
            float m = prev[r];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int k = n + t * 2 + (j & 1) + (j / 2) * 8;
                int i = (r % 2) * 2 + (j & 1) + (j / 2) * 4;
                dot[r / 2][i] =
                    start + k < length ? dot[r / 2][i] * (scale * restore) : -__int_as_float(0x7f800000);
                m = fmaxf(m, dot[r / 2][i]);
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            if (!t) sm.reduce[head][panel] = m;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < R; r++) {
            int head = base + g + r * 8;
            float m = sm.reduce[head][0];
#pragma unroll
            for (int x = 1; x < Panels; x++) m = fmaxf(m, sm.reduce[head][x]);
            peak[r] = m;
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int a = r + h / 8;
            alpha[r] = S * T == 2048 ? 0.f : __expf(prev[a] - peak[a]);
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            int head = base + g + r * 8;
            prev[r] = peak[r];
            float den = 0.f;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int i = 2 * (r % 2) + 4 * j;
                float a = __expf(dot[r / 2][i] - peak[r]), b = __expf(dot[r / 2][i + 1] - peak[r]);
                den += a + b;
                sm.prob[head][n / 2 + t + 4 * j] = pair(a, b);
            }
            den += __shfl_xor_sync(0xffffffff, den, 1);
            den += __shfl_xor_sync(0xffffffff, den, 2);
            if (!t) sm.sums[head][panel] = den;
        }
        __syncthreads();
        if (S == 1 || (!t && warp < 2)) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int head = h + g + r * 8;
                float den = denom[r] * alpha[r];
#pragma unroll
                for (int x = 0; x < T / 16; x++) den += sm.sums[head][x];
                if constexpr (S == 1)
                    denom[r] = den;
                else {
                    int ix = ((row * 32 + head) * S + part) * 2;
                    stats[ix] = peak[r + h / 8];
                    stats[ix + 1] = den;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < Dtiles; j++)
#pragma unroll
            for (int i = 0; i < 8; i++) accum[j][i] *= alpha[(i / 2) % 2];
#pragma unroll
        for (int a = 0; a < T / 16; a++) {
            auto pr = sm.prob[h + lane % 16] + a * 8 + lane / 16 * 4;
            U4 prob = __ppu_ldmatrix_sync_m8n8_x4_shared_b16(reinterpret_cast<const int*>(pr));
#pragma unroll
            for (int j = 0; j < Dtiles; j++) {
                // Each group of eight lanes supplies one 8x8 panel. The
                // transposed lanes match B's K-half ordering without a shuffle.
                auto ptr = tile[a * 16 + lane % 16] + (d0 + j) * 8 + lane / 16 * 4;
                U4 vt = __ppu_ldmatrix_sync_m8n8_x4_trans_shared_b16(reinterpret_cast<const int*>(ptr));
                accum[j] = __ppu_mma_m16n16k16_mma_f32_bf16(prob, vt, accum[j], 0);
            }
        }
    }
    float inverse[2];
    if (S == 1) {
        inverse[0] = 1.f / denom[0];
        inverse[1] = 1.f / denom[1];
    }
#pragma unroll
    for (int j = 0; j < Dtiles; j++)
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            int head = h + g + ((i / 2) % 2) * 8, d = (d0 + j) * 8 + t + (i / 4) * 4;
            if (S == 1) {
                float inv = inverse[(i / 2) % 2] * restore;
                out[(row * 32 + head) * 128 + d] = pair(accum[j][i] * inv, accum[j][i + 1] * inv);
            } else {
                int idx = partial_index(row * 32 + head, part, d);
                reinterpret_cast<float2*>(partial)[idx] =
                    make_float2(accum[j][i] * restore, accum[j][i + 1] * restore);
            }
        }
}

template <int T, int S, bool Mixed, typename Offset>
__global__ void attention(const unsigned* __restrict__ q, const Byte* __restrict__ cache,
                          const int* __restrict__ pages, const int* __restrict__ ids, const int* __restrict__ pos,
                          unsigned* out, float* partial, float* stats, int64_t pitch, float scale) {
    if constexpr (Mixed)
        mixed_attention<T, S, Offset>(q, cache, pages, ids, pos, out, partial, stats, pitch, scale);
    else
        bf16_attention<T, S, Offset>(q, cache, pages, ids, pos, out, partial, stats, pitch, scale);
}

// Two half-warps cover the even and odd split groups of 16 columns.
// Reduce 0,8,16,24 together, then 1,9,17,25, etc. Sum the eight
// groups in order to preserve the original FP32 rounding.
template <int S> __global__ void merge(const float* partial, const float* stats, unsigned* out) {
    static_assert(S == 32);
    int head = blockIdx.x, lane = threadIdx.x % 32;
    int col = blockIdx.y * 64 + (threadIdx.x / 32) * 16 + lane % 16;
    int parity = lane / 16;
    float2 v[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int part = i * 8 + 2 * j + parity;
            auto p = reinterpret_cast<const float2*>(partial) + partial_index(head, part, col);
            v[i][j] = __ldg(p);
        }
    }

    int r = head * S + lane;
    float m = stats[2 * r], d = stats[2 * r + 1];
    float peak = m;
#pragma unroll
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    float w = __expf(m - peak);
    d *= w;
#pragma unroll
    for (int i = 16; i; i /= 2) d += __shfl_xor_sync(0xffffffff, d, i);

    float2 sum[4] = {};
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float wi = __shfl_sync(0xffffffff, w, i * 8 + 2 * j + parity);
            sum[j].x += v[i][j].x * wi;
            sum[j].y += v[i][j].y * wi;
        }
    }
    float x = sum[0].x, y = sum[0].y;
#pragma unroll
    for (int j = 1; j < 8; j++) {
        int src = lane % 16 + (j & 1) * 16;
        x += __shfl_sync(0xffffffff, sum[j / 2].x, src);
        y += __shfl_sync(0xffffffff, sum[j / 2].y, src);
    }
    if (!parity) out[head * 128 + col] = pair(x / d, y / d);
}

#include "moba_fp8.cuh"
} // namespace moba_fa

template <typename Slot>
static void launch_writer(const void* key, void* cache, const void* slots, int rows, int64_t capacity, int64_t pitch,
                          float inv, const int* pages, int64_t width, int queries, hggcStream_t stream) {
    using namespace moba_fa;
    auto run = (uintptr_t(key) & 15) ? dual::write_cache<Slot, false> : dual::write_cache<Slot, true>;
    run<<<(rows + 3) / 4, 128, 0, stream>>>(static_cast<const unsigned*>(key), static_cast<Byte*>(cache),
                                            static_cast<const Slot*>(slots), rows, capacity, pitch, inv,
                                            pages, width, queries);
}
extern "C" void fa_moba_write(const void* key, void* cache, const void* slots, int rows, int64_t capacity,
                              int64_t pitch, float inv, bool wide, const int* pages, int64_t width,
                              int queries, hggcStream_t stream) {
    auto launch = wide ? launch_writer<int64_t> : launch_writer<int>;
    launch(key, cache, slots, rows, capacity, pitch, inv, pages, width, queries, stream);
}
template <typename Offset, bool Raw, int Tile>
static void launch_decode(const unsigned* q, const moba_fa::Byte* cache, const int* pages, const int* ids,
                          const int* pos, unsigned* out, float* partial, float* stats, int rows, int64_t pitch,
                          float scale, float restore, moba_fa::dual::RequestPages requests, hggcStream_t stream) {
    using namespace moba_fa::dual;
    constexpr int Parts = 2048 / Tile;
    using R = Reduction<Parts>;
    const bool aligned = (uintptr_t(stats) & 7) == 0;
    if (Raw && sizeof(Offset) == 4 && aligned) {
        constexpr int NT = verify::DecodePlan<Tile>::Threads;
        auto kernel = verify::slice<Tile>;
        if constexpr (Tile == 128) {
            if (rows == 2) kernel = verify::slice<Tile, true>;
        }
        kernel<<<dim3(rows, Parts), NT, 0, stream>>>(q, cache, pages, ids, pos, partial, stats, pitch,
                                                     scale * restore, requests);
    } else {
        decode<Offset, Raw, Tile><<<dim3(rows, Parts), DecodeThreads<Raw, Tile>, 0, stream>>>(
            q, cache, pages, ids, pos, partial, stats, pitch, scale * restore, restore, requests);
    }
    if (Raw && aligned) {
        verify::merge<Parts><<<rows * 32 * (Parts / 8), 128, 0, stream>>>(partial, stats, out, restore);
    } else {
        merge_fp8<Parts><<<dim3(rows * 32, R::Blocks), R::Warps * 32, 0, stream>>>(partial, stats, out, restore);
    }
}

template <typename Offset, bool Raw>
static void launch_dual(const unsigned* q, const moba_fa::Byte* cache, const int* pages, const int* ids, const int* pos,
                        unsigned* out, float* partial, float* stats, int rows, int64_t pitch, float scale,
                        float kv_scale, int64_t page_stride, int queries, bool wide_load, hggcStream_t stream) {
    using namespace moba_fa::dual;
    RequestPages requests{page_stride, queries};
    float restore = Raw ? kv_scale : Restore;
    if (rows <= 8 || (Raw && rows <= 16 && partial)) {
        requests.queries = (256 + queries - 1) / queries;
        // Spread a single query over 32 CTAs. Larger batches can afford
        // larger splits and reduce the number of partials to read back.
        auto run = rows == 1                               ? launch_decode<Offset, Raw, 64>
                   : rows == 2 || (rows >= 5 && rows <= 7) ? launch_decode<Offset, Raw, 128>
                                                           : launch_decode<Offset, Raw, 256>;
        run(q, cache, pages, ids, pos, out, partial, stats, rows, pitch, scale, restore, requests, stream);
    } else {
        // Two persistent CTAs per CU on M890P.
        constexpr int Grid = 78;
        int grid = rows < Grid ? rows : Grid;
        auto kernel = prefill<Offset, Raw, false>;
        if constexpr (Raw)
            if (wide_load) kernel = prefill<Offset, true, true>;
        kernel<<<grid, Threads, 0, stream>>>(q, cache, pages, ids, pos, out, rows, pitch, scale * restore, restore,
                                             requests);
    }
}

template <typename Offset>
static void launch_moba(const void* q, const void* kv, const int* pages, const int* ids, const int* pos, void* out,
                        float* partial, float* stats, int rows, int64_t pitch, float scale, bool fp8_qk, bool fp8_pv,
                        bool raw, float kv_scale, int64_t page_stride, int queries, bool wide_load,
                        hggcStream_t stream) {
    using namespace moba_fa;
    auto query = static_cast<const unsigned*>(q);
    auto cache = static_cast<const Byte*>(kv);
    auto result = static_cast<unsigned*>(out);
    if (raw || fp8_pv) {
        auto run = raw ? launch_dual<Offset, true> : launch_dual<Offset, false>;
        run(query, cache, pages, ids, pos, result, partial, stats, rows, pitch, scale, kv_scale, page_stride, queries,
            wide_load, stream);
    } else if (rows <= 8) {
        if (fp8_qk)
            attention<64, 32, true, Offset><<<dim3(rows, 32), 128, 0, stream>>>(query, cache, pages, ids, pos, result,
                                                                                partial, stats, pitch, scale);
        else
            attention<64, 32, false, Offset><<<dim3(rows, 32), 256, 0, stream>>>(query, cache, pages, ids, pos, result,
                                                                                 partial, stats, pitch, scale);
        merge<32><<<dim3(rows * 32, 2), 128, 0, stream>>>(partial, stats, result);
    } else if (fp8_qk) {
        attention<64, 1, true, Offset>
            <<<rows, 128, 0, stream>>>(query, cache, pages, ids, pos, result, partial, stats, pitch, scale);
    } else {
        attention<32, 1, false, Offset>
            <<<rows, 128, 0, stream>>>(query, cache, pages, ids, pos, result, partial, stats, pitch, scale);
    }
}

extern "C" void fa_moba(const void* q, const void* kv, const int* pages, const int* ids, const int* pos, void* out,
                        float* partial, float* stats, int rows, int64_t pitch, int64_t page_count, float scale,
                        bool fp8_qk, bool fp8_pv, bool raw, float kv_scale, int64_t page_stride, int queries,
                        unsigned char* retry, bool grouped, hggcStream_t stream) {
    using namespace moba_fa::dual;
    // The full allocation must fit, including all tokens in the last page.
    bool fast = (uintptr_t(q) & 15) == 0 && page_count <= (int64_t(1) << 36) / pitch;
    // Eight lanes per token work better for independent page pools and
    // for large aligned caches. Reuse the batched specialization for the
    // latter: with stride zero the 1D page map is shared by every query.
    // Keep four lanes on small or misaligned single-request caches.
    constexpr int LargePoolPages = 4096;
    const bool aligned = ((uintptr_t(kv) | uintptr_t(pitch)) & 127) == 0;
    const bool wide_load = page_stride != 0 || (page_count > LargePoolPages && aligned);
    // A 16 B offset in 32 bits spans 64 GiB. Counting whole raw tokens
    // instead reaches 1 TiB without widening the on-chip offsets.
    if (raw && rows > 16 && !(uintptr_t(q) & 15) && pitch % 256 == 0 &&
        page_count <= (int64_t(1) << 40) / pitch) {
        RequestPages requests{page_stride, queries};
        auto input = static_cast<const unsigned*>(q);
        auto cache = static_cast<const moba_fa::Byte*>(kv);
        auto result = static_cast<unsigned*>(out);
        if (!fast && grouped) {
            // Restrict this schedule to pools with locality. On fragmented
            // pools above 64 GiB, retain the original 64-bit fallback.
            prefill<unsigned, true, true, 8><<<(rows < 78 ? rows : 78), Threads, 0, stream>>>(
                input, cache, pages, ids, pos, result, rows, pitch, scale * kv_scale, kv_scale, requests);
            return;
        }
        if (fast && retry && rows >= 512) {
            verify::batch<true><<<rows, 256, 0, stream>>>(
                input, cache, pages, ids, pos, result, rows, pitch, scale * kv_scale, kv_scale, requests, retry);
            verify::batch<false><<<rows, 256, 0, stream>>>(
                input, cache, pages, ids, pos, result, rows, pitch, scale * kv_scale, kv_scale, requests, retry);
            return;
        }
    }
    auto launch = fast ? launch_moba<unsigned> : launch_moba<uint64_t>;
    launch(q, kv, pages, ids, pos, out, partial, stats, rows, pitch, scale, fp8_qk, fp8_pv, raw, kv_scale, page_stride,
           queries, wide_load, stream);
}
