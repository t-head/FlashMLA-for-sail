#pragma once

// Included inside moba_fa, after the common load, block-map and split helpers.
// Native E4M3 QK and PV for the H32/D256 MoBA cache. The producer/consumer
// schedule follows FlashMLA-for-sail 18165597, adapted to four-token block
// IDs, causal tails, and tied K/V. Each row stores
// either 144 bytes of NVFP4 or 256 bytes of raw E4M3FN.
namespace dual {

constexpr int Heads = 32, Panels = 4;
constexpr int QWarps = 8, PVWarps = 8;
constexpr int Role = 32 * QWarps, Threads = 2 * Role;
constexpr int N = 128;
constexpr float Restore = 8.f;

// Compile the 16-channel scale into a pair of byte-permutation operands.
// E4M3FN codes are monotone on [0,126]. Generate including subnormals and
// ties-to-even, reserving code 127 for NaN. With /8 even 448*6 fits.
constexpr float e4(int code) {
    return code < 8 ? code / 512.f : (8 + (code & 7)) * (1u << ((code >> 3) - 1)) / 512.f;
}
constexpr unsigned nearest(float x) {
    unsigned lo = 0, hi = 126;
    while (lo + 1 < hi) {
        unsigned mid = (lo + hi) / 2;
        if (e4(mid) <= x)
            lo = mid;
        else
            hi = mid;
    }
    float a = x - e4(lo), b = e4(hi) - x;
    return a > b || (a == b && (lo & 1)) ? hi : lo;
}
struct ScaleTable {
    uint2 data[256];
    constexpr ScaleTable() : data{} {
        constexpr float fp4[] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        for (unsigned s = 0; s < 256; s++) {
            unsigned a = 0, b = 0;
            for (int j = 0; j < 8; j++) {
                unsigned u = (s & 127) == 127 ? 127 : nearest(e4(s & 127) * fp4[j] / Restore);
                (j < 4 ? a : b) |= (u | (s & 128)) << ((j & 3) * 8);
            }
            data[s].x = a;
            data[s].y = b;
        }
    }
};
__device__ static const ScaleTable scales{};

DEVICE uint2 expand8(unsigned word, uint2 table) {
    // Low nibble first. Apply the E2M1 sign on top of the signed scale.
    unsigned lo = __byte_perm(word << 4, word, 0x5140);
    unsigned hi = __byte_perm(word << 4, word, 0x7362);
    unsigned mag = word & 0x77777777u;
    return make_uint2(__prmt(table.x, table.y, mag) ^ (lo & 0x80808080u),
                      __prmt(table.x, table.y, mag >> 16) ^ (hi & 0x80808080u));
}

template <int T, bool Raw = false> struct KV {
    static constexpr int Stride = T == N ? 68 : 72;
    alignas(16) unsigned data[T][Stride];
    DEVICE static int offset(int n, int col) {
        if constexpr (T == 64) return Raw ? (col ^ ((n & 3) << 4)) : (col ^ ((n & 15) << 2));
        return col;
    }
    DEVICE unsigned* ptr(int n, int col) { return data[n] + offset(n, col); }
    DEVICE const unsigned* ptr(int n, int col) const { return data[n] + offset(n, col); }
};

// Eight lanes cooperate on the 128 packed bytes of a token. Each
// vector covers two 16-channel scale groups. Bring in one aligned
// scale pair, not the entire scale row, for every 16-byte vector.
template <int T, int Warps> struct Packed {
    static constexpr int Rows = Warps * 4, Steps = T / Rows;
    static_assert(T >= Rows && T % Rows == 0);
    uint4 words[Steps];
    unsigned short codes[Steps];
    template <typename Map> DEVICE void fetch(Map addr, int start, int lane) {
#pragma unroll
        for (int j = 0; j < Steps; j++) {
            const Byte* src = addr(start + lane / 8 + j * Rows);
            codes[j] = __ldg(reinterpret_cast<const unsigned short*>(src + 128) + lane % 8);
            words[j] = __ldg(reinterpret_cast<const uint4*>(src) + lane % 8);
        }
    }
    DEVICE void publish(KV<T>& kv, int start, int length, int lane, const uint2* table) {
        int group = lane % 8;
#pragma unroll
        for (int j = 0; j < Steps; j++) {
            int token = lane / 8 + j * Rows;
            // Beyond the causal tail the speculative scale bytes may be NaNs.
            unsigned sf = start + token < length ? codes[j] : 0;
            auto a = table[sf & 255], b = table[sf >> 8];
            uint4 v = words[j];
            auto x0 = expand8(v.x, a), x1 = expand8(v.y, a), x2 = expand8(v.z, b), x3 = expand8(v.w, b);
            *reinterpret_cast<U4*>(kv.ptr(token, 8 * group)) = U4{x0.x, x0.y, x1.x, x1.y};
            *reinterpret_cast<U4*>(kv.ptr(token, 8 * group + 4)) = U4{x2.x, x2.y, x3.x, x3.y};
        }
    }
};

// G lanes cooperate on each 256-byte token. In the four-lane
// persistent CTA each warp issues four passes of 64 bytes per token.
// This limits the penalty when page starts have only 16-byte alignment.
template <int T, int Warps, bool Batch = false, bool Split = false, typename Map>
DEVICE void stage_raw(KV<T, true>& tile, Map addr, int start, int length, int lane) {
    constexpr int G = (Split ? T != N : Batch) ? 8 : 4, Rows = Warps * 32 / G;
    static_assert(Rows <= T && T % Rows == 0);
#pragma unroll
    for (int j = 0; j < T / Rows; j++) {
        // The eight-lane prefill variant assigns private ranges to warps.
        int token;
        if constexpr (Split || !Batch)
            token = lane / G + j * Rows;
        else
            token = (lane / 32) * (T / Warps) + j * (32 / G) + lane % 32 / G;
        auto src = addr(start + token);
        bool valid = start + token < length;
#pragma unroll
        for (int i = 0; i < 16 / G; i++) {
            int chunk = i * G + lane % G;
            __ppu_pipeline_memcpy_async_zfill(tile.ptr(token, chunk * 4), src + chunk * 16, 16, valid ? 0 : 16, 1);
        }
    }
    __pipeline_commit();
}

template <bool Raw, bool Batch> struct Pending {
    Packed<N, PVWarps> packed;
    template <typename Map> DEVICE void issue(KV<N, Raw>& dst, Map addr, int start, int length, int lane) {
        if constexpr (Raw)
            stage_raw<N, PVWarps, Batch>(dst, addr, start, length, lane);
        else
            packed.fetch(addr, start, lane);
    }
    DEVICE void finish(KV<N, Raw>& dst, int start, int length, int lane, const uint2* table) {
        if constexpr (Raw)
            __pipeline_wait_prior(0);
        else
            packed.publish(dst, start, length, lane, table);
    }
};

DEVICE U4 load_a(const unsigned* p) {
    return __ppu_ldmatrix_sync_m8n8_x4_shared_b16(reinterpret_cast<const int*>(p));
}
DEVICE U4 load_v(const unsigned* p) {
    // Transpose pairs of channels. V and P both use token order
    // [2t,2t+1,2t+8,2t+9] in each 16-token half of an MMA.
    U4 x = __ppu_ldmatrix_sync_m8n8_x4_trans_shared_b16(reinterpret_cast<const int*>(p));
    return U4{__byte_perm(x[0], x[1], 0x6420), __byte_perm(x[2], x[3], 0x6420), __byte_perm(x[0], x[1], 0x7531),
              __byte_perm(x[2], x[3], 0x7531)};
}
DEVICE F8 mma(U4 a, U4 b, F8 c) {
    return __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, b, c, 0);
}
DEVICE unsigned pack4(float a, float b, float c, float d) {
    return __ppu_f322e4m3_rtte(a, b, __ppu_f322e4m3_rtte(c, d, 0, 0), 0);
}
// Convert each BF16 query only once per CTA. Four QK panels consume
// the same 8 KiB via ldmatrix. A 68-word stride for each 128-token
// KV stage leaves room for the query while retaining two CTAs per CU.
struct QueryTile {
    alignas(16) unsigned code[Heads][64];
    DEVICE unsigned* ptr(int h, int col) { return code[h] + (col ^ ((h & 3) << 4)); }

    template <bool Fast> DEVICE void stage(const unsigned* src, int lane) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int i = (lane / 32) * 128 + j * 32 + lane % 32;
            auto v = load_q<Fast>(src + i * 4);
            *reinterpret_cast<uint2*>(ptr(i / 32, i % 32 * 2)) = make_uint2(qpart(v.x, v.y), qpart(v.z, v.w));
        }
    }
};

template <int T> struct Scores {
    alignas(16) unsigned p[Heads][T / 4 + 4];
    // In split decode the same field holds each head's natural-log maximum.
    float gain[Heads], sum[Panels][Heads];
    unsigned votes[2];
    int correct;
};

struct Producer {
    U4 q[8];
    float maximum[2], mass[2];

    DEVICE void init(QueryTile& tile, int w, int l) {
#pragma unroll
        for (int i = 0; i < 8; i++)
            q[i] = load_a(tile.ptr((w % 2) * 16 + l % 16, i * 8 + (l / 16) * 4));
        maximum[0] = maximum[1] = -__int_as_float(0x7f800000);
        mass[0] = mass[1] = 0.f;
    }

    // For prefill, leave four bits of exponent headroom. A
    // probability can grow 16x before E4M3FN saturates. All warps retry a
    // tile with a new maximum when *any* packed byte reaches 0x7e/0x7f.
    // Subtraction before exp2 keeps large, closely spaced logits stable.
    template <bool Guarded, bool Split> DEVICE static float probability(float x, float anchor) {
        if constexpr (Split) return __expf(x - anchor) * 448.f;
        constexpr float log2_gain = Guarded ? 4.807354922f : 8.807354922f;
        return __exp2f((x - anchor) * 1.4426950408889634f + log2_gain);
    }

    template <bool Guarded, bool Split, int T, int B>
    DEVICE static unsigned compress(const F8 (&dots)[B], Scores<T>& sm, int head, int n, int r, int t, float anchor,
                                    float& den) {
        unsigned clipped = 0;
#pragma unroll
        for (int j = 0; j < B; j++) {
            int i = 2 * r;
            float a = probability<Guarded, Split>(dots[j][i], anchor);
            float b = probability<Guarded, Split>(dots[j][i + 1], anchor);
            float c = probability<Guarded, Split>(dots[j][i + 4], anchor);
            float d = probability<Guarded, Split>(dots[j][i + 5], anchor);
            unsigned z = pack4(a, b, c, d);
            sm.p[head][n / 4 + j * 4 + t] = z;
            // All probabilities are nonnegative, so adding two to each
            // byte cannot carry. Accumulate the denominator before rounding.
            clipped |= z + 0x02020202u;
            den += (a + b) + (c + d);
        }
        return clipped & 0x80808080u;
    }

    template <bool Split, int T, bool Raw>
    DEVICE void step(const KV<T, Raw>& k, Scores<T>& sm, float (*scratch)[Panels], int w, int l, int valid, float scale,
                     bool first, bool last) {
        constexpr bool Guarded = !Split;
        constexpr int B = T / (16 * Panels);
        int panel = w / 2, n = panel * B * 16, h = (w % 2) * 16, g = l / 4, t = l % 4;
        F8 dots[B] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
#pragma unroll
            for (int j = 0; j < B; j++) {
                U4 b = load_a(k.ptr(n + 16 * j + l % 8 + (l / 16) * 8, i * 8 + (l / 8 % 2) * 4));
                dots[j] = mma(q[i], b, dots[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < B; j++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int idx = n + 16 * j + 2 * t + (i & 1) + 8 * (i / 4);
                dots[j][i] *= scale;
                if (valid < T && idx >= valid) dots[j][i] = -__int_as_float(0x7f800000);
            }
        }

        float sum[2];
        bool repair = true;
        if constexpr (Guarded) {
            if (!first) {
                unsigned clipped = 0;
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    sum[r] = mass[r];
                    clipped |= compress<true, false>(dots, sm, h + g + 8 * r, n, r, t, maximum[r], sum[r]);
                }
                unsigned mask = __ballot_sync(0xffffffffu, clipped != 0);
                if (!l) reinterpret_cast<Byte*>(sm.votes)[w] = mask != 0;
                __ppu_barrier_sync(2, Role, 1u);
                repair = __builtin_ppu_to_uniform_b32(sm.votes[0] | sm.votes[1]) != 0;
            }
            if (!w && !l) sm.correct = repair;
        }
        if (repair) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int head = h + g + 8 * r;
                float m = -__int_as_float(0x7f800000);
#pragma unroll
                for (int j = 0; j < B; j++) {
                    int i = 2 * r;
                    float x = fmaxf(dots[j][i], dots[j][i + 1]);
                    float y = fmaxf(dots[j][i + 4], dots[j][i + 5]);
                    m = fmaxf(m, fmaxf(x, y));
                }
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
                if (!t) scratch[head][panel] = m;
            }
            __ppu_barrier_sync(2, Role, 1u);
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int head = h + g + 8 * r;
                auto v = *reinterpret_cast<const float4*>(scratch[head]);
                float m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
                if constexpr (!Split) m = fmaxf(m, maximum[r]);
                float alpha = Split ? 0.f : __exp2f((maximum[r] - m) * 1.4426950408889634f);
                if (!t && !panel) sm.gain[head] = Split ? m : alpha;
                maximum[r] = m;
                sum[r] = Split ? 0.f : mass[r] * alpha;
                compress<Guarded, Split>(dots, sm, head, n, r, t, m, sum[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float den = sum[r];
            mass[r] = den;
            if (last) {
                den += __shfl_xor_sync(0xffffffff, den, 1);
                den += __shfl_xor_sync(0xffffffff, den, 2);
                if (!t) sm.sum[panel][h + g + 8 * r] = den;
            }
        }
    }
};
// Groups of columns by split are contiguous. Adjacent lanes share
// a cache line in both the partial write and reduction kernels.
template <int Parts> DEVICE unsigned index(unsigned head, unsigned part, unsigned col) {
    constexpr int Width = Parts == 32 ? 64 : 32;
    return ((head * (128 / Width) + col / Width) * Parts + part) * Width + col % Width;
}

struct Output {
    F8 acc[2][2];

    template <bool Split, int T, bool Raw>
    DEVICE void step(const KV<T, Raw>& kv, const Scores<T>& sm, int w, int l, bool first, bool last, unsigned* out,
                     float* partial, unsigned row, int part, float restore) {

        int g = l / 4, t = l % 4;
        // Limit each FP8 PV chain to one tile. Long chains can lose
        // contributions of the same sign even with an F32 destination.
        // Fold tile results into the running sum using ordinary FP32.
        F8 pv[2][2] = {};
#pragma unroll
        for (int k = 0; k < T / 32; k++) {
            if constexpr (!Split) __ppu_sched_bound();
            U4 p[2] = {load_a(sm.p[l % 16] + 8 * k + (l / 16) * 4), load_a(sm.p[16 + l % 16] + 8 * k + (l / 16) * 4)};
#pragma unroll
            for (int j = 0; j < 2; j++) {
                U4 v = load_v(kv.ptr(32 * k + l, (w + 8 * j) * 4));
                pv[0][j] = mma(p[0], v, pv[0][j]);
                pv[1][j] = mma(p[1], v, pv[1][j]);
                if constexpr (Split && T == 256) {
                    if (k == 3) {
                        acc[0][j] = pv[0][j];
                        acc[1][j] = pv[1][j];
                        pv[0][j] = F8{};
                        pv[1][j] = F8{};
                    }
                }
            }
        }
        bool adjust = !Split && !first && __builtin_ppu_to_uniform_b32(sm.correct);
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    int head = 16 * h + g + 8 * ((i / 2) % 2);
                    float x = pv[h][j][i];
                    if constexpr (Split && T == 256)
                        x += acc[h][j][i];
                    else if (!first)
                        x += acc[h][j][i] * (adjust ? sm.gain[head] : 1.f);
                    acc[h][j][i] = x;
                }
            }
        }
        if (!last) return;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            int head = g + 8 * r;
            // P and the staged V are at most 448 in absolute value.
            // The factor below bounds the FP16 partial by 50176.
            // Apply the external KV scale only in the FP32 reduction.
            float inv = Split ? 1.f / (4 * T) : restore;
            if constexpr (!Split) {
                float den = sm.sum[0][head];
#pragma unroll
                for (int u = 1; u < Panels; u++)
                    den += sm.sum[u][head];
                inv *= __ppu_rcpf(den);
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    // The transposed V fragments produce even and odd channels separately.
                    int col = (w + 8 * j) * 8 + t * 2 + b;
                    float x = acc[r / 2][j][2 * (r % 2) + b] * inv, y = acc[r / 2][j][2 * (r % 2) + b + 4] * inv;
                    if constexpr (Split)
                        reinterpret_cast<__half2*>(partial)[index<2048 / T>(row * 32 + head, part, col)] =
                            __floats2half2_rn(x, y);
                    else
                        out[(row * 32 + head) * 128 + col] = pair(x, y);
                }
            }
        }
    }
};

DEVICE int visible(int p) {
    return 4 * min(p / 4, 511) + (p % 4) + 1;
}

// The rendezvous publishes P[i] and K[i+1] together. Only shared memory
// crosses warps. Buffer indices advance even at a query boundary.
DEVICE void publish() {
    __ppu_barrier_sync(1, Threads, 1u);
}

// A 1D map uses stride zero, also in the eight-lane specialization.
// A 2D map serves a batch of
// requests, with an equal number of query rows per request. History
// IDs and causal positions remain local to each request.
struct RequestPages {
    int64_t stride;
    // In decode, holds ceil(256 / queries). Split CTAs only use the
    // fixed-point quotient in decode(), never the general at() method.
    int queries;
    DEVICE const int* at(const int* pages, unsigned row) const {
        unsigned request = queries == 1 ? row : row / unsigned(queries);
        return pages + request * stride;
    }
};

template <typename Offset, bool Raw, bool Batch = false, int Shift = 4>
__global__ __launch_bounds__(Threads, 2) void prefill(const unsigned* __restrict__ q, const Byte* __restrict__ cache,
                                                      const int* __restrict__ pages, const int* __restrict__ ids,
                                                      const int* __restrict__ pos, unsigned* out, int rows,
                                                      int64_t pitch, float scale, float restore,
                                                      RequestPages requests) {
    __shared__ KV<N, Raw> ring[3];
    __shared__ Scores<N> prob[2];
    alignas(16) __shared__ float scratch[Heads][Panels];
    __shared__ uint2 lookup[Raw ? 1 : 256];
    __shared__ Offset blocks[2][512];
    __shared__ QueryTile qt;

    int tid = threadIdx.x, w = __builtin_ppu_to_uniform_b32(tid / 32), l = tid % 32;
    unsigned row = blockIdx.x;
    int p = __builtin_ppu_to_uniform_b32(pos[row]), length = visible(p);
    using Map = BlockMap<Offset, 1, Raw ? 16 : 9, Shift>;
    Map init{cache, Batch ? requests.at(pages, row) : pages, ids + row * 511, blocks[0], pitch, min(p / 4, 511), p / 4};
    if constexpr (!Raw) {
        if (tid < 256) lookup[tid] = scales.data[tid];
    }
    blocks[0][tid] = init.offset(init.id(tid));
    __ppu_barrier_sync(0, Threads, 1u);
    int current = 0, slot = 0, buf = 0;
    if (w < QWarps) {
        Producer prod;
        qt.stage<sizeof(Offset) == 4>(q + row * 4096, tid);
        publish();
        prod.init(qt, w, l);
        for (;;) {
            unsigned next = row + gridDim.x;
            bool more = next < rows;
            int np = more ? __builtin_ppu_to_uniform_b32(pos[next]) : p;
            if (more) {
                Map map{cache,
                        Batch ? requests.at(pages, next) : pages,
                        ids + next * 511,
                        blocks[buf ^ 1],
                        pitch,
                        min(np / 4, 511),
                        np / 4};
#pragma unroll
                for (int i = tid; i < 512; i += Role)
                    blocks[buf ^ 1][i] = map.offset(map.id(i));
            }
            for (int start = 0; start < length; start += N) {
                prod.step<false>(ring[current], prob[slot], scratch, w, l, length - start, scale, !start,
                                 start + N >= length);
                // The first step includes the producer barrier after all Q
                // fragments have been read. The next publish makes the new
                // query visible even if this row consists of a single tile.
                if (more && !start) qt.stage<sizeof(Offset) == 4>(q + next * 4096, tid);
                publish();
                current = current == 2 ? 0 : current + 1;
                slot ^= 1;
            }
            if (!more) break;
            row = next;
            p = np;
            length = visible(p);
            buf ^= 1;
            prod.init(qt, w, l);
        }
    } else {
        int c = w - QWarps, lane = c * 32 + l;
        Output o;
        Pending<Raw, Batch> kv;
        kv.issue(ring[0], init, 0, length, lane);
        kv.finish(ring[0], 0, length, lane, lookup);
        publish();
        int previous = 2;
        bool first = true;
        for (;;) {
            unsigned next = row + gridDim.x;
            bool more = next < rows;
            int np = more ? __builtin_ppu_to_uniform_b32(pos[next]) : p;
            for (int start = 0; start < length; start += N) {
                int dest = current == 2 ? 0 : current + 1;
                bool last = start + N >= length;
                int off = last ? 0 : start + N;
                int limit = last ? visible(np) : length;
                if (!start && last) {
                    // A single-tile row has no intervening publish for the
                    // next map. Gather that first tile directly from its IDs.
                    BlockMap<Offset, 32, Raw ? 16 : 9, Shift> direct{cache,
                                                              Batch ? requests.at(pages, more ? next : row) : pages,
                                                              ids + (more ? next : row) * 511,
                                                              nullptr,
                                                              pitch,
                                                              min(np / 4, 511),
                                                              np / 4};
                    kv.issue(ring[dest], direct, 0, limit, lane);
                } else {
                    Map addr{cache, pages, nullptr, blocks[buf ^ (last && more)], pitch, 0, 0};
                    kv.issue(ring[dest], addr, off, limit, lane);
                }
                // At start==0 this drains the preceding row while the
                // producers work on QK0. Only the first ever PV is skipped.
                if (start || row != blockIdx.x)
                    o.step<false>(ring[previous], prob[slot ^ 1], c, l, first, !start, out, nullptr,
                                  start ? row : row - gridDim.x, 0, restore);
                kv.finish(ring[dest], off, limit, lane, lookup);
                publish();
                first = !start;
                previous = current;
                current = dest;
                slot ^= 1;
            }
            if (!more) break;
            row = next;
            p = np;
            length = visible(p);
            buf ^= 1;
        }
        o.step<false>(ring[previous], prob[slot ^ 1], c, l, first, true, out, nullptr, row, 0, restore);
    }
}

// A decode split handles one tile. Overlap staging Q and KV, then
// reuse the eight QK warps for PV. Query length determines the tile size.
constexpr int DecodeLoad = 16;
template <bool Raw, int T> constexpr int DecodeThreads = Raw ? (T == 256 ? 1024 : 512) : Role + 32 * DecodeLoad;
template <typename Offset, bool Raw, int SplitN>
__global__ void decode(const unsigned* __restrict__ q, const Byte* __restrict__ cache, const int* __restrict__ pages,
                       const int* __restrict__ ids, const int* __restrict__ pos, float* partial, float* stats,
                       int64_t pitch, float scale, float restore, RequestPages requests) {
    constexpr int Splits = 2048 / SplitN;
    constexpr int Count = DecodeThreads<Raw, SplitN>;
    __shared__ KV<SplitN, Raw> kv;
    __shared__ Scores<SplitN> prob;
    alignas(16) __shared__ float scratch[Heads][Panels];
    __shared__ unsigned qbuf[Heads][72];

    unsigned row = blockIdx.x;
    int tid = threadIdx.x, w = __builtin_ppu_to_uniform_b32(tid / 32), l = tid % 32, part = blockIdx.y;
    int p = __builtin_ppu_to_uniform_b32(pos[row]), length = visible(p), start = part * SplitN;
    if (start >= length) {
        if (tid < 32) {
            int i = 2 * ((row * 32 + tid) * Splits + part);
            stats[i] = -__int_as_float(0x7f800000);
            stats[i + 1] = 0;
        }
#pragma unroll 1
        for (int i = tid; i < 32 * 128; i += Count)
            partial[index<Splits>(row * 32 + i / 128, part, i % 128)] = 0.f;
        return;
    }
    // For at most sixteen rows, ceil(256 / queries) gives exact
    // integer division after a multiply and a shift.
    if constexpr (Raw && SplitN != 64) pages += ((row * requests.queries) >> 8) * requests.stride;
    BlockMap<Offset, Splits, Raw ? 16 : 9> addr{cache, pages, ids + row * 511, nullptr, pitch, min(p / 4, 511), p / 4};
    if constexpr (Raw) stage_raw<SplitN, Count / 32, false, true>(kv, addr, start, length, tid);
    if (Raw || w < QWarps) {
#pragma unroll
        for (int i = tid; i < 1024; i += (Raw ? Count : Role)) {
            auto v = load_q<sizeof(Offset) == 4>(q + row * 4096 + i * 4);
            auto dst = reinterpret_cast<uint2*>(qbuf[i / 32]) + i % 32;
            *dst = make_uint2(qpart(v.x, v.y), qpart(v.z, v.w));
        }
    } else if constexpr (!Raw) {
        Packed<SplitN, DecodeLoad> packed;
        packed.fetch(addr, start, tid - Role);
        packed.publish(kv, start, length, tid - Role, scales.data);
    }
    if constexpr (Raw) __pipeline_wait_prior(0);
    __ppu_barrier_sync(0, Count, 1u);
    if (w >= QWarps) return;
    Producer prod;
#pragma unroll
    for (int i = 0; i < 8; i++)
        prod.q[i] = load_a(qbuf[(w % 2) * 16 + l % 16] + i * 8 + (l / 16) * 4);
    prod.step<true>(kv, prob, scratch, w, l, length - start, scale, true, true);
    __ppu_barrier_sync(6, Role, 1u);
    if (!w) {
        float den = prob.sum[0][l];
#pragma unroll
        for (int i = 1; i < Panels; i++)
            den += prob.sum[i][l];
        int i = ((row * 32 + l) * Splits + part) * 2;
        stats[i] = prob.gain[l];
        stats[i + 1] = den;
    }
    Output o;
    o.step<true>(kv, prob, w, l, true, true, nullptr, partial, row, part, restore);
}

// The caller retains the original FP32 workspace capacity. Store
// one FP16 pair per 32-bit word. Keep stats in FP32. Each row owns
// a disjoint interval even when earlier empty splits cleared it.
template <int Parts> struct Reduction {
    static constexpr int Groups = Parts == 32 ? 4 : 1;
    static constexpr int Warps = Parts == 16 ? 2 : 4;
    static constexpr int Columns = 32 / Groups;
    static constexpr int Blocks = 128 / (Columns * Warps);
    static constexpr int Roll = Parts == 32 ? 4 : 1;
};
template <int Parts> __global__ void merge_fp8(const float* partial, const float* stats, unsigned* out, float restore) {
    using R = Reduction<Parts>;
    constexpr int Count = Parts / R::Groups;
    int head = blockIdx.x, l = threadIdx.x % 32, w = threadIdx.x / 32, rank = l / R::Columns;
    int col = (blockIdx.y * R::Warps + w) * R::Columns + l % R::Columns;
    int idx = 2 * (head * Parts + l % Parts);
    float m = stats[idx], d = stats[idx + 1], peak = m;
#pragma unroll
    for (int j = Parts / 2; j; j /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, j));
    float weight = __exp2f((m - peak) * 1.4426950408889634f);
    unsigned values[Count];
#pragma unroll
    for (int i = 0; i < Count; i++) {
        int part = rank * Count + i;
        values[i] = __ldg(reinterpret_cast<const unsigned*>(partial) + index<Parts>(head, part, col));
    }
    d *= weight;
#pragma unroll
    for (int j = Parts / 2; j; j /= 2)
        d += __shfl_xor_sync(0xffffffff, d, j);
    float2 acc[R::Roll] = {};
#pragma unroll
    for (int i = 0; i < Count; i++) {
        float wt = __shfl_sync(0xffffffff, weight, rank * Count + i);
        auto v = __half22float2(__builtin_bit_cast(__half2_raw, values[i]));
        acc[i % R::Roll].x += wt * v.x;
        acc[i % R::Roll].y += wt * v.y;
    }
    float2 z = acc[0];
#pragma unroll
    for (int j = 1; j < R::Roll; j++) {
        z.x += acc[j].x;
        z.y += acc[j].y;
    }
#pragma unroll
    for (int j = 16; j >= R::Columns; j /= 2) {
        z.x += __shfl_xor_sync(0xffffffff, z.x, j);
        z.y += __shfl_xor_sync(0xffffffff, z.y, j);
    }
    if (!rank) {
        float inv = (4.f * (2048 / Parts)) * restore * __ppu_rcpf(d);
        out[head * 128 + col] = pair(z.x * inv, z.y * inv);
    }
}

#include "moba_verify.cuh"

// Optional page translation accepts request-local slots. A warp
// writes a full token using 32 coalesced 8-byte stores. The FP8 reader
// consumes this cache in place. No conversion pass is needed at query time.
template <typename Slot, bool Fast>
__global__ void write_cache(const unsigned* __restrict__ key, Byte* __restrict__ cache, const Slot* __restrict__ slots,
                            int rows, int64_t capacity, int64_t pitch, float inv, const int* __restrict__ pages,
                            int64_t width, int queries) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int64_t token = slots[row];
    if (pages) {
        // Position and page are uniform within the token's warp. Keep the
        // BF16 input and E4M3 stores coalesced for either table layout.
        if (token < 0 || token / 64 >= width) return;
        int page = pages[(row / queries) * width + token / 64];
        token = int64_t(page) * 64 + token % 64;
    }
    if (token < 0 || token >= capacity) return;
    uint4 a = load_q<Fast>(key + int64_t(row) * 128 + lane * 4);
    auto dst = cache + (token / 64) * pitch + (token % 64) * 256;
    auto x = pack_fp8(bf(a.x) * inv, bf(a.x >> 16) * inv, bf(a.y) * inv, bf(a.y >> 16) * inv);
    auto y = pack_fp8(bf(a.z) * inv, bf(a.z >> 16) * inv, bf(a.w) * inv, bf(a.w >> 16) * inv);
    reinterpret_cast<uint2*>(dst)[lane] = make_uint2(x, y);
}

} // namespace dual
