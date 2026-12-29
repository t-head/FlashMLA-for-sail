#pragma once

// Included in moba_fa::dual. An H32 D256 query uses 16 FP8 PV warps and
// 8 QK warps, except that the 128-token variant can reuse 8 warps for PV.
// Each physical block is 4 contiguous 256-byte tokens. Share both the
// translated KV payload and the converted Q across warps within the CTA.
namespace verify {

extern "C" __device__ U4 __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4(const int *, int, int, int);
extern "C" __device__ U4 __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4_trans_b16(const int *, int, int, int);

DEVICE int base16(const void *ptr) {
    return __builtin_ppu_to_uniform_b32(int(uintptr_t(ptr) >> 4));
}
template <int L, int S> DEVICE U4 mat(int addr) {
    return __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4(reinterpret_cast<const int *>(uintptr_t(addr)), L, S, 0);
}
DEVICE U4 trans(int addr) {
    return __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4_trans_b16(reinterpret_cast<const int *>(uintptr_t(addr)), 128, 64,
                                                                0);
}

// Two 128-byte planes, with eight different 16-byte XOR rotations.
// On ppu0015 the swizzled matrix-load address is uniform and in 16B units.
template <int Rows> struct Matrix {
    alignas(1024) unsigned words[Rows * 64];

    DEVICE unsigned *ptr(int row, int col) {
        return words + (col / 32) * Rows * 32 + row * 32 + ((col % 32) ^ ((row % 8) * 4));
    }
    DEVICE int panel(int row, int k) const { return base16(words) + (k / 4) * Rows * 8 + row * 8 + (k % 4) * 2; }
    DEVICE U4 read_v(int k, int col) const { return trans(base16(words) + (col / 8) * Rows * 8 + k * 256 + col % 8); }
};

DEVICE U4 permute(U4 x) {
    // P and V use [2t,2t+1,2t+8,2t+9] within each group of sixteen.
    return U4{__byte_perm(x[0], x[1], 0x6420), __byte_perm(x[2], x[3], 0x6420), __byte_perm(x[0], x[1], 0x7531),
              __byte_perm(x[2], x[3], 0x7531)};
}

template <int T, bool WidePV = false> struct DecodePlan {
    static constexpr int Threads = T == 256 ? 1024 : 512;
    static constexpr int Consumers = T == 128 && !WidePV ? 8 : 16;
    static constexpr int Lanes = T == 128 ? 16 : 32;
    static constexpr int QLead = T == 128 ? 3 : T == 64 ? 4 : 5;
    static constexpr int VLead = T == 128 ? (WidePV ? 1 : 3) : 2;
};

template <int T, bool WidePV = false>
__global__ __launch_bounds__(DecodePlan<T, WidePV>::Threads) void slice(
    const unsigned *__restrict__ q, const Byte *__restrict__ cache, const int *__restrict__ pages,
    const int *__restrict__ ids, const int *__restrict__ pos, float *partial, float *stats, int64_t pitch, float scale,
    RequestPages requests) {
    using Plan = DecodePlan<T, WidePV>;
    constexpr int Parts = 2048 / T;
    constexpr int NT = Plan::Threads, V = Plan::Consumers;
    constexpr int B = T / 64, J = 16 / V;
    constexpr int QLead = Plan::QLead, VLead = Plan::VLead;
    constexpr int G = Plan::Lanes, Blocks = NT / G, Steps = T / (4 * Blocks);
    static_assert(Steps * 4 * Blocks == T);
    __shared__ Matrix<T> kv;
    __shared__ Matrix<32> qt;
    alignas(1024) __shared__ unsigned prob[32 * (T < 128 ? 128 : T) / 4];
    alignas(16) __shared__ float scratch[Heads][Panels], peak[Heads], den[Heads][Panels];
    unsigned row = blockIdx.x;
    int tid = threadIdx.x, part = blockIdx.y, l = tid % 32;
    int w = __builtin_ppu_to_uniform_b32(tid / 32);
    int p = __builtin_ppu_to_uniform_b32(pos[row]), hist = min(511, p / 4), start = part * T;
    int valid = visible(p) - start;
    if (valid <= 0) {
        if (tid < 32) {
            int i = ((row * 32 + tid) * Parts + part) * 2;
            stats[i] = -__int_as_float(0x7f800000);
            stats[i + 1] = 0;
        }
#pragma unroll 1
        for (int i = tid; i < 4096; i += NT) partial[index<Parts>(row * 32 + i / 128, part, i % 128)] = 0;
        return;
    }

    // For row < 16 the error in row*ceil(256/queries)/256 is
    // smaller than 1/queries, so the integer quotient is exact.
    if constexpr (T != 64) pages += ((row * requests.queries) >> 8) * requests.stride;
    auto stage_q = [&]() {
#pragma unroll
        for (int j = 0; j < 1024 / NT; j++) {
            int i = tid + j * NT;
            auto v = load_q<true>(q + row * 4096 + i * 4);
            *reinterpret_cast<uint2 *>(qt.ptr(i / 32, i % 32 * 2)) = make_uint2(qpart(v.x, v.y), qpart(v.z, v.w));
        }
    };
    if constexpr (T == 256) stage_q();
#pragma unroll
    for (int j = 0; j < Steps; j++) {
        int b = tid / G + j * Blocks;
        if constexpr (T == 128) b = WidePV ? (tid / G) * Steps + j : w * (T * 8 / NT) + j * (32 / G) + l / G;
        int idx = start / 4 + b;
        int id = idx < hist ? __ldg(ids + row * 511 + idx) : p / 4;
        unsigned page = __ldg(pages + (id >> 4));
        unsigned addr = page * unsigned(pitch >> 4) + (id & 15) * 64;
#pragma unroll
        for (int u = 0; u < 64 / G; u++) {
            int x = tid % G + u * G;
            if constexpr (T == 256) x = l * 2 + u;
            if constexpr (T == 128 && WidePV) x ^= (b & 7) * 4;
            int t = b * 4 + x / 16;
            __ppu_pipeline_memcpy_async_zfill(kv.ptr(t, x % 16 * 4), cache + uint64_t(addr + x) * 16, 16,
                                              t < valid ? 0 : 16, 1);
        }
    }
    __pipeline_commit();
    if constexpr (T != 256) stage_q();
    __pipeline_wait_prior(0);
    __syncthreads();
    if (w >= V) return;

    int g = l / 4, t = l % 4;
    if (w < QWarps) {
        constexpr bool GroupHeads = T == 64 || (T == 128 && !WidePV);
        int head = GroupHeads ? (w / Panels) * 16 : (w % 2) * 16;
        int pane = GroupHeads ? w % Panels : w / 2;
        U4 keys[8][B], queries[8];
        F8 dots[B] = {};
#pragma unroll
        for (int z = -QLead; z < 8; z++) {
            int k = z + QLead;
            if (k < 8) {
                queries[k] = mat<1, 64>(qt.panel(head, k));
#pragma unroll
                for (int b = 0; b < B; b++) keys[k][b] = mat<64, 1>(kv.panel((pane * B + b) * 16, k));
            }
            if constexpr (T == 128 && !WidePV) __ppu_sched_bound();
            if (z >= 0) {
#pragma unroll
                for (int b = 0; b < B; b++) dots[b] = mma(queries[z], keys[z][b], dots[b]);
            }
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            float mx = -__int_as_float(0x7f800000);
#pragma unroll
            for (int b = 0; b < B; b++) {
                int n = (pane * B + b) * 16;
#pragma unroll
                for (int a = 0; a < 4; a++) {
                    int off = 2 * t + a % 2 + 8 * (a / 2);
                    int i = u * 2 + a % 2 + (a / 2) * 4;
                    float v = dots[b][i] * scale;
                    if (n + off >= valid) v = -__int_as_float(0x7f800000);
                    dots[b][i] = v;
                    mx = fmaxf(mx, v);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            if (!t) scratch[head + g + 8 * u][pane] = mx;
        }
        __ppu_barrier_sync(2, Role, 1u);
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int h = head + g + 8 * u;
            float mx = scratch[h][0];
#pragma unroll
            for (int i = 1; i < Panels; i++) mx = fmaxf(mx, scratch[h][i]);
            if (!t && !pane) peak[h] = mx;
            float sum = 0;
#pragma unroll
            for (int b = 0; b < B; b++) {
                int n = (pane * B + b) * 16;
                auto calc = [&](int a) { return __expf(dots[b][u * 2 + a] - mx) * 448.f; };
                float a = calc(0), d = calc(1), e = calc(4), f = calc(5);
                sum += (a + d) + (e + f);
                int at = n / 128 * 1024 + h * 32 + ((n % 128 / 4 + t) ^ ((h & 7) * 4));
                prob[at] = pack4(a, d, e, f);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if (!t) den[h][pane] = sum;
        }
    }
    __ppu_barrier_sync(6, V * 32, 1u);
    if (!w) {
        float sum = den[l][0];
#pragma unroll
        for (int i = 1; i < Panels; i++) sum += den[l][i];
        int off = ((row * 32 + l) * Parts + part) * 2;
        stats[off] = peak[l];
        stats[off + 1] = sum;
    }

    F8 acc[2][J] = {}, lo[2][J];
    U4 vv[T / 32][J], pr[T / 32][2];
    int rank = V == 8 ? w ^ (part % V) : w;
#pragma unroll
    for (int z = -VLead; z < T / 32; z++) {
        int k = z + VLead;
        if (k < T / 32) {
#pragma unroll
            for (int j = 0; j < J; j++) vv[k][j] = kv.read_v(k, rank + j * V);
#pragma unroll
            for (int r = 0; r < 2; r++) pr[k][r] = mat<1, 64>(base16(prob) + r * 128 + k % 4 * 2 + k / 4 * 256);
        }
        if constexpr (T == 128 && !WidePV) __ppu_sched_bound();
        if (z >= 0) {
#pragma unroll
            for (int j = 0; j < J; j++) {
                U4 v = permute(vv[z][j]);
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    if (z == 4) {
                        // Limit each MMA chain to 128 terms.
                        lo[r][j] = acc[r][j];
                        acc[r][j] = F8{};
                    }
                    acc[r][j] = mma(pr[z][r], v, acc[r][j]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int h = g + r * 8;
#pragma unroll
        for (int j = 0; j < J; j++) {
#pragma unroll
            for (int b = 0; b < 2; b++) {
                int c = (rank + j * V) * 8 + t * 2 + b;
                auto val = [&](int a) {
                    int i = (r % 2) * 2 + b + a;
                    float v = acc[r / 2][j][i];
                    if constexpr (T == 256) v += lo[r / 2][j][i];
                    return v * (1.f / (4 * T));
                };
                reinterpret_cast<__half2 *>(partial)[index<Parts>(row * 32 + h, part, c)] =
                    __floats2half2_rn(val(0), val(4));
            }
        }
    }
}

// Lane groups work on interleaved split IDs. No scratch or synchronization
// between warps. FP32 weights and denominator stay live across the fold.
template <int Parts>
__global__ __launch_bounds__(128) void merge(const float *__restrict__ partial, const float *__restrict__ stats,
                                             unsigned *__restrict__ out, float restore) {
    constexpr int G = Parts / 8, Cols = 32 / G, Roll = Parts == 8 ? 1 : 4;
    int h = blockIdx.x / G, w = threadIdx.x / 32, l = threadIdx.x % 32;
    int rank = l % G;
    int col = (blockIdx.x % G * 4 + w) * Cols + l / G;
    auto sums = reinterpret_cast<const float2 *>(stats)[h * Parts + l % Parts];
    float m = sums.x, d = sums.y, peak = m;
    unsigned values[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
        values[i] = __ldg(reinterpret_cast<const unsigned *>(partial) + index<Parts>(h, rank + i * G, col));
#pragma unroll
    for (int j = Parts / 2; j; j /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, j));
    float weight = __exp2f((m - peak) * 1.4426950408889634f);
    d *= weight;
#pragma unroll
    for (int j = Parts / 2; j; j /= 2) d += __shfl_xor_sync(0xffffffffu, d, j);
    float inv = __ppu_rcpf(d) * (4.f * (2048 / Parts)) * restore;
    float2 sum[Roll] = {};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        __ppu_sched_bound();
        float wt = __shfl_sync(0xffffffffu, weight, rank + i * G);
        auto v = __half22float2(__builtin_bit_cast(__half2_raw, values[i]));
        sum[i % Roll].x += wt * v.x;
        sum[i % Roll].y += wt * v.y;
    }
    float2 z = sum[0];
#pragma unroll
    for (int i = 1; i < Roll; i++) {
        z.x += sum[i].x;
        z.y += sum[i].y;
    }
#pragma unroll
    for (int i = G / 2; i; i /= 2) {
        z.x += __shfl_xor_sync(0xffffffffu, z.x, i);
        z.y += __shfl_xor_sync(0xffffffffu, z.y, i);
    }
    if (!rank) out[h * 128 + col] = pair(z.x * inv, z.y * inv);
}

// Compact H32 verify path for raw FP8 KV. One CTA owns one query, including
// BF16 Q conversion, the request-local page walk and the causal tail.
// Both passes use FP32 for the softmax statistics and QK. Only the PV
// numerator in the speculative pass uses the four-register FP16 result.
// Each warp publishes one byte so the recovery pass needs no host readback.

DEVICE U4 mma_half(U4 x, U4 y, U4 c) {
    unsigned a = c[0], b = c[1], d = c[2], e = c[3];
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3};"
                 : "+r"(a), "+r"(b), "+r"(d), "+r"(e)
                 : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]));
    return U4{a, b, d, e};
}

DEVICE unsigned rescale_pair(unsigned bits, float factor) {
    __half2_raw v = __hmul2(__builtin_bit_cast(__half2_raw, bits), __float2half2_rn(factor));
    return __builtin_bit_cast(unsigned, v);
}

// Four groups of eight lanes gather four whole tokens in each iteration.
// Zero-fill *before* either MMA. A speculative future slot may contain NaN.
DEVICE void gather(Matrix<N> &dst, const Byte *cache, const unsigned *offsets, int start, int valid) {
    int tid = threadIdx.x;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int t = (tid / 32) * 16 + j * 4 + tid % 32 / 8;
        unsigned token = offsets[start / 4 + t / 4] + t % 4;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int idx = tid % 8 * 2 + i;
            const Byte *src = cache + uint64_t(token) * 256 + idx * 16;
            __ppu_pipeline_memcpy_async_zfill(dst.ptr(t, idx * 4), src, 16, t < valid ? 0 : 16, 1);
        }
    }
    __pipeline_commit();
}

template <bool Compact>
__global__ __launch_bounds__(256, 2) void batch(const unsigned *__restrict__ q, const Byte *__restrict__ cache,
                                                const int *__restrict__ pages, const int *__restrict__ ids,
                                                const int *__restrict__ pos, unsigned *__restrict__ out, int rows,
                                                int64_t pitch, float scale, float restore, RequestPages requests,
                                                Byte *__restrict__ flags) {
    __shared__ Matrix<N> kv[2];
    __shared__ Matrix<32> qt;
    alignas(1024) __shared__ unsigned probs[32][32];
    __shared__ unsigned offsets[512];
    __shared__ float maxima[32][4], gain[32], denom[32][4];
    __shared__ unsigned votes[16];
    int tid = threadIdx.x, w = __builtin_ppu_to_uniform_b32(tid / 32), l = tid % 32;
    int g = l / 4, t = l % 4;
    // Permute the four panels among resident CTAs to stagger TSM accesses.
    int owner = w ^ ((blockIdx.x / 8) % 8), pane = owner % 4, h = (owner / 4) * 16;
    unsigned row = blockIdx.x;
    if constexpr (!Compact) {
        auto words = reinterpret_cast<const unsigned *>(flags);
        if (!__builtin_ppu_to_uniform_b32(words[2 * row] | words[2 * row + 1])) return;
    }
    int p = __builtin_ppu_to_uniform_b32(pos[row]);
    int hist = min(511, p / 4), length = visible(p);
    const auto *table = requests.at(pages, row);
    const unsigned *input = q + row * 4096;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int j = tid + i * 256;
        // Issue the ID loads independently of the position read. The
        // padded final lane reuses ID 510 and selects the tail below.
        int id = __ldg(ids + row * 511 + min(j, 510));
        int b = j < hist ? id : p / 4;
        offsets[j] = unsigned(__ldg(table + (b >> 4))) * unsigned(pitch >> 8) + (b & 15) * 4;
    }
    __syncthreads();
    gather(kv[0], cache, offsets, 0, length);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int idx = tid + j * 256;
        auto a = load_q<true>(input + idx * 4);
        *reinterpret_cast<uint2 *>(qt.ptr(idx / 32, idx % 32 * 2)) = make_uint2(qpart(a.x, a.y), qpart(a.z, a.w));
    }
    __syncthreads();
    U4 qreg[8];
#pragma unroll
    for (int i = 0; i < 8; i++) qreg[i] = mat<1, 64>(qt.panel(h, i));
    U4 packed[2][2] = {};
    F8 accum[2][2] = {};
    float anchor[2] = {-INFINITY, -INFINITY}, mass[2] = {};
    // One word per tile. Clear once, then only clipped warps update
    // it. The wait barrier at the top of the loop publishes the zeros.
    if (tid < 16) votes[tid] = 0;
    int tiles = (length + N - 1) / N;
#pragma unroll 1
    for (int it = 0; it < tiles; it++) {
        int remain = length - it * N;
        int slot = it & 1;
        __pipeline_wait_prior(0);
        __syncthreads();
        if (it + 1 < tiles)
            gather(kv[slot ^ 1], cache, offsets, (it + 1) * N, remain - N);
        else
            __pipeline_commit();
        auto &cur = kv[slot];
        F8 dots[2] = {};
        U4 keys[8][2];
        constexpr int Lead = 1;
#pragma unroll
        for (int k = -Lead; k < 8; k++) {
            if (k + Lead < 8) {
#pragma unroll
                for (int b = 0; b < 2; b++) keys[k + Lead][b] = mat<64, 1>(cur.panel(pane * 16 + b * 64, k + Lead));
            }

            if (k >= 0) {
#pragma unroll
                for (int b = 0; b < 2; b++) dots[b] = mma(qreg[k], keys[k][b], dots[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < 2; b++) {
#pragma unroll
            for (int u = 0; u < 8; u++) {
                int off = pane * 16 + b * 64 + 2 * t + (u & 1) + 8 * (u >> 2);
                dots[b][u] *= scale;
                if (remain < N && off >= remain) dots[b][u] = -INFINITY;
            }
        }
        auto store = [&](int r, int head, float mx, float &sum) {
            unsigned clip = 0;
#pragma unroll
            for (int b = 0; b < 2; b++) {
                int n = pane * 16 + b * 64;
                auto cv = [&](float x) { return __exp2f((x - mx) * 1.4426950408889634f + 4.807354922f); };
                float a = cv(dots[b][r * 2]), d = cv(dots[b][r * 2 + 1]), e = cv(dots[b][r * 2 + 4]),
                      f = cv(dots[b][r * 2 + 5]);
                unsigned z = pack4(a, d, e, f);
                sum += (a + d) + (e + f);
                clip |= z + 0x02020202u;
                probs[head][(n / 4 + t) ^ ((head & 7) * 4)] = z;
            }
            return clip & 0x80808080u;
        };
        float next[2];
        bool repair = true;
        // The first tile sets the anchor. Subsequent tiles normally publish P
        // at the vote barrier. Only saturation needs another max reduction.
        if (it) {
            unsigned clip = 0;
#pragma unroll
            for (int r = 0; r < 2; r++) {
                next[r] = mass[r];
                clip |= store(r, h + g + 8 * r, anchor[r], next[r]);
            }
            unsigned any = __ballot_sync(0xffffffffu, clip != 0);
            if (!l && any) atomicOr(&votes[it], 1u);
            __syncthreads();
            repair = __builtin_ppu_to_uniform_b32(votes[it]) != 0;
        }
        if (repair) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float mx = -INFINITY;
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    int a = r * 2;
                    mx = fmaxf(mx, fmaxf(fmaxf(dots[b][a], dots[b][a + 1]), fmaxf(dots[b][a + 4], dots[b][a + 5])));
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
                if (!t) maxima[h + g + 8 * r][pane] = mx;
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int head = h + g + 8 * r;
                float mx = anchor[r];
#pragma unroll
                for (int j = 0; j < 4; j++) mx = fmaxf(mx, maxima[head][j]);
                float ratio = __exp2f((anchor[r] - mx) * 1.4426950408889634f);
                if (!t && !pane) gain[head] = ratio;
                next[r] = mass[r] * ratio;
                anchor[r] = mx;
                store(r, head, mx, next[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float sum = next[r];
            mass[r] = sum;
            if (it == tiles - 1) {
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                if (!t) denom[h + g + 8 * r][pane] = sum;
            }
        }
        if (repair || it == tiles - 1) __syncthreads();
        if constexpr (Compact) {
            if (repair) {
#pragma unroll
                for (int j = 0; j < 2; j++)
                    for (int r = 0; r < 2; r++)
                        for (int i = 0; i < 4; i++)
                            packed[r][j][i] = rescale_pair(packed[r][j][i], gain[16 * r + g + 8 * (i % 2)]);
            }
        }
        F8 delta[2][2] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            U4 a[2] = {mat<1, 64>(base16(probs) + k * 2), mat<1, 64>(base16(probs) + 128 + k * 2)};
#pragma unroll
            for (int j = 0; j < 2; j++) {
                U4 v = permute(cur.read_v(k, w * 2 + j));
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    if constexpr (Compact)
                        packed[r][j] = mma_half(a[r], v, packed[r][j]);
                    else
                        delta[r][j] = mma(a[r], v, delta[r][j]);
                }
            }
        }
        if constexpr (!Compact) {
            // As in the persistent kernel, fold each 128-term chain in FP32.
#pragma unroll
            for (int j = 0; j < 2; j++)
                for (int r = 0; r < 2; r++)
                    for (int i = 0; i < 8; i++) {
                        float factor = repair ? gain[16 * r + g + 8 * (i / 2 % 2)] : 1.f;
                        accum[r][j][i] = delta[r][j][i] + accum[r][j][i] * factor;
                    }
        }
    }
    bool retry = false;
    unsigned sat = 0;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int head = g + r * 8;
        float den = denom[head][0];
#pragma unroll
        for (int i = 1; i < 4; i++) den += denom[head][i];
        // Nearly uniform probabilities can accumulate visible FP16 rounding
        // error even with finite output. Revisit those rows as well.
        retry |= den >= 16.f * length;
        float inv = restore * __ppu_rcpf(den);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int col = (w * 2 + j) * 8 + t * 2;
            float2 x, y;
            if constexpr (Compact) {
                unsigned low = packed[r / 2][j][r % 2], high = packed[r / 2][j][2 + r % 2];
                // Each half with magnitude >= 0x7bff sets its high bit.
                sat |= (low & 0x7fff7fffu) + 0x04010401u;
                sat |= (high & 0x7fff7fffu) + 0x04010401u;
                x = __half22float2(__builtin_bit_cast(__half2_raw, low));
                y = __half22float2(__builtin_bit_cast(__half2_raw, high));
            } else {
                auto v = accum[r / 2][j];
                int i = 2 * (r % 2);
                x = make_float2(v[i], v[i + 1]);
                y = make_float2(v[i + 4], v[i + 5]);
            }
            out[(row * 32 + head) * 128 + col] = pair(x.x * inv, y.x * inv);
            out[(row * 32 + head) * 128 + col + 1] = pair(x.y * inv, y.y * inv);
        }
    }
    if constexpr (Compact) {
        unsigned bad = __ballot_sync(0xffffffffu, retry || (sat & 0x80008000u));
        if (!l) flags[row * 8 + w] = bad != 0;
    }
}
} // namespace verify
