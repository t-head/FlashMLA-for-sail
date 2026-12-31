/******************************************************************************
 * Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/
#pragma once

// Two warpgroups process one H64 slice in 128-key panel pairs. Complete
// slices write the result directly. An H128 tail can split the same work
// into four partial slices for the existing FP8 reduction.
// Included after v32_head_split.cuh in the shared H64 translation unit.
namespace flashmla::dsa::hs64::v32_split::whole {
static __device__ const uint4 kZeroRow[41] = {};
#if ACOMPUTE_VERSION >= 10500

struct Output {
    static constexpr int kBlockM = 64, kHeadDim = 512, kArch = 89;
    static constexpr bool kPerTokenScale = true, kHeadSplitBf16Output = false;
    static constexpr bool kHeadSplitWarpBlock32 = false, kHeadSplitFusedNorm = false;
};

// Three KV banks let the next pair overlap computation of the current pair.
struct Panel {
    uint4* banks;
    uint4* rope_banks;
    uint4* dst;
    int off;
    const uint8_t* row;
    uint4 fp8[4];
    uint4 rope;
    float scales[4];

    __device__ __forceinline__ void prepare(const View& p, const int* ids, int block, int tid) {
        const int idx = ids[block * 64 + tid / 8];
        dst = banks + (block % 3) * 4096 + (tid >> 8) * 2048;
        off = kv_pair_offset((tid & 255) >> 3, tid & 7);
        row = idx != -1 ? static_cast<const uint8_t*>(p.k_ptr) + size_t(uint32_t(idx)) * 16
                        : reinterpret_cast<const uint8_t*>(kZeroRow);
    }

    // A packed row has four 128-byte chunks, four FP32 scales and 128 bytes of RoPE.
    template <int Part>
    __device__ __forceinline__ void load_part(int lane) {
        if constexpr (Part == 0) {
            const float4 s = __ldg(reinterpret_cast<const float4*>(row + 512));
            __builtin_memcpy(scales, &s, sizeof(scales));
        } else if constexpr (Part == 5) {
            rope = __ldg(reinterpret_cast<const uint4*>(row + 528) + lane);
        } else {
            using Packed = cute::Layout<cute::Shape<cute::_8, cute::_4>>;
            fp8[Part - 1] = __ldg(reinterpret_cast<const uint4*>(row) + Packed{}(lane, cute::Int<Part - 1>{}));
        }
    }

    __device__ __forceinline__ void prefetch(const View& p, const int* ids, int block, int tid) {
        prepare(p, ids, block, tid);
        cute::for_each(cute::make_seq<6>{}, [&](auto i) { load_part<decltype(i)::value>(tid & 7); });
    }

    // Start after two QK steps, then issue one load every five steps.
    template <int Step>
    __device__ __forceinline__ void prefetch_step(const View& p, const int* ids, int block, int tid) {
        if constexpr (Step == 2) {
            prepare(p, ids, block, tid);
        } else if constexpr (Step >= 7 && Step <= 32 && (Step - 7) % 5 == 0) {
            load_part<(Step - 7) / 5>(tid & 7);
        }
    }

    __device__ __forceinline__ void unpack_chunk(int j) {
        const uint4 a = fp8[j];
        const float scale = scales[j];
        const __ppu_bfloat162 scale2 = FLASH_MLA_FLOAT22BF162_RN(make_float2(scale, scale));
        dst[j * 512 + off] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(uint2{a.x, a.y}, scale2);
        dst[j * 512 + (off ^ 1)] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(uint2{a.z, a.w}, scale2);
    }
};

struct Storage {
    Element banks[3 * 64 * 512];
    float4 exchange[2 * 512];
    Element rope[2 * 64 * 64];
    uint4 prob[2][512];
    int last_tile[16]; // One entry per warp, used only to trim trailing padding.
    unsigned masks[64];
    int offsets[flash::kV32MaxIndices];
    alignas(16) unsigned char votes[16];
    float factors[64];
    float reduction[2 * 64];
};

__device__ __forceinline__ void split_exchange_write(const float (&scores)[2][8], float (&vals)[8], float4* exchange,
                                                     int tid, int side) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        vals[n * 4 + 0] = side ? scores[n][2] : scores[n][0];
        vals[n * 4 + 1] = side ? scores[n][3] : scores[n][1];
        vals[n * 4 + 2] = side ? scores[n][6] : scores[n][4];
        vals[n * 4 + 3] = side ? scores[n][7] : scores[n][5];
        exchange[tid + n * 512] = make_float4(side ? scores[n][0] : scores[n][2], side ? scores[n][1] : scores[n][3],
                                              side ? scores[n][4] : scores[n][6], side ? scores[n][5] : scores[n][7]);
    }
}

__device__ __forceinline__ void merge_exchange(float (&vals)[8], const float4* exchange, int tid) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const float4 a = exchange[(tid ^ 128) + n * 512];
        vals[n * 4 + 0] += a.x;
        vals[n * 4 + 1] += a.y;
        vals[n * 4 + 2] += a.z;
        vals[n * 4 + 3] += a.w;
    }
}

__device__ __forceinline__ uint4 load_qk_key_nope(uint32_t kb, int side, int step) {
    const int j = step >> 1;
    const int n = step & 1;
    const int cube = side * 4 + (j >> 2);
    const int r = (j & 3) << 1;
    return read_paired_matrix<false>(kb + 256u * uint32_t(cube & ~1) + 256u * uint32_t(n) +
                                         uint32_t(r + (cube & 1)),
                                     64, 129 - 2 * (cube & 1));
}

template <int kKeyLookahead, int kArrSize>
__device__ __forceinline__ void preload_qk_keys(uint32_t base, int n_pair, int side, uint4 (&keys)[kArrSize]) {
    const uint32_t kb = base + uint32_t(n_pair) * 2048u;
    cute::for_each(cute::make_seq<kKeyLookahead>{}, [&](auto i) {
        constexpr int step = decltype(i)::value;
        keys[step] = load_qk_key_nope(kb, side, step);
    });
}

template <int kKeyLookahead, bool kPreloadNext, int kArrSize, typename Hook>
__device__ __forceinline__ void qk_panel_pre(uint32_t base, uint32_t rope_base, uint32_t next_base,
                                             const uint4 (&qs)[18], uint4 (&keys)[kArrSize],
                                             float (&scores)[2][8], int n_pair, int side, Hook&& hook) {
    const uint32_t kb = base + uint32_t(n_pair) * 2048u;
    const uint32_t rb = rope_base + uint32_t(n_pair) * 256u;
    const uint32_t nkb = next_base + uint32_t(n_pair) * 2048u;
    auto load_key = [&](int step) {
        const int j = step >> 1;
        const int n = step & 1;
        if (j < 16)
            return load_qk_key_nope(kb, side, step);
        const int r = side * 4 + ((j & 1) << 1);
        return read_paired_matrix<false>(rb + 128u * uint32_t(n) + uint32_t(r), 64, 1);
    };

    float s0[8] = {};
    float s1[8] = {};
    cute::for_each(cute::make_seq<36>{}, [&](auto i) {
        constexpr int step = decltype(i)::value;
        if constexpr ((step & 1) == 0)
            bf16_mma(s0, qs[step >> 1], keys[step % kKeyLookahead]);
        else
            bf16_mma(s1, qs[step >> 1], keys[step % kKeyLookahead]);
        if constexpr (step >= 1 && step + kKeyLookahead - 1 < 36) {
            keys[(step - 1) % kKeyLookahead] = load_key(step + kKeyLookahead - 1);
        } else if constexpr (kPreloadNext && step + kKeyLookahead - 1 >= 36) {
            constexpr int nxt = step + kKeyLookahead - 1 - 36;
            keys[(step - 1) % kKeyLookahead] = load_qk_key_nope(nkb, side, nxt);
        }
        hook(cute::Int<step>{});
    });
    if constexpr (kPreloadNext) {
        keys[35 % kKeyLookahead] = load_qk_key_nope(nkb, side, kKeyLookahead - 1);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        scores[0][i] = s0[i];
        scores[1][i] = s1[i];
    }
}

template <int kDepth>
__device__ __forceinline__ void preload_pv_values(uint32_t base, int pv_warp, uint4 (&values)[kDepth]) {
    const uint32_t vb = base + uint32_t(pv_warp >> 1) * 512u + uint32_t(pv_warp & 1);
    cute::for_each(cute::make_seq<kDepth>{}, [&](auto i) {
        constexpr int t = decltype(i)::value;
        values[t] = read_paired_matrix<true>(
            vb + 2048u * uint32_t(t / 8) + 256u * uint32_t((t / 4) & 1) + 2u * uint32_t(t & 3), 128, 64);
    });
}

// kTailMode: 0 = none, 1 = preload next PV panel (values + pa/pc), 2 = preload next QK(A') keys.
template <int kDepth, int kTailMode, int kNextKeys, typename Hook>
__device__ __forceinline__ void pv_panel_ovl(uint32_t base, uint32_t next_base, const void* prob_panel,
                                             const void* next_prob_panel, float (&out)[2][4][8], int wg, int pv_warp,
                                             int n_pair, int side, uint4 (&values)[kDepth], uint4& pa, uint4& pc,
                                             Hook&& hook) {
    static_assert(kDepth == 4);
    const uint32_t pb = matrix_base(prob_panel) + uint32_t(wg) * 256u;
    const uint32_t npb = kTailMode == 1 ? (matrix_base(next_prob_panel) + uint32_t(wg) * 256u) : 0u;
    const uint32_t vb = base + uint32_t(pv_warp >> 1) * 512u + uint32_t(pv_warp & 1);
    const uint32_t nvb = next_base + uint32_t(pv_warp >> 1) * 512u + uint32_t(pv_warp & 1);
    const uint32_t nkb = next_base + uint32_t(n_pair) * 2048u;
    auto value = [&](uint32_t b, int t) {
        return read_paired_matrix<true>(
            b + 2048u * uint32_t(t / 8) + 256u * uint32_t((t / 4) & 1) + 2u * uint32_t(t & 3), 128, 64);
    };

    uint4 cur_pa = pa, cur_pc = pc;
    cute::for_each(cute::make_seq<4>{}, [&](auto kc) {
        constexpr int k = decltype(kc)::value;
        uint4 next_pa, next_pc;
        cute::for_each(cute::make_seq<4>{}, [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            constexpr int t = 4 * k + j;
            bf16_mma(out[0][j], cur_pa, values[j]);
            bf16_mma(out[1][j], cur_pc, values[j]);
            if constexpr (k < 3) {
                values[j] = value(vb, t + 4);
            } else if constexpr (kTailMode == 1) {
                values[j] = value(nvb, j);
            } else if constexpr (kTailMode == 2 && j < kNextKeys) {
                values[j] = load_qk_key_nope(nkb, side, j);
            }
            if constexpr (j == 0 && k < 3) {
                next_pa = read_matrix(pb + 2u * uint32_t(k + 1));
                next_pc = read_matrix(pb + 128u + 2u * uint32_t(k + 1));
            } else if constexpr (j == 0 && k == 3 && kTailMode == 1) {
                next_pa = read_matrix(npb);
                next_pc = read_matrix(npb + 128u);
            }
            if constexpr (j == 0 || j == 2)
                hook(cute::Int<2 * k + j / 2>{});
        });
        if constexpr (k < 3) {
            cur_pa = next_pa;
            cur_pc = next_pc;
        } else if constexpr (kTailMode == 1) {
            pa = next_pa;
            pc = next_pc;
        }
    });
}

__device__ __forceinline__ void run(const View& p, char* storage, int batch, int slot) {
    static_assert(sizeof(Storage) <= 256 * 1024);
    auto& plan = *reinterpret_cast<Storage*>(storage);
    const int tid = threadIdx.x;
    const int warp = hs64_warp_uniform(tid / 32);
    const int wg = warp >> 3, lane = tid & 31;
    const int m = warp & 1, n_pair = (warp >> 1) & 1, side = (warp >> 2) & 1;
    const int pv_warp = warp & 7;
    const int first_head = wg * 32 + m * 16;
    const int head = first_head + lane / 4 + side * 8;
    const int head_group = blockIdx.x, query = blockIdx.y;
    const int first_row = query * p.ngroups + head_group * 64;
    const int live_heads = p.ngroups - head_group * 64;
    const int* index = p.indices_ptr + int64_t(batch) * p.indices_batch_stride + int64_t(query) * p.indices_row_stride;

    const int length = slot < 0 ? p.topk : p.topk / kV32TailParts;
    if (slot >= 0)
        index += (slot % kV32TailParts) * length;
    const auto* q_base =
        static_cast<const Element*>(p.q_ptr) + int64_t(batch) * p.q_batch_stride + int64_t(first_row) * p.q_row_stride;
    const bool fused = p.out_fp8 != nullptr;
    auto panel_base = [&](int i) { return matrix_base(plan.banks + (i % 3) * 64 * 512); };
    auto rope_base = [&](int i) { return matrix_base(plan.rope + (i & 1) * 64 * 64); };
    Panel next_panel, other;
    next_panel.banks = other.banks = reinterpret_cast<uint4*>(plan.banks);
    next_panel.rope_banks = other.rope_banks = reinterpret_cast<uint4*>(plan.rope);
    float out[2][4][8]{};
    float maximum = -INFINITY, sum = 0.f;

    // Read four indices per thread first, then issue Q before consuming
    // them. This overlaps the Q copy with page offsets and mask generation.
    static_assert(flash::kV32MaxIndices == 4 * 512);
    int indices[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        indices[i] = (tid + 512 * i < length) ? __ldg(index + tid + 512 * i) : -1;

    // Q uses bank 2 and the first 8 KiB of the exchange until its
    // 18 fragments have been loaded. The initial pair uses banks 0 and 1.
    static_assert(offsetof(Storage, exchange) == 3 * 64 * 512 * sizeof(Element));
    auto* qtmp = reinterpret_cast<Element*>(storage) + 2 * 64 * 512;
    if (fused)
        load_fused_q(p, batch, qtmp, tid, nullptr, head_group, p.h_q);
    else
        stage_v32_bf16_q_async(q_base, p.q_row_stride, qtmp, tid, live_heads);

    // Both output modes can use a padding row after each 64-token page.
    // Validate logical indices before converting to physical 16-byte offsets.
    const bool padded = p.page_block_size == 64 && p.k_batch_stride == 65 * 656;
    const uint32_t max_rows = uint32_t(p.num_blocks) * p.page_block_size;
    int last_tile = 1;
#pragma unroll
    for (int i = 0; i < flash::kV32MaxIndices; i += 512) {
        const int id = indices[i / 512];
        const bool valid = uint32_t(id) < max_rows;
        const uint32_t word = __ballot_sync(0xffffffffu, valid);
        if (!lane)
            plan.masks[(i + tid) / 32] = word;
        if (word)
            last_tile = (i + tid) / 64 + 1;
        uint32_t row = uint32_t(id);
        if (padded)
            row += row >> 6;
        plan.offsets[i + tid] = valid ? int(row * 41u) : -1;
    }
    if (!lane)
        plan.last_tile[warp] = last_tile;
    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    __ppu_barrier_sync(0, 512, 15u);
    int live_t = lane < 16 ? plan.last_tile[lane] : 1;
#pragma unroll
    for (int s = 8; s; s >>= 1)
        live_t = max(live_t, __shfl_xor_sync(0xffffffffu, live_t, s));
    const int live_tiles = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, live_t, 0));
    const int ntiles = (live_tiles + 1) & ~1;
    next_panel.prefetch(p, plan.offsets, 0, tid);
    other.prefetch(p, plan.offsets, 1, tid);
    uint4 qs[18];
    load_v32_bf16_q_fragments(qtmp, qs, tid);
    auto store_rope = [&]() {
        const int offset = cute::Swizzle<3, 0, 3>{}(tid);
        next_panel.rope_banks[offset] = next_panel.rope;
        other.rope_banks[512 + offset] = other.rope;
    };
    store_rope();
    cute::for_each(cute::make_seq<4>{}, [&](auto j) { next_panel.unpack_chunk(j); });
    cute::for_each(cute::make_seq<4>{}, [&](auto j) { other.unpack_chunk(j); });
    __ppu_barrier_sync(0, 512, 15u);

    constexpr int kKeyLookahead = 4, kValueLead = 4;
    uint4 shared_frags[kValueLead];
    if (ntiles > 0)
        preload_qk_keys<kKeyLookahead>(panel_base(0), n_pair, side, shared_frags);

    auto step_pair = [&](int first, auto has_next_tag) {
        constexpr bool kHasNext = decltype(has_next_tag)::value;
        const int bank_a = first, bank_b = first + 1;

        // Lay out A by 16-head slice so the 128-thread row barrier
        // protects its exchange as it turns into probability storage.
        const int e = (2 * wg + m) * 128 + (2 * side + n_pair) * 32 + lane;
        float scores[2][8];
        float vals_a[8];
        qk_panel_pre<kKeyLookahead, true>(panel_base(bank_a), rope_base(bank_a), panel_base(bank_b), qs, shared_frags,
                                          scores, n_pair, side, [&](auto st) {
            if constexpr (kHasNext) {
                next_panel.prefetch_step<decltype(st)::value>(p, plan.offsets, first + 2, tid);
            }
        });
        split_exchange_write(scores, vals_a, reinterpret_cast<float4*>(plan.prob), e, side);

        float vals_b[8] = {};
        // An odd live tile count leaves B empty in the last pair.
        const bool skip_b = !kHasNext && (live_tiles & 1);
        if constexpr (!kHasNext) {
            if (!skip_b) {
                qk_panel_pre<kKeyLookahead, false>(panel_base(bank_b), rope_base(bank_b), 0u, qs, shared_frags,
                                                   scores, n_pair, side, [&](auto) {});
                split_exchange_write(scores, vals_b, plan.exchange, tid, side);
            }
        } else {
            qk_panel_pre<kKeyLookahead, false>(panel_base(bank_b), rope_base(bank_b), 0u, qs, shared_frags,
                                               scores, n_pair, side, [&](auto st) {
                other.prefetch_step<decltype(st)::value>(p, plan.offsets, first + 3, tid);
            });
            split_exchange_write(scores, vals_b, plan.exchange, tid, side);
        }
        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(4 + 4 * wg + 2 * n_pair + m, 64);
        // A's side bit is 64 in the reordered exchange, B's is 128.
        // merge_exchange flips bit 128 internally.
        merge_exchange(vals_a, reinterpret_cast<const float4*>(plan.prob), e ^ (64 ^ 128));
        if constexpr (!kHasNext) {
            if (!skip_b) {
                merge_exchange(vals_b, plan.exchange, tid);
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++)
                    vals_b[i] = -INFINITY;
            }
        } else {
            merge_exchange(vals_b, plan.exchange, tid);
        }

        // Reuse the same rounded logits for the maximum and both probability passes.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals_a[i] = __fmul_rn(vals_a[i], p.scale_softmax_log2);
            vals_b[i] = __fmul_rn(vals_b[i], p.scale_softmax_log2);
        }
        const uint32_t ma = hs64_warp_uniform(plan.masks[2 * first + n_pair]);
        const uint32_t mb = hs64_warp_uniform(plan.masks[2 * first + 2 + n_pair]);
        if (__builtin_expect((ma & mb) != 0xffffffffu, false)) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const auto bit = 1u << (2 * (lane & 3) + 8 * (i >> 1) + (i & 1));
                if (!(ma & bit))
                    vals_a[i] = -INFINITY;
                if (!(mb & bit))
                    vals_b[i] = -INFINITY;
            }
        }
        auto pack = [&](float center) {
            float partial[4] = {};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int k = 32 * n_pair + 2 * (lane & 3) + j * 8;
                const int col = k ^ ((head & 7) * 8);
                const float a0 = exp2f(vals_a[2 * j] - center);
                const float a1 = exp2f(vals_a[2 * j + 1] - center);
                const float b0 = exp2f(vals_b[2 * j] - center);
                const float b1 = exp2f(vals_b[2 * j + 1] - center);
                partial[j] = (a0 + a1) + (b0 + b1);
                reinterpret_cast<unsigned*>(plan.prob[0])[head * 32 + col / 2] = pack_pair(a0, a1);
                reinterpret_cast<unsigned*>(plan.prob[1])[head * 32 + col / 2] = pack_pair(b0, b1);
            }
            return (partial[0] + partial[1]) + (partial[2] + partial[3]);
        };
        // Retire the QK exchange before overwriting with probabilities.
        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(12 + 2 * wg + m, 128);


        // Allow six bits of headroom above the running maximum. Overlap PV(A)'s
        // initial value/probability loads with the WG vote read.
        float current = 0.f;
        bool redo = first == 0;
        const uint32_t pb_a = matrix_base(plan.prob[0]) + uint32_t(wg) * 256u;
        uint4 pre_pa{}, pre_pc{};
        if (first != 0) {
            current = pack(maximum == -INFINITY ? 0.f : maximum);
            const bool exceed = __any_sync(0xffffffffu, maximum == -INFINITY || !(current <= 1.f));
            if (!lane)
                plan.votes[warp] = exceed;
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            uint2 vote;
            cutlass::arch::shared_load<8>(&vote, cute::cast_smem_ptr_to_uint(plan.votes + wg * 8));
            preload_pv_values<kValueLead>(panel_base(bank_a), pv_warp, shared_frags);
            pre_pa = read_matrix(pb_a);
            pre_pc = read_matrix(pb_a + 128u);
            redo = hs64_warp_uniform(vote.x | vote.y) != 0;
        }
        if (__builtin_expect(redo, false)) {
            if (first != 0)
                hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            float a = -INFINITY, b = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                a = fmaxf(a, vals_a[j]);
                b = fmaxf(b, vals_b[j]);
            }
            float row_max = fmaxf(a, b);
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
            if (!(lane & 3))
                plan.reduction[n_pair * 64 + head] = row_max;
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(12 + 2 * wg + m, 128);
            row_max = fmaxf(row_max, plan.reduction[(1 - n_pair) * 64 + head]);
            const float upper = row_max > maximum ? row_max + 6.f : maximum;
            const float alpha = maximum == -INFINITY ? 0.f : exp2f(maximum - upper);
            maximum = upper;
            current = pack(upper == -INFINITY ? 0.f : upper);
            sum *= alpha;
            if (n_pair == 0 && !(lane & 3))
                plan.factors[32 * wg + 4 * (lane / 4) + 2 * m + side] = alpha;
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            if (first != 0) {
                float scale[4];
                bool changed = false;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    scale[g] = plan.factors[32 * wg + 4 * (lane / 4) + g];
                    changed |= scale[g] != 1.f;
                }
                if (__ballot_sync(0xffffffffu, changed)) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                out[r][j][i] *= scale[r * 2 + ((i >> 1) & 1)];
                        }
                    }
                }
            }
            if (first == 0)
                preload_pv_values<kValueLead>(panel_base(bank_a), pv_warp, shared_frags);
            pre_pa = read_matrix(pb_a);
            pre_pc = read_matrix(pb_a + 128u);
        }
        sum += current;

        pv_panel_ovl<kValueLead, 1, kKeyLookahead>(panel_base(bank_a), panel_base(bank_b), plan.prob[0], plan.prob[1],
                                                   out, wg, pv_warp, n_pair, side, shared_frags, pre_pa, pre_pc,
                                                   [&](auto chunk) {
            constexpr int c = decltype(chunk)::value;
            if constexpr (kHasNext) {
                if constexpr (c >= 2 && c < 6)
                    next_panel.unpack_chunk(c - 2);
            } else if constexpr (c == 0) {
                // Final pair: overlap denominator reduction with PV(A).
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                if ((lane & 3) == 0)
                    plan.reduction[n_pair * 64 + head] = sum;
            }
        });
        if constexpr (kHasNext) {
            hs64_scoped_barrier_sync<Hs64BarrierScope::Rendezvous>(1, 512);
        } else {
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
        }

        auto store_final_lse = [&]() {
            if (n_pair == 0 && (lane & 3) == 0) {
                const float total = sum + plan.reduction[64 + head];
                if (slot >= 0) {
                    store_peaks(static_cast<float*>(p.oaccum_ptr) + 128 * slot, head, maximum, total);
                    return;
                }
                // Match split-K and native H128. A NaN sum gives +inf LSE
                // while the normalizer still propagates NaN to the BF16 output.
                const float lse = total > 0.f ? logf(total) + maximum * float(M_LN2) : INFINITY;
                if (head < live_heads)
                    static_cast<float*>(p.softmax_lse_ptr)[int64_t(batch) * p.seqlen_q + first_row + head] = lse;
                plan.factors[head] = !(total <= 0.f) ? 1.f / total : 0.f;
            }
        };
        if constexpr (!kHasNext) {
            if (skip_b) {
                store_final_lse();
            } else {
                pv_panel_ovl<kValueLead, 0, kKeyLookahead>(panel_base(bank_b), 0u,
                                                           plan.prob[1], nullptr, out, wg, pv_warp, n_pair,
                                                           side, shared_frags, pre_pa, pre_pc, [&](auto chunk) {
                    if constexpr (decltype(chunk)::value == 0)
                        store_final_lse();
                });
            }
        } else {
            pv_panel_ovl<kValueLead, 2, kKeyLookahead>(panel_base(bank_b), panel_base(first + 2),
                                                       plan.prob[1], nullptr, out, wg, pv_warp, n_pair,
                                                       side, shared_frags, pre_pa, pre_pc, [&](auto chunk) {
                constexpr int c = decltype(chunk)::value;
                if constexpr (c >= 2 && c < 6)
                    other.unpack_chunk(c - 2);
                else if constexpr (c == 6)
                    store_rope();
            });
        }
        if constexpr (kHasNext) {
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, 512);
        }
    };

#pragma unroll 1
    for (int first = 0; first + 2 < ntiles; first += 2) {
        step_pair(first, std::true_type{});
    }
    if (ntiles > 0) {
        step_pair(ntiles - 2, std::false_type{});
    }

    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
    if (slot >= 0) {
        auto* partial = reinterpret_cast<float4*>(static_cast<float*>(p.oaccum_ptr) + 256 * kV32TailParts * p.b);
        store_partial(partial + 8192 * slot + 4096 * wg + (tid & 255), out);
        return;
    }
    float normalizers[4];
#pragma unroll
    for (int g = 0; g < 4; ++g)
        normalizers[g] = plan.factors[32 * wg + 8 * g + lane / 4];
    if (fused) {
        // Both WGs read the KV banks through the last PV. The WG barrier above
        // retires reduction[32*wg .. 32*wg+31], exactly this WG's peak slots.
        View dst{};
        const int64_t group = (int64_t(batch) * gridDim.x + head_group) * 8;
        dst.out_fp8 = p.out_fp8 + group * 4096;
        dst.out_sf = p.out_sf + group;
        dst.stride_out_sf_group = 1;
        wi::FusedHs64V32SwaK128Traits::store_fused_output<Output>(dst, 0, nullptr, out, normalizers,
                                                                  plan.reduction, pv_warp, lane, wg);
    } else {
        SharedHs64Decode<false>::store_plain_output(p, batch, out, normalizers, pv_warp, lane, wg, first_row, live_heads);
    }
}
#endif

__global__ void __launch_bounds__(512, 1, 1) v32_h64_head_split_long_kernel(__grid_constant__ const View p) {
#if ACOMPUTE_VERSION >= 10500
    extern __shared__ char buffer[];
    run(p, buffer, blockIdx.z);
#endif
}

void launch(const View& p, hggcStream_t stream) {
    auto kernel = &v32_h64_head_split_long_kernel;
    constexpr size_t bytes = 256 * 1024;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const int head_groups = p.ngroups > 64 ? 2 : 1;
    kernel<<<dim3(head_groups, p.q_orig, p.b), 512, bytes, stream>>>(p);
    CHECK_CUDA_KERNEL_LAUNCH();
}
} // namespace flashmla::dsa::hs64::v32_split::whole
namespace flashmla::dsa::hs64::v32_h128_w8 {
static __device__ const uint4 kZeroRow128W8[41] = {};
using Element = flashmla::dsa::hs64::v32_split::Element;
using View = flashmla::dsa::hs64::v32_split::View;
#if ACOMPUTE_VERSION >= 10500
using flashmla::dsa::hs64::v32_split::pack_pair;
using flashmla::dsa::hs64::head_split::bf16_mma;
using flashmla::dsa::hs64::head_split::matrix_base;
using flashmla::dsa::hs64::head_split::read_matrix;
using flashmla::dsa::hs64::head_split::read_paired_matrix;
using flashmla::dsa::hs64::Hs64BarrierScope;
using flashmla::dsa::hs64::hs64_scoped_barrier_sync;
using flashmla::dsa::hs64::hs64_warp_uniform;

__device__ __forceinline__ uint4 read_prob32_matrix(uint32_t address) {
    uint4 result{};
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ == 150)
    cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false>()(
        reinterpret_cast<int*>(&result), static_cast<int>(address), 1, 32, 1);
#endif
    return result;
}

struct PanelCoords {
    int off;
    int chunk_pair;
    int rope_off;

    __device__ __forceinline__ void init(int tid) {
        const int row = tid >> 4;
        const int lane16 = tid & 15;
        chunk_pair = lane16 >> 3;
        const int lane8 = lane16 & 7;
        off = (row / 16) * 256 + (lane8 / 4) * 128 + (row % 16) * 8 + (((lane8 & 3) * 2) ^ (row & 7));
        using Rope = cute::Layout<cute::Shape<cute::_8, cute::_32>>;
        rope_off = cute::Swizzle<3, 0, 3>{}(Rope{}(lane16 >> 1, row)) * 2 + (lane16 & 1);
    }
};

struct PanelRegs {
    uint4 reg[2];
    uint2 reg_rope;
    float2 sc_reg;

    __device__ __forceinline__ void ldg_scales(const uint8_t* row, int chunk_pair) {
        sc_reg = __ldg(reinterpret_cast<const float2*>(row + 512) + chunk_pair);
    }

    template <int Sub>
    __device__ __forceinline__ void ldg_fp8(const uint8_t* row, int chunk_pair, int lane8) {
        // Each pair holds two 128-byte chunks, with one 16-byte vector per lane.
        using Layout = cute::Layout<cute::Shape<cute::_8, cute::_2, cute::_2>>;
        reg[Sub] = __ldg(reinterpret_cast<const uint4*>(row) + Layout{}(lane8, cute::Int<Sub>{}, chunk_pair));
    }

    __device__ __forceinline__ void ldg_rope(const uint8_t* row, int lane16) {
        reg_rope = __ldg(reinterpret_cast<const uint2*>(row + 528) + lane16);
    }

    __device__ __forceinline__ void load(const uint8_t* row, int chunk_pair, int lane16) {
        ldg_scales(row, chunk_pair);
        ldg_fp8<0>(row, chunk_pair, lane16 & 7);
        ldg_fp8<1>(row, chunk_pair, lane16 & 7);
        ldg_rope(row, lane16);
    }

    __device__ __forceinline__ void unpack_sub(uint4* dst, const PanelCoords& c, int sub) const {
        const float sc = sub == 0 ? sc_reg.x : sc_reg.y;
        const uint4 a = reg[sub];
        const int j = c.chunk_pair * 2 + sub;
        const __ppu_bfloat162 scale2 = FLASH_MLA_FLOAT22BF162_RN(make_float2(sc, sc));
        dst[j * 512 + c.off] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(uint2{a.x, a.y}, scale2);
        dst[j * 512 + (c.off ^ 1)] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits_with_scale2(uint2{a.z, a.w}, scale2);
    }

    __device__ __forceinline__ void store_rope(uint2* rope_banks, const PanelCoords& c, int bank_parity) const {
        rope_banks[bank_parity * 512 + c.rope_off] = reg_rope;
    }
};

struct Storage {
    Element sQ[8 * 128 * 64];            // 131,072 B
    Element banks[3 * 32 * 512];         //  98,304 B
    Element rope[2 * 32 * 64];           //   8,192 B
    uint4 prob[2][512];                  //  16,384 B
    int ids[1536];                       //   6,144 B
    float reduction[2 * 128];            //   1,024 B
    float factors[128];                  //     512 B
    unsigned masks[64];                  //     256 B
    int last_tile[16];                   //      64 B
    alignas(16) unsigned char votes[16]; //      16 B
};

template <bool H96>
__device__ __forceinline__ void stage_h128_q_async(const Element* q_base, int64_t q_row_stride,
                                                   Element* sQ, Element* tmp_t8, int tid, int live_heads) {
    const int head = tid >> 2;
    const int sub4 = tid & 3;
    const int row_swz = (head & 7) << 3;
    // Keep the 64-head shared-memory stride used by QK. For H96, map 48
    // consecutive heads into each warpgroup and skip its last PV M tile.
    const int src_head = H96 ? head - 16 * (head >> 6) : head;
    const bool live = H96 ? (head & 63) < 48 : head < live_heads;
    const Element* src = q_base + int64_t(live ? src_head : 0) * q_row_stride;
#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = sub4 * 16 + c * 8;
            const int soff = tile * 128 * 64 + head * 64 + (col ^ row_swz);
            PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                *reinterpret_cast<const cute::uint128_t*>(src + tile * 64 + col),
                *reinterpret_cast<cute::uint128_t*>(sQ + soff), live);
        }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int col = sub4 * 16 + c * 8;
        const int soff = head * 64 + (col ^ row_swz);
        PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(src + 8 * 64 + col),
            *reinterpret_cast<cute::uint128_t*>(tmp_t8 + soff), live);
    }
    FLASH_MLA_PIPE_COMMIT();
}

__device__ __forceinline__ void split_exchange_inplace(float (&s0)[8], const float (&s1)[8],
                                                       float4* exchange, int tid, int side) {
    const float e0 = side ? s0[0] : s0[2];
    const float e1 = side ? s0[1] : s0[3];
    const float e2 = side ? s0[4] : s0[6];
    const float e3 = side ? s0[5] : s0[7];
    exchange[tid] = make_float4(e0, e1, e2, e3);
    s0[0] = side ? s0[2] : s0[0];
    s0[1] = side ? s0[3] : s0[1];
    s0[2] = side ? s0[6] : s0[4];
    s0[3] = side ? s0[7] : s0[5];
    exchange[tid + 512] = make_float4(side ? s1[0] : s1[2], side ? s1[1] : s1[3],
                                      side ? s1[4] : s1[6], side ? s1[5] : s1[7]);
    s0[4] = side ? s1[2] : s1[0];
    s0[5] = side ? s1[3] : s1[1];
    s0[6] = side ? s1[6] : s1[4];
    s0[7] = side ? s1[7] : s1[5];
}

__device__ __forceinline__ void merge_exchange(float (&vals)[8], const float4* exchange, int tid) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const float4 a = exchange[(tid ^ 128) + n * 512];
        vals[n * 4 + 0] += a.x;
        vals[n * 4 + 1] += a.y;
        vals[n * 4 + 2] += a.z;
        vals[n * 4 + 3] += a.w;
    }
}

__device__ __forceinline__ uint4 load_qk_key_nope(uint32_t kb_side, int j, int n) {
    const int c = j >> 2;
    const int r = (j & 3) << 1;
    return read_paired_matrix<false>(
        kb_side + 512u * uint32_t(c >> 1) + 128u * uint32_t(c & 1) + 256u * uint32_t(n) + uint32_t(r),
        64, 1);
}

__device__ __forceinline__ void qk_panel_2m2n_pure(uint32_t kb_side, uint32_t rb_side,
                                                   uint32_t qb_sQ0, const uint4 (&q_reg)[4],
                                                   float (&s00)[8], float (&s01)[8],
                                                   float (&s10)[8], float (&s11)[8]) {
    const uint32_t qb_sQ1 = qb_sQ0 + 128u;
    auto load_k = [&](int j, int n) -> uint4 {
        if (j < 16)
            return load_qk_key_nope(kb_side, j, n);
        const int r = (j & 1) << 1;
        return read_paired_matrix<false>(rb_side + 128u * uint32_t(n) + uint32_t(r), 64, 1);
    };
    auto load_q = [&](uint32_t qb, int j) -> uint4 {
        return read_matrix(qb + uint32_t(j >> 2) * 1024u + uint32_t(j & 3) * 2u);
    };

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s00[i] = 0.f; s01[i] = 0.f; s10[i] = 0.f; s11[i] = 0.f;
    }

    uint4 qc0 = load_q(qb_sQ0, 0);
    uint4 kc0 = load_k(0, 0);
    uint4 qc1 = load_q(qb_sQ1, 0);
    uint4 kc1 = load_k(0, 1);
    uint4 qn0{}, qn1{}, kn0{}, kn1{};

    cute::for_each(cute::make_seq<18>{}, [&](auto jc) {
        constexpr int j = decltype(jc)::value;

        if constexpr (j + 1 < 16)
            qn0 = load_q(qb_sQ0, j + 1);
        else if constexpr (j + 1 < 18)
            qn0 = q_reg[j + 1 - 16];
        bf16_mma(s00, qc0, kc0);

        if constexpr (j + 1 < 18)
            kn0 = load_k(j + 1, 0);
        bf16_mma(s01, qc0, kc1);

        if constexpr (j + 1 < 16)
            qn1 = load_q(qb_sQ1, j + 1);
        else if constexpr (j + 1 < 18)
            qn1 = q_reg[2 + (j + 1 - 16)];
        bf16_mma(s10, qc1, kc0);

        if constexpr (j + 1 < 18)
            kn1 = load_k(j + 1, 1);
        bf16_mma(s11, qc1, kc1);

        if constexpr (j + 1 < 18) {
            qc0 = qn0; qc1 = qn1; kc0 = kn0; kc1 = kn1;
        }
    });
}


template <typename Hook>
__device__ __forceinline__ void qk_panel_2m2n_hyb(uint32_t kb_side, uint32_t rb_side,
                                                  uint32_t qb_sQ0, const uint4 (&q_reg)[4],
                                                  float (&s00)[8], float (&s01)[8],
                                                  float (&s10)[8], float (&s11)[8],
                                                  Hook&& hook) {
    const uint32_t qb_sQ1 = qb_sQ0 + 128u;
    auto load_k = [&](int j, int n) -> uint4 {
        if (j < 16)
            return load_qk_key_nope(kb_side, j, n);
        const int r = (j & 1) << 1;
        return read_paired_matrix<false>(rb_side + 128u * uint32_t(n) + uint32_t(r), 64, 1);
    };
    auto load_q = [&](uint32_t qb, int j) -> uint4 {
        return read_matrix(qb + uint32_t(j >> 2) * 1024u + uint32_t(j & 3) * 2u);
    };

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s00[i] = 0.f; s01[i] = 0.f; s10[i] = 0.f; s11[i] = 0.f;
    }

    uint4 qc0 = load_q(qb_sQ0, 0);
    uint4 kc0 = load_k(0, 0);
    uint4 qc1 = load_q(qb_sQ1, 0);
    uint4 kc1 = load_k(0, 1);
    uint4 qn0{}, qn1{}, kn0{}, kn1{};

    cute::for_each(cute::make_seq<18>{}, [&](auto jc) {
        constexpr int j = decltype(jc)::value;

        if constexpr (j + 1 < 16)
            qn0 = load_q(qb_sQ0, j + 1);
        else if constexpr (j + 1 < 18)
            qn0 = q_reg[j + 1 - 16];
        bf16_mma(s00, qc0, kc0);

        if constexpr (j + 1 < 18)
            kn0 = load_k(j + 1, 0);
        bf16_mma(s01, qc0, kc1);

        if constexpr (j + 1 < 16)
            qn1 = load_q(qb_sQ1, j + 1);
        else if constexpr (j + 1 < 18)
            qn1 = q_reg[2 + (j + 1 - 16)];
        bf16_mma(s10, qc1, kc0);

        if constexpr (j + 1 < 18)
            kn1 = load_k(j + 1, 1);
        bf16_mma(s11, qc1, kc1);

        hook(cute::Int<j>{});

        if constexpr (j + 1 < 18) {
            qc0 = qn0; qc1 = qn1; kc0 = kn0; kc1 = kn1;
        }
    });
}

template <int kDepth>
__device__ __forceinline__ void preload_pv_values(uint32_t vb, uint4 (&values)[kDepth]) {
    cute::for_each(cute::make_seq<kDepth>{}, [&](auto i) {
        constexpr int t = decltype(i)::value;
        values[t] = read_paired_matrix<true>(
            vb + 256u * uint32_t(t / 4) + 2u * uint32_t(t & 3), 128, 64);
    });
}

template <int kDepth, int kTailMode, bool H96, typename Hook>
__device__ __forceinline__ void pv_panel_ovl(uint32_t vb, uint32_t nvb, uint32_t pb, uint32_t npb,
                                             float (&out)[4][4][8], uint4 (&values)[kDepth],
                                             uint4 (&pcur)[4], Hook&& hook) {
    static_assert(kDepth == 4);
    auto value = [&](uint32_t vbase, int t) {
        return read_paired_matrix<true>(vbase + 256u * uint32_t(t / 4) + 2u * uint32_t(t & 3), 128, 64);
    };

    uint4 p0 = pcur[0], p1 = pcur[1], p2 = pcur[2], p3 = pcur[3];
    cute::for_each(cute::make_seq<2>{}, [&](auto kc) {
        constexpr int k = decltype(kc)::value;
        uint4 np[4]{};
        cute::for_each(cute::make_seq<4>{}, [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            constexpr int t = 4 * k + j;
            bf16_mma(out[0][j], p0, values[j]);
            bf16_mma(out[1][j], p1, values[j]);
            bf16_mma(out[2][j], p2, values[j]);
            if constexpr (!H96) bf16_mma(out[3][j], p3, values[j]);
            if constexpr (k == 0) {
                values[j] = value(vb, t + 4);
                if constexpr (!H96 || j < 3) np[j] = read_prob32_matrix(pb + uint32_t(j) * 64u + 2u);
            } else if constexpr (kTailMode == 1) {
                values[j] = value(nvb, j);
                if constexpr (!H96 || j < 3) np[j] = read_prob32_matrix(npb + uint32_t(j) * 64u);
            }
            if constexpr (k == 0 && j == 1)
                hook(cute::Int<0>{});
            else if constexpr (k == 1 && j == 1)
                hook(cute::Int<1>{});
            else if constexpr (k == 1 && j == 3)
                hook(cute::Int<2>{});
        });
        if constexpr (k == 0) {
            p0 = np[0]; p1 = np[1]; p2 = np[2]; p3 = np[3];
        } else if constexpr (kTailMode == 1) {
            pcur[0] = np[0]; pcur[1] = np[1]; pcur[2] = np[2]; pcur[3] = np[3];
        }
    });
}

template <bool H96>
__device__ __forceinline__ void store_h128_plain_output(
    const Flash_fwd_params& p, int batch, int query, float (&acc)[4][4][8],
    const float (&normalizers)[8], int pv_warp, int lane, int wg) {
    auto* row = static_cast<cutlass::bfloat16_t*>(p.o_ptr) +
                int64_t(batch) * p.o_batch_stride + int64_t(query) * p.ngroups * p.o_row_stride;
    const int pv_base = (pv_warp >> 1) * 64 + (pv_warp & 1) * 4;
    const int lane_q = lane & 3;
    const int head_lane = lane >> 2;

#pragma unroll
    for (int g = 0; g < (H96 ? 6 : 8); ++g) {
        const int head = wg * (H96 ? 48 : 64) + g * 8 + head_lane;
        if (head >= p.ngroups) continue;
        auto* dst = reinterpret_cast<__ppu_bfloat162*>(row + int64_t(head) * p.o_row_stride);
        const float inv = normalizers[g];
#pragma unroll
        for (int off = 0; off < 2; ++off) {
            uint32_t q[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float* v = &acc[g >> 1][n][2 * (g & 1)];
                auto val = FLASH_MLA_FLOAT22BF162_RN({v[off * 4 + 0] * inv, v[off * 4 + 1] * inv});
                q[n] = *reinterpret_cast<const uint32_t*>(&val);
            }
            paired::transpose4_lane(q, lane);
            const int pair_off = pv_base + lane_q * 8 + off * 32;
            *reinterpret_cast<uint4*>(dst + pair_off) = make_uint4(q[0], q[1], q[2], q[3]);
        }
    }
}

__device__ __forceinline__ const uint8_t* kv_ptr_branchless(const View& p, int id) {
    const uintptr_t valid_addr =
        reinterpret_cast<uintptr_t>(p.k_ptr) + size_t(uint32_t(id)) * 656u;
    const uintptr_t zero_addr = reinterpret_cast<uintptr_t>(kZeroRow128W8);
    return reinterpret_cast<const uint8_t*>(id >= 0 ? valid_addr : zero_addr);
}

template <bool Split, bool Fused = false, bool H96 = false, bool Staggered = false>
__device__ __forceinline__ void run(const View& p, char* storage) {
    static_assert(!H96 || (!Split && !Fused));
    static_assert(!Staggered || (Split && !Fused));
    static_assert(sizeof(Storage) <= 256 * 1024);
    auto& plan = *reinterpret_cast<Storage*>(storage);
    const int tid = threadIdx.x;
    const int warp = hs64_warp_uniform(tid / 32);
    const int wg = warp >> 3, lane = tid & 31;
    const int side = (warp >> 2) & 1;
    const int n_group = (warp >> 1) & 1;
    const int m_pair = warp & 1;
    const int pv_warp = warp & 7;
    const int first_head_0 = wg * 64 + m_pair * 32;
    const int head_0 = first_head_0 + (lane >> 2) + side * 8;
    const int head_1 = head_0 + 16;
    // Dispatch all long partitions first and the shorter partitions last.
    // The API has flattened these packed queries to one query per batch.
    const int batch = Staggered ? blockIdx.x : blockIdx.z;
    const int query = Staggered ? 0 : blockIdx.x;

    const int* index = p.indices_ptr + int64_t(batch) * p.indices_batch_stride + int64_t(query) * p.indices_row_stride;
    int length = p.topk;
    if constexpr (Split) {
        // Distribute whole pairs of 32-key panels so every split starts on a tile boundary.
        const int blocks = p.topk >> 6;
        // Two 10-tile CTAs have an extra prologue relative to one 22-tile CTA.
        constexpr int pivot = 22;
        const int begin = Staggered ? (blockIdx.y ? pivot : 0) : (blockIdx.y * blocks) / gridDim.y;
        const int end = Staggered ? (blockIdx.y ? blocks : pivot) : ((blockIdx.y + 1) * blocks) / gridDim.y;
        index += 64 * begin;
        length = 64 * (end - begin);
    }
    const auto* q_base =
        static_cast<const Element*>(p.q_ptr) + int64_t(batch) * p.q_batch_stride + int64_t(query) * p.ngroups * p.q_row_stride;

    const uint32_t side_kb_off = uint32_t(side) * 1024u;
    const uint32_t side_rb_off = uint32_t(side) * 4u;
    const uint32_t pv_vb_off = uint32_t(pv_warp >> 1) * 512u + uint32_t(pv_warp & 1);
    const uint32_t rb_my = matrix_base(plan.rope + n_group * 32 * 64) + side_rb_off;
    const uint32_t pb_a = matrix_base(plan.prob[0]) + uint32_t(wg) * 256u;
    const uint32_t pb_b = matrix_base(plan.prob[1]) + uint32_t(wg) * 256u;
    uint2* rope_ptr = reinterpret_cast<uint2*>(plan.rope);
    const uint32_t qb_sQ0 = matrix_base(plan.sQ) + uint32_t(side) * 4096u + uint32_t(first_head_0) * 8u;
    const uint32_t qb_b8_0 = matrix_base(plan.banks) + uint32_t(first_head_0) * 8u + side_rb_off;

    PanelCoords pcoords;
    pcoords.init(tid);
    PanelRegs next_panel, other;

    float out[4][4][8]{};
    float maximum[2] = {-INFINITY, -INFINITY};
    float sum[2] = {0.f, 0.f};

    static_assert(flash::kV32MaxIndices == 4 * 512);
    // The long partition has 1,408 keys and fits the 1,536 staged slots.
    constexpr int rounds = Staggered ? 3 : (Split ? 2 : 4);
    int indices[rounds];
#pragma unroll
    for (int i = 0; i < rounds; ++i)
        indices[i] = (tid + 512 * i < length) ? __ldg(index + tid + 512 * i) : -1;

    if constexpr (Fused) {
        v32_split::load_fused_q<128>(p, batch, plan.sQ, tid, plan.banks);
        v32_split::load_fused_q<128>(p, batch, plan.sQ, tid + 512, plan.banks);
    } else {
        stage_h128_q_async<H96>(q_base, p.q_row_stride, plan.sQ, plan.banks, tid, p.ngroups);
    }
    // Fused V3.2 stores one padding row after each 64-row page.
    auto physical_row = [](int id) {
        return Fused ? id + int(uint32_t(id) >> 6) : id;
    };

    const uint32_t max_rows = uint32_t(p.num_blocks) * p.page_block_size;
    int last_tile = Split ? 0 : 1;
    int full_tiles = 0;
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        const int id = indices[i];
        const bool valid = uint32_t(id) < max_rows;
        const uint32_t word = __ballot_sync(0xffffffffu, valid);
        full_tiles += word == 0xffffffffu;
        if (!lane)
            plan.masks[(i * 512 + tid) / 32] = word;
        if (word)
            last_tile = (i * 512 + tid) / 32 + 1;
        if (i < 3)
            plan.ids[i * 512 + tid] = valid ? physical_row(id) : -1;
    }
    // Count full K32 tiles alongside the end of the live range. Only whole
    // K64 pairs beyond that range can be dropped without checking a mask.
    if (!lane)
        plan.last_tile[warp] = last_tile | (full_tiles << 8);

    const int lane16 = tid & 15;
    const int lane8 = tid & 7;
    {
        const int id0 = (tid >> 4) < length ? __ldg(index + (tid >> 4)) : -1;
        const int id1 = (32 + (tid >> 4)) < length ? __ldg(index + 32 + (tid >> 4)) : -1;
        const uint8_t* p0 = uint32_t(id0) < max_rows
                                ? static_cast<const uint8_t*>(p.k_ptr) + size_t(uint32_t(physical_row(id0))) * 656u
                                : reinterpret_cast<const uint8_t*>(kZeroRow128W8);
        const uint8_t* p1 = uint32_t(id1) < max_rows
                                ? static_cast<const uint8_t*>(p.k_ptr) + size_t(uint32_t(physical_row(id1))) * 656u
                                : reinterpret_cast<const uint8_t*>(kZeroRow128W8);
        next_panel.load(p0, pcoords.chunk_pair, lane16);
        other.load(p1, pcoords.chunk_pair, lane16);
    }

    FLASH_MLA_PIPE_WAIT_PRIOR(0);
    __ppu_barrier_sync(0, 512, 15u);

    const int lt_raw = lane < 16 ? plan.last_tile[lane] : 0;
    int live_t = lt_raw & 0xff;
    int full = lt_raw >> 8;
#pragma unroll
    for (int s = 8; s; s >>= 1) {
        live_t = max(live_t, __shfl_xor_sync(0xffffffffu, live_t, s));
        full += __shfl_xor_sync(0xffffffffu, full, s);
    }
    const int ntiles = (1 + __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, live_t, 0))) & ~1;
    const bool all_valid = (!Split || Staggered) &&
        __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, full, 0)) == ntiles;

    const int slot = ((batch * p.q_orig + query) * 2 + wg) * gridDim.y + blockIdx.y;
    auto* scratch = static_cast<float*>(p.oaccum_ptr);
    if (Split && ntiles == 0) {
        // The combine kernel consumes only these statistics for an empty split.
        const int h = tid & 255;
        if (h < 64) v32_split::store_peaks(scratch + 128 * slot, h, -INFINITY, 0.f);
        return;
    }

    uint4 q_reg[4];
    q_reg[0] = read_matrix(qb_b8_0);
    q_reg[1] = read_matrix(qb_b8_0 + 2u);
    q_reg[2] = read_matrix(qb_b8_0 + 128u);
    q_reg[3] = read_matrix(qb_b8_0 + 130u);

    __ppu_barrier_sync(0, 512, 15u);

    uint4* p0_ptr = reinterpret_cast<uint4*>(plan.banks);
    uint4* p1_ptr = p0_ptr + 2048;
    uint4* p2_ptr = p0_ptr + 4096;
    const uint32_t mb0 = matrix_base(plan.banks);
    const uint32_t mb1 = matrix_base(plan.banks + 32 * 512);
    const uint32_t mb2 = matrix_base(plan.banks + 2 * 32 * 512);

    if (ntiles > 0) {
        next_panel.store_rope(rope_ptr, pcoords, 0);
        other.store_rope(rope_ptr, pcoords, 1);
        next_panel.unpack_sub(p0_ptr, pcoords, 0);
        next_panel.unpack_sub(p0_ptr, pcoords, 1);
        other.unpack_sub(p1_ptr, pcoords, 0);
        other.unpack_sub(p1_ptr, pcoords, 1);
    }
    __ppu_barrier_sync(0, 512, 15u);

    // Pre-rotated branchless bank bases for 3-bank ring (ZERO % 3, ZERO runtime if!)
    // At step 0 (first=0): bank_a=0, bank_b=1, bank_c=2
    // After +2 mod 3:      bank_a=2, bank_b=0, bank_c=1
    // After +4 mod 3:      bank_a=1, bank_b=2, bank_c=0
    uint32_t vb_a = mb0 + pv_vb_off;
    uint32_t vb_b = mb1 + pv_vb_off;
    uint32_t vb_c = mb2 + pv_vb_off;
    uint32_t kb_cur = (n_group == 0 ? mb0 : mb1) + side_kb_off;
    uint32_t kb_n1  = (n_group == 0 ? mb2 : mb0) + side_kb_off;
    uint32_t kb_n2  = (n_group == 0 ? mb1 : mb2) + side_kb_off;
    uint4* ptr_a = p0_ptr;
    uint4* ptr_b = p1_ptr;
    uint4* ptr_c = p2_ptr;

    constexpr int kValueLead = 4;
#ifdef W8_PRELOAD_V
    constexpr bool kPreloadV = true;
#else
    // The three live PV tiles leave room to overlap V loads with the
    // softmax vote. Keep the existing schedule on other specializations.
    constexpr bool kPreloadV = H96;
#endif
    uint4 shared_frags[kValueLead];

    const int ex_bar = 4 + 4 * wg + 2 * n_group + m_pair;

    auto step_pair = [&](int first, auto has_next_tag, auto is_first_tag, auto all_valid_tag) {
        constexpr bool kHasNext = decltype(has_next_tag)::value;
        constexpr bool kIsFirst = decltype(is_first_tag)::value;
        constexpr bool kAllValid = decltype(all_valid_tag)::value;
        const int my_bank = first + n_group;
        float s00[8], s01[8], s10[8], s11[8];

        const uint32_t m_word = kAllValid ? 0xffffffffu : hs64_warp_uniform(plan.masks[my_bank]);
        // For a full tile, prefetch both panels before computing QK.
        if constexpr (kAllValid) {
            if constexpr (kHasNext) {
                const int b_idx = (first + 2 >= 48) ? (first + 2 - 48) : (first + 2);
                const int id0 = plan.ids[b_idx * 32 + (tid >> 4)];
                const int id1 = plan.ids[(b_idx + 1) * 32 + (tid >> 4)];
                const uint8_t* sp0 = kv_ptr_branchless(p, id0);
                const uint8_t* sp1 = kv_ptr_branchless(p, id1);
                next_panel.load(sp0, pcoords.chunk_pair, lane16);
                other.load(sp1, pcoords.chunk_pair, lane16);
            }
            qk_panel_2m2n_pure(kb_cur, rb_my, qb_sQ0, q_reg, s00, s01, s10, s11);
        } else {
            const uint8_t* sp0 = nullptr;
            const uint8_t* sp1 = nullptr;
            if constexpr (kHasNext) {
                const int b_idx = (first + 2 >= 48) ? (first + 2 - 48) : (first + 2);
                const int id0 = plan.ids[b_idx * 32 + (tid >> 4)];
                const int id1 = plan.ids[(b_idx + 1) * 32 + (tid >> 4)];
                sp0 = kv_ptr_branchless(p, id0);
                sp1 = kv_ptr_branchless(p, id1);
            }
            qk_panel_2m2n_hyb(kb_cur, rb_my, qb_sQ0, q_reg, s00, s01, s10, s11, [&](auto step) {
                if constexpr (kHasNext) {
                    constexpr int j = decltype(step)::value;
                    if constexpr (j == 0) next_panel.ldg_scales(sp0, pcoords.chunk_pair);
                    else if constexpr (j == 1) next_panel.ldg_fp8<0>(sp0, pcoords.chunk_pair, lane8);
                    else if constexpr (j == 2) next_panel.ldg_fp8<1>(sp0, pcoords.chunk_pair, lane8);
                    else if constexpr (j == 3) next_panel.ldg_rope(sp0, lane16);
                    else if constexpr (j == 4) other.ldg_scales(sp1, pcoords.chunk_pair);
                    else if constexpr (j == 5) other.ldg_fp8<0>(sp1, pcoords.chunk_pair, lane8);
                    else if constexpr (j == 6) other.ldg_fp8<1>(sp1, pcoords.chunk_pair, lane8);
                    else if constexpr (j == 7) other.ldg_rope(sp1, lane16);
                }
            });
        }

        // 0-stack 1-barrier 64t Exchange in disjoint WG halves of bank_c
        float4* bank_c_ex = reinterpret_cast<float4*>(ptr_c);
        split_exchange_inplace(s00, s01, bank_c_ex, tid, side);
        split_exchange_inplace(s10, s11, bank_c_ex + 1024, tid, side);
        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(ex_bar, 64);
        merge_exchange(s00, bank_c_ex, tid);
        merge_exchange(s10, bank_c_ex + 1024, tid);
        auto& vals_0 = s00;
        auto& vals_1 = s10;

        if constexpr (!kAllValid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                vals_0[i] = __fmul_rn(vals_0[i], p.scale_softmax_log2);
                vals_1[i] = __fmul_rn(vals_1[i], p.scale_softmax_log2);
            }
            // Each lane tests the same two bits in all four bytes of the tile mask.
            const uint32_t lane_mask = m_word >> (2 * (lane & 3));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (!(lane_mask & (1u << (8 * (i >> 1) + (i & 1))))) {
                    vals_0[i] = -INFINITY;
                    vals_1[i] = -INFINITY;
                }
            }
        }

        // Round the scaled logit to FP32 before subtracting the row maximum.
        auto scaled = [&](float score) {
            if constexpr (kAllValid)
                return __fmul_rn(score, p.scale_softmax_log2);
            return score;
        };
        auto pack_two = [&](float c0, float c1, float& out0, float& out1) {
            float p0[4], p1[4];
            auto* dst_prob = reinterpret_cast<unsigned*>(plan.prob[n_group]);
            const int swz0 = ((head_0 >> 1) & 3) * 8;
            const int base0 = head_0 * 16;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int k = 2 * (lane & 3) + j * 8;
                const int off = base0 + ((k ^ swz0) >> 1);
                const float e00 = exp2f(scaled(vals_0[2 * j]) - c0);
                const float e01 = exp2f(scaled(vals_0[2 * j + 1]) - c0);
                const float e10 = exp2f(scaled(vals_1[2 * j]) - c1);
                const float e11 = exp2f(scaled(vals_1[2 * j + 1]) - c1);
                p0[j] = e00 + e01;
                p1[j] = e10 + e11;
                dst_prob[off] = pack_pair(e00, e01);
                dst_prob[off + 256] = pack_pair(e10, e11);
            }
            out0 = (p0[0] + p0[1]) + (p0[2] + p0[3]);
            out1 = (p1[0] + p1[1]) + (p1[2] + p1[3]);
        };

        float cur0 = 0.f, cur1 = 0.f;
        bool redo = kIsFirst;
        uint4 pcur[4]{};
        if constexpr (!kIsFirst) {
            pack_two(maximum[0] == -INFINITY ? 0.f : maximum[0],
                     maximum[1] == -INFINITY ? 0.f : maximum[1], cur0, cur1);
            const int ex_i = int(maximum[0] == -INFINITY) | int(!(cur0 <= 1.f)) |
                             int(maximum[1] == -INFINITY) | int(!(cur1 <= 1.f));
            const bool exceed = __any_sync(0xffffffffu, ex_i);
            if (!lane)
                plan.votes[warp] = exceed;
            if constexpr (kPreloadV)
                preload_pv_values<kValueLead>(vb_a, shared_frags);
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            uint2 vote;
            cutlass::arch::shared_load<8>(&vote, cute::cast_smem_ptr_to_uint(plan.votes + wg * 8));
            redo = hs64_warp_uniform(vote.x | vote.y) != 0;
        }
        if (__builtin_expect(redo, false)) {
            float rm0 = -INFINITY, rm1 = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                rm0 = fmaxf(rm0, vals_0[j]);
                rm1 = fmaxf(rm1, vals_1[j]);
            }
            rm0 = scaled(rm0);
            rm1 = scaled(rm1);
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (!(lane & 3)) {
                plan.reduction[n_group * 128 + head_0] = rm0;
                plan.reduction[n_group * 128 + head_1] = rm1;
            }
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            rm0 = fmaxf(rm0, plan.reduction[(1 - n_group) * 128 + head_0]);
            rm1 = fmaxf(rm1, plan.reduction[(1 - n_group) * 128 + head_1]);

            const float up0 = rm0 > maximum[0] ? rm0 + 6.f : maximum[0];
            const float up1 = rm1 > maximum[1] ? rm1 + 6.f : maximum[1];
            const float a0 = maximum[0] == -INFINITY ? 0.f : exp2f(maximum[0] - up0);
            const float a1 = maximum[1] == -INFINITY ? 0.f : exp2f(maximum[1] - up1);
            maximum[0] = up0;
            maximum[1] = up1;
            pack_two(up0 == -INFINITY ? 0.f : up0, up1 == -INFINITY ? 0.f : up1, cur0, cur1);
            sum[0] *= a0;
            sum[1] *= a1;
            if (n_group == 0 && !(lane & 3)) {
                plan.factors[head_0] = a0;
                plan.factors[head_1] = a1;
            }
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            if constexpr (!kIsFirst) {
                float scale[8];
                bool changed = false;
#pragma unroll
                for (int g = 0; g < (H96 ? 6 : 8); ++g) {
                    scale[g] = plan.factors[64 * wg + 8 * g + lane / 4];
                    changed |= scale[g] != 1.f;
                }
                if (__ballot_sync(0xffffffffu, changed)) {
#pragma unroll
                    for (int r = 0; r < (H96 ? 3 : 4); ++r)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                out[r][j][i] *= scale[r * 2 + ((i >> 1) & 1)];
                }
            }
        }
        sum[0] += cur0;
        sum[1] += cur1;

        if constexpr (kIsFirst || !kPreloadV)
            preload_pv_values<kValueLead>(vb_a, shared_frags);
#pragma unroll
        for (int r = 0; r < (H96 ? 3 : 4); ++r)
            pcur[r] = read_prob32_matrix(pb_a + uint32_t(r) * 64u);

        pv_panel_ovl<kValueLead, 1, H96>(vb_a, vb_b, pb_a, pb_b, out, shared_frags, pcur, [&](auto chunk) {
            constexpr int c = decltype(chunk)::value;
            if constexpr (kHasNext) {
                if constexpr (c == 0) {
                    next_panel.unpack_sub(ptr_c, pcoords, 0);
                } else if constexpr (c == 1) {
                    next_panel.unpack_sub(ptr_c, pcoords, 1);
                }
            } else if constexpr (c == 0) {
                sum[0] += __shfl_xor_sync(0xffffffffu, sum[0], 1);
                sum[0] += __shfl_xor_sync(0xffffffffu, sum[0], 2);
                sum[1] += __shfl_xor_sync(0xffffffffu, sum[1], 1);
                sum[1] += __shfl_xor_sync(0xffffffffu, sum[1], 2);
                if (!(lane & 3)) {
                    plan.reduction[n_group * 128 + head_0] = sum[0];
                    plan.reduction[n_group * 128 + head_1] = sum[1];
                }
            }
        });
        if constexpr (kHasNext) {
            hs64_scoped_barrier_sync<Hs64BarrierScope::Rendezvous>(1, 512);
        } else {
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
        }

        pv_panel_ovl<kValueLead, 0, H96>(vb_b, 0u, pb_b, 0u, out, shared_frags, pcur, [&](auto chunk) {
            constexpr int c = decltype(chunk)::value;
            if constexpr (kHasNext) {
                if constexpr (c == 0) {
                    other.unpack_sub(ptr_a, pcoords, 0);
                } else if constexpr (c == 1) {
                    other.unpack_sub(ptr_a, pcoords, 1);
                } else if constexpr (c == 2) {
                    next_panel.store_rope(rope_ptr, pcoords, 0);
                    other.store_rope(rope_ptr, pcoords, 1);
                }
            } else if constexpr (c == 0 && !Split) {
                if (n_group == 0 && !(lane & 3)) {
                    const float t0 = sum[0] + plan.reduction[128 + head_0];
                    const float lse0 = t0 > 0.f ? logf(t0) + maximum[0] * float(M_LN2) : INFINITY;
                    if (H96 ? (head_0 & 63) < 48 : head_0 < p.ngroups)
                        static_cast<float*>(p.softmax_lse_ptr)[int64_t(batch) * p.seqlen_q + p.ngroups * query + head_0 - (H96 ? wg * 16 : 0)] = lse0;
                    plan.factors[head_0] = t0 > 0.f ? 1.f / t0 : 0.f;

                    const float t1 = sum[1] + plan.reduction[128 + head_1];
                    const float lse1 = t1 > 0.f ? logf(t1) + maximum[1] * float(M_LN2) : INFINITY;
                    if (H96 ? (head_1 & 63) < 48 : head_1 < p.ngroups)
                        static_cast<float*>(p.softmax_lse_ptr)[int64_t(batch) * p.seqlen_q + p.ngroups * query + head_1 - (H96 ? wg * 16 : 0)] = lse1;
                    plan.factors[head_1] = t1 > 0.f ? 1.f / t1 : 0.f;
                }
            }
        });
        if constexpr (kHasNext) {
            if constexpr (!Split && !kIsFirst) {
                if (__builtin_expect(first == 44, false)) {
                    const int id = (1536 + tid < p.topk) ? __ldg(index + 1536 + tid) : -1;
                    plan.ids[tid] = (uint32_t(id) < max_rows) ? physical_row(id) : -1;
                }
            }
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, 512);
            // Branchless cyclic +2 mod 3 bank rotation: (a, b, c) -> (c, a, b)!
            {
                const uint32_t tv = vb_b; vb_b = vb_a; vb_a = vb_c; vb_c = tv;
                const uint32_t tk = kb_cur; kb_cur = kb_n1; kb_n1 = kb_n2; kb_n2 = tk;
                uint4* tp = ptr_b; ptr_b = ptr_a; ptr_a = ptr_c; ptr_c = tp;
            }
        }
    };

    if (ntiles >= 4) {
        if (__builtin_expect(all_valid, true)) {
            step_pair(0, std::true_type{}, std::true_type{}, std::true_type{});
#pragma unroll 1
            for (int first = 2; first + 2 < ntiles; first += 2) {
                step_pair(first, std::true_type{}, std::false_type{}, std::true_type{});
            }
            step_pair(ntiles - 2, std::false_type{}, std::false_type{}, std::true_type{});
        } else {
            step_pair(0, std::true_type{}, std::true_type{}, std::false_type{});
#pragma unroll 1
            for (int first = 2; first + 2 < ntiles; first += 2) {
                step_pair(first, std::true_type{}, std::false_type{}, std::false_type{});
            }
            step_pair(ntiles - 2, std::false_type{}, std::false_type{}, std::false_type{});
        }
    } else if (ntiles > 0) {
        step_pair(0, std::false_type{}, std::true_type{}, std::false_type{});
    }

    if constexpr (Split) {
        // One warpgroup owns one H64 slot in the existing split-K layout.
        const int parts = gridDim.y;
        if (n_group == 0 && !(lane & 3)) {
            auto* peaks = scratch + 128 * slot;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int h = head_0 + 16 * i;
                const float den = sum[i] + plan.reduction[128 + h];
                v32_split::store_peaks(peaks, h & 63, maximum[i], den);
            }
        }
        auto* partial = reinterpret_cast<float4*>(scratch + 256 * parts * p.b * p.q_orig);
        v32_split::store_partial(partial + 8192 * slot + (tid & 255), out);
        return;
    }

    hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
    float normalizers[8];
#pragma unroll
    for (int g = 0; g < (H96 ? 6 : 8); ++g)
        normalizers[g] = plan.factors[64 * wg + 8 * g + lane / 4];
    if constexpr (Fused) {
        // Each warpgroup owns eight WV groups. Reuse the four-group FP8
        // store twice, keeping its per-warpgroup barriers and peaks disjoint.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int64_t group = int64_t(batch) * 16 + (wg + i) * 4;
            View dst{};
            dst.out_fp8 = p.out_fp8 + group * 4096;
            dst.out_sf = p.out_sf + group;
            dst.stride_out_sf_group = 1;
            auto& tile = *reinterpret_cast<float (*)[2][4][8]>(out + i * 2);
            auto& scale = *reinterpret_cast<float (*)[4]>(normalizers + 4 * i);
            v32_split::wi::FusedHs64V32SwaK128Traits::store_fused_output<v32_split::whole::Output>(
                dst, 0, nullptr, tile, scale, plan.reduction + (wg + i) * 32, pv_warp, lane, wg);
        }
    } else {
        store_h128_plain_output<H96>(p, batch, query, out, normalizers, pv_warp, lane, wg);
    }
}
#endif

template <bool Split, bool Fused = false, bool H96 = false, bool Staggered = false>
__global__ void __launch_bounds__(512, 1, 1) v32_h128_head_split_long_w8_kernel(__grid_constant__ const View p) {
#if ACOMPUTE_VERSION >= 10500
    extern __shared__ char buffer[];
    run<Split, Fused, H96, Staggered>(p, buffer);
#endif
}

template <bool Split, bool Fused = false, bool H96 = false, bool Staggered = false>
void launch(const View& p, hggcStream_t stream, int parts) {
    auto kernel = &v32_h128_head_split_long_w8_kernel<Split, Fused, H96, Staggered>;
    constexpr size_t bytes = 256 * 1024;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const dim3 grid = Staggered ? dim3(p.b, parts, 1) : dim3(p.q_orig, parts, p.b);
    kernel<<<grid, 512, bytes, stream>>>(p);
    CHECK_CUDA_KERNEL_LAUNCH();
}
} // namespace flashmla::dsa::hs64::v32_h128_w8

namespace flashmla::dsa::hs64 {
inline void v32_split::launch_h128_split(const View& p, hggcStream_t stream, int parts) {
    if (p.ngroups == 96 && p.q_orig == 1 && p.topk == 2048 && parts == 2 &&
        v32_staggered_tail(p.b))
        v32_h128_w8::launch<true, false, false, true>(p, stream, parts);
    else
        v32_h128_w8::launch<true>(p, stream, parts);
}

void run_v32_head_split_long(const Flash_fwd_params& p, hggcStream_t stream) {
    v32_split::View view{};
    static_cast<Flash_fwd_params&>(view) = p;
    const int64_t queries = int64_t(p.b) * p.q_orig;
    if (p.ngroups > 64 && (flashmla::dsa::v32_h128_native_long(queries) ||
                            (p.ngroups == 96 && queries == 39))) {
        if (p.ngroups == 96)
            v32_h128_w8::launch<false, false, true>(view, stream, 1);
        else
            v32_h128_w8::launch<false>(view, stream, 1);
        return;
    }
    v32_split::whole::launch(view, stream);
}
} // namespace flashmla::dsa::hs64
namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {
void run_v32_head_split_long(const Params& p, float* scratch) {
    auto view = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
    view.d = view.q_row_stride = p.d_qk;
    view.k_row_stride = p.cache_bytes;
    view.seqlen_q = view.h_q = view.ngroups = p.h_q;
    // Use two H64 CTAs per H128 query to fill a partial wave. Once the grid
    // is wide enough, short caches benefit more from sharing KV across heads.
    const bool paired = p.h_q == 128 && !scratch && p.topk == 2048 &&
        !flashmla::dsa::v32_h128_native_long(p.s_q) && (p.s_q < 20 || p.s_kv >= p.s_q * 512) &&
        flashmla::dsa::sparse_decode_hs64_v41_cache_range_supported(
            p.num_blocks, p.page_block_size, 656, 16, p.stride_kv_s_kv);
    if (p.h_q == 64 || paired) {
        flashmla::dsa::hs64::v32_split::whole::launch(view, p.stream);
    } else if (scratch) {
        const int parts = flashmla::dsa::v32_head_split_parts(p.s_q);
        view.oaccum_ptr = scratch;
        flashmla::dsa::hs64::v32_h128_w8::launch<true, true>(view, p.stream, parts);
        flashmla::dsa::hs64::v32_split::v32_h64_head_split_combine<true, true>
            <<<dim3(1, 16, p.s_q), 256, 0, p.stream>>>(view, parts);
        CHECK_CUDA_KERNEL_LAUNCH();
    } else {
        flashmla::dsa::hs64::v32_h128_w8::launch<false, true>(view, p.stream, 1);
    }
}
} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
