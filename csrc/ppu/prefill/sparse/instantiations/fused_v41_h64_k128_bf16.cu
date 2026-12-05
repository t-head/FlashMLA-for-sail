#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH64ResidentHeadK128PrefillTraits : FusedH64ResidentHeadPrefillTraits {
    static constexpr int kPairedTopK = 128;
    static constexpr int kPersistentCtas = 39;
#if defined(USE_PPU) && defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150 && ACOMPUTE_VERSION >= 10500
    template<typename Operand>
    static __forceinline__ __device__ void rotate_splitd_q_operand(
        Operand& operand, const float* rope, int pair) {
        using Element = cutlass::bfloat16_t;
        using Atom = PPU0015_16x16x16_F32BF16BF16F32_TN;
        using ALayout = typename MMA_Traits<Atom>::ALayout;
        using ExpectedLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2, _2>>,
            Stride<Stride<_32, _1>, Stride<_16, _8, _128>>>;
        static_assert(std::is_same_v<ALayout, ExpectedLayout>);
        // The pinned CUTE traits use half_t register storage for
        // this BF16 instruction. Reinterpret the same 16-bit slots.
        auto bf16_operand = cute::recast<Element>(operand);
        CUTE_STATIC_ASSERT_V(size(bf16_operand) == _8{});
        const float cosine = rope[pair];
        const float sine = rope[32 + pair];
        // The second D8 is in words 2 and 3, one adjacent RoPE pair
        // at each of the two M rows carried by this lane.
        for_each(make_seq<2>{}, [&](auto row) {
            constexpr int v = 4 + 2 * decltype(row)::value;
            const float2 rotated = small_prefill::apply_rope(
                float2{float(bf16_operand(Int<v>{})), float(bf16_operand(Int<v + 1>{}))}, cosine, sine);
            auto words = cute::recast<uint32_t>(operand);
            uint32_t packed;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;"
                : "=r"(packed) : "f"(rotated.x), "f"(rotated.y));
            words(Int<v / 2>{}) = packed;
        });
    }
#endif
    static constexpr size_t kSlotMaskOffset = kSlotCacheOffset + kPairedTopK * sizeof(int32_t);
    static constexpr size_t kSmallSmemBytes = kSlotMaskOffset + kPairedTopK / 32 * sizeof(uint32_t);
    static_assert(kSmallSmemBytes <= 256 * 1024);
};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_k128(const Params& p) {
    using T = FusedH64ResidentHeadK128PrefillTraits;
    launch_fused_h64_fixed_prefill<T>(p, T::kPersistentCtas);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
