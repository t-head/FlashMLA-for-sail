#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH32N64SplitDH16GuardedFusedPrefillTraits : FusedH32N64SplitDNarrowOffsetPrefillTraits {
    static constexpr bool kSeparateQkPv = false;
    static constexpr bool kSplitPvHeads = true;
    static constexpr bool kGuardedPv = true;
};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_k640_small(const Params& p) {
    using T = FusedH32N64SplitDH16GuardedFusedPrefillTraits;
    // Each of the four CTAs writes 16 of the query's 64 output heads.
    launch_fused_h64_fixed_prefill<T>(p, 4 * p.s_q);
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
