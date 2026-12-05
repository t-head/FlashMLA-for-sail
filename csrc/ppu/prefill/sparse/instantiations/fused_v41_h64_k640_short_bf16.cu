#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH64EarlyFirstBShortPrefillTraits
    : FusedH64ResidentHeadGuardedPPrimePvABSixSlotsPrefillTraits {};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_k640_persistent(const Params& p);

void run_fused_norm_rope_attn_rope_cast_prefill_h64_k640(const Params& p) {
    TORCH_CHECK(p.wv_group_size == 8 && p.n_wv_group == 8);
    if (p.s_q > 39) {
        run_fused_norm_rope_attn_rope_cast_prefill_h64_k640_persistent(p);
        return;
    }
    launch_fused_h64_fixed_prefill<FusedH64EarlyFirstBShortPrefillTraits>(p, std::min(p.s_q, 39));
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
