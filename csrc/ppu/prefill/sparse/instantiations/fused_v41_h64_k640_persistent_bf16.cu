#include "prefill/sparse/fused_v41_prefill_small.cuh"

namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {

struct FusedH64EarlyFirstBPersistentPrefillTraits
    : FusedH64PersistentHeadPackedRangeStreamEpiloguePrefillTraits {};

void run_fused_norm_rope_attn_rope_cast_prefill_h64_k640_persistent(const Params& p) {
    launch_fused_h64_fixed_prefill<FusedH64EarlyFirstBPersistentPrefillTraits>(p, std::min(p.s_q, 39));
}

} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
