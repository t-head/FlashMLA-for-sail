#include "prefill/sparse/sparse_prefill_wipc.cuh"
#include "../sparse_prefill.h"

template void run_flash_sparse_prefill_fwd_wg<cutlass::bfloat16_t, 89, 576>(SparsePrefillParams &params);
template void run_flash_sparse_prefill_fwd_wg<cutlass::bfloat16_t, 89, 512>(SparsePrefillParams &params);

namespace flashmla::sparse_prefill::wipc {

template<int Heads>
void launch_d512_wipc(int grid, int device, hggcStream_t stream, const WipcParams& wp, bool kv_i64) {
    using Plan = WipcSmemPlan<512, true, false, true, Heads>;
    static_assert(sizeof(Plan) >= sizeof(WipcSmemPlan<512, false, false, false, Heads>));
    static_assert(sizeof(Plan) >= sizeof(WipcSmemPlan<512, true, false, false, Heads>));
    // D512 V4 uses unsigned byte offsets. Keep the existing dispatch for
    // BF16 SWA, where the wide kernel is faster for the first two KV tiles.
    constexpr uint64_t kMaxRowStart = (uint64_t{1} << 32) - 512 * sizeof(InputT);
    const bool short_bf16 = wp.token_positions == nullptr && wp.topk <= 128;
    if (kv_i64 && !short_bf16 && wp.s_kv > 1 && wp.stride_kv_bytes > 0 &&
        uint64_t(wp.stride_kv_bytes) <= kMaxRowStart / uint64_t(wp.s_kv - 1)) {
        kv_i64 = false;
    }
    if constexpr (Heads == 64) {
        if (wp.token_positions != nullptr && wp.per_token_scale &&
            wp.s_q >= 64 && wp.topk > 128) {
            if (kv_i64) {
                launch_wipc_kernel<&flash_sparse_prefill_v4_fp8_ptpc_kernel<64, true>>(
                    grid, 512, sizeof(Plan), device, stream, wp);
            } else {
                launch_wipc_kernel<&flash_sparse_prefill_v4_fp8_ptpc_kernel<64, false>>(
                    grid, 512, sizeof(Plan), device, stream, wp);
            }
            return;
        }
    }
    if (kv_i64) {
        launch_wipc_kernel<&flash_sparse_prefill_fwd_kernel<512, Heads, true>>(
            grid, 512, sizeof(Plan), device, stream, wp);
    } else {
        launch_wipc_kernel<&flash_sparse_prefill_fwd_kernel<512, Heads, false>>(
            grid, 512, sizeof(Plan), device, stream, wp);
    }
}

template void launch_d512_wipc<64>(int, int, hggcStream_t, const WipcParams&, bool);
template void launch_d512_wipc<128>(int, int, hggcStream_t, const WipcParams&, bool);

template<int HEAD_DIM, int H_Q_STATIC, bool KV_I64 = false>
void launch_wipc_sparse(const SparsePrefillParams& params) {
    constexpr int scheduled_heads = (H_Q_STATIC + 63) / 64 * 64;
    using Plan = WipcSmemPlan<HEAD_DIM, false, false, false, scheduled_heads>;
    const int device = get_current_device();
    const int num_h_tiles = (H_Q_STATIC > 0) ? (scheduled_heads / 64) : (params.h_q / 64);
    const int grid_q = int(std::min<int64_t>(int64_t(params.s_q) * num_h_tiles, get_num_sm(device)));
    if constexpr (HEAD_DIM == 512 && (H_Q_STATIC == 64 || H_Q_STATIC == 128)) {
        launch_d512_wipc<H_Q_STATIC>(grid_q, device, params.stream, make_wipc_sparse_params(params), KV_I64);
    } else {
        launch_wipc_kernel<&flash_sparse_prefill_fwd_kernel<HEAD_DIM, H_Q_STATIC, KV_I64>>(
            grid_q, 512, sizeof(Plan), device, params.stream, make_wipc_sparse_params(params));
    }
}

template<int HEAD_DIM>
bool try_run_flash_sparse_prefill_fwd_wipc(SparsePrefillParams &params) {
    if (params.s_q == 0) return true;
    if (!can_launch_wipc_sparse<HEAD_DIM>(params)) return false;
    const bool kv_i64 = wipc_kv_needs_i64<HEAD_DIM>(params.s_kv, params.stride_kv_s_kv);
    if constexpr (HEAD_DIM == 576) {
        if (is_v32_partial_head_count(params.h_q)) {
            if (kv_i64) return false;
            switch (params.h_q) {
                // Both counts fit the same 16-row PV tile.
                case  6:
                case 12: launch_wipc_sparse<576, 12>(params); break;
                case 16: launch_wipc_sparse<576, 16>(params); break;
                case 24: launch_wipc_sparse<576, 24>(params); break;
                case 32: launch_wipc_sparse<576, 32>(params); break;
                case 48: launch_wipc_sparse<576, 48>(params); break;
                case 96: launch_wipc_sparse<576, 96>(params); break;
                default: return false;
            }
            return true;
        }
    }
    if (kv_i64) {
        if (params.h_q == 64)       launch_wipc_sparse<HEAD_DIM, 64, true>(params);
        else if (params.h_q == 128) launch_wipc_sparse<HEAD_DIM, 128, true>(params);
        else                        launch_wipc_sparse<HEAD_DIM, 0, true>(params);
    } else {
        if (params.h_q == 64)       launch_wipc_sparse<HEAD_DIM, 64, false>(params);
        else if (params.h_q == 128) launch_wipc_sparse<HEAD_DIM, 128, false>(params);
        else                        launch_wipc_sparse<HEAD_DIM, 0, false>(params);
    }
    return true;
}

template bool try_run_flash_sparse_prefill_fwd_wipc<512>(SparsePrefillParams &params);
template bool try_run_flash_sparse_prefill_fwd_wipc<576>(SparsePrefillParams &params);

} // namespace flashmla::sparse_prefill::wipc
