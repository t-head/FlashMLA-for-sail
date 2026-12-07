#include "prefill/sparse/sparse_prefill_wipc.cuh"
#include "../sparse_prefill.h"

template void run_flash_sparse_prefill_fwd_wg<cutlass::bfloat16_t, 89, 576>(SparsePrefillParams &params);
template void run_flash_sparse_prefill_fwd_wg<cutlass::bfloat16_t, 89, 512>(SparsePrefillParams &params);

namespace flashmla::sparse_prefill::wipc {

template<int HEAD_DIM, int H_Q_STATIC, bool KV_I64 = false>
__global__ void __launch_bounds__(512, 1, 1)
flash_sparse_prefill_fwd_kernel(__grid_constant__ const WipcParams params) {
#if ACOMPUTE_VERSION >= 10500
    wipc_prefill_body<HEAD_DIM, false, false, OutputFormat::BF16, false, H_Q_STATIC, KV_I64>(params);
#endif
}

template<int HEAD_DIM, int H_Q_STATIC, bool KV_I64 = false>
void launch_wipc_sparse(const SparsePrefillParams& params) {
    using Plan = WipcSmemPlan<HEAD_DIM, false, false, false, H_Q_STATIC>;
    constexpr size_t bytes = sizeof(Plan);
    auto kernel = &flash_sparse_prefill_fwd_kernel<HEAD_DIM, H_Q_STATIC, KV_I64>;
    const int device = get_current_device();
    configure_wipc_smem_once<HEAD_DIM, false, false, OutputFormat::BF16, false, H_Q_STATIC, KV_I64>(
        kernel, bytes, device);
    const int num_h_tiles = (H_Q_STATIC > 0) ? (H_Q_STATIC / 64) : (params.h_q / 64);
    const int grid_q = int(std::min<int64_t>(int64_t(params.s_q) * num_h_tiles, get_num_sm(device)));
    kernel<<<dim3(grid_q, 1, 1), 512, bytes, params.stream>>>(make_wipc_sparse_params(params));
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<int HEAD_DIM>
bool try_run_flash_sparse_prefill_fwd_wipc(SparsePrefillParams &params) {
    if (params.s_q == 0) return true;
    if (!can_launch_wipc_sparse<HEAD_DIM>(params)) return false;
    const bool kv_i64 = wipc_kv_needs_i64<HEAD_DIM>(params.s_kv, params.stride_kv_s_kv);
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
