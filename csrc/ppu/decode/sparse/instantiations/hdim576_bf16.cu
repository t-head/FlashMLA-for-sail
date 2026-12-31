#include "decode/sparse/splitkv_mla.cuh"

void run_v32_compact_h64(Flash_fwd_params &params, hggcStream_t stream) {
    using Traits = Flash_fwd_kernel_traits<576, 64, 64, 16, true, false, cutlass::bfloat16_t,
                                          512, 1, false, 4, 2, 64, 2, 16, true>;
    run_flash_sparse_decode_fwd<Traits, true, false, false, 64, true>(params, stream, true);
}

template void run_sparse_decode_fwd_dispatch<cutlass::bfloat16_t, false, 576, 512>(Flash_fwd_params &params, hggcStream_t stream);
template void run_sparse_decode_fwd_dispatch<cutlass::bfloat16_t, true, 576, 512>(Flash_fwd_params &params, hggcStream_t stream);
