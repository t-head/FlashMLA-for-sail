#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdio>
#include <cstdlib>

#include "decode/dense/wipc_m64n64_kernel.cuh"
#include "decode/dense/splitkv_mla.h"

template void run_flash_splitkv_mla_kernel<cutlass::bfloat16_t, 80>(Flash_fwd_mla_params &params, hggcStream_t stream);

void run_flash_splitkv_wipc_m64n64_bf16(Flash_fwd_params &params, hggcStream_t stream) {
    using namespace flashmla::dense::wipc;
    constexpr size_t smem = sizeof(WipcAiuSmem);
    constexpr int single_pv_lead = 36, multi_pv_lead = 8;
    const dim3 grid(cute::ceil_div(params.seqlen_q, M), params.h, params.num_sm_parts);
    const bool single_m_tile = params.seqlen_q <= M;
    const int pv_lead = single_m_tile ? single_pv_lead : multi_pv_lead;
    const auto kernel = single_m_tile ? flash_fwd_splitkv_mla_kernel_wipc_m64n64<4, true, single_pv_lead, false, true, 6, false>
                                      : flash_fwd_splitkv_mla_kernel_wipc_m64n64<4, true, multi_pv_lead, true, true, 10, true>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (const char *log = std::getenv("show_log"); log && std::atoi(log) > 0) {
        hggcFuncAttributes attr{};
        int ctas = 0;
        C10_CUDA_CHECK(hggcFuncGetAttributes(&attr, kernel));
        C10_CUDA_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, Threads, smem));
        std::printf("[WIPC-AIU] PV_LEAD=%d blockM=%d blockN=%d threads=%d SMEM=%zu VRegs=%d stack=%zu CTAs/SM=%d grid=%ux%ux%u\n",
                    pv_lead, M, N, Threads, smem, attr.numRegs, size_t(attr.localSizeBytes),
                    ctas, grid.x, grid.y, grid.z);
    }
    kernel<<<grid, Threads, smem, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (params.oaccum_ptr) {
        run_flash_mla_combine_kernel<Bf16>(params, stream, /*lse_in_log2=*/true);
    }
}
