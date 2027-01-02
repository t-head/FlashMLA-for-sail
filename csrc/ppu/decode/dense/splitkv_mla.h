/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
#pragma once

#include <c10/cuda/CUDAException.h>
#include "kerutils/common/static_switch.h"
#include "params.h"
#include "kerutils/host/host.h"
#include "api/common.h"
#include "kerutils/device/block_info.h"
#include "kernel_traits.h"
#include "utils.h"
#include "kerutils/device/ppu/softmax.cuh"
#include "kerutils/device/ppu/mask.cuh"
#include "ppuxx/decode/combine/combine.h"

#ifdef __HGGCCC__
#include <hggc_ad.h>
#endif

template<typename InputT, int Arch>
void run_flash_splitkv_mla_kernel(Flash_fwd_mla_params &params, hggcStream_t stream);

// The WI kernels are explicitly instantiated in splitkv_mla_{bf16,fp16}.cu.
extern template void run_flash_splitkv_mla_kernel<cutlass::bfloat16_t, 80>(Flash_fwd_mla_params &, hggcStream_t);
#ifndef FLASH_MLA_DISABLE_FP16
extern template void run_flash_splitkv_mla_kernel<cutlass::half_t, 80>(Flash_fwd_mla_params &, hggcStream_t);
extern template void run_flash_splitkv_mla_kernel<cutlass::half_t, 89>(Flash_fwd_mla_params &, hggcStream_t);
#endif

void run_flash_splitkv_wipc_m64n64_bf16(Flash_fwd_params &params, hggcStream_t stream);

template<typename Kernel_traits, bool CrossCut = false, bool PageLargerThankBlockN = false>
void run_flash_splitkv_fwd(Flash_fwd_params &params, hggcStream_t stream);

template<typename T, int Headdim, int Headdim_V>
void run_mha_fwd_splithd_splitkv_dispatch(Flash_fwd_params &params, hggcStream_t stream) {
    FLASH_ASSERT(params.page_block_size % 16 == 0);
    bool cross_cut = use_cross_cut(params.seqlen_q, params.b);

    // mtp3/5 tp4/8 seq_m is 160 or 192, blockM 256 not good.
    bool warp_interleave = ((params.seqlen_q % 128 == 0) || (params.seqlen_q == 96) || (params.seqlen_q == 80) || (params.seqlen_q > 256)) && params.page_block_size == 64;
    // temp to disable warp interleave for random issue.
    auto dprops = at::cuda::getCurrentDeviceProperties();
    if (std::string(dprops->name).find("610") != std::string::npos)
        warp_interleave = false;

    if (!is_sm89_or_newer()) {
        // FP8 is only supported on SM89+ architecture (see dense_decode.h check)
        if constexpr (!std::is_same_v<T, cutlass::float_e4m3_t>){
            if constexpr (std::is_same_v<T, cutlass::bfloat16_t> && Headdim == 576 && Headdim_V == 512) {
                if (params.block_table && (reinterpret_cast<uintptr_t>(params.o_ptr) & 3u) == 0 &&
                        (params.o_row_stride & 1) == 0 && use_dense_wipc_m64n64(
                            dprops, true, params.seqlen_q, params.page_block_size,
                            params.b, int64_t(params.max_num_blocks_per_seq) * params.page_block_size)) {
                    run_flash_splitkv_wipc_m64n64_bf16(params, stream);
                    return;
                }
            }
            if (cross_cut) {
                // support seqlen_q > 16.
                // constexpr static int kBlockN= 32;
                if (params.seqlen_q <= 32) {
                    constexpr static int kBlockM = 32;
                    constexpr static int kBlockN= 32;
                    constexpr bool USE_MMA_M8 = 1;
                    constexpr int kNwarps = 8;
                    constexpr int AtomLayoutQ = 4;
                    constexpr int AtomLayoutP = 1;
                    BOOL_SWITCH(params.page_block_size >= kBlockN, PageLargerThankBlockN, [&] {
                        constexpr int kBlockNPagedPerAiuLoad = PageLargerThankBlockN ? kBlockN : 16;
                        run_flash_splitkv_fwd<Flash_fwd_kernel_traits<
                            Headdim, kBlockM, kBlockN, kNwarps, USE_MMA_M8/*Is_Q_in_regs*/, USE_MMA_M8/*Share_Q_K_smem*/, T,
                            Headdim_V, 1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP, kBlockNPagedPerAiuLoad
                            >, 1/*CrossCut*/, PageLargerThankBlockN>(params, stream);
                    });
                } else if (params.seqlen_q <= 48) {
                    constexpr static int kBlockM = 48;
                    constexpr static int kBlockN= 64;
                    constexpr bool USE_MMA_M8 = 0;
                    constexpr int kNwarps = 12;
                    constexpr int AtomLayoutQ = 3;
                    constexpr int AtomLayoutP = 3;
                    BOOL_SWITCH(params.page_block_size >= kBlockN, PageLargerThankBlockN, [&] {
                        constexpr int kBlockNPagedPerAiuLoad = PageLargerThankBlockN ? kBlockN : 16;
                        run_flash_splitkv_fwd<Flash_fwd_kernel_traits<
                            Headdim, kBlockM, kBlockN, kNwarps, USE_MMA_M8/*Is_Q_in_regs*/, USE_MMA_M8/*Share_Q_K_smem*/, T,
                            Headdim_V, 1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP, kBlockNPagedPerAiuLoad
                            >, 1/*CrossCut*/, PageLargerThankBlockN>(params, stream);
                    });
                } else if (params.seqlen_q <= 64) {
                    constexpr static int kBlockM = 64;
                    constexpr static int kBlockN= 64;
                    constexpr bool USE_MMA_M8 = 0;
                    constexpr int kNwarps = 16;
                    constexpr int AtomLayoutQ = 4;
                    constexpr int AtomLayoutP = 1;
                    BOOL_SWITCH(params.page_block_size >= kBlockN, PageLargerThankBlockN, [&] {
                        constexpr int kBlockNPagedPerAiuLoad = PageLargerThankBlockN ? kBlockN : 16;
                        run_flash_splitkv_fwd<Flash_fwd_kernel_traits<
                            Headdim, kBlockM, kBlockN, kNwarps, USE_MMA_M8/*Is_Q_in_regs*/, USE_MMA_M8/*Share_Q_K_smem*/, T,
                            Headdim_V, 1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP, kBlockNPagedPerAiuLoad
                            >, 1/*CrossCut*/, PageLargerThankBlockN>(params, stream);
                    });
                } else if (params.seqlen_q > 64) {
                    if (warp_interleave) {
                        run_flash_splitkv_mla_kernel<T, 80>(params, stream);
                        return;
                    }
                    constexpr static int kBlockM = 128;
                    constexpr static int kBlockN= 32;
                    constexpr bool USE_MMA_M8 = 0;
                    constexpr int kNwarps = 16;
                    constexpr int AtomLayoutQ = 8;
                    constexpr int AtomLayoutP = 4;
                    BOOL_SWITCH(params.page_block_size >= kBlockN, PageLargerThankBlockN, [&] {
                        constexpr int kBlockNPagedPerAiuLoad = PageLargerThankBlockN ? kBlockN : 16;
                        run_flash_splitkv_fwd<Flash_fwd_kernel_traits<
                            Headdim, kBlockM, kBlockN, kNwarps, USE_MMA_M8/*Is_Q_in_regs*/, USE_MMA_M8/*Share_Q_K_smem*/, T,
                            Headdim_V, 1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP, kBlockNPagedPerAiuLoad
                            >, 1/*CrossCut*/, PageLargerThankBlockN>(params, stream);
                    });
                }
            } else {
                if constexpr (std::is_same_v<T, cutlass::bfloat16_t> && Headdim == 576 && Headdim_V == 512) {
                    if (params.block_table && use_dense_cpasync_m16n16_810e(
                            dprops, true, params.seqlen_q, params.page_block_size, Headdim, Headdim_V,
                            params.q_ptr, params.k_ptr, params.o_ptr,
                            params.q_batch_stride, params.q_head_stride, params.q_row_stride,
                            params.k_batch_stride, params.k_head_stride, params.k_row_stride,
                            params.o_batch_stride, params.o_head_stride, params.o_row_stride)) {
                        run_flash_splitkv_fwd<Flash_fwd_kernel_traits<
                            576, 16, 16, 4, true, true, cutlass::bfloat16_t, 512, false, false>, false, false>(params, stream);
                        return;
                    }
                }
                constexpr bool USE_MMA_M8 = 1;
                constexpr static int kBlockN = 16;  // == kBlockNPagedPerAiuLoad
                SEQLENG_SWITCH_ALIGN(params.seqlen_q, [&] {
                    constexpr int kNwarps = USE_MMA_M8 ? kBlockM / 8 : kBlockM / 16;
                    run_flash_splitkv_fwd<Flash_fwd_kernel_traits<
                        Headdim, kBlockM, kBlockN, kNwarps, USE_MMA_M8/*Is_Q_in_regs*/, USE_MMA_M8/*Share_Q_K_smem*/,
                        T, Headdim_V, 0/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/>>(params, stream);
                });

            }
        }
    } else {
        constexpr bool qkv_fp8 = std::is_same_v<T, cutlass::float_e4m3_t>;
        if constexpr (std::is_same_v<T, cutlass::bfloat16_t> && Headdim == 576 && Headdim_V == 512) {
            if (params.block_table && (reinterpret_cast<uintptr_t>(params.o_ptr) & 3u) == 0 &&
                    (params.o_row_stride & 1) == 0 && use_dense_wipc_m64n64(
                        dprops, true, params.seqlen_q, params.page_block_size,
                        params.b, int64_t(params.max_num_blocks_per_seq) * params.page_block_size)) {
                run_flash_splitkv_wipc_m64n64_bf16(params, stream);
                return;
            }
        }
        if constexpr (std::is_same_v<T, cutlass::half_t>) {
            if (warp_interleave && params.num_blocks > 40) {
                // cta size small than sms do not use warp interleave since memory efficiency not good on 890.
                run_flash_splitkv_mla_kernel<T, 89>(params, stream);
                return;
            }
        }

        FLASH_ASSERT(cross_cut);
        constexpr bool USE_MMA_M8 = 0;
        SEQLENG_SWITCH(params.seqlen_q, [&] {
            constexpr static int kBlockN = (qkv_fp8 && kBlockM <= 32) ? 128 : 64;
            BOOL_SWITCH(params.page_block_size >= kBlockN, PageLargerThankBlockN, [&] {
                constexpr bool CvtGemm0SwzlLd = (!qkv_fp8) && (PageLargerThankBlockN) && (kBlockM >= 48);
                // fp8: 8KB per AIU load = 64 rows x 128B, better for pipelining.
                constexpr int kBlockNPagedPerAiuLoad = qkv_fp8 ? (kBlockN > 64 ? 64 : kBlockN)
                                                       : (PageLargerThankBlockN && !CvtGemm0SwzlLd ? kBlockN : 16);
                constexpr int AtomLayoutQ = kBlockM / 16;
                constexpr int kNwarps = AtomLayoutQ * (kBlockN / 16);
                constexpr int kStages = (kBlockM <= 16 || (qkv_fp8 && kBlockN <= 64)) ? 3 : 2;  /*fp8 32x128 tier needs 2 stages (smem cap) */
                constexpr int AtomLayoutP = kBlockM == 48 ? 3 : 1;
                // Whole-tile load requires chunk == kBlockN; only fp8 (chunk capped at 64) can violate it.
                constexpr bool PageGTkBlockN = qkv_fp8 ? (PageLargerThankBlockN && kBlockNPagedPerAiuLoad == kBlockN)
                                                       : PageLargerThankBlockN;
                run_flash_splitkv_fwd<Flash_fwd_kernel_traits<
                    Headdim, kBlockM, kBlockN, kNwarps, USE_MMA_M8/*Is_Q_in_regs*/, USE_MMA_M8/*Share_Q_K_smem*/,
                    T, Headdim_V, 1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP,
                    kBlockNPagedPerAiuLoad, kStages, kNwarps/*kNwarps0*/, 0/*kPagePow2*/, CvtGemm0SwzlLd
                    >, 1/*CrossCut*/, PageGTkBlockN>(params, stream);
            });
        });
    }
    return;
}

#include "splitkv_mla_kernel.cuh"
#include "splitkv_mla_fwd.cuh"
