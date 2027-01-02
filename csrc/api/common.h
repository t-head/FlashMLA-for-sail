/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ScopeExit.h>
#include <cutlass/fast_math.h>
#include <cutlass/numeric_types.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>

#include "kerutils/host/host.h"
#include "kerutils/host/hardware_info.h"
#include "fmha_profiling_interface.hpp"
#include "kerutils/supplemental/torch_tensors.h"

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

inline bool resolve_v41_float_kv(const at::Tensor& kv, const std::optional<at::Tensor>& extra_kv) {
    const auto dtype = kv.scalar_type();
    // A byte view carries no encoding. Use the extra cache dtype when it
    // supplies one; preserve the INT interpretation for two raw byte views.
    const bool float_kv = dtype == torch::kFloat8_e4m3fn ||
        (dtype == torch::kUInt8 && extra_kv && extra_kv->scalar_type() == torch::kFloat8_e4m3fn);
    if (extra_kv) {
        const auto extra_dtype = extra_kv->scalar_type();
        const auto expected = float_kv ? torch::kFloat8_e4m3fn : torch::kInt8;
        TORCH_CHECK(extra_dtype == expected || extra_dtype == torch::kUInt8,
                    "V4.1 extra KV cache dtype must match the main KV encoding (", expected,
                    ") or use uint8 storage, got ", extra_dtype);
    }
    return float_kv;
}

static bool use_cross_cut(int num_heads_per_head_k, int batch_size) {
    if (!is_sm89_or_newer()) {
        if (num_heads_per_head_k <= 16) {
            return false;
        } else if (num_heads_per_head_k <= 32) {
            return batch_size >= 8;
        } else if (num_heads_per_head_k <= 64) {
            return batch_size >= 2;
        } else {
            return true;
        }
    } else {
        return true;
    }
}

struct GraphCaptureModeSuspender {
    hggcStreamCaptureMode original_mode;

    explicit GraphCaptureModeSuspender(hggcStreamCaptureMode relaxed_mode = hggcStreamCaptureModeRelaxed) {
        original_mode = relaxed_mode;
        // Exchange current thread's mode with relaxed_mode, and store previous mode in original_mode
        hggcThreadExchangeStreamCaptureMode(&original_mode);
    }

    ~GraphCaptureModeSuspender() {
        // Restore the saved original mode back to the current thread
        hggcThreadExchangeStreamCaptureMode(&original_mode);
    }

    // Disable copying to prevent accidental double-restoration
    GraphCaptureModeSuspender(const GraphCaptureModeSuspender&) = delete;
    GraphCaptureModeSuspender& operator=(const GraphCaptureModeSuspender&) = delete;
};

static constexpr float LOG_2_E = 1.44269504f;

inline int int64_stride_to_int(int64_t orig_stride) {
    if (orig_stride > std::numeric_limits<int>::max()) {
        TORCH_CHECK(false, "[Sparse TopK Attention] Stride exceeds int32 limit: ", orig_stride);
    }
    return static_cast<int>(orig_stride);
}

static inline int gcd(int a, int b) {
    while (b != 0) {
        int temp = b;
        b = a % b;
        a = temp;
    }
    return a;
}

inline constexpr int kDenseWipcBlockM = 64;

inline int get_logical_sm_count(const hggcDeviceProp *dprops) {
    if (std::string(dprops->name).find("810E") != std::string::npos) {
        return 20;
    }
    return dprops->multiProcessorCount;
}

inline bool is_810e_device(const hggcDeviceProp *dprops) {
    return dprops->major == 8 && dprops->minor == 0 &&
           std::string(dprops->name).find("810E") != std::string::npos;
}

inline bool use_dense_cpasync_m16n16_810e(
    const hggcDeviceProp *dprops, bool bf16, int rows, int page_size,
    int head_dim, int head_dim_v,
    const void *q_ptr, const void *k_ptr, const void *o_ptr,
    int64_t q_batch_stride, int64_t q_head_stride, int64_t q_row_stride,
    int64_t k_batch_stride, int64_t k_head_stride, int64_t k_row_stride,
    int64_t o_batch_stride, int64_t o_head_stride, int64_t o_row_stride) {
    if (!is_810e_device(dprops) || !bf16 || page_size != 64 ||
        head_dim != 576 || head_dim_v != 512 || rows < 1 || rows > 16) {
        return false;
    }
    const char *env = std::getenv("FLASHMLA_DENSE_LOWM");
    if (env && std::strcmp(env, "0") == 0) return false;
    const char *wipc_env = std::getenv("FLASHMLA_DENSE_WIPC");
    if (!env && wipc_env && std::strcmp(wipc_env, "0") == 0) return false;
    return ((reinterpret_cast<uintptr_t>(o_ptr) & 3u) == 0) &&
           ((o_batch_stride & 1) == 0) && ((o_head_stride & 1) == 0) && ((o_row_stride & 1) == 0) &&
           ((reinterpret_cast<uintptr_t>(q_ptr) & 15u) == 0) &&
           ((reinterpret_cast<uintptr_t>(k_ptr) & 15u) == 0) &&
           ((q_batch_stride & 7) == 0) && ((q_head_stride & 7) == 0) && ((q_row_stride & 7) == 0) &&
           ((k_batch_stride & 7) == 0) && ((k_head_stride & 7) == 0) && ((k_row_stride & 7) == 0);
}

inline bool is_dense_wipc_supported_arch(const hggcDeviceProp *dprops) {
    if (dprops->major == 8 && dprops->minor == 9) return true;
    if (dprops->major == 8 && dprops->minor == 0) {
        return std::string(dprops->name).find("610") == std::string::npos;
    }
    return false;
}

inline bool use_dense_wipc_m64n64(const hggcDeviceProp *dprops, bool bf16, int rows, int page_size,
                                  int batch_size, int64_t kv_capacity) {
    if (!is_dense_wipc_supported_arch(dprops) || !bf16 || page_size != 64 || rows < 1) return false;
    const char *mode = std::getenv("FLASHMLA_DENSE_WIPC");
    if (mode && std::strcmp(mode, "0") == 0) return false;
    if (dprops->major == 8 && dprops->minor == 9) {
        return rows >= 36 || (batch_size >= 2 && kv_capacity >= 2048) || kv_capacity >= 32768;
    }
    // On 810E (SM80, 20 CU), WIPC handles all M > 16 (2M x 4N for 17<=M<=32, 4M x 2N for M>32).
    return rows > 16;
}

static inline int
get_num_sm_parts(
    const int num_heads_per_head_k,
    const int num_heads_k,
    const int batch,
    bool is_sparse_attn,
    int dense_block_m = 0
) {
    // This should match the logic in the MLA kernel.
    //static constexpr int block_size_m = 64;
    int block_size_m;

    auto dprops = at::cuda::getCurrentDeviceProperties();
    int sm_count = get_logical_sm_count(dprops);
    // static set occupancy priori knowledge.
    int occupancy;
    if (is_sparse_attn) {
        block_size_m = 64;
        occupancy = 1;
    } else if (!is_sm89_or_newer()) {
        if (dense_block_m) {
            block_size_m = dense_block_m;
            occupancy = 1;
        } else {
            block_size_m = num_heads_per_head_k > 64 ? 128 : (num_heads_per_head_k <= 32 ? (num_heads_per_head_k + 16 - 1) / 16 * 16: 64);
            occupancy = block_size_m == 8 ? 7 : block_size_m == 16 ? 7 : block_size_m == 32 ? 4 : 1;
        }
    } else {
        // btv105 small head size use cross split
        block_size_m = dense_block_m ? dense_block_m :
            (num_heads_per_head_k <= 16 ? 16 : num_heads_per_head_k <= 32 ? 32 :
             ((num_heads_per_head_k % 128 == 0) || (num_heads_per_head_k > 256)) ? 128 : 64);
        occupancy = 1;
    }
// #endif

    // to avoid too big empty sm split parts when batch is small
    int num_sm_parts = num_heads_per_head_k > 128 && batch < 4 ?
        std::max(1, (occupancy * sm_count) / num_heads_k / cutlass::ceil_div(num_heads_per_head_k, block_size_m)) :
        (occupancy * sm_count) / gcd(cutlass::ceil_div(num_heads_per_head_k, block_size_m) * num_heads_k, occupancy * sm_count);

    // make sure num_sm_parts <= 320 && can be divided by sm_count
    num_sm_parts = num_sm_parts <= 320 ? num_sm_parts : ((320 / sm_count) * sm_count);
    return num_sm_parts;
}
