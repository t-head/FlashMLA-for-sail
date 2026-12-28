#pragma once

#include <cstdlib>
#include <cstring>

// /usr/local/cuda/include/cuda_math_constants.h
#define CUDART_LN2_F 0.693147180559945309f

namespace flashmla::sparse_prefill {
namespace wipc {

inline constexpr bool is_v32_standard_head_count(int heads) {
    return heads == 6 || heads == 12 || heads == 24 || heads == 48 || heads == 96;
}

inline constexpr bool is_v32_swa_head_count(int heads) {
    return heads == 16 || heads == 32;
}

inline constexpr bool is_v32_partial_head_count(int heads) {
    return is_v32_standard_head_count(heads) || is_v32_swa_head_count(heads);
}

inline bool wipc_partial_swa_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("FLASHMLA_SM89_WIPC_PARTIAL_SWA");
        return e && std::strcmp(e, "1") == 0;
    }();
    return enabled;
}

// Keep the legacy fixed-width schedules independent of the H16/H32 opt-in.
inline bool use_v32_partial_wipc(int dim, int heads, int topk, bool has_sink, bool has_lengths) {
    if (dim != 576 || has_sink) return false;
    if (is_v32_standard_head_count(heads)) return topk == 2048 && !has_lengths;
    return is_v32_swa_head_count(heads) && topk > 0 && topk % 64 == 0 &&
           wipc_partial_swa_enabled();
}

} // namespace wipc

namespace Config {

static constexpr int BLOCK_SIZE_M = 128;
static constexpr int PAGE_BLOCK_SIZE = 64;
static constexpr int BLOCK_SIZE_N = 32;

static constexpr int HEAD_DIM_K = 576;
static constexpr int HEAD_DIM_V = 512;

}

enum NamedBarriers : int {
    sScale0Ready = 5,
    sScale1Ready = 6,
    sP0Ready = 7,
    sMInitialized = 9,
    mGroup0 = 10,
    mGroup1 = 11,
    tma_copy_issued = 12
};
}
