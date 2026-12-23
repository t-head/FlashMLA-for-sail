#pragma once

// /usr/local/cuda/include/cuda_math_constants.h
#define CUDART_LN2_F 0.693147180559945309f

namespace flashmla::sparse_prefill {
namespace wipc {

// Logical query heads for the partial-tile D576 sparse prefill schedules.
inline constexpr bool is_v32_partial_head_count(int heads) {
    return heads == 6 || heads == 12 || heads == 24 || heads == 48 || heads == 96;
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
