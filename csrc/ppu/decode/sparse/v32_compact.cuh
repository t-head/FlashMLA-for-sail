/******************************************************************************
 * Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/
#pragma once

namespace flash {

inline constexpr int kV32MaxIndices = 2048;
inline constexpr int kV32IndexScratch = 16 * sizeof(int);

// Return the number of tiles up to the last live lane. Internal holes
// remain in place and get the usual mask. An empty split keeps one tile.
template <int Threads, int BlockN = 64>
__device__ __forceinline__ int v32_live_tiles(
    const int* src, int length, int* scratch, int tidx) {
    static_assert(Threads == 256 || Threads == 512);
    static_assert(BlockN == 32 || BlockN == 64);
    constexpr int warps = Threads / 32;
    constexpr unsigned full = 0xffffffffu;
    const int lane = tidx & 31;
    const int warp = tidx >> 5;
    if (length <= BlockN || int(__builtin_ppu_to_uniform_b32(__ldg(src + length - 1))) >= 0)
        return (length + BlockN - 1) / BlockN;
    int last = 1;
    #pragma unroll
    for (int i = 0; i < kV32MaxIndices; i += Threads) {
        const bool live = i + tidx < length && __ldg(src + i + tidx) >= 0;
        if (__ballot_sync(full, live)) last = (i + tidx) / BlockN + 1;
    }
    if (lane == 0) scratch[warp] = last;
    __syncthreads();
    int tiles = lane < warps ? scratch[lane] : 1;
    #pragma unroll
    for (int i = warps / 2; i; i /= 2)
        tiles = max(tiles, __shfl_xor_sync(full, tiles, i));
    tiles = __shfl_sync(full, tiles, 0);
    __syncthreads();
    return __builtin_ppu_to_uniform_b32(tiles);
}

} // namespace flash
