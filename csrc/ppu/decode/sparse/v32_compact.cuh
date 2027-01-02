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

// One 512-thread CTA. dst holds 2048 physical rows followed by 64 counts.
// Return the valid count, preserving order and duplicates. The caller
// validates the address range and the 64-token, 65-row page layout.
__device__ __forceinline__ int v32_compact_indices(const int* src, int* dst, int tidx, unsigned capacity) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = tidx & 31;
    const int warp = tidx >> 5;
    int* counts = dst + kV32MaxIndices;
    int ids[4];
    unsigned masks[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ids[i] = __ldg(src + i * 512 + tidx);
        masks[i] = __ballot_sync(full, uint32_t(ids[i]) < capacity);
        if (lane == 0) counts[i * 16 + warp] = __popc(masks[i]);
    }
    __syncthreads();
    // All warps scan the same 64 counts. Broadcast each pair's prefix
    // within its warp so no second CTA-wide exchange is needed.
    const int second = counts[2 * lane + 1];
    int sum = counts[2 * lane] + second;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int prev = __shfl_up_sync(full, sum, s);
        if (lane >= s) sum += prev;
    }
    const int total = __builtin_ppu_to_uniform_b32(__shfl_sync(full, sum, 31));
    const int tiles = total ? (total + 63) / 64 : 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int end = __shfl_sync(full, (warp & 1) ? sum : sum - second, 8 * i + (warp >> 1));
        const int pos = end - __popc(masks[i] & (full << lane));
        if (uint32_t(ids[i]) < capacity) dst[pos] = ids[i] + (ids[i] >> 6);
    }
    if (total + tidx < tiles * 64) dst[total + tidx] = -1;
    __syncthreads();
    return total;
}

} // namespace flash
