#pragma once

#include <cstdint>

namespace flashmla::v32_tail {

// SM89 39 CUs x 2 query CTAs each, up to 78 queries. Only split small
// remainders where the merge cost pays off. Short lists benefit only on
// fused decode.
inline int v32_decode_tail_prefix(int compute_units, int heads, int64_t rows, int width,
                                  int queries, bool fused) {
    const int wave = 2 * compute_units;
    if (compute_units != 39 || heads != 64 || rows < 65536 || rows > 262144 ||
        width < 512 || width > 2048 || width % 64 != 0)
        return 0;
    const int tail = queries % wave;
    if (!tail)
        return 0;
    const int prefix = queries - tail;
    if (prefix != wave && prefix != 2 * wave)
        return 0;
    if (fused)
        return (width >= 1024 ? tail <= 19 : tail <= 8) ? prefix : 0;
    // Smaller KV pool tail after two waves needs a longer sparse list to offset merge cost.
    const int min_width = rows < 131072 && prefix == 2 * wave && tail > 8 ? 1600 : 1536;
    return (width >= min_width && tail <= 19) || (width >= 1024 && prefix == wave && tail <= 8)
        ? prefix : 0;
}

} // namespace flashmla::v32_tail
