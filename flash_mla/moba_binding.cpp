#include <ATen/core/Tensor.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <climits>
#include <cmath>
#include <optional>

using at::Tensor;

static void check(const Tensor &x, at::Device device, at::ScalarType type, int64_t elements, int alignment = 4) {
    TORCH_CHECK(x.device() == device && x.scalar_type() == type && x.is_contiguous() && x.numel() >= elements &&
                    uintptr_t(x.data_ptr()) % alignment == 0,
                "invalid MoBA tensor (device, type, capacity, contiguity, alignment)");
}

extern "C" void fa_moba(const void *, const void *, const int *, const int *, const int *, void *, float *, float *,
                        int, int64_t, int64_t, float, bool, bool, bool, float, int64_t, int, unsigned char *, bool,
                        cudaStream_t);

extern "C" void fa_moba_write(const void *, void *, const void *, int, int64_t, int64_t, float, bool, const int *,
                              int64_t, int, cudaStream_t);
static bool raw_e4m3(const Tensor &kv) {
    return kv.dim() == 3 && kv.size(2) == 256 &&
           (kv.scalar_type() == at::kByte || kv.scalar_type() == at::kFloat8_e4m3fn);
}
static void check_cache(const Tensor &kv, at::Device dev, bool raw, double kv_scale) {
    TORCH_CHECK(kv.device() == dev && kv.dim() == 3 && kv.size(0) > 0 && kv.size(1) == 64 &&
                    (raw || (kv.scalar_type() == at::kByte && kv.size(2) == 144)) && kv.stride(2) == 1 &&
                    kv.stride(1) == kv.size(2) && kv.stride(0) >= 64 * kv.size(2) && kv.stride(0) % 16 == 0 &&
                    uintptr_t(kv.data_ptr()) % 16 == 0,
                "expected aligned [pages,64,144] NVFP4 bytes or [pages,64,256] E4M3FN (float8 or uint8)");
    float scale = static_cast<float>(kv_scale);
    TORCH_CHECK(scale > 0 && std::isfinite(scale) && std::isfinite(1.f / scale) && (raw || kv_scale == 1.0),
                "kv_scale must be positive and finite with finite reciprocal, and 1 for NVFP4");
}
static void write_fp8(const Tensor &key, const Tensor &kv, const Tensor &slots, double kv_scale,
                      const std::optional<Tensor> &pages) {
    TORCH_CHECK(key.is_cuda() && (key.dim() == 2 || (key.dim() == 3 && key.size(1) == 1)) && key.size(-1) == 256 &&
                    key.size(0) <= INT_MAX - 3,
                "expected BF16 [tokens,256] or [tokens,1,256]");
    auto dev = key.device();
    const c10::DeviceGuard guard(dev);
    int64_t rows = key.size(0);
    check(key, dev, at::kBFloat16, rows * 256);
    TORCH_CHECK(raw_e4m3(kv), "write_fp8 requires a raw E4M3FN cache");
    check_cache(kv, dev, true, kv_scale);
    TORCH_CHECK(slots.dim() == 1 && slots.size(0) == rows &&
                    (slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong),
                "expected one int32 or int64 slot per token");
    check(slots, dev, slots.scalar_type(), rows, slots.element_size());
    const int *table = nullptr;
    int64_t width = 0;
    int queries = rows;
    if (pages) {
        const Tensor &map = *pages;
        TORCH_CHECK(map.dim() == 1 || (map.dim() == 2 && map.size(0) > 0 && rows % map.size(0) == 0),
                    "expected one page table per request with equal token counts");
        check(map, dev, at::kInt, 1);
        table = map.data_ptr<int>();
        width = map.size(-1);
        if (map.dim() == 2) queries = rows / map.size(0);
    }
    if (!rows) return;
    fa_moba_write(key.data_ptr(), kv.data_ptr(), slots.data_ptr(), rows, kv.size(0) * 64, kv.stride(0),
                  1.f / static_cast<float>(kv_scale), slots.scalar_type() == at::kLong, table, width, queries,
                  c10::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void run(const Tensor &q, const Tensor &kv, const Tensor &pages, const Tensor &ids, const Tensor &pos,
                const Tensor &out, const Tensor &partial, const Tensor &stats, double scale, bool fp8_qk, bool fp8_pv,
                double kv_scale, const std::optional<Tensor> &retry, bool grouped) {
    TORCH_CHECK(!fp8_pv || fp8_qk, "fp8_pv requires fp8_qk=True");
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(1) == 32 && q.size(2) == 256 && q.size(0) > 0 &&
                    q.size(0) <= 1048576 && q.sizes() == out.sizes(),
                "expected CUDA BF16 [rows,32,256]");
    auto dev = q.device();
    const c10::DeviceGuard guard(dev);
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    int64_t r = q.size(0);
    bool raw = raw_e4m3(kv);
    check_cache(kv, dev, raw, kv_scale);
    TORCH_CHECK(ids.dim() == 2 && ids.size(0) == r && ids.size(1) == 511 && pos.dim() == 1,
                "invalid MoBA block layout");
    const bool batch = raw && pages.dim() == 2;
    TORCH_CHECK(pages.dim() == 1 || (batch && pages.size(0) > 0 && pages.size(1) > 0 && r % pages.size(0) == 0),
                "expected [pages] or, for E4M3FN, [requests,pages] with equal query counts");
    int64_t page_stride = batch && pages.size(0) > 1 ? pages.size(1) : 0;
    int queries = batch ? int(r / pages.size(0)) : int(r);
    check(q, dev, at::kBFloat16, r * 8192);
    check(out, dev, at::kBFloat16, r * 8192);
    check(pages, dev, at::kInt, 1);
    check(pos, dev, at::kInt, r);
    check(ids, dev, at::kInt, r * 511);
    // Existing callers may supply empty scratch above eight queries.
    // Preserve their persistent dispatch and validate the optional split workspace.
    bool split = r <= 8 || (raw && r <= 16 && partial.numel() >= r * 8 * 4096 && stats.numel() >= r * 8 * 64);
    check(partial, dev, at::kFloat, split ? r * (r <= 8 ? 32 * 8192 : 8 * 4096) : 0, 8);
    check(stats, dev, at::kFloat, split ? r * (r <= 8 ? 32 : 8) * 64 : 0);
    if (retry) check(*retry, dev, at::kByte, r * 8);
    fa_moba(q.data_ptr(), kv.data_ptr(), pages.data_ptr<int>(), ids.data_ptr<int>(), pos.data_ptr<int>(),
            out.data_ptr(), split ? partial.data_ptr<float>() : nullptr, stats.data_ptr<float>(), r, kv.stride(0),
            kv.size(0), scale, fp8_qk, fp8_pv, raw, kv_scale, page_stride, queries,
            retry ? retry->data_ptr<unsigned char>() : nullptr, grouped, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY(moba_fa_ppu, m) {
    m.def("write_fp8(Tensor key, Tensor(a!) kv, Tensor slots, float kv_scale=1., Tensor? pages=None) -> ()");
    m.impl("write_fp8", c10::DispatchKey::CUDA, TORCH_FN(write_fp8));
    m.def("run(Tensor q, Tensor kv, Tensor pages, Tensor ids, Tensor pos, Tensor(a!) out, Tensor(b!) partial, "
          "Tensor(c!) stats, float scale, bool fp8_qk=False, bool fp8_pv=False, float kv_scale=1., Tensor(d!)? "
          "retry=None, bool grouped=False) -> ()");
    m.impl("run", c10::DispatchKey::CUDA, TORCH_FN(run));
}
