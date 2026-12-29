# Paged H32 D256 block-sparse attention on M890P

`flash_mla.moba_native` provides a forward-only operator for one shared K/V
head. It consumes logical four-token block IDs from a router. The operator
converts Q, translates page addresses and attends to at most 2,048 tokens
per row. It returns BF16, without LSE, RoPE or an output projection.

## Example

This example generates a complete causal history for a short request.
For longer requests, supply the history selected by your router.

```python
import torch
from flash_mla.moba_native import MobaAttention, MobaPagePool, write_fp8_kv_cache

device = "cuda"
pool = MobaPagePool(128, group_pages=8)
pool.reserve("request", 256)
pages = pool.page_table(["request"], device=device)[0]
cache = torch.empty(128, 64, 256, dtype=torch.uint8, device=device)
keys = torch.randn(256, 256, dtype=torch.bfloat16, device=device)
slots = torch.arange(256, dtype=torch.int32, device=device)
write_fp8_kv_cache(keys, cache, slots, pages=pages)

q = torch.randn(1, 32, 256, dtype=torch.bfloat16, device=device)
positions = slots[-1:]
ids = torch.full((1, 511), -1, dtype=torch.int32, device=device)
ids[0, :63] = torch.arange(63, device=device)
op = MobaAttention(1, device)
out = op(q, cache, pages, ids, positions, group_pages=pool.group_pages)
```

Build and warm up the operator on the target stream before graph capture.
The first call uses the PPU SDK compiler for ppu0015, CUDA compatibility
headers, PyTorch headers and a C++17 host compiler. Set `PPU_SDK`,
`CUDA_HOME` and `CXX` if needed. The extension links against
`libhggcrt.13.0.so` and is cached under `$XDG_CACHE_HOME/moba_ppu`
(default `~/.cache/moba_ppu`). The regular FlashMLA installation is required.

## Input contract

- Use contiguous BF16 Q and output of shape `[rows, 32, 256]`. The default
  score scale is 1/16. Reuse the operator on one stream. Supply `out=` or
  clone the result when retaining it across calls.
- Positions are contiguous int32 `[rows]`, zero-based within each request.
  For position p, the first `min(p // 4, 511)` entries of the contiguous
  int32 `[rows, 511]` ID tensor must be distinct block IDs in `[0, p // 4)`.
  Pad with -1. The kernel appends tokens from `4 * (p // 4)` through p.
  Do not include the current block in IDs.
- A contiguous int32 page table maps logical pages of 64 tokens to physical
  pages. Use a vector for one request. E4M3FN also accepts a matrix with
  one row per request and equal query counts in request-major order. The
  caller must supply valid IDs, positions, page mappings and initialized
  tokens. Attention does not validate device-side index values.
- The main E4M3FN cache is `[pages, 64, 256]` in float8_e4m3fn or raw uint8.
  Each page starts on a 16-byte boundary and may have trailing padding.
  The router's pooled keys occupy separate storage. Use one positive
  `kv_scale` on both write and read. The writer divides by this scale
  before finite saturation. Q is converted directly to E4M3FN.
- The optional NVFP4 reader accepts uint8 `[pages, 64, 144]` with 128 bytes
  of low-nibble-first E2M1 and 16 E4M3 scales per token. Use a vector page
  table and `kv_scale=1`. BF16 QK and PV are the default for this format.
  See the class docstring for experimental FP8 compute options.

## Scheduling and precision

For E4M3FN, QK and PV use FP8 MMA. Up to 16 total query rows use Split-KV
with scaled FP16 partials and an FP32 merge. Rows 9 through 16 require up
to 2 MiB of partials and 32 KiB of statistics. Larger shapes use FP32 PV
accumulation by default.

`compact_pv=True` requests packed FP16 PV accumulation on at least 512 rows
with 16-byte aligned Q, a page stride divisible by 256 bytes and a cache
span up to 64 GiB. A second launch scans eight flag bytes per row and
recomputes flagged rows with FP32 tile accumulation, one CTA per row.
This catches saturation and high probability mass. Finite rounding can
still change output. Validate accuracy and recovery cost on your inputs.

`MobaPagePool` is an optional host allocator for an exclusive pool.
Reserve groups before writes and reuse the page table across layers.
Groups can waste up to `group_pages - 1` pages per request. Wait for all
readers and writers to finish before releasing a request. An existing
scheduler can supply its own table. For groups of at least 128 contiguous
pages, pass the group size to enable a wider addressing range on eligible
pools over 64 GiB. The operator still looks up every selected page.

## Validation

```sh
python -m pytest -q tests/test_moba_native.py
python benchmark/bench_moba_native.py --context-k 4 --prefill
python benchmark/bench_moba_native.py --context-k 128 --batch 256 --queries 4
```

The benchmark generates synthetic history IDs before timing. It measures
graph replay with default and requested compact PV on the same layout.
It checks up to three rows against CPU FP32 attention over the stored KV.
The output reports median latency in microseconds and sampled relative L2 error.
Set `--group-pages 1` for shuffled pages.
