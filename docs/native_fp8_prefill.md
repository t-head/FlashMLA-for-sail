# Native FP8 Mega prefill

`flash_mla.fused_norm_rope_attn_rope_cast.prefill(..., use_fp8_compute=True)`
enables fused native E4M3 QK/PV on PPU0015 (M890P). D512 defaults to BF16
compute. Check `NATIVE_FP8_PREFILL` for V4.1 support. V3.2-only builds
also expose the native FP8 entry point.
Build and install through the normal repository instructions.

## Contract

- Q is BF16 in the existing dim-16/head projection permutation. Query RoPE
  rounds to BF16. With Q RMSNorm enabled, the inverse RMS is computed from
  each original BF16 head and applied to the rotated Q before E4M3 conversion.
- H64 also accepts pre-rotated E4M3 Q with shape `[tokens, 32, 64, 16]`,
  contiguous inner dimensions and 16-byte-aligned rows. This path requires
  unit Q scale, disabled Q RMSNorm, Channel4096 output and a KV stride of 512.
- KV is a raw E4M3 pool `[kv_rows, 1, 512]`, with a 16-byte-aligned base and
  row stride. This is distinct from a packed block-scaled KV cache.
- `q_scale` and `kv_scale` are positive, finite FP32 normal scalars, default
  1. Q is divided by its scale before quantization. QK and PV restore the
  input scales. Non-unit scales require `use_fp8_compute=True`. To keep
  valid logits above the mask sentinel, the combined log2 scale
  `sm_scale * q_scale * kv_scale * log2(e)` must be a positive FP32 normal
  value and its product with `512 * 448²` must be below `1e30`.
- Supported shapes are H64/H128, D512, RoPE64 and top-k widths up to 2176.
  Indices outside the KV pool are masked. Per-query lengths are clamped to
  the index width. Sinks affect output normalization, excluding returned LSE.
- The four outputs are WV-permuted FP8 data, block32 packed
  UE8M0 or channel4096 FP32 scales, score maxima, and natural-log LSE.
  Empty rows return zero output, `max_logits=-inf` and `lse=+inf`.

## H64 streaming path

For channel4096 output, the fast path requires flat KV storage, unit Q
scale, 16-byte aligned Q rows and disabled Q RMSNorm. A 128-key window
uses K32 partial scores and FP32 PV accumulation. Other widths up to 768
use the streaming kernel. Wider inputs use independent K32 partials and
FP32 PV accumulation.

Each streaming CTA processes one query across 64 heads. It stages 64 KV
rows at a time. On M890P, an 8 KiB spare holds rows 32–63 of channels
256–511, so the next gather can start during the current QK computation.
Each PV warp reads two 32-channel stripes separated by 256 channels.
The warp can still read the last two V packets from the spare while the
rest of KV is being refilled. The PV tail prepares Q for the next tile.
Each CTA uses 256 threads and 82 KiB of shared memory.

Guarded softmax reserves one exponent bit for increases in the maximum.
It detects saturation and corrects the affected tile. Streaming rows with
non-finite FP16 accumulators or an absolute running log2 exponent of at least
8192 retry in FP32 on the same stream, including during graph replay.
These retries and wide rows center logits before scaling and use the
rounded E4M3 weights to normalize PV.

With an early peak, many small probabilities can round to zero before
PV. The streaming path checks each lane's FP32 mass per head before the
final reduction. A positive sum up to eight E4M3 subnormal steps
(8 * 2^-9) per nonempty 64-key tile triggers recovery for the query. Each
lane contributes eight slots to that tile. Fully masked tiles contribute
nothing to the threshold. Recovery recomputes the subnormal rounding
residual from the unquantized weights, scales it by
2^18 for a second E4M3 PV and removes that scale in FP32. This mode uses
the unrounded denominator. The check is conservative for partially masked
tiles and can miss small weights mixed with large ones in every lane.

LSE always uses unrounded weights. Each retry block checks four queries
for batches below 4096 queries and 32 otherwise. Both scan layouts
share their FP32 recovery loop across Q formats. The output path reduces
the absolute peak in pairs of 16-bit values and stores eight bytes at a time.
FP8 operands, probability rounding and packed accumulation are approximate.
The operator tests require relative output L2 error below 0.065 and check
score maxima and LSE with
`atol=0.10, rtol=0.015`.

## Validation and timing

Run the tests and benchmark from a built checkout on M890P.

```bash
python -m pytest -q tests/test_mega_fp8_prefill.py tests/test_mega_fp8.py tests/test_sparse_quantized.py
for n in 4096 8192 16384 32768 65536; do
    python benchmark/bench_mega_fp8_prefill.py --tokens "$n" --out "prefill-$n.json" --peak-tflops 830
done
```

The prefill suite covers FP64 reference statistics, H64/H128, output
layouts, scales, invalid/empty rows, ragged lists, 4096-row chunking,
graph replay and accumulator overflow recovery. CI runs it via
`.github/workflows/scripts/casecmd.list` on supported hardware.
The benchmark checks selected rows against an independent FP64 reference,
then measures the complete eager API, including allocation, Q conversion,
RoPE, output quantization and retries. Input preparation and the reference
are excluded. The benchmark reports the median of seven trials after
eight warmups, with 20 calls per trial. Nominal MFU divides
`4 * tokens * heads * topk * 512` by elapsed seconds and the supplied
dense FP8 peak in FLOP/s.

### Operator measurements

These measurements used the optimized kernel before integration with the
shared V3.2 dispatch. One M890P ran H64, D512, 640 indices per query,
69,759 KV rows, channel4096 output and an 830 TFLOP/s dense FP8 peak.
The complete eager API times are geometric means of four run medians.
Each run used 18 rounds of 20 calls, alternating load and traversal order.
The throughput comparison against the previous streaming kernel used
two paired runs with opposite load orders. All four outputs matched
byte for byte at every size.

| Query tokens | Latency (ms) | Nominal MFU | Throughput gain over previous FP8 |
| ---: | ---: | ---: | ---: |
| 4,096 | 0.860152 | 48.13% | +4.70% |
| 8,192 | 1.692320 | 48.92% | +4.58% |
| 16,384 | 3.356742 | 49.33% | +4.61% |
| 32,768 | 6.685908 | 49.53% | +4.61% |
| 65,536 | 13.349854 | 49.62% | +4.69% |

The extended M890P run passed all 135 cases, including 79 prefill and
56 decode cases. The prefill tests cover peak scaling across all 512 channels,
saturation, FP32 recovery and changed-input graph replay.

### Historical model checks

These results predate the streaming optimizations above. The
DeepSeek-V4.1-Flash-1017 model checks used MXFP4 MoE, FP8 dense weights,
eight M890P devices, real expert routing and a frozen SGLang integration.

| Historical model check | Baseline | Candidate |
| --- | ---: | ---: |
| GSM8K numeric answers, 1319 questions | 1275 (repeat: 1277) | 1283 (97.27%) |
| Long-context known answers, 32 requests | 30 | 26 (six empty responses) |
| Prefill step, 124K cached prefix + 16K new input, B4096 | 348.568447 ms | 335.874885 ms |

The long-context regression remains unresolved. Keep native FP8 opt-in and
validate model quality for the intended workload before deployment. GSM8K
alone is insufficient to promote this path as a production default.
