# Native FP8 Mega prefill

`flash_mla.fused_norm_rope_attn_rope_cast.prefill(..., use_fp8_compute=True)`
enables fused native E4M3 QK/PV on PPU0015 (M890P). The default is BF16
compute. Build and install through the normal repository instructions.

## Contract

- Q is BF16 in the existing dim-16/head projection permutation. Query RoPE
  rounds to BF16 before E4M3 conversion. Optional Q RMSNorm scales the scores.
- KV is a raw E4M3 pool `[kv_rows, 1, 512]`, with a 16-byte-aligned base and
  row stride. This is distinct from a packed block-scaled KV cache.
- `q_scale` and `kv_scale` are positive, finite FP32 normal scalars, default
  1. Q is divided by its scale before quantization; QK and PV restore the
  input scales. Non-unit scales require `use_fp8_compute=True`.
- Supported shapes are H64/H128, D512, RoPE64 and top-k widths up to 2176.
  Indices outside the KV pool are masked. Per-query lengths are clamped to
  the index width. Sinks affect output normalization, excluding returned LSE.
- Four outputs retain the existing ABI: WV-permuted FP8 data, block32 packed
  UE8M0 or channel4096 FP32 scales, score maxima, and natural-log LSE.
  Empty rows return zero output, `max_logits=-inf` and `lse=+inf`.

The H64/channel4096/flat-KV/unit-Q-scale path uses native K512 QK and packed
FP16 PV accumulation with guarded softmax. Non-finite packed accumulators
mark rows for an FP32 retry on the same stream; retries also work under
CUDA Graph replay. Short width-128 sliding-window rows retain FP32
accumulation. Other supported shapes use the general FP32 accumulation path.
The streaming path uses one KV tile and alternates shared-memory origins
by CTA parity, allowing three CTAs within the 256 KiB shared-memory budget.

FP8 operands, probability rounding and packed accumulation are approximate.
Operator validation uses the native decode tolerances: output relative L2
below 0.065; score maxima/LSE `atol=0.10, rtol=0.015`. Passing these tests
does not establish model quality for a new workload.

## Validation and timing

On M890P, run from a built checkout:

```bash
python -m pytest -q tests/test_mega_fp8_prefill.py tests/test_mega_fp8.py tests/test_sparse_quantized.py
python benchmark/bench_mega_fp8_prefill.py --out prefill.json --peak-tflops 830
```

The prefill suite covers FP64 reference statistics, H64/H128, output
layouts, scales, invalid/empty rows, ragged lists, 4096-row chunking,
graph replay and accumulator overflow recovery. It is registered in
`.github/workflows/scripts/casecmd.list`; unsupported hardware skips it.
The benchmark checks selected rows against an independent FP64 reference,
then measures the complete eager API, including allocation, Q conversion,
RoPE, output quantization and retries. Input preparation and the reference
are excluded. MFU uses nominal `4 * tokens * heads * topk * 512` FLOPs;
the peak is supplied explicitly and is not inferred from a device name.

Historical measurements before source cleanup, with Q4096/H64/D512,
topk640/KV69759, SDK 2.2.0 and an 830 TFLOPS dense FP8 peak:

| Complete eager API | FP32 accumulation baseline | Optimized candidate |
| --- | ---: | ---: |
| Latency | 2.001935 ms | 1.262859 ms |
| Nominal operator MFU | 20.68% | 32.78% |

This is a 36.92% latency reduction. The 95% MFU goal was not reached.
These historical numbers are not a new measurement of the cleaned source.
The baseline was `29f354a209f20a809edb92489d6837080e7ee699`; the retained
optimization was measured from `a937a59d688c08e96e0ad7f1143052e3b7dbe822`.

DeepSeek-V4.1-Flash-1017 model checks used MXFP4 MoE, FP8 dense weights,
eight M890P devices, real expert routing and a frozen SGLang integration:

| Historical model check | Baseline | Candidate |
| --- | ---: | ---: |
| GSM8K numeric answers, 1319 questions | 1275 (repeat: 1277) | 1283 (97.27%) |
| Long-context known answers, 32 requests | 30 | 26 (six empty responses) |
| Prefill step, 124K cached prefix + 16K new input, B4096 | 348.568447 ms | 335.874885 ms |

The long-context regression remains unresolved. Keep native FP8 opt-in and
validate model quality for the intended workload before deployment. GSM8K
alone is insufficient to promote this path as a production default.
