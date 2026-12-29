# FlashMLA 2.1.0 for PPU

## Introduction

FlashMLA 2.1.0 is an efficient MLA kernel designed specifically for PPUs, powering the DeepSeek-V4 models.

This repository contains the following implementations:

**Sparse Attention Kernels**

*These kernels power DeepSeek Sparse Attention (DSA), as introduced in [this paper](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)*

- Token-level sparse attention for the prefill stage, with BF16 KV cache
- Token-level sparse attention for the decoding stage,with BF16 / FP8 / FP4 / INT8 / INT4 KV cache
- Token-level sparse attention with native FP8
- [Paged H32 D256 block-sparse attention on M890P](docs/moba.md) with FP8 or NVFP4 KV

**Dense Attention Kernels**

- Dense attention for the decoding stage with BF16 KV cache

**Attention Warp Interleave Kernels**

- Added an optimized BF16 Warp Interleave kernel for dense decode, sparse decode and sparse prefill on 810E and M890. The kernel partitions all warps into two warp groups and interleaves their execution to overlap softmax computation with QK/PV GEMM operations. 

**Fused Sparse Attention Kernels**

- Added fused sparse prefill and decode support for DeepSeek V3.2, V4 and V4.1.

#### Test & benchmark MLA decoding (Sparse & Dense):

```bash
# Dense:
python tests/test_flash_mla_dense_decoding.py
# Sparse:
python tests/test_flash_mla_sparse_decoding.py
python tests/test_flash_mla_sparse_prefill.py
# Compare test:
python bench_flash_mla.py --baseline torch --target flash_mla --compare
```

## PPU Backend Extensions and Optimizations

The PPU version includes targeted optimizations around data movement, shared storage layout, matrix computation, warp specialization, metadata scheduling, and compilation backend orchestration.

- **AIU + TSM Swizzle data path**: Tiled Q/K/V and KV cache data are routed through the AIU for asynchronous movement, and a swizzle layout is applied when writing to TSM / shared memory, so that data in shared storage aligns more closely with the operand read pattern of the subsequent MMA operations, reducing extra reshuffling and memory access conflicts.
- **PPU Tensor Cell mapping**: The QK and PV multiply-accumulate operations are organized as tiled MMA and mapped onto PPU Tensor Cell instructions, together with accumulator layout conversion, covering the FP16/BF16 compute paths as well as the BF16 compute path used after reading an FP8 KV cache.
- **Warp interleave / CrossCut scheduling**: The dense MLA decoding path selects CrossCut and warp interleave schemes according to sequence length, batch size, and device capability, advancing QK, softmax, PV, and output write-back in an interleaved manner across warp groups to improve parallelism and pipeline utilization during the decoding stage.
- **Tile and register residency tuning**: Block shape, warp count, stage count, MMA atom shape, and Q register residency strategy are selected for different `seqlen_q`, head counts, page block sizes, top-k values, and KV cache formats, matching the differing memory-access/compute ratios of dense decoding, sparse prefill, and sparse decoding.
- **Metadata + Split-KV load balancing**: Metadata precomputes the intra-batch tile partitioning and split count before execution, and the decoding kernel dispatches work according to this metadata, improving load balancing for long/short sequences, variable-length batches, top-k sparse attention, and multi-split scenarios.
- **Sparse / FP8 KV cache path optimizations**: The DSA decoding path supports token-level sparse attention, extra KV, attention sink, and top-k length scenarios; an FP8 KV cache is dequantized after being read and then computed in BF16, reducing KV cache bandwidth pressure.
- **Compilation options assisting backend orchestration**: The build parameters enable PPU/AIU support and configure backend optimization options such as register count, matrix address sinking, asynchronous address sinking, load/store address sinking, warpage, and virtual register reordering, helping the compiler better orchestrate memory access, register usage, and the compute pipeline.

## Requirements

- PPU SDK
- ZW 610 / 610E / 810 / 810E / M890
- PyTorch 2.0 or later (a Docker image matching the PPU SDK version is recommended).

## Installation

```bash
python -m pip install setuptools setuptools-scm
python setup.py install
```

The build targets both PPU architectures by default. If the wheel will only
run on one architecture, set `PYTORCH_SAIL_ARCH` when building it:

```bash
PYTORCH_SAIL_ARCH=ppu_15 python setup.py bdist_wheel
```

Supported values are `ppu_10`, `ppu_15`, and `ppu_10;ppu_15`. Single-architecture
wheels include `arch.ppu10` or `arch.ppu15` in their version so they can be
distinguished from dual-architecture wheels.

## Sparse quantized attention on PPU0015

`flash_mla_with_kvcache` selects native computation for a `float8_e4m3fn`
cache with shape `[pages, page_size, 1, D]`. D is 512 or 576, value dimension
is 512, and query heads are a positive multiple of eight. Q can be E4M3 or
BF16; BF16 Q is converted inside attention. Sparse lists must encode their
own causal/window masks. The packed byte-cache interfaces remain distinct.

The direct `flash_mla_sparse_quantized_fwd` and
`flash_mla_sparse_quantized_decode_fwd` APIs accept flat cache rows and a
`QuantizedAttentionConfig`. Tensor dtypes describe physical storage; the config
separately describes `q_storage` / `kv_storage`, `qk_compute`, `probability`, and
`q_scale` / `kv_scale`. Scalar dequantization scales are supplied directly, e.g.
`QuantizedAttentionConfig(q_scale=0.25, kv_scale=2.0)`. The same fields can hold
tensor scales, with logical `q_scale_block_shape` / `kv_scale_block_shape` fields
reserved for future backends. The current implementation supports E4M3 compute
and scalar per-tensor scales only; tensor scales, nonempty block shapes and other
formats are rejected before launch. FP4 is not implemented.
The combined QK scale and KV output scale must be finite, positive FP32 normal
values; values that would overflow or flush to zero are rejected before launch.

The paged native API uses unit operand scales. It supports attention sinks, per-query lengths,
preallocated BF16 output, and an additional E4M3 cache. Direct APIs return
base-2 LSE and `-inf` for empty rows; the paged API returns natural LSE and
`+inf` for empty rows. Empty attention outputs are zero.

Decode scheduling is internal: callers do not pass `num_cta`. Split counts
follow the device's CU count and query/head work, with full-head tiled kernels
for sufficiently large grids. The variable-query D512/D576 verify specialization
validates shared indices on-device before reusing KV; incompatible requests retain independent
masks. Its measured crossover thresholds are isolated in
`csrc/api/sparse_quantized.h`. They are performance tuning values for M890P,
not general model constraints. Retired experiment-only overrides are excluded
from production dispatch.

Native Q8/KV8/P8 is an approximate output contract. Tests prioritize final
output relative L2, finite values, and empty/masked rows. LSE proximity does
not justify an output-equivalent slowdown. Standard test inputs satisfy an
aggregate output relative L2 below 4%; adversarial cancellation/shift inputs
can exceed this bound. This is an operator-level contract, not a claim about
full-model quality or speculative acceptance rate.

### D512 fused prefill with caller-owned FP8 outputs

Rebuild both the Python package and native extension. Check
`getattr(fused_api, "PREFILL_OUTPUT_ABI", 0) == 1` before passing output buffers.
Omit both keywords to keep the allocating path on any wheel.

```python
from flash_mla import fused_norm_rope_attn_rope_cast as fused_api

out, scales, max_logits, lse = fused_api.prefill(
    **prefill_args, out_data=data[start:end], out_scale=scale[start:end]
)
```

Each slice covers the query tokens in this call. Data must be contiguous,
16-byte-aligned E4M3 with shape `[tokens, groups, 4096]`. For
`num_per_channels=4096`, use contiguous FP32 scales shaped `[tokens, groups, 1]`.
For `32`, use packed int32 scales shaped `[tokens, groups, 32]` with strides
`(1, 32 * padded_rows, padded_rows)`. Slices keep the parent row stride.
Outputs must be disjoint from each other and all inputs. The returned data and
scales alias the supplied slices. Run `pytest -q tests/test_fused_prefill_output.py`
to check both layouts on M890.

### V3.2 fused FP8 prefill and decode

On PPU0015 (SM89), `flash_mla.fused_norm_rope_attn_rope_cast` supports
E4M3 QK and PV with FP32 accumulation. Both calls take Q shaped
`[tokens, heads, 576]`. For permuted BF16 Q, set `use_fp8_compute=True`
to apply RoPE and quantize Q on chip. BF16 compute remains the default
for BF16 Q. Post-RoPE E4M3 Q in natural head order selects FP8 automatically.
E4M3 inputs accept `torch.float8_e4m3fn` or raw `torch.uint8` bytes.

* `prefill` supports 8, 64 or 128 heads, flat BF16 or E4M3 KV shaped
  `[rows, 1, 576]` and int32 `indices` shaped `[tokens, 1, topk]`.
* `decode` supports 8 or 64 heads, paged KV shaped
  `[pages, page_size, 1, row_bytes]` and int32 `indices_in_kvcache` shaped
  `[tokens, topk]`. Pass legacy 656-byte rows directly or supply a
  contiguous cache of 576-byte rows already quantized to E4M3.

The scalar dequantization scales `q_scale` and `kv_scale` default to 1.
Supply E4M3 operands as `E4M3(x / scale)`. The operator performs this
conversion for BF16 inputs and for 656-byte KV rows after applying
their stored block scales. Use 16-byte-aligned Q and KV rows and `topk` up to
2176. Invalid indices and entries beyond `topk_length` are masked.

Set `n_wv_group=heads // 8` and `num_per_channels=4096`. Disable
`enable_q_norm`, `use_tma_aligned_col_major_sf`, `round_sf` and
`use_packed_ue8m0`. Both calls return FP8 output in WV layout
`[tokens, heads // 8, 4096]`, FP32 scales `[tokens, heads // 8, 1]`
and natural-log LSE `[tokens, heads]`. Prefill also returns the maximum
logit before LSE. Empty rows have zero output, maximum `-inf` and LSE
`+inf`. Unfused flat decode returns BF16 output and base-2 LSE with
`-inf` for empty rows.

Run the fused and unfused tests together with

```bash
python -m pytest -q tests/test_sparse_quantized.py

### V4.1 fused FP8 Mega decode

`flash_mla.fused_norm_rope_attn_rope_cast.decode(..., use_fp8_compute=True)`
selects the fused E4M3 QK/PV implementation on PPU0015/M890P. The default
remains BF16 compute. The input Q projection permutation and the output FP8,
packed UE8M0 scale and natural-log LSE layouts match the existing Mega API.

This path supports 64/128 Q heads, D512, RoPE64, optional Q RMSNorm,
attention sinks, separate paged SWA/sparse pools and per-query lengths.
Both pools use raw E4M3 rows with shape `[pages, page_size, 1, 512]`, as in
the existing native FP8 attention API. Each pool's index width is
rounded up to 64; the combined padded width must be at most 2176. KV page
bases and strides must be aligned to 16 bytes. FP4 extra KV is rejected.
Prefill continues to use the existing implementation.

On M890P, native H64 verify selects the optimized schedule by default.
Eligible SWA128 plus top-512 and standalone SWA128 shapes use FP16 PV accumulation.

The input quantization contract uses scalar `q_scale` and `kv_scale`, both
defaulting to 1.0. Both KV pools share the same `kv_scale`; tensor/block scales
are unsupported. After BF16-rounded RoPE, Q is divided by `q_scale` and cast
to E4M3 on chip. Optional RMSNorm is a per-head score multiplier, separate
from quantization. QK uses `sm_scale * q_scale * kv_scale`, and PV output is
multiplied by `kv_scale`. Softmax exponentiation, denominators and QK accumulation
use FP32. The same kernel applies inverse RoPE to O and emits the WV-group-permuted FP8 output
with per-32 packed scales. No intermediate Q/KV/O tensor is written to HBM.

This is approximate arithmetic: Q/P quantization can change outputs.
The output's per-32 scales are part of the existing Mega projection ABI and
are independent of the scalar input quantization contract. Operator tests do not
establish model-level quality or speculative acceptance. Run correctness and
the complete fused-operation benchmark with:

```bash
python -m pytest tests/test_mega_fp8.py -q
python benchmark/bench_mega_fp8.py --out artifacts/mega-fp8.json --profile
```

### Variable draft lengths

MTP and DSpark attention support 2-8 draft tokens. When verification includes
one additional target token, pass 3-9 query rows per request. Keep per-query
causal/window masks in `indices`; shared-index folding requires identical lists.
Grouped native Q uses `[B,S,H,D]`; the query axis preserves request boundaries
for KV reuse. Each row of flattened `[B*S,1,H,D]` Q is scheduled independently.
No separate query-count argument is required.
Verify reuse and its independent fallback use the actual request query count;
shape/device heuristics still decide whether reuse is worthwhile.

## Usage

### MLA Decoding

To use the MLA decoding kernels, call get_mla_metadata once before the decoding loop to get the tile scheduler metadata. Then, call flash_mla_with_kvcache in each decoding step. For example:

```python
from flash_mla import get_mla_metadata, flash_mla_with_kvcache

tile_scheduler_metadata, num_splits = get_mla_metadata(
    cache_seqlens,
    s_q * h_q // h_kv,
    h_kv,
    h_q,
    is_fp8,
    topk,
)

for i in range(num_layers):
    ...
    o_i, lse_i = flash_mla_with_kvcache(
        q_i, kvcache_i, block_table, cache_seqlens, dv,
        tile_scheduler_metadata, num_splits,
        is_causal, is_fp8_kvcache, indices,
    )
    ...
```

Where

- `s_q` is the number of q tokens per q sequence. If MTP (speculative decoding) is disabled, it should be 1.
- `h_kv` is the number of key-value heads.
- `h_q` is the number of query heads.

See `tests/test_flash_mla_dense_decoding.py` for a complete example.

**FP8 KV Cache:**
If `is_fp8_kvcache` is set to `True`, the kernel reads the KV cache in the "FP8 with scale" format (described below). It dequantizes the cache to bfloat16 and performs attention computation in bfloat16. The output is also in bfloat16.


**Sparse Attention (`indices` tensor):**
The `indices` tensor (if provided) enables token-level sparse attention by instructing the kernel to compute attention only for specified tokens.

-   **Shape:** `indices` should be a 3D tensor of shape `(batch_size, seq_len_q, topk)`.
-   **Format:** `indices_in_kvcache[i][j][k] = (the index of the page block where token t resides) * page_block_size + (the offset of token t within the page block)`, where `t` is the k-th token for the j-th query sequence in the i-th batch. Since the index of the page block has already been encoded into `indices_in_kvcache`, the kernel does not require the `block_table` parameter.
-   **Invalid entries:** Set invalid indices to `-1`.

**Return Values:**
The kernel returns `(out, lse)`, where:
-   `out` is the attention result.
-   `lse` is the log-sum-exp value of the attention scores for each query head.

See `tests/test_flash_mla_sparse_decoding.py` for a complete example.

### Sparse MLA Prefill

For the sparse MLA prefill kernel, call `flash_mla_sparse_fwd` directly with the following parameters:
-   `q`: Query tensor of shape `[s_q, h_q, d_qk]`
-   `kv`: Key-Value tensor of shape `[s_kv, h_kv, d_qk]`
-   `indices`: Indices tensor of shape `[s_q, h_kv, topk]`
-   `sm_scale`: A scalar value

**Note on batching:** This kernel does not support a batch dimension. For multi-batch inference, reshape the input tensors and adjust the `indices` parameter to simulate batch processing.

**Invalid indices:** Set invalid entries in `indices` to `-1` or any number `>= s_kv`.

**Return Values and Equivalent PyTorch Code:**
The kernel returns `(out, max_logits, lse)`. This is equivalent to the following PyTorch operations:

```python
Q: [s_q, h_q, d_qk], bfloat16
kv: [s_kv, h_kv, d_qk], bfloat16
indices: [s_q, h_kv, topk], int32

kv = kv.squeeze(1)  # [s_kv, d_qk], h_kv must be 1
indices = indices.squeeze(1)    # [s_q, topk]
focused_kv = kv[indices]    # For the i-th sequence (s_q), the corresponding KV tokens are selected from the KV cache based on indices[i, :]. This operation results in a tensor of shape [s_q, topk, d_qk].

P = (Q @ focused_kv.transpose(-1, -2)) * sm_scale * math.log2(math.e)    # [s_q, h_q, topk]
max_logits = P.max(dim=-1) # [s_q, h_q]
lse = log2sumexp2(P, dim=-1, base=2)   # [s_q, h_q], "log2sumexp2" means that the exponentiation and logarithm are base-2
S = exp2(P - lse)      # [s_q, h_q, topk]
out = S @ focused_kv  # [s_q, h_q, d_qk]

return (out, max_logits, lse)
```

On SM89, set `FLASHMLA_SM89_WIPC_PARTIAL_SWA=1` before the first eligible
call to opt into BF16 WIPC for 16 or 32 query heads, one KV head, D576/V512,
a positive multiple of 64 indices per row, and no attention sink. The setting
is cached for the process. It applies to any matching sparse prefill call,
including calls with per-row `topk_length`. Pass the original query heads
without padding to 64 to select this path. If WIPC cannot launch, the
standard H16/H32 kernel supports the same 64-wide index tiles.

See `tests/test_flash_mla_sparse_prefill.py` for a complete example.

## When you encounter issues
If you encounter bugs, please open a GitHub Issue!

## Acknowledgement

FlashMLA is inspired by [FlashAttention 2&3](https://github.com/dao-AILab/flash-attention/) and [cutlass](https://github.com/nvidia/cutlass) projects.
