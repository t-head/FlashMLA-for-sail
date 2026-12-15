# FlashMLA 2.1.0 for PPU

## Introduction

FlashMLA 2.1.0 is an efficient MLA kernel designed specifically for PPUs, powering the DeepSeek-V4 models.

This repository contains the following implementations:

**Sparse Attention Kernels**

*These kernels power DeepSeek Sparse Attention (DSA), as introduced in [this paper](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)*

- Token-level sparse attention for the prefill stage, with BF16 KV cache
- Token-level sparse attention for the decoding stage,with BF16 / FP8 / FP4 KV cache
- Token-level sparse attention with native FP8

**Dense Attention Kernels**

- Dense attention for the decoding stage with BF16 KV cache

**Attention Warp Interleave Kernels**

- Added an optimized BF16 Warp Interleave kernel for dense decode, sparse decode and sparse prefill on 810E and M890. The kernel partitions all warps into two warp groups and interleaves their execution to overlap softmax computation with QK/PV GEMM operations. 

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

### Fused FP8 Mega decode

`flash_mla.fused_norm_rope_attn_rope_cast.decode(..., use_fp8_compute=True)`
selects fused E4M3 QK/PV on PPU0015/M890P. With the flag omitted, only
V3.2 D576 queries stored as 3D `torch.float8_e4m3fn` or `torch.uint8` tensors
select native FP8. BF16 queries default to BF16 compute. Explicit `False`
requires BF16 Q. The FP8 output layout and natural-log LSE follow the
existing Mega API.

The D512 path supports 64/128 Q heads, RoPE64, optional Q RMSNorm,
attention sinks, separate paged SWA/sparse pools and per-query lengths.
Both pools use raw E4M3 rows with shape `[pages, page_size, 1, 512]`, as in
the existing native FP8 attention API. Each pool's index width is
rounded up to 64; the combined padded width must be at most 2176. KV page
bases and strides must be aligned to 16 bytes. FP4 extra KV is rejected.
Prefill continues to use the existing implementation.

On M890P, native H64 verify selects the optimized schedule by default.
Eligible SWA128 plus top-512 and standalone SWA128 shapes use FP16 PV accumulation.

For D512, input quantization uses scalar `q_scale` and `kv_scale`, both
defaulting to 1.0. Both KV pools share the same `kv_scale`; tensor/block scales
are unsupported. After BF16-rounded RoPE, Q is divided by `q_scale` and cast
to E4M3 on chip. Optional RMSNorm is a per-head score multiplier, separate
from quantization. QK uses `sm_scale * q_scale * kv_scale`, and PV output is
multiplied by `kv_scale`. Softmax exponentiation, denominators and QK accumulation
use FP32. The same kernel applies inverse RoPE to O and emits the WV-group-permuted FP8 output
with per-32 packed scales. No intermediate Q/KV/O tensor is written to HBM.

The V3.2 D576 path supports 8 or 64 heads, permuted BF16 Q with
16-byte-aligned rows, and one paged legacy KV cache with shape
`[pages, page_size, 1, 656]` stored as E4M3 or uint8. KV pages must be
nonoverlapping with 16-byte-aligned bases and strides. Set
`num_per_channels=4096` for row-major FP32 scales per token and WV group.
Pass `False` for `enable_q_norm`, `use_tma_aligned_col_major_sf`,
`round_sf` and `use_packed_ue8m0`. V3.2 supports per-query lengths and
attention sinks. The index width is rounded up to 64 and capped at 2176
padded entries.

For FP8 Q, pass `E4M3(rotated_q / q_scale)` in the same head-major
`[s_q, h_q, 576]` layout as `flash_mla_sparse_quantized_decode_fwd`.
Raw `torch.uint8` bytes are also accepted. Each token must be contiguous,
with a 16-byte-aligned base and a nonoverlapping, 16-byte-aligned stride.
Pass `token_positions` and `cos_sin_cache` as usual. Only BF16 Q uses them
to apply RoPE on chip before division by `q_scale` and E4M3 conversion.

V3.2 applies the cache's stored block scales before dividing by `kv_scale`
and casting the staged KV to E4M3. QK restores both scalar scales once.
PV uses the first 512 KV channels and restores `kv_scale` in the output.
Both QK and PV use FP32 accumulators. Small grids can partition a
query's keys across CTAs. In that case a second kernel combines FP32 partial
outputs and log-sum-exp values, applies the sink once, and quantizes the
result. Each replay reads the current indices and per-query lengths.
In the N64 path, the first KV fetch overlaps Q packing and four
lanes gather each KV row for H8 and H64. Each lane converts one 128-channel
NoPE block with its own scale. When each valid block's scale times the
reciprocal of `kv_scale` is a power of two in `[2^-14, 128]`, packed FP16
multiplication is exact and the warp uses it. Otherwise the warp uses FP32
to avoid serializing two conversion paths. For H64 with at least 512 queries
and TopK up to 256, each lane makes this choice independently to keep the
short loop compact. Both paths requantize to E4M3 once. Complete queries
pack the output directly from PV registers.

To compare V3.2 fused BF16 and FP8 compute on the same 656-byte cache, run
the following command. It times alternating CUDA Graph replays, checks
both paths against sampled CPU FP64 results, and checks replay against
eager execution after changing the inputs. Add `--ragged` to vary lengths
or `--no-sink` to omit the attention sink.

The benchmark counts `2 * heads * valid_keys * (576 + 512)` useful FLOPs
over the timed batch. TFU uses M890P2 reference peaks of 415.3 TFLOPS for
BF16 and 830.6 TFLOPS for FP8. The reported gap is FP8 TFU minus BF16 TFU
in percentage points. Matching BF16 TFU requires a 2x speedup.

```bash
python benchmark/bench_v32_mega_fp8.py --heads 64 8 --tokens 16 128 1024 \
  --topk 640 2048 --out artifacts/mega-v32.json
```

`--scale-mode` selects the KV block scales. `pow2` is the default and rounds
each block's clamped `amax/448` up to a power of two, `exact` uses that
clamped ratio, and `mixed` alternates power-of-two and exact scales per
block.

This is approximate arithmetic. Q and probability quantization can change
outputs, as can the KV requantization in V3.2.
The output scales are part of the existing Mega projection ABI and
are independent of the scalar input quantization contract. Operator tests do not
establish model-level quality or speculative acceptance. Run correctness and
the complete fused-operation benchmark with:

```bash
python -m pytest tests/test_mega_fp8.py -q
python benchmark/bench_mega_fp8.py --out artifacts/mega-fp8.json --profile
```

Eligible fused and non-fused V3.2 calls share a kernel template for
QK, online softmax and PV. The fused path stages a 656-byte paged cache,
while `flash_mla_sparse_quantized_decode_fwd` reads flat E4M3 KV rows of 576
bytes with E4M3 or BF16 Q. The non-fused API returns BF16 output and a
base-2 LSE that is `-inf` on empty rows. Fused decode returns natural-log LSE
and `+inf` on empty rows. The non-fused API selects its kernel automatically.

On SM89 with 39 compute units, fused V3.2 H64 decode can use the same N128
kernel template as non-fused decode. The two paths share QK, online softmax
and PV. On PPU15, the H64 path with E4M3 Q and full N128 tiles streams Q
through a three-slot window. Both paths issue two Q reads between the two
K reads and start loading the first K32 slice of V halfway through
probability computation. They overlap V loads with output rescaling.
Fused decode retains its centered probability calculation, channelwise FP8
output and natural-log LSE.
Fused and non-fused decode share E4M3 Q staging. On PPU15, eligible H64
decode calls with full N128 tiles, no length mask and a 128-byte aligned Q
pointer and token stride use AIU loads when `TopK <= 1024` or
`rows > 2 * TopK`. The vector copy remains the fallback. BF16 Q keeps its
original layout and preparation.

The fused N128 path requires sufficient device resources, one KV pool
and one split on H64 SM89 devices with 39 compute units. The dispatcher
also checks the following conditions.

- A TopK from 256 through 2048 in steps of 64 with E4M3 Q, or from 512
  through 2048 in steps of 128 with BF16 Q, contiguous index rows and no
  `topk_length` tensor.
- Between 1 and 131072 physical KV rows. With E4M3 Q, 131073 through
  262144 rows are also allowed when `slots >= 2 * rows` or
  `full_tile_slots >= ceil(7 * rows / 4)`, where `slots = queries * TopK`
  and `full_tile_slots = queries * 128 * floor(TopK / 128)`. BF16 Q keeps
  the 131072-row upper limit.
- More than 39 queries with E4M3 Q. Let `rows` be the physical KV row
  count and `waves = ceil(queries / 39)`. The usual threshold is
  `waves * 39 * budget_width >= 16384 + rows + margin`. Here
  `budget_width` is `TopK`, or `TopK - 128` when `TopK % 128 == 64`.
  It only accounts for the padded N128 tail cost in the schedule estimate.
  Index reads and reuse slots keep the real width. The missing 64 keys are
  masked and never read out of bounds. For 40 to 78 queries,
  `margin = rows`. For larger batches, `margin = min(ceil(rows / 2), cap)`.
  Each CU can host two CTAs. An odd wave count leaves at least half of the
  final group of CTA slots unused, so the cap is 24576 for odd wave counts
  and 32768 for even wave counts.

  In batches of 40 to 78 queries with `TopK % 128 == 0`, full N128 tiles
  also qualify when `640 <= TopK <= 1280` and the pool has at most
  `32 * TopK` rows for `TopK <= 1024`, or `36 * TopK` rows above `1024`.
- At least 256 queries and `slots >= 4 * rows` with BF16 Q, where
  `slots = queries * TopK`.

Each call or graph replay builds the bitmap from the current indices,
marks valid KV rows and converts only the selected 656-byte rows to
576-byte E4M3 rows. For E4M3 Q with `slots >= 2^22` and
`slots >= 40 * rows`, the first pass marks `16 * rows` index entries.
If every physical row is covered, only the remaining bitmap marking pass
is skipped and attention still reads all corresponding indices. Otherwise
marking continues. The early-stop flag borrows the flat
buffer, so temporary storage does not grow. Each flat workspace is sized
by the actual row count as `576 * rows + 4 * ceil(rows / 32)` bytes,
at most 72 MiB plus 16 KiB for up to 131072 rows and 144 MiB plus
32 KiB for larger pools. The CTA bitmap selects between 16 KiB and
32 KiB capacities. For E4M3 Q on devices that support 1024 threads per
block, pools of 65536 through 131072 rows use a 39x1024 mark grid when a
single mark call size is below 2^20 slots and 78x1024 otherwise. Pools of
131073 through 262144 rows keep 78x1024, and all other cases fall back to
128x256.
Index reads are vectorized for aligned contiguous rows and scalar for
shifted views. Eight lanes convert each row: every lane converts four
16-byte NoPE vectors, one per 128-channel block, and one 8-channel BF16
RoPE segment, reading the four FP32 scales in one float4 load. NoPE
conversion uses the exact power-of-two FP16 path where applicable and
FP32 otherwise.
For E4M3 Q pools of 131072 through 262144 KV rows and a TopK multiple of
128, the existing fused N128 reuse path interleaves each thread's 16-byte
asynchronous copies between two gather rows, with the same QK, PV and workspace.

On SM89 with 39 compute units, fused E4M3 Q decode still checks the N128
reuse path first with the same reuse threshold. When that path does not
apply, non-reuse fused decode and flat-cache non-fused decode share a tail
schedule for single-pool D576 H64 E4M3 Q with contiguous Q and indices, no
length tensor, 65536 through 262144 KV rows and TopK from 512 through 2048
in steps of 64. A batch with 78 or 156 prefix queries plus a non-zero tail
launches the prefix unsplit and runs the tail through the existing
small-batch split and merge kernels, which write directly to the output
and LSE slices. Only the tail allocates split workspace. Fused decode
splits a tail of up to 8 queries for TopK below 1024 and up to 19 queries
for TopK of 1024 or more. Non-fused decode splits up to 19 trailing
queries for both prefixes at TopK of 1536 or more, except a 156-query
prefix with 9 through 19 trailing queries on pools below 131072 rows needs
TopK of 1600 or more. With a 78-query prefix, it also splits up to 8
trailing queries for TopK from 1024 through 1472.
The earlier two-way split for 79 through 97 queries at TopK 1792, 1920 and
2048 splits direct-read KV into two equal parts, uses about 19.8 to 24.3
MiB of temporary workspace, and remains as the fused fallback when neither
the N128 reuse path nor the tail schedule applies.

The non-fused API reuses the N128 resident-Q kernel on SM89 with 39 compute
units for single-pool H64 decode dispatches that use one split, with
contiguous, aligned Q/KV/output, when there are more than 39 queries and
the KV pool fits the gather cache budget.
BF16 Q uses this kernel for TopK 256 through 2048 in steps of 64. E4M3 Q
uses it for TopK 256, 320, 384 and 448, and for widths ending in a 64-key
tail through TopK 1984. Each partial tile reads only the actual index row
and masks the 64 missing keys. E4M3 Q can also share the N128 kernel with
fused decode in one additional large-pool case. For contiguous, aligned
D576 H64 non-fused E4M3 decode dispatches with 39 compute units, one KV
pool, one split, one query per request, LSE output and no maxima, a KV pool
beyond four times the L2 cache size is eligible when there is no
`topk_length` tensor, TopK is from 256 through 2048 in steps of 64, and the
pool has 131073 through 262144 physical rows. KV rows are already converted
to 576 bytes, so no slot-reuse threshold applies.
Outside the shared tail schedule above, other E4M3 Q cases keep their
existing schedule. Other eligible BF16 Q calls with TopK of at least 512
share the fused N64 main loop starting at 78 queries. At TopK 128, both Q
types use the shared loop starting at 624 queries (16 waves). Smaller
batches and H8 continue to use their existing kernels.

In the shared V3.2 H64 loop, one thread per head computes the normalization
factor, including the optional attention sink. The existing final CTA
barrier publishes these factors to all PV warps. For eligible power-of-two
scales, fused decode reads each 128-channel NoPE block in eight 16-byte
chunks before writing it back. H64 with at least 512 queries and TopK at
most 256 keeps its four-way unroll. Smaller head tiles and V4.1 keep their
original per-lane normalization.

```bash
python benchmark/bench_v32_native_fp8_decode.py --q-bf16 --heads 64 \
  --tokens 128 2048 --topk 128 640 704 2048 \
  --out artifacts/native-v32.json
```

Omit `--q-bf16` to benchmark E4M3 Q.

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

See `tests/test_flash_mla_sparse_prefill.py` for a complete example.

## When you encounter issues
If you encounter bugs, please open a GitHub Issue!

## Acknowledgement

FlashMLA is inspired by [FlashAttention 2&3](https://github.com/dao-AILab/flash-attention/) and [cutlass](https://github.com/nvidia/cutlass) projects.
