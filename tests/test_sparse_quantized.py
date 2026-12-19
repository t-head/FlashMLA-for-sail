"""Sparse quantized API contracts: prefill, paged verify and graph replay.

The current backend uses native Q8/KV8/P8 computation.

Use the FP64 oracle for output error, finite values and empty-row semantics.
Numerical LSE proximity is deliberately not an acceptance criterion.
"""

import math
import os
import subprocess
import sys

import pytest
import torch

import flash_mla

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="PPU1.5 native FP8 requires sm89 compatibility",
)


def quantized_attention(kind, q, kv, indices, *, sm_scale=None, **kwargs):
    call = {
        "prefill": flash_mla.flash_mla_sparse_quantized_fwd,
        "decode": flash_mla.flash_mla_sparse_quantized_decode_fwd,
    }[kind]
    scale = q.shape[-1] ** -0.5 if sm_scale is None else sm_scale
    return call(q, kv, indices, scale, **kwargs)


@pytest.mark.parametrize(
    "heads,batch,width",
    [(16, b, w) for b in (3, 8, 17, 32) for w in (512, 640, 704, 768)]
    + [(64, b, w) for b in (1, 3, 8, 17, 32) for w in (128, 192, 640, 704)],
)
def test_short_decode_partitions(heads, batch, width):
    """Split tails, empty partitions and graph updates preserve both API contracts."""
    torch.manual_seed(934 + batch + width)
    q = torch.randn(batch, heads, 512, device="cuda").to(torch.float8_e4m3fn)
    kv = torch.randn(2112, 1, 512, device="cuda").to(torch.float8_e4m3fn)
    ids = torch.randint(len(kv), (batch, 1, width), device="cuda", dtype=torch.int32)
    ids[:, :, 13::29] = -1
    ids[:, :, 19::31] = torch.iinfo(torch.int32).max
    lengths = torch.tensor(([0, 65, width, width - 1] * batch)[:batch],
                           device="cuda", dtype=torch.int32)
    # With one request, the first and last row coincide. Exercise a live list
    # before the graph update below turns that same row into an empty list.
    if batch == 1:
        lengths.fill_(width)
    sink = torch.randn(heads, device="cuda")
    out = torch.empty_like(q, dtype=torch.bfloat16)
    config = flash_mla.QuantizedAttentionConfig(q_scale=0.25, kv_scale=2.0)

    def flat():
        return quantized_attention("decode", q, kv, ids, quantization=config,
                                   attn_sink=sink, topk_length=lengths, out=out)

    check(flat(), reference(q, kv, ids, 0.25, 2.0, lengths, sink))
    graph, result = capture(flat)
    ids[:, :, -65:] = 7
    lengths[0] = width
    lengths[-1] = 0
    graph.replay()
    check(result, reference(q, kv, ids, 0.25, 2.0, lengths, sink))

    meta = flash_mla.get_mla_metadata()[0]

    def paged():
        return flash_mla.flash_mla_with_kvcache(
            q=q.unsqueeze(1), k_cache=kv.reshape(-1, 64, 1, 512),
            block_table=None, cache_seqlens=None, head_dim_v=512,
            tile_scheduler_metadata=meta, indices=ids, is_fp8_kvcache=True,
            attn_sink=sink, topk_length=lengths, out=out.unsqueeze(1),
        )

    check(paged(), reference(q, kv, ids, lengths=lengths, sink=sink), natural_lse=True)
    graph, result = capture(paged)
    q.copy_(-torch.ones_like(q.float()))
    kv.copy_(torch.ones_like(kv.float()))
    ids.fill_(-1)
    ids[1:, 0, 0] = 7
    lengths.fill_(width)
    graph.replay()
    check(result, reference(q, kv, ids, lengths=lengths, sink=sink), natural_lse=True)


@pytest.mark.parametrize("paged", [False, True])
def test_short_h16_decode_scattered_pool(paged):
    """Wide gathers preserve masks and output/LSE contracts for large KV pools."""
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    batch, dim, width = 2 * properties.multi_processor_count, 512, 640
    rows = ((batch + 1) * properties.L2_cache_size // dim + 63) // 64 * 64
    torch.manual_seed(814)
    q = torch.randn(batch, 16, dim, device="cuda").to(torch.float8_e4m3fn)
    kv = torch.empty(rows, 1, dim, device="cuda", dtype=q.dtype)
    # Finite E4M3 values without a second full-size floating-point allocation.
    kv.view(torch.uint8).random_(40, 72)
    ids = torch.randint(rows, (batch, 1, width), device="cuda", dtype=torch.int32)
    ids[:, :, 17::37] = -1
    lengths = torch.full((batch,), width - 1, device="cuda", dtype=torch.int32)
    lengths[::3] = 0
    sink = torch.randn(16, device="cuda")
    if paged:
        result = flash_mla.flash_mla_with_kvcache(
            q=q.unsqueeze(1), k_cache=kv.reshape(-1, 64, 1, dim),
            block_table=None, cache_seqlens=None, head_dim_v=dim,
            tile_scheduler_metadata=flash_mla.get_mla_metadata()[0], indices=ids,
            is_fp8_kvcache=True, attn_sink=sink, topk_length=lengths,
        )
        expected = reference(q, kv, ids, lengths=lengths, sink=sink)
    else:
        result = quantized_attention(
            "decode", q, kv, ids, attn_sink=sink, topk_length=lengths,
            quantization=flash_mla.QuantizedAttentionConfig(q_scale=0.25, kv_scale=2.0),
        )
        expected = reference(q, kv, ids, 0.25, 2.0, lengths, sink)
    check(result, expected, natural_lse=paged)


def inputs(heads=64, dim=576, bf16=False):
    torch.manual_seed(771)
    dtype = torch.bfloat16 if bf16 else torch.float8_e4m3fn
    q = (torch.randn(5, heads, dim, device="cuda") * 0.3).to(dtype)
    kv = (torch.randn(193, 1, dim, device="cuda") * 0.3).to(dtype)
    ids = torch.randint(193, (5, 1, 128), device="cuda", dtype=torch.int32)
    ids[0] = -1
    ids[1, :, 3::7] = 193
    ids[2, :, 5::11] = torch.iinfo(torch.int32).min
    ids[3, :, 1::19] = torch.iinfo(torch.int32).max
    return q, kv, ids


def reference(q, kv, ids, qs=1.0, ks=1.0, lengths=None, sink=None, scale=None):
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    q = q.float().clamp(-448, 448).to(torch.float8_e4m3fn).double() * qs
    kv = (
        kv.reshape(-1, q.shape[-1])
        .float()
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
        .double()
        * ks
    )
    ids = ids.reshape(len(q), -1)
    outputs, lses = [], []
    # Bound the gathered KV allocation for large verify batches.
    for start in range(0, len(q), 4):
        ix = ids[start : start + 4]
        valid = (ix >= 0) & (ix < len(kv))
        if lengths is not None:
            valid &= (
                torch.arange(ids.shape[-1], device=ids.device)
                < lengths[start : start + 4, None]
            )
        selected = kv[ix.long().clamp(0, len(kv) - 1)]
        scores = torch.bmm(q[start : start + 4], selected.transpose(1, 2)) * scale
        scores.masked_fill_(~valid[:, None], -math.inf)
        lse = torch.logsumexp(scores, -1)
        denominator = lse if sink is None else torch.logaddexp(lse, sink.double())
        weights = torch.exp(scores - denominator[..., None]).nan_to_num()
        outputs.append(torch.bmm(weights, selected[:, :, :512]))
        lses.append(lse / math.log(2))
    return torch.cat(outputs), torch.cat(lses)


def check(result, expected, natural_lse=False):
    want, reference_lse = expected
    out, lse = result[0], result[-1]
    if natural_lse:
        out = out.flatten(0, 1)
        lse = lse.transpose(1, 2).flatten(0, 1)
    assert out.shape == want.shape and lse.shape == reference_lse.shape
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    assert torch.isfinite(out).all()
    error = (out.double() - want).norm() / want.norm().clamp_min(1e-12)
    assert error < 0.04, f"output relative L2: {error.item():.6f}"
    finite = torch.isfinite(reference_lse)
    assert torch.isfinite(lse[finite]).all()
    is_empty_lse = torch.isposinf if natural_lse else torch.isneginf
    assert is_empty_lse(lse[~finite]).all() and (out[~finite] == 0).all()


def capture(call):
    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    torch.cuda.empty_cache()
    return graph, result


@pytest.mark.parametrize("kind", ["prefill", "decode"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_native_fp8_profiling(kind, enabled, bf16):
    env = dict(os.environ, PPU_LIB_PERF_INSTRUMENT=str(int(enabled)),
               PPU_LIB_SHOW_PARAMS=str(int(enabled)))
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    script = f"""
import runpy
import torch
scope = runpy.run_path({__file__!r})
q, kv, ids = scope["inputs"](bf16={bf16})
if {kind!r} == "decode":
    kv = kv.to(torch.float8_e4m3fn)
lengths = torch.tensor([0, 1, 65, 128, 127], device="cuda", dtype=torch.int32)
sink = torch.zeros(q.shape[1], device="cuda")
def call():
    return scope["quantized_attention"]({kind!r}, q, kv, ids,
                                         topk_length=lengths, attn_sink=sink)
scope["check"](call(), scope["reference"](q, kv, ids, lengths=lengths, sink=sink))
graph, result = scope["capture"](call)
lengths.fill_(128)
ids[0, 0, 0] = 7
graph.replay()
scope["check"](result, scope["reference"](q, kv, ids, lengths=lengths, sink=sink))
"""
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    labels = [line for line in result.stdout.splitlines() if line.startswith("[MLA]")]
    assert len(labels) == (5 if enabled else 0), result.stdout
    expected = [f"sparse:{kind}", "is_fp8:1", "topk:128", "seqlen_q:5",
                "seqlen_k:193", "num_heads:64", "num_heads_kv:1", "head_dim:576",
                "head_dim_v:512", f"dtype:{'bf16' if bf16 else 'fp8'}",
                "have_attn_sink:1", "topk_len:[0,1,65,128,127]"]
    for label in labels:
        assert all(field in label for field in expected), label


@pytest.mark.parametrize("heads", [1, 6, 12, 24, 31, 33, 48, 63, 65, 96])
@pytest.mark.parametrize("dim", [512, 576])
@pytest.mark.parametrize("kind", ["prefill", "decode", "paged"])
@pytest.mark.parametrize("bf16_query", [False, True])
def test_partial_head_tiles(heads, dim, kind, bf16_query):
    """Real head counts preserve masks, output bounds and graph replay."""
    torch.manual_seed(481 + heads)
    q = (torch.randn(5, heads, dim, device="cuda") * 0.3).to(
        torch.bfloat16 if bf16_query else torch.float8_e4m3fn
    )
    if bf16_query and kind == "prefill":
        # The reused WS loader must also honor the prefill API's strided Q.
        q = q.transpose(0, 1).contiguous().transpose(0, 1)
    kv = (torch.randn(2176, 1, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    sink = torch.randn(heads, device="cuda")
    # Guard both ends of the caller-owned output against an unmasked head tail.
    storage = torch.full((5 * heads * 512 + 128,), 8.5, device="cuda", dtype=torch.bfloat16)
    output = storage[64:-64].view(5, heads, 512)
    # The decode bitmap shares storage above index 2047. Prefill's wider
    # 2176-key contract must retain a path with a separate index region.
    for width in ([128, 640, 2048, 2176] if kind == "prefill" else [128, 2048]):
        ids = torch.randint(len(kv), (5, 1, width), device="cuda", dtype=torch.int32)
        ids[:, :, 13::29] = -1
        ids[:, :, 19::31] = torch.iinfo(torch.int32).max
        lengths = torch.tensor([0, 1, 65, width, width - 1], device="cuda", dtype=torch.int32)

        def call():
            if kind == "paged":
                return flash_mla.flash_mla_with_kvcache(
                    q=q[:, None], k_cache=kv.view(-1, 64, 1, dim),
                    block_table=None, cache_seqlens=None, head_dim_v=512,
                    tile_scheduler_metadata=flash_mla.get_mla_metadata()[0],
                    indices=ids, is_fp8_kvcache=True, attn_sink=sink,
                    topk_length=lengths, out=output[:, None],
                    softmax_scale=dim**-0.5,
                )
            return quantized_attention(kind, q, kv, ids, attn_sink=sink,
                                       topk_length=lengths, out=output)

        expected = reference(q, kv, ids, lengths=lengths, sink=sink)
        check(call(), expected, natural_lse=kind == "paged")
        graph, result = capture(call)
        lengths[0] = width
        lengths[-1] = 0
        ids[:, :, -65:] = 7
        graph.replay()
        check(result, reference(q, kv, ids, lengths=lengths, sink=sink),
              natural_lse=kind == "paged")
        assert (storage[:64] == 8.5).all() and (storage[-64:] == 8.5).all()


@pytest.mark.parametrize("heads", [16, 64])
@pytest.mark.parametrize("dim", [512, 576])
def test_decode_masks_scales_graph(heads, dim):
    q, kv, ids = inputs(heads, dim)

    config = flash_mla.QuantizedAttentionConfig(
        q_scale=0.25,
        kv_scale=2.0,
    )

    def call():
        return quantized_attention("decode", q, kv, ids, quantization=config)

    check(call(), reference(q, kv, ids, 0.25, 2.0))
    graph, result = capture(call)
    graph.replay()
    check(result, reference(q, kv, ids, 0.25, 2.0))
    # Invalid zero-filled keys must not dominate strongly negative valid logits.
    q.copy_(-torch.ones_like(q.float()))
    kv.copy_(torch.ones_like(kv.float()))
    ids.fill_(-1)
    ids[1:, 0, 0] = 7
    graph.replay()
    check(result, reference(q, kv, ids, 0.25, 2.0))


@pytest.mark.parametrize(
    "heads,dim,bf16",
    [
        (16, 512, True),
        (16, 512, False),
        (32, 512, False),
        (64, 512, False),
        (64, 576, False),
        (128, 576, True),
    ],
)
def test_prefill_lengths_sink_preallocated(heads, dim, bf16):
    q, kv, ids = inputs(heads, dim, bf16)
    if bf16:
        q = q.transpose(0, 1).contiguous().transpose(0, 1)
    lengths = torch.tensor([0, 1, 125, 64, 128], device="cuda", dtype=torch.int32)
    sink = torch.linspace(-3, 3, heads, device="cuda")
    sink[0], sink[-1] = -math.inf, math.inf
    out = torch.empty((5, heads, 512), device="cuda", dtype=torch.bfloat16)
    result = quantized_attention(
        "prefill",
        q,
        kv,
        ids,
        quantization=flash_mla.QuantizedAttentionConfig(
            q_scale=0.25,
            kv_scale=2.0,
        ),
        attn_sink=sink,
        topk_length=lengths,
        out=out,
    )
    assert result[0].data_ptr() == out.data_ptr()
    check(result, reference(q, kv, ids, 0.25, 2.0, lengths, sink))


@pytest.mark.parametrize(
    "queries,width", [(3, 64), (17, 128), (64, 640), (257, 640), (257, 2048)]
)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("heads", [16, 64])
def test_prefill_bf16_q_staging(queries, width, strided, heads):
    """Direct Q staging and the strided fallback retain masks and graph updates."""
    torch.manual_seed(9800 + queries + width)
    q = torch.randn(queries, heads, 512, device="cuda", dtype=torch.bfloat16)
    if strided:
        q = q.transpose(0, 1).contiguous().transpose(0, 1)
    kv = torch.randn(777, 1, 512, device="cuda").to(torch.float8_e4m3fn)
    ids = torch.randint(len(kv), (queries, 1, width), device="cuda", dtype=torch.int32)
    ids[:, :, 3::31] = -1
    ids[:, :, 9::47] = torch.iinfo(torch.int32).max
    lengths = torch.full((queries,), width - 3, device="cuda", dtype=torch.int32)
    lengths[0], lengths[1] = 0, 1
    sink = torch.randn(heads, device="cuda")
    sink[0], sink[-1] = -math.inf, math.inf
    out = torch.empty(q.shape, device="cuda", dtype=torch.bfloat16)
    config = flash_mla.QuantizedAttentionConfig(q_scale=0.25, kv_scale=2.0)

    def call(value=q, compute_aux=True):
        return quantized_attention(
            "prefill", value, kv, ids, quantization=config, attn_sink=sink,
            topk_length=lengths, out=out, compute_aux=compute_aux,
        )

    result = call()
    assert result[0].data_ptr() == out.data_ptr()
    check(result, reference(q, kv, ids, 0.25, 2.0, lengths, sink))
    expected = result[0].clone()
    noaux = call(compute_aux=False)
    assert noaux[1].numel() == noaux[2].numel() == 0
    torch.testing.assert_close(noaux[0], expected, rtol=0, atol=0)
    q8_result = call(q.to(torch.float8_e4m3fn).contiguous())
    check(q8_result, reference(q, kv, ids, 0.25, 2.0, lengths, sink))
    if heads == 16 or not strided:
        # Direct staging uses the same arithmetic as explicit Q8 input.
        # Strided H64 retains the generic kernel, with its own accumulation
        # order; validate both kernels against the oracle above.
        q8 = q8_result[0]
        difference = (expected.float() - q8.float()).norm() / q8.float().norm().clamp_min(1e-12)
        assert difference < 1e-3

    graph, result = capture(call)
    q.copy_(torch.randn_like(q))
    ids[:, :, 1:5] = 11
    lengths[0], lengths[-1] = width, 0
    graph.replay()
    check(result, reference(q, kv, ids, 0.25, 2.0, lengths, sink))


@pytest.mark.parametrize("kind", ["decode", "prefill"])
def test_uint8_empty_and_optional_statistics(kind):
    q, kv, ids = inputs()
    plain = quantized_attention(kind, q, kv, ids)
    packed = quantized_attention(kind, q.view(torch.uint8), kv.view(torch.uint8), ids)
    torch.testing.assert_close(plain[0], packed[0], atol=0, rtol=0)
    assert quantized_attention(kind, q[:0], kv, ids[:0])[0].shape == (0, 64, 512)
    if kind == "prefill":
        noaux = quantized_attention(kind, q, kv, ids, compute_aux=False)
        assert noaux[1].numel() == noaux[2].numel() == 0
        torch.testing.assert_close(noaux[0], plain[0], atol=0, rtol=0)


@pytest.mark.parametrize("dim", [512, 576])
@pytest.mark.parametrize(
    "path",
    [
        "prefill_half",
        "prefill_full",
        "prefill_h16_window",
        "prefill_h16_sparse",
        "decode",
    ],
)
def test_ws_value_column_order(path, dim):
    """One valid key exposes V fragment permutations without softmax error."""
    cu = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    decode = path == "decode"
    small_heads = decode or path.startswith("prefill_h16")
    queries = 2 * cu if small_heads else (cu if path == "prefill_full" else 1)
    heads = 16 if small_heads else 64
    width = 2048 if decode else (640 if path == "prefill_h16_sparse" else 128)
    q = torch.zeros(queries, heads, dim, device="cuda", dtype=torch.float8_e4m3fn)
    # Different values in adjacent columns and N16 fragments make a swapped
    # byte, fragment or packed output pair observable in the final output.
    kv = torch.linspace(-4, 4, dim, device="cuda").to(q.dtype).reshape(1, 1, dim)
    ids = torch.full((queries, 1, width), -1, device="cuda", dtype=torch.int32)
    ids[:, :, 0] = 0

    def call():
        return quantized_attention("decode" if decode else "prefill", q, kv, ids)

    graph, result = capture(call)
    for sign in (1, -1):
        kv.copy_(
            (sign * torch.linspace(-4, 4, dim, device="cuda"))
            .to(q.dtype)
            .reshape_as(kv)
        )
        graph.replay()
        expected = kv[0, 0, :512].to(torch.bfloat16).expand_as(result[0])
        torch.testing.assert_close(result[0], expected, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["decode", "prefill"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("q_scale", 0.0),
        ("kv_scale", -1.0),
        ("q_scale", math.nan),
        ("sm_scale", math.inf),
    ],
)
def test_invalid_scale_rejected(kind, field, value):
    q, kv, ids = inputs()
    config = flash_mla.QuantizedAttentionConfig()
    scale = q.shape[-1] ** -0.5
    if field == "sm_scale":
        scale = value
    else:
        setattr(config, field, value)
    with pytest.raises(RuntimeError, match="finite and positive"):
        quantized_attention(kind, q, kv, ids, sm_scale=scale, quantization=config)


@pytest.mark.parametrize("kind", ["decode", "prefill"])
@pytest.mark.parametrize(
    "q_scale,kv_scale,sm_scale",
    [
        (1e20, 1e20, 1.0),  # Individually representable, but their product overflows.
        (1e-30, 1e-30, 1.0),  # The combined QK scale underflows.
        (1e-100, 1e100, 1.0),  # QK is representable; the output scale is not.
        (1e100, 1e-100, 1.0),
        (1.0, 1.0, 1e100),
        (1.0, 1.0, 1e-100),
    ],
)
def test_unrepresentable_kernel_scales_rejected(kind, q_scale, kv_scale, sm_scale):
    q, kv, ids = inputs()
    config = flash_mla.QuantizedAttentionConfig(q_scale=q_scale, kv_scale=kv_scale)
    with pytest.raises(RuntimeError, match="FP32 normal range"):
        quantized_attention(kind, q, kv, ids, sm_scale=sm_scale, quantization=config)
    torch.cuda.synchronize()


@pytest.mark.parametrize("kind", ["decode", "prefill"])
def test_invalid_inputs(kind):
    q, kv, ids = inputs()
    bad_q = q.transpose(0, 1).contiguous().transpose(0, 1)
    for query, cache in ((q[0], kv), (q, kv[:0]), (q, kv.cpu()), (bad_q, kv)):
        with pytest.raises(RuntimeError):
            quantized_attention(kind, query, cache, ids)


@pytest.mark.parametrize("kind", ["prefill", "decode"])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.uint8])
@pytest.mark.parametrize("offset", [1, 16])
def test_kv_storage_offset_alignment(kind, dtype, offset):
    q, kv, ids = inputs()
    kv = kv.view(dtype)
    backing = torch.empty(kv.numel() + offset, device=kv.device, dtype=dtype)
    shifted = backing[offset:].view_as(kv)
    shifted.copy_(kv)
    assert shifted.is_contiguous()
    if offset % 16:
        with pytest.raises(RuntimeError, match="16-byte aligned"):
            quantized_attention(kind, q, shifted, ids)
        torch.cuda.synchronize()  # Rejection must not enqueue a faulting kernel.
    else:
        torch.testing.assert_close(
            quantized_attention(kind, q, shifted, ids)[0],
            quantized_attention(kind, q, kv, ids)[0],
            atol=0,
            rtol=0,
        )


@pytest.mark.parametrize(
    "kind", ["prefill", "decode", "paged", "paged_extra", "paged_extra_merge"]
)
@pytest.mark.parametrize("offset", [1, 2, 4, 8])
def test_output_storage_offset_alignment(kind, offset):
    # D576 extra KV uses two pool launches and the backend merge.
    dim = 576 if kind == "paged_extra_merge" else 512
    q, kv, ids = inputs(heads=8, dim=dim)
    q, ids = q[:4], ids[:4]
    # W2048 also covers uint4 output stores in the split-KV merge.
    if kind == "decode":
        ids = ids.repeat(1, 1, 16)
    shape = (4, 8, 512)
    backing = torch.full(
        (math.prod(shape) + offset + 8,), -123.0, device="cuda", dtype=torch.bfloat16
    )
    out = backing[offset : offset + math.prod(shape)].view(shape)

    def call(output):
        if kind in ("prefill", "decode"):
            return quantized_attention(kind, q, kv, ids, out=output)
        has_extra = kind in ("paged_extra", "paged_extra_merge")
        return flash_mla.flash_mla_with_kvcache(
            q.view(2, 2, 8, dim),
            kv[:, None],
            None,
            None,
            512,
            flash_mla.FlashMLASchedMeta(),
            indices=ids.view(2, 2, -1),
            out=None if output is None else output.view(2, 2, 8, 512),
            extra_k_cache=kv[:, None] if has_extra else None,
            extra_indices_in_kvcache=ids.view(2, 2, -1) if has_extra else None,
        )

    assert out.is_contiguous()
    if out.data_ptr() % 16:
        with pytest.raises(RuntimeError, match="out must be 16-byte aligned"):
            call(out)
        torch.cuda.synchronize()
    else:
        actual = call(out)[0]
        assert actual.data_ptr() == out.data_ptr()
        torch.testing.assert_close(actual, call(None)[0], atol=0, rtol=0)
    assert (backing[:offset] == -123).all() and (backing[-8:] == -123).all()


# Exercise each automatic pipeline boundary and trusted-index contract without
# repeating their full Cartesian product. Grid sizes follow the device CU count.
@pytest.mark.parametrize(
    "grid,width,trusted",
    [
        ("one", 64, False),
        ("one", 128, False),
        ("large", 192, False),
        ("large", 192, True),
        ("half", 512, False),
        ("half_next", 512, False),
        ("cu", 512, False),
        ("cu_next", 512, False),
        ("large", 2176, False),
        ("one", 128, True),
        ("half_next", 512, True),
        ("cu_next", 512, True),
        ("large", 2176, True),
    ],
)
@pytest.mark.parametrize("heads,dim", [(16, 512), (64, 512), (64, 576)])
def test_pipeline_boundaries_graph_updates(grid, width, trusted, heads, dim):
    cu = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    queries = {
        "one": 1,
        "half": max(1, cu // 2),
        "half_next": cu // 2 + 1,
        "cu": cu,
        "cu_next": cu + 1,
        "large": 2 * cu,
    }[grid]
    torch.manual_seed(4813)
    q = (torch.randn(queries, heads, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    kv = (torch.randn(257, 1, dim, device="cuda") * 0.3).to(q.dtype)
    ids = torch.randint(257, (queries, 1, width), device="cuda", dtype=torch.int32)
    lengths = (
        torch.arange(queries, device="cuda", dtype=torch.int32)
        .mul(71)
        .remainder(width + 1)
    )
    lengths[-1] = width
    if trusted:
        ids.masked_fill_(
            torch.arange(width, device="cuda") >= lengths[:, None, None], -1
        )
    else:
        ids[:, :, 31::47] = torch.iinfo(torch.int32).min
        if queries > 1:
            ids[0] = -1
    sink = torch.linspace(-3, 3, heads, device="cuda")
    sink[0], sink[-1] = -math.inf, math.inf

    def call():
        return quantized_attention(
            "prefill",
            q,
            kv,
            ids,
            quantization=flash_mla.QuantizedAttentionConfig(
                q_scale=0.25,
                kv_scale=2.0,
            ),
            topk_length=lengths,
            attn_sink=sink,
            trusted_full_topk=trusted,
        )

    check(call(), reference(q, kv, ids, 0.25, 2.0, lengths, sink))
    graph, result = capture(call)
    # Refresh all captured operands; no Q/indices or pipeline state may be stale.
    q.copy_((torch.randn_like(q.float()) * 0.8).to(q.dtype))
    kv.copy_((torch.randn_like(kv.float()) * 0.8).to(kv.dtype))
    ids.copy_(torch.randint(257, ids.shape, device="cuda", dtype=ids.dtype))
    lengths.fill_(width)
    if not trusted:
        ids[:, :, 63::71] = 257
    graph.replay()
    check(result, reference(q, kv, ids, 0.25, 2.0, lengths, sink))
    if grid == "large" and not trusted:
        plain = quantized_attention("prefill", q, kv, ids)
        noaux = quantized_attention(
            "prefill", q.view(torch.uint8), kv.view(torch.uint8), ids, compute_aux=False
        )
        assert noaux[1].numel() == noaux[2].numel() == 0
        torch.testing.assert_close(noaux[0], plain[0], atol=0, rtol=0)
        graph, noaux = capture(
            lambda: quantized_attention("prefill", q, kv, ids, compute_aux=False)
        )
        q.copy_((torch.randn_like(q.float()) * 0.3).to(q.dtype))
        graph.replay()
        plain = quantized_attention("prefill", q, kv, ids)
        torch.testing.assert_close(noaux[0], plain[0], atol=0, rtol=0)


@pytest.mark.parametrize("heads,dim", [(16, 512), (64, 512), (64, 576)])
@pytest.mark.parametrize("trusted", [False, True])
def test_running_max_rescaling(heads, dim, trusted):
    width = 2176
    # Full-head cases must enter the standard pipeline even on larger devices.
    cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    queries = max(64, 2 * cu)
    q = torch.ones(queries, heads, dim, device="cuda").to(torch.float8_e4m3fn)
    # Later KV tiles repeatedly raise the running maximum. Some rows start
    # empty, contain a single strongly negative score, or stay entirely empty.
    kv = torch.linspace(-1, 1, width, device="cuda").reshape(width, 1, 1)
    kv = kv.expand(width, 1, dim).contiguous().to(torch.float8_e4m3fn)
    ids = (
        torch.arange(width, device="cuda", dtype=torch.int32)
        .repeat(queries, 1)
        .unsqueeze(1)
    )
    ids[0] = -1
    ids[1] = -1
    ids[1, 0, 0] = 0
    ids[2, :, 32:64] = -1
    lengths = torch.full((queries,), width, device="cuda", dtype=torch.int32)
    lengths[3] = width - 3
    if trusted:
        # The certificate applies to every index before topk_length.
        lengths[0] = 0
        lengths[1] = 1
        ids[2] = torch.arange(width, device="cuda", dtype=torch.int32)

    def fn(compute_aux=True):
        return quantized_attention(
            "prefill", q, kv, ids, topk_length=lengths, trusted_full_topk=trusted,
            compute_aux=compute_aux,
        )

    ans = fn()
    check(ans, reference(q, kv, ids, lengths=lengths))
    graph, ans = capture(fn)
    graph.replay()
    torch.cuda.synchronize()
    check(ans, reference(q, kv, ids, lengths=lengths))
    # Compare output-only rescaling after repeated maximum changes and masked tiles.
    noaux = fn(compute_aux=False)
    assert noaux[1].numel() == noaux[2].numel() == 0
    torch.testing.assert_close(noaux[0], ans[0], rtol=0, atol=0)
    q.copy_(-q.float())  # Reverse the maximum progression with the same graph.
    graph.replay()
    torch.cuda.synchronize()
    check(ans, reference(q, kv, ids, lengths=lengths))
    noaux = fn(compute_aux=False)
    torch.testing.assert_close(noaux[0], ans[0], rtol=0, atol=0)


@pytest.mark.parametrize(
    "width,offset,lengths_present",
    [(2176, 0, False), (2176, 1, False), (2176, 0, True), (2176, 1, True),
     (2112, 0, False), (2112, 1, True)],
)
def test_d576_async_staging_storage_and_graph(width, offset, lengths_present):
    cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    queries, heads, dim, kv_rows = max(64, 2 * cu), 64, 576, 257
    torch.manual_seed(2801 + offset + 10 * lengths_present)
    q = (torch.randn(queries, heads, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    kv = (torch.randn(kv_rows, 1, dim, device="cuda") * 0.3).to(q.dtype)
    indices = torch.empty(queries, 1, width, device="cuda", dtype=torch.int32)
    storage = torch.empty(indices.numel() + offset, device="cuda", dtype=torch.int32)
    shifted = storage[offset:].view_as(indices)
    assert shifted.is_contiguous() and shifted.data_ptr() % 16 == offset * 4
    lengths = (torch.full((queries,), width, device="cuda", dtype=torch.int32)
               if lengths_present else None)

    def refresh_indices():
        indices.copy_(torch.randint(kv_rows, indices.shape, device="cuda", dtype=indices.dtype))
        for column, invalid in zip((0, 1, 2, 3), (-1, torch.iinfo(torch.int32).min,
                                                  kv_rows, torch.iinfo(torch.int32).max)):
            indices[:, :, column::71] = invalid
        indices[0] = -1
        # Keep live tokens on both sides of the final N64 tile boundary.
        indices[1, 0, 0] = 7
        indices[2, 0, width - 2:] = 9
        shifted.copy_(indices)

    def call():
        return quantized_attention("prefill", q, kv, shifted,
                                   topk_length=lengths, compute_aux=False)

    def compare(result):
        # Use aligned indices for the auxiliary call and validate against FP64.
        expected = quantized_attention("prefill", q, kv, indices,
                                       topk_length=lengths, compute_aux=True)
        assert result[1].numel() == result[2].numel() == 0
        torch.testing.assert_close(result[0], expected[0], rtol=0, atol=0)
        oracle = reference(q[:4], kv, indices[:4], lengths=lengths[:4] if lengths_present else None)
        check(tuple(t[:4] for t in expected), oracle)

    refresh_indices()
    if lengths is not None:
        lengths[:4] = torch.tensor([0, 1, width - 1, width], device="cuda", dtype=torch.int32)
    compare(call())
    graph, result = capture(call)
    q.copy_((torch.randn_like(q.float()) * 0.4).to(q.dtype))
    kv.copy_((torch.randn_like(kv.float()) * 0.4).to(kv.dtype))
    refresh_indices()
    if lengths is not None:
        lengths[:4] = torch.tensor([width, width - 1, 1, 0], device="cuda", dtype=torch.int32)
    graph.replay()
    compare(result)


@pytest.mark.parametrize("trusted", [False, True])
def test_d576_q_tail_active_tiles_graph(trusted):
    cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    queries, heads, dim, width, kv_rows = max(64, 2 * cu), 64, 576, 512, 257
    torch.manual_seed(15173 + trusted)
    q = (torch.randn(queries, heads, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    kv = (torch.randn(kv_rows, 1, dim, device="cuda") * 0.3).to(q.dtype)
    indices = torch.empty(queries, 1, width, device="cuda", dtype=torch.int32)
    lengths = torch.empty(queries, device="cuda", dtype=torch.int32)
    out = torch.empty(queries, heads, 512, device="cuda", dtype=torch.bfloat16)
    boundaries = [0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 511, 512]
    slots = torch.arange(width, device="cuda")

    def refresh_indices(shift):
        pattern = boundaries[shift:] + boundaries[:shift]
        values = (pattern * ((queries + len(pattern) - 1) // len(pattern)))[:queries]
        lengths.copy_(torch.tensor(values, device="cuda", dtype=torch.int32))
        indices.copy_(torch.randint(kv_rows, indices.shape, device="cuda", dtype=indices.dtype))
        if trusted:
            indices.masked_fill_(slots >= lengths[:, None, None], -1)
        else:
            indices[:, :, 31::47] = torch.iinfo(torch.int32).min
            indices[:, :, 60::79] = kv_rows
            indices[:, :, 11::101] = torch.iinfo(torch.int32).max
            indices[0] = -1

    def call():
        return quantized_attention("prefill", q, kv, indices, topk_length=lengths,
                                   trusted_full_topk=trusted, compute_aux=False, out=out)

    def compare(result):
        expected = quantized_attention("prefill", q, kv, indices, topk_length=lengths,
                                       trusted_full_topk=trusted, compute_aux=True)
        assert result[1].numel() == result[2].numel() == 0
        torch.testing.assert_close(result[0], expected[0], rtol=0, atol=0)
        assert (result[0][lengths == 0] == 0).all()
        sample = slice(0, len(boundaries))
        oracle = reference(q[sample], kv, indices[sample], lengths=lengths[sample])
        check(tuple(t[sample] for t in expected), oracle)

    refresh_indices(0)
    compare(call())
    graph, result = capture(call)
    # Isolate the last fragment and the boundary between resident and streamed Q.
    for shift, (start, stop) in enumerate(((dim - 32, dim), (32, 96)), start=1):
        changed_q = torch.zeros(q.shape, device="cuda", dtype=torch.float32)
        changed_q[..., start:stop] = torch.randn(queries, heads, stop - start, device="cuda") * 0.5
        q.copy_(changed_q.to(q.dtype))
        kv.copy_((torch.randn_like(kv.float()) * 0.4).to(kv.dtype))
        refresh_indices(shift)
        graph.replay()
        compare(result)


@pytest.mark.parametrize("queries", [64, 128])
@pytest.mark.parametrize("dim", [512, 576])
def test_decode_auto_high_query_contract(queries, dim):
    torch.manual_seed(3917)
    q = (torch.randn(queries, 64, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    kv = (torch.randn(193, 1, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    ids = torch.randint(0, 193, (queries, 1, 128), device="cuda", dtype=torch.int32)
    ids[0] = -1
    ids[2, :, 31::47] = torch.iinfo(torch.int32).min
    check(quantized_attention("decode", q, kv, ids), reference(q, kv, ids))


@pytest.mark.parametrize("queries", range(2, 10))
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("shared_history", [False, True])
@pytest.mark.parametrize(
    "query_dtype,flat_queries,dim",
    [
        (torch.float8_e4m3fn, False, 512),
        (torch.float8_e4m3fn, True, 512),
        (torch.bfloat16, False, 512),
        (torch.float8_e4m3fn, False, 576),
        (torch.float8_e4m3fn, True, 576),
        (torch.uint8, False, 576),
        (torch.uint8, True, 576),
    ],
    ids=[
        "q8-grouped",
        "q8-flat",
        "bf16-input",
        "d576-grouped",
        "d576-flat",
        "d576-raw-grouped",
        "d576-raw-flat",
    ],
)
def test_paged_verify_layouts_graph(
    queries, heads, shared_history, query_dtype, flat_queries, dim
):
    torch.manual_seed(14263)
    batch, width = 64, 2048
    value_dtype = torch.float8_e4m3fn if query_dtype == torch.uint8 else query_dtype
    q = (
        (torch.randn(batch, queries, heads, dim, device="cuda") * 0.3)
        .to(value_dtype)
        .view(query_dtype)
    )
    kv = (torch.randn(64, 16, 1, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    indices = torch.randint(
        1024, (batch, queries, width), device="cuda", dtype=torch.int32
    )
    if shared_history:
        indices.copy_(indices[:, :1].expand_as(indices).clone())
    indices[:, :, 17::37] = -1
    indices[0, 0] = -1
    sink = torch.zeros(heads, device="cuda")
    sink[-1] = torch.inf
    scale = 256**-0.5
    out = torch.empty(batch, queries, heads, 512, device="cuda", dtype=torch.bfloat16)

    def call():
        query_axis = 1 if flat_queries else queries
        output, lse = flash_mla.flash_mla_with_kvcache(
            q.reshape(-1, query_axis, heads, dim),
            kv,
            None,
            None,
            512,
            flash_mla.FlashMLASchedMeta(),
            softmax_scale=scale,
            indices=indices.reshape(-1, query_axis, width),
            attn_sink=sink,
            out=out.reshape(-1, query_axis, heads, 512),
        )
        if flat_queries:
            lse = lse.reshape(batch, queries, heads).transpose(1, 2)
        return output.view_as(out), lse

    result = call()
    assert result[0].data_ptr() == out.data_ptr()
    check(
        result,
        reference(
            q.view(value_dtype).flatten(0, 1), kv, indices, sink=sink, scale=scale
        ),
        natural_lse=True,
    )
    graph, result = capture(call)
    q.copy_((torch.randn_like(q.float()) * 0.8).to(value_dtype).view(query_dtype))
    kv.copy_((torch.randn_like(kv.float()) * 0.8).to(kv.dtype))
    # Force disagreement after the first classifier slice, including when
    # capture used shared lists. The graph must re-evaluate this contract.
    indices[:, 1, width // 2] = (indices[:, 0, width // 2] + 1) % 1024
    graph.replay()
    torch.cuda.synchronize()
    check(
        result,
        reference(
            q.view(value_dtype).flatten(0, 1), kv, indices, sink=sink, scale=scale
        ),
        natural_lse=True,
    )
    indices.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert (result[0] == 0).all() and torch.isposinf(result[1]).all()


@pytest.mark.parametrize("heads", [8, 64])
def test_dspark_extra_combines_normalization(heads):
    torch.manual_seed(14863)
    q = (torch.randn(4, 8, heads, 512, device="cuda") * 0.8).to(torch.float8_e4m3fn)
    kv = (torch.randn(64, 16, 1, 512, device="cuda") * 0.8).to(q.dtype)
    extra = (torch.randn(32, 16, 1, 512, device="cuda") * 0.8).to(q.dtype)
    ids = torch.randint(1024, (4, 8, 128), device="cuda", dtype=torch.int32)
    extra_ids = torch.randint(512, (4, 8, 512), device="cuda", dtype=torch.int32)
    ids[0, 0] = -1
    extra_ids[0, 0] = -1
    extra_ids[:, :, 23::43] = -1
    sink = torch.linspace(-2, 2, heads, device="cuda")
    scale = 512**-0.5
    result = flash_mla.flash_mla_with_kvcache(
        q,
        kv,
        None,
        None,
        512,
        flash_mla.FlashMLASchedMeta(),
        softmax_scale=scale,
        indices=ids,
        attn_sink=sink,
        extra_k_cache=extra,
        extra_indices_in_kvcache=extra_ids,
    )
    keys = torch.cat((kv.reshape(-1, 1, 512), extra.reshape(-1, 1, 512)))
    shifted = torch.where(extra_ids >= 0, extra_ids + kv.numel() // 512, -1)
    all_ids = torch.cat((ids, shifted), dim=-1)
    check(
        result,
        reference(q.flatten(0, 1), keys, all_ids, sink=sink, scale=scale),
        natural_lse=True,
    )


@pytest.mark.parametrize("heads,batch,width", [
    (8, 4, 2048), (16, 4, 2048), (32, 4, 2048), (64, 4, 2048), (128, 4, 2048),
    # H64 Sq=4. Exercise KV splits for one batch, a full-wave prefix with
    # a split tail (40 and 80 queries), and a large all-direct grid.
    (64, 1, 2048), (64, 6, 2048), (64, 10, 2048), (64, 20, 2048),
    (64, 80, 2048), (128, 80, 2048), (64, 32, 512), (128, 32, 512),
    (64, 32, 640), (128, 32, 640), (128, 32, 1088), (128, 32, 2112),
])
def test_v32_packed_sparse_mtp(heads, batch, width):
    # Zero logits give an exact mean and log(count). Exercise the whole finite
    # E4M3 range, 128-channel scales, split tails and complete-query launches.
    sq = 4
    codes = torch.arange(256, dtype=torch.uint8)
    codes[(codes & 127) == 127] = 0
    raw = torch.zeros((64, 656), dtype=torch.uint8)
    raw[:, :512] = codes.repeat(2)
    scales = torch.tensor([0.125, 1., 2., 256.], dtype=torch.float32)
    raw[:, 512:528] = scales.view(torch.uint8)
    # Invalid indices must not bring data from row zero into the accumulators.
    raw[0, 512:528] = torch.full((4,), math.nan, dtype=torch.float32).view(torch.uint8)
    cache = raw.cuda().view(torch.float8_e4m3fn).view(1, 64, 1, 656)
    value = raw[0, :512].view(torch.float8_e4m3fn).float() * scales.repeat_interleave(128)
    q = torch.zeros((batch, sq, heads, 576), device="cuda", dtype=torch.bfloat16)
    indices = torch.full((batch, sq, width), -1, dtype=torch.int32, device="cuda")
    metadata, splits = flash_mla.get_mla_metadata()
    for counts in ((0, 1, 63, 65), (width, 32, 64, 0), (1, 1, 1, 1)):
        indices.fill_(-1)
        if (heads == 128 and batch == 32) or (heads == 64 and width == 2048):
            # All query tiles must mask invalid IDs, including the first
            # row beyond the cache and both signed extremes.
            indices[..., 1::4] = 64
            indices[..., 2::4] = torch.iinfo(torch.int32).min
            indices[..., 3::4] = torch.iinfo(torch.int32).max
        for i, count in enumerate(counts):
            slots = (torch.arange(count, device="cuda") * 127 + 11) % width
            if count == 1:
                slots.fill_((32, 64, 128, width - 1)[i])
            indices[:, i, slots] = i + 1
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, cache, None, None, 512, metadata, splits,
            is_fp8_kvcache=True, indices=indices)
        for i, count in enumerate(counts):
            expected = value if count else torch.zeros_like(value)
            torch.testing.assert_close(out[:, i].float(), expected.cuda().expand_as(out[:, i]),
                                       rtol=0.005, atol=0)
            log_count = math.log(count) if count else math.inf
            torch.testing.assert_close(lse[:, :, i], torch.full_like(lse[:, :, i], log_count))


@pytest.mark.parametrize("heads,batch", [
    (128, 2), (128, 4), (128, 10), (128, 14), (128, 32),
    (64, 30), (64, 39),
])
def test_v32_packed_online_max(heads, batch):
    # Each 32-token block selects one basis vector. Place peaks in different
    # even and odd blocks for each head and change their order across replays.
    # H128 Q56 also uses two H64 tiles. H64 Q120 and Q156 exercise direct
    # queries with a partial and a complete final wave, respectively.
    sq = 4
    raw = torch.zeros((64, 656), dtype=torch.uint8)
    raw[:, :64] = torch.eye(64).to(torch.float8_e4m3fn).view(torch.uint8)
    raw[:, 512:528] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    cache = raw.cuda().view(torch.float8_e4m3fn).view(1, 64, 1, 656)
    q = torch.zeros((batch, sq, heads, 576), device="cuda", dtype=torch.bfloat16)
    h = torch.arange(heads)
    logits = torch.zeros(heads, 64)
    logits[h, h % 32] = 2.5
    logits[h, 32 + (h * 7) % 32] = 3 + (h % 5).float()
    scale = 0.25
    q[..., :64] = (logits / scale).cuda()
    ids = torch.empty((batch, sq, 2048), device="cuda", dtype=torch.int32)
    blocks = torch.arange(64, dtype=torch.int32).repeat(sq, 1)
    ids.copy_(blocks.repeat_interleave(32, dim=1).cuda())
    meta = flash_mla.get_mla_metadata()[0]
    graph, (out, lse) = capture(lambda: flash_mla.flash_mla_with_kvcache(
        q, cache, None, None, 512, meta, softmax_scale=scale, is_fp8_kvcache=True, indices=ids))
    for step in range(4 if heads == 64 else 3):
        if step == 3:
            # Only the first warpgroup overflows the speculative exp2 in
            # the last B tile. The other 32 heads must keep their own sum.
            # Replay the same graph with empty leading pairs and an empty row.
            logits.zero_()
            logits[:32, 63] = 128.
            q[..., :64] = (logits / scale).cuda()
            blocks = torch.arange(64, dtype=torch.int32).repeat(sq, 1)
            blocks[1, :60] = -1
            blocks[2, :-1] = -1
            blocks[3] = -1
            ids.copy_(blocks.repeat_interleave(32, dim=1).cuda())
        elif step:
            blocks = blocks.roll(13, dims=1)
            blocks[1, 1::3] = -1
            blocks[2, ::4] = torch.iinfo(torch.int32).max
            blocks[3] = -1
            ids.copy_(blocks.repeat_interleave(32, dim=1).cuda())
        graph.replay()
        torch.cuda.synchronize()
        valid = (blocks >= 0) & (blocks < 64)
        counts = torch.zeros(sq, 64).scatter_add_(1, blocks.clamp(0, 63).long(), valid.float() * 32)
        scores = logits[None] + counts[:, None].log()
        ref = scores.softmax(-1).nan_to_num()
        expected_lse = scores.logsumexp(-1).T.masked_fill(~valid.any(-1), math.inf)
        torch.testing.assert_close(out[..., :64].float(), ref.cuda().expand_as(out[..., :64]),
                                   rtol=0.012, atol=2e-5)
        assert (out[..., 64:] == 0).all()
        torch.testing.assert_close(lse, expected_lse.cuda().expand_as(lse), rtol=1e-5, atol=1e-5)


def test_v32_packed_fused_group_scales():
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    # One hot key per Wv group, with its peak in a different 64-channel tile.
    # The output should exactly reproduce that key and have a distinct FP8 SF.
    tokens, heads = 117, 64
    raw = torch.zeros((65, 656), dtype=torch.uint8)
    groups = torch.arange(8)
    raw[groups, groups] = 0x38
    peaks = 2.0 ** (groups + 1)
    raw[groups, groups * 64 + 63] = peaks.to(torch.float8_e4m3fn).view(torch.uint8)
    raw[:, 512:528] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    cache = raw.cuda().view(1, 65, 1, 656)[:, :64]
    q = torch.zeros((heads, 576), dtype=torch.bfloat16)
    q[torch.arange(heads), torch.arange(heads) // 8] = 128.
    projected = q.view(heads, 36, 16).transpose(0, 1).reshape(heads, 576)
    cs = torch.zeros((2, 64), dtype=torch.float32, device="cuda")
    cs[:, :32] = 1.
    ids = (torch.arange(8, dtype=torch.int32, device="cuda")
           .repeat_interleave(256).repeat(tokens, 1))
    out, sf, lse = decode(
        enable_q_norm=False, rms_norm_eps=1e-6,
        token_positions=torch.zeros(tokens, device="cuda", dtype=torch.int32),
        is_rope_neox_style=False, rope_dim=64, cos_sin_cache=cs,
        n_wv_group=8, num_per_channels=4096, use_tma_aligned_col_major_sf=False,
        round_sf=False, use_packed_ue8m0=False,
        q=projected.repeat(tokens, 1, 1).cuda(), k_cache=cache,
        indices_in_kvcache=ids, sm_scale=1.)
    torch.testing.assert_close(sf, (peaks / 448).cuda()[None, :, None].expand_as(sf))
    # The fused output stores 32-channel strips interleaved across eight heads.
    packed = (out.view(torch.float8_e4m3fn).float() * sf).view(tokens, 8, 16, 8, 32)
    values = packed.transpose(2, 3).reshape(tokens, 8, 8, 512)
    expected = raw[:8, :512].view(torch.float8_e4m3fn).float().cuda()
    torch.testing.assert_close(values, expected[None, :, None, :].expand_as(values),
                               rtol=0.01, atol=0)
    torch.testing.assert_close(lse, torch.full_like(lse, 128. + math.log(256)))


@pytest.mark.parametrize("heads,tokens,page", [
    (8, 48, 64), (8, 128, 64), (64, 16, 64), (64, 19, 128),
    (64, 40, 64), (64, 45, 128), (64, 80, 64), (64, 320, 64), (64, 128, 128),
])
def test_v32_packed_fused_decode(heads, tokens, page):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    # Padded pages, all-masked rows, and valid entries crossing a tile boundary.
    cache = torch.zeros((2, page + 1, 1, 656), dtype=torch.uint8, device="cuda")
    cache[..., :512] = 0x38  # E4M3 1.0
    cache[..., 512:528] = torch.ones(4, device="cuda", dtype=torch.float32).view(torch.uint8)
    ids = torch.full((tokens, 2048), -1, device="cuda", dtype=torch.int32)
    ids[1::2, 3:3 + 65 * 31:31] = torch.arange(65, device="cuda", dtype=torch.int32)
    # A single live key at and around each tile boundary must survive tail trimming.
    for row, slot in enumerate((31, 32, 63, 64, 127, 128, 2047), start=1):
        ids[2 * row, slot] = page
    cos_sin = torch.zeros((2, 64), device="cuda", dtype=torch.float32)
    cos_sin[:, :32] = 1.
    raw, sf, lse = decode(
        enable_q_norm=False, rms_norm_eps=1e-6,
        token_positions=torch.zeros(tokens, device="cuda", dtype=torch.int32),
        is_rope_neox_style=False, rope_dim=64, cos_sin_cache=cos_sin,
        n_wv_group=heads // 8, num_per_channels=4096, use_tma_aligned_col_major_sf=False,
        round_sf=False, use_packed_ue8m0=False,
        q=torch.zeros((tokens, heads, 576), device="cuda", dtype=torch.bfloat16),
        k_cache=cache[:, :page], indices_in_kvcache=ids, sm_scale=576 ** -0.5)
    out = raw.view(torch.float8_e4m3fn).float() * sf
    count = (ids >= 0).sum(dim=1).float()
    expected = (count > 0).float()[:, None, None]
    torch.testing.assert_close(out, expected.expand_as(out), rtol=0.01, atol=0)
    log_count = torch.where(count > 0, count.log(), math.inf)
    torch.testing.assert_close(lse, log_count[:, None].expand_as(lse))


@pytest.mark.parametrize("heads,batch,width", [
    (64, 1, 2048), (64, 120, 2048), (64, 120, 640), (64, 117, 1024), (128, 80, 2048),
])
def test_v32_packed_preserves_fp8_nan(heads, batch, width):
    # E4M3FN NaN encodings (0x7f and 0xff) in a valid KV row must propagate as
    # NaN rather than converting to finite +/-480.
    raw = torch.zeros((64, 656), dtype=torch.uint8)
    raw[:, :512] = 0x38  # E4M3 1.0
    raw[1, 0] = 0x7f     # +NaN
    raw[1, 5] = 0xff     # -NaN
    raw[1, 256] = 0x7f   # +NaN in high half
    raw[:, 512:528] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    cache = raw.cuda().view(torch.float8_e4m3fn).view(1, 64, 1, 656)
    q = torch.zeros((batch, 1, heads, 576), device="cuda", dtype=torch.bfloat16)
    indices = torch.full((batch, 1, width), -1, dtype=torch.int32, device="cuda")
    indices[:, 0, 0] = 1
    metadata, splits = flash_mla.get_mla_metadata()
    out, lse = flash_mla.flash_mla_with_kvcache(
        q, cache, None, None, 512, metadata, splits,
        is_fp8_kvcache=True, indices=indices)
    # A NaN in valid KV propagates through QK or V, so neither +/-480 nor a
    # finite normal softmax result (lse == 0, out == +/-480) may be produced.
    for col in (0, 5, 256):
        assert not torch.isclose(out[..., col].float().abs(), torch.full_like(out[..., col].float(), 480.0), atol=32.0).any()
    assert (~torch.isfinite(lse) | torch.isnan(out[..., 0]).transpose(1, 2)).all()


@pytest.mark.parametrize("heads,tokens,topk", [
    (64, 117, 1024), (64, 120, 640), (128, 117, 1024),
])
def test_v32_packed_tiny_scale_masking(heads, tokens, topk):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    # With sm_scale = ln(2) / 8192, scaling a finite mask before comparing
    # against MAX_INIT_VAL_SM (-1e30) would leak masked keys. Verify both
    # all-masked rows (lse == +inf) and single-valid rows on unfused and fused.
    sm_scale = math.log(2.0) / 8192.0
    raw = torch.zeros((65, 656), dtype=torch.uint8)
    raw[:, :512] = 0x38  # E4M3 1.0
    raw[:, 512:528] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    cache_unfused = raw[:64].cuda().view(torch.float8_e4m3fn).view(1, 64, 1, 656)
    q = torch.zeros((tokens, 1, heads, 576), device="cuda", dtype=torch.bfloat16)
    indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32, device="cuda")
    indices[1::2, 0, 7] = 1
    metadata, splits = flash_mla.get_mla_metadata()
    out, lse = flash_mla.flash_mla_with_kvcache(
        q, cache_unfused, None, None, 512, metadata, splits,
        softmax_scale=sm_scale, is_fp8_kvcache=True, indices=indices)
    assert torch.isposinf(lse[0::2]).all()
    torch.testing.assert_close(out[0::2].float(), torch.zeros_like(out[0::2].float()))
    torch.testing.assert_close(lse[1::2], torch.zeros_like(lse[1::2]))
    torch.testing.assert_close(out[1::2].float(), torch.ones_like(out[1::2].float()), rtol=0.01, atol=0)

    if heads == 64:
        cache_fused = raw.cuda().view(1, 65, 1, 656)[:, :64]
        cos_sin = torch.zeros((2, 64), device="cuda", dtype=torch.float32)
        cos_sin[:, :32] = 1.
        out_fp8, sf, lse_f = decode(
            enable_q_norm=False, rms_norm_eps=1e-6,
            token_positions=torch.zeros(tokens, device="cuda", dtype=torch.int32),
            is_rope_neox_style=False, rope_dim=64, cos_sin_cache=cos_sin,
            n_wv_group=8, num_per_channels=4096, use_tma_aligned_col_major_sf=False,
            round_sf=False, use_packed_ue8m0=False,
            q=q.squeeze(1), k_cache=cache_fused,
            indices_in_kvcache=indices.squeeze(1), sm_scale=sm_scale)
        assert torch.isposinf(lse_f[0::2]).all()
        torch.testing.assert_close(lse_f[1::2], torch.zeros_like(lse_f[1::2]))
        out_f = out_fp8.view(torch.float8_e4m3fn).float() * sf
        torch.testing.assert_close(out_f[0::2], torch.zeros_like(out_f[0::2]))
        torch.testing.assert_close(out_f[1::2], torch.ones_like(out_f[1::2]), rtol=0.01, atol=0)


@pytest.mark.parametrize("dim", [512, 576])
def test_packed_cache_preserves_legacy_dispatch(dim):
    # Packed caches expose E4M3 too, but include scales/rope beyond Q's dimension.
    # They must retain their original path when native paged dispatch is added.
    import lib
    import ref

    dtype = torch.get_default_dtype()
    try:
        with torch.device("cuda"):
            torch.set_default_dtype(torch.bfloat16)
            extra = dim == 512
            params = lib.RawTestParamForDecode(
                b=4,
                h_q=64,
                s_q=1,
                h_kv=1,
                s_kv=4096,
                is_varlen=True,
                topk=512,
                is_fp8=True,
                enable_attn_sink=True,
                have_topk_length=extra,
                extra_s_k=1027 if extra else None,
                extra_topk=192 if extra else None,
                have_extra_topk_length=extra,
                d_qk=dim,
                num_runs=0,
                seed=1463,
            ).to_test_param()
            tensors = lib.generate_testcase_for_decode(params)
            metadata, splits = flash_mla.get_mla_metadata()
            actual = lib.run_flash_mla_decode(params, tensors, metadata, splits)
            expected = ref.ref_sparse_attn_decode(params, tensors)
            assert lib.check_is_allclose(
                "output", actual[0], expected[0], 8e-4, 2.01 / 128, 5e-6
            )
            assert lib.check_is_allclose(
                "lse", actual[1], expected[1], 1e-5, 8.01 / 65536, 5e-6
            )
    finally:
        torch.set_default_dtype(dtype)


@pytest.mark.parametrize(
    "tokens", [1, 2, 4, 8, 16, 27, 28, 32, 38, 39, 40, 48, 64, 96, 128, 192, 256, 512]
)
def test_decode_grid_and_graph_replay(tokens):
    q, kv, ids = inputs()
    copies = (tokens + len(q) - 1) // len(q)
    q = q.repeat(copies, 1, 1)[:tokens]
    ids = ids.repeat(copies, 1, 16)[:tokens]

    # Exercise automatic split/head tiling and full-head launches across device waves.
    def call():
        return quantized_attention("decode", q, kv, ids)

    check(call(), reference(q, kv, ids))
    graph, result = capture(call)
    # Replay across nonempty/empty rows and changed Q values. This also covers
    # the transition from split-head to full-head segment tiles.
    q.copy_(q.float().mul_(0.75).to(q.dtype))
    ids[::3] = -1
    graph.replay()
    check(result, reference(q, kv, ids))


@pytest.mark.parametrize(
    "heads,extra_width,dim,tokens,width",
    [(h, e, 512, 256, 128) for h in (8, 16, 64, 128) for e in (0, 512)]
    + [(8, 0, 576, 48, 512), (8, 0, 576, 256, 512), (16, 0, 576, 512, 512)]
    + [
        (8, 0, 512, 32, 2048),
        (16, 0, 512, 32, 2048),
        (64, 0, 512, 32, 2048),
        (128, 0, 512, 16, 2048),
    ],
)
def test_native_paged_lengths_and_graph_replay(heads, extra_width, dim, tokens, width):
    """Flat verify preserves per-query masks, two pools and changing graph inputs."""
    torch.manual_seed(61937)
    rows = 2048
    q = (torch.randn(tokens, 1, heads, dim, device="cuda") * 0.8).to(
        torch.float8_e4m3fn
    )
    kv = (torch.randn(rows, 1, 1, dim, device="cuda") * 0.8).to(q.dtype)
    ids = torch.randint(rows, (tokens, 1, width), device="cuda", dtype=torch.int32)
    ids[:, :, 7::19] = -1
    ids[::5, :, 11] = torch.iinfo(torch.int32).max
    lengths = torch.tensor(
        [-1, 0, 1, 63, 64, 65, width - 1, width], device="cuda", dtype=torch.int32
    ).repeat(tokens // 8)
    extra = extra_ids = extra_lengths = None
    if extra_width:
        extra = (torch.randn(rows, 1, 1, dim, device="cuda") * 0.8).to(q.dtype)
        extra_ids = torch.randint(
            rows, (tokens, 1, extra_width), device="cuda", dtype=torch.int32
        )
        extra_ids[:, :, 13::31] = torch.iinfo(torch.int32).min
        extra_lengths = torch.tensor(
            [0, 0, 1, 255, 256, 257, 511, 512], device="cuda", dtype=torch.int32
        ).repeat(tokens // 8)
    sink = torch.linspace(-2, 2, heads, device="cuda")
    sink[0], sink[-1] = -torch.inf, torch.inf
    out = torch.empty(tokens, 1, heads, 512, device="cuda", dtype=torch.bfloat16)

    def call():
        return flash_mla.flash_mla_with_kvcache(
            q,
            kv,
            None,
            None,
            512,
            flash_mla.FlashMLASchedMeta(),
            causal=False,
            indices=ids,
            attn_sink=sink,
            topk_length=lengths,
            out=out,
            extra_k_cache=extra,
            extra_indices_in_kvcache=extra_ids,
            extra_topk_length=extra_lengths,
        )

    def expected():
        masked = ids.masked_fill(
            torch.arange(width, device="cuda") >= lengths[:, None, None], -1
        )
        keys = kv
        if extra_width:
            other = extra_ids.masked_fill(
                torch.arange(extra_width, device="cuda")
                >= extra_lengths[:, None, None],
                -1,
            )
            other = torch.where((other >= 0) & (other < rows), other + rows, -1)
            masked = torch.cat((masked, other), dim=-1)
            keys = torch.cat((kv, extra))
        return reference(q.flatten(0, 1), keys, masked, sink=sink)

    result = call()
    assert result[0].data_ptr() == out.data_ptr()
    check(result, expected(), natural_lse=True)
    graph, result = capture(call)
    q.copy_((torch.randn_like(q.float()) * 0.3).to(q.dtype))
    lengths.copy_(lengths.roll(3))
    if extra_width:
        extra_lengths.copy_(extra_lengths.roll(5))
        extra_ids[:, :, 300] = (extra_ids[:, :, 300] + 17) % rows
    graph.replay()
    check(result, expected(), natural_lse=True)
    ids.fill_(-1)
    if extra_width:
        extra_ids.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert (result[0] == 0).all() and torch.isposinf(result[1]).all()


@pytest.mark.parametrize("queries", range(2, 10))
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("extra_width", [0, 512])
@pytest.mark.parametrize("layout", ["grouped", "flat"])
def test_paged_window_masks_graph_replay(queries, heads, extra_width, layout):
    torch.manual_seed(21789)
    batch, width = 64, 128
    rows = max(1024, batch * 256)
    q = (torch.randn(batch * queries, heads, 512, device="cuda") * 0.3).to(
        torch.float8_e4m3fn
    )
    kv = (torch.randn(rows, 1, 512, device="cuda") * 0.3).to(q.dtype)
    physical = torch.randperm(rows, device="cuda")
    positions = (
        torch.arange(batch, device="cuda")[:, None, None] * 256
        + torch.arange(queries, device="cuda")[None, :, None]
        + torch.arange(width, device="cuda")[None, None, :]
    )
    ids = physical[positions].int().reshape(batch * queries, 1, width)
    ids[:, :, 17::29] = -1
    ids[0] = -1
    lengths = torch.full((batch * queries,), width, device="cuda", dtype=torch.int32)
    lengths[1] = 1
    lengths[-1] = 97
    extra = extra_ids = extra_lengths = None
    if extra_width:
        extra = (torch.randn(rows, 1, 512, device="cuda") * 0.3).to(q.dtype)
        extra_ids = torch.randint(
            rows, (batch, 1, extra_width), device="cuda", dtype=torch.int32
        )
        extra_ids = (
            extra_ids.expand(-1, queries, -1)
            .contiguous()
            .reshape(batch * queries, 1, extra_width)
        )
        extra_ids[:, :, 23::43] = -1
        extra_ids[0] = -1
        extra_lengths = torch.full_like(lengths, extra_width)
        extra_lengths[2] = 0
        extra_lengths[-1] = 319
    sink = torch.linspace(-2, 2, heads, device="cuda")
    sink[-1] = torch.inf
    out = torch.empty(batch * queries, heads, 512, device="cuda", dtype=torch.bfloat16)

    def call():
        query_axis = queries if layout == "grouped" else 1
        return flash_mla.flash_mla_with_kvcache(
            q.view(-1, query_axis, heads, 512),
            kv.view(-1, 64, 1, 512),
            None,
            None,
            512,
            flash_mla.FlashMLASchedMeta(),
            indices=ids.view(-1, query_axis, width),
            attn_sink=sink,
            topk_length=lengths,
            out=out.view(-1, query_axis, heads, 512),
            extra_k_cache=None if extra is None else extra.view(-1, 64, 1, 512),
            extra_indices_in_kvcache=(
                None
                if extra_ids is None
                else extra_ids.view(-1, query_axis, extra_width)
            ),
            extra_topk_length=extra_lengths,
        )

    def expected():
        masked = ids.masked_fill(
            torch.arange(width, device="cuda") >= lengths[:, None, None], -1
        )
        keys = kv
        if extra_width:
            other = extra_ids.masked_fill(
                torch.arange(extra_width, device="cuda")
                >= extra_lengths[:, None, None],
                -1,
            )
            other = torch.where(other >= 0, other + rows, -1)
            masked = torch.cat((masked, other), dim=-1)
            keys = torch.cat((kv, extra))
        return reference(q, keys, masked, sink=sink)

    result = call()
    assert result[0].data_ptr() == out.data_ptr()
    check(result, expected(), natural_lse=True)
    graph, result = capture(call)
    saved = ids.clone()
    # Switch a previously compatible request to an independent list. An extra
    # mismatch beyond the first classifier slice also exercises its late exit.
    ids[queries + 1, 0, width // 2] = (ids[queries, 0, width // 2 + 1] + 1) % rows
    if extra_width:
        extra_ids[2 * queries + 1, 0, 300] = (extra_ids[2 * queries, 0, 300] + 1) % rows
    q.copy_((torch.randn_like(q.float()) * 0.8).to(q.dtype))
    lengths[3] = 0
    graph.replay()
    torch.cuda.synchronize()
    check(result, expected(), natural_lse=True)
    ids.copy_(saved)
    if extra_width:
        grouped = extra_ids.view(batch, queries, extra_width)
        grouped.copy_(grouped[:, :1].expand_as(grouped).clone())
        extra_lengths.fill_(extra_width)
    lengths.fill_(width)
    graph.replay()
    torch.cuda.synchronize()
    check(result, expected(), natural_lse=True)
    ids.fill_(-1)
    if extra_width:
        extra_ids.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert (result[0] == 0).all() and torch.isposinf(result[1]).all()


@pytest.mark.parametrize("batch,queries", [(0, 1), (4, 0)])
@pytest.mark.parametrize(
    "dim,width,extra_width",
    [(512, 128, 0), (512, 128, 512), (576, 128, 0), (576, 128, 512), (512, 2048, 512)],
)
def test_native_paged_empty_query_axes(batch, queries, dim, width, extra_width):
    # D576 and D512 with combined width > 2048 use the two-decode/merge fallback.
    heads = 8
    q = torch.empty(
        batch, queries, heads, dim, device="cuda", dtype=torch.float8_e4m3fn
    )
    kv = torch.empty(128, 1, 1, dim, device="cuda", dtype=q.dtype)
    indices = torch.empty(batch, queries, width, device="cuda", dtype=torch.int32)
    extra_indices = (
        torch.empty(batch, queries, extra_width, device="cuda", dtype=torch.int32)
        if extra_width
        else None
    )
    output, lse = flash_mla.flash_mla_with_kvcache(
        q,
        kv,
        None,
        None,
        512,
        flash_mla.FlashMLASchedMeta(),
        indices=indices,
        extra_k_cache=kv if extra_width else None,
        extra_indices_in_kvcache=extra_indices,
    )
    assert output.shape == (batch, queries, heads, 512)
    assert lse.shape == (batch, heads, queries)


@pytest.mark.parametrize("queries", [131071, 131072])
def test_prefill_two_head_groups_large_grid(queries):
    # H128/topk128 uses paired-query ordering with grid.y=65536, which the
    # PPU supports. Exercise both the odd-Q bounds check and the even-Q path.
    heads, dim, width = 128, 512, 128
    q = torch.zeros(queries, heads, dim, device="cuda", dtype=torch.float8_e4m3fn)
    kv = torch.zeros(1, 1, dim, device="cuda", dtype=q.dtype)
    ids = torch.full((queries, 1, width), -1, device="cuda", dtype=torch.int32)
    lengths = torch.zeros(queries, device="cuda", dtype=torch.int32)
    out = torch.full(
        (queries, heads, 512), torch.nan, device="cuda", dtype=torch.bfloat16
    )
    result = quantized_attention("prefill", q, kv, ids, topk_length=lengths, out=out)
    assert result[0].data_ptr() == out.data_ptr()
    assert (result[0] == 0).all() and torch.isneginf(result[-1]).all()


@pytest.mark.parametrize("width,extra_width", [(128, 0), (512, 0), (128, 512)])
def test_native_paged_grid_exceeds_y_limit(width, extra_width):
    # Full-head launchers must support more queries than grid.y can represent.
    tokens, heads, dim = 65537, 64, 512
    q = torch.empty(tokens, 1, heads, dim, device="cuda", dtype=torch.float8_e4m3fn)
    q.view(torch.uint8).zero_()
    kv = torch.empty(64, 1, 1, dim, device="cuda", dtype=q.dtype)
    kv.view(torch.uint8).zero_()
    indices = torch.full((tokens, 1, width), -1, device="cuda", dtype=torch.int32)
    lengths = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    extra_ids = (
        torch.full((tokens, 1, extra_width), -1, device="cuda", dtype=torch.int32)
        if extra_width
        else None
    )
    out = torch.full(
        (tokens, 1, heads, dim), torch.nan, device="cuda", dtype=torch.bfloat16
    )
    output, lse = flash_mla.flash_mla_with_kvcache(
        q,
        kv,
        None,
        None,
        dim,
        flash_mla.FlashMLASchedMeta(),
        indices=indices,
        topk_length=lengths,
        out=out,
        extra_k_cache=kv if extra_width else None,
        extra_indices_in_kvcache=extra_ids,
        extra_topk_length=lengths if extra_width else None,
    )
    assert output.data_ptr() == out.data_ptr()
    assert (output == 0).all() and torch.isposinf(lse).all()


def test_native_paged_rejects_unsupported_batch_invariance():
    q = torch.empty(2, 3, 8, 512, device="cuda", dtype=torch.float8_e4m3fn)
    kv = torch.empty(1, 64, 1, 512, device="cuda", dtype=q.dtype)
    ids = torch.zeros(2, 3, 128, device="cuda", dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="enable_batch_invariant"):
        flash_mla.flash_mla_with_kvcache(
            q,
            kv,
            None,
            None,
            512,
            flash_mla.FlashMLASchedMeta(),
            indices=ids,
            enable_batch_invariant=True,
        )


@pytest.mark.parametrize("queries", [6, 8, 9])
@pytest.mark.parametrize("pool_l2_ratio", [0.25, 4, 32])
@pytest.mark.parametrize("batch", [64, 128])
@pytest.mark.parametrize("dim", [512, 576])
def test_verify_graph_across_kv_pool_sizes(queries, pool_l2_ratio, batch, dim):
    """KV allocation size must not change masks or fallback behavior on replay."""
    torch.manual_seed(17319)
    heads, width = 16, 2048
    cache_bytes = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).L2_cache_size
    rows = max(width, int(cache_bytes * pool_l2_ratio) // dim)
    rows = (rows + 15) // 16 * 16
    q = (torch.randn(batch, queries, heads, dim, device="cuda") * 0.3).to(
        torch.float8_e4m3fn
    )
    kv = (torch.randn(rows // 16, 16, 1, dim, device="cuda") * 0.3).to(q.dtype)
    indices = torch.randint(rows, (batch, 1, width), device="cuda", dtype=torch.int32)
    indices = indices.expand(batch, queries, width).clone()
    indices[:, :, 17::37] = -1
    metadata, _ = flash_mla.get_mla_metadata()
    scale = 256**-0.5

    def call():
        return flash_mla.flash_mla_with_kvcache(
            q,
            kv,
            None,
            None,
            512,
            metadata,
            softmax_scale=scale,
            indices=indices,
        )

    graph, result = capture(call)
    for history in ("shared", "independent", "matching_prefix"):
        if history == "independent":
            indices[:, 1].copy_(
                torch.randint(
                    rows, indices[:, 1].shape, device="cuda", dtype=indices.dtype
                )
            )
        elif history == "matching_prefix":
            # A reuse hint may match while later indices remain independent.
            # It must affect scheduling only, never the attention semantics.
            indices[:, 1, 0].copy_(indices[:, 0, 0])
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(result[0]).all() and torch.isfinite(result[1]).all()
        # Keep the independent FP64 oracle bounded while testing the full grid.
        check(
            (result[0][:2], result[1][:2]),
            reference(q[:2].flatten(0, 1), kv, indices[:2], scale=scale),
            natural_lse=True,
        )
    indices.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert (result[0] == 0).all() and torch.isposinf(result[1]).all()


def test_gather_reuse_hint_graph_replay():
    """Gather hints may change on replay without changing attention semantics."""
    torch.manual_seed(19417)
    batch, queries, heads, dim, width = 64, 3, 64, 576, 1024
    # Exceed the streaming-pool threshold used by guarded gather selection.
    rows = batch * queries * (24 * width + 64)
    q = (torch.randn(batch, queries, heads, dim, device="cuda") * 0.3).to(
        torch.float8_e4m3fn
    )
    kv = (
        torch.randn(rows // 64, 64, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    ).to(q.dtype)
    indices = torch.randint(rows, (batch, 1, width), device="cuda", dtype=torch.int32)
    indices = indices.expand(batch, queries, width).clone()
    lengths = torch.full((batch, queries), width, device="cuda", dtype=torch.int32)
    metadata, _ = flash_mla.get_mla_metadata()
    scale = 256**-0.5

    def call():
        return flash_mla.flash_mla_with_kvcache(
            q,
            kv,
            None,
            None,
            512,
            metadata,
            softmax_scale=scale,
            indices=indices,
            topk_length=lengths,
        )

    graph, result = capture(call)
    for history in ("shared", "independent", "mixed", "matching_prefix", "empty_first"):
        if history == "independent":
            indices[:, 1].copy_(
                torch.randint(
                    rows, indices[:, 1].shape, device="cuda", dtype=indices.dtype
                )
            )
        elif history == "mixed":
            indices[::2, 1].copy_(indices[::2, 0])
        elif history == "matching_prefix":
            indices[:, 1, 0].copy_(indices[:, 0, 0])
        elif history == "empty_first":
            lengths[0, 0] = 0
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(result[0]).all()
        check(
            (result[0][:2], result[1][:2]),
            reference(
                q[:2].flatten(0, 1),
                kv,
                indices[:2],
                lengths=lengths[:2].flatten(),
                scale=scale,
            ),
            natural_lse=True,
        )
    indices.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert (result[0] == 0).all() and torch.isposinf(result[1]).all()


@pytest.mark.parametrize('offset', [0, 1])
@pytest.mark.parametrize('lengths_present', [False, True])
@pytest.mark.parametrize('trusted', [False, True])
def test_adaptive_staging_graph(offset, lengths_present, trusted):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    heads, dim, width = 64, 576, 2176
    cache_bytes = props.L2_cache_size
    if cache_bytes <= 0:
        pytest.skip("The adaptive gather requires a reported L2 cache size")
    queries = max(4 * props.multi_processor_count, math.ceil(3 * cache_bytes / (width * dim)))
    rows = max(524288, 4 * cache_bytes // dim + 1)
    torch.manual_seed(29017 + offset + 10 * lengths_present + 100 * trusted)
    q = (torch.randn(queries, heads, dim, device='cuda') * .3).to(torch.float8_e4m3fn)
    kv = (torch.randn(rows, 1, dim, device='cuda') * .3).to(q.dtype)
    storage = torch.empty(queries * width + offset, device='cuda', dtype=torch.int32)
    ids = storage[offset:].view(queries, 1, width)
    assert ids.is_contiguous() and ids.data_ptr() % 16 == offset * 4
    lengths = torch.empty(queries, device='cuda', dtype=torch.int32) if lengths_present else None
    out = torch.empty(queries, heads, 512, device='cuda', dtype=torch.bfloat16)
    stats_out = torch.empty_like(out)
    boundaries = [0, 1, 63, 64, 65, 127, 128, 129, width - 1, width]
    sampled_slots = torch.arange(32, device='cuda', dtype=torch.int64) * (width - 1) // 31
    probe = queries // 2

    def refresh(phase):
        if phase == 0:
            # Independent, broad address spans favor the eight-lane gather.
            ids.copy_(torch.randint(rows, ids.shape, device='cuda', dtype=ids.dtype))
        elif phase == 1:
            # Shared broad history, followed by unrelated but narrow local windows.
            history = torch.randint(rows, (1, 1, width), device='cuda', dtype=ids.dtype)
            ids[:probe].copy_(history.expand(probe, 1, width))
            count = queries - probe
            starts = torch.arange(count, device='cuda', dtype=ids.dtype).view(count, 1, 1) * 17
            local = torch.randint(4096, (count, 1, width), device='cuda', dtype=ids.dtype)
            ids[probe:].copy_(local + starts)
        else:
            # Every sampled position agrees while the unsampled payload differs.
            history = torch.randint(rows, (1, 1, width), device='cuda', dtype=ids.dtype)
            ids.copy_(history.expand_as(ids))
            ids[:, 0, 1] = rows // 2 + torch.arange(queries, device='cuda', dtype=ids.dtype)
        if not trusted:
            for column, invalid in zip((7, 13, 21, 29),
                    (-1, torch.iinfo(torch.int32).min, rows, torch.iinfo(torch.int32).max)):
                ids[:, 0, column] = invalid
            ids[-1] = -1
        if lengths is not None:
            pattern = boundaries[phase:] + boundaries[:phase]
            values = (pattern * ((queries + len(pattern) - 1) // len(pattern)))[:queries]
            lengths.copy_(torch.tensor(values, device='cuda', dtype=lengths.dtype))
            # These adjacent rows always use the full-width sample predicate.
            lengths[probe:probe + 2] = width
        if phase == 2:
            assert torch.equal(ids[probe, 0, sampled_slots], ids[probe + 1, 0, sampled_slots])
            assert ids[probe, 0, 1] != ids[probe + 1, 0, 1]
        if trusted:
            assert ((ids >= 0) & (ids < rows)).all()

    def call():
        return quantized_attention('prefill', q, kv, ids, topk_length=lengths,
            trusted_full_topk=trusted, compute_aux=False, out=out)

    def compare(result):
        # Aux keeps the original N64 grouping; its staging/loader is unchanged.
        expected = quantized_attention('prefill', q, kv, ids, topk_length=lengths,
            trusted_full_topk=trusted, compute_aux=True, out=stats_out)
        assert result[0].data_ptr() == out.data_ptr() and expected[0].data_ptr() == stats_out.data_ptr()
        assert result[1].numel() == result[2].numel() == 0
        torch.testing.assert_close(result[0], expected[0], rtol=0, atol=0)
        assert torch.isfinite(result[0]).all()
        if lengths is not None:
            assert (result[0][lengths == 0] == 0).all()
        if not trusted:
            assert (result[0][-1] == 0).all()
        # Use the existing FP64 oracle and its unchanged relative-L2 threshold.
        sample = sorted({0, 1, 4, 7, probe, queries - 1})
        selected_q = q.view(torch.uint8)[sample].view(q.dtype)
        selected_lengths = lengths[sample] if lengths is not None else None
        oracle = reference(selected_q, kv, ids[sample], lengths=selected_lengths)
        check(tuple(value[sample] for value in expected), oracle)

    refresh(0)
    compare(call())
    graph, result = capture(call)
    for phase in (1, 2):
        refresh(phase)
        q.copy_((torch.randn_like(q.float()) * .3).to(q.dtype))
        graph.replay()
        compare(result)


@pytest.mark.parametrize(
    "heads,width,dim,trusted",
    [
        (64, 1024, 512, False), (128, 2048, 512, False), (64, 2176, 512, False),
        (64, 1088, 576, False), (64, 2048, 576, True),
    ],
)
@pytest.mark.parametrize("packed", [False, True])
def test_flat_split_statistics_and_graph_replay(heads, width, dim, trusted, packed):
    """Split maxima, optional statistics and mutable masks retain the flat API contract."""
    q = torch.ones(4, heads, dim, device="cuda").to(torch.float8_e4m3fn)
    kv = torch.linspace(-1, 1, 1025, device="cuda")[:, None, None]
    kv = kv.expand(-1, 1, dim).contiguous().to(q.dtype)
    ids = torch.arange(width, device="cuda", dtype=torch.int32) % len(kv)
    ids = ids.repeat(4, 1).unsqueeze(1)
    lengths = torch.tensor(
        [0, width - 1, width // 3, width], device="cuda", dtype=torch.int32
    )
    if trusted:
        ids.masked_fill_(torch.arange(width, device="cuda") >= lengths[:, None, None], -1)
    else:
        ids[1, :, 31::47] = torch.iinfo(torch.int32).max
    sink = torch.linspace(-3, 3, heads, device="cuda")
    sink[0], sink[-1] = -math.inf, math.inf
    out = torch.empty(4, heads, 512, device="cuda", dtype=torch.bfloat16)

    def call(aux=True):
        return quantized_attention(
            "prefill",
            q.view(torch.uint8) if packed else q,
            kv.view(torch.uint8) if packed else kv,
            ids,
            sm_scale=1 / dim,
            quantization=flash_mla.QuantizedAttentionConfig(
                q_scale=0.5,
                kv_scale=2.0,
            ),
            topk_length=lengths,
            attn_sink=sink,
            out=out if aux else None,
            compute_aux=aux,
            trusted_full_topk=trusted,
        )

    def validate(result):
        check(result, reference(q, kv, ids, 0.5, 2.0, lengths, sink, 1 / dim))
        assert result[0].data_ptr() == out.data_ptr()
        assert result[1].shape == (4, heads) and result[1].dtype == torch.float32
        for row in range(4):
            index = ids[row, 0, : lengths[row].item()]
            index = index[(index >= 0) & (index < len(kv))].long()
            if len(index):
                scores = q[row].double() @ kv[index, 0].double().T / dim
                maximum = torch.ceil(scores.max(-1).values / math.log(2))
                torch.testing.assert_close(
                    result[1][row].double(), maximum, atol=1e-5, rtol=0
                )
            else:
                assert torch.isfinite(result[1][row]).all()
                assert (result[1][row] < -1e20).all()
        noaux = call(False)
        assert noaux[1].numel() == noaux[2].numel() == 0
        torch.testing.assert_close(noaux[0], result[0], atol=0, rtol=0)

    validate(call())
    graph, result = capture(call)
    q.copy_(-q.float())
    lengths[0] = width
    if trusted:
        ids[0, 0].copy_(torch.arange(width, device="cuda", dtype=ids.dtype) % len(kv))
        lengths[3] = 0
    ids[3].fill_(-1)
    graph.replay()
    validate(result)
    q.zero_()
    graph.replay()
    validate(result)
    # Equal scores make base-2 LSE exact and independently check its units.
    valid = (ids[:, 0] >= 0) & (ids[:, 0] < len(kv))
    valid &= torch.arange(width, device="cuda") < lengths[:, None]
    counts = valid.sum(-1)
    active = counts > 0
    expected = counts[active].float().log2()[:, None].expand(-1, heads)
    torch.testing.assert_close(result[2][active], expected, atol=1e-4, rtol=0)


def tokens_for(qpr=1):
    cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return ((max(64, 2 * cu) + qpr - 1) // qpr) * qpr


def random_fp8(shape):
    return (torch.randn(shape, device='cuda') * 0.3).to(torch.float8_e4m3fn)


def refresh(ids, lengths, rows, shift=0):
    width = ids.shape[-1]
    ids.copy_(torch.randint(rows, ids.shape, device='cuda', dtype=torch.int32))
    ids[..., 13::47] = -1
    ids[..., 31::71] = torch.iinfo(torch.int32).min
    ids[..., 60::79] = rows
    ids[..., 19::101] = torch.iinfo(torch.int32).max
    bounds = [0, 1, 63, 64, 65, 127, 128, 129, width - 1, width]
    bounds = bounds[shift:] + bounds[:shift]
    values = (bounds * ((lengths.numel() + len(bounds) - 1) // len(bounds)))[:lengths.numel()]
    lengths.copy_(torch.tensor(values, device='cuda', dtype=torch.int32).view_as(lengths))


def sink_values():
    sink = torch.linspace(-2, 2, 64, device='cuda')
    sink[0], sink[-1] = -torch.inf, torch.inf
    return sink


def equal_score_lse(result, ids, lengths, rows, natural=False):
    flat_ids = ids.reshape(lengths.numel(), -1)
    valid = (flat_ids >= 0) & (flat_ids < rows)
    valid &= torch.arange(flat_ids.shape[-1], device='cuda') < lengths.flatten()[:, None]
    counts = valid.sum(-1)
    lse = result[-1].transpose(1, 2).flatten(0, 1) if natural else result[-1]
    live = counts > 0
    expected = counts[live].float().log() if natural else counts[live].float().log2()
    torch.testing.assert_close(lse[live], expected[:, None].expand(-1, 64), atol=1e-4, rtol=0)


@pytest.mark.parametrize('width', [512, 2048])
def test_d576_flat_decode_full_grid_graph(width):
    torch.manual_seed(25100 + width)
    tokens, rows = tokens_for(), 512
    q, kv = random_fp8((tokens, 64, 576)), random_fp8((rows, 1, 576))
    ids = torch.empty(tokens, 1, width, device='cuda', dtype=torch.int32)
    lengths = torch.empty(tokens, device='cuda', dtype=torch.int32)
    sink = sink_values()
    out = torch.empty(tokens, 64, 512, device='cuda', dtype=torch.bfloat16)

    def call():
        return quantized_attention('decode', q, kv, ids, topk_length=lengths,
                                   attn_sink=sink, out=out)

    def validate(result):
        assert result[0].data_ptr() == out.data_ptr()
        check(result, reference(q, kv, ids, lengths=lengths, sink=sink))

    refresh(ids, lengths, rows)
    validate(call())
    graph, result = capture(call)
    q.copy_(random_fp8(q.shape))
    kv.copy_(random_fp8(kv.shape))
    refresh(ids, lengths, rows, 3)
    graph.replay()
    validate(result)
    q.zero_()
    graph.replay()
    validate(result)
    equal_score_lse(result, ids, lengths, rows)


@pytest.mark.parametrize('qpr', [1, 4])
def test_d576_paged_full_grid_lse_graph(qpr):
    torch.manual_seed(25200 + qpr)
    tokens, rows, width = tokens_for(qpr), 512, 2048 if qpr == 1 else 512
    batch = tokens // qpr
    q, kv = random_fp8((batch, qpr, 64, 576)), random_fp8((rows // 64, 64, 1, 576))
    ids = torch.empty(batch, qpr, width, device='cuda', dtype=torch.int32)
    lengths = torch.empty(batch, qpr, device='cuda', dtype=torch.int32)
    sink, meta = sink_values(), flash_mla.get_mla_metadata()[0]
    out = torch.empty(batch, qpr, 64, 512, device='cuda', dtype=torch.bfloat16)

    def call():
        return flash_mla.flash_mla_with_kvcache(
            q=q, k_cache=kv, block_table=None, cache_seqlens=None, head_dim_v=512,
            tile_scheduler_metadata=meta, indices=ids, is_fp8_kvcache=True,
            softmax_scale=576**-0.5, attn_sink=sink, topk_length=lengths, out=out)

    def validate(result):
        assert result[0].data_ptr() == out.data_ptr()
        check(result, reference(q.flatten(0, 1), kv, ids,
                               lengths=lengths.flatten(), sink=sink), natural_lse=True)

    refresh(ids, lengths, rows)
    validate(call())
    graph, result = capture(call)
    q.copy_(random_fp8(q.shape))
    kv.copy_(random_fp8(kv.shape))
    refresh(ids, lengths, rows, 2)
    graph.replay()
    validate(result)
    q.zero_()
    graph.replay()
    validate(result)
    equal_score_lse(result, ids, lengths, rows, natural=True)
    ids.fill_(-1)
    lengths.fill_(width)
    graph.replay()
    assert (result[0] == 0).all() and torch.isposinf(result[-1]).all()


def test_d576_two_pool_standard_merge_graph():
    torch.manual_seed(25300)
    qpr, rows, width, extra_width = 2, 512, 512, 768
    batch = tokens_for(qpr) // qpr
    q = random_fp8((batch, qpr, 64, 576))
    kv, extra = random_fp8((8, 64, 1, 576)), random_fp8((8, 64, 1, 576))
    ids = torch.empty(batch, qpr, width, device='cuda', dtype=torch.int32)
    extra_ids = torch.empty(batch, qpr, extra_width, device='cuda', dtype=torch.int32)
    lengths = torch.empty(batch, qpr, device='cuda', dtype=torch.int32)
    extra_lengths = torch.empty_like(lengths)
    sink, meta = sink_values(), flash_mla.get_mla_metadata()[0]
    out = torch.empty(batch, qpr, 64, 512, device='cuda', dtype=torch.bfloat16)

    def call():
        return flash_mla.flash_mla_with_kvcache(
            q=q, k_cache=kv, block_table=None, cache_seqlens=None, head_dim_v=512,
            tile_scheduler_metadata=meta, indices=ids, is_fp8_kvcache=True,
            softmax_scale=576**-0.5, attn_sink=sink, topk_length=lengths, out=out,
            extra_k_cache=extra, extra_indices_in_kvcache=extra_ids,
            extra_topk_length=extra_lengths)

    def validate(result):
        first = torch.where((ids >= 0) & (ids < rows), ids, -1)
        first = first.masked_fill(torch.arange(width, device='cuda') >= lengths[..., None], -1)
        second = extra_ids.masked_fill(
            torch.arange(extra_width, device='cuda') >= extra_lengths[..., None], -1)
        second = torch.where((second >= 0) & (second < rows), second + rows, -1)
        keys = torch.cat((kv, extra), dim=0)
        selected = torch.cat((first, second), dim=-1)
        assert result[0].data_ptr() == out.data_ptr()
        check(result, reference(q.flatten(0, 1), keys, selected, sink=sink), natural_lse=True)

    refresh(ids, lengths, rows)
    refresh(extra_ids, extra_lengths, rows, 2)
    lengths.flatten()[0] = extra_lengths.flatten()[0] = 0
    validate(call())
    graph, result = capture(call)
    q.copy_(random_fp8(q.shape))
    kv.copy_(random_fp8(kv.shape))
    extra.copy_(random_fp8(extra.shape))
    refresh(ids, lengths, rows, 3)
    refresh(extra_ids, extra_lengths, rows, 5)
    graph.replay()
    validate(result)
    ids.fill_(-1)
    extra_ids.fill_(-1)
    graph.replay()
    assert (result[0] == 0).all() and torch.isposinf(result[-1]).all()


@pytest.mark.parametrize("kind", ["prefill", "decode"])
@pytest.mark.parametrize("storage", ["typed", "bytes", "bf16"])
def test_quantized_storage_and_scale_contract(kind, storage):
    q, kv, ids = inputs(heads=16, dim=512, bf16=storage == "bf16")
    if storage == "bytes":
        q, kv = q.view(torch.uint8), kv.view(torch.uint8)
    if kind == "decode" and storage == "bf16":
        kv = kv.to(torch.float8_e4m3fn)
    config = flash_mla.QuantizedAttentionConfig(
        q_storage="bf16" if q.dtype == torch.bfloat16 else "e4m3",
        kv_storage="bf16" if kv.dtype == torch.bfloat16 else "e4m3",
        q_scale=0.75,
        kv_scale=1.25,
    )
    call = (
        flash_mla.flash_mla_sparse_quantized_fwd
        if kind == "prefill"
        else flash_mla.flash_mla_sparse_quantized_decode_fwd
    )
    actual = call(q, kv, ids, 512**-0.5, quantization=config)
    ref, _ = reference(
        q.view(torch.float8_e4m3fn) if storage == "bytes" else q,
        kv.view(torch.float8_e4m3fn) if storage == "bytes" else kv,
        ids,
        qs=0.75,
        ks=1.25,
    )
    assert torch.isfinite(actual[0]).all()
    assert (actual[0].double() - ref).norm() / ref.norm() < 0.03


@pytest.mark.parametrize("kind", ["prefill", "decode"])
@pytest.mark.parametrize("invalid", ["compute", "probability", "storage"])
def test_quantized_configuration_rejects_unsupported_backends(kind, invalid):
    q, kv, ids = inputs()
    config = flash_mla.QuantizedAttentionConfig()
    if invalid == "compute":
        config.qk_compute = "e2m1"
    elif invalid == "probability":
        config.probability = "e2m1"
    else:
        config.q_storage = "bf16"
    call = (
        flash_mla.flash_mla_sparse_quantized_fwd
        if kind == "prefill"
        else flash_mla.flash_mla_sparse_quantized_decode_fwd
    )
    with pytest.raises(RuntimeError, match="quantized attention"):
        call(q, kv, ids, 512**-0.5, quantization=config)


@pytest.mark.parametrize("kind", ["prefill", "decode"])
@pytest.mark.parametrize("operand", ["q", "kv"])
@pytest.mark.parametrize("layout", ["tensor", "scalar_tensor", "block"])
@pytest.mark.parametrize("construction", ["constructor", "attribute"])
def test_quantized_rejects_unsupported_scale_layout(
    kind, operand, layout, construction
):
    q, kv, ids = inputs()
    field = f"{operand}_scale"
    if layout == "block":
        fields = {f"{field}_block_shape": [1, 128]}
    else:
        scale = torch.ones(() if layout == "scalar_tensor" else (1,), device="cuda")
        fields = {field: scale}
    config = (
        flash_mla.QuantizedAttentionConfig(**fields)
        if construction == "constructor"
        else flash_mla.QuantizedAttentionConfig()
    )
    if construction == "attribute":
        for name, value in fields.items():
            setattr(config, name, value)
    if layout != "block":
        # A scalar tensor must stay a tensor, rather than being copied to a host
        # number implicitly by the binding (which would also break graph capture).
        stored = getattr(config, field)
        assert isinstance(stored, torch.Tensor)
        assert stored.data_ptr() == scale.data_ptr() and stored.shape == scale.shape
    with pytest.raises(RuntimeError, match="per-tensor scalar scales only"):
        quantized_attention(kind, q, kv, ids, quantization=config)
    torch.cuda.synchronize()


def test_quantized_configuration_has_one_public_type():
    import flash_mla_cuda

    assert flash_mla.QuantizedAttentionConfig is flash_mla_cuda.QuantizedAttentionConfig
    assert not hasattr(flash_mla, "QuantizationScale")
    assert not hasattr(flash_mla_cuda, "QuantizationScale")
    assert "QuantizationScale" not in flash_mla.__all__


@pytest.mark.parametrize("kind", ["prefill", "decode"])
@pytest.mark.parametrize("storage", ["typed", "bytes", "bf16"])
def test_quantized_default_configuration(kind, storage):
    q, kv, ids = inputs(heads=16, dim=512, bf16=storage == "bf16")
    if storage == "bytes":
        q, kv = q.view(torch.uint8), kv.view(torch.uint8)
    if kind == "decode" and storage == "bf16":
        kv = kv.to(torch.float8_e4m3fn)
    default = quantized_attention(kind, q, kv, ids)
    explicit = quantized_attention(
        kind, q, kv, ids, quantization=flash_mla.QuantizedAttentionConfig()
    )
    torch.testing.assert_close(default, explicit, atol=0, rtol=0)
    check(
        default,
        reference(
            q.view(torch.float8_e4m3fn) if storage == "bytes" else q,
            kv.view(torch.float8_e4m3fn) if storage == "bytes" else kv,
            ids,
        ),
    )


@pytest.mark.parametrize("kind", ["prefill", "decode"])
@pytest.mark.parametrize("field", ["q_scale", "kv_scale"])
def test_quantized_rejects_legacy_scalar_keywords(kind, field):
    q, kv, ids = inputs()
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{field}'"):
        quantized_attention(kind, q, kv, ids, **{field: 1.0})


def test_retired_fp8_entry_points_are_removed():
    import flash_mla_cuda
    from flash_mla import flash_mla_interface

    for name in ("flash_mla_sparse_fp8_fwd", "flash_mla_sparse_decode_fp8_fwd"):
        assert not hasattr(flash_mla, name)
        assert not hasattr(flash_mla_interface, name)
        assert name not in flash_mla.__all__
    for name in ("sparse_prefill_fp8_fwd", "sparse_decode_fp8_fwd"):
        assert not hasattr(flash_mla_cuda, name)


@pytest.mark.parametrize("offset", [1, 2, 3])
def test_h16_prefill_unaligned_index_storage_graph(offset):
    q, kv, indices = inputs(16, 512)
    q = q.repeat(32, 1, 1)
    indices = indices.repeat(32, 1, 5)
    storage = torch.empty(indices.numel() + offset, device="cuda", dtype=torch.int32)
    sliced = storage[offset:].view_as(indices)
    sliced.copy_(indices)
    assert sliced.is_contiguous() and sliced.data_ptr() % 16 != 0
    lengths = torch.tensor(
        [0, 1, 127, 639, 640], device="cuda", dtype=torch.int32
    ).repeat(32)
    expected = quantized_attention("prefill", q, kv, indices, topk_length=lengths)[
        0
    ].clone()

    def call():
        return quantized_attention("prefill", q, kv, sliced, topk_length=lengths)

    assert torch.equal(call()[0], expected)
    graph, result = capture(call)
    graph.replay()
    assert torch.equal(result[0], expected)
    sliced.fill_(-1)
    graph.replay()
    assert torch.isfinite(result[0]).all() and (result[0] == 0).all()
    assert torch.isneginf(result[-1]).all()


@pytest.mark.parametrize(
    "heads,queries",
    [(heads, queries) for heads in (1, 6, 12, 24, 48, 96) for queries in range(2, 10)]
    + [(1, 32), (12, 32), (24, 32), (48, 32), (7, 7), (15, 16),
       (33, 3), (47, 2), (49, 9)],
)
@pytest.mark.parametrize("batch_waves", [2, 4])
def test_partial_head_verify_masks_and_fallback(heads, queries, batch_waves):
    """Query masks may split an eight-row MMA fragment; graph input stays dynamic."""
    torch.manual_seed(13031 + heads + queries)
    # Cover both classifier CTA sizes and the fold/fallback routing boundary.
    compute_units = torch.cuda.get_device_properties(
        torch.cuda.current_device()).multi_processor_count
    batch = batch_waves * compute_units + 1
    dim, width, rows = 576, 2048, 4096
    q = (torch.randn(batch, queries, heads, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    kv = (torch.randn(rows // 64, 64, 1, dim, device="cuda") * 0.3).to(q.dtype)
    ids = torch.arange(width, device="cuda", dtype=torch.int32).expand(batch, queries, width).clone()
    lengths = torch.full((batch, queries), width, device="cuda", dtype=torch.int32)
    lengths[:, 0] = 65
    lengths[::3, 1] = 0
    ids[:, :, 17::37] = -1
    ids[:, :, 21::41] = torch.iinfo(torch.int32).max
    for token in range(queries):
        ids[:, token, width - queries + token + 1:] = -1
    sink = torch.linspace(-2, 2, heads, device="cuda")
    count = batch * queries * heads * 512
    storage = torch.full((count + 128,), 17, device="cuda", dtype=torch.bfloat16)
    out = storage[64:-64].view(batch, queries, heads, 512)
    scale = 192**-0.5
    metadata = flash_mla.get_mla_metadata()[0]

    def call():
        return flash_mla.flash_mla_with_kvcache(q, kv, None, None, 512, metadata,
            softmax_scale=scale, indices=ids, attn_sink=sink, topk_length=lengths, out=out)

    graph, result = capture(call)
    for history in ("shared", "matching_prefix", "independent"):
        if history == "matching_prefix":
            # Keep the comparison query live at the late mismatch. A difference
            # beyond its valid length would still permit a shared-index union.
            lengths[1::2, 0] = width
            ids[1::2, 1:, 1500] = 3001
        elif history == "independent":
            ids[1::2, 1:, 0] = 3002
        graph.replay()
        torch.cuda.synchronize()
        assert result[0].data_ptr() == out.data_ptr()
        assert torch.isfinite(result[0]).all()
        assert (storage[:64] == 17).all() and (storage[-64:] == 17).all()
        check((result[0][:2], result[1][:2]),
              reference(q[:2].flatten(0, 1), kv, ids[:2],
                        lengths=lengths[:2].flatten(), sink=sink, scale=scale), natural_lse=True)
    lengths.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert (result[0] == 0).all() and torch.isposinf(result[1]).all()


@pytest.mark.parametrize("heads", [1, 6, 12, 24, 48, 96])
@pytest.mark.parametrize("kind", ["prefill", "decode"])
def test_partial_head_resident_pipeline_graph(heads, kind):
    """Resident partial-head schedules preserve tail masks across graph replays."""
    torch.manual_seed(11371 + heads)
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    queries, dim, width = 3 * properties.multi_processor_count, 576, 2048
    q = (torch.randn(queries, heads, dim, device="cuda") * 0.3).to(torch.float8_e4m3fn)
    kv = (torch.randn(4096, 1, dim, device="cuda") * 0.3).to(q.dtype)
    ids = torch.randint(len(kv), (queries, 1, width), device="cuda", dtype=torch.int32)
    ids[:, :, 13::29] = -1
    ids[:, :, 19::31] = torch.iinfo(torch.int32).max
    boundaries = [0, 1, 63, 64, 65, 127, 128, width - 1, width]
    lengths = torch.tensor((boundaries * queries)[:queries], device="cuda", dtype=torch.int32)
    sink = torch.randn(heads, device="cuda")
    storage = torch.full((queries * heads * 512 + 128,), 17, device="cuda", dtype=torch.bfloat16)
    out = storage[64:-64].view(queries, heads, 512)
    config = flash_mla.QuantizedAttentionConfig(q_scale=0.25, kv_scale=2.0)

    def call():
        return quantized_attention(kind, q, kv, ids, quantization=config,
                                   attn_sink=sink, topk_length=lengths, out=out)

    graph, result = capture(call)
    sample = list(range(len(boundaries))) + [queries // 2, queries - 1]
    for changed in (False, True):
        if changed:
            lengths[0] = width
            lengths[-1] = 0
            ids[:, :, -65:] = 7
        graph.replay()
        expected = reference(q.view(torch.uint8)[sample].view(q.dtype), kv, ids[sample],
                             0.25, 2.0, lengths[sample], sink)
        check((result[0][sample], result[-1][sample]), expected)
        assert result[0].data_ptr() == out.data_ptr()
        assert torch.isfinite(result[0]).all()
        assert (storage[:64] == 17).all() and (storage[-64:] == 17).all()
    # Zero-filled invalid keys must never dominate a strongly negative valid logit.
    q.copy_(-torch.ones_like(q.float()))
    kv.copy_(torch.ones_like(kv.float()))
    sink.fill_(-1000)
    ids.fill_(-1)
    ids[1:, 0, 0] = 7
    lengths.fill_(width)
    graph.replay()
    torch.cuda.synchronize()
    assert (result[0][0] == 0).all()
    torch.testing.assert_close(result[0][1:], torch.full_like(result[0][1:], 2), rtol=0.04, atol=0)
    assert (storage[:64] == 17).all() and (storage[-64:] == 17).all()
