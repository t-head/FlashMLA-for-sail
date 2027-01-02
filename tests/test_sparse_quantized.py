"""Sparse quantized API contracts: prefill, paged verify and graph replay.

The current backend uses native Q8/KV8/P8 computation.

Use the FP64 oracle for output error, finite values and empty-row semantics.
Unfused tests check the LSE convention. Fused V3.2 tests also check numerical
LSE accuracy, output packing, cache updates and agreement with flat decode.
"""

import math
import os
import subprocess
import sys

import pytest
import torch

import flash_mla
from flash_mla.fused_norm_rope_attn_rope_cast import decode, prefill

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


def masked_indices(rows, shape, negative=(13, 29), overflow=(19, 31)):
    ids = torch.randint(rows, shape, device="cuda", dtype=torch.int32)
    ids[..., negative[0]::negative[1]] = -1
    ids[..., overflow[0]::overflow[1]] = torch.iinfo(torch.int32).max
    return ids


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
    ids = masked_indices(len(kv), (batch, 1, width))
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


def valid_keys(ids, rows, lengths):
    valid = (ids >= 0) & (ids < rows)
    if lengths is not None:
        valid &= torch.arange(ids.shape[-1], device=ids.device) < lengths[:, None]
    return valid


def masked_attention(q, selected, valid, sink, scale):
    """FP64 attention on gathered keys, before each API's LSE conversion."""
    scores = torch.bmm(q, selected.transpose(1, 2)) * scale
    scores.masked_fill_(~valid[:, None], -math.inf)
    lse = torch.logsumexp(scores, -1)
    denominator = lse if sink is None else torch.logaddexp(lse, sink.double())
    weights = torch.exp(scores - denominator[..., None]).nan_to_num()
    return torch.bmm(weights, selected[:, :, :512]), lse, scores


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
        valid = valid_keys(ix, len(kv), lengths[start : start + 4] if lengths is not None else None)
        selected = kv[ix.long().clamp(0, len(kv) - 1)]
        out, lse, _ = masked_attention(q[start : start + 4], selected, valid, sink, scale)
        outputs.append(out)
        lses.append(lse / math.log(2))
    return torch.cat(outputs), torch.cat(lses)


def check_l2(out, want, tolerance):
    assert torch.isfinite(out).all()
    error = (out.double() - want).norm() / want.norm().clamp_min(1e-12)
    assert error < tolerance, f"output relative L2: {error.item():.6f}"


def check(result, expected, natural_lse=False, *, tolerance=0.04):
    want, reference_lse = expected
    out, lse = result[0], result[-1]
    if natural_lse:
        out = out.flatten(0, 1)
        lse = lse.transpose(1, 2).flatten(0, 1)
    assert out.shape == want.shape and lse.shape == reference_lse.shape
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    check_l2(out, want, tolerance)
    finite = torch.isfinite(reference_lse)
    assert torch.isfinite(lse[finite]).all()
    is_empty_lse = torch.isposinf if natural_lse else torch.isneginf
    assert is_empty_lse(lse[~finite]).all() and (out[~finite] == 0).all()


def capture(call):
    for _ in range(3):
        call()
    graph, result = capture_graph(call)
    torch.cuda.empty_cache()
    return graph, result


def capture_graph(call, **kwargs):
    # Fused callers warm up explicitly since capture may update the cache.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call(**kwargs)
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
        ids = masked_indices(len(kv), (5, 1, width))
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
    "queries,width",
    [(3, 64), (17, 128), (64, 640), (128, 640), (257, 640), (257, 2048), (4096, 640)],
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
    ids = masked_indices(len(kv), (queries, 1, width), (3, 31), (9, 47))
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


def _v32_packed_raw(rows=64, fill=None, scales=None):
    # V3.2 packs 512 E4M3 values, four FP32 scales and 64 BF16 RoPE values.
    raw = torch.zeros((rows, 656), dtype=torch.uint8)
    if fill is not None:
        raw[:, :512] = fill
    if scales is None:
        scales = torch.ones(4, dtype=torch.float32)
    raw[:, 512:528] = scales.view(torch.uint8)
    return raw


def _v32_packed_cache(raw):
    return raw.cuda().view(torch.float8_e4m3fn).view(1, 64, 1, 656)


def _v32_fused_decode_kwargs(q, cache, ids, scale):
    cos_sin = torch.zeros((2, 64), dtype=torch.float32, device="cuda")
    cos_sin[:, :32] = 1.
    return dict(
        enable_q_norm=False, rms_norm_eps=1e-6,
        token_positions=torch.zeros(ids.size(0), device="cuda", dtype=torch.int32),
        is_rope_neox_style=False, rope_dim=64, cos_sin_cache=cos_sin,
        n_wv_group=q.size(1) // 8, num_per_channels=4096,
        use_tma_aligned_col_major_sf=False, round_sf=False, use_packed_ue8m0=False,
        q=q, k_cache=cache, indices_in_kvcache=ids, sm_scale=scale)


@pytest.mark.parametrize("heads,batch,width", [
    (8, 4, 2048), (16, 4, 2048), (32, 4, 2048), (64, 4, 2048), (128, 4, 2048),
    (128, 1, 2048), (128, 5, 2048),  # Short cache and a native H128 split tail.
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
    scales = torch.tensor([0.125, 1., 2., 256.], dtype=torch.float32)
    raw = _v32_packed_raw(fill=codes.repeat(2), scales=scales)
    # Invalid indices must not bring data from row zero into the accumulators.
    raw[0, 512:528] = torch.full((4,), math.nan, dtype=torch.float32).view(torch.uint8)
    cache = _v32_packed_cache(raw)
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


@pytest.mark.parametrize("batch,sq,pages", [(49, 1, 8), (49, 1, 4), (7, 4, 8), (7, 4, 16)])
@pytest.mark.parametrize("padding", [0, 1, 2])
def test_v32_h64_page_stride(batch, sq, pages, padding):
    # Distinct pages hold 1, 2 and 4. Poison the padding so treating a
    # logical KV index as a physical row cannot silently pass the test.
    blocks = batch * pages
    raw = _v32_packed_raw(blocks * (64 + padding), fill=0x7f).view(blocks, 64 + padding, 1, 656)
    for page, code in enumerate((0x38, 0x40, 0x48)):
        raw[page, :64, :, :512] = code
    cache = raw.cuda().view(torch.float8_e4m3fn)[:, :64]
    q = torch.zeros((batch, sq, 64, 576), dtype=torch.bfloat16, device="cuda")
    ids = torch.full((batch, sq, 2048), -1, dtype=torch.int32, device="cuda")
    metadata, splits = flash_mla.get_mla_metadata()
    for slots in ([0, 1, 2, 3], [0, 63, 1024, 2047]):
        ids.fill_(-1)
        ids[..., slots] = torch.tensor([63, 64, 127, 128], dtype=torch.int32, device="cuda")
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, cache, None, None, 512, metadata, splits,
            is_fp8_kvcache=True, indices=ids)
        torch.testing.assert_close(out, torch.full_like(out, 2.25), rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.full_like(lse, math.log(4)))


@pytest.mark.parametrize("batch", [49, 80])
def test_v32_h64_page_stride_suffix(batch):
    # The same valid stream can end in a long -1 suffix or contain holes.
    # Compare both under one cached schedule and check the schedule against
    # the ordinary metadata builder used for contiguous pages.
    pages = 8 * batch
    raw = _v32_packed_raw(pages * 65, fill=0x7f).view(pages, 65, 1, 656)
    raw[::2, :64, :, :512] = 0x38
    raw[1::2, :64, :, :512] = 0x40
    cache = raw.cuda().view(torch.float8_e4m3fn)[:, :64]
    q = torch.zeros((batch, 1, 64, 576), dtype=torch.bfloat16, device="cuda")
    base = torch.arange(batch, device="cuda", dtype=torch.int32)[:, None, None]
    pos = torch.arange(2048, device="cuda", dtype=torch.int32)
    count = 505 - (base * 53) % 250
    ids = torch.where(pos < count, base * 512 + pos, -1)
    holes = torch.full_like(ids, -1)
    holes[..., 3::4] = ids[..., :512]
    holes[..., 0] = pages * 64  # one beyond the last logical row

    def decode(kv, indices, meta):
        return flash_mla.flash_mla_with_kvcache(
            q, kv, None, None, 512, meta, is_fp8_kvcache=True, indices=indices)

    meta = flash_mla.get_mla_metadata()[0]
    out, lse = decode(cache, ids, meta)
    other, other_lse = decode(cache, holes, meta)
    torch.testing.assert_close(other, out, rtol=0, atol=0)
    torch.testing.assert_close(other_lse, lse, rtol=0, atol=0)
    torch.testing.assert_close(lse, count.float().log().expand_as(lse))
    reference = flash_mla.get_mla_metadata()[0]
    decode(cache.contiguous(), ids, reference)
    # Only the first five fields of each scheduler entry are defined.
    assert torch.equal(meta.tile_scheduler_metadata[:, :5], reference.tile_scheduler_metadata[:, :5])
    assert torch.equal(meta.num_splits, reference.num_splits)


def test_v32_h64_page_stride_cancellation():
    # The two probabilities round to the same BF16 value before normalization.
    # Dropping their residual erases the small, nonzero result of P @ V.
    batch = 49
    raw = _v32_packed_raw(2 * 65, fill=0x7f).view(2, 65, 1, 656)
    raw[0, 63, :, :512] = 0x50  # +8
    raw[1, 0, :, :512] = 0xd0  # -8
    cache = raw.cuda().view(torch.float8_e4m3fn)[:, :64]
    q = torch.zeros((batch, 1, 64, 576), dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 1 / 8192
    ids = torch.full((batch, 1, 2048), -1, dtype=torch.int32, device="cuda")
    ids[..., 0] = 63
    ids[..., -1] = 64
    metadata, splits = flash_mla.get_mla_metadata()
    out, lse = flash_mla.flash_mla_with_kvcache(
        q, cache, None, None, 512, metadata, splits,
        softmax_scale=1., is_fp8_kvcache=True, indices=ids)
    x = 8 / 8192
    torch.testing.assert_close(out, torch.full_like(out, 8 * math.tanh(x)), rtol=0.01, atol=1e-5)
    torch.testing.assert_close(lse, torch.full_like(lse, math.log(2 * math.cosh(x))))


def test_v32_h64_page_stride_compaction():
    # Cross warp, tile and CTA boundaries, including an entirely empty row.
    # A shared page can be referenced far more often than its capacity.
    batch = 49
    raw = _v32_packed_raw(65, fill=0x38)
    raw[64, :512] = 0x7f
    cache = raw.cuda().view(torch.float8_e4m3fn).view(1, 65, 1, 656)[:, :64]
    q = torch.zeros((batch, 1, 64, 576), dtype=torch.bfloat16, device="cuda")
    counts = torch.tensor([0, 1, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023,
                           1024, 1025, 1535, 1536, 1537, 2047, 2048], device="cuda")
    counts = counts[torch.arange(batch, device="cuda") % counts.numel()]
    # An odd stride permutes the 2048 positions without replacement.
    slots = torch.arange(2048, device="cuda") * 997 % 2048
    ids = torch.where(slots < counts[:, None, None], slots % 64, -1).int()
    ids[0, 0, -1] = torch.iinfo(torch.int32).max
    metadata, splits = flash_mla.get_mla_metadata()
    out, lse = flash_mla.flash_mla_with_kvcache(
        q, cache, None, None, 512, metadata, splits,
        is_fp8_kvcache=True, indices=ids)
    expected = (counts > 0).to(out.dtype).view(batch, 1, 1, 1)
    expected_lse = counts.float().log().masked_fill(counts == 0, math.inf)
    torch.testing.assert_close(out, expected.expand_as(out), rtol=0, atol=0)
    torch.testing.assert_close(lse, expected_lse.view(batch, 1, 1).expand_as(lse))


def test_v32_h64_page_stride_compact_online_max():
    # Compact 129 scattered keys into 64 + 64 + 1. The first channel rises
    # from 1 to 3 to 8, so both later tiles must rescale the running sum and PV.
    batch = 49
    codes = torch.tensor([1., 2., 4.], dtype=torch.float32)
    scales = torch.tensor([[1., 2., 1., 1.], [1.5, 0.5, 1., 1.], [2., 1., 0.5, 0.25]],
                          dtype=torch.float32)
    raw = _v32_packed_raw(3 * 65, fill=0x7f).view(3, 65, 1, 656)
    raw[:, :64, :, :512] = codes.to(torch.float8_e4m3fn).view(torch.uint8)[:, None, None, None]
    raw[:, :64, :, 512:528] = scales.view(torch.uint8)[:, None, None, :]
    cache = raw.cuda().view(torch.float8_e4m3fn)[:, :64]
    queries = torch.tensor([1., 0.5], dtype=torch.float32).repeat(32)
    q = torch.zeros((batch, 1, 64, 576), dtype=torch.bfloat16, device="cuda")
    q[..., 0] = queries.cuda()
    ids = torch.full((batch, 1, 2048), -1, dtype=torch.int32, device="cuda")
    ids[..., ::16] = torch.arange(128, dtype=torch.int32, device="cuda")
    ids[..., -1] = 128
    out, lse = flash_mla.flash_mla_with_kvcache(
        q, cache, None, None, 512, flash_mla.get_mla_metadata()[0],
        softmax_scale=1., is_fp8_kvcache=True, indices=ids)

    # Independent FP32 attention with one value per 128-channel scale group.
    values = (codes[:, None] * scales).repeat_interleave(64, dim=0)[:129]
    scores = queries[:, None] * values[:, 0]
    expected = (scores.softmax(-1) @ values).repeat_interleave(128, dim=-1)
    expected_lse = scores.logsumexp(-1)[:, None]
    torch.testing.assert_close(out.float(), expected.cuda().expand_as(out), rtol=0.01, atol=0)
    torch.testing.assert_close(lse, expected_lse.cuda().expand_as(lse), rtol=1e-5, atol=1e-5)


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
    raw = _v32_packed_raw()
    raw[:, :64] = torch.eye(64).to(torch.float8_e4m3fn).view(torch.uint8)
    cache = _v32_packed_cache(raw)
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


def _make_v32_fused(q, raw, ids, scale=1.):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    tokens, heads = ids.size(0), q.size(0)
    cache = raw.cuda().view(-1, 65, 1, 656)[:, :64]
    projected = q.view(heads, 36, 16).transpose(0, 1).reshape_as(q)
    kwargs = _v32_fused_decode_kwargs(
        projected.repeat(tokens, 1, 1).cuda(), cache, ids, scale)

    def run():
        out, sf, lse = decode(**kwargs)
        # The fused output stores 32-channel strips interleaved across eight heads.
        packed = (out.view(torch.float8_e4m3fn).float() * sf).view(tokens, heads // 8, 16, 8, 32)
        return packed.transpose(2, 3).reshape(tokens, heads, 512), sf, lse

    return run


@pytest.mark.parametrize("heads,tokens", [(64, 128), (128, 128), (128, 3)])
@pytest.mark.parametrize("q_exp,kv_exp,scale", [
    (0, 36, 1. / 24), (36, 0, 1. / 24), (0, 32, (1. + 2. ** -23) * math.log(2.)),
])
def test_v32_packed_large_logits(heads, tokens, q_exp, kv_exp, scale):
    # A fused multiply-subtract against a separately rounded maximum leaves
    # +/-192 or +/-128. Test both signs, including ties across separate panels.
    pages = 25 if tokens == 3 else 1  # Force the fused H128 split for three queries.
    raw = _v32_packed_raw(65 * pages, scales=torch.tensor([2. ** kv_exp, 1., 1., 1.], dtype=torch.float32))
    raw[:2, 0] = raw[1, 1] = 0x3a  # E4M3 1.25
    q = torch.zeros((heads, 576), dtype=torch.bfloat16)
    q[:, 0] = 2. ** q_exp
    q[heads // 2:, 0] *= -1
    ids = torch.full((tokens, 2048), -1, dtype=torch.int32, device="cuda")
    ids[::2, 0] = ids[1::2, 1151] = 0
    ids[2::4, -1] = 1
    ids[3::4] = 0
    ids[3::4, 1024:] = 1

    out, lse = flash_mla.flash_mla_with_kvcache(
        q.repeat(tokens, 1, 1, 1).cuda(), _v32_packed_cache(raw[:64]), None, None, 512,
        *flash_mla.get_mla_metadata(), softmax_scale=scale, is_fp8_kvcache=True, indices=ids[:, None])
    values, sf, fused_lse = _make_v32_fused(q, raw, ids, scale)()
    value = 1.25 * 2. ** kv_exp
    expected = torch.zeros_like(values)
    expected[..., 0] = value
    expected[2::4, :, 1] = expected[3::4, :, 1] = value / 2
    # Equal scores give a uniform mean. log(count) is below one FP32 ULP here.
    ref_lse = (q[:, 0].double() * value * scale).float().cuda().expand(tokens, heads)
    for result, stats in ((out[:, 0].float(), lse), (values, fused_lse)):
        torch.testing.assert_close(stats.reshape(tokens, heads), ref_lse, rtol=1e-6, atol=0)
        torch.testing.assert_close(result, expected, rtol=2e-6, atol=0)
    torch.testing.assert_close(sf, torch.full_like(sf, value / 448.), rtol=2e-6, atol=0)


@pytest.mark.parametrize("width", [1152, 2048])
def test_v32_packed_h128_complete_pairs(width):
    # Only full pairs of K32 tiles can skip the mask. Empty pairs beyond the
    # last key are irrelevant, but holes and a half-empty final pair matter.
    tokens, heads = 117, 128
    raw = _v32_packed_raw(65, fill=0x38)
    q = torch.zeros((heads, 576), dtype=torch.bfloat16)
    ids = torch.zeros((tokens, width), device="cuda", dtype=torch.int32)
    ids[1::6, 1152:] = -1
    ids[2::6, 1120:] = -1
    ids[3::6, 512] = -1
    ids[4::6, 64:128] = 64
    ids[5::6, 1151:] = -1
    counts = ((ids >= 0) & (ids < 64)).sum(1)
    out, lse = flash_mla.flash_mla_with_kvcache(
        q.repeat(tokens, 1, 1, 1).cuda(), _v32_packed_cache(raw[:64]), None, None, 512,
        *flash_mla.get_mla_metadata(), softmax_scale=1. / 24, is_fp8_kvcache=True, indices=ids[:, None])
    values, _, fused_lse = _make_v32_fused(q, raw, ids, 1. / 24)()
    for result, stats in ((out, lse), (values, fused_lse)):
        ref_lse = counts.float().log()[:, None].expand(tokens, heads)
        torch.testing.assert_close(stats.reshape(tokens, heads), ref_lse, rtol=0, atol=3e-6)
        torch.testing.assert_close(result, torch.ones_like(result), rtol=0, atol=2e-6)


@pytest.mark.parametrize("heads,tokens", [(64, 117), (128, 3), (128, 19), (128, 20), (128, 117)])
def test_v32_packed_fused_group_scales(heads, tokens):
    # Select one key per WV group. Both the peak and 448 / peak are
    # representable in E4M3, with distinct scales across the two H64 halves.
    # H128 uses split-K for three queries and mixed scheduling for 20.
    # The latter requires more than 512 cache rows per query.
    pages = tokens * 8 + 1 if tokens in (3, 20) else 1
    raw = _v32_packed_raw(pages * 65)
    keys = raw[(pages - 1) * 65:]
    num_groups = heads // 8
    groups = torch.arange(num_groups)
    keys[groups, groups] = 0x38
    peaks = torch.where(groups < 8, 2., 1.75) * 2. ** (groups % 8)
    keys[groups, (groups + 1) * (512 // num_groups) - 1] = peaks.to(torch.float8_e4m3fn).view(torch.uint8)
    q = torch.zeros((heads, 576), dtype=torch.bfloat16)
    logits = 128. + torch.arange(heads, dtype=torch.float32)
    q[torch.arange(heads), torch.arange(heads) // 8] = logits.bfloat16()
    repeats = 2048 // num_groups
    ids = (groups + (pages - 1) * 64).int().cuda().repeat_interleave(repeats).repeat(tokens, 1)
    values, sf, lse = _make_v32_fused(q, raw, ids)()
    torch.testing.assert_close(sf, (peaks / 448).cuda()[None, :, None].expand_as(sf))
    expected = keys[:num_groups, :512].view(torch.float8_e4m3fn).float().cuda()
    torch.testing.assert_close(values, expected.repeat_interleave(8, dim=0).expand_as(values),
                               rtol=0.01, atol=0)
    torch.testing.assert_close(lse, (logits + math.log(repeats)).cuda().expand_as(lse))


def test_v32_packed_fused_last_panel():
    # Tile 15 lands in KV bank 0. Only WG1 raises its max there, while WG0
    # can already be publishing FP8 peaks. Both still need the same V rows.
    tokens, topk = 117, 1024
    raw = _v32_packed_raw(65)
    raw[0, :128] = 0x38  # 1.0
    raw[1, :128] = 0x40  # 2.0
    raw[0, 128] = raw[1, 129] = 0x38
    q = torch.zeros((64, 576), dtype=torch.bfloat16)
    q[:32, 128] = q[32:, 129] = 128.
    ids = torch.zeros((tokens, topk), dtype=torch.int32, device="cuda")
    ids[:, -64:-62] = 1
    run = _make_v32_fused(q, raw, ids)
    expected = raw[:2, :512].view(torch.float8_e4m3fn).float().repeat_interleave(32, dim=0).cuda()
    expected_lse = 128. + torch.tensor([topk - 2, 2], dtype=torch.float32).log().repeat_interleave(32).cuda()
    expected_sf = expected[::8].amax(dim=-1, keepdim=True) / 448.
    for _ in range(32):
        values, sf, lse = run()
        torch.testing.assert_close(values, expected.expand_as(values), rtol=0, atol=0)
        torch.testing.assert_close(sf, expected_sf.expand_as(sf))
        torch.testing.assert_close(lse, expected_lse.expand_as(lse))


@pytest.mark.parametrize("heads,tokens,page", [
    (8, 48, 64), (8, 128, 64), (64, 16, 64), (64, 19, 128), (64, 20, 64),
    (64, 40, 64), (64, 45, 128), (64, 48, 64), (64, 80, 64), (64, 85, 64),
    (64, 320, 64), (64, 128, 128), (128, 117, 64),
    (128, 20, 64), (128, 21, 64), (128, 22, 64), (128, 23, 64),
])
def test_v32_packed_fused_decode(heads, tokens, page):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    # Padded pages, all-masked rows, and valid entries crossing a tile boundary.
    # Reserve enough pages to exercise both H64 and H128 tail scheduling.
    mixed = page == 64 and ((heads == 64 and tokens in (48, 85)) or (heads == 128 and 20 <= tokens <= 23))
    pages = tokens * 8 + int(heads == 128) if mixed else 2
    cache = torch.zeros((pages, page + 1, 1, 656), dtype=torch.uint8, device="cuda")
    cache[..., :512] = 0x38  # E4M3 1.0
    cache[..., 512:528] = torch.ones(4, device="cuda", dtype=torch.float32).view(torch.uint8)
    ids = torch.full((tokens, 2048), -1, device="cuda", dtype=torch.int32)
    ids[1::2, 3:3 + 65 * 31:31] = torch.arange(65, device="cuda", dtype=torch.int32)
    # A single live key at and around each tile boundary must survive tail trimming.
    for row, slot in enumerate((31, 32, 63, 64, 127, 128, 2047), start=1):
        ids[2 * row, slot] = page
    if mixed:
        # Give each tail row a distinct denominator, including one empty row.
        prefix = tokens - (39 - tokens) // 3 if heads == 128 else tokens // 39 * 39
        ids[prefix:] = -1
        for i in range(1, tokens - prefix):
            ids[prefix + i, -i:] = pages * page - 1
        if heads == 128:
            # Mix long and short rows. The sampled index can be a hole and
            # must not truncate valid keys in the final partition.
            ids[1::3, 1023] = page
            ids[2::3, 1023] = -1
            ids[2::3, -1] = pages * page - 1
    q = torch.zeros((tokens, heads, 576), device="cuda", dtype=torch.bfloat16)
    raw, sf, lse = decode(**_v32_fused_decode_kwargs(
        q, cache[:, :page], ids, 576 ** -0.5))
    out = raw.view(torch.float8_e4m3fn).float() * sf
    count = (ids >= 0).sum(dim=1).float()
    expected = (count > 0).float()[:, None, None]
    torch.testing.assert_close(out, expected.expand_as(out), rtol=0.01, atol=0)
    log_count = torch.where(count > 0, count.log(), math.inf)
    torch.testing.assert_close(lse, log_count[:, None].expand_as(lse))


@pytest.mark.parametrize("heads,batch,width,scale", [
    (64, 1, 2048, None), (64, 120, 2048, None), (64, 120, 640, None),
    (64, 117, 1024, None), (128, 80, 2048, None),
    (64, 117, 1024, 2.),  # Above the long kernel's scale limit, force H64 direct.
])
def test_v32_packed_preserves_fp8_nan(heads, batch, width, scale):
    # E4M3FN NaN encodings (0x7f and 0xff) in a valid KV row must propagate.
    raw = _v32_packed_raw(fill=0x38)
    raw[1, 0] = 0x7f     # +NaN
    raw[1, 5] = 0xff     # -NaN
    raw[1, 256] = 0x7f   # +NaN in high half
    cache = _v32_packed_cache(raw)
    q = torch.zeros((batch, 1, heads, 576), device="cuda", dtype=torch.bfloat16)
    indices = torch.full((batch, 1, width), -1, dtype=torch.int32, device="cuda")
    indices[:, 0, 0] = 1
    if batch > 1:
        indices[-1, 0, 0] = -1  # Empty row with the same LSE sentinel.
    metadata, splits = flash_mla.get_mla_metadata()
    out, lse = flash_mla.flash_mla_with_kvcache(
        q, cache, None, None, 512, metadata, splits,
        softmax_scale=scale, is_fp8_kvcache=True, indices=indices)
    assert torch.isposinf(lse).all()
    if batch > 1:
        assert (out[-1] == 0).all()
        out = out[:-1]
    for col in (0, 5, 256):
        assert torch.isnan(out[..., col]).all()


@pytest.mark.parametrize("heads,batch,scale", [
    (64, 1, 1.), (128, 1, 2.),  # Generic split-K and packed H128 WG.
    (128, 7, 1.), (128, 11, 1.),  # Native H128 split, including the last small grid.
    (64, 40, 1.), (128, 20, 1.), (128, 23, 1.),  # Whole-query prefix and split tail.
])
def test_v32_packed_mixed_nan_splits(heads, batch, scale):
    raw = _v32_packed_raw(fill=0x38)
    raw[1, 0] = 0x7f
    cache = _v32_packed_cache(raw)
    q = torch.zeros((batch, 1, heads, 576), dtype=torch.bfloat16, device="cuda")
    ids = torch.full((batch, 1, 2048), -1, dtype=torch.int32, device="cuda")
    ids[..., 0] = 0
    metadata, splits = flash_mla.get_mla_metadata()
    # Move the NaN key from the same tile to a separate split. Both must
    # invalidate the row, whereas a genuinely empty split contributes zero.
    for pos in (63, 2047, None):
        ids[..., 1:] = -1
        if pos is not None:
            ids[..., pos] = 1
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, cache, None, None, 512, metadata, splits,
            softmax_scale=scale, is_fp8_kvcache=True, indices=ids)
        if pos is None:
            assert (out == 1).all()
            torch.testing.assert_close(lse, torch.zeros_like(lse))
        else:
            assert torch.isnan(out).all()
            assert torch.isposinf(lse).all()


@pytest.mark.parametrize("offset", [1, 2, 4, 8])
def test_v32_packed_output_alignment(offset):
    # A contiguous view can still start on an unaligned BF16 element.
    q = torch.zeros((7, 1, 128, 576), dtype=torch.bfloat16, device="cuda")
    cache = _v32_packed_cache(_v32_packed_raw(fill=0x38))
    ids = torch.zeros((7, 1, 2048), dtype=torch.int32, device="cuda")
    buf = q.new_full((7 * 128 * 512 + 16,), -1.)
    out = buf[offset:offset + 7 * 128 * 512].view(7, 1, 128, 512)

    def decode():
        return flash_mla.flash_mla_with_kvcache(
            q, cache, None, None, 512, *flash_mla.get_mla_metadata(),
            is_fp8_kvcache=True, indices=ids, out=out)

    if out.data_ptr() % 16:
        with pytest.raises(RuntimeError, match="16-byte-aligned"):
            decode()
        assert (buf == -1).all()
    else:
        actual, _ = decode()
        assert actual.data_ptr() == out.data_ptr()
        assert (out == 1).all()
        assert (buf[:offset] == -1).all() and (buf[-8:] == -1).all()


@pytest.mark.parametrize("scale", [0., -0.125])
@pytest.mark.parametrize("with_sink", [False, True])
def test_v32_packed_nonpositive_scale(scale, with_sink):
    # Two live keys, holes, a truncated row and an empty row. Large logits
    # force the maximum to be taken after applying a negative scale.
    raw = _v32_packed_raw()
    raw[0, :512], raw[1, :512] = 0x38, 0x40
    cache = _v32_packed_cache(raw)
    q = torch.zeros((3, 1, 64, 576), dtype=torch.bfloat16, device="cuda")
    q[..., 0] = torch.tensor([1., -1., 1024., -1024.], device="cuda").repeat(16)
    ids = torch.full((3, 1, 256), -1, dtype=torch.int32, device="cuda")
    ids[..., 0], ids[..., -1] = 0, 1
    lengths = torch.tensor([256, 1, 0], dtype=torch.int32, device="cuda")
    sink = torch.zeros(64, dtype=torch.float32, device="cuda") if with_sink else None
    metadata, splits = flash_mla.get_mla_metadata()
    out, lse = flash_mla.flash_mla_with_kvcache(
        q, cache, None, None, 512, metadata, splits, softmax_scale=scale,
        is_fp8_kvcache=True, indices=ids, topk_length=lengths, attn_sink=sink)
    x = q[0, 0, :, 0].float() * scale
    log_z = torch.stack((torch.logaddexp(x, 2 * x), x, torch.full_like(x, math.inf)))
    expected = torch.stack((1 + x.sigmoid(), torch.ones_like(x), torch.zeros_like(x)))
    if with_sink:
        expected *= log_z.sigmoid()
    torch.testing.assert_close(lse.squeeze(-1), log_z, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out[:, 0].float(), expected[..., None].expand_as(out[:, 0]),
                               rtol=0.005, atol=1e-6)


@pytest.mark.parametrize("topk", [256, 2048])
@pytest.mark.parametrize("heads", [64, 128])
def test_v32_packed_fused_split_masking(topk, heads):
    # Generic and head-split FP8 output both zero invalid rows.
    raw = _v32_packed_raw(65)
    raw[0, :512], raw[1, :512] = 0x38, 0x40
    raw[2, 0] = 0xff
    q = torch.zeros((heads, 576), dtype=torch.bfloat16)
    q[:, 0] = 1.
    ids = torch.full((3, topk), -1, dtype=torch.int32, device="cuda")
    ids[:2, 0], ids[0, -1], ids[1, -1] = 0, 1, 2
    for scale in (0., -0.125, 1.):
        values, sf, lse = _make_v32_fused(q, raw, ids, scale)()
        expected = 1. + 1. / (1. + math.exp(-scale))
        torch.testing.assert_close(values[0], torch.full_like(values[0], expected), rtol=0.005, atol=0)
        torch.testing.assert_close(lse[0], torch.full_like(lse[0], scale + math.log1p(math.exp(scale))))
        assert torch.isfinite(sf).all()
        assert (values[1:] == 0).all()
        assert torch.isposinf(lse[1:]).all()


@pytest.mark.parametrize("heads,tokens,topk", [
    (64, 117, 1024), (64, 120, 640), (128, 117, 1024),
])
def test_v32_packed_tiny_scale_masking(heads, tokens, topk):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    # With sm_scale = ln(2) / 8192, scaling a finite mask before comparing
    # against MAX_INIT_VAL_SM (-1e30) would leak masked keys. Verify both
    # all-masked rows (lse == +inf) and single-valid rows on unfused and fused.
    sm_scale = math.log(2.0) / 8192.0
    raw = _v32_packed_raw(65, fill=0x38)
    cache_unfused = _v32_packed_cache(raw[:64])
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

    cache_fused = raw.cuda().view(1, 65, 1, 656)[:, :64]
    out_fp8, sf, lse_f = decode(**_v32_fused_decode_kwargs(
        q.squeeze(1), cache_fused, indices.squeeze(1), sm_scale))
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
    counts = valid_keys(flat_ids, rows, lengths.flatten()).sum(-1)
    lse = result[-1].transpose(1, 2).flatten(0, 1) if natural else result[-1]
    live = counts > 0
    expected = counts[live].float().log() if natural else counts[live].float().log2()
    torch.testing.assert_close(lse[live], expected[:, None].expand(-1, 64), atol=1e-4, rtol=0)


@pytest.mark.parametrize('width', [512, 2048])
def test_d576_flat_decode_full_grid_graph(width):
    torch.manual_seed(25100 + width)
    run_d576_flat_decode_graph(width, bf16=False, with_lengths=True, partial_tail=False)


@pytest.mark.parametrize('bf16', [False, True])
@pytest.mark.parametrize('with_lengths', [False, True])
@pytest.mark.parametrize('width', [256, 320, 384, 448, 704])
def test_d576_partial_tail_key_decode_graph(bf16, with_lengths, width):
    """Widths 256-448 and the 704-key partial tail must respect each row's end."""
    torch.manual_seed(25400 + 2 * int(bf16) + int(with_lengths))
    run_d576_flat_decode_graph(width, bf16, with_lengths, partial_tail=True)


def run_d576_flat_decode_graph(width, bf16, with_lengths, *, partial_tail):
    tokens, rows = tokens_for(), 512
    q, kv = random_fp8((tokens, 64, 576)), random_fp8((rows, 1, 576))
    if bf16:
        q = q.to(torch.bfloat16)
    ids = torch.empty(tokens, 1, width, device='cuda', dtype=torch.int32)
    lengths = torch.empty(tokens, device='cuda', dtype=torch.int32)
    used = lengths if with_lengths else torch.full_like(lengths, width)
    sink = sink_values()
    out = torch.empty(tokens, 64, 512, device='cuda', dtype=torch.bfloat16)

    def call():
        return quantized_attention('decode', q, kv, ids,
                                   topk_length=lengths if with_lengths else None,
                                   attn_sink=sink, out=out)

    def validate(result):
        assert result[0].data_ptr() == out.data_ptr()
        check(result, reference(q, kv, ids, lengths=used, sink=sink))

    refresh(ids, lengths, rows)
    if partial_tail:
        ids[..., -64:].random_(rows)
        lengths[-1] = width
    validate(call())
    graph, result = capture(call)

    if not partial_tail:
        q.copy_(random_fp8(q.shape))
        kv.copy_(random_fp8(kv.shape))
        refresh(ids, lengths, rows, 3)
        graph.replay()
        validate(result)
        q.zero_()
        graph.replay()
        validate(result)
        equal_score_lse(result, ids, lengths, rows)
        return

    for shift, last_length in ((3, width), (4, width - 64), (5, 0), (1, None)):
        q.copy_(random_fp8(q.shape).to(q.dtype))
        refresh(ids, lengths, rows, shift)
        if last_length is None:
            # Keep full lengths but mask the last two rows' tail blocks.
            lengths.fill_(width)
            ids[-1, 0, -64:] = -1
            ids[-2, 0, -64:] = rows
        else:
            ids[..., -64:].random_(rows)
            lengths[0], lengths[1], lengths[2] = width - 64, width, 0
            lengths[-1] = last_length
        graph.replay()
        validate(result)
        # Equal scores check the exact valid-key count through LSE.
        q.zero_()
        graph.replay()
        equal_score_lse(result, ids, used, rows)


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
    ids = masked_indices(len(kv), (queries, 1, width))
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


# V3.2 fused prefill and decode use natural-log LSE.
FP8 = torch.float8_e4m3fn


def fused_args(q, positions=None, angles=None, *, sm_scale=576 ** -0.5, native=True, **kwargs):
    tokens, heads, _ = q.shape
    if positions is None:
        positions = torch.zeros(tokens, device=q.device, dtype=torch.int32)
        angles = torch.zeros(1, 64, device=q.device)
        angles[:, :32] = 1.
    if q.dtype == torch.bfloat16:
        q = permute_q(q)
        if native:
            kwargs["use_fp8_compute"] = True
    return dict(
        q=q, enable_q_norm=False, rms_norm_eps=1e-6, token_positions=positions,
        is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles, n_wv_group=heads // 8,
        num_per_channels=4096, use_tma_aligned_col_major_sf=False, round_sf=False,
        use_packed_ue8m0=False, sm_scale=sm_scale, **kwargs,
    )


def quarter_turns(tokens, turns=2):
    # Exact +90 and -90 degree turns keep both E4M3 Q paths bit-identical.
    angles = torch.zeros(2, 64, device="cuda", dtype=torch.float32)
    angles[0, 32:], angles[1, 32:] = 1., -1.
    return torch.arange(tokens, device="cuda", dtype=torch.int32) % turns, angles[:turns]


def assert_same(left, right):
    assert len(left) == len(right)
    for x, y in zip(left, right):
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def pack_cache(nope, scales, rope_keys, page, padding=0):
    pages = len(nope) // page
    storage = torch.full((pages, page + padding, 1, 656), 0x7f, device=nope.device, dtype=torch.uint8)
    cache = storage[:, :page]
    scales = scales.expand(len(nope), 4)
    for start, end, field in ((0, 512, nope), (512, 528, scales), (528, 656, rope_keys)):
        cache[..., start:end].copy_(field.view(torch.uint8).reshape(pages, page, 1, end - start))
    return cache


def flip_cache(rows, *, rescale=True):
    rows[..., :512].bitwise_xor_(128)
    if rescale:
        rows[..., 512:528].view(torch.float32).mul_(0.5)
    rows[..., 528:].view(torch.bfloat16).neg_()


def unpack_cache(cache):
    # Packed rows carry their scales. kv_scale only affects FP8 staging.
    rows = cache.view(torch.uint8).reshape(-1, 656)
    nope = rows[:, :512].view(FP8).float().view(-1, 4, 128)
    scales = rows[:, 512:528].view(torch.float32)
    rope_keys = rows[:, 528:].view(torch.bfloat16).float()
    return torch.cat(((nope * scales.unsqueeze(-1)).flatten(1), rope_keys), dim=-1)


def permute_q(q):
    t, h, dim = q.shape
    return q.reshape(t, h, dim // 16, 16).transpose(1, 2).contiguous().reshape_as(q)


def natural_fp8_q(q, positions, angles, q_scale=1.):
    return (rope(q, positions, angles).float() / q_scale).to(FP8).contiguous()


def q_view(src, padding, offset):
    tokens, heads, dim = src.shape
    stride = heads * dim + padding
    storage = src.new_empty(offset + (tokens - 1) * stride + heads * dim, dtype=torch.uint8)
    return storage.as_strided(src.shape, (stride, dim, 1), offset)


def aligned_padded_q(src, padding=16, dtype=None, *, offset=0):
    assert padding % 16 == 0 and src.dtype in (FP8, torch.uint8)
    return q_view(src, padding, offset).copy_(src.view(torch.uint8)).view(dtype or src.dtype)


def unpack_output(result, heads):
    data, sf, _ = result
    t = len(data)
    assert sf.dtype == torch.float32 and sf.shape == (t, heads // 8, 1)
    out = (data.float() * sf).view(t, heads // 8, 16, 8, 32)
    return out.transpose(2, 3).reshape(t, heads, 512)


def rope(x, positions, cache):
    x = x.clone()
    tail = x[..., -64:].reshape(*x.shape[:-1], 32, 2)
    angles = cache[positions.long()].double()
    c, s = angles[:, None, :32], angles[:, None, 32:]
    a, b = tail[..., 0].clone(), tail[..., 1].clone()
    tail[..., 0] = a * c - b * s
    tail[..., 1] = a * s + b * c
    return x


def fused_reference(q, cache, ids, args, take=slice(None)):
    # CPU FP64 reference. Paged tests start from BF16 Q before RoPE. Flat
    # tests supply the exact E4M3 Q and KV seen by attention.
    idx = ids[take].long()
    if cache.shape[-1] == 656:
        pages, page = cache.shape[:2]
        rows = pages * page
        pos = args["token_positions"][take].cpu()
        qr = rope(q[take].cpu().double(), pos, args["cos_sin_cache"].cpu()).bfloat16().double()
        # Gather only sampled keys before transferring large paged pools.
        i = idx.clamp(0, rows - 1)
        kv = unpack_cache(cache.view(torch.uint8)[i // page, i % page]).view(*idx.shape, 576).cpu().double()
    else:
        pool = cache.view(torch.uint8).reshape(-1, 576).cpu()
        rows = len(pool)
        qr = q.float()[take].cpu().double() * args.get("q_scale", 1.)
        kv = pool[idx.cpu().clamp(0, rows - 1)].view(FP8).double() * args.get("kv_scale", 1.)
    lengths, sink = args.get("topk_length"), args.get("attn_sink")
    valid = valid_keys(idx.cpu(), rows, lengths[take].cpu() if lengths is not None else None)
    out, lse, scores = masked_attention(
        qr, kv, valid, sink.cpu() if sink is not None else None, args["sm_scale"])
    return out, lse.masked_fill(torch.isneginf(lse), torch.inf), scores.amax(-1), valid


def check_fused_layout(result, tokens, heads):
    data, sf, log = result[0], result[1], result[-1]
    assert data.shape == (tokens, heads // 8, 4096) and data.dtype == FP8
    assert sf.shape == (tokens, heads // 8, 1) and sf.dtype == torch.float32
    assert torch.isfinite(sf).all() and sf.gt(0).all()
    assert log.shape == (tokens, heads) and log.dtype == torch.float32
    return data, sf, log


def check_fused(result, expected, tolerance=0.065, *, take=slice(None), strict=False):
    ref, lse, peak, _ = expected
    heads = ref.shape[1]
    data, sf, log = check_fused_layout(result, len(result[0]), heads)
    if len(result) == 4:
        maxima = result[2]
        assert maxima.shape == log.shape and maxima.dtype == torch.float32
        torch.testing.assert_close(maxima[take].cpu().double(), peak, atol=0.005, rtol=0.002)
    sampled = data.view(torch.uint8)[take].view(data.dtype)
    log = log[take]
    out = unpack_output((sampled, sf[take], log), heads).cpu().double()
    check_l2(out, ref, 0.04 if strict else tolerance)
    atol, rtol = (0.003, 0.0005) if strict else (0.10, 0.015)
    actual, empty = log.cpu().double(), torch.isinf(lse)
    torch.testing.assert_close(actual, lse, atol=atol, rtol=rtol)
    assert torch.isposinf(actual[empty]).all() and (out[empty] == 0).all()
    return out


def check_fused_decode(result, q, ids, args, take, flat_q=None, flat_kv=None):
    assert len(result) == 3 and len(result[0]) == len(q)
    expected = fused_reference(q, args["k_cache"], ids, args, take)
    restored = check_fused(result, expected, take=take)
    if flat_q is None:
        return
    # Keep the full grid for kernel selection. Unfused LSE uses log2 and -inf for empty rows.
    out, log = quantized_attention(
        "decode", flat_q, flat_kv, ids[:, None].contiguous(), sm_scale=args["sm_scale"],
        attn_sink=args.get("attn_sink"), topk_length=args.get("topk_length"))
    assert out.shape == (*q.shape[:2], 512) and log.shape == q.shape[:2]
    sampled = out[take].cpu(), log[take].cpu()
    check(sampled, expected[:2], tolerance=0.065)
    lse = expected[1]
    live = torch.isfinite(lse)
    assert live.any() and not live.all()
    torch.testing.assert_close(sampled[1].double()[live] * math.log(2), lse[live], atol=0.10, rtol=0.015)
    check_l2(restored, sampled[0].double(), 0.065)


def _flat_layout(pages, page=128, *, swap=False, tail=False):
    return page, pages, swap, tail


def _h64_cases(cases, **options):
    # H64 with 128 rows per page. The sink can change the pool size at fixed T and K.
    return {(64, tokens, width, False, sink): _flat_layout(pages, **options)
            for tokens, width, pages, sink in cases}


# (heads, tokens, width, ragged, sink) maps to (page, pages, swap, tail).
# None exercises strided indices without the flat decode comparison.
_DECODE_SCHEDULES = {
    (64, 4, 320, False, False): None,
    (8, 16, 256, True, True): None,
    (64, 40, 2048, True, False): None,
    (64, 79, 641, True, True): None,
    (8, 52, 1024, False, True): None,
    (8, 128, 640, False, True): _flat_layout(7, page=65),
    (8, 128, 2048, False, True): _flat_layout(256),
    **_h64_cases([(96, 640, 1024, True), (80, 640, 256, True), (256, 256, 32, True)]),
    (64, 128, 640, False, True): None,
    (64, 128, 640, True, False): None,
    (64, 1024, 640, False, False): _flat_layout(7, page=65),
    (64, 1024, 2048, False, True): _flat_layout(8, page=257),
    (64, 512, 640, False, True): _flat_layout(1024),
    (64, 2048, 2048, False, True): _flat_layout(31, page=129),
    (64, 128, 2048, False, True): _flat_layout(1024),
    (64, 79, 640, False, True): _flat_layout(960, page=129, swap=True),
    **_h64_cases([(160, 640, 1024, True), (64, 640, 128, True), (256, 640, 1024, True)], swap=True),
    (64, 80, 1536, False, True): _flat_layout(1024),
    **_h64_cases([(79, 1792, 1025, True), (97, 2048, 1536, False), (1640, 640, 1025, True)], swap=True),
    (64, 5120, 2048, False, True): _flat_layout(2048),
    # Adjacent index counts at twice the pool size, then odd 64-key tile counts.
    **_h64_cases([
        (409, 640, 1025, False), (410, 640, 1025, True),
        (255, 2048, 2048, True), (256, 2048, 2048, False),
        (128, 320, 32, True), (512, 576, 1024, False), (512, 704, 1025, True),
        (264, 1984, 2048, False), (265, 1984, 2048, True),
        (78, 448, 32, True), (78, 320, 32, False),
        (312, 704, 1024, True), (313, 704, 1024, False),
    ], swap=True),
    # Compare both sides of each scheduling boundary with opposite sink settings.
    **_h64_cases([
        (716, 640, 2048, False), (717, 640, 2048, True),
        (223, 2048, 2048, True), (224, 2048, 2048, False),
        (716, 704, 2048, False), (717, 704, 2048, True),
        (1638, 320, 2048, True), (1639, 320, 2048, False),
        (511, 2048, 512, False), (512, 2048, 512, True),
    ]),
    # Short batches and tail-wave splits.
    (64, 40, 640, False, False): _flat_layout(160, swap=True),
    (64, 78, 640, False, True): _flat_layout(161, swap=True, tail=True),
    **_h64_cases([
        (41, 768, 192, False), (43, 896, 224, True), (60, 1024, 256, False),
        (76, 1152, 324, True), (77, 1280, 360, False), (78, 1280, 361, True),
    ], swap=True),
    (64, 78, 640, False, False): _flat_layout(2048, swap=True, tail=True),
    **_h64_cases([
        (86, 640, 2048, True), (87, 640, 2048, False),
        (79, 1024, 2048, True), (86, 1024, 2048, False), (87, 1024, 2048, True),
        (98, 2048, 2048, False), (157, 2048, 2048, True), (164, 640, 2048, False),
        (175, 1536, 2048, True), (176, 1536, 2048, False),
        (79, 704, 512, False), (86, 1088, 768, True), (97, 1984, 2048, False),
        (157, 1600, 2048, True), (175, 1536, 512, False), (175, 1984, 2048, True),
    ], tail=True),
}


def _v32_native_fp8_args(tokens=5, topk=128, bf16=False, heads=8, *, cache=None):
    dev = "cuda"
    q = torch.zeros(tokens, heads, 576, device=dev, dtype=torch.bfloat16)
    q[..., 0] = 1.
    if cache is None:
        cache = torch.zeros(1, topk, 1, 656, device=dev, dtype=torch.uint8)
        cache[..., :512].view(FP8).fill_(0.5)
        cache[..., 512:528].view(torch.float32).fill_(1.)
    ids = torch.zeros(tokens, topk, device=dev, dtype=torch.int32)
    return fused_args(q if bf16 else q.to(FP8), k_cache=cache,
                       indices_in_kvcache=ids, attn_sink=torch.zeros(heads, device=dev))


def _v32_prefill_args(rows, width, tokens=1):
    q = torch.zeros(tokens, 8, 576, device="cuda", dtype=torch.bfloat16)
    q[..., 0] = 1.
    kv = torch.full((rows, 1, 576), 0.5, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(tokens, 1, width, device="cuda", dtype=torch.int32)
    return fused_args(q.to(FP8), kv=kv, indices=ids)


class TestV32FusedFP8:
    @pytest.fixture(autouse=True)
    def inference_mode(self):
        with torch.inference_mode():
            yield

    @pytest.mark.parametrize("heads,tokens,width,q_dtype,kv_dtype", [
        (8, 5, 67, torch.bfloat16, torch.bfloat16),
        (8, 96, 128, torch.bfloat16, torch.bfloat16),
        (8, 128, 640, torch.bfloat16, FP8),
        (64, 5, 640, FP8, torch.uint8),
        (64, 12, 640, FP8, FP8),
        (64, 16, 2048, FP8, FP8),
        (128, 16, 2048, torch.bfloat16, torch.bfloat16),
        (128, 5, 640, torch.uint8, FP8),
        (128, 5, 129, torch.bfloat16, FP8),
        (128, 17, 65, torch.uint8, torch.bfloat16),
        (64, 40, 256, FP8, FP8),
        (64, 40, 640, torch.uint8, FP8),
        (128, 20, 640, torch.bfloat16, torch.bfloat16),
    ])
    def test_v32_native_fp8_prefill(self, heads, tokens, width, q_dtype, kv_dtype):
        torch.manual_seed(735)
        rows, dev = 271, "cuda"
        q_scale, kv_scale = 0.5, 0.25
        q = torch.randn(tokens, heads, 576, device=dev, dtype=torch.bfloat16)
        kv = torch.randn(rows, 1, 576, device=dev, dtype=torch.bfloat16)
        positions, angles = quarter_turns(tokens)
        q8 = natural_fp8_q(q, positions, angles, q_scale)
        dense = tokens >= 20  # Contiguous resident-Q scan vs strided compact gather.
        kv8 = (kv.float() / kv_scale).to(FP8)
        if not dense:
            kv8 = aligned_padded_q(kv8)
        pitch = width if dense else width + 4
        ids = masked_indices(rows, (tokens, 1, pitch), (3, 13), (7, 17))[..., :width]
        ids[3].fill_(-1)
        ids[3, 0, -1] = rows - 1
        lengths = ids.new_full((tokens,), width)
        lengths[:5] = ids.new_tensor([0, 64, 65, width, width + 1])
        sink = torch.linspace(-1., 1., heads, device=dev, dtype=torch.float32)
        # Dense uint8 Q and short Split-KV grids use the full index list.
        vector_load = dense and q_dtype == torch.uint8
        split = heads >= 64 and tokens <= 16 and (width == 2048 or heads == 128 and width == 640)
        if q_dtype != torch.bfloat16:
            q = q8.view(q_dtype) if vector_load else aligned_padded_q(q8, dtype=q_dtype)
        args = fused_args(
            q, positions, angles, indices=ids, attn_sink=sink, q_scale=q_scale, kv_scale=kv_scale,
            topk_length=None if vector_load or split else lengths,
            kv=kv if kv_dtype == torch.bfloat16 else kv8.view(kv_dtype),
        )

        def verify(result):
            maxima, lse = result[2:]
            assert maxima.shape == (tokens, heads)
            expected = fused_reference(q8, kv8, ids[:, 0], args)
            check_fused(result, expected, strict=True)
            valid = expected[-1]
            if valid[3].sum() == 1:
                torch.testing.assert_close(maxima[3], lse[3], atol=2e-6, rtol=1e-6)

        verify(prefill(**args))
        graph, replay = capture_graph(prefill, **args)
        lengths.fill_(width)
        ids[3].fill_(-1)
        sink.neg_()
        kv.neg_()
        kv8.view(torch.uint8).bitwise_xor_(128)
        graph.replay()
        verify(replay)

        if heads == 64 and q_dtype != torch.bfloat16 and kv_dtype != torch.bfloat16:
            # The same E4M3 rows serve as flat prefill KV and a single decode page.
            flat = kv8.contiguous()
            direct = fused_args(q, q_scale=q_scale, kv_scale=kv_scale, topk_length=args["topk_length"])
            direct["num_per_channels"] = 0
            graph, (pf, dec) = capture(lambda: (
                prefill(**direct, kv=flat, indices=ids),
                decode(**direct, k_cache=flat[None], indices_in_kvcache=ids[:, 0])))
            # Replay the same graph across the head/KV split boundary.
            lengths[:3] = ids.new_tensor([0, 64, 65])
            if tokens == 12:
                lengths[1], lengths[4] = 256, 257
            graph.replay()
            ref, lse, peak, _ = fused_reference(q8, flat, ids[:, 0], direct, slice(5))
            for out, sf, *_, log in (pf, dec):
                assert out.shape == (tokens, 64, 512) and out.dtype == torch.bfloat16
                assert out.is_contiguous() and sf is None and not out[3].count_nonzero()
                check_l2(out[:5].cpu(), ref, 0.04)
                torch.testing.assert_close(log[:5].cpu(), lse.float(), atol=0.003, rtol=0.0005)
            torch.testing.assert_close(pf[2][:5].cpu(), peak.float(), atol=0.005, rtol=0.002)

    @pytest.mark.parametrize("heads,tokens,width,page_size,padding,cache_dtype,q_scale,kv_scale", [
        (8, 5, 67, 31, 1, FP8, 1.0, 1.0),
        (64, 5, 67, 64, 1, torch.uint8, 0.5, 0.25),
        (64, 17, 67, 128, 0, FP8, 1.0, 1.0),
        (8, 6, 2176, 64, 1, torch.uint8, 1.0, 1.0),
        (64, 6, 641, 31, 2, FP8, 0.5, 0.25),
    ])
    def test_fp8_mega_v32_packed_cache_replay(
        self, heads, tokens, width, page_size, padding, cache_dtype, q_scale, kv_scale
    ):
        pages = 3
        device = "cuda"
        rows = torch.arange(pages * page_size, device=device)
        channels = torch.arange(512, device=device)
        nope = (((rows[:, None] * (channels % 5 + 1) + channels * 3) % 7 - 3) * 0.25)
        nope = nope.to(FP8)
        group_scales = torch.tensor([0.125, 0.25, 0.5, 0.75], device=device)
        scales = (1 + rows[:, None] % 2) * group_scales
        rope_keys = torch.zeros(rows.numel(), 64, device=device, dtype=torch.bfloat16)
        rope_keys[:, 0] = (rows % 7 - 3) * 0.5
        rope_keys[:, 1] = (rows % 5 - 2) * 0.5
        rope_keys[:, 3] = (rows % 11 - 5) * 0.25
        rope_keys[page_size + 1, :2] = rope_keys.new_tensor([2, 4])

        cache = pack_cache(nope, scales, rope_keys, page_size, padding).view(cache_dtype)

        q = torch.zeros(tokens, heads, 576, device=device, dtype=torch.bfloat16)
        q[..., [0, 129, 260, 391, 512, 513]] = q.new_tensor([2, -2, 1, -1, 8, -4])
        q[..., 514] = (torch.arange(heads, device=device) % 5 - 2) * 0.5
        positions, angles = quarter_turns(tokens)

        ids = ((torch.arange(width, device=device) * 17 + rows[:tokens, None]) % rows.numel()).int()
        ids[0, :4] = ids.new_tensor([-1, page_size + 1, 2**31 - 1, -2])
        ids[1, 2] = -1
        lengths = ids.new_full((tokens,), width)
        lengths[:5].copy_(ids.new_tensor([4, 65, 67, 0, -1]))
        if width > 67:
            # Only the last partition is live. The rest have positive length but
            # contain no valid keys. Replay turns this row into a full list.
            ids[-1, :-1] = -1
            ids[-1, -1] = page_size + 1
        sink = torch.linspace(-0.5, 0.5, heads, device=device, dtype=torch.float32)
        args = fused_args(q, positions, angles, native=False, k_cache=cache,
                           indices_in_kvcache=ids, topk_length=lengths, attn_sink=sink)
        fp8_q = natural_fp8_q(q, positions, angles, q_scale)
        scaled = dict(args, q_scale=q_scale, kv_scale=kv_scale)
        native_args, fp8_args = dict(scaled, use_fp8_compute=True), dict(scaled, q=fp8_q)
        expected = fused_reference(q, cache, ids, args)
        check_fused(decode(**args), expected, tolerance=0.045)
        native, fp8_out = decode(**native_args), decode(**fp8_args)
        check_fused(native, expected)
        check_fused(fp8_out, expected)
        assert_same(fp8_out, native)
        assert_same(decode(**fp8_args, use_fp8_compute=True), fp8_out)
        for extra_q in (fp8_q.view(torch.uint8), aligned_padded_q(fp8_q, dtype=torch.uint8),
                        aligned_padded_q(fp8_q)):
            assert_same(decode(**(fp8_args | {"q": extra_q})), native)

        graphs = []
        for call_args in (native_args, fp8_args):
            graph, replay = capture_graph(decode, **call_args)
            graph.replay()
            check_fused(replay, expected)
            graphs.append((call_args, graph, replay, replay[0].clone(), replay[2].clone()))

        positions.bitwise_xor_(1)
        ids[1, :2] = ids.new_tensor([2 * page_size + 1, 2**31 - 1])
        ids[3, 0] = page_size + 1
        lengths[:5].copy_(ids.new_tensor([0, 2, 64, 1, width + 2]))
        if width > 67:
            ids[-1].copy_(ids[4])
        # Change both the packed cache and Q so replay cannot reuse stale scores.
        flip_cache(cache.view(torch.uint8))
        q.mul_(-0.5)
        args["q"].copy_(permute_q(q))
        fp8_q.copy_(natural_fp8_q(q, positions, angles, q_scale))
        sink.add_(0.25)
        expected = fused_reference(q, cache, ids, args)
        for graph_args, graph, replay, first_out, first_lse in graphs:
            graph.replay()
            check_fused(replay, expected)
            assert not torch.equal(first_out.view(torch.uint8), replay[0].view(torch.uint8))
            assert not torch.equal(first_lse, replay[2])
            assert_same(replay, decode(**graph_args))

    @pytest.mark.parametrize("bf16_q", [False, True])
    @pytest.mark.parametrize("heads,tokens,width,ragged,sink", list(_DECODE_SCHEDULES))
    def test_v32_fp8_decode_schedules(self, heads, tokens, width, ragged, sink, bf16_q):
        torch.manual_seed(12861)
        dev = "cuda"
        shape = (heads, tokens, width)
        layout = _DECODE_SCHEDULES[heads, tokens, width, ragged, sink]
        compare_flat = layout is not None
        page, pages, swap_validity, tail_split = layout or (128, 3, False, False)
        tight = shape == (64, 512, 640)
        cover_pool = shape in ((64, 2048, 2048), (64, 5120, 2048))
        kv_rows = page * pages
        q = torch.randn(tokens, heads, 576, device=dev, dtype=torch.bfloat16) * 0.3
        if compare_flat:
            positions, angles = quarter_turns(tokens)
        else:
            phase = torch.arange(8, device=dev)[:, None] * torch.arange(32, device=dev)[None, :] / 32.
            angles = torch.cat((phase.cos(), phase.sin()), -1)
            positions = torch.arange(tokens, device=dev, dtype=torch.int32) % len(angles)
        q_rot = None
        if not bf16_q:
            q_rot = natural_fp8_q(q, positions, angles)
            # Exercise Q pointers and strides aligned to 16 bytes but not 128 bytes.
            if shape == (64, 41, 768):
                q_rot = aligned_padded_q(q_rot, padding=0, offset=16)
            elif shape == (64, 43, 896):
                q_rot = aligned_padded_q(q_rot)
        bias = torch.randn(heads, device=dev) if sink else None
        bits = torch.iinfo(torch.int32)
        split = 78 * (tokens // 78)

        def mask_ids(rows):
            rows[..., 5::13] = -1
            if compare_flat:
                rows[..., 7::17], rows[..., 11::19], rows[..., 13::23] = bits.min, bits.max, kv_rows + 5

        def make_ids(offset):
            limit, pitch = (kv_rows // 2, width) if compare_flat else (kv_rows, width + 4)
            rows = torch.randint(limit, (tokens, pitch), device=dev, dtype=torch.int32)[:, :width]
            if offset:
                rows.add_(offset)
            mask_ids(rows)
            rows[0, :-1], rows[0, -1], rows[1] = -1, offset + limit - 1, bits.max
            if not compare_flat:
                return rows
            rows[2] = offset + limit - 1  # One duplicated key.
            if swap_validity or tail_split:
                seq = torch.arange(width, dtype=torch.int32, device=dev) + offset
                if swap_validity:
                    rows[3], rows[4] = (-1, seq) if offset else (seq, -1)
                if tail_split and tokens > 78:
                    mask_ids(seq)
                    rows[-1] = seq if offset else -1
                    if tokens - split > 1:
                        rows[split] = -1 if offset else seq
            if cover_pool:
                if not offset:
                    # Touch every cache row once, then isolate the last one on replay.
                    count = math.ceil(kv_rows / width)
                    cover = torch.arange(count * width, device=dev, dtype=torch.int32)
                    rows[6:6 + count] = cover.view(count, width) % kv_rows
                else:
                    rows[rows == kv_rows - 1] = kv_rows - 2
                    rows[-1], rows[-1, -1] = -1, kv_rows - 1
            return rows

        ids = make_ids(0)
        if tight:
            # Dense indices aligned to 4 but not 16 bytes.
            ids = ids.new_empty(ids.numel() + 1)[1:].view_as(ids).copy_(ids)
        lengths = ids.new_full((tokens,), width) if ragged else None
        if ragged:
            lengths[2:5] = ids.new_tensor([-1, 65, width + 7])
        samples = set(range(min(5, tokens))) | {tokens - 1}
        if compare_flat:
            samples.add(tokens // 2)
        if tail_split:
            samples.update((split - 1, min(split, tokens - 1)))
        kv = torch.randn(kv_rows, 576, device=dev, dtype=torch.bfloat16) * 0.3
        raw = kv[:, :512].to(FP8)
        scales = torch.ones(4, device=dev)
        if compare_flat:
            kv[:, 512:] = kv[:, 512:].to(FP8).to(kv.dtype)
            if width == 640:
                # Zero the mantissa so scaling by 0.75 is exact.
                scales = torch.tensor([0.75, 0.5, 2., 1.], device=dev)
                raw.view(torch.uint8)[:, :128].bitwise_and_(0xF8)
        cache = pack_cache(raw, scales, kv[:, 512:], page, padding=0 if tight else 1)
        args = fused_args(q if bf16_q else q_rot, positions, angles, topk_length=lengths,
                           attn_sink=bias, k_cache=cache, indices_in_kvcache=ids)
        if cover_pool:
            args["kv_scale"] = 0.5
        take = torch.tensor(sorted(samples), device=dev)

        def verify(result):
            assert result[1].is_contiguous()
            flat_q = flat = None
            if compare_flat:
                flat = unpack_cache(cache).to(FP8).view(kv_rows, 1, 576)
                flat_q = natural_fp8_q(q, positions, angles) if bf16_q else q_rot.contiguous()
            check_fused_decode(result, q, ids, args, take, flat_q, flat)

        # Include transient allocations in the unsplit workspace bound.
        key = "allocated_bytes.all.allocated"
        bound_workspace = shape in {(8, 128, 2048), (64, 512, 2048)}
        if bound_workspace:
            before = torch.cuda.memory_stats(q.device)[key]
        first = decode(**args)
        if bound_workspace:
            assert 0 < torch.cuda.memory_stats(q.device)[key] - before < kv_rows * 576
        verify(first)
        graph, replay = capture_graph(decode, **args)
        positions.add_(1).remainder_(len(angles))
        if q_rot is not None:
            q_rot.copy_(natural_fp8_q(q, positions, angles))
        if compare_flat:
            # Replay uses the second half up to the last row; rewrite only that row.
            ids.copy_(make_ids(kv_rows - kv_rows // 2))
            flip_cache(cache[-1, -1, 0])
        else:
            ids[0].fill_(-1)
            ids[-1].copy_(torch.arange(width, device=dev) % kv_rows)
        if ragged:
            lengths[0], lengths[-1], lengths[2] = 0, width, width
        graph.replay()
        verify(replay)
        if compare_flat:
            assert not torch.equal(first[0].view(torch.uint8), replay[0].view(torch.uint8))
        assert_same(replay, decode(**args))

    @pytest.mark.parametrize("bf16_q", [False, True])
    def test_fp8_mega_v32_requantization(self, bf16_q):
        # One key and one nonzero Q coordinate per head expose the staged E4M3
        # value directly in LSE. Mix power-of-two and arbitrary scales in a row.
        codes = torch.arange(256, dtype=torch.uint8)
        codes = codes[(codes & 127) != 127]
        scales = torch.tensor([2.**-14, 2.**-8, 0.3, 1., 2., 128., 256.])
        codes = codes.repeat_interleave(len(scales))
        tokens, heads = len(codes), 8
        blocks = torch.stack([scales.roll(i) for i in range(4)], dim=1).repeat(tokens // len(scales), 1)
        expected = (codes.view(FP8).float()[:, None] * blocks).clamp(-448, 448)
        expected = expected.to(FP8).float().repeat_interleave(2, dim=1)
        kv = torch.zeros(tokens, 1, 1, 656, device="cuda", dtype=torch.uint8)
        kv[:, 0, 0, :512] = codes[:, None].cuda()
        kv[:, 0, 0, 512:528].view(torch.float32).copy_(blocks.cuda())
        q = torch.zeros(tokens, heads, 576, device="cuda", dtype=torch.bfloat16)
        for h in range(heads):
            q[:, h, (h // 2) * 128 + (h % 2) * 127] = 1
        ids = torch.arange(tokens, device="cuda", dtype=torch.int32)[:, None]
        args = fused_args(q if bf16_q else q.to(FP8), k_cache=kv, indices_in_kvcache=ids, sm_scale=1.)
        _, _, lse = decode(**args)
        torch.testing.assert_close(lse.cpu(), expected, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("bf16_q", [False, True])
    @pytest.mark.parametrize('heads,tokens,topk', [(8, 1, 1), (8, 128, 640), (64, 1024, 640)])
    def test_fp8_mega_v32_large_single_key_logit(self, heads, tokens, topk, bf16_q):
        device = "cuda"
        kv = torch.empty(1, 1, 1, 656, device=device, dtype=torch.uint8)
        kv[..., :512].fill_(0x7e)  # +448 in E4M3.
        kv[..., 512:528].view(torch.float32).fill_(1)
        kv[..., 528:].view(torch.bfloat16).fill_(448)
        q = torch.full((tokens, heads, 576), 448, device=device, dtype=torch.bfloat16)
        sole_index = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
        sole_index[:, 0] = 0
        out = decode(**fused_args(q if bf16_q else q.to(FP8), k_cache=kv, indices_in_kvcache=sole_index))
        # With one key, the numerator and denominator must use a matching weight.
        values = unpack_output(out, heads)
        torch.testing.assert_close(values, torch.full_like(values, 448), atol=0.01, rtol=0)

    @pytest.mark.parametrize("case", ["cancellation", "unequal_counts", "overflow", "scaled_cancellation"])
    def test_v32_bf16_decode_split_precision(self, case):
        q = torch.zeros(1, 64, 576, device="cuda")
        kv = torch.zeros(2048, 576, device="cuda")
        ids = torch.arange(2048, device="cuda", dtype=torch.int32)[None]
        lengths = ids.new_full((1,), 2048)
        scale = 2.**124 if case in ("overflow", "scaled_cancellation") else 1.
        if case in ("cancellation", "scaled_cancellation"):
            # Rounding -447.5 to BF16 loses the residual. Applying a large
            # scale before the two parts cancel would overflow instead.
            kv[:64], kv[128:191], kv[191] = 448, -448, -416
            ids[:, 64:128] = ids[:, 192:] = -1
        elif case == "unequal_counts":
            # Equal large logits hide the 63:65 count ratio in rounded partial LSE.
            q[..., 512:] = kv[:, 512:] = 448
            kv[:63, :512], kv[128:193, :512] = 448, -448
            ids[:, 63:128] = ids[:, 193:] = -1
        else:
            # Sixteen unnormalized partials overflow FP32 even though the mean is finite.
            kv.fill_(1)
        q, cache = q.to(FP8), kv.to(FP8).view(-1, 64, 1, 576)
        args = fused_args(q, k_cache=cache, indices_in_kvcache=ids, topk_length=lengths,
                          sm_scale=math.log(2) / 16, q_scale=1 / scale, kv_scale=scale)
        out, _, lse = decode(**dict(args, num_per_channels=0))
        ref, log, *_ = fused_reference(q, cache, ids, args)
        torch.testing.assert_close(out.cpu(), ref.bfloat16(), atol=0, rtol=0)
        torch.testing.assert_close(lse.cpu(), log.float(), atol=0.003, rtol=0.0005)

    @pytest.mark.parametrize("heads,tokens,topk", [(8, 5, 128), (64, 1, 2048), (64, 128, 640), (64, 512, 128)])
    @pytest.mark.parametrize("bf16_q", [False, True])
    @pytest.mark.parametrize("row_bytes", [656, 576])
    def test_v32_native_fp8_decode_empty_cache(self, heads, tokens, topk, bf16_q, row_bytes):
        cache = torch.empty(0, 128, 1, row_bytes, device="cuda", dtype=torch.uint8)
        args = _v32_native_fp8_args(tokens, topk, bf16_q, heads, cache=cache)
        out, sf, lse = decode(**args)
        assert out.float().eq(0).all()
        assert torch.isfinite(sf).all() and sf.gt(0).all()
        assert torch.isposinf(lse).all()

    @pytest.mark.parametrize("heads,tokens,topk,bf16_q", [
        (8, 64, 640, False), (64, 64, 640, True),  # WI and N128 on 39 CUs
        (8, 8, 2048, True), (64, 8, 2048, False),  # Split-KV
        (8, 1, 640, False), (8, 1, 640, True),  # One wave of single-tile splits
    ])
    @pytest.mark.parametrize("encoded", [False, True])
    def test_v32_native_fp8_cache_update_replay(self, heads, tokens, topk, bf16_q, encoded):
        torch.manual_seed(239)
        page, rows = 31, 93
        q_scale, kv_scale = 0.5, 0.25
        positions, angles = quarter_turns(tokens, 1)
        q = torch.randn(tokens, heads, 576, device="cuda", dtype=torch.bfloat16) * 0.5
        q8 = natural_fp8_q(q, positions, angles, q_scale)
        ids = torch.randint(rows, (tokens, topk), device="cuda", dtype=torch.int32)
        ids[:, ::17] = 2**31 - 1
        ids[:2].fill_(-1)
        ids[0, -1] = rows - 1

        # Keep the paged input and its compact counterpart independent. Every
        # replay checks all cache bytes, including slots outside the update.
        packed = pack_cache(
            torch.randn(rows, 512, device="cuda").to(FP8), angles.new_tensor([0.3, 0.5, 0.125, 1.]),
            torch.randn(rows, 64, device="cuda", dtype=torch.bfloat16), page).view(rows, 656)

        def encode(data):
            return (unpack_cache(data) / kv_scale).to(FP8)

        cache = encode(packed).view(-1, page, 1, 576).view(FP8 if bf16_q else torch.uint8)
        args = fused_args(
            q if bf16_q else q8, positions, angles, k_cache=cache,
            indices_in_kvcache=ids, attn_sink=torch.zeros(heads, device="cuda"),
            use_fp8_compute=True, q_scale=q_scale, kv_scale=kv_scale,
        )
        slots = torch.tensor([rows - 1, page], device="cuda", dtype=torch.int64)
        source = packed[:2].clone()

        # Replay either prequantized writes or conversion from legacy rows.
        updates = encode(source) if encoded else source
        flat = cache.view(torch.uint8).view(rows, 576)

        def run():
            data = updates if encoded else encode(updates)
            flat.index_copy_(0, slots, data.view(torch.uint8))
            return decode(**args)

        def verify(result):
            packed.index_copy_(0, slots, source)
            expected = encode(packed)
            assert torch.equal(flat, expected.view(torch.uint8))
            expected_out = fused_reference(q8, expected, ids, args)
            legacy = decode(**(args | {"k_cache": packed.view(-1, page, 1, 656)}))
            for output in (result, legacy):
                assert len(output[0]) == tokens
                check_fused(output, expected_out, strict=True)

        first = run()
        verify(first)
        graph, replay = capture_graph(run)
        # Move the updated row and change its payload before replay.
        flip_cache(source)
        slots.copy_(slots.new_tensor([page, 0]))
        if encoded:
            updates.copy_(encode(source))
        ids[0, -1] = page
        graph.replay()
        verify(replay)
        assert not torch.equal(first[0][0].view(torch.uint8), replay[0][0].view(torch.uint8))

    def test_v32_native_fp8_compact_cache_rejects(self):
        cache = torch.empty(2, 32, 1, 576, device="cuda", dtype=torch.uint8)
        direct = dict(_v32_native_fp8_args(heads=64), num_per_channels=0)
        for invalid in (dict(attn_sink=None), dict(k_cache=cache)):
            with pytest.raises(RuntimeError, match="BF16 output"):
                decode(**(direct | invalid))
        args = _v32_native_fp8_args(bf16=True, cache=cache)
        with pytest.raises(RuntimeError, match="contiguous"):
            decode(**(args | {"k_cache": cache[:, :-1]}))
        for invalid in (dict(use_fp8_compute=False), dict(k_cache=cache.bfloat16()),
                        dict(k_cache=cache.view(2, 16, 2, 576))):
            with pytest.raises(RuntimeError):
                decode(**(args | invalid))

    def test_v32_native_fp8_decode_saturation(self):
        # A single selected key exposes every requantized channel through LSE.
        cache = torch.zeros(1, 2, 1, 656, device="cuda", dtype=torch.uint8)
        row = cache[0, 1, 0]
        row[:512].view(FP8).fill_(256.)
        row[512:528].view(torch.float32).fill_(0.75)
        row[528:].view(torch.bfloat16).fill_(-192.)
        q = torch.eye(576, device="cuda").repeat(2, 1).view(-1, 8, 576).to(FP8)
        ids = torch.arange(2, device="cuda", dtype=torch.int32).repeat_interleave(576 // 8)[:, None]
        args = fused_args(q, k_cache=cache, indices_in_kvcache=ids, kv_scale=0.3, sm_scale=1 / 0.3)
        _, _, lse = decode(**args)
        expected = torch.zeros_like(lse).view(2, 576)
        expected[1, :512], expected[1, 512:] = 448., -448.
        torch.testing.assert_close(lse.view_as(expected), expected, atol=1e-6, rtol=1e-6)

    def test_v32_native_fp8_decode_scale_rejects(self):
        args = _v32_native_fp8_args()
        for scale in (0., -1., float("inf"), float("nan")):
            with pytest.raises(RuntimeError, match="Native FP8 scales"):
                decode(**args, kv_scale=scale)

    @pytest.mark.parametrize("rows,width", [(0, 65), (3, 0), (1, 2176)])
    def test_v32_fp8_prefill_bounds(self, rows, width):
        out, sf, maxima, lse = prefill(**_v32_prefill_args(rows, width))
        assert torch.isfinite(sf).all() and sf.gt(0).all()
        if rows == 0 or width == 0:
            assert out.float().eq(0).all()
            assert torch.isneginf(maxima).all() and torch.isposinf(lse).all()
        else:
            score = 0.5 / math.sqrt(576)
            torch.testing.assert_close(maxima, torch.full_like(maxima, score))
            torch.testing.assert_close(lse, torch.full_like(lse, score + math.log(width)))
            torch.testing.assert_close(out.float() * sf, torch.full_like(out, 0.5, dtype=torch.float32),
                                       atol=0.02, rtol=0.)

    def test_v32_fp8_prefill_zero_queries(self):
        out, sf, maxima, lse = prefill(**_v32_prefill_args(2, 1, tokens=0))
        assert out.shape == (0, 1, 4096) and sf.shape == (0, 1, 1)
        assert maxima.shape == lse.shape == (0, 8)

    def test_v32_fp8_prefill_rejects(self):
        with pytest.raises(RuntimeError, match="BF16 output"):
            prefill(**dict(_v32_prefill_args(64, 64), num_per_channels=0))
        with pytest.raises(RuntimeError, match="at most 2176"):
            prefill(**_v32_prefill_args(1, 2177))
        with pytest.raises(RuntimeError, match="Native FP8 scales"):
            prefill(**_v32_prefill_args(1, 1), kv_scale=0.)
        with pytest.raises(RuntimeError, match="softmax range"):
            args = _v32_prefill_args(1, 1)
            args["kv"].neg_()
            prefill(**dict(args, sm_scale=2e30))

    @pytest.mark.parametrize("bf16_q", [False, True])
    def test_v32_native_fp8_h8_fixture_is_legal(self, bf16_q):
        result = decode(**_v32_native_fp8_args(bf16=bf16_q))
        assert len(result) == 3
        check_fused_layout(result, 5, 8)

    def test_v32_fp8_h8_split_single_key(self):
        args = _v32_native_fp8_args(24, 1536)
        del args["attn_sink"]
        ids = args.pop("indices_in_kvcache")
        cache = args.pop("k_cache")
        ids.fill_(-1)
        ids[:, -1] = 0
        # With this logit, rounding the running maximum would put the P8
        # weight near the midpoint between 256 and 288 instead of exactly 448.
        args["q"][..., 0].fill_(9.)
        flat = torch.full((1536, 1, 576), 0.5, device="cuda", dtype=FP8)
        flat[..., 512:].zero_()
        data, sf, peak, lse = prefill(**args, kv=flat, indices=ids[:, None])
        torch.testing.assert_close(peak, torch.full_like(peak, 4.5 / 24), rtol=0, atol=1e-6)
        for result in ((data, sf, lse), decode(**args, k_cache=cache, indices_in_kvcache=ids)):
            out = unpack_output(result, 8)
            torch.testing.assert_close(out, torch.full_like(out, 0.5), rtol=0, atol=1e-6)
            torch.testing.assert_close(result[-1], peak, rtol=0, atol=1e-6)

    @pytest.mark.parametrize("bf16_q", [False, True])
    @pytest.mark.parametrize("tokens,topk", [(16, 2048), (128, 640), (512, 2048)])
    def test_v32_fp8_h8_prefill_decode_replay(self, tokens, topk, bf16_q):
        torch.manual_seed(378)
        rows = 8192
        ids = torch.randint(rows, (tokens, topk), device="cuda", dtype=torch.int32)
        pos, angles = quarter_turns(tokens, 1)
        q = torch.randn(tokens, 8, 576, device="cuda", dtype=torch.bfloat16)
        q8 = natural_fp8_q(q, pos, angles)
        args = fused_args(q if bf16_q else q8, pos, angles)

        # Both layouts represent the same E4M3 keys, including the BF16 RoPE tail.
        kv8 = torch.randn(rows, 576, device="cuda", dtype=torch.bfloat16).to(FP8)
        flat = (kv8.bfloat16() if bf16_q else kv8).view(rows, 1, 576)
        packed = pack_cache(kv8[:, :512], torch.ones(4, device="cuda"), kv8[:, 512:].bfloat16(), 128)

        def call():
            return (prefill(**args, kv=flat, indices=ids[:, None]),
                    decode(**args, k_cache=packed, indices_in_kvcache=ids))

        # Run the full grid, but materialize only a few rows of gathered keys in FP64.
        take = torch.tensor([0, 1, 2, tokens // 2, tokens - 1], device="cuda")

        def verify(results):
            assert len(results[0]) == 4
            expected = fused_reference(q8, kv8, ids, args, take)
            for result in results:
                check_fused(result, expected, take=take, strict=True)

        verify(call())
        graph, replay = capture_graph(call)
        ids[0].fill_(-1)
        ids[1].fill_(rows)
        ids[1, -1] = rows - 1
        kv8.view(torch.uint8).bitwise_xor_(128)
        if bf16_q:
            flat.neg_()
        flip_cache(packed, rescale=False)
        graph.replay()
        verify(replay)

    @pytest.mark.parametrize("bf16_q", [False, True])
    @pytest.mark.parametrize("case,match", [
        ("row_bytes", "656-byte KV rows"),
        ("kv_dtype", "must contain FP8 E4M3 data"),
        ("unaligned", "must not overlap and must be 16-byte aligned"),
        ("q_norm", "Q norm disabled"),
        ("h128", "8 or 64 heads"),
        ("extra_kv", "does not support extra KV"),
        ("topk2177", "at most 2176 padded sparse entries"),
    ])
    def test_v32_native_fp8_rejects(self, case, match, bf16_q):
        args = _v32_native_fp8_args(bf16=bf16_q, heads=128 if case == "h128" else 8)
        tokens = len(args["q"])
        if case == "row_bytes":
            args["k_cache"] = torch.zeros(1, 128, 1, 655, device="cuda", dtype=torch.uint8)
        elif case == "kv_dtype":
            args["k_cache"] = torch.zeros(1, 128, 1, 656, device="cuda", dtype=torch.bfloat16)
        elif case == "unaligned":
            base = torch.zeros(128 * 656 + 1, device="cuda", dtype=torch.uint8)
            args["k_cache"] = base[1:].view(1, 128, 1, 656)
        elif case == "q_norm":
            args["enable_q_norm"] = True
        elif case == "h128":
            args["q"].view(torch.uint8).zero_()
        elif case == "extra_kv":
            args["extra_k_cache"] = torch.zeros_like(args["k_cache"])
            args["extra_indices_in_kvcache"] = torch.zeros_like(args["indices_in_kvcache"])
            args["extra_topk_length"] = torch.zeros(tokens, device="cuda", dtype=torch.int32)
        elif case == "topk2177":
            args["indices_in_kvcache"] = torch.zeros(tokens, 2177, device="cuda", dtype=torch.int32)
        with pytest.raises(RuntimeError, match=match):
            decode(**args)

    @pytest.mark.parametrize("dtype", [FP8, torch.uint8])
    def test_v32_native_fp8_q_bf16_required_reject(self, dtype):
        args = _v32_native_fp8_args()
        q = args["q"].view(dtype)
        d512 = q.new_empty((*q.shape[:2], 512))
        for invalid in (dict(q=q, use_fp8_compute=False), dict(q=d512)):
            with pytest.raises(RuntimeError, match="q must have dtype torch::kBFloat16"):
                decode(**(args | invalid))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float8_e5m2, torch.int8])
    def test_v32_native_fp8_q_unsupported_dtype_reject(self, dtype):
        args = _v32_native_fp8_args()
        q = torch.empty_like(args["q"], dtype=dtype)
        with pytest.raises(RuntimeError, match="V3.2 native FP8 decode Q must be"):
            decode(**(args | {"q": q}), use_fp8_compute=True)

    @pytest.mark.parametrize("dtype", [FP8, torch.uint8])
    @pytest.mark.parametrize("offset,pad,match", [
        (1, 0, "16-byte aligned"),
        (0, 8, "16-byte aligned"),
        (0, -16, "non-overlapping"),
    ])
    def test_v32_native_fp8_q_layout_reject(self, dtype, offset, pad, match):
        args = _v32_native_fp8_args()
        q = q_view(args["q"], pad, offset).view(dtype)
        with pytest.raises(RuntimeError, match=match):
            decode(**(args | {"q": q}))

    @pytest.mark.parametrize("bf16_q", [False, True])
    @pytest.mark.parametrize("heads,tokens,topk",
                             [(64, 128, 640), (8, 80, 128), (64, 128, 128), (64, 128, 704)])
    def test_native_fp8_fused_and_flat_decode_match(self, heads, tokens, topk, bf16_q):
        # Identity RoPE keeps the same E4M3-exact inputs on both paths.
        dev, rows, page = "cuda", 1024, 64
        ch = torch.arange(576, device=dev)
        q = (((torch.arange(tokens, device=dev)[:, None, None] * 7
               + torch.arange(heads, device=dev)[None, :, None] * 5 + ch * 3) % 11 - 5) * 0.25)
        q_fp8 = q.to(FP8)
        q = q_fp8.to(torch.bfloat16)
        kv = (((torch.arange(rows, device=dev)[:, None] * (ch % 5 + 1) + ch * 3) % 7 - 3) * 0.25)
        kv = kv.to(FP8)
        cache = pack_cache(kv[:, :512], torch.ones(4, device=dev), kv[:, 512:].bfloat16(), page)
        flat = kv.view(rows, 1, 576)

        torch.manual_seed(2077)
        ids = masked_indices(rows, (tokens, topk), (0, 13), (5, 17))
        ids[:, 7::23] = rows
        ids[4].fill_(-1)
        ids[5, 0] = 7
        lengths = ids.new_full((tokens,), topk)
        lengths[:6] = ids.new_tensor([0, -1, topk // 2, topk + 7, topk, 1])
        sink = torch.linspace(-0.5, 0.5, heads, device=dev)
        query = q if bf16_q else q_fp8
        args = fused_args(query, k_cache=cache, indices_in_kvcache=ids, attn_sink=sink, topk_length=lengths)
        take = torch.tensor(sorted({0, 1, 2, 3, 4, 5, tokens // 2, tokens - 1}), device=dev)
        check_fused_decode(decode(**args), q, ids, args, take, query, flat)


# Kimi-K3.1-Pro D576 native FP8. Direct BF16 has no WV packing; Channel4096
# always packs exactly eight real heads per group, without padding H6 or H12.
_K31_Q_SCALE, _K31_KV_SCALE = 0.5, 0.25
_K31_PAGE = 64


def _k31_inputs(heads, width):
    torch.manual_seed(31076 + heads)
    q = torch.randn(6, heads, 576, device="cuda", dtype=torch.bfloat16) * 0.5
    kv = torch.randn(2 * _K31_PAGE, 1, 576, device="cuda", dtype=torch.bfloat16) * 0.5
    ids = masked_indices(len(kv), (len(q), width), (3, 13), (5, 17))
    ids[1, 0] = _K31_PAGE  # One live key when length is 1, on the second page.
    ids[2, 7::19] = torch.iinfo(torch.int32).min
    ids[2, 9::23] = len(kv)
    ids[3].fill_(-1)
    ids[3, -1] = len(kv) - 1  # Only the last tile/partition is live.
    ids[4].fill_(len(kv))  # Empty despite a nonzero length.
    lengths = ids.new_tensor([0, 1, min(65, width), width, width, width])
    return q, kv, ids, lengths


def _k31_call(kind, args, kv, ids):
    if kind == "prefill":
        return prefill(**args, kv=kv, indices=ids[:, None])
    return decode(**args, k_cache=kv, indices_in_kvcache=ids)


def _check_k31_direct(result, expected, tokens, heads, *, is_prefill):
    assert len(result) == (4 if is_prefill else 3)
    out, sf, *stats = result
    ref, lse, peak, _ = expected
    assert out.shape == (tokens, heads, 512) and out.dtype == torch.bfloat16
    assert out.is_contiguous() and sf is None
    assert all(t.shape == (tokens, heads) and t.dtype == torch.float32 for t in stats)
    out = out.cpu()
    check_l2(out, ref, 0.04)
    torch.testing.assert_close(stats[-1].cpu().double(), lse, atol=0.003, rtol=0.0005)
    if is_prefill:
        torch.testing.assert_close(stats[0].cpu().double(), peak, atol=0.005, rtol=0.002)
    assert (out[torch.isposinf(lse)] == 0).all()


class TestK31D576FusedNativeFP8:
    @pytest.mark.parametrize("heads,width", [(6, 65), (6, 128), (12, 1), (12, 2048),
                                             (24, 2048), (48, 2176), (96, 2048)])
    @pytest.mark.parametrize("dtype", [FP8, torch.uint8], ids=["e4m3", "raw-bytes"])
    def test_direct_bf16_flat(self, heads, width, dtype):
        q, kv, ids, lengths = _k31_inputs(heads, width)
        q[1].zero_()  # Zero logit makes the single key's P8 weight exact.
        pos, angles = quarter_turns(len(q))
        q8 = natural_fp8_q(q, pos, angles, _K31_Q_SCALE)
        kv8 = (kv.float() / _K31_KV_SCALE).to(FP8)
        groups = heads // 8 if dtype == torch.uint8 and heads % 8 == 0 else 1
        args = dict(fused_args(
            q8.view(dtype), pos, angles, use_fp8_compute=True, topk_length=lengths,
            q_scale=_K31_Q_SCALE, kv_scale=_K31_KV_SCALE,
        ), num_per_channels=0, n_wv_group=groups)
        flat = kv8.view(dtype)
        cache = flat.view(-1, _K31_PAGE, 1, 576)

        def call(call_args=args, indices=ids):
            return (_k31_call("prefill", call_args, flat, indices),
                    _k31_call("decode", call_args, cache, indices))

        def verify(results):
            expected = fused_reference(q8, kv8, ids, args)
            for i, result in enumerate(results):
                _check_k31_direct(result, expected, len(q), heads, is_prefill=i == 0)
                torch.testing.assert_close(result[0][1].cpu(), expected[0][1].bfloat16(), rtol=0, atol=0)
                # The other single-key row has nonzero logits, so P8 can round its weight.
                check_l2(result[0][3].cpu(), expected[0][3], 0.065)

        verify(call())
        if heads == 96 and dtype == FP8:
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            repeats = math.ceil(max(25, sms // 2 + 1) / len(q))
            wide = dict(args, q=args["q"].repeat(repeats, 1, 1),
                        token_positions=pos.repeat(repeats), topk_length=lengths.repeat(repeats))
            verify(tuple(tuple(t[:len(q)] if t is not None else None for t in result)
                         for result in call(wide, ids.repeat(repeats, 1))))
        if (heads, width, dtype) in ((6, 128, torch.uint8), (12, 2048, FP8), (96, 2048, FP8)):
            graph, replay = capture(call)
            pos.bitwise_xor_(1)
            q8.copy_(natural_fp8_q(q, pos, angles, _K31_Q_SCALE))
            kv8.view(torch.uint8).bitwise_xor_(128)
            ids[0, 0], ids[3, -1] = 0, _K31_PAGE
            lengths[0], lengths[-1] = width, 0
            graph.replay()
            verify(replay)

    @pytest.mark.parametrize("heads,tokens,channels", [
        pytest.param(6, 1, 0, id="h6-q1-bf16"),
        pytest.param(12, 8, 0, id="h12-q8-bf16"),
        pytest.param(24, 24, 0, id="h24-q24-bf16"),
        pytest.param(24, 42, 4096, id="h24-q42-channel4096"),
        pytest.param(96, 8, 0, id="h96-q8-bf16"),
        pytest.param(96, 8, 4096, id="h96-q8-channel4096"),
        pytest.param(96, 24, 0, id="h96-q24-bf16"),
        pytest.param(96, 24, 4096, id="h96-q24-channel4096"),
        pytest.param(96, 80, 0, id="h96-q80-bf16"),
        pytest.param(96, 80, 4096, id="h96-q80-channel4096"),
    ])
    def test_flat_topk2048_replay(self, heads, tokens, channels):
        # On 39 CUs, choose_splits targets 8 parts for H6/Q1 and H12/Q8,
        # 2 for BM32 H24/Q24 and H96/Q8, and 1 for H96/Q24 (WS) and Q80 (WideScan).
        if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 39:
            pytest.skip("WS/WideScan test shapes target 39 CUs")
        width = 2048
        q, kv, ids, lengths = _k31_inputs(heads, width)
        # Sample just the final six rows for the FP64 oracle (one of each pattern).
        take = slice(-len(q), None)
        rows = torch.arange(tokens, device=q.device) % len(q)
        q, ids, lengths = q[rows], ids[rows], lengths[rows]
        if tokens == 1:
            lengths.fill_(65)  # Live first part and wholly empty trailing parts.
        pos, angles = quarter_turns(tokens)
        q8 = q.new_empty((tokens, heads + 1, 576), dtype=FP8)[:, :heads]
        q8.copy_(natural_fp8_q(q, pos, angles, _K31_Q_SCALE))
        kv8 = (kv.float() / _K31_KV_SCALE).to(FP8)
        cache = kv8.view(-1, _K31_PAGE, 1, 576)
        sink = torch.linspace(-1.5, 1.5, heads, device=q.device, dtype=torch.float32) if channels else None
        args = dict(fused_args(
            q8, pos, angles, use_fp8_compute=True, topk_length=lengths, attn_sink=sink,
            q_scale=_K31_Q_SCALE, kv_scale=_K31_KV_SCALE,
        ), num_per_channels=channels, n_wv_group=heads // 8 if channels else 1)

        def call():
            return (_k31_call("prefill", args, kv8, ids), _k31_call("decode", args, cache, ids))

        def verify(results):
            expected = fused_reference(q8, kv8, ids, args, take=take)
            for is_prefill, result in zip((True, False), results):
                assert len(result[0]) == tokens
                if channels:
                    assert len(result) == (4 if is_prefill else 3)
                    assert result[0].is_contiguous() and result[1].is_contiguous()
                    out = check_fused(result, expected, take=take, strict=True)
                else:
                    sampled = tuple(t[take] if t is not None else None for t in result)
                    out = sampled[0].cpu()
                    _check_k31_direct(sampled, expected, len(out), heads, is_prefill=is_prefill)
                # Single-key rows can dominate aggregate L2 and hide a bad split merge.
                for actual, ref in zip(out, expected[0]):
                    check_l2(actual, ref, 0.065)

        verify(call())
        graph, result = capture_graph(call)
        # Change only lengths: activate a previously empty row and its partitions,
        # grow a partial row past 1024, and mask off the lone key in the final tile.
        lengths.copy_(ids.new_tensor([width, 1, 1025, width - 1, width, 65])[rows])
        graph.replay()
        verify(result)
        if tokens == 1:
            lengths.zero_()
            graph.replay()
            verify(result)

    @pytest.mark.parametrize("heads,width", [(24, 65), (48, 65), (48, 2176), (96, 2048)])
    @pytest.mark.parametrize("bf16_q", [False, True], ids=["post-rope-e4m3", "permuted-bf16"])
    def test_channel4096(self, heads, width, bf16_q):
        q, kv, ids, lengths = _k31_inputs(heads, width)
        q[1].zero_()  # Zero logit gives an exact P8 peak even with rounded running maxima.
        pos, angles = quarter_turns(len(q))
        q8 = natural_fp8_q(q, pos, angles, _K31_Q_SCALE)
        kv8 = (kv.float() / _K31_KV_SCALE).to(FP8)
        # Long low-occupancy calls can split KV. Physically mask their tails so
        # the optional length tensor does not disqualify fixed-list schedules.
        if width >= 2048:
            ids.masked_fill_(torch.arange(width, device=ids.device) >= lengths[:, None], -1)
            lengths = None
        sink = torch.linspace(-1.5, 1.5, heads, device=q.device, dtype=torch.float32)
        args = fused_args(
            q if bf16_q else q8, pos, angles, use_fp8_compute=True,
            q_scale=_K31_Q_SCALE, kv_scale=_K31_KV_SCALE, attn_sink=sink, topk_length=lengths,
        )
        # Encode the same keys with nonuniform legacy block scales and padded
        # pages. Power-of-two factors keep the staged E4M3 values identical.
        block_scales = angles.new_tensor([1 / 32, 1 / 16, 1 / 8, _K31_KV_SCALE])
        nope = (kv8[:, 0, :512].float() * (_K31_KV_SCALE / block_scales.repeat_interleave(128))).to(FP8)
        rope_keys = (kv8[:, 0, 512:].float() * _K31_KV_SCALE).bfloat16()
        packed = pack_cache(nope, block_scales, rope_keys, _K31_PAGE, padding=1)
        flat = kv8.view(-1, _K31_PAGE, 1, 576)

        def call(call_args=args, indices=ids):
            return (
                _k31_call("prefill", call_args, kv if bf16_q else kv8, indices),
                _k31_call("decode", call_args, flat, indices),
                _k31_call("decode", call_args, packed, indices),
            )

        def verify(results, tokens=len(q)):
            expected = fused_reference(q8, kv8, ids, args)
            # A single key avoids probability quantization error in the WV
            # scale check. Different sink biases give the groups distinct peaks.
            single_key = expected[0][1].reshape(heads // 8, 4096)
            group_scales = single_key.abs().amax(-1, keepdim=True) / 448
            for result, arity in zip(results, (4, 3, 3)):
                assert len(result) == arity and len(result[0]) == tokens
                assert result[0].is_contiguous() and result[1].is_contiguous()
                out = check_fused(result, expected, take=slice(len(q)), strict=True)
                if width >= 2048:
                    # Single-key rows otherwise dominate aggregate L2 and can
                    # hide mistakes in the row that spans many partitions.
                    check_l2(out[[0, -1]], expected[0][[0, -1]], 0.065)
                torch.testing.assert_close(result[1][1].cpu().double(), group_scales,
                                           rtol=0.01, atol=0)

        verify(call())
        if heads in (48, 96) and width >= 2048 and bf16_q == (heads == 48):
            # Sample a full resident-Q wave, testing both Q formats across the two head counts.
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            repeats = math.ceil(max(25, sms // (heads // 48) + 1) / len(q))
            wide = dict(args, q=args["q"].repeat(repeats, 1, 1), token_positions=pos.repeat(repeats))
            verify(call(wide, ids.repeat(repeats, 1)), tokens=len(q) * repeats)
        if (heads, bf16_q) in ((24, True), (96, False)):
            graph, replay = capture(call)
            pos.bitwise_xor_(1)
            q.mul_(0.75)
            if bf16_q:
                args["q"].copy_(permute_q(q))
            q8.copy_(natural_fp8_q(q, pos, angles, _K31_Q_SCALE))
            kv.neg_()
            kv8.view(torch.uint8).bitwise_xor_(128)
            flip_cache(packed, rescale=False)
            sink.neg_()
            ids[0, 0], ids[3, -1] = 0, _K31_PAGE
            if lengths is not None:
                lengths[0], lengths[-1] = width, 0
            else:
                ids[0].copy_(ids[-1])
                ids[-1].fill_(-1)
            graph.replay()
            verify(replay)

    @pytest.mark.parametrize("kind,heads,tokens,rows,width,channels,row_bytes", [
        ("prefill", 6, 0, 128, 65, 0, 576),
        ("prefill", 96, 0, 128, 65, 4096, 576),
        ("prefill", 12, 3, 0, 65, 0, 576),
        ("prefill", 12, 3, 0, 2048, 0, 576),
        ("decode", 96, 24, 0, 2048, 4096, 576),
        ("prefill", 48, 3, 0, 65, 4096, 576),
        ("decode", 24, 3, 0, 65, 0, 576),
        ("decode", 96, 3, 0, 65, 4096, 656),
        ("prefill", 24, 3, 128, 0, 0, 576),
        ("prefill", 48, 3, 128, 0, 4096, 576),
    ])
    def test_empty(self, kind, heads, tokens, rows, width, channels, row_bytes):
        q = torch.empty(tokens, heads, 576, device="cuda", dtype=FP8)
        args = dict(fused_args(q), num_per_channels=channels, n_wv_group=heads // 8 if channels else 1)
        kv = q.new_empty((rows, 1, row_bytes))
        if kind == "decode":
            kv = kv.view(rows // _K31_PAGE, _K31_PAGE, 1, row_bytes)
        ids = torch.zeros(tokens, width, device=q.device, dtype=torch.int32)
        result = _k31_call(kind, args, kv, ids)
        expected = (
            torch.zeros(tokens, heads, 512, dtype=torch.float64),
            torch.full((tokens, heads), math.inf, dtype=torch.float64),
            torch.full((tokens, heads), -math.inf, dtype=torch.float64),
            None,
        )
        if channels:
            assert len(result) == (4 if kind == "prefill" else 3) and len(result[0]) == tokens
            check_fused(result, expected, strict=True)
        else:
            _check_k31_direct(result, expected, tokens, heads, is_prefill=kind == "prefill")

    @pytest.mark.parametrize("kind", ["prefill", "decode"])
    @pytest.mark.parametrize("heads,case,match", [
        (6, "partial_wv", "8 heads per WV group"),
        (12, "partial_wv", "8 heads per WV group"),
        (24, "wrong_wv", "WV group size must be 8"),
        (24, "direct_sink", "BF16 output"),
        (24, "direct_bf16_q", "BF16 output"),
        (24, "q_norm", "Q norm disabled"),
        (24, "topk2177", "at most 2176"),
        (24, "invalid_scale", "Native FP8 scales"),
    ])
    def test_rejects_invalid_contract(self, kind, heads, case, match):
        q, kv, ids, _ = _k31_inputs(heads, 1)
        args = fused_args(q if case == "direct_bf16_q" else q.to(FP8), use_fp8_compute=True)
        kv = kv.to(FP8)
        if kind == "decode":
            kv = kv.view(-1, _K31_PAGE, 1, 576)
        if case == "partial_wv":
            args["n_wv_group"] = math.ceil(heads / 8)  # No padded WV groups allowed.
        elif case == "wrong_wv":
            args["n_wv_group"] = 1  # Divides H24 but is not H24/8.
        elif case.startswith("direct_"):
            args.update(num_per_channels=0, n_wv_group=1)
            if case == "direct_sink":
                args["attn_sink"] = q.new_zeros((heads,), dtype=torch.float32)
        elif case == "q_norm":
            args["enable_q_norm"] = True
        elif case == "topk2177":
            ids = ids.expand(-1, 2177).contiguous()
        elif case == "invalid_scale":
            args["kv_scale"] = 0.0
        with pytest.raises(RuntimeError, match=match):
            _k31_call(kind, args, kv, ids)

    @pytest.mark.parametrize("kind", ["prefill", "decode"])
    def test_direct_rejects_noncompact_kv(self, kind):
        q, kv, ids, _ = _k31_inputs(24, 1)
        args = dict(fused_args(q.to(FP8)), num_per_channels=0, n_wv_group=1)
        if kind == "decode":
            kv = pack_cache(kv[:, 0, :512].to(FP8), kv.new_ones((4,), dtype=torch.float32),
                            kv[:, 0, 512:], _K31_PAGE)
        with pytest.raises(RuntimeError, match="BF16 output"):
            _k31_call(kind, args, kv, ids)

    @pytest.mark.parametrize("heads,tokens,bf16_q", [
        pytest.param(48, 40, False, id="h48-q40-widescan"),
        pytest.param(64, 40, False, id="h64-q40-wi"),
        pytest.param(64, 40, True, id="h64-q40-wi-bf16q"),
        pytest.param(64, 1040, False, id="h64-q1040-widescan-unified"),
        pytest.param(96, 40, False, id="h96-q40-wi"),
        pytest.param(96, 40, True, id="h96-q40-wi-bf16q"),
    ])
    @pytest.mark.parametrize("channels", [0, 4096], ids=["bf16", "channel4096"])
    def test_wide_wi_live_tiles_and_h64_hybrid(self, heads, tokens, bf16_q, channels):
        if bf16_q and channels == 0:
            pytest.skip("BF16 output requires post-RoPE E4M3 Q")
        if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 39:
            pytest.skip("Wide/WI admission thresholds target 39 CUs")
        torch.manual_seed(31110 + heads * 10 + channels + int(bf16_q))
        width, rows = 2048, 256
        # Exercise every live N128 tile count across ring priming/drain, holes,
        # non-contiguous sparse tiles, and single-key rows with topk_length=None.
        tile_patterns = [
            [], [0], [15], [0, 1], [0, 7, 15], [0, 1, 2, 3],
            [0, 2, 5, 10, 15], [0, 1, 2, 3, 4, 5], [0, 1, 2, 4, 8, 12, 15],
            list(range(16)),
        ]
        n_pat = len(tile_patterns)
        base_q = torch.randn(n_pat, heads, 576, device="cuda", dtype=torch.bfloat16) * 0.5
        base_q[1].zero_()  # Exact zero-logit weight on single-tile row.
        kv = torch.randn(rows, 1, 576, device="cuda", dtype=torch.bfloat16) * 0.5
        base_ids = torch.full((n_pat, width), -1, device="cuda", dtype=torch.int32)
        for r, tiles in enumerate(tile_patterns):
            for ti, tile in enumerate(tiles):
                s = tile * 128
                if r == 2 and ti == 0:
                    base_ids[r, s + 63] = rows - 1  # Lone valid key in final tile.
                else:
                    vals = (torch.arange(128, device="cuda", dtype=torch.int32) * 7 + r * 13 + tile * 5) % rows
                    if ti % 2 == 1:
                        vals[1::11] = -1  # Partial holes inside live tile.
                    base_ids[r, s:s + 128] = vals
        row_map = torch.arange(tokens, device="cuda") % n_pat
        q = base_q[row_map].contiguous()
        ids = base_ids[row_map].contiguous()
        pos, angles = quarter_turns(tokens)
        q8 = natural_fp8_q(q, pos, angles, _K31_Q_SCALE)
        kv8 = (kv.float() / _K31_KV_SCALE).to(FP8)
        cache = kv8.view(-1, _K31_PAGE, 1, 576)
        sink = torch.linspace(-1.25, 1.25, heads, device="cuda", dtype=torch.float32) if channels else None
        args = dict(fused_args(
            q if bf16_q else q8, pos, angles, use_fp8_compute=True, attn_sink=sink,
            q_scale=_K31_Q_SCALE, kv_scale=_K31_KV_SCALE,
        ), num_per_channels=channels, n_wv_group=heads // 8 if channels else 1)
        take = torch.tensor(sorted({*range(n_pat), tokens // 2, tokens - 1}), device="cuda")

        def call():
            return (_k31_call("prefill", args, kv if bf16_q else kv8, ids),
                    _k31_call("decode", args, cache, ids))

        def verify(results):
            expected = fused_reference(q8, kv8, ids, args, take=take)
            for is_prefill, result in zip((True, False), results):
                assert len(result) == (4 if is_prefill else 3) and len(result[0]) == tokens
                if channels:
                    out = check_fused(result, expected, take=take, strict=True)
                else:
                    sampled = tuple(t[take] if t is not None else None for t in result)
                    out = sampled[0].cpu()
                    _check_k31_direct(sampled, expected, len(out), heads, is_prefill=is_prefill)
                for actual, ref in zip(out, expected[0]):
                    check_l2(actual, ref, 0.065)

        verify(call())
        if heads == 64 and tokens == 40 and not bf16_q:
            graph, replay = capture(call)
            ids[:, :128] = base_ids[(row_map + 1) % n_pat, :128]
            ids[:, -128:] = -1
            graph.replay()
            verify(replay)
