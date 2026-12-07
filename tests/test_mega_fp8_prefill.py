"""Native Mega prefill: independent FP64 statistics, layouts and replay."""
import math

import pytest
import torch

from flash_mla.fused_norm_rope_attn_rope_cast import NATIVE_FP8_PREFILL, prefill
from test_mega_fp8 import permute_q, rope, unpack_output

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="PPU0015 native FP8 requires sm89 compatibility",
)


def make_case(tokens=17, heads=64, width=640, norm=False, channelwise=False,
              q_scale=1., kv_scale=1., padded_kv=False, rows=256):
    torch.manual_seed(17053 + tokens + heads + width)
    q = (torch.randn(tokens, heads, 512, device='cuda') * .4).to(torch.bfloat16)
    q_storage = torch.empty(tokens, heads * 512 + 16, device='cuda', dtype=q.dtype)
    projected = q_storage[:, :heads * 512].view_as(q)
    projected.copy_(permute_q(q))
    cache = (torch.randn(rows, 1, 512, device='cuda') * .5 / kv_scale).to(torch.float8_e4m3fn)
    if padded_kv:
        storage = cache.new_empty(rows, 1, 528)
        storage[:, :, :512].copy_(cache)
        cache = storage[:, :, :512]
    index_storage = torch.randint(-3, rows + 3, (tokens, width + 8), device='cuda', dtype=torch.int32)
    indices = index_storage[:, :width].unsqueeze(1)
    lengths = torch.full((tokens,), width, dtype=torch.int32, device='cuda')
    if tokens > 1:
        lengths[0] = -1
    if tokens > 1:
        lengths[1] = width // 2
    if tokens > 2:
        lengths[2] = width + 19
    positions = (torch.arange(tokens, device='cuda', dtype=torch.int32) * 17) % 4096
    phase = torch.arange(4096, device='cuda')[:, None] * torch.exp(-torch.arange(32, device='cuda')[None, :] / 6.)
    angles = torch.cat([phase.cos(), phase.sin()], -1).float()
    sink = torch.randn(heads, device='cuda')
    sink[0], sink[1] = float('inf'), -float('inf')
    args = dict(enable_q_norm=norm, rms_norm_eps=1e-6, token_positions=positions,
                is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles,
                n_wv_group=heads // 8, num_per_channels=4096 if channelwise else 32,
                use_tma_aligned_col_major_sf=not channelwise, round_sf=not channelwise,
                use_packed_ue8m0=not channelwise, q=projected, kv=cache, indices=indices,
                sm_scale=1 / math.sqrt(512), attn_sink=sink, topk_length=lengths,
                use_fp8_compute=True, q_scale=q_scale, kv_scale=kv_scale)
    return q, args


def reference(q, args, selected=None):
    """Decode values independently; model FP8 operands, not the device MMA."""
    selected = torch.arange(len(q)) if selected is None else selected.cpu()
    q = q.cpu()[selected].double()
    positions = args['token_positions'].cpu()[selected]
    angles = args['cos_sin_cache'].cpu()
    # Query RoPE uses FP32 fma(a,c,-round_fp32(b*s)), followed by BF16
    # rounding. FP64 products plus explicit FP32 rounding model the FMA
    # independently; one all-FP64 rotation can cross a BF16/FP8 midpoint.
    qr = q.float().clone()
    tail = q[..., 448:].reshape(*q.shape[:-1], 32, 2)
    c = angles[positions.long(), :32].float()[:, None, :]
    s = angles[positions.long(), 32:].float()[:, None, :]
    a, b = tail[..., 0], tail[..., 1]
    re = (a * c.double() - (b.float() * s).double()).float()
    im = (a * s.double() + (b.float() * c).double()).float()
    qr[..., 448:] = torch.stack((re, im), -1).reshape(*q.shape[:-1], 64)
    qr = qr.to(torch.bfloat16).float()
    q_scale = torch.tensor(args['q_scale'], dtype=torch.float32)
    # Match only the documented operand conversion; all score arithmetic and
    # softmax below are independent CPU FP64 operations.
    qr = (qr * q_scale.reciprocal()).to(torch.float8_e4m3fn).double() * q_scale.double()
    if args['enable_q_norm']:
        qr *= torch.rsqrt(q.square().mean(-1, keepdim=True) + args['rms_norm_eps'])
    kv = args['kv'].cpu().float().double().reshape(-1, 512) * float(torch.tensor(args['kv_scale'], dtype=torch.float32))
    ids = args['indices'].cpu()[selected, 0].long()
    valid = (ids >= 0) & (ids < len(kv))
    if args['topk_length'] is not None:
        valid &= torch.arange(ids.shape[1])[None, :] < args['topk_length'].cpu()[selected, None]
    gathered = kv[ids.clamp(0, len(kv) - 1)]
    scores = torch.bmm(qr, gathered.transpose(1, 2)) * args['sm_scale']
    scores.masked_fill_(~valid[:, None, :], -torch.inf)
    maximum = scores.amax(-1)
    lse = scores.logsumexp(-1)
    denominator = lse
    if args['attn_sink'] is not None:
        denominator = torch.logaddexp(lse, args['attn_sink'].cpu().double()[None, :])
    probabilities = (scores - denominator[..., None]).exp().nan_to_num()
    out = rope(torch.bmm(probabilities, gathered), positions, angles, inverse=True)
    return out, maximum, lse.masked_fill(torch.isneginf(lse), torch.inf)


def check(actual, expected, heads, selected=None, *, atol=0.10, rtol=0.015):
    out = unpack_output((actual[0], actual[1], actual[3]), heads).cpu().double()
    maximum, lse = actual[2].cpu().double(), actual[3].cpu().double()
    if selected is not None:
        out, maximum, lse = out[selected], maximum[selected], lse[selected]
    ref, ref_max, ref_lse = expected
    assert torch.isfinite(out).all()
    # Same output gate as the existing native Mega FP8 suite.
    assert (out - ref).norm() / ref.norm().clamp_min(1e-12) < .065
    # Native FP8 prefill and decode use the same statistics tolerance.
    torch.testing.assert_close(maximum, ref_max, atol=atol, rtol=rtol)
    torch.testing.assert_close(lse, ref_lse, atol=atol, rtol=rtol)
    assert (out[torch.isinf(ref_lse)] == 0).all()


@pytest.mark.parametrize('heads,tokens,width,norm,channelwise,padded', [
    (64, 1, 1, False, False, False),
    (64, 17, 63, True, False, True),
    (64, 17, 65, False, True, True),
    (64, 33, 640, False, False, False),
    (64, 17, 2176, True, True, False),
    (128, 17, 128, True, False, False),
    (128, 17, 640, False, True, True),
    (128, 1, 2176, False, False, True),
])
@torch.inference_mode()
def test_fp8_mega_prefill(heads, tokens, width, norm, channelwise, padded):
    assert NATIVE_FP8_PREFILL
    q, args = make_case(tokens, heads, width, norm, channelwise, padded_kv=padded)
    result = prefill(**args)
    assert len(result) == 4
    assert result[0].shape == (tokens, heads // 8, 4096)
    if channelwise:
        assert result[1].dtype == torch.float32 and result[1].is_contiguous()
        assert result[1].shape == (tokens, heads // 8, 1)
    else:
        assert result[1].dtype == torch.int32 and result[1].shape == (tokens, heads // 8, 32)
    check(result, reference(q, args), heads)


@pytest.mark.parametrize('q_scale,kv_scale', [(.25, .5), (.75, .3), (2., 1.5)])
@torch.inference_mode()
def test_prefill_scalar_scales_and_optional_fields(q_scale, kv_scale):
    q, args = make_case(q_scale=q_scale, kv_scale=kv_scale, norm=True, channelwise=True)
    args.update(topk_length=None, attn_sink=None)
    check(prefill(**args), reference(q, args), 64)


@torch.inference_mode()
def test_prefill_primary_head_groups():
    q, args = make_case(tokens=17, rows=1024, width=640, channelwise=True)
    check(prefill(**args), reference(q, args), 64)


@pytest.mark.parametrize('amplitude', [1., 4., 16.])
@torch.inference_mode()
def test_prefill_large_query_amplitude(amplitude):
    q, args = make_case(tokens=17, rows=1024, width=640, channelwise=True)
    q.mul_(amplitude / .4)
    args['q'].copy_(permute_q(q))
    check(prefill(**args), reference(q, args), 64)


@pytest.mark.parametrize('kv_scale', [.25, 3.])
@torch.inference_mode()
def test_prefill_unit_query_nonunit_kv_scale(kv_scale):
    q, args = make_case(tokens=17, rows=1024, width=640, channelwise=True,
                        norm=False, q_scale=1., kv_scale=kv_scale)
    check(prefill(**args), reference(q, args), 64)


@torch.inference_mode()
def test_prefill_late_peak_statistics():
    q, args = make_case(tokens=3, rows=640, width=640, channelwise=True)
    q.fill_(1.)
    args['q'].copy_(permute_q(q))
    args['token_positions'].zero_()
    args['kv'].zero_()
    args['kv'][-64:] = .75
    args['indices'].copy_(torch.arange(640, device='cuda', dtype=torch.int32)[None, None, :])
    check(prefill(**args), reference(q, args), 64)


@pytest.mark.parametrize('channelwise', [False, True])
@torch.inference_mode()
def test_prefill_graph_changed_inputs(channelwise):
    q, args = make_case(tokens=33, channelwise=channelwise)
    prefill(**args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = prefill(**args)
    q.normal_(0., .3)
    args['q'].copy_(permute_q(q))
    args['indices'].fill_(-1)
    args['indices'][3:, 0, :7] = 3
    args['topk_length'].fill_(7)
    args['token_positions'].add_(1)
    graph.replay()
    current = prefill(**args)
    for a, b in zip(captured, current):
        torch.testing.assert_close(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
                                   b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b, rtol=0, atol=0)
    check(captured, reference(q, args), 64)


@pytest.mark.parametrize('tokens', [3, 17])
@pytest.mark.parametrize('graph_replay', [False, True])
@torch.inference_mode()
def test_prefill_half_pv_overflow_recovery(tokens, graph_replay):
    q, args = make_case(tokens=tokens, rows=640, width=640, channelwise=True)
    q.zero_()
    args['q'].copy_(permute_q(q))
    args['token_positions'].zero_()
    args['indices'].copy_(torch.arange(640, device='cuda', dtype=torch.int32)[None, None, :])
    args['attn_sink'] = None
    # Uniform scores give P=16 in the guarded FP8 representation. With 448
    # valued V, even a partial row exceeds the FP16 accumulator range. Capture
    # a non-overflowing call first, then force recovery using live graph inputs.
    prefill(**args)
    if graph_replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = prefill(**args)
    for value in (448., -448., .25):
        args['kv'].copy_(torch.full(args['kv'].shape, value, device='cuda', dtype=torch.float32))
        if graph_replay:
            graph.replay()
            actual = captured
        else:
            actual = prefill(**args)
        check(actual, reference(q, args), 64)


@torch.inference_mode()
def test_prefill_4096_rows_matches_chunked_calls():
    q, args = make_case(tokens=4096, rows=4096, channelwise=True)
    actual = prefill(**args)
    for start in range(0, len(q), 257):
        end = min(start + 257, len(q))
        chunk = dict(args)
        for key in ('q', 'indices', 'token_positions', 'topk_length'):
            chunk[key] = args[key][start:end]
        expected = prefill(**chunk)
        for a, b in zip(actual, expected):
            a = a[start:end]
            torch.testing.assert_close(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
                                       b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b, rtol=0, atol=0)
    selected = torch.tensor([0, 1, 2, 17, 1023, 2048, 4095])
    check(actual, reference(q, args, selected), 64, selected)


@pytest.mark.parametrize('tokens,width,rows', [(0, 640, 256), (17, 0, 256), (17, 640, 0)])
@torch.inference_mode()
def test_prefill_empty(tokens, width, rows):
    _, args = make_case(tokens=tokens, width=width, rows=rows, channelwise=True)
    result = prefill(**args)
    assert result[0].shape == (tokens, 8, 4096)
    assert (result[0].float() == 0).all()
    assert torch.isneginf(result[2]).all() and torch.isposinf(result[3]).all()
    assert torch.isfinite(result[1]).all()


@pytest.mark.parametrize('value', [0., -1., float('nan'), float('inf'), 1e-45])
@torch.inference_mode()
def test_prefill_reject_invalid_scales(value):
    _, args = make_case()
    for key in ('q_scale', 'kv_scale', 'sm_scale'):
        with pytest.raises(RuntimeError, match='scales must be finite'):
            prefill(**dict(args, **{key: value}))


@torch.inference_mode()
def test_prefill_precision_and_alignment_contracts():
    _, args = make_case()
    with pytest.raises(RuntimeError):
        prefill(**dict(args, kv=args['kv'].to(torch.bfloat16)))
    with pytest.raises(RuntimeError):
        prefill(**dict(args, use_fp8_compute=False))
    with pytest.raises(ValueError, match='only to native'):
        prefill(**dict(args, use_fp8_compute=False, q_scale=.5))
    bad_storage = torch.empty(256, 1, 528, dtype=torch.float8_e4m3fn, device='cuda')
    with pytest.raises(RuntimeError, match='aligned KV'):
        prefill(**dict(args, kv=bad_storage[:, :, 1:513]))
    _, wide = make_case(width=2177)
    with pytest.raises(RuntimeError, match='2176'):
        prefill(**wide)


@torch.inference_mode()
def test_prefill_large_qk_scores():
    # The unscaled dot131072 exceeds FP16 range; a packed QK path must retry.
    q, args = make_case(tokens=3, rows=640, width=640, channelwise=True)
    q.fill_(16.)
    args['q'].copy_(permute_q(q))
    args['token_positions'].zero_()
    args['kv'].copy_(torch.full(args['kv'].shape, 16., device='cuda').to(args['kv'].dtype))
    args['indices'].copy_(torch.arange(640, device='cuda', dtype=torch.int32)[None, None, :])
    expected = reference(q, args)
    assert expected[1][1:].min() / args['sm_scale'] > 65504.
    check(prefill(**args), expected, 64)
