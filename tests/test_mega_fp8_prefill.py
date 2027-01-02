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


def _check_rotated_prefill(args, *, pad_row=False):
    baseline = prefill(**args)
    projected = args["q"]
    # Independently rotate only the final 64 channels, including the BF16
    # rounding before the E4M3 conversion used by both Q_B and the consumer.
    x = projected.view(len(projected), 32, 64, 16).transpose(1, 2).contiguous()
    tail = x[:, :, 28:].view(len(x), 64, 32, 2)
    a, b = tail[..., 0].float(), tail[..., 1].float()
    angles = args["cos_sin_cache"][args["token_positions"].long()]
    c, s = angles[:, None, :32], angles[:, None, 32:]
    tail[..., 0] = (a.double() * c.double() - (b * s).double()).float().bfloat16()
    tail[..., 1] = (a.double() * s.double() + (b * c).double()).float().bfloat16()
    packed = x.clamp(-448, 448).to(torch.float8_e4m3fn).transpose(1, 2).contiguous()
    if pad_row:
        storage = packed.new_empty((len(x), 32768 + 32))
        view = storage[:, 16:-16].view_as(packed)
        view.copy_(packed)
        packed = view
    actual = prefill(**dict(args, q=packed))
    for ref, out in zip(baseline, actual):
        assert torch.equal(ref.contiguous().view(torch.uint8), out.contiguous().view(torch.uint8))


@pytest.mark.parametrize("tokens,width", [(1, 128), (131, 128), (131, 129), (131, 640), (131, 769),
                                           (131, 2176), (4097, 640)])
def test_pre_rotated_q_prefill(tokens, width):
    _, args = make_case(tokens=tokens, width=width, channelwise=True)
    _check_rotated_prefill(args)


def test_pre_rotated_q_contract():
    _, args = make_case(channelwise=True)
    q = args["q"].to(torch.float8_e4m3fn).view(-1, 32, 64, 16)
    with pytest.raises(RuntimeError, match="Rotated Q prefill"):
        prefill(**dict(args, q=q, use_fp8_compute=False))
    with pytest.raises(RuntimeError, match="rotated Q"):
        prefill(**dict(args, q=q.transpose(1, 2)))
    for invalid in (dict(enable_q_norm=True), dict(q_scale=2.), dict(num_per_channels=32)):
        with pytest.raises(RuntimeError, match="Rotated prefill requires"):
            prefill(**dict(args, q=q, **invalid))
    _, padded = make_case(channelwise=True, padded_kv=True)
    with pytest.raises(RuntimeError, match="packed E4M3 KV"):
        prefill(**dict(padded, q=q))


@pytest.mark.parametrize("use_lengths", [False, True])
def test_pre_rotated_short_padded_q(use_lengths):
    # A 16-byte offset and non-dense token stride still permit async copies.
    _, args = make_case(tokens=257, width=128, channelwise=True)
    if use_lengths:
        args["topk_length"][:9] = torch.tensor(
            [-1, 0, 1, 63, 64, 65, 127, 128, 129], device="cuda", dtype=torch.int32
        )
    else:
        args["topk_length"] = None
    args["indices"][9].fill_(-1)
    args["indices"][10, :, 1::2] = len(args["kv"])
    _check_rotated_prefill(args, pad_row=True)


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
    if args['enable_q_norm']:
        qr *= torch.rsqrt(q.square().mean(-1, keepdim=True) + args['rms_norm_eps']).float()
    qr = (qr * q_scale.reciprocal()).clamp(-448, 448).to(torch.float8_e4m3fn).double() * q_scale.double()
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


@pytest.mark.parametrize('channelwise', [False, True])
@pytest.mark.parametrize('eps,q_scale', [(0., 1.), (1e-6, .5)])
@torch.inference_mode()
def test_prefill_normalizes_small_query_before_fp8(channelwise, eps, q_scale):
    q, args = make_case(tokens=1, rows=2, width=2, norm=True,
                        channelwise=channelwise, q_scale=q_scale)
    args.update(rms_norm_eps=eps, attn_sink=None)
    q.fill_(1e-4)
    args['q'].copy_(permute_q(q))
    args['indices'][0, 0, 0], args['indices'][0, 0, 1] = 0, 1
    args['kv'][0].fill_(1.)
    args['kv'][1].fill_(-1.)
    actual = prefill(**args)
    check(actual, reference(q, args), 64)
    if eps == 0.:
        # RMSNorm maps the constant query to +1. Quantizing first gives zero.
        torch.testing.assert_close(actual[2], torch.full_like(actual[2], math.sqrt(512)))


@torch.inference_mode()
def test_prefill_unaligned_projected_query():
    q, args = make_case(tokens=17, width=129, channelwise=True)
    storage = q.new_empty(q.numel() + 1)
    args['q'] = storage[1:].view_as(q).copy_(args['q'])
    assert args['q'].data_ptr() % 16 == 2
    check(prefill(**args), reference(q, args), 64)


@torch.inference_mode()
def test_prefill_primary_head_groups():
    q, args = make_case(tokens=17, rows=1024, width=640, channelwise=True)
    check(prefill(**args), reference(q, args), 64)


@torch.inference_mode()
def test_prefill_optional_length_and_position():
    # Distinct, unaligned slices of the same allocation exercise both
    # broadcasts. A missing length must leave all RoPE positions intact.
    q, args = make_case(tokens=17, width=641, rows=1024, channelwise=True)
    storage = torch.empty(2 * len(q) + 2, dtype=torch.int32, device=q.device)
    positions = storage[1:len(q) + 1]
    lengths = storage[len(q) + 2:]
    positions.copy_(4095 - args['token_positions'])
    lengths.fill_(641)
    args.update(token_positions=positions, topk_length=lengths)
    explicit = prefill(**args)
    check(explicit, reference(q, args), 64)
    args['topk_length'] = None
    implicit = prefill(**args)
    assert len(explicit) == len(implicit) == 4
    for a, b in zip(explicit, implicit):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    args['topk_length'] = lengths
    lengths.copy_(torch.arange(len(q), device=q.device) * 64 - 1)
    positions.copy_(positions.roll(3))
    check(prefill(**args), reference(q, args), 64)


@torch.inference_mode()
def test_prefill_index_padding_is_invisible():
    # The first gather and the shared row list both read indices early.
    # A legal row number past the logical end must never fetch a NaN value.
    lengths = [-1, 0, 1, 31, 32, 33, 63, 64, 65, 255, 256, 257, 511, 512, 513, 766, 767, 768]
    q, args = make_case(tokens=len(lengths), width=767, channelwise=True)
    args['topk_length'].copy_(torch.tensor(lengths, dtype=torch.int32, device='cuda'))
    ids = args['indices'][:, 0]
    ids.random_(1, len(args['kv']))
    suffix = torch.arange(ids.size(1), device='cuda')[None, :] >= args['topk_length'][:, None]
    ids.masked_fill_(suffix, -1)
    baseline = prefill(**args)
    check(baseline, reference(q, args), 64)
    args['kv'][0].view(torch.uint8).fill_(0x7f)
    ids.masked_fill_(suffix, 0)
    result = prefill(**args)
    assert len(result) == len(baseline) == 4
    for actual, expected in zip(result, baseline):
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize('tile', [0, 1, 11])
@torch.inference_mode()
def test_prefill_mixed_warp_gather(tile):
    # Cover the direct gather, a later tile, and the highest bit in the
    # compact path's full-tile mask. Each row has a different invalid slot.
    width = 768 if tile == 11 else 192
    q, args = make_case(tokens=64, rows=257, width=width, channelwise=True)
    args['topk_length'] = None
    ids = args['indices']
    ids.random_(1, 257)
    row = torch.arange(64, device=ids.device)
    ids[row, 0, 64 * tile + row] = torch.where(row < 32, -1, 257).to(ids.dtype)
    expected = reference(q, args)
    clean = prefill(**args)
    # Invalid IDs must zero-fill the entire KV row, even if row zero
    # contains NaNs. A masked score cannot prevent NaNs in the PV product.
    args['kv'][0].view(torch.uint8).fill_(0x7f)
    actual = prefill(**args)
    for a, b in zip(actual, clean):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    check(actual, expected, 64)


@torch.inference_mode()
def test_prefill_alternating_kv_panel():
    # Each tile count is exercised at both CTA phase shifts. Only channels
    # 256..383 distinguish the marked KV row, for both the score and PV.
    q, args = make_case(tokens=24, width=768, rows=3, channelwise=True)
    q.zero_()
    q[..., 256:384] = .5
    args['q'].copy_(permute_q(q))
    args['attn_sink'] = None
    # Identical positions also preserve signed zero through the inverse rotation.
    positions = args['token_positions']
    positions[1::2].copy_(positions[::2].clone())
    kv = args['kv'].float().zero_()
    kv[1, 0, 256:384] = 1.
    kv[2, 0, 256:384] = 2.
    args['kv'].copy_(kv)
    token = torch.arange(len(q), device=q.device)
    last = token // 2
    ids = args['indices'][:, 0]
    for partial in (False, True):
        # Alternate between a full gather and a zero-filled tail. The
        # marker moves between the two 32-row halves of the last tile.
        column = torch.where(last % 2 == 0, 3, 60)
        args['topk_length'].copy_(64 * last + (column + 1 if partial else 64))
        ids.fill_(-1 if partial else 0)
        ids[token, last * 64 + column] = 2 if partial else 1
        actual = prefill(**args)
        check(actual, reference(q, args), 64)
        for x in actual:
            assert torch.equal(x[::2].contiguous().view(torch.uint8), x[1::2].contiguous().view(torch.uint8))


@torch.inference_mode()
def test_prefill_value_packet_boundaries():
    # Isolate each of four 16-row slices and both 32-channel halves
    # in every PV warp. Both batches must match the original packet order.
    q, args = make_case(tokens=64, width=256, rows=3, channelwise=True)
    q.zero_()
    args['q'].zero_()
    args['token_positions'].zero_()
    args['attn_sink'] = None
    args['topk_length'] = None
    kv = args['kv'].float().zero_()
    kv[1, 0].view(8, 64)[:, :32] = 1.
    kv[2, 0].view(8, 64)[:, 32:] = -1.
    args['kv'].copy_(kv)

    # All 256 scores are zero. Only one row contributes to the output.
    # Move it across all four tiles, using both CTA phase shifts.
    token = torch.arange(len(q), device=q.device)
    packet = (token // 2) % 8
    slot = (token // 16) * 64 + (packet // 2) * 16 + (token % 2) * 15
    ids = args['indices'][:, 0]
    ids.zero_()
    ids[token, slot] = (1 + packet % 2).to(ids.dtype)
    actual = prefill(**args)
    expected = reference(q, args)
    check(actual, expected, 64)
    out = unpack_output((actual[0], actual[1], actual[3]), 64).cpu().double()
    torch.testing.assert_close(out, expected[0], atol=1e-8, rtol=0.)


@torch.inference_mode()
def test_prefill_channelwise_peak_positions():
    # Isolate each output channel as the only nonzero input to the
    # channelwise reduction. Vary the winning head within each group.
    q, args = make_case(tokens=512, rows=512, width=64, channelwise=True)
    q.zero_()
    args['q'].zero_()
    row = torch.arange(512, device=q.device)
    channel = (row * 101 + 7) % 512
    kv = torch.zeros_like(args['kv'], dtype=torch.float32)
    kv[row, 0, channel] = torch.where((row & 2) != 0, -1., 1.)
    args['kv'].copy_(kv.to(args['kv'].dtype))
    args['indices'].fill_(-1)
    args['indices'][:, 0, 0] = row
    args['topk_length'] = None
    head = torch.arange(64, device=q.device)
    winner = (head // 8 + 3) % 8
    args['attn_sink'] = torch.where(head % 8 == winner, -torch.inf, torch.inf)
    actual = prefill(**args)
    single = dict(args, indices=args['indices'][:, :, :1])
    check(actual, reference(q, single), 64)


@torch.inference_mode()
def test_prefill_all_index_slots():
    # Put one valid key in each of the 768 possible list positions. This
    # exercises all producer warps, both 32-row halves and all tile groups.
    width = 768
    q, args = make_case(tokens=width, width=width, rows=width, channelwise=True)
    pos = torch.arange(width, device=q.device)
    key = ((pos * 53 + 7) % width).to(torch.int32)
    args['topk_length'] = None
    ids = args['indices']
    ids.fill_(-1)
    ids[pos, 0, pos] = key
    actual = prefill(**args)
    # A single key is sufficient for the reference, without materializing
    # a dense 768 by 768 by 512 tensor of mostly masked KV vectors.
    single = dict(args, indices=key.view(width, 1, 1))
    check(actual, reference(q, single), 64)


@torch.inference_mode()
def test_prefill_last_tile_query_fragments():
    # Each group of four heads isolates one K32 query fragment. Exercise
    # every possible last tile with no usable scores from earlier tiles.
    q, args = make_case(tokens=12, width=768, channelwise=True)
    heads = torch.arange(64, device=q.device)
    channels = torch.arange(512, device=q.device)
    q.masked_fill_(heads[:, None] // 4 != channels // 32, 0)
    q.mul_(4)
    args['q'].copy_(permute_q(q))
    first = torch.arange(12, device=q.device) * 64
    args['topk_length'].copy_(first + 63)
    ids = args['indices'][:, 0]
    ids.random_(0, len(args['kv']))
    ids.masked_fill_(torch.arange(768, device=q.device) < first[:, None], -1)
    check(prefill(**args), reference(q, args), 64)


@torch.inference_mode()
def test_prefill_query_band_swizzle():
    # In each 128-byte band traverse all eight packets in every head.
    # Assign distinct maxima to the two halves of every 16-head panel.
    q, args = make_case(tokens=32, width=640, rows=512, channelwise=True)
    token = torch.arange(len(q), device=q.device)[:, None]
    head = torch.arange(64, device=q.device)
    dim = 128 * (token // 8) + 16 * ((token + head) % 8) + head // 8
    args['cos_sin_cache'][:, :32] = 1.
    args['cos_sin_cache'][:, 32:] = 0.
    q.zero_()
    q[token, head, dim] = 2.
    args['q'].copy_(permute_q(q))
    kv = args['kv'].float()
    channel = torch.arange(512, device=q.device)
    kv[channel, 0, channel] = 32. + 4. * (channel % 13)
    args['kv'].copy_(kv)
    ids = args['indices'][:, 0]
    ids.fill_(-1)
    # Place the selected keys first, in the middle and in the final tile.
    ids[token, 64 * ((token * 7) % 10) + head] = dim.to(ids.dtype)
    args['topk_length'].fill_(640)
    check(prefill(**args), reference(q, args), 64)


@torch.inference_mode()
def test_prefill_query_tail_rotation():
    # Isolate the last two query bands. Exercise all 32 RoPE pairs on
    # different heads with a padded Q stride and a shifted angle table.
    q, args = make_case(tokens=8, width=640, rows=128)
    token = torch.arange(len(q), device=q.device)[:, None]
    head = torch.arange(64, device=q.device)
    pair = (head + 5 * token) % 32
    q.zero_()
    q[token, head, 384 + head] = 2.
    q[token, head, 448 + 2 * pair] = 3.
    q[token, head, 449 + 2 * pair] = -1.
    args['q'].copy_(permute_q(q))
    args['cos_sin_cache'] = args['cos_sin_cache'][129:]
    args['token_positions'].add_(1024)
    args['topk_length'].fill_(640)
    args['indices'][:, 0] = torch.arange(640, device=q.device) % 128
    kv = args['kv'].float()
    channel = torch.arange(128, device=q.device)
    kv[channel, 0, 384 + channel] = 32.
    args['kv'].copy_(kv)
    check(prefill(**args), reference(q, args), 64)


@torch.inference_mode()
def test_prefill_adjacent_k32_fragments():
    # Give every head a distinct peak that requires both halves of a K64
    # band. Move the marked tile between the loop and the final iteration.
    q, args = make_case(tokens=11, rows=128, width=768, channelwise=True)
    heads = torch.arange(64, device=q.device)
    dim = (heads % 8) * 64 + (heads // 8) * 3
    args['cos_sin_cache'][:, :32] = 1.
    args['cos_sin_cache'][:, 32:] = 0.
    q.zero_()
    q[:, heads, dim] = 2.
    q[:, heads, dim + 32] = -1.
    args['q'].copy_(permute_q(q))
    kv = args['kv'].float()
    kv[heads, 0, dim] = 16.
    kv[heads, 0, dim + 32] = -8.
    args['kv'].copy_(kv)
    tile = torch.arange(1, 12, device=q.device)
    args['topk_length'].copy_((tile + 1) * 64)
    ids = args['indices'][:, 0]
    ids.random_(64, 128)
    ids[:, :64] = heads
    first = prefill(**args)
    check(first, reference(q, args), 64)
    row = torch.arange(11, device=q.device)[:, None]
    last = tile[:, None] * 64 + heads
    ids[:, :64] = ids[row, last]
    ids[row, last] = heads.to(ids.dtype).expand(len(q), -1)
    final = prefill(**args)
    check(final, reference(q, args), 64)
    assert torch.equal(first[2], final[2])


@torch.inference_mode()
def test_prefill_first_tile_maxima():
    # Keep all valid keys in the first tile. Appending masked tiles switches
    # the initial maximum from the single-tile path to the refill barrier.
    q, args = make_case(tokens=22, rows=64, width=768, channelwise=True)
    heads = torch.arange(64, device=q.device)
    row = torch.arange(len(q), device=q.device)
    q.zero_()
    q[:, heads, heads] = 2.
    args['q'].copy_(permute_q(q))
    kv = args['kv'].float()
    kv[heads, 0, heads] = 64. + 8. * (heads % 8)
    args['kv'].copy_(kv)
    ids = args['indices'][:, 0]
    ids.fill_(-1)
    # Alternate the winning 16-column panel and leave one panel empty on
    # some rows. Every head sees peaks from both N warps across the batch.
    ids[:, :64] = (heads + 16 * row[:, None]) % 64
    ids[1::4, 16:32] = -1
    ids[2::4, 32:48] = -1
    args['topk_length'].fill_(64)
    single = prefill(**args)
    check(single, reference(q, args), 64)
    args['topk_length'].copy_((2 + row // 2) * 64 - row % 2)
    for _ in range(4):
        streamed = prefill(**args)
        assert len(streamed) == len(single) == 4
        for a, b in zip(streamed, single):
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@torch.inference_mode()
def test_prefill_last_tile_output_handoff():
    # Shift each row between the two CTA scratch offsets. In every possible
    # final tile one head sees a late peak, while all groups produce values.
    q, args = make_case(tokens=24, rows=513, width=768, channelwise=True)
    row = torch.arange(len(q), device=q.device)
    lengths = (row // 2 + 1) * 64 - (row % 2)
    args['topk_length'].copy_(lengths)
    args['indices'].random_(0, 512)
    args['indices'][row, 0, lengths - 1] = 512
    q[:, :, 0] = 0.
    q[row, (row * 13) % 64, 0] = 1.
    args['q'].copy_(permute_q(q))
    args['kv'][:, 0, 0] = 0.
    args['kv'][512, 0, 0] = 256.
    expected = prefill(**args)
    check(expected, reference(q, args), 64)
    for key in ('q', 'indices', 'token_positions', 'topk_length'):
        args[key] = args[key].roll(1, dims=0)
    for _ in range(4):
        actual = prefill(**args)
        assert len(actual) == len(expected) == 4
        for a, b in zip(actual, expected):
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8).roll(1, dims=0))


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
    # Uniform scores give P=224 in the guarded FP8 representation. With 448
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


@pytest.mark.parametrize('channel', [447, 511])
@torch.inference_mode()
def test_prefill_single_group_overflow(channel):
    # Only head 63 attends to the tagged keys. Overflow in this head and a
    # high channel must retry the whole token even when the first group is finite.
    q, args = make_case(tokens=7, rows=640, width=640, channelwise=True)
    q.zero_()
    q[:, :63, 0] = -448.
    args['q'].copy_(permute_q(q))
    args['indices'].copy_(torch.arange(640, device='cuda', dtype=torch.int32)[None, None, :])
    args['topk_length'].fill_(640)
    args['topk_length'][::2] = 608
    kv = torch.zeros_like(args['kv'], dtype=torch.float32)
    kv[-32:, 0, 0] = 1.
    kv[-32:, 0, channel] = 448.
    args['kv'].copy_(kv.to(args['kv'].dtype))
    args['attn_sink'] = None
    check(prefill(**args), reference(q, args), 64)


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


@torch.inference_mode()
def test_prefill_zero_values_with_large_kv_scale():
    _, args = make_case(tokens=1, width=1, rows=1, channelwise=True)
    args.update(kv_scale=1e36, sm_scale=1e-36, attn_sink=None)
    args['indices'].zero_()
    args['kv'].zero_()
    # The row is valid, but its PV is exactly zero. Combining the KV and
    # output scales must not turn those zeros into NaNs.
    data, scales, maxima, lse = prefill(**args)
    assert (data.float() == 0).all()
    torch.testing.assert_close(scales, torch.full_like(scales, 1e-4 / 448), rtol=1e-6, atol=0.)
    assert (maxima == 0).all()
    torch.testing.assert_close(lse, torch.zeros_like(lse), rtol=0., atol=1e-6)


@pytest.mark.parametrize('value', [0., -1., float('nan'), float('inf'), 1e-45])
@torch.inference_mode()
def test_prefill_reject_invalid_scales(value):
    _, args = make_case()
    for key in ('q_scale', 'kv_scale', 'sm_scale'):
        with pytest.raises(RuntimeError, match='scales must be finite'):
            prefill(**dict(args, **{key: value}))


@pytest.mark.parametrize('channelwise', [False, True])
@torch.inference_mode()
def test_prefill_reject_score_below_mask_sentinel(channelwise):
    _, args = make_case(tokens=1, width=1, rows=1, channelwise=channelwise)
    args.update(sm_scale=1e31, attn_sink=None)
    args['indices'].zero_()
    args['q'].fill_(1.)
    args['kv'].fill_(-1.)
    with pytest.raises(RuntimeError, match='combined QK scale exceeds the softmax range'):
        prefill(**args)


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
    # The unscaled dot product (512 * 16 * 16) exceeds the FP16 range.
    q, args = make_case(tokens=3, rows=640, width=640, channelwise=True)
    q.fill_(16.)
    args['q'].copy_(permute_q(q))
    args['token_positions'].zero_()
    args['kv'].copy_(torch.full(args['kv'].shape, 16., device='cuda').to(args['kv'].dtype))
    args['indices'].copy_(torch.arange(640, device='cuda', dtype=torch.int32)[None, None, :])
    expected = reference(q, args)
    assert expected[1][1:].min() / args['sm_scale'] > 65504.
    check(prefill(**args), expected, 64)


@torch.inference_mode()
def test_prefill_batched_overflow_recovery():
    # At 156 blocks, CTA 0 checks tokens 157 apart. The last
    # pass has an inactive lane. Rotate the failing group across all eight.
    q, args = make_case(tokens=4991, rows=640, width=640, channelwise=True)
    q.zero_()
    q[:, :, 0] = -448.
    rows = torch.cat([torch.arange(0, len(q), 157), torch.tensor([155, 311, 4989, 4990])]).to(q.device)
    q[rows, (torch.arange(len(rows), device=q.device) % 8) * 8 + 7, 0] = 0.
    args['q'].copy_(permute_q(q))
    args['attn_sink'] = None
    args['indices'].copy_(torch.arange(640, device=q.device, dtype=torch.int32)[None, None, :])
    args['topk_length'] = None
    kv = torch.zeros_like(args['kv'], dtype=torch.float32)
    kv[-32:, 0, 0] = 1.
    kv[-32:, 0, 447] = 448.
    args['kv'].copy_(kv.to(args['kv'].dtype))
    _check_rotated_prefill(args)
    actual = prefill(**args)
    for start in range(0, len(q), 257):
        block = dict(args)
        for key in ('q', 'indices', 'token_positions'):
            block[key] = args[key][start:start + 257]
        for full, chunk in zip(actual, prefill(**block)):
            assert torch.equal(full[start:start + 257].contiguous().view(torch.uint8),
                               chunk.contiguous().view(torch.uint8))
    selected = torch.tensor([0, 1, 155, 157, 311, 314, 1099, 2512, 4867, 4988, 4989, 4990])
    sample = tuple(x.index_select(0, selected.to(q.device)) for x in actual)
    check(sample, reference(q, args, selected), 64)


@torch.inference_mode()
def test_prefill_output_stripes():
    # Each bit of the head and channel has its own sign pattern. Repeat
    # for both CTA phases, then rotate alternate pairs of the final stripes.
    q, args = make_case(tokens=32, rows=32, width=64, channelwise=True)
    head = torch.arange(64, device=q.device)
    channel = torch.arange(512, device=q.device)
    kv = torch.ones(32, 512, device=q.device)
    # Scores +/-log(2) give an exact 4:1 ratio in the FP8 PV input.
    args['sm_scale'] = math.log(2.) / 448.
    q.zero_()
    q[:, :, 0] = 448.
    for bit in range(9):
        kv[2 * bit] = 1 - 2 * ((channel >> bit) & 1)
    for bit in range(6):
        q[18 + 2 * bit:20 + 2 * bit, :, 0] = (1 - 2 * ((head >> bit) & 1)) * 448.
    kv[1::2] = -kv[::2]
    args['kv'].copy_(kv[:, None])
    args['q'].copy_(permute_q(q))
    args['indices'][:, 0] = (torch.arange(32, device=q.device)[:, None] & ~1) + (head & 1)
    args['attn_sink'] = args['topk_length'] = None
    args['token_positions'].zero_()
    args['token_positions'][-2:] = 1
    angles = args['cos_sin_cache']
    angles[1].zero_()
    angles[1, :32:2] = 1.
    angles[1, 33::2] = 1.
    actual = prefill(**args)
    expected = reference(q, args)
    check(actual, expected, 64)
    out = unpack_output((actual[0], actual[1], actual[3]), 64).cpu().double()
    torch.testing.assert_close(out, expected[0], atol=1e-6, rtol=0.)


@pytest.mark.parametrize('tokens', [117, 118, 119, 235])
@torch.inference_mode()
def test_prefill_query_prefetch_boundary(tokens):
    # Compare padded, nonzero-offset Q rows with calls short enough to
    # disable the one-wave prefetch. Keep the last row at the storage end.
    q, args = make_case(tokens=tokens, rows=787, channelwise=True)
    storage = q.new_empty(tokens, 64 * 512 + 8)
    args['q'] = storage[:, 8:].view_as(q).copy_(args['q'])
    actual = prefill(**args)
    for start in range(0, tokens, 117):
        chunk = dict(args)
        for key in ('q', 'indices', 'token_positions', 'topk_length'):
            chunk[key] = args[key][start:start + 117]
        expected = prefill(**chunk)
        assert len(actual) == len(expected) == 4
        for full, part in zip(actual, expected):
            assert torch.equal(full[start:start + 117].contiguous().view(torch.uint8),
                               part.contiguous().view(torch.uint8))
    selected = torch.tensor([0, 1, tokens - 2, tokens - 1])
    check(actual, reference(q, args, selected), 64, selected)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("normal_peak", [False, True])
@torch.inference_mode()
def test_prefill_swa_first_tail(packed, normal_peak):
    # 128 local keys and 512 compressed keys. Move only the index order,
    # keeping all 640 distinct vectors, the query and the sink unchanged.
    q, args = make_case(tokens=1, rows=640, width=640, channelwise=True)
    args["attn_sink"].zero_()
    ids = torch.arange(640, device=q.device)
    kv = torch.zeros(640, 512, device=q.device)
    kv[:, :280] = -0.5
    bits = (ids[:, None] >> torch.arange(10, device=q.device)) & 1
    kv[:, 280:290] = (2 * bits - 1) * .125
    kv[512].zero_()
    kv[512, 0] = .25
    if normal_peak:
        kv[512, 290:448] = .6875
    # Straddle the E4M3 zero midpoint at 224 * exp(-gap) = 2^-10.
    for channels, second in ((275, False), (278, False), (279, False), (280, False),
                             (280, True)):
        if second:
            # A second peak increases the denominator but does not protect
            # the other 638 weights from rounding to zero.
            kv[513].zero_()
            kv[513, :280] = -.15625
        args["kv"].copy_(kv[:, None])
        q.zero_()
        q[..., :channels] = 2.
        args["q"] = permute_q(q)
        if packed:
            # Position zero has identity RoPE.
            args["q"] = args["q"].to(torch.float8_e4m3fn).view(1, 32, 64, 16)
        for offset in (0, 128, 191, 192, 255):
            args["indices"][0, 0].copy_(ids.roll(offset))
            check(prefill(**args), reference(q, args), 64)


@pytest.mark.parametrize('width,peak', [(640, 0), (640, 576), (2176, 0)])
@torch.inference_mode()
def test_prefill_long_probability_tail(width, peak):
    # The tail is small per key, but carries a measurable share of the output.
    q, args = make_case(tokens=1, rows=2, width=width, channelwise=True)
    args['attn_sink'] = None
    q.zero_()
    q[..., :218] = 1.
    args['q'].copy_(permute_q(q))
    kv = torch.zeros(2, 1, 512, device=q.device)
    kv[0, 0, :218], kv[1, 0, 0] = -1., 1.
    args['kv'].copy_(kv)
    args['indices'].zero_()
    args['indices'][..., peak] = 1
    check(prefill(**args), reference(q, args), 64)


@pytest.mark.parametrize('width,channelwise', [(1, False), (128, True), (640, True), (640, False)])
@torch.inference_mode()
def test_prefill_large_logit_single_key(width, channelwise):
    q, args = make_case(tokens=1, rows=1, width=width, channelwise=channelwise)
    args['attn_sink'] = None
    q.zero_()
    q[..., :431] = 448.
    args['q'].copy_(permute_q(q))
    args['kv'].copy_(q[:, :1])
    args['indices'].zero_()
    args['topk_length'].fill_(1)
    actual = prefill(**args)
    expected = reference(q, args)
    check(actual, expected, 64)
    out = unpack_output((actual[0], actual[1], actual[3]), 64)
    torch.testing.assert_close(out.cpu().double(), expected[0], rtol=1e-3, atol=0.)


@pytest.mark.parametrize('width,channelwise,peak_first', [
    (128, True, False), (640, True, False), (640, False, False), (640, True, True),
])
@torch.inference_mode()
def test_prefill_large_logit_peak_order(width, channelwise, peak_first):
    # The high-scoring keys differ by a small offset on a large common logit.
    # A constant value channel must survive a later exponent refresh.
    q, args = make_case(tokens=1, rows=3, width=width, channelwise=channelwise)
    args['attn_sink'] = None
    q.zero_()
    q[..., :256], q[..., 256] = 448., 1.
    args['q'].copy_(permute_q(q))
    kv = torch.zeros(3, 1, 512, device=q.device)
    kv[1:, 0, :256] = 128.
    kv[1, 0, 256], kv[:, 0, 257] = -64., 128.
    args['kv'].copy_(kv)
    args['indices'].zero_()
    args['indices'][..., 0], args['indices'][..., -1] = 1, 2
    if peak_first:
        args['indices'] = args['indices'].flip(-1)
    actual = prefill(**args)
    check(actual, reference(q, args), 64)
    channel = unpack_output((actual[0], actual[1], actual[3]), 64)[..., 257]
    torch.testing.assert_close(channel, torch.full_like(channel, 128.), rtol=1e-3, atol=0.)


@pytest.mark.parametrize('dense', [False, True])
@torch.inference_mode()
def test_prefill_saturation_history(dense):
    # The initial tile sets the exponent. Each of the next nine tiles
    # either leaves it unchanged or raises the peak by at least 8 bits.
    # Exercise every history with one affected score or the entire tile.
    q, args = make_case(tokens=512, rows=10, width=640, channelwise=True)
    row = torch.arange(len(q), device=q.device)
    q.zero_()
    q[row, row % 64, 0] = 256
    if dense:
        q[:, :, 0] = 256
    args['q'].copy_(permute_q(q))
    args['attn_sink'] = args['topk_length'] = None
    kv = torch.zeros(10, 1, 512, device=q.device)
    kv[:, 0, 0] = torch.arange(10, device=q.device) * .5
    kv[:, 0, 1] = 1
    args['kv'].copy_(kv)
    ids = args['indices'][:, 0]
    ids.zero_()
    for tile in range(1, 10):
        active = row[(row & (1 << (tile - 1))) != 0]
        if dense:
            ids[active, 64 * tile:64 * (tile + 1)] = tile
        else:
            ids[active, 64 * tile + (13 * active + active // 64) % 64] = tile
    actual = prefill(**args)
    # Check all histories without constructing 512 full FP64 KV gathers.
    score = ids.cpu().double() * (128 / math.sqrt(512))
    peak = score.amax(-1)
    lse = score.logsumexp(-1)
    if dense:
        peak, lse = peak[:, None].expand(-1, 64), lse[:, None].expand(-1, 64)
        actual_peak, actual_lse = actual[2], actual[3]
    else:
        actual_peak = actual[2][row, row % 64]
        actual_lse = actual[3][row, row % 64]
    torch.testing.assert_close(actual_peak.cpu().double(), peak, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(actual_lse.cpu().double(), lse, atol=1e-4, rtol=1e-5)
    selected = torch.tensor([0, 1, 2, 3, 85, 170, 255, 256, 341, 510, 511])
    check(actual, reference(q, args, selected), 64, selected)


@pytest.mark.parametrize('width', [1, 31, 32, 33, 63, 64, 65, 129, 639, 640, 641, 768])
@torch.inference_mode()
def test_prefill_index_prefetch_boundary(width):
    # The only hinted row ends exactly at the end of padded index storage.
    q, args = make_case(tokens=118, width=width, rows=787, channelwise=True)
    view = args['indices']
    storage = view.new_empty((len(q), width + 8))
    args['indices'] = storage[:, 8:].unsqueeze(1).copy_(view)
    args['topk_length'][-1] = 1
    actual = prefill(**args)
    # Neither shorter call reaches a row one wave ahead.
    for start, end in [(0, 117), (117, 118)]:
        part = dict(args)
        for key in ('q', 'indices', 'token_positions', 'topk_length'):
            part[key] = args[key][start:end]
        expected = prefill(**part)
        assert len(actual) == len(expected) == 4
        for whole, block in zip(actual, expected):
            assert torch.equal(whole[start:end].contiguous().view(torch.uint8),
                               block.contiguous().view(torch.uint8))
    selected = torch.tensor([0, 1, 2, 116, 117])
    check(actual, reference(q, args, selected), 64, selected)


@torch.inference_mode()
def test_prefill_rotating_kv_stripes():
    # Place one nonzero value at each possible position in the ten KV
    # tiles. Zero logits give it weight 1/640. Independent signs expose
    # a stale rotating slot or a misplaced output stripe in any head.
    width = 640
    q, args = make_case(tokens=width, width=width, rows=width + 1, channelwise=True)
    args['q'].zero_()
    args['token_positions'].zero_()
    args['attn_sink'] = args['topk_length'] = None
    signs = torch.randint(2, (width, 512), device=q.device).float() * 2 - 1
    args['kv'][0].zero_()
    args['kv'][1:, 0].copy_(signs)
    ids = args['indices'][:, 0]
    ids.zero_()
    ids.diagonal().copy_(torch.arange(1, width + 1, device=q.device, dtype=ids.dtype))
    actual = prefill(**args)
    out = unpack_output((actual[0], actual[1], actual[3]), 64).float()
    expected = (signs[:, None, :] / width).expand_as(out)
    torch.testing.assert_close(out, expected, atol=1e-8, rtol=0.)


@torch.inference_mode()
def test_prefill_rotating_kv_reuse():
    # Tiles t and t+2 reuse the same 8 KiB slot. With equal logits,
    # their opposite values must cancel even when the final tile is short.
    # Cover all eight possible starting tiles and all 32 slot rows.
    q, args = make_case(tokens=8 * 32, width=640, rows=3, channelwise=True)
    args['q'].zero_()
    args['token_positions'].zero_()
    args['attn_sink'] = None
    row = torch.arange(len(q), device=q.device)
    first = (row // 32) * 64 + 32 + row % 32
    last = first + 2 * 64
    args['topk_length'].copy_(last + 1)
    ids = args['indices'][:, 0]
    ids.zero_()
    ids[row, first] = 1
    ids[row, last] = 2
    args['kv'][0].zero_()
    args['kv'][1].fill_(1.)
    args['kv'][2].fill_(-1.)
    actual = prefill(**args)
    out = unpack_output((actual[0], actual[1], actual[3]), 64)
    assert torch.count_nonzero(out.float()).item() == 0


@torch.inference_mode()
def test_prefill_late_qk_slices():
    # A one-hot query selects each channel in K32 slices 10-15, including
    # both sides of the prefetch transition and both rotary slices.
    # Probe the four 16-row panels in every KV tile, including the drain.
    q, args = make_case(tokens=3 * 4 * 10, rows=2, width=640, channelwise=True)
    row = torch.arange(len(q), device=q.device)
    head = torch.arange(64, device=q.device)
    channel = 320 + (row[:, None] % 3) * 64 + head
    q.zero_()
    q[row[:, None], head, channel] = 1
    args['q'].copy_(permute_q(q))
    args['token_positions'].zero_()
    args['topk_length'] = args['attn_sink'] = None
    keys = torch.zeros(2, 1, 512, device=q.device)
    keys[1, 0, 320:] = 1 + torch.arange(192, device=q.device) // 32
    args['kv'].copy_(keys)
    ids = args['indices'][:, 0]
    ids.zero_()
    ids[row, (row // 3) * 16 + row % 16] = 1

    actual = prefill(**args)
    # One positive logit and 639 zeros per head.
    peak = (channel.cpu() // 32 - 9).double() * args['sm_scale']
    lse = (639 + peak.exp()).log()
    torch.testing.assert_close(actual[2].cpu().double(), peak, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(actual[3].cpu().double(), lse, atol=1e-4, rtol=1e-5)
    selected = torch.tensor([0, 1, 2, 45, 46, 47, 117, 118, 119])
    check(actual, reference(q, args, selected), 64, selected)


@pytest.mark.parametrize('width', [640, 768])
@torch.inference_mode()
def test_prefill_repaired_probability_halves(width):
    # Trigger a refresh in each interior tile after the first. Swapping
    # the two 16-key halves swaps the two denominator sums. There is only
    # one nonzero value, so both placements must give identical outputs.
    q, args = make_case(tokens=16 * (width // 64 - 2), rows=2, width=width, channelwise=True)
    q.zero_()
    q[:, :, 0] = 256
    args['q'].copy_(permute_q(q))
    args['attn_sink'] = args['topk_length'] = None
    args['token_positions'].zero_()
    args['kv'][0].zero_()
    args['kv'][1].fill_(1.)
    row = torch.arange(len(q), device=q.device)
    col = (row // 16 + 1) * 64 + row % 16
    ids = args['indices'][:, 0]
    ids.zero_()
    ids[row, col] = 1
    low = prefill(**args)
    selected = torch.tensor([0, 15, 16, len(q) - 1])
    check(low, reference(q, args, selected), 64, selected)

    ids.zero_()
    ids[row, col + 16] = 1
    high = prefill(**args)
    assert len(low) == len(high) == 4
    for a, b in zip(low, high):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@torch.inference_mode()
def test_prefill_qk_panel_sources():
    # The nonzero key visits all four 16-key panels of every KV tile.
    # Distinct values per K32 slice expose stale or duplicated K operands.
    q, args = make_case(tokens=640, rows=2, width=640, channelwise=True)
    row = torch.arange(len(q), device=q.device)
    head = torch.arange(64, device=q.device)
    part = (head + row[:, None] // 16) % 16
    channel = 32 * part + (row[:, None] + head // 16 * 8) % 32
    q.zero_()
    q[row[:, None], head, channel] = 4
    args['q'].copy_(permute_q(q))
    args['token_positions'].zero_()
    args['topk_length'] = args['attn_sink'] = None
    keys = torch.zeros(2, 1, 512, device=q.device)
    keys[1, 0] = 1 + torch.arange(512, device=q.device) // 32
    args['kv'].copy_(keys)
    ids = args['indices'][:, 0]
    ids.zero_()
    ids[row, row] = 1

    actual = prefill(**args)
    peak = 4 * (1 + part.cpu().double()) * args['sm_scale']
    lse = (639 + peak.exp()).log()
    torch.testing.assert_close(actual[2].cpu().double(), peak, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(actual[3].cpu().double(), lse, atol=1e-4, rtol=1e-5)
    selected = torch.tensor([0, 15, 16, 31, 32, 48, 63, 64, 289, 591, 607, 639])
    check(actual, reference(q, args, selected), 64, selected)


@torch.inference_mode()
def test_prefill_independent_exponent_refresh():
    # Two alternating groups of heads hit new peaks on different tiles.
    # Shift the heavy key across all 64 slots to cover both probability halves.
    q, args = make_case(tokens=64, rows=11, width=640, channelwise=True)
    q.zero_()
    q[:, 0::2, 0] = 128
    q[:, 1::2, 1] = 128
    args['q'].copy_(permute_q(q))
    args['token_positions'].zero_()
    args['topk_length'] = args['attn_sink'] = None
    kv = torch.zeros(11, 1, 512, device=q.device)
    tile = torch.arange(10, device=q.device)
    kv[1:, 0, 0] = tile // 2 + 1
    kv[1:, 0, 1] = (tile + 1) // 2 - 1
    kv[1:, 0, 2] = tile - 4
    args['kv'].copy_(kv)
    ids = args['indices'][:, 0]
    ids.zero_()
    row = torch.arange(64, device=q.device)[:, None]
    ids[row, 64 * tile + (row + 7 * tile) % 64] = (tile + 1).int()

    actual = prefill(**args)
    expect = reference(q, args)
    check(actual, expect, 64, atol=1e-4, rtol=1e-5)


@torch.inference_mode()
def test_prefill_output_peak_all_channels():
    # Give each channel the unique peak in both signs. A single valid key
    # and identity RoPE make the expected output independent of QK rounding.
    n = 2 * 512
    q, args = make_case(tokens=n, rows=n, width=64, channelwise=True)
    row = torch.arange(n, device=q.device)
    q.zero_()
    args['q'].zero_()
    args['token_positions'].zero_()
    args['attn_sink'] = args['topk_length'] = None
    args['indices'].fill_(-1)
    args['indices'][:, 0, 0] = row
    kv = torch.ones(n, 512, device=q.device)
    kv[row, row % 512] = 2. - 4. * (row // 512)
    args['kv'].copy_(kv[:, None])
    actual = prefill(**args)
    scales = actual[1]
    torch.testing.assert_close(scales, torch.full_like(scales, 2. / 448.), atol=0., rtol=1e-6)
    out = unpack_output((actual[0], scales, actual[3]), 64)
    torch.testing.assert_close(out, kv[:, None].expand(-1, 64, -1).to(out.dtype), atol=1e-6, rtol=0.)
