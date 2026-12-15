"""Native FP8 Mega decode: scalar scales, projection layout, masks and replay."""
import math

import pytest
import torch

from flash_mla.fused_norm_rope_attn_rope_cast import decode
from flash_mla.flash_mla_interface import flash_mla_sparse_quantized_decode_fwd


def pack_cache(x, page):
    rows = x.shape[0]
    blocks = x.float().view(rows, 16, 32)
    scale = torch.pow(2., (blocks.abs().amax(-1).clamp_min(1e-4) / 448.).log2().ceil())
    raw = (blocks / scale[..., None]).to(torch.float8_e4m3fn)
    packed = torch.empty(rows, 528, device=x.device, dtype=torch.uint8)
    packed[:, :512] = raw.view(torch.uint8).view(rows, 512)
    packed[:, 512:] = (scale.view(torch.int32) >> 23).to(torch.uint8)
    return packed.view(-1, page, 1, 528)


def unpack_cache(cache, kv_scale=1.0):
    if cache.shape[-1] == 512:
        return cache.reshape(-1, 512).float() * kv_scale
    if cache.shape[-1] == 656:
        # Packed V3.2 rows already carry their scales. kv_scale only affects FP8 staging.
        rows = cache.view(torch.uint8).reshape(-1, 656)
        nope = rows[:, :512].view(torch.float8_e4m3fn).float().view(-1, 4, 128)
        scales = rows[:, 512:528].view(torch.float32)
        rope_keys = rows[:, 528:].view(torch.bfloat16).float()
        return torch.cat(((nope * scales.unsqueeze(-1)).flatten(1), rope_keys), dim=-1)
    cache = cache.view(-1, 528)
    raw = cache[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(-1, 16, 32)
    scale = (cache[:, 512:].int() << 23).view(torch.float32)
    return (raw * scale[..., None]).view(-1, 512)


def permute_q(q):
    t, h, dim = q.shape
    return q.reshape(t, h, dim // 16, 16).transpose(1, 2).contiguous().reshape_as(q)


def natural_fp8_q(q, positions, angles, q_scale):
    return (rope(q, positions, angles).float() / q_scale).to(torch.float8_e4m3fn)


def aligned_padded_q(src, padding=16, dtype=None):
    tokens, heads, dim = src.shape
    stride = heads * dim + padding
    assert stride % 16 == 0 and src.dtype in (torch.float8_e4m3fn, torch.uint8)
    view = torch.empty_strided((tokens, heads, dim), (stride, dim, 1),
                               device=src.device, dtype=torch.uint8)
    view.copy_(src.view(torch.uint8))
    return view.view(dtype or src.dtype)


def unpack_output(result, heads):
    data, sf, _ = result
    t = data.shape[0]
    raw = data.float().view(t, heads // 8, 16, 8, 32)
    if sf.dtype == torch.float32:
        assert sf.shape == (t, heads // 8, 1)
        return (raw * sf.reshape(t, heads // 8, 1, 1, 1)).permute(0, 1, 3, 2, 4).reshape(t, heads, 512)
    words = sf.int()
    codes = torch.stack([(words >> (8 * i)) & 255 for i in range(4)], -1)
    scales = (codes.int() << 23).view(torch.float32).reshape(t, heads // 8, 16, 8)
    return (raw * scales[..., None]).permute(0, 1, 3, 2, 4).reshape(t, heads, 512)


def rope(x, positions, cache, inverse=False):
    x = x.clone()
    tail = x[..., -64:].reshape(*x.shape[:-1], 32, 2)
    angles = cache[positions.long()].double()
    c, s = angles[:, None, :32], angles[:, None, 32:]
    if inverse:
        s = -s
    a, b = tail[..., 0].clone(), tail[..., 1].clone()
    tail[..., 0] = a * c - b * s
    tail[..., 1] = a * s + b * c
    return x


def reference(q, cache, ids, lengths, extra, extra_ids, extra_lengths,
              positions, angles, norm, sink, kv_scale=1.0):
    # CPU FP64 oracle is independent of FP8 MMA and the fused output layout.
    q = q.cpu().double()
    positions, angles = positions.cpu(), angles.cpu()
    qr = rope(q, positions, angles).to(torch.bfloat16).double()
    if norm:
        qr *= torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-6)
    values, masks = [], []
    for pool, index, length in [(cache, ids, lengths), (extra, extra_ids, extra_lengths)]:
        if pool is None:
            continue
        pool = unpack_cache(pool, kv_scale).cpu().double()
        index = index.cpu().long()
        valid = (index >= 0) & (index < len(pool))
        if length is not None:
            valid &= torch.arange(index.shape[1])[None, :] < length.cpu()[:, None]
        values.append(pool[index.clamp(0, len(pool) - 1)])
        masks.append(valid)
    kv, valid = torch.cat(values, 1), torch.cat(masks, 1)
    scores = torch.bmm(qr, kv.transpose(1, 2)) / math.sqrt(q.shape[-1])
    scores.masked_fill_(~valid[:, None, :], -torch.inf)
    lse = scores.logsumexp(-1)
    denom = lse if sink is None else torch.logaddexp(lse, sink.cpu().double()[None, :])
    weights = torch.exp(scores - denom[..., None]).nan_to_num()
    out = torch.bmm(weights, kv[..., :512])
    if q.shape[-1] == 512:
        out = rope(out, positions, angles, inverse=True)
    lse = lse.masked_fill(torch.isneginf(lse), torch.inf)
    return out, lse


def make_case(tokens=5, heads=64, window=256, sparse=512, norm=True, sink=True, ragged=True,
              q_scale=0.25, kv_scale=0.5):
    torch.manual_seed(951)
    dev = 'cuda'
    q = torch.randn(tokens, heads, 512, device=dev, dtype=torch.bfloat16)
    positions = torch.arange(tokens, device=dev, dtype=torch.int32) * 17
    phase = torch.arange(max(256, tokens * 17 + 2), device=dev)[:, None] * torch.exp(-torch.arange(32, device=dev)[None, :] / 6.)
    angles = torch.cat([phase.cos(), phase.sin()], -1).float()
    def pool(page, rows):
        x = torch.randn(rows, 16, 32, device=dev)
        # Input amplitudes vary; the cache has ONE scalar scale for all rows.
        x *= torch.pow(2., (torch.arange(rows, device=dev)[:, None, None] % 5 - 2) / 2)
        x *= torch.pow(2., (torch.arange(16, device=dev)[None, :, None] % 5 - 2) / 2)
        return (x.reshape(-1, page, 1, 512) / kv_scale).to(torch.float8_e4m3fn)
    cache, extra = pool(256, 1024), pool(64, 2048) if sparse else None
    ids = torch.randint(0, 1024, (tokens, window + 8), device=dev, dtype=torch.int32)[:, :window]
    extra_ids = torch.randint(0, 2048, (tokens, sparse + 8), device=dev, dtype=torch.int32)[:, :sparse] if sparse else None
    lengths = torch.full((tokens,), window, device=dev, dtype=torch.int32) if ragged else None
    extra_lengths = torch.full((tokens,), sparse, device=dev, dtype=torch.int32) if ragged and sparse else None
    if ragged:
        count = min(3, tokens)
        lengths[:count] = torch.tensor([-1, 0, window // 2], device=dev, dtype=torch.int32)[:count]
        if sparse:
            extra_lengths[:count] = torch.tensor([0, -2, sparse // 3], device=dev, dtype=torch.int32)[:count]
        ids[-1, :5] = torch.tensor([-1, -2147483648, 1024, 2147483647, -9], device=dev, dtype=torch.int32)
        if sparse:
            extra_ids[-1, :5] = torch.tensor([-1, -2147483648, 2048, 2147483647, -9], device=dev, dtype=torch.int32)
        lengths[-1] = window + 10
        if sparse:
            extra_lengths[-1] = sparse + 10
    bias = torch.randn(heads, device=dev) if sink else None
    q_storage = torch.empty(tokens, heads * 512 + 16, device=dev, dtype=q.dtype)
    q_view = q_storage[:, :heads * 512].view_as(q)
    q_view.copy_(permute_q(q))
    args = dict(enable_q_norm=norm, rms_norm_eps=1e-6, token_positions=positions,
                is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles,
                n_wv_group=heads // 8, num_per_channels=32, use_tma_aligned_col_major_sf=True,
                round_sf=True, use_packed_ue8m0=True, q=q_view, k_cache=cache,
                indices_in_kvcache=ids, sm_scale=1 / math.sqrt(512), attn_sink=bias,
                topk_length=lengths, extra_k_cache=extra, extra_indices_in_kvcache=extra_ids,
                extra_topk_length=extra_lengths, q_scale=q_scale, kv_scale=kv_scale)
    def expected():
        return reference(q, cache, ids, lengths, extra, extra_ids, extra_lengths,
                         positions, angles, norm, bias, kv_scale)
    return q, q_view, args, expected


def bf16_args(args):
    result = dict(args)
    scale = result.pop('kv_scale', 1.0)
    result.pop('q_scale', None)
    for name in ['k_cache', 'extra_k_cache']:
        cache = result[name]
        if cache is not None:
            result[name] = pack_cache(unpack_cache(cache, scale).to(torch.bfloat16), cache.shape[1])
    return result


def check(result, expected, heads, tolerance=0.065):
    out = unpack_output(result, heads).cpu().double()
    ref, lse = expected
    assert torch.isfinite(out).all()
    rel = (out - ref).norm() / ref.norm().clamp_min(1e-12)
    assert rel < tolerance, f'relative output L2 {float(rel):.5f}'
    torch.testing.assert_close(result[2].cpu().double(), lse, atol=0.10, rtol=0.015)
    empty = torch.isinf(lse)
    assert (out[empty] == 0).all()
    return float(rel)


@pytest.mark.parametrize('heads,tokens,norm,q_scale,kv_scale', [
    (64, 1, False, 1., 1.),
    (64, 16, False, 1., 1.),
    (64, 17, False, 1., 1.),
    (64, 4, True, 0.75, 0.3),
    (64, 16, False, 1., 0.3),
    (128, 4, False, 1., 1.),
    (128, 17, True, 0.75, 0.3),
])
@torch.inference_mode()
def test_fp8_mega_channelwise_output(heads, tokens, norm, q_scale, kv_scale):
    q, q_view, args, oracle = make_case(tokens=tokens, heads=heads, norm=norm,
                                       q_scale=q_scale, kv_scale=kv_scale)
    args.update(num_per_channels=4096, use_tma_aligned_col_major_sf=False,
                round_sf=False, use_packed_ue8m0=False)
    result = decode(**args, use_fp8_compute=True)
    assert result[1].shape == (tokens, heads // 8, 1)
    assert result[1].dtype == torch.float32 and result[1].is_contiguous()
    assert torch.isfinite(result[1]).all() and (result[1] > 0).all()
    check(result, oracle(), heads)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = decode(**args, use_fp8_compute=True)
    q.normal_(0., 0.7)
    q_view.copy_(permute_q(q))
    args['topk_length'].zero_()
    args['extra_topk_length'].zero_()
    graph.replay()
    torch.cuda.synchronize()
    check(replay, oracle(), heads)
    assert (replay[0].float() == 0).all()


@pytest.mark.parametrize("heads,tokens,width,page_size,padding,cache_dtype,q_scale,kv_scale", [
    (8, 5, 67, 31, 1, torch.float8_e4m3fn, 1.0, 1.0),
    (64, 5, 67, 64, 1, torch.uint8, 0.5, 0.25),
    (64, 17, 67, 128, 0, torch.float8_e4m3fn, 1.0, 1.0),
    (8, 6, 2176, 64, 1, torch.uint8, 1.0, 1.0),
    (64, 6, 641, 31, 2, torch.float8_e4m3fn, 0.5, 0.25),
])
@torch.inference_mode()
def test_fp8_mega_v32_packed_cache_replay(heads, tokens, width, page_size, padding, cache_dtype, q_scale, kv_scale):
    pages = 3
    device = "cuda"
    rows = torch.arange(pages * page_size, device=device)
    channels = torch.arange(512, device=device)
    nope = (((rows[:, None] * (channels % 5 + 1) + channels * 3) % 7 - 3) * 0.25)
    nope = nope.to(torch.float8_e4m3fn)
    group_scales = torch.tensor([0.125, 0.25, 0.5, 0.75], device=device)
    scales = (1 + rows[:, None] % 2) * group_scales
    rope_keys = torch.zeros(rows.numel(), 64, device=device, dtype=torch.bfloat16)
    rope_keys[:, 0] = (rows % 7 - 3) * 0.5
    rope_keys[:, 1] = (rows % 5 - 2) * 0.5
    rope_keys[:, 3] = (rows % 11 - 5) * 0.25
    rope_keys[page_size + 1, :2] = rope_keys.new_tensor([2, 4])

    storage = torch.full((pages, page_size + padding, 1, 656), 0x7f, device=device, dtype=torch.uint8)
    cache = storage[:, :page_size]
    for start, end, field in ((0, 512, nope), (512, 528, scales), (528, 656, rope_keys)):
        cache[..., start:end].copy_(field.view(torch.uint8).reshape(pages, page_size, 1, end - start))
    cache = cache.view(cache_dtype)

    q = torch.zeros(tokens, heads, 576, device=device, dtype=torch.bfloat16)
    q[..., 0] = 2
    q[..., 129] = -2
    q[..., 260] = 1
    q[..., 391] = -1
    q[..., 512] = 8
    q[..., 513] = -4
    q[..., 514] = (torch.arange(heads, device=device) % 5 - 2) * 0.5
    positions = torch.arange(tokens, device=device, dtype=torch.int32) % 2
    # Exact +90 and -90 degree turns distinguish Q RoPE from the unrotated V.
    angles = torch.zeros(2, 64, device=device, dtype=torch.float32)
    angles[0, 32:], angles[1, 32:] = 1, -1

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
    args = dict(
        enable_q_norm=False, rms_norm_eps=1e-6, token_positions=positions,
        is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles, n_wv_group=heads // 8,
        num_per_channels=4096, use_tma_aligned_col_major_sf=False, round_sf=False,
        use_packed_ue8m0=False, q=permute_q(q), k_cache=cache, indices_in_kvcache=ids,
        sm_scale=576 ** -0.5, topk_length=lengths, attn_sink=sink,
    )
    native_args = dict(args, use_fp8_compute=True, q_scale=q_scale, kv_scale=kv_scale)
    fp8_q = natural_fp8_q(q, positions, angles, q_scale)
    fp8_args = dict(args, q=fp8_q, q_scale=q_scale, kv_scale=kv_scale)

    def oracle():
        return reference(q, cache, ids, lengths, None, None, None, positions, angles, False, sink)

    def assert_same(left, right):
        for x, y in zip(left, right):
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))

    expected = oracle()
    check(decode(**args), expected, heads, tolerance=0.045)
    native = decode(**native_args)
    check(native, expected, heads)
    fp8_out = decode(**fp8_args)
    check(fp8_out, expected, heads)
    assert_same(fp8_out, native)
    explicit = decode(**fp8_args, use_fp8_compute=True)
    assert_same(explicit, fp8_out)
    for extra_q in (fp8_q.view(torch.uint8),
                    aligned_padded_q(fp8_q, padding=16, dtype=torch.uint8),
                    aligned_padded_q(fp8_q, padding=16, dtype=torch.float8_e4m3fn)):
        assert_same(decode(**(fp8_args | {"q": extra_q})), native)

    def capture(call_args):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = decode(**call_args)
        graph.replay()
        check(replay, expected, heads)
        return graph, replay, tuple(x.clone() for x in replay)

    graphs = [(call_args, *capture(call_args)) for call_args in (native_args, fp8_args)]

    positions.bitwise_xor_(1)
    ids[1, :2] = ids.new_tensor([2 * page_size + 1, 2**31 - 1])
    ids[3, 0] = page_size + 1
    lengths[:5].copy_(ids.new_tensor([0, 2, 64, 1, width + 2]))
    if width > 67:
        ids[-1].copy_(ids[4])
    # Replay rereads the captured buffers, so change KV rows, Q and the sink
    # as well, then confirm the outputs track the new contents.
    # Mutate the packed cache in place: flip the E4M3 nope sign bit, halve the
    # fp32 group scales and negate the BF16 RoPE. Q is scaled as well as
    # negated, so the change is not a pure simultaneous sign flip of all Q/K.
    token_bytes = storage[:, :page_size]
    token_bytes[..., :512].bitwise_xor_(128)
    token_bytes[..., 512:528].view(torch.float32).mul_(0.5)
    token_bytes[..., 528:].view(torch.bfloat16).neg_()
    q.mul_(-0.5)
    args["q"].copy_(permute_q(q))
    fp8_q.copy_(natural_fp8_q(q, positions, angles, q_scale))
    sink.add_(0.25)
    expected = oracle()
    for graph_args, graph, replay, first in graphs:
        graph.replay()
        check(replay, expected, heads)
        assert not torch.equal(first[0].view(torch.uint8), replay[0].view(torch.uint8))
        assert not torch.equal(first[2], replay[2])
        for captured, fresh in zip(replay, decode(**graph_args)):
            assert torch.equal(captured.view(torch.uint8), fresh.view(torch.uint8))


# Tail-wave split cases (tokens, width, sink, pages) with 64 heads and page 128.
TAIL_SPLIT_CASES = (
    (78, 640, False, 2048),
    (86, 640, True, 2048),
    (87, 640, False, 2048),
    (79, 1024, True, 2048),
    (86, 1024, False, 2048),
    (87, 1024, True, 2048),
    (98, 2048, False, 2048),
    (157, 2048, True, 2048),
    (164, 640, False, 2048),
    (175, 1536, True, 2048),
    (176, 1536, False, 2048),
    # High-K tail cases cover F reuse priority and the U small-pool tail boundary
    # across 65536, 98304 and 262144 pool rows with both sink settings.
    (79, 704, False, 512),
    (86, 1088, True, 768),
    (97, 1984, False, 2048),
    (157, 1600, True, 2048),
    (175, 1536, False, 512),
    (175, 1984, True, 2048),
)


@pytest.mark.parametrize("bf16_q", [False, True])
@pytest.mark.parametrize("heads,tokens,width,ragged,sink", [
    (64, 4, 320, False, False),
    (8, 16, 256, True, True),
    (64, 40, 2048, True, False),
    (64, 79, 641, True, True),
    (8, 52, 1024, False, True),
    (64, 96, 640, False, True),
    (64, 80, 640, False, True),
    (64, 256, 256, False, True),
    (64, 128, 640, False, True),
    (64, 128, 640, True, False),
    (64, 1024, 640, False, False),
    (64, 1024, 2048, False, True),
    (64, 512, 640, False, True),
    (64, 2048, 2048, False, True),
    (64, 128, 2048, False, True),
    (64, 79, 640, False, True),
    (64, 160, 640, False, True),
    (64, 64, 640, False, True),
    (64, 256, 640, False, True),
    (64, 80, 1536, False, True),
    # Tokens 79 and 97 exercise the FP8 Q tail-batch split boundary, with
    # BF16 Q as a control.
    (64, 79, 1792, False, True),
    (64, 97, 2048, False, False),
    # 1640 * 640 slots reach 8x reuse exactly at 131200 rows.
    (64, 1640, 640, False, True),
    # 5120 * 2048 slots reach 40x reuse exactly at 262144 rows.
    (64, 5120, 2048, False, True),
    # First below and exact 2x access at the 131200/262144 row thresholds.
    (64, 409, 640, False, False),
    (64, 410, 640, False, True),
    (64, 255, 2048, False, True),
    (64, 256, 2048, False, False),
    # Width % 128 == 64 N128 half-block tail reuse, straddling 2x at 262144 rows.
    (64, 128, 320, False, True),
    (64, 512, 576, False, False),
    (64, 512, 704, False, True),
    (64, 264, 1984, False, False),
    (64, 265, 1984, False, True),
    (64, 78, 448, False, True),
    (64, 78, 320, False, False),
    (64, 312, 704, False, True),
    (64, 313, 704, False, False),
    # Large 262144-row E4M3-Q cases: F hits the new 7/4 full-N128 tile bound
    # at 717x640, 224x2048 and 717x704 (716x640, 223x2048, 716x704 stay just
    # below); F keeps the old 2x slot-reuse path at 1639x320 (1638x320 is just
    # below), and U large-pool unfused wide scan without the 2x gate covers
    # all eight.
    (64, 716, 640, False, False),
    (64, 717, 640, False, True),
    (64, 223, 2048, False, True),
    (64, 224, 2048, False, False),
    (64, 716, 704, False, False),
    (64, 717, 704, False, True),
    (64, 1638, 320, False, True),
    (64, 1639, 320, False, False),
    # R65536 mark threshold at 2^20 slots per mark call separates the 39x1024 and 78x1024 grids.
    (64, 511, 2048, False, False),
    (64, 512, 2048, False, True),
    # Exercise the short-batch reuse limits and one page above them.
    # The row limit is 32 * width through 1024 and 36 * width above 1024.
    (64, 40, 640, False, False),
    (64, 78, 640, False, True),
    (64, 41, 768, False, False),
    (64, 43, 896, False, True),
    (64, 60, 1024, False, False),
    (64, 76, 1152, False, True),
    (64, 77, 1280, False, False),
    (64, 78, 1280, False, True),
] + [(64, tokens, width, False, sink) for tokens, width, sink, _ in TAIL_SPLIT_CASES])
@torch.inference_mode()
def test_v32_fp8_decode_schedules(heads, tokens, width, ragged, sink, bf16_q):
    torch.manual_seed(12861)
    dev = "cuda"
    # These cases compare fused and flat decode on contiguous non-ragged
    # index rows. The 1024-query cases exercise odd page sizes. The 80-query
    # case covers the new threshold; the 2048-query case covers two-phase marks.
    layout = {
        (64, 96, 640): (128, 1024),
        (64, 80, 640): (128, 256),
        (64, 256, 256): (128, 32),
        (64, 1024, 640): (65, 7),
        (64, 1024, 2048): (257, 8),
        (64, 512, 640): (128, 1024),
        (64, 2048, 2048): (129, 31),
        (64, 128, 2048): (128, 1024),
        (64, 79, 640): (129, 960),
        (64, 160, 640): (128, 1024),
        (64, 64, 640): (128, 128),
        (64, 256, 640): (128, 1024),
        (64, 80, 1536): (128, 1024),
        (64, 79, 1792): (128, 1025),
        (64, 97, 2048): (128, 1536),
        # 128 * 1025 = 131200 rows and 128 * 2048 = 262144 rows.
        (64, 1640, 640): (128, 1025),
        (64, 5120, 2048): (128, 2048),
        # First below and exact 2x access at the 131200/262144 row thresholds.
        (64, 409, 640): (128, 1025),
        (64, 410, 640): (128, 1025),
        (64, 255, 2048): (128, 2048),
        (64, 256, 2048): (128, 2048),
        # K1984 straddles 2x reuse at 262144 rows. K704 tests the padded tile budget.
        (64, 128, 320): (128, 32),
        (64, 512, 576): (128, 1024),
        (64, 512, 704): (128, 1025),
        (64, 264, 1984): (128, 2048),
        (64, 265, 1984): (128, 2048),
        (64, 78, 448): (128, 32),
        (64, 78, 320): (128, 32),
        (64, 312, 704): (128, 1024),
        (64, 313, 704): (128, 1024),
        # 128 * 2048 = 262144 rows for the large-pool 7/4 and 2x cases.
        (64, 716, 640): (128, 2048),
        (64, 717, 640): (128, 2048),
        (64, 223, 2048): (128, 2048),
        (64, 224, 2048): (128, 2048),
        (64, 716, 704): (128, 2048),
        (64, 717, 704): (128, 2048),
        (64, 1638, 320): (128, 2048),
        (64, 1639, 320): (128, 2048),
        # R65536 mark boundary cases with 512 pages.
        (64, 511, 2048): (128, 512),
        (64, 512, 2048): (128, 512),
    }
    layout.update({(64, t, w): (128, pages)
                   for t, w, _, pages in TAIL_SPLIT_CASES})
    layout.update({
        (64, 40, 640): (128, 160),
        (64, 78, 640): (128, 161),
        (64, 41, 768): (128, 192),
        (64, 43, 896): (128, 224),
        (64, 60, 1024): (128, 256),
        (64, 76, 1152): (128, 324),
        (64, 77, 1280): (128, 360),
        (64, 78, 1280): (128, 361),
    })
    # Keep per-sink tail layouts because T175 K1536 covers two row counts.
    tail_layout = {(64, t, w, sink): (128, pages)
                   for t, w, sink, pages in TAIL_SPLIT_CASES}
    tail_split = (heads, tokens, width) in {
        (64, t, w) for t, w, _, _ in TAIL_SPLIT_CASES}
    reuse = (heads, tokens, width) in layout
    tight = (heads, tokens, width) == (64, 512, 640)
    two_phase = (heads, tokens, width) in ((64, 2048, 2048), (64, 5120, 2048))
    swap_validity = (heads, tokens, width) in (
        (64, 79, 640),
        (64, 160, 640),
        (64, 64, 640),
        (64, 256, 640),
        (64, 79, 1792),
        (64, 97, 2048),
        (64, 1640, 640),
        (64, 409, 640),
        (64, 410, 640),
        (64, 255, 2048),
        (64, 256, 2048),
        (64, 128, 320),
        (64, 512, 576),
        (64, 512, 704),
        (64, 264, 1984),
        (64, 265, 1984),
        (64, 78, 448),
        (64, 78, 320),
        (64, 312, 704),
        (64, 313, 704),
        (64, 40, 640),
        (64, 78, 640),
        (64, 41, 768),
        (64, 43, 896),
        (64, 60, 1024),
        (64, 76, 1152),
        (64, 77, 1280),
        (64, 78, 1280),
    )
    page, pages = tail_layout.get((heads, tokens, width, sink),
                                  layout.get((heads, tokens, width), (128, 3)))
    kv_rows = page * pages
    q = torch.randn(tokens, heads, 576, device=dev, dtype=torch.bfloat16) * 0.3
    phase = torch.arange(8, device=dev)[:, None] * torch.arange(32, device=dev)[None, :] / 32.
    angles = torch.cat((phase.cos(), phase.sin()), -1)
    if reuse:
        # Exact quarter turns, one +90 and one -90, keep the harness
        # pre-rotation bit-identical to the device RoPE, so the flat pool sees
        # the same E4M3 Q values while both rotation directions are exercised.
        angles = torch.zeros(2, 64, device=dev)
        angles[0, 32:] = 1.
        angles[1, 32:] = -1.
    positions = torch.arange(tokens, device=dev, dtype=torch.int32) % len(angles)

    def make_q_rot():
        return natural_fp8_q(q, positions, angles, 1.0).contiguous()

    q_rot = None if bf16_q else make_q_rot()
    # Exercise 16-byte aligned Q pointers and strides that cannot use the 128-byte AIU path.
    if q_rot is not None and (heads, tokens, width) == (64, 41, 768):
        storage = torch.empty(16 + q_rot.numel(), device=dev, dtype=torch.uint8)
        view = storage.as_strided(q_rot.shape, q_rot.stride(), 16)
    elif q_rot is not None and (heads, tokens, width) == (64, 43, 896):
        stride = q_rot.stride(0) + 16
        storage = torch.empty((tokens - 1) * stride + heads * 576, device=dev,
                              dtype=torch.uint8)
        view = storage.as_strided(q_rot.shape, (stride, q_rot.stride(1), q_rot.stride(2)), 0)
    else:
        view = None
    if view is not None:
        view.copy_(q_rot.view(torch.uint8))
        q_rot = view.view(q_rot.dtype)
    bias = torch.randn(heads, device=dev) if sink else None
    if reuse:
        # Rows cover random keys, illegal indices, a duplicate key, all-valid to
        # all-invalid graph swaps, and the last token row is sampled below.
        def make_ids(offset):
            bits = torch.iinfo(torch.int32)
            rows = torch.randint(kv_rows // 2, (tokens, width), device=dev,
                                 dtype=torch.int32) + offset
            rows[:, 5::13], rows[:, 7::17] = -1, bits.min
            rows[:, 11::19], rows[:, 13::23] = bits.max, kv_rows + 5
            rows[0, :-1] = -1
            rows[0, -1] = offset + kv_rows // 2 - 1
            rows[2].fill_(offset + kv_rows // 2 - 1)  # one duplicated key
            rows[1].fill_(bits.max)  # keep one all-invalid row across replay
            if swap_validity:
                # Graph replay swaps all-valid and all-invalid rows to cover
                # direct-read paging, shared N128 paths, and half-block tails.
                seq = torch.arange(width, dtype=torch.int32, device=dev) + offset
                if offset == 0:
                    rows[3] = seq
                    rows[4].fill_(-1)
                else:
                    rows[3].fill_(-1)
                    rows[4] = seq
            if tail_split and tokens > 78:
                # Swap all-invalid and mixed-validity tail rows across graph
                # replay. The live row keeps sparse injected illegal entries, so
                # it is only partially valid. A single-row tail goes from
                # all-invalid to mixed-validity.
                prefix = 78 * (tokens // 78)
                if offset == 0:
                    live_row = prefix if tokens - prefix > 1 else None
                    dead_row = tokens - 1
                else:
                    live_row = tokens - 1
                    dead_row = prefix if tokens - prefix > 1 else None
                if live_row is not None:
                    seq = torch.arange(width, dtype=torch.int32, device=dev) + offset
                    rows[live_row] = seq
                    rows[live_row, 5::13] = -1
                    rows[live_row, 7::17] = bits.min
                    rows[live_row, 11::19] = bits.max
                    rows[live_row, 13::23] = kv_rows + 5
                if dead_row is not None:
                    rows[dead_row].fill_(-1)
            if two_phase:
                if offset == 0:
                    # For FP8 Q, cover all rows in the first 16 * rows slots
                    # so the high-reuse mark pass skips its trailing scan.
                    cover_rows = (kv_rows + width - 1) // width
                    cover = torch.arange(cover_rows * width, device=dev, dtype=torch.int32)
                    rows[6:6 + cover_rows] = cover.view(cover_rows, width) % kv_rows
                else:
                    # For FP8 Q, keep kv_rows - 1 out of every earlier query
                    # so replay must scan the trailing mark range to select it.
                    rows[rows == kv_rows - 1] = kv_rows - 2
                    rows[-1].fill_(-1)
                    rows[-1, -1] = kv_rows - 1
            return rows
        ids = make_ids(0)
        if tight:
            # Offset by one int32 keeps stride(0) == width and forces the
            # 4-byte aligned scalar mark_v32_bits fallback.
            base = torch.empty(ids.numel() + 1, device=dev, dtype=torch.int32)
            shifted = base[1:].view_as(ids)
            shifted.copy_(ids)
            ids = shifted
    else:
        ids = torch.randint(kv_rows, (tokens, width + 4), device=dev,
                            dtype=torch.int32)[:, :width]
        ids[:, 5::13] = -1
        ids[0, :-1] = -1
        ids[0, -1] = kv_rows - 1
    lengths = ids.new_full((tokens,), width) if ragged else None
    if tokens > 1:
        ids[1].fill_(2**31 - 1)
    samples = set(range(min(5, tokens))) | {tokens - 1}
    if reuse:
        samples.add(tokens // 2)
    if tail_split:
        split = 78 * max(1, tokens // 78)
        samples.update((split - 1, min(split, tokens - 1), tokens - 1))
    if ragged:
        lengths[2:5] = ids.new_tensor([-1, 65, width + 7])
    kv = torch.randn(kv_rows, 576, device=dev, dtype=torch.bfloat16) * 0.3
    # Quantize the first 512 channels to E4M3 for the stored decode cache while
    # keeping the BF16 RoPE channels intact.
    raw = kv[:, :512].to(torch.float8_e4m3fn)
    scales = torch.ones(4, device=dev)
    if reuse:
        # Mix non-uniform per-group scales (0.75/0.5/2/1) so the stored cache
        # exercises mixed-scale dequant on both the fused kernel and the flat
        # pool. For width 640 the 0.75 group's E4M3 mantissa (low 3 bits) is
        # cleared so dequantizing that non-power-of-two scale stays bit-exact.
        if width == 640:
            scales = torch.tensor([0.75, 0.5, 2., 1.], device=dev)
            raw.view(torch.uint8).reshape(kv_rows, 4, 128)[:, 0].bitwise_and_(0xF8)
        kv[:, 512:] = kv[:, 512:].to(torch.float8_e4m3fn).to(kv.dtype)
    common = dict(enable_q_norm=False, rms_norm_eps=1e-6, token_positions=positions,
                  is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles,
                  n_wv_group=heads // 8, num_per_channels=4096, use_tma_aligned_col_major_sf=False,
                  round_sf=False, use_packed_ue8m0=False,
                  q=permute_q(q) if bf16_q else q_rot, sm_scale=576**-0.5,
                  topk_length=lengths, attn_sink=bias)
    call_flags = {"use_fp8_compute": True} if bf16_q else {}
    if two_phase:
        call_flags["kv_scale"] = 0.5
    storage = torch.empty(pages, page if tight else page + 1, 1, 656,
                          device=dev, dtype=torch.uint8)
    if reuse:
        storage.fill_(0x7f)  # padding rows are never addressed
    cache = storage[:, :page]
    cache[..., :512].copy_(raw.view(torch.uint8).view(pages, page, 1, 512))
    cache[..., 512:528].view(torch.float32).copy_(scales.expand(pages, page, 1, 4))
    cache[..., 528:].copy_(kv[:, 512:].view(torch.uint8).view(pages, page, 1, 128))

    def call():
        return decode(**common, k_cache=cache, indices_in_kvcache=ids, **call_flags)

    take = torch.tensor(sorted(samples), device=dev)

    def verify(result):
        assert result[0].shape == (tokens, heads // 8, 4096)
        assert result[0].dtype == torch.float8_e4m3fn
        assert result[1].shape == (tokens, heads // 8, 1)
        assert result[1].dtype == torch.float32 and result[1].is_contiguous()
        assert torch.isfinite(result[1]).all() and result[1].gt(0).all()
        assert result[2].shape == (tokens, heads)
        take_lengths = lengths[take] if ragged else None
        out, lse = reference(q[take], cache, ids[take], take_lengths, None, None, None,
                             positions[take], angles, False, bias)
        packed = result[0].view(torch.uint8)[take].view(torch.float8_e4m3fn)
        check((packed, result[1][take], result[2][take]), (out, lse), heads, 0.065)
        if reuse:
            flat = unpack_cache(cache).to(torch.float8_e4m3fn).view(kv_rows, 1, 576)
            flat_q = make_q_rot() if bf16_q else q_rot.contiguous()
            # Feed the whole batch to the flat kernel: pre-gathering
            # flat_q[take] can break the E4M3 gather. Sample the outputs
            # after the call.
            plain, plain_lse = flash_mla_sparse_quantized_decode_fwd(
                flat_q, flat, ids.unsqueeze(1).contiguous(),
                576 ** -0.5, attn_sink=bias)
            empty = torch.isinf(lse)
            assert empty.any(), 'expected an all-invalid row to exercise the sink path'
            plain, plain_lse = plain[take].cpu().double(), plain_lse[take].cpu().double()
            rel = (plain - out).norm() / out.norm().clamp_min(1e-12)
            assert rel < 0.065, f'flat relative output L2 {float(rel):.5f}'
            torch.testing.assert_close(plain_lse[~empty] * math.log(2), lse[~empty],
                                       atol=0.10, rtol=0.015)
            assert torch.isneginf(plain_lse[empty]).all() and (plain[empty] == 0).all()
            restored = unpack_output((packed, result[1][take], result[2][take]), heads)
            cross = (restored.cpu().double() - plain).norm() / plain.norm().clamp_min(1e-12)
            assert cross < 0.065, f'fused/flat relative output L2 {float(cross):.5f}'

    first = call()
    verify(first)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = call()
    positions.add_(1).remainder_(len(angles))
    if q_rot is not None:
        q_rot.copy_(make_q_rot())
    if reuse:
        # Replay uses the second half up to the last row; rewrite only that row.
        ids.copy_(make_ids(kv_rows - kv_rows // 2))
        last = storage[pages - 1, page - 1, 0]
        last[:512].bitwise_xor_(128)
        last[512:528].view(torch.float32).mul_(0.5)
        last[528:].view(torch.bfloat16).neg_()
    else:
        ids[0].fill_(-1)
        ids[-1].copy_(torch.arange(width, device=dev) % kv_rows)
    if ragged:
        lengths[0] = 0
        lengths[-1] = width
        lengths[2] = width
    graph.replay()
    verify(replay)
    if reuse:
        assert not torch.equal(first[0].view(torch.uint8), replay[0].view(torch.uint8))
    for actual, expected in zip(replay, call()):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("bf16_q", [False, True])
@torch.inference_mode()
def test_fp8_mega_v32_requantization(bf16_q):
    # One key and one nonzero Q coordinate per head expose the staged E4M3
    # value directly in LSE. Mix power-of-two and arbitrary scales in a row.
    codes = torch.arange(256, dtype=torch.uint8)
    codes = codes[(codes & 127) != 127]
    scales = torch.tensor([2.**-14, 2.**-8, 0.3, 1., 2., 128., 256.])
    codes = codes.repeat_interleave(len(scales))
    tokens, heads = len(codes), 8
    blocks = torch.stack([scales.roll(i) for i in range(4)], dim=1).repeat(tokens // len(scales), 1)
    expected = (codes.view(torch.float8_e4m3fn).float()[:, None] * blocks).clamp(-448, 448)
    expected = expected.to(torch.float8_e4m3fn).float().repeat_interleave(2, dim=1)
    kv = torch.zeros(tokens, 1, 1, 656, device="cuda", dtype=torch.uint8)
    kv[:, 0, 0, :512] = codes[:, None].cuda()
    kv[:, 0, 0, 512:528].view(torch.float32).copy_(blocks.cuda())
    q = torch.zeros(tokens, heads, 576, device="cuda", dtype=torch.bfloat16)
    for h in range(heads):
        q[:, h, (h // 2) * 128 + (h % 2) * 127] = 1
    angles = torch.zeros(1, 64, device="cuda")
    angles[:, :32] = 1
    _, _, lse = decode(
        enable_q_norm=False, rms_norm_eps=1e-6, is_rope_neox_style=False,
        token_positions=torch.zeros(tokens, device="cuda", dtype=torch.int32),
        rope_dim=64, cos_sin_cache=angles, n_wv_group=1, num_per_channels=4096,
        use_tma_aligned_col_major_sf=False, round_sf=False, use_packed_ue8m0=False,
        q=permute_q(q) if bf16_q else q.to(torch.float8_e4m3fn), k_cache=kv, sm_scale=1.,
        indices_in_kvcache=torch.arange(tokens, device="cuda", dtype=torch.int32)[:, None],
        **({"use_fp8_compute": True} if bf16_q else {}),
    )
    torch.testing.assert_close(lse.cpu(), expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("bf16_q", [False, True])
@pytest.mark.parametrize('heads,tokens,topk', [(8, 1, 1), (64, 1024, 640)])
@torch.inference_mode()
def test_fp8_mega_v32_large_single_key_logit(heads, tokens, topk, bf16_q):
    device = "cuda"
    kv = torch.empty(1, 1, 1, 656, device=device, dtype=torch.uint8)
    kv[..., :512].fill_(0x7e)  # +448 in E4M3.
    kv[..., 512:528].view(torch.float32).fill_(1)
    kv[..., 528:].view(torch.bfloat16).fill_(448)
    q = torch.full((tokens, heads, 576), 448, device=device, dtype=torch.bfloat16)
    angles = torch.zeros(1, 64, device=device)
    angles[:, :32] = 1
    sole_index = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    sole_index[:, 0] = 0
    out = decode(
        enable_q_norm=False, rms_norm_eps=1e-6,
        token_positions=torch.zeros(tokens, device=device, dtype=torch.int32),
        is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles, n_wv_group=heads // 8,
        num_per_channels=4096, use_tma_aligned_col_major_sf=False, round_sf=False,
        use_packed_ue8m0=False, q=permute_q(q) if bf16_q else q.to(torch.float8_e4m3fn),
        k_cache=kv, indices_in_kvcache=sole_index,
        sm_scale=576 ** -0.5, **({"use_fp8_compute": True} if bf16_q else {}),
    )
    # With one key, the numerator and denominator must use a matching weight.
    values = unpack_output(out, heads)
    torch.testing.assert_close(values, torch.full_like(values, 448), atol=0.01, rtol=0)


@pytest.mark.parametrize('tokens', [4, 16, 17, 64])
@torch.inference_mode()
def test_channelwise_sparse_lane_mapping(tokens):
    q, q_view, args, oracle = make_case(tokens=tokens, heads=64, norm=False, q_scale=1., kv_scale=.3)
    # With a single valid key the LSE equals one dot product. Make Q exactly
    # representable in E4M3 so the BF16-input oracle tests the lane mapping.
    q.copy_(q.to(torch.float8_e4m3fn).to(q.dtype))
    q[..., 448:].zero_()
    q_view.copy_(permute_q(q))
    args.update(num_per_channels=4096, use_tma_aligned_col_major_sf=False,
                round_sf=False, use_packed_ue8m0=False)
    # A padded main pool dispatches to the generic strided fallback.
    main = args['k_cache']
    padded = main.new_empty((main.shape[0], main.shape[1] + 1, 1, 512))[:, :-1]
    padded.copy_(main)
    generic = dict(args, k_cache=padded)
    rows = torch.arange(tokens, device=main.device)
    for phase in (0, 1):
        for which, (key, size, length_key) in enumerate((
                ('indices_in_kvcache', 1024, 'topk_length'),
                ('extra_indices_in_kvcache', 2048, 'extra_topk_length'))):
            ids = args[key]
            ids.fill_(-1)
            args[length_key].fill_(ids.shape[1])
            chosen = rows[(rows + phase) % 2 == which]
            ids[chosen, (chosen * 17 + phase) % ids.shape[1]] = ((chosen * 31 + 1) % size).int()
        actual = decode(**args, use_fp8_compute=True)
        fallback = decode(**generic, use_fp8_compute=True)
        for x, y in zip(actual, fallback):
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        check(actual, oracle(), 64)


@pytest.mark.parametrize('window', [255, 257])
@torch.inference_mode()
def test_channelwise_kv_stage_reuse(window):
    q, q_view, args, _ = make_case(tokens=17, window=window, sparse=512, norm=False,
                                   q_scale=1., kv_scale=.3)
    args.update(num_per_channels=4096, use_tma_aligned_col_major_sf=False,
                round_sf=False, use_packed_ue8m0=False)
    main = args['k_cache']
    padded = main.new_empty((main.shape[0], main.shape[1] + 1, 1, 512))[:, :-1]
    padded.copy_(main)
    fallback_args = dict(args, k_cache=padded)
    lengths = torch.tensor([0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255,
                            256, 257, 383, 448, 512], device=q.device, dtype=torch.int32)
    decode(**args, use_fp8_compute=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = decode(**args, use_fp8_compute=True)
    for shift in (0, 3, 9):
        # Exercise one, two and multiple trips around the KV ring in one grid.
        args['topk_length'].copy_(lengths.roll(shift))
        args['extra_topk_length'].copy_(lengths.roll(-shift))
        q_view.copy_(permute_q(q.roll(shift, dims=0)))
        graph.replay()
        expected = decode(**fallback_args, use_fp8_compute=True)
        for x, y in zip(actual, expected):
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


@pytest.mark.parametrize('heads,norm,window,sparse,sink,ragged', [
    (64, True, 256, 512, True, True),
    (64, False, 128, 512, False, True),
    (128, True, 65, 73, True, True),
    (128, False, 31, 0, False, True),
    (64, True, 256, 512, False, False),
])
@torch.inference_mode()
def test_fp8_mega(heads, norm, window, sparse, sink, ragged):
    q, q_view, args, oracle = make_case(heads=heads, window=window, sparse=sparse,
                                       norm=norm, sink=sink, ragged=ragged)
    check(decode(**bf16_args(args)), oracle(), heads, tolerance=0.045)
    check(decode(**args, use_fp8_compute=True), oracle(), heads)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = decode(**args, use_fp8_compute=True)
    graph.replay()
    torch.cuda.synchronize()
    check(result, oracle(), heads)
    q.normal_(0., 0.7)
    q_view.copy_(permute_q(q))
    args['token_positions'].add_(1)
    if ragged:
        args['topk_length'][0] = window
        if sparse:
            args['extra_topk_length'][1] = sparse
    args['indices_in_kvcache'][-1].fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    check(result, oracle(), heads)


def test_fp8_mega_reject_packed_kv():
    _, _, args, _ = make_case()
    args['extra_k_cache'] = torch.zeros(32, 64, 1, 288, device='cuda', dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match='512 elements'):
        decode(**args, use_fp8_compute=True)


def _v32_native_fp8_args(tokens=5, topk=128, bf16=False):
    dev = "cuda"
    heads = 8
    q = torch.zeros(tokens, heads, 576, device=dev, dtype=torch.bfloat16)
    q[..., 0] = 1.
    angles = torch.zeros(1, 64, device=dev)
    angles[:, :32] = 1.
    cache = torch.zeros(1, topk, 1, 656, device=dev, dtype=torch.uint8)
    cache[..., :512].view(torch.float8_e4m3fn).fill_(0.5)
    cache[..., 512:528].view(torch.float32).fill_(1.)
    args = dict(
        enable_q_norm=False, rms_norm_eps=1e-6,
        token_positions=torch.zeros(tokens, device=dev, dtype=torch.int32),
        is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles, n_wv_group=1,
        num_per_channels=4096, use_tma_aligned_col_major_sf=False, round_sf=False,
        use_packed_ue8m0=False,
        q=permute_q(q) if bf16 else q.to(torch.float8_e4m3fn), k_cache=cache,
        indices_in_kvcache=torch.zeros(tokens, topk, device=dev, dtype=torch.int32),
        sm_scale=576 ** -0.5, attn_sink=torch.zeros(heads, device=dev),
    )
    if bf16:
        args["use_fp8_compute"] = True
    return args


@pytest.mark.parametrize("bf16_q", [False, True])
@torch.inference_mode()
def test_v32_native_fp8_h8_fixture_is_legal(bf16_q):
    out, sf, lse = decode(**_v32_native_fp8_args(bf16=bf16_q))
    assert out.shape == (5, 1, 4096) and out.dtype == torch.float8_e4m3fn
    assert sf.shape == (5, 1, 1) and sf.dtype == torch.float32
    assert torch.isfinite(sf).all() and sf.gt(0).all()
    assert lse.shape == (5, 8) and lse.dtype == torch.float32


@pytest.mark.parametrize("bf16_q", [False, True])
@pytest.mark.parametrize("case,match", [
    ("row_bytes", "656-byte KV rows"),
    ("kv_dtype", "must contain FP8 E4M3 data"),
    ("unaligned", "must not overlap and must be 16-byte aligned"),
    ("q_norm", "Q norm disabled"),
    ("h128", "8 or 64 heads"),
    ("extra_kv", "does not support extra KV"),
    ("sparse_rows", "does not support sparse row snapshots"),
    ("topk2177", "at most 2176 padded sparse entries"),
])
@torch.inference_mode()
def test_v32_native_fp8_rejects(case, match, bf16_q):
    from flash_mla.fused_norm_rope_attn_rope_cast import NativeFP8SparseRows

    args = _v32_native_fp8_args(bf16=bf16_q)
    tokens = args["indices_in_kvcache"].size(0)
    extra = {}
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
        q = torch.zeros(tokens, 128, 576, device="cuda", dtype=torch.bfloat16)
        args["q"] = permute_q(q) if bf16_q else q.to(torch.float8_e4m3fn)
        args["n_wv_group"] = 16
        args["attn_sink"] = torch.zeros(128, device="cuda")
    elif case == "extra_kv":
        args["extra_k_cache"] = torch.zeros(1, 128, 1, 656, device="cuda", dtype=torch.uint8)
        args["extra_indices_in_kvcache"] = torch.zeros(tokens, 128, device="cuda", dtype=torch.int32)
        args["extra_topk_length"] = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    elif case == "sparse_rows":
        extra["sparse_rows"] = NativeFP8SparseRows()
    elif case == "topk2177":
        args["indices_in_kvcache"] = torch.zeros(tokens, 2177, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match=match):
        decode(**args, **extra)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.uint8])
@torch.inference_mode()
def test_v32_native_fp8_q_bf16_required_reject(dtype):
    args = _v32_native_fp8_args(bf16=False)
    q = args["q"] if dtype == torch.float8_e4m3fn else args["q"].view(torch.uint8)
    with pytest.raises(RuntimeError, match="q must have dtype torch::kBFloat16"):
        decode(**(args | {"q": q}), use_fp8_compute=False)
    tokens, heads = q.shape[:2]
    d512 = torch.empty(tokens, heads, 512, device="cuda", dtype=dtype)
    for flags in ({}, {"use_fp8_compute": True}):
        with pytest.raises(RuntimeError, match="q must have dtype torch::kBFloat16"):
            decode(**(args | {"q": d512}), **flags)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float8_e5m2, torch.int8])
@torch.inference_mode()
def test_v32_native_fp8_q_unsupported_dtype_reject(dtype):
    args = _v32_native_fp8_args(bf16=False)
    tokens, heads = args["q"].shape[:2]
    q = torch.empty(tokens, heads, 576, device="cuda", dtype=dtype)
    with pytest.raises(RuntimeError, match="V3.2 native FP8 decode Q must be"):
        decode(**(args | {"q": q}), use_fp8_compute=True)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.uint8])
@pytest.mark.parametrize("offset,pad,match", [
    (1, 0, "16-byte aligned"),
    (0, 8, "16-byte aligned"),
    (0, -16, "non-overlapping"),
])
@torch.inference_mode()
def test_v32_native_fp8_q_layout_reject(dtype, offset, pad, match):
    args = _v32_native_fp8_args(bf16=False)
    tokens, heads = args["q"].shape[:2]
    stride = heads * 576 + pad
    storage = torch.empty(offset + (tokens - 1) * stride + heads * 576,
                          device="cuda", dtype=torch.uint8)
    q = storage.as_strided((tokens, heads, 576), (stride, 576, 1), offset).view(dtype)
    with pytest.raises(RuntimeError, match=match):
        decode(**(args | {"q": q}))


@pytest.mark.parametrize('q_scale,kv_scale', [(1., 1.), (0.75, 0.3)])
@pytest.mark.parametrize('heads,norm', [(64, True), (64, False), (128, False)])
@torch.inference_mode()
def test_fp8_mega_scalar_scales(q_scale, kv_scale, heads, norm):
    _, _, args, oracle = make_case(q_scale=q_scale, kv_scale=kv_scale, heads=heads, norm=norm)
    check(decode(**args, use_fp8_compute=True), oracle(), heads)


@pytest.mark.parametrize('pad_main,pad_extra', [(True, False), (False, True), (True, True)])
@torch.inference_mode()
def test_fp8_mega_padded_pages(pad_main, pad_extra):
    _, _, args, oracle = make_case(norm=False, q_scale=1., kv_scale=1.)
    for name, padded in [('k_cache', pad_main), ('extra_k_cache', pad_extra)]:
        if padded:
            cache = args[name]
            pages, page_size = cache.shape[:2]
            storage = torch.empty(pages, page_size + 1, 1, 512, device='cuda', dtype=cache.dtype)
            storage.view(torch.uint8).fill_(127)
            view = storage[:, :page_size]
            view.copy_(cache)
            args[name] = view
    check(decode(**args, use_fp8_compute=True), oracle(), 64)


@pytest.mark.parametrize('heads', [64, 128])
@torch.inference_mode()
def test_fp8_mega_large_batch_graph_replay(heads):
    q, q_view, args, oracle = make_case(tokens=96, heads=heads, window=65, sparse=73,
                                       norm=False, q_scale=1., kv_scale=1.)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = decode(**args, use_fp8_compute=True)
    graph.replay()
    torch.cuda.synchronize()
    check(result, oracle(), heads)
    q.normal_(0., 0.7)
    q_view.copy_(permute_q(q))
    args['topk_length'].fill_(0)
    args['extra_topk_length'].fill_(0)
    graph.replay()
    torch.cuda.synchronize()
    check(result, oracle(), heads)


@pytest.mark.parametrize('offset,row_padding', [(1, 0), (0, 1), (1, 1)])
@torch.inference_mode()
def test_fp8_mega_unaligned_q(offset, row_padding):
    _, _, args, oracle = make_case(norm=False, q_scale=1., kv_scale=1.)
    q = args['q']
    tokens, heads, dim = q.shape
    stride = heads * dim + row_padding
    storage = torch.empty(offset + tokens * stride, device=q.device, dtype=q.dtype)
    view = storage[offset:].as_strided(q.shape, (stride, dim, 1))
    view.copy_(q)
    args['q'] = view
    check(decode(**args, use_fp8_compute=True), oracle(), heads)


@pytest.mark.parametrize('q_scale,kv_scale', [(0., 1.), (1., -1.), (float('nan'), 1.), (1., 1e300)])
def test_fp8_mega_reject_scale(q_scale, kv_scale):
    _, _, args, _ = make_case()
    args.update(q_scale=q_scale, kv_scale=kv_scale)
    with pytest.raises(RuntimeError, match='scales must be'):
        decode(**args, use_fp8_compute=True)


@pytest.mark.parametrize('heads,tokens,norm,q_scale,kv_scale', [
    (64, 16, False, 1., 1.),
    (64, 17, False, 1., 1.),
    (64, 16, True, 1., 1.),
    (64, 16, False, 0.75, 0.3),
    (64, 16, False, 1., 0.3),
    (128, 16, False, 1., 1.),
    (128, 17, False, 1., 1.),
])
@torch.inference_mode()
def test_fp8_mega_small_grid_boundary(heads, tokens, norm, q_scale, kv_scale):
    q, q_view, args, oracle = make_case(tokens=tokens, heads=heads, norm=norm,
                                       q_scale=q_scale, kv_scale=kv_scale)
    check(decode(**args, use_fp8_compute=True), oracle(), heads)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = decode(**args, use_fp8_compute=True)
    graph.replay()
    torch.cuda.synchronize()
    check(result, oracle(), heads)
    q.normal_(0., 0.7)
    q_view.copy_(permute_q(q))
    args['topk_length'].fill_(0)
    args['extra_topk_length'].fill_(0)
    graph.replay()
    torch.cuda.synchronize()
    check(result, oracle(), heads)


@pytest.mark.parametrize("window,sparse", [(65, 73), (128, 512), (255, 512)])
@torch.inference_mode()
def test_native_fp8_sparse_rows_graph(window, sparse):
    from flash_mla.fused_norm_rope_attn_rope_cast import NativeFP8SparseRows, native_fp8_capture_id

    _, _, args, _ = make_case(tokens=17, window=window, sparse=sparse, norm=False,
                              q_scale=1., kv_scale=1.)
    args.update(num_per_channels=4096, use_tma_aligned_col_major_sf=False,
                round_sf=False, use_packed_ue8m0=False, use_fp8_compute=True)
    later = dict(args, q=args["q"].neg(), k_cache=args["k_cache"].view(torch.uint8).flip((0,)).view(args["k_cache"].dtype))
    assert native_fp8_capture_id(args["q"]) == 0
    graphs, captures = [], []
    for _ in range(2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captures.append(native_fp8_capture_id(args["q"]))
            rows = NativeFP8SparseRows()
            first = decode(**args, sparse_rows=rows)
            following = decode(**later, sparse_rows=rows)
        graphs.append((graph, first, following))
    assert captures[0] and captures[1] and captures[0] != captures[1]

    for changed in (False, True):
        if changed:
            args["topk_length"][::2] = 0
            args["extra_topk_length"][1::2] = 1
            args["indices_in_kvcache"][:, ::5] = 2**31 - 1
            args["extra_indices_in_kvcache"][:, 1::7] = -2
        for graph, first, following in graphs:
            graph.replay()
            for actual, expected in zip((first, following), (decode(**args), decode(**later))):
                for x, y in zip(actual, expected):
                    assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@torch.inference_mode()
def test_native_fp8_sparse_rows_invalid_descriptor():
    from flash_mla.fused_norm_rope_attn_rope_cast import NativeFP8SparseRows

    _, _, args, _ = make_case(tokens=17, window=128, sparse=512, norm=False,
                              q_scale=1., kv_scale=1.)
    args.update(num_per_channels=4096, use_tma_aligned_col_major_sf=False,
                round_sf=False, use_packed_ue8m0=False, use_fp8_compute=True)
    rows = NativeFP8SparseRows()
    decode(**args, sparse_rows=rows)
    rows.tensor.fill_(2**31 - 1)
    data, _, _ = decode(**args, sparse_rows=rows)
    assert not data.view(torch.uint8).bitwise_and(127).any()
    rows.tensor = rows.tensor[:, :-1]
    with pytest.raises(RuntimeError, match="Invalid sparse row snapshot"):
        decode(**args, sparse_rows=rows)


@torch.inference_mode()
def test_native_fp8_sparse_rows_cross_stream():
    from flash_mla.fused_norm_rope_attn_rope_cast import NativeFP8SparseRows

    _, _, args, _ = make_case(tokens=17, window=128, sparse=512, norm=False,
                              q_scale=1., kv_scale=1.)
    args.update(num_per_channels=4096, use_tma_aligned_col_major_sf=False,
                round_sf=False, use_packed_ue8m0=False, use_fp8_compute=True)
    expected = decode(**args)
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    a.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(a):
        rows = NativeFP8SparseRows()
        decode(**args, sparse_rows=rows)
    b.wait_stream(a)
    with torch.cuda.stream(b):
        actual = decode(**args, sparse_rows=rows)
    del rows
    torch.cuda.current_stream().wait_stream(b)
    for x, y in zip(actual, expected):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@pytest.mark.parametrize("window,sparse,stride_extra,tokens", [
    (128, 0, 0, 19), (128, 512, 16, 19), (191, 65, 0, 19), (128, 0, 16, 256),
])
@torch.inference_mode()
def test_native_fp8_rotated_query_replay(window, sparse, stride_extra, tokens):
    from flash_mla.fused_norm_rope_attn_rope_cast import NativeFP8SparseRows

    q, projected, args, _ = make_case(tokens=tokens, window=window, sparse=sparse, norm=False, q_scale=1.)
    args.update(use_fp8_compute=True, num_per_channels=4096, round_sf=False,
                use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False)
    tokens = q.size(0)
    # Exact quarter turns exercise both RoPE directions without device-specific
    # transcendental or fused multiply-add differences at rounding boundaries.
    angles = args["cos_sin_cache"]
    angles[::2, :32], angles[::2, 32:] = 0., 1.
    angles[1::2, :32], angles[1::2, 32:] = -1., 0.
    row = torch.empty((tokens, 32768 + stride_extra), dtype=torch.float8_e4m3fn, device=q.device)
    packed = row[:, :32768].view(tokens, 32, 64, 16)

    def pack():
        rotated = rope(q.float(), args["token_positions"], angles).to(torch.bfloat16)
        packed.copy_(permute_q(rotated).view_as(packed).to(packed.dtype))

    pack()
    packed_args = dict(args, q=packed)
    # Warm before capture, then replay both descriptor paths with new inputs.
    decode(**packed_args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ordinary = decode(**packed_args)
        rows = NativeFP8SparseRows()
        first = decode(**packed_args, sparse_rows=rows)
        second = decode(**packed_args, sparse_rows=rows)
    for changed in (False, True):
        if changed:
            q.normal_()
            projected.copy_(permute_q(q))
            args["token_positions"].add_(1).remainder_(angles.shape[0])
            args["topk_length"][::2] = 1
            pack()
        graph.replay()
        expected = decode(**args)
        outputs = (ordinary, first, second)
        if (window, sparse, tokens) == (128, 0, 256):
            # Standalone SWA may use FP16 PV and a shared exponent for both tiles.
            fp32_pv = (unpack_output(expected, 64).cpu().double(), expected[2].cpu().double())
            check(ordinary, fp32_pv, 64, tolerance=0.025)
            outputs = (first, second)
        for output in outputs:
            for x, y in zip(output, expected):
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@torch.inference_mode()
def test_native_fp8_verify_early_gather():
    from flash_mla.fused_norm_rope_attn_rope_cast import NativeFP8SparseRows

    _, _, args, _ = make_case(tokens=1024, window=128, sparse=512, norm=False, q_scale=1.)
    packed = args["q"].view(1024, 32, 64, 16).to(torch.float8_e4m3fn)
    args.update(q=packed, use_fp8_compute=True, num_per_channels=4096, round_sf=False,
                use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows = NativeFP8SparseRows()
        actual = decode(**args, sparse_rows=rows)
        repeated = decode(**args, sparse_rows=rows)
    lengths, extra = args["topk_length"], args["extra_topk_length"]
    main_cases = lengths.new_tensor([0, 0, 0, 1, 64, 65, 128, 128])
    extra_cases = extra.new_tensor([0, 1, 129, 0, 64, 1, 0, 512])
    for step in (0, 1):
        lengths.copy_(main_cases.roll(step).repeat(128))
        extra.copy_(extra_cases.roll(-step).repeat(128))
        args["indices_in_kvcache"][:, 1::9] = -1
        args["extra_indices_in_kvcache"][:, 3::11] = 2**31 - 1
        graph.replay()
        expected = decode(**args)
        legacy = NativeFP8SparseRows()
        legacy.tensor = rows.tensor.clone()
        # Legacy descriptors contain only the two active tile counts.
        legacy.tensor[:, -1].bitwise_and_(0xffff)
        from_legacy = decode(**args, sparse_rows=legacy)
        for result in (actual, repeated, from_legacy):
            for x, y in zip(result, expected):
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))

    # A caller can replace IDs without changing the snapshot's full-tile flags.
    # Bounds checks for both the early global gather and later shared gathers
    # must zero the reads from both pools.
    stale = NativeFP8SparseRows()
    decode(**args, sparse_rows=stale)
    stale.tensor[:, :640].fill_(2**31 - 1)
    data, _, _ = decode(**args, sparse_rows=stale)
    assert not data.view(torch.uint8).bitwise_and(127).any()


@torch.inference_mode()
def test_native_fp8_rotated_query_contract():
    _, _, args, _ = make_case(tokens=17, norm=False, q_scale=1.)
    args.update(use_fp8_compute=True, num_per_channels=4096, round_sf=False,
                use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False)
    packed = torch.empty((17, 32, 64, 16), device="cuda", dtype=torch.float8_e4m3fn)
    for unsupported in (dict(q=packed, enable_q_norm=True), dict(q=packed, q_scale=.5),
                        dict(q=packed.transpose(1, 2)), dict(q=packed.view(17, 64, 512)),
                        dict(q=packed.to(torch.bfloat16))):
        with pytest.raises(RuntimeError):
            decode(**(args | unsupported))


@torch.inference_mode()
def test_native_fp8_late_probability_peak():
    from flash_mla.fused_norm_rope_attn_rope_cast import NativeFP8SparseRows

    q, _, args, _ = make_case(tokens=1024, window=128, sparse=512, norm=False,
                              ragged=False, q_scale=1., kv_scale=1.)
    q.zero_()
    q[..., 0] = 1.
    angles = args["cos_sin_cache"]
    angles[:, :32], angles[:, 32:] = 1., 0.
    packed = permute_q(q).view(1024, 32, 64, 16).to(torch.float8_e4m3fn)
    args.update(q=packed, use_fp8_compute=True, num_per_channels=4096,
                round_sf=False, use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False)
    main, extra = args["k_cache"], args["extra_k_cache"]
    main.zero_()
    extra.zero_()
    keys = extra.view(-1, 512)
    keys[1, 0], keys[1, 19] = 224., -64.
    args["indices_in_kvcache"].zero_()
    ids = args["extra_indices_in_kvcache"]
    args["topk_length"] = ids.new_full((1024,), 128)
    args["extra_topk_length"] = ids.new_full((1024,), 512)
    ids.zero_()
    ids[:, -1] = 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = decode(**args, sparse_rows=NativeFP8SparseRows())

    for position in (511, 67):
        ids.zero_()
        ids[:, position] = 1
        args["topk_length"][0] = 0
        args["extra_topk_length"][:3] = ids.new_tensor([0, position, position + 1])
        graph.replay()
        expected = reference(q[:4], main, args["indices_in_kvcache"][:4],
                             args["topk_length"][:4], extra, ids[:4],
                             args["extra_topk_length"][:4], args["token_positions"][:4],
                             angles, False, args["attn_sink"])
        check(tuple(x[:4] for x in result), expected, 64)


@pytest.mark.parametrize("bf16_q", [False, True])
@pytest.mark.parametrize("heads,tokens,topk",
                         [(64, 128, 640), (8, 80, 128), (64, 128, 128), (64, 128, 704)])
@torch.inference_mode()
def test_native_fp8_fused_and_flat_decode_match(heads, tokens, topk, bf16_q):
    # One E4M3 key set feeds both native FP8 decode interfaces: the fused V3.2
    # 656-byte legacy cache and the flat [rows, 1, 576] pool. Q is already an
    # E4M3-exact projection, so cos=1/sin=0 leaves the on-chip BF16 Q RoPE and
    # the natural FP8 Q unchanged.
    from flash_mla.flash_mla_interface import flash_mla_sparse_quantized_decode_fwd

    dev, rows, page = "cuda", 1024, 64
    ch = torch.arange(576, device=dev)
    q = (((torch.arange(tokens, device=dev)[:, None, None] * 7
           + torch.arange(heads, device=dev)[None, :, None] * 5 + ch * 3) % 11 - 5) * 0.25)
    q_fp8 = q.to(torch.float8_e4m3fn)
    q = q_fp8.to(torch.bfloat16)
    kv = (((torch.arange(rows, device=dev)[:, None] * (ch % 5 + 1) + ch * 3) % 7 - 3) * 0.25)
    kv = kv.to(torch.float8_e4m3fn)
    nope, rope = kv[:, :512].contiguous(), kv[:, 512:].contiguous()
    pages = rows // page
    cache = torch.empty(pages, page, 1, 656, device=dev, dtype=torch.uint8)
    cache[..., :512].copy_(nope.view(torch.uint8).reshape(pages, page, 1, 512))
    cache[..., 512:528].view(torch.float32).fill_(1.)
    cache[..., 528:].copy_(rope.to(torch.bfloat16).view(torch.uint8).reshape(pages, page, 1, 128))
    flat = kv.view(rows, 1, 576)

    torch.manual_seed(2077)
    ids = torch.randint(rows, (tokens, topk), device=dev, dtype=torch.int32)
    ids[:, ::13], ids[:, 5::17], ids[:, 7::23] = -1, 2**31 - 1, rows
    ids[4].fill_(-1)
    ids[5, 0] = 7
    lengths = ids.new_full((tokens,), topk)
    lengths[:6] = ids.new_tensor([0, -1, topk // 2, topk + 7, topk, 1])
    sink = torch.linspace(-0.5, 0.5, heads, device=dev)
    positions = torch.zeros(tokens, device=dev, dtype=torch.int32)
    angles = torch.zeros(1, 64, device=dev)
    angles[:, :32] = 1.
    sm_scale = 576 ** -0.5

    fused = decode(
        enable_q_norm=False, rms_norm_eps=1e-6, token_positions=positions,
        is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles, n_wv_group=heads // 8,
        num_per_channels=4096, use_tma_aligned_col_major_sf=False, round_sf=False,
        use_packed_ue8m0=False, q=permute_q(q) if bf16_q else q_fp8,
        k_cache=cache, indices_in_kvcache=ids, sm_scale=sm_scale, attn_sink=sink,
        topk_length=lengths, **({"use_fp8_compute": True} if bf16_q else {}))
    plain, plain_lse = flash_mla_sparse_quantized_decode_fwd(
        q if bf16_q else q_fp8, flat, ids.unsqueeze(1).contiguous(),
        sm_scale, attn_sink=sink, topk_length=lengths)
    assert fused[0].dtype == torch.float8_e4m3fn and fused[0].shape == (tokens, heads // 8, 4096)
    assert fused[1].dtype == torch.float32 and fused[1].shape == (tokens, heads // 8, 1)
    assert plain.dtype == torch.bfloat16 and plain.shape == (tokens, heads, 512)
    assert plain_lse.dtype == torch.float32 and plain_lse.shape == (tokens, heads)

    take = torch.tensor(sorted({0, 1, 2, 3, 4, 5, tokens // 2, tokens - 1}), device=dev)
    expected = reference(q[take], cache, ids[take], lengths[take], None, None, None,
                         positions[take], angles, False, sink)
    empty = torch.isinf(expected[1])
    assert empty.any() and not empty.all()
    packed = fused[0].view(torch.uint8)[take].view(torch.float8_e4m3fn)
    check((packed, fused[1][take], fused[2][take]), expected, heads)
    assert torch.isposinf(fused[2][take].cpu()[empty]).all()
    out = plain[take].cpu().double()
    lse = plain_lse[take].cpu().double()
    assert torch.isfinite(out).all()
    rel = (out - expected[0]).norm() / expected[0].norm().clamp_min(1e-12)
    assert rel < 0.065, f"flat decode relative output L2 {float(rel):.5f}"
    torch.testing.assert_close(lse[~empty] * math.log(2), expected[1][~empty], atol=0.10, rtol=0.015)
    assert torch.isneginf(lse[empty]).all() and (out[empty] == 0).all()
