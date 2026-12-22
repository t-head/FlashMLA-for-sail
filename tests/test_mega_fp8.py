"""Native FP8 Mega decode: scalar scales, projection layout, masks and replay."""
import math

import pytest
import torch

from flash_mla.fused_norm_rope_attn_rope_cast import decode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="PPU1.5 native FP8 requires sm89 compatibility",
)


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
    cache = cache.view(-1, 528)
    raw = cache[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(-1, 16, 32)
    scale = (cache[:, 512:].int() << 23).view(torch.float32)
    return (raw * scale[..., None]).view(-1, 512)


def permute_q(q):
    t, h, _ = q.shape
    return q.reshape(t, h, 32, 16).transpose(1, 2).contiguous().reshape_as(q)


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
    tail = x[..., 448:].reshape(*x.shape[:-1], 32, 2)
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
    scores = torch.bmm(qr, kv.transpose(1, 2)) / math.sqrt(512)
    scores.masked_fill_(~valid[:, None, :], -torch.inf)
    lse = scores.logsumexp(-1)
    denom = lse if sink is None else torch.logaddexp(lse, sink.cpu().double()[None, :])
    weights = torch.exp(scores - denom[..., None]).nan_to_num()
    out = rope(torch.bmm(weights, kv), positions, angles, inverse=True)
    return out, lse.masked_fill(torch.isneginf(lse), torch.inf)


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
@pytest.mark.parametrize("tokens,sparse", [(256, 512), (256, 0), (512, 512)])
def test_native_fp8_verify_pv_default(monkeypatch, tokens, sparse):
    from flash_mla.fused_norm_rope_attn_rope_cast import NativeFP8SparseRows

    _, projected, args, _ = make_case(
        tokens=tokens, window=128, sparse=sparse, norm=False, ragged=False, q_scale=1.
    )
    packed = projected.contiguous().view(tokens, 32, 64, 16).to(torch.float8_e4m3fn)
    args.update(q=packed, use_fp8_compute=True, num_per_channels=4096, round_sf=False,
                use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False)
    args["topk_length"] = torch.full((tokens,), 128, dtype=torch.int32, device=packed.device)
    prefer_fp32 = (tokens == 256 and sparse == 512
                   and torch.cuda.get_device_properties(packed.device).multi_processor_count == 39)

    def capture(setting):
        if setting is None:
            monkeypatch.delenv("FLASHMLA_NATIVE_FP8_HALF_PV", raising=False)
        else:
            monkeypatch.setenv("FLASHMLA_NATIVE_FP8_HALF_PV", setting)
        decode(**args, sparse_rows=NativeFP8SparseRows() if sparse else None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = decode(**args, sparse_rows=NativeFP8SparseRows() if sparse else None)
        return graph, result

    arms = [capture(setting) for setting in (None, "0", "all", "1")]

    def bitwise(a, b):
        return all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a, b))

    for changed in (False, True):
        if changed:
            args["topk_length"][::2] = 73
        for graph, _ in arms:
            graph.replay()
        default, fp32, half, mixed = [out for _, out in arms]
        assert bitwise(default, fp32 if prefer_fp32 else half)
        assert bitwise(mixed, half if sparse else fp32)
        if prefer_fp32:
            assert not bitwise(half, fp32)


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
