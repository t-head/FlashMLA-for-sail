"""SM80 DSV3.2 decode: independent KV readers and BF16/channel4096 outputs."""
from pathlib import Path

import pytest
import torch
from sm80_dsv32_fused_decode_utils import make_case, fused, ordinary, oracle, wv_to_out
from sm80_dsv32_fused_decode_utils import out_to_wv, quantize_reference, set_single_value_case


@pytest.fixture(scope='module', autouse=True)
def sm80_device():
    if not torch.cuda.is_available():
        pytest.skip('PPU SM80 required')
    name = torch.cuda.get_device_name().lower()
    if torch.cuda.get_device_capability() != (8, 0) or not any(tag in name for tag in ('ppu', 'zw')):
        pytest.skip("PPU SM80 required")


@pytest.fixture(params=[torch.int8, torch.float8_e4m3fn], ids=['int8', 'fp8'])
def kv_dtype(request):
    return request.param


@pytest.mark.parametrize('num_per_channels', [0, -4096, 4096], ids=['bf16', 'int8', 'fp8'])
@pytest.mark.parametrize('h', [8, 64])
@pytest.mark.parametrize('t', [1, 4, 8, 16, 19, 20, 21, 32, 64, 128, 256])
@pytest.mark.parametrize('k', [640, 2048])
def test_dsv32_decode_quantized_kv_output_reference(h, t, k, kv_dtype, num_per_channels, record_property):
    case = make_case(t=t, h=h, k=k, kv_dtype=kv_dtype)
    if num_per_channels == 0:
        _check_bf16_reference(case, t, h, record_property)
    else:
        _check_quantized_reference(case, num_per_channels, record_property=record_property)


@pytest.mark.parametrize('line,expected_kv,expected_t', [(502, 'fp8', 2), (624, 'fp8', 2), (996, 'int8', 1)])
def test_dsv32_decode_quantized_kv_bf16_output_caselist(line, expected_kv, expected_t, monkeypatch):
    import flash_mla
    from sm80_dsv32_fused_decode_utils import apply_rope, out_to_wv

    bench = Path(__file__).resolve().parents[1] / 'benchmark'
    monkeypatch.syspath_prepend(str(bench))
    from bench_sm80_dsv32_decode_t_sweep import make_list_case, plan_caselist

    row, = plan_caselist(bench / 'dsa_decode.list', lines=[line])['cases']
    assert row['config']['kv_dtype'] == expected_kv
    case, _ = make_list_case(row['config'])
    assert case.q.shape[0] == expected_t
    output = _check_bf16_reference(case, t=expected_t, h=64)
    rotated = apply_rope(case.q, case.positions, case.rope)
    baseline, _ = ordinary(case, flash_mla.get_mla_metadata()[0], rotated)
    torch.testing.assert_close(output, out_to_wv(baseline[:, 0]), atol=.02, rtol=.02)


def _check_bf16_reference(case, t, h, record_property=None):
    import flash_mla
    out, sf, lse = fused(case)
    assert sf is None and out.dtype == torch.bfloat16
    assert out.shape == (t, h // 8, 4096) and lse.shape == (t, h)
    expected, expected_lse = oracle(case)
    torch.testing.assert_close(wv_to_out(out).float(), expected, atol=.02, rtol=.02)
    torch.testing.assert_close(lse, expected_lse, atol=.02, rtol=.02)
    if record_property is not None:
        record_property('bf16_attention_maxabs', (wv_to_out(out).float() - expected).abs().max().item())
        if case.original is not None:
            original, _ = oracle(case, original=True)
            record_property('kv_input_maxabs', (case.original.float() - case.kv.float()).abs().max().item())
            record_property('kv_attention_loss_maxabs', (original - expected).abs().max().item())
    metadata, _ = flash_mla.get_mla_metadata()
    baseline, base_lse = ordinary(case, metadata)
    torch.testing.assert_close(wv_to_out(out), baseline[:, 0], atol=.02, rtol=.02)
    torch.testing.assert_close(lse, base_lse[:, :, 0], atol=.02, rtol=.02)
    return out


@pytest.mark.parametrize('h,t', [(64, 1), (64, 64), (8, 1), (8, 64)])
def test_constant_v_without_output_rotation(h, t, kv_dtype):
    case = make_case(t=t, h=h, constant=True, kv_dtype=kv_dtype)
    out, sf, lse = fused(case)
    expected = case.kv[0, 0, 0, :512].expand(t, h, 512)
    torch.testing.assert_close(wv_to_out(out), expected, atol=.01, rtol=.01)
    assert torch.isfinite(lse).all()


@pytest.mark.parametrize('h,t,page', [(64, 6, 64), (64, 64, 128), (8, 6, 64), (8, 64, 128)])
def test_dynamic_empty_negative_and_page_stride(h, t, page, kv_dtype):
    case = make_case(t=t, h=h, page=page, dynamic=True, padding=True, kv_dtype=kv_dtype)
    out, _, lse = fused(case)
    expected, expected_lse = oracle(case)
    torch.testing.assert_close(wv_to_out(out).float(), expected, atol=.02, rtol=.02)
    torch.testing.assert_close(lse, expected_lse, atol=.02, rtol=.02)
    assert torch.count_nonzero(out[0]) == 0 and torch.isposinf(lse[0]).all()


@pytest.mark.parametrize('h', [8, 64])
def test_fp8_bytes_and_group_scales(h):
    case = make_case(h=h, k=640, padding=True, kv_dtype=torch.float8_e4m3fn)
    case.q_physical.zero_()
    case.indices.fill_(-1)
    case.indices[0, 0] = 64
    row = case.packed[1, 0, 0].view(torch.uint8)
    codes = torch.tensor([0, 1, 7, 8, 0x38, 0xb8, 0x7e, 0xfe], dtype=torch.uint8, device='cuda')
    scales = torch.tensor([.25, .5, 1., 2.], device='cuda')
    row[:512] = codes.repeat(64)
    row[512:528].view(torch.float32).copy_(scales)
    values = torch.tensor([0, 2**-9, 7 * 2**-9, 2**-6, 1, -1, 448, -448], device='cuda')
    expected = (scales[:, None] * values.repeat(16)).reshape(1, 1, 512).bfloat16()
    out, sf, lse = fused(case)
    assert sf is None
    torch.testing.assert_close(wv_to_out(out), expected.expand(1, h, 512), atol=0, rtol=0)
    torch.testing.assert_close(lse, torch.zeros_like(lse), atol=0, rtol=0)


def test_repeat_and_cuda_graph(kv_dtype):
    case = make_case(kv_dtype=kv_dtype)
    expected, _, expected_lse = fused(case)
    for _ in range(3):
        out, _, lse = fused(case)
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(lse, expected_lse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured, _, captured_lse = fused(case)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected)
    torch.testing.assert_close(captured_lse, expected_lse)


@pytest.mark.parametrize('invalid,message', [
    ('uint8', 'requires int8 or float8_e4m3fn'),
    ('e5m2', 'KV must have dtype'),
    ('int8_block32', 'channel4096 output'),
    ('fp8_block32', 'channel4096 output'),
    ('q_norm', 'Q norm disabled'),
    ('extra', 'does not support extra KV'),
    ('misaligned', '16-byte aligned'),
    ('overlap', 'must not overlap'),
    ('wrong_width', 'D576/656-byte'),
    ('empty', 'nonempty KV pages'),
    ('h128', '8 or 64 heads'),
    ('wrong_groups', 'WV group size'),
    ('scale_flags', 'unrounded FP32 scales'),
])
def test_rejected_contract(invalid, message, kv_dtype):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode
    case = make_case(h=128 if invalid == 'h128' else 64, kv_dtype=kv_dtype)
    cache = case.packed
    kwargs = {}
    channels, norm = 0, False
    if invalid == 'uint8':
        cache = cache.view(torch.uint8)
    elif invalid == 'e5m2':
        cache = cache.view(torch.float8_e5m2)
    elif invalid == 'scale_flags':
        channels = 4096
    elif invalid == 'int8_block32':
        channels = -32
    elif invalid == 'fp8_block32':
        channels = 32
    elif invalid == 'q_norm':
        norm = True
    elif invalid == 'extra':
        kwargs = {'extra_k_cache': cache, 'extra_indices_in_kvcache': case.indices}
    elif invalid == 'misaligned':
        buffer = torch.empty((*cache.shape[:-1], 672), device='cuda', dtype=kv_dtype)
        cache = buffer[..., 1:657]
    elif invalid == 'overlap':
        cache = cache.as_strided(cache.shape, (0, *cache.stride()[1:]))
    elif invalid == 'wrong_width':
        cache = cache[..., :528]
    elif invalid == 'empty':
        cache = cache[:0]
    groups = 1 if invalid == 'wrong_groups' else case.q.size(1) // 8
    with pytest.raises(RuntimeError, match=message):
        decode(norm, 1e-6, case.positions, False, 64, case.rope,
               groups, channels, abs(channels) == 32, invalid == 'scale_flags' or abs(channels) == 32, abs(channels) == 32,
               case.q_physical, cache, case.indices, case.scale, **kwargs)


def _check_quantized_reference(case, num_per_channels, sink=None, record_property=None):
    out, sf, lse = fused(case, num_per_channels, sink)
    t, h = case.q.shape[:2]
    dtype = torch.int8 if num_per_channels < 0 else torch.float8_e4m3fn
    assert out.dtype == dtype and out.shape == (t, h // 8, 4096)
    assert sf.dtype == torch.float32 and sf.shape == (t, h // 8, 1) and sf.is_contiguous()
    assert lse.dtype == torch.float32 and lse.shape == (t, h)
    assert torch.isfinite(out.float()).all() and torch.isfinite(sf).all() and (sf > 0).all()
    expected, expected_lse = oracle(case, sink)
    codes, expected_sf = quantize_reference(expected, num_per_channels)
    wv = out_to_wv(expected)
    restored = out.float() * sf
    torch.testing.assert_close(lse, expected_lse, atol=.02, rtol=.02)
    torch.testing.assert_close(sf, expected_sf, atol=1e-6, rtol=.02)
    # The attention error budget is D1's .02 + .02*abs(O). Add the
    # format-specific half interval around the FP32 reference value.
    if num_per_channels < 0:
        half_step = sf * .5
    else:
        normalized = (wv / sf).abs().clamp_min(2 ** -9)
        spacing = torch.pow(2., normalized.log2().floor() - 3).clamp_min(2 ** -9)
        half_step = sf * spacing * .5
    budget = .02 + .02 * wv.abs() + half_step
    assert ((restored - wv).abs() <= budget).all(), (restored - wv).abs().max().item()
    # Keep encoding differences visible separately from restored-value errors.
    if record_property is not None:
        record_property('output_scale_maxabs', (sf - expected_sf).abs().max().item())
        record_property('output_restored_maxabs', (restored - wv).abs().max().item())
        record_property('output_encoding_mismatches', (out.view(torch.uint8) != codes.view(torch.uint8)).sum().item())
        if case.original is not None:
            original, _ = oracle(case, sink, original=True)
            record_property('kv_input_maxabs', (case.original.float() - case.kv.float()).abs().max().item())
            record_property('kv_attention_loss_maxabs', (original - expected).abs().max().item())
    empty = torch.isposinf(expected_lse).all(-1)
    if empty.any():
        assert torch.count_nonzero(out.float()[empty]) == 0
        limit = 127 if num_per_channels < 0 else 448
        torch.testing.assert_close(sf[empty], torch.full_like(sf[empty], 1e-4 / limit), atol=0, rtol=0)
    return out, sf, lse


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('h,t,k', [(8, 1, 640), (8, 20, 640), (64, 1, 2048), (64, 20, 2048)])
def test_dsv32_decode_known_kv_bytes_quantized_output(h, t, k, kv_dtype, num_per_channels):
    case = make_case(t=t, h=h, k=k, kv_dtype=kv_dtype)
    case.q_physical.zero_()
    case.indices.fill_(-1)
    case.indices[:, 0] = 0
    row = case.packed[0, 0, 0].view(torch.uint8)
    row[:512] = torch.tensor([0x38, 0xb8], dtype=torch.uint8, device='cuda').repeat(256)
    row[512:528].view(torch.float32).fill_(1)
    row[528:].zero_()
    values = [56., -72.] if kv_dtype == torch.int8 else [1., -1.]
    expected = torch.tensor(values, device='cuda').repeat(256).expand(t, h, 512)
    bf16, sf0, lse0 = fused(case)
    assert sf0 is None
    torch.testing.assert_close(wv_to_out(bf16).float(), expected, atol=0, rtol=0)
    out, sf, lse = fused(case, num_per_channels)
    codes, expected_sf = quantize_reference(expected, num_per_channels)
    assert torch.equal(out.view(torch.uint8), codes.view(torch.uint8))
    torch.testing.assert_close(sf, expected_sf, atol=0, rtol=0)
    torch.testing.assert_close(lse, torch.zeros_like(lse), atol=0, rtol=0)
    torch.testing.assert_close(lse0, lse, atol=0, rtol=0)


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('h,t,page,padding_rows,with_sink', [(8, 20, 128, 0, False), (64, 64, 128, 1, False), (64, 64, 64, 1, True)])
def test_dsv32_decode_quantized_output_specialization_regression(h, t, page, padding_rows, with_sink, kv_dtype, num_per_channels):
    case = make_case(t=t, h=h, k=640, page=page, padding_rows=padding_rows, kv_dtype=kv_dtype)
    sink = torch.linspace(-1, 1, h, device='cuda') if with_sink else None
    _check_quantized_reference(case, num_per_channels, sink)


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('h', [8, 64])
@pytest.mark.parametrize('k', [640, 2048])
def test_dsv32_decode_quantized_output_mixed_partitions(h, k, kv_dtype, num_per_channels):
    case = make_case(t=19, h=h, k=k, kv_dtype=kv_dtype)
    case.lengths = torch.full((19,), 64, dtype=torch.int32, device='cuda')
    case.lengths[0] = k
    _check_quantized_reference(case, num_per_channels)


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('h,t,page', [(64, 6, 64), (64, 64, 128), (8, 6, 64), (8, 64, 128)])
def test_dsv32_decode_quantized_output_empty_negative_page_stride(h, t, page, kv_dtype, num_per_channels):
    case = make_case(t=t, h=h, page=page, dynamic=True, padding=True, kv_dtype=kv_dtype)
    _check_quantized_reference(case, num_per_channels)
    case.indices.fill_(-1)
    _check_quantized_reference(case, num_per_channels)


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('t', [1, 20])
def test_dsv32_decode_quantized_output_repeat_graph(t, kv_dtype, num_per_channels):
    case = make_case(t=t, kv_dtype=kv_dtype)
    expected = _check_quantized_reference(case, num_per_channels)
    for _ in range(3):
        actual = fused(case, num_per_channels)
        assert torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8))
        for tensor, reference in zip(actual[1:], expected[1:]):
            torch.testing.assert_close(tensor, reference, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused(case, num_per_channels)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured[0].view(torch.uint8), expected[0].view(torch.uint8))
    for actual, reference in zip(captured[1:], expected[1:]):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('flag', [0, 1, 2], ids=['tma', 'rounded', 'packed'])
def test_dsv32_decode_channel4096_rejects_each_scale_flag(num_per_channels, flag, kv_dtype):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode
    case = make_case(kv_dtype=kv_dtype)
    flags = [False] * 3
    flags[flag] = True
    with pytest.raises(RuntimeError, match='unrounded FP32 scales'):
        decode(False, 1e-6, case.positions, False, 64, case.rope, 8,
               num_per_channels, *flags, case.q_physical, case.packed, case.indices, case.scale)


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('h,t', [(8, 1), (8, 20), (64, 1), (64, 20)])
def test_dsv32_decode_quantized_output_rounding_boundaries(h, t, kv_dtype, num_per_channels):
    case = make_case(t=t, h=h, k=640 if h == 8 else 2048, kv_dtype=kv_dtype)
    codes = torch.zeros(512, device='cuda')
    scales = torch.ones(4, device='cuda')
    if num_per_channels < 0:
        if kv_dtype == torch.int8:
            pattern = torch.tensor([0, 1, -1, 3, -3, 5, -5, 7, -7, 9, -9, 127, -127], device='cuda')
            scales[0] = .5
            codes[128:256] = 127
        else:
            pattern = torch.tensor([0, .5, -.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5], device='cuda')
            codes[128:256] = 128
            scales[1] = 127 / 128
    else:
        if kv_dtype == torch.int8:
            pattern = torch.tensor([0, 1, -1, 7, -7, 8, -8, 15, -15, 16, -16, 17, -17], device='cuda')
            scales[0] = 2 ** -10
            codes[128:256] = 112
            scales[1] = 4
        else:
            pattern = torch.tensor([0, 2 ** -9, -(2 ** -9), 7 * 2 ** -9, -7 * 2 ** -9,
                                    2 ** -6, -(2 ** -6), 1, -1, 1.125, -1.125], device='cuda')
            scales[0] = .5
            codes[128:256] = 448
    codes[:128] = pattern.repeat((128 + pattern.numel() - 1) // pattern.numel())[:128]
    scales[2] = scales[1]
    codes[256:384] = -codes[128:256]
    set_single_value_case(case, codes)
    case.packed[0, 0, 0, 512:528].view(torch.float32).copy_(scales)
    values = (codes.reshape(4, 128) * scales[:, None]).reshape(512)
    expected = values.expand(t, h, 512)
    out, sf, lse = fused(case, num_per_channels)
    encoded, expected_sf = quantize_reference(expected, num_per_channels)
    assert torch.equal(out.view(torch.uint8), encoded.view(torch.uint8))
    torch.testing.assert_close(sf, torch.ones_like(sf), atol=0, rtol=0)
    torch.testing.assert_close(sf, expected_sf, atol=0, rtol=0)
    torch.testing.assert_close(lse, torch.zeros_like(lse), atol=0, rtol=0)


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('t', [1, 20])
@pytest.mark.parametrize('dominant_head', [0, 7])
def test_dsv32_decode_quantized_output_group_sink_and_q_rotation(t, dominant_head, kv_dtype, num_per_channels):
    case = make_case(t=t, h=64, kv_dtype=kv_dtype)
    set_single_value_case(case, torch.ones(512, device='cuda'))
    # Q rotates by 90 degrees in the last 64 dimensions. V stays constant.
    case.rope[:, :32].zero_()
    case.rope[:, 32:].fill_(1)
    case.q[..., 512:] = 1
    from sm80_dsv32_fused_decode_utils import apply_rope, q_to_physical
    case.q_physical = q_to_physical(case.q)
    case.rotated = apply_rope(case.q, case.positions, case.rope)
    case.packed[0, 0, 0, 528:].view(torch.bfloat16).reshape(32, 2)[:, 0] = 1
    case.kv[0, 0, 0, 512:].reshape(32, 2)[:, 0] = 1
    expected_lse = torch.full((t, 64), -32 * case.scale, device=case.q.device)
    torch.testing.assert_close(fused(case, num_per_channels)[2], expected_lse, atol=2e-6, rtol=2e-6)
    sink = torch.full((64,), 3., device='cuda')
    sink[dominant_head] = -2
    sink[8 + dominant_head] = 0
    out, sf, _ = _check_quantized_reference(case, num_per_channels, sink)
    assert (sf[:, 0] > sf[:, 1]).all() and (sf[:, 1] > sf[:, 2]).all()
    # Equal sink and pre-sink LSE halves each group's output and scale once.
    _, lse = oracle(case)
    plain, plain_sf, _ = fused(case, num_per_channels)
    half, half_sf, half_lse = fused(case, num_per_channels, lse[0].contiguous())
    assert torch.equal(plain.view(torch.uint8), half.view(torch.uint8))
    torch.testing.assert_close(half_sf, plain_sf * .5, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(half_lse, lse, atol=.02, rtol=.02)


@pytest.mark.parametrize('num_per_channels', [-4096, 4096], ids=['int8', 'fp8'])
@pytest.mark.parametrize('h,k', [(8, 640), (64, 2048)])
def test_dsv32_decode_quantized_output_partition_cancellation(h, k, kv_dtype, num_per_channels):
    case = make_case(t=1, h=h, k=k, prefix=k, kv_dtype=kv_dtype)
    case.q.zero_()
    case.q_physical.zero_()
    case.rotated.zero_()
    case.indices[0] = torch.arange(k, device='cuda', dtype=torch.int32)
    # Opposite large values occupy different contiguous KV partitions.
    # A small positive tail survives the FP32 combine before quantization.
    rows = case.packed.view(-1, 656)
    rows[:, :512] = 0
    rows[:, 512:528].view(torch.float32).fill_(1)
    rows[:, 528:].zero_()
    rows[:k // 2, :512] = 8
    rows[k // 2:k, :512] = -8
    rows[k - 1, :512] = -7
    case.kv.view(-1, 576).zero_()
    case.kv.view(-1, 576)[:k // 2, :512] = 8
    case.kv.view(-1, 576)[k // 2:k, :512] = -8
    case.kv.view(-1, 576)[k - 1, :512] = -7
    expected, _ = oracle(case)
    torch.testing.assert_close(expected, torch.full_like(expected, 1 / k), atol=1e-7, rtol=1e-5)
    out, sf, _ = _check_quantized_reference(case, num_per_channels)
    limit = 127 if num_per_channels < 0 else 448
    assert (out.float() == limit).all()
    torch.testing.assert_close(sf, torch.full_like(sf, 1 / k / limit), atol=0, rtol=.02)


@pytest.mark.parametrize('flags', [(False, False, False), (True, True, True), (True, False, True)])
def test_dsv32_decode_bf16_ignores_scale_flags(flags, kv_dtype):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode
    case = make_case(kv_dtype=kv_dtype)
    expected, _, expected_lse = fused(case)
    out, sf, lse = decode(False, 1e-6, case.positions, False, 64, case.rope, 8, 0,
                          *flags, case.q_physical, case.packed, case.indices, case.scale)
    assert sf is None
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(lse, expected_lse, atol=0, rtol=0)


def main(loops=1):
    if loops < 1:
        raise ValueError('loops must be positive')
    for i in range(loops):
        print(f'LOOP ROUND {i} START:', flush=True)
        result = pytest.main([str(Path(__file__).resolve()), '-v'])
        if result != pytest.ExitCode.OK:
            raise SystemExit(int(result))
        print(f'LOOP ROUND {i} FINISH', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--loops', type=int, default=1, help='loop round num for precision test')
    main(parser.parse_args().loops)
