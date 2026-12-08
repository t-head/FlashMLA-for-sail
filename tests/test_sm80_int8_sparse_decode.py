"""SM80 656-byte signed INT8 sparse decode precision tests.

Run with pytest:
    python -m pytest tests/test_sm80_int8_sparse_decode.py -v
Or repeat the complete suite with the precision-test entry:
    python tests/test_sm80_int8_sparse_decode.py --loops 2
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sm80_int8_sparse_decode_utils import (
    invoke_decode, make_decode_fixture, pack_int8_kv, reference_decode,
    unpack_int8_kv,
)


def test_zero_groups_rope_and_nearest_even():
    kv = torch.zeros((1, 64, 1, 576), dtype=torch.bfloat16)
    kv[..., 512:] = torch.arange(64).bfloat16()
    kv[0, 1, 0, :8] = torch.tensor([127, .5, 1.5, 2.5, -.5, -1.5, -2.5, -127])
    packed = pack_int8_kv(kv)
    assert packed.dtype == torch.int8
    assert tuple(packed.shape) == (1, 64, 1, 656)
    rows = packed.view(-1, 656)
    scales = rows[:, 512:528].contiguous().view(torch.float32)
    torch.testing.assert_close(scales, torch.ones_like(scales), atol=0, rtol=0)
    torch.testing.assert_close(rows[1, :8], torch.tensor(
        [127, 0, 2, 2, 0, -2, -2, -127], dtype=torch.int8), atol=0, rtol=0)
    torch.testing.assert_close(rows[:, 528:].contiguous().view(torch.bfloat16),
                               kv.view(-1, 576)[:, 512:], atol=0, rtol=0)
    assert torch.equal(rows[0, :512], torch.zeros(512, dtype=torch.int8))


def test_unpack_signed_bytes_and_fp32_scales():
    values = torch.arange(-128, 128, dtype=torch.int32).repeat(2).to(torch.int8)
    scales = torch.tensor([.00787413, .03140001, .10031, 1.00314159])
    rope = torch.arange(64).bfloat16()
    packed = torch.cat((values, scales.view(torch.int8), rope.view(torch.int8)))
    actual = unpack_int8_kv(packed.view(1, 1, 1, 656))
    expected = torch.cat(((values.float().view(4, 128) * scales[:, None])
                          .reshape(512).bfloat16(), rope))
    torch.testing.assert_close(actual.reshape(576), expected, atol=0, rtol=0)


def test_reference_empty_and_partial_rows():
    kv = torch.ones((1, 64, 1, 576), dtype=torch.bfloat16)
    q = torch.zeros((2, 1, 8, 576), dtype=torch.bfloat16)
    indices = torch.zeros((2, 1, 64), dtype=torch.int32)
    out, lse = reference_decode(q, kv, indices, torch.tensor([0, 1]))
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    assert torch.isposinf(lse[0]).all().item()
    torch.testing.assert_close(out[1], torch.ones_like(out[1]), atol=0, rtol=0)
    torch.testing.assert_close(lse[1], torch.zeros_like(lse[1]), atol=0, rtol=0)


@pytest.mark.parametrize("access", ["spread", "fixed"])
def test_fixture_determinism_and_access(access):
    a = make_decode_fixture(128, steps=3, heads=8, topk=64,
                            device="cpu", access=access)
    b = make_decode_fixture(128, steps=3, heads=8, topk=64,
                            device="cpu", access=access)
    assert torch.equal(a.packed, b.packed)
    assert torch.equal(a.queries[0], b.queries[0])
    assert all(torch.equal(x, y) for x, y in zip(a.indices, b.indices))
    assert torch.unique(a.indices[0]).numel() == 64
    assert torch.equal(a.indices[0], a.indices[1]) == (access == "fixed")
    torch.testing.assert_close(a.dequantized[..., 512:], a.original[..., 512:],
                               atol=0, rtol=0)


def test_quantization_error_bound():
    f = make_decode_fixture(128, steps=1, heads=8, topk=64, device="cpu")
    rows = f.packed.view(-1, 656)
    scales = rows[:, 512:528].contiguous().view(torch.float32)
    reconstructed = rows[:, :512].float().view(-1, 4, 128) * scales[..., None]
    original = f.original[..., :512].float().reshape(-1, 4, 128)
    slack = 4 * torch.finfo(torch.float32).eps * (
        reconstructed.abs() + original.abs() + scales[..., None] + 1)
    assert ((reconstructed - original).abs() <= scales[..., None] / 2 + slack).all().item()


@pytest.fixture
def sm80_flash_mla():
    if not torch.cuda.is_available():
        pytest.skip("An SM80 PPU device is required")
    if torch.cuda.get_device_capability(0) != (8, 0):
        pytest.skip("This test targets SM80 signed INT8 Decode")
    import flash_mla
    torch.manual_seed(17)
    return flash_mla


def _signed_fixture(slots=4096):
    row = torch.arange(slots, device="cuda", dtype=torch.int32)[:, None]
    channel = torch.arange(512, device="cuda", dtype=torch.int32)[None, :]
    values = ((channel + row * 17) % 256 - 128).to(torch.int8)
    scales = torch.tensor([.00787413, .03140001, .10031, 1.00314159],
                          device="cuda")[None, :] * (1 + (row % 7).float() * .03125)
    rope = ((row % 11).float() / 16 + channel[:, :64].float() / 64).bfloat16()
    packed = torch.cat((values, scales.contiguous().view(torch.int8),
                        rope.view(torch.int8)), -1).view(slots // 64, 64, 1, 656)
    latent = (values.float().view(slots, 4, 128) * scales[..., None])
    kv = torch.cat((latent.reshape(slots, 512).bfloat16(), rope), -1)
    return packed, kv.view(slots // 64, 64, 1, 576)


def _decode(flash_mla, q, cache, indices, metadata=None, **kwargs):
    if metadata is None:
        metadata, unused = flash_mla.get_mla_metadata()
        assert unused is None
    out, lse = invoke_decode(flash_mla, q, cache, indices, metadata, **kwargs)
    assert out.dtype == torch.bfloat16
    assert lse.dtype == torch.float32
    return out, lse


def _assert_reference(flash_mla, q, cache, kv, indices, **kwargs):
    out, lse = _decode(flash_mla, q, cache, indices, **kwargs)
    expected, expected_lse = reference_decode(q, kv, indices, kwargs.get("topk_length"))
    torch.testing.assert_close(out.float(), expected, atol=.02, rtol=.02)
    torch.testing.assert_close(lse, expected_lse, atol=.02, rtol=.02)


def test_signed_scale_and_page_boundary(sm80_flash_mla):
    cache, kv = _signed_fixture()
    q = torch.zeros(2, 1, 64, 576, device="cuda", dtype=torch.bfloat16)
    indices = torch.full((2, 1, 2048), -1, device="cuda", dtype=torch.int32)
    indices[:, 0, 0] = torch.tensor([63, 64], device="cuda", dtype=torch.int32)
    out, lse = _decode(sm80_flash_mla, q, cache, indices)
    expected = kv.reshape(-1, 576)[indices[:, 0, 0].long(), :512]
    expected = expected[:, None, None, :].expand_as(out)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(lse, torch.zeros_like(lse), atol=1e-5, rtol=0)


@pytest.fixture
def sparse_queries(sm80_flash_mla):
    # Prepare both shapes from one seeded stream so parametrization preserves inputs.
    return {
        (heads, query_rows): (
            torch.randn(2, query_rows, heads, 576, device="cuda") * .02
        ).bfloat16()
        for heads, query_rows in ((64, 1), (128, 3))
    }


@pytest.mark.parametrize("heads,query_rows", [(64, 1), (128, 3)])
def test_sparse_slots_padding_and_multi_query(sm80_flash_mla, sparse_queries,
                                             heads, query_rows):
    cache, kv = _signed_fixture()
    q = sparse_queries[heads, query_rows]
    indices = (torch.arange(2048, device="cuda")[None, None, :] * 17
               + torch.arange(2 * query_rows, device="cuda")
               .view(2, query_rows, 1) * 63).remainder(4096).int().contiguous()
    indices[..., -23:] = -1
    lengths = torch.tensor([2048, 1024], device="cuda", dtype=torch.int32)
    _assert_reference(sm80_flash_mla, q, cache, kv, indices, topk_length=lengths)


def test_bf16_quantized_input_and_metadata_reuse(sm80_flash_mla):
    f = make_decode_fixture(4000, steps=3)
    int_meta, _ = sm80_flash_mla.get_mla_metadata()
    bf_meta, _ = sm80_flash_mla.get_mla_metadata()
    for q, indices in zip(f.queries, f.indices):
        out, lse = _decode(sm80_flash_mla, q, f.packed, indices, metadata=int_meta)
        bf_out, bf_lse = _decode(sm80_flash_mla, q, f.dequantized, indices, metadata=bf_meta)
        fresh_out, fresh_lse = _decode(sm80_flash_mla, q, f.packed, indices)
        torch.testing.assert_close(out, fresh_out, atol=0, rtol=0)
        torch.testing.assert_close(lse, fresh_lse, atol=0, rtol=0)
        torch.testing.assert_close(out.float(), bf_out.float(), atol=.02, rtol=.02)
        torch.testing.assert_close(lse, bf_lse, atol=.02, rtol=.02)
        _assert_reference(sm80_flash_mla, q, f.packed, f.dequantized, indices)


def test_empty_rows_and_topk_length_boundaries(sm80_flash_mla):
    # Isolate length masking at production-scale magnitudes.
    fixture = make_decode_fixture(4000, steps=1)
    cache, kv = fixture.packed, fixture.dequantized
    lengths = torch.tensor([0, 1, 63, 64, 65, 2048], device="cuda", dtype=torch.int32)
    q = (torch.randn(6, 1, 64, 576, device="cuda") * .02).bfloat16()
    indices = torch.arange(2048, device="cuda", dtype=torch.int32)
    indices = indices[None, None, :].expand(6, 1, 2048).contiguous()
    _assert_reference(sm80_flash_mla, q, cache, kv, indices, topk_length=lengths)
    indices[1].fill_(-1)
    _assert_reference(sm80_flash_mla, q, cache, kv, indices, topk_length=lengths)


def test_page_padding_and_outer_strides(sm80_flash_mla):
    cache, kv = _signed_fixture()
    storage = torch.zeros((64, 65, 1, 656), device="cuda", dtype=torch.int8)
    padded_cache = storage[:, :64]
    padded_cache.copy_(cache)
    q = (torch.randn(2, 4, 64, 576, device="cuda") * .02).bfloat16()[:, ::2]
    indices = torch.arange(2048, device="cuda", dtype=torch.int32)
    indices = indices.view(1, 1, 2048).repeat(2, 4, 1)[:, ::2]
    indices[..., 0] = 4095
    indices[..., -1] = 0
    assert not q.is_contiguous()
    assert not indices.is_contiguous()
    assert not padded_cache.is_contiguous()
    _assert_reference(sm80_flash_mla, q, padded_cache, kv, indices)


def test_bf16_and_cache_dtype_regression(sm80_flash_mla):
    import quant
    f = make_decode_fixture(4000, steps=1)
    q, indices = f.queries[0], f.indices[0]
    _assert_reference(sm80_flash_mla, q, f.original, f.original, indices)
    layout = quant.FP8KVCacheLayout.V32_FP8Sparse
    fp8 = quant.quantize_k_cache(f.original, layout)
    kv = quant.dequantize_k_cache(fp8, layout)
    _assert_reference(sm80_flash_mla, q, fp8, kv, indices)
    # Main's uint8 cache selects INT without extra KV.
    _assert_reference(sm80_flash_mla, q, f.packed.view(torch.uint8), f.dequantized, indices)


def test_reject_unsupported_layouts(sm80_flash_mla):
    cache, _ = _signed_fixture()
    q = torch.zeros(1, 1, 64, 576, device="cuda", dtype=torch.bfloat16)
    indices = torch.zeros(1, 1, 2048, device="cuda", dtype=torch.int32)
    # Use invalid inputs under main's broader layout contract.
    with pytest.raises(RuntimeError, match="extra_kv must match the primary layout"):
        _decode(sm80_flash_mla, q, cache, indices,
                extra_k_cache=torch.zeros(64, 64, 1, 584, device="cuda", dtype=torch.int8),
                extra_indices_in_kvcache=indices)
    with pytest.raises(RuntimeError, match="must use 584 or 528 bytes per token"):
        _decode(sm80_flash_mla, q[..., :512].contiguous(), cache, indices)
    with pytest.raises(RuntimeError, match="contiguous last dimension"):
        _decode(sm80_flash_mla, q, cache, indices[..., ::2])
    with pytest.raises(RuntimeError, match="contiguous last dimension"):
        _decode(sm80_flash_mla, q, torch.zeros(64, 64, 1, 1312, device="cuda",
                                            dtype=torch.int8)[..., ::2], indices)
    with pytest.raises(RuntimeError, match="indices must have dtype int32"):
        _decode(sm80_flash_mla, q, cache, indices.long())


def main(loops=1):
    if loops < 1:
        raise ValueError("loops must be positive")
    for i in range(loops):
        print(f"LOOP ROUND {i} START:", flush=True)
        result = pytest.main([str(Path(__file__).resolve()), "-v"])
        if result != pytest.ExitCode.OK:
            raise SystemExit(int(result))
        print(f"LOOP ROUND {i} FINISH", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--loops",
        type=int,
        default=1,
        help="loop round num for precision test",
    )

    args = parser.parse_args()
    main(int(args.loops))
