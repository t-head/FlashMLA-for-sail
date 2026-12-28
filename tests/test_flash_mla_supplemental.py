"""FlashMLA supplemental UTs.

CASES covers dense decode, sparse prefill, and packed V3.2 sparse decode replay.
The fused prefill tests exercise the native SM89 path.
All UTs are correctness tests: performance measurement is disabled and existing numerical tolerances apply.

Run from the repository root:
    python -m pytest tests/test_flash_mla_supplemental.py -v
Append -k <case id> to select an individual UT; ACTest runs the entire file.
"""

from contextlib import contextmanager
from dataclasses import replace
from typing import NamedTuple
import math
import os
import random
import subprocess
import sys

import pytest
import torch

import flash_mla
import kernelkit as kk
import lib as _lib
import quant
import ref as _ref
import test_flash_mla_dense_decoding as _dense


class Case(NamedTuple):
    id: str
    kind: str     # Type: dense | sparse | sparse_decode_replay
    params: dict


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}

CASES = [
    # id                                  type     parameters
    Case("dense_page32_kv38_noncontiguous", "dense",  dict(dtype="bf16", b=1,   s_q=1, s_k=38,   h_q=16,  block_size=32, is_causal=False, separated_pages=True)),
    Case("dense_fp16_b64_kv6120",           "dense",  dict(dtype="fp16", b=64,  s_q=1, s_k=6120, h_q=128, block_size=64, is_causal=False)),
    # With Sq=1, the backend normalizes causal to False, so this covers the API parameter combination.
    Case("dense_fp16_b128_kv8192",          "dense",  dict(dtype="fp16", b=128, s_q=1, s_k=8192, h_q=128, block_size=64, is_causal=True)),
    Case("sparse_prefill_int32_overflow",   "sparse", dict(dtype="bf16", s_q=30220, s_kv=30220, topk=2048, h_q=128, h_kv=1, d_qk=576, d_v=512)),
    Case("v32_h64_decode_replay_sq1", "sparse_decode_replay", dict(b=1, s_q=1)),
    Case("v32_h64_decode_replay_sq3", "sparse_decode_replay", dict(b=4, s_q=3)),
    Case("v32_h64_decode_replay_unsplit", "sparse_decode_replay", dict(b=4, s_q=8, expect_unsplit=True)),
]


@contextmanager
def _cuda_case(dtype):
    """Provide defaults for legacy helpers without affecting other tests."""
    old_dtype = torch.get_default_dtype()
    old_random_state = random.getstate()
    old_cudnn_deterministic = torch.backends.cudnn.deterministic
    old_precision = torch.get_float32_matmul_precision()
    try:
        # The reused generator seeds all visible CUDA generators.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            with torch.device("cuda"):
                torch.set_default_dtype(dtype)
                torch.set_float32_matmul_precision("highest")
                torch.manual_seed(0)
                random.seed(0)
                yield
    finally:
        torch.set_default_dtype(old_dtype)
        random.setstate(old_random_state)
        torch.backends.cudnn.deterministic = old_cudnn_deterministic
        torch.set_float32_matmul_precision(old_precision)


@pytest.mark.parametrize("heads,sq,extra_page,width", [
    (64, 1, 0, 128), (64, 3, 64, 128), (64, 5, 2, 128), (128, 4, 64, 128),
    (64, 1, 0, 256), (64, 1, 64, 256), (128, 1, 0, 128),
    (64, 4, 2, 97),  # Only HS64 can safely read a partial native index tile.
])
@torch.inference_mode()
def test_v4_fp8_decode_query_lengths(heads, sq, extra_page, width):
    """Exercise native V4 complete queries with live indices past each length."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 V4 FP8 decode")
    from quant import FP8KVCacheLayout, quantize_k_cache

    with _cuda_case(torch.bfloat16):
        b = 160
        q = torch.zeros(b, sq, heads, 512)
        sink = torch.full((heads,), math.log(2), dtype=torch.float32)
        layout = FP8KVCacheLayout.MODEL1_FP8Sparse
        main = quantize_k_cache(torch.ones(1, max(128, width), 1, 512), layout)
        ids = torch.arange(width, dtype=torch.int32).expand(b, sq, -1).contiguous()
        lens = torch.tensor([0, 1, 63, 64, 65, 80, width - 1, width] * (b // 8), dtype=torch.int32)
        extra = extra_ids = extra_lens = None
        if extra_page:
            k = 1024 if width == 256 else 512
            extra = quantize_k_cache(-torch.ones(k // extra_page, extra_page, 1, 512), layout)
            extra_ids = torch.arange(k, dtype=torch.int32).expand(b, sq, -1).contiguous()
            extra_lens = torch.tensor([0, 64, 65, 1, 0, 129, k - 1, k] * (b // 8), dtype=torch.int32)

        # With Q=0 each live key has weight one and the sink has weight two.
        ex = extra_lens.float() if extra_page else 0
        count = lens.float() + ex
        expected = (lens.float() - ex) / (count + 2)
        expected_lse = count.log().masked_fill(count == 0, torch.inf)
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, main, None, None, 512, flash_mla.get_mla_metadata()[0], None,
            # Empty rows must stay masked even below the paired kernel's scale limit.
            softmax_scale=1e-4 if heads == 128 and not extra_page else 512**-0.5,
            is_fp8_kvcache=True, indices=ids, topk_length=lens, attn_sink=sink,
            extra_k_cache=extra, extra_indices_in_kvcache=extra_ids, extra_topk_length=extra_lens,
        )
        torch.testing.assert_close(out.float(), expected[:, None, None, None].expand_as(out), atol=1e-3, rtol=8e-3)
        torch.testing.assert_close(lse, expected_lse[:, None, None].expand_as(lse), atol=1e-5, rtol=1e-5)
        if heads == 64:
            rope = torch.zeros(1, 64, dtype=torch.float32)
            rope[:, :32] = 1
            data, scales, lse = flash_mla.fused_norm_rope_attn_rope_cast.decode(
                False, 0.0, torch.zeros(b * sq, dtype=torch.int32), False, 64, rope,
                heads // 8, 4096, False, False, False,
                q.flatten(0, 1), main, ids.flatten(0, 1), 512**-0.5,
                topk_length=lens.repeat_interleave(sq), attn_sink=sink, extra_k_cache=extra,
                extra_indices_in_kvcache=extra_ids.flatten(0, 1) if extra_page else None,
                extra_topk_length=extra_lens.repeat_interleave(sq) if extra_page else None,
            )
            decoded = data.float() * scales
            torch.testing.assert_close(decoded, expected.repeat_interleave(sq)[:, None, None].expand_as(decoded),
                                       atol=1e-3, rtol=8e-3)
            torch.testing.assert_close(lse, expected_lse.repeat_interleave(sq)[:, None].expand_as(lse),
                                       atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("heads,b,extra_topk", [
    (128, 1, 1024), (128, 78, 1024),  # Split and complete requests.
    (64, 52, 512), (64, 52, 1024),    # Fused short and long compressed pools.
    (128, 104, 1024), (64, 104, 1024),  # 312 queries with multiple KV bank rotations.
    (64, 105, 512),  # Odd grid, shared M64 K32 BF16 and fused FP8 paths.
])
@torch.inference_mode()
def test_v4_fp8_decode_csa_payload(heads, b, extra_topk):
    """Check distinct heads, query offsets and the unquantized BF16 RoPE lanes."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 V4 FP8 decode")
    with _cuda_case(torch.bfloat16):
        sq = 3
        p = _lib.RawTestParamForDecode(
            b=b, h_q=heads, s_q=sq, h_kv=1, d_qk=512, is_varlen=False,
            s_kv=128, topk=128, block_size=128, extra_s_k=extra_topk,
            extra_topk=extra_topk, extra_block_size=64, contiguous_inputs=True,
            num_runs=0, seed=417,
        ).to_test_param()
        t = _lib.generate_testcase_for_decode(p)
        main, extra = t.kv_scope, t.extra_kv_scope
        # Set lengths after quantization to leave finite data beyond each tail.
        odd = torch.arange(b, dtype=torch.int32) % 2
        main.topk_length = 128 - 63 * odd
        extra.topk_length = extra_topk - odd
        extra.indices_in_kvcache[:, 1, 31] = -1
        if b * sq >= 312:
            # Straddle both N32 and N64 pair boundaries. Leave query 0
            # dense and truncate the last request just into the final pair.
            extra.indices_in_kvcache[:, 2, 63::128] = -1
            extra.indices_in_kvcache[:, 2, 128::128] = -1
            extra.topk_length[-1] = extra_topk - 127
            if heads == 128:
                # Exercise both halves of the last K64 and the next tile with valid trailing keys.
                main.topk_length[2:7] = 128
                extra.topk_length[2:7] = torch.tensor([1, 33, 63, 64, 65], dtype=torch.int32)
        check_empty = heads == 64 and b * sq >= 312
        if check_empty:
            # Keep real data past each tail and cover both sides of a K32 boundary.
            extra.topk_length[2:6] = torch.tensor([0, 31, 32, 33], dtype=torch.int32)
            # One empty query between two live queries with the same lengths.
            main.indices_in_kvcache[1, 1].fill_(-1)
            extra.indices_in_kvcache[1, 1].fill_(-1)
        t.attn_sink = torch.linspace(-2, 9, heads, dtype=torch.float32)

        # Keep the FP32 reference small while exercising the full launch grid.
        sample_rows = [0, b - 1] if b > 1 else [0]
        if check_empty:
            sample_rows.extend([2, 3, 4, 5])
        elif b * sq >= 312 and heads == 128:
            sample_rows.extend(range(2, 7))
        rows = torch.tensor(sample_rows)
        ref_p = replace(p, decode=replace(p.decode, b=len(rows)))
        ref_t = replace(t, p=ref_p, q=t.q[rows], kv_scope=main.apply_perm(rows),
                        extra_kv_scope=extra.apply_perm(rows))
        ref_out, ref_lse = _ref.ref_sparse_attn_decode(ref_p, ref_t)
        out, lse = _lib.run_flash_mla_decode(p, t, *flash_mla.get_mla_metadata())
        if check_empty:
            assert out[1, 1].count_nonzero() == 0
            assert torch.isposinf(lse[1, :, 1]).all()
        assert kk.check_is_allclose("out", out[rows], ref_out, 1e-3, 2.01 / 128, 5e-6)
        assert kk.check_is_allclose("lse", lse[rows], ref_lse, 1e-6, 8.01 / 65536)

        # A quarter turn is exact in BF16. Undo it on the input so the same
        # attention reference applies and inverse-rotate the expected output.
        def inverse(x):
            y = x.clone()
            y[..., -64::2], y[..., -63::2] = x[..., -63::2], -x[..., -64::2]
            return y

        rope = torch.zeros(1, 64, dtype=torch.float32)
        rope[:, 32:] = 1
        q = inverse(t.q).view(b * sq, heads, 32, 16).transpose(1, 2).reshape(b * sq, heads, 512)
        data, sf, lse = flash_mla.fused_norm_rope_attn_rope_cast.decode(
            False, 0., torch.zeros(b * sq, dtype=torch.int32), False, 64, rope,
            heads // 8, 4096, False, False, False, q, main.get_kvcache_for_flash_mla(),
            main.indices_in_kvcache.flatten(0, 1), t.sm_scale, attn_sink=t.attn_sink,
            topk_length=main.topk_length.repeat_interleave(sq),
            extra_k_cache=extra.get_kvcache_for_flash_mla(),
            extra_indices_in_kvcache=extra.indices_in_kvcache.flatten(0, 1),
            extra_topk_length=extra.topk_length.repeat_interleave(sq),
        )
        out = (data.float() * sf).view(b, sq, heads // 8, 16, 8, 32)
        if check_empty:
            assert out[1, 1].count_nonzero() == 0
            assert torch.isposinf(lse[sq + 1]).all()
            torch.testing.assert_close(sf[sq + 1], torch.full_like(sf[sq + 1], 1e-4 / 448))
        out = out[rows].transpose(3, 4).reshape_as(ref_out)
        assert kk.check_is_allclose("out", out, inverse(ref_out).float(), 1.1e-3, 1.01 / 8, 1e-3)
        assert kk.check_is_allclose("lse", lse.view(b, sq, heads)[rows].transpose(1, 2),
                                    ref_lse, 1e-5, 4.01 / 65536)


@pytest.mark.parametrize("fused,b,sq,page,extra_page,sink,topk,extra_topk", [
    # Flat and batch-padded MTP requests, with and without a compressed pool.
    (False, 78, 4, 128, None, False, 128, None), (False, 78, 4, 128, 64, False, 128, 512),
    (False, 78, 5, 128, None, True, 128, None), (False, 78, 5, 64, 128, True, 128, 512),
    # Partial K64 reads in both physical index rows.
    (False, 78, 5, 128, 64, False, 95, 17),
    # Fused SWA, sparse, sparse with sink, and the 16-query split profile.
    (True, 8, 16, 128, None, False, 128, None), (True, 8, 8, 128, 64, False, 128, 512),
    (True, 8, 16, 64, 128, True, 128, 512), (True, 8, 2, 128, 64, False, 128, 512),
    (True, 78, 4, 128, 64, False, 128, 512),  # full K32 grid
])
@torch.inference_mode()
def test_v4_fp8_decode_hs64_fixed(fused, b, sq, page, extra_page, sink, topk, extra_topk):
    """Keep both length pointers null, including for an entirely masked query."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 V4 FP8 decode")
    with _cuda_case(torch.bfloat16):
        n = b * sq
        p = _lib.RawTestParamForDecode(
            b=b, h_q=64, s_q=sq, h_kv=1, d_qk=512, is_varlen=False,
            s_kv=128, topk=topk, block_size=page, enable_attn_sink=sink,
            extra_s_k=(4096 if n == 16 else 512) if extra_page else None,
            extra_topk=extra_topk, extra_block_size=extra_page,
            contiguous_inputs=True, num_runs=0, seed=417,
        ).to_test_param()
        t = _lib.generate_testcase_for_decode(p)
        main, extra = t.kv_scope, t.extra_kv_scope
        assert main.topk_length is None and (extra is None or extra.topk_length is None)
        if sink:
            t.attn_sink = torch.linspace(-2, 9, 64, dtype=torch.float32)
        for pool in (main, extra):
            if pool is not None:
                pool.indices_in_kvcache[1, 1].fill_(-1)
                pool.indices_in_kvcache[-1, 0, 31::64] = -1
        if not fused and sq == 5:
            # A gap between batches precludes flattening the query strides.
            def padded(x):
                return torch.cat([x, x[:, :1]], dim=1)[:, :sq]

            t.q = padded(t.q)
            main.indices_in_kvcache = padded(main.indices_in_kvcache)
            if extra is not None:
                extra.indices_in_kvcache = padded(extra.indices_in_kvcache)

        rows = torch.tensor([0, b - 1])
        ref_p = replace(p, decode=replace(p.decode, b=len(rows)))
        ref_t = replace(t, p=ref_p, q=t.q[rows], kv_scope=main.apply_perm(rows),
                        extra_kv_scope=extra.apply_perm(rows) if extra else None)
        ref_out, ref_lse = _ref.ref_sparse_attn_decode(ref_p, ref_t)
        if fused:
            if n == 16:
                assert (main.blocked_k.size(0), extra.blocked_k.size(0)) == (32, 512)
            rope = torch.zeros(1, 64, dtype=torch.float32)
            rope[:, :32] = 1
            q = t.q.view(n, 64, 32, 16).transpose(1, 2).reshape(n, 64, 512)
            data, sf, lse = flash_mla.fused_norm_rope_attn_rope_cast.decode(
                False, 0., torch.zeros(n, dtype=torch.int32), False, 64, rope,
                8, 4096, False, False, False, q, main.get_kvcache_for_flash_mla(),
                main.indices_in_kvcache.flatten(0, 1), t.sm_scale, attn_sink=t.attn_sink,
                extra_k_cache=extra.get_kvcache_for_flash_mla() if extra else None,
                extra_indices_in_kvcache=extra.indices_in_kvcache.flatten(0, 1) if extra else None,
            )
            out = (data.float() * sf).view(b, sq, 8, 16, 8, 32).transpose(3, 4).reshape_as(t.q)
            lse = lse.view(b, sq, 64).transpose(1, 2)
            assert kk.check_is_allclose("out", out[rows], ref_out.float(), 1.1e-3, 1.01 / 8, 1e-3)
            assert kk.check_is_allclose("lse", lse[rows], ref_lse, 1e-5, 4.01 / 65536)
        else:
            out, lse = _lib.run_flash_mla_decode(p, t, *flash_mla.get_mla_metadata())
            assert kk.check_is_allclose("out", out[rows], ref_out, 1e-3, 2.01 / 128, 5e-6)
            assert kk.check_is_allclose("lse", lse[rows], ref_lse, 1e-6, 8.01 / 65536)
        assert out[1, 1].count_nonzero() == 0
        assert torch.isposinf(lse[1, :, 1]).all()


@pytest.mark.parametrize("heads,b", [(64, 26), (128, 26), (64, 105)])
@torch.inference_mode()
def test_v4_fp8_decode_paired_packets(heads, b):
    """One live token per row, alternating pools and both halves of a KV pair."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 V4 FP8 decode")
    with _cuda_case(torch.bfloat16):
        sq = 3
        q = torch.zeros(b, sq, heads, 512)
        # Cover all finite E4M3 encodings, including subnormals, and scales
        # large enough to overflow if combined with the unpacking bias.
        codes = torch.arange(256, dtype=torch.uint8).repeat(2)[:448]
        codes[(codes & 0x7f) == 0x7f] = 0
        scales = torch.tensor([[127, 131, 135, 139, 125, 129, 137]], dtype=torch.uint8)
        if b * sq >= 312:
            # Folding the exponent bias is safe through 134. Put the first
            # unsafe code in each of the seven scale bytes independently.
            boundary = torch.full((9, 7), 134, dtype=torch.uint8)
            boundary[1:8].fill_diagonal_(135)
            boundary[8] = torch.tensor([0, 1, 127, 134, 135, 139, 246], dtype=torch.uint8)
            scales = torch.cat([scales, boundary])
        count = scales.size(0)
        rope = torch.arange(64, dtype=torch.bfloat16) - 32

        def pool(width):
            # The K32 instance uses padded pages. Keep the short grids unpadded.
            pitch = width * (585 if b * sq >= 312 else 584)
            storage = torch.zeros(pitch, dtype=torch.uint8)
            payload = storage[:width * 576].view(width, 576)
            payload[-count:, :448] = codes
            payload[-count:, 448:] = rope.view(torch.uint8)
            scale_bytes = storage[width * 576:width * 584].view(width, 8)
            scale_bytes[-count:, :7] = scales
            scale_bytes[-count:, 7] = 255  # Padding is not an eighth scale.
            return storage.as_strided((1, width, 1, 584), (pitch, 584, 584, 1)).view(torch.float8_e4m3fn)

        ids = torch.full((b * sq, 1152), -1, dtype=torch.int32)
        row = torch.arange(b * sq)
        pos = (row % 36) * 32 + row % 32
        sample = row % count
        ids[row, pos] = (torch.where(pos < 128, 128, 64) - count + sample).int()
        main, extra = ids.view(b, sq, -1).split([128, 1024], dim=-1)
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, pool(128), None, None, 512, flash_mla.get_mla_metadata()[0], None,
            is_fp8_kvcache=True, indices=main.contiguous(),
            topk_length=torch.full((b,), 128, dtype=torch.int32),
            extra_k_cache=pool(64), extra_indices_in_kvcache=extra.contiguous(),
            extra_topk_length=torch.full((b,), 1024, dtype=torch.int32),
        )
        factors = torch.exp2(scales.float() - 127).repeat_interleave(64, dim=1)
        values = (codes.view(torch.float8_e4m3fn).float() * factors).to(out.dtype)
        expected = torch.cat([values, rope.expand(count, -1)], dim=1)[sample].view(b, sq, 1, 512)
        torch.testing.assert_close(out, expected.expand_as(out), atol=0, rtol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), atol=1e-6, rtol=0)


@pytest.mark.parametrize("b,extra_topk,sq", [(39, 512, 1), (312, 512, 1), (312, 1024, 1), (78, 512, 4)])
@torch.inference_mode()
def test_v4_fp8_decode_hs64_rescale(b, extra_topk, sq):
    """Near cancellation makes stale maxima and a missed O rescale visible."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 V4 FP8 decode")
    with _cuda_case(torch.bfloat16):
        q = torch.zeros(b, sq, 64, 512)
        q[..., 448] = 1
        score = 1.1015625

        def pool(width):
            storage = torch.zeros(2, width * 585, dtype=torch.uint8)
            rope = storage[0, :width * 576].view(width, 576)[:, 448:].view(torch.bfloat16)
            rope[0, 1] = 3
            rope[1, 0] = score
            rope[1, 1] = -1
            storage[:, width * 576:width * 584] = 127
            return storage[:, :width * 584].view(2, width, 1, 584).view(torch.float8_e4m3fn)

        # A single wave uses 512 threads and merges two K64 panels per update.
        # Place the new maximum in a later update or after a masked prefix.
        ids = torch.full((b, sq, 128 + extra_topk), -1, dtype=torch.int32)
        ids[:, :, 0] = 0
        positions = (128, 256, -1, -1) if b == 39 else (32, 64, 128, -1)
        for row, pos in enumerate(positions):
            ids[row::4, :, pos] = 1
        ids[3::4, :, 0] = -1
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, pool(128), None, None, 512, flash_mla.get_mla_metadata()[0], None,
            softmax_scale=1.0, is_fp8_kvcache=True, indices=ids[:, :, :128].contiguous(),
            topk_length=torch.full((b,), 128, dtype=torch.int32) if sq == 1 else None,
            extra_k_cache=pool(64), extra_indices_in_kvcache=ids[:, :, 128:].contiguous(),
            extra_topk_length=torch.full((b,), extra_topk, dtype=torch.int32) if sq == 1 else None,
        )
        weight = math.exp(score)
        expected = torch.full_like(out[..., 449], (3 - weight) / (1 + weight), dtype=torch.float32)
        expected[3::4] = -1
        expected_lse = torch.full_like(lse, math.log1p(weight))
        expected_lse[3::4] = score
        torch.testing.assert_close(out[..., 449].float(), expected, atol=3e-5, rtol=0)
        torch.testing.assert_close(lse, expected_lse, atol=2e-6, rtol=0)


@pytest.mark.parametrize("heads,dense,query", [
    (64, False, 1), (128, False, 1),
    (64, True, 2**32), (128, True, 2**32),
    # Finite maxima below -1e30 in the checked and dense paths.
    (128, False, -(2.0**72)), (128, True, -(2.0**104)),
])
@torch.inference_mode()
def test_v4_fp8_decode_rounded_peak(heads, dense, query):
    """The maximum must contribute exp2(0) even if its scaled value rounds down."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 V4 FP8 decode")
    with _cuda_case(torch.bfloat16):
        b = 312
        q = torch.zeros(b, 1, heads, 512)
        # Large KV scale exercises the checked path. Large Q keeps the
        # dense 128+1024 row eligible for the fast path with unit KV scale.
        q[..., 0] = query
        value = 1.25 if dense else 1.25 * 2**32
        scale = (1 + 2**-23) * math.log(2)

        def pool(width):
            # Two pages retain the padded pitch through view().
            raw = torch.zeros(2, width * 585, dtype=torch.uint8)
            raw[0, 0] = 0x3a  # E4M3 1.25
            raw[0, width * 576:width * 584] = 127
            raw[0, width * 576] = 127 if dense else 159
            return raw[:, :width * 584].view(2, width, 1, 584).view(torch.float8_e4m3fn)

        main = pool(128)
        indices = torch.full((b, 128), 0 if dense else -1, dtype=torch.int32)
        indices[:, 0] = 0
        lengths = torch.full((b,), 128, dtype=torch.int32)
        extra = pool(64) if dense else None
        ids = torch.zeros(b, 1024, dtype=torch.int32) if dense else None
        extra_lengths = torch.full_like(lengths, 1024) if dense else None
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, main, None, None, 512, flash_mla.get_mla_metadata()[0], None,
            softmax_scale=scale, is_fp8_kvcache=True, indices=indices[:, None], topk_length=lengths,
            extra_k_cache=extra, extra_indices_in_kvcache=ids[:, None] if dense else None,
            extra_topk_length=extra_lengths,
        )
        torch.testing.assert_close(out[..., 0].float(), torch.full_like(out[..., 0].float(), value), rtol=0, atol=0)
        assert out[..., 1:].count_nonzero() == 0
        rope = torch.zeros(1, 64, dtype=torch.float32)
        rope[:, :32] = 1
        packed_q = q.view(b, heads, 32, 16).transpose(1, 2).contiguous().view(b, heads, 512)
        data, sf, fused_lse = flash_mla.fused_norm_rope_attn_rope_cast.decode(
            False, 0., torch.zeros(b, dtype=torch.int32), False, 64, rope, heads // 8, 4096,
            False, False, False, packed_q, main, indices, scale, topk_length=lengths,
            extra_k_cache=extra, extra_indices_in_kvcache=ids, extra_topk_length=extra_lengths,
        )
        decoded = data.float() * sf
        assert torch.isfinite(decoded).all() and decoded.count_nonzero() == b * heads
        peak = decoded.amax(-1)
        torch.testing.assert_close(peak, torch.full_like(peak, value), rtol=2e-5, atol=0)
        expected = query * value * scale + (math.log(1152) if dense else 0)
        for result in (lse, fused_lse):
            torch.testing.assert_close(result, torch.full_like(result, expected), rtol=2e-6, atol=0)


@torch.inference_mode()
def test_v4_fp8_decode_h128_csa_rescale():
    """Dense K64 pairs, including the split head tail and the large-scale fallback."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 V4 FP8 decode")
    with _cuda_case(torch.bfloat16):
        b = 315
        q = torch.zeros(b, 1, 128, 512)
        q[..., 448] = 1
        score = 1.1015625

        def pool(width):
            storage = torch.zeros(2, width * 585, dtype=torch.uint8)
            data = storage[0, :width * 576].view(width, 576)
            rope = data[:, 448:].view(torch.bfloat16)
            rope[0, 1] = 3
            rope[1, 0] = score
            rope[1, 1] = -1
            rope[2, 0] = -128
            rope[3, 0] = 128
            data[3, 0] = 0x38  # E4M3 +1
            storage[:, width * 576:width * 584] = 127
            scales = storage[0, width * 576:width * 584].view(width, 8)
            scales[:, 7] = 255  # Unused byte
            scales[3, 0] = 135
            return storage[:, :width * 584].view(2, width, 1, 584).view(torch.float8_e4m3fn)

        # Suppress the background keys by score so the full row stays valid.
        ids = torch.full((b, 1, 1152), 2, dtype=torch.int32)
        ids[:, 0, 0] = 0
        for row, pos in enumerate((32, 64, 128, 1151)):
            ids[row::4, 0, pos] = 1
        ids[1, 0, 150] = 3
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, pool(128), None, None, 512, flash_mla.get_mla_metadata()[0], None,
            softmax_scale=1.0, is_fp8_kvcache=True, indices=ids[:, :, :128].contiguous(),
            topk_length=torch.full((b,), 128, dtype=torch.int32),
            extra_k_cache=pool(64), extra_indices_in_kvcache=ids[:, :, 128:].contiguous(),
            extra_topk_length=torch.full((b,), 1024, dtype=torch.int32),
        )
        # Within one K64 the PV operand rounds to BF16. Later maxima
        # rescale the prior FP32 accumulator before adding the next PV.
        p = math.exp(-score)
        rounded = float(torch.tensor(p, dtype=torch.bfloat16))
        expected = torch.full_like(out[..., 449], (3 * p - 1) / (1 + p), dtype=torch.float32)
        expected[::4] = (3 * rounded - 1) / (1 + p)
        expected[1] = 0
        expected_lse = torch.full_like(lse, math.log1p(math.exp(score)))
        expected_lse[1] = 128
        assert (out[1, ..., 0] == 256).all()
        torch.testing.assert_close(out[..., 449].float(), expected, atol=3e-5, rtol=0)
        torch.testing.assert_close(lse, expected_lse, atol=2e-6, rtol=0)


@torch.inference_mode()
def test_v41_fp8_decode_large_scales():
    """One live token per query, rotating through all ten 64-token tiles."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("V4.1 SM89 head-split decode")
    with _cuda_case(torch.bfloat16):
        b, sq = 26, 3
        q = torch.zeros(b, sq, 64, 512)
        cache = torch.zeros(1, 128, 1, 528, dtype=torch.uint8)
        # Mix signs, zeros and subnormals so this also checks the order of
        # column pairs after the four-lane transpose. Exclude E4M3 NaNs.
        codes = torch.arange(256, dtype=torch.uint8).repeat(2)
        codes[(codes & 0x7f) == 0x7f] = 0
        cache[0, 0, 0, :512] = codes
        cache[0, 0, 0, 512:] = torch.arange(127, 143, dtype=torch.uint8)
        cache = cache.view(torch.float8_e4m3fn)
        ids = torch.full((b * sq, 640), -1, dtype=torch.int32)
        row = torch.arange(b * sq)
        ids[row, (row % 10) * 64] = 0
        main, extra = ids.view(b, sq, 640).split([128, 512], dim=-1)
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, cache, None, None, 512, flash_mla.get_mla_metadata()[0], None,
            is_fp8_kvcache=True, indices=main.contiguous(),
            extra_k_cache=cache.view(2, 64, 1, 528),
            extra_indices_in_kvcache=extra.contiguous(),
        )
        scales = (2 ** torch.arange(16)).float().repeat_interleave(32)
        expected = (codes.view(torch.float8_e4m3fn).float() * scales).to(out.dtype)
        torch.testing.assert_close(out, expected.expand_as(out), atol=0, rtol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), atol=0, rtol=0)


@torch.inference_mode()
def test_v41_fp8_decode_256_window():
    """Check both pools, especially the tail of a flattened verify window."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("V4.1 SM89 head-split decode")
    with _cuda_case(torch.bfloat16):
        slots = [0, 63, 64, 127, 128, 129, 133, 143, 144, 191, 192, 193, 255]
        slots += [256 + 64 * i for i in range(8)] + [767]
        batch = 4 * len(slots)
        q = torch.zeros(batch, 1, 64, 512)
        cache = torch.zeros(1, 256, 1, 528, dtype=torch.uint8)
        extra = torch.zeros(8, 64, 1, 528, dtype=torch.uint8)
        # Different signs distinguish equal indices in the two physical pools.
        for pool, code in [(cache, 0x38), (extra, 0xb8)]:
            pool[0, 0, 0, :512] = code
            pool[0, 0, 0, 512:] = torch.arange(127, 143, dtype=torch.uint8)
        slot = torch.tensor(slots * 4)
        rows = torch.arange(batch)
        ids = torch.full((batch, 768), -1, dtype=torch.int32)
        scales = (2 ** torch.arange(16)).repeat_interleave(32)

        def check(expected, count, main_len=None, extra_len=None):
            out, lse = flash_mla.flash_mla_with_kvcache(
                q, cache.view(torch.float8_e4m3fn), None, None, 512,
                flash_mla.get_mla_metadata()[0], None, is_fp8_kvcache=True,
                indices=ids[:, None, :256], topk_length=main_len,
                extra_k_cache=extra.view(torch.float8_e4m3fn),
                extra_indices_in_kvcache=ids[:, None, 256:], extra_topk_length=extra_len,
            )
            expected = expected.view(batch, 1, 1, 1) * scales
            torch.testing.assert_close(out, expected.to(out.dtype).expand_as(out), atol=0, rtol=0)
            torch.testing.assert_close(lse, torch.full_like(lse, math.log(count)), atol=1e-6, rtol=0)

        ids[rows, slot] = 0
        # One live row. Both lengths must also mask positive indices just
        # beyond the window, including the case of an empty unused pool.
        main_len = torch.where(slot < 256, slot + 1, 0)
        extra_len = torch.where(slot >= 256, slot - 255, 0)
        for start, length, cap in [(0, main_len, 256), (256, extra_len, 512)]:
            valid = length < cap
            ids[rows[valid], start + length[valid]] = 0
        check(torch.where(slot < 256, 1, -1), 1, main_len.int(), extra_len.int())

        # A two-token row triggers probability refinement. The first
        # compressed pair can also be the last, so the residual and the
        # inverse normalizer must be live at the same time.
        ids.fill_(-1)
        ids[:, 256:258] = 0
        ids[1::2, 0] = 0
        main_len = (rows % 2).int()
        check(main_len - 1, 2, main_len, 2 - main_len)

        # Without length tensors, both sides of the pool boundary are live.
        ids.fill_(-1)
        ids[:, 255:257] = 0
        check(torch.zeros_like(rows), 2)


@torch.inference_mode()
def test_v41_fp8_decode_swa_tail():
    """The last two tiles of a long SWA row still use the main cache."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("V4.1 SM89 packed decode")
    with _cuda_case(torch.bfloat16):
        lengths = torch.tensor([1, 128, 129, 144, 145, 192, 193, 256] * 6, dtype=torch.int32)
        batch = lengths.numel()
        q = torch.zeros(batch, 2, 64, 512)
        cache = torch.zeros(2, 256, 1, 528, dtype=torch.uint8)
        cache[0, :, :, :512] = 0x38
        cache[1, :, :, :512] = 0xb8
        cache[..., 512:] = 127
        ids = torch.full((batch, 2, 256), -1, dtype=torch.int32)
        rows = torch.arange(batch)
        ids[rows, 0, lengths - 1] = 0
        ids[rows, 1, lengths - 1] = 511
        mask = lengths < 256
        ids[rows[mask], :, lengths[mask]] = 1
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, cache.view(torch.float8_e4m3fn), None, None, 512,
            flash_mla.get_mla_metadata()[0], None, is_fp8_kvcache=True,
            indices=ids, topk_length=lengths,
        )
        expected = torch.tensor([1., -1.], dtype=out.dtype).view(1, 2, 1, 1)
        torch.testing.assert_close(out, expected.expand_as(out), atol=0, rtol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), atol=0, rtol=0)


@pytest.mark.parametrize("batch,pad", [(1, 0), (77, 0), (78, 0), (79, 8)])
@torch.inference_mode()
def test_v41_shared_fp8_decode_output(batch, pad):
    """Check all fused stores for 256+512 inputs and the padded fallback."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("SM89 V4.1 dual-pool decode")
    with _cuda_case(torch.bfloat16):
        q = torch.zeros(batch, 64, 512)
        rope = torch.zeros(1, 64, dtype=torch.float32)
        rope[:, :32] = 1
        positions = torch.zeros(batch, dtype=torch.int32)
        # With Q=0, each row reads exactly one of two opposing values.
        # The padded page pitch also exercises the 8-byte offset variant.
        raw = torch.zeros(2, 256 * 528 + pad, dtype=torch.uint8)
        main = raw[:, :256 * 528].view(2, 256, 1, 528)
        extra = torch.zeros(1, 64, 1, 528, dtype=torch.uint8)
        # UE8M0 exponents 135 and 136 used to overflow the packed BF16
        # scale on the fallback path, even for these finite values.
        for pool, code, scale in [(main, 0x38, 135), (extra, 0xb8, 136)]:
            pool[..., :512] = code
            pool[..., 512:] = scale
        ids = torch.full((batch, 768), -1, dtype=torch.int32)
        ids[0::2, 255] = 256
        ids[1::2, 256] = 0
        expected = torch.where(torch.arange(batch) % 2 == 0, 256., -512.)[:, None, None].float()
        # Give each 4096-value group a different peak. The last group
        # exercises the scale floor and the zero-normalizer path.
        sink = torch.arange(8, dtype=torch.float32).log()
        sink[-1] = torch.inf
        channel_ref = expected * torch.sigmoid(-sink).view(1, 8, 1)
        for channels in (0, 32, 4096):
            block = channels == 32
            out, sf, lse = flash_mla.fused_norm_rope_attn_rope_cast.decode(
                enable_q_norm=False, rms_norm_eps=0., token_positions=positions,
                is_rope_neox_style=False, rope_dim=64, cos_sin_cache=rope,
                n_wv_group=8, num_per_channels=channels, use_tma_aligned_col_major_sf=block,
                round_sf=block, use_packed_ue8m0=block, q=q, sm_scale=512 ** -0.5,
                attn_sink=sink.repeat_interleave(8) if channels == 4096 else None,
                k_cache=main.view(torch.float8_e4m3fn), indices_in_kvcache=ids[:, :256],
                extra_k_cache=extra.view(torch.float8_e4m3fn), extra_indices_in_kvcache=ids[:, 256:],
            )
            if block:
                exp = sf.contiguous().view(torch.uint8).float() - 127
                values = out.float() * torch.exp2(exp).repeat_interleave(32, dim=-1)
            elif channels == 4096:
                assert sf.shape == (batch, 8, 1) and sf.dtype == torch.float32 and sf.is_contiguous()
                ref_sf = channel_ref.abs().clamp_min(1e-4) / 448
                torch.testing.assert_close(sf, ref_sf, atol=0, rtol=1e-5)
                values = out.float() * sf
            else:
                assert sf is None
                values = out.float()
            ref = channel_ref if channels == 4096 else expected
            torch.testing.assert_close(values, ref.expand_as(values), atol=0, rtol=1e-5 if channels == 4096 else 0)
            torch.testing.assert_close(lse, torch.zeros_like(lse), atol=0, rtol=0)


@torch.inference_mode()
def _check_dense(*, dtype, b, s_q, s_k, h_q, block_size, is_causal, separated_pages=False):
    torch_dtype = DTYPES[dtype]
    with _cuda_case(torch_dtype):
        p = _dense.TestParam(
            b=b, s_q=s_q, s_k=s_k, is_varlen=False, is_causal=is_causal,
            test_performance=False, block_size=block_size, h_q=h_q, seed=0,
        )
        cache_seqlens, q, block_table, blocked_k = _dense.generate_test_data(p)
        assert q.dtype == blocked_k.dtype == torch_dtype
        assert torch.all(cache_seqlens == p.s_k).item()
        if separated_pages:
            # Preserve logical KV values but fix their physical pages to [3, 1].
            # Page 1 has 6 valid tokens and a NaN tail; other pages stay poisoned.
            assert p.b == 1 and p.s_k == 38 and p.block_size == 32
            valid_pages = blocked_k[block_table[0, :2]].clone()
            blocked_k.fill_(float("nan"))
            blocked_k[3].copy_(valid_pages[0])
            blocked_k[1].copy_(valid_pages[1])
            block_table.fill_(2147480000)
            block_table[0, :2] = torch.tensor([3, 1], dtype=torch.int32)

        metadata, num_splits = flash_mla.get_mla_metadata()
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, blocked_k, block_table, cache_seqlens, p.dv,
            metadata, num_splits, causal=p.is_causal,
        )
        torch.cuda.synchronize()
        out_ref, lse_ref = _dense.reference_torch(
            cache_seqlens, block_table, q, blocked_k, p.dv, p.is_causal,
        )
        assert torch.isfinite(out).all().item()
        assert torch.isfinite(lse).all().item()
        # Match the existing dense test's numerical criteria.
        assert kk.check_is_allclose(
            "out", out, out_ref, abs_tol=8e-4, rel_tol=2.01 / 128,
            cos_diff_tol=5e-6,
        )
        assert kk.check_is_allclose(
            "lse", lse, lse_ref, abs_tol=1e-6, rel_tol=8.01 / 65536,
        )


@torch.inference_mode()
def _check_sparse_prefill(*, dtype, s_q, s_kv, topk, h_q, h_kv, d_qk, d_v):
    torch_dtype = DTYPES[dtype]
    with _cuda_case(torch_dtype):
        p = _lib.TestParam(
            s_q=s_q, s_kv=s_kv, topk=topk, h_q=h_q, h_kv=h_kv,
            d_qk=d_qk, d_v=d_v, seed=0, num_runs=0, is_fp8=False,
        )
        q = torch.randn(p.s_q, p.h_q, p.d_qk, dtype=torch_dtype).div_(10)
        kv = torch.randn(p.s_kv, p.h_kv, p.d_qk, dtype=torch_dtype).div_(10)
        # Unique, valid indices per query, including the end of the KV cache.
        # Avoid the legacy generator's Sq x Sk random matrix and topk operation.
        starts = torch.arange(p.s_q, dtype=torch.int32).unsqueeze(1) * 17
        offsets = torch.arange(p.topk, dtype=torch.int32).unsqueeze(0)
        indices = ((starts + offsets) % p.s_kv).unsqueeze(1).contiguous()
        assert (p.s_q - 1) * q.stride(0) > 2**31 - 1
        t = _lib.Testcase(
            p=p, q=q, kv=kv, indices=indices, sm_scale=0.5,
            # The shared reference does not use the backward-only dOut field.
            dOut=torch.empty(0), attn_sink=None, topk_length=None,
        )
        out, max_logits, lse = _lib.run_flash_mla_sparse_fwd(p, t, False)
        torch.cuda.synchronize()
        assert out.shape == (p.s_q, p.h_q, p.d_v)
        assert max_logits.shape == lse.shape == (p.s_q, p.h_q)

        # At 128 queries, gathered FP32 KV is 576 MiB instead of 132.8 GiB.
        for start in range(0, p.s_q, 128):
            end = min(start + 128, p.s_q)
            chunk_p = replace(p, s_q=end - start)
            chunk_t = replace(t, p=chunk_p, q=q[start:end], indices=indices[start:end])
            ref_bf16, ref_fp32, ref_max_logits, ref_lse = _ref.ref_sparse_attn_fwd(chunk_p, chunk_t)
            for value in (out[start:end], max_logits[start:end], lse[start:end]):
                assert torch.isfinite(value).all().item(), f"nonfinite rows {start}:{end}"
            # Use upstream tolerances per chunk, including the cosine check.
            # Each chunk must pass; errors in a few rows cannot be averaged away.
            assert kk.check_is_allclose(
                f"out[{start}:{end}]", out[start:end].float(), ref_fp32,
                abs_tol=8e-4, rel_tol=3.01 / 128, cos_diff_tol=7e-6,
            )
            assert kk.check_is_allclose(
                f"max_logits[{start}:{end}]", max_logits[start:end], ref_max_logits,
                abs_tol=1e-6, rel_tol=2.01 / 65536,
            )
            assert kk.check_is_allclose(
                f"lse[{start}:{end}]", lse[start:end], ref_lse,
                abs_tol=1e-6, rel_tol=2.01 / 65536,
            )
            del ref_bf16, ref_fp32, ref_max_logits, ref_lse, chunk_t


@torch.inference_mode()
def _check_v32_decode_replay(*, b, s_q, expect_unsplit=False):
    device_name = torch.cuda.get_device_name().upper()
    if not any(device in device_name for device in ("M890", "810E")):
        pytest.skip("Requires the M890 or 810E legacy packed V3.2 path")

    with _cuda_case(torch.bfloat16):
        p = _lib.RawTestParamForDecode(
            b=b, h_q=64, s_q=s_q, h_kv=1, s_kv=4096, is_varlen=False,
            topk=2048, is_fp8=True, enable_attn_sink=False, num_runs=0, seed=470,
        ).to_test_param()
        operands = _lib.generate_testcase_for_decode(p)
        schedule, splits = flash_mla.get_mla_metadata()

        def decode():
            return _lib.run_flash_mla_decode(p, operands, schedule, splits)

        out, lse = decode()
        if expect_unsplit:
            # The default scheduler must assign every KV row to one partition.
            assert torch.all(torch.diff(schedule.num_splits) == 1).item()
        expected_out, expected_lse = out.clone(), lse.clone()
        ref_out, ref_lse = _ref.ref_sparse_attn_decode(p, operands)
        assert kk.check_is_allclose(
            "out", expected_out, ref_out, abs_tol=1e-3, rel_tol=2.01 / 128,
            cos_diff_tol=5e-6,
        )
        assert kk.check_is_allclose(
            "lse", expected_lse, ref_lse, abs_tol=1e-6, rel_tol=8.01 / 65536,
        )

        for _ in range(32):
            out, lse = decode()
            assert torch.equal(lse, expected_lse)
            assert torch.equal(out, expected_out)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, lse = decode()
        for _ in range(32):
            graph.replay()
            assert torch.equal(lse, expected_lse)
            assert torch.equal(out, expected_out)


@pytest.mark.parametrize("heads", [48, 96])
@torch.inference_mode()
def test_v32_extra_kv_decode_replay(heads):
    """Replay partial head and index tiles with an exact-sized per-head sink."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 packed V3.2 decode")
    with _cuda_case(torch.bfloat16):
        layout = quant.FP8KVCacheLayout.V32_FP8Sparse
        q = torch.zeros(2, 1, heads, 576)
        main = quant.quantize_k_cache(torch.ones(2, 64, 1, 576), layout)
        extra = quant.quantize_k_cache(torch.full((2, 32, 1, 576), 2.0), layout)
        ids = torch.arange(65, dtype=torch.int32).expand(2, 1, -1)
        sink = torch.linspace(0, 5, heads, dtype=torch.float32)
        lengths = torch.tensor([[65, 63], [0, 64]], dtype=torch.int32)

        def decode():
            return flash_mla.flash_mla_with_kvcache(
                q, main, None, None, 512, flash_mla.FlashMLASchedMeta(),
                is_fp8_kvcache=True, indices=ids, attn_sink=sink,
                extra_k_cache=extra, extra_indices_in_kvcache=ids[..., :64],
                topk_length=lengths[:, 0], extra_topk_length=lengths[:, 1],
                enable_batch_invariant=True,
            )

        decode()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, lse = decode()
        for values in ([[65, 63], [0, 64]], [[1, 64], [65, 0]]):
            lengths.copy_(torch.tensor(values, dtype=torch.int32))
            graph.replay()
            n, m = lengths.float().split(1, dim=1)
            mean = (n + 2 * m) / (n + m + sink.exp())
            torch.testing.assert_close(out.float(), mean[:, None, :, None].expand_as(out),
                                       atol=0.015, rtol=0)
            torch.testing.assert_close(lse, (n + m).log().unsqueeze(-1).expand_as(lse),
                                       atol=0.004, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_supplemental(case):
    if case.kind == "dense":
        _check_dense(**case.params)
    elif case.kind == "sparse_decode_replay":
        _check_v32_decode_replay(**case.params)
    else:
        _check_sparse_prefill(**case.params)


@pytest.mark.parametrize("topk", [0, 65])
@torch.inference_mode()
def test_v32_h128_fused_prefill(topk):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 fused prefill")

    with _cuda_case(torch.bfloat16):
        # Constant Q is unchanged by the native 16-channel Q permutation.
        h_q, d_qk = 128, 576
        repeats = 11 if topk else 1
        s_q = 4 * repeats
        q = torch.ones((s_q, h_q, d_qk))
        kv = torch.empty((3, 1, d_qk + 8))[..., :d_qk]
        kv[0].fill_(2.0)
        kv[1].fill_(4.0)
        kv[2].fill_(float("nan"))
        kv[0, :, 512:] = 0.0
        kv[1, :, 512:] = -8.0

        indices = torch.full((4, 1, topk), -1, dtype=torch.int32)
        if topk:
            # Zero length, all invalid, masked tail, and a valid second tile.
            indices[0, 0, 0] = 2
            indices[2:, 0, 0] = 0
            indices[2, 0, 64] = 2
            indices[3, 0, 64] = 1
        lengths = torch.tensor([0, topk, min(topk, 64), topk], dtype=torch.int32)
        rope = torch.zeros((1, 64), dtype=torch.float32)
        rope[:, :32] = 1.0

        out, sf, max_logits, lse = flash_mla.fused_norm_rope_attn_rope_cast.prefill(
            False, 0.0, torch.zeros(s_q, dtype=torch.int32), False, 64, rope,
            h_q // 8, 4096, False, False, False,
            q, kv, indices.repeat(repeats, 1, 1), sm_scale=1.0 / 512,
            topk_length=lengths.repeat(repeats),
        )

        assert out.dtype == torch.float8_e4m3fn
        assert sf is not None and sf.dtype == torch.float32
        assert sf.shape == (s_q, h_q // 8, 1)
        decoded = out.float() * sf

        # The last 64 D576 channels contribute to logits but not to V.
        second_logit = 3.0
        first_weight = math.exp(2.0 - second_logit)
        expected_out = [0.0, 0.0, 2.0, (2.0 * first_weight + 4.0) / (first_weight + 1.0)]
        expected_max = [-math.inf, -math.inf, 2.0, second_logit]
        expected_lse = [math.inf, math.inf, 2.0, second_logit + math.log1p(first_weight)]
        if topk == 0:
            expected_out, expected_max, expected_lse = [0.0] * 4, [-math.inf] * 4, [math.inf] * 4

        torch.testing.assert_close(
            decoded, decoded.new_tensor(expected_out).repeat(repeats)[:, None, None].expand_as(decoded),
            atol=0.0, rtol=8e-3,
        )
        for actual, expected in [(max_logits, expected_max), (lse, expected_lse)]:
            torch.testing.assert_close(
                actual, actual.new_tensor(expected).repeat(repeats)[:, None].expand_as(actual),
                atol=1e-5, rtol=1e-5,
            )


@pytest.mark.parametrize("heads,rows,width,offset", [
    (64, 39, 193, 0), (64, 40, 128, 0), (64, 79, 640, 0),
    (64, 83, 1025, 0), (64, 80, 1280, 0), (64, 81, 2047, 0), (64, 117, 2048, 0),
    (128, 19, 128, 0), (128, 39, 193, 0), (128, 41, 2048, 0), (128, 117, 2048, 0),
    (64, 40, 193, 1), (64, 512, 128, 2), (64, 80, 2048, 3),
])
def test_v32_fused_prefill_replay(heads, rows, width, offset):
    _check_v32_prefill_replay(heads, rows, width, fused=True, offset=offset)


@pytest.mark.parametrize("heads,rows,width", [
    (64, 39, 193), (64, 40, 128), (64, 79, 640), (64, 83, 1025), (64, 117, 2048),
    (128, 19, 128), (128, 39, 193), (128, 41, 2048), (128, 117, 2048),
])
def test_v32_sparse_prefill_replay(heads, rows, width):
    _check_v32_prefill_replay(heads, rows, width, fused=False)


@torch.inference_mode()
def _check_v32_prefill_replay(heads, rows, width, *, fused, offset=0):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 WIPC prefill")

    with _cuda_case(torch.bfloat16):
        # Two requests share a packed KV tensor. The second starts with no prefix.
        split = rows // 2 + 1
        kv_rows = width + rows
        kv = torch.randn(kv_rows, 1, 576) / 4
        q = torch.randn(rows, heads, 576) / 4
        positions = torch.arange(rows, dtype=torch.int32)
        positions[:split] += width
        positions[split:] -= split
        ends = width + torch.arange(rows, dtype=torch.int32)
        ids = ends[:, None] - torch.arange(width - 1, -1, -1, dtype=torch.int32)
        ids[split:] = (width + split) + torch.arange(width, dtype=torch.int32)
        lengths = (positions + 1).clamp_max(width)
        lengths[0] = 0
        ids[1].fill_(-1)
        if width > 1024:
            # Holes and trailing padding must not hide an isolated valid key.
            # Exercise each 64-key block and the prefix before the last 1024.
            ids[2:19].fill_(-1)
            for block in range(16):
                ids[2 + block, width - 1024 + 64 * block] = 3
            ids[18, 0] = 7
            ids[19, 63:] = -1
            ids[19, -2] = 5
        ids[split + 1:, 1] = kv_rows
        sink = torch.randn(heads, dtype=torch.float32)
        if fused:
            packed_q = q.view(rows, heads, 36, 16).transpose(1, 2).contiguous().view_as(q)
            phase = torch.arange(kv_rows, dtype=torch.float32)[:, None] * torch.arange(32)[None, :] / 32
            cache = torch.empty(kv_rows * 64 + offset, dtype=torch.float32)[offset:].view(kv_rows, 64)
            cache.copy_(torch.cat((phase.cos(), phase.sin()), dim=1))

        def call(indices=ids, topk_length=lengths):
            if not fused:
                return flash_mla.flash_mla_sparse_fwd(
                    q, kv, indices[:, None], sm_scale=576**-0.5, attn_sink=sink, topk_length=topk_length,
                )
            return flash_mla.fused_norm_rope_attn_rope_cast.prefill(
                False, 0., positions, False, 64, cache, heads // 8, 4096, False, False, False,
                packed_q, kv, indices[:, None], sm_scale=576**-0.5, attn_sink=sink, topk_length=topk_length,
            )

        def verify(result):
            if fused:
                packed, sf, maximum, lse = result
                out = (packed.float() * sf).reshape(rows, heads // 8, 16, 8, 32)
                out = out.transpose(2, 3).reshape(rows, heads, 512)
                ref_q = q.float()
                cos, sin = cache[positions.long()].unsqueeze(1).chunk(2, dim=-1)
                a, b = ref_q[..., 512::2].clone(), ref_q[..., 513::2].clone()
                ref_q[..., 512::2] = torch.addcmul(-b * sin, a, cos)
                ref_q[..., 513::2] = torch.addcmul(b * cos, a, sin)
            else:
                out, maximum, lse = result
                ref_q = q
            for start in range(0, rows, 32):
                sl = slice(start, start + 32)
                p = _lib.TestParam(len(q[sl]), kv_rows, width, h_q=heads, d_qk=576, is_fp8=False)
                t = _lib.Testcase(p, torch.empty(0), ref_q[sl].bfloat16(), kv, ids[sl, None],
                                  576**-0.5, sink, lengths[sl])
                _, ref, ref_max, ref_lse = _ref.ref_sparse_attn_fwd(p, t)
                torch.testing.assert_close(maximum[sl], ref_max, atol=5e-4, rtol=1e-4)
                torch.testing.assert_close(lse[sl], ref_lse, atol=5e-4, rtol=1e-4)
                if fused:
                    error = (out[sl] - ref).flatten(1).norm(dim=1)
                    assert (error <= 0.045 * ref.flatten(1).norm(dim=1)).all()
                else:
                    assert kk.check_is_allclose(
                        "out", out[sl].float(), ref, abs_tol=8e-4, rel_tol=3.01 / 128, cos_diff_tol=7e-6,
                    )

        # The same causal data can be supplied with an explicit length or -1 padding.
        padded = ids.masked_fill(torch.arange(width)[None, :] >= lengths[:, None], -1)
        verify(call(padded, None))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = call()
            implicit = call(padded, None) if heads == 64 and width > 1024 else None
        for _ in range(2):
            graph.replay()
            verify(replay)
            if implicit is not None:
                for actual, expected in zip(implicit, replay):
                    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            for actual, expected in zip(replay, call()):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            # Reverse one full row while preserving its set of valid keys.
            ids[rows // 2].copy_(ids[rows // 2].flip(0))
            lengths[0] = width
            positions[0] = 3
            if implicit is not None:
                # Replay with a different suffix length at the same address.
                padded[0].copy_(ids[0])
                padded[rows // 2].copy_(ids[rows // 2])


@pytest.mark.parametrize("with_sink", [False, True])
@torch.inference_mode()
def test_v32_fused_prefill_fixed256(with_sink):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 fused prefill")

    with _cuda_case(torch.bfloat16):
        # A zero softmax scale selects the fixed-width fallback on 39-SM devices.
        rows, heads, width = 512, 64, 256
        q = torch.ones(rows, heads, 576)
        kv = torch.ones(width, 1, 576)
        kv[::2] *= 3
        ids = torch.arange(width, dtype=torch.int32).repeat(rows, 1, 1)
        cache = torch.zeros(1, 64, dtype=torch.float32)
        cache[:, :32] = 1
        sink = torch.full((heads,), math.log(width), dtype=torch.float32) if with_sink else None
        out, sf, maximum, lse = flash_mla.fused_norm_rope_attn_rope_cast.prefill(
            False, 0., torch.zeros(rows, dtype=torch.int32), False, 64, cache,
            heads // 8, 4096, False, False, False, q, kv, ids, sm_scale=0., attn_sink=sink,
        )
        torch.testing.assert_close(maximum, torch.zeros_like(maximum))
        torch.testing.assert_close(lse, torch.full_like(lse, math.log(width)))
        expected = 1.0 if with_sink else 2.0
        torch.testing.assert_close(out.float() * sf, torch.full_like(out, expected, dtype=torch.float32),
                                   atol=0., rtol=8e-3)


@pytest.mark.parametrize("heads", [24, 12, 6])
@pytest.mark.parametrize("sk", [0, 1, 2049])
@torch.inference_mode()
def test_v32_small_heads_prefill_bounds(heads, sk):
    """The final query has no following storage to absorb padded head stores."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 sparse attention")
    with _cuda_case(torch.bfloat16):
        sq = 1 if sk <= 1 else 81
        q = torch.ones(sq, heads, 576)
        kv = torch.ones(sk, 1, 576)
        ids = torch.full((sq, 1, 2048), -1, dtype=torch.int32)
        if sk:
            ids[::2, 0, -1] = sk - 1
        storage = torch.full((sq * heads + 128, 512), -123.)
        out = storage[64:-64].view(sq, heads, 512)
        value, maximum, lse = flash_mla.flash_mla_sparse_fwd(q, kv, ids, 1., out=out)
        assert value.data_ptr() == out.data_ptr()
        assert (storage[:64] == -123.).all() and (storage[-64:] == -123.).all()
        expected = torch.zeros_like(out)
        expected_max = torch.full_like(maximum, -math.inf)
        expected_lse = torch.full_like(lse, math.inf)
        if sk:
            expected[::2] = 1
            expected_max[::2] = expected_lse[::2] = 576
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(maximum, expected_max, atol=1e-4, rtol=0)
        torch.testing.assert_close(lse, expected_lse, atol=1e-4, rtol=0)


@pytest.mark.parametrize("heads", [96, 48, 24, 12, 6])
@pytest.mark.parametrize("sq,sk", [(24, 194), (81, 2081), (121, 8744)])
@torch.inference_mode()
def test_v32_partial_heads_sparse_prefill(heads, sq, sk):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 sparse attention")
    with _cuda_case(torch.bfloat16):
        p = _lib.TestParam(sq, sk, 2048, h_q=heads, d_qk=576, is_fp8=False, num_runs=0)
        q = torch.randn(sq, heads, p.d_qk) / 10
        kv = torch.randn(sk, 1, p.d_qk) / 10
        # The short case has 171..194 live keys. Longer cases include
        # an empty row and a lone key in the last tile.
        ends = torch.arange(sk - sq + 1, sk + 1, dtype=torch.int32)[:, None]
        ids = (ends - p.topk).clamp_min(0) + torch.arange(p.topk, dtype=torch.int32)
        ids.masked_fill_(ids >= ends, -1)
        if sk > 2 * p.topk:
            # On 39 SMs, consecutive waves alternate between full rows and
            # partial rows near KV bank boundaries. H96 also changes head tile.
            ids = torch.randint(sk, ids.shape, dtype=torch.int32)
            ids[::3, 3::17] = -1
            for row, length in enumerate((63, 64, 65, 127, 128, 129, 191, 192, 193)):
                ids[39 + row::39, length:] = -1
        if sk > p.topk:
            ids[0].fill_(-1)
            ids[1, :-1] = -1
            ids[1, -1] = sk - sq + 1
        t = _lib.Testcase(p, torch.empty(0), q, kv, ids[:, None], p.d_qk**-0.5, None, None)
        _check_v32_partial_prefill(t)


def _check_v32_partial_prefill(t):
    out, maximum, lse = _lib.run_flash_mla_sparse_fwd(t.p, t, False)
    _, expected, expected_max, expected_lse = _ref.ref_sparse_attn_fwd(t.p, t)
    assert out.dtype == torch.bfloat16
    assert kk.check_is_allclose(
        "out", out.float(), expected, abs_tol=8e-4, rel_tol=3.01 / 128, cos_diff_tol=7e-6,
    )
    for name, actual, target in [("max_logits", maximum, expected_max), ("lse", lse, expected_lse)]:
        assert kk.check_is_allclose(name, actual, target, abs_tol=1e-6, rel_tol=2.01 / 65536)


@torch.inference_mode()
def _run_v32_partial_swa():
    def check(heads, width, *, offset=0, scale=576**-0.5, fixed=False):
        # Cross multiple 39-SM waves with short, empty and full rows.
        rows = 80 if width == 192 else 8
        p = _lib.TestParam(rows, rows + width, width, h_q=heads, d_qk=576, is_fp8=False, num_runs=0)
        q = torch.randn(rows * heads * 576 + offset).div_(10)[offset:].view(rows, heads, 576)
        kv = torch.randn(p.s_kv, 1, 576).div_(10)
        ids = torch.arange(rows, dtype=torch.int32)[:, None] + torch.arange(width, dtype=torch.int32)
        ids[:, 7::17] = -1
        ids[-1].fill_(-1)
        lengths = None
        if not fixed:
            # Leave valid indices past the live prefix. The stride-2 view has
            # zeroes between lengths to expose accidental unit-stride reads.
            lengths = torch.tensor([0, 1, 63, 64, min(65, width), width - 1, width, width],
                                   dtype=torch.int32).repeat(rows // 8)
            if width == 192:
                lengths = torch.stack((lengths, torch.zeros_like(lengths)), dim=1)[:, 0]
        _check_v32_partial_prefill(_lib.Testcase(p, torch.empty(0), q, kv, ids[:, None], scale, None, lengths))

    with _cuda_case(torch.bfloat16):
        for heads in (16, 32):
            for width in (64, 192, 1024):
                check(heads, width)
            check(heads, 192, fixed=True)
        # A contiguous view with an offset fails the WIPC alignment check.
        check(16, 64, offset=1)
        check(32, 192, offset=1)
        check(32, 192, scale=0.)
        check(16, 64, scale=-0.125)
        check(24, 2048, fixed=True)
        check(24, 1024)
        # The opt-in must not extend the legacy H24 schedule to K64.
        with pytest.raises(RuntimeError, match="divisible by 128"):
            check(24, 64)


@pytest.mark.parametrize("enabled", [False, True])
def test_v32_partial_swa_prefill(enabled):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 sparse attention")
    # WIPC caches the environment flag on first use in each process.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    flag = "FLASHMLA_SM89_WIPC_PARTIAL_SWA"
    if enabled:
        env[flag] = "1"
    else:
        env.pop(flag, None)
    script = f"import runpy; runpy.run_path({__file__!r})['_run_v32_partial_swa']()"
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("heads", [96, 48, 24, 12, 6])
@pytest.mark.parametrize("sk", [24575, 24576, 31009])
@torch.inference_mode()
def test_v32_partial_heads_prefill_pv_layout_and_rescale(heads, sk):
    """Exercise all V columns and force a new maximum in different KV tiles."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 sparse attention")
    with _cuda_case(torch.bfloat16):
        sq = 81
        q = torch.zeros(sq, heads, 576)
        kv = torch.zeros(sk, 1, 576)
        ids = torch.full((sq, 1, 2048), -1, dtype=torch.int32)
        # A logit gap of 64 makes the selected positive values exact in BF16.
        # Different head groups rescale at different stages of the PV pipeline.
        cols = torch.arange(512, dtype=torch.int32)
        for group, slot in enumerate((0, 4 * 64, 2047)):
            q[:, group::3, 512 + group] = 24
            kv[group, 0, 512 + group] = 64
            kv[group, 0, :512] = (cols * (group + 1) + group * 17) % 127 + 1
            ids[:, 0, slot] = group
        out, maximum, lse = flash_mla.flash_mla_sparse_fwd(q, kv, ids, 1.0 / 24)
        expected = kv[torch.arange(heads) % 3, 0, :512].expand(sq, -1, -1)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        for stat in (maximum, lse):
            torch.testing.assert_close(stat, torch.full_like(stat, 64), atol=1e-5, rtol=0)


@pytest.mark.parametrize("heads", [96, 48])
@pytest.mark.parametrize("sq", [1, 3, 4, 5, 6, 8])
@torch.inference_mode()
def test_v32_partial_heads_sparse_decode(heads, sq):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 sparse attention")
    with _cuda_case(torch.bfloat16):
        p = _lib.RawTestParamForDecode(
            b=2, h_q=heads, s_q=sq, h_kv=1, s_kv=4097, is_varlen=True,
            topk=2048, is_fp8=True, enable_attn_sink=False, num_runs=0,
        ).to_test_param()
        page = p.decode.block_size
        lengths = torch.tensor([2000, p.s_kv], dtype=torch.int32)
        table = torch.randperm(2 * kk.cdiv(p.s_kv, page), dtype=torch.int32).view(2, -1)
        kv = torch.randn(table.numel(), page, 1, p.d_qk) / 10
        q = torch.randn(2, sq, heads, p.d_qk).clamp_(-1, 1)
        # Sparse decode encodes causality in the indices. Mix -1 padding
        # and a full 2048-token window across shuffled physical pages.
        ends = lengths[:, None, None] - sq + torch.arange(1, sq + 1, dtype=torch.int32)[None, :, None]
        ids = (ends - p.topk).clamp_min(0) + torch.arange(p.topk, dtype=torch.int32)
        ids.masked_fill_(ids >= ends, -1)
        slots = quant.abs_indices2indices_in_kvcache(ids, table, page)
        scope = _lib.KVScope(p, lengths, table, kv, ids, slots, None)
        scope.quant_and_dequant_()
        packed = scope.get_kvcache_for_flash_mla().contiguous()
        t = _lib.TestcaseForDecode(p, q, None, p.d_qk**-0.5, scope, None)
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, packed, table, lengths, p.d_v, *flash_mla.get_mla_metadata(),
            is_fp8_kvcache=True, indices=slots,
        )
        expected, expected_lse = _ref.ref_sparse_attn_decode(p, t)
        assert kk.check_is_allclose(
            "out", out, expected, abs_tol=1e-3, rel_tol=2.01 / 128, cos_diff_tol=5e-6,
        )
        assert kk.check_is_allclose("lse", lse, expected_lse, abs_tol=1e-6, rel_tol=8.01 / 65536)


@pytest.mark.parametrize("heads", [96, 48])
@pytest.mark.parametrize("b,sq", [
    (1, 1), (20, 5), (4, 5), (7, 6), (8, 5), (13, 4),
    (13, 3), (9, 6), (59, 1), (10, 6), (8, 8), (13, 5), (11, 6),
    (13, 6), (16, 8), (97, 1), (66, 3), (65, 6),
])
@torch.inference_mode()
def test_v32_partial_heads_sparse_decode_waves(heads, b, sq):
    """Exercise a single query, a full wave, and H96 and H48 split tails on 39 SMs."""
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 sparse attention")
    with _cuda_case(torch.bfloat16):
        layout = quant.FP8KVCacheLayout.V32_FP8Sparse
        packed = quant.quantize_k_cache(torch.randn(2, 64, 1, 576) / 10, layout).contiguous()
        # Keep the first two pages live. A larger arena exercises the long
        # cache schedule even when a wave boundary cuts through a batch.
        if b * sq >= 39 and b != 7:
            packed = packed.repeat((b * 32, 1, 1, 1))
        # Share two KV pages and put one live key in each 64-token tile.
        # The reference only needs to gather the 32 live keys per query.
        rows = torch.arange(b * sq, dtype=torch.int32)[:, None]
        keys = (rows + torch.arange(32, dtype=torch.int32)) % 128
        slots = torch.full((b * sq, 2048), -1, dtype=torch.int32)
        slots[:, ::65] = keys
        live = quant.dequantize_k_cache(packed[:2], layout).view(-1, 576)[keys.long()].float()

        guarded = torch.full((b * sq * heads + 128, 512), -123.0)
        out = guarded[64:-64].view(b, sq, heads, 512)
        metadata = flash_mla.get_mla_metadata()
        for _ in range(2):
            q = torch.randn(b, sq, heads, 576).clamp_(-1, 1)
            out.fill_(float("nan"))
            actual, lse = flash_mla.flash_mla_with_kvcache(
                q, packed, None, None, 512, *metadata, is_fp8_kvcache=True,
                indices=slots.view(b, sq, 2048), out=out,
            )
            assert actual.data_ptr() == out.data_ptr()
            assert (guarded[:64] == -123).all() and (guarded[-64:] == -123).all()
            scores = q.flatten(0, 1).float() @ live.transpose(1, 2) / 24
            expected = (scores.softmax(-1) @ live[..., :512]).view_as(out).bfloat16()
            expected_lse = scores.logsumexp(-1).view(b, sq, heads).transpose(1, 2)
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2.01 / 128)
            torch.testing.assert_close(lse, expected_lse, atol=1e-6, rtol=8.01 / 65536)
