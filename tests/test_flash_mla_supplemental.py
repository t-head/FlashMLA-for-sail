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
import random

import pytest
import torch

import flash_mla
import kernelkit as kk
import lib as _lib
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
    _check_prefill_replay(heads, rows, width, d_qk=576, channels=4096, offset=offset)


@pytest.mark.parametrize("heads,rows,width", [
    (64, 39, 193), (64, 40, 128), (64, 79, 640), (64, 83, 1025), (64, 117, 2048),
    (128, 19, 128), (128, 39, 193), (128, 41, 2048), (128, 117, 2048),
])
def test_v32_sparse_prefill_replay(heads, rows, width):
    _check_prefill_replay(heads, rows, width, d_qk=576)


@pytest.mark.parametrize("heads,rows,width", [
    (64, 23, 128), (64, 40, 128), (64, 257, 256),
    (64, 512, 128), (64, 79, 640), (128, 41, 193), (128, 79, 1152), (128, 41, 8320),
])
@pytest.mark.parametrize("channels", [None, 32, 4096], ids=["sparse", "block32", "channel4096"])
def test_v4_prefill_replay(heads, rows, width, channels):
    _check_prefill_replay(heads, rows, width, d_qk=512, channels=channels)


@pytest.mark.parametrize("with_lengths", [True, False], ids=["variable", "fixed"])
@torch.inference_mode()
def test_v4_h64_prefill_grouped_query_tail(with_lengths):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 WIPC prefill")

    with _cuda_case(torch.bfloat16):
        # Cross the grouping threshold with a partial final wave. Only
        # variable lengths use grouped scheduling. Fixed lengths must keep
        # the per-CE row assignment even above the threshold.
        rows, width = 4097, 193
        q = torch.randn(rows, 64, 512) / 4
        kv = torch.randn(257, 1, 512) / 4
        ids = torch.randint(-1, len(kv), (rows, 1, width), dtype=torch.int32)
        lengths = torch.randint(0, width + 1, (rows,), dtype=torch.int32)
        lengths[-5:] = torch.tensor([193, 0, 64, 129, 192], dtype=torch.int32)

        def run(sl):
            return flash_mla.flash_mla_sparse_fwd(
                q[sl], kv, ids[sl], sm_scale=512**-0.5,
                topk_length=lengths[sl] if with_lengths else None,
            )

        full = run(slice(None))
        for part in (slice(0, 2048), slice(2048, None)):
            for actual, expected in zip(full, run(part)):
                assert torch.equal(actual[part], expected)


@pytest.mark.parametrize("heads", [64, 128])
@torch.inference_mode()
def test_v4_prefill_kv_offset_boundary(heads):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 WIPC prefill")

    with _cuda_case(torch.bfloat16):
        q = torch.randn(80, heads, 512) / 4
        kv = torch.randn(3, 1, 512) / 4
        ids = torch.randint(-1, 3, (80, 1, 640), dtype=torch.int32)
        ids[0].fill_(2)
        expected = flash_mla.flash_mla_sparse_fwd(q, kv, ids, sm_scale=512**-0.5)
        # Let the last row end exactly at 4 GiB, then start there. A wrapped
        # offset would silently read the first row in the second case.
        storage = torch.empty((1 << 31) + 512)
        for stride in ((1 << 30) - 256, 1 << 30):
            view = storage.as_strided(kv.shape, (stride, 512, 1))
            view.copy_(kv)
            actual = flash_mla.flash_mla_sparse_fwd(q, view, ids, sm_scale=512**-0.5)
            for a, b in zip(actual, expected):
                assert torch.equal(a, b)

        if heads == 64:
            # Compare narrow and wide addressing when the next query may be
            # empty and the current one crosses the three-tile prefetch threshold.
            lengths = torch.tensor([640, 0, 129, 128, 192, 1, 63, 193], dtype=torch.int32).repeat(10)

            def run(keys):
                return flash_mla.flash_mla_sparse_fwd(
                    q, keys, ids, sm_scale=512**-0.5, topk_length=lengths,
                )

            for a, b in zip(run(view), run(kv)):
                assert torch.equal(a, b)


@pytest.mark.parametrize("heads,rows", [(64, 3), (64, 14), (64, 27), (64, 79), (128, 79)])
@torch.inference_mode()
def test_v4_prefill_block32_scale_bytes(heads, rows):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 WIPC prefill")

    with _cuda_case(torch.bfloat16):
        # One unit value and a zero score give 1 / (1 + exp(sink)) per head.
        # Eight distinct exponents exercise both packed words of each group.
        q = torch.zeros(rows, heads, 512)
        kv = torch.ones(128, 1, 512)
        ids = torch.zeros(rows, 1, 128, dtype=torch.int32)
        lengths = torch.ones(rows, dtype=torch.int32)
        positions = torch.zeros(rows, dtype=torch.int32)
        cache = torch.zeros(1, 64, dtype=torch.float32)
        cache[:, :32] = 1
        shift = torch.arange(1, 9, dtype=torch.float32)
        sink = torch.log(torch.exp2(shift) - 1).repeat(heads // 8)
        _, sf, _, _ = flash_mla.fused_norm_rope_attn_rope_cast.prefill(
            False, 0., positions, False, 64, cache, heads // 8, 32, True, True, True,
            q, kv, ids, sm_scale=512**-0.5, attn_sink=sink, topk_length=lengths,
        )
        # ceil(log2(2**-shift / 448)) + 127 = 119 - shift.
        actual = sf.contiguous().view(torch.uint8).reshape(rows, heads // 8, 16, 8)
        assert torch.equal(actual, (119 - shift).to(torch.uint8).expand_as(actual))


@torch.inference_mode()
def _check_prefill_replay(heads, rows, width, *, d_qk, channels=None, offset=0):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires SM89 WIPC prefill")

    with _cuda_case(torch.bfloat16):
        fused = channels is not None
        block32 = channels == 32
        scale = d_qk**-0.5
        # Two requests share a packed KV tensor. The second starts with no prefix.
        split = rows // 2 + 1
        kv_rows = width + rows
        kv = torch.randn(kv_rows, 1, d_qk) / 4
        q = torch.randn(rows, heads, d_qk) / 4
        positions = torch.arange(rows, dtype=torch.int32)
        positions[:split] += width
        positions[split:] -= split
        ends = width + torch.arange(rows, dtype=torch.int32)
        ids = ends[:, None] - torch.arange(width - 1, -1, -1, dtype=torch.int32)
        ids[split:] = (width + split) + torch.arange(width, dtype=torch.int32)
        lengths = (positions + 1).clamp_max(width)
        lengths[0] = 0
        ids[1].fill_(-1)
        if d_qk == 512:
            if heads == 64 and width == 256:
                # Alternate prefetched rows with empty rows and short prologues.
                pattern = torch.tensor([0, 129, 64, 192, 193, 65, 256], dtype=torch.int32)
                lengths[2:split - 1] = pattern[positions[2:split - 1] % len(pattern)]
            # Exercise both halves of each warp's packed validity mask.
            ids[rows // 2, ::3] = -1
            ids[rows // 2, 4::5] = kv_rows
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
            packed_q = q.view(rows, heads, d_qk // 16, 16).transpose(1, 2).contiguous().view_as(q)
            phase = torch.arange(kv_rows, dtype=torch.float32)[:, None] * torch.arange(32)[None, :] / 32
            cache = torch.empty(kv_rows * 64 + offset, dtype=torch.float32)[offset:].view(kv_rows, 64)
            cache.copy_(torch.cat((phase.cos(), phase.sin()), dim=1))

        def call(indices=ids, topk_length=lengths):
            if not fused:
                return flash_mla.flash_mla_sparse_fwd(
                    q, kv, indices[:, None], sm_scale=scale, attn_sink=sink, topk_length=topk_length,
                )
            return flash_mla.fused_norm_rope_attn_rope_cast.prefill(
                False, 0., positions, False, 64, cache, heads // 8, channels, block32, block32, block32,
                packed_q, kv, indices[:, None], sm_scale=scale, attn_sink=sink, topk_length=topk_length,
            )

        def rotate(x, cos, sin):
            a, b = x[..., -64::2].clone(), x[..., -63::2].clone()
            x[..., -64::2] = torch.addcmul(-b * sin, a, cos)
            x[..., -63::2] = torch.addcmul(b * cos, a, sin)

        def verify(result):
            if fused:
                packed, sf, maximum, lse = result
                if block32:
                    exp = sf.contiguous().view(torch.uint8).float() - 127
                    sf = torch.exp2(exp).repeat_interleave(32, dim=-1)
                out = (packed.float() * sf).reshape(rows, heads // 8, 16, 8, 32)
                out = out.transpose(2, 3).reshape(rows, heads, 512)
                ref_q = q.float()
                cos, sin = cache[positions.long()].unsqueeze(1).chunk(2, dim=-1)
                rotate(ref_q, cos, sin)
            else:
                out, maximum, lse = result
                ref_q = q
            for start in range(0, rows, 32):
                sl = slice(start, start + 32)
                p = _lib.TestParam(len(q[sl]), kv_rows, width, h_q=heads, d_qk=d_qk, is_fp8=False)
                t = _lib.Testcase(p, torch.empty(0), ref_q[sl].bfloat16(), kv, ids[sl, None],
                                  scale, sink, lengths[sl])
                _, ref, ref_max, ref_lse = _ref.ref_sparse_attn_fwd(p, t)
                torch.testing.assert_close(maximum[sl], ref_max, atol=5e-4, rtol=1e-4)
                torch.testing.assert_close(lse[sl], ref_lse, atol=5e-4, rtol=1e-4)
                if fused:
                    if d_qk == 512:
                        rotate(ref, cos[sl], -sin[sl])
                    error = (out[sl] - ref).flatten(1).norm(dim=1)
                    assert (error <= 0.045 * ref.flatten(1).norm(dim=1)).all()
                else:
                    assert kk.check_is_allclose(
                        "out", out[sl].float(), ref, abs_tol=8e-4, rel_tol=3.01 / 128, cos_diff_tol=7e-6,
                    )

        def check_identical(actual, expected):
            # Block32 scales can have a non-unit final stride.
            for a, b in zip(actual, expected):
                assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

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
                check_identical(implicit, replay)
            check_identical(replay, call())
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
