"""Unit & edge-case regression tests for M890P V4.1 HS64 draft SWA decode
(contiguous range KV-reuse dispatch across q_len=3/4/5, spare-CTA splitting,
two-key elementwise FP32 accuracy, and fallback parity) in
fused_norm_rope_attn_rope_cast_decode.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pytest
import torch

from flash_mla import fused_norm_rope_attn_rope_cast as fused_api


HEADS = 64
DIM = 512
ROPE_DIM = 64
N_WV_GROUP = 8
WV_GROUP_SIZE = 8
SM_SCALE = DIM**-0.5
SWA_BYTES = 528


def _is_sm89_ppu() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 8 and minor == 9


pytestmark = pytest.mark.skipif(
    not _is_sm89_ppu(),
    reason="V4.1 HS64 draft SWA decode dispatch requires PPU sm89 (ppu_15)",
)


def _ue8m0_from_scale_inv(scales_inv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    clamped = torch.clamp_min(scales_inv.float(), 1e-4)
    exp = torch.ceil(torch.log2(clamped)).to(torch.int32)
    exp_biased = torch.clamp(exp + 127, 1, 254).to(torch.uint8)
    fp32_scale = torch.ldexp(torch.ones_like(clamped), exp_biased.to(torch.int32) - 127)
    return fp32_scale, exp_biased


def _ue8m0_bytes_to_fp32(exp_bytes: torch.Tensor) -> torch.Tensor:
    e = exp_bytes.to(torch.int32)
    out = torch.ldexp(torch.ones(exp_bytes.shape, dtype=torch.float32, device=exp_bytes.device), e - 127)
    if (e == 255).any():
        out = torch.where(e == 255, torch.full_like(out, float("nan")), out)
    return out


def _quantize_v41_fp8(bf16_kv: torch.Tensor) -> torch.Tensor:
    num_blocks, page_size, h_k, d = bf16_kv.shape
    assert h_k == 1 and d == DIM
    out_u8 = torch.empty((num_blocks, page_size, SWA_BYTES), dtype=torch.uint8, device=bf16_kv.device)
    out_fp8 = out_u8[..., :DIM].view(torch.float8_e4m3fn)
    out_sf = out_u8[..., DIM:]
    x = bf16_kv.squeeze(2).float().view(num_blocks, page_size, 16, 32)
    amax = x.abs().amax(dim=-1)
    scales, exp_b = _ue8m0_from_scale_inv(amax / 448.0)
    q = (x / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out_fp8.copy_(q.reshape(num_blocks, page_size, DIM))
    out_sf.copy_(exp_b)
    return out_u8.unsqueeze(2).view(torch.float8_e4m3fn)


def _dequantize_v41_fp8_rows(raw_rows: torch.Tensor) -> torch.Tensor:
    lead = raw_rows.shape[:-1]
    u8 = raw_rows.contiguous().view(torch.uint8)
    data = u8[..., :DIM].contiguous().view(torch.float8_e4m3fn).float().view(*lead, 16, 32)
    scales = _ue8m0_bytes_to_fp32(u8[..., DIM:])
    return (data * scales.unsqueeze(-1)).reshape(*lead, DIM).to(torch.bfloat16)


def _build_cos_sin_cache(max_pos: int, device: torch.device) -> torch.Tensor:
    inv_freq = 100000.0 ** (-torch.arange(0, ROPE_DIM, 2, device=device, dtype=torch.float32) / ROPE_DIM)
    angles = torch.arange(max_pos, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    return torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()


def _apply_rope_tail_fp32(
    x: torch.Tensor, cos_sin_cache: torch.Tensor, positions: torch.Tensor, *, conjugate: bool = False
) -> torch.Tensor:
    out = x.float().clone()
    cs = cos_sin_cache[positions.long()].float()
    cos = cs[:, : ROPE_DIM // 2]
    sin = -cs[:, ROPE_DIM // 2 :] if conjugate else cs[:, ROPE_DIM // 2 :]
    while cos.ndim < out.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    tail = out[..., -ROPE_DIM:]
    x0, x1 = tail[..., 0::2], tail[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    tail[..., 0::2] = y0
    tail[..., 1::2] = y1
    return out


def _permute_q_for_fused(q: torch.Tensor) -> torch.Tensor:
    s_q, h, d = q.shape
    return q.view(s_q, h, d // 16, 16).transpose(1, 2).contiguous().view(s_q, h, d)


def _dequantize_fused_ptpc4096(out_fp8: torch.Tensor, out_sf: torch.Tensor) -> torch.Tensor:
    s_q = out_fp8.shape[0]
    deq = out_fp8.float() * out_sf.float()
    return (
        deq.view(s_q, N_WV_GROUP, 16, WV_GROUP_SIZE, 32)
        .transpose(2, 3)
        .contiguous()
        .view(s_q, HEADS, DIM)
    )


def _normalized_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.double()
    e = expected.double()
    denom = float((a.square().sum() + e.square().sum()).item())
    if denom == 0.0:
        return 0.0
    return float((a - e).square().sum().item() / denom)


def _ref_attention_rows(
    q_rows: torch.Tensor,
    keys_rows: torch.Tensor,
    valid_mask: torch.Tensor,
    sink: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = torch.bmm(q_rows, keys_rows.transpose(1, 2)) * SM_SCALE
    logits.masked_fill_(~valid_mask[:, None, :], -torch.inf)
    lse = logits.logsumexp(dim=-1)
    if sink is not None:
        normalizer = torch.logaddexp(lse, sink[None, :])
    else:
        normalizer = lse
    probs = (logits - normalizer[..., None]).exp()
    probs = torch.where(lse[..., None] == -torch.inf, torch.zeros_like(probs), probs)
    out = torch.bmm(probs, keys_rows)
    lse = torch.where(lse == -torch.inf, torch.inf, lse)
    return out, lse


def _ref_fused_decode(
    q_nat: torch.Tensor,
    kv_pool: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    *,
    page_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_r = _apply_rope_tail_fp32(q_nat.cpu().float(), cos_sin_cache.cpu(), positions.cpu(), conjugate=False)
    q_r = q_r.to(torch.bfloat16).float()

    ids = indices.cpu()
    num_blocks = kv_pool.shape[0]
    total_slots = num_blocks * page_size
    valid = (ids >= 0) & (ids < total_slots)
    if topk_length is not None:
        tl = topk_length.cpu()[:, None]
        valid = valid & (torch.arange(ids.shape[1])[None, :] < tl)
    safe = torch.where(valid, ids, torch.zeros_like(ids)).long()
    blk = safe // page_size
    off = safe % page_size
    pool_cpu = kv_pool.cpu()
    gathered = pool_cpu[blk, off, 0]
    keys = _dequantize_v41_fp8_rows(gathered).float()
    out, lse = _ref_attention_rows(
        q_r, keys, valid, attn_sink.cpu().float() if attn_sink is not None else None
    )
    out = _apply_rope_tail_fp32(out, cos_sin_cache.cpu(), positions.cpu(), conjugate=True)
    return out, lse


def _run_fused_decode_ptpc4096(
    q_nat: torch.Tensor,
    kv_pool: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
):
    q_fused = _permute_q_for_fused(q_nat)
    return fused_api.decode(
        enable_q_norm=False,
        rms_norm_eps=1e-6,
        token_positions=positions,
        is_rope_neox_style=False,
        rope_dim=ROPE_DIM,
        cos_sin_cache=cos_sin_cache,
        n_wv_group=N_WV_GROUP,
        num_per_channels=4096,
        use_tma_aligned_col_major_sf=False,
        round_sf=False,
        use_packed_ue8m0=False,
        q=q_fused,
        k_cache=kv_pool,
        indices_in_kvcache=indices,
        sm_scale=SM_SCALE,
        d_v=DIM,
        attn_sink=attn_sink,
        topk_length=topk_length,
    )


@pytest.mark.parametrize("bs", [1, 8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("with_sink", [True, False])
def test_swa_draft_verify_sliding(bs: int, with_sink: bool):
    device = torch.device("cuda")
    torch.manual_seed(100 + bs + int(with_sink))
    q_len = 4
    s_q = bs * q_len
    page_size = 128
    blocks_per_req = 2
    num_blocks = bs * blocks_per_req

    q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    raw_kv = torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    kv_pool = _quantize_v41_fp8(raw_kv)
    cos_sin = _build_cos_sin_cache(4096, device)
    positions = torch.arange(s_q, device=device, dtype=torch.int32) % 2048 + 128
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5 if with_sink else None

    req_ids = torch.arange(bs, device=device, dtype=torch.int32)
    q_offs = torch.arange(q_len, device=device, dtype=torch.int32)
    win = torch.arange(128, device=device, dtype=torch.int32)
    base = req_ids[:, None, None] * (blocks_per_req * page_size)
    indices = (base + q_offs[None, :, None] + win[None, None, :]).reshape(s_q, 128).contiguous()

    out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(q_nat, kv_pool, indices, positions, cos_sin, sink, None)
    out_fp8_2, out_sf_2, lse_2 = _run_fused_decode_ptpc4096(q_nat, kv_pool, indices, positions, cos_sin, sink, None)
    assert torch.equal(out_fp8.view(torch.uint8), out_fp8_2.view(torch.uint8))
    assert torch.equal(out_sf, out_sf_2)
    assert torch.equal(lse, lse_2)

    sample = sorted({0, 1, 2, 3, s_q // 2, s_q - 2, s_q - 1})
    actual = _dequantize_fused_ptpc4096(out_fp8[sample], out_sf[sample]).cpu()
    expected, expected_lse = _ref_fused_decode(
        q_nat[sample], kv_pool, indices[sample], positions[sample], cos_sin, sink, None, page_size=page_size
    )
    assert _normalized_error(actual, expected) < 3e-3
    assert float((lse[sample].cpu() - expected_lse).abs().max().item()) < 5e-3


@pytest.mark.parametrize("bs", [1, 8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("topk,eff_len", [(256, 131), (131, None)])
def test_swa_draft_shared(bs: int, topk: int, eff_len: Optional[int]):
    device = torch.device("cuda")
    torch.manual_seed(200 + bs + topk)
    width = 3
    s_q = bs * width
    page_size = 128
    blocks_per_req = 2
    num_blocks = bs * blocks_per_req

    q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    raw_kv = torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    kv_pool = _quantize_v41_fp8(raw_kv)
    cos_sin = _build_cos_sin_cache(4096, device)
    positions = torch.arange(s_q, device=device, dtype=torch.int32) % 2048 + 128
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5

    req_ids = torch.arange(bs, device=device, dtype=torch.int32)
    valid_len = eff_len if eff_len is not None else topk
    indices = torch.full((bs, topk), -1, device=device, dtype=torch.int32)
    indices[:, :valid_len] = req_ids[:, None] * (blocks_per_req * page_size) + torch.arange(
        valid_len, device=device, dtype=torch.int32
    )[None, :]
    indices = indices.repeat_interleave(width, dim=0).contiguous()
    topk_length = (
        torch.full((s_q,), eff_len, device=device, dtype=torch.int32) if eff_len is not None else None
    )

    out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(
        q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
    )

    sample = sorted({0, 1, 2, s_q // 2, s_q - 2, s_q - 1})
    actual = _dequantize_fused_ptpc4096(out_fp8[sample], out_sf[sample]).cpu()
    expected, expected_lse = _ref_fused_decode(
        q_nat[sample],
        kv_pool,
        indices[sample],
        positions[sample],
        cos_sin,
        sink,
        topk_length[sample] if topk_length is not None else None,
        page_size=page_size,
    )
    assert _normalized_error(actual, expected) < 3e-3
    assert float((lse[sample].cpu() - expected_lse).abs().max().item()) < 5e-3


def test_swa_draft_edge_cases_and_fallbacks():
    device = torch.device("cuda")
    torch.manual_seed(303)
    cos_sin = _build_cos_sin_cache(1024, device)
    page_size = 64
    num_blocks = 32
    raw_kv = torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    kv_pool = _quantize_v41_fp8(raw_kv)

    # 1) Mixed edge cases within q_len=3: len=0, all-invalid, len=131 shared, len=200 (>144 extra-tile path),
    #    non-shared indices, and huge attn_sink (sd > 126 overflow guard).
    s_q = 48  # 16 groups of 3
    q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    positions = torch.arange(s_q, device=device, dtype=torch.int32) + 32
    sink = torch.full((HEADS,), 120.0, device=device, dtype=torch.float32)
    sink[:32] = -2.0

    indices = torch.randint(0, num_blocks * page_size, (s_q, 256), device=device, dtype=torch.int32)
    topk_length = torch.full((s_q,), 131, device=device, dtype=torch.int32)

    # Group 0: topk_length == 0
    topk_length[0:3] = 0
    # Group 1: all invalid indices (-1 and OOB)
    indices[3:6, :] = -1
    indices[4, :10] = num_blocks * page_size + 5
    # Group 2: shared len=131 with partial invalid tail
    shared_row = torch.arange(131, device=device, dtype=torch.int32)
    shared_row[100:105] = -1
    indices[6:9, :131] = shared_row[None, :]
    # Group 3: >144 tokens (200) -> 4-tile SWA path (spare-CTA split)
    topk_length[9:12] = 200
    # Group 4: mixed lengths within same group
    topk_length[12] = 64
    topk_length[13] = 131
    topk_length[14] = 180

    out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(
        q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
    )

    # Empty & all-invalid groups must be zero (+/-0.0 in FP8) with +inf LSE and 1e-4/448 scale
    assert (out_fp8[0:6].float() == 0).all()
    assert torch.isinf(lse[0:6]).all() and (lse[0:6] > 0).all()
    assert torch.allclose(out_sf[0:6], torch.full_like(out_sf[0:6], 1e-4 / 448.0))

    check_rows = list(range(6, 18))
    actual = _dequantize_fused_ptpc4096(out_fp8[check_rows], out_sf[check_rows]).cpu()
    expected, expected_lse = _ref_fused_decode(
        q_nat[check_rows],
        kv_pool,
        indices[check_rows],
        positions[check_rows],
        cos_sin,
        sink,
        topk_length[check_rows],
        page_size=page_size,
    )
    assert _normalized_error(actual, expected) < 3e-3
    assert float((lse[check_rows].cpu() - expected_lse).abs().max().item()) < 5e-3

    # 2) Non-contiguous KV pool stride (16B aligned padded block stride)
    pad_bytes = 64
    padded_storage = torch.zeros(
        (num_blocks, page_size * SWA_BYTES + pad_bytes), device=device, dtype=torch.uint8
    )
    padded_storage[:, : page_size * SWA_BYTES] = kv_pool.view(torch.uint8).reshape(num_blocks, -1)
    kv_strided = padded_storage.as_strided(
        (num_blocks, page_size, 1, SWA_BYTES),
        (page_size * SWA_BYTES + pad_bytes, SWA_BYTES, SWA_BYTES, 1),
    ).view(torch.float8_e4m3fn)
    out_s, sf_s, lse_s = _run_fused_decode_ptpc4096(
        q_nat, kv_strided, indices, positions, cos_sin, sink, topk_length
    )
    assert torch.equal(out_s.view(torch.uint8), out_fp8.view(torch.uint8))
    assert torch.equal(sf_s, out_sf)
    assert torch.equal(lse_s, lse)

    # 3) HGGC Graph capture determinism
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        g_out, g_sf, g_lse = _run_fused_decode_ptpc4096(
            q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out.view(torch.uint8), out_fp8.view(torch.uint8))
    assert torch.equal(g_sf, out_sf)
    assert torch.equal(g_lse, lse)

    # 4) Non-PTPC4096 formats (BF16 and Block32 FP8) must still fall through cleanly
    q_fused = _permute_q_for_fused(q_nat[:12])
    out_bf16, sf_bf16, lse_bf16 = fused_api.decode(
        False, 1e-6, positions[:12], False, ROPE_DIM, cos_sin,
        N_WV_GROUP, 0, False, False, False,
        q_fused, kv_pool, indices[:12], SM_SCALE, DIM, sink, topk_length[:12],
    )
    assert sf_bf16 is None and out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()
    out_b32, sf_b32, lse_b32 = fused_api.decode(
        False, 1e-6, positions[:12], False, ROPE_DIM, cos_sin,
        N_WV_GROUP, 32, True, True, True,
        q_fused, kv_pool, indices[:12], SM_SCALE, DIM, sink, topk_length[:12],
    )
    assert out_b32.dtype == torch.float8_e4m3fn and sf_b32 is not None
    assert torch.isfinite(out_b32.float()).all()


def _assert_elementwise_fp32_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    actual_lse: torch.Tensor,
    expected_lse: torch.Tensor,
) -> None:
    """Enforce OpenOPForge mla_fused elementwise FP32 tolerances (catches two-key cancellation)."""
    a = actual.float()
    e = expected.float()
    assert torch.isfinite(a).all() and torch.isfinite(e).all()
    abs_err = (a - e).abs()
    bound = 1.1e-3 + (1.01 / 8.0) * e.abs()
    violations = int((abs_err > bound).sum().item())
    assert violations == 0, (
        f"Elementwise FP32 output violations: {violations}/{a.numel()}, "
        f"max_abs={float(abs_err.max().item()):.6g}"
    )
    a_flat, e_flat = a.double().reshape(-1), e.double().reshape(-1)
    denom = float((a_flat.norm() * e_flat.norm()).item())
    if denom > 0.0:
        cos_diff = 1.0 - float((a_flat @ e_flat).item()) / denom
        assert cos_diff <= 1e-3, f"cos_diff={cos_diff:.6g} > 1e-3"

    la = actual_lse.float()
    le = expected_lse.float()
    lse_bound = 1e-5 + (4.01 / 65536.0) * le.abs()
    lse_viol = int(((la - le).abs() > lse_bound).sum().item())
    assert lse_viol == 0, (
        f"Elementwise FP32 LSE violations: {lse_viol}/{la.numel()}, "
        f"max_abs={float((la - le).abs().max().item()):.6g}"
    )


def test_swa_draft_mixed_131_and_2_token_elementwise_fp32():
    """Verify mixed 131- and 2-token batches elementwise against FP32 (two-key cancellation guard)."""
    device = torch.device("cuda")
    torch.manual_seed(2026)
    cos_sin = _build_cos_sin_cache(4096, device)
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5
    page_size = 128

    for sq, width in (
        (80, 4),   # 2*kCores < b <= 3*kCores, b % 3 != 0 (39 balanced groups, span 2/3)
        (96, 3),   # 2*kCores < b <= 3*kCores, b % 3 == 0 (gw=3)
        (100, 5),  # 2*kCores < b <= 3*kCores, b % 3 != 0 (gw=5)
        (112, 4),  # 2*kCores < b <= 3*kCores, b % 3 != 0 (gw=4)
        (120, 4),  # b > 3*kCores (39 contiguous ranges)
        (128, 4),  # b > 3*kCores, b % 3 != 0 (q4_bs32)
        (160, 5),  # b > 3*kCores, b % 3 != 0 (q5_bs32)
        (192, 3),  # b > 3*kCores, b % 3 == 0 (q3_bs64)
        (256, 4),  # b > 3*kCores, b % 3 != 0 (q4_bs64)
    ):
        bs = sq // width
        num_blocks = bs * 2
        raw_kv = torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
        # Inject adversarial opposite-sign KV pairs on 2-token requests so BF16 prob rounding
        # without two-key residual correction would produce large elementwise cancellation errors.
        two_reqs = (1, 5, bs - 1)
        for r in two_reqs:
            v = torch.randn((1, DIM), device=device, dtype=torch.bfloat16) * 3.0
            raw_kv[r * 2, 0, 0] = v
            raw_kv[r * 2, 1, 0] = -v
        kv_pool = _quantize_v41_fp8(raw_kv)

        q_nat = (torch.randn((sq, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        pos = torch.arange(sq, device=device, dtype=torch.int32) + 64
        idx = torch.full((bs, 256), -1, device=device, dtype=torch.int32)
        idx[:, :131] = (
            torch.arange(bs, device=device, dtype=torch.int32)[:, None] * 256
            + torch.arange(131, device=device, dtype=torch.int32)[None, :]
        )
        idx = idx.repeat_interleave(width, dim=0).contiguous()
        tl_req = torch.full((bs,), 131, device=device, dtype=torch.int32)
        for r in two_reqs:
            tl_req[r] = 2
        tl = tl_req.repeat_interleave(width).contiguous()
        # Also mix 131 and 2 within the exact same request (tests SwaRowState transition 131 -> 2 -> 131)
        tl[2 * width + 1] = 2

        out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(q_nat, kv_pool, idx, pos, cos_sin, sink, tl)

        # Elementwise FP32 check on every 2-token row + representative 131-token rows
        rows2 = (tl == 2).nonzero().squeeze(-1).tolist()
        rows131 = sorted({0, 1, 2, 2 * width, 2 * width + 2, sq // 2, sq - width - 1})
        check_rows = sorted(set(rows2) | set(rows131))
        actual = _dequantize_fused_ptpc4096(out_fp8[check_rows], out_sf[check_rows]).cpu()
        expected, expected_lse = _ref_fused_decode(
            q_nat[check_rows], kv_pool, idx[check_rows], pos[check_rows], cos_sin, sink, tl[check_rows],
            page_size=page_size,
        )
        _assert_elementwise_fp32_parity(actual, expected, lse[check_rows].cpu(), expected_lse)

        # Explicitly isolate the 2-token rows so aggregate stats cannot hide cancellation
        actual2 = _dequantize_fused_ptpc4096(out_fp8[rows2], out_sf[rows2]).cpu()
        expected2, expected_lse2 = _ref_fused_decode(
            q_nat[rows2], kv_pool, idx[rows2], pos[rows2], cos_sin, sink, tl[rows2], page_size=page_size
        )
        _assert_elementwise_fp32_parity(actual2, expected2, lse[rows2].cpu(), expected_lse2)


def test_swa_draft_range_dispatch_and_spare_cta_split():
    """Verify generalized contiguous-range schedule and spare-CTA splitting across 2*kCores < b <= 3*kCores
    (non-multiples of 3) and b > 3*kCores, plus stale-NaN tail isolation across consecutive rows on a CTA.
    """
    device = torch.device("cuda")
    torch.manual_seed(778)
    cos_sin = _build_cos_sin_cache(1024, device)
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5
    page_size = 128

    # 1) Spare-CTA split & unpadded topk<=144 coverage for 2*kCores < s_q <= 3*kCores (b % 3 != 0)
    #    and boundary s_q = 78 / 79 / 80 / 100 / 110 / 116 / 117 / 118 / 128 / 160.
    for s_q, width in (
        (78, 3),
        (79, 1),
        (80, 4),
        (100, 5),
        (110, 5),
        (116, 4),
        (117, 3),
        (118, 1),
        (128, 4),
        (160, 5),
    ):
        num_blocks = max(4, ((s_q + width - 1) // width) * 2)
        kv_pool = _quantize_v41_fp8(
            torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
        )
        q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        pos = torch.arange(s_q, device=device, dtype=torch.int32) + 64
        eff_len = 132 if width == 4 else (133 if width == 5 else 131)
        grp_ids = torch.arange(s_q, device=device, dtype=torch.int32) // width
        bases = (grp_ids * 256) % (num_blocks * page_size - 256)
        idx256 = (bases[:, None] + torch.arange(256, device=device, dtype=torch.int32)[None, :]).contiguous()

        # (a) Unpadded topk = eff_len (topk_length = None -> exercises primary-only blocks = kCores)
        idx_u = idx256[:, :eff_len].contiguous()
        out_u, sf_u, lse_u = _run_fused_decode_ptpc4096(q_nat, kv_pool, idx_u, pos, cos_sin, sink, None)
        sample = sorted({0, 1, 2, 3, s_q // 2 - 1, s_q // 2, s_q - 3, s_q - 2, s_q - 1})
        exp_u, exp_lse_u = _ref_fused_decode(
            q_nat[sample], kv_pool, idx_u[sample], pos[sample], cos_sin, sink, None, page_size=page_size
        )
        _assert_elementwise_fp32_parity(
            _dequantize_fused_ptpc4096(out_u[sample], sf_u[sample]).cpu(), exp_u, lse_u[sample].cpu(), exp_lse_u
        )

        # (b) Padded topk = 256 with mixed <=144 and >144 rows hitting both 3-row and 2-row groups
        #     (forces spare CTAs role=1 and role=2 to activate on mixed groups while exiting on <=144 groups)
        tl = torch.full((s_q,), eff_len, device=device, dtype=torch.int32)
        wide_rows = sorted({1, s_q // 2, s_q - 1})
        for wr in wide_rows:
            tl[wr] = 200
        out_m, sf_m, lse_m = _run_fused_decode_ptpc4096(q_nat, kv_pool, idx256, pos, cos_sin, sink, tl)
        check_m = sorted(set(sample) | set(wide_rows))
        exp_m, exp_lse_m = _ref_fused_decode(
            q_nat[check_m], kv_pool, idx256[check_m], pos[check_m], cos_sin, sink, tl[check_m], page_size=page_size
        )
        _assert_elementwise_fp32_parity(
            _dequantize_fused_ptpc4096(out_m[check_m], sf_m[check_m]).cpu(), exp_m, lse_m[check_m].cpu(), exp_lse_m
        )

    # 2) Stale tail NaN regression: same CTA executes a len=144 request whose tail slots 131..143
    #    carry UE8M0=255 (NaN scale), followed by a shorter len=131 finite request.
    bs = 78  # 39 SMs: each CTA executes multiple consecutive requests
    s_q = bs * 3
    kv_pool = _quantize_v41_fp8(
        torch.randn((4, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    )
    # Poison slots 131..143 of block 1 with UE8M0=255 (NaN scale) while keeping slots 256..386 finite.
    kv_u8 = kv_pool.view(torch.uint8)
    kv_u8[1, 3:16, 0, DIM:] = 255
    q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    pos = torch.arange(s_q, device=device, dtype=torch.int32) + 32
    idx = torch.full((bs, 256), -1, device=device, dtype=torch.int32)
    req_lens = torch.empty((bs,), device=device, dtype=torch.int32)
    # Even requests (ti=0 on each CTA): len=144 pointing at blocks 0..1 (poisoned tail 131..143)
    idx[0::2, :144] = torch.arange(144, device=device, dtype=torch.int32)[None, :]
    req_lens[0::2] = 144
    # Odd requests (ti=1 on the exact same CTA): len=131 pointing at finite blocks 2..3
    idx[1::2, :131] = 256 + torch.arange(131, device=device, dtype=torch.int32)[None, :]
    req_lens[1::2] = 131
    idx = idx.repeat_interleave(3, dim=0).contiguous()
    tl = req_lens.repeat_interleave(3).contiguous()

    out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(q_nat, kv_pool, idx, pos, cos_sin, sink, tl)
    # Odd requests (rows 3..5, 9..11, ..., 231..233) must be completely finite and match FP32 reference
    check_rows = [3, 4, 5, 117, 118, 119, 231, 232, 233]
    actual = _dequantize_fused_ptpc4096(out_fp8[check_rows], out_sf[check_rows]).cpu()
    assert torch.isfinite(actual).all(), "Stale NaN in unused tail-16 rows contaminated subsequent request"
    assert torch.isfinite(lse[check_rows]).all()
    expected, expected_lse = _ref_fused_decode(
        q_nat[check_rows], kv_pool, idx[check_rows], pos[check_rows], cos_sin, sink, tl[check_rows], page_size=page_size
    )
    assert _normalized_error(actual, expected) < 3e-3
    assert float((lse[check_rows].cpu() - expected_lse).abs().max().item()) < 5e-3


@pytest.mark.parametrize(
    "s_q,topk,eff_len",
    [
        (128, 128, None),
        (48, 256, 131),
        (64, 256, 131),
        (96, 131, None),
        (128, 256, 131),
    ],
)
def test_swa_draft_non_shared_and_non_sliding(s_q: int, topk: int, eff_len: Optional[int]):
    """Non-sliding topk=128 and non-shared q_len=1 indices across q_len in {3,4,5} batch shapes."""
    device = torch.device("cuda")
    torch.manual_seed(500 + s_q + topk)
    page_size = 128
    num_blocks = 64
    total_slots = num_blocks * page_size

    q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    kv_pool = _quantize_v41_fp8(
        torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    )
    cos_sin = _build_cos_sin_cache(4096, device)
    positions = torch.arange(s_q, device=device, dtype=torch.int32) + 96
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5

    indices = torch.randint(0, total_slots, (s_q, topk), device=device, dtype=torch.int32)
    topk_length = (
        torch.full((s_q,), eff_len, device=device, dtype=torch.int32) if eff_len is not None else None
    )

    out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(
        q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
    )
    out_fp8_2, out_sf_2, lse_2 = _run_fused_decode_ptpc4096(
        q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
    )
    assert torch.equal(out_fp8.view(torch.uint8), out_fp8_2.view(torch.uint8))
    assert torch.equal(out_sf, out_sf_2)
    assert torch.equal(lse, lse_2)

    sample = sorted({0, 1, 2, s_q // 2, s_q - 2, s_q - 1})
    actual = _dequantize_fused_ptpc4096(out_fp8[sample], out_sf[sample]).cpu()
    expected, expected_lse = _ref_fused_decode(
        q_nat[sample],
        kv_pool,
        indices[sample],
        positions[sample],
        cos_sin,
        sink,
        topk_length[sample] if topk_length is not None else None,
        page_size=page_size,
    )
    assert _normalized_error(actual, expected) < 3e-3
    assert float((lse[sample].cpu() - expected_lse).abs().max().item()) < 5e-3


@pytest.mark.parametrize("eff_len", [1, 32, 64, 96, 128, 129, 144, 145, 160, 200, 256])
def test_swa_draft_varlen_and_gt144_sweep(eff_len: int):
    """Variable topk_length across <=128, tail-16 KV reuse (129..144), and >144 4-tile SWA."""
    device = torch.device("cuda")
    torch.manual_seed(600 + eff_len)
    bs, width = 16, 3
    s_q = bs * width  # 48 > 39 SMs -> exercises gw=3 dispatch
    page_size = 128
    num_blocks = bs * 2

    q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    kv_pool = _quantize_v41_fp8(
        torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    )
    cos_sin = _build_cos_sin_cache(4096, device)
    positions = torch.arange(s_q, device=device, dtype=torch.int32) + 128
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5

    req_ids = torch.arange(bs, device=device, dtype=torch.int32)
    indices = (
        req_ids[:, None] * (2 * page_size) + torch.arange(256, device=device, dtype=torch.int32)[None, :]
    ).repeat_interleave(width, dim=0).contiguous()
    topk_length = torch.full((s_q,), eff_len, device=device, dtype=torch.int32)

    out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(
        q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
    )
    sample = [0, 1, 2, s_q // 2, s_q - 1]
    actual = _dequantize_fused_ptpc4096(out_fp8[sample], out_sf[sample]).cpu()
    expected, expected_lse = _ref_fused_decode(
        q_nat[sample], kv_pool, indices[sample], positions[sample], cos_sin, sink, topk_length[sample], page_size=page_size
    )
    assert _normalized_error(actual, expected) < 3e-3
    assert float((lse[sample].cpu() - expected_lse).abs().max().item()) < 5e-3


def test_swa_draft_ragged_and_chunk_masking():
    """Ragged per-request topk_length mixing <=144 and >144 plus empty-chunk online-softmax guards."""
    device = torch.device("cuda")
    torch.manual_seed(650)
    bs, width = 32, 3
    s_q = bs * width
    page_size = 128
    num_blocks = bs * 2

    q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    kv_pool = _quantize_v41_fp8(
        torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    )
    cos_sin = _build_cos_sin_cache(4096, device)
    positions = torch.arange(s_q, device=device, dtype=torch.int32) + 64
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5

    req_ids = torch.arange(bs, device=device, dtype=torch.int32)
    indices = (
        req_ids[:, None] * (2 * page_size) + torch.arange(256, device=device, dtype=torch.int32)[None, :]
    ).repeat_interleave(width, dim=0).contiguous()
    pattern = [0, 17, 64, 128, 131, 144, 145, 160, 200, 256]
    req_lens = torch.tensor([pattern[i % len(pattern)] for i in range(bs)], device=device, dtype=torch.int32)
    topk_length = req_lens.repeat_interleave(width).contiguous()

    # Special 4-tile SWA masking corner cases on req 10, 11, 12 (all len=200):
    # - req 10: chunk 0 [0..127] all invalid, chunk 1 [128..199] valid
    topk_length[30:33] = 200
    indices[30:33, :128] = -1
    # - req 11: chunk 0 [0..127] valid, chunk 1 [128..199] all invalid
    topk_length[33:36] = 200
    indices[33:36, 128:] = -1
    # - req 12: both chunk 0 and chunk 1 all invalid
    topk_length[36:39] = 200
    indices[36:39, :] = -1

    out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(
        q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
    )

    # Empty (req 0, len=0) and all-invalid >144 (req 12) must be exact zero with +inf LSE
    for empty_slice in (slice(0, 3), slice(36, 39)):
        assert (out_fp8[empty_slice].float() == 0).all()
        assert torch.isinf(lse[empty_slice]).all() and (lse[empty_slice] > 0).all()

    check_rows = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31, 33, 34, s_q - 1]
    actual = _dequantize_fused_ptpc4096(out_fp8[check_rows], out_sf[check_rows]).cpu()
    expected, expected_lse = _ref_fused_decode(
        q_nat[check_rows], kv_pool, indices[check_rows], positions[check_rows], cos_sin, sink, topk_length[check_rows], page_size=page_size
    )
    assert _normalized_error(actual, expected) < 3e-3
    assert float((lse[check_rows].cpu() - expected_lse).abs().max().item()) < 5e-3


def test_swa_64bit_kv_addressing_over_2gib():
    """Verify 64-bit KV byte addressing when pool > 2 GiB (slot offsets > INT32_MAX)."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 4 * (1024**3):
        pytest.skip(f"Requires >= 4 GiB free device memory for >2 GiB KV pool test (have {free_bytes})")

    device = torch.device("cuda")
    torch.manual_seed(808)
    page_size = 128
    num_blocks = 36000  # 36000 * 128 * 528 B = 2.433 GiB (> 2^31 bytes)
    bs, width = 16, 3
    s_q = bs * width
    tail_blocks = 64
    base_block = num_blocks - tail_blocks
    base_slot = base_block * page_size  # 4,599,808 -> byte offset 2.429 GB > INT32_MAX

    big_pool = None
    try:
        big_pool = torch.zeros((num_blocks, page_size, 1, SWA_BYTES), device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        tail_kv = _quantize_v41_fp8(
            torch.randn((tail_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
        )
        big_pool[base_block:].copy_(tail_kv)

        cos_sin = _build_cos_sin_cache(1024, device)
        positions = torch.arange(s_q, device=device, dtype=torch.int32) + 64
        sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5
        q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()

        # 1) Draft SWA fused decode (both <=144 tail-16 reuse and >144 4-tile SWA)
        req_ids = torch.arange(bs, device=device, dtype=torch.int32)
        indices = (
            base_slot
            + (req_ids[:, None] * 256)
            + torch.arange(256, device=device, dtype=torch.int32)[None, :]
        ).repeat_interleave(width, dim=0).contiguous()
        for eff_len in (131, 160):
            tl = torch.full((s_q,), eff_len, device=device, dtype=torch.int32)
            out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(q_nat, big_pool, indices, positions, cos_sin, sink, tl)
            sample = [0, 1, 2, s_q - 1]
            # Reference against tail_kv shifted by base_slot to avoid copying 2.4 GiB to CPU
            actual = _dequantize_fused_ptpc4096(out_fp8[sample], out_sf[sample]).cpu()
            expected, expected_lse = _ref_fused_decode(
                q_nat[sample],
                tail_kv,
                indices[sample] - base_slot,
                positions[sample],
                cos_sin,
                sink,
                tl[sample],
                page_size=page_size,
            )
            assert _normalized_error(actual, expected) < 3e-3
            assert float((lse[sample].cpu() - expected_lse).abs().max().item()) < 5e-3
    finally:
        del big_pool
        torch.cuda.empty_cache()


def test_swa_draft_prefix_cache_and_multistream_graphs():
    """Verify prefix-cached non-shared q_len=1, mixed <=144 SwaRowState reuse edge cases,
    and concurrent multi-stream / multi-CUDAGraph replay toggling <=144 and >144 lengths.
    """
    device = torch.device("cuda")
    torch.manual_seed(909)
    page_size = 128
    num_blocks = 64
    total_slots = num_blocks * page_size
    kv_pool = _quantize_v41_fp8(
        torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    )
    cos_sin = _build_cos_sin_cache(4096, device)
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5

    # 1) Prefix-cached non-shared q_len=1 (indices[:, :64] identical across all rows, tail differs)
    s_q = 96
    q_p = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    pos_p = torch.arange(s_q, device=device, dtype=torch.int32) + 100
    idx_p = torch.randint(0, total_slots, (s_q, 256), device=device, dtype=torch.int32)
    idx_p[:, :64] = torch.arange(64, device=device, dtype=torch.int32)[None, :]
    tl_p = torch.full((s_q,), 131, device=device, dtype=torch.int32)
    out_p, sf_p, lse_p = _run_fused_decode_ptpc4096(q_p, kv_pool, idx_p, pos_p, cos_sin, sink, tl_p)
    sample = [0, 1, 2, 47, 94, 95]
    exp_p, exp_lse_p = _ref_fused_decode(
        q_p[sample], kv_pool, idx_p[sample], pos_p[sample], cos_sin, sink, tl_p[sample], page_size=page_size
    )
    assert _normalized_error(_dequantize_fused_ptpc4096(out_p[sample], sf_p[sample]).cpu(), exp_p) < 3e-3
    assert float((lse_p[sample].cpu() - exp_lse_p).abs().max().item()) < 5e-3

    # 2) Mixed <=144 edge cases inside kDraftRange (majority shared len=131 with len=0,
    #    all-invalid, mixed group lengths <=144, and a non-shared group <=144)
    bs_m = 32
    s_m = bs_m * 3
    q_m = (torch.randn((s_m, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    pos_m = torch.arange(s_m, device=device, dtype=torch.int32) + 64
    base_m = (torch.arange(bs_m, device=device, dtype=torch.int32) * 160) % (total_slots - 256)
    idx_m = (base_m[:, None] + torch.arange(256, device=device, dtype=torch.int32)[None, :]).repeat_interleave(
        3, dim=0
    ).contiguous()
    tl_m = torch.full((s_m,), 131, device=device, dtype=torch.int32)
    tl_m[0:3] = 0                    # group 0: empty
    idx_m[3:6, :] = -1               # group 1: all invalid
    tl_m[6], tl_m[7], tl_m[8] = 32, 131, 144  # group 2: mixed <=144 lengths
    idx_m[9:12, :131] = torch.randint(0, total_slots, (3, 131), device=device, dtype=torch.int32)  # group 3: non-shared
    out_m, sf_m, lse_m = _run_fused_decode_ptpc4096(q_m, kv_pool, idx_m, pos_m, cos_sin, sink, tl_m)
    assert (out_m[0:6].float() == 0).all()
    assert torch.isinf(lse_m[0:6]).all() and (lse_m[0:6] > 0).all()
    check_m = [6, 7, 8, 9, 10, 11, 12, 13, 14, s_m - 1]
    exp_m, exp_lse_m = _ref_fused_decode(
        q_m[check_m], kv_pool, idx_m[check_m], pos_m[check_m], cos_sin, sink, tl_m[check_m], page_size=page_size
    )
    assert _normalized_error(_dequantize_fused_ptpc4096(out_m[check_m], sf_m[check_m]).cpu(), exp_m) < 3e-3
    assert float((lse_m[check_m].cpu() - exp_lse_m).abs().max().item()) < 5e-3

    # 3) Concurrent multi-stream + multi-CUDAGraph replay and in-place topk_length toggle
    #    covering both single-wave (bs=32) and multi-wave persistent (bs=64) schedules
    for bs_g in (32, 64):
        s_g = bs_g * 3
        q_g = (torch.randn((s_g, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        pos_g = torch.arange(s_g, device=device, dtype=torch.int32) + 64
        base_g = (torch.arange(bs_g, device=device, dtype=torch.int32) * 96) % (total_slots - 256)
        idx_shared = (base_g[:, None] + torch.arange(256, device=device, dtype=torch.int32)[None, :]).repeat_interleave(
            3, dim=0
        ).contiguous()
        tl_131 = torch.full((s_g,), 131, device=device, dtype=torch.int32)
        tl_200 = torch.full((s_g,), 200, device=device, dtype=torch.int32)
        ref_o1, ref_sf1, ref_l1 = _run_fused_decode_ptpc4096(q_g, kv_pool, idx_shared, pos_g, cos_sin, sink, tl_131)
        ref_o2, ref_sf2, ref_l2 = _run_fused_decode_ptpc4096(q_g, kv_pool, idx_shared, pos_g, cos_sin, sink, tl_200)
        torch.cuda.synchronize()

        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.stream(s1):
            with torch.cuda.graph(g1, stream=s1):
                go1, gsf1, gl1 = _run_fused_decode_ptpc4096(q_g, kv_pool, idx_shared, pos_g, cos_sin, sink, tl_131)
        with torch.cuda.stream(s2):
            with torch.cuda.graph(g2, stream=s2):
                go2, gsf2, gl2 = _run_fused_decode_ptpc4096(q_g, kv_pool, idx_shared, pos_g, cos_sin, sink, tl_200)
        torch.cuda.synchronize()

        for _ in range(5):
            with torch.cuda.stream(s1):
                g1.replay()
            with torch.cuda.stream(s2):
                g2.replay()
        torch.cuda.synchronize()

        assert torch.equal(go1.view(torch.uint8), ref_o1.view(torch.uint8))
        assert torch.equal(gsf1, ref_sf1) and torch.equal(gl1, ref_l1)
        assert torch.equal(go2.view(torch.uint8), ref_o2.view(torch.uint8))
        assert torch.equal(gsf2, ref_sf2) and torch.equal(gl2, ref_l2)

        # Single captured graph mutating topk_length in-place across <=144 reuse (131) <-> >144 (200)
        tl_mut = tl_131.clone()
        gm = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s1):
            with torch.cuda.graph(gm, stream=s1):
                gom, gsfm, glm = _run_fused_decode_ptpc4096(q_g, kv_pool, idx_shared, pos_g, cos_sin, sink, tl_mut)
        torch.cuda.synchronize()
        for target_tl, (ro, rsf, rl) in (
            (tl_131, (ref_o1, ref_sf1, ref_l1)),
            (tl_200, (ref_o2, ref_sf2, ref_l2)),
            (tl_131, (ref_o1, ref_sf1, ref_l1)),
        ):
            tl_mut.copy_(target_tl)
            with torch.cuda.stream(s1):
                gm.replay()
            torch.cuda.synchronize()
            assert torch.equal(gom.view(torch.uint8), ro.view(torch.uint8))
            assert torch.equal(gsfm, rsf) and torch.equal(glm, rl)


@pytest.mark.parametrize(
    "width,bs,topk,eff_len",
    [
        # q_len=4 (MTP-3): FullStripe (bs=10,16), balanced 39-group kDraftRange (bs=20),
        #                  persistent 39-CTA kDraftRange (bs=32,64,128,256), unpadded topk=132
        (4, 10, 256, 132),
        (4, 16, 256, 132),
        (4, 20, 256, 132),
        (4, 32, 256, 132),
        (4, 32, 132, None),
        (4, 64, 256, 132),
        (4, 128, 256, 132),
        (4, 256, 256, 132),
        # q_len=5 (MTP-4): FullStripe (bs=8,13), balanced 39-group kDraftRange (bs=16,20),
        #                  persistent 39-CTA kDraftRange (bs=32,64,128,256), unpadded topk=133
        (5, 8, 256, 133),
        (5, 13, 256, 133),
        (5, 16, 256, 133),
        (5, 20, 256, 133),
        (5, 32, 256, 133),
        (5, 32, 133, None),
        (5, 64, 256, 133),
        (5, 128, 256, 133),
        (5, 256, 256, 133),
    ],
)
def test_swa_draft_shared_gw45(width: int, bs: int, topk: int, eff_len: Optional[int]):
    """Verify q_len=4 (MTP-3) and q_len=5 (MTP-4) shared draft SWA across FullStripe and kDraftRange."""
    device = torch.device("cuda")
    torch.manual_seed(1000 + width * 100 + bs + topk)
    s_q = bs * width
    page_size = 128
    blocks_per_req = 2
    num_blocks = min(bs * blocks_per_req, 512)
    total_slots = num_blocks * page_size

    q_nat = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    kv_pool = _quantize_v41_fp8(
        torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    )
    cos_sin = _build_cos_sin_cache(4096, device)
    positions = torch.arange(s_q, device=device, dtype=torch.int32) % 2048 + 128
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5

    req_ids = torch.arange(bs, device=device, dtype=torch.int32)
    valid_len = eff_len if eff_len is not None else topk
    bases = (req_ids * 256) % (total_slots - valid_len)
    indices = torch.full((bs, topk), -1, device=device, dtype=torch.int32)
    indices[:, :valid_len] = bases[:, None] + torch.arange(valid_len, device=device, dtype=torch.int32)[None, :]
    indices = indices.repeat_interleave(width, dim=0).contiguous()
    topk_length = (
        torch.full((s_q,), eff_len, device=device, dtype=torch.int32) if eff_len is not None else None
    )

    out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(
        q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
    )
    out_fp8_2, out_sf_2, lse_2 = _run_fused_decode_ptpc4096(
        q_nat, kv_pool, indices, positions, cos_sin, sink, topk_length
    )
    assert torch.equal(out_fp8.view(torch.uint8), out_fp8_2.view(torch.uint8))
    assert torch.equal(out_sf, out_sf_2)
    assert torch.equal(lse, lse_2)

    # Check every position within the first, middle, and last request (exercises full64 + half32 + splits)
    mid_req = (bs // 2) * width
    sample = sorted(
        set(range(width))
        | set(range(mid_req, mid_req + width))
        | set(range(s_q - width, s_q))
    )
    actual = _dequantize_fused_ptpc4096(out_fp8[sample], out_sf[sample]).cpu()
    expected, expected_lse = _ref_fused_decode(
        q_nat[sample],
        kv_pool,
        indices[sample],
        positions[sample],
        cos_sin,
        sink,
        topk_length[sample] if topk_length is not None else None,
        page_size=page_size,
    )
    assert _normalized_error(actual, expected) < 3e-3
    assert float((lse[sample].cpu() - expected_lse).abs().max().item()) < 5e-3


def test_swa_draft_sq120_ambiguity_and_mixed_gw45():
    """Verify 3-way s_q=120 batches (40x3 / 30x4 / 24x5), mixed-length q_len=4/5 batches
    (including empty/invalid head rows and >144 ragged rows), and in-place CUDAGraph
    topk_length toggles for q_len=4 and q_len=5.
    """
    device = torch.device("cuda")
    torch.manual_seed(1111)
    page_size = 128
    num_blocks = 128
    total_slots = num_blocks * page_size
    kv_pool = _quantize_v41_fp8(
        torch.randn((num_blocks, page_size, 1, DIM), device=device, dtype=torch.bfloat16) * 0.4
    )
    cos_sin = _build_cos_sin_cache(4096, device)
    sink = torch.randn((HEADS,), device=device, dtype=torch.float32) * 0.5

    # 1) 3-way ambiguous s_q = 120: 40x3, 30x4, 24x5 (all divisible by 3, 4, and 5)
    s_q = 120
    q_120 = (torch.randn((s_q, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
    pos_120 = torch.arange(s_q, device=device, dtype=torch.int32) + 64
    for width, bs in ((3, 40), (4, 30), (5, 24)):
        eff_len = 128 + width
        bases = (torch.arange(bs, device=device, dtype=torch.int32) * 256) % (total_slots - 256)
        idx = torch.full((bs, 256), -1, device=device, dtype=torch.int32)
        idx[:, :eff_len] = bases[:, None] + torch.arange(eff_len, device=device, dtype=torch.int32)[None, :]
        idx = idx.repeat_interleave(width, dim=0).contiguous()
        tl = torch.full((s_q,), eff_len, device=device, dtype=torch.int32)
        out_fp8, out_sf, lse = _run_fused_decode_ptpc4096(q_120, kv_pool, idx, pos_120, cos_sin, sink, tl)
        sample = sorted({0, 1, 2, 3, 4, 5, 60, 61, 62, 63, 64, 115, 116, 117, 118, 119})
        exp, exp_lse = _ref_fused_decode(
            q_120[sample], kv_pool, idx[sample], pos_120[sample], cos_sin, sink, tl[sample], page_size=page_size
        )
        assert _normalized_error(_dequantize_fused_ptpc4096(out_fp8[sample], out_sf[sample]).cpu(), exp) < 3e-3
        assert float((lse[sample].cpu() - exp_lse).abs().max().item()) < 5e-3

    # 2) Mixed-length q_len=4 and q_len=5 batches inside persistent 39-CTA kDraftRange:
    #    - Case A: <=144 mixed (req 0 empty, req 1 all-invalid, req 2 mixed <=144, req 3 non-shared)
    #    - Case B: ragged <=144 & >144 (req 4 has L=200 > 144)
    for width, bs in ((4, 32), (5, 32)):
        s_m = bs * width
        eff_len = 128 + width
        q_m = (torch.randn((s_m, HEADS, DIM), device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        pos_m = torch.arange(s_m, device=device, dtype=torch.int32) + 80
        bases = (torch.arange(bs, device=device, dtype=torch.int32) * 256) % (total_slots - 256)
        idx_m = (bases[:, None] + torch.arange(256, device=device, dtype=torch.int32)[None, :]).repeat_interleave(
            width, dim=0
        ).contiguous()
        tl_m = torch.full((s_m,), eff_len, device=device, dtype=torch.int32)
        # req 0 empty (L=0), req 1 all-invalid, req 2 mixed <=144 lengths, req 3 non-shared
        tl_m[0:width] = 0
        idx_m[width : 2 * width, :] = -1
        for j in range(width):
            tl_m[2 * width + j] = 32 + j * 28  # all <= 144
        idx_m[3 * width : 4 * width, :eff_len] = torch.randint(
            0, total_slots, (width, eff_len), device=device, dtype=torch.int32
        )

        # Case A: <=144 kDraftRange with head req 0 empty
        out_a, sf_a, lse_a = _run_fused_decode_ptpc4096(q_m, kv_pool, idx_m, pos_m, cos_sin, sink, tl_m)
        assert (out_a[0 : 2 * width].float() == 0).all()
        assert torch.isinf(lse_a[0 : 2 * width]).all() and (lse_a[0 : 2 * width] > 0).all()
        check_rows = list(range(2 * width, 5 * width)) + [s_m - width, s_m - 1]
        exp_a, exp_lse_a = _ref_fused_decode(
            q_m[check_rows], kv_pool, idx_m[check_rows], pos_m[check_rows], cos_sin, sink, tl_m[check_rows],
            page_size=page_size,
        )
        assert _normalized_error(_dequantize_fused_ptpc4096(out_a[check_rows], sf_a[check_rows]).cpu(), exp_a) < 3e-3
        assert float((lse_a[check_rows].cpu() - exp_lse_a).abs().max().item()) < 5e-3

        # Case B: inject req 4 with L=200 (>144) -> mixed <=144 / >144 ragged batch
        tl_b = tl_m.clone()
        tl_b[4 * width : 5 * width] = 200
        out_b, sf_b, lse_b = _run_fused_decode_ptpc4096(q_m, kv_pool, idx_m, pos_m, cos_sin, sink, tl_b)
        assert (out_b[0 : 2 * width].float() == 0).all()
        assert torch.isinf(lse_b[0 : 2 * width]).all() and (lse_b[0 : 2 * width] > 0).all()
        exp_b, exp_lse_b = _ref_fused_decode(
            q_m[check_rows], kv_pool, idx_m[check_rows], pos_m[check_rows], cos_sin, sink, tl_b[check_rows],
            page_size=page_size,
        )
        assert _normalized_error(_dequantize_fused_ptpc4096(out_b[check_rows], sf_b[check_rows]).cpu(), exp_b) < 3e-3
        assert float((lse_b[check_rows].cpu() - exp_lse_b).abs().max().item()) < 5e-3

        # Case C: CUDAGraph in-place topk_length toggle (eff_len <-> 200 <-> 128)
        tl_1 = torch.full((s_m,), eff_len, device=device, dtype=torch.int32)
        tl_2 = torch.full((s_m,), 200, device=device, dtype=torch.int32)
        tl_3 = torch.full((s_m,), 128, device=device, dtype=torch.int32)
        refs = [
            _run_fused_decode_ptpc4096(q_m, kv_pool, idx_m, pos_m, cos_sin, sink, t)
            for t in (tl_1, tl_2, tl_3)
        ]
        torch.cuda.synchronize()
        tl_mut = tl_1.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            go, gsf, gl = _run_fused_decode_ptpc4096(q_m, kv_pool, idx_m, pos_m, cos_sin, sink, tl_mut)
        torch.cuda.synchronize()
        for target_tl, (ro, rsf, rl) in ((tl_1, refs[0]), (tl_2, refs[1]), (tl_3, refs[2]), (tl_1, refs[0])):
            tl_mut.copy_(target_tl)
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(go.view(torch.uint8), ro.view(torch.uint8))
            assert torch.equal(gsf, rsf) and torch.equal(gl, rl)
