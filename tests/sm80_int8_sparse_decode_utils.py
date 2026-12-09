"""Fixtures and independent references for 656-byte signed INT8 sparse decode."""

from dataclasses import dataclass

import numpy as np
import torch


SEED = 20261203
PAGE = 64
TOPK = 2048
PREFIXES = (4000, 8000, 16000, 32000, 64000, 128000)
SM_SCALE = 576 ** -0.5


def pack_int8_kv(kv):
    """Quantize BF16 [..., 1, 576] KV to signed bytes; retain FP32 scales/RoPE."""
    if kv.dtype != torch.bfloat16 or kv.shape[-2:] != (1, 576):
        raise ValueError("KV must be BF16 with trailing shape [1, 576]")
    if not torch.isfinite(kv).all().item():
        raise ValueError("The quantization fixture requires finite KV")
    groups = kv[..., :512].float().reshape(-1, 4, 128)
    scales = groups.abs().amax(dim=-1) / 127.0
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    values = torch.round(groups / scales[..., None]).clamp(-127, 127).to(torch.int8)
    rope = kv[..., 512:].reshape(-1, 64).contiguous()
    packed = torch.cat((values.reshape(-1, 512), scales.contiguous().view(torch.int8),
                        rope.view(torch.int8)), dim=-1)
    return packed.view(*kv.shape[:-1], 656)


def unpack_int8_kv(packed):
    """Read reference values from encoded bytes, including strided page tensors."""
    if packed.dtype != torch.int8 or packed.shape[-2:] != (1, 656):
        raise ValueError("Packed KV must be signed INT8 with trailing shape [1, 656]")
    rows = packed.reshape(-1, 656)
    values = rows[:, :512].float().reshape(-1, 4, 128)
    scales = rows[:, 512:528].contiguous().view(torch.float32)
    rope = rows[:, 528:].contiguous().view(torch.bfloat16)
    latent = (values * scales[..., None]).reshape(-1, 512).bfloat16()
    return torch.cat((latent, rope), dim=-1).view(*packed.shape[:-1], 576)


def reference_decode(q, kv, indices, topk_length=None):
    """FP32 selected-KV oracle; empty rows return output=0 and LSE=+inf."""
    rows = kv.reshape(-1, 576)
    if (indices >= len(rows)).any().item():
        raise ValueError("A physical KV index exceeds the allocated cache")
    selected = rows[indices.clamp_min(0).long()].float()
    valid = indices >= 0
    if topk_length is not None:
        positions = torch.arange(indices.shape[-1], device=indices.device)
        valid = valid & (positions[None, None, :] < topk_length[:, None, None])
    scores = torch.einsum("bshd,bskd->bshk", q.float(), selected) * SM_SCALE
    scores.masked_fill_(~valid[:, :, None, :], float("-inf"))
    lse = scores.logsumexp(dim=-1)
    empty = ~valid.any(dim=-1)
    safe_lse = torch.where(empty[:, :, None], torch.zeros_like(lse), lse)
    weights = torch.exp(scores - safe_lse[..., None])
    out = torch.einsum("bshk,bskv->bshv", weights, selected[..., :512])
    lse = lse.masked_fill(empty[:, :, None], float("inf"))
    return out, lse.transpose(1, 2)


def error_metrics(actual, expected):
    """Report finite-valued error metrics; handle sentinel LSE separately."""
    x, y = actual.float().reshape(-1), expected.float().reshape(-1)
    difference = x - y
    return {
        "maxabs": difference.abs().max().item(),
        "rmse": difference.square().mean().sqrt().item(),
        "relative_l2": (difference.norm() / y.norm().clamp_min(1e-30)).item(),
        "cosine": torch.nn.functional.cosine_similarity(x, y, dim=0).item(),
    }


@dataclass
class DecodeFixture:
    original: torch.Tensor
    dequantized: torch.Tensor
    packed: torch.Tensor
    queries: tuple
    indices: tuple


def make_decode_fixture(prefix, steps=1000, heads=64, access="spread",
                        device="cuda", seed=SEED, topk=TOPK):
    """Create paired inputs before timing, with a shared physical page permutation.

    At step t (one-based), indices address only prefix+t logical slots. Caches
    already contain every step's KV; the benchmark measures the decode reader.
    """
    if steps < 1 or heads < 1 or topk < 1 or prefix + 1 < topk:
        raise ValueError("Require positive steps/heads/topk and prefix+1 >= topk")
    if access not in ("spread", "fixed"):
        raise ValueError("access must be spread or fixed")
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    pages = (prefix + steps + PAGE - 1) // PAGE
    source = torch.randn((pages * PAGE, 576), device=device,
                         dtype=torch.bfloat16, generator=generator)
    source[0, :128] = 0
    source[1, :128] = -3
    source[2, 0] = 32
    source[3, 128:256] *= 4
    permutation = rng.permutation(pages)
    physical = torch.empty_like(source.view(pages, PAGE, 1, 576))
    physical[torch.as_tensor(permutation, device=device)] = source.view(pages, PAGE, 1, 576)
    packed = pack_int8_kv(physical)
    dequantized = unpack_int8_kv(packed)
    queries = torch.randn((steps, 1, 1, heads, 576), device=device,
                          dtype=torch.bfloat16, generator=generator)
    fixed = rng.choice(prefix + 1, topk, replace=False)
    indices = np.empty((steps, topk), dtype=np.int32)
    for t in range(1, steps + 1):
        slots = fixed if access == "fixed" else rng.choice(prefix + t, topk, replace=False)
        indices[t - 1] = permutation[slots // PAGE] * PAGE + slots % PAGE
    indices = torch.from_numpy(indices).to(device).view(steps, 1, 1, topk)
    return DecodeFixture(physical, dequantized, packed,
                         tuple(queries.unbind()), tuple(indices.unbind()))


def invoke_decode(flash_mla, q, cache, indices, metadata, cache_seqlens=None, **kwargs):
    """Use the legacy scheduler flag and an explicit signed cache dtype."""
    return flash_mla.flash_mla_with_kvcache(
        q=q, k_cache=cache, block_table=None, cache_seqlens=cache_seqlens,
        head_dim_v=512, tile_scheduler_metadata=metadata, num_splits=None,
        softmax_scale=SM_SCALE, causal=False,
        is_fp8_kvcache=cache.dtype != torch.bfloat16, indices=indices, **kwargs,
    )
