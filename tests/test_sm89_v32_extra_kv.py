"""SM89 packed V3.2 sparse decode with a secondary KV cache."""

import math

import pytest
import torch

import flash_mla


def packed(value):
    # 512 FP8 NoPE bytes, four FP32 scales, 64 zero BF16 RoPE entries.
    data = torch.zeros((4096, 656), dtype=torch.uint8, device="cuda")
    values = torch.full((4096, 512), value, dtype=torch.bfloat16, device="cuda")
    data[:, :512] = values.to(torch.float8_e4m3fn).view(torch.uint8)
    data[:, 512:528].view(torch.float32).fill_(1.0)
    return data.view(torch.float8_e4m3fn).view(-1, 64, 1, 656)


def indices(batch, valid, width):
    pos = torch.arange(width, device="cuda", dtype=torch.int32)
    return torch.where(pos < valid, pos + 64, -1).repeat(batch, 1, 1).contiguous()


def decode(q, primary, extra=None, **kwargs):
    secondary, extra_ids = extra if extra is not None else (None, None)
    return flash_mla.flash_mla_with_kvcache(
        q=q,
        k_cache=primary[0],
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        tile_scheduler_metadata=flash_mla.FlashMLASchedMeta(),
        softmax_scale=1 / math.sqrt(576),
        is_fp8_kvcache=True,
        indices=primary[1],
        extra_k_cache=secondary,
        extra_indices_in_kvcache=extra_ids,
        **kwargs,
    )


@pytest.fixture(scope="module", autouse=True)
def environment():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires an SM89 PPU and PPU FlashMLA")


@pytest.mark.parametrize(
    "batch,n,width", [(1, 128, 128), (1, 640, 640), (1, 640, 2048), (4, 128, 2048), (8, 2048, 2048)]
)
@pytest.mark.parametrize("mode", ["prefix", "window", "both", "swapped"])
def test_packed_v32(batch, n, width, mode):
    # Q=0 makes every valid score zero, so probabilities are exactly uniform.
    q = torch.zeros((batch, 1, 64, 576), device="cuda", dtype=torch.bfloat16)
    prefix = packed(1.0), indices(batch, n, width)
    window = packed(2.0), indices(batch, 128, 128)
    primary, extra, count, total = {
        "prefix": (prefix, None, n, n),
        "window": (window, None, 128, 256),
        "both": (prefix, window, n + 128, n + 256),
        "swapped": (window, prefix, n + 128, n + 256),
    }[mode]
    out, lse = decode(q, primary, extra)
    mean, log_z = total / count, math.log(count)
    assert out.shape == (batch, 1, 64, 512)
    assert lse.numel() == batch * 64
    y, z = out.float(), lse.float()
    dy = (y - mean).abs().max().item()
    dz = (z - log_z).abs().max().item()
    msg = (
        f"{mode} B={batch} n={n}/{width} actual=({y.flatten()[0].item():.6f},"
        f"{z.flatten()[0].item():.6f}) expected=({mean:.6f},{log_z:.6f}) "
        f"max_abs_error=({dy:.6f},{dz:.6f})"
    )
    print(msg)
    assert dy <= 0.015 and dz <= 0.002, msg


def pack(pages, page_size, generator):
    n = pages * page_size
    raw = torch.zeros((n, 656), dtype=torch.uint8)
    # Non-unit scales in the two banks detect use of a stale scale or page stride.
    scale = torch.randint(1, 5, (n, 4), generator=generator).float() / 4
    latent = torch.randint(-3, 4, (n, 512), generator=generator).float()
    rope = torch.randn(n, 64, generator=generator).bfloat16()
    raw[:, :512] = latent.to(torch.float8_e4m3fn).view(torch.uint8)
    raw[:, 512:528].view(torch.float32).copy_(scale)
    raw[:, 528:].view(torch.bfloat16).copy_(rope)
    ref = torch.cat((latent * scale.repeat_interleave(128, 1), rope.float()), dim=1)
    storage = raw.cuda().view(torch.float8_e4m3fn).view(pages, page_size, 1, 656)
    return storage, ref


@pytest.mark.parametrize("invariant", [False, True])
@pytest.mark.parametrize("lengths", [False, True])
@pytest.mark.parametrize(
    "b,s,h,k,w,p0,p1",
    [
        (1, 1, 64, 128, 128, 64, 64),
        (2, 4, 64, 640, 128, 64, 32),
        (8, 1, 64, 2048, 128, 64, 64),
        (3, 2, 128, 256, 77, 32, 64),
        (2, 1, 64, 192, 65, 64, 64),
        (2, 1, 64, 65, 192, 64, 64),
        (3, 2, 128, 77, 65, 61, 32),
    ],
)
def test_two_pools(invariant, lengths, b, s, h, k, w, p0, p1):
    gen = torch.Generator().manual_seed(7983)
    q = torch.randn(b, s, h, 576, generator=gen).bfloat16()
    banks = [pack(31, p0, gen), pack(83, p1, gen)]
    idx = []
    lengths_list = []
    for bank, width in enumerate((k, w)):
        rows = banks[bank][1].size(0)
        ids = torch.randint(rows, (b, s, width), generator=gen, dtype=torch.int32)
        ids[:, :, ::11] = -1
        n = torch.full((b,), width, dtype=torch.int32)
        if b > 1:
            n[1] = [0, w - 2][bank]
        if b > 2:
            n[2] = [k - 19, 0][bank]
        if b > 3:
            n[3:] -= torch.arange(1, b - 2, dtype=torch.int32) * 3
        if not lengths:
            ids.masked_fill_(torch.arange(width)[None, None, :] >= n[:, None, None], -1)
        idx.append(ids)
        lengths_list.append(n)
    args = dict(
        q=q.cuda(),
        k_cache=banks[0][0],
        indices=idx[0].cuda(),
        extra_k_cache=banks[1][0],
        extra_indices_in_kvcache=idx[1].cuda(),
        head_dim_v=512,
        softmax_scale=1 / math.sqrt(576),
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=flash_mla.FlashMLASchedMeta(),
        is_fp8_kvcache=True,
        enable_batch_invariant=invariant,
    )
    if lengths:
        args.update(
            topk_length=lengths_list[0].cuda(), extra_topk_length=lengths_list[1].cuda()
        )
    out, lse = flash_mla.flash_mla_with_kvcache(**args)
    expected = torch.empty_like(q[..., :512], dtype=torch.float32)
    normalization = torch.empty((b, h, s))
    for i in range(b):
        for j in range(s):
            keys = []
            for pool in (0, 1):
                positions = idx[pool][i, j, : lengths_list[pool][i].item()]
                keys.append(banks[pool][1][positions[positions >= 0].long()])
            keys = torch.cat(keys)
            scores = q[i, j].float() @ keys.T / math.sqrt(576)
            expected[i, j] = scores.softmax(-1) @ keys[:, :512]
            normalization[i, :, j] = scores.logsumexp(-1)
    y = out.float().cpu()
    z = lse.float().cpu()
    torch.testing.assert_close(y, expected, atol=0.015, rtol=0.012)
    torch.testing.assert_close(z, normalization, atol=0.004, rtol=0)


@pytest.mark.parametrize("k,w", [(128, 0), (65, 0), (0, 65), (0, 0)])
def test_empty_index_rows(k, w):
    q = torch.zeros((1, 1, 64, 576), device="cuda", dtype=torch.bfloat16)
    primary = packed(1.0), indices(1, k, k)
    extra = packed(2.0)[:3 if w else 0], indices(1, w, w)
    out, lse = decode(q, primary, extra)
    expected = 1.0 if k else 2.0 if w else 0.0
    log_z = math.log(k + w) if k + w else math.inf
    torch.testing.assert_close(out.float(), torch.full_like(out.float(), expected))
    torch.testing.assert_close(lse, torch.full_like(lse, log_z), atol=0.004, rtol=0)


@pytest.mark.parametrize("invariant", [False, True])
def test_strided_pool_lengths(invariant):
    # Column views must be read identically by the scheduler and the kernel.
    lengths = torch.tensor([[128, 128], [0, 128], [65, -1], [-1, 999], [999, 64]],
                           dtype=torch.int32, device="cuda")
    b = len(lengths)
    q = torch.zeros((b, 1, 64, 576), device="cuda", dtype=torch.bfloat16)
    ids = indices(b, 128, 128)
    out, lse = decode(q, (packed(1.0), ids), (packed(2.0), ids),
                      topk_length=lengths[:, 0], extra_topk_length=lengths[:, 1],
                      enable_batch_invariant=invariant)
    n, m = lengths.float().clamp(0, 128).unbind(1)
    mean = ((n + 2 * m) / (n + m)).view(b, 1, 1, 1)
    torch.testing.assert_close(out.float(), mean.expand_as(out), atol=0.015, rtol=0)
    log_z = (n + m).log().view(b, 1, 1)
    torch.testing.assert_close(lse, log_z.expand_as(lse), atol=0.004, rtol=0)


def test_prefix_view_has_independent_capacity():
    q = torch.zeros((1, 1, 64, 576), device="cuda", dtype=torch.bfloat16)
    cache = packed(1.0)
    extra = cache[:3]
    extra.copy_(packed(2.0)[:3])
    ids = indices(1, 128, 128)
    out, lse = decode(q, (cache, ids + 192), (extra, ids))
    torch.testing.assert_close(out.float(), torch.full_like(out.float(), 1.5))
    torch.testing.assert_close(
        lse.float(), torch.full_like(lse.float(), math.log(256)), atol=0.004, rtol=0
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "kv_only",
        "index_only",
        "shape",
        "dtype",
        "length",
        "host_length",
        "empty_cache",
        "base",
        "stride",
    ],
)
def test_extra_arguments(invalid):
    q = torch.zeros((1, 1, 64, 576), device="cuda", dtype=torch.bfloat16)
    ids = indices(1, 128, 128)
    extra = packed(2.0)
    args = dict(extra_k_cache=extra, extra_indices_in_kvcache=ids)
    if invalid == "kv_only":
        del args["extra_indices_in_kvcache"]
    elif invalid == "index_only":
        del args["extra_k_cache"]
    elif invalid == "shape":
        args["extra_indices_in_kvcache"] = ids.expand(2, 1, 128)
    elif invalid == "dtype":
        args["extra_indices_in_kvcache"] = ids.long()
    elif invalid == "host_length":
        args["extra_topk_length"] = torch.tensor([128], dtype=torch.int32, device="cpu")
    elif invalid == "empty_cache":
        args["extra_k_cache"] = extra[:0]
    elif invalid in ("base", "stride"):
        offset = int(invalid == "base")
        stride = 64 * 656 + int(invalid == "stride")
        raw = torch.zeros(4 * stride + offset, device="cuda", dtype=torch.uint8)
        args["extra_k_cache"] = raw.view(torch.float8_e4m3fn).as_strided(
            (4, 64, 1, 656), (stride, 656, 656, 1), offset
        )
    else:
        args["extra_topk_length"] = torch.tensor(
            [128], device="cuda", dtype=torch.int64
        )
    with pytest.raises(RuntimeError, match="V3.2 extra"):
        flash_mla.flash_mla_with_kvcache(
            q=q,
            k_cache=packed(1.0),
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=flash_mla.FlashMLASchedMeta(),
            is_fp8_kvcache=True,
            indices=ids,
            **args,
        )


@pytest.mark.parametrize("invalid", ["host", "shape", "dtype", "sink"])
def test_primary_arguments(invalid):
    q = torch.zeros((1, 1, 64, 576), device="cuda", dtype=torch.bfloat16)
    ids = indices(1, 128, 128)
    args = {
        "host": dict(topk_length=torch.tensor([128], device="cpu", dtype=torch.int32)),
        "shape": dict(topk_length=ids[:, 0, :2]),
        "dtype": dict(topk_length=ids[:, 0, 0].long()),
        "sink": dict(attn_sink=torch.zeros(63, device="cuda", dtype=torch.float32)),
    }[invalid]
    with pytest.raises(RuntimeError, match="V3.2 (primary|attn_sink)"):
        decode(q, (packed(1.0), ids), (packed(2.0), ids), **args)
