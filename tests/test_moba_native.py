"""Direct block attention against an independent CPU implementation."""

import torch

from flash_mla.moba_native import MobaAttention, MobaPagePool, write_fp8_kv_cache


def test_moba_d256():
    torch.manual_seed(349)
    pages = 131
    raw = torch.zeros((pages, 11776), dtype=torch.uint8)
    cache = raw[:, :9216].view(pages, 64, 144)
    cache[:, :, :128].random_(0, 256)
    cache[:, :, 128:] = torch.randint(38, 53, (pages, 64, 16), dtype=torch.uint8)
    table = torch.randperm(pages, dtype=torch.int32)
    # Delay writing the last three tokens. Their NaN scales must not affect PV.
    cache[table[-1], -3:, 128:] = 127
    mapped = cache[table.long()].reshape(-1, 144)
    bits = torch.stack((mapped[:, :128] & 15, mapped[:, :128] >> 4), -1).flatten(1)
    magnitude = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])[(bits & 7).long()]
    scales = mapped[:, 128:].contiguous().view(torch.float8_e4m3fn).float()
    kv = magnitude * (1 - 2 * (bits >> 3).float()) * scales.repeat_interleave(16, 1)
    gpu_kv = raw.cuda()[:, :9216].view_as(cache)
    last = pages * 64 - 4
    cases = [
        [0],
        [last],
        [1, 2, 3],
        [62, 63, 64, 65, 66],
        [0, 1, 30, 31, 32, 33, 62, 63, 64, 65, 95, 96, 127, 128],
        list(range(2039, 2047)),
        list(range(2041, 2050)),
        list(range(2039, 2056)),
        list(range(last - 32, last + 1)),
    ]
    for positions in cases:
        rows = len(positions)
        blocks = torch.full((rows, 511), -1, dtype=torch.int32)
        q = torch.randn(rows, 32, 256).bfloat16()
        refs = []
        mixed_refs = []
        for i, p in enumerate(positions):
            ids = torch.randperm(p // 4)[:511]
            blocks[i, : len(ids)] = ids
            tokens = (ids[:, None] * 4 + torch.arange(4)).flatten()
            tokens = torch.cat((tokens, torch.arange(p // 4 * 4, p + 1)))
            k = kv[tokens]
            refs.append(torch.softmax(q[i].float() @ k.T / 16, dim=1) @ k)
            # FP4 MMA uses a fixed 1/8 factor before FP8 conversion.
            q8 = q[i].float().clamp(-448, 448).to(torch.float8_e4m3fn).float()
            k8 = (k / 8).to(torch.float8_e4m3fn).float()
            mixed_refs.append(torch.softmax(q8 @ k8.T / 2, dim=1) @ k)
        for mixed, reference in [(False, refs), (True, mixed_refs)]:
            expected = torch.stack(reference)
            op = MobaAttention(rows, "cuda", fp8_qk=mixed)
            args = (
                gpu_kv,
                table.cuda(),
                blocks.cuda(),
                torch.tensor(positions, dtype=torch.int32, device="cuda"),
            )
            got = op(q.cuda(), *args).clone()
            error = (got.cpu().float() - expected).flatten(1).norm(dim=1)
            assert (error < 0.006 * expected.flatten(1).norm(dim=1)).all(), error

            # Four-byte aligned Q exercises the wide-offset scalar load path.
            storage = torch.empty(q.numel() + 2, device="cuda", dtype=q.dtype)
            scalar_q = storage[2:].view_as(q).copy_(q)
            torch.testing.assert_close(op(scalar_q, *args), got, rtol=0, atol=0)


def test_all_magnitudes_and_scales():
    # With just one visible token softmax is exactly one. Every finite
    # positive E4M3 scale is crossed with all sixteen E2M1 codes.
    kv = torch.zeros((1, 64, 144), device="cuda", dtype=torch.uint8)
    packed = (
        torch.arange(0, 16, 2, dtype=torch.uint8) | (torch.arange(1, 16, 2, dtype=torch.uint8) << 4)
    ).repeat(16)
    kv[0, 0, :128] = packed.cuda()
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    vals = torch.cat([lut, -lut]).repeat(16)
    table = torch.zeros(1, dtype=torch.int32, device="cuda")
    for rows in [1, 9]:
        q = torch.zeros((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        ids = torch.full((rows, 511), -1, device="cuda", dtype=torch.int32)
        pos = torch.zeros(rows, device="cuda", dtype=torch.int32)
        for mixed in (False, True):
            op = MobaAttention(rows, "cuda", fp8_qk=mixed)
            for code in range(0, 127, 16):
                scales = torch.arange(code, code + 16, dtype=torch.uint8).clamp_max(126)
                kv[0, 0, 128:] = scales.cuda()
                y = op(q, kv, table, ids, pos)
                expected = vals * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16)
                torch.testing.assert_close(y.cpu().float(), expected.expand_as(q.cpu()), rtol=0, atol=0)


def test_nvfp4_range_and_mask():
    # 6 * 448 exceeds the FP8 range. The padded positions carry NaN scales.
    cache = torch.full((1, 64, 144), 127, dtype=torch.uint8)
    cache[0, :2, :128] = 0x77
    cache[0, 0, 128:] = 126  # 448
    cache[0, 1, 128:] = 118  # 224
    table = torch.zeros(1, device="cuda", dtype=torch.int32)
    for rows in (1, 8, 9):
        pos = torch.ones(rows, device="cuda", dtype=torch.int32)
        ids = torch.full((rows, 511), -1, device="cuda", dtype=torch.int32)
        q = torch.zeros(rows, 32, 256, dtype=torch.bfloat16)
        q[:, :, 0] = 1 / 64
        for mixed in (False, True):
            keys = torch.tensor([2688.0, 1344.0])
            if mixed:
                # 336 and 168 are in range, but both round in E4M3FN.
                keys = (keys / 8).to(torch.float8_e4m3fn).float() * 8
            prob = torch.softmax(keys / 1024, dim=0)
            expected = 2688 * prob[0] + 1344 * prob[1]
            op = MobaAttention(rows, "cuda", fp8_qk=mixed)
            got = op(q.cuda(), cache.cuda(), table, ids, pos)
            torch.testing.assert_close(got.float().cpu(), expected.expand_as(q), rtol=0.006, atol=0)


def test_decode_scratch_reuse():
    # Saturate all 32 splits first, then leave most of them empty. The
    # merge must ignore stale scratch even with a nonzero previous result.
    torch.manual_seed(508)
    table = torch.randperm(33, dtype=torch.int32, device="cuda")
    kv = torch.full((33, 64, 144), 56, device="cuda", dtype=torch.uint8)
    kv[..., :128].fill_(0x44)
    for rows in (1, 4, 8):
        q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
        p = torch.full((rows,), 2047, device="cuda", dtype=torch.int32)
        for mixed in (False, True):
            op = MobaAttention(rows, "cuda", fp8_qk=mixed)
            op(q, kv, table, ids, p)
            op.partial.fill_(float("nan"))
            op.stats.fill_(float("nan"))
            short = torch.zeros_like(p)
            got = op(q, kv, table, torch.full_like(ids, -1), short)
            torch.testing.assert_close(got, torch.full_like(q, 2), atol=0, rtol=0)


def test_pipeline_alignment_and_tail():
    # Force the 4-byte Q fallback, 8-byte scratch alignment and both KV
    # buffer parities. The final block has unwritten tokens with NaN scales.
    torch.manual_seed(682)
    device = "cuda"
    kv = torch.randint(0, 256, (33, 64, 144), dtype=torch.uint8, device=device)
    kv[:, :, 128:].random_(25, 56)
    pages = torch.randperm(33, dtype=torch.int32, device=device)
    kv[pages[-1], -3:, 128:] = 127
    positions = [0, 1, 31, 32, 64, 65, 2047, 2108, 2046, 63, 95, 96, 127, 128, 129, 2048, 2049]
    for rows in (1, 8, 9, len(positions)):
        pos = torch.tensor(positions[:rows] if rows > 1 else [2108], dtype=torch.int32, device=device)
        ids = torch.full((rows, 511), -1, dtype=torch.int32, device=device)
        for j, p in enumerate(pos.tolist()):
            n = min(p // 4, 511)
            ids[j, :n] = torch.randperm(p // 4, device=device, dtype=torch.int32)[:n]
        q = torch.randn((rows, 32, 256), dtype=torch.bfloat16, device=device)
        narrow = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
        assert narrow.data_ptr() % 16 == 4
        op = MobaAttention(rows, device)
        if rows <= 8:
            buf = op.partial
            op.partial = buf.new_empty(buf.numel() + 2)[2:].view_as(buf)
            assert op.partial.data_ptr() % 16 == 8
        expected = op(q, kv, pages, ids, pos, scale=0.09375).clone()
        assert torch.isfinite(expected).all()
        for query in (narrow, q, narrow):
            op.partial.fill_(float("nan"))
            op.stats.fill_(float("nan"))
            actual = op(query, kv, pages, ids, pos, scale=0.09375)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_head_and_column_mapping():
    # Give every head a different winner, straddling 16/32/64-token
    # boundaries. The second nonzero channel exercises all 16 PV tiles.
    sites = [
        0,
        1,
        14,
        15,
        16,
        30,
        31,
        32,
        33,
        47,
        48,
        62,
        63,
        64,
        65,
        127,
        128,
        255,
        256,
        511,
        512,
        1023,
        1024,
        1535,
        1536,
        1983,
        1984,
        2015,
        2016,
        2043,
        2044,
        2047,
    ]
    x = torch.zeros((2048, 256), dtype=torch.uint8)
    h = torch.arange(32)
    x[sites, h] = 2  # E2M1 +1
    marker = 32 + (h * 7 + 3) % 224
    x[sites, marker] = 10  # E2M1 -1
    raw = torch.full((32, 64, 144), 56, dtype=torch.uint8)
    raw[..., :128] = (x[:, ::2] | (x[:, 1::2] << 4)).view(32, 64, 128)
    table = (torch.arange(32, dtype=torch.int32) * 13 + 5) % 32
    cache = torch.empty_like(raw)
    cache[table.long()] = raw
    kv, pages = cache.cuda(), table.cuda()
    keys = torch.zeros((32, 256))
    keys[h, h], keys[h, marker] = 1, -1
    for rows in (1, 2, 3, 4, 5, 6, 7, 8, 9, 65):
        q = torch.zeros((rows, 32, 256), dtype=torch.bfloat16)
        choice = (h + torch.arange(rows)[:, None] * 11) % 32
        logit = 6 + choice % 7
        q.scatter_(2, choice[..., None], (logit * 16).bfloat16()[..., None])
        weight = logit.float().exp()[..., None]
        expected = (keys.sum(0) + (weight - 1) * keys[choice]) / (weight + 2047)
        pos = torch.full((rows,), 2047, dtype=torch.int32, device="cuda")
        ids = torch.arange(511, dtype=torch.int32, device="cuda").repeat(rows, 1)
        op = MobaAttention(rows, "cuda")
        op.partial.fill_(float("nan"))
        op.stats.fill_(float("nan"))
        actual = op(q.cuda(), kv, pages, ids, pos)
        torch.testing.assert_close(actual.float().cpu(), expected, rtol=0.009, atol=1e-7)


def test_decode_graph_replay():
    """A captured batch can switch between full and empty KV splits."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 8
        q = torch.zeros((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        pages = torch.arange(32, dtype=torch.int32, device="cuda")
        ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
        pos = torch.empty(rows, dtype=torch.int32, device="cuda")
        cache = torch.full((32, 64, 144), 56, dtype=torch.uint8, device="cuda")
        cache[..., :128] = 0x44
        for mixed, pv in ((False, False), (True, False), (True, True)):
            op = MobaAttention(rows, "cuda", fp8_qk=mixed, fp8_pv=pv)
            pos.fill_(2047)
            op(q, cache, pages, ids, pos)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                y = op(q, cache, pages, ids, pos)
            for positions in ([0, 1, 62, 63, 64, 65, 2046, 2047], [2047] * rows):
                pos.copy_(torch.tensor(positions, device="cuda", dtype=torch.int32))
                op.partial.fill_(float("nan"))
                op.stats.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(y, torch.full_like(q, 2), atol=0, rtol=0)


def _dual_reference(q, raw, valid_ids, p, scale, tile, split):
    """CPU oracle with per-tile E4M3 rounding and an unrounded softmax denominator."""
    selected = (valid_ids[:, None] * 4 + torch.arange(4)).flatten()
    selected = torch.cat((selected, torch.arange(p // 4 * 4, p + 1)))
    data = raw[selected]
    code = torch.stack((data[:, :128] & 15, data[:, :128] >> 4), dim=-1).flatten(1)
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    v = torch.cat((mag, -mag))[code.long()]
    v *= data[:, 128:].contiguous().view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)

    def fp8(x):
        return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()

    return _dual_attention(q, fp8(v / 8) * 8, scale, tile, split, guarded=not split)


def _dual_attention(q, kv, scale, tile, split, guarded=False):
    def fp8(x):
        return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()

    scores = (fp8(q.float()) @ kv.T) * scale
    maximum, total = torch.tensor(-torch.inf), torch.zeros(32, 1)
    result = torch.zeros(32, 256)
    for offset in range(0, len(kv), tile):
        logits = scores[:, offset : offset + tile]
        local_max = logits.amax(1, keepdim=True)
        new_max = torch.maximum(maximum, local_max)
        exponent = local_max if split else new_max
        if guarded and offset:
            # Retry all panels if the rounded positive E4M3 would
            # reach 448. The tie between 416 and 448 rounds up.
            trial = (logits - maximum).exp() * 28.0
            if not (trial >= 432.0).any():
                exponent = new_max = maximum
        prob = (logits - exponent).exp() * (28.0 if guarded else 448.0)
        prev = (maximum - new_max).exp()
        gain = (exponent - new_max).exp()
        result = result * prev + (fp8(prob) @ kv[offset : offset + tile]) * gain
        total = total * prev + prob.sum(1, keepdim=True) * gain
        maximum = new_max
    return result / total


def _tile(rows):
    if rows > 8 or rows in (2, 5, 6, 7):
        return 128
    return 64 if rows == 1 else 256


def _check_rounded_output(y, ref, rows, row, position):
    # The FP32 CPU GEMM and the eight hardware k32 QK steps differ
    # slightly. A probability near a rounding midpoint may change by
    # one E4M3 unit. Short rows are more sensitive to an individual term.
    e = y.float().cpu() - ref
    delta = e.norm() / ref.norm().clamp_min(1e-12)
    heads = e.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)
    limit = 0.013 if position < 256 else 0.009
    assert delta < limit and heads.amax() < 0.065, (rows, row, position, delta, heads.amax())


def test_raw_fp8_read_contract():
    device = "cuda"
    cache = torch.zeros(1, 64, 256, dtype=torch.uint8, device=device)
    b = torch.zeros(1, dtype=torch.int32, device=device)
    ids = torch.full((1, 511), -1, dtype=torch.int32, device=device)
    q = torch.zeros(1, 32, 256, dtype=torch.bfloat16, device=device)
    op = MobaAttention(1, device)
    for kv, scale in (
        (cache, 0.0),
        (cache, float("nan")),
        (cache, 1e-48),
        (cache, float("inf")),
        (cache[:, :, :144].contiguous(), 2.0),
        (cache.view(torch.int8), 1.0),
        (cache.view(torch.float8_e5m2), 1.0),
        (cache[:, :, :255], 1.0),
        (cache.new_empty(16385)[1:].view_as(cache), 1.0),
    ):
        try:
            op(q, kv, b, ids, b, kv_scale=scale)
        except RuntimeError:
            continue
        raise AssertionError("invalid read arguments accepted")
    cache.fill_(127)
    write_fp8_kv_cache(q.view(-1, 256)[:0], cache, b[:0])
    assert (cache == 127).all()


def test_dual_fp8_signed_scales():
    # Only token zero is valid. Fill speculative lanes with NaN scale codes.
    cache = torch.full((1, 64, 144), 127, device="cuda", dtype=torch.uint8)
    codes = torch.arange(16, dtype=torch.uint8)
    cache[0, 0, :128] = (codes[::2] | (codes[1::2] << 4)).repeat(16).cuda()
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    vals = torch.cat((mag, -mag)).repeat(16)
    pages = torch.zeros(1, dtype=torch.int32, device="cuda")
    for r in (1, 9):
        op = MobaAttention(r, "cuda", fp8_qk=True, fp8_pv=True)
        q = torch.zeros(r, 32, 256, device="cuda", dtype=torch.bfloat16)
        ids = torch.full((r, 511), -1, device="cuda", dtype=torch.int32)
        pos = torch.zeros(r, device="cuda", dtype=torch.int32)
        for start in range(0, 256, 16):
            sf = torch.arange(start, start + 16, dtype=torch.uint8)
            sf[(sf & 127) == 127] -= 1
            cache[0, 0, 128:] = sf.cuda()
            v = vals * sf.view(torch.float8_e4m3fn).float().repeat_interleave(16)
            expected = (v / 8).to(torch.float8_e4m3fn).float() * 8
            got = op(q, cache, pages, ids, pos).float().cpu()
            torch.testing.assert_close(got, expected.expand_as(got), rtol=0, atol=0)


def test_dual_fp8_attention():
    gen = torch.Generator().manual_seed(5192)
    raw = torch.randint(0, 256, (64 * 65, 144), dtype=torch.uint8, generator=gen)
    raw[:, 128:] = (raw[:, 128:] & 143) + 31
    table = torch.randperm(65, dtype=torch.int32, generator=gen)
    # The 64x144 page is followed by padding containing NaN scales.
    cache = torch.full((65, 11776), 127, dtype=torch.uint8)[:, :9216].view(65, 64, 144)
    cache[table] = raw.view(65, 64, 144)
    padded = torch.full((65, 11776), 127, dtype=torch.uint8, device="cuda")
    kv = padded[:, :9216].view(65, 64, 144).copy_(cache)
    pages = table.cuda()
    for n in (1, 2, 4, 7, 8, 9, 2051):
        pos = torch.tensor([0, 31, 32, 63, 64, 127, 128, 2043, 2044, 2047, 2048, 4099], dtype=torch.int32)
        pos = pos.repeat((n + len(pos) - 1) // len(pos))[:n]
        pos[-1] = 4099
        ids = torch.full((n, 511), -1, dtype=torch.int32)
        for j, p in enumerate(pos.tolist()):
            keep = torch.randperm(p // 4, generator=gen)[:511]
            ids[j, : len(keep)] = keep
        op = MobaAttention(n, "cuda", fp8_qk=True, fp8_pv=True)
        query = torch.randn(n, 32, 256, generator=gen, dtype=torch.bfloat16)
        q = query.cuda()
        args = (kv, pages, ids.cuda(), pos.cuda())
        scale = 0.09375
        y = op(q, *args, scale=scale).clone()
        assert y.isfinite().all()
        for j in sorted(set(range(min(12, n))) | {n - 1}):
            p = int(pos[j])
            ref = _dual_reference(query[j], raw, ids[j, : min(511, p // 4)], p, scale, _tile(n), n <= 8)
            _check_rounded_output(y[j], ref, n, j, p)
        narrow = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
        if n <= 8:
            op.partial = op.partial.new_empty(op.partial.numel() + 2)[2:].view_as(op.partial)
            op.partial.fill_(float("nan"))
            op.stats.fill_(float("nan"))
        restored = op(narrow, *args, scale=scale)
        torch.testing.assert_close(y, restored, rtol=0, atol=0)


def test_dual_fp8_flags():
    try:
        MobaAttention(1, "cuda", fp8_pv=True)
    except ValueError:
        return
    raise AssertionError("FP8 PV requires FP8 QK")


def _fp8_raw_reference(query, data, p, history, scale, kv_scale, rows):
    indices = (history[:, None] * 4 + torch.arange(4)).flatten()
    indices = torch.cat((indices, torch.arange(p // 4 * 4, p + 1)))
    k = data[indices].view(torch.float8_e4m3fn).float() * kv_scale
    # Only direct E4M3 uses the extended eight-way decode split.
    tile = 256 if 9 <= rows <= 16 else _tile(rows)
    return _dual_attention(query, k, scale, tile, rows <= 16, guarded=rows > 16)


def test_write_fp8_cache():
    gen = torch.Generator().manual_seed(436)
    n = 115
    key = torch.randn(n, 256, generator=gen, dtype=torch.bfloat16)
    key[0] = torch.arange(-128, 128).float() * 5
    slots = torch.randperm(128, generator=gen)[:n].clone()
    slots[3:6] = torch.tensor([-1, -18, 128])
    ok = (slots >= 0) & (slots < 128)
    for dtype, index, scale in ((torch.uint8, torch.int32, 1.0), (torch.float8_e4m3fn, torch.int64, 0.375)):
        raw = torch.full((2, 18944), 127, dtype=torch.uint8, device="cuda")
        kv = raw[:, :16384].view(2, 64, 256).view(dtype)
        x = key.cuda()
        if dtype == torch.uint8:
            x = x.new_empty(key.numel() + 2)[2:].view_as(x).copy_(x)
        else:
            x = x.unsqueeze(1)
        write_fp8_kv_cache(x, kv, slots.to("cuda", index), kv_scale=scale)
        expected = torch.full((128, 256), 127, dtype=torch.uint8)
        scaled = (key.float() * (1.0 / scale)).clamp(-448, 448)
        expected[slots[ok]] = scaled.to(torch.float8_e4m3fn).view(torch.uint8)[ok]
        assert torch.equal(kv.view(torch.uint8).cpu().reshape(128, 256), expected)
        assert (raw[:, 16384:] == 127).all()


def test_raw_fp8_attention():
    with torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator().manual_seed(299)
        length = 4101
        keys = torch.randn(length, 256, dtype=torch.bfloat16, generator=gen)
        pages = torch.randperm(65, dtype=torch.int32, generator=gen)
        slots = pages[torch.arange(length) // 64].long() * 64 + torch.arange(length) % 64
        cache = torch.full((65, 18944), 127, device="cuda", dtype=torch.uint8)
        kv = cache[:, :16384].view(65, 64, 256)
        key_gpu, pages_gpu, slots_gpu = keys.cuda(), pages.cuda(), slots.cuda()
        for r, factor in ((1, 1.0), (2, 0.5), (3, 0.25), (5, 1.0), (8, 2.0), (9, 0.5), (2051, 0.375)):
            data = (keys.float() * (1.0 / factor)).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
            q = torch.randn(r, 32, 256, dtype=torch.bfloat16, generator=gen)
            pos = torch.tensor([0, 1, 63, 64, 127, 128, 2043, 2044, 2047, 2048, 4099, 4100], dtype=torch.int32)
            pos = pos.repeat((r + len(pos) - 1) // len(pos))[:r]
            pos[-1] = length - 1
            ids = torch.full((r, 511), -1, dtype=torch.int32)
            for j, p in enumerate(pos.tolist()):
                keep = torch.randperm(p // 4, generator=gen)[:511]
                ids[j, : len(keep)] = keep
            op = MobaAttention(r, "cuda")
            fmt = torch.uint8 if r in (1, 9) else torch.float8_e4m3fn
            args = (kv.view(fmt), pages_gpu, ids.cuda(), pos.cuda())
            x = q.cuda()

            def call():
                write_fp8_kv_cache(key_gpu, args[0], slots_gpu, kv_scale=factor)
                return op(x, *args, kv_scale=factor)

            y = call().clone()
            assert y.isfinite().all()
            for j in sorted(set(range(min(12, r))) | {r - 1, r // 2}):
                p = int(pos[j])
                ref = _fp8_raw_reference(q[j], data, p, ids[j, : min(511, p // 4)], 0.0625, factor, r)
                _check_rounded_output(y[j], ref, r, j, p)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                z = call()
            cache.fill_(127)
            op.out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(y, z, rtol=0, atol=0)
            narrow = x.new_empty(x.numel() + 2)[2:].view_as(x).copy_(x)
            torch.testing.assert_close(y, op(narrow, *args, kv_scale=factor), rtol=0, atol=0)
            # Invalid speculative future tokens in the mapped current block
            # must contribute exactly zero, even if their payload contains NaN.
            cache.fill_(127)
            write_fp8_kv_cache(key_gpu[:1], args[0], slots_gpu[:1], kv_scale=factor)
            args[-1].zero_()
            result = op(x, *args, kv_scale=factor)
            expected = (data[0].view(torch.float8_e4m3fn).float() * factor).bfloat16()
            torch.testing.assert_close(result.cpu(), expected.expand_as(result), rtol=0, atol=0)


def test_raw_fp8_contract():
    key = torch.ones((2, 256), device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(2, device="cuda", dtype=torch.int32)
    cache = torch.empty(1, 64, 256, device="cuda", dtype=torch.uint8)
    for bad, s, scale in (
        (cache, slots, 0.0),
        (cache, slots, float("nan")),
        (cache, slots, float("inf")),
        (cache, slots, -1.0),
        (cache, slots[:1], 1.0),
        (cache, slots.float(), 1.0),
        (cache[..., :144], slots, 1.0),
        (cache.to(torch.int8), slots, 1.0),
        (cache.new_empty(16385)[1:].view_as(cache), slots, 1.0),
    ):
        try:
            write_fp8_kv_cache(key, bad, s, kv_scale=scale)
        except RuntimeError:
            continue
        raise AssertionError("invalid FP8 cache arguments accepted")


def test_late_fp8_peak():
    # Delayed saturation can affect a single head in the final panel.
    # Poison every row outside the logical sequence, including page gaps.
    length, rows = 385, 175
    key = torch.zeros(length, 256, dtype=torch.bfloat16)
    key[0, 0] = -128.0
    key[250, 0] = 192.0
    key[384, 0] = 448.0
    key[:, 1:] = torch.arange(length).float().remainder(7)[:, None]
    q = torch.zeros(rows, 32, 256, dtype=torch.bfloat16)
    q[:, 31, 0] = 1024.0
    q[:, 0, 0] = -512.0
    q[:, 9, 0] = 0.125
    kv = torch.full((7, 64, 256), 127, device="cuda", dtype=torch.uint8)
    slots = torch.arange(length, device="cuda")
    write_fp8_kv_cache(key.cuda(), kv, slots)
    pos = torch.full((rows,), length - 1, dtype=torch.int32)
    pages = torch.arange(7, device="cuda", dtype=torch.int32)
    ids = torch.full((rows, 511), -1, dtype=torch.int32)
    ids[:, :96] = torch.arange(96)
    op = MobaAttention(rows, "cuda")
    data = key.float().to(torch.float8_e4m3fn).view(torch.uint8)
    for scale in (0.0625, 0.0, -0.0625):
        y = op(q.cuda(), kv, pages, ids.cuda(), pos.cuda(), scale=scale).float().cpu()
        ref = _fp8_raw_reference(q[0], data, int(pos[0]), ids[0, :96], scale, 1.0, rows)
        assert y.isfinite().all()
        delta = (y - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)
        assert delta.amax() < 0.012, (scale, delta.amax())


def test_raw_fp8_batch_pages():
    # Adjacent requests use different physical pages for identical logical IDs.
    # Exercise both split decode and the persistent cross-query handoff.
    gen = torch.Generator().manual_seed(24746)
    length = 2112
    width = length // 64
    for batch, nq in ((2, 1), (4, 1), (2, 3), (2, 4), (9, 1), (3, 4), (81, 4)):
        rows = batch * nq
        page = torch.randperm(batch * width, dtype=torch.int32, generator=gen).view(batch, width)
        raw = torch.randn(batch, length, 256, dtype=torch.bfloat16, generator=gen)
        raw[:, :, 16] = torch.arange(batch)[:, None] / 8
        codes = raw.float().to(torch.float8_e4m3fn).view(torch.uint8)
        data = torch.full((batch * width, 64, 256), 127, dtype=torch.uint8)
        data[page.flatten().long()] = codes.view(-1, 64, 256)
        q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen)
        loc = torch.tensor([5, 2111, 1, 129, 127, 2046, 2047, 2099, 0, 512, 2057, 63], dtype=torch.int32)
        p = loc.repeat((rows + len(loc) - 1) // len(loc))[:rows].clone()
        p[-1] = 2111
        ids = torch.full((rows, 511), -1, dtype=torch.int32)
        for j, v in enumerate(p.tolist()):
            selected = torch.randperm(v // 4, generator=gen)[:511]
            ids[j, : len(selected)] = selected
        op = MobaAttention(rows, "cuda")
        args = q.cuda(), data.cuda(), page.cuda(), ids.cuda(), p.cuda()
        result = op(*args).clone()
        assert result.isfinite().all()
        for j in sorted(set(range(min(12, rows))) | {rows - 1, rows // 2}):
            history = ids[j, : min(int(p[j]) // 4, 511)]
            ref = _fp8_raw_reference(q[j], codes[j // nq], int(p[j]), history, 0.0625, 1.0, rows)
            _check_rounded_output(result[j], ref, rows, j, int(p[j]))
        # No page-table state is cached across invocations.
        swapped = args[2].flip(0)
        other = op(args[0], args[1], swapped, *args[3:]).clone()
        assert not torch.equal(other, result)
        torch.testing.assert_close(result, op(*args), atol=0, rtol=0)
    for bad in (page[:-1], page.view(batch, 1, width), page[:, ::2], page[:0], page[:, :0]):
        try:
            op(args[0], args[1], bad.cuda() if bad.is_contiguous() else args[2][:, ::2], *args[3:])
        except RuntimeError:
            continue
        raise AssertionError("invalid page table accepted")


def test_pv_chain_and_split_range():
    # The same nonzero input repeated at every token should survive
    # a uniform softmax, including E4M3 extrema on every split.
    for rows in (1, 2, 4, 8, 9, 157):
        op = MobaAttention(rows, "cuda")
        p = torch.full((rows,), 2047, dtype=torch.int32, device="cuda")
        page = torch.arange(32, device="cuda", dtype=torch.int32)
        ids = torch.arange(511, device="cuda", dtype=torch.int32).expand(rows, -1).contiguous()
        q = torch.zeros(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
        codes = torch.arange(256, dtype=torch.uint8)
        codes[(codes & 127) == 127] -= 1
        kv = codes.cuda().expand(32, 64, 256).contiguous()
        for factor in (1.0, 8.0):
            result = op(q, kv, page, ids, p, kv_scale=factor)
            expected = (codes.view(torch.float8_e4m3fn).float() * factor).bfloat16()
            torch.testing.assert_close(result.cpu(), expected.expand_as(result), atol=0, rtol=0)


def test_raw_fp8_batch_boundaries():
    # Rows 0, 78 and 156 use the same persistent CTA. Alternate one-tile
    # tails with full histories. IDs and pages stay relative to a request.
    gen = torch.Generator().manual_seed(5107)
    for batch, nq in [(59, 4), (79, 2)]:
        n = batch * nq
        span = 33
        count = batch * span
        pages = torch.randperm(count, dtype=torch.int32, generator=gen).view(batch, span)
        raw = torch.randn(count, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        query = torch.randn(n, 32, 256, dtype=torch.bfloat16, generator=gen)
        lengths = [3, 130, 2048, 64, 1939, 71, 127, 128, 129, 2079, 2049]
        pos = torch.tensor([lengths[i % len(lengths)] - 1 for i in range(n)], dtype=torch.int32)
        ids = torch.full((n, 511), -1, dtype=torch.int32)
        for i, p in enumerate(pos.tolist()):
            ix = torch.randperm(p // 4, dtype=torch.int32, generator=gen)[:511]
            ids[i, : ix.numel()] = ix
        op = MobaAttention(n, "cuda")
        args = [x.cuda() for x in (query, raw, pages, ids, pos)]
        reference = op(*args, kv_scale=0.5).clone()
        # Reversing the order of physical page ranges leaves the result invariant.
        old = args[2]
        args[2] = count - 1 - old
        args[1] = args[1].flip(0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = op(*args, kv_scale=0.5)
        for sign in [1, -1, 1]:
            # Simultaneously negate Q and KV so that logits are unchanged.
            args[0].copy_((query * sign).cuda())
            args[1].copy_((raw.flip(0) ^ (128 if sign < 0 else 0)).cuda())
            op.out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(y, reference * sign, atol=0, rtol=0)
        for i in sorted(set([0, n - 1, n // 2, min(n - 1, 78), min(n - 1, 156)])):
            p = int(pos[i])
            payload = raw[pages[i // nq].long()].view(-1, 256)
            exact = _fp8_raw_reference(query[i], payload, p, ids[i, : min(p // 4, 511)], 0.0625, 0.5, n)
            e = (reference[i].cpu().float() - exact).norm() / exact.norm()
            assert e < 0.013, (batch, nq, i, float(e))


def test_large_fp8_page_dispatch():
    # Both sides of the pool-size threshold. A 16-byte offset selects the
    # four-lane fallback even if the allocator aligned the underlying page.
    pages = 4097
    buf = torch.empty(16 + 16384 * pages, device="cuda", dtype=torch.uint8)
    payload = torch.randn(33, 64, 256, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    table = torch.arange(33, dtype=torch.int32, device="cuda")
    pos = torch.arange(2043, 2043 + 64, dtype=torch.int32, device="cuda")
    ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(len(pos), 1)
    ids[0, -1] = -1
    q = torch.randn(len(pos), 32, 256, dtype=torch.bfloat16, device="cuda")
    op = MobaAttention(len(pos), "cuda")
    ref = op(q, payload, table, ids, pos).clone()
    assert ref.isfinite().all()
    for off in (0, 16):
        cache = buf[off : off + 16384 * pages].view(pages, 64, 256)
        cache[:33].copy_(payload)
        for n in (4096, 4097):
            op.out.fill_(float("nan"))
            torch.testing.assert_close(op(q, cache[:n], table, ids, pos), ref, atol=0, rtol=0)


def test_page_pool_growth_and_reuse():
    pool = MobaPagePool(20, 4, group_order=[4, 1, 3, 2, 0])
    pool.reserve("long", 257)
    pool.reserve("short", 1)
    p = pool.page_table(["short", "long"])
    assert p.tolist() == [[12, 13, 14, 15, -1, -1, -1, -1], [16, 17, 18, 19, 4, 5, 6, 7]]
    pool.reserve("short", 256)
    assert pool.free_pages == 8
    try:
        pool.reserve("long", 1281)
    except MemoryError:
        assert pool.free_pages == 8
    else:
        raise AssertionError("overcommit should preserve existing pages")
    assert torch.equal(p, pool.page_table(["short", "long"]))
    pool.release("short")
    pool.reserve("long", 769)
    pool.reserve("new", 1)
    assert pool.free_pages == 0
    out = torch.zeros((2, 17), dtype=torch.int32)
    assert pool.page_table(["long", "new"], out=out) is out
    assert torch.equal(out[0, :8], p[1])
    assert out[0, -1] == -1 and (out[1, 4:] == -1).all()
    assert out[out >= 0].sort().values.tolist() == list(range(20))
    for args in [(10, 4, None), (16, 4, [0, 1, 3, 3]), (16, 4, [0, -1, 1, 2])]:
        try:
            MobaPagePool(args[0], args[1], group_order=args[2])
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an invalid pool")


def test_fp8_logical_slots():
    pool = MobaPagePool(12, 2, group_order=[4, 0, 3, 1, 5, 2])
    pool.reserve(17, 192)
    pool.reserve(23, 1)
    pages = pool.page_table([17, 23], device="cuda")
    pos = torch.tensor([0, 63, 64, 128, 191, -1, 256, 3, 64, 92, 127, 128, -1, 512], device="cuda")
    slots = torch.tensor([512, 575, 576, 0, 63, -1, -1, 387, 448, 476, 511, -1, -1, -1], device="cuda")
    x = torch.randn(len(pos), 257, device="cuda", dtype=torch.bfloat16).flatten()[2 : 2 + 256 * len(pos)].view(-1, 256)
    buf = torch.full((12, 18944), 91, dtype=torch.uint8, device="cuda")
    ref = buf.clone()

    def view(a):
        return a[:, :16384].view(12, 64, 256)

    write_fp8_kv_cache(x, view(ref), slots, kv_scale=2)
    for dtype in (torch.int32, torch.int64):
        buf.fill_(91)
        write_fp8_kv_cache(x, view(buf), pos.to(dtype), pages=pages, kv_scale=2)
        assert torch.equal(buf, ref)
        buf.fill_(91)
        for i in range(2):
            s = slice(7 * i, 7 * i + 7)
            write_fp8_kv_cache(x[s], view(buf), pos[s].to(dtype), pages=pages[i], kv_scale=2)
        assert torch.equal(buf, ref)
    # Invalid mapped pages and positions cannot wrap to a valid output.
    slots = torch.tensor([2**40, -(2**63), 0, 65], device="cuda")
    pages = torch.tensor([-1, 12], dtype=torch.int32, device="cuda")
    write_fp8_kv_cache(x[:4], view(buf), slots, pages=pages)
    assert torch.equal(buf, ref)


def test_page_pool_graph_append():
    pool = MobaPagePool(8, 2, group_order=[1, 3, 2, 0])
    pool.reserve("a", 128)
    pool.reserve("b", 128)
    pages = torch.empty((2, 4), device="cuda", dtype=torch.int32)
    pool.page_table(["a", "b"], out=pages)
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    pos = torch.tensor([127, 127], device="cuda", dtype=torch.int32)
    kv = torch.zeros(8, 64, 256, dtype=torch.uint8, device="cuda")
    write_fp8_kv_cache(x, kv, pos, pages=pages)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            write_fp8_kv_cache(x, kv, pos, pages=pages)
        pool.reserve("b", 129)
        pool.reserve("a", 129)
        pool.page_table(["a", "b"], out=pages)
        pos.fill_(128)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(kv[[0, 4], 0], kv[[3, 7], 63])
    assert torch.count_nonzero(kv[[0, 4], 0]) > 0


def test_compact_pv_replay_and_tail():
    # An odd row count exercises the final recovery CTA.
    rows = 521
    gen = torch.Generator().manual_seed(823)
    data = torch.randn(2048, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
    data[-3:].fill_(127)
    kv = data.cuda().view(32, 64, 256)
    pages = torch.arange(32, device="cuda", dtype=torch.int32)
    ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
    pos = torch.full((rows,), 2044, device="cuda", dtype=torch.int32)
    args = (kv, pages, ids, pos)
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
    q[::65].zero_()
    op = MobaAttention(rows, "cuda", compact_pv=True)
    baseline = MobaAttention(rows, "cuda")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(q, *args)
        with torch.cuda.graph(graph, stream=stream):
            y = op(q, *args)
        for sign in (1, -1):
            q.mul_(sign)
            op.retry.fill_(0xff)
            op.out.fill_(float("nan"))
            graph.replay()
            assert y.isfinite().all()
            assert op.retry[::65].bool().all()
            assert not op.retry[1:50].bool().any()
            ref = baseline(q, *args)
            assert (y.float() - ref).norm() / ref.float().norm() < 0.006
            for i in (0, 1, 65, rows - 1):
                oracle = _fp8_raw_reference(q[i].cpu(), data, 2044, ids[i].cpu(), 0.0625, 1.0, rows)
                _check_rounded_output(y[i], oracle, rows, i, 2044)
        # A large, same-sign V component can overflow even with non-flat
        # logits. The first channel contributes nothing to QK.
        q[:, :, 0].zero_()
        kv[:, :, 0].fill_(126)
        graph.replay()
        assert op.retry.bool().any(dim=1).all()
        assert y.isfinite().all()
        ref = baseline(q, *args)
        assert (y.float() - ref).norm() / ref.float().norm() < 0.001
        # Constant inputs exercise long-chain drift, both signs and all
        # finite E4M3 codes. Every recovery CTA must produce a complete row.
        codes = torch.arange(256, dtype=torch.uint8)
        codes[(codes & 127) == 127] -= 1
        kv.copy_(codes)
        q.zero_()
        graph.replay()
        expected = codes.view(torch.float8_e4m3fn).bfloat16()
        torch.testing.assert_close(y.cpu(), expected.expand_as(y), atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)


def test_legacy_empty_scratch():
    # The old low-level interface accepted empty partials beyond eight rows.
    rows = 13
    op = MobaAttention(rows, "cuda")
    empty = torch.empty(0, device="cuda")
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    kv = torch.full((1, 64, 256), 127, device="cuda", dtype=torch.uint8)
    kv[0, 0].fill_(56)
    table = torch.zeros(1, device="cuda", dtype=torch.int32)
    ids = torch.full((rows, 511), -1, device="cuda", dtype=torch.int32)
    pos = torch.zeros(rows, device="cuda", dtype=torch.int32)
    op.op(q, kv, table, ids, pos, op.out, empty, empty, 0.0625)
    torch.testing.assert_close(op.out, torch.ones_like(q), rtol=0, atol=0)


def test_compact_pv_fallbacks():
    rows = 512
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    narrow = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
    data = torch.randn(32, 64, 256, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    buf = torch.empty((32, 16400), dtype=torch.uint8, device="cuda")
    padded = buf[:, :16384].view_as(data).copy_(data)
    table = torch.arange(32, device="cuda", dtype=torch.int32)
    ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
    pos = torch.full((rows,), 2047, device="cuda", dtype=torch.int32)
    op = MobaAttention(rows, "cuda", compact_pv=True)
    base = MobaAttention(rows, "cuda")
    for query, kv in ((narrow, data), (q, padded)):
        args = (query, kv, table, ids, pos)
        torch.testing.assert_close(op(*args), base(*args), atol=0, rtol=0)


if __name__ == "__main__":
    test_moba_d256()
    test_all_magnitudes_and_scales()
    test_nvfp4_range_and_mask()
    test_decode_scratch_reuse()
    test_pipeline_alignment_and_tail()
    test_head_and_column_mapping()
    test_decode_graph_replay()
    test_dual_fp8_signed_scales()
    test_dual_fp8_attention()
    test_dual_fp8_flags()
    test_write_fp8_cache()
    test_raw_fp8_attention()
    test_raw_fp8_contract()
    test_late_fp8_peak()
    test_raw_fp8_read_contract()
    test_raw_fp8_batch_pages()
    test_pv_chain_and_split_range()
    test_raw_fp8_batch_boundaries()
    test_large_fp8_page_dispatch()
    test_page_pool_growth_and_reuse()
    test_fp8_logical_slots()
    test_page_pool_graph_append()
    test_compact_pv_replay_and_tail()
    test_legacy_empty_scratch()
    test_compact_pv_fallbacks()
