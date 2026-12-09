import pytest
import torch

from flash_mla import fused_norm_rope_attn_rope_cast as mega


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="The native H64 prefill pipeline requires PPU1.5",
)
@pytest.mark.parametrize("width", [129, 640])
def test_fp8_prefill_pipeline_matches_small_query_batches(width):
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(109)
    rows, heads, dim, kv_rows = 512, 64, 512, 1024
    q = torch.randn((rows, heads, dim), generator=rng, device=device, dtype=torch.bfloat16)
    kv = torch.randn((kv_rows, 1, dim), generator=rng, device=device, dtype=torch.bfloat16)
    padded = torch.randint(kv_rows, (rows, 1, width + 3), generator=rng, device=device, dtype=torch.int32)
    indices = padded[..., :width]
    indices[::5, :, ::13] = -1
    indices[::7, :, ::17] = kv_rows
    positions = torch.arange(rows, device=device, dtype=torch.int32)
    angles = torch.randn((rows, 32), generator=rng, device=device)
    rope = torch.cat([angles.cos(), angles.sin()], dim=-1)
    sink = torch.randn(heads, generator=rng, device=device)
    sink[0] = float("inf")
    sink[1] = float("-inf")
    lengths = torch.tensor([-2, 0, 1, 63, 64, 65, 128, width - 1, width, width + 1],
                           device=device, dtype=torch.int32)
    lengths = lengths[positions.long() % len(lengths)]

    def run(query_slice):
        return mega.prefill(
            False, 1e-4, positions[query_slice], False, 64, rope, 8, 4096, False, False, False,
            q[query_slice], kv, indices[query_slice], dim**-0.5, attn_sink=sink,
            topk_length=lengths[query_slice], fp8_compute=True,
        )

    # Each small call uses the general kernel. Query rows are independent.
    full = run(slice(None))
    left, right = run(slice(0, 256)), run(slice(256, None))
    for actual, first, second in zip(full, left, right):
        expected = torch.cat([first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8)])
        assert torch.equal(actual.contiguous().view(torch.uint8), expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="Native FP8 prefill requires PPU1.5",
)
@pytest.mark.parametrize("dim,channels", [(576, 4096), (512, 32), (512, 0)])
def test_fp8_prefill_rejects_unsupported_formats(dim, channels):
    q = torch.zeros((1, 64, dim), device="cuda", dtype=torch.bfloat16)
    kv = q[:, :1]
    indices = torch.zeros((1, 1, 128), device="cuda", dtype=torch.int32)
    positions = torch.zeros(1, device="cuda", dtype=torch.int32)
    rope = torch.zeros((1, 64), device="cuda")
    block_scale = channels == 32
    with pytest.raises(RuntimeError, match="fp8_compute requires"):
        mega.prefill(False, 1e-4, positions, False, 64, rope, 8, channels,
                     block_scale, block_scale, block_scale, q, kv, indices, dim**-0.5,
                     fp8_compute=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="Native FP8 prefill requires PPU1.5",
)
@pytest.mark.parametrize("queries,width,row_stride,offset", [
    (512, 640, 512, 0), (512, 128, 528, 0), (3, 129, 512, 1),
])
def test_prefill_accepts_prequantized_kv(queries, width, row_stride, offset):
    rng = torch.Generator(device="cuda").manual_seed(17)
    q = torch.randn((queries, 64, 512), device="cuda", dtype=torch.bfloat16, generator=rng)
    kv = torch.randn((192, 1, 512), device="cuda", dtype=torch.bfloat16, generator=rng)
    # Construct raw FP8 views with controlled strides and base alignment.
    backing = torch.empty(192 * row_stride + offset, dtype=torch.uint8, device="cuda")
    raw = backing.as_strided(kv.shape, (row_stride, 512, 1), offset)
    raw.copy_(kv.to(torch.float8_e4m3fn).view(torch.uint8))
    indices = torch.randint(-2, 194, (queries, 1, width), device="cuda", dtype=torch.int32, generator=rng)
    positions = torch.zeros(queries, device="cuda", dtype=torch.int32)
    lengths = torch.arange(queries, device="cuda", dtype=torch.int32) % (width + 1)
    rope = torch.cat((torch.ones(1, 32, device="cuda"), torch.zeros(1, 32, device="cuda")), dim=1)

    def run(cache, fp8=True):
        return mega.prefill(False, 1e-4, positions, False, 64, rope, 8, 4096, False, False, False,
                            q, cache, indices, 512**-0.5, topk_length=lengths, fp8_compute=fp8)

    ready = raw.view(torch.float8_e4m3fn)
    for actual, expected in zip(run(ready), run(kv)):
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    with pytest.raises(RuntimeError, match="prefill KV must be"):
        run(raw)
    with pytest.raises(RuntimeError, match="prefill KV must be"):
        run(ready, fp8=False)
