"""Direct head-order output and variable-length split-KV on SM89."""

import math

import pytest
import torch

from flash_mla import (
    flash_mla_sparse_quantized_decode_fwd,
    flash_mla_sparse_quantized_fwd,
    fused_norm_rope_attn_rope_cast as fused,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (8, 9)
    or torch.cuda.get_device_properties(0).multi_processor_count != 39,
    reason="requires SM89 with 39 compute units",
)


@pytest.mark.parametrize(
    "decode,rows",
    [(True, n) for n in (1, 3, 6, 9, 12, 16, 24, 48)] + [(False, 4), (False, 256)],
)
def test_direct_fp8(decode, rows):
    torch.manual_seed(42)

    def e4m3(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )

    q, kv = e4m3(rows, 64, 576), e4m3(4096, 1, 576)
    ids = torch.randint(4096, (rows, 2048), device="cuda", dtype=torch.int32)
    lengths = torch.full((rows,), 2048, device="cuda", dtype=torch.int32)
    common = dict(q=q, sm_scale=0.0625, topk_length=lengths)
    params = dict(
        **common,
        enable_q_norm=False,
        rms_norm_eps=1e-6,
        is_rope_neox_style=False,
        token_positions=torch.zeros(rows, device="cuda", dtype=torch.int32),
        cos_sin_cache=torch.zeros(1, 64, device="cuda"),
        rope_dim=64,
        n_wv_group=8,
        num_per_channels=0,
        use_tma_aligned_col_major_sf=False,
        round_sf=False,
        use_packed_ue8m0=False,
        use_fp8_compute=True,
    )

    def run():
        if decode:
            return fused.decode(
                **params, k_cache=kv.view(-1, 64, 1, 576), indices_in_kvcache=ids
            )
        return fused.prefill(
            **params, kv=kv, indices=ids[:, None], compute_aux=rows < 256
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    out = result[0]
    assert out.dtype == torch.bfloat16 and out.shape == (rows, 64, 512)
    assert result[1] is None
    if not decode and rows >= 256:
        assert result[2:] == (None, None)
    for length in (2048, 0, 1, 63, 65, 2047, 2048):
        lengths.fill_(length)
        # Exercise both stripes of each warp, including a fully masked row.
        ids[0].fill_(-1)
        ids[1:, 7::16] = 4096
        ids[1:, 9::32] = -1
        graph.replay()
        reference = (
            flash_mla_sparse_quantized_decode_fwd
            if decode
            else flash_mla_sparse_quantized_fwd
        )
        ref = reference(**common, kv=kv, indices=ids[:, None])
        assert torch.isfinite(out).all()
        assert not out[0].count_nonzero()
        error = (out.float() - ref[0].float()).norm() / ref[0].float().norm().clamp_min(
            1e-8
        )
        assert error < 0.01
        if decode:
            lse = ref[1].reshape(rows, 64)
            valid = torch.isfinite(lse)
            assert torch.equal(torch.isposinf(result[-1]), torch.isneginf(lse))
            torch.testing.assert_close(
                result[-1][valid], lse[valid] * math.log(2), atol=0.002, rtol=1e-4
            )
        elif rows >= 256:
            full = fused.prefill(**params, kv=kv, indices=ids[:, None])
            assert full[2] is not None and full[3] is not None
            torch.testing.assert_close(out, full[0], atol=0.003, rtol=0.01)
