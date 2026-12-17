"""Run in separate processes with FLASH_MLA_LOCAL_Q8_PREFILL unset and set to 1."""

import pytest
import torch

from flash_mla import flash_mla_sparse_quantized_fwd


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires SM89",
)
@pytest.mark.parametrize("rows", [255, 256, 3904, 4096])
def test_local_q8_prefill(rows):
    torch.manual_seed(42)
    q = torch.randn(rows, 64, 576, device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    kv = torch.randn(1153920, 1, 576, device="cuda", dtype=torch.bfloat16).to(q.dtype)
    lengths = torch.arange(rows, device="cuda", dtype=torch.int32) * 8
    ids = torch.randint(64000, (rows, 1, 2048), device="cuda", dtype=torch.int32)
    ids %= (lengths + 1)[:, None, None]
    lengths.clamp_max_(2048)
    ids[:, :, 3::128] = -1
    args = dict(q=q, kv=kv, indices=ids, sm_scale=0.0625, topk_length=lengths)
    out = flash_mla_sparse_quantized_fwd(**args, compute_aux=False)[0]
    # Request statistics to retain the standard dispatch as a reference.
    ref = flash_mla_sparse_quantized_fwd(**args, compute_aux=True)[0]
    assert torch.isfinite(out).all() and not out[0].count_nonzero()
    assert (out.float() - ref.float()).norm() / ref.float().norm() < 0.001
