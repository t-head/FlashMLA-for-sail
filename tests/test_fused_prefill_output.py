"""Caller-owned D512 prefill buffers and the backward-compatible allocating ABI."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize("has_out", [False, True])
def test_prefill_output_dispatch(monkeypatch, has_out):
    # Exercise the wrapper with both extension versions, without a device.
    results = (object(), object(), object(), object())
    backend = SimpleNamespace(
        fused_norm_rope_attn_rope_cast_fwd=Mock(return_value=results),
        fused_norm_rope_attn_rope_cast_fwd_fp8=Mock(return_value=results),
    )
    if has_out:
        backend.fused_norm_rope_attn_rope_cast_fwd_out = Mock(return_value=results)
    monkeypatch.setitem(sys.modules, "flash_mla_cuda", backend)
    wrapper = Path(__file__).resolve().parents[1] / "flash_mla" / "fused_norm_rope_attn_rope_cast.py"
    api = SimpleNamespace(**runpy.run_path(str(wrapper)))
    assert api.PREFILL_OUTPUT_ABI == int(has_out)
    args = {
        "enable_q_norm": False,
        "rms_norm_eps": 0.0,
        "token_positions": None,
        "is_rope_neox_style": False,
        "rope_dim": 64,
        "cos_sin_cache": None,
        "n_wv_group": 8,
        "num_per_channels": 4096,
        "use_tma_aligned_col_major_sf": False,
        "round_sf": False,
        "use_packed_ue8m0": False,
        "q": torch.empty(1, 64, 512),
        "kv": None,
        "indices": None,
        "sm_scale": 1.0,
    }
    assert api.prefill(**args) == results
    legacy = backend.fused_norm_rope_attn_rope_cast_fwd.call_args.args
    assert len(legacy) == 18
    outputs = {"out_data": results[0], "out_scale": results[1]}
    if has_out:
        assert api.prefill(**args, **outputs) == results
        backend.fused_norm_rope_attn_rope_cast_fwd_out.assert_called_once_with(*legacy, *results[:2])
    else:
        with pytest.raises(RuntimeError, match="Rebuild FlashMLA"):
            api.prefill(**args, **outputs)
    for name, value in outputs.items():
        with pytest.raises(ValueError, match="provided together"):
            api.prefill(**args, **{name: value})
    for fmt in (0, -32, -4096):
        with pytest.raises(ValueError, match="D512 and FP8"):
            api.prefill(**{**args, "num_per_channels": fmt}, **outputs)
    args.update(q=torch.empty(1, 64, 576), use_fp8_compute=True, q_scale=0.25, kv_scale=0.5)
    assert api.prefill(**args) == results
    assert backend.fused_norm_rope_attn_rope_cast_fwd_fp8.call_args.args[-2:] == (0.25, 0.5)
    with pytest.raises(ValueError, match="D512 and FP8"):
        api.prefill(**args, **outputs)
    backend.fused_norm_rope_attn_rope_cast_fwd.assert_called_once()


@pytest.fixture
def api():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("D512 FP8 prefill tests require PPU SM89")
    from flash_mla import fused_norm_rope_attn_rope_cast

    assert fused_norm_rope_attn_rope_cast.PREFILL_OUTPUT_ABI == 1
    return fused_norm_rope_attn_rope_cast


def _case(per_token):
    angle = torch.randn((32, 32), device="cuda")
    args = {
        "enable_q_norm": False,
        "rms_norm_eps": 0.0,
        "is_rope_neox_style": False,
        "rope_dim": 64,
        "token_positions": torch.arange(7, device="cuda", dtype=torch.int32),
        "cos_sin_cache": torch.cat((angle.cos(), angle.sin()), dim=-1),
        "n_wv_group": 8,
        "num_per_channels": 4096 if per_token else 32,
        "use_tma_aligned_col_major_sf": not per_token,
        "round_sf": not per_token,
        "use_packed_ue8m0": not per_token,
        "sm_scale": 512**-0.5,
        "attn_sink": torch.zeros(64, device="cuda"),
        "q": torch.randn((7, 64, 512), device="cuda", dtype=torch.bfloat16),
        "kv": torch.randn((256, 1, 512), device="cuda", dtype=torch.bfloat16),
        "indices": torch.arange(128, device="cuda", dtype=torch.int32).expand(7, 1, -1).contiguous(),
    }
    data = torch.empty((15, 8, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    if per_token:
        scale = torch.empty((15, 8, 1), device="cuda", dtype=torch.float32)
    else:
        scale = torch.empty_strided((15, 8, 32), (1, 512, 16), device="cuda", dtype=torch.int32)
    return args, data, scale


@pytest.mark.parametrize("per_token", [False, True])
def test_prefill_writes_only_supplied_slice(api, per_token):
    args, data, scale = _case(per_token)
    data.view(torch.uint8).fill_(19)
    scale.fill_(3)
    expected = api.prefill(**args)
    actual = api.prefill(**args, out_data=data[3:10], out_scale=scale[3:10])
    assert actual[0].data_ptr() == data[3:10].data_ptr()
    assert actual[1].data_ptr() == scale[3:10].data_ptr()
    assert torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8))
    for result, ref in zip(actual[1:], expected[1:]):
        torch.testing.assert_close(result, ref, rtol=0, atol=0)
    for selection in (slice(None, 3), slice(10, None)):
        assert torch.all(data[selection].view(torch.uint8) == 19)
        assert torch.all(scale[selection] == 3)


@pytest.mark.parametrize("source", ["data", "q"])
def test_prefill_rejects_aliased_packed_scale(api, source):
    args, data, _ = _case(False)
    storage = data if source == "data" else args["q"]
    # Non-dense, with valid MN-major strides but shared input or output storage.
    scale = storage.view(torch.int32).as_strided((7, 8, 32), (1, 512, 16))
    with pytest.raises(RuntimeError, match="prefill outputs must not overlap"):
        api.prefill(**args, out_data=data[:7], out_scale=scale)


@pytest.mark.parametrize("bad", ["dtype", "shape", "layout", "alignment", "overlap", "scale", "packed"])
def test_prefill_rejects_invalid_outputs(api, bad):
    args, data, scale = _case(bad != "packed")
    data, scale = data[:7], scale[:7]
    if bad == "dtype":
        data = data.to(torch.bfloat16)
    elif bad == "shape":
        data = data[:6]
    elif bad == "layout":
        data = torch.empty((7, 8, 8192), device="cuda", dtype=data.dtype)[..., ::2]
    elif bad == "alignment":
        data = torch.empty(data.numel() + 1, device="cuda", dtype=data.dtype)[1:].view_as(data)
    elif bad == "overlap":
        data = args["q"].view(torch.float8_e4m3fn).flatten()[: data.numel()].view_as(data)
    elif bad == "scale":
        scale = scale.to(torch.int32)
    elif bad == "packed":
        scale = scale.contiguous()
    with pytest.raises(RuntimeError, match="out_data|out_scale|prefill outputs"):
        api.prefill(**args, out_data=data, out_scale=scale)


def test_prefill_channelwise_round_sf(api):
    args, data, scale = _case(per_token=True)
    ref, raw, _, _ = api.prefill(**args)
    args["round_sf"] = True
    out, sf, _, _ = api.prefill(**args, out_data=data[:7], out_scale=scale[:7])
    torch.testing.assert_close(sf, torch.exp2(raw.log2().ceil()), rtol=0, atol=0)
    torch.testing.assert_close(out.float() * sf, ref.float() * raw, rtol=0.13, atol=1e-5)

    args["num_per_channels"] = -4096
    with pytest.raises(RuntimeError, match="Rounded per-token scales require D512 FP8 output"):
        api.prefill(**args)
