import time
import sys
import random
import functools
import re
from dataclasses import replace
from pathlib import Path

import argparse
import pytest
import torch
import tile_kernels

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernelkit as kk
import lib as sparse_test_lib
from fused_norm_rope_attn_rope_cast import lib, quant, ref
from fused_norm_rope_attn_rope_cast.lib import TestParam, Testcase, RawTestParamForDecode, TestcaseForDecode
from fused_norm_rope_attn_rope_cast.projection_reference import (
    fp8_gemm_nt_reference,
    fp8_einsum_reference,
    get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl,
)

import flash_mla

# FMA with double precision is necessary for numerical consistency of fused ref
_GET_FMA_KERNEL = None
def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    global _GET_FMA_KERNEL
    assert a.numel() == b.numel() == c.numel()
    if _GET_FMA_KERNEL is None:
        import tilelang
        from tilelang import language as T
        @tilelang.jit(
            pass_configs={
                tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
                tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            },
        )
        def _get_fma_kernel():
            num_threads = 256
            numel_per_cta = 1024
            numel = T.symbolic("numel")
            @T.prim_func
            def fma_kernel(
                out: T.Tensor[(numel,), torch.float32],
                a: T.Tensor[(numel,), torch.float32],
                b: T.Tensor[(numel,), torch.float32],
                c: T.Tensor[(numel,), torch.float32]
            ):
                # numel is a multiple of numel_per_cta only for some head counts (the RoPE part has s_q * h_q * 32 elements);
                # T.copy predicates the last CTA's loads and stores against numel
                with T.Kernel(T.ceildiv(numel, numel_per_cta), threads=num_threads) as (tid_x, ):
                    a_fragment = T.alloc_fragment((numel_per_cta, ), torch.float32)
                    b_fragment = T.alloc_fragment((numel_per_cta, ), torch.float32)
                    c_fragment = T.alloc_fragment((numel_per_cta, ), torch.float32)
                    out_fragment = T.alloc_fragment((numel_per_cta, ), torch.float32)

                    T.copy(a[tid_x * numel_per_cta], a_fragment)
                    T.copy(b[tid_x * numel_per_cta], b_fragment)
                    T.copy(c[tid_x * numel_per_cta], c_fragment)
                    for i in T.Parallel(numel_per_cta):
                        out_fragment[i] = a_fragment[i] * b_fragment[i] + c_fragment[i]
                    T.copy(out_fragment, out[tid_x * numel_per_cta])
            return fma_kernel
        _GET_FMA_KERNEL = _get_fma_kernel
    out = torch.empty_like(a).flatten()
    _GET_FMA_KERNEL()(out, a.flatten(), b.flatten(), c.flatten())
    return out.view_as(a)


def _rope_inplace(q_or_o: torch.Tensor, conjugate: bool, cos_sin_table: torch.Tensor, token_positions: torch.Tensor, rope_dim: int = 64):
    # cos_sin_table: [*, rope_dim]; token_positions: [s_q] (prefill) or [b, s_q] (decode)
    # q_or_o: [s_q, h_q, d_qk] (prefill) or [b, s_q, h_q, d_qk] (decode)
    # The unsqueeze dim depends on q_or_o's dimensionality:
    #   3D => dim=1, 4D => dim=2, i.e., unsqueeze_dim = q_or_o.ndim - 2
    unsqueeze_dim = q_or_o.ndim - 2
    cos = cos_sin_table[token_positions, :rope_dim//2].unsqueeze(unsqueeze_dim)
    sin = cos_sin_table[token_positions, rope_dim//2:].unsqueeze(unsqueeze_dim)
    if conjugate:
        sin = -sin
    rope_part = q_or_o[..., -rope_dim:]
    rope_part_x0 = rope_part[..., 0::2]
    rope_part_x1 = rope_part[..., 1::2]
    new_rope_part_x0 = _fma(rope_part_x0, cos.expand_as(rope_part_x0), -rope_part_x1 * sin)
    new_rope_part_x1 = _fma(rope_part_x0, sin.expand_as(rope_part_x0), rope_part_x1 * cos)
    rope_part[..., 0::2] = new_rope_part_x0
    rope_part[..., 1::2] = new_rope_part_x1

def ref_fused_norm_rope_attn_rope_cast_fwd(p: TestParam, t: Testcase, enable_q_norm: bool, cos_sin_table: torch.Tensor, token_positions: torch.Tensor):
    # Q norm
    if enable_q_norm:
        q_float32 = t.q.float()
        rms_norm_scale_factor = torch.rsqrt(torch.sum(q_float32*q_float32, dim=-1) / p.d_qk + rms_norm_eps)
    else:
        rms_norm_scale_factor = None

    # Q RoPE
    q = t.q.clone().float()
    _rope_inplace(q, False, cos_sin_table, token_positions)
    q = q.to(torch.bfloat16)

    # Core attention
    old_q = t.q
    t.q = q
    _, out, max_logits, lse = ref.ref_sparse_attn_fwd(p, t, rms_norm_scale_factor)
    t.q = old_q

    if p.d_qk == 512:
        _rope_inplace(out, True, cos_sin_table, token_positions)

    return out, max_logits, lse

def ref_fused_norm_rope_attn_rope_cast_decode(
    p: TestParam,
    t: TestcaseForDecode,
    enable_q_norm: bool,
    cos_sin_table: torch.Tensor,
    token_positions: torch.Tensor   # [b*s_q]
):
    """
    Reference implementation for the fused Q norm + RoPE + Core Attn (decode) + O RoPE
    Returns: (out_bf16, lse)
    """
    b, s_q, h_q, d_qk = t.q.shape

    # Q norm
    if enable_q_norm:
        q_float32 = t.q.float()
        rms_norm_scale_factor = torch.rsqrt(torch.sum(q_float32*q_float32, dim=-1) / p.d_qk + rms_norm_eps)
    else:
        rms_norm_scale_factor = None

    # Q RoPE
    q = t.q.clone().reshape(b*s_q, h_q, d_qk).float()
    _rope_inplace(q, False, cos_sin_table, token_positions)
    q = q.to(torch.bfloat16).reshape(b, s_q, h_q, d_qk)

    # Core attention (decode)
    old_q = t.q
    t.q = q
    out, lse = ref.ref_sparse_attn_decode(p, t, rms_norm_scale_factor)
    t.q = old_q

    # O RoPE
    out = out.float().reshape(b*s_q, h_q, p.d_v)
    if d_qk == 512:
        _rope_inplace(out, True, cos_sin_table, token_positions)

    return out.to(torch.bfloat16), lse.transpose(1, 2).reshape(b*s_q, h_q)


def build_cos_sin_cache(max_token_position: int, device: torch.device):
    # Copied from vLLM
    base = 100000
    rope_dim = 64
    mscale = 1.0
    inv_freq = 1.0 / (base ** (torch.arange(0, rope_dim, 2, dtype=torch.float, device=device) / rope_dim))
    freqs = torch.outer(
        torch.arange(0, max_token_position, dtype=torch.float, device=device),
        inv_freq
    )
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cos = freqs_cis.real.to(device) * mscale
    sin = freqs_cis.imag.to(device) * mscale
    return torch.cat((cos, sin), dim=-1)

default_device = torch.device("cuda:0")
max_token_position = 131072
cos_sin_cache = build_cos_sin_cache(max_token_position, default_device)
rms_norm_eps = 1e-4
output_scale_gran = 32

@functools.lru_cache(maxsize=None)  # To avoid generating q weight and permuted q weight for multiple times, we cache previously generated q_weight and use them later
def get_q_b_weight(h_q: int, d_q: int, q_lora_rank: int, scale_gran: int):
    kk.utils.set_random_seed(0)
    q_weight = torch.randn((h_q*d_q, q_lora_rank), dtype=torch.bfloat16) / 10
    q_weight_quanted = tile_kernels.quant.per_token_cast(q_weight, 'e4m3', scale_gran, use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True)
    q_weight_quanted_permuted = flash_mla.fused_norm_rope_attn_rope_cast.permute_q_b_proj(q_weight_quanted, h_q, d_q)
    return q_weight_quanted, q_weight_quanted_permuted

@functools.lru_cache(maxsize=None)
def get_wb_weight(n_wv_group: int, wv_group_size: int, d_o: int, scale_gran: int, wv_proj_out_dim: int):
    kk.utils.set_random_seed(0)
    o_weight = torch.randn((n_wv_group*wv_proj_out_dim, wv_group_size * d_o), dtype=torch.bfloat16) / 10
    channel_wise = scale_gran == wv_group_size * d_o
    o_weight_quanted = tile_kernels.quant.per_token_cast(o_weight, 'e4m3', scale_gran, use_tma_aligned_col_major_sf=False, round_sf=not channel_wise, use_packed_ue8m0=False)
    o_weight_quanted_sf = o_weight_quanted[1].view(n_wv_group, wv_proj_out_dim, wv_group_size * d_o // scale_gran)
    if not channel_wise:
        o_weight_quanted_sf = get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl(o_weight_quanted_sf)
    o_weight_quanted = (o_weight_quanted[0].view(n_wv_group, wv_proj_out_dim, wv_group_size * d_o), o_weight_quanted_sf)
    o_weight_quanted_permuted = flash_mla.fused_norm_rope_attn_rope_cast.permute_wv_proj(o_weight_quanted, wv_group_size, d_o)
    return o_weight_quanted, o_weight_quanted_permuted

_counter = kk.Counter()

def bench_fused(fn, num_runs, expected_symbol=None):
    result = kk.bench_kineto(fn, num_tests=num_runs)
    if kk.is_using_profiling_tools():
        return 1.0

    names = result.get_kernel_names()

    def has_symbol(symbol):
        pattern = r'(?:^|::|\s)' + re.escape(symbol) + r'(?=<|\(|$)'
        return any(re.search(pattern, name) for name in names)

    main_symbols = (
        "fused_norm_rope_attn_rope_cast_wi_kernel",
        "fused_norm_rope_attn_rope_cast_decode_hs64_wi_kernel",
        "fused_norm_rope_attn_rope_cast_prefill_hs64_wi_kernel",
        "fused_norm_rope_attn_rope_cast_prefill_wipc_kernel",
        "fused_norm_rope_attn_rope_cast_prefill_wipc_swa_ctg_kernel",
        "fused_norm_rope_attn_rope_cast_prefill_wipc_singleq_kernel",
        "fused_norm_rope_attn_rope_cast_prefill_smallq_kernel",
        "fused_norm_rope_attn_rope_cast_prefill_smallq_1b_kernel",
        "flash_sparse_prefill_fwd_wg_kernel",
        "flash_sparse_prefill_fwd_kernel",
        "flash_sparse_prefill_v4_fp8_ptpc_kernel",
        "flash_sparse_decode_wg_kernel",
        "sparse_quant_wi_kernel",
    )
    matched = [symbol for symbol in main_symbols if has_symbol(symbol)]
    split = "fused_norm_rope_attn_rope_cast_decode_splitkv_kernel"
    combine = "fused_norm_rope_attn_rope_cast_combine_kernel"
    if expected_symbol is not None:
        if matched != [expected_symbol] or has_symbol(split):
            raise AssertionError(
                f"Expected fused kernel {expected_symbol}, got matched={matched}, names={names}"
            )
    if len(matched) == 1 and not has_symbol(split):
        return result.get_kernel_time(matched[0])
    if not matched and has_symbol(split) and not has_symbol(combine):
        return result.get_kernel_time(split)
    if not matched and has_symbol(split) and has_symbol(combine):
        return result.get_e2e_time(split, combine)
    raise ValueError(f"Unexpected fused kernel set: {names}")


@torch.inference_mode()
def run_test(p: TestParam, *, scale_gran=None, enable_q_norm=None, expected_kernel=None) -> bool:
    assert expected_kernel is None or p.num_runs > 0, "expected_kernel requires num_runs > 0"
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()

    print("================")
    print(f"Running on {p}")

    t = lib.generate_testcase(p)
    lib.device_synchronize()

    q_lora_rank = random.choice([1024, 1536])
    q_b_proj_scale_gran = random.choice([32, 128])
    q_lora = torch.randn((p.s_q, q_lora_rank)) / 10
    q_lora = tile_kernels.quant.per_token_cast(q_lora, 'e4m3', q_b_proj_scale_gran, None, use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True)
    q_b_proj, q_b_proj_permuted = get_q_b_weight(p.h_q, p.d_qk, q_lora_rank, q_b_proj_scale_gran)
    # TODO Make q weight non-contiguous

    o_scale_gran = output_scale_gran if scale_gran is None else scale_gran
    if enable_q_norm is None:
        enable_q_norm = p.d_qk == 512 and random.choice([False, True])
    token_positions = torch.randint(0, max_token_position, (p.s_q, ), dtype=torch.int32)

    wv_group_size = 8
    n_wv_group = p.h_q // 8
    wv_proj_out_dim = random.choice([256, 512, 1024])
    wv_proj, wv_proj_permuted = get_wb_weight(n_wv_group, wv_group_size, p.d_v, o_scale_gran, wv_proj_out_dim)
    
    def calculate_q_b_proj(weight) -> torch.Tensor:
        q = torch.empty((p.s_q, p.h_q*p.d_qk), dtype=torch.bfloat16)
        fp8_gemm_nt_reference(q_lora, weight, q, q_b_proj_scale_gran)
        return q.view(p.s_q, p.h_q, p.d_qk)
    q_for_fused = calculate_q_b_proj(q_b_proj_permuted)

    def calculate_wv_proj(output, weight) -> torch.Tensor:
        wv_proj_out = torch.empty((p.s_q, n_wv_group, wv_proj_out_dim), dtype=torch.bfloat16)
        fp8_einsum_reference(output, weight, wv_proj_out, o_scale_gran)
        return wv_proj_out
    
    def run_fused_norm_rope_attn_rope_cast_fwd():
        return flash_mla.fused_norm_rope_attn_rope_cast.prefill(
            enable_q_norm,
            rms_norm_eps,
            token_positions,
            False, 64, cos_sin_cache,
            n_wv_group, o_scale_gran, o_scale_gran == 32, o_scale_gran == 32, o_scale_gran == 32,
            q_for_fused, t.kv, t.indices,
            sm_scale=t.sm_scale,
            attn_sink=t.attn_sink,
            topk_length=t.topk_length
        )
    
    lib.device_synchronize()
    ans_out_fp8, ans_out_sf, ans_max_logits, ans_lse = run_fused_norm_rope_attn_rope_cast_fwd()
    lib.device_synchronize()
    if o_scale_gran == 4096:
        assert ans_out_sf.dtype == torch.float32 and ans_out_sf.shape == (p.s_q, n_wv_group, 1)
        assert ans_out_sf.is_contiguous()
    ans_wv_proj_out = calculate_wv_proj((ans_out_fp8, ans_out_sf), wv_proj_permuted)

    if p.num_runs > 0:
        flops_and_mem_vol = lib.count_flop_and_mem_vol(p, t)
        fused_time = bench_fused(
            run_fused_norm_rope_attn_rope_cast_fwd, p.num_runs, expected_symbol=expected_kernel
        )
        fused_flops = flops_and_mem_vol.fwd_flop/fused_time/1e12
        fused_mem_bw = flops_and_mem_vol.fwd_prefill_with_fp8_out_mem_vol/fused_time/1e12
        print(f"Fused:    {fused_time*1e6:4.0f} us, {fused_flops:6.1f} TFlops, {fused_mem_bw:4.2f} TBps")

    if p.check_correctness:
        out_criteria = {'abs_tol': 1.1e-3, 'rel_tol': 1.01/8, 'cos_diff_tol': 1e-3} if p.k_amplifier_portion == 0.0 else {'abs_tol': 1.0, 'rel_tol': 1.0, 'cos_diff_tol': 1e-3}
        wv_proj_out_criteria = {'abs_tol': 1.0, 'rel_tol': 1.0, 'cos_diff_tol': 1e-3} if p.k_amplifier_portion == 0.0 else {'abs_tol': 100.0, 'rel_tol': 100.0, 'cos_diff_tol': 1e-3}
        max_logits_criteria = {'abs_tol': 1e-5, 'rel_tol': 4.01/65536} if p.k_amplifier_portion == 0.0 else {'abs_tol': 1.0, 'rel_tol': 1.0}
        lse_criteria = {'abs_tol': 1e-5, 'rel_tol': 4.01/65536} if p.k_amplifier_portion == 0 else {'abs_tol': 1e-4, 'rel_tol': 8.01/65536}
        t.q = calculate_q_b_proj(q_b_proj)
        ref_out, ref_max_logits, ref_lse = ref_fused_norm_rope_attn_rope_cast_fwd(p, t, enable_q_norm, cos_sin_cache, token_positions)
        ref_lse[ref_lse == float("-inf")] = float("+inf")

        ans_out_sf_2d = ans_out_sf.view(p.s_q, -1)
        if o_scale_gran == 32 and ans_out_sf_2d.stride(0) != 1:
            # PyTorch normalizes strides of size-1 dims during view(), which breaks
            # tile_kernels' col-major sf layout detection (`sf.stride(0) == 1`) when s_q == 1,
            # so we restore the token-dim stride to 1 manually here
            assert p.s_q == 1
            ans_out_sf_2d = ans_out_sf_2d.as_strided(ans_out_sf_2d.shape, (1, ans_out_sf_2d.stride(1)))
        ans_wv_out_dequantized = tile_kernels.quant.per_token_cast_back((ans_out_fp8.view(p.s_q, -1), ans_out_sf_2d), 'fp32', o_scale_gran)
        ans_wv_out_dequantized = ans_wv_out_dequantized \
            .view(p.s_q, n_wv_group, p.d_v // 32, wv_group_size, 32) \
            .transpose(2, 3) \
            .reshape(p.s_q, p.h_q, p.d_v)

        packed = o_scale_gran == 32
        quant_input = ref_out.view(p.s_q, -1) if packed else ref_out.reshape(p.s_q * n_wv_group, 4096)
        ref_out_fp8, ref_out_sf = tile_kernels.quant.per_token_cast(quant_input, 'e4m3', o_scale_gran, round_sf=packed, use_tma_aligned_col_major_sf=packed, use_packed_ue8m0=packed)
        ref_wv_proj_out = calculate_wv_proj(
            (ref_out_fp8.view(p.s_q, n_wv_group, wv_group_size * p.d_v), ref_out_sf.view(p.s_q, n_wv_group, wv_group_size * p.d_v // (o_scale_gran * (4 if packed else 1)))),
            wv_proj
        )
        
        is_correct = True
        is_correct &= kk.check_is_allclose("out", ans_wv_out_dequantized, ref_out, **out_criteria)
        is_correct &= kk.check_is_allclose("wv_proj_out", ans_wv_proj_out, ref_wv_proj_out, **wv_proj_out_criteria)
        is_correct &= kk.check_is_allclose("max_logits", ans_max_logits, ref_max_logits, **max_logits_criteria)
        is_correct &= kk.check_is_allclose("lse", ans_lse, ref_lse, **lse_criteria)

        return is_correct
    else:
        return True


def check_native_decode_guards(call, q, kv, indices):
    if q.size(-1) == 576:
        with pytest.raises(RuntimeError, match=r"V3\.2 fused Decode does not support extra KV"):
            call(extra_k_cache=kv, extra_indices_in_kvcache=indices)
        return

    admission = "requires SM89, .*Q norm disabled, and FP8 channel4096 output"
    with pytest.raises(RuntimeError, match="Unsupported V4 H128 fused Decode layout"):
        call(q=q.new_empty((q.size(0), 128, q.size(-1))), n_wv_group=16, attn_sink=None,
             indices_in_kvcache=indices[:, :1])
    with pytest.raises(RuntimeError, match=admission):
        call(enable_q_norm=True)
    with pytest.raises(RuntimeError, match=admission):
        call(num_per_channels=32, use_tma_aligned_col_major_sf=True, round_sf=True,
             use_packed_ue8m0=True)


@torch.inference_mode()
def run_decode_test(p: TestParam | sparse_test_lib.TestParam, *, padded=False) -> bool:
    assert p.decode is not None
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()

    print("================")
    print(f"Running on {p}")

    native = isinstance(p, sparse_test_lib.TestParam)
    fixtures = sparse_test_lib if native else lib
    t = fixtures.generate_testcase_for_decode(p)
    b = p.decode.b
    s_q = p.s_q

    q_lora_rank = random.choice([1024, 1536])
    q_b_proj_scale_gran = random.choice([32, 128])
    q_lora = torch.randn((b*s_q, q_lora_rank)) / 10
    q_lora = tile_kernels.quant.per_token_cast(q_lora, 'e4m3', q_b_proj_scale_gran, None, use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True)
    q_b_proj, q_b_proj_permuted = get_q_b_weight(p.h_q, p.d_qk, q_lora_rank, q_b_proj_scale_gran)

    o_scale_gran = 4096 if native else output_scale_gran
    enable_q_norm = False if native else random.choice([False, True])
    wv_group_size = 8
    n_wv_group = p.h_q // 8

    def calculate_q_b_proj(weight) -> torch.Tensor:
        q = torch.empty((b*s_q, p.h_q*p.d_qk), dtype=torch.bfloat16)
        fp8_gemm_nt_reference(q_lora, weight, q, q_b_proj_scale_gran)
        return q.view(b*s_q, p.h_q, p.d_qk)
    q_for_fused = calculate_q_b_proj(q_b_proj_permuted)
    token_positions = torch.randint(0, max_token_position, (b*s_q, ), dtype=torch.int32)

    k_cache = t.kv_scope.get_kvcache_for_flash_mla()
    if padded:
        # Keep the bytes within each native page, including the V4 scale array, in order.
        pitch = k_cache.stride(0) + 16
        strides = (pitch, *k_cache.stride()[1:])
        storage = torch.empty_strided(k_cache.shape, strides, dtype=torch.uint8, device=k_cache.device)
        storage.copy_(k_cache.view(torch.uint8))
        k_cache = storage

    # The kernel interface expects flattened batch and query positions.
    indices_in_kvcache = t.kv_scope.indices_in_kvcache.reshape(b*s_q, p.topk)
    decode_args = dict(
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        token_positions=token_positions,
        is_rope_neox_style=False,
        rope_dim=64,
        cos_sin_cache=cos_sin_cache,
        n_wv_group=n_wv_group,
        num_per_channels=o_scale_gran,
        use_tma_aligned_col_major_sf=o_scale_gran == 32,
        round_sf=o_scale_gran == 32,
        use_packed_ue8m0=o_scale_gran == 32,
        q=q_for_fused,
        k_cache=k_cache,
        indices_in_kvcache=indices_in_kvcache,
        sm_scale=t.sm_scale,
        d_v=p.d_v,
        attn_sink=t.attn_sink,
        topk_length=t.kv_scope.topk_length.repeat_interleave(s_q, 0) if t.kv_scope.topk_length is not None else None,
        extra_k_cache=t.extra_kv_scope.get_kvcache_for_flash_mla() if t.extra_kv_scope is not None else None,
        extra_indices_in_kvcache=t.extra_kv_scope.indices_in_kvcache.reshape(b*s_q, p.decode.extra_topk) if t.extra_kv_scope is not None else None,
        extra_topk_length=t.extra_kv_scope.topk_length.repeat_interleave(s_q, 0) if t.extra_kv_scope is not None and t.extra_kv_scope.topk_length is not None else None,
    )

    def run_fused_norm_rope_attn_rope_cast_decode(**overrides):
        return flash_mla.fused_norm_rope_attn_rope_cast.decode(**(decode_args | overrides))

    if native and p.h_q == 64 and b*s_q == 1:
        check_native_decode_guards(run_fused_norm_rope_attn_rope_cast_decode, q_for_fused,
                                   k_cache, indices_in_kvcache)

    lib.device_synchronize()
    ans_out_fp8, ans_out_sf, ans_lse = run_fused_norm_rope_attn_rope_cast_decode()
    lib.device_synchronize()
    if native and p.is_all_indices_invalid and b * s_q == 128 and p.topk == 128:
        # The native Warpgroup address checks also reject positive out-of-range indices.
        invalid = torch.full_like(indices_in_kvcache, k_cache.size(0) * k_cache.size(1))
        overrides = {"indices_in_kvcache": invalid}
        extra_cache = decode_args["extra_k_cache"]
        if extra_cache is not None:
            overrides["extra_indices_in_kvcache"] = torch.full_like(
                decode_args["extra_indices_in_kvcache"], extra_cache.size(0) * extra_cache.size(1))
        out, sf, lse = run_fused_norm_rope_attn_rope_cast_decode(**overrides)
        torch.testing.assert_close(out.view(torch.uint8), ans_out_fp8.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(sf, ans_out_sf, rtol=0, atol=0)
        torch.testing.assert_close(lse, ans_lse, rtol=0, atol=0)
    if o_scale_gran == 4096:
        assert ans_out_fp8.dtype == torch.float8_e4m3fn and ans_out_fp8.shape == (b*s_q, n_wv_group, 4096)
        assert ans_out_sf.dtype == torch.float32 and ans_out_sf.shape == (b*s_q, n_wv_group, 1)
        assert ans_out_sf.is_contiguous()

    if p.num_runs > 0:
        flops_and_mem_vol = lib.count_flop_and_mem_vol_for_decode(p, t)
        fused_time = bench_fused(run_fused_norm_rope_attn_rope_cast_decode, p.num_runs)
        fused_flops = flops_and_mem_vol.flop/fused_time/1e12
        fused_mem_bw = flops_and_mem_vol.mem_vol/fused_time/1e12
        print(f"Fused decode: {fused_time*1e6:4.0f} us, {fused_flops:6.1f} TFlops, {fused_mem_bw:4.2f} TBps")

    is_correct = True
    if p.check_correctness:
        amplified_k = not native and p.k_amplifier_portion != 0.0
        out_criteria = {'abs_tol': 1.0, 'rel_tol': 1.0, 'cos_diff_tol': 1e-3} if amplified_k else {'abs_tol': 1.1e-3, 'rel_tol': 1.01/8, 'cos_diff_tol': 1e-3}
        lse_criteria = {'abs_tol': 1e-5, 'rel_tol': 4.01/65536}

        t.q = calculate_q_b_proj(q_b_proj).view(b, s_q, p.h_q, p.d_qk)
        ref_out, ref_lse = ref_fused_norm_rope_attn_rope_cast_decode(p, t, enable_q_norm, cos_sin_cache, token_positions)

        # NOTE Tensors returned by the fused decode kernel do not have the batch dimension (batch size is always 1)
        ans_out_sf_2d = ans_out_sf.view(b*s_q, -1)
        if o_scale_gran == 32 and ans_out_sf_2d.stride(0) != 1:
            assert s_q == 1
            ans_out_sf_2d = ans_out_sf_2d.as_strided(ans_out_sf_2d.shape, (1, ans_out_sf_2d.stride(1)))
        ans_wv_out_dequantized = tile_kernels.quant.per_token_cast_back(
            (ans_out_fp8.view(b*s_q, -1), ans_out_sf_2d), 'fp32', o_scale_gran
        )
        ans_wv_out_dequantized = ans_wv_out_dequantized \
            .view(b*s_q, n_wv_group, p.d_v // 32, wv_group_size, 32) \
            .transpose(2, 3) \
            .reshape(b*s_q, p.h_q, p.d_v)

        is_correct &= kk.check_is_allclose("out", ans_wv_out_dequantized, ref_out.to(torch.float32), **out_criteria)
        is_correct &= kk.check_is_allclose("lse", ans_lse, ref_lse, **lse_criteria)
        if native:
            assert torch.isfinite(ans_out_sf).all() and (ans_out_sf > 0).all()
            expected_sf = ref_out.float().reshape(b*s_q, n_wv_group, 4096).abs().amax(-1, keepdim=True)
            expected_sf = expected_sf.clamp_min(1e-4) / 448.0
            is_correct &= kk.check_is_allclose("scale", ans_out_sf, expected_sf,
                                               abs_tol=1e-6, rel_tol=0.02, cos_diff_tol=1e-3)

    return is_correct


def run_native_tests(run_to_finish):
    raw = sparse_test_lib.RawTestParamForDecode
    v32 = raw(1, 64, 1, 1, 1024, False, 640, d_qk=576, block_size=128,
              enable_attn_sink=False, contiguous_inputs=True, num_runs=0)
    v4 = raw(1, 64, 1, 1, 256, False, 128, d_qk=512, block_size=128,
             extra_s_k=1024, extra_topk=512, extra_block_size=64,
             enable_attn_sink=False, contiguous_inputs=True, num_runs=0)
    decode_cases = [
        (replace(p, b=b, s_q=sq), False)
        for p in (v32, v4)
        for b, sq in [(1, 1), (15, 1), (8, 2), (17, 1), (39, 1), (40, 1)]
    ]
    decode_cases.extend((replace(p, b=8, s_q=2, contiguous_inputs=False), True) for p in (v32, v4))
    for p in (v32, v4):
        swa = replace(p, b=128, topk=128, s_kv=128, extra_s_k=None,
                      extra_topk=None, extra_block_size=None)
        decode_cases.extend([(swa, False),
                             (replace(swa, b=3, is_all_indices_invalid=True), False)])
    decode_cases.extend([
        (replace(v32, b=11, topk=143, block_size=61, have_topk_length=True,
                 enable_attn_sink=True), False),
        (replace(v4, b=11, topk=97, extra_topk=151, block_size=32, extra_block_size=64,
                 have_topk_length=True, have_extra_topk_length=True, enable_attn_sink=True), False),
        (replace(v32, b=16, s_q=4, block_size=64, enable_attn_sink=True), False),
        (replace(v4, b=16, s_q=4, block_size=64, extra_block_size=128,
                 enable_attn_sink=True), False),
    ])
    for p in (v32, v4):
        h8 = replace(p, h_q=8)
        swa = replace(h8, b=64, s_kv=128, topk=128, extra_s_k=None, extra_topk=None, extra_block_size=None)
        decode_cases.extend([
            (h8, False),
            (replace(h8, b=8, s_q=2), False),
            (replace(h8, b=128), False),
            (replace(h8, b=11, topk=143, block_size=61, have_topk_length=True,
                     have_extra_topk_length=h8.extra_topk is not None, enable_attn_sink=True), True),
            (swa, False),
            (replace(swa, b=3, is_all_indices_invalid=True), False),
        ])
    decode_cases.extend(
        (replace(p, b=128, s_kv=65536, topk=128, extra_s_k=None, extra_topk=None,
                 extra_block_size=None, is_all_indices_invalid=True), False)
        for p in (v32, v4)
    )
    decode_cases.extend((replace(v4, b=128, is_all_indices_invalid=invalid), False)
                        for invalid in (False, True))

    failed = []
    prefill_cases = [
        TestParam(16, 128, 128, 64, seed=300, num_runs=0),
        TestParam(40, 256, 128, 64, seed=301, num_runs=0,
                  have_attn_sink=True, have_topk_length=True),
        TestParam(16, 640, 640, 8, seed=302, num_runs=0),
        TestParam(16, 128, 128, 64, d_qk=576, seed=303, num_runs=0),
        TestParam(40, 256, 128, 64, d_qk=576, seed=304, num_runs=0,
                  have_attn_sink=True, have_topk_length=True),
        TestParam(64, 640, 640, 8, d_qk=576, seed=305, num_runs=0),
        TestParam(16, 640, 640, 8, d_qk=576, seed=306, num_runs=0,
                  have_attn_sink=True, have_topk_length=True),
        TestParam(512, 256, 128, 64, d_qk=576, seed=307, num_runs=0, have_topk_length=True),
        TestParam(16, 640, 640, 8, d_qk=576, seed=308, num_runs=0),
        TestParam(256, 640, 640, 8, d_qk=576, seed=309, num_runs=0),
    ]
    for i, (case, padded) in enumerate(decode_cases):
        case = replace(case, seed=200 + i).to_test_param()
        if not run_decode_test(case, padded=padded):
            failed.append(case)
            if not run_to_finish:
                return failed
    for case in prefill_cases:
        if not run_test(case, scale_gran=4096):
            failed.append(case)
            if not run_to_finish:
                return failed
    # Exercise SM89 WIPC fused prefill across contiguous/strided KV, H64/H128, D512/D576, block32/ch4096, and Q-norm.
    wipc_fused_cases = [
        (TestParam(40, 512, 384, h_q, d_qk=512, seed=400 + i, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=(i % 2 == 0)), gran, qnorm)
        for i, (h_q, gran, qnorm) in enumerate([
            (64,  32,   False),
            (64,  32,   True),
            (64,  4096, False),
            (64,  4096, True),
            (128, 32,   False),
            (128, 32,   True),
            (128, 4096, False),
            (128, 4096, True),
        ])
    ] + [
        (TestParam(80, 512, 512, h_q, d_qk=576, seed=420 + i, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=contig), 4096, False)
        for i, (h_q, contig) in enumerate([(64, True), (64, False), (128, True), (128, False)])
    ] + [
        (TestParam(1, 256, 256, 128, d_qk=576, seed=430, num_runs=0,
                   have_attn_sink=True, contiguous_inputs=False), 4096, False),
        # Exercise H64 small/mid-Q fast paths (H16, H32, H64_1B, H64_1B dup-index fallback, H64, wipc_swa_ctg, wipc_singleq).
        (TestParam(5,  128, 128, 64, d_qk=512, seed=431, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=True), 4096, False),
        (TestParam(15, 128, 128, 64, d_qk=512, seed=432, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=False), 32, True),
        (TestParam(25, 48,  48,  64, d_qk=512, seed=433, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=True), 4096, False),
        (TestParam(25, 48,  128, 64, d_qk=512, seed=434, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=True), 4096, False),
        (TestParam(25, 256, 128, 64, d_qk=512, seed=435, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=False), 4096, False),
        (TestParam(60, 256, 128, 64, d_qk=512, seed=436, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=False), 4096, False),
        (TestParam(120, 256, 128, 64, d_qk=512, seed=437, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=True), 4096, False),
        (TestParam(24, 512, 384, 64, d_qk=512, seed=438, num_runs=0,
                   have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True,
                   contiguous_inputs=True), 4096, False),
    ]
    for case, gran, qnorm in wipc_fused_cases:
        if not run_test(case, scale_gran=gran, enable_q_norm=qnorm):
            failed.append(case)
            if not run_to_finish:
                return failed
    # Exercise and assert dispatch to flash_sparse_prefill_v4_fp8_ptpc_kernel with Q norm disabled.
    ptpc_case = TestParam(64, 1024, 512, 64, d_qk=512, seed=439, num_runs=2,
                          have_attn_sink=True, have_topk_length=True,
                          contiguous_inputs=True)
    if not run_test(ptpc_case, scale_gran=4096, enable_q_norm=False,
                    expected_kernel="flash_sparse_prefill_v4_fp8_ptpc_kernel"):
        failed.append(ptpc_case)
        if not run_to_finish:
            return failed
    with pytest.raises(RuntimeError, match="V3.2 fused Prefill requires SM89"):
        flash_mla.fused_norm_rope_attn_rope_cast.prefill(
            False, rms_norm_eps, torch.zeros(1, dtype=torch.int32), False, 64, cos_sin_cache,
            8, 32, True, True, True, torch.zeros((1, 64, 576)), torch.zeros((1, 1, 576)),
            torch.zeros((1, 1, 1), dtype=torch.int32), sm_scale=1.0,
        )
    total = len(decode_cases) + len(prefill_cases) + len(wipc_fused_cases) + 1
    print(f"{total - len(failed)}/{total} extra numerical cases passed, plus 5 admission checks")
    return failed


if __name__ == '__main__':
    assert torch.cuda.is_available(), "This test requires a CUDA device"
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(default_device)
    torch.cuda.set_device(default_device)
    torch.set_float32_matmul_precision('high')

    parser = argparse.ArgumentParser()
    lib.stick_unit_test_args(parser)
    parser.add_argument("--h-q", type=int, nargs="+", choices=[8, 64, 128], default=[128, 64],
                        help="Head counts to test")
    parser.add_argument("--output-scale", choices=("block32", "per-token"), default="block32",
                        help="Output FP8 scale format; per-token uses one FP32 scale per WV group")
    parser.add_argument("--native-only", action="store_true",
                        help="Run the SM89 native V3.2/V4 cases and shared FP8 channel4096 prefill cases")
    args = parser.parse_args()
    output_scale_gran = 4096 if args.output_scale == "per-token" else 32
    sm89 = torch.cuda.get_device_capability(default_device) == (8, 9)
    if args.native_only:
        if not sm89:
            print("Native V3.2/V4 fused tests require SM89")
            sys.exit(0)
        sys.exit(bool(run_native_tests(args.run_to_finish)))

    correctness_cases_prefill = []
    correctness_cases_decode = []

    for h_q in args.h_q:
        for s_kv, topk in [
            # Regular shapes
            (64, 64),
            (128, 128),
            (256, 256),
            (512, 512),

            # Irregular shapes
            (592, 120),
            (1840, 240),
            (1521, 600),
            (3412, 2896),

            # Irregular shapes with OOB TopK
            (95, 152),
            (153, 264),
            (2345, 5136),

            (32, 2048), # Some block may be fully invalid
        ]:
            for (have_attn_sink, is_all_indices_invalid, have_topk_length) in [
                (False, False, False),
                (True, False, False),
                (True, True, False),
                (True, False, True),
                (False, True, True)
            ]:
                for s_q in [1, 184, 2123]:
                    if h_q == 8 and topk % 64 != 0:
                        continue
                    # Prefill
                    correctness_cases_prefill.extend([TestParam(
                        s_q, s_kv, topk, h_q,
                        is_all_indices_invalid=is_all_indices_invalid,
                        have_topk_length=have_topk_length,
                        k_amplifier_portion=k_amplifier_portion,
                        k_amplifier_ratio=k_amplifier_ratio,
                        num_runs=0
                    )
                        for (k_amplifier_portion, k_amplifier_ratio) in [
                            (0.0, 1.0),
                            (0.02, 2**8)
                        ]
                    ])
                for (b, s_q) in [(1, 1), (69, 3), (19, 80)]:
                    for extra_s_kv, extra_topk, kvcache_layout, extra_kvcache_layout in [
                        (None, None, quant.KVCacheLayout.V41_FP8Sparse, None),
                        (32, 2048, quant.KVCacheLayout.V41_FP8Sparse, None),
                        (32, 2048, quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4Sparse),
                        (512, 512, quant.KVCacheLayout.V41_FP8Sparse, None),
                        (512, 512, quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4Sparse),
                        (3412, 2896, quant.KVCacheLayout.V41_FP8Sparse, None),
                        (3412, 2896, quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4Sparse),
                    ]:
                        # The fp4 extra KV cache requires topk % 8 == 0
                        if extra_kvcache_layout == quant.KVCacheLayout.V41_FP4Sparse and topk % 8 != 0:
                            continue
                        for have_extra_topk_length in [False, True]:
                            if have_extra_topk_length and extra_s_kv is None:
                                continue
                            correctness_cases_decode.append(RawTestParamForDecode(
                                b, h_q, s_q, 1, s_kv, False, topk,
                                is_all_indices_invalid=is_all_indices_invalid,
                                have_zero_seqlen_k=False,
                                have_topk_length=have_topk_length,
                                enable_attn_sink=have_attn_sink,
                                extra_s_k=extra_s_kv,
                                extra_topk=extra_topk,
                                block_size=(64+topk%8),
                                extra_block_size=(128+(extra_topk%8) if extra_topk is not None else None),
                                have_extra_topk_length=have_extra_topk_length,
                                d_qk=512,
                                kvcache_layout=kvcache_layout,
                                extra_kvcache_layout=extra_kvcache_layout,
                                num_runs=0)
                            )

    performance_case_templates = [
        (512, 64, 512, 128, [32768], [(quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4Sparse)], [(64, 4), (128, 4), (256, 4)]),
        (512, 128, 512, 128, [32768], [(quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4Sparse)], [(64, 4), (128, 4), (256, 4)]),
    ]

    performance_cases_prefill = []
    performance_cases_decode = []
    for (d_qk, h_q, extra_topk, topk, s_kv_list, kvcache_layouts, decoding_bsz_and_s_q) in performance_case_templates:
        if h_q not in args.h_q:
            continue
        for s_kv in s_kv_list:
            for prefill_s_q in [4096]:
                performance_cases_prefill.append(TestParam(prefill_s_q, s_kv, topk+extra_topk, h_q, d_qk=d_qk, have_attn_sink=True, check_correctness=True))
            for (decoding_bsz, decoding_s_q) in decoding_bsz_and_s_q:
                for kvcache_layout, extra_kvcache_layout in kvcache_layouts:
                    performance_cases_decode.append(RawTestParamForDecode(
                        decoding_bsz, h_q, decoding_s_q, 1, topk, False, topk, have_topk_length=False,
                        extra_s_k=s_kv, extra_topk=extra_topk, extra_block_size=128,
                        d_qk=d_qk, kvcache_layout=kvcache_layout, extra_kvcache_layout=extra_kvcache_layout))

    # Prefill testcases
    testcases = correctness_cases_prefill + correctness_cases_decode + performance_cases_prefill + performance_cases_decode
    if 64 in args.h_q:
        for topk, block_size, extra_topk, extra_block_size, extra_layout in [
            (128, 130, None, None, None),
            (192, 193, None, None, None),
            (128, 130, 512, 64, quant.KVCacheLayout.V41_FP4Sparse),
            (128, 128, 512, 65, quant.KVCacheLayout.V41_FP4Sparse),
            (128, 130, 512, 65, quant.KVCacheLayout.V41_FP4Sparse),
            (128, 130, 512, 65, quant.KVCacheLayout.V41_FP8Sparse),
        ]:
            testcases.append(RawTestParamForDecode(
                64, 64, 1, 1, 512, False, topk,
                have_topk_length=True,
                extra_s_k=1024 if extra_topk is not None else None,
                extra_topk=extra_topk,
                block_size=block_size,
                extra_block_size=extra_block_size,
                have_extra_topk_length=extra_topk is not None,
                kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse,
                extra_kvcache_layout=extra_layout,
                num_runs=0))
    testcases = [
        (t.to_test_param() if isinstance(t, RawTestParamForDecode) else t)
        for t in testcases
    ]

    print(f"{kk.colors['CYAN_BG']}{len(testcases)} testcases to run{kk.colors['CLEAR']}")

    failed_cases = []
    for test_idx, test in enumerate(testcases):
        if test != testcases[0] and test.num_runs > 0 and not args.no_cooldown:
            time.sleep(0.3)
        print(f'[{test_idx:5d}/{len(testcases):5d} ({test_idx/len(testcases)*100:5.1f}%)] ', end='')
        is_correct = run_test(test) if test.decode is None else run_decode_test(test)
        if not is_correct:
            failed_cases.append(test)
            if not args.run_to_finish:
                sys.exit(1)
    if sm89 and 64 in args.h_q:
        failed_cases.extend(run_native_tests(args.run_to_finish))
    
    total = len(testcases)
    if len(failed_cases) > 0:
        print(f"\033[31m\033[1m{len(failed_cases)} / {total} cases failed:\033[0m")
        for case in failed_cases:
            print(f"    {case}")
        sys.exit(1)
    else:
        print(f"\033[32m\033[1mAll {total} cases passed!\033[0m")
