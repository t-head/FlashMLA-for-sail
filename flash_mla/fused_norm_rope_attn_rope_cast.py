from typing import Optional, Tuple

import torch
import flash_mla_cuda as _backend


def prefill(
    enable_q_norm: bool,
    rms_norm_eps: float,

    token_positions: torch.Tensor,
    is_rope_neox_style: bool,
    rope_dim: int,
    cos_sin_cache: torch.Tensor,

    n_wv_group: int,
    num_per_channels: int,
    use_tma_aligned_col_major_sf: bool,
    round_sf: bool,
    use_packed_ue8m0: bool,

    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    fp8_compute: bool = False,
    debug_dump: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Fused Q Norm + Q RoPE + sparse attention + output cast.
    D512 for V4/V4.1 supports SM80 and SM89.
    D576 for V3.2 supports SM89 with 8 or 64 query heads, Q norm disabled,
    FP8 channel4096 output, and 16-byte-aligned Q and KV rows.
    D576 values use the first 512 KV channels. Output RoPE is applied for D512.
    H8 requires positive topk divisible by 64 and 16-byte-aligned KV rows.
    D576 H64 requires positive topk divisible by 128.

    Args (Norm):
        enable_q_norm: bool, whether to apply Q RMSNorm
        rms_norm_eps: float. EPS for RMSNorm

    Args (RoPE):
        token_positions: [s_q], int32
        is_rope_neox_style: must be False now
        rope_dim: int32, must be 64 now
        cos_sin_cache: [num_positions, rope_dim], float32

    Args (Cast):
        n_wv_group: n_wv_group during o projection
        num_per_channels: 32/4096 select FP8; -32/-4096 select INT8 (SM80 only);
            0 selects BF16 with no scale. ±32 uses one packed UE8M0 scale per 32 values;
            ±4096 uses one FP32 scale per token and WV group.
        use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0: All True for ±32,
            all False for ±4096, and ignored for BF16.

    Args (Core Attn):
        q: [s_q, h_q, d_qk], bfloat16, with d_qk=512 or 576
        kv: [s_kv, h_kv, d_qk], bfloat16 with the same d_qk as Q.
            With fp8_compute=True, float8_e4m3fn KV at unit scale is also supported.
            Packed 512-byte rows with a 16-byte-aligned base are consumed directly.
            Other row strides or base alignments require a packed copy.
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to < 0, or >= s_kv
        sm_scale: float, scaling factor for attention scores
        d_v: value dimension, must be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied by exp(lse) / (exp(lse) + exp(attn_sink)).
            +-inf in attn_sink will be handled normally (i.e., -inf has no effect, +inf will make corresponding output all zeros). This has no effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k tokens specified by indices[i, :, :topk_length[i]], ignoring later k tokens (even if provided in indices). This parameter is mainly used for variable-length topk attention scenarios, such as using sparse attention to simulate causal attention.
            In extremely rare cases (topk_length provided, there is a valid topk index between topk_length[i] ~ s_kv, and that topk index points to a k token containing NaN), operator output will contain NaN, so please avoid this situation.
        fp8_compute: use native E4M3 QK and PV with FP32 accumulation on SM89 for
            H64, D512 and FP8 channel4096 output. BF16 KV is converted once per call.
        debug_dump: optional contiguous uint8 CUDA buffer of at least 105216 bytes
            with float alignment for query 0's raw FP8 tile and softmax diagnostics.

    Returns:
        - out: [s_q, n_wv_group, 8 * d_v], in WV layout and the selected output dtype.
        - out_sf: [s_q, n_wv_group, 32] packed int32 UE8M0 for block32, contiguous
          [s_q, n_wv_group, 1] float32 for per-token/WV-group scaling, or None for BF16.
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float
        If a q token does not attend to any k token, then max_logits is -inf, lse is +inf, out is all zeros.
    """
    args = (
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length,

        enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,

        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0
    )
    if fp8_compute:
        results = _backend.fused_norm_rope_attn_rope_cast_prefill_fp8(*args, debug_dump)
    else:
        if debug_dump is not None:
            raise ValueError("debug_dump requires fp8_compute=True")
        results = _backend.fused_norm_rope_attn_rope_cast_fwd(*args)
    out, out_sf, max_logits, lse = results
    return out, out_sf if num_per_channels != 0 else None, max_logits, lse


def decode(
    enable_q_norm: bool,
    rms_norm_eps: float,

    token_positions: torch.Tensor,
    is_rope_neox_style: bool,
    rope_dim: int,
    cos_sin_cache: torch.Tensor,

    n_wv_group: int,
    num_per_channels: int,
    use_tma_aligned_col_major_sf: bool,
    round_sf: bool,
    use_packed_ue8m0: bool,

    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices_in_kvcache: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Fused Q Norm + Q RoPE + paged attention + output cast for V3.2, V4, and V4.1.
    Only support PPU sm80 / sm89 architectures.

    Flatten batch and query positions into the leading s_q token dimension.

    Args (Norm):
        enable_q_norm: bool, whether to apply Q RMSNorm
        rms_norm_eps: float. EPS for RMSNorm

    Args (RoPE):
        token_positions: [s_q], int32
        is_rope_neox_style: must be False now
        rope_dim: int32, must be 64 now
        cos_sin_cache: [num_positions, rope_dim], float32

    Args (Cast):
        n_wv_group: Number of WV groups, with 8 query heads per group.
        num_per_channels: Selects the attention output dtype independently of k_cache.dtype.
            32 gives FP8 (torch.float8_e4m3fn) and -32 gives torch.int8, both with one
            packed UE8M0 scale per 32 values.
            4096 gives FP8 and -4096 gives torch.int8, both with one FP32 scale per token
            per WV group (4096 values).
            0 gives torch.bfloat16 with out_sf=None on either architecture. INT8 requires SM80.
        use_tma_aligned_col_major_sf: True for ±32. False for ±4096.
        round_sf: True for ±32. False for ±4096.
        use_packed_ue8m0: True for ±32. False for ±4096.
            For num_per_channels == 0, all three scale flags are ignored. Pass False for each.

    Args (Core Attn):
        q: [s_q, h_q, d_qk], torch.bfloat16. Produced by the Q projection using weights prepared
            with permute_q_b_proj. The head dimension is 576 for V3.2 and 512 for V4/V4.1.
        k_cache: [num_blocks, page_block_size, 1, bytes_per_token]. V3.2 and V4 use native FP8 rows
            of 656 and 584 bytes respectively. Both require SM89, 8 or 64 query heads, disabled Q norm,
            and num_per_channels=4096. V4.1 uses 528-byte rows with data followed by scales.
            The page size is read from this tensor's second dimension, independently of topk.
            On SM80, torch.int8 selects INT8/INT4 and torch.float8_e4m3fn selects FP8/FP4.
            A torch.uint8 main cache uses FP8/FP4 when extra_k_cache has dtype torch.float8_e4m3fn,
            and INT8/INT4 otherwise.
        indices_in_kvcache: [s_q, topk], torch.int32. Each index is page_id * page_block_size + slot.
        sm_scale: float, scaling factor for attention scores
        d_v: value dimension, must be 512
        attn_sink: optional, [h_q], float32. Per-head attention sink bias
        topk_length: optional, [s_q], int32. Actual valid topk count of the request
        extra_k_cache: optional, [extra_num_blocks, extra_page_block_size, 1, bytes_per_token].
            V4 uses 584-byte native FP8 rows. V4.1 supports 528-byte 8-bit or 288-byte packed 4-bit rows.
            V3.2 uses only the main cache. Raw uint8 storage inherits the main cache's encoding.
            Pass extra_indices_in_kvcache with an extra cache.
            The extra cache has its own page size and page stride.
        extra_indices_in_kvcache: optional, [s_q, extra_topk], int32. Indices into the extra KV cache
        extra_topk_length: optional, [s_q], int32. Actual valid extra topk count of the request

    Returns:
        - out: [s_q, n_wv_group, 8 * d_v], in WV layout and the selected output dtype.
          Contains the attention result before WV projection, with output RoPE applied for V4 and V4.1.
        - out_sf: [s_q, n_wv_group, 32] packed int32 UE8M0 for block32, or contiguous
          [s_q, n_wv_group, 1] float32 for per-token/WV-group scaling. None for BF16.
        - lse: [s_q, h_q], torch.float32.
    """
    out, out_sf, lse = _backend.fused_norm_rope_attn_rope_cast_decode(
        q, k_cache, indices_in_kvcache, sm_scale, d_v,
        attn_sink, topk_length,
        extra_k_cache, extra_indices_in_kvcache, extra_topk_length,
        enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,
        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0
    )
    return out, out_sf if num_per_channels != 0 else None, lse


def permute_q_b_proj(
    weight_and_sf: Tuple[torch.Tensor, torch.Tensor],
    h_q: int,
    d_q: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Permute the layout of the q_b_proj weight and its scale factors into the layout required by
    fused_norm_rope_attn_rope_cast_fwd / fused_norm_rope_attn_rope_cast_decode.

    Args:
        weight_and_sf: (q_b_proj, q_b_sf), where
        - q_b_proj: [h_q*d_q, q_lora_rank], fp8_e4m3, the weight in its original layout
        - q_b_sf: [h_q*d_q, q_lora_rank/(gran*4)], int32, the scale factors in their original layout (DeepGeMM format, i.e. contiguous on the first dim).
            gran = q_lora_rank / (4 * q_b_sf.size(1)) and must be 32 or 128
        h_q: int, the number of Q heads
        d_q: int, the Q head dimension

    Returns:
        - q_b_proj_permuted: [h_q*d_q, q_lora_rank], fp8_e4m3
        - scale_factors_permuted: [h_q*d_q, q_lora_rank/(gran*4)], int32 (with the same gran as q_b_sf)
    """
    return tuple(_backend.permute_q_b_proj(weight_and_sf[0], weight_and_sf[1], h_q, d_q))


def permute_wv_proj(
    weight_and_sf: Tuple[torch.Tensor, torch.Tensor],
    wv_group_size: int,
    d_o: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Permute the layout of the wv_proj weight and its scale factors into the layout required by
    fused_norm_rope_attn_rope_cast_fwd / fused_norm_rope_attn_rope_cast_decode.
    Packed per-32 UE8M0 scales are permuted with the weights. Per-output-channel
    FP32 scales [n_wv_group, d_proj_out, 1] are preserved because the K permutation
    does not change their values.

    Args:
        weight_and_sf: (wv_proj, wv_sf), where
        - wv_proj: [n_wv_group, d_proj_out, wv_group_size * d_o], fp8_e4m3, the weight in its original layout
            (n_wv_group = wv_proj.size(0) and d_proj_out = wv_proj.size(1))
        - wv_sf: packed per-32 [n_wv_group, d_proj_out, (wv_group_size * d_o)/32/4] int32
            (contiguous on the second dim), or per-channel [n_wv_group, d_proj_out, 1] float32
        wv_group_size: int, the number of O heads per WV group
        d_o: int, the O head dimension

    Returns:
        - wv_proj_permuted: the same shape as wv_proj, fp8_e4m3
        - scale_factors_permuted: the same shape and dtype as wv_sf
    """
    return tuple(_backend.permute_wv_proj(weight_and_sf[0], weight_and_sf[1], wv_group_size, d_o))
