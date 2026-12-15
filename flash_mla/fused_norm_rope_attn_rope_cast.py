from typing import Optional, Tuple

import torch
import flash_mla_cuda as _backend

NATIVE_FP8_CHANNELWISE_OUTPUT = bool(
    getattr(_backend, 'supports_native_fp8_channelwise_output', False)
)


NATIVE_FP8_ROTATED_QUERY = bool(getattr(_backend, "supports_native_fp8_rotated_query", False))
NATIVE_FP8_PREPARED_ROWS = hasattr(_backend, "fused_norm_rope_attn_rope_cast_decode_fp8_rows")


class NativeFP8SparseRows:
    """A snapshot of one selection for sequential H64 attention layers.

    Create a fresh instance when row IDs, lengths, or either pool's shape
    changes. Individual layers may supply different Q and KV contents.
    Within a CUDA graph the first decode refreshes the snapshot on replay.
    If shared across streams, order the consumer after the first decode.
    """
    def __init__(self):
        self.tensor: Optional[torch.Tensor] = None


def native_fp8_capture_id(q: torch.Tensor) -> int:
    """Return the active CUDA graph capture ID, or zero during eager execution."""
    return _backend.native_fp8_capture_id(q)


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
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Fused Q Norm + Q RoPE + sparse attention + output cast.
    D512 for V4/V4.1 supports SM80 and SM89.
    D576 for V3.2 supports SM89 with 8, 64, or 128 query heads, Q norm disabled,
    FP8 channel4096 output, and 16-byte-aligned Q and KV rows.
    D576 values use the first 512 KV channels. Output RoPE is applied for D512.
    H8 requires positive topk divisible by 64 and 16-byte-aligned KV rows.
    D576 H64 and H128 support arbitrary nonnegative topk on WIPC, which
    requires aligned Q, KV, and RoPE tensors and a finite positive sm_scale.
    The D576 H64 fallback requires positive topk divisible by 128.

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
        kv: [s_kv, h_kv, d_qk], bfloat16, with the same d_qk as Q
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to < 0, or >= s_kv
        sm_scale: float, scaling factor for attention scores
        d_v: value dimension, must be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied by exp(lse) / (exp(lse) + exp(attn_sink)).
            +-inf in attn_sink will be handled normally (i.e., -inf has no effect, +inf will make corresponding output all zeros). This has no effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k tokens specified by indices[i, :, :topk_length[i]], ignoring later k tokens (even if provided in indices). This parameter is mainly used for variable-length topk attention scenarios, such as using sparse attention to simulate causal attention.
            In extremely rare cases (topk_length provided, there is a valid topk index between topk_length[i] ~ s_kv, and that topk index points to a k token containing NaN), operator output will contain NaN, so please avoid this situation.

    Returns:
        - out: [s_q, n_wv_group, 8 * d_v], in WV layout and the selected output dtype.
        - out_sf: [s_q, n_wv_group, 32] packed int32 UE8M0 for block32, contiguous
          [s_q, n_wv_group, 1] float32 for per-token/WV-group scaling, or None for BF16.
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float
        If a q token does not attend to any k token, then max_logits is -inf, lse is +inf, out is all zeros.
    """
    results = _backend.fused_norm_rope_attn_rope_cast_fwd(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length,

        enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,

        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0
    )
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
    use_fp8_compute: Optional[bool] = None,
    q_scale: float = 1.0,
    kv_scale: float = 1.0,
    sparse_rows: Optional[NativeFP8SparseRows] = None,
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
            V3.2 also accepts post-RoPE E4M3 Q stored as torch.float8_e4m3fn
            or torch.uint8 bytes. Use the same [s_q, h_q, 576] head-major layout
            as flash_mla_sparse_quantized_decode_fwd. Each token is contiguous
            and may have aligned trailing padding. Store rotated_q / q_scale.
            Pass token_positions and cos_sin_cache as usual. The kernel skips
            Q permutation, RoPE and requantization for this input.
            D512 native verify also accepts post-RoPE E4M3 [s_q, 32, 64, 16],
            indexed by token, dimension // 16, head, dimension % 16. Its
            producer must apply BF16 rounding before and after Q RoPE and
            quantize with scalar scale 1. This form requires more than 16
            tokens, disabled Q normalization, flat KV pools, at most 768
            padded entries, and num_per_channels=4096.
            On M890P, eligible SWA128 plus top-512 verify shapes use
            guarded probabilities with exponent headroom by default.
            Eligible mixed and standalone SWA128 shapes use FP16 PV
            accumulation. Set FLASHMLA_NATIVE_FP8_GUARDED_SOFTMAX to "strict"
            for the original probability rounding and FP32 PV or "0" to
            disable guarded quantization. FLASHMLA_NATIVE_FP8_HALF_PV
            defaults to "all" and accepts "1" for mixed layers only or "0"
            for FP32 PV. All modes use the supplied scalar Q and KV scales.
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
        use_fp8_compute: opt in to native E4M3 QK/PV on PPU0015. Each index
            list is padded to 64 entries, up to 2176 combined entries.
            By default, only 3D D576 E4M3 or uint8 Q selects native FP8.
            Pass True to enable native FP8 for BF16 Q. False requires BF16 Q.
            D512 accepts raw 512-byte E4M3 rows in both pools and supports
            per-32 packed UE8M0 output or FP32 scales per token and WV group.
            V3.2 D576 accepts 8 or 64 heads, permuted BF16 Q or E4M3/uint8 Q, and one
            paged cache of legacy 656-byte rows stored as E4M3 or uint8.
            V3.2 requires disabled Q RMSNorm, num_per_channels=4096 with all
            three output format flags False, 16-byte-aligned Q rows and
            nonoverlapping KV pages with 16-byte-aligned bases and strides.
            V3.2 returns row-major FP32 scales per token and WV group. Both
            paths retain the Mega WV-group permutation.
        q_scale, kv_scale: scalar E4M3 scales for native FP8 compute, default
            1.0. BF16 Q is divided by q_scale after RoPE before converting to
            E4M3. V3.2 applies the stored KV block scales before dividing by
            kv_scale and converting to E4M3. D512 shares kv_scale across its
            raw E4M3 pools and applies optional RMSNorm as a per-head score
            multiplier. Scores restore both scales, and the PV result
            restores kv_scale. BF16 compute requires both arguments to be 1.0.
        sparse_rows: optional H64 D512 native FP8 channelwise row snapshot.

    Returns:
        - out: [s_q, n_wv_group, 8 * d_v], in WV layout and the selected output dtype.
          Contains the attention result before WV projection, with output RoPE applied for V4 and V4.1.
        - out_sf: [s_q, n_wv_group, 32] packed int32 UE8M0 for block32, or contiguous
          [s_q, n_wv_group, 1] float32 for per-token/WV-group scaling. None for BF16.
        - lse: [s_q, h_q], torch.float32.
    """
    if use_fp8_compute is None:
        use_fp8_compute = (
            q.dim() == 3
            and q.size(2) == 576
            and q.dtype in (torch.float8_e4m3fn, torch.uint8)
        )
    if not use_fp8_compute and (q_scale != 1.0 or kv_scale != 1.0):
        raise ValueError("q_scale/kv_scale apply only to native FP8 compute")
    scale_args = (q_scale, kv_scale) if use_fp8_compute else ()
    backend_decode = (_backend.fused_norm_rope_attn_rope_cast_decode_fp8
                      if use_fp8_compute else _backend.fused_norm_rope_attn_rope_cast_decode)
    if sparse_rows is not None:
        if not use_fp8_compute or num_per_channels != 4096:
            raise ValueError("Sparse row snapshots require native FP8 channelwise decode")
        backend_decode = _backend.fused_norm_rope_attn_rope_cast_decode_fp8_rows
        scale_args += (sparse_rows.tensor,)
    result = backend_decode(
        q, k_cache, indices_in_kvcache, sm_scale, d_v,
        attn_sink, topk_length,
        extra_k_cache, extra_indices_in_kvcache, extra_topk_length,
        enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,
        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0,
        *scale_args
    )
    if sparse_rows is not None:
        sparse_rows.tensor = result[3]
    return result[0], result[1] if num_per_channels != 0 else None, result[2]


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
