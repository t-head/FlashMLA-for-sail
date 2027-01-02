from typing import Optional, Tuple

import torch
import flash_mla_cuda as _backend

# A newer Python wrapper can also run with an older native extension.
PREFILL_OUTPUT_ABI = int(hasattr(_backend, "fused_norm_rope_attn_rope_cast_fwd_out"))

NATIVE_FP8_CHANNELWISE_OUTPUT = bool(
    getattr(_backend, 'supports_native_fp8_channelwise_output', False)
)


NATIVE_FP8_ROTATED_QUERY = bool(getattr(_backend, "supports_native_fp8_rotated_query", False))
NATIVE_FP8_PREPARED_ROWS = hasattr(_backend, "fused_norm_rope_attn_rope_cast_decode_fp8_rows")
# V3.2-only builds also export the FP8 prefill entry point.
NATIVE_FP8_PREFILL = bool(getattr(_backend, "supports_native_fp8_mega_prefill", False))
NATIVE_FP8_ROTATED_PREFILL = bool(getattr(_backend, "supports_native_fp8_rotated_prefill", False))
NATIVE_FP8_ROTATED_PREFILL_128_ASYNC = bool(
    getattr(_backend, "supports_native_fp8_rotated_prefill_128_async", False)
)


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


def _use_native_fp8(q, use_fp8_compute, q_scale, kv_scale):
    if use_fp8_compute is None:
        use_fp8_compute = (
            q.dim() == 3
            and q.size(2) == 576
            and q.dtype in (torch.float8_e4m3fn, torch.uint8)
        )
    if not use_fp8_compute and (q_scale != 1.0 or kv_scale != 1.0):
        raise ValueError("q_scale/kv_scale apply only to native FP8 compute")
    return use_fp8_compute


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
    use_fp8_compute: Optional[bool] = None,
    q_scale: float = 1.0,
    kv_scale: float = 1.0,
    *,
    out_data: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Fused Q Norm + Q RoPE + sparse attention + output cast.
    D512 for V4/V4.1 supports SM80 and SM89. On SM89, native FP8 Mega
    prefill supports H64/H128, block32 or channel4096 FP8 output and up to
    2176 indices per row. BF16 Q is quantized after RoPE. KV must be raw E4M3
    with a 16-byte-aligned base and row stride.
    D576 for V3.2 and Kimi requires SM89, disabled Q norm and 16-byte-aligned Q and KV rows.
    FP8 Channel4096 output supports H8/H64/H128 and, with native FP8 compute,
    H24/H48/H96. Native FP8 compute accepts permuted BF16 or post-RoPE E4M3/uint8
    Q and flat E4M3/uint8 or BF16 KV.
    Direct BF16 output (num_per_channels=0) supports H6/H12/H24/H48/H64/H96 with
    native FP8 compute, post-RoPE E4M3/uint8 Q, flat E4M3/uint8 KV, and no sink.
    H6/H12 do not support FP8 Channel4096 output.
    D576 values use the first 512 KV channels. Output RoPE is applied for D512.
    Native D576 E4M3 compute supports 0 to 2176 indices per row, including partial tiles.
    With BF16 compute, H8 requires positive topk divisible by 64.
    For D576, H64 and H128 support any nonnegative topk when sm_scale is
    finite and positive. Both require a contiguous FP32 cos_sin_cache.
    H64 accepts any element offset. H128 requires 16-byte alignment.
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
        n_wv_group: 8 heads per WV group for quantized output. For D576 BF16
            output, pass 1 or h_q // 8 if h_q is divisible by 8.
        num_per_channels: 32/4096 select FP8; -32/-4096 select INT8 (SM80 only);
            0 selects BF16 with no scale. ±32 uses one packed UE8M0 scale per 32 values;
            ±4096 uses one FP32 scale per token and WV group.
        use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0: All True for ±32,
            all False for ±4096, and ignored for BF16.

    Args (Core Attn):
        q: [s_q, h_q, d_qk], permuted BF16 from the Q projection, or for native
            D576 compute, post-RoPE E4M3/uint8 in natural head order.
            Native D512 also accepts aligned, already rotated E4M3 [s_q,32,64,16]
            from Q_B, with unit Q scale, Q norm off, packed KV and Channel4096.
            Output RoPE still uses token_positions and cos_sin_cache.
        kv: [s_kv, 1, d_qk], BF16 for BF16 compute, E4M3 for native D512,
            or BF16/E4M3/uint8 for native D576.
        use_fp8_compute: enable native E4M3 QK and PV on SM89.
            Defaults to True for D576 E4M3/uint8 Q and False for BF16 Q.
            Pass True explicitly for D576 Kimi heads with BF16 Q.
        q_scale, kv_scale: scalar dequantization scales. BF16 inputs are divided
            by their scale before conversion. E4M3 inputs are already quantized.
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to < 0, or >= s_kv
        sm_scale: float, scaling factor for attention scores. Native D512
            requires a positive normal FP32 combined log2 scale
            (sm_scale * q_scale * kv_scale * log2(e)) below 1e30 / (512 * 448**2).
        d_v: value dimension, must be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied by exp(lse) / (exp(lse) + exp(attn_sink)).
            +-inf in attn_sink will be handled normally (i.e., -inf has no effect, +inf will make corresponding output all zeros). This has no effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k tokens specified by indices[i, :, :topk_length[i]], ignoring later k tokens (even if provided in indices). This parameter is mainly used for variable-length topk attention scenarios, such as using sparse attention to simulate causal attention.
            In extremely rare cases (topk_length provided, there is a valid topk index between topk_length[i] ~ s_kv, and that topk index points to a k token containing NaN), operator output will contain NaN, so please avoid this situation.

    Optional outputs for D512 with BF16 compute and FP8 output:
        out_data: contiguous, 16-byte-aligned FP8 [s_q, n_wv_group, 4096].
        out_scale: contiguous FP32 [s_q, n_wv_group, 1] or MN-major packed
            int32 [s_q, n_wv_group, 32]. Supply both buffers together.
            Token slices of larger buffers are supported. The returned output
            tensors alias the supplied slices and must be disjoint from inputs.

    Returns:
        - out: [s_q, h_q, d_v] in natural head order for D576 BF16 output,
          otherwise [s_q, n_wv_group, 8 * d_v] in WV layout.
        - out_sf: [s_q, n_wv_group, 32] packed int32 UE8M0 for block32, contiguous
          [s_q, n_wv_group, 1] float32 for per-token/WV-group scaling, or None for BF16.
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float
        If a q token does not attend to any k token, then max_logits is -inf, lse is +inf, out is all zeros.
    """
    native = _use_native_fp8(q, use_fp8_compute, q_scale, kv_scale)
    # Only the explicit 4-D interface accepts Q_B's post-RoPE E4M3 layout.
    if q.dim() == 4 and not (native and NATIVE_FP8_ROTATED_PREFILL):
        raise RuntimeError("Rotated Q prefill requires a matching native FP8 build and use_fp8_compute=True")
    if (out_data is None) != (out_scale is None):
        raise ValueError("out_data and out_scale must be provided together")
    if out_data is not None:
        if native or q.size(2) != 512 or num_per_channels not in (32, 4096):
            raise ValueError("caller-owned prefill outputs require D512 and FP8 output")
        if not PREFILL_OUTPUT_ABI:
            raise RuntimeError("Rebuild FlashMLA with caller-owned prefill output support")
        backend_prefill = _backend.fused_norm_rope_attn_rope_cast_fwd_out
        extra_args = (out_data, out_scale)
    elif native:
        if not NATIVE_FP8_PREFILL and q.dim() == 3 and q.size(2) == 512:
            raise RuntimeError("Native FP8 Mega prefill requires a matching FlashMLA extension")
        backend_prefill = _backend.fused_norm_rope_attn_rope_cast_fwd_fp8
        extra_args = (q_scale, kv_scale)
    else:
        backend_prefill = _backend.fused_norm_rope_attn_rope_cast_fwd
        extra_args = ()
    results = backend_prefill(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length,

        enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,

        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0,
        *extra_args,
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
    D576 requires SM89 and disabled Q norm. With native FP8 compute, FP8
    Channel4096 output supports H8/H24/H48/H64/H96, and direct BF16 output
    supports H6/H12/H24/H48/H64/H96. BF16 output requires post-RoPE E4M3/uint8
    Q, flat 576-byte E4M3/uint8 KV, and no sink. H6/H12 do not support FP8
    Channel4096 output. D576 H128 decode requires BF16 Q, 656-byte KV, and
    use_fp8_compute=False.

    Args (Norm):
        enable_q_norm: bool, whether to apply Q RMSNorm
        rms_norm_eps: float. EPS for RMSNorm

    Args (RoPE):
        token_positions: [s_q], int32
        is_rope_neox_style: must be False now
        rope_dim: int32, must be 64 now
        cos_sin_cache: [num_positions, rope_dim], float32

    Args (Cast):
        n_wv_group: 8 heads per WV group, except for D576 BF16 output, which
            accepts 1 or h_q // 8 if h_q is divisible by 8.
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
            V4.1 native verify also accepts post-RoPE E4M3 [s_q, 32, 64, 16],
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
            V3.2 also accepts post-RoPE E4M3 Q stored as torch.float8_e4m3fn
            or torch.uint8 bytes. Use the same [s_q, h_q, 576] head-major layout
            as flash_mla_sparse_quantized_decode_fwd. Each token is contiguous
            and may have aligned trailing padding. Store rotated_q / q_scale.
            Pass token_positions and cos_sin_cache as usual. The kernel skips
            Q permutation, RoPE and requantization for this input.
        k_cache: [num_blocks, page_block_size, 1, bytes_per_token]. D576 FP8
            Channel4096 output accepts 656-byte paged rows or, with native FP8
            compute, contiguous 576-byte E4M3/uint8 rows. D576 BF16 output accepts
            only the contiguous 576-byte layout. Without native FP8 compute,
            D576 accepts H8/H64/H128 with BF16 Q and 656-byte paged KV.
            V4 uses 584-byte rows and supports H8/H64 on SM89 with disabled Q norm
            and num_per_channels=4096. V4 also supports 128 heads with at most
            65535 query rows, power-of-two page sizes,
            index widths divisible by 64, sm_scale * log2(e) > 1e-3 and sm_scale <= 1.
            V4.1 uses 528-byte rows by default or 512-byte rows for native FP8 compute.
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
            V4 uses 584-byte native FP8 rows. V4.1 supports 528-byte 8-bit or 288-byte packed 4-bit
            rows by default, and 512-byte E4M3 rows for native FP8 compute.
            V3.2 uses only the main cache. Raw uint8 storage inherits the main cache's encoding.
            Pass extra_indices_in_kvcache with an extra cache.
            The extra cache has its own page size and page stride.
        extra_indices_in_kvcache: optional, [s_q, extra_topk], int32. Indices into the extra KV cache
        extra_topk_length: optional, [s_q], int32. Actual valid extra topk count of the request
        use_fp8_compute: enable native E4M3 QK and PV on SM89.
            Defaults to True for D576 E4M3/uint8 Q and False for BF16 Q.
            Pass True explicitly for D576 Kimi heads with BF16 Q.
            V3.2 supports up to 2176 indices per row and a single paged cache
            with E4M3 or uint8 storage. Each page must be 16-byte aligned and pages
            must not overlap. The 576-byte layout requires tightly packed pages.
            For V4.1, explicitly set True to use 512-byte raw E4M3 rows
            in both pools. Each index width is padded to a multiple of 64,
            up to 2176 entries combined. Output supports Block32 or Channel4096.
        sparse_rows: optional V4.1 H64 verify snapshot for Channel4096 output.
            Reuse only while the sparse selection and pool shapes are unchanged.
        q_scale, kv_scale: scalar dequantization scales for native FP8 compute.
            BF16 Q is divided by q_scale after RoPE before converting to E4M3.
            The 656-byte path applies KV block scales before dividing by kv_scale
            and converting to E4M3. The 576-byte path reads values already quantized
            at kv_scale. Scores restore both scales and PV restores
            kv_scale. V4.1 shares kv_scale across both pools.
            BF16 compute requires both arguments to be 1.0.

    Returns:
        - out: [s_q, h_q, d_v] in natural head order for D576 BF16 output,
          otherwise [s_q, n_wv_group, 8 * d_v] in WV layout.
          Contains the attention result before WV projection, with output RoPE applied for V4 and V4.1.
        - out_sf: [s_q, n_wv_group, 32] packed int32 UE8M0 for block32, or contiguous
          [s_q, n_wv_group, 1] float32 for per-token/WV-group scaling. None for BF16.
        - lse: [s_q, h_q], torch.float32.
    """
    native = _use_native_fp8(q, use_fp8_compute, q_scale, kv_scale)
    backend_decode = (_backend.fused_norm_rope_attn_rope_cast_decode_fp8
                      if native else _backend.fused_norm_rope_attn_rope_cast_decode)
    scale_args = (q_scale, kv_scale) if native else ()
    if sparse_rows is not None:
        if not native or (q.dim() == 3 and q.size(2) != 512) or num_per_channels != 4096:
            raise ValueError("Sparse row snapshots require V4.1 native FP8 channelwise decode")
        backend_decode = _backend.fused_norm_rope_attn_rope_cast_decode_fp8_rows
        scale_args += (sparse_rows.tensor,)
    result = backend_decode(
        q, k_cache, indices_in_kvcache, sm_scale, d_v,
        attn_sink, topk_length,
        extra_k_cache, extra_indices_in_kvcache, extra_topk_length,
        enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,
        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0,
        *scale_args,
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
