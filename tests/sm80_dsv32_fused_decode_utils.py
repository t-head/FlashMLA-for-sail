"""Independent D1 input, RoPE and layout construction for SM80 INT8 and FP8 KV."""
from dataclasses import dataclass
import torch
import quant
from sm80_int8_sparse_decode_utils import pack_int8_kv, unpack_int8_kv, invoke_decode, reference_decode


@dataclass
class D1Case:
    q: torch.Tensor
    q_physical: torch.Tensor
    packed: torch.Tensor
    kv: torch.Tensor
    indices: torch.Tensor
    positions: torch.Tensor
    rope: torch.Tensor
    lengths: object
    rotated: torch.Tensor
    scale: float
    original: torch.Tensor = None


def apply_rope(q, positions, rope):
    out = q.clone()
    x = q[..., 512:].float().reshape(q.size(0), q.size(1), 32, 2)
    cs = rope[positions.long()]
    c, s = cs[:, None, :32], cs[:, None, 32:]
    out[..., 512:] = torch.stack((x[..., 0] * c - x[..., 1] * s,
                                 x[..., 1] * c + x[..., 0] * s), -1).flatten(-2).bfloat16()
    return out


def q_to_physical(q):
    t, h, d = q.shape
    return q.reshape(t, h, d // 16, 16).transpose(1, 2).contiguous().view(t, h, d)


def out_to_wv(out):
    t, h, d = out.shape
    return out.reshape(t, h // 8, 8, d // 32, 32).transpose(2, 3).contiguous().view(t, h // 8, 4096)


def wv_to_out(out):
    t, g, _ = out.shape
    return out.view(t, g, 16, 8, 32).transpose(2, 3).reshape(t, g * 8, 512)


def make_case(t=1, h=64, k=2048, prefix=4000, page=64, constant=False,
              dynamic=False, padding=False, device='cuda', kv_dtype=torch.int8,
              padding_rows=None):
    torch.manual_seed(20261214 + t + h + k)
    pages = (prefix + page - 1) // page
    q = torch.randn(t, h, 576, device=device, dtype=torch.bfloat16)
    kv = torch.randn(pages, page, 1, 576, device=device, dtype=torch.bfloat16)
    if constant:
        v = torch.linspace(-1, 1, 512, device=device).bfloat16()
        kv[..., :512] = v
    layout = quant.FP8KVCacheLayout.V32_FP8Sparse
    if kv_dtype == torch.float8_e4m3fn:
        packed = quant.quantize_k_cache(kv, layout).contiguous()
    elif kv_dtype == torch.int8:
        packed = pack_int8_kv(kv)
    else:
        raise ValueError(f'Unsupported D1 KV dtype: {kv_dtype}')
    original = kv
    pad = (8 if padding else 0) if padding_rows is None else padding_rows
    if pad:
        padded = torch.empty(pages, page + pad, 1, 656, device=device, dtype=kv_dtype)
        padded[:, :page] = packed
        packed = padded[:, :page]
    kv = unpack_int8_kv(packed) if kv_dtype == torch.int8 else quant.dequantize_k_cache(packed, layout)
    indices = torch.stack([torch.randperm(prefix, device=device)[:k] for _ in range(t)]).int()
    lengths = None
    if dynamic:
        lengths = torch.tensor(([0, 1, 63, 64, 65, k] * ((t + 5) // 6))[:t], device=device, dtype=torch.int32)
        indices[:, 7::31] = -1
    positions = (torch.arange(t, device=device, dtype=torch.int32) * 3 + 7) % 128
    angle = torch.arange(128, device=device)[:, None] * torch.linspace(.011, .17, 32, device=device)[None, :]
    rope = torch.cat((angle.cos(), angle.sin()), -1).contiguous()
    scale = 576 ** -.5
    return D1Case(q, q_to_physical(q), packed, kv, indices, positions, rope, lengths,
                  apply_rope(q, positions, rope), scale, original)


def fused(case, num_per_channels=0, sink=None):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode
    return decode(False, 1e-6, case.positions, False, 64, case.rope,
                  case.q.size(1) // 8, num_per_channels, False, False, False, case.q_physical,
                  case.packed, case.indices, case.scale, attn_sink=sink, topk_length=case.lengths)


def ordinary(case, metadata, rotated=None):
    import flash_mla
    q = case.rotated if rotated is None else rotated
    return invoke_decode(flash_mla, q[:, None], case.packed, case.indices[:, None],
                         metadata, topk_length=case.lengths)


def oracle(case, sink=None, original=False):
    outputs, lses = [], []
    for i in range(case.q.size(0)):
        lengths = None if case.lengths is None else case.lengths[i:i + 1]
        out, lse = reference_decode(case.rotated[i:i + 1, None], case.original if original else case.kv,
                                    case.indices[i:i + 1, None], lengths)
        outputs.append(out[0, 0])
        lses.append(lse[0, :, 0])
    out, lse = torch.stack(outputs), torch.stack(lses)
    if sink is not None:
        out = out * torch.sigmoid(lse - sink)[..., None]
    return out, lse


def quantize_reference(out, num_per_channels):
    """Quantize independent FP32 attention in WV order, once after the sink."""
    wv = out_to_wv(out.float())
    limit = 127 if num_per_channels < 0 else 448
    sf = wv.abs().amax(-1, keepdim=True).clamp_min(1e-4) / limit
    normalized = (wv / sf).clamp(-limit, limit)
    encoded = (normalized.round().to(torch.int8) if num_per_channels < 0
               else normalized.to(torch.float8_e4m3fn))
    return encoded, sf


def set_single_value_case(case, values):
    """Use identical exactly representable V and zero Q for deterministic outputs."""
    case.q.zero_()
    case.q_physical.zero_()
    case.rotated.zero_()
    case.indices.fill_(-1)
    case.indices[:, 0] = 0
    case.lengths = None
    row = case.packed[0, 0, 0].view(torch.uint8)
    row[:512] = values.to(case.packed.dtype).view(torch.uint8)
    row[512:528].view(torch.float32).fill_(1)
    row[528:].zero_()
    case.kv[0, 0, 0, :512] = values.bfloat16()
    case.kv[0, 0, 0, 512:] = 0
    return case
