"""CPU-only validation of explicit sparse-decode KV encodings."""


def normalize_sparse_decode_config(config, *, use_ppu, capability):
    """Preserve legacy cases; validate explicit KV encodings before allocation.

    ``dtype`` describes computation. ``is_fp8`` is the legacy scheduler flag
    for both FP8 and packed INT8; the cache tensor dtype selects the reader.
    """
    result = dict(config)
    if "kv_dtype" not in result:
        return result
    encoding = result["kv_dtype"]
    if result.get("sparse") != "decode":
        raise ValueError("kv_dtype is supported only for sparse:decode")
    if encoding not in ("bf16", "fp8", "int8"):
        raise ValueError("kv_dtype must be bf16, fp8 or int8")
    if result.get("dtype") != "bf16":
        raise ValueError("Explicit kv_dtype requires dtype:bf16 computation")
    flag = int(encoding != "bf16")
    if "is_fp8" in result and result["is_fp8"] != flag:
        raise ValueError(f"is_fp8 conflicts with kv_dtype:{encoding}; expected {flag}")
    if encoding == "bf16" and not use_ppu:
        raise ValueError("Explicit BF16 sparse decode requires a PPU device")
    if encoding == "int8":
        if not use_ppu or tuple(capability or ()) != (8, 0):
            raise ValueError("kv_dtype:int8 requires an SM80 PPU device")
        required = {"head_dim": 576, "head_dim_v": 512, "num_heads_kv": 1,
                    "block_size": 64, "topk": 2048}
        for key, expected in required.items():
            if result.get(key, 64 if key == "block_size" else None) != expected:
                raise ValueError(f"kv_dtype:int8 requires {key}:{expected}")
        if result.get("num_heads") not in (64, 128):
            raise ValueError("kv_dtype:int8 requires num_heads:64 or 128")
        for key in ("batch_size", "seqlen_q"):
            value = result.get(key)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"kv_dtype:int8 requires positive {key}")
        if result.get("causal", 0):
            raise ValueError("kv_dtype:int8 requires causal:0 sparse decode")
        if result.get("extra_topk") not in (None, 0):
            raise ValueError("kv_dtype:int8 currently supports only the primary cache")
        if result.get("extra_topk_len") is not None:
            raise ValueError("kv_dtype:int8 requires no extra_topk_len")
    result["is_fp8"] = flag
    return result
