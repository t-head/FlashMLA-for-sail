# FlashMLA 2.1.0 for PPU CHANGELOG

## [2.1.0+v1.2.0] - 2026-12

- Added fused sparse prefill and decode support for DeepSeek V3.2, V4 and V4.1.
- Added INT8/INT4 KV cache support and extended fused attention output formats.
- Extended native FP8 attention support for V3.2, V4.1 Mega DSA and Kimi models.
- Improved sparse prefill and decode performance across M890/M890P and 810E.
- Added single-architecture wheel builds and PPU SDK 2.3 compatibility.

## [2.1.0+v1.0.0] - 2026-11

- Added FP8/FP4 sparse decode support for DeepSeek V4.1 models.
- Added native FP8 sparse prefill and decode support.
- Improved sparse prefill and decode performance in some scenarios.

## [2.1.0] - 2026-08

Align with upstream FlashMLA API. Removed `compat.h` and the following C++ entry points: `fwd_kvcache_mla`, `get_mla_metadata`. Python `flash_mla_with_kvcache()` now dispatches directly to the already-existing `dense_decode_fwd` / `sparse_decode_fwd` C++ functions; metadata generation moved from Python into the C++ kernels.

## [2.0.0] - 2026-06

This release adds DeepSeek V4 support for PPU hardware with major API refactoring for metadata initialization and performance optimizations for sparse attention.

### Interface Changes

#### `flash_mla_interface.py`

**`get_mla_metadata()` - Simplified to Stub**

- Now returns a `FlashMLASchedMeta` placeholder instead of computing metadata immediately
- Actual metadata generated lazily on first `flash_mla_with_kvcache()` call
- Accepts `*args, **kwargs` for backward compatibility

**`flash_mla_with_kvcache()` - Enhanced API**

*New Parameters:*
- `attn_sink`: Attention sink scaling for DeepSeek V4
- `extra_k_cache` / `extra_indices_in_kvcache`: Extra KV cache for MODEL1 support
- `topk_length` / `extra_topk_length`: Per-query variable topk for efficiency
- `out`: Pre-allocated output buffer

*Changes:*
- `block_table` and `cache_seqlens` now optional (for sparse attention)
- `tile_scheduler_metadata` type changed to `FlashMLASchedMeta`
- `num_splits` must be `None`

**`flash_mla_sparse_fwd()` - New Features**

- Added `attn_sink`, `topk_length`, and `out` parameters
- Head dimension `d_v` fixed at 512

### Performance Optimizations

- New tile sizes: kBlockM=16&32 for head dims 8, 16, 32
- Memory dependency reduction for scale operations
- Eliminated DSA decode stack overhead
- Optimized FP8 to BF16 conversion
