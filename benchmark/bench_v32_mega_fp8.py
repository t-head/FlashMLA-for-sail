"""Measure V3.2 Mega BF16 and FP8 decode with identical packed operands."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

import torch


# M890P2 reference peaks by QK/PV compute type. Both paths read the same
# packed cache and emit FP8, independent of the arithmetic used for attention.
PEAK_TFLOPS = {"bf16": 415.3, "fp8": 830.6}


def make_cache(pages, page_size, device, scale_mode="pow2"):
    # Match the V3.2 page pitch with one padding row after the visible rows.
    cache = torch.empty((pages, page_size + 1, 656), device=device, dtype=torch.uint8)
    cache = cache[:, :page_size]
    pages_per_chunk = max(1, 32768 // page_size)
    for start in range(0, pages, pages_per_chunk):
        packed = cache[start:start + pages_per_chunk]
        kv = torch.randn((*packed.shape[:2], 576), device=device, dtype=torch.bfloat16) * 0.3
        blocks = kv[..., :512].float().unflatten(-1, (4, 128))
        magnitude = (blocks.abs().amax(-1) / 448).clamp_min(1e-4)
        if scale_mode == "pow2":
            scale = torch.exp2(magnitude.log2().ceil())
        elif scale_mode == "exact":
            scale = magnitude
        elif scale_mode == "mixed":
            # Even blocks keep the power-of-two scale, odd blocks use the raw
            # amax ratio so one row carries both FP16- and FP32-path blocks.
            parity = torch.arange(magnitude.size(-1), device=device) % 2 == 0
            scale = torch.where(parity, torch.exp2(magnitude.log2().ceil()), magnitude)
        else:
            raise ValueError(f"unknown scale_mode: {scale_mode}")
        nope = (blocks / scale.unsqueeze(-1)).flatten(-2).to(torch.float8_e4m3fn)
        packed[..., :512].copy_(nope.view(torch.uint8))
        packed[..., 512:528].copy_(scale.view(torch.uint8))
        packed[..., 528:].copy_(kv[..., 512:].view(torch.uint8))
    return cache.unsqueeze(2).view(torch.float8_e4m3fn)


def make_rope(device):
    frequencies = torch.exp(-torch.arange(32, device=device, dtype=torch.float32) / 6)
    phase = torch.arange(131072, device=device, dtype=torch.float32)[:, None] * frequencies
    return torch.cat((phase.cos(), phase.sin()), -1)


def reference(q, args, take):
    """Evaluate selected query rows in CPU FP64 using the stored KV bytes."""
    q = q.index_select(0, take).cpu().double()
    angles = args["cos_sin_cache"].index_select(0, args["token_positions"][take].long()).cpu().double()
    cos, sin = angles.chunk(2, dim=-1)
    a, b = q[..., 512::2], q[..., 513::2]
    tail = torch.stack((a * cos[:, None] - b * sin[:, None],
                        a * sin[:, None] + b * cos[:, None]), dim=-1).flatten(-2)
    q[..., 512:] = tail.to(torch.bfloat16).double()

    cache = args["k_cache"].view(torch.uint8)
    pages, page_size = cache.shape[:2]
    ids = args["indices_in_kvcache"].index_select(0, take).long()
    valid = (ids >= 0) & (ids < pages * page_size)
    if args["topk_length"] is not None:
        lengths = args["topk_length"].index_select(0, take)
        valid &= torch.arange(ids.shape[-1], device=ids.device) < lengths[:, None]
    rows = ids.clamp(0, pages * page_size - 1)
    packed = cache[rows // page_size, rows % page_size, 0].cpu().contiguous()
    nope = packed[..., :512].view(torch.float8_e4m3fn).double().unflatten(-1, (4, 128))
    scales = packed[..., 512:528].view(torch.float32).double()
    values = (nope * scales.unsqueeze(-1)).flatten(-2)
    keys = torch.cat((values, packed[..., 528:].view(torch.bfloat16).double()), dim=-1)

    logits = torch.bmm(q, keys.transpose(1, 2)) * args["sm_scale"]
    logits.masked_fill_(~valid.cpu()[:, None, :], -torch.inf)
    lse = logits.logsumexp(-1)
    sink = args["attn_sink"]
    denom = lse if sink is None else torch.logaddexp(lse, sink.cpu().double())
    weights = (logits - denom.unsqueeze(-1)).exp().nan_to_num()
    return torch.bmm(weights, values), lse.masked_fill(lse.isneginf(), torch.inf)


def unpack_output(result, take, heads):
    packed, scales, lse = result
    if (packed.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32
            or scales.shape != (packed.size(0), heads // 8, 1)):
        raise RuntimeError("Expected V3.2 channel4096 output with FP32 scales")
    # Gather bytes to avoid depending on FP8 index_select support.
    packed = packed.view(torch.uint8).index_select(0, take).cpu().view(torch.float8_e4m3fn).double()
    values = packed * scales.index_select(0, take).cpu().double()
    out = values.reshape(take.numel(), heads // 8, 16, 8, 32).transpose(2, 3)
    return out.reshape(take.numel(), heads, 512), lse.index_select(0, take).cpu().double()


def accuracy(actual, expected):
    out, lse = actual
    ref_out, ref_lse = expected
    live = ref_lse.isfinite()
    if (not out.isfinite().all() or not lse[live].isfinite().all()
            or not lse[~live].isposinf().all() or (out[~live] != 0).any()):
        raise RuntimeError("Invalid attention output or LSE on sampled rows")
    diff = out - ref_out
    lse_diff = (lse[live] - ref_lse[live]).abs()
    return {
        "out_relative_l2": float(diff.norm() / ref_out.norm().clamp_min(1e-12)),
        "out_max_abs": float(diff.abs().max()),
        "lse_max_abs": float(lse_diff.max()) if lse_diff.numel() else 0.0,
        "empty_rows": int((~live).all(dim=-1).sum()),
    }


def capture(decode, args, native, warmup, calls):
    for _ in range(warmup):
        decode(**args, use_fp8_compute=native)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            result = decode(**args, use_fp8_compute=native)
    return graph, result


def time_graphs(graphs, trials, replays, calls):
    samples = {name: [] for name in graphs}
    enqueue_times = {name: [] for name in graphs}
    for trial in range(trials):
        order = ("bf16", "fp8") if trial % 2 == 0 else ("fp8", "bf16")
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            host_start = time.perf_counter()
            for _ in range(replays):
                graphs[name].replay()
            enqueue_times[name].append((time.perf_counter() - host_start) * 1e6 / (replays * calls))
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / (replays * calls))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return dict(latency_us=samples, enqueue_us_per_call=enqueue_times, median_us=medians,
                speedup=medians["bf16"] / medians["fp8"])


def benchmark_case(decode, opts, cache, angles, heads, tokens, width):
    device = cache.device
    q = torch.randn(tokens, heads, 576, device=device, dtype=torch.bfloat16) * 0.3
    q_projected = q.reshape(tokens, heads, 36, 16).transpose(1, 2).contiguous().reshape_as(q)
    ids = torch.randint(cache.size(0) * cache.size(1), (tokens, width), device=device, dtype=torch.int32)
    lengths = (torch.randint(max(1, width // 2), width + 1, (tokens,), device=device, dtype=torch.int32)
               if opts.ragged else None)
    positions = torch.randint(angles.size(0), (tokens,), device=device, dtype=torch.int32)
    sink = None if opts.no_sink else torch.randn(heads, device=device, dtype=torch.float32)
    args = dict(
        enable_q_norm=False, rms_norm_eps=1e-6, token_positions=positions, is_rope_neox_style=False,
        rope_dim=64, cos_sin_cache=angles, n_wv_group=heads // 8, num_per_channels=4096,
        use_tma_aligned_col_major_sf=False, round_sf=False, use_packed_ue8m0=False,
        q=q_projected, k_cache=cache, indices_in_kvcache=ids, sm_scale=1 / math.sqrt(576),
        attn_sink=sink, topk_length=lengths,
    )
    take = torch.tensor(sorted({0, tokens // 3, 2 * tokens // 3, tokens - 1}), device=device)
    graphs, outputs = {}, {}
    for name, native in (("bf16", False), ("fp8", True)):
        graphs[name], outputs[name] = capture(decode, args, native, opts.warmup, opts.graph_calls)

    def sampled_accuracy():
        expected = reference(q, args, take)
        actual, matches_eager = {}, {}
        for name, graph in graphs.items():
            graph.replay()
            actual[name] = unpack_output(outputs[name], take, heads)
            eager = decode(**args, use_fp8_compute=name == "fp8")
            matches_eager[name] = all(
                torch.equal(captured.view(torch.uint8), fresh.view(torch.uint8))
                for captured, fresh in zip(outputs[name], eager)
            )
        return {**{name: accuracy(output, expected) for name, output in actual.items()},
                "fp8_vs_bf16": accuracy(actual["fp8"], actual["bf16"]),
                "graph_bitwise_matches_eager": matches_eager}

    initial = sampled_accuracy()
    for graph in graphs.values():
        for _ in range(opts.warmup):
            graph.replay()
    torch.cuda.synchronize()
    timing = time_graphs(graphs, opts.trials, opts.replays, opts.graph_calls)

    # Count useful QK and PV work in the timed inputs, before the replay
    # mutation. All generated indices are in range at this point.
    valid_keys = tokens * width if lengths is None else int(lengths.long().sum())
    flops = 2 * heads * valid_keys * (576 + 512)
    tflops = {name: flops / (us * 1e6) for name, us in timing["median_us"].items()}
    tfu = {name: 100 * rate / PEAK_TFLOPS[name] for name, rate in tflops.items()}

    q[-1].neg_()
    q_projected[-1].neg_()
    positions.add_(1).remainder_(angles.size(0))
    ids[0].fill_(-1)
    if tokens > 1:
        ids[-1].add_(cache.size(1)).remainder_(cache.size(0) * cache.size(1))
    if lengths is not None:
        lengths.copy_(lengths.roll(1))
        lengths[0] = 0
    return dict(heads=heads, tokens=tokens, topk=width, sample_rows=take.tolist(), **timing,
                valid_keys=valid_keys, tflops=tflops, tfu_pct=tfu,
                fp8_minus_bf16_pp=tfu["fp8"] - tfu["bf16"],
                accuracy=initial, replay_accuracy=sampled_accuracy())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heads", type=int, choices=(8, 64), nargs="+", default=[64])
    parser.add_argument("--tokens", type=int, nargs="+", default=[16, 128, 1024])
    parser.add_argument("--topk", type=int, nargs="+", default=[640, 2048])
    parser.add_argument("--kv-rows", type=int, default=131072)
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--scale-mode", choices=("pow2", "exact", "mixed"), default="pow2",
                        help="KV block-scale layout: pow2, exact amax ratio, or per-block mixed")
    parser.add_argument("--ragged", action="store_true", help="Supply and update per-token top-k lengths")
    parser.add_argument("--no-sink", action="store_true", help="Run both modes without attention sinks")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--graph-calls", type=int, default=8)
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--seed", type=int, default=733427905)
    opts = parser.parse_args()
    if min(*opts.tokens, *opts.topk, opts.kv_rows, opts.page_size, opts.warmup,
           opts.trials, opts.graph_calls, opts.replays) <= 0 or max(opts.topk) > 2176:
        parser.error("Counts must be positive and top-k must be at most 2176")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(opts.device) != (8, 9):
        parser.error("V3.2 native FP8 Mega requires an M890P/SM89 device")

    import flash_mla_cuda
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    torch.cuda.set_device(opts.device)
    device = torch.device("cuda", opts.device)
    torch.manual_seed(opts.seed)
    torch.set_num_threads(1)
    pages = (opts.kv_rows + opts.page_size - 1) // opts.page_size
    cache = make_cache(pages, opts.page_size, device, opts.scale_mode)
    angles = make_rope(device)

    root = Path(__file__).resolve().parents[1]
    revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or None
    payload = dict(
        device=str(torch.cuda.get_device_properties(device)), torch=torch.__version__, revision=revision,
        binary_sha256=hashlib.sha256(Path(flash_mla_cuda.__file__).read_bytes()).hexdigest(),
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        timing="Median device event time per decode across alternating BF16/FP8 graph replays",
        peak_tflops=PEAK_TFLOPS, useful_flops="2 * heads * valid_keys * (576 + 512)",
        reference="CPU FP64 on sample_rows, before KV requantization and after BF16 Q RoPE",
        kv_rows=pages * opts.page_size, page_size=opts.page_size, cache_stride=cache.stride(),
        scale_mode=opts.scale_mode,
        ragged=opts.ragged, attention_sink=not opts.no_sink, graph_calls=opts.graph_calls,
        replays=opts.replays, trials=opts.trials,
        warmup=opts.warmup, seed=opts.seed, results=[],
    )
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    for heads, tokens, width in itertools.product(opts.heads, opts.tokens, opts.topk):
        case = benchmark_case(decode, opts, cache, angles, heads, tokens, width)
        payload["results"].append(case)
        opts.out.write_text(json.dumps(payload, indent=2) + "\n")
        for phase in ("accuracy", "replay_accuracy"):
            for name, matched in case[phase]["graph_bitwise_matches_eager"].items():
                if not matched:
                    raise RuntimeError(f"{name} graph/eager mismatch at H{heads} Q{tokens} K{width} ({phase})")
        latency = case["median_us"]
        tfu = case["tfu_pct"]
        print(f"H{heads:2d} Q{tokens:5d} K{width:4d}  BF16 {latency['bf16']:8.2f} us ({tfu['bf16']:.2f}%)  "
              f"FP8 {latency['fp8']:8.2f} us ({tfu['fp8']:.2f}%)  {case['speedup']:.2f}x  "
              f"TFU gap {case['fp8_minus_bf16_pp']:+.2f} pp  "
              f"FP8 relative L2 {case['accuracy']['fp8']['out_relative_l2']:.2%}", flush=True)


if __name__ == "__main__":
    main()
