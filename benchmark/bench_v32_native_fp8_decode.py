"""Benchmark V3.2 D576 native E4M3 sparse decode through the non-fused API.

Single-pool E4M3 KV [rows,1,576], Q [tokens,heads,576] as E4M3 or BF16, and
indices [tokens,1,topk] int32 feed flash_mla_sparse_quantized_decode_fwd. The
result is BF16 [tokens,heads,512] plus a base-2 LSE that is -inf on empty rows.
The JSON layout mirrors bench_v32_mega_fp8.py but times one native FP8
computation instead of a BF16/FP8 pair, so there is no packed output or pair
speedup here.
"""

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


PEAK_TFLOPS = 830.6  # M890P FP8 dense peak, shared with the fused benchmark.
DIM = 576
VALUE = 512


def make_kv(rows, device, chunk=32768):
    # Match the V3.2 cache: one E4M3 row per slot, without the packed
    # scale/rope pitch the fused kernel reads. Quantize BF16*0.3 in chunks.
    kv = torch.empty((rows, 1, DIM), device=device, dtype=torch.float8_e4m3fn)
    for start in range(0, rows, chunk):
        block = torch.randn((min(chunk, rows - start), 1, DIM), device=device,
                            dtype=torch.bfloat16) * 0.3
        kv[start:start + block.size(0)].copy_(block)
    return kv


def make_q(tokens, heads, bf16, device):
    q = torch.randn(tokens, heads, DIM, device=device, dtype=torch.bfloat16) * 0.3
    return q if bf16 else q.to(torch.float8_e4m3fn)


def sampled_cpu(tensor, take):
    """Gather sampled rows to CPU and saturate BF16 to its on-chip E4M3 form."""
    value = tensor.index_select(0, take)
    if value.dtype == torch.bfloat16:
        value = value.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    return value.view(torch.uint8).cpu().view(torch.float8_e4m3fn).double()


def reference(q, kv, indices, lengths, sink, sm_scale, take):
    """Evaluate sampled query rows in CPU FP64 from the stored E4M3 bytes."""
    rows, width = kv.size(0), indices.size(-1)
    qd = sampled_cpu(q, take)
    ids = indices.index_select(0, take).reshape(len(take), width)
    valid = (ids >= 0) & (ids < rows)
    if lengths is not None:
        valid &= torch.arange(width, device=ids.device) < lengths.index_select(0, take)[:, None]
    keys = kv.view(torch.uint8)[ids.long().clamp(0, rows - 1), 0].cpu()
    keys = keys.view(torch.float8_e4m3fn).double()

    scores = torch.bmm(qd, keys.transpose(1, 2)) * sm_scale
    scores.masked_fill_(~valid.cpu()[:, None, :], -math.inf)
    lse = torch.logsumexp(scores, -1)
    denom = lse if sink is None else torch.logaddexp(lse, sink.cpu().double())
    weights = (scores - denom.unsqueeze(-1)).exp().nan_to_num()
    return torch.bmm(weights, keys[..., :VALUE]), lse / math.log(2)


def accuracy(actual, expected):
    out, lse = actual
    ref_out, ref_lse = expected
    live = ref_lse.isfinite()
    if (not out.isfinite().all() or not lse[live].isfinite().all()
            or not lse[~live].isneginf().all() or (out[~live] != 0).any()):
        raise RuntimeError("Invalid attention output or LSE on sampled rows")
    diff = out - ref_out
    lse_diff = (lse[live] - ref_lse[live]).abs()
    return {
        "out_relative_l2": float(diff.norm() / ref_out.norm().clamp_min(1e-12)),
        "out_max_abs": float(diff.abs().max()),
        "lse_max_abs": float(lse_diff.max()) if lse_diff.numel() else 0.0,
        "empty_rows": int((~live).all(dim=-1).sum()),
    }


def capture(decode, args, warmup, calls):
    for _ in range(warmup):
        decode(**args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            result = decode(**args)
    return graph, result


def time_graph(graph, trials, replays, calls):
    samples, enqueue = [], []
    for _ in range(trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        host = time.perf_counter()
        for _ in range(replays):
            graph.replay()
        enqueue.append((time.perf_counter() - host) * 1e6 / (replays * calls))
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (replays * calls))
    return dict(latency_us=samples, enqueue_us_per_call=enqueue,
                median_us=statistics.median(samples))


def benchmark_case(decode, opts, kv, heads, tokens, width):
    device = kv.device
    q = make_q(tokens, heads, opts.q_bf16, device)
    ids = torch.randint(kv.size(0), (tokens, 1, width), device=device, dtype=torch.int32)
    lengths = (torch.randint(max(1, width // 2), width + 1, (tokens,), device=device,
                             dtype=torch.int32) if opts.ragged else None)
    sink = None if opts.no_sink else torch.randn(heads, device=device, dtype=torch.float32)
    args = dict(q=q, kv=kv, indices=ids, sm_scale=1 / math.sqrt(DIM),
                attn_sink=sink, topk_length=lengths)
    take = torch.tensor(sorted({0, tokens // 3, 2 * tokens // 3, tokens - 1}), device=device)

    graph, result = capture(decode, args, opts.warmup, opts.graph_calls)

    def sample():
        graph.replay()
        torch.cuda.synchronize()
        actual = tuple(tensor.index_select(0, take).cpu().double() for tensor in result)
        eager = decode(**args)
        matched = all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                      for a, b in zip(result, eager))
        return {**accuracy(actual, reference(q, kv, ids, lengths, sink, args["sm_scale"], take)),
                "graph_bitwise_matches_eager": matched}

    initial = sample()
    for _ in range(opts.warmup):
        graph.replay()
    torch.cuda.synchronize()
    timing = time_graph(graph, opts.trials, opts.replays, opts.graph_calls)

    # Count useful QK and PV work before mutating the replays below.
    valid_keys = tokens * width if lengths is None else int(lengths.long().sum())
    flops = 2 * heads * valid_keys * (DIM + VALUE)
    tflops = flops / (timing["median_us"] * 1e6)

    # Refresh Q, indices and per-token lengths, then re-verify graph versus eager
    # and versus the FP64 oracle on the mutated operands.
    q.copy_((torch.randn_like(q.float()) * 0.4).to(q.dtype))
    ids[0].fill_(-1)
    if tokens > 1:
        ids[-1].copy_((ids[-1] + 17) % kv.size(0))
    if lengths is not None:
        lengths.copy_(lengths.roll(1))
        lengths[0] = 0
    replay = sample()
    return dict(heads=heads, tokens=tokens, topk=width, sample_rows=take.tolist(),
                **timing, valid_keys=valid_keys, tflops=tflops,
                tfu_pct=100 * tflops / PEAK_TFLOPS, accuracy=initial, replay_accuracy=replay)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heads", type=int, choices=(8, 64), nargs="+", default=[64])
    parser.add_argument("--tokens", type=int, nargs="+", default=[16, 128, 1024])
    parser.add_argument("--topk", type=int, nargs="+", default=[640, 2048])
    parser.add_argument("--kv-rows", type=int, default=131072)
    parser.add_argument("--q-bf16", action="store_true", help="Feed BF16 Q; the kernel quantizes it on chip")
    parser.add_argument("--ragged", action="store_true", help="Supply and update per-token top-k lengths")
    parser.add_argument("--no-sink", action="store_true", help="Run without attention sinks")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--graph-calls", type=int, default=8)
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--seed", type=int, default=733427905)
    opts = parser.parse_args()
    if min(*opts.tokens, *opts.topk, opts.kv_rows, opts.warmup,
           opts.trials, opts.graph_calls, opts.replays) <= 0 or max(opts.topk) > 2048:
        parser.error("Counts must be positive and top-k must be at most 2048")
    if any(width % 64 for width in opts.topk):
        parser.error("top-k must be a multiple of 64 for the native decode API")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(opts.device) != (8, 9):
        parser.error("V3.2 native FP8 decode requires an M890P/SM89 device")

    import flash_mla_cuda
    from flash_mla import flash_mla_sparse_quantized_decode_fwd as decode

    torch.cuda.set_device(opts.device)
    device = torch.device("cuda", opts.device)
    torch.manual_seed(opts.seed)
    torch.set_num_threads(1)
    kv = make_kv(opts.kv_rows, device)

    root = Path(__file__).resolve().parents[1]
    revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or None
    payload = dict(
        device=str(torch.cuda.get_device_properties(device)), torch=torch.__version__,
        revision=revision, binary=flash_mla_cuda.__file__,
        binary_sha256=hashlib.sha256(Path(flash_mla_cuda.__file__).read_bytes()).hexdigest(),
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        timing="Median device event time per native FP8 decode across graph replays",
        peak_tflops=PEAK_TFLOPS, useful_flops="2 * heads * valid_keys * (576 + 512)",
        reference="CPU FP64 on sample_rows; BF16 Q is quantized to E4M3 before the reference",
        kv_rows=opts.kv_rows, q_dtype="bf16" if opts.q_bf16 else "e4m3",
        ragged=opts.ragged, attention_sink=not opts.no_sink, graph_calls=opts.graph_calls,
        replays=opts.replays, trials=opts.trials, warmup=opts.warmup,
        seed=opts.seed, results=[],
    )
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    for heads, tokens, width in itertools.product(opts.heads, opts.tokens, opts.topk):
        case = benchmark_case(decode, opts, kv, heads, tokens, width)
        payload["results"].append(case)
        opts.out.write_text(json.dumps(payload, indent=2) + "\n")
        for phase in ("accuracy", "replay_accuracy"):
            if not case[phase]["graph_bitwise_matches_eager"]:
                raise RuntimeError(f"graph/eager mismatch at H{heads} Q{tokens} K{width} ({phase})")
        print(f"H{heads:2d} Q{tokens:5d} K{width:4d}  {case['median_us']:8.2f} us  "
              f"({case['tfu_pct']:.2f}%)  L2 {case['accuracy']['out_relative_l2']:.2%}  "
              f"LSE {case['accuracy']['lse_max_abs']:.3e}", flush=True)


if __name__ == "__main__":
    main()
