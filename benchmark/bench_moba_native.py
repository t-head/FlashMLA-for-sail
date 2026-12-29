"""Measure H32 D256 attention with precomputed synthetic block IDs on M890P."""

import argparse
import statistics

import torch

from flash_mla.moba_native import MobaAttention, MobaPagePool, write_fp8_kv_cache


def make_ids(positions):
    # A random start and a coprime step give a permutation of each row's
    # history. Generate chunks so the 1M prefill case needs no dense logits.
    count = (positions // 4).clamp_min(1)
    start = torch.randint(1 << 30, count.shape, device=count.device) % count
    step = torch.randint(1 << 30, count.shape, device=count.device) % count
    step = torch.where(torch.gcd(step, count) == 1, step, 1)
    ids = torch.empty((len(positions), 511), dtype=torch.int32, device=count.device)
    col = torch.arange(511, device=count.device)
    for i in range(0, len(positions), 4096):
        s = slice(i, i + 4096)
        block = (start[s, None] + col * step[s, None]) % count[s, None]
        ids[s] = torch.where(col < positions[s, None] // 4, block, -1)
    return ids


def reference(q, kv, table, ids, pos):
    stop = int(pos)
    blocks = ids[: min(stop // 4, 511)].long()
    ix = (blocks[:, None] * 4 + torch.arange(4, device=q.device)).flatten()
    ix = torch.cat((ix, torch.arange(stop // 4 * 4, stop + 1, device=q.device)))
    values = kv[table[ix // 64].long(), ix % 64].view(torch.float8_e4m3fn).float().cpu()
    return ((q.float().cpu() @ values.T) / 16).softmax(-1) @ values


def measure(call, repeats):
    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        call()
    for _ in range(3):
        graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    for i, event in enumerate(events):
        if i:
            graph.replay()
        event.record()
    events[-1].synchronize()
    return statistics.median(a.elapsed_time(b) * 1000 for a, b in zip(events, events[1:]))


def run(args):
    torch.manual_seed(args.seed)
    length = args.context_k * 1024
    pages = length // 64
    group = min(args.group_pages, pages)
    batch = args.batch
    nq = length if args.prefill else args.queries
    rows = batch * nq
    if not (1 <= nq <= length and 0 < rows <= 1 << 20 and group > 0 and pages % group == 0):
        raise ValueError("check query count, context length and page group size")
    num = batch * pages
    order = torch.randperm(num // group).tolist()
    pool = MobaPagePool(num, group, group_order=order)
    for i in range(batch):
        pool.reserve(i, length)
    table = pool.page_table(range(batch), device="cuda")
    storage = torch.empty((num, 18944), dtype=torch.uint8, device="cuda")
    kv = storage[:, :16384].view(num, 64, 256)
    slots = torch.arange(length, device="cuda")
    for i in range(batch):
        keys = torch.randn((length, 256), device="cuda", dtype=torch.bfloat16)
        write_fp8_kv_cache(keys, kv, slots, pages=table[i])
    pos = torch.arange(length - nq, length, device="cuda", dtype=torch.int32).repeat(batch)
    ids = make_ids(pos)
    q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
    samples = sorted({0, rows // 2, rows - 1})
    ref = torch.stack([reference(q[i], kv, table[i // nq], ids[i], pos[i]) for i in samples])
    print("context batch queries group_pages compact_requested us sampled_rel_l2")
    for compact in (False, True):
        op = MobaAttention(rows, "cuda", compact_pv=compact)

        def call():
            return op(q, kv, table, ids, pos, group_pages=group)

        us = measure(call, args.repeats)
        y = op.out[samples].float().cpu()
        error = (y - ref).norm() / ref.norm().clamp_min(1e-12)
        if not torch.isfinite(error):
            raise RuntimeError("non-finite result")
        print(length, batch, nq, group, compact, f"{us:.3f} {error:.6f}")
        del op


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-k", type=int, default=128)
    parser.add_argument("--group-pages", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--queries", type=int, default=1)
    parser.add_argument("--prefill", action="store_true")
    parser.add_argument("--seed", type=int, default=7303)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(args)
