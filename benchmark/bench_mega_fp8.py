"""Compare complete BF16/FP8 Mega decode on identical scalar-scaled KV."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

import torch
import flash_mla_cuda
from flash_mla.fused_norm_rope_attn_rope_cast import decode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from test_mega_fp8 import check, permute_q, reference


def cache(rows, page):
    raw = torch.empty(rows, 512, device='cuda', dtype=torch.float8_e4m3fn)
    out = torch.empty(rows, 528, device='cuda', dtype=torch.uint8)
    for begin in range(0, rows, 32768):
        end = min(rows, begin + 32768)
        values = torch.randn(end - begin, 512, device='cuda', dtype=torch.bfloat16) * 0.3
        raw[begin:end].copy_(values)
    out[:, :512].copy_(raw.view(torch.uint8))
    out[:, 512:].fill_(127)
    return {'native': raw.reshape(-1, page, 1, 512), 'bf16': out.reshape(-1, page, 1, 528)}


def sample_oracle(q, args, take):
    q = q.index_select(0, take)
    pools = []
    for name, index in [('k_cache', 'indices_in_kvcache'), ('extra_k_cache', 'extra_indices_in_kvcache')]:
        ids = args[index].index_select(0, take).long()
        data = args[name].reshape(-1, 512).view(torch.uint8).index_select(0, ids.flatten()).view(torch.float8_e4m3fn)
        pools.append((data.reshape(-1, 1, 1, 512), torch.arange(ids.numel(), device='cuda', dtype=torch.int32).reshape_as(ids)))
    return reference(q, *pools[0], args['topk_length'].index_select(0, take),
                     *pools[1], None, args['token_positions'].index_select(0, take),
                     args['cos_sin_cache'], args['enable_q_norm'], args['attn_sink'])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--context', type=int, default=131072)
    parser.add_argument('--compression', type=int, default=2)
    parser.add_argument('--queries', type=int, nargs='+', default=[4, 7, 10])
    parser.add_argument('--trials', type=int, default=6)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--q-norm', action='store_true', help='Enable Q RMSNorm (disabled in V4.1)')
    opts = parser.parse_args()
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(733427905)
    torch.set_num_threads(1)
    b, h, window, sparse = opts.batch, 64, 256, 512
    main_cache = cache(b * window, 256)
    per_request = opts.context // opts.compression
    extra_cache = cache(b * per_request, 64)
    angles = torch.arange(opts.context + 2, device='cuda')[:, None] * torch.exp(-torch.arange(32, device='cuda')[None, :] / 6.)
    angles = torch.cat([angles.cos(), angles.sin()], -1).float()
    bias = torch.randn(h, device='cuda')
    payload = dict(batch=b, context=opts.context, compression=opts.compression,
                   host=socket.gethostname(), device=str(torch.cuda.get_device_properties(0)),
                   torch=torch.__version__, cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                   head_dim=512, heads=h, swa=window, sparse=sparse,
                   scope='single fused kernel including Q Norm/RoPE/FP8, native scalar-scale QK/PV, O inverse RoPE/FP8',
                   q_scale=1.0, kv_scale=1.0, enable_q_norm=opts.q_norm,
                   timing='unprofiled graph replay, 8 serial calls/graph, 8 replays/trial, alternating AB/BA',
                   cache_policy='warm reuse; independent sparse histories per request; full long-context pool allocated',
                   preparation_excluded='synthetic input/cache quantization, graph capture, allocations, reference',
                   binary_sha256=hashlib.sha256(Path(flash_mla_cuda.__file__).read_bytes()).hexdigest(),
                   kernel_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] / 'csrc/ppu/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel_fp8.cu').read_bytes()).hexdigest(),
                   benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   source_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                   diff_sha256=hashlib.sha256(subprocess.check_output(['git', 'diff', 'HEAD'])).hexdigest(),
                   results=[])
    for s in opts.queries:
        q = torch.randn(b * s, h, 512, device='cuda', dtype=torch.bfloat16) * 0.3
        q_p = permute_q(q)
        main_ids = (torch.arange(window, device='cuda')[None, :] + torch.arange(b, device='cuda')[:, None] * window)
        extra_ids = (torch.randint(per_request, (b, sparse), device='cuda') + torch.arange(b, device='cuda')[:, None] * per_request)
        main_ids = main_ids[:, None, :].expand(-1, s, -1).reshape(b * s, window).int().contiguous()
        extra_ids = extra_ids[:, None, :].expand(-1, s, -1).reshape(b * s, sparse).int().contiguous()
        lengths = torch.randint(128, 257, (b * s,), device='cuda', dtype=torch.int32)
        positions = torch.full((b * s,), opts.context, device='cuda', dtype=torch.int32)
        args = dict(enable_q_norm=opts.q_norm, rms_norm_eps=1e-6, token_positions=positions,
                    is_rope_neox_style=False, rope_dim=64, cos_sin_cache=angles,
                    n_wv_group=8, num_per_channels=32, use_tma_aligned_col_major_sf=True,
                    round_sf=True, use_packed_ue8m0=True, q=q_p, k_cache=main_cache['native'],
                    indices_in_kvcache=main_ids, sm_scale=512 ** -0.5, attn_sink=bias,
                    topk_length=lengths, extra_k_cache=extra_cache['native'], extra_indices_in_kvcache=extra_ids)
        take = torch.tensor([0, s - 1, b * s // 2, b * s - 1], device='cuda')
        expected = sample_oracle(q, args, take)
        graphs, outputs, errors = {}, {}, {}
        for native in [False, True]:
            name = 'fp8' if native else 'bf16'
            call_args = dict(args, k_cache=main_cache['native' if native else 'bf16'],
                             extra_k_cache=extra_cache['native' if native else 'bf16'])
            for _ in range(3):
                result = decode(**call_args, use_fp8_compute=native)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(8):
                    result = decode(**call_args, use_fp8_compute=native)
            graphs[name], outputs[name] = graph, result
            graph.replay()
            torch.cuda.synchronize()
            selected = tuple(x.index_select(0, take) for x in result)
            errors[name] = check(selected, expected, h)
            for _ in range(16):
                graph.replay()
        torch.cuda.synchronize()
        samples = {name: [] for name in graphs}
        host_fractions = []
        for trial in range(opts.trials):
            order = ['bf16', 'fp8'] if trial % 2 == 0 else ['fp8', 'bf16']
            for name in order:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                host = time.perf_counter()
                for _ in range(8):
                    graphs[name].replay()
                elapsed_host = time.perf_counter() - host
                end.record()
                end.synchronize()
                ms = start.elapsed_time(end)
                samples[name].append(ms * 1000 / 64)
                host_fractions.append(elapsed_host / (ms / 1000))
        assert max(host_fractions) < 0.2
        row = dict(queries_per_request=s, tokens=b * s, samples_us=samples,
                   medians_us={k: statistics.median(v) for k, v in samples.items()},
                   relative_l2=errors, max_host_fraction=max(host_fractions))
        row['speedup'] = row['medians_us']['bf16'] / row['medians_us']['fp8']
        # Reuse graphs after changing Q and dynamic lengths/positions.
        q.normal_(0., 0.8)
        q_p.copy_(permute_q(q))
        lengths.fill_(173)
        positions.add_(1)
        expected = sample_oracle(q, args, take)
        row['changed_input_relative_l2'] = {}
        for name, graph in graphs.items():
            graph.replay()
            torch.cuda.synchronize()
            result = tuple(x.index_select(0, take) for x in outputs[name])
            row['changed_input_relative_l2'][name] = check(result, expected, h)
        if opts.profile:
            row['profiles'] = {}
            for name, graph in graphs.items():
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    graph.replay()
                    torch.cuda.synchronize()
                path = opts.out.with_name(f'{opts.out.stem}-q{s}-{name}.trace.json')
                prof.export_chrome_trace(str(path))
                kernels = [e for e in json.loads(path.read_text())['traceEvents'] if e.get('cat') == 'kernel']
                row['profiles'][name] = {'nodes': len(kernels), 'names': sorted({e['name'] for e in kernels})}
                assert len(kernels) == 8, row['profiles'][name]
        payload['results'].append(row)
        opts.out.write_text(json.dumps(payload, indent=2))
        print(json.dumps(row), flush=True)
        del graphs, outputs, args, q, q_p


if __name__ == '__main__':
    main()
