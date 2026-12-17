"""Paired D1 benchmark using the historical 1000-step signed INT8 KV fixture."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import numpy as np
import sys
import time
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from sm80_dsv32_fused_decode_utils import (D1Case, make_case, fused, ordinary, apply_rope,
                                           q_to_physical, out_to_wv, wv_to_out, oracle)
from sm80_int8_sparse_decode_utils import error_metrics, make_decode_fixture


def gpu_status():
    try:
        return subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader'],
            text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summarize(event_ms, host_ms):
    def p95(values):
        return float(np.quantile(values, .95))
    return {'event_ms_rounds': event_ms, 'host_ms_rounds': host_ms,
            'event_p50_ms': statistics.median(event_ms), 'event_p95_ms': p95(event_ms),
            'host_p50_ms': statistics.median(host_ms), 'host_p95_ms': p95(host_ms)}


def output_leaves(value, path='output'):
    """Retain every returned tensor and optional slot for replay validation."""
    if isinstance(value, (tuple, list)):
        return [(name, leaf) for index, item in enumerate(value)
                for name, leaf in output_leaves(item, f'{path}[{index}]')]
    if value is None or isinstance(value, torch.Tensor):
        return [(path, value)]
    raise TypeError(f'{path}: expected tensor, None, tuple or list, got {type(value).__name__}')


def validate_replay(actual, expected):
    actual_leaves, expected_leaves = output_leaves(actual), output_leaves(expected)
    assert [name for name, _ in actual_leaves] == [name for name, _ in expected_leaves]
    evidence = []
    for (name, value), (_, reference) in zip(actual_leaves, expected_leaves):
        if reference is None:
            assert value is None, name
            evidence.append(dict(output=name, kind='None', status='passed'))
            continue
        assert isinstance(value, torch.Tensor), name
        assert value.shape == reference.shape and value.dtype == reference.dtype, name
        # FP8 comparisons run in FP32, preserving all representable FP8 values.
        torch.testing.assert_close(value.float(), reference.float(), atol=0, rtol=0)
        evidence.append(dict(output=name, shape=list(value.shape), dtype=str(value.dtype),
                             numel=value.numel(), status='passed', atol=0, rtol=0))
    return evidence


def poison_replay_output(value, reference):
    """Invert bytes through fresh storage with canonical strides, including singleton axes."""
    poison = torch.empty(reference.shape, dtype=reference.dtype, device=reference.device)
    poison.copy_(reference)
    poison.view(-1).view(torch.uint8).bitwise_not_()
    value.copy_(poison)


def capture_variants(functions, checks):
    """Capture one fixed-input call per graph; warmup and checks stay outside."""
    replays = {}
    for name, function in functions.items():
        check = checks[name] = dict(status='pending', calls_per_capture=1, input_step=0)
        try:
            check['phase'] = 'warmup'
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(20):
                    function(0)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            # Snapshots own their storage independently of captured graph outputs.
            eager = function(0)
            expected = tuple(None if leaf is None else leaf.clone()
                             for _, leaf in output_leaves(eager))
            torch.cuda.synchronize()
            check['phase'] = 'capture'
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = function(0)
            torch.cuda.synchronize()
            check['phase'] = 'replay-validation'
            # Overwrite captured outputs so validation also proves replay writes.
            # Byte views support FP8 on backends without FP8 fill kernels.
            for (_, leaf), reference in zip(output_leaves(captured), expected):
                if leaf is not None:
                    poison_replay_output(leaf, reference)
            graph.replay()
            torch.cuda.synchronize()
            actual = tuple(leaf for _, leaf in output_leaves(captured))
            check['outputs'] = validate_replay(actual, expected)
            check.update(status='passed', phase='validated', outputs_poisoned=True,
                         validation_replays=1)
            # Keep graph and output storage alive until all timing rounds finish.
            def replay(_, graph=graph, captured=captured):
                graph.replay()
                return captured
            replays[name] = replay
        except Exception as error:
            check.update(status='failed', error=type(error).__name__ + ': ' + str(error))
            raise
    return replays


def measure_variants(functions, rounds, steps, *, execution_mode='eager',
                     fixed_inputs=False, graph_checks=None):
    if execution_mode not in ('eager', 'cuda-graph'):
        raise ValueError(f'unsupported execution mode: {execution_mode}')
    if execution_mode == 'cuda-graph':
        if not fixed_inputs:
            raise ValueError('cuda-graph requires fixed inputs; use --representative-only for growing fixtures')
        if graph_checks is None:
            graph_checks = {}
        graph_checks.clear()
        functions = capture_variants(functions, graph_checks)
    measurements = {name: ([], []) for name in functions}
    for function in functions.values():
        for i in range(20):
            function(i % steps)
    torch.cuda.synchronize()
    if execution_mode == 'cuda-graph':
        for check in graph_checks.values():
            check.update(side_stream_warmup_calls=20, replay_warmup_calls=20)
    names = list(functions)
    for round_index in range(rounds):
        order = names if round_index % 2 == 0 else names[::-1]
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before = time.perf_counter()
            start.record()
            for i in range(steps):
                functions[name](i)
            end.record()
            end.synchronize()
            measurements[name][0].append(start.elapsed_time(end) / steps)
            measurements[name][1].append((time.perf_counter() - before) * 1000 / steps)
    return {name: summarize(*values) for name, values in measurements.items()}


def growing_cases(prefix, steps, access):
    fixture = make_decode_fixture(prefix, steps=steps, heads=64, access=access)
    template = make_case()
    cases = []
    for i in range(steps):
        q = fixture.queries[i][:, 0]
        positions = torch.tensor([(i + 7) % 128], device='cuda', dtype=torch.int32)
        cases.append(D1Case(q, q_to_physical(q), fixture.packed, fixture.dequantized,
                            fixture.indices[i].view(1, -1), positions, template.rope, None,
                            apply_rope(q, positions, template.rope), template.scale))
    return fixture, cases


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(path)
    csv_path = path.with_suffix('.csv')
    temporary = csv_path.with_suffix('.csv.tmp')
    columns = ['t', 'h', 'k', 'prefix', 'page', 'access', 'variant', 'event_p50_ms',
               'event_p95_ms', 'host_p50_ms', 'host_p95_ms', 'execution_mode']
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for result in report['cases']:
            for name, timing in result.get('timings', {}).items():
                writer.writerow({**{key: result[key] for key in columns[:6]}, 'variant': name,
                                 **{key: timing[key] for key in columns[7:11]},
                                 'execution_mode': report['execution_mode']})
    temporary.replace(csv_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--steps', '--calls', dest='steps', type=int, default=1000)
    parser.add_argument('--prefixes', type=int, nargs='+', default=[4000, 8000, 16000, 32000, 64000, 128000])
    parser.add_argument('--access', choices=['spread', 'fixed', 'both'], default='both')
    parser.add_argument('--representative-only', action='store_true')
    parser.add_argument('--execution-mode', choices=['eager', 'cuda-graph'], default='eager')
    parser.add_argument('--capture-gpu-status', action='store_true')
    parser.add_argument('--memory-budget-gib', type=float, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.rounds, args.steps) <= 0:
        parser.error('rounds and steps must be positive')
    if args.memory_budget_gib is not None and args.memory_budget_gib <= 0:
        parser.error('memory budget must be positive')
    if args.execution_mode == 'cuda-graph' and not args.representative_only:
        parser.error('cuda-graph requires --representative-only; growing fixtures use distinct inputs per step')
    save_report(args.output, dict(completed=False, execution_mode=args.execution_mode, cases=[]))
    import flash_mla
    import flash_mla_cuda
    torch.set_num_threads(4)
    if args.memory_budget_gib is not None:
        torch.cuda.set_per_process_memory_fraction(
            (args.memory_budget_gib * 1024**3) / torch.cuda.get_device_properties(0).total_memory)
    report = {'completed': False, 'torch': torch.__version__, 'flash_mla': flash_mla.__file__,
              'extension': flash_mla_cuda.__file__, 'device': str(torch.cuda.get_device_properties(0)),
              'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES'),
              'rounds': args.rounds, 'steps': args.steps, 'memory_budget_gib': args.memory_budget_gib, 'capture_gpu_status': args.capture_gpu_status,
              'definitions': {'fused': 'D1 entry including metadata, fused RoPE, attention, combine, WV BF16 write',
                              'attention_only': 'ordinary signed INT8 sparse decode, Q pre-rotated before timing',
                              'attention_wv': 'attention_only plus BF16 WV layout copy',
                              'full_baseline': 'PyTorch adjacent-pair Q RoPE + ordinary INT8 decode + WV layout copy',
                              'percentiles': 'P50/P95 across per-round ms/call means; event and synchronized host',
                              'order': 'reverse variant order on odd rounds; all inputs prepared before timing',
                              'growing': 'historical make_decode_fixture: distinct Q, physical page permutation, prefix+step visibility',
                              'fixed_representatives': 'T64 and H8 use repeated fixed input'},
              'fixture_seed': 20261203, 'rope_positions': '(step_index + 7) % 128',
              'cases': []}
    report['execution_mode'] = args.execution_mode
    report['definitions']['cuda-graph'] = 'one complete fixed-input call per variant; side-stream warmup, replay validation before timing'
    accesses = ['spread', 'fixed'] if args.access == 'both' else [args.access]
    configs = [] if args.representative_only else [(1, 64, p, a) for a in accesses for p in args.prefixes]
    configs += [(1, 8, 4000, 'representative'), (64, 8, 4000, 'representative'), (64, 64, 4000, 'representative')]
    for t, h, prefix, access in configs:
        pre_gpu = gpu_status() if args.capture_gpu_status else None
        torch.cuda.reset_peak_memory_stats()
        fixture = None
        if access != 'representative':
            fixture, cases = growing_cases(prefix, args.steps, access)
        else:
            cases = [make_case(t=t, h=h, prefix=prefix)] * args.steps
        metadata = {name: flash_mla.get_mla_metadata()[0] for name in ['attention_only', 'attention_wv', 'full_baseline']}
        def baseline(i, name='attention_only', rotate=False, wv=False):
            case = cases[i]
            q = apply_rope(case.q, case.positions, case.rope) if rotate else None
            out, lse = ordinary(case, metadata[name], q)
            return (out_to_wv(out[:, 0]) if wv else out), lse
        checks = []
        for i in sorted({0, (args.steps - 1) // 2, args.steps - 1}):
            fo, sf, fl = fused(cases[i])
            bo, bl = baseline(i)
            ref, rl = oracle(cases[i])
            torch.testing.assert_close(wv_to_out(fo).float(), ref, atol=.02, rtol=.02)
            torch.testing.assert_close(fl, rl, atol=.02, rtol=.02)
            torch.testing.assert_close(wv_to_out(fo), bo[:, 0], atol=.02, rtol=.02)
            checks.append({'step': i + 1, 'output_error_fp32': error_metrics(wv_to_out(fo), ref),
                           'output_error_ordinary': error_metrics(wv_to_out(fo), bo[:, 0]),
                           'lse_maxabs': (fl - rl).abs().max().item()})
        functions = {'fused': lambda i: fused(cases[i]), 'attention_only': baseline,
                     'attention_wv': lambda i: baseline(i, 'attention_wv', wv=True),
                     'full_baseline': lambda i: baseline(i, 'full_baseline', rotate=True, wv=True)}
        record = {'t': t, 'h': h, 'k': 2048, 'prefix': prefix, 'page': 64, 'access': access,
                  'execution_mode': args.execution_mode, 'pre_gpu': pre_gpu, 'checks': checks,
                  'status': 'failed', 'graph_checks': {}}
        report['cases'].append(record)
        try:
            record['timings'] = measure_variants(
                functions, args.rounds, args.steps, execution_mode=args.execution_mode,
                fixed_inputs=access == 'representative', graph_checks=record['graph_checks'])
            record.update(status='passed', peak_allocated_bytes=torch.cuda.max_memory_allocated())
        except Exception as error:
            record['error'] = type(error).__name__ + ': ' + str(error)
            save_report(args.output, report)
            raise
        record['post_gpu'] = gpu_status() if args.capture_gpu_status else None
        save_report(args.output, report)
        print(json.dumps(record), flush=True)
        del cases, fixture, metadata, fo, bo, fl, bl, ref, rl, functions
        gc.collect()
        torch.cuda.empty_cache()
    report['completed'] = True
    save_report(args.output, report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
