"""Measure the SM80 DSV3.2 decode dispatch boundary with fixed, nested inputs."""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import random
from parse_dsa_list import PRECISIONS, iter_dsa_cases
from sparse_decode_config import normalize_sparse_decode_config


def unsupported_reason(c):
    allowed = dict(sparse=('decode',), dtype=('bf16',), num_heads=(8, 64), num_heads_kv=(1,),
                   head_dim=(576,), head_dim_v=(512,), topk=(640, 2048),
                   block_size=(64, 128), causal=(0,), kv_dtype=('int8', 'fp8'))
    reasons = [key + '=' + str(c.get(key)) for key, values in allowed.items() if c.get(key) not in values]
    for key in ('extra_topk', 'extra_topk_len', 'attn_sink', 'have_attn_sink', 'sink'):
        if c.get(key) not in (None, '', 0, 'null'):
            reasons.append(key + ' requires unsupported auxiliary input')
    return '; '.join(reasons)


def plan_caselist(path, *, lines=None, derive_kv=(), output_modes=(0,), seed=20261216):
    report = dict(selected_lines=0, cases=[])
    unique = {}
    # Check every encoding here to report all D2 exclusions for each row.
    rows = iter_dsa_cases('dsv32', 'decode', PRECISIONS, path, lines=lines, report=report)
    for row in rows:
        source, raw = row['source'], row['original']
        try:
            c = normalize_sparse_decode_config(row['config'], use_ppu=True, capability=(8, 0))
            reason = unsupported_reason(c)
            if reason:
                report['skipped'].append(dict(source=source, reason=reason, original=raw))
                continue
            report['selected_lines'] += 1
            for encoding in dict.fromkeys([c['kv_dtype']] + list(derive_kv)):
                effective = dict(c, kv_dtype=encoding, is_fp8=1, seed=seed,
                                 output_modes=list(output_modes), access='fixed', page_mapping='permuted')
                # seqlen_k's source spelling is provenance; actual lengths define the load.
                effective.pop('seqlen_k', None)
                for field in ('extra_topk', 'extra_topk_len', 'extra_block_size', 'attn_sink', 'have_attn_sink', 'sink'):
                    effective.pop(field, None)
                key = json.dumps(effective, sort_keys=True)
                origin = dict(source=source, original=raw, classification='original', derived={})
                if encoding != c['kv_dtype']:
                    origin.update(classification='derived', derived={'kv_dtype': [c['kv_dtype'], encoding]})
                if key in unique:
                    unique[key]['sources'].append(origin)
                else:
                    record = dict(id=hashlib.sha256(key.encode()).hexdigest(), config=effective,
                                  sources=[origin], t=c['batch_size'] * c['seqlen_q'])
                    unique[key] = record
                    report['cases'].append(record)
        except (ValueError, KeyError, TypeError) as error:
            report['failed'].append(dict(source=source, reason=str(error)))
    report.update(unique_inputs=len(unique), test_groups=len(unique) * len(output_modes),
                  duplicate_inputs=report['selected_lines'] - sum(
                      any(s['classification'] == 'original' for s in row['sources']) for row in unique.values()))
    return report


def request_mapping(config):
    """Build page ownership, row positions and padded physical indices on host."""
    rng = random.Random(config['seed'])
    page, k, sq = config['block_size'], config['topk'], config['seqlen_q']
    lengths = config['cache_seqlens']
    # Match the common cache scope's 256-token padding and random page table.
    pages_per_request = max(1, ((max(lengths) + 255) // 256 * 256) // page)
    pages = list(range(len(lengths) * pages_per_request))
    rng.shuffle(pages)
    table = [pages[i * pages_per_request:(i + 1) * pages_per_request] for i in range(len(lengths))]
    indices, positions, valid_counts = [], [], []
    for request, length in enumerate(lengths):
        for query in range(sq):
            logical = rng.sample(range(length), min(k, length))
            row = [table[request][index // page] * page + index % page for index in logical]
            row += [-1] * (k - len(row))
            rng.shuffle(row)
            row_number = len(indices)
            active = k if config['topk_len'] is None else config['topk_len'][row_number]
            valid_counts.append(sum(index >= 0 for index in row[:active]))
            indices.append(row)
            positions.append(max(0, length - sq) + query)
    return dict(block_table=table, indices=indices, positions=positions,
                valid_counts=valid_counts, pages=len(pages))


def make_list_case(config, device='cuda'):
    """Pack cache chunks and retain one decoded cache for row-wise reference checks."""
    import torch
    import quant
    from sm80_dsv32_fused_decode_utils import D1Case, apply_rope, q_to_physical
    from sm80_int8_sparse_decode_utils import pack_int8_kv, unpack_int8_kv
    mapping = request_mapping(config)
    torch.manual_seed(config['seed'])
    t, h, page = len(mapping['indices']), config['num_heads'], config['block_size']
    q = torch.randn(t, h, 576, device=device, dtype=torch.bfloat16)
    dtype = torch.int8 if config['kv_dtype'] == 'int8' else torch.float8_e4m3fn
    packed = torch.empty(mapping['pages'], page, 1, 656, device=device, dtype=dtype)
    kv = torch.empty(mapping['pages'], page, 1, 576, device=device, dtype=torch.bfloat16)
    layout = quant.FP8KVCacheLayout.V32_FP8Sparse
    for start in range(0, mapping['pages'], 128):
        end = min(start + 128, mapping['pages'])
        raw = torch.randn(end - start, page, 1, 576, device=device, dtype=torch.bfloat16)
        encoded = pack_int8_kv(raw) if dtype == torch.int8 else quant.quantize_k_cache(raw, layout)
        packed[start:end] = encoded
        kv[start:end] = unpack_int8_kv(encoded) if dtype == torch.int8 else quant.dequantize_k_cache(encoded, layout)
    indices = torch.tensor(mapping['indices'], device=device, dtype=torch.int32)
    positions = torch.tensor(mapping['positions'], device=device, dtype=torch.int32)
    count = max(mapping['positions']) + 1
    angles = torch.arange(count, device=device)[:, None] * torch.linspace(.011, .17, 32, device=device)[None, :]
    rope = torch.cat((angles.cos(), angles.sin()), -1).contiguous()
    lengths = None if config['topk_len'] is None else torch.tensor(config['topk_len'], device=device, dtype=torch.int32)
    return D1Case(q, q_to_physical(q), packed, kv, indices, positions, rope, lengths,
                  apply_rope(q, positions, rope), 576 ** -.5), mapping


def load_runtime():
    global torch, apply_rope, fused, gpu_status, make_case, measure_variants, oracle, ordinary, out_to_wv, wv_to_out
    import torch
    from bench_sm80_dsv32_fused_decode import (
        apply_rope, fused, gpu_status, make_case, measure_variants, oracle, ordinary,
        out_to_wv, wv_to_out,
    )


ROWS = (1, 4, 8, 16, 19, 20, 21, 32, 64, 128, 256)


def first_rows(batch, t):
    fields = ('q', 'q_physical', 'indices', 'positions', 'rotated')
    if batch.lengths is not None:
        fields += ('lengths',)
    return replace(batch, **{field: getattr(batch, field)[:t] for field in fields})


def run_case(case, ref, ref_lse, rounds, steps, *, execution_mode='eager', graph_checks=None):
    import flash_mla
    t, h = case.q.shape[:2]
    meta = [flash_mla.get_mla_metadata()[0] for _ in range(3)]

    def full(_):
        rotated = apply_rope(case.q, case.positions, case.rope)
        output, lse = ordinary(case, meta[2], rotated)
        return out_to_wv(output[:, 0]), lse

    def ordinary_wv(_):
        output, lse = ordinary(case, meta[1])
        return out_to_wv(output[:, 0]), lse

    variants = {
        'fused': lambda _: fused(case),
        'ordinary': lambda _: ordinary(case, meta[0]),
        'ordinary_wv': ordinary_wv,
        'full': full,
    }
    output, sf, lse = fused(case)
    normal, nlse = ordinary(case, meta[0])
    assert sf is None and output.dtype == torch.bfloat16
    values = wv_to_out(output)
    for a, b in [(values.float(), ref[:t]), (lse, ref_lse[:t]),
                 (values, normal[:, 0]), (lse, nlse[:, :, 0]), (output, full(0)[0])]:
        torch.testing.assert_close(a, b, atol=.02, rtol=.02)
    result = dict(t=t, h=h, k=case.indices.size(1),
                  o_maxabs=(values.float() - ref[:t]).abs().max().item(),
                  lse_maxabs=(lse - ref_lse[:t]).nan_to_num(nan=0).abs().max().item(),
                  pre_gpu=gpu_status())
    result.update(execution_mode=execution_mode,
                  graph_checks={} if graph_checks is None else graph_checks)
    result['timings'] = measure_variants(
        variants, rounds, steps, execution_mode=execution_mode, fixed_inputs=True,
        graph_checks=result['graph_checks'])
    result['post_gpu'] = gpu_status()
    return result


def save(path, report):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(path)
    csv_path = path.with_suffix('.csv')
    temporary = csv_path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['k', 'h', 't', 'variant', 'p50_us', 'p95_us', 'p50_us_per_row',
                         'host_p50_us', 'host_p95_us', 'kv_dtype', 'output_mode', 'input_id',
                         'execution_mode'])
        for row in report['cases']:
            for name, timing in row.get('timings', {}).items():
                p50, p95, host50, host95 = (1000 * timing[f'{timer}_p{pct}_ms']
                                           for timer in ('event', 'host') for pct in (50, 95))
                writer.writerow([row['k'], row['h'], row['t'], name, p50, p95,
                                 p50 / row['t'], host50, host95, row.get('kv_dtype'),
                                 row.get('output_mode', 0), row.get('id'),
                                 row.get('execution_mode', report.get('execution_mode', 'eager'))])
    temporary.replace(csv_path)


def quantize_channel4096(values, mode):
    import torch
    limit = 127 if mode < 0 else 448
    values = values.float()
    scales = values.abs().amax(-1, keepdim=True).clamp_min(1e-4) / limit
    codes = (values / scales).clamp(-limit, limit)
    if mode < 0:
        codes = codes.round()
    return codes.to(torch.int8 if mode < 0 else torch.float8_e4m3fn), scales


def run_output_case(case, ref, ref_lse, rounds, steps, mode, *, execution_mode='eager',
                    include_full_quantized=False, graph_checks=None):
    if mode == 0:
        return run_case(case, ref, ref_lse, rounds, steps,
                        execution_mode=execution_mode, graph_checks=graph_checks)
    from flash_mla.fused_norm_rope_attn_rope_cast import decode

    def explicit(_):
        return decode(False, 1e-6, case.positions, False, 64, case.rope,
                      case.q.size(1) // 8, mode, False, False, False,
                      case.q_physical, case.packed, case.indices, case.scale,
                      topk_length=case.lengths)

    # The public entry owns capability validation; propagate unsupported modes.
    out, sf, lse = explicit(0)
    expected_dtype = torch.int8 if mode < 0 else torch.float8_e4m3fn
    assert out.dtype == expected_dtype and sf.dtype == torch.float32
    assert sf.shape == (*out.shape[:2], 1) and torch.isfinite(sf).all() and (sf > 0).all()
    expected = out_to_wv(ref)
    _, expected_sf = quantize_channel4096(expected, mode)
    torch.testing.assert_close(sf, expected_sf, atol=1e-6, rtol=.02)
    empty_groups = expected.abs().amax(-1, keepdim=True) == 0
    torch.testing.assert_close(sf[empty_groups], expected_sf[empty_groups], atol=0, rtol=1e-6)
    # Allow one output rounding interval plus the established attention tolerance.
    bound = float(sf.max()) * (0.5 if mode < 0 else 16)
    torch.testing.assert_close(out.float() * sf, expected, atol=.02 + bound, rtol=.02)
    torch.testing.assert_close(lse, ref_lse, atol=.02, rtol=.02)

    def split(_):
        values, _, lse = fused(case)
        codes, scales = quantize_channel4096(values, mode)
        return codes, scales, lse

    variants = {'fused': explicit, 'bf16_then_quantize': split}
    if include_full_quantized:
        import flash_mla
        metadata = flash_mla.get_mla_metadata()[0]

        def full_quantized(_):
            rotated = apply_rope(case.q, case.positions, case.rope)
            values, lse = ordinary(case, metadata, rotated)
            codes, scales = quantize_channel4096(out_to_wv(values[:, 0]), mode)
            return codes, scales, lse[:, :, 0]

        variants['full_quantized'] = full_quantized
    for name, function in variants.items():
        if name == 'fused':
            continue
        codes, scales, split_lse = function(0)
        assert codes.dtype == expected_dtype and scales.dtype == torch.float32
        assert codes.shape == out.shape and scales.shape == sf.shape
        assert torch.isfinite(scales).all() and (scales > 0).all()
        torch.testing.assert_close(scales, expected_sf, atol=1e-6, rtol=.02)
        torch.testing.assert_close(codes.float() * scales, expected, atol=.02 + bound, rtol=.02)
        torch.testing.assert_close(split_lse, ref_lse, atol=.02, rtol=.02)
    graph_checks = {} if graph_checks is None else graph_checks
    return dict(t=case.q.size(0), h=case.q.size(1), k=case.indices.size(1),
                execution_mode=execution_mode, graph_checks=graph_checks,
                output_mode=mode, timings=measure_variants(
                    variants, rounds, steps, execution_mode=execution_mode,
                    fixed_inputs=True, graph_checks=graph_checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--topk', nargs='+', type=int, default=[2048, 640])
    parser.add_argument('--kv-dtype', choices=['int8', 'fp8'], default=None)
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--caselist', help='comma-separated caselist paths')
    parser.add_argument('--case-lines', type=int, nargs='+', help='physical line numbers to select in each file')
    parser.add_argument('--derive-kv', choices=['int8', 'fp8'], nargs='+', default=[])
    parser.add_argument('--output-modes', type=int, nargs='+', choices=[0, -4096, 4096], default=[0])
    parser.add_argument('--plan-only', action='store_true', help='write caselist selection without torch or GPU')
    parser.add_argument('--execution-mode', choices=['eager', 'cuda-graph'], default='eager')
    parser.add_argument('--include-full-quantized', action='store_true',
                        help='add Q RoPE + ordinary Attention + WV layout + quantization baseline')
    args = parser.parse_args()
    if min(args.rounds, args.steps, *args.topk) < 1 or max(args.topk) > 4000:
        parser.error('Require positive rounds and steps and topk in [1,4000]')
    if args.caselist is not None and not args.caselist.strip():
        parser.error('--caselist requires at least one file')
    if not args.caselist and (args.plan_only or args.case_lines or args.derive_kv):
        parser.error('--plan-only, --case-lines and --derive-kv require --caselist')
    if args.caselist and args.kv_dtype:
        parser.error('caselist KV encodings come from each row; use --derive-kv for additional encodings')
    modes = list(dict.fromkeys(args.output_modes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(completed=False, execution_mode=args.execution_mode,
                  include_full_quantized=args.include_full_quantized, cases=[])
    save(args.output, report)
    plan = None
    if args.caselist:
        plan = plan_caselist(args.caselist, lines=args.case_lines,
                             derive_kv=args.derive_kv, output_modes=modes)
        report['selection'] = plan
        if args.plan_only:
            report['completed'] = not plan['failed']
            save(args.output, report)
            return int(bool(plan['failed']))
        save(args.output, report)
        if plan['failed'] or not plan['cases']:
            return 1
    load_runtime()
    import flash_mla_cuda
    torch.set_num_threads(4)
    prop = torch.cuda.get_device_properties(0)
    assert (prop.major, prop.minor) == (8, 0)
    if not args.caselist:
        torch.cuda.set_per_process_memory_fraction(min(1., 4 * 1024**3 / prop.total_memory))
    extension = Path(flash_mla_cuda.__file__)
    kv_dtype = torch.float8_e4m3fn if args.kv_dtype == 'fp8' else torch.int8
    report = dict(completed=False, device=str(prop), torch=torch.__version__, kv_dtype=str(kv_dtype),
                  extension=str(extension), sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
                  rows=ROWS, prefix=4000, page=64, topk=args.topk, warmup=20,
                  rounds=args.rounds, steps=args.steps, cases=[])
    report.update(execution_mode=args.execution_mode, include_full_quantized=args.include_full_quantized,
                  execution_definition='one complete call per variant; cuda-graph captures fixed inputs once, validates and warms replay before timing')
    import gc
    report['output_modes'] = modes
    report['execution'] = {'passed': 0, 'failed': 0}
    if plan is not None:
        selection_path = args.output.with_suffix('.selection.json')
        selection_path.write_text(json.dumps(plan, indent=2) + '\n')
        report['selection'] = {key: value for key, value in plan.items() if not isinstance(value, list)}
        report['selection'].update(details=str(selection_path), skipped_lines=len(plan['skipped']),
                                   failed_lines=len(plan['failed']))
        report.update(shape_source='caselist', kv_dtype='per-case')
        for key in ('rows', 'prefix', 'page', 'topk'):
            report.pop(key)
        for selected in plan['cases']:
            case = ref = ref_lse = mapping = None
            try:
                case, mapping = make_list_case(selected['config'])
                ref, ref_lse = oracle(case)
                for mode in modes:
                    record = dict(id=selected['id'], output_mode=mode, status='failed',
                                  t=selected['t'], h=selected['config']['num_heads'],
                                  k=selected['config']['topk'], kv_dtype=selected['config']['kv_dtype'])
                    record.update(execution_mode=args.execution_mode, graph_checks={})
                    try:
                        record.update(run_output_case(
                            case, ref, ref_lse, args.rounds, args.steps, mode,
                            execution_mode=args.execution_mode,
                            include_full_quantized=args.include_full_quantized,
                            graph_checks=record['graph_checks']))
                        record['status'] = 'passed'
                        report['execution']['passed'] += 1
                    except Exception as error:
                        record['error'] = type(error).__name__ + ': ' + str(error)
                        report['execution']['failed'] += 1
                    record['valid_counts'] = mapping['valid_counts']
                    record['positions'] = mapping['positions']
                    record['block_table'] = mapping['block_table']
                    report['cases'].append(record)
                    save(args.output, report)
                    print(selected['id'], mode, record['status'], flush=True)
            except Exception as error:
                report['cases'].append(dict(id=selected['id'], status='failed',
                    error=type(error).__name__ + ': ' + str(error)))
                report['execution']['failed'] += len(modes)
                save(args.output, report)
            finally:
                del case, ref, ref_lse, mapping
                gc.collect()
                torch.cuda.empty_cache()
    else:
        report.update(shape_source='specialized', generation='ROWS x H8/H64 x requested topk; nested first T rows',
                      seed='20261214 + 256 + H + K')
        for k in args.topk:
            for h in (8, 64):
                batch = make_case(t=max(ROWS), h=h, k=k, kv_dtype=kv_dtype)
                ref, ref_lse = oracle(batch)
                for t in ROWS:
                    for mode in modes:
                        record = dict(t=t, h=h, k=k, output_mode=mode,
                                      kv_dtype=args.kv_dtype or 'int8', status='failed',
                                      execution_mode=args.execution_mode, graph_checks={})
                        report['cases'].append(record)
                        try:
                            record.update(run_output_case(
                                first_rows(batch, t), ref[:t], ref_lse[:t], args.rounds,
                                args.steps, mode, execution_mode=args.execution_mode,
                                include_full_quantized=args.include_full_quantized,
                                graph_checks=record['graph_checks']))
                            record['status'] = 'passed'
                        except Exception as error:
                            record['error'] = type(error).__name__ + ': ' + str(error)
                            report['execution']['failed'] += 1
                            save(args.output, report)
                            raise
                        report['execution']['passed'] += 1
                        save(args.output, report)
                        print(k, h, t, mode, flush=True)
                del batch, ref, ref_lse
                gc.collect()
                torch.cuda.empty_cache()
    report['completed'] = report['execution']['failed'] == 0
    save(args.output, report)
    return int(not report['completed'])


if __name__ == '__main__':
    raise SystemExit(main())
