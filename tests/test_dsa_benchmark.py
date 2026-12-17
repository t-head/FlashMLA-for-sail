"""Host regression tests for DSA case selection, decode inputs and profiler reports."""
import csv
import json
from pathlib import Path
import random
import shlex
import subprocess
import sys

import pytest

BENCH = Path(__file__).resolve().parents[1] / 'benchmark'
sys.path.insert(0, str(BENCH))
from bench_sm80_dsv32_decode_t_sweep import (
    make_list_case, plan_caselist, quantize_channel4096, request_mapping,
)
from parse_dsa_list import parse_dsa_list
from sparse_decode_config import normalize_sparse_decode_config, resolve_cache_seqlens
from utils import (
    _write_batch_profiler_csv, batch_read_cycle_from_nculog, read_cmds_from_file,
    read_cycle_from_nculog, read_unique_cmds, run_cmd,
)


@pytest.fixture
def boundary_list(tmp_path):
    source = parse_dsa_list('dsv32', 'decode', 'fp8', lines=[502, 624])
    path = tmp_path / 'boundary.list'
    path.write_text(''.join(row['source']['text'] + '\n' for row in source))
    return path


@pytest.mark.parametrize('arch,stage,precision,count', [
    ('dsv32', 'prefill', 'bf16', 560),
    ('dsv32', 'prefill', 'fp8', 0),
    ('dsv32', 'decode', 'fp8', 1024),
    ('dsv32', 'decode', 'int8', 37),
    ('dsv32', 'decode', 'bf16', 37),
    ('dsv4', 'decode', 'fp8', 208),
    ('dsv41', 'decode', 'fp8', 208),
])
def test_dsa_repository_cases(arch, stage, precision, count):
    rows = parse_dsa_list(arch, stage, precision)
    assert len(rows) == count
    for row in rows:
        c = row['config']
        assert c['sparse'] == stage
        if stage == 'prefill':
            assert c['dtype'] == precision and c['seqlen_k'] == row['original']['seqlen_k']
            assert 'cache_seqlens' not in c
        else:
            assert c['kv_dtype'] == precision and c['dtype'] == 'bf16'
            if arch != 'dsv32':
                assert len(c['topk_len']) == len(c['extra_topk_len']) == c['batch_size']


@pytest.mark.parametrize('stage', ['prefill', 'decode'])
@pytest.mark.parametrize('precision', ['fp8', 'int8', 'bf16'])
def test_dsv32_dsv4_dsv41_filter_by_stage_and_precision(tmp_path, stage, precision):
    path = tmp_path / 'tagged.list'
    common = f'sparse:{stage},topk:128,seqlen_q:1,seqlen_k:512,num_heads:64,num_heads_kv:1,head_dim_v:512'
    tags = ('head_dim:576,arch:dsv32', 'head_dim:512,arch:dsv4', 'head_dim:512,arch:dsv41')
    rows = []
    for tag in tags:
        for dtype in ('fp8', 'int8', 'bf16'):
            fields = f'dtype:{dtype}' if stage == 'prefill' else f'batch_size:1,causal:0,dtype:bf16,kv_dtype:{dtype}'
            rows.append(f'{common},{tag},{fields}')
    path.write_text('\n'.join(rows))
    for arch in ('dsv32', 'dsv4', 'dsv41'):
        row, = parse_dsa_list(arch, stage, precision, path)
        assert row['config']['arch'] == arch
        assert row['config']['dtype' if stage == 'prefill' else 'kv_dtype'] == precision


def test_dsv4_dsv41_decode_fp8_cli_selects_cache_layout(tmp_path):
    source = parse_dsa_list('dsv4', 'decode', 'fp8', lines=[1])[0]['source']['text'].rstrip('.')
    first, second = tmp_path / 'v4.list', tmp_path / 'v41.list'
    first.write_text(source + ',cache_bytes:584')
    second.write_text(source + ',cache_bytes:528')
    result = subprocess.run([sys.executable, '-S', str(BENCH / 'parse_dsa_list.py'),
                             '--arch', 'dsv41', '--stage', 'decode', '--precision', 'fp8',
                             '--caselist', f'{first},{second}'], capture_output=True, text=True, check=True)
    row, = json.loads(result.stdout)
    assert row['source']['path'] == str(second.resolve())
    second.write_text(source + ',cache_bytes:528,arch:dsv4')
    with pytest.raises(ValueError, match='v41.list:1: .*conflicting arch'):
        parse_dsa_list('dsv41', 'decode', 'fp8', second)


def test_dsv32_decode_fp8_and_prefill_bf16_exclusions_in_order(boundary_list):
    decode = boundary_list.read_text().splitlines()[0].replace('causal:0', 'causal:1')
    prefill = parse_dsa_list('dsv32', 'prefill', 'bf16', lines=[1])[0]['source']['text']
    boundary_list.write_text(f'{decode}\n{prefill}\n')
    report = plan_caselist(boundary_list)
    assert [entry['source']['line'] for entry in report['skipped']] == [1, 2]


def dsv32_decode_config(**overrides):
    case = {
        "sparse": "decode", "dtype": "bf16", "kv_dtype": "int8",
        "batch_size": 1, "seqlen_q": 1, "num_heads": 64,
        "num_heads_kv": 1, "head_dim": 576, "head_dim_v": 512,
        "block_size": 64, "topk": 2048, "causal": 0,
    }
    case.update(overrides)
    return case


def normalize(case, *, use_ppu=True, capability=(8, 0)):
    return normalize_sparse_decode_config(case, use_ppu=use_ppu, capability=capability)


@pytest.mark.parametrize("legacy_flag", [0, 1], ids=["bf16", "fp8"])
@pytest.mark.parametrize("use_ppu", [True, False])
def test_dsa_decode_preserves_legacy_config(legacy_flag, use_ppu):
    original = {"sparse": "decode", "is_fp8": legacy_flag, "dtype": "bf16"}
    before = original.copy()
    result = normalize(original, use_ppu=use_ppu)
    assert original == before
    assert result == before
    assert result is not original


@pytest.mark.parametrize("encoding,flag", [("bf16", 0), ("fp8", 1), ("int8", 1)])
@pytest.mark.parametrize("explicit_flag", [False, True])
def test_dsv32_decode_kv_scheduler_flag(encoding, flag, explicit_flag):
    original = dsv32_decode_config(kv_dtype=encoding)
    if explicit_flag:
        original["is_fp8"] = flag
    before = original.copy()
    result = normalize(original)
    assert original == before
    assert result["kv_dtype"] == encoding
    assert result["is_fp8"] == flag
    assert result["dtype"] == "bf16"


@pytest.mark.parametrize("encoding,flag", [("bf16", 1), ("fp8", 0), ("int8", 0)])
def test_dsv32_decode_rejects_conflicting_kv_flag(encoding, flag, boundary_list):
    with pytest.raises(ValueError, match="is_fp8"):
        normalize(dsv32_decode_config(kv_dtype=encoding, is_fp8=flag))
    line = boundary_list.read_text().splitlines()[0]
    boundary_list.write_text(line.replace("is_fp8:1", f"kv_dtype:{encoding},is_fp8:{flag}"))
    report = plan_caselist(boundary_list)
    assert not report["cases"] and "is_fp8" in report["failed"][0]["reason"]


@pytest.mark.parametrize("updates", [
    {"kv_dtype": "unknown"}, {"sparse": "prefill"}, {"sparse": None},
    {"dtype": "fp8"}, {"dtype": "fp16"},
    {"head_dim": 512}, {"head_dim_v": 576}, {"num_heads_kv": 2},
    {"block_size": 128}, {"topk": 1024}, {"num_heads": 32},
    {"batch_size": 0}, {"seqlen_q": 0}, {"causal": 1},
    {"extra_topk": 2048}, {"extra_topk_len": [1]},
])
def test_dsv32_decode_int8_rejects_invalid_config(updates):
    with pytest.raises(ValueError):
        normalize(dsv32_decode_config(**updates))


@pytest.mark.parametrize("environment", [
    {"use_ppu": False}, {"capability": (9, 0)}, {"capability": (8, 6)},
])
def test_dsv32_decode_int8_requires_sm80_ppu(environment):
    with pytest.raises(ValueError):
        normalize(dsv32_decode_config(), **environment)


@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("batch,query", [(1, 1), (8, 2)])
def test_dsv32_decode_int8_supported_geometry(heads, batch, query):
    case = dsv32_decode_config(num_heads=heads, batch_size=batch, seqlen_q=query)
    assert normalize(case)["kv_dtype"] == "int8"


def test_dsv32_decode_bf16_int8_fixed_length_pairs():
    cases = parse_dsa_list("dsv32", "decode", ("bf16", "int8"))
    for length in (4000, 8000, 16000, 32000, 64000, 128000):
        for encoding, flag in (("bf16", 0), ("int8", 1)):
            expected = dsv32_decode_config(seqlen_k=f"[{length}]", kv_dtype=encoding, is_fp8=flag)
            # Check explicit fields in the file before the parser supplies defaults.
            assert any(expected.items() <= row["original"].items() for row in cases), expected


def test_dsv32_decode_fp8_int8_request_partitions():
    report = plan_caselist(BENCH / 'dsa_decode.list')
    assert (report['selected_lines'], report['unique_inputs']) == (529, 529)
    assert not report['failed']
    rows = {source['source']['line']: row for row in report['cases'] for source in row['sources']}
    assert rows[502]['t'] == rows[624]['t'] == 2
    assert rows[502]['id'] != rows[624]['id']
    assert sum(row['config']['kv_dtype'] == 'int8' for row in report['cases']) == 21


@pytest.mark.parametrize('line,lengths', [(502, [194, 160]), (624, [194])])
def test_dsv32_decode_fp8_page_ownership_and_padding(line, lengths):
    row = plan_caselist(BENCH / 'dsa_decode.list', lines=[line])['cases'][0]
    c = row['config']
    mapping = request_mapping(c)
    assert c['cache_seqlens'] == lengths
    for t, indices in enumerate(mapping['indices']):
        request, query = divmod(t, c['seqlen_q'])
        assert len(indices) == 2048
        assert sum(index >= 0 for index in indices) == lengths[request]
        assert mapping['positions'][t] == lengths[request] - c['seqlen_q'] + query
        page_size = c['block_size']
        physical_to_logical = {page: i for i, page in enumerate(mapping['block_table'][request])}
        for index in indices:
            if index >= 0:
                page, offset = divmod(index, page_size)
                assert page in physical_to_logical
                assert physical_to_logical[page] * page_size + offset < lengths[request]


def test_dsv32_decode_fp8_int8_deduplication_and_sources(boundary_list):
    first, second = boundary_list.read_text().splitlines()
    boundary_list.write_text('\n'.join([first, first, second, first.replace('causal:0', 'causal:1')]))
    report = plan_caselist(boundary_list, derive_kv=['int8'], output_modes=[0, -4096, 4096])
    assert (report['selected_lines'], report['unique_inputs'], report['test_groups']) == (3, 4, 12)
    assert report['duplicate_inputs'] == 1
    assert len(report['skipped']) == 1
    assert [s['source']['line'] for s in report['cases'][0]['sources']] == [1, 2]
    assert report['cases'][1]['sources'][0]['derived'] == {'kv_dtype': ['fp8', 'int8']}
    assert len(report['cases'][0]['sources'][0]['source']['sha256']) == 64


def test_dsv32_decode_fp8_topk_length_and_active_indices(boundary_list):
    first = boundary_list.read_text().splitlines()[0].rstrip('.')
    boundary_list.write_text(first + '\n' + first + ',topk_len:[0,17].\n')
    report = plan_caselist(boundary_list)
    assert report['unique_inputs'] == 2
    mapping = request_mapping(report['cases'][1]['config'])
    assert mapping['valid_counts'][0] == 0
    assert 0 <= mapping['valid_counts'][1] <= 17


@pytest.mark.parametrize('replacement', [
    'topk_len:[1]', 'topk_len:[-1,4]', 'topk_len:[0,2049]', 'topk_len:17', 'topk_len:bad',
    'is_fp8:2', 'is_fp8:0,is_fp8:1', 'seqlen_k:bad', 'seqlen_k:[194]',
])
def test_dsv32_decode_fp8_rejects_malformed_rows(boundary_list, replacement):
    first = boundary_list.read_text().splitlines()[0].rstrip('.')
    if replacement.startswith('seqlen_k'):
        first = first.replace('seqlen_k:[194,160]', replacement)
    else:
        first += ',' + replacement
    boundary_list.write_text(first + '.\n')
    report = plan_caselist(boundary_list)
    assert len(report['failed']) == 1
    assert report['unique_inputs'] == 0


def test_dsv32_decode_fp8_scalar_and_empty_lengths(boundary_list):
    c = parse_dsa_list('dsv32', 'decode', 'fp8', boundary_list)[0]['config']
    c.update(seqlen_k=100)
    rng = random.Random(0)
    assert resolve_cache_seqlens(c) == [int(max(rng.normalvariate(100, 50), 1) + i) for i in range(2)]
    c.update(seqlen_k='', topk_len=[0, 640])
    assert resolve_cache_seqlens(c) == [4096, 4096]


def test_dsv32_decode_int8_plan_rejects_eight_heads(boundary_list):
    line = boundary_list.read_text().splitlines()[0]
    boundary_list.write_text(line.replace('num_heads:64', 'num_heads:8').replace('is_fp8:1', 'kv_dtype:int8'))
    assert 'num_heads' in plan_caselist(boundary_list)['failed'][0]['reason']


def test_dsv32_decode_fp8_includes_noise_and_source_lines(tmp_path, boundary_list):
    path = tmp_path / 'parent.list'
    path.write_text('# header\n\nboundary.list\nwarmup: 50% it/s]\n')
    sources = [r['sources'][0]['source'] for r in plan_caselist(path)['cases']]
    assert len(sources) == 2
    assert [s['line'] for s in sources] == [1, 2]
    assert read_cmds_from_file(path) == [s['text'] for s in sources]
    path.write_text('parent.list\n')
    with pytest.raises(ValueError, match='Recursive'):
        read_cmds_from_file(path)


@pytest.mark.parametrize('execution_mode', ['eager', 'cuda-graph'])
def test_dsv32_decode_fp8_plan_without_site_packages(tmp_path, boundary_list, execution_mode):
    output = tmp_path / 'plan.json'
    result = subprocess.run([sys.executable, '-S', str(BENCH / 'bench_sm80_dsv32_decode_t_sweep.py'),
                             '--caselist', str(boundary_list), '--plan-only', '--case-lines', '1',
                             '--execution-mode', execution_mode, '--include-full-quantized',
                             '--output-modes', '0', '-4096', '4096', '--output', str(output)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert report['completed'] and not report['cases']
    assert report['selection']['test_groups'] == 3
    assert report['execution_mode'] == execution_mode and report['include_full_quantized']
    with output.with_suffix('.csv').open(newline='') as stream:
        assert 'execution_mode' in csv.DictReader(stream).fieldnames


@pytest.mark.parametrize('encoding', ['bf16', 'int8', 'fp8'])
def test_dsv32_decode_replay_checks_all_outputs_and_none(encoding):
    torch = pytest.importorskip('torch')
    from bench_sm80_dsv32_fused_decode import validate_replay
    dtype = {'bf16': torch.bfloat16, 'int8': torch.int8, 'fp8': torch.float8_e4m3fn}[encoding]
    codes = torch.tensor([0., -1., 2.]).to(dtype)
    scales = None if encoding == 'bf16' else torch.tensor([.25])
    lse = torch.tensor([float('inf'), 1.])
    actual = (codes.clone(), None if scales is None else scales.clone(), lse.clone())
    checks = validate_replay(actual, (codes, scales, lse))
    assert len(checks) == 3 and all(check['status'] == 'passed' for check in checks)
    assert checks[0]['dtype'] == str(dtype) and checks[2]['numel'] == 2
    if scales is None:
        assert checks[1]['kind'] == 'None'


@pytest.mark.parametrize('t,h', [(1, 8), (2, 8), (1, 64), (21, 64)])
@pytest.mark.parametrize('encoding', ['bf16', 'fp32', 'int8', 'fp8'])
def test_dsv32_decode_replay_poison_handles_singleton_lse_strides(t, h, encoding):
    torch = pytest.importorskip('torch')
    from bench_sm80_dsv32_fused_decode import poison_replay_output, validate_replay
    dtype = {'bf16': torch.bfloat16, 'fp32': torch.float32, 'int8': torch.int8,
             'fp8': torch.float8_e4m3fn}[encoding]
    # Match ordinary LSE: transpose [T, 1, H] into [T, H, 1].
    reference = torch.arange(t * h).remainder(8).to(dtype).reshape(t, 1, h).transpose(1, 2)
    output = reference.clone()
    assert reference.is_contiguous() and reference.stride(-1) == h
    assert output.is_contiguous() and output.stride(-1) == h
    clean = torch.empty(reference.shape, dtype=dtype).copy_(reference)
    poison_replay_output(output, reference)
    actual = torch.empty(reference.shape, dtype=dtype).copy_(output)
    torch.testing.assert_close(actual.view(-1).view(torch.uint8),
                               clean.view(-1).view(torch.uint8).bitwise_not(), atol=0, rtol=0)
    torch.testing.assert_close(reference.float(), clean.float(), atol=0, rtol=0)
    with pytest.raises(AssertionError):
        validate_replay(output, reference)
    output.copy_(reference)
    assert validate_replay(output, reference)[0]['status'] == 'passed'


@pytest.mark.parametrize('changed', ['codes', 'scale', 'lse', 'none', 'dtype', 'shape', 'arity'])
def test_dsv32_decode_replay_rejects_changed_output(changed):
    torch = pytest.importorskip('torch')
    from bench_sm80_dsv32_fused_decode import validate_replay
    expected = (torch.tensor([1], dtype=torch.int8), torch.tensor([.5]), torch.tensor([2.]), None)
    actual = [None if value is None else value.clone() for value in expected]
    if changed in ('codes', 'scale', 'lse'):
        index = ('codes', 'scale', 'lse').index(changed)
        actual[index] += 1
    elif changed == 'none':
        actual[3] = torch.tensor([0.])
    elif changed == 'dtype':
        actual[0] = actual[0].float()
    elif changed == 'shape':
        actual[1] = actual[1].view(1, 1)
    else:
        actual.pop()
    with pytest.raises(AssertionError):
        validate_replay(tuple(actual), expected)


def test_dsv32_decode_cuda_graph_requires_fixed_inputs(tmp_path):
    pytest.importorskip('torch')
    from bench_sm80_dsv32_fused_decode import measure_variants
    with pytest.raises(ValueError, match='requires fixed inputs'):
        measure_variants({}, 1, 1, execution_mode='cuda-graph')
    with pytest.raises(ValueError, match='unsupported execution mode'):
        measure_variants({}, 1, 1, execution_mode='other')
    result = subprocess.run([sys.executable, str(BENCH / 'bench_sm80_dsv32_fused_decode.py'),
                             '--execution-mode', 'cuda-graph', '--output', str(tmp_path / 'result.json')],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert 'requires --representative-only' in result.stderr


@pytest.mark.parametrize('execution_mode', ['eager', 'cuda-graph'])
@pytest.mark.parametrize('entry', ['sweep', 'representatives'])
def test_dsv32_decode_json_csv_preserve_execution_mode(tmp_path, execution_mode, entry):
    pytest.importorskip('torch')
    from bench_sm80_dsv32_decode_t_sweep import save
    from bench_sm80_dsv32_fused_decode import save_report
    path = tmp_path / 'report.json'
    timing = {f'{timer}_p{pct}_ms': .1 for timer in ('event', 'host') for pct in (50, 95)}
    record = dict(t=1, h=8, k=640, prefix=4000, page=64, access='representative',
                  execution_mode=execution_mode, timings={'fused': timing},
                  graph_checks={'fused': {'status': 'passed'}})
    report = dict(completed=True, execution_mode=execution_mode, cases=[record])
    save_function = save if entry == 'sweep' else save_report
    save_function(path, report)
    assert json.loads(path.read_text()) == report
    with path.with_suffix('.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]['execution_mode'] == execution_mode
    save_function(path, dict(completed=False, execution_mode=execution_mode, cases=[]))
    assert not json.loads(path.read_text())['completed']
    with path.with_suffix('.csv').open(newline='') as stream:
        assert list(csv.DictReader(stream)) == []


def test_dsv32_decode_runtime_failure_clears_previous_success(tmp_path):
    output = tmp_path / 'result.json'
    output.write_text('{"completed": true, "cases": [{"stale": true}]}')
    output.with_suffix('.csv').write_text('variant,p50_us\nstale,1\n')
    result = subprocess.run([sys.executable, '-S', str(BENCH / 'bench_sm80_dsv32_decode_t_sweep.py'),
                             '--execution-mode', 'cuda-graph', '--output', str(output)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and 'torch' in result.stderr
    report = json.loads(output.read_text())
    assert report == dict(completed=False, execution_mode='cuda-graph',
                          include_full_quantized=False, cases=[])
    with output.with_suffix('.csv').open(newline='') as stream:
        assert list(csv.DictReader(stream)) == []


@pytest.mark.parametrize('t,h', [(1, 8), (21, 64)], ids=['splitkv-h8', 'whole-row-h64'])
@pytest.mark.parametrize('encoding', ['int8', 'fp8'], ids=['int8-kv', 'fp8-kv'])
@pytest.mark.parametrize('mode,include_full', [(0, False), (-4096, False), (4096, False),
                                             (-4096, True), (4096, True)],
                         ids=['bf16', 'int8', 'fp8', 'int8-full', 'fp8-full'])
def test_dsv32_decode_quantized_kv_outputs_cuda_graph(t, h, encoding, mode, include_full):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('PPU SM80 required')
    if torch.cuda.get_device_capability() != (8, 0) or not any(
            tag in torch.cuda.get_device_name().lower() for tag in ('ppu', 'zw')):
        pytest.skip('PPU SM80 required')
    from bench_sm80_dsv32_decode_t_sweep import load_runtime, run_output_case
    from sm80_dsv32_fused_decode_utils import make_case, oracle
    load_runtime()
    dtype = torch.int8 if encoding == 'int8' else torch.float8_e4m3fn
    case = make_case(t=t, h=h, k=640, kv_dtype=dtype)
    reference, reference_lse = oracle(case)
    checks = {}
    result = run_output_case(case, reference, reference_lse, 2, 2, mode,
                             execution_mode='cuda-graph', include_full_quantized=include_full,
                             graph_checks=checks)
    expected = {'fused', 'ordinary', 'ordinary_wv', 'full'} if mode == 0 else {
        'fused', 'bf16_then_quantize'}
    if include_full:
        expected.add('full_quantized')
    assert result['execution_mode'] == 'cuda-graph'
    assert set(result['timings']) == set(checks) == expected
    for name, check in checks.items():
        assert check['status'] == 'passed' and check['outputs_poisoned']
        assert check['calls_per_capture'] == check['validation_replays'] == 1
        assert check['side_stream_warmup_calls'] == check['replay_warmup_calls'] == 20
        assert len(check['outputs']) == (3 if mode != 0 or name == 'fused' else 2)
        assert all(output['status'] == 'passed' for output in check['outputs'])
        timing = result['timings'][name]
        assert len(timing['event_ms_rounds']) == len(timing['host_ms_rounds']) == 2
        assert all(value > 0 for value in timing['event_ms_rounds'])


@pytest.mark.parametrize('page', [64, 128])
@pytest.mark.parametrize('encoding', ['int8', 'fp8'])
def test_dsv32_decode_bf16_reference_positions_padding_and_topk(boundary_list, page, encoding):
    torch = pytest.importorskip('torch')
    from sm80_dsv32_fused_decode_utils import oracle
    row = plan_caselist(boundary_list)['cases'][0]
    c = dict(row['config'], block_size=page, kv_dtype=encoding, topk_len=[0, 2048])
    case, mapping = make_list_case(c, device='cpu')
    out, lse = oracle(case)
    assert case.indices.shape == (2, 2048)
    assert case.positions.tolist() == [193, 159]
    assert mapping['valid_counts'] == [0, 160]
    assert torch.count_nonzero(out[0]) == 0
    assert torch.isposinf(lse[0]).all()
    assert torch.isfinite(out[1]).all() and torch.isfinite(lse[1]).all()
    assert case.packed.size(1) == page


@pytest.mark.parametrize('mode,limit', [(-4096, 127), (4096, 448)], ids=['int8', 'fp8'])
def test_dsv32_decode_output_quantization_zero_and_saturation(mode, limit):
    torch = pytest.importorskip('torch')
    values = torch.zeros(2, 1, 4096)
    values[1, 0, :2] = torch.tensor([-2., 2.])
    codes, scales = quantize_channel4096(values, mode)
    assert scales.dtype == torch.float32 and scales.shape == (2, 1, 1)
    torch.testing.assert_close(scales[0, 0, 0], torch.tensor(1e-4 / limit), atol=0, rtol=1e-6)
    torch.testing.assert_close(scales[1, 0, 0], torch.tensor(2. / limit), atol=0, rtol=1e-6)
    assert torch.count_nonzero(codes[0].float()) == 0
    assert codes[1, 0, :2].float().tolist() == [-limit, limit]


def test_merge_caselists_in_first_seen_order(tmp_path, boundary_list):
    a, b = boundary_list.read_text().splitlines()
    second = tmp_path / 'other.list'
    second.write_text('# comment\n' + b + '\n' + a + '\nnew_case\n')
    assert read_unique_cmds(f'{boundary_list}, {second}') == [a, b, 'new_case']
    assert read_unique_cmds(f'{second},{boundary_list}') == [b, a, 'new_case']
    assert read_unique_cmds(f'{boundary_list},{boundary_list}') == [a, b]
    boundary_list.write_text(a + '\n' + a + '\n')
    assert read_cmds_from_file(boundary_list) == read_unique_cmds(str(boundary_list)) == [a, a]
    with pytest.raises(ValueError, match='empty path'):
        read_unique_cmds(f'{boundary_list},,{second}')


def test_dsv32_decode_fp8_multi_file_plan_sources(tmp_path, boundary_list):
    second = tmp_path / 'other.list'
    a, b = boundary_list.read_text().splitlines()
    second.write_text('# comment\n' + a + '\n' + b + '\n')
    output = tmp_path / 'plan.json'
    subprocess.run([sys.executable, '-S', str(BENCH / 'bench_sm80_dsv32_decode_t_sweep.py'),
                    '--caselist', f'{boundary_list}, {second}', '--case-lines', '1', '2',
                    '--plan-only', '--output', str(output)], check=True, timeout=30)
    plan = json.loads(output.read_text())['selection']
    assert (plan['read_lines'], plan['selected_lines'], plan['unique_inputs']) == (4, 3, 2)
    assert (plan['duplicate_inputs'], len(plan['skipped']), len(plan['failed'])) == (1, 1, 0)
    sources = [origin['source'] for origin in plan['cases'][0]['sources']]
    assert [(s['path'], s['line']) for s in sources] == [(str(boundary_list), 1), (str(second), 2)]
    assert sources[0]['sha256'] != sources[1]['sha256']
    assert [r['t'] for r in plan['cases']] == [2, 2]


def test_shell_pipeline_propagates_failure(tmp_path):
    result = run_cmd(f"false | tee {shlex.quote(str(tmp_path / 'out.log'))}")
    assert result.returncode != 0


@pytest.mark.parametrize("arguments,exitcode,message", [
    (["--help"], 0, "--device"),
    ([], 255, "Must give a string a format or a caselist file"),
    (["--device-name", "unused"], 2, "unrecognized arguments"),
])
def test_profiler_cli_arguments(arguments, exitcode, message):
    result = subprocess.run(
        [sys.executable, str(BENCH / "run_flash_mla_perf.py"), *arguments],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == exitcode
    assert message in result.stdout + result.stderr
    if arguments == ["--help"]:
        assert "--device-name" not in result.stdout


@pytest.fixture
def profiler_log(tmp_path):
    path = tmp_path / "metrics.log"
    path.write_text(
        "flash_sparse_prefill_fwd_kernel Device 0\n"
        "gpu__time_duration.sum us 12.5\n"
        "sm__cycles_elapsed.max 100\n"
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed 25\n"
        "lts__t_sector_hit_rate.pct 60\n"
        "dram__throughput.avg.pct_of_peak_sustained_elapsed 70\n"
    )
    return path


def test_profiler_parses_metrics_file(profiler_log):
    cycles, tensor, l2, hbm, inner, duration, _ = read_cycle_from_nculog(profiler_log)
    assert (cycles, tensor, l2, hbm, inner, duration) == (100, 25, 60, 70, 100, 12.5)
    rows = batch_read_cycle_from_nculog(profiler_log, ["kv_dtype:int8"])
    assert rows == [{"case name": "kv_dtype:int8", "op time in us": 12.5,
                     "pmu cycles": 100, "pmu flops util": 25, "pmu hbm util": 70,
                     "pmu l2 util": 60, "get_mla_metadata_kernel": 0}]


@pytest.mark.parametrize("batch", [False, True])
def test_profiler_rejects_empty_metrics(tmp_path, batch):
    path = tmp_path / "empty.log"
    path.write_text("")
    with pytest.raises(RuntimeError):
        if batch:
            batch_read_cycle_from_nculog(path, ["kv_dtype:int8"])
        else:
            read_cycle_from_nculog(path)


def test_profiler_rejects_case_count_mismatch(profiler_log):
    with pytest.raises(RuntimeError, match="returned 1 cases; expected 2"):
        batch_read_cycle_from_nculog(profiler_log, ["kv_dtype:bf16", "kv_dtype:int8"])


def test_profiler_rejects_malformed_metrics(profiler_log):
    profiler_log.write_text(profiler_log.read_text().replace("max 100", "max invalid"))
    with pytest.raises(ValueError):
        batch_read_cycle_from_nculog(profiler_log, ["kv_dtype:int8"])


@pytest.mark.parametrize("status", ["pass", "failed"])
def test_batch_csv_replaces_previous_results(tmp_path, status):
    path = tmp_path / "result.csv"
    path.write_text("case name,status\nstale,pass\n")
    cases = ["kv_dtype:bf16", "kv_dtype:int8"]
    rows = [{"case name": case, "status": status, "detail": "error" if status == "failed" else ""}
            for case in cases]
    _write_batch_profiler_csv(path, rows)
    with path.open(newline="") as stream:
        actual = list(csv.DictReader(stream))
    assert [row["case name"] for row in actual] == cases
    assert all(row["status"] == status for row in actual)
    assert all(row["pmu cycles"] == "" for row in actual)
    assert not list(tmp_path.glob(".profiler-*.csv"))


def test_batch_csv_serialization_failure_preserves_previous_results(tmp_path):
    path = tmp_path / "result.csv"
    previous = "case name,status\nprevious,pass\n"
    path.write_text(previous)
    with pytest.raises(ValueError, match="fields not in fieldnames"):
        _write_batch_profiler_csv(path, [{"unexpected field": "invalid"}])
    assert path.read_text() == previous
    assert not list(tmp_path.glob(".profiler-*.csv"))
