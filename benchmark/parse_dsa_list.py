"""Select DSA test cases without importing torch or a device extension."""
import argparse
import hashlib
import json
from pathlib import Path

from sparse_decode_config import parse_case_config, parse_int_list, resolve_cache_seqlens
from utils import read_cmds_from_file, str_to_list

HEAD_DIM = {'dsv32': 576, 'dsv4': 512, 'dsv41': 512}
CACHE_ARCH = {656: 'dsv32', 584: 'dsv4', 528: 'dsv41'}
STAGES = ('prefill', 'decode')
PRECISIONS = ('fp8', 'int8', 'bf16')


def _matches_arch(raw, arch):
    # Untagged D512 shapes can be reused for both V4 layouts.
    tag = raw.get('arch')
    if 'cache_bytes' in raw:
        layout = CACHE_ARCH.get(raw['cache_bytes'])
        if not layout or (tag and layout != tag):
            raise ValueError('Invalid cache_bytes or conflicting arch')
        tag = layout
    if tag is not None and (tag not in HEAD_DIM or HEAD_DIM[tag] != raw['head_dim']):
        raise ValueError('Invalid arch or conflicting head_dim')
    return (tag is None or tag == arch) and raw['head_dim'] == HEAD_DIM[arch]


def _normalize_case(raw):
    config = dict(raw)
    required = ('seqlen_q', 'num_heads', 'num_heads_kv', 'head_dim', 'head_dim_v', 'topk', 'dtype')
    prefill = raw['sparse'] == 'prefill'
    required += ('seqlen_k',) if prefill else ('batch_size', 'causal')
    for key in required:
        if key not in config:
            raise ValueError('Missing field: ' + key)
        if key != 'dtype' and type(config[key]) is not int:
            raise ValueError(key + ' must be an integer')
    if min(config.get('batch_size', 1), config['seqlen_q'], config['topk']) < 1:
        raise ValueError('batch_size, seqlen_q and topk must be positive')
    if prefill:
        return config

    # Decode dtype is the compute type. Packed INT8 also sets the legacy FP8 flag.
    flag = config.get('is_fp8')
    if flag not in (None, 0, 1):
        raise ValueError('is_fp8 must be 0 or 1')
    encoding = config.get('kv_dtype', config['dtype'])
    if 'kv_dtype' not in config and flag is not None:
        encoding = 'fp8' if flag else 'bf16'
    if encoding not in PRECISIONS or (flag is not None and flag != int(encoding != 'bf16')):
        raise ValueError('Invalid kv_dtype or conflicting is_fp8')
    config.update(kv_dtype=encoding, is_fp8=int(encoding != 'bf16'))
    config.setdefault('block_size', 64)
    source_lengths = config.get('seqlen_k')
    if not (isinstance(source_lengths, int) or source_lengths in (None, '', 'null')
            or isinstance(source_lengths, str) and source_lengths.startswith('[')):
        raise ValueError('seqlen_k must be a scalar integer, JSON array or empty')
    lengths = resolve_cache_seqlens(config)
    if len(lengths) != config['batch_size'] or any(type(v) is not int or v < 0 for v in lengths):
        raise ValueError('seqlen_k must contain one nonnegative integer per request')
    config['cache_seqlens'] = lengths
    t = config['batch_size'] * config['seqlen_q']
    for key in ('topk', 'extra_topk'):
        field = key + '_len'
        if key == 'extra_topk' and field not in config:
            continue
        values = parse_int_list(config.get(field))
        if values is None:
            if config.get(field) not in (None, '', 'null'):
                raise ValueError(field + ' must be an array or empty')
        elif len(values) != t or any(type(v) is not int or not 0 <= v <= config[key] for v in values):
            raise ValueError(field + ' must contain T integers in [0,' + key + ']')
        config[field] = values
    return config


def _read_sources(caselist):
    digests = {}
    for filename in str_to_list(str(caselist), str):
        if not filename:
            raise ValueError('--caselist contains an empty path')
        for file, number, text in read_cmds_from_file(filename, with_source=True):
            if file not in digests:
                path = Path(file).resolve()
                digests[file] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            yield dict(digests[file], line=number, text=text)


def parse_dsa_list(arch, stage, precision, caselist=None, *, lines=None):
    """Return matching rows with config, original fields and file/line provenance.

    Select by prefill dtype or decode KV encoding. Keep all origins so the
    benchmark can merge equivalent workloads after deriving additional cases.
    """
    return list(iter_dsa_cases(arch, stage, precision, caselist, lines=lines))


def iter_dsa_cases(arch, stage, precision, caselist=None, *, lines=None, report=None):
    """Stream rows so parser and benchmark diagnostics stay in source order."""
    encodings = (precision,) if isinstance(precision, str) else tuple(precision)
    if arch not in HEAD_DIM or stage not in STAGES or not encodings or not set(encodings) <= set(PRECISIONS):
        raise ValueError('Invalid DSA arch, stage or precision')
    if caselist is None:
        name = 'decode_ep32.caselist' if stage == 'decode' and arch != 'dsv32' else f'dsa_{stage}.list'
        caselist = Path(__file__).with_name(name)
    if report is not None:
        report.update(read_lines=0, skipped=[], failed=[])
    for source in _read_sources(caselist):
        if report is not None:
            report['read_lines'] += 1
        if lines is not None and source['line'] not in lines:
            if report is not None:
                report['skipped'].append(dict(source=source, reason='line filter'))
            continue
        try:
            raw = parse_case_config(source['text'], strict=True)
            if not raw:
                raise ValueError('Missing case fields')
            if raw.get('sparse') != stage:
                reason = 'requires sparse:' + stage
            elif not _matches_arch(raw, arch):
                reason = 'requires arch:' + arch
            else:
                config = _normalize_case(raw)
                field = 'dtype' if stage == 'prefill' else 'kv_dtype'
                if config[field] in encodings:
                    yield dict(config=config, source=source, original=raw)
                    continue
                reason = field + '=' + str(config[field])
            if report is not None:
                report['skipped'].append(dict(source=source, reason=reason, original=raw))
        except (ValueError, KeyError, TypeError) as error:
            if report is None:
                raise ValueError(f"{source['path']}:{source['line']}: {error}") from error
            report['failed'].append(dict(source=source, reason=str(error)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', choices=HEAD_DIM, required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--precision', choices=PRECISIONS, required=True)
    parser.add_argument('--caselist', help='Comma-separated list paths (defaults to the repository cases)')
    print(json.dumps(parse_dsa_list(**vars(parser.parse_args()))))
