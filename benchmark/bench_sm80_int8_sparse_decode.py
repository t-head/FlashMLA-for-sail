"""Paired eager BF16/INT8 decode benchmark; see docs/benchmarks/sm80_int8_sparse_decode.md."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from sm80_int8_sparse_decode_utils import (  # noqa: E402
    PAGE, PREFIXES, SEED, TOPK, error_metrics, invoke_decode,
    make_decode_fixture, reference_decode,
)


def stats(samples):
    values = np.asarray(samples, dtype=np.float64)
    return {
        "min": float(values.min()), "avg": float(values.mean()),
        **{f"p{q}": float(np.quantile(values, q / 100, method="linear"))
           for q in (25, 50, 90, 99)},
        "max": float(values.max()),
    }


def source_info():
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(ROOT), *args],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    paths = ("tests/sm80_int8_sparse_decode_utils.py", "tests/test_sm80_int8_sparse_decode.py",
             "benchmark/bench_sm80_int8_sparse_decode.py")
    # Git metadata is unavailable in an extracted archive.
    status = git("status", "--porcelain")
    return {
        "revision": git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "test_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                        for path in paths},
    }


def init_metadata(flash_mla, fixture):
    metadata, first_calls = {}, {}
    for name in ("original", "dequantized", "packed"):
        cache = getattr(fixture, name)
        meta, _ = flash_mla.get_mla_metadata()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter()
        start.record()
        invoke_decode(flash_mla, fixture.queries[0], cache, fixture.indices[0], meta)
        end.record()
        end.synchronize()
        metadata[name] = meta
        first_calls[name] = {"gpu_ms": start.elapsed_time(end),
                             "host_ms": (time.perf_counter() - wall) * 1000}
    return metadata, first_calls


def check_correctness(flash_mla, fixture, metadata):
    checks = []
    for step in sorted({0, min(499, len(fixture.queries) - 1), len(fixture.queries) - 1}):
        q, indices = fixture.queries[step], fixture.indices[step]
        outputs = {name: invoke_decode(flash_mla, q, getattr(fixture, name), indices, meta)
                   for name, meta in metadata.items()}
        a, al = outputs["original"]
        b, bl = outputs["dequantized"]
        c, cl = outputs["packed"]
        torch.testing.assert_close(c.float(), b.float(), atol=.02, rtol=.02)
        torch.testing.assert_close(cl, bl, atol=.02, rtol=.02)
        # An independent FP32 oracle uses selected KV bytes and four heads.
        ref, ref_lse = reference_decode(q[:, :, :4], fixture.dequantized, indices)
        torch.testing.assert_close(c[:, :, :4].float(), ref, atol=.02, rtol=.02)
        torch.testing.assert_close(cl[:, :4], ref_lse, atol=.02, rtol=.02)
        checks.append({
            "step": step + 1,
            "C_vs_B_output": error_metrics(c, b), "C_vs_B_lse": error_metrics(cl, bl),
            "B_vs_A_output": error_metrics(b, a), "B_vs_A_lse": error_metrics(bl, al),
            "C_vs_A_output": error_metrics(c, a), "C_vs_A_lse": error_metrics(cl, al),
            "oracle_output": error_metrics(c[:, :, :4], ref),
            "oracle_lse": error_metrics(cl[:, :4], ref_lse),
        })
    return checks


def benchmark_pair(flash_mla, fixture, metadata, baseline, rounds):
    bf_name = "original" if baseline == "original" else "dequantized"
    variants = {"bf16": (getattr(fixture, bf_name), metadata[bf_name]),
                "int8": (fixture.packed, metadata["packed"])}
    results = {name: {"gpu_ms": [], "host_ms": []} for name in variants}
    for cache, meta in variants.values():
        for q, indices in zip(fixture.queries[:20], fixture.indices[:20]):
            invoke_decode(flash_mla, q, cache, indices, meta)
    torch.cuda.synchronize()
    for round_id in range(rounds):
        order = ("bf16", "int8") if round_id % 2 == 0 else ("int8", "bf16")
        for name in order:
            cache, meta = variants[name]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            wall = time.perf_counter()
            start.record()
            for q, indices in zip(fixture.queries, fixture.indices):
                invoke_decode(flash_mla, q, cache, indices, meta)
            end.record()
            end.synchronize()
            results[name]["gpu_ms"].append(start.elapsed_time(end))
            results[name]["host_ms"].append((time.perf_counter() - wall) * 1000)
    for result in results.values():
        result["gpu_stats"] = stats(result["gpu_ms"])
        result["host_stats"] = stats(result["host_ms"])
    results["gpu_time_reduction_percent"] = {
        key: (1 - results["int8"]["gpu_stats"][key] / results["bf16"]["gpu_stats"][key]) * 100
        for key in ("avg", "p50")
    }
    return results


def write_results(output, report):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    keys = ("min", "avg", "p25", "p50", "p90", "p99", "max")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prefix", "baseline", "access", "steps", "rounds", "kv", "timer",
                         *keys, "avg_time_reduction_percent", "p50_time_reduction_percent"])
        for case in report["cases"]:
            for baseline, result in case.get("benchmarks", {}).items():
                for dtype in ("bf16", "int8"):
                    for timer in ("gpu", "host"):
                        reductions = result["gpu_time_reduction_percent"]
                        writer.writerow([
                            case["prefix"], baseline, report["args"]["access"],
                            report["args"]["steps"], report["args"]["rounds"], dtype, timer,
                            *(result[dtype][timer + "_stats"][key] for key in keys),
                            reductions["avg"] if dtype == "int8" and timer == "gpu" else "",
                            reductions["p50"] if dtype == "int8" and timer == "gpu" else "",
                        ])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=int, nargs="+", choices=PREFIXES, default=list(PREFIXES))
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--heads", type=int, default=64, choices=(64, 128))
    parser.add_argument("--access", choices=("spread", "fixed"), default="spread")
    parser.add_argument("--baseline", choices=("original", "dequant", "both"), default="original")
    parser.add_argument("--mode", choices=("correctness", "bench"), default="bench")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, required=True, help="JSON path; CSV uses the same stem")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.rounds < 1:
        parser.error("steps and rounds must be positive")
    if args.output.suffix.lower() != ".json":
        parser.error("output must end with .json so JSON and CSV paths are distinct")
    return args


@torch.inference_mode()
def main(argv=None):
    args = parse_args(argv)
    report = {
        "status": "running", "args": {**vars(args), "output": str(args.output)},
        "source": source_info(), "torch": torch.__version__, "cases": [],
        "layout": "512 signed INT8 + 4 FP32 scales + 64 BF16 RoPE = 656 B/token",
        "shape": {"batch": 1, "sq": 1, "hq": args.heads, "hk": 1,
                  "d_qk": 576, "d_v": 512, "page": PAGE, "topk": TOPK},
        "measurement": "ms per steps eager calls; GPU Event includes host launch gaps, "
                       "dequantization, attention and combine; prewarmed, no cache flush; "
                       "generation, packing, indices and first calls excluded; "
                       "linear quantiles over rounds; host wall reported separately",
        "cache_seqlens": "None; sparse calls address physical slots via indices; visible length=prefix+step",
    }
    write_results(args.output, report)
    try:
        device = torch.device(args.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("This benchmark requires an SM80 PPU device")
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise RuntimeError("This benchmark targets SM80 signed INT8 decode")
        # Import the local Python interface after --help/argument validation.
        sys.path.insert(0, str(ROOT))
        import flash_mla
        import flash_mla_cuda
        report.update(device=torch.cuda.get_device_name(device),
                      device_capability=list(torch.cuda.get_device_capability(device)),
                      flash_mla=flash_mla.__file__, flash_mla_cuda=flash_mla_cuda.__file__)
        for prefix in args.prefix:
            case = {"prefix": prefix, "status": "running", "benchmarks": {}}
            report["cases"].append(case)
            write_results(args.output, report)
            fixture = make_decode_fixture(prefix, args.steps, args.heads, args.access,
                                          device, args.seed)
            metadata, case["first_calls"] = init_metadata(flash_mla, fixture)
            case["correctness"] = check_correctness(flash_mla, fixture, metadata)
            case["kv_quantization"] = error_metrics(fixture.dequantized[..., :512],
                                                   fixture.original[..., :512])
            if args.mode == "bench":
                baselines = ("original", "dequant") if args.baseline == "both" else (args.baseline,)
                for baseline in baselines:
                    result = benchmark_pair(flash_mla, fixture, metadata, baseline, args.rounds)
                    case["benchmarks"][baseline] = result
                    print(f"prefix={prefix} baseline={baseline} "
                          f"BF16/INT8 avg={result['bf16']['gpu_stats']['avg']:.3f}/"
                          f"{result['int8']['gpu_stats']['avg']:.3f} ms/{args.steps} calls")
                    write_results(args.output, report)
            case["status"] = "pass"
            write_results(args.output, report)
            del fixture, metadata
        report["status"] = "pass"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        if report["cases"] and report["cases"][-1]["status"] == "running":
            report["cases"][-1]["status"] = "failed"
        raise
    finally:
        write_results(args.output, report)


if __name__ == "__main__":
    main()
