"""Check and time the complete native FP8 Mega prefill API."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import flash_mla_cuda
from flash_mla.fused_norm_rope_attn_rope_cast import prefill

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_mega_fp8_prefill import check, make_case, reference


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--heads", type=int, choices=(64, 128), default=64)
    parser.add_argument("--topk", type=int, default=640)
    parser.add_argument("--kv-rows", type=int, default=69759)
    parser.add_argument("--peak-tflops", type=float, help="Single-device dense FP8 peak")
    args = parser.parse_args()
    if min(args.tokens, args.kv_rows) < 1 or not 1 <= args.topk <= 2176:
        parser.error("tokens and kv-rows must be positive; topk must be in [1, 2176]")
    if args.peak_tflops is not None and not 0 < args.peak_tflops < float("inf"):
        parser.error("peak-tflops must be finite and positive")
    torch.set_num_threads(1)
    q, call = make_case(tokens=args.tokens, heads=args.heads, width=args.topk,
                        rows=args.kv_rows, channelwise=True)
    selected = torch.tensor(sorted({0, min(1, args.tokens - 1), min(2, args.tokens - 1),
                                    args.tokens // 2, args.tokens - 1}))
    check(prefill(**call), reference(q, call, selected), args.heads, selected)
    for _ in range(8):
        prefill(**call)
    torch.cuda.synchronize()
    records = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        enqueue_start = time.perf_counter()
        for _ in range(20):
            prefill(**call)
        enqueue_ms = (time.perf_counter() - enqueue_start) * 1000 / 20
        end.record()
        end.synchronize()
        records.append(dict(device_ms=start.elapsed_time(end) / 20, host_enqueue_ms=enqueue_ms))
    median_ms = statistics.median(row["device_ms"] for row in records)
    flops = 4 * args.tokens * args.heads * args.topk * 512
    binary = Path(flash_mla_cuda.__file__)
    result = dict(shape=dict(tokens=args.tokens, heads=args.heads, dim=512,
                             topk=args.topk, kv_rows=args.kv_rows),
                  device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  scope="Complete eager API; warm prepared inputs; 8 warmups, 7 trials, 20 calls/trial",
                  correctness="Selected rows against independent quantized-operand FP64 reference",
                  records=records, median_ms=median_ms, nominal_flops=flops,
                  host_fraction_max=max(row["host_enqueue_ms"] / row["device_ms"] for row in records),
                  dense_fp8_peak_tflops=args.peak_tflops,
                  mfu_pct=None if args.peak_tflops is None else flops / (median_ms * 1e7 * args.peak_tflops))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
