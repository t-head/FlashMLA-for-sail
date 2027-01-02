"""CPU-only checks for single and consecutive ACU/NCU decode reports."""

import re
import runpy
from pathlib import Path

import pytest


profiler = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmark/utils.py"))
META = "get_mla_metadata_kernel"
LONG = "v32_h64_head_split_long_kernel"
SPLIT = "v32_h64_head_split_kernel"
COMBINE = "v32_h64_head_split_combine"


def kernel(name, cycles):
    return f"""{name} (1,1,1)x(32,1,1), Device 0
ce__cycles_elapsed.max cycle {cycles}
cu__we_pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed % {cycles}
l2__requests_hit_rate.pct % 50
ppu__dram_throughput.avg.pct_of_peak_sustained_elapsed % 10
ppu__time_duration.sum nsecond {cycles * 1000}
"""


@pytest.mark.parametrize("prefix", ["", "flashmla::dsa::hs64::v32_split::"])
def test_head_split_tail(tmp_path, prefix):
    for name in (LONG, SPLIT, COMBINE):
        assert re.search(profiler["_KERNEL_FILTER"], name)
    path = tmp_path / "profile.log"
    mixed = (kernel(META, 5) + kernel(prefix + LONG, 40)
             + kernel(prefix + SPLIT, 12) + kernel(prefix + COMBINE, 3))
    path.write_text(mixed)
    total, tc, _, _, inner, duration, details = profiler["read_cycle_from_nculog"](path)
    assert (total, inner, duration, tc, len(details)) == (60, 52, 52, 40, 4)

    # Split-only, mixed and direct launches must each produce one row.
    path.write_text(kernel(META, 4) + kernel(SPLIT, 7) + kernel(COMBINE, 2) + mixed
                    + kernel("get_mla_uniform_sparse_metadata_kernel", 6)
                    + kernel("flash_sparse_decode_fwd_kernel", 21))
    rows = profiler["batch_read_cycle_from_nculog"](path, ["split", "mixed", "direct"])
    assert [(r["case name"], r["pmu cycles"], r["op time in us"],
             r["get_mla_metadata_kernel"], r["pmu flops util"]) for r in rows] == [
        ("split", 9, 9, 4, 7), ("mixed", 55, 55, 5, 40), ("direct", 21, 21, 6, 21),
    ]


def test_head_split_shared_combine(tmp_path):
    path = tmp_path / "profile.log"
    h128 = "v32_h128_head_split_long_w8_kernel"
    assert re.search(profiler["_KERNEL_FILTER"], h128)
    path.write_text(kernel(META, 4) + kernel(h128, 9) + kernel(COMBINE, 2))
    row, = profiler["batch_read_cycle_from_nculog"](path, ["H128"])
    assert (row["pmu cycles"], row["op time in us"]) == (11, 11)


def test_missing_split_combine(tmp_path):
    path = tmp_path / "profile.log"
    path.write_text(kernel(META, 4) + kernel(LONG, 10) + kernel(SPLIT, 8))
    with pytest.raises(RuntimeError, match="Missing head-split combine"):
        profiler["read_cycle_from_nculog"](path)
    with pytest.raises(RuntimeError, match="Missing head-split combine"):
        profiler["batch_read_cycle_from_nculog"](path, ["mixed"])
