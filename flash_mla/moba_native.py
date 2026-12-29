"""Build the optional SAIL kernels once before graph capture. No Triton dependency."""

from collections import deque
from functools import lru_cache
from pathlib import Path
import fcntl
import hashlib
import os
import subprocess
import tempfile

import torch


@lru_cache(None)
def load_native():
    root = Path(__file__).resolve().parent
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    torch_dir = Path(torch.__file__).parent
    compiler = str(sdk / "bin/clang++")
    cxx = os.environ.get("CXX", "g++")
    cu = root / "moba_native.cu"
    cpp = root / "moba_binding.cpp"
    arch = "--offload-arch=ppu0015"
    build_id = hashlib.sha256(cu.read_bytes() + cpp.read_bytes() + Path(__file__).read_bytes())
    build_id.update((root / "moba_fp8.cuh").read_bytes())
    build_id.update((root / "moba_verify.cuh").read_bytes())
    build_id.update(subprocess.check_output([compiler, "--version"]))
    build_id.update(
        str((torch.__version__, torch_dir, cuda, cxx, sdk, torch._C._GLIBCXX_USE_CXX11_ABI)).encode()
    )
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "moba_ppu"
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = cache / ("moba_fa_ppu_" + build_id.hexdigest() + ".so")
    with (cache / (target.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                obj, lib = Path(tmp) / "device.o", Path(tmp) / "binding.so"
                subprocess.run(
                    [compiler, "-x", "hggc", "-std=c++17", "-O3", "-fPIC", arch, "-c", str(cu), "-o", str(obj)],
                    check=True,
                )
                subprocess.run(
                    [
                        cxx,
                        "-shared",
                        "-std=c++17",
                        "-O2",
                        "-fPIC",
                        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
                        "-I" + str(torch_dir / "include"),
                        "-I" + str(cuda / "include"),
                        str(cpp),
                        str(obj),
                        "-L" + str(torch_dir / "lib"),
                        "-L" + str(sdk / "lib"),
                        "-L" + str(cuda / "lib64"),
                        "-Wl,-rpath," + str(sdk / "lib"),
                        "-lc10",
                        "-lc10_cuda",
                        "-ltorch_cpu",
                        "-lcudart",
                        "-l:libhggcrt.13.0.so",
                        "-o",
                        str(lib),
                    ],
                    check=True,
                )
                os.replace(lib, target)
    torch.ops.load_library(str(target))
    return torch.ops.moba_fa_ppu.run


class MobaPagePool:
    """Reserve physical KV pages in contiguous groups before the first write.

    This is host-side metadata for one exclusive pool of num_pages pages.
    A page holds 64 tokens. Each group is owned by one request until release.
    The last group may have unused space, at most group_pages - 1 pages per
    request. Choose a smaller group for short requests. group_order can specify
    a permutation of physical groups, for example after restoring a free list.

    Call reserve, page_table and release from one scheduler, outside capture.
    Finish all readers and writers before releasing their groups. Share a table
    across layers using identical pool geometry. GPU page tables are snapshots,
    not views into this allocator. No live KV is moved.
    """

    def __init__(self, num_pages, group_pages=128, *, group_order=None):
        if type(num_pages) is not int or type(group_pages) is not int:
            raise TypeError("num_pages and group_pages must be integers")
        if not 0 < group_pages <= num_pages <= 2**31 - 1 or num_pages % group_pages:
            raise ValueError("expected a positive int32 page count divisible by group_pages")
        count = num_pages // group_pages
        if group_order is None:
            group_order = range(count)
        else:
            group_order = list(group_order)
            if (len(group_order) != count or any(type(i) is not int or not 0 <= i < count for i in group_order)
                    or len(set(group_order)) != count):
                raise ValueError("group_order must be a permutation of all group IDs")
        self.group_pages = group_pages
        self._free = deque(group_order)
        self._owners = {}

    @property
    def free_pages(self):
        return len(self._free) * self.group_pages

    def reserve(self, request, tokens):
        """Grow to fit at least tokens, preserving previous assignments on failure."""
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        size = 64 * self.group_pages
        groups = self._owners.get(request, [])
        extra = (tokens + size - 1) // size - len(groups)
        if extra > len(self._free):
            raise MemoryError("insufficient free KV page groups")
        if extra > 0:
            groups.extend(self._free.popleft() for _ in range(extra))
            self._owners[request] = groups

    def release(self, request):
        """Return every group belonging to a completed request."""
        self._free.extend(self._owners.pop(request))

    def page_table(self, requests, *, device="cpu", out=None):
        """Materialize the ordinary int32 [requests, pages] map in request order.

        Includes all reserved pages. Absent groups in shorter rows use -1.
        Attention IDs and positions must address valid, initialized tokens.
        Pass a sufficiently wide contiguous out to update a fixed graph input.
        """
        groups = [self._owners[key] for key in requests]
        if not groups:
            raise ValueError("empty page table")
        width = max(map(len, groups))
        count = len(groups)
        n = self.group_pages
        if out is not None:
            if (out.dtype != torch.int32 or out.ndim != 2 or not out.is_contiguous()
                    or out.shape[0] != count or out.shape[1] < width * n):
                raise ValueError("invalid page table output")
        bases = torch.tensor([row + [-1] * (width - len(row)) for row in groups], dtype=torch.int32, device="cpu")
        pages = bases[:, :, None] * n + torch.arange(n, dtype=torch.int32, device="cpu")
        pages.clamp_min_(-1)
        table = pages.view(count, width * n)
        if out is None:
            return table.to(device)
        out[:, : width * n].copy_(table)
        out[:, width * n :].fill_(-1)
        return out



def write_fp8_kv_cache(key, kv, slots, *, kv_scale=1.0, pages=None):
    """Write BF16 [tokens,256] or [tokens,1,256] into a paged E4M3FN cache.

    kv is [pages,64,256], float8_e4m3fn or uint8 with 16-byte aligned pages.
    By default slots contains physical token slots (int32/int64). With an
    int32 page table, slots are request-relative token positions. Use a 1D
    table for one request or [batch, pages] and equal numbers of input rows
    per request in request-major order. Translation and conversion share a
    kernel. Each valid destination must be unique. Negative or out-of-range
    slots and unavailable pages are skipped. Values are scaled by 1/kv_scale
    and saturated to finite E4M3FN. Use the same positive scalar for all
    writes and reads of this cache. Initialize load_native before capture.
    """
    load_native()
    torch.ops.moba_fa_ppu.write_fp8(key, kv, slots, kv_scale, pages)


class MobaAttention:
    """D256 attention with a paged, tied K/V cache. Reuse on the allocating stream.

    The caller supplies valid zero-based positions, a logical page map and
    [rows,511] history IDs with min(position//4,511) distinct valid blocks
    first. Current-block inclusion is handled by the kernel. KV page pitch
    may exceed the packed page size. The default output is reused by subsequent calls.

    For a [pages,64,256] E4M3FN or uint8 cache, both QK and PV always
    use native FP8. The cache holds K=V divided by kv_scale (default 1).
    For rows <= 16, each split scales probabilities by 448. Longer
    queries start at 28 and recenter before E4M3 saturation. The output
    is BF16. Q uses saturating E4M3 conversion without a query scale.
    A 1D page map describes one request. E4M3FN also accepts a
    contiguous [batch, pages_per_request] int32 page table. The flattened
    rows are request-major, with rows // batch queries per request.
    Positions and history IDs are always relative to the request.
    Both cache types allow 16-byte aligned padding at the end of each page.

    The fp8_qk and fp8_pv flags apply to [pages,64,144] NVFP4 bytes only. The NVFP4 default
    preserves BF16 QK and PV. Experimental fp8_qk=True uses
    E4M3FN Q and K/8 for QK and BF16 V for PV. Q outside [-448,448] is
    clipped. Tiny values may underflow. With both fp8_qk and fp8_pv set,
    the native PPU kernel uses E4M3FN for both matrix multiplies. K and V
    share a rounded E4M3FN tile, with a fixed 1/8 factor. The same probability
    scaling as for direct FP8 applies to the dual FP8 mode.

    Both FP8 modes use FP32 statistics and accumulators by default.
    Up to eight rows (sixteen for direct FP8) use scaled FP16 split
    partials with an FP32 merge. compact_pv=True allows an FP16 PV
    numerator for direct FP8 with at least 512 query rows. The GPU
    recomputes flagged rows with FP32 tile accumulators. Results may
    differ from the default. Compact PV requires 16-byte aligned Q,
    a 256-byte multiple for page pitch and at most 64 GiB of cache.
    Other shapes use the regular path. For larger contiguous pools,
    pass group_pages=pool.group_pages to the call. This is a scheduling
    hint only. All paths read the provided page table.
    Validate the approximation and scale on representative activations.
    """

    def __init__(self, rows, device, *, fp8_qk=False, fp8_pv=False, compact_pv=False):
        if not 1 <= rows <= 1 << 20:
            raise ValueError("invalid query length")
        if fp8_pv and not fp8_qk:
            raise ValueError("fp8_pv requires fp8_qk=True")
        self.fp8_pv = fp8_pv
        self.fp8_qk = fp8_qk
        self.op = load_native()
        self.out = torch.empty((rows, 32, 256), dtype=torch.bfloat16, device=device)
        # 9..16 rows use 8 slices of 4096 FP16 pairs each on raw FP8.
        # Keep the original larger workspace for the other split paths.
        parts = 32 if rows <= 8 else 8 if rows <= 16 else 0
        width = 256 if rows <= 8 else 128
        self.partial = torch.empty((rows * parts, 32, width), dtype=torch.float32, device=device)
        self.stats = torch.empty((rows * parts, 32, 2), dtype=torch.float32, device=device)
        self.retry = torch.empty((rows, 8), dtype=torch.uint8, device=device) if compact_pv and rows >= 512 else None

    def __call__(self, q, kv, pages, blocks, positions, *, out=None, scale=0.0625, kv_scale=1.0, group_pages=1):
        y = self.out if out is None else out
        self.op(
            q, kv, pages, blocks, positions, y, self.partial, self.stats, scale, self.fp8_qk, self.fp8_pv,
            kv_scale, self.retry, group_pages >= 128,
        )
        return y
