"""Timing, L2 flushing, roofline ceilings, and metadata helpers for benchmarks."""

from __future__ import annotations

import contextlib
import dataclasses
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

import comfy_kitchen as ck


@dataclass
class TimingStats:
    median_us: float
    iqr_us: float
    min_us: float
    samples: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _iqr(values: list[float]) -> float:
    s = sorted(values)
    return _quantile(s, 0.75) - _quantile(s, 0.25)


def _make_stats(values_us: list[float]) -> TimingStats:
    return TimingStats(
        median_us=statistics.median(values_us),
        iqr_us=_iqr(values_us),
        min_us=min(values_us),
        samples=len(values_us),
    )


_L2_FLUSH_BUFFERS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _l2_bytes(device: torch.device) -> int:
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "L2_cache_size", 0) or (64 << 20)


def flush_l2(device: torch.device) -> None:
    """Write over a buffer twice the device's L2 cache to evict prior operands."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    bufs = _L2_FLUSH_BUFFERS.get(idx)
    if bufs is None:
        n_int32 = (2 * _l2_bytes(device)) // 4
        src = torch.randint(-(2**31), 2**31 - 1, (n_int32,), dtype=torch.int32, device=device)
        dst = torch.empty_like(src)
        bufs = (src, dst)
        _L2_FLUSH_BUFFERS[idx] = bufs
    torch.bitwise_not(bufs[0], out=bufs[1])


def _git_info() -> tuple[str, bool]:
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
        )
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return commit, bool(status)
    except Exception:
        return "unknown", False


def measure_host_us(
    fn: Callable[[], Any],
    warmup: int = 3,
    iters: int = 15,
    is_cuda: bool = False,
) -> TimingStats:
    """Measure host issue latency per call (no sync inside the inner batch loop)."""
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()

    # Auto-calibrate batch so each perf_counter sample spans >= 0.5 ms.
    t0 = time.perf_counter()
    fn()
    dt = max(time.perf_counter() - t0, 1e-9)
    if is_cuda:
        torch.cuda.synchronize()
        cap = 32
    else:
        cap = 2000
    batch = max(1, min(cap, int(0.0005 / dt) + 1))

    samples_us: list[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        for _ in range(batch):
            fn()
        elapsed_us = (time.perf_counter() - start) * 1e6 / batch
        if is_cuda:
            torch.cuda.synchronize()
        samples_us.append(elapsed_us)
    return _make_stats(samples_us)


def _capture_cuda_graph(fn: Callable[[], Any], device: torch.device):
    try:
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            fn()
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            fn()
        return graph
    except Exception:
        torch.cuda.synchronize(device)
        return None


def measure_device_us(
    fn: Callable[[], Any],
    warmup: int = 3,
    iters: int = 15,
    l2_cold: bool = True,
    device: torch.device | None = None,
    capture_graph: bool = True,
) -> tuple[TimingStats | None, bool]:
    """Measure isolated GPU device time via CUDA Graph replay behind optional L2 flush."""
    if device is None or device.type != "cuda" or not capture_graph:
        return None, False

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    graph = _capture_cuda_graph(fn, device)
    run = graph.replay if graph is not None else fn
    graphed = graph is not None
    run()
    torch.cuda.synchronize(device)

    beg = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if l2_cold:
            flush_l2(device)
        beg[i].record()
        run()
        end[i].record()
    torch.cuda.synchronize(device)

    values_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(beg, end, strict=True)]
    del graph
    return _make_stats(values_us), graphed


def measure_wall_us(
    fn: Callable[[], Any],
    warmup: int = 3,
    iters: int = 15,
    l2_cold: bool = True,
    device: torch.device | None = None,
) -> TimingStats:
    """Measure single-call wall latency (device + host issue) via CUDA events."""
    if device is None or device.type != "cuda":
        return measure_host_us(fn, warmup=warmup, iters=iters, is_cuda=False)

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    beg = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if l2_cold:
            flush_l2(device)
        torch.cuda.synchronize(device)
        beg[i].record()
        fn()
        end[i].record()
    torch.cuda.synchronize(device)

    values_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(beg, end, strict=True)]
    return _make_stats(values_us)


def measure_ceilings(device: torch.device) -> dict[str, Any]:
    """Measure DRAM bandwidth and BF16 (or FP16) GEMM ceilings on the current CUDA device."""
    if device.type != "cuda":
        return {}

    l2 = _l2_bytes(device)
    buf_bytes = min(512 << 20, max(64 << 20, 8 * l2))
    n = buf_bytes // 4
    a = torch.empty(n, dtype=torch.float32, device=device)
    b = torch.randn(n, dtype=torch.float32, device=device)
    c = torch.randn(n, dtype=torch.float32, device=device)

    copy_stats, _ = measure_device_us(
        lambda a=a, b=b: torch.mul(b, 1.0, out=a),
        warmup=2,
        iters=5,
        l2_cold=True,
        device=device,
    )
    triad_stats, _ = measure_device_us(
        lambda a=a, b=b, c=c: torch.add(b, c, alpha=2.0, out=a),
        warmup=2,
        iters=5,
        l2_cold=True,
        device=device,
    )
    del a, b, c

    copy_gbps = (2 * buf_bytes) / (copy_stats.median_us * 1e-6) / 1e9 if copy_stats else 0.0
    triad_gbps = (3 * buf_bytes) / (triad_stats.median_us * 1e-6) / 1e9 if triad_stats else 0.0
    dram_gbps = max(copy_gbps, triad_gbps)

    gemm_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    best_tflops = 0.0
    for dim in (2048, 4096):
        x = torch.randn(dim, dim, dtype=gemm_dtype, device=device)
        y = torch.randn(dim, dim, dtype=gemm_dtype, device=device)
        o = torch.empty(dim, dim, dtype=gemm_dtype, device=device)
        stats, _ = measure_device_us(
            lambda x=x, y=y, o=o: torch.mm(x, y, out=o),
            warmup=2,
            iters=5,
            l2_cold=True,
            device=device,
        )
        if stats and stats.median_us > 0:
            best_tflops = max(best_tflops, 2.0 * (dim**3) / (stats.median_us * 1e-6) / 1e12)
        del x, y, o

    torch.cuda.empty_cache()
    return {
        "dram_gbps": dram_gbps,
        "copy_gbps": copy_gbps,
        "triad_gbps": triad_gbps,
        "gemm_tflops_bf16": best_tflops,
        "gemm_dtype": str(gemm_dtype).removeprefix("torch."),
    }


def collect_meta(
    device: torch.device,
    l2_mode: str,
    backend_override: str | None,
    run_ceilings: bool,
) -> dict[str, Any]:
    commit, dirty = _git_info()
    backends = {name: bool(info.get("available")) for name, info in ck.list_backends().items()}
    meta: dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "backends": backends,
        "l2_mode": l2_mode,
        "backend_override": backend_override,
        "ck_file": getattr(ck, "__file__", None),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        meta["device_name"] = props.name
        meta["arch"] = f"sm_{props.major}{props.minor}"
        meta["sms"] = props.multi_processor_count
        meta["l2_mib"] = _l2_bytes(device) / float(1 << 20)
        meta["ceilings"] = measure_ceilings(device) if run_ceilings else {}
    else:
        meta["device_name"] = platform.processor() or "CPU"
        meta["arch"] = "cpu"
        meta["sms"] = None
        meta["l2_mib"] = None
        meta["ceilings"] = {}
    return meta


def run_case(
    case: Any,
    device: torch.device,
    *,
    l2_cold: bool,
    warmup: int,
    iters: int,
    backend_override: str | None,
) -> dict[str, Any]:
    """Run a single benchmark case and return its JSON-serializable result dict."""
    if case.device_req == "cuda" and device.type != "cuda":
        return {
            "name": case.name,
            "group": case.group,
            "status": "skipped",
            "reason": "requires CUDA",
        }

    ctx_backend = (
        ck.use_backend(backend_override) if backend_override is not None else contextlib.nullcontext()
    )
    is_cuda = device.type == "cuda"
    fn = None
    try:
        with torch.inference_mode(), ctx_backend:
            fn, bytes_moved, flops = case.setup(device)
            # Smoke call to catch unsupported ops/shapes/backends early.
            fn()
            if is_cuda:
                torch.cuda.synchronize(device)

            host = measure_host_us(fn, warmup=warmup, iters=iters, is_cuda=is_cuda)
            is_registry_only = case.name.startswith("dispatch/registry_")
            dev, graphed = measure_device_us(
                fn,
                warmup=warmup,
                iters=iters,
                l2_cold=l2_cold,
                device=device,
                capture_graph=not is_registry_only,
            )
            wall = measure_wall_us(
                fn,
                warmup=warmup,
                iters=iters,
                l2_cold=l2_cold,
                device=device if not is_registry_only else None,
            )
    except (ck.BackendError, NotImplementedError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        msg = " ".join(str(exc).splitlines()).strip()[:120]
        return {
            "name": case.name,
            "group": case.group,
            "status": "skipped",
            "reason": msg or type(exc).__name__,
        }
    finally:
        del fn
        if is_cuda:
            torch.cuda.empty_cache()

    ref_us = dev.median_us if dev is not None else wall.median_us
    gbps = (bytes_moved / (ref_us * 1e-6) / 1e9) if bytes_moved and ref_us > 0 else None
    tflops = (flops / (ref_us * 1e-6) / 1e12) if flops and ref_us > 0 else None
    host_share = (host.median_us / wall.median_us) if wall.median_us > 0 else None

    return {
        "name": case.name,
        "group": case.group,
        "status": "ok",
        "wall": wall.to_dict(),
        "host": host.to_dict(),
        "device": dev.to_dict() if dev is not None else None,
        "graphed": graphed,
        "host_share": host_share,
        "bytes_moved": bytes_moved,
        "flops": flops,
        "gbps": gbps,
        "tflops": tflops,
    }
