"""
profiler.py
===========
Lightweight GPU profiling harness for the research project.

Captures per-kernel:
  - Wall-clock latency (ms)
  - Throughput (TFLOP/s)
  - Memory bandwidth (GB/s)
  - Arithmetic intensity (FLOP/byte)
  - Estimated tensor core utilisation (%)
  - Hardware utilisation vs roofline peak (%)

Works WITHOUT Nsight Compute for the Python benchmarking pass.
For deeper counter-level profiling, see profiling/nsight_guide.md.
"""

import time
import math
import torch
import pynvml
from dataclasses import dataclass, field
from typing import Optional
from contextlib import contextmanager

# ── GPU device info ───────────────────────────────────────────────────────────

def get_device_info() -> dict:
    """Return key specs of the active CUDA device."""
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU found. Check driver and CUDA installation.")

    dev   = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)

    # Peak FP16 tensor-core throughput (TFLOP/s)
    # RTX 40-series: sm_89, ~165 TFLOP/s FP16 tensor (4090)
    # We compute from SM count × clock × ops/cycle (conservative estimate)
    sm_count      = props.multi_processor_count

    # Get clock rate — try props first, fall back to pynvml, then defaults
    try:
        clock_ghz = props.clock_rate / 1e6          # kHz → GHz
    except AttributeError:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev)
            clock_mhz = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_SM)
            clock_ghz = clock_mhz / 1e3
        except Exception:
            # Fallback: typical RTX 4060 Laptop boost clock
            clock_ghz = 2.37

    # Ada Lovelace: 512 FP16 ops per SM per clock (4th-gen tensor cores)
    peak_fp16_tflops = (sm_count * clock_ghz * 512) / 1e3

    # Peak memory bandwidth (GB/s)
    try:
        mem_bw_gbs = (props.memory_bandwidth if hasattr(props, 'memory_bandwidth')
                      else props.memory_clock_rate * 1e3 * props.memory_bus_width / 8 / 1e9)
    except AttributeError:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev)
            mem_clock_mhz = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_MEM)
            # RTX 4060 Laptop: 128-bit bus
            bus_width = getattr(props, 'memory_bus_width', 128)
            mem_bw_gbs = mem_clock_mhz * 1e6 * 2 * bus_width / 8 / 1e9
        except Exception:
            # Fallback: RTX 4060 Laptop ~256 GB/s
            mem_bw_gbs = 256.0

    return {
        "name"            : props.name,
        "sm_count"        : sm_count,
        "clock_ghz"       : round(clock_ghz, 2),
        "vram_gb"         : round(props.total_memory / 1e9, 1),
        "peak_fp16_tflops": round(peak_fp16_tflops, 1),
        "peak_mem_bw_gbs" : round(mem_bw_gbs, 1),
        "cuda_capability" : f"{props.major}.{props.minor}",
        "compute_arch"    : _arch_name(props.major, props.minor),
    }


def _arch_name(major: int, minor: int) -> str:
    arch_map = {(8, 9): "Ada Lovelace", (8, 6): "Ampere",
                (8, 0): "Ampere", (7, 5): "Turing", (7, 0): "Volta"}
    return arch_map.get((major, minor), f"sm_{major}{minor}")


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class ProfileResult:
    name           : str
    variant        : str          # "baseline" or "optimised"
    latency_ms     : float
    tflops         : float
    bandwidth_gbs  : float
    arith_intensity: float        # FLOP / byte
    hw_util_pct    : float        # % of peak FP16 TFLOP/s
    bw_util_pct    : float        # % of peak memory bandwidth
    bottleneck     : str          # "compute" | "memory" | "balanced"
    extra          : dict = field(default_factory=dict)

    def speedup_over(self, baseline: "ProfileResult") -> float:
        return baseline.latency_ms / self.latency_ms

    def __str__(self) -> str:
        return (
            f"[{self.variant.upper():10s}] {self.name}\n"
            f"  Latency       : {self.latency_ms:8.3f} ms\n"
            f"  Throughput    : {self.tflops:8.3f} TFLOP/s  ({self.hw_util_pct:.1f}% of peak)\n"
            f"  Bandwidth     : {self.bandwidth_gbs:8.1f} GB/s   ({self.bw_util_pct:.1f}% of peak)\n"
            f"  Arith Intens. : {self.arith_intensity:8.2f} FLOP/byte\n"
            f"  Bottleneck    : {self.bottleneck}\n"
        )


# ── Core timing context ───────────────────────────────────────────────────────

@contextmanager
def cuda_timer():
    """Yields elapsed_ms list; populated after context exits."""
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    elapsed = []
    torch.cuda.synchronize()
    start.record()
    try:
        yield elapsed
    finally:
        end.record()
        torch.cuda.synchronize()
        elapsed.append(start.elapsed_time(end))


def benchmark_kernel(
    fn,
    *args,
    warmup: int = 10,
    repeat: int = 50,
    **kwargs
) -> float:
    """
    Measure median latency (ms) of fn(*args, **kwargs) over `repeat` runs
    after `warmup` warm-up iterations.
    """
    # Warm-up
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()

    times = []
    for _ in range(repeat):
        with cuda_timer() as t:
            fn(*args, **kwargs)
        times.append(t[0])

    times.sort()
    # Return median
    return times[len(times) // 2]


# ── Main profiling function ───────────────────────────────────────────────────

def profile(
    name        : str,
    variant     : str,
    fn,
    *args,
    flops       : int,       # total FLOPs for one forward pass
    bytes_moved : int,       # total bytes read + written
    warmup      : int = 10,
    repeat      : int = 50,
    device_info : Optional[dict] = None,
    **kwargs
) -> ProfileResult:
    """
    Profile `fn(*args, **kwargs)` and return a ProfileResult.

    Parameters
    ----------
    name        : Human-readable workload name (e.g. "Attention 512")
    variant     : "baseline" or "optimised"
    fn          : Callable to benchmark
    flops       : Expected FLOPs for one call (used for TFLOP/s)
    bytes_moved : Expected bytes transferred (used for GB/s + roofline)
    warmup      : Warm-up iterations before timing
    repeat      : Timing iterations (median taken)
    device_info : Output of get_device_info(); fetched if None
    """
    if device_info is None:
        device_info = get_device_info()

    lat_ms = benchmark_kernel(fn, *args, warmup=warmup, repeat=repeat, **kwargs)

    lat_s       = lat_ms / 1e3
    tflops      = (flops / 1e12) / lat_s
    bw_gbs      = (bytes_moved / 1e9) / lat_s
    ai          = flops / bytes_moved if bytes_moved > 0 else 0.0

    peak_tflops = device_info["peak_fp16_tflops"]
    peak_bw     = device_info["peak_mem_bw_gbs"]

    hw_util = min((tflops / peak_tflops) * 100, 100.0)
    bw_util = min((bw_gbs / peak_bw) * 100, 100.0)

    # Roofline: compute-bound if AI > ridge point
    ridge = peak_tflops * 1e12 / (peak_bw * 1e9)  # FLOP/byte
    bottleneck = "compute" if ai >= ridge else "memory"

    return ProfileResult(
        name            = name,
        variant         = variant,
        latency_ms      = round(lat_ms, 4),
        tflops          = round(tflops, 4),
        bandwidth_gbs   = round(bw_gbs, 2),
        arith_intensity = round(ai, 3),
        hw_util_pct     = round(hw_util, 2),
        bw_util_pct     = round(bw_util, 2),
        bottleneck      = bottleneck,
    )


# ── Power / VRAM monitoring (optional) ───────────────────────────────────────

class PowerMonitor:
    """
    Sample GPU power draw (W) and VRAM usage (MB) using pynvml.
    Usage:
        mon = PowerMonitor()
        mon.start()
        ... run kernel ...
        watts, vram_mb = mon.stop()
    """
    def __init__(self):
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._avail  = True
        except Exception:
            self._avail  = False

    def read(self):
        if not self._avail:
            return None, None
        try:
            watts   = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            vram_mb = mem_info.used / 1e6
            return watts, vram_mb
        except Exception:
            return None, None

    def shutdown(self):
        if self._avail:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


# ── Pretty summary printer ────────────────────────────────────────────────────

def print_comparison(baseline: ProfileResult, optimised: ProfileResult) -> None:
    speedup   = optimised.speedup_over(baseline)
    tflop_imp = optimised.tflops - baseline.tflops
    util_imp  = optimised.hw_util_pct - baseline.hw_util_pct

    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  Workload : {baseline.name}")
    print(sep)
    print(f"  {'Metric':<24} {'Baseline':>12} {'Optimised':>12} {'Δ':>10}")
    print(f"  {'─'*24} {'─'*12} {'─'*12} {'─'*10}")
    print(f"  {'Latency (ms)':<24} {baseline.latency_ms:>12.3f} {optimised.latency_ms:>12.3f} {speedup:>9.2f}×")
    print(f"  {'Throughput (TFLOP/s)':<24} {baseline.tflops:>12.3f} {optimised.tflops:>12.3f} {tflop_imp:>+10.3f}")
    print(f"  {'HW Util % (peak)':<24} {baseline.hw_util_pct:>11.1f}% {optimised.hw_util_pct:>11.1f}% {util_imp:>+9.1f}%")
    print(f"  {'Bandwidth (GB/s)':<24} {baseline.bandwidth_gbs:>12.1f} {optimised.bandwidth_gbs:>12.1f}")
    print(f"  {'Arith Intensity':<24} {baseline.arith_intensity:>12.2f} {optimised.arith_intensity:>12.2f}")
    print(f"  {'Bottleneck':<24} {baseline.bottleneck:>12} {optimised.bottleneck:>12}")
    print(sep)
    print(f"  Speedup: {speedup:.2f}×  |  HW utilisation gain: {util_imp:+.1f}%")
    print(f"{sep}\n")
