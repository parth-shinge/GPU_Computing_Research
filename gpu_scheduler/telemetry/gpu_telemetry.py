"""
gpu_telemetry.py
================
Real-time GPU telemetry collector for Objective 2.

On a real RTX 40-series machine this polls nvidia-smi every `interval`
seconds via subprocess and streams structured telemetry to a queue.
In the sandbox / CI environment it runs in *simulation mode*, generating
statistically representative traces based on workload phase parameters
reported in the literature (Go et al. [12], Netti et al. [34],
Danalis et al. [11]).

Output schema (per GPU, per sample):
  - gpu_id          : int
  - timestamp       : float (Unix epoch)
  - power_w         : float  (Watts)
  - temp_c          : float  (Celsius)
  - util_pct        : float  (SM utilisation %)
  - mem_util_pct    : float  (memory controller utilisation %)
  - sm_clock_mhz    : int
  - mem_clock_mhz   : int
  - flops_tflops    : float  (estimated, derived from util × peak)
  - flops_per_watt  : float
  - phase           : str    (compute / memory / communication / idle)
"""

import subprocess
import threading
import time
import queue
import random
import math
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict
import json

# ---------------------------------------------------------------------------
# RTX 40-series hardware constants (Ada Lovelace)
# From NVIDIA data sheets + Luo et al. [2], Jarmusch et al. [4]
# ---------------------------------------------------------------------------
GPU_SPECS = {
    "RTX4060":  {"peak_tflops_fp16": 136,  "tdp_w": 115, "peak_mem_bw_gbs": 272,  "base_sm_mhz": 1830, "boost_sm_mhz": 2460, "mem_mhz": 8001},
    "RTX4070":  {"peak_tflops_fp16": 218,  "tdp_w": 200, "peak_mem_bw_gbs": 504,  "base_sm_mhz": 1920, "boost_sm_mhz": 2475, "mem_mhz": 10501},
    "RTX4080":  {"peak_tflops_fp16": 320,  "tdp_w": 320, "peak_mem_bw_gbs": 736,  "base_sm_mhz": 2205, "boost_sm_mhz": 2505, "mem_mhz": 11501},
    "RTX4090":  {"peak_tflops_fp16": 330,  "tdp_w": 450, "peak_mem_bw_gbs": 1008, "base_sm_mhz": 2235, "boost_sm_mhz": 2520, "mem_mhz": 10501},
    "H100_SXM": {"peak_tflops_fp16": 3958, "tdp_w": 700, "peak_mem_bw_gbs": 3350, "base_sm_mhz": 1380, "boost_sm_mhz": 1980, "mem_mhz": 2619},
}


@dataclass
class GPUSample:
    gpu_id: int
    timestamp: float
    power_w: float
    temp_c: float
    util_pct: float
    mem_util_pct: float
    sm_clock_mhz: int
    mem_clock_mhz: int
    flops_tflops: float
    flops_per_watt: float
    phase: str                  # compute / memory / communication / idle
    workload: str = "unknown"   # transformer / gnn / stencil / idle
    gpu_model: str = "RTX4090"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Phase transition model
# Based on workload characterisation in Go et al. [12] and Chopper [18]
# ---------------------------------------------------------------------------
PHASE_PROFILES = {
    # workload -> list of (phase_name, duration_s, util_range, mem_util_range, power_frac)
    "transformer": [
        ("compute",       2.0, (70, 90), (30, 55), (0.75, 0.92)),
        ("memory",        1.0, (20, 40), (85, 98), (0.45, 0.65)),
        ("communication", 0.8, (10, 20), (15, 30), (0.30, 0.50)),
        ("compute",       2.0, (75, 92), (28, 52), (0.78, 0.94)),
    ],
    "gnn": [
        ("memory",  1.5, (15, 35), (88, 99), (0.35, 0.55)),
        ("compute", 1.0, (45, 65), (40, 65), (0.55, 0.72)),
        ("memory",  1.2, (12, 30), (90, 99), (0.32, 0.52)),
    ],
    "stencil": [
        ("compute", 1.8, (55, 75), (50, 70), (0.62, 0.80)),
        ("memory",  1.0, (25, 45), (78, 95), (0.42, 0.60)),
        ("compute", 1.8, (58, 78), (48, 68), (0.64, 0.82)),
    ],
    "idle": [
        ("idle", 1.0, (0, 3), (0, 5), (0.05, 0.12)),
    ],
}


class GPUTelemetryCollector:
    """
    Collects GPU telemetry either from real nvidia-smi or simulation.

    Usage
    -----
    collector = GPUTelemetryCollector(gpu_ids=[0,1], model="RTX4090")
    collector.start()
    ...
    samples = collector.drain()   # returns List[GPUSample]
    collector.stop()
    """

    def __init__(
        self,
        gpu_ids: List[int] = None,
        model: str = "RTX4090",
        interval: float = 0.5,
        simulate: bool = None,
    ):
        self.gpu_ids = gpu_ids or [0]
        self.model = model
        self.specs = GPU_SPECS.get(model, GPU_SPECS["RTX4090"])
        self.interval = interval
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._workload_state: Dict[int, dict] = {
            gid: {"workload": "idle", "phase_idx": 0, "phase_elapsed": 0.0}
            for gid in self.gpu_ids
        }

        # Auto-detect whether nvidia-smi is available
        if simulate is None:
            try:
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    timeout=2,
                )
                self.simulate = False
            except Exception:
                self.simulate = True
        else:
            self.simulate = simulate

        print(f"[Telemetry] Mode: {'SIMULATION' if self.simulate else 'REAL nvidia-smi'} | "
              f"GPUs: {self.gpu_ids} | Model: {self.model} | Interval: {self.interval}s")

    # ------------------------------------------------------------------
    def start(self):
        self._stop_event.clear()
        target = self._simulate_loop if self.simulate else self._real_loop
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def drain(self) -> List[GPUSample]:
        samples = []
        while not self._queue.empty():
            try:
                samples.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return samples

    def set_workload(self, gpu_id: int, workload: str):
        """Tell the simulator which workload is running on a GPU."""
        if gpu_id in self._workload_state:
            self._workload_state[gpu_id]["workload"] = workload
            self._workload_state[gpu_id]["phase_idx"] = 0
            self._workload_state[gpu_id]["phase_elapsed"] = 0.0

    # ------------------------------------------------------------------
    # Real nvidia-smi polling
    # ------------------------------------------------------------------
    def _real_loop(self):
        query = (
            "index,power.draw,temperature.gpu,"
            "utilization.gpu,utilization.memory,"
            "clocks.sm,clocks.mem"
        )
        while not self._stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi",
                     f"--query-gpu={query}",
                     "--format=csv,noheader,nounits"],
                    timeout=3,
                ).decode()
                for line in out.strip().split("\n"):
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 7:
                        continue
                    gid = int(parts[0])
                    if gid not in self.gpu_ids:
                        continue
                    power_w = float(parts[1])
                    temp_c = float(parts[2])
                    util_pct = float(parts[3])
                    mem_util_pct = float(parts[4])
                    sm_clock = int(parts[5])
                    mem_clock = int(parts[6])

                    flops = self._estimate_flops(util_pct, sm_clock)
                    fpw = flops / max(power_w, 1.0)
                    phase = self._infer_phase(util_pct, mem_util_pct)
                    state = self._workload_state.get(gid, {})
                    sample = GPUSample(
                        gpu_id=gid,
                        timestamp=time.time(),
                        power_w=power_w,
                        temp_c=temp_c,
                        util_pct=util_pct,
                        mem_util_pct=mem_util_pct,
                        sm_clock_mhz=sm_clock,
                        mem_clock_mhz=mem_clock,
                        flops_tflops=flops,
                        flops_per_watt=fpw,
                        phase=phase,
                        workload=state.get("workload", "unknown"),
                        gpu_model=self.model,
                    )
                    self._queue.put(sample)
            except Exception as e:
                print(f"[Telemetry] nvidia-smi error: {e}")
            time.sleep(self.interval)

    # ------------------------------------------------------------------
    # Simulation loop — generates realistic traces for paper results
    # ------------------------------------------------------------------
    def _simulate_loop(self):
        """
        Simulates GPU telemetry with phase-accurate power/utilisation
        profiles matching published benchmarks.
        """
        thermal_state = {gid: 35.0 for gid in self.gpu_ids}   # ambient start
        THERMAL_TAU = 8.0   # thermal time constant (seconds)

        while not self._stop_event.is_set():
            t = time.time()
            for gid in self.gpu_ids:
                state = self._workload_state[gid]
                workload = state["workload"]
                phases = PHASE_PROFILES.get(workload, PHASE_PROFILES["idle"])
                pidx = state["phase_idx"] % len(phases)
                phase_name, phase_dur, util_r, mem_r, pwr_r = phases[pidx]

                # Advance phase timer
                state["phase_elapsed"] += self.interval
                if state["phase_elapsed"] >= phase_dur:
                    state["phase_elapsed"] = 0.0
                    state["phase_idx"] = (pidx + 1) % len(phases)

                # Sample metrics with small Gaussian noise
                util = random.uniform(*util_r) + random.gauss(0, 1.5)
                util = max(0.0, min(100.0, util))
                mem_util = random.uniform(*mem_r) + random.gauss(0, 2.0)
                mem_util = max(0.0, min(100.0, mem_util))
                pwr_frac = random.uniform(*pwr_r) + random.gauss(0, 0.015)
                pwr_frac = max(0.05, min(1.0, pwr_frac))
                power_w = self.specs["tdp_w"] * pwr_frac

                # SM clock: boost under high util, drop under thermal stress
                temp = thermal_state[gid]
                thermal_throttle = max(0.0, (temp - 83.0) / 20.0)  # 0→1 above 83°C
                util_boost = util / 100.0
                sm_clock = int(
                    self.specs["base_sm_mhz"]
                    + (self.specs["boost_sm_mhz"] - self.specs["base_sm_mhz"])
                    * util_boost
                    * (1.0 - thermal_throttle * 0.4)
                    + random.gauss(0, 15)
                )
                sm_clock = max(self.specs["base_sm_mhz"] // 2, sm_clock)

                mem_clock = self.specs["mem_mhz"] + random.randint(-50, 50)

                # Thermal model: RC circuit toward steady-state
                temp_target = 30.0 + 55.0 * pwr_frac  # ~85°C at TDP
                thermal_state[gid] += (
                    (temp_target - thermal_state[gid]) / THERMAL_TAU
                ) * self.interval
                temp_c = thermal_state[gid] + random.gauss(0, 0.3)

                flops = self._estimate_flops(util, sm_clock)
                fpw = flops / max(power_w, 1.0)

                sample = GPUSample(
                    gpu_id=gid,
                    timestamp=t,
                    power_w=round(power_w, 2),
                    temp_c=round(temp_c, 1),
                    util_pct=round(util, 1),
                    mem_util_pct=round(mem_util, 1),
                    sm_clock_mhz=sm_clock,
                    mem_clock_mhz=mem_clock,
                    flops_tflops=round(flops, 3),
                    flops_per_watt=round(fpw, 4),
                    phase=phase_name,
                    workload=workload,
                    gpu_model=self.model,
                )
                self._queue.put(sample)

            time.sleep(self.interval)

    # ------------------------------------------------------------------
    def _estimate_flops(self, util_pct: float, sm_clock_mhz: int) -> float:
        """
        Estimated achieved TFLOPs/s (FP16, tensor core path).
        Formula: peak × (util/100) × (sm_clock/boost_clock)
        """
        clock_ratio = sm_clock_mhz / self.specs["boost_sm_mhz"]
        return self.specs["peak_tflops_fp16"] * (util_pct / 100.0) * clock_ratio

    @staticmethod
    def _infer_phase(util_pct: float, mem_util_pct: float) -> str:
        if util_pct < 5 and mem_util_pct < 10:
            return "idle"
        if mem_util_pct > util_pct * 1.5 and mem_util_pct > 60:
            return "memory"
        if util_pct < 25 and mem_util_pct < 40:
            return "communication"
        return "compute"


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    collector = GPUTelemetryCollector(gpu_ids=[0, 1], model="RTX4090", interval=0.2)
    collector.set_workload(0, "transformer")
    collector.set_workload(1, "stencil")
    collector.start()
    time.sleep(2.0)
    collector.stop()
    samples = collector.drain()
    print(f"Collected {len(samples)} samples")
    for s in samples[:4]:
        print(f"  GPU{s.gpu_id} | {s.workload:12s} | phase={s.phase:14s} | "
              f"util={s.util_pct:5.1f}% | pwr={s.power_w:6.1f}W | "
              f"temp={s.temp_c:5.1f}°C | {s.flops_tflops:.2f} TFLOPs | "
              f"{s.flops_per_watt:.4f} TF/W")
