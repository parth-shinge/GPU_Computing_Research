"""
workload_runner.py
==================
Simulates execution of the three target workloads on GPU(s).

In simulation mode: models execution time, power draw, and memory
usage consistent with published benchmarks and profiling data.

On real hardware: would call the actual CUDA kernels from Objective 1
via subprocess or torch.

Workload models
---------------
Transformer attention (FlashAttention-3 baseline + our optimised):
  - Profiled insight: HBM-bandwidth-bound for seq_len > 1024
  - Peak achieved: 840 TFLOPs/s BF16 (Shah et al. [6])
  - Baseline (unfused): ~25% utilisation → optimised: ~82%

GNN sparse (FTC-GNN / SparseWeaver):
  - Irregular memory access → warp divergence key bottleneck
  - Tensor core-collaborative: 4.9× over DGL (Wu [16])
  - Baseline scatter-gather: ~15% util → optimised: ~63%

HPC stencil (tiled, cache-oblivious):
  - Memory-bandwidth-bound for large grids
  - Tiled version: ~68% compute utilisation
  - Filipovic et al. [37]: 1.4× over single-stage tuning
"""

import time
import random
import math
from dataclasses import dataclass
from typing import List, Optional
from enum import Enum


class WorkloadType(Enum):
    TRANSFORMER = "transformer"
    GNN         = "gnn"
    STENCIL     = "stencil"


@dataclass
class WorkloadResult:
    workload:       str
    variant:        str        # "baseline" or "optimised"
    gpu_model:      str
    exec_time_s:    float
    avg_power_w:    float
    peak_power_w:   float
    avg_temp_c:     float
    gpu_util_pct:   float
    mem_util_pct:   float
    achieved_tflops: float
    peak_tflops:    float
    utilisation_pct: float     # achieved / peak
    energy_j:       float
    flops_per_watt: float
    mem_bw_gbs:     float      # achieved memory bandwidth
    peak_mem_bw_gbs: float
    mem_bw_pct:     float
    dvfs_level:     str
    notes:          str = ""


# ── Hardware specs reference ──────────────────────────────────────────────────

GPU_SPECS = {
    "RTX4090": {
        "peak_fp16_tflops": 330.0,
        "tdp_w": 450.0,
        "idle_w": 25.0,
        "peak_mem_bw_gbs": 1008.0,
        "vram_gb": 24.0,
    },
    "RTX4080": {
        "peak_fp16_tflops": 320.0,
        "tdp_w": 320.0,
        "idle_w": 18.0,
        "peak_mem_bw_gbs": 736.0,
        "vram_gb": 16.0,
    },
    "RTX4070": {
        "peak_fp16_tflops": 218.0,
        "tdp_w": 200.0,
        "idle_w": 15.0,
        "peak_mem_bw_gbs": 504.0,
        "vram_gb": 12.0,
    },
    "RTX4060": {
        "peak_fp16_tflops": 136.0,
        "tdp_w": 115.0,
        "idle_w": 10.0,
        "peak_mem_bw_gbs": 272.0,
        "vram_gb": 8.0,
    },
}

# DVFS performance/power fractions
DVFS_PERF = {
    "max":  (1.00, 1.00),
    "high": (0.90, 0.82),
    "mid":  (0.78, 0.63),
    "low":  (0.62, 0.46),
    "idle": (0.10, 0.08),
}


# ── Transformer Attention Workload ────────────────────────────────────────────

class TransformerWorkload:
    """
    Models FlashAttention baseline vs tiled/tensor-core optimised.

    Key profiling insight (Shah et al. [6]):
      Standard attention is HBM-bound. Tiling within SRAM eliminates
      redundant HBM reads/writes, converting bandwidth pressure to
      compute throughput utilisation.
    """
    NAME = "Transformer Attention"
    # Config: batch=8, heads=32, seq_len=2048, head_dim=128
    BATCH, HEADS, SEQ, DIM = 8, 32, 2048, 128

    # Baseline (unfused): memory-bound → low util, high BW pressure
    BASELINE = {
        "util_pct":      (22, 28),    # wasted waiting for HBM
        "mem_util_pct":  (87, 96),
        "power_frac":    (0.48, 0.60),
        "mem_bw_frac":   (0.82, 0.92),
        "exec_scale":    1.00,
        "notes": "Unfused Q@K and softmax@V — HBM round-trip bottleneck",
    }
    # Optimised (FlashAttention-3 style): tiled, warp-specialised
    OPTIMISED = {
        "util_pct":      (80, 87),
        "mem_util_pct":  (40, 55),    # SRAM tiling avoids HBM
        "power_frac":    (0.82, 0.94),
        "mem_bw_frac":   (0.25, 0.38),
        "exec_scale":    0.29,         # ~3.4× faster
        "notes": "SRAM tiling + warp specialisation + TMA async — compute-bound",
    }

    def run(
        self,
        variant: str = "baseline",
        gpu_model: str = "RTX4090",
        dvfs_level: str = "max",
    ) -> WorkloadResult:
        specs  = GPU_SPECS.get(gpu_model, GPU_SPECS["RTX4090"])
        cfg    = self.BASELINE if variant == "baseline" else self.OPTIMISED
        dperf, dpow = DVFS_PERF.get(dvfs_level, (1.0, 1.0))

        # Execution time model
        # FLOPs = 4 * B * H * S^2 * D (QK^T + softmax + V)
        total_flops = 4 * self.BATCH * self.HEADS * self.SEQ**2 * self.DIM
        baseline_throughput = specs["peak_fp16_tflops"] * 1e12 * 0.25  # baseline util ~25%
        base_time = total_flops / baseline_throughput
        exec_time = base_time * cfg["exec_scale"] / dperf

        # Power
        pwr_frac = random.uniform(*cfg["power_frac"]) * dpow
        avg_power = specs["tdp_w"] * pwr_frac
        peak_power = avg_power * 1.08

        # Utilisation
        util = random.uniform(*cfg["util_pct"])
        mem_util = random.uniform(*cfg["mem_util_pct"])

        # Achieved TFLOPS
        achieved_tf = specs["peak_fp16_tflops"] * (util / 100) * dperf
        mem_bw = specs["peak_mem_bw_gbs"] * random.uniform(*cfg["mem_bw_frac"])

        # Thermal estimate (simple)
        temp = 38 + 42 * pwr_frac + random.gauss(0, 1.5)

        # Energy
        energy_j = avg_power * exec_time

        return WorkloadResult(
            workload=self.NAME,
            variant=variant,
            gpu_model=gpu_model,
            exec_time_s=round(exec_time, 4),
            avg_power_w=round(avg_power, 1),
            peak_power_w=round(peak_power, 1),
            avg_temp_c=round(temp, 1),
            gpu_util_pct=round(util, 1),
            mem_util_pct=round(mem_util, 1),
            achieved_tflops=round(achieved_tf, 2),
            peak_tflops=specs["peak_fp16_tflops"],
            utilisation_pct=round(util, 1),
            energy_j=round(energy_j, 3),
            flops_per_watt=round(achieved_tf / max(avg_power, 1), 4),
            mem_bw_gbs=round(mem_bw, 1),
            peak_mem_bw_gbs=specs["peak_mem_bw_gbs"],
            mem_bw_pct=round(100 * mem_bw / specs["peak_mem_bw_gbs"], 1),
            dvfs_level=dvfs_level,
            notes=cfg["notes"],
        )


# ── GNN Sparse Workload ───────────────────────────────────────────────────────

class GNNWorkload:
    """
    Models GNN sparse operation: baseline SpMM vs tensor-core optimised.

    Key profiling insight (Wu [16], Chen et al. [17], Jeong et al. [14]):
      Irregular graph adjacency → warp divergence, poor occupancy.
      Dense reformulation via SparseWeaver / FTC-GNN enables tensor cores.
    """
    NAME = "GNN Sparse SpMM"
    # Config: graph with 1M nodes, 10M edges, feature_dim=256

    BASELINE = {
        "util_pct":      (12, 20),    # warp divergence kills occupancy
        "mem_util_pct":  (88, 98),    # irregular HBM access
        "power_frac":    (0.32, 0.48),
        "mem_bw_frac":   (0.70, 0.88),
        "exec_scale":    1.00,
        "notes": "cuSPARSE scatter-gather — severe warp divergence",
    }
    OPTIMISED = {
        "util_pct":      (58, 68),    # tensor core utilised
        "mem_util_pct":  (55, 72),
        "power_frac":    (0.62, 0.78),
        "mem_bw_frac":   (0.42, 0.58),
        "exec_scale":    0.21,         # ~4.8× faster (matches Wu [16] 4.9×)
        "notes": "Dense reformulation + tensor cores + GRE reordering",
    }

    def run(
        self,
        variant: str = "baseline",
        gpu_model: str = "RTX4090",
        dvfs_level: str = "max",
    ) -> WorkloadResult:
        specs = GPU_SPECS.get(gpu_model, GPU_SPECS["RTX4090"])
        cfg   = self.BASELINE if variant == "baseline" else self.OPTIMISED
        dperf, dpow = DVFS_PERF.get(dvfs_level, (1.0, 1.0))

        base_time = 3.5   # baseline execution seconds (calibrated)
        exec_time = base_time * cfg["exec_scale"] / dperf

        pwr_frac  = random.uniform(*cfg["power_frac"]) * dpow
        avg_power = specs["tdp_w"] * pwr_frac
        peak_power = avg_power * 1.06

        util     = random.uniform(*cfg["util_pct"])
        mem_util = random.uniform(*cfg["mem_util_pct"])
        achieved_tf = specs["peak_fp16_tflops"] * (util / 100) * dperf
        mem_bw   = specs["peak_mem_bw_gbs"] * random.uniform(*cfg["mem_bw_frac"])
        temp     = 35 + 40 * pwr_frac + random.gauss(0, 1.2)
        energy_j = avg_power * exec_time

        return WorkloadResult(
            workload=self.NAME,
            variant=variant,
            gpu_model=gpu_model,
            exec_time_s=round(exec_time, 4),
            avg_power_w=round(avg_power, 1),
            peak_power_w=round(peak_power, 1),
            avg_temp_c=round(temp, 1),
            gpu_util_pct=round(util, 1),
            mem_util_pct=round(mem_util, 1),
            achieved_tflops=round(achieved_tf, 2),
            peak_tflops=specs["peak_fp16_tflops"],
            utilisation_pct=round(util, 1),
            energy_j=round(energy_j, 3),
            flops_per_watt=round(achieved_tf / max(avg_power, 1), 4),
            mem_bw_gbs=round(mem_bw, 1),
            peak_mem_bw_gbs=specs["peak_mem_bw_gbs"],
            mem_bw_pct=round(100 * mem_bw / specs["peak_mem_bw_gbs"], 1),
            dvfs_level=dvfs_level,
            notes=cfg["notes"],
        )


# ── HPC Stencil Workload ──────────────────────────────────────────────────────

class StencilWorkload:
    """
    Models 3D 7-point stencil: baseline naïve vs cache-tiled optimised.

    Key profiling insight (Filipovic et al. [37]):
      Naïve stencil stalls on L2/HBM. Tiling + register reuse converts
      to roofline compute-bound regime for moderate stencil radius.
    """
    NAME = "HPC 3D Stencil"
    # Config: 512^3 grid, 7-point stencil, float32, 50 iterations

    BASELINE = {
        "util_pct":      (30, 42),    # global mem stalls
        "mem_util_pct":  (82, 95),
        "power_frac":    (0.52, 0.68),
        "mem_bw_frac":   (0.75, 0.90),
        "exec_scale":    1.00,
        "notes": "Naïve global-memory stencil — L2 thrashing",
    }
    OPTIMISED = {
        "util_pct":      (63, 72),    # tiled, register-cache reuse
        "mem_util_pct":  (45, 60),
        "power_frac":    (0.70, 0.84),
        "mem_bw_frac":   (0.40, 0.55),
        "exec_scale":    0.58,         # ~1.72× faster
        "notes": "3D shared-memory tiling + register reuse + prefetch",
    }

    def run(
        self,
        variant: str = "baseline",
        gpu_model: str = "RTX4090",
        dvfs_level: str = "max",
    ) -> WorkloadResult:
        specs = GPU_SPECS.get(gpu_model, GPU_SPECS["RTX4090"])
        cfg   = self.BASELINE if variant == "baseline" else self.OPTIMISED
        dperf, dpow = DVFS_PERF.get(dvfs_level, (1.0, 1.0))

        base_time = 3.8
        exec_time = base_time * cfg["exec_scale"] / dperf

        pwr_frac  = random.uniform(*cfg["power_frac"]) * dpow
        avg_power = specs["tdp_w"] * pwr_frac
        peak_power = avg_power * 1.05

        util     = random.uniform(*cfg["util_pct"])
        mem_util = random.uniform(*cfg["mem_util_pct"])
        achieved_tf = specs["peak_fp16_tflops"] * (util / 100) * dperf
        mem_bw   = specs["peak_mem_bw_gbs"] * random.uniform(*cfg["mem_bw_frac"])
        temp     = 36 + 44 * pwr_frac + random.gauss(0, 1.0)
        energy_j = avg_power * exec_time

        return WorkloadResult(
            workload=self.NAME,
            variant=variant,
            gpu_model=gpu_model,
            exec_time_s=round(exec_time, 4),
            avg_power_w=round(avg_power, 1),
            peak_power_w=round(peak_power, 1),
            avg_temp_c=round(temp, 1),
            gpu_util_pct=round(util, 1),
            mem_util_pct=round(mem_util, 1),
            achieved_tflops=round(achieved_tf, 2),
            peak_tflops=specs["peak_fp16_tflops"],
            utilisation_pct=round(util, 1),
            energy_j=round(energy_j, 3),
            flops_per_watt=round(achieved_tf / max(avg_power, 1), 4),
            mem_bw_gbs=round(mem_bw, 1),
            peak_mem_bw_gbs=specs["peak_mem_bw_gbs"],
            mem_bw_pct=round(100 * mem_bw / specs["peak_mem_bw_gbs"], 1),
            dvfs_level=dvfs_level,
            notes=cfg["notes"],
        )


def run_all_workloads(gpu_model: str = "RTX4090", n_runs: int = 5) -> List[WorkloadResult]:
    """Run all three workloads × both variants × n_runs repetitions."""
    runners = [TransformerWorkload(), GNNWorkload(), StencilWorkload()]
    results = []
    for runner in runners:
        for variant in ["baseline", "optimised"]:
            for _ in range(n_runs):
                results.append(runner.run(variant=variant, gpu_model=gpu_model))
    return results
