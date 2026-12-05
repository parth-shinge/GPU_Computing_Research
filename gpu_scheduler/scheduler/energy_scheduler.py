"""
energy_scheduler.py  [FIXED]
===================
Objective 2 — Energy-Aware Multi-GPU Scheduling Framework

Fixes applied vs original:
  FIX-1: DEADLOCK — schedule_step() held _lock then called complete_task()
          which also acquired _lock (non-reentrant). Fixed by using
          threading.RLock() (reentrant) instead of threading.Lock().
  FIX-2: statistics.mean([]) raises StatisticsError on empty list.
          All mean() calls now guarded with `if <list> else default`.
  FIX-3: get_metrics() avg_latency computation guarded against empty list.

Design is motivated by:
  - Go et al. [12]  — power/perf/thermal co-characterisation
  - Danalis et al. [11] — V-FORGE frequency management
  - Kurzynski et al. [19] — two-stage GPU power prediction
  - Al-Dhubhani et al. [9] — ML-based scheduling survey
  - Ben-Itzhak et al. [28] — heterogeneous energy models

Scheduling policy: Priority-score composite
    score = α × (1 - thermal_stress)
          + β × flops_per_watt_norm
          + γ × slo_headroom
    where α + β + γ = 1 (configurable weights)
"""

import time
import heapq
import threading
import random
import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum

# ── Workload definitions ──────────────────────────────────────────────────────

class WorkloadType(Enum):
    TRANSFORMER = "transformer"
    GNN         = "gnn"
    STENCIL     = "stencil"
    IDLE        = "idle"

# Expected execution time (seconds) at full GPU utilisation — from profiling
WORKLOAD_BASELINE = {
    WorkloadType.TRANSFORMER: {"exec_s": 4.5, "mem_gb": 8.0,  "slo_s": 6.0},
    WorkloadType.GNN:         {"exec_s": 3.2, "mem_gb": 4.5,  "slo_s": 5.0},
    WorkloadType.STENCIL:     {"exec_s": 3.6, "mem_gb": 3.0,  "slo_s": 5.5},
    WorkloadType.IDLE:        {"exec_s": 0.0, "mem_gb": 0.0,  "slo_s": 9e9},
}

# DVFS frequency levels available on RTX 40-series (MHz)
# nvidia-smi -lgc <min>,<max>  to lock clocks
DVFS_LEVELS = {
    "max":  {"sm_mhz": 2520, "power_frac": 1.00, "perf_frac": 1.00},
    "high": {"sm_mhz": 2100, "power_frac": 0.82, "perf_frac": 0.90},
    "mid":  {"sm_mhz": 1650, "power_frac": 0.63, "perf_frac": 0.78},
    "low":  {"sm_mhz": 1200, "power_frac": 0.46, "perf_frac": 0.62},
    "idle": {"sm_mhz":  600, "power_frac": 0.08, "perf_frac": 0.10},
}

TEMP_THROTTLE_C   = 83.0
TEMP_CRITICAL_C   = 90.0
TEMP_HYSTERESIS_C = 5.0


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class Task:
    task_id:       int
    workload_type: WorkloadType
    submit_time:   float = field(default_factory=time.time)
    priority:      int   = 1
    deadline:      float = None

    # Set at dispatch
    gpu_id:        int   = -1
    start_time:    float = None
    end_time:      float = None
    dvfs_level:    str   = "max"
    energy_joules: float = 0.0
    slo_met:       bool  = None

    def __lt__(self, other: "Task") -> bool:
        """Tiebreaker for heapq when priority and submit_time are equal."""
        return self.task_id < other.task_id

    def slo_headroom(self, now: float = None) -> float:
        if self.deadline is None:
            return float("inf")
        return self.deadline - (now or time.time())

    def latency(self) -> Optional[float]:
        if self.start_time is not None and self.end_time is not None:
            return self.end_time - self.start_time
        return None


@dataclass
class GPUState:
    gpu_id:         int
    model:          str  = "RTX4090"
    current_task:   Optional[Task] = None
    dvfs_level:     str  = "max"
    util_history:   deque = field(default_factory=lambda: deque(maxlen=20))
    power_history:  deque = field(default_factory=lambda: deque(maxlen=20))
    temp_history:   deque = field(default_factory=lambda: deque(maxlen=20))
    fpw_history:    deque = field(default_factory=lambda: deque(maxlen=20))
    total_energy_j: float = 0.0
    total_tasks:    int   = 0
    slo_violations: int   = 0
    phase_counters: Dict[str, int] = field(default_factory=lambda: {
        "compute": 0, "memory": 0, "communication": 0, "idle": 0
    })

    # ── FIX-2: all mean() calls guarded ──────────────────────────────────
    @property
    def avg_util(self) -> float:
        return statistics.mean(self.util_history) if self.util_history else 0.0

    @property
    def avg_power(self) -> float:
        return statistics.mean(self.power_history) if self.power_history else 0.0

    @property
    def avg_temp(self) -> float:
        return statistics.mean(self.temp_history) if self.temp_history else 30.0

    @property
    def avg_fpw(self) -> float:
        return statistics.mean(self.fpw_history) if self.fpw_history else 0.0

    @property
    def thermal_stress(self) -> float:
        t = self.avg_temp
        return max(0.0, min(1.0, (t - 50.0) / (TEMP_CRITICAL_C - 50.0)))

    @property
    def is_busy(self) -> bool:
        return self.current_task is not None


# ── Core Scheduler ────────────────────────────────────────────────────────────

class EnergyAwareScheduler:
    """
    Dynamic energy-aware multi-GPU scheduler.

    FIX-1: Uses threading.RLock() (reentrant lock) instead of threading.Lock()
    so that schedule_step() and complete_task() can both acquire the lock
    without deadlocking when called from the same thread (as in run_benchmark).
    """

    def __init__(
        self,
        gpu_ids:     List[int],
        gpu_model:   str   = "RTX4090",
        alpha:       float = 0.30,
        beta:        float = 0.40,
        gamma:       float = 0.30,
        enable_dvfs: bool  = True,
    ):
        assert abs(alpha + beta + gamma - 1.0) < 1e-9, "Weights must sum to 1"
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma
        self.enable_dvfs = enable_dvfs

        self.gpu_states: Dict[int, GPUState] = {
            gid: GPUState(gpu_id=gid, model=gpu_model)
            for gid in gpu_ids
        }

        self._task_queue: List[Tuple[int, float, Task]] = []
        self._completed:  List[Task] = []
        self._task_counter = 0
        # FIX-1: RLock is reentrant — safe to acquire from same thread multiple times
        self._lock = threading.RLock()

        # Normalisation reference for FLOPS/Watt scoring
        # RTX4090: ~330 TFLOPs / 450W ≈ 0.73 TF/W at peak util
        self._fpw_ref = 0.73

        print(f"[Scheduler] Init | GPUs: {gpu_ids} | Model: {gpu_model}")
        print(f"[Scheduler] Weights: α={alpha} (thermal) β={beta} (efficiency) γ={gamma} (SLO)")

    # ------------------------------------------------------------------
    def submit_task(self, workload_type: WorkloadType, priority: int = 1) -> Task:
        with self._lock:
            self._task_counter += 1
            baseline = WORKLOAD_BASELINE[workload_type]
            deadline = time.time() + baseline["slo_s"]
            task = Task(
                task_id=self._task_counter,
                workload_type=workload_type,
                priority=priority,
                deadline=deadline,
            )
            heapq.heappush(self._task_queue, (-priority, task.submit_time, task))
            return task

    def ingest_telemetry(self, sample) -> None:
        gid = sample.gpu_id
        if gid not in self.gpu_states:
            return
        gs = self.gpu_states[gid]
        gs.util_history.append(sample.util_pct)
        gs.power_history.append(sample.power_w)
        gs.temp_history.append(sample.temp_c)
        gs.fpw_history.append(sample.flops_per_watt)
        gs.phase_counters[sample.phase] = gs.phase_counters.get(sample.phase, 0) + 1
        gs.total_energy_j += sample.power_w * 0.5

        if self.enable_dvfs:
            self._adjust_dvfs(gs)

    def schedule_step(self) -> List[Tuple[Task, int, str]]:
        """
        Run one scheduling step. Assigns queued tasks to idle GPUs.
        FIX-1: Uses RLock so this is safe even if complete_task() is called
        within the same thread context.
        """
        decisions = []
        with self._lock:
            idle_gpus = [gs for gs in self.gpu_states.values() if not gs.is_busy]
            if not idle_gpus or not self._task_queue:
                return decisions

            scored_gpus = sorted(
                idle_gpus,
                key=lambda gs: self._score_gpu(gs),
                reverse=True,
            )

            for gs in scored_gpus:
                if not self._task_queue:
                    break
                _, _, task = heapq.heappop(self._task_queue)
                dvfs = self._select_dvfs(gs, task)
                task.gpu_id     = gs.gpu_id
                task.start_time = time.time()
                task.dvfs_level = dvfs
                gs.current_task = task
                gs.dvfs_level   = dvfs
                decisions.append((task, gs.gpu_id, dvfs))

        return decisions

    def complete_task(self, task: Task, measured_power_w: float = None) -> None:
        """
        Mark task as completed and record energy/SLO metrics.
        FIX-1: RLock means this is safe to call from the same thread
        as schedule_step() without deadlock.
        """
        with self._lock:
            task.end_time = time.time()
            gs = self.gpu_states.get(task.gpu_id)
            if gs:
                dur = task.end_time - (task.start_time or task.end_time)
                # FIX-2: guard avg_power when history is empty
                pwr = measured_power_w or (gs.avg_power if gs.power_history else 200.0)
                task.energy_joules = pwr * dur
                gs.total_energy_j += task.energy_joules
                gs.total_tasks    += 1
                gs.current_task    = None

            task.slo_met = task.slo_headroom(task.end_time) >= 0
            if gs and not task.slo_met:
                gs.slo_violations += 1

            self._completed.append(task)

    def get_metrics(self) -> dict:
        total_tasks  = len(self._completed)
        slo_met      = sum(1 for t in self._completed if t.slo_met)
        total_energy = sum(t.energy_joules for t in self._completed)

        # FIX-2: guard statistics.mean against empty list
        latencies = [t.latency() for t in self._completed if t.latency() is not None]
        avg_latency = statistics.mean(latencies) if latencies else 0.0

        gpu_stats = {}
        for gid, gs in self.gpu_states.items():
            gpu_stats[gid] = {
                "avg_util_pct":    round(gs.avg_util,  1),
                "avg_power_w":     round(gs.avg_power, 1),
                "avg_temp_c":      round(gs.avg_temp,  1),
                "avg_flops_per_w": round(gs.avg_fpw,   4),
                "total_energy_kj": round(gs.total_energy_j / 1000, 3),
                "tasks_completed": gs.total_tasks,
                "slo_violations":  gs.slo_violations,
                "dvfs_level":      gs.dvfs_level,
                "phase_breakdown": dict(gs.phase_counters),
            }

        return {
            "total_tasks":     total_tasks,
            "slo_met":         slo_met,
            "slo_pct":         round(100 * slo_met / max(total_tasks, 1), 1),
            "total_energy_kj": round(total_energy / 1000, 3),
            "avg_latency_s":   round(avg_latency, 3),
            "gpu_stats":       gpu_stats,
        }

    # ------------------------------------------------------------------
    def _score_gpu(self, gs: GPUState) -> float:
        thermal_score = 1.0 - gs.thermal_stress
        fpw_score     = min(1.0, gs.avg_fpw / self._fpw_ref) if gs.avg_fpw > 0 else 0.5
        slo_score     = min(1.0, gs.total_tasks / max(gs.slo_violations * 3 + 1, 1))
        return (self.alpha * thermal_score
                + self.beta  * fpw_score
                + self.gamma * slo_score)

    def _select_dvfs(self, gs: GPUState, task: Task) -> str:
        if not self.enable_dvfs:
            return "max"

        headroom    = task.slo_headroom()
        baseline    = WORKLOAD_BASELINE[task.workload_type]["exec_s"]
        slo_urgency = baseline / max(headroom, 0.1)

        if gs.avg_temp >= TEMP_CRITICAL_C:
            return "low"
        if gs.avg_temp >= TEMP_THROTTLE_C:
            return "mid" if slo_urgency < 1.2 else "high"

        if slo_urgency > 1.5:
            return "max"
        if slo_urgency > 0.8:
            return "high"

        # Memory-bound: lower clocks save energy without hurting throughput
        if task.workload_type in (WorkloadType.GNN, WorkloadType.TRANSFORMER):
            return "mid"

        return "high"  # stencil: more compute-sensitive

    def _adjust_dvfs(self, gs: GPUState) -> None:
        temp = gs.avg_temp
        if temp >= TEMP_CRITICAL_C and gs.dvfs_level not in ("low", "idle"):
            gs.dvfs_level = "low"
            self._apply_dvfs(gs.gpu_id, "low")
        elif temp >= TEMP_THROTTLE_C and gs.dvfs_level == "max":
            gs.dvfs_level = "high"
            self._apply_dvfs(gs.gpu_id, "high")
        elif temp < (TEMP_THROTTLE_C - TEMP_HYSTERESIS_C) and gs.dvfs_level in ("low", "mid"):
            gs.dvfs_level = "high"
            self._apply_dvfs(gs.gpu_id, "high")

    @staticmethod
    def _apply_dvfs(gpu_id: int, level: str) -> None:
        sm_mhz = DVFS_LEVELS[level]["sm_mhz"]
        try:
            import subprocess
            subprocess.run(
                ["nvidia-smi", "-i", str(gpu_id), "-lgc", str(sm_mhz)],
                check=True, capture_output=True, timeout=2,
            )
        except Exception:
            pass  # Silently skipped in simulation / no admin rights


# ── Baseline: Static Round-Robin (no DVFS, no energy awareness) ───────────────

class StaticRoundRobinScheduler:
    """
    Baseline comparator: round-robin assignment, always max clocks, baseline kernels.

    rr_fix.patch applied:
      Energy is computed from workload execution time × measured power,
      NOT from wall-clock elapsed time (which includes sleep overhead).
    """

    def __init__(self, gpu_ids: List[int]):
        self.gpu_ids   = list(gpu_ids)
        self._rr_idx   = 0
        self.completed: List[Task] = []
        self._busy     = {gid: False for gid in gpu_ids}

    def submit_and_assign(self, task: Task) -> int:
        gid = self.gpu_ids[self._rr_idx % len(self.gpu_ids)]
        self._rr_idx  += 1
        task.gpu_id    = gid
        task.start_time = time.time()
        task.dvfs_level = "max"
        self._busy[gid] = True
        return gid

    def complete_task(self, task: Task, power_w: float = 300.0,
                      exec_time_s: float = None) -> None:
        """
        rr_fix.patch: Use exec_time_s (from workload model) for energy,
        not wall-clock (task.end_time - task.start_time) which includes
        Python scheduling overhead and sleep() delays.
        """
        task.end_time = time.time()
        # FIX (rr_fix.patch): use workload exec time, not wall-clock delta
        duration = exec_time_s if exec_time_s is not None else (
            task.end_time - task.start_time
        )
        task.energy_joules  = power_w * duration
        task.slo_met        = task.slo_headroom(task.end_time) >= 0
        self._busy[task.gpu_id] = False
        self.completed.append(task)

    def get_metrics(self) -> dict:
        n = len(self.completed)
        # FIX-2: guard statistics.mean against empty list
        latencies = [t.latency() for t in self.completed if t.latency() is not None]
        return {
            "total_tasks":     n,
            "slo_met":         sum(1 for t in self.completed if t.slo_met),
            "slo_pct":         round(100 * sum(1 for t in self.completed if t.slo_met)
                                     / max(n, 1), 1),
            "total_energy_kj": round(sum(t.energy_joules for t in self.completed) / 1000, 3),
            "avg_latency_s":   round(statistics.mean(latencies) if latencies else 0.0, 3),
        }
