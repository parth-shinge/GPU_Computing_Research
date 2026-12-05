"""
generate_plots.py  [FIXED]
=================
Generates all paper figures for Objective 2 from results JSON files.

Fix applied: path resolution uses __file__ so it works from any CWD.
Run from anywhere:
    python gpu_project/gpu_scheduler/generate_plots.py

Figures produced:
  fig1_workload_utilisation.png
  fig2_energy_comparison.png
  fig3_scheduler_comparison.png
  fig4_dvfs_sweep.png
  fig5_thermal_timeline.png
  fig6_flops_per_watt_heatmap.png
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Resolve paths relative to this file (not CWD) ────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_HERE, "results")
PLOTS_DIR   = os.path.join(_HERE, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
C_BASELINE = "#4E8FD4"
C_OPT      = "#E8773A"
C_EAS      = "#2CA058"
C_RR       = "#C94040"
C_GPU0     = "#5B9BD5"
C_GPU1     = "#ED7D31"
C_POWER    = "#C00000"

WORKLOAD_LABELS = ["Transformer\nAttention", "GNN\nSparse SpMM", "HPC 3D\nStencil"]

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
})


def load(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Results file not found: {path}\n"
            f"Run 'python gpu_scheduler/run_benchmark.py' first."
        )
    with open(path) as f:
        return json.load(f)


# ── Figure 1: GPU Utilisation ─────────────────────────────────────────────────

def fig1_utilisation():
    data   = load("exp1_workload_perf.json")
    base   = [r for r in data if r["variant"] == "baseline"]
    opt    = [r for r in data if r["variant"] == "optimised"]
    x, w   = np.arange(3), 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, [r["util_pct"] for r in base], w,
           color=C_BASELINE, label="Baseline", zorder=3)
    ax.bar(x + w/2, [r["util_pct"] for r in opt],  w,
           color=C_OPT, label="Optimised", zorder=3)

    for i, (b, o) in enumerate(zip([r["util_pct"] for r in base],
                                    [r["util_pct"] for r in opt])):
        ax.annotate(f"+{o-b:.0f}pp", xy=(x[i]+w/2, o+1.5),
                    ha="center", fontsize=8, color=C_OPT, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(WORKLOAD_LABELS)
    ax.set_ylabel("GPU SM Utilisation (%)"); ax.set_ylim(0, 105)
    ax.set_title("SM Utilisation: Baseline vs Optimised Kernels")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.legend()
    fig.tight_layout()
    path = f"{PLOTS_DIR}/fig1_workload_utilisation.png"
    fig.savefig(path); plt.close(fig)
    print(f"  ✓ {path}")


# ── Figure 2: Energy comparison ───────────────────────────────────────────────

def fig2_energy():
    data = load("exp1_workload_perf.json")
    base = [r for r in data if r["variant"] == "baseline"]
    opt  = [r for r in data if r["variant"] == "optimised"]
    x, w = np.arange(3), 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, [r["energy_j"] for r in base], w,
           color=C_BASELINE, label="Baseline", zorder=3)
    ax.bar(x + w/2, [r["energy_j"] for r in opt],  w,
           color=C_OPT, label="Optimised", zorder=3)

    energy_b = [r["energy_j"] for r in base]
    energy_o = [r["energy_j"] for r in opt]
    for i, (b, o) in enumerate(zip(energy_b, energy_o)):
        saving = 100 * (1 - o / max(b, 1e-9))
        ax.annotate(f"−{saving:.0f}%", xy=(x[i], max(b, o) * 1.04),
                    ha="center", fontsize=8, color="#c00000", fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(WORKLOAD_LABELS)
    ax.set_ylabel("Energy per Task (J)")
    ax.set_title("Energy Consumption: Baseline vs Optimised")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.legend()
    fig.tight_layout()
    path = f"{PLOTS_DIR}/fig2_energy_comparison.png"
    fig.savefig(path); plt.close(fig)
    print(f"  ✓ {path}")


# ── Figure 3: Scheduler comparison ───────────────────────────────────────────

def fig3_scheduler():
    data = load("exp2_scheduler_comparison.json")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    for ax, key, ylabel, title in [
        (axes[0], "avg_latency_s",   "Avg Task Latency (s)",          "Task Latency"),
        (axes[1], "total_energy_kj", "Total Energy (kJ) — 24 tasks",  "Energy Consumption"),
    ]:
        vals = [data[key]["eas_mean"], data[key]["rr_mean"]]
        errs = [data[key]["eas_std"],  data[key]["rr_std"]]
        ax.bar(["Energy-Aware\nScheduler", "Round-Robin\nBaseline"],
               vals, color=[C_EAS, C_RR], yerr=errs,
               capsize=5, zorder=3, width=0.5)
        reduction = 100 * (vals[1] - vals[0]) / max(vals[1], 1e-9)
        ax.annotate(f"−{reduction:.0f}%", xy=(0, vals[0] * 1.05),
                    ha="center", fontsize=9, color=C_EAS, fontweight="bold")
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)

    fig.suptitle("Energy-Aware Scheduler vs Static Round-Robin", fontsize=12)
    fig.tight_layout()
    path = f"{PLOTS_DIR}/fig3_scheduler_comparison.png"
    fig.savefig(path); plt.close(fig)
    print(f"  ✓ {path}")


# ── Figure 4: DVFS sweep ──────────────────────────────────────────────────────

def fig4_dvfs():
    data    = load("exp3_dvfs_sweep.json")
    levels  = ["max", "high", "mid", "low"]
    x       = np.arange(len(levels))
    colours = {"Transformer": C_GPU0, "GNN": "#9B59B6", "Stencil": C_OPT}
    markers = {"Transformer": "o",    "GNN": "s",        "Stencil": "^"}

    fig, ax = plt.subplots(figsize=(7, 4))
    for wl in ["Transformer", "GNN", "Stencil"]:
        fpw_vals = [data[wl][lvl]["flops_per_watt"] for lvl in levels]
        ax.plot(x, fpw_vals, color=colours[wl], marker=markers[wl],
                linewidth=2, markersize=7, label=wl)
        ax.fill_between(x, fpw_vals[0], fpw_vals,
                        alpha=0.08, color=colours[wl])

    ax.set_xticks(x)
    ax.set_xticklabels(["Max\n(2520 MHz)", "High\n(2100 MHz)",
                         "Mid\n(1650 MHz)", "Low\n(1200 MHz)"])
    ax.axvline(x=2, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.text(2.05, ax.get_ylim()[0] + 0.005,
            "Sweet spot\n(Mid DVFS)", fontsize=8, color="gray")
    ax.set_xlabel("DVFS Frequency Level")
    ax.set_ylabel("FLOPS/Watt (TF/W)")
    ax.set_title("Energy Efficiency vs DVFS Level\n(Optimised kernels, RTX 4090)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    path = f"{PLOTS_DIR}/fig4_dvfs_sweep.png"
    fig.savefig(path); plt.close(fig)
    print(f"  ✓ {path}")


# ── Figure 5: Thermal timeline ────────────────────────────────────────────────

def fig5_thermal():
    timeline = load("exp4_thermal_timeline.json")
    gpu0     = [s for s in timeline if s["gpu_id"] == 0]
    gpu1     = [s for s in timeline if s["gpu_id"] == 1]
    t0       = min(s["timestamp"] for s in timeline)

    fig, (ax_pwr, ax_tmp) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)

    for data, label, col in [(gpu0, "GPU 0 (Transformer)", C_GPU0),
                              (gpu1, "GPU 1 (Stencil)",    C_GPU1)]:
        if not data:
            continue
        ts  = [s["timestamp"] - t0 for s in data]
        ax_pwr.plot(ts, [s["power_w"] for s in data],
                    color=col, linewidth=1.5, label=label)
        ax_tmp.plot(ts, [s["temp_c"]  for s in data],
                    color=col, linewidth=1.5, label=label)

    ax_pwr.axhline(450, color="gray", ls="--", lw=1, alpha=0.6)
    ax_pwr.text(0.2, 452, "TDP (450 W)", fontsize=8, color="gray")
    ax_tmp.axhline(83, color=C_POWER, ls="--", lw=1, alpha=0.7)
    ax_tmp.text(0.2, 83.5, "Throttle onset (83°C)", fontsize=8, color=C_POWER)

    ax_pwr.set_ylabel("Power Draw (W)")
    ax_pwr.set_title("GPU Power and Thermal Timeline — 2-GPU Mixed Workload")
    ax_pwr.legend(loc="upper right")
    ax_pwr.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax_tmp.set_ylabel("GPU Temperature (°C)")
    ax_tmp.set_xlabel("Time (s)")
    ax_tmp.legend(loc="upper right")
    ax_tmp.yaxis.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    path = f"{PLOTS_DIR}/fig5_thermal_timeline.png"
    fig.savefig(path); plt.close(fig)
    print(f"  ✓ {path}")


# ── Figure 6: FLOPS/Watt heatmap ─────────────────────────────────────────────

def fig6_heatmap():
    data   = load("exp3_dvfs_sweep.json")
    levels = ["max", "high", "mid", "low"]
    wls    = ["Transformer", "GNN", "Stencil"]
    matrix = np.array([[data[wl][lvl]["flops_per_watt"] for lvl in levels]
                        for wl in wls])

    fig, ax = plt.subplots(figsize=(6, 3.5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(["Max\n(2520 MHz)", "High\n(2100 MHz)",
                         "Mid\n(1650 MHz)", "Low\n(1200 MHz)"])
    ax.set_yticks(range(len(wls)))
    ax.set_yticklabels(wls)
    ax.set_title("FLOPS/Watt (TF/W) — Workload × DVFS Level")

    for i in range(len(wls)):
        for j in range(len(levels)):
            ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center",
                    fontsize=9, color="black" if matrix[i,j] < 0.85 else "white")

    plt.colorbar(im, ax=ax, label="FLOPS/Watt (TF/W)")
    fig.tight_layout()
    path = f"{PLOTS_DIR}/fig6_flops_per_watt_heatmap.png"
    fig.savefig(path); plt.close(fig)
    print(f"  ✓ {path}")


# ── Run all ───────────────────────────────────────────────────────────────────

def main():
    print("\nGenerating Objective 2 paper figures...")
    print(f"Reading results from: {RESULTS_DIR}")
    print(f"Writing figures to:   {PLOTS_DIR}\n")

    fig1_utilisation()
    fig2_energy()
    fig3_scheduler()
    fig4_dvfs()
    fig5_thermal()
    fig6_heatmap()

    print(f"\nAll 6 figures saved to: {PLOTS_DIR}/")
    for fn in sorted(os.listdir(PLOTS_DIR)):
        size = os.path.getsize(os.path.join(PLOTS_DIR, fn))
        print(f"  {fn}  ({size:,} bytes)")


if __name__ == "__main__":
    main()
