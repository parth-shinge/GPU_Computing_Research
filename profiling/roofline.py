"""
roofline.py
===========
Roofline model analysis for all three workloads.

Generates:
  - Roofline plots (TFLOP/s vs Arithmetic Intensity)
  - Bottleneck classification per kernel variant
  - Ridge point calculation for the target GPU
  - Per-workload utilisation heatmaps

Paper usage:
  Figure 1 — Roofline plot showing baseline vs optimised positions
  Figure 2 — HW utilisation bar chart across all workloads
  Table  I — Arithmetic intensity and bottleneck classification
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ── Plotting style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 11,
    "axes.titlesize"   : 13,
    "axes.labelsize"   : 12,
    "legend.fontsize"  : 10,
    "xtick.labelsize"  : 10,
    "ytick.labelsize"  : 10,
    "figure.dpi"       : 150,
    "savefig.dpi"      : 300,
    "savefig.bbox"     : "tight",
})

COLOURS = {
    "baseline"  : "#D62728",   # red
    "fp16"      : "#FF7F0E",   # orange
    "tiled"     : "#2CA02C",   # green
    "optimised" : "#1F77B4",   # blue
    "fused"     : "#9467BD",   # purple
    "roof_mem"  : "#555555",
    "roof_comp" : "#222222",
}

MARKERS = {
    "Attention"  : "o",
    "GNN_SpMM"   : "s",
    "Stencil_3D" : "^",
}


# ── Core roofline builder ──────────────────────────────────────────────────────

def plot_roofline(
    device_info : dict,
    results     : list,
    save_path   : str = "results/figures/roofline.png"
) -> None:
    """
    Generate a roofline model plot.

    Parameters
    ----------
    device_info : output of profiler.get_device_info()
    results     : list of dicts, each with keys:
                    workload, variant, arith_intensity, tflops
    save_path   : output file path
    """
    peak_tflops = device_info["peak_fp16_tflops"]
    peak_bw_gbs = device_info["peak_mem_bw_gbs"]
    ridge_point = peak_tflops * 1e12 / (peak_bw_gbs * 1e9)  # FLOP/byte

    fig, ax = plt.subplots(figsize=(9, 6))

    # ── Draw roofline ─────────────────────────────────────────────────────
    ai_range = np.logspace(-2, 3, 500)

    # Memory roof:    min(peak_BW * AI, peak_TFLOPS)
    mem_roof   = peak_bw_gbs * 1e9 * ai_range / 1e12   # TFLOP/s
    comp_roof  = np.full_like(ai_range, peak_tflops)
    roof       = np.minimum(mem_roof, comp_roof)

    ax.loglog(ai_range, roof, color=COLOURS["roof_comp"], lw=2.5,
              label=f"Roofline ({device_info['name']})", zorder=3)

    # Ridge point vertical line
    ax.axvline(x=ridge_point, color="grey", ls="--", lw=1.2, alpha=0.7)
    ax.text(ridge_point * 1.08, peak_tflops * 0.55,
            f"Ridge\n{ridge_point:.1f} FLOP/B",
            fontsize=9, color="grey", va="center")

    # Peak labels
    ax.axhline(y=peak_tflops, color=COLOURS["roof_comp"],
               ls=":", lw=1, alpha=0.5)
    ax.text(ai_range[-1] * 0.6, peak_tflops * 1.05,
            f"Peak FP16: {peak_tflops} TFLOP/s",
            fontsize=9, ha="right", color=COLOURS["roof_comp"])

    # Memory bandwidth slope label
    mid_ai  = ridge_point * 0.08
    mid_y   = peak_bw_gbs * 1e9 * mid_ai / 1e12
    ax.text(mid_ai, mid_y * 2.0,
            f"BW: {peak_bw_gbs} GB/s",
            fontsize=9, rotation=35, color=COLOURS["roof_mem"])

    # ── Plot each result point ────────────────────────────────────────────
    plotted_variants = set()
    plotted_workloads = set()

    for r in results:
        ai      = r["arith_intensity"]
        tflops  = r["tflops"]
        variant = r["variant"]
        wl      = r["workload"]
        label_v = variant if variant not in plotted_variants else ""
        label_w = wl      if wl      not in plotted_workloads else ""

        colour  = COLOURS.get(variant, "#333333")
        marker  = MARKERS.get(wl, "D")

        ax.scatter(ai, tflops, color=colour, marker=marker,
                   s=110, zorder=5, edgecolors="white", lw=0.8)

        # Annotate each point with config shorthand
        cfg_short = r.get("config_short", "")
        ax.annotate(cfg_short,
                    xy=(ai, tflops),
                    xytext=(6, 4), textcoords="offset points",
                    fontsize=7.5, color=colour, alpha=0.85)

        plotted_variants.add(variant)
        plotted_workloads.add(wl)

    # ── Legend ────────────────────────────────────────────────────────────
    variant_patches = [
        mpatches.Patch(color=COLOURS["baseline"],  label="Baseline (FP32 naive)"),
        mpatches.Patch(color=COLOURS["fp16"],      label="FP16 (intermediate)"),
        mpatches.Patch(color=COLOURS["optimised"], label="Optimised (tiled/fused)"),
        mpatches.Patch(color=COLOURS["fused"],     label="Fused variant"),
    ]
    workload_handles = [
        Line2D([0],[0], marker="o", color="grey", ls="none", ms=8, label="Attention"),
        Line2D([0],[0], marker="s", color="grey", ls="none", ms=8, label="GNN SpMM"),
        Line2D([0],[0], marker="^", color="grey", ls="none", ms=8, label="Stencil 3D"),
    ]
    leg1 = ax.legend(handles=variant_patches,  loc="upper left",
                     title="Variant", framealpha=0.9)
    ax.add_artist(leg1)
    ax.legend(handles=workload_handles, loc="lower right",
              title="Workload", framealpha=0.9)

    ax.set_xlabel("Arithmetic Intensity (FLOP / byte)")
    ax.set_ylabel("Throughput (TFLOP/s)")
    ax.set_title(f"Roofline Model — {device_info['name']} (Ada Lovelace)\n"
                 f"Baseline vs Optimised across All Workloads")
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    ax.set_xlim(0.01, 500)
    ax.set_ylim(0.001, peak_tflops * 2)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Roofline plot saved to {save_path}")


# ── HW utilisation bar chart ──────────────────────────────────────────────────

def plot_hw_utilisation(
    df        : pd.DataFrame,
    save_path : str = "results/figures/hw_utilisation.png"
) -> None:
    """
    Grouped bar chart: baseline vs optimised HW utilisation % across all
    workload × config combinations.
    """
    # Build labels and values
    configs   = df["Config"].tolist()
    base_util = df["Base_HWUtil_pct"].tolist()
    opt_util  = df["Opt_HWUtil_pct"].tolist()

    x     = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(10, len(configs)*1.4), 5))

    bars_b = ax.bar(x - width/2, base_util, width,
                    label="Baseline", color=COLOURS["baseline"], alpha=0.85)
    bars_o = ax.bar(x + width/2, opt_util,  width,
                    label="Optimised", color=COLOURS["optimised"], alpha=0.85)

    # Value labels on bars
    for bar in bars_b:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                f"{h:.1f}%", ha="center", va="bottom", fontsize=8,
                color=COLOURS["baseline"])
    for bar in bars_o:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                f"{h:.1f}%", ha="center", va="bottom", fontsize=8,
                color=COLOURS["optimised"])

    ax.set_xticks(x)
    ax.set_xticklabels([c.split("(")[0].strip() for c in configs],
                       rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("HW Utilisation (% of peak FP16 TFLOP/s)")
    ax.set_title("Hardware Utilisation: Baseline vs Optimised\n"
                 "Across All Workloads and Configurations")
    ax.legend()
    ax.set_ylim(0, 100)
    ax.axhline(y=80, color="green", ls="--", lw=1, alpha=0.6,
               label="Target (>80%)")
    ax.text(len(configs)-0.5, 81, "Target >80%",
            fontsize=9, color="green", ha="right")
    ax.grid(axis="y", alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ HW utilisation chart saved to {save_path}")


# ── Speedup bar chart ─────────────────────────────────────────────────────────

def plot_speedups(
    df        : pd.DataFrame,
    save_path : str = "results/figures/speedups.png"
) -> None:
    """
    Horizontal bar chart showing speedup of optimised over baseline
    for each workload × config.
    """
    configs  = df["Config"].tolist()
    speedups = df["Speedup"].tolist()
    workloads= df["Workload"].tolist()

    wl_colour_map = {
        "Attention"  : COLOURS["optimised"],
        "GNN_SpMM"   : "#2CA02C",
        "Stencil_3D" : "#9467BD",
    }
    colours = [wl_colour_map.get(w, "#333333") for w in workloads]

    fig, ax = plt.subplots(figsize=(8, max(4, len(configs) * 0.55)))

    y     = np.arange(len(configs))
    bars  = ax.barh(y, speedups, color=colours, alpha=0.85, edgecolor="white")

    for bar, val in zip(bars, speedups):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}×", va="center", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels([c.split("(")[0].strip() for c in configs], fontsize=9)
    ax.set_xlabel("Speedup (Optimised / Baseline latency)")
    ax.set_title("Latency Speedup: Optimised vs Baseline\nAll Workloads")
    ax.axvline(x=1.0, color="grey", ls="--", lw=1)

    patches = [
        mpatches.Patch(color=wl_colour_map["Attention"],  label="Attention"),
        mpatches.Patch(color=wl_colour_map["GNN_SpMM"],   label="GNN SpMM"),
        mpatches.Patch(color=wl_colour_map["Stencil_3D"], label="Stencil 3D"),
    ]
    ax.legend(handles=patches, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Speedup chart saved to {save_path}")


# ── Bandwidth utilisation across variants ─────────────────────────────────────

def plot_bandwidth_comparison(
    df        : pd.DataFrame,
    peak_bw   : float,
    save_path : str = "results/figures/bandwidth.png"
) -> None:
    """
    Line plot of achieved bandwidth (GB/s) vs configuration size,
    overlaid with peak hardware bandwidth.
    """
    workloads = df["Workload"].unique()
    fig, axes = plt.subplots(1, len(workloads),
                             figsize=(5 * len(workloads), 4), sharey=True)

    if len(workloads) == 1:
        axes = [axes]

    wl_colour = {
        "Attention"  : COLOURS["optimised"],
        "GNN_SpMM"   : "#2CA02C",
        "Stencil_3D" : "#9467BD",
    }

    for ax, wl in zip(axes, workloads):
        sub = df[df["Workload"] == wl].copy()
        configs = range(len(sub))
        labels  = [c.split("(")[0].strip() for c in sub["Config"].tolist()]

        ax.plot(configs, sub["Base_BW_GBs"], "o--",
                color=COLOURS["baseline"], label="Baseline", ms=7)
        ax.plot(configs, sub["Opt_BW_GBs"],  "s-",
                color=wl_colour.get(wl, COLOURS["optimised"]),
                label="Optimised", ms=7, lw=2)
        ax.axhline(y=peak_bw, color="red", ls=":", lw=1.5, alpha=0.7)
        ax.text(0, peak_bw * 1.02, f"Peak {peak_bw:.0f} GB/s",
                fontsize=8, color="red")

        ax.set_xticks(configs)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_title(wl.replace("_", " "))
        ax.set_xlabel("Configuration")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, peak_bw * 1.15)

    axes[0].set_ylabel("Achieved Bandwidth (GB/s)")
    fig.suptitle("Memory Bandwidth: Baseline vs Optimised", fontsize=13, y=1.02)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Bandwidth comparison chart saved to {save_path}")


# ── Bottleneck classification table ──────────────────────────────────────────

def build_bottleneck_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a paper-ready bottleneck classification table.
    Classifies each workload×config as compute-bound / memory-bound
    for baseline and optimised, and records the shift.
    """
    rows = []
    for _, row in df.iterrows():
        base_bn = row.get("Base_Bottleneck", "N/A")
        opt_bn  = row.get("Opt_Bottleneck",  "N/A")
        shift   = "→" if base_bn == opt_bn else f"{base_bn} → {opt_bn}"
        rows.append({
            "Workload"          : row["Workload"],
            "Configuration"     : row["Config"],
            "Base AI (F/B)"     : f"{row['Base_AI']:.2f}",
            "Opt AI (F/B)"      : f"{row['Opt_AI']:.2f}",
            "Base HW Util%"     : f"{row['Base_HWUtil_pct']:.1f}%",
            "Opt HW Util%"      : f"{row['Opt_HWUtil_pct']:.1f}%",
            "Base BW (GB/s)"    : f"{row['Base_BW_GBs']:.1f}",
            "Opt BW (GB/s)"     : f"{row['Opt_BW_GBs']:.1f}",
            "Bottleneck Shift"  : shift,
            "Speedup"           : f"{row['Speedup']:.2f}×",
        })
    return pd.DataFrame(rows)
