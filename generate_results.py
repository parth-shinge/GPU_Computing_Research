"""
generate_results.py
===================
Aggregates all workload results into paper-ready tables and figures.

Run AFTER all three workloads have completed:
    python generate_results.py

Outputs (all in results/):
    figures/roofline.png          — Fig 1: Roofline model
    figures/hw_utilisation.png    — Fig 2: HW utilisation bar chart
    figures/speedups.png          — Fig 3: Speedup comparison
    figures/bandwidth.png         — Fig 4: Memory bandwidth analysis
    tables/summary_table.csv      — Table I: Full results
    tables/bottleneck_table.csv   — Table II: Bottleneck classification
    tables/paper_table.txt        — LaTeX-formatted Table I for paper
"""

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
from tabulate import tabulate

from profiling.roofline import (
    plot_roofline, plot_hw_utilisation,
    plot_speedups, plot_bandwidth_comparison,
    build_bottleneck_table
)

RESULTS_DIR = "results"
TABLES_DIR  = os.path.join(RESULTS_DIR, "tables")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def load_all_results() -> pd.DataFrame:
    """Load all workload CSVs and combine into one DataFrame."""
    dfs = []
    for fname, wl in [
        ("attention_results.csv", "Attention"),
        ("gnn_results.csv",       "GNN_SpMM"),
        ("stencil_results.csv",   "Stencil_3D"),
    ]:
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            print(f"  [WARN] {path} not found — run the workload first")
            continue
        df = pd.read_csv(path)
        df["Workload"] = wl
        dfs.append(df)

    if not dfs:
        print("ERROR: No result files found. Run run_all.py first.")
        sys.exit(1)

    return pd.concat(dfs, ignore_index=True)


def load_device_info() -> dict:
    """Load device info saved by run_all.py, or query live."""
    info_path = os.path.join(RESULTS_DIR, "device_info.csv")
    if os.path.exists(info_path):
        row = pd.read_csv(info_path).iloc[0]
        return row.to_dict()
    # Fallback: query live
    try:
        from profiling.profiler import get_device_info
        return get_device_info()
    except Exception:
        # Conservative RTX 4060 defaults if no GPU available
        return {
            "name"            : "NVIDIA RTX 40-series (estimated)",
            "peak_fp16_tflops": 100.0,
            "peak_mem_bw_gbs" : 272.0,
        }


def build_roofline_points(df: pd.DataFrame) -> list:
    """Convert combined DataFrame to roofline point list."""
    points = []
    for _, row in df.iterrows():
        wl = row["Workload"]
        cfg_short = row["Config"].split("(")[0].strip()[:8]

        # Baseline point
        if "Base_AI" in row and pd.notna(row.get("Base_AI")):
            points.append({
                "workload"        : wl,
                "variant"         : "baseline",
                "arith_intensity" : float(row["Base_AI"]),
                "tflops"          : float(row["Base_TFLOPS"]),
                "config_short"    : cfg_short + " B",
            })

        # Optimised point
        if "Opt_AI" in row and pd.notna(row.get("Opt_AI")):
            points.append({
                "workload"        : wl,
                "variant"         : "optimised",
                "arith_intensity" : float(row["Opt_AI"]),
                "tflops"          : float(row["Opt_TFLOPS"]),
                "config_short"    : cfg_short + " O",
            })

    return points


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build the main results table (Table I in paper)."""
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "Workload"          : row["Workload"].replace("_", " "),
            "Configuration"     : row["Config"],
            "Base Lat. (ms)"    : f"{row['Base_Latency_ms']:.3f}",
            "Opt Lat. (ms)"     : f"{row['Opt_Latency_ms']:.3f}",
            "Speedup"           : f"{row['Speedup']:.2f}×",
            "Base TFLOP/s"      : f"{row['Base_TFLOPS']:.3f}",
            "Opt TFLOP/s"       : f"{row['Opt_TFLOPS']:.3f}",
            "Base HW Util%"     : f"{row['Base_HWUtil_pct']:.1f}",
            "Opt HW Util%"      : f"{row['Opt_HWUtil_pct']:.1f}",
            "Util Gain (pp)"    : f"+{row['HWUtil_Gain_pct']:.1f}",
            "Base BW (GB/s)"    : f"{row['Base_BW_GBs']:.1f}",
            "Opt BW (GB/s)"     : f"{row['Opt_BW_GBs']:.1f}",
        })
    return pd.DataFrame(rows)


def to_latex(df_summary: pd.DataFrame) -> str:
    """Convert summary table to IEEE-style LaTeX tabular."""
    cols = df_summary.columns.tolist()
    header = " & ".join(f"\\textbf{{{c}}}" for c in cols) + " \\\\"
    lines = [
        "% TABLE I — Performance Results",
        "% Paste into your IEEE paper .tex file",
        "\\begin{table}[!t]",
        "\\renewcommand{\\arraystretch}{1.2}",
        "\\caption{Performance Results: Baseline vs Optimised Across All Workloads}",
        "\\label{tab:results}",
        "\\centering",
        "\\scriptsize",
        f"\\begin{{tabular}}{{{'l' * len(cols)}}}",
        "\\hline\\hline",
        header,
        "\\hline",
    ]
    for _, row in df_summary.iterrows():
        lines.append(" & ".join(str(v) for v in row.values) + " \\\\")
    lines += [
        "\\hline\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def print_console_summary(df: pd.DataFrame, device_info: dict) -> None:
    """Print a formatted summary to the console."""
    sep = "═" * 72
    print(f"\n{sep}")
    print(f"  RESULTS SUMMARY — {device_info.get('name','GPU')}")
    print(f"  Peak FP16: {device_info.get('peak_fp16_tflops','?')} TFLOP/s  |  "
          f"Peak BW: {device_info.get('peak_mem_bw_gbs','?')} GB/s")
    print(sep)

    for wl in df["Workload"].unique():
        sub = df[df["Workload"] == wl]
        print(f"\n  [{wl.replace('_',' ')}]")
        print(f"  {'Config':<22} {'Base(ms)':>9} {'Opt(ms)':>9} "
              f"{'Speedup':>9} {'Base%':>7} {'Opt%':>7} {'Gain':>7}")
        print(f"  {'─'*22} {'─'*9} {'─'*9} {'─'*9} {'─'*7} {'─'*7} {'─'*7}")
        for _, row in sub.iterrows():
            cfg = row["Config"].split("(")[0].strip()[:22]
            print(f"  {cfg:<22} {row['Base_Latency_ms']:>9.3f} "
                  f"{row['Opt_Latency_ms']:>9.3f} "
                  f"{row['Speedup']:>9.2f}× "
                  f"{row['Base_HWUtil_pct']:>6.1f}% "
                  f"{row['Opt_HWUtil_pct']:>6.1f}% "
                  f"+{row['HWUtil_Gain_pct']:>5.1f}%")

    print(f"\n{sep}")
    # Overall averages
    print(f"  OVERALL AVERAGES")
    print(f"  Mean speedup          : {df['Speedup'].mean():.2f}×")
    print(f"  Mean base HW util     : {df['Base_HWUtil_pct'].mean():.1f}%")
    print(f"  Mean opt HW util      : {df['Opt_HWUtil_pct'].mean():.1f}%")
    print(f"  Mean HW util gain     : +{df['HWUtil_Gain_pct'].mean():.1f} pp")
    print(f"  Workloads reaching >50% util: "
          f"{(df['Opt_HWUtil_pct'] >= 50).sum()} / {len(df)}")
    print(sep + "\n")


def main():
    print("\n" + "=" * 60)
    print("  Generating Results & Figures")
    print("=" * 60)

    os.makedirs(TABLES_DIR,  exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────
    df          = load_all_results()
    device_info = load_device_info()

    print_console_summary(df, device_info)

    # ── Figures ───────────────────────────────────────────────────────────
    print("Generating figures...")
    rf_points = build_roofline_points(df)
    plot_roofline(device_info, rf_points,
                  save_path=f"{FIGURES_DIR}/roofline.png")

    plot_hw_utilisation(df,
                  save_path=f"{FIGURES_DIR}/hw_utilisation.png")

    plot_speedups(df,
                  save_path=f"{FIGURES_DIR}/speedups.png")

    if "Base_BW_GBs" in df.columns and "Opt_BW_GBs" in df.columns:
        plot_bandwidth_comparison(
            df,
            peak_bw   = float(device_info.get("peak_mem_bw_gbs", 500)),
            save_path = f"{FIGURES_DIR}/bandwidth.png"
        )

    # ── Tables ────────────────────────────────────────────────────────────
    print("Generating tables...")
    df_summary = build_summary_table(df)
    df_summary.to_csv(f"{TABLES_DIR}/summary_table.csv", index=False)
    print(f"  ✓ Summary table → {TABLES_DIR}/summary_table.csv")

    df_bn = build_bottleneck_table(df)
    df_bn.to_csv(f"{TABLES_DIR}/bottleneck_table.csv", index=False)
    print(f"  ✓ Bottleneck table → {TABLES_DIR}/bottleneck_table.csv")

    latex = to_latex(df_summary)
    with open(f"{TABLES_DIR}/paper_table.tex", "w") as f:
        f.write(latex)
    print(f"  ✓ LaTeX table → {TABLES_DIR}/paper_table.tex")

    # Pretty-print bottleneck table to console
    print("\n  Bottleneck Classification Table (Table II):")
    print(tabulate(df_bn, headers="keys", tablefmt="simple",
                   showindex=False))

    print("\n✓ All results generated. Check results/ folder.")


if __name__ == "__main__":
    main()
