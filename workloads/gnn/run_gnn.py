"""
run_gnn.py
==========
Profiles Workload 2 (GNN SpMM) across graph configurations.
Saves results to results/gnn_results.csv

Usage:
    python workloads/gnn/run_gnn.py
    python workloads/gnn/run_gnn.py --quick
    python workloads/gnn/run_gnn.py --mode baseline   (Nsight pass)
    python workloads/gnn/run_gnn.py --mode optimised  (Nsight pass)
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import pandas as pd
from rich.console import Console
from rich.table import Table

from profiling.profiler import (
    get_device_info, profile, print_comparison
)
from workloads.gnn.gnn_kernels import (
    GRAPH_CONFIGS, generate_graph,
    gnn_flops, gnn_bytes_sparse, gnn_bytes_dense,
    baseline_spmm, dense_reformulated, fused_gnn_dense
)

console = Console()


def run_full_benchmark(quick: bool, device_info: dict) -> pd.DataFrame:
    configs = GRAPH_CONFIGS[:2] if quick else GRAPH_CONFIGS
    rows = []

    console.print(f"\n[bold cyan]Workload 2: GNN Sparse Operations (SpMM)[/bold cyan]")
    console.print(f"Device: [yellow]{device_info['name']}[/yellow]\n")

    for cfg in configs:
        V   = cfg["nodes"]
        D   = cfg["avg_deg"]
        Fin = cfg["feat_in"]
        Fout= cfg["feat_out"]
        lbl = cfg["label"]

        console.print(f"[bold]Config: {lbl}[/bold]")
        console.print(f"  Generating graph (V={V}, avg_deg={D})...", end=" ")

        adj_sparse, adj_dense, H, W = generate_graph(V, D, Fin, device="cuda")
        num_edges = adj_sparse._nnz()
        density   = num_edges / (V * V)

        console.print(f"[green]done[/green]  (E={num_edges:,}, density={density:.4f})")

        flops      = gnn_flops(V, num_edges, Fin, Fout)
        bytes_sp   = gnn_bytes_sparse(V, num_edges, Fin, dtype_bytes=4)
        bytes_dn   = gnn_bytes_dense(V, Fin, dtype_bytes=2)

        # ── Baseline: sparse SpMM ────────────────────────────────────────
        res_base = profile(
            lbl, "baseline", baseline_spmm, adj_sparse, H, W,
            flops       = flops,
            bytes_moved = bytes_sp,
            warmup      = 5,
            repeat      = 20,
            device_info = device_info,
        )

        # ── Optimised: dense reformulation ───────────────────────────────
        res_opt = profile(
            lbl, "optimised", dense_reformulated, adj_dense, H, W,
            flops       = flops,
            bytes_moved = bytes_dn,
            warmup      = 5,
            repeat      = 20,
            device_info = device_info,
        )

        # ── Fused: A @ (H@W) ──────────────────────────────────────────────
        res_fused = profile(
            lbl, "fused", fused_gnn_dense, adj_dense, H, W,
            flops       = flops,
            bytes_moved = bytes_dn,
            warmup      = 5,
            repeat      = 20,
            device_info = device_info,
        )

        speedup       = res_opt.speedup_over(res_base)
        speedup_fused = res_fused.speedup_over(res_base)

        print_comparison(res_base, res_opt)

        rows.append({
            "Workload"          : "GNN_SpMM",
            "Config"            : lbl,
            "Nodes"             : V,
            "Avg_Degree"        : D,
            "Edges"             : num_edges,
            "Density"           : round(density, 6),
            "FeatIn"            : Fin,
            "FLOPs"             : flops,
            # Baseline
            "Base_Latency_ms"   : res_base.latency_ms,
            "Base_TFLOPS"       : res_base.tflops,
            "Base_BW_GBs"       : res_base.bandwidth_gbs,
            "Base_HWUtil_pct"   : res_base.hw_util_pct,
            "Base_AI"           : res_base.arith_intensity,
            "Base_Bottleneck"   : res_base.bottleneck,
            # Optimised dense
            "Opt_Latency_ms"    : res_opt.latency_ms,
            "Opt_TFLOPS"        : res_opt.tflops,
            "Opt_BW_GBs"        : res_opt.bandwidth_gbs,
            "Opt_HWUtil_pct"    : res_opt.hw_util_pct,
            "Opt_AI"            : res_opt.arith_intensity,
            "Opt_Bottleneck"    : res_opt.bottleneck,
            "Speedup"           : round(speedup, 2),
            # Fused
            "Fused_Latency_ms"  : res_fused.latency_ms,
            "Fused_Speedup"     : round(speedup_fused, 2),
            "HWUtil_Gain_pct"   : round(res_opt.hw_util_pct - res_base.hw_util_pct, 2),
        })

        del adj_sparse, adj_dense, H, W
        torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",  type=str, default="all",
                        choices=["all", "baseline", "optimised"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected.")
        sys.exit(1)

    device_info = get_device_info()

    df = run_full_benchmark(args.quick, device_info)

    os.makedirs("results", exist_ok=True)
    csv_path = "results/gnn_results.csv"
    df.to_csv(csv_path, index=False)
    console.print(f"[green]✓ Results saved to {csv_path}[/green]")

    table = Table(title="GNN SpMM: Baseline vs Dense Reformulation")
    table.add_column("Config",       style="cyan")
    table.add_column("Density",      justify="right")
    table.add_column("Base (ms)",    justify="right")
    table.add_column("Opt (ms)",     justify="right")
    table.add_column("Speedup",      justify="right", style="green")
    table.add_column("Base Util%",   justify="right")
    table.add_column("Opt Util%",    justify="right", style="green")

    for _, row in df.iterrows():
        table.add_row(
            row["Config"],
            f"{row['Density']:.4f}",
            f"{row['Base_Latency_ms']:.2f}",
            f"{row['Opt_Latency_ms']:.2f}",
            f"{row['Speedup']:.2f}×",
            f"{row['Base_HWUtil_pct']:.1f}%",
            f"{row['Opt_HWUtil_pct']:.1f}%",
        )

    console.print(table)
    return df


if __name__ == "__main__":
    main()
