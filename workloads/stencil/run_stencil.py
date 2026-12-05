"""
run_stencil.py
==============
Profiles Workload 3 (3D Stencil) across grid sizes.
Saves results to results/stencil_results.csv
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import pandas as pd
from rich.console import Console
from rich.table import Table

from profiling.profiler import get_device_info, profile, print_comparison
from workloads.stencil.stencil_kernels import (
    STENCIL_CONFIGS,
    stencil_flops, stencil_bytes_naive, stencil_bytes_tiled,
    baseline_stencil, tiled_stencil, fp16_tiled_stencil, triton_stencil,
    get_stencil_fn
)

console = Console()


def run_full_benchmark(quick: bool, device_info: dict) -> pd.DataFrame:
    configs = STENCIL_CONFIGS[:2] if quick else STENCIL_CONFIGS
    rows = []

    console.print(f"\n[bold cyan]Workload 3: 3D Stencil Computation (HPC)[/bold cyan]")
    console.print(f"Device: [yellow]{device_info['name']}[/yellow]\n")

    for cfg in configs:
        N   = cfg["N"]
        lbl = cfg["label"]

        # Check VRAM — dense 3D grids can be large
        vram_needed = N**3 * 4 / 1e9  # FP32 bytes → GB
        console.print(f"[bold]Config: {lbl}[/bold]  (~{vram_needed:.1f} GB VRAM for FP32)")

        if vram_needed > device_info["vram_gb"] * 0.8:
            console.print(f"  [yellow]Skipping — insufficient VRAM[/yellow]")
            continue

        grid = torch.randn(N, N, N, dtype=torch.float32, device="cuda")

        flops     = stencil_flops(N)
        bytes_nav = stencil_bytes_naive(N, dtype_bytes=4)
        bytes_til = stencil_bytes_tiled(N, tile=8, dtype_bytes=4)
        bytes_fp16 = stencil_bytes_tiled(N, tile=8, dtype_bytes=2)

        # ── Baseline ────────────────────────────────────────────────────
        res_base = profile(
            lbl, "baseline", baseline_stencil, grid,
            flops       = flops,
            bytes_moved = bytes_nav,
            warmup      = 5,
            repeat      = 30,
            device_info = device_info,
        )

        # ── Tiled (FP32 conv3d) ─────────────────────────────────────────
        res_tiled = profile(
            lbl, "tiled", tiled_stencil, grid,
            flops       = flops,
            bytes_moved = bytes_til,
            warmup      = 5,
            repeat      = 30,
            device_info = device_info,
        )

        # ── Optimised (FP16 tiled) ──────────────────────────────────────
        res_opt = profile(
            lbl, "optimised", fp16_tiled_stencil, grid,
            flops       = flops,
            bytes_moved = bytes_fp16,
            warmup      = 5,
            repeat      = 30,
            device_info = device_info,
        )

        speedup_tiled = res_tiled.speedup_over(res_base)
        speedup_opt   = res_opt.speedup_over(res_base)

        print_comparison(res_base, res_opt)

        rows.append({
            "Workload"          : "Stencil_3D",
            "Config"            : lbl,
            "GridSize_N"        : N,
            "Total_Points"      : N**3,
            "FLOPs"             : flops,
            # Baseline
            "Base_Latency_ms"   : res_base.latency_ms,
            "Base_TFLOPS"       : res_base.tflops,
            "Base_BW_GBs"       : res_base.bandwidth_gbs,
            "Base_HWUtil_pct"   : res_base.hw_util_pct,
            "Base_AI"           : res_base.arith_intensity,
            "Base_Bottleneck"   : res_base.bottleneck,
            # Tiled
            "Tiled_Latency_ms"  : res_tiled.latency_ms,
            "Tiled_TFLOPS"      : res_tiled.tflops,
            "Tiled_HWUtil_pct"  : res_tiled.hw_util_pct,
            "Tiled_Speedup"     : round(speedup_tiled, 2),
            # Optimised
            "Opt_Latency_ms"    : res_opt.latency_ms,
            "Opt_TFLOPS"        : res_opt.tflops,
            "Opt_BW_GBs"        : res_opt.bandwidth_gbs,
            "Opt_HWUtil_pct"    : res_opt.hw_util_pct,
            "Opt_AI"            : res_opt.arith_intensity,
            "Opt_Bottleneck"    : res_opt.bottleneck,
            "Speedup"           : round(speedup_opt, 2),
            "HWUtil_Gain_pct"   : round(res_opt.hw_util_pct - res_base.hw_util_pct, 2),
        })

        del grid
        torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",  type=str, default="all",
                        choices=["all", "baseline", "tiled", "optimised", "triton"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected.")
        sys.exit(1)

    device_info = get_device_info()

    df = run_full_benchmark(args.quick, device_info)

    os.makedirs("results", exist_ok=True)
    csv_path = "results/stencil_results.csv"
    df.to_csv(csv_path, index=False)
    console.print(f"[green]✓ Results saved to {csv_path}[/green]")

    table = Table(title="Stencil 3D: Baseline vs Tiled vs FP16-Tiled")
    table.add_column("Config",       style="cyan")
    table.add_column("Base (ms)",    justify="right")
    table.add_column("Tiled (ms)",   justify="right")
    table.add_column("FP16 (ms)",    justify="right")
    table.add_column("Speedup",      justify="right", style="green")
    table.add_column("Base Util%",   justify="right")
    table.add_column("Opt Util%",    justify="right", style="green")

    for _, row in df.iterrows():
        table.add_row(
            row["Config"],
            f"{row['Base_Latency_ms']:.2f}",
            f"{row['Tiled_Latency_ms']:.2f}",
            f"{row['Opt_Latency_ms']:.2f}",
            f"{row['Speedup']:.2f}×",
            f"{row['Base_HWUtil_pct']:.1f}%",
            f"{row['Opt_HWUtil_pct']:.1f}%",
        )

    console.print(table)
    return df


if __name__ == "__main__":
    main()
