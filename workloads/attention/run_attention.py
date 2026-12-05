"""
run_attention.py
================
Profiles Workload 1 (Transformer Attention) across all configurations.
Saves results to results/attention_results.csv

Usage:
    python workloads/attention/run_attention.py
    python workloads/attention/run_attention.py --mode baseline   (Nsight pass)
    python workloads/attention/run_attention.py --mode optimised  (Nsight pass)
    python workloads/attention/run_attention.py --quick           (2 configs only)
"""

import sys, os, argparse, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import pandas as pd
from rich.console import Console
from rich.table import Table

from profiling.profiler import (
    get_device_info, profile, print_comparison, ProfileResult
)
from workloads.attention.attention_kernels import (
    CONFIGS, make_qkv,
    attention_flops, attention_bytes_naive, attention_bytes_tiled,
    baseline_attention, fp16_attention, tiled_attention, triton_tiled_attention,
    get_attention_fn
)

console = Console()


def run_single_mode(mode: str, device_info: dict) -> None:
    """Run one kernel mode across all configs (for Nsight CLI pass)."""
    fn = get_attention_fn(mode)
    for cfg in CONFIGS:
        Q, K, V = make_qkv(cfg["batch"], cfg["heads"], cfg["seq_len"], cfg["head_dim"])
        fn(Q, K, V)          # warmup
        fn(Q, K, V)          # profiled by Nsight externally


def run_full_benchmark(quick: bool, device_info: dict) -> pd.DataFrame:
    """Run complete baseline vs optimised benchmark across all configurations."""
    configs = CONFIGS[:2] if quick else CONFIGS
    rows = []

    console.print(f"\n[bold cyan]Workload 1: Transformer Attention[/bold cyan]")
    console.print(f"Device: [yellow]{device_info['name']}[/yellow]  |  "
                  f"Peak FP16: [yellow]{device_info['peak_fp16_tflops']} TFLOP/s[/yellow]  |  "
                  f"Peak BW: [yellow]{device_info['peak_mem_bw_gbs']} GB/s[/yellow]\n")

    for cfg in configs:
        B, H, S, D = cfg["batch"], cfg["heads"], cfg["seq_len"], cfg["head_dim"]
        label = cfg["label"]

        console.print(f"[bold]Config: {label}[/bold]  (B={B}, H={H}, S={S}, d={D})")

        flops     = attention_flops(B, H, S, D)
        bytes_nav = attention_bytes_naive(B, H, S, D, dtype_bytes=4)
        bytes_opt = attention_bytes_tiled(B, H, S, D, dtype_bytes=2)   # FP16 tiled

        # ── Baseline (FP32 naive) ─────────────────────────────────────────
        Q, K, V = make_qkv(B, H, S, D, dtype=torch.float32)
        res_base = profile(
            label, "baseline", baseline_attention, Q, K, V,
            flops       = flops,
            bytes_moved = bytes_nav,
            warmup      = 5,
            repeat      = 30,
            device_info = device_info,
        )

        # ── FP16 intermediate ─────────────────────────────────────────────
        res_fp16 = profile(
            label, "fp16", fp16_attention, Q, K, V,
            flops       = flops,
            bytes_moved = bytes_nav // 2,   # FP16 halves bytes
            warmup      = 5,
            repeat      = 30,
            device_info = device_info,
        )

        # ── Optimised (tiled FP16, fused SDPA) ───────────────────────────
        res_opt = profile(
            label, "optimised", tiled_attention, Q, K, V,
            flops       = flops,
            bytes_moved = bytes_opt,
            warmup      = 5,
            repeat      = 30,
            device_info = device_info,
        )

        speedup = res_opt.speedup_over(res_base)
        fp16_speedup = res_fp16.speedup_over(res_base)

        print_comparison(res_base, res_opt)

        rows.append({
            "Workload"         : "Attention",
            "Config"           : label,
            "Batch"            : B,
            "Heads"            : H,
            "SeqLen"           : S,
            "HeadDim"          : D,
            "FLOPs"            : flops,
            # Baseline
            "Base_Latency_ms"  : res_base.latency_ms,
            "Base_TFLOPS"      : res_base.tflops,
            "Base_BW_GBs"      : res_base.bandwidth_gbs,
            "Base_HWUtil_pct"  : res_base.hw_util_pct,
            "Base_AI"          : res_base.arith_intensity,
            "Base_Bottleneck"  : res_base.bottleneck,
            # FP16 intermediate
            "FP16_Latency_ms"  : res_fp16.latency_ms,
            "FP16_TFLOPS"      : res_fp16.tflops,
            "FP16_HWUtil_pct"  : res_fp16.hw_util_pct,
            "FP16_Speedup"     : round(fp16_speedup, 2),
            # Optimised
            "Opt_Latency_ms"   : res_opt.latency_ms,
            "Opt_TFLOPS"       : res_opt.tflops,
            "Opt_BW_GBs"       : res_opt.bandwidth_gbs,
            "Opt_HWUtil_pct"   : res_opt.hw_util_pct,
            "Opt_AI"           : res_opt.arith_intensity,
            "Opt_Bottleneck"   : res_opt.bottleneck,
            "Speedup"          : round(speedup, 2),
            "HWUtil_Gain_pct"  : round(res_opt.hw_util_pct - res_base.hw_util_pct, 2),
        })

        del Q, K, V
        torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",  type=str, default="all",
                        choices=["all", "baseline", "fp16", "optimised", "triton"])
    parser.add_argument("--quick", action="store_true",
                        help="Run only 2 configs (fast test)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected. Check your NVIDIA driver.")
        sys.exit(1)

    device_info = get_device_info()

    if args.mode != "all":
        # Single-mode pass (used with Nsight CLI)
        run_single_mode(args.mode, device_info)
        return

    df = run_full_benchmark(args.quick, device_info)

    os.makedirs("results", exist_ok=True)
    csv_path = "results/attention_results.csv"
    df.to_csv(csv_path, index=False)
    console.print(f"[green]✓ Results saved to {csv_path}[/green]")

    # Print summary table
    table = Table(title="Attention: Baseline vs Optimised Summary")
    table.add_column("Config",      style="cyan")
    table.add_column("Base (ms)",   justify="right")
    table.add_column("Opt (ms)",    justify="right")
    table.add_column("Speedup",     justify="right", style="green")
    table.add_column("Base Util%",  justify="right")
    table.add_column("Opt Util%",   justify="right", style="green")
    table.add_column("Bottleneck",  justify="center")

    for _, row in df.iterrows():
        table.add_row(
            row["Config"],
            f"{row['Base_Latency_ms']:.2f}",
            f"{row['Opt_Latency_ms']:.2f}",
            f"{row['Speedup']:.2f}×",
            f"{row['Base_HWUtil_pct']:.1f}%",
            f"{row['Opt_HWUtil_pct']:.1f}%",
            f"{row['Base_Bottleneck']}→{row['Opt_Bottleneck']}",
        )

    console.print(table)
    return df


if __name__ == "__main__":
    main()
