"""
run_all.py
==========
UNIFIED entry point for the complete GPU Computing Research Project.

Objective 1: Application-Level GPU Profiling + Kernel Optimisation
Objective 2: Energy-Aware Multi-GPU Scheduling

Usage
-----
    python run_all.py              # Both objectives, full run
    python run_all.py --quick      # Fast test (2 configs per workload)
    python run_all.py --obj 1      # Objective 1 only
    python run_all.py --obj 2      # Objective 2 only
    python run_all.py --workload attention
    python run_all.py --figures-only
"""

import os, sys, time, argparse, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

HEADER = """
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  GPU Computing Research — Full Pipeline                              ║
  ║  Obj 1: Profiling + Kernel Optimisation  (RTX 40-series, CUDA 12)  ║
  ║  Obj 2: Energy-Aware Multi-GPU Scheduling (Simulation + Real HW)   ║
  ╚══════════════════════════════════════════════════════════════════════╝
"""

def check_cuda():
    try:
        import torch
        if not torch.cuda.is_available():
            print("  [WARN] No CUDA GPU detected — Obj1 requires GPU; Obj2 runs in simulation.\n")
            return False
        from profiling.profiler import get_device_info
        info = get_device_info()
        print(f"  GPU      : {info['name']}")
        print(f"  Arch     : {info['compute_arch']} (sm_{info['cuda_capability'].replace('.','')})")
        print(f"  VRAM     : {info['vram_gb']} GB")
        print(f"  Peak FP16: {info['peak_fp16_tflops']} TFLOP/s")
        print(f"  Peak BW  : {info['peak_mem_bw_gbs']} GB/s\n")
        return True
    except Exception as e:
        print(f"  [WARN] CUDA check failed: {e}\n")
        return False

def run_objective_1(quick, workload):
    print("=" * 64)
    print("  OBJECTIVE 1: GPU Profiling + Kernel Optimisation")
    print("=" * 64)
    for d in ["results", "results/figures", "results/tables"]:
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)

    import pandas as pd
    from profiling.profiler import get_device_info
    device_info = get_device_info()
    pd.DataFrame([device_info]).to_csv(
        os.path.join(ROOT, "results/device_info.csv"), index=False)

    t0 = time.time()
    if workload in ("all", "attention"):
        from workloads.attention.run_attention import run_full_benchmark as run_att
        run_att(quick, device_info).to_csv(
            os.path.join(ROOT, "results/attention_results.csv"), index=False)
    if workload in ("all", "gnn"):
        from workloads.gnn.run_gnn import run_full_benchmark as run_gnn
        run_gnn(quick, device_info).to_csv(
            os.path.join(ROOT, "results/gnn_results.csv"), index=False)
    if workload in ("all", "stencil"):
        from workloads.stencil.run_stencil import run_full_benchmark as run_sten
        run_sten(quick, device_info).to_csv(
            os.path.join(ROOT, "results/stencil_results.csv"), index=False)

    print(f"\n  Obj1 completed in {time.time()-t0:.1f}s — generating figures...")
    subprocess.run([sys.executable, os.path.join(ROOT, "generate_results.py")])

def run_objective_2():
    print("\n" + "=" * 64)
    print("  OBJECTIVE 2: Energy-Aware Multi-GPU Scheduling")
    print("=" * 64)
    t0 = time.time()
    subprocess.run([sys.executable,
                    os.path.join(ROOT, "gpu_scheduler", "run_benchmark.py")], check=True)
    print(f"\n  Obj2 benchmarks completed in {time.time()-t0:.1f}s — generating figures...")
    subprocess.run([sys.executable,
                    os.path.join(ROOT, "gpu_scheduler", "generate_plots.py")], check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick",        action="store_true")
    parser.add_argument("--obj",          type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--workload",     type=str, default="all",
                        choices=["all", "attention", "gnn", "stencil"])
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()

    print(HEADER)

    if args.figures_only:
        subprocess.run([sys.executable, os.path.join(ROOT, "generate_results.py")])
        subprocess.run([sys.executable,
                        os.path.join(ROOT, "gpu_scheduler", "generate_plots.py")])
        return

    has_gpu   = check_cuda()
    t_total   = time.time()

    if args.obj in (0, 1):
        if has_gpu:
            run_objective_1(args.quick, args.workload)
        else:
            print("  Skipping Objective 1 — no CUDA GPU detected.")

    if args.obj in (0, 2):
        run_objective_2()

    elapsed = time.time() - t_total
    print("\n" + "=" * 64)
    print(f"  PIPELINE COMPLETE  ({elapsed/60:.1f} min)")
    print("=" * 64)
    print("  Obj1 outputs  → results/")
    print("    figures/: roofline.png, hw_utilisation.png, speedups.png, bandwidth.png")
    print("    tables/ : summary_table.csv, bottleneck_table.csv, paper_table.tex")
    print("  Obj2 outputs  → gpu_scheduler/")
    print("    results/: exp1-4_*.json")
    print("    plots/  : fig1-6_*.png")
    print("=" * 64 + "\n")

if __name__ == "__main__":
    main()
