# GPU Computing Research

**Application-Level GPU Profiling, Kernel Optimisation & Energy-Aware Multi-GPU Scheduling**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![CUDA 12.1](https://img.shields.io/badge/CUDA-12.1-76b900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Architecture](https://img.shields.io/badge/Arch-Ada%20Lovelace-76b900.svg)](https://www.nvidia.com/en-us/geforce/ada-lovelace/)

---

## Overview

This repository contains the benchmarking, profiling, and scheduling framework for a two-part GPU computing research study:

1. **Objective 1 — Application-Level GPU Profiling & Kernel Optimisation**  
   Measures latency, throughput (TFLOP/s), hardware utilisation, effective memory bandwidth, and arithmetic intensity across three representative workloads (**Transformer Attention**, **GNN Sparse SpMM**, and **3D Stencil**), mapping each kernel variant onto a Roofline model to classify compute- vs. memory-bound bottlenecks.
2. **Objective 2 — Energy-Aware Multi-GPU Scheduling**  
   Evaluates a thermal-, efficiency-, and SLO-aware multi-GPU scheduler (`EnergyAwareScheduler`) with DVFS clock scaling against a `StaticRoundRobinScheduler` baseline across four experiments: workload performance, scheduler comparison, DVFS energy-efficiency sweep, and thermal timeline simulation.

---

## Repository Structure

```text
GPU_Computing_Research/
├── run_all.py                          # Unified CLI entry point (Objective 1 & Objective 2)
├── generate_results.py                 # Generates Objective 1 figures & LaTeX/CSV tables
│
├── setup/
│   ├── setup.bat                       # Windows conda + CUDA 12.1 environment setup
│   ├── setup.sh                        # Linux/macOS conda + CUDA 12.1 environment setup
│   └── requirements.txt                # Python package dependencies
│
├── profiling/
│   ├── profiler.py                     # CUDA-event timing, TFLOP/s, bandwidth & device info
│   ├── roofline.py                     # Roofline model & Objective 1 plotting utilities
│   └── nsight_guide.md                 # Nsight Compute (ncu) CLI commands & counter reference
│
├── workloads/                          # Objective 1 GPU workloads
│   ├── attention/
│   │   ├── attention_kernels.py        # Naive FP32, FP16, and FlashAttention-style tiled SDPA
│   │   └── run_attention.py            # Attention benchmark runner
│   ├── gnn/
│   │   ├── gnn_kernels.py              # CSR SpMM baseline, dense reformat & fused dense
│   │   └── run_gnn.py                  # GNN benchmark runner
│   └── stencil/
│       ├── stencil_kernels.py          # Direct 7-point indexing & cuDNN conv3d tiled (FP32/FP16)
│       └── run_stencil.py              # 3D Stencil benchmark runner
│
├── gpu_scheduler/                      # Objective 2 energy-aware multi-GPU scheduler
│   ├── run_benchmark.py                # Runs Experiments 1–4 and writes JSON outputs
│   ├── generate_plots.py               # Generates Objective 2 figures (fig1–fig6)
│   ├── scheduler/
│   │   └── energy_scheduler.py         # EnergyAwareScheduler, StaticRoundRobinScheduler & DVFS
│   ├── telemetry/
│   │   └── gpu_telemetry.py            # GPUTelemetryCollector (NVML / simulated telemetry)
│   ├── workloads/
│   │   └── workload_runner.py          # Workload runners & GPU hardware specs
│   ├── results/                        # Experiment JSON outputs (exp1–exp4)
│   └── plots/                          # Generated Objective 2 figures (fig1–fig6)
│
└── results/                            # Objective 1 CSVs, figures & publication tables
    ├── device_info.csv
    ├── attention_results.csv
    ├── gnn_results.csv
    ├── stencil_results.csv
    ├── figures/                        # roofline.png, hw_utilisation.png, speedups.png, bandwidth.png
    └── tables/                         # summary_table.csv, bottleneck_table.csv, paper_table.tex
```

---

## Environment Setup

### Automated Setup

- **Windows:**
  ```bat
  setup\setup.bat
  ```
- **Linux / macOS:**
  ```bash
  bash setup/setup.sh
  ```

### Manual Setup

```bash
conda create -n gpu_project python=3.11 -y
conda activate gpu_project

# PyTorch 2.2+ with CUDA 12.1
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

# Core dependencies
pip install -r setup/requirements.txt

# PyTorch Geometric extensions (for GNN workload)
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
```

### Verify CUDA Visibility

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Usage

Run the unified pipeline from the repository root:

```bash
conda activate gpu_project

# Run both objectives (full benchmark)
python run_all.py

# Quick smoke test (2 configurations per workload in Objective 1 + Objective 2)
python run_all.py --quick

# Run only Objective 1 (Profiling & Kernel Optimisation)
python run_all.py --obj 1

# Run a single Objective 1 workload
python run_all.py --obj 1 --workload attention   # or: gnn, stencil

# Run only Objective 2 (Energy-Aware Multi-GPU Scheduling; runs without a CUDA GPU)
python run_all.py --obj 2

# Regenerate all figures and tables from existing results
python run_all.py --figures-only
```

### Standalone Objective 2 Execution

```bash
python gpu_scheduler/run_benchmark.py
python gpu_scheduler/generate_plots.py
```

### Nsight Compute Counter Profiling (Objective 1)

For hardware counter-level metrics (SM occupancy, warp stall cycles, tensor core utilisation), run `ncu` on individual workload runners:

```bash
ncu --set full --export results/ncu_attention_baseline python workloads/attention/run_attention.py --mode baseline
ncu --set full --export results/ncu_attention_optimised python workloads/attention/run_attention.py --mode optimised
ncu --set full --export results/ncu_gnn_baseline python workloads/gnn/run_gnn.py --mode baseline
ncu --set full --export results/ncu_stencil_baseline python workloads/stencil/run_stencil.py --mode baseline
```

See [profiling/nsight_guide.md](profiling/nsight_guide.md) for the full list of Nsight Compute metrics.

---

## Methodology

### Objective 1: Workloads & Metrics

| Workload | Baseline | Optimised Variant(s) | Primary Bottleneck |
| :--- | :--- | :--- | :--- |
| **Transformer Attention** | Naive FP32 (materialises full $S \times S$ attention matrix in HBM) | FP16 cast; FlashAttention-2-style tiled fused SDPA | HBM bandwidth (baseline) $\rightarrow$ Compute / Tensor Cores |
| **GNN Sparse SpMM** | `torch` CSR SpMM (irregular memory access) | Dense reformat (Tensor Cores); Fused dense `A @ (H @ W)` | Memory latency / warp divergence |
| **3D Stencil** | Direct 7-point indexing (7 HBM reads/point) | `conv3d` cuDNN tiled (FP32 & FP16) | Memory bandwidth / L1–L2 spatial reuse |

Collected metrics include **median CUDA-event latency (ms)**, **throughput (TFLOP/s)**, **hardware utilisation (% of peak FP16)**, **effective bandwidth (GB/s)**, **arithmetic intensity (FLOP/byte)**, and **Roofline bottleneck classification**.

### Objective 2: Energy-Aware Multi-GPU Scheduling

`EnergyAwareScheduler` scores candidate `(task, gpu)` assignments using a configurable composite policy:

$$\text{score} = \alpha \cdot (1 - \text{thermal\_stress}) + \beta \cdot \text{flops\_per\_watt\_norm} + \gamma \cdot \text{slo\_headroom}, \qquad \alpha + \beta + \gamma = 1$$

Combined with DVFS frequency levels (`max`: 2520 MHz, `high`: 2100 MHz, `mid`: 1650 MHz), the benchmark suite evaluates:
1. **Experiment 1 (`exp1_workload_perf.json`)** — Baseline vs. optimised workload utilisation and energy.
2. **Experiment 2 (`exp2_scheduler_comparison.json`)** — `EnergyAwareScheduler` vs. `StaticRoundRobinScheduler`.
3. **Experiment 3 (`exp3_dvfs_sweep.json`)** — Frequency-level sweep across all three workloads.
4. **Experiment 4 (`exp4_thermal_timeline.json`)** — Simulated GPU temperature and power draw over time.

---

## Key Results

### Objective 1 (Measured on NVIDIA GeForce RTX 4060 Laptop GPU)
*Hardware profile: 24 SMs, 8.6 GB VRAM, 38.2 TFLOP/s peak FP16, 256.0 GB/s peak memory bandwidth.*

- **Transformer Attention**: Up to **8.66× speedup** (`Large: B=4, S=2048`, 33.844 ms $\rightarrow$ 3.909 ms), raising hardware utilisation from **5.4% to 46.9%**.
- **3D Stencil**: Up to **1.65× speedup** at `384³` (21.496 ms $\rightarrow$ 13.028 ms); smaller grids (`64³`, `128³`) remain overhead-bound under cuDNN `conv3d`.
- **GNN SpMM**: CSR SpMM outperforms naive dense reformatting on large sparse graphs (`V=32K`), highlighting the sparsity threshold at which dense Tensor Core padding becomes counterproductive.

Generated outputs:
- Figures: `results/figures/` (`roofline.png`, `hw_utilisation.png`, `speedups.png`, `bandwidth.png`)
- Tables: `results/tables/` (`summary_table.csv`, `bottleneck_table.csv`, `paper_table.tex`)

### Objective 2 (2-GPU Scheduler Comparison)

| Metric | Energy-Aware Scheduler (EAS) | Static Round-Robin (RR) |
| :--- | :---: | :---: |
| **SLO Compliance** | 100.0% | 100.0% |
| **Average Latency** | **1.131 s** | 2.436 s |
| **Total Energy** | **7.09 kJ** ($\pm 0.06$) | 13.10 kJ ($\pm 0.24$) |

Generated plots: `gpu_scheduler/plots/` (`fig1_workload_utilisation.png` through `fig6_flops_per_watt_heatmap.png`).

---

## Troubleshooting

- **`No CUDA GPU detected`**: Verify drivers and toolkit with `nvidia-smi` and `nvcc --version`. Note that Objective 2 (`--obj 2`) can still run in simulation mode without a CUDA GPU.
- **`ImportError: No module named 'torch_scatter'`**: Install matching PyG wheels for your PyTorch/CUDA build:
  ```bash
  pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
  ```
- **CUDA Out of Memory on 3D Stencil (`384³`)**: The largest FP32 stencil configuration requires ~6 GB VRAM and is skipped automatically if insufficient VRAM is available. Use `--quick` for `64³` and `128³` only.
- **Nsight Compute permission errors**: Run your terminal as **Administrator** on Windows or prefix with `sudo` on Linux.
