# GPU Computing Research — Objective 1
## Application-Level GPU Profiling & Kernel Optimisation
### RTX 40-series (Ada Lovelace) · CUDA 12.1 · PyTorch 2.2

---

## Project Structure

```
gpu_project/
│
├── run_all.py                  ← MAIN ENTRY POINT — run this
├── generate_results.py         ← Figures + tables generator
│
├── setup/
│   ├── setup.bat               ← Windows environment setup (run ONCE)
│   ├── setup.sh                ← Linux/Mac environment setup (run ONCE)
│   └── requirements.txt
│
├── profiling/
│   ├── profiler.py             ← Core profiling harness (latency, TFLOP/s, BW)
│   ├── roofline.py             ← Roofline model + all figures
│   └── nsight_guide.md         ← Exact Nsight Compute CLI commands
│
├── workloads/
│   ├── attention/
│   │   ├── attention_kernels.py  ← Baseline naive + FlashAttention-style tiled
│   │   └── run_attention.py      ← Attention profiling runner
│   │
│   ├── gnn/
│   │   ├── gnn_kernels.py        ← Baseline SpMM + dense tensor core reformat
│   │   └── run_gnn.py            ← GNN profiling runner
│   │
│   └── stencil/
│       ├── stencil_kernels.py    ← Baseline naive + shared-memory tiled
│       └── run_stencil.py        ← Stencil profiling runner
│
└── results/                    ← Auto-created on first run
    ├── attention_results.csv
    ├── gnn_results.csv
    ├── stencil_results.csv
    ├── device_info.csv
    ├── figures/
    │   ├── roofline.png          ← Paper Figure 1
    │   ├── hw_utilisation.png    ← Paper Figure 2
    │   ├── speedups.png          ← Paper Figure 3
    │   └── bandwidth.png         ← Paper Figure 4
    └── tables/
        ├── summary_table.csv     ← Paper Table I (data)
        ├── bottleneck_table.csv  ← Paper Table II (data)
        └── paper_table.tex       ← Ready to paste into .tex file
```

---

## Step 1 — Environment Setup (Do This Once)

### Windows
```
conda create -n gpu_project python=3.11 -y
conda activate gpu_project
pip install torch==2.2.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install triton numpy pandas matplotlib seaborn scipy tabulate pynvml rich tqdm
pip install torch_geometric
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
```

### Linux
```bash
conda create -n gpu_project python=3.11 -y && conda activate gpu_project
pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu121
pip install triton numpy pandas matplotlib seaborn scipy tabulate pynvml rich tqdm torch_geometric
```

### Verify GPU is visible
```
python -c "import torch; print(torch.cuda.get_device_name(0))"
```
Expected: `NVIDIA GeForce RTX 4060` (or your specific model)

---

## Step 2 — Quick Test (5 minutes)

```
conda activate gpu_project
cd gpu_project
python run_all.py --quick
```

This runs 2 configurations per workload. You should see:
```
  WORKLOAD 1 / 3 — TRANSFORMER ATTENTION
  Config: Small  (B=1,  S=512)
    Baseline  → Optimised:  X.XX× speedup
  Config: Medium (B=2, S=1024)
    ...
  WORKLOAD 2 / 3 — GNN SPARSE OPERATIONS
  ...
  WORKLOAD 3 / 3 — 3D STENCIL
  ...
  ✓ All results generated. Check results/ folder.
```

---

## Step 3 — Full Benchmark (20–40 minutes)

```
python run_all.py
```

---

## Step 4 — Nsight Compute Profiling (for paper counters)

After the Python benchmark, run Nsight Compute for counter-level data:

```bash
# Attention — baseline
ncu --set full --export results/ncu_attention_baseline \
    python workloads/attention/run_attention.py --mode baseline

# Attention — optimised
ncu --set full --export results/ncu_attention_optimised \
    python workloads/attention/run_attention.py --mode optimised

# GNN
ncu --set full --export results/ncu_gnn_baseline \
    python workloads/gnn/run_gnn.py --mode baseline

# Stencil
ncu --set full --export results/ncu_stencil_baseline \
    python workloads/stencil/run_stencil.py --mode baseline
```

See `profiling/nsight_guide.md` for the full list of metrics to report.

---

## Step 5 — Regenerate Figures Only

If you want to re-plot without re-running benchmarks:
```
python run_all.py --figures-only
```

---

## What Gets Measured (Paper Metrics)

| Metric                | How Collected               | Paper Location |
|-----------------------|-----------------------------|----------------|
| Latency (ms)          | CUDA Events (50 runs, median)| Table I        |
| Throughput (TFLOP/s)  | Computed from FLOPs/latency  | Table I        |
| HW Utilisation %      | TFLOP/s ÷ Peak FP16          | Table I, Fig 2 |
| Bandwidth (GB/s)      | Bytes ÷ latency              | Table I, Fig 4 |
| Arithmetic Intensity  | FLOPs ÷ bytes                | Fig 1 (roofline)|
| Bottleneck type       | AI vs ridge point            | Table II       |
| Speedup               | Baseline lat ÷ Opt lat       | Fig 3          |
| SM occupancy %        | Nsight Compute               | Paper §IV-A    |
| Warp stall cycles %   | Nsight Compute               | Paper §IV-A    |
| Tensor core util %    | Nsight Compute               | Paper §IV-B    |

---

## Kernel Implementations Summary

### Workload 1: Transformer Attention
| Variant    | Description                                  | Key Insight              |
|------------|----------------------------------------------|--------------------------|
| Baseline   | Naive FP32 — materialises full N×N in HBM    | HBM-bandwidth-bound      |
| FP16       | FP16 cast — halves bytes, same pattern       | Intermediate step        |
| Optimised  | Tiled fused SDPA (FlashAttention-2 style)    | Eliminates S×S HBM write |

### Workload 2: GNN SpMM
| Variant         | Description                              | Key Insight              |
|-----------------|------------------------------------------|--------------------------|
| Baseline Sparse | torch CSR SpMM — irregular memory access | Warp divergence, low occ.|
| Dense Reformat  | Pads adj. to dense — tensor cores        | 2–3× via regularity      |
| Fused Dense     | A @ (H@W) — reduces intermediate alloc  | Reduces memory pressure  |

### Workload 3: 3D Stencil
| Variant      | Description                                | Key Insight              |
|--------------|--------------------------------------------|--------------------------|
| Baseline     | Direct indexing — 7 separate HBM reads/pt  | Classic BW-bound stencil |
| Tiled (FP32) | conv3d — cuDNN tiled + halo reuse          | L1/L2 spatial reuse      |
| Tiled (FP16) | FP16 conv3d — tensor cores + halved BW    | Peak BW utilisation      |

---

## Troubleshooting

**`RuntimeError: No CUDA GPU found`**
```
nvidia-smi           # should show your GPU
nvcc --version       # should show CUDA 12.x
```

**`ImportError: No module named 'torch_scatter'`**
```
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
```

**`CUDA out of memory` on stencil**
- The 384³ config needs ~6 GB VRAM (FP32). It auto-skips if VRAM is insufficient.
- Use `--quick` flag to test only 64³ and 128³.

**Attention speedup is less than expected**
- Ensure `torch.backends.cuda.enable_flash_sdp(True)` is being called
- Check PyTorch version ≥ 2.0: `python -c "import torch; print(torch.__version__)"`

**Nsight Compute requires admin/sudo**
```
sudo ncu ...          # Linux
Run as Administrator  # Windows
```
