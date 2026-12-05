# Nsight Compute Profiling Guide
## For GPU Computing Research Paper — Objective 1

This guide gives you the **exact CLI commands** to run Nsight Compute
for paper-quality counter data on each workload.

---

## Step 1 — Verify Nsight Compute is installed

```
ncu --version
```

If missing, download from: https://developer.nvidia.com/nsight-compute

---

## Step 2 — Profile Baseline Attention Kernel

```bash
ncu --set full \
    --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
gpu__time_duration.sum \
    --target-processes all \
    --export results/ncu_attention_baseline \
    python workloads/attention/run_attention.py --mode baseline

ncu --import results/ncu_attention_baseline.ncu-rep
```

## Step 3 — Profile Optimised Attention Kernel

```bash
ncu --set full \
    --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
gpu__time_duration.sum \
    --target-processes all \
    --export results/ncu_attention_optimised \
    python workloads/attention/run_attention.py --mode optimised
```

## Step 4 — Profile GNN Sparse Kernel

```bash
ncu --set full \
    --export results/ncu_gnn_baseline \
    python workloads/gnn/run_gnn.py --mode baseline

ncu --set full \
    --export results/ncu_gnn_optimised \
    python workloads/gnn/run_gnn.py --mode optimised
```

## Step 5 — Profile Stencil Kernel

```bash
ncu --set full \
    --export results/ncu_stencil_baseline \
    python workloads/stencil/run_stencil.py --mode baseline

ncu --set full \
    --export results/ncu_stencil_optimised \
    python workloads/stencil/run_stencil.py --mode optimised
```

---

## Key Metrics to Report in Paper

| Metric                                              | Counter Name                                          |
|-----------------------------------------------------|-------------------------------------------------------|
| SM Throughput (% of peak)                           | `sm__throughput.avg.pct_of_peak_sustained_elapsed`   |
| Active Warp Occupancy (% of peak)                   | `sm__warps_active.avg.pct_of_peak_sustained_active`  |
| Global Load Bytes                                   | `l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum`       |
| Global Store Bytes                                  | `l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum`       |
| L1 Hit Rate                                         | `l1tex__t_sector_hit_rate.pct`                       |
| L2 Hit Rate                                         | `lts__t_sector_hit_rate.pct`                         |
| Tensor Core Active (% of peak)                      | `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` |
| Kernel Duration (us)                                | `gpu__time_duration.sum`                             |

---

## Nsight Systems — Full Timeline (Run Once)

```bash
nsys profile \
    --trace=cuda,nvtx,osrt \
    --output=results/nsys_full_pipeline \
    python run_all.py --nsys-mode

nsys stats results/nsys_full_pipeline.nsys-rep
```

---

## CUPTI Custom Counter Streaming (Advanced)

See `profiling/cupti_counter.py` for programmatic counter collection
that runs inline with each workload without needing the ncu CLI.
This is used in `run_all.py` for the automated results table.
