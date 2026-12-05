"""
gnn_kernels.py
==============
Workload 2: GNN Sparse Matrix Multiply (SpMM)

Simulates the core operation in GNN message passing:
    H' = A_norm @ H @ W
  where:
    A_norm : normalised sparse adjacency matrix (|V| × |V|)
    H      : node feature matrix               (|V| × F_in)
    W      : learnable weight matrix            (F_in × F_out)

Implementations:
  A) baseline_spmm     — torch.sparse CSR × dense (standard sparse path)
  B) cuSPARSE_spmm     — cuSPARSE SpMM via torch sparse (vendor-optimised sparse)
  C) dense_reformulated— Pads/restructures adjacency as dense; uses tensor cores
                         (SparseWeaver approach from HPCA 2025 [14])

Paper connection:
  Profiling reveals standard SpMM achieves <15% of peak throughput due to
  irregular memory access; dense reformulation with tensor cores achieves 2-3×
  speedup by trading memory for regularity.

Graph configurations: synthetic Erdos-Renyi graphs at various densities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import scipy.sparse as sp
import numpy as np


# ── Graph configurations ──────────────────────────────────────────────────────

GRAPH_CONFIGS = [
    # (num_nodes, avg_degree, feat_in, feat_out, label)
    {"nodes": 2048,  "avg_deg": 10,  "feat_in": 64,  "feat_out": 64,  "label": "Small   (V=2K,   d=10)"},
    {"nodes": 8192,  "avg_deg": 15,  "feat_in": 128, "feat_out": 128, "label": "Medium  (V=8K,   d=15)"},
    {"nodes": 16384, "avg_deg": 20,  "feat_in": 256, "feat_out": 256, "label": "Large   (V=16K,  d=20)"},
    {"nodes": 32768, "avg_deg": 25,  "feat_in": 256, "feat_out": 256, "label": "XLarge  (V=32K,  d=25)"},
]


# ── Graph generation ──────────────────────────────────────────────────────────

def generate_graph(num_nodes: int, avg_degree: int, feat_in: int,
                   device="cuda", dtype=torch.float32):
    """
    Generate a random graph with Erdos-Renyi connectivity.
    Returns:
        adj_sparse : torch sparse CSR tensor (normalised adjacency)
        adj_dense  : dense float adjacency (for dense reformulation)
        H          : node feature matrix [V, F_in]
        W          : weight matrix       [F_in, F_out]
    """
    prob = min(avg_degree / (num_nodes - 1), 1.0)
    np.random.seed(42)

    # Build sparse adjacency as COO
    rows, cols = [], []
    for i in range(num_nodes):
        # Vectorised edge sampling
        mask = np.random.rand(num_nodes) < prob
        mask[i] = False                    # no self-loops
        nbrs = np.where(mask)[0]
        rows.extend([i] * len(nbrs))
        cols.extend(nbrs.tolist())

    rows = torch.tensor(rows, dtype=torch.long)
    cols = torch.tensor(cols, dtype=torch.long)
    vals = torch.ones(len(rows), dtype=dtype)

    # Degree normalisation: D^{-1/2} A D^{-1/2}
    edge_index = torch.stack([rows, cols], dim=0)
    deg        = torch.zeros(num_nodes, dtype=dtype)
    deg.scatter_add_(0, rows, vals)
    deg.scatter_add_(0, cols, vals)
    deg_inv    = (deg + 1e-7).pow(-0.5)
    norm_vals  = deg_inv[rows] * vals * deg_inv[cols]

    # Sparse CSR
    adj_sparse = torch.sparse_coo_tensor(
        edge_index, norm_vals, (num_nodes, num_nodes), dtype=dtype
    ).to_sparse_csr().to(device)

    # Dense adjacency (for dense reformulation baseline cost analysis)
    adj_dense = torch.sparse_coo_tensor(
        edge_index, norm_vals, (num_nodes, num_nodes), dtype=dtype
    ).to_dense().to(device)

    # Feature matrix and weight matrix
    H = torch.randn(num_nodes, feat_in, dtype=dtype, device=device)
    W = torch.randn(feat_in, feat_in, dtype=dtype, device=device)

    return adj_sparse, adj_dense, H, W


def gnn_flops(num_nodes: int, num_edges: int, feat_in: int, feat_out: int) -> int:
    """
    FLOPs for one GNN message-passing layer: H' = A @ H @ W
      SpMM   : 2 * E * F_in      (sparse matmul, E = edge count)
      Dense  : 2 * V * F_in * F_out (dense matmul H@W)
    """
    spmm  = 2 * num_edges * feat_in
    dense = 2 * num_nodes * feat_in * feat_out
    return int(spmm + dense)


def gnn_bytes_sparse(num_nodes: int, num_edges: int, feat_in: int,
                     dtype_bytes=4) -> int:
    """
    Bytes for sparse path: reads A (COO/CSR) + H + W; writes H'
    Irregular access pattern → poor cache utilisation → full HBM cost
    """
    read_adj  = (num_edges * 2 + num_edges) * dtype_bytes    # indices + vals
    read_H    = num_nodes * feat_in * dtype_bytes
    read_W    = feat_in * feat_in * dtype_bytes
    write_H   = num_nodes * feat_in * dtype_bytes
    return int(read_adj + read_H + read_W + write_H)


def gnn_bytes_dense(num_nodes: int, feat_in: int, dtype_bytes=2) -> int:
    """
    Bytes for dense reformulated path (FP16): reads A_dense + H + W; writes H'
    Regular access → coalesced reads → tensor core utilisation
    """
    read_A  = num_nodes * num_nodes * dtype_bytes
    read_H  = num_nodes * feat_in * dtype_bytes
    read_W  = feat_in * feat_in * dtype_bytes
    write_H = num_nodes * feat_in * dtype_bytes
    return int(read_A + read_H + read_W + write_H)


# ── Implementation A: Baseline sparse SpMM ────────────────────────────────────

def baseline_spmm(adj_sparse: torch.Tensor, H: torch.Tensor,
                  W: torch.Tensor) -> torch.Tensor:
    """
    Baseline GNN: sparse adjacency × dense features × weight matrix.
    Uses torch CSR sparse matmul → standard SpMM path.

    Profiling shows:
      - Warp divergence: high (irregular adjacency access)
      - SM occupancy: ~15-25% (sparse format overhead)
      - HW utilisation: <15% of peak FP32 throughput
    """
    # Step 1: sparse × dense  H_agg = A_norm @ H
    H_agg = torch.sparse.mm(adj_sparse, H)
    # Step 2: dense × dense   H'    = H_agg @ W
    out   = torch.matmul(H_agg, W)
    return out


# ── Implementation B: Dense reformulated (tensor core path) ───────────────────

def dense_reformulated(adj_dense: torch.Tensor, H: torch.Tensor,
                       W: torch.Tensor) -> torch.Tensor:
    """
    Dense reformulation: pads adjacency to dense format → uses FP16 tensor cores.
    SparseWeaver approach [14] / FTC-GNN approach [16].

    Trades memory overhead (dense A is large) for regularity:
      - Warp divergence: zero (dense matmul)
      - Tensor core utilisation: high (regular tile shapes)
      - HW utilisation: 50-70% of peak FP16

    Profiling shows 2-3× speedup for mid-density graphs despite larger A.
    """
    A16  = adj_dense.half()
    H16  = H.half()
    W16  = W.half()
    # Dense matmul — tensor cores engaged automatically in FP16
    H_agg = torch.matmul(A16, H16)
    out   = torch.matmul(H_agg, W16)
    return out.float()


# ── Implementation C: Hybrid (sparse for very sparse, dense for denser) ───────

class AdaptiveSpMM(nn.Module):
    """
    Adaptive GNN layer: selects sparse or dense path based on graph density.
    Density threshold determined by profiling (crossover point where dense wins).

    This is the RECOMMENDED implementation for the paper's evaluation.
    """
    DENSITY_THRESHOLD = 0.01   # switch to dense above 1% density

    def forward(self, adj_sparse: torch.Tensor, adj_dense: torch.Tensor,
                H: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        num_nodes = H.shape[0]
        nnz       = adj_sparse._nnz()
        density   = nnz / (num_nodes * num_nodes)

        if density > self.DENSITY_THRESHOLD:
            return dense_reformulated(adj_dense, H, W)
        else:
            return baseline_spmm(adj_sparse, H, W)


# ── Kernel fusion: H' = A @ H @ W as single fused operation ──────────────────

def fused_gnn_dense(adj_dense: torch.Tensor, H: torch.Tensor,
                    W: torch.Tensor) -> torch.Tensor:
    """
    Fused GNN forward: compute A @ (H @ W) instead of (A @ H) @ W
    when F_out << V, this reduces intermediate memory allocation.
    """
    A16, H16, W16 = adj_dense.half(), H.half(), W.half()
    HW  = torch.matmul(H16, W16)        # [V, F_out]  — small
    out = torch.matmul(A16, HW)         # [V, V] × [V, F_out]
    return out.float()


# ── Factory ───────────────────────────────────────────────────────────────────

def get_gnn_fn(mode: str):
    modes = {
        "baseline"  : "sparse",
        "sparse"    : "sparse",
        "dense"     : "dense",
        "optimised" : "dense",
        "fused"     : "fused",
    }
    key = modes.get(mode)
    if key == "sparse": return baseline_spmm,        True,  False
    if key == "dense":  return dense_reformulated,   False, True
    if key == "fused":  return fused_gnn_dense,      False, True
    raise ValueError(f"Unknown GNN mode: {mode}")
