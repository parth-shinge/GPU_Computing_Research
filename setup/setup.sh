#!/bin/bash
# ============================================================
#  GPU Project Setup Script — Linux/Mac (RTX 40-series)
# ============================================================

echo "[1/5] Creating conda environment: gpu_project"
conda create -n gpu_project python=3.11 -y

echo "[2/5] Activating environment"
source activate gpu_project

echo "[3/5] Installing PyTorch 2.2 with CUDA 12.1"
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

echo "[4/5] Installing Triton and dependencies"
pip install triton numpy pandas matplotlib seaborn scipy tabulate pynvml rich tqdm

echo "[5/5] Installing PyTorch Geometric"
pip install torch_geometric
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

echo ""
echo "============================================================"
echo " Setup complete!"
echo " conda activate gpu_project"
echo " python run_all.py"
echo "============================================================"
