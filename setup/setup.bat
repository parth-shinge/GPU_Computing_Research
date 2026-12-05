@echo off
REM ============================================================
REM  GPU Project Setup Script — Windows (RTX 40-series)
REM  Run this ONCE before anything else.
REM ============================================================

echo [1/5] Creating conda environment: gpu_project
conda create -n gpu_project python=3.11 -y

echo [2/5] Activating environment
call conda activate gpu_project

echo [3/5] Installing PyTorch 2.2 with CUDA 12.1 (RTX 40-series)
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

echo [4/5] Installing Triton and project dependencies
pip install triton numpy pandas matplotlib seaborn scipy tabulate pynvml rich tqdm

echo [5/5] Installing PyTorch Geometric (for GNN workload)
pip install torch_geometric
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

echo.
echo ============================================================
echo  Setup complete. To start:
echo    conda activate gpu_project
echo    cd gpu_project
echo    python run_all.py
echo ============================================================
pause
