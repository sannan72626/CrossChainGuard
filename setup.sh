#!/usr/bin/env bash
set -e

PYTHON=python3.11
VENV=".venv"

echo "==> Creating virtual environment with $PYTHON"
$PYTHON -m venv $VENV
source $VENV/bin/activate

echo "==> Upgrading pip"
pip install --upgrade pip

echo "==> Installing PyTorch (CUDA 12.1)"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "==> Installing torch-geometric"
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

echo "==> Installing remaining requirements"
pip install -r requirements.txt

echo "==> Installing Slither"
pip install slither-analyzer

echo ""
echo "Done. Activate the environment with:  source $VENV/bin/activate"
