#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo "=== Genre Sorter Setup ==="

# Create virtual environment
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
else
    echo "Virtual environment already exists."
fi

# Activate
source "$VENV_DIR/bin/activate"

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install the package in editable mode (installs all dependencies)
echo "Installing genre-sorter and dependencies..."
pip install -e "$SCRIPT_DIR"

# Verify installation
echo ""
echo "=== Verifying installation ==="
python3 -c "
import librosa; print(f'  librosa      {librosa.__version__}')
import soundfile; print(f'  soundfile    {soundfile.__version__}')
import numpy; print(f'  numpy        {numpy.__version__}')
import scipy; print(f'  scipy        {scipy.__version__}')
import sklearn; print(f'  scikit-learn {sklearn.__version__}')
import lightgbm; print(f'  lightgbm     {lightgbm.__version__}')
import torch; print(f'  torch        {torch.__version__}')
import panns_inference; print(f'  panns-inf    OK')
import PyQt6.QtCore; print(f'  PyQt6        {PyQt6.QtCore.PYQT_VERSION_STR}')
print()
print('All dependencies OK.')
"

# Download PANNs pretrained model (~327MB)
echo ""
echo "=== Downloading PANNs pretrained model ==="
python3 -c "
from genre_sorter.audio.embeddings import download_model
download_model()
"

echo ""
echo "=== Setup complete ==="
echo "To run:  source .venv/bin/activate && python main.py"
echo "Or use:  source .venv/bin/activate && genre-sorter"
