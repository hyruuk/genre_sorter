# Genre Sorter

A desktop application for sorting music files by genre using audio feature analysis and machine learning.

## Overview

Genre Sorter learns genre patterns from your existing organized music library, then uses that knowledge to classify and sort new tracks automatically. It combines hand-crafted audio features (librosa) with deep learning embeddings (PANNs) fed into a LightGBM classifier.

**Supported format:** WAV files only.

## Features

- **Recommend tab** — runs stratified cross-validation on your existing library to surface tracks that may be misclassified, sorted by confidence (least certain first)
- **Sort tab** — trains on your organized library and classifies a folder of unsorted WAV files, copying or moving them into genre subfolders
- Three feature extraction modes:
  - `librosa` — 559-dim hand-crafted features (MFCCs + deltas, mel spectrogram, chroma, spectral contrast, tonnetz, tempo, ZCR, RMS)
  - `panns` — 2048-dim deep learning embeddings via PANNs (Pretrained Audio Neural Networks)
  - `combined` — 2607-dim hybrid (default, most accurate)
- SQLite feature cache to skip re-extraction on repeat runs
- Confidence threshold filtering and preview/dry-run mode
- Parallel feature extraction for large libraries
- Dark-themed PyQt6 GUI

## Requirements

- Python 3.10+
- ~327 MB disk space for the PANNs pretrained model (downloaded automatically)

## Installation

```bash
bash setup.sh
```

This creates a virtual environment, installs all dependencies, and downloads the PANNs model.

## Usage

```bash
# Using the shell wrapper (no manual activation needed)
./genre-sorter.sh

# Or with the venv activated
source .venv/bin/activate
python main.py
```

### Recommend tab (analyze your library)

1. Select your organized music folder (structure: `root/GenreName/*.wav`)
2. Choose a feature mode and set minimum samples per genre
3. Click **Analyze** — the app runs cross-validation and lists every track with its predicted genre, actual genre, and confidence score
4. Tracks where prediction ≠ actual genre are highlighted — review them to find misclassified files

### Sort tab (classify new tracks)

1. Select your organized library as the **training folder**
2. Select a folder of unsorted WAV files to classify
3. Select an output folder where sorted genre subfolders will be created
4. Configure options (copy vs. move, confidence threshold, preview mode)
5. Click **Sort** — results appear in the table with per-track predictions and confidence

## Project structure

```
genre_sorter/
├── audio/
│   ├── features.py       # librosa feature extraction (559-dim)
│   ├── embeddings.py     # PANNs embedding extraction (2048-dim)
│   ├── loader.py         # WAV loading
│   └── parallel.py       # multiprocessing feature extraction
├── core/
│   ├── scanner.py        # genre tree / folder scanning
│   ├── analyze.py        # cross-validation analysis pipeline
│   ├── sort.py           # train + classify + file operations pipeline
│   └── file_ops.py       # safe copy / move helpers
├── ml/
│   └── classifier.py     # LightGBM classifier with CV support
└── gui/
    ├── main_window.py     # application window and tabs
    ├── analyze_tab.py     # Recommend tab
    ├── sort_tab.py        # Sort tab
    └── ...
```

## Dependencies

| Package | Purpose |
|---|---|
| librosa | Audio loading and hand-crafted feature extraction |
| panns-inference | PANNs deep learning audio embeddings |
| torch | Backend for PANNs inference |
| lightgbm | Gradient boosting classifier |
| scikit-learn | Cross-validation, label encoding |
| numpy / scipy | Numerical operations |
| soundfile | WAV file I/O |
| PyQt6 | Desktop GUI |
