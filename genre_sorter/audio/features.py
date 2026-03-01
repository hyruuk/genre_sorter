"""Audio feature extraction pipeline.

Supports three modes:
- "librosa": 559-dim handcrafted features only (Option B)
- "panns": 2048-dim PANNs embeddings only (Option C)
- "combined": 559 + 2048 = 2607-dim hybrid (Option D)
"""

import numpy as np
import librosa

from .feature_config import (
    N_MFCC, N_MELS, N_CHROMA, N_CONTRAST, N_TONNETZ,
    FEATURE_DIM_LIBROSA, FEATURE_DIM_COMBINED, PANNS_DIM,
    SUMMARY_STATS,
)


def _summarize_full(matrix: np.ndarray) -> np.ndarray:
    """Summarize a 2D (n_features, n_frames) matrix with mean/std/min/max per feature."""
    return np.concatenate([
        matrix.mean(axis=1),
        matrix.std(axis=1),
        matrix.min(axis=1),
        matrix.max(axis=1),
    ])


def _summarize_compact(matrix: np.ndarray) -> np.ndarray:
    """Summarize with mean/std only (for high-dimensional features like mel)."""
    return np.concatenate([
        matrix.mean(axis=1),
        matrix.std(axis=1),
    ])


def extract_librosa_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Extract 559-dimensional librosa feature vector from audio signal.

    Computes STFT once and reuses it for efficiency.
    """
    features = []

    # Compute STFT once — reuse for multiple features
    S = np.abs(librosa.stft(y))

    # --- MFCCs + deltas + delta-deltas (240 dims) ---
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(S**2), sr=sr, n_mfcc=N_MFCC)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    features.append(_summarize_full(mfcc))        # 20 * 4 = 80
    features.append(_summarize_full(mfcc_delta))   # 80
    features.append(_summarize_full(mfcc_delta2))  # 80

    del mfcc, mfcc_delta, mfcc_delta2

    # --- Mel spectrogram (256 dims) ---
    mel = librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel)
    features.append(_summarize_compact(mel_db))  # 128 * 2 = 256

    del mel, mel_db

    # --- Chroma (24 dims) ---
    chroma = librosa.feature.chroma_stft(S=S, sr=sr, n_chroma=N_CHROMA)
    features.append(_summarize_compact(chroma))  # 12 * 2 = 24

    del chroma

    # --- Spectral contrast (14 dims) ---
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=N_CONTRAST)
    features.append(_summarize_compact(contrast[:N_CONTRAST]))  # 7 * 2 = 14

    del contrast

    # --- Tonnetz (12 dims) ---
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
    features.append(_summarize_compact(tonnetz))  # 6 * 2 = 12

    del tonnetz

    # --- Spectral centroid (4 dims) ---
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
    features.append(_summarize_full(centroid))  # 1 * 4 = 4

    # --- Spectral rolloff (4 dims) ---
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)
    features.append(_summarize_full(rolloff))  # 1 * 4 = 4

    del centroid, rolloff

    # --- ZCR (2 dims) ---
    zcr = librosa.feature.zero_crossing_rate(y)
    features.append(_summarize_compact(zcr))  # 1 * 2 = 2

    del zcr

    # --- Tempo (1 dim) ---
    tempo = librosa.feature.tempo(y=y, sr=sr)
    features.append(np.array([tempo[0]]))  # 1

    # --- RMS (2 dims) ---
    rms = librosa.feature.rms(S=S)
    features.append(_summarize_compact(rms))  # 1 * 2 = 2

    del rms, S

    result = np.concatenate(features).astype(np.float32)
    assert result.shape == (FEATURE_DIM_LIBROSA,), (
        f"Feature vector has {result.shape[0]} dims, expected {FEATURE_DIM_LIBROSA}"
    )
    return result


def extract_features(y: np.ndarray, sr: int, mode: str = "combined") -> np.ndarray:
    """Extract features from audio signal.

    Args:
        y: Mono audio signal (float32).
        sr: Sample rate.
        mode: "librosa" (559-dim), "panns" (2048-dim), or "combined" (2607-dim).

    Returns:
        1D numpy array, dtype float32.
    """
    if mode == "librosa":
        return extract_librosa_features(y, sr)

    if mode == "panns":
        from .embeddings import extract_panns_embedding
        return extract_panns_embedding(y, sr)

    if mode == "combined":
        from .embeddings import extract_panns_embedding
        librosa_feat = extract_librosa_features(y, sr)
        panns_feat = extract_panns_embedding(y, sr)
        combined = np.concatenate([librosa_feat, panns_feat])
        assert combined.shape == (FEATURE_DIM_COMBINED,), (
            f"Combined vector has {combined.shape[0]} dims, expected {FEATURE_DIM_COMBINED}"
        )
        return combined

    raise ValueError(f"Unknown feature mode: {mode!r}. Use 'librosa', 'panns', or 'combined'.")


def get_feature_dim(mode: str) -> int:
    """Return the feature dimension for the given mode."""
    if mode == "librosa":
        return FEATURE_DIM_LIBROSA
    if mode == "panns":
        return PANNS_DIM
    if mode == "combined":
        return FEATURE_DIM_COMBINED
    raise ValueError(f"Unknown feature mode: {mode!r}")
