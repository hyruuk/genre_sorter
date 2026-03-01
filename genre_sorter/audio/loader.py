"""WAV audio loading with mono conversion."""

import numpy as np
import soundfile as sf

from .feature_config import EXPECTED_SR


def load_wav(filepath: str) -> tuple[np.ndarray, int]:
    """Load a WAV file, convert to mono float32.

    Returns:
        (audio_signal, sample_rate) — mono float32 array and sample rate.

    Raises:
        ValueError: If sample rate doesn't match expected 44100 Hz.
        RuntimeError: If file cannot be read.
    """
    y, sr = sf.read(filepath, dtype="float32")

    if sr != EXPECTED_SR:
        raise ValueError(
            f"Expected sample rate {EXPECTED_SR}, got {sr} for {filepath}"
        )

    # Stereo to mono: average channels
    if y.ndim == 2:
        y = y.mean(axis=1)

    return y, sr
