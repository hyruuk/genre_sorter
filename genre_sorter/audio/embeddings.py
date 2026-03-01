"""PANNs pretrained audio embeddings (2048-dim)."""

import numpy as np
import librosa as _librosa

# Lazy-loaded singleton to avoid loading the model until needed
_tagger = None

PANNS_SR = 32000
PANNS_DIM = 2048


def _get_tagger():
    """Lazy-load the PANNs AudioTagging model (downloads on first use)."""
    global _tagger
    if _tagger is None:
        from panns_inference import AudioTagging
        _tagger = AudioTagging(checkpoint_path=None, device="cpu")
    return _tagger


def extract_panns_embedding(y: np.ndarray, sr: int) -> np.ndarray:
    """Extract a 2048-dim PANNs embedding from audio.

    Args:
        y: Mono audio signal (float32).
        sr: Sample rate (will be resampled to 32kHz for PANNs).

    Returns:
        1D numpy array of shape (2048,), dtype float32.
    """
    # Resample to 32kHz (PANNs requirement)
    if sr != PANNS_SR:
        y_32k = _librosa.resample(y, orig_sr=sr, target_sr=PANNS_SR)
    else:
        y_32k = y

    # Add batch dimension: (1, num_samples)
    audio_batch = y_32k[np.newaxis, :]

    tagger = _get_tagger()
    _, embedding = tagger.inference(audio_batch)

    return embedding[0].astype(np.float32)  # (2048,)


def is_available() -> bool:
    """Check if PANNs dependencies are installed."""
    try:
        import torch
        import panns_inference
        return True
    except ImportError:
        return False


def download_model():
    """Trigger PANNs model download (called by setup.sh)."""
    _get_tagger()
    print("PANNs model ready.")
