"""Parallel feature extraction.

- Librosa: ProcessPoolExecutor (CPU-bound, no shared state)
- PANNs: ThreadPoolExecutor (PyTorch releases GIL during inference)
"""

import os
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Union

import numpy as np

from genre_sorter.audio.loader import load_wav
from genre_sorter.audio.features import extract_librosa_features
from genre_sorter.cache.db import FeatureCache


def _extract_librosa_for_file(filepath: str) -> tuple[str, np.ndarray]:
    """Extract librosa features for a single file. Top-level for pickling."""
    y, sr = load_wav(filepath)
    feat = extract_librosa_features(y, sr)
    return filepath, feat


# Thread-local PANNs tagger — one model instance per thread
_thread_local = threading.local()


def _get_thread_tagger():
    """Get or create a PANNs tagger for the current thread."""
    if not hasattr(_thread_local, "tagger"):
        from panns_inference import AudioTagging
        _thread_local.tagger = AudioTagging(checkpoint_path=None, device="cpu")
    return _thread_local.tagger


def _extract_panns_for_file(filepath: str) -> tuple[str, np.ndarray]:
    """Extract PANNs embedding for a single file. Thread-safe."""
    import librosa as _librosa
    from genre_sorter.audio.embeddings import PANNS_SR

    y, sr = load_wav(filepath)
    if sr != PANNS_SR:
        y_32k = _librosa.resample(y, orig_sr=sr, target_sr=PANNS_SR)
    else:
        y_32k = y

    audio_batch = y_32k[np.newaxis, :]
    tagger = _get_thread_tagger()
    _, embedding = tagger.inference(audio_batch)
    return filepath, embedding[0].astype(np.float32)


def extract_batch_parallel(
    filepaths: list[str],
    feature_mode: str,
    cache: Union[FeatureCache, None],
    n_workers: int = 4,
    progress_callback=None,
    phase_label: str = "",
) -> np.ndarray:
    """Extract features for a batch of files with parallel extraction.

    - librosa: parallel across processes (CPU-bound)
    - panns: parallel across threads (PyTorch releases GIL)
    - combined: parallel librosa (processes), then parallel PANNs (threads),
      then concatenate. Two progress phases.

    Results are cached and returned in the original file order.
    """
    total = len(filepaths)
    results: dict[str, np.ndarray] = {}

    # 1. Check cache for all files
    uncached = []
    for fp in filepaths:
        if cache:
            cached = cache.get(fp, mode=feature_mode)
            if cached is not None:
                results[fp] = cached
                continue
        uncached.append(fp)

    if not uncached:
        for i, fp in enumerate(filepaths):
            if progress_callback:
                _emit_progress(progress_callback, i + 1, total, fp, phase_label)
        return np.vstack([results[fp] for fp in filepaths])

    cached_count = len(results)

    if feature_mode == "librosa":
        _parallel_librosa(
            uncached, results, cache, "librosa",
            n_workers, progress_callback, total, cached_count, phase_label,
        )

    elif feature_mode == "panns":
        _parallel_panns(
            uncached, results, cache, "panns",
            n_workers, progress_callback, total, cached_count, phase_label,
        )

    elif feature_mode == "combined":
        # Phase 1: parallel librosa (processes)
        librosa_results: dict[str, np.ndarray] = {}
        _parallel_librosa(
            uncached, librosa_results, None, "librosa",
            n_workers, progress_callback, total, cached_count,
            phase_label + " (librosa)" if phase_label else "librosa",
        )

        # Phase 2: parallel PANNs (threads)
        panns_results: dict[str, np.ndarray] = {}
        # Limit PANNs threads — each holds a model in memory (~300MB)
        panns_workers = min(n_workers, 3)
        _parallel_panns(
            uncached, panns_results, None, "panns",
            panns_workers, progress_callback, total, cached_count,
            phase_label + " (PANNs)" if phase_label else "PANNs",
        )

        # Concatenate and cache
        for fp in uncached:
            combined = np.concatenate([
                librosa_results[fp], panns_results[fp]
            ]).astype(np.float32)
            results[fp] = combined
            if cache:
                cache.put(fp, combined, mode=feature_mode)

    return np.vstack([results[fp] for fp in filepaths])


def _parallel_librosa(
    filepaths: list[str],
    results: dict[str, np.ndarray],
    cache: Union[FeatureCache, None],
    cache_mode: str,
    n_workers: int,
    progress_callback,
    total: int,
    done_count: int,
    phase_label: str,
):
    """Run librosa extraction in parallel using ProcessPoolExecutor."""
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(_extract_librosa_for_file, fp): fp
            for fp in filepaths
        }
        for future in as_completed(futures):
            fp = futures[future]
            filepath, feat = future.result()
            results[filepath] = feat
            if cache:
                cache.put(filepath, feat, mode=cache_mode)
            done_count += 1
            if progress_callback:
                _emit_progress(progress_callback, done_count, total, fp, phase_label)


def _parallel_panns(
    filepaths: list[str],
    results: dict[str, np.ndarray],
    cache: Union[FeatureCache, None],
    cache_mode: str,
    n_workers: int,
    progress_callback,
    total: int,
    done_count: int,
    phase_label: str,
):
    """Run PANNs extraction in parallel using ThreadPoolExecutor."""
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(_extract_panns_for_file, fp): fp
            for fp in filepaths
        }
        for future in as_completed(futures):
            fp = futures[future]
            filepath, feat = future.result()
            results[filepath] = feat
            if cache:
                cache.put(filepath, feat, mode=cache_mode)
            done_count += 1
            if progress_callback:
                _emit_progress(progress_callback, done_count, total, fp, phase_label)


def _emit_progress(callback, current, total, filepath, phase_label):
    filename = os.path.basename(filepath)
    label = f"{phase_label}: {filename}" if phase_label else filename
    callback(current, total, label)
