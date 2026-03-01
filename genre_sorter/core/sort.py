"""Sort mode: classify new tracks and organize into genre folders."""

import os
from dataclasses import dataclass
from typing import Union

import numpy as np

from genre_sorter.audio.features import extract_features
from genre_sorter.audio.loader import load_wav
from genre_sorter.cache.db import FeatureCache
from genre_sorter.core.scanner import GenreTree, scan_flat_folder
from genre_sorter.core.file_ops import safe_copy, safe_move
from genre_sorter.ml.classifier import GenreClassifier


@dataclass
class SortTrackResult:
    """Result for a single sorted track."""
    filepath: str
    filename: str
    predicted_genre: str
    confidence: float
    probabilities: dict
    above_threshold: bool
    status: str  # "copied", "moved", "skipped", "error"
    dest_path: str = ""
    error: str = ""


@dataclass
class SortResult:
    """Complete sort operation result."""
    track_results: list
    n_sorted: int
    n_skipped: int
    n_errors: int
    output_folder: str = ""
    message: str = ""


def run_sort(
    genre_tree: GenreTree,
    to_sort_folder: str,
    output_folder: str,
    min_samples: int = 3,
    threshold: float = 0.0,
    use_move: bool = False,
    skip_below_threshold: bool = False,
    preview_only: bool = False,
    feature_mode: str = "combined",
    parallel: bool = False,
    n_workers: int = 4,
    cache: Union[FeatureCache, None] = None,
    progress_callback=None,
    file_callback=None,
) -> SortResult:
    """Train classifier on genre tree, then classify and sort new tracks."""
    output_folder = os.path.abspath(output_folder)

    # Scan to-sort folder FIRST — fail fast if nothing to sort
    to_sort_files = scan_flat_folder(to_sort_folder)
    if not to_sort_files:
        return SortResult(
            track_results=[], n_sorted=0, n_skipped=0, n_errors=0,
            output_folder=output_folder,
            message=f"No WAV files found in: {to_sort_folder}",
        )

    # Filter training genres
    filtered = genre_tree.filter_min_samples(min_samples)
    train_pairs = filtered.all_tracks

    if not train_pairs:
        return SortResult(
            track_results=[], n_sorted=0, n_skipped=0, n_errors=0,
            output_folder=output_folder,
            message=f"No training genres with >= {min_samples} samples.",
        )

    train_files = [p[0] for p in train_pairs]
    train_labels = [p[1] for p in train_pairs]

    # Extract training features
    if progress_callback:
        progress_callback(0, len(train_files), "Extracting training features...")
    X_train = _extract_batch(
        train_files, feature_mode, cache, progress_callback,
        phase_label="Training", parallel=parallel, n_workers=n_workers,
    )

    # Train
    if progress_callback:
        progress_callback(0, 1, "Training classifier...")
    classifier = GenreClassifier()
    classifier.train(X_train, train_labels)

    # Extract features for to-sort files
    if progress_callback:
        progress_callback(0, len(to_sort_files), "Extracting features for new tracks...")
    X_sort = _extract_batch(
        to_sort_files, feature_mode, cache, progress_callback,
        phase_label="Classifying", parallel=parallel, n_workers=n_workers,
    )

    # Predict
    predictions = classifier.predict(X_sort, threshold=threshold)

    # Process results
    results = []
    n_sorted = 0
    n_skipped = 0
    n_errors = 0

    for i, (fp, pred) in enumerate(zip(to_sort_files, predictions)):
        filename = os.path.basename(fp)

        if skip_below_threshold and not pred.above_threshold:
            result = SortTrackResult(
                filepath=fp,
                filename=filename,
                predicted_genre=pred.predicted_genre,
                confidence=pred.confidence,
                probabilities=pred.probabilities,
                above_threshold=pred.above_threshold,
                status="skipped",
            )
            n_skipped += 1
        elif preview_only:
            result = SortTrackResult(
                filepath=fp,
                filename=filename,
                predicted_genre=pred.predicted_genre,
                confidence=pred.confidence,
                probabilities=pred.probabilities,
                above_threshold=pred.above_threshold,
                status="preview",
            )
            n_sorted += 1
        else:
            dest_dir = os.path.join(output_folder, pred.predicted_genre)
            try:
                if use_move:
                    dest = safe_move(fp, dest_dir)
                    status = "moved"
                else:
                    dest = safe_copy(fp, dest_dir)
                    status = "copied"
                result = SortTrackResult(
                    filepath=fp,
                    filename=filename,
                    predicted_genre=pred.predicted_genre,
                    confidence=pred.confidence,
                    probabilities=pred.probabilities,
                    above_threshold=pred.above_threshold,
                    status=status,
                    dest_path=dest,
                )
                n_sorted += 1
            except Exception as e:
                result = SortTrackResult(
                    filepath=fp,
                    filename=filename,
                    predicted_genre=pred.predicted_genre,
                    confidence=pred.confidence,
                    probabilities=pred.probabilities,
                    above_threshold=pred.above_threshold,
                    status="error",
                    error=str(e),
                )
                n_errors += 1

        results.append(result)
        if file_callback:
            file_callback(result)

    return SortResult(
        track_results=results,
        n_sorted=n_sorted,
        n_skipped=n_skipped,
        n_errors=n_errors,
        output_folder=output_folder,
    )


def _extract_batch(
    filepaths: list,
    feature_mode: str,
    cache: Union[FeatureCache, None],
    progress_callback=None,
    phase_label: str = "",
    parallel: bool = False,
    n_workers: int = 4,
) -> np.ndarray:
    """Extract features for a batch of files."""
    if parallel:
        from genre_sorter.audio.parallel import extract_batch_parallel
        return extract_batch_parallel(
            filepaths, feature_mode, cache,
            n_workers=n_workers,
            progress_callback=progress_callback,
            phase_label=phase_label,
        )

    # Sequential fallback
    features_list = []
    total = len(filepaths)

    for i, fp in enumerate(filepaths):
        filename = os.path.basename(fp)
        if progress_callback:
            label = f"{phase_label}: {filename}" if phase_label else filename
            progress_callback(i + 1, total, label)

        if cache:
            cached = cache.get(fp, mode=feature_mode)
            if cached is not None:
                features_list.append(cached)
                continue

        y, sr = load_wav(fp)
        feat = extract_features(y, sr, mode=feature_mode)

        if cache:
            cache.put(fp, feat, mode=feature_mode)

        features_list.append(feat)

    return np.vstack(features_list)
