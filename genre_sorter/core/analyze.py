"""Analyze mode: out-of-fold predictions to find misclassified tracks."""

import os
from dataclasses import dataclass
from typing import Union

import numpy as np

from genre_sorter.audio.features import extract_features
from genre_sorter.audio.loader import load_wav
from genre_sorter.cache.db import FeatureCache
from genre_sorter.core.scanner import GenreTree
from genre_sorter.ml.classifier import GenreClassifier, CVResults


@dataclass
class AnalyzeTrackResult:
    """Analysis result for a single track."""
    filepath: str
    filename: str
    current_genre: str
    predicted_genre: str
    confidence: float
    probabilities: dict
    is_match: bool


@dataclass
class AnalyzeResult:
    """Full analysis result."""
    track_results: list
    cv_results: CVResults
    excluded_genres: list  # genres below min_samples
    total_tracks_analyzed: int


def run_analysis(
    genre_tree: GenreTree,
    min_samples: int = 3,
    feature_mode: str = "combined",
    parallel: bool = False,
    n_workers: int = 4,
    cache: Union[FeatureCache, None] = None,
    progress_callback=None,
) -> AnalyzeResult:
    """Run analysis on a genre tree using out-of-fold predictions.

    Args:
        genre_tree: Scanned genre tree.
        min_samples: Minimum tracks per genre to include.
        feature_mode: "librosa", "panns", or "combined".
        parallel: Use parallel extraction for librosa features.
        n_workers: Number of worker processes (when parallel=True).
        cache: Optional feature cache.
        progress_callback: Called with (current, total, filename) for each track.

    Returns:
        AnalyzeResult with per-track predictions and CV metrics.
    """
    # Filter genres
    excluded = [g.name for g in genre_tree.excluded_genres(min_samples)]
    filtered = genre_tree.filter_min_samples(min_samples)
    pairs = filtered.all_tracks  # (filepath, genre)

    if not pairs:
        return AnalyzeResult(
            track_results=[],
            cv_results=CVResults(
                accuracy=0.0, per_class_f1={}, k_folds=0,
                predictions=np.array([]), pred_probabilities=np.array([]),
            ),
            excluded_genres=excluded,
            total_tracks_analyzed=0,
        )

    # Extract features
    filepaths = [p[0] for p in pairs]
    labels = [p[1] for p in pairs]
    X = _extract_features_batch(
        filepaths, feature_mode, cache, progress_callback,
        parallel=parallel, n_workers=n_workers,
    )

    # Cross-validate
    classifier = GenreClassifier()
    cv_results = classifier.cross_validate(X, labels)

    # Build per-track results
    track_results = []
    classes = classifier.classes
    for i, (fp, genre) in enumerate(pairs):
        prob_dict = {
            classes[j]: float(cv_results.pred_probabilities[i, j])
            for j in range(len(classes))
        }
        pred_idx = cv_results.predictions[i]
        predicted = classes[pred_idx]
        confidence = float(cv_results.pred_probabilities[i, pred_idx])

        track_results.append(AnalyzeTrackResult(
            filepath=fp,
            filename=os.path.basename(fp),
            current_genre=genre,
            predicted_genre=predicted,
            confidence=confidence,
            probabilities=prob_dict,
            is_match=(predicted == genre),
        ))

    # Sort by confidence ascending (most uncertain first)
    track_results.sort(key=lambda r: r.confidence)

    return AnalyzeResult(
        track_results=track_results,
        cv_results=cv_results,
        excluded_genres=excluded,
        total_tracks_analyzed=len(pairs),
    )


def _extract_features_batch(
    filepaths: list,
    feature_mode: str,
    cache: Union[FeatureCache, None],
    progress_callback=None,
    parallel: bool = False,
    n_workers: int = 4,
) -> np.ndarray:
    """Extract features for a list of files, using cache when available."""
    if parallel:
        from genre_sorter.audio.parallel import extract_batch_parallel
        return extract_batch_parallel(
            filepaths, feature_mode, cache,
            n_workers=n_workers,
            progress_callback=progress_callback,
        )

    # Sequential fallback
    features_list = []
    total = len(filepaths)

    for i, fp in enumerate(filepaths):
        if progress_callback:
            progress_callback(i + 1, total, os.path.basename(fp))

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
