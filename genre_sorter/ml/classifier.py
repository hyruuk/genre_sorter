"""LightGBM genre classifier with cross-validation support."""

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb


@dataclass
class PredictionResult:
    """Result for a single track prediction."""
    predicted_genre: str
    confidence: float  # top probability
    probabilities: dict[str, float]  # genre → probability
    above_threshold: bool


@dataclass
class CVResults:
    """Cross-validation results."""
    accuracy: float
    per_class_f1: dict[str, float]
    k_folds: int
    predictions: np.ndarray  # out-of-fold predicted labels (encoded)
    pred_probabilities: np.ndarray  # out-of-fold probabilities (n_samples, n_classes)


class GenreClassifier:
    """LightGBM-based genre classifier."""

    def __init__(self):
        self._model: lgb.LGBMClassifier | None = None
        self._label_encoder = LabelEncoder()
        self._classes: list[str] = []

    @property
    def classes(self) -> list[str]:
        return self._classes

    def train(self, X: np.ndarray, y: list[str]) -> None:
        """Train the classifier on feature matrix X with genre labels y."""
        y_encoded = self._label_encoder.fit_transform(y)
        self._classes = list(self._label_encoder.classes_)

        self._model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=7,
            min_child_samples=3,
            class_weight="balanced",
            verbose=-1,
            n_jobs=-1,
        )
        self._model.fit(X, y_encoded)

    def predict(
        self, X: np.ndarray, threshold: float = 0.0
    ) -> list[PredictionResult]:
        """Predict genres for feature matrix X.

        Args:
            X: Feature matrix (n_samples, n_features).
            threshold: Confidence threshold for above_threshold flag.

        Returns:
            List of PredictionResult, one per sample.
        """
        proba = self._model.predict_proba(X)
        results = []
        for i in range(len(X)):
            prob_dict = {
                genre: float(proba[i, j])
                for j, genre in enumerate(self._classes)
            }
            top_idx = np.argmax(proba[i])
            confidence = float(proba[i, top_idx])
            predicted = self._classes[top_idx]
            results.append(PredictionResult(
                predicted_genre=predicted,
                confidence=confidence,
                probabilities=prob_dict,
                above_threshold=confidence >= threshold,
            ))
        return results

    def cross_validate(self, X: np.ndarray, y: list[str]) -> CVResults:
        """Run stratified K-fold cross-validation with out-of-fold predictions.

        K is set to min(5, smallest_class_count), at least 2.
        """
        y_encoded = self._label_encoder.fit_transform(y)
        self._classes = list(self._label_encoder.classes_)
        n_classes = len(self._classes)

        # Determine K
        class_counts = np.bincount(y_encoded)
        smallest = int(class_counts[class_counts > 0].min())
        k = max(2, min(5, smallest))

        oof_preds = np.zeros(len(y_encoded), dtype=int)
        oof_proba = np.zeros((len(y_encoded), n_classes), dtype=np.float64)

        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

        for train_idx, val_idx in skf.split(X, y_encoded):
            model = lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=7,
                min_child_samples=3,
                class_weight="balanced",
                verbose=-1,
                n_jobs=-1,
            )
            model.fit(X[train_idx], y_encoded[train_idx])
            val_proba = model.predict_proba(X[val_idx])
            oof_proba[val_idx] = val_proba
            oof_preds[val_idx] = np.argmax(val_proba, axis=1)

        # Compute metrics
        accuracy = float(np.mean(oof_preds == y_encoded))

        # Per-class F1
        per_class_f1 = {}
        for cls_idx, cls_name in enumerate(self._classes):
            mask_true = y_encoded == cls_idx
            mask_pred = oof_preds == cls_idx
            tp = int(np.sum(mask_true & mask_pred))
            fp = int(np.sum(~mask_true & mask_pred))
            fn = int(np.sum(mask_true & ~mask_pred))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )
            per_class_f1[cls_name] = round(f1, 4)

        return CVResults(
            accuracy=accuracy,
            per_class_f1=per_class_f1,
            k_folds=k,
            predictions=oof_preds,
            pred_probabilities=oof_proba,
        )

    def save(self, path: str | Path) -> None:
        """Save trained model to disk."""
        data = {
            "model": self._model,
            "label_encoder": self._label_encoder,
            "classes": self._classes,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str | Path) -> None:
        """Load trained model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._model = data["model"]
        self._label_encoder = data["label_encoder"]
        self._classes = data["classes"]
