"""
Anomaly-detection model for QF-IDS.

Algorithm choice -- Isolation Forest:
    - Unsupervised: we only need clean "normal" data to train. Realistic for
      an IDS where attack examples are rare and varied.
    - Tree-based isolation has linear time complexity and works well in low
      dimensions like our 6-feature space.
    - Returns a continuous anomaly score, which the dashboard can plot.

Why scale features:
    - mean / std / var / peak_to_peak / energy / skewness live on different
      scales (e.g. energy is sums of squares, skewness is dimensionless).
    - Isolation Forest splits axis-aligned ranges; on raw scales the
      large-magnitude features dominate the splits and the small-magnitude
      ones are effectively ignored. StandardScaler removes that bias.

Persistence:
    - The fitted (model, scaler) pair is saved with joblib so the API doesn't
      need to retrain on every request.
"""

import os
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler


def train_model(
    features: np.ndarray,
    contamination: float = 0.05,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Tuple[IsolationForest, StandardScaler]:
    """Fit a StandardScaler + IsolationForest on guaranteed-normal features.

    Args:
        features:      2-D feature matrix from `extract_features`. Should
                       contain ONLY windows drawn from normal (no-attack)
                       signal -- otherwise the model learns the attack
                       distribution as "normal" and detection collapses.
        contamination: Expected fraction of outliers in inference data.
                       Used by IsolationForest to set its decision threshold.
        n_estimators:  Number of isolation trees in the ensemble. More trees
                       => more stable scores at the cost of training time.
        random_state:  Seed for reproducibility across runs.

    Returns:
        Tuple `(model, scaler)`. Both must be passed together to `detect`.
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    model = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(scaled)
    return model, scaler


def detect(
    model: IsolationForest,
    scaler: StandardScaler,
    features: np.ndarray,
    signal_length: int,
    window_size: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run anomaly detection and project per-window predictions onto samples.

    Each sample of the signal is covered by up to `window_size` overlapping
    windows. We mark a sample as attack only if MORE THAN HALF of the
    windows containing it were flagged anomalous -- a majority vote.

    A naive "mark all samples in any flagged window" rule produces
    severe boundary smearing: a single window straddling the
    normal/attack boundary flags `window_size` neighbouring normal samples
    as attack, which crushes precision. The majority vote inverts the
    windowing cleanly and gives both high recall and reasonable precision.

    Args:
        model:         Fitted IsolationForest from `train_model`.
        scaler:        Fitted StandardScaler from `train_model`.
        features:      Feature matrix to score (from `extract_features`).
        signal_length: Length of the original signal (so the per-sample
                       output array has the right size).
        window_size:   Window size used during feature extraction.

    Returns:
        Tuple `(result, scores)` where:
            - `result` is a 1-D int numpy array of length `signal_length`,
              0 = normal, 1 = attack.
            - `scores` is a 1-D float numpy array of per-window anomaly
              scores (`model.score_samples`). More negative => more
              anomalous.
    """
    scaled = scaler.transform(features)
    pred = model.predict(scaled)
    scores = model.score_samples(scaled)

    flagged = (pred == -1).astype(int)
    flag_counts = np.zeros(signal_length, dtype=int)
    cover_counts = np.zeros(signal_length, dtype=int)
    for i, f in enumerate(flagged):
        flag_counts[i:i + window_size] += f
        cover_counts[i:i + window_size] += 1
    # Avoid divide-by-zero for samples no window covers (shouldn't happen
    # when window_size <= signal_length, but cheap to guard).
    cover_counts = np.maximum(cover_counts, 1)
    result = (flag_counts > cover_counts // 2).astype(int)
    return result, scores


def evaluate_model(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
) -> Dict[str, object]:
    """Compute standard binary-classification metrics for the detector.

    Args:
        predictions:  1-D 0/1 array from `detect`.
        ground_truth: 1-D 0/1 array from the data generator.

    Returns:
        Dict with keys:
            accuracy         (float)
            precision        (float)  -- precision for the "attack" class
            recall           (float)  -- recall for the "attack" class
            f1_score         (float)
            confusion_matrix (list of lists, [[TN, FP], [FN, TP]])
            report           (str)    -- sklearn classification report
    """
    predictions = np.asarray(predictions, dtype=int)
    ground_truth = np.asarray(ground_truth, dtype=int)

    return {
        "accuracy": float(accuracy_score(ground_truth, predictions)),
        "precision": float(
            precision_score(ground_truth, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(ground_truth, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(ground_truth, predictions, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            ground_truth, predictions, labels=[0, 1]
        ).tolist(),
        "report": classification_report(
            ground_truth,
            predictions,
            target_names=["Normal", "Attack"],
            zero_division=0,
        ),
    }


def save_model(
    model: IsolationForest,
    scaler: StandardScaler,
    model_path: str = "saved_model.pkl",
    scaler_path: str = "saved_scaler.pkl",
) -> None:
    """Persist `(model, scaler)` to disk via joblib.

    Args:
        model:       Fitted IsolationForest.
        scaler:      Fitted StandardScaler.
        model_path:  Destination path for the model file.
        scaler_path: Destination path for the scaler file.
    """
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)


def load_model(
    model_path: str = "saved_model.pkl",
    scaler_path: str = "saved_scaler.pkl",
) -> Tuple[Optional[IsolationForest], Optional[StandardScaler]]:
    """Load a previously saved `(model, scaler)` pair.

    Args:
        model_path:  Path to a joblib-pickled IsolationForest.
        scaler_path: Path to a joblib-pickled StandardScaler.

    Returns:
        `(model, scaler)` if both files exist, otherwise `(None, None)` so
        the caller can fall back to training from scratch.
    """
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        return None, None
    return joblib.load(model_path), joblib.load(scaler_path)
