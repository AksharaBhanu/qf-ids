"""
FastAPI service exposing the QF-IDS detector.

Endpoints:
    GET  /         -- liveness ping.
    GET  /detect   -- generate a fresh signal, run detection, log results,
                      return rich JSON (signal, per-sample mask, per-window
                      anomaly scores, full metrics, confusion matrix).
    GET  /logs     -- recent detection runs (from SQLite).
    GET  /stats    -- aggregate stats across all runs.
    POST /train    -- retrain the model on a freshly generated normal-only
                      signal. `contamination` is taken from the query string.

The model is trained (or loaded from disk) ONCE on startup and reused across
requests -- the original implementation retrained on every /detect call,
which made requests slow and produced different results each time.
"""

import os
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException

from data import generate_normal_only, generate_signal
from database import get_logs, get_stats, init_db, insert_log
from features import extract_features
from model import (
    detect,
    evaluate_model,
    load_model,
    save_model,
    train_model,
)


WINDOW_SIZE = 50
TRAINING_NORMAL_SIZE = 1000
DEFAULT_CONTAMINATION = 0.05

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "saved_model.pkl"
)
SCALER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "saved_scaler.pkl"
)


app = FastAPI(title="QF-IDS API")


def _train_and_save(contamination: float = DEFAULT_CONTAMINATION) -> None:
    """Train on a fresh normal-only signal and persist the artefacts."""
    normal_signal = generate_normal_only(size=TRAINING_NORMAL_SIZE, seed=42)
    normal_features = extract_features(normal_signal, window_size=WINDOW_SIZE)
    model, scaler = train_model(normal_features, contamination=contamination)
    save_model(model, scaler, model_path=MODEL_PATH, scaler_path=SCALER_PATH)


@app.on_event("startup")
def _startup() -> None:
    """Initialise DB and ensure a trained model is on disk."""
    init_db()
    model, scaler = load_model(model_path=MODEL_PATH, scaler_path=SCALER_PATH)
    if model is None or scaler is None:
        _train_and_save()


@app.get("/")
def home() -> dict:
    """Liveness probe."""
    return {"status": "API Running"}


@app.get("/detect")
def run_detection(seed: Optional[int] = None) -> dict:
    """Run detection on a freshly generated signal and log the outcome.

    Args:
        seed: Optional RNG seed for the synthetic signal. Useful for
              reproducible demo runs.
    """
    model, scaler = load_model(model_path=MODEL_PATH, scaler_path=SCALER_PATH)
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. POST /train first.",
        )

    signal, ground_truth = generate_signal(seed=seed)
    features = extract_features(signal, window_size=WINDOW_SIZE)
    result, scores = detect(
        model, scaler, features, len(signal), window_size=WINDOW_SIZE
    )
    metrics = evaluate_model(result, ground_truth)

    attack_points = int(np.sum(result))
    attack = bool(attack_points > 0)

    insert_log(
        attack_detected=attack,
        attack_points=attack_points,
        signal_length=len(signal),
        metrics=metrics,
    )

    return {
        "attack_detected": attack,
        "attack_points": attack_points,
        "signal_length": len(signal),
        "signal": signal.tolist(),
        "ground_truth": ground_truth.tolist(),
        "result": result.tolist(),
        "scores": scores.tolist(),
        "metrics": {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "confusion_matrix": metrics["confusion_matrix"],
            "report": metrics["report"],
        },
    }


@app.get("/logs")
def logs(limit: int = 100) -> list:
    """Return recent detection-run records."""
    return get_logs(limit=limit)


@app.get("/stats")
def stats() -> dict:
    """Return aggregate stats across all detection runs."""
    return get_stats()


@app.post("/train")
def train(contamination: float = DEFAULT_CONTAMINATION) -> dict:
    """Retrain the model from scratch on a fresh normal-only signal.

    Args:
        contamination: Outlier fraction the IsolationForest should expect at
                       inference time. Must be in the open interval (0, 0.5).
    """
    if not (0.0 < contamination < 0.5):
        raise HTTPException(
            status_code=400,
            detail="contamination must be in (0, 0.5).",
        )
    _train_and_save(contamination=contamination)
    return {"status": "retrained", "contamination": contamination}
