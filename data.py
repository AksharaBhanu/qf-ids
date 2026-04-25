"""
Data sources for QF-IDS.

Two backends are available, exposing the SAME `(signal, ground_truth)` contract
the rest of the pipeline expects:

1. Synthetic Gaussian generator -- fast, deterministic, useful for tests and
   the original demo.
2. CICIDS2017 loader -- real network-flow data from the Kaggle "Network
   Intrusion Dataset". Each CSV row is a flow; we project one numeric
   column ("Flow Bytes/s" by default) onto the 1-D signal axis and use the
   "BENIGN"/attack `Label` column as ground truth.

The DEFAULT bindings of `generate_signal` / `generate_normal_only` point to
the CICIDS loaders, so api.py and app.py automatically use real data without
any changes.

Contract reminder for any future swap:
    generate_signal(...) -> (signal: np.ndarray, ground_truth: np.ndarray)
        signal:        1-D float array of channel measurements
        ground_truth:  1-D int  array, 0 = normal, 1 = attack
    generate_normal_only(size, ...) -> np.ndarray  (1-D float, normal only)
"""

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd


# --- CICIDS2017 paths -------------------------------------------------------
DATASET_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dataset"
)
# Monday is 100% benign -- ideal for training the anomaly detector on
# guaranteed-normal traffic.
CICIDS_NORMAL_CSV = os.path.join(DATASET_DIR, "Monday-WorkingHours.pcap_ISCX.csv")
# Friday-DDoS has both BENIGN and DDoS labels -- ideal for evaluating
# detection. Override `csv_path=` to test against PortScan, Web Attacks etc.
CICIDS_ATTACK_CSV = os.path.join(
    DATASET_DIR, "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)

# The numeric column we project onto the 1-D signal axis. "Flow Bytes/s" is
# very discriminative for volumetric attacks (DDoS bursts dwarf normal
# traffic). We log-transform it because raw values span 0 .. millions and
# would overflow the energy / variance feature columns.
DEFAULT_FEATURE_COL = "Flow Bytes/s"
DEFAULT_LABEL_COL = "Label"
BENIGN_LABEL = "BENIGN"


# --- CICIDS2017 loaders -----------------------------------------------------
def _read_cicids(
    csv_path: str,
    feature_col: str = DEFAULT_FEATURE_COL,
    label_col: str = DEFAULT_LABEL_COL,
) -> pd.DataFrame:
    """Read a CICIDS CSV, strip column whitespace, drop NaN/inf rows."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    keep = [feature_col, label_col]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise KeyError(
            f"CICIDS file {csv_path} is missing columns {missing}. "
            f"Available: {df.columns.tolist()[:10]}..."
        )
    df = df[keep]
    df[feature_col] = pd.to_numeric(df[feature_col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


def generate_signal_from_cicids(
    normal_size: int = 500,
    attack_size: int = 200,
    csv_path: str = CICIDS_ATTACK_CSV,
    feature_col: str = DEFAULT_FEATURE_COL,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a 1-D signal + label array from a CICIDS attack-day CSV.

    We sample `normal_size` BENIGN flows then `attack_size` attack flows and
    concatenate them. Order = benign-then-attack mirrors the synthetic
    generator's layout, so the dashboard's "true attack region" shading
    still makes sense.

    Args:
        normal_size: Number of BENIGN flows to include.
        attack_size: Number of attack flows to include.
        csv_path:    CICIDS CSV containing both labels.
        feature_col: Numeric column to use as the signal axis.
        seed:        Sampling seed for reproducibility.

    Returns:
        Tuple `(signal, ground_truth)` -- 1-D numpy arrays, equal length.
    """
    df = _read_cicids(csv_path, feature_col=feature_col)

    benign = df[df[DEFAULT_LABEL_COL] == BENIGN_LABEL]
    attack = df[df[DEFAULT_LABEL_COL] != BENIGN_LABEL]

    n_benign = min(normal_size, len(benign))
    n_attack = min(attack_size, len(attack))
    benign_s = benign.sample(n=n_benign, random_state=seed)
    attack_s = attack.sample(n=n_attack, random_state=seed)

    raw = np.concatenate([
        benign_s[feature_col].to_numpy(dtype=float),
        attack_s[feature_col].to_numpy(dtype=float),
    ])
    # Log-transform compresses the 0 .. ~1e7 dynamic range into ~0 .. 16.
    # log1p handles zeros (DDoS often produces 0-byte aborted flows).
    signal = np.log1p(raw)

    ground_truth = np.concatenate([
        np.zeros(n_benign, dtype=int),
        np.ones(n_attack, dtype=int),
    ])
    return signal, ground_truth


def generate_normal_only_from_cicids(
    size: int = 1000,
    csv_path: str = CICIDS_NORMAL_CSV,
    feature_col: str = DEFAULT_FEATURE_COL,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Sample `size` BENIGN flows from a CICIDS CSV for training.

    Args:
        size:        Number of normal flows to return.
        csv_path:    CICIDS CSV (Monday is 100% BENIGN by default).
        feature_col: Numeric column to use as the signal axis.
        seed:        Sampling seed for reproducibility.

    Returns:
        1-D float numpy array of `size` log-transformed measurements.
    """
    df = _read_cicids(csv_path, feature_col=feature_col)
    df = df[df[DEFAULT_LABEL_COL] == BENIGN_LABEL]
    n = min(size, len(df))
    sample = df.sample(n=n, random_state=seed)
    return np.log1p(sample[feature_col].to_numpy(dtype=float))


# --- Synthetic fallback (kept for tests / offline use) ----------------------
def generate_signal_synthetic(
    normal_size: int = 500,
    attack_size: int = 200,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic Gaussian signal containing a MITM attack region.

    See `generate_signal_from_cicids` for the production path. This stays
    around as a deterministic fallback when the CICIDS CSVs aren't on disk.
    """
    rng = np.random.default_rng(seed)
    normal = rng.normal(loc=0.5, scale=0.02, size=normal_size)
    attack = rng.normal(loc=0.7, scale=0.08, size=attack_size)
    signal = np.concatenate([normal, attack])
    ground_truth = np.concatenate([
        np.zeros(normal_size, dtype=int),
        np.ones(attack_size, dtype=int),
    ])
    return signal, ground_truth


def generate_normal_only_synthetic(
    size: int = 1000,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Synthetic clean-normal signal for training (fallback)."""
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.5, scale=0.02, size=size)


# --- Public bindings --------------------------------------------------------
# Default to CICIDS if the dataset folder is present; otherwise fall back to
# the synthetic generators so the project still runs on a fresh checkout.
if os.path.isdir(DATASET_DIR) and os.path.exists(CICIDS_NORMAL_CSV):
    generate_signal = generate_signal_from_cicids
    generate_normal_only = generate_normal_only_from_cicids
else:
    generate_signal = generate_signal_synthetic
    generate_normal_only = generate_normal_only_synthetic
