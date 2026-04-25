"""
Feature extraction for QF-IDS.

A raw 1-D channel signal is sliced into overlapping windows; each window is
summarised by a small set of statistics that together describe the local
"shape" of the noise. These per-window statistics -- not the raw samples --
are what the Isolation Forest learns from.

We use 6 features (mean, std, var, peak-to-peak, energy, skewness) because:
    - mean / std / var capture the location and spread of the noise -- a MITM
      attacker that injects packets typically shifts these.
    - peak_to_peak (max - min) catches transient spikes that std alone smooths
      out.
    - energy (sum of squares) responds to bursts of high-amplitude activity
      regardless of sign.
    - skewness captures asymmetry -- useful because attack-induced distortion
      is often one-sided rather than symmetric Gaussian noise.
"""

from typing import List

import numpy as np


FEATURE_NAMES: List[str] = [
    "mean",
    "std",
    "var",
    "peak_to_peak",
    "energy",
    "skewness",
]


def extract_features(signal: np.ndarray, window_size: int = 50) -> np.ndarray:
    """Slide a window over `signal` and compute 6 statistics per window.

    The returned array has shape `(len(signal) - window_size + 1, 6)` -- one
    row per window position, columns in the order given by `FEATURE_NAMES`.

    Args:
        signal:      1-D numpy array of channel measurements.
        window_size: Number of samples per window. Must be > 1 and
                     <= len(signal).

    Returns:
        2-D numpy array of shape (num_windows, 6), float dtype.
    """
    signal = np.asarray(signal, dtype=float)
    num_windows = len(signal) - window_size + 1
    features = np.empty((num_windows, len(FEATURE_NAMES)), dtype=float)

    for i in range(num_windows):
        window = signal[i:i + window_size]

        mean = float(np.mean(window))
        std = float(np.std(window))
        var = float(np.var(window))
        peak_to_peak = float(np.max(window) - np.min(window))
        energy = float(np.sum(window ** 2))

        # Manual skewness: third standardised moment.
        # Guard against division-by-zero on a perfectly flat window
        # (std == 0). scipy is intentionally avoided to keep deps minimal.
        if std > 1e-10:
            skewness = float(np.mean(((window - mean) / std) ** 3))
        else:
            skewness = 0.0

        features[i] = [mean, std, var, peak_to_peak, energy, skewness]

    return features
