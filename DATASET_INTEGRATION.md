# Plugging in a Real Dataset

This guide explains how to swap the synthetic signal generator for a real
channel dataset (CSV, PCAP, etc.) once your teammate provides one.

Only **one file changes**: [`data.py`](data.py). Everything else
(`features.py`, `model.py`, `database.py`, `api.py`, `app.py`, `main.ipynb`)
stays untouched.

---

## The Contract

`generate_signal()` must return **exactly two numpy arrays of equal length**:

| Return value   | Type                | Meaning                                |
|----------------|---------------------|----------------------------------------|
| `signal`       | 1-D float `ndarray` | Channel measurements                   |
| `ground_truth` | 1-D int `ndarray`   | `0` = normal sample, `1` = attack sample |

As long as you honour this contract, nothing else needs changing.

`generate_normal_only(size)` should return a 1-D float `ndarray` of clean,
attack-free samples — used to train the Isolation Forest without leaking the
attack distribution into the model.

---

## Option A — CSV dataset

Suppose your teammate gives you `channel_data.csv` with columns
`timestamp, measurement, label`:

```python
# data.py
import os
from typing import Optional, Tuple
import numpy as np
import pandas as pd

DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "channel_data.csv"
)


def generate_signal(seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load real channel measurements + ground-truth labels from CSV."""
    df = pd.read_csv(DATA_PATH)
    signal = df["measurement"].to_numpy(dtype=float)
    ground_truth = df["label"].to_numpy(dtype=int)
    return signal, ground_truth


def generate_normal_only(size: int = 1000, seed: Optional[int] = None) -> np.ndarray:
    """Return only the normal (label == 0) samples for training."""
    df = pd.read_csv(DATA_PATH)
    normal = df.loc[df["label"] == 0, "measurement"].to_numpy(dtype=float)
    return normal[:size] if size <= len(normal) else normal
```

---

## Option B — PCAP / Scapy capture

If the teammate hands over a `.pcap` packet capture:

```python
# data.py
import os
from typing import Optional, Tuple
import numpy as np
from scapy.all import rdpcap

PCAP_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "capture.pcap"
)


def generate_signal(seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Use packet inter-arrival times as the channel signal."""
    packets = rdpcap(PCAP_PATH)
    times = np.array([float(p.time) for p in packets])
    signal = np.diff(times)  # inter-arrival times

    # Labels need to come from somewhere:
    #   - a sidecar CSV with attack window start/end timestamps
    #   - a manually labelled column added during capture
    # Replace this stub with whatever labelling source you have.
    ground_truth = np.zeros(len(signal), dtype=int)

    return signal, ground_truth


def generate_normal_only(size: int = 1000, seed: Optional[int] = None) -> np.ndarray:
    """Return only the normal portion of the capture for training."""
    signal, gt = generate_signal()
    normal = signal[gt == 0]
    return normal[:size] if size <= len(normal) else normal
```

> **Note:** Scapy is NOT in `requirements.txt` by default. If you go this
> route, add `scapy>=2.5.0` to `requirements.txt` and reinstall.

---

## Option C — Multiple CSV files (per-session captures)

If you have many small CSVs (one per experiment), concatenate them:

```python
import glob

def generate_signal(seed=None):
    files = sorted(glob.glob(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "*.csv"
    )))
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    signal = df["measurement"].to_numpy(dtype=float)
    ground_truth = df["label"].to_numpy(dtype=int)
    return signal, ground_truth
```

---

## Steps When the Dataset Arrives

1. **Drop the data file** (CSV / PCAP / folder) into the project root.
2. **Replace** `generate_signal()` (and `generate_normal_only()`) in
   `data.py` using the relevant template above.
3. **Delete the cached model** so the API retrains on the new data:
   ```bash
   rm saved_model.pkl saved_scaler.pkl logs.db
   ```
4. **Restart the API:**
   ```bash
   uvicorn api:app --reload
   ```
5. Open the dashboard at `http://localhost:8501`, click **Retrain Model**,
   then **Run Detection**.

---

## Verify the Swap Worked

Run the sanity check after replacing `data.py`:

```bash
python -c "from data import generate_signal; from features import extract_features; from model import train_model, detect, evaluate_model; s,gt=generate_signal(); f=extract_features(s); m,sc=train_model(f[:max(50,len(f)//2)]); r,_=detect(m,sc,f,len(s)); print(evaluate_model(r,gt)['report'])"
```

A clean classification report means everything is wired up correctly. The
exact accuracy will depend on your real data — for IDS, **prioritise
recall** (catching attacks) over precision (avoiding false alarms).

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `KeyError: 'measurement'` | CSV column names differ | Update column names in `pd.read_csv` reads |
| `ValueError: shapes don't match` | `signal` and `ground_truth` length mismatch | Verify both arrays are the same length before returning |
| Accuracy near 0 | `0` and `1` labels swapped | Flip with `ground_truth = 1 - ground_truth` |
| All samples flagged as attack | Training data contained attacks | Make `generate_normal_only` strictly filter `label == 0` |
| Dashboard shows old results | Cached model still in use | Delete `saved_model.pkl` + `saved_scaler.pkl` and click **Retrain Model** |

---

## Why This Design?

The synthetic signal is intentionally **isolated to one function in one
module** so a real-data swap is a 5-minute job, not an architectural
rewrite. The 6 statistical features in `features.py` are domain-agnostic —
they describe the *shape* of any 1-D signal, whether it comes from a
simulated Gaussian or a real packet trace.
