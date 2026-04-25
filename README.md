# QF-IDS — Quantum Fingerprint Intrusion Detection System

> ML-based detection of Man-in-the-Middle (MITM) attacks via channel noise fingerprinting.

## Problem Statement

A communication channel has a unique, characteristic noise pattern — its
"fingerprint". When a Man-in-the-Middle attacker intercepts and relays
traffic, they unavoidably distort that fingerprint (extra latency, jitter,
amplitude shift). QF-IDS treats this as an **anomaly detection** problem:
learn what the channel's noise looks like under normal conditions, then flag
any window of traffic whose statistical shape no longer matches.

Once an attack is detected, the broader project redirects the attacker to a
honeypot. This repository implements the **ML / detection** component.

## Architecture

```
 ┌────────────────┐     ┌────────────────┐     ┌────────────────┐
 │   data.py      │ →   │  features.py   │ →   │   model.py     │
 │ signal +       │     │ sliding-window │     │ StandardScaler │
 │ ground truth   │     │ 6 statistics   │     │ + IsolationFor.│
 └────────────────┘     └────────────────┘     └───────┬────────┘
                                                       │
                                          ┌────────────┴────────────┐
                                          ▼                         ▼
                                 ┌────────────────┐        ┌────────────────┐
                                 │   api.py       │        │   app.py       │
                                 │ FastAPI:       │        │ Streamlit      │
                                 │ /detect /train │        │ dashboard      │
                                 │ /logs /stats   │        │ + metric cards │
                                 └───────┬────────┘        └───────┬────────┘
                                         │                         │
                                         └────────────┬────────────┘
                                                      ▼
                                             ┌────────────────┐
                                             │  database.py   │
                                             │ SQLite logs    │
                                             └────────────────┘
```

## Tech Stack

- **Python 3.10+**
- **scikit-learn** — Isolation Forest, StandardScaler, metrics
- **FastAPI + Uvicorn** — detection API
- **Streamlit** — interactive dashboard
- **SQLite** — run history & aggregate stats
- **joblib** — model persistence
- **matplotlib + seaborn** — plots & confusion-matrix heatmap

## Project Structure

```
QF_IDS/
├── data.py          # Synthetic signal + ground truth (swap for real dataset)
├── features.py      # 6-feature sliding-window extraction
├── model.py         # Train / detect / evaluate / save / load
├── database.py      # SQLite logging with context-managed connections
├── api.py           # FastAPI service (/detect, /train, /logs, /stats)
├── app.py           # Streamlit dashboard with sidebar controls
├── main.ipynb       # End-to-end notebook narrative
├── requirements.txt # Pinned dependencies
└── README.md        # You are here
```

## Quickstart for Reviewers

```bash
git clone https://github.com/AksharaBhanu/qf-ids.git
cd qf-ids
pip install -r requirements.txt

# (Optional) Real dataset for CICIDS mode:
#   Download from https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
#   Extract into a folder named "dataset/" inside the project root.
#   If you skip this, the project falls back to the synthetic generator.

streamlit run app.py     # dashboard on :8501  (login: admin / 1234)
# or
uvicorn api:app --reload # API on :8000
# or
jupyter notebook main.ipynb
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

**Run the notebook (recommended first):**
```bash
jupyter notebook main.ipynb
```

**Run the API:**
```bash
uvicorn api:app --reload
# then: curl http://localhost:8000/detect
```

**Run the dashboard:**
```bash
streamlit run app.py
# login: admin / 1234   (demo-only; password is SHA-256 hashed)
```

## Plugging in a Real Dataset

> **Full step-by-step guide with CSV / PCAP / multi-file templates:**
> [DATASET_INTEGRATION.md](DATASET_INTEGRATION.md)

The synthetic signal is intentionally isolated to **one function** in
**one module**. To switch to a real packet capture (Scapy / PyShark dump,
CSV of channel measurements, etc.), replace `generate_signal()` in
[`data.py`](data.py) with a function that returns the SAME signature:

```python
def generate_signal(...) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        signal:        1-D float array of channel measurements.
        ground_truth:  1-D int array, same length, 0 = normal, 1 = attack.
    """
```

A reasonable real-dataset CSV schema is `timestamp, measurement, label` —
load it with `pandas.read_csv` and return the two columns as numpy arrays.

**No other module needs to change.** `features.py`, `model.py`, `api.py`,
and `app.py` only depend on those two arrays.

## Evaluation Metrics

For an intrusion detector, raw accuracy can be misleading (a "predict
normal always" model scores high if attacks are rare). We track:

- **Accuracy** — overall fraction correct.
- **Precision** (attack class) — of the samples we flagged as attack, how
  many really were? Low precision → false alarms.
- **Recall** (attack class) — of the actual attack samples, how many did we
  catch? Low recall → attacks slip through.
- **F1 score** — harmonic mean of precision and recall, balances the two.
- **Confusion matrix** — `[[TN, FP], [FN, TP]]`, rendered as a heatmap in
  the dashboard.

For an IDS, **recall on the attack class is usually the most important
metric** — missing an attack is worse than a false alarm.

## Future Work

- Real packet captures via Scapy / PyShark.
- Multi-class attack classification (replay, injection, jamming, …).
- Honeypot redirection on detection.
- Online / streaming detection instead of batch over a fixed signal.
- Compare Isolation Forest vs. One-Class SVM vs. autoencoder baselines.
