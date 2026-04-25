"""
Streamlit dashboard for QF-IDS.

Lets a user log in (demo-only), tweak detection parameters from a sidebar,
retrain the model, run a detection pass against a freshly generated signal,
and inspect the results visually -- raw signal, anomaly score curve, metric
cards, confusion-matrix heatmap, aggregate stats, and run history.
"""

import hashlib
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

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


# --- DEMO-ONLY AUTH ---------------------------------------------------------
# This SHA-256 check replaces the original `if pwd == "1234"`. It is NOT real
# authentication -- a hardcoded hash is recoverable in seconds with a
# rainbow table. It is here only so the demo dashboard isn't trivially
# scrape-able. Replace with a proper auth provider for any real deployment.
DEMO_USERNAME = "admin"
DEMO_PASSWORD_SHA256 = hashlib.sha256(b"1234").hexdigest()

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "saved_model.pkl"
)
SCALER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "saved_scaler.pkl"
)


st.set_page_config(page_title="Quantum IDS", layout="wide")
init_db()


def _check_credentials(user: str, pwd: str) -> bool:
    pwd_hash = hashlib.sha256(pwd.encode("utf-8")).hexdigest()
    return user == DEMO_USERNAME and pwd_hash == DEMO_PASSWORD_SHA256


def login() -> None:
    st.title("Login Required")
    user = st.text_input("Username")
    pwd = st.text_input("Password", type="password")
    if st.button("Login"):
        if _check_credentials(user, pwd):
            st.session_state.auth = True
            st.rerun()
        else:
            st.error("Invalid credentials")


if "auth" not in st.session_state:
    login()
    st.stop()


# --- HEADER -----------------------------------------------------------------
st.title("Quantum Fingerprint Intrusion Detection System")
st.markdown(
    """
### Real-Time Channel Monitoring Dashboard

Detects anomalies in the channel's noise fingerprint using:
- Isolation Forest (unsupervised anomaly detection)
- Sliding-window statistical features
- Real-time visualisation and metrics
"""
)


# --- AGGREGATE STATS PANEL --------------------------------------------------
stats = get_stats()
s1, s2, s3, s4 = st.columns(4)
s1.metric("Total Runs", stats["total_runs"])
s2.metric("Attacks Detected", stats["attacks_detected"])
s3.metric(
    "Avg Accuracy",
    f"{stats['avg_accuracy']:.3f}" if stats["avg_accuracy"] is not None else "—",
)
s4.metric(
    "Avg F1",
    f"{stats['avg_f1']:.3f}" if stats["avg_f1"] is not None else "—",
)


# --- SIDEBAR CONTROLS -------------------------------------------------------
st.sidebar.header("Detection Parameters")
contamination = st.sidebar.slider(
    "Contamination (expected outlier fraction)",
    min_value=0.01, max_value=0.20, value=0.05, step=0.01,
)
window_size = st.sidebar.slider(
    "Window size", min_value=20, max_value=100, value=50, step=5,
)
attack_size = st.sidebar.slider(
    "Attack region size", min_value=50, max_value=500, value=200, step=10,
)

if st.sidebar.button("Retrain Model"):
    with st.spinner("Retraining on fresh normal signal..."):
        normal_signal = generate_normal_only(size=1000, seed=42)
        normal_features = extract_features(
            normal_signal, window_size=window_size
        )
        model, scaler = train_model(
            normal_features, contamination=contamination
        )
        save_model(
            model, scaler, model_path=MODEL_PATH, scaler_path=SCALER_PATH
        )
    st.sidebar.success("Model retrained.")

st.sidebar.markdown("---")
if st.sidebar.button("Logout"):
    st.session_state.clear()
    st.rerun()


# --- DETECTION PASS ---------------------------------------------------------
if st.button("Run Detection"):
    model, scaler = load_model(
        model_path=MODEL_PATH, scaler_path=SCALER_PATH
    )
    if model is None or scaler is None:
        # First-time bootstrap so the user isn't blocked by a missing
        # artefact on a fresh checkout.
        normal_signal = generate_normal_only(size=1000, seed=42)
        normal_features = extract_features(
            normal_signal, window_size=window_size
        )
        model, scaler = train_model(
            normal_features, contamination=contamination
        )
        save_model(
            model, scaler, model_path=MODEL_PATH, scaler_path=SCALER_PATH
        )

    signal, ground_truth = generate_signal(attack_size=attack_size)
    features = extract_features(signal, window_size=window_size)
    result, scores = detect(
        model, scaler, features, len(signal), window_size=window_size
    )
    metrics = evaluate_model(result, ground_truth)
    attack_points = int(np.sum(result))
    attack = bool(attack_points > 0)

    # Persist this run so the history panel + stats reflect it next refresh.
    insert_log(
        attack_detected=attack,
        attack_points=attack_points,
        signal_length=len(signal),
        metrics=metrics,
    )

    if attack:
        st.error("ATTACK DETECTED")
    else:
        st.success("SYSTEM SAFE")

    # --- METRIC CARDS ------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",  f"{metrics['accuracy']:.3f}")
    c2.metric("Precision", f"{metrics['precision']:.3f}")
    c3.metric("Recall",    f"{metrics['recall']:.3f}")
    c4.metric("F1 Score",  f"{metrics['f1_score']:.3f}")

    c5, c6 = st.columns(2)
    c5.metric("Total Data Points", len(signal))
    c6.metric("Attack Points Detected", attack_points)

    # --- SIGNAL + ANOMALY SCORE PLOT --------------------------------------
    fig, (ax_signal, ax_score) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=False
    )

    ax_signal.plot(signal, label="Channel Signal", linewidth=1)

    # Shade the TRUE attack region from ground truth so it's obvious
    # whether the detection actually lines up with reality.
    attack_idx = np.where(ground_truth == 1)[0]
    if len(attack_idx) > 0:
        ax_signal.axvspan(
            attack_idx[0], attack_idx[-1] + 1,
            color="red", alpha=0.12, label="True attack region",
        )

    anomaly_idx = np.where(result == 1)[0]
    if len(anomaly_idx) > 0:
        ax_signal.scatter(
            anomaly_idx, signal[anomaly_idx],
            label="Detected Attack", s=10, color="red",
        )
    ax_signal.set_title("Channel Behaviour vs Detected Attack")
    ax_signal.set_xlabel("Sample index")
    ax_signal.set_ylabel("Amplitude")
    ax_signal.legend()

    ax_score.plot(scores, label="Anomaly Score", color="purple", linewidth=1)
    # score_samples returns higher == more normal; 0 is a conventional
    # neutral reference for the eye, so draw it as a dashed threshold.
    ax_score.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax_score.set_title("Per-Window Anomaly Score")
    ax_score.set_xlabel("Window index")
    ax_score.set_ylabel("Score")
    ax_score.legend()

    fig.tight_layout()
    st.pyplot(fig)

    # --- CONFUSION MATRIX HEATMAP -----------------------------------------
    cm = np.array(metrics["confusion_matrix"])
    fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"],
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_title("Confusion Matrix")
    st.pyplot(fig_cm)

    with st.expander("Full classification report"):
        st.text(metrics["report"])


# --- RUN HISTORY ------------------------------------------------------------
st.markdown("---")
st.subheader("Run History")
logs = get_logs(limit=10)
if not logs:
    st.info("No detection runs yet. Click **Run Detection** above.")
else:
    df_logs = pd.DataFrame(logs)
    display_cols = [
        "timestamp", "attack_detected", "attack_points",
        "accuracy", "precision_score", "recall", "f1_score",
    ]
    display_cols = [c for c in display_cols if c in df_logs.columns]
    st.dataframe(df_logs[display_cols], use_container_width=True)

    # F1 trend over runs (oldest -> newest, left -> right).
    if "f1_score" in df_logs.columns and df_logs["f1_score"].notna().any():
        trend = df_logs[["timestamp", "f1_score"]].dropna().iloc[::-1]
        fig_trend, ax_trend = plt.subplots(figsize=(10, 2.5))
        ax_trend.plot(
            range(len(trend)), trend["f1_score"].values,
            marker="o", linewidth=1, color="teal",
        )
        ax_trend.set_ylim(0, 1.05)
        ax_trend.set_xlabel("Run (oldest -> newest)")
        ax_trend.set_ylabel("F1 Score")
        ax_trend.set_title("F1 Score Over Recent Runs")
        ax_trend.grid(alpha=0.3)
        st.pyplot(fig_trend)


st.markdown("---")
st.markdown("Built with scikit-learn + Streamlit | QF-IDS Project")
