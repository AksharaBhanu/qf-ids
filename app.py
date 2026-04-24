import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# --- PAGE CONFIG ---
st.set_page_config(page_title="Quantum IDS", layout="wide")

# --- LOGIN ---
def login():
    st.title("🔐 Login Required")

    user = st.text_input("Username")
    pwd = st.text_input("Password", type="password")

    if st.button("Login"):
        if user == "admin" and pwd == "1234":
            st.session_state.auth = True
        else:
            st.error("Invalid credentials")

if "auth" not in st.session_state:
    login()
    st.stop()

# --- HEADER ---
st.title("🔐 Quantum Fingerprint Intrusion Detection System")

st.markdown("""
### 📡 Real-Time Channel Monitoring Dashboard

This system detects anomalies in communication channels using:
- 🤖 Machine Learning (Isolation Forest)
- 🌊 Noise pattern analysis
- 📊 Real-time visualization

👉 Click **Run Detection** to simulate channel behavior
""")

# --- SIGNAL GENERATION ---
def generate_signal():
    normal = np.random.normal(0.5, 0.02, 500)
    attack = np.random.normal(0.7, 0.08, 200)
    return np.concatenate([normal, attack])

# --- FEATURE EXTRACTION ---
def extract_features(signal, window_size=50):
    features = []
    for i in range(len(signal) - window_size):
        window = signal[i:i+window_size]
        features.append([np.mean(window), np.std(window), np.var(window)])
    return np.array(features)

# --- MODEL ---
def run_detection():
    signal = generate_signal()
    features = extract_features(signal)

    model = IsolationForest(contamination=0.05)
    model.fit(features[:400])

    pred = model.predict(features)

    result = np.zeros(len(signal))
    for i, p in enumerate(pred):
        if p == -1:
            result[i:i+50] = 1

    return signal, result

# --- BUTTON ---
if st.button("🚀 Run Detection"):
    signal, result = run_detection()

    attack = np.any(result == 1)

    # --- STATUS ---
    if attack:
        st.error("🚨 ATTACK DETECTED")
    else:
        st.success("✅ SYSTEM SAFE")

    # --- METRICS ---
    col1, col2 = st.columns(2)

    col1.metric("Total Data Points", len(signal))
    col2.metric("Attack Points Detected", int(np.sum(result)))

    # --- GRAPH ---
    fig, ax = plt.subplots(figsize=(10,4))

    ax.plot(signal, label="Normal Signal", linewidth=1)

    anomaly_idx = np.where(result == 1)
    ax.scatter(anomaly_idx, signal[anomaly_idx], label="Detected Attack", s=10)

    ax.set_title("Channel Behavior vs Attack Detection")
    ax.legend()

    st.pyplot(fig)

# --- FOOTER ---
st.markdown("---")
st.markdown("🚀 Built with Machine Learning + Streamlit | Quantum IDS Project")