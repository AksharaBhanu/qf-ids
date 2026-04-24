from fastapi import FastAPI
import numpy as np

from data import generate_signal
from features import extract_features
from model import train_model, detect

# 🔥 NEW: database import
from database import init_db, insert_log, get_logs

app = FastAPI()

# 🔥 Initialize database
init_db()


@app.get("/")
def home():
    return {"status": "API Running"}


@app.get("/detect")
def run_detection():
    # Generate signal
    signal = generate_signal()

    # Extract features
    features = extract_features(signal)

    # Train model
    model = train_model(features)

    # Detect anomalies
    result = detect(model, features, len(signal))

    attack = bool(np.any(np.array(result) == 1))

    # 🔥 Store in database
    insert_log(attack)

    return {
        "attack_detected": attack,
        "signal_length": len(signal),
        "signal": signal.tolist(),
        "result": result
    }


# 🔥 NEW: logs endpoint
@app.get("/logs")
def logs():
    return get_logs()