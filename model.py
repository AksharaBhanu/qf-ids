from sklearn.ensemble import IsolationForest

# Train model on normal data
def train_model(features):
    model = IsolationForest(contamination=0.05)
    
    # Train only on normal part
    model.fit(features[:400])
    
    return model


# Detect anomalies
def detect(model, features, signal_length):
    pred = model.predict(features)

    result = [0] * signal_length

    for i, p in enumerate(pred):
        if p == -1:  # anomaly detected
            for j in range(i, min(i+50, signal_length)):
                result[j] = 1

    return result