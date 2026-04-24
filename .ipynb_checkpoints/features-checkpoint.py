import numpy as np

def extract_features(signal, window_size=50):
    features = []

    for i in range(len(signal) - window_size):
        window = signal[i:i+window_size]

        mean = np.mean(window)
        std = np.std(window)
        var = np.var(window)

        features.append([mean, std, var])

    return np.array(features)