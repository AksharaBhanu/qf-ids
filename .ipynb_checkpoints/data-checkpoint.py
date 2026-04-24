import numpy as np

def generate_signal():
    normal = np.random.normal(0.5, 0.02, 500)
    attack = np.random.normal(0.7, 0.08, 200)
    return np.concatenate([normal, attack])