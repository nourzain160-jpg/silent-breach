"""Thresholding and persistence logic shared by detector evaluations."""
import numpy as np

def normalized_scores(residual, scale):
    residual = np.asarray(residual, dtype=float)
    scale = np.maximum(np.asarray(scale, dtype=float), 1e-9)
    return np.abs(residual) / scale

def threshold_scores(scores, threshold, consecutive_samples=1):
    scores = np.asarray(scores, dtype=float)
    raw = scores >= float(threshold)
    n = max(1, int(consecutive_samples))
    if n == 1:
        return raw.astype(np.int8)
    result = np.zeros(len(raw), dtype=np.int8)
    run = 0
    for i, flag in enumerate(raw):
        run = run + 1 if flag else 0
        if run >= n:
            result[i - n + 1:i + 1] = 1
    return result

def detect_attacks(innovation, innovation_std, threshold=3.5, consecutive_samples=3):
    scores = normalized_scores(innovation, innovation_std)
    return threshold_scores(scores, threshold, consecutive_samples)
