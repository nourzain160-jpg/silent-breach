"""
Adaptive-KF reference implementation.

This file intentionally describes the existing adaptive normalized-innovation
detector accurately. It is not the PIML model and is not presented as a
validated hybrid/fused method.
"""
import numpy as np
from baseline_kf import run_kalman_filter
from detection import normalized_scores, threshold_scores

def run_proposed_detector(measurement, force, Ad, Bd, base_threshold=3.5,
                          consecutive_samples=3, adaptation_rate=0.002,
                          min_threshold=2.5, max_threshold=6.0):
    kf = run_kalman_filter(measurement, force, Ad, Bd)
    scores = normalized_scores(kf["innovation"], kf["innovation_std"])
    threshold = float(base_threshold)
    thresholds = np.zeros(len(scores), dtype=float)
    alarms = np.zeros(len(scores), dtype=np.int8)
    raw = np.zeros(len(scores), dtype=bool)
    for i, score in enumerate(scores):
        thresholds[i] = threshold
        raw[i] = score >= threshold
        # Update only on samples currently considered normal.
        if not raw[i]:
            threshold += adaptation_rate * (min(score, threshold) - threshold)
            threshold = float(np.clip(threshold, min_threshold, max_threshold))
    run = 0
    for i, flag in enumerate(raw):
        run = run + 1 if flag else 0
        if run >= max(1, consecutive_samples):
            alarms[i - consecutive_samples + 1:i + 1] = 1
    return {"scores": scores, "thresholds": thresholds, "alarms": alarms, "kf": kf}
