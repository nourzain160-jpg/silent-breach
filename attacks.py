"""Controlled sensor-manipulation scenarios used for offline evaluation."""
import numpy as np

SUPPORTED_ATTACKS = ("bias", "drift", "random", "replay")

def apply_attack(measurement, time, attack_type="bias", start_time=10.0,
                 end_time=15.0, magnitude=0.25, seed=123):
    clean = np.asarray(measurement, dtype=float)
    time = np.asarray(time, dtype=float)
    if clean.shape != time.shape:
        raise ValueError("measurement and time must have the same shape")
    if attack_type not in SUPPORTED_ATTACKS:
        raise ValueError(f"Unsupported attack_type: {attack_type}")
    attacked = clean.copy()
    labels = ((time >= start_time) & (time < end_time)).astype(np.int8)
    indices = np.flatnonzero(labels)
    if not len(indices):
        return attacked, labels

    if attack_type == "bias":
        attacked[indices] += magnitude
    elif attack_type == "drift":
        duration = max(end_time - start_time, 1e-12)
        ramp = (time[indices] - start_time) / duration
        attacked[indices] += magnitude * ramp
    elif attack_type == "random":
        rng = np.random.default_rng(seed)
        attacked[indices] += rng.normal(0.0, magnitude, size=len(indices))
    elif attack_type == "replay":
        delay = max(1, int(round(1.0 / (time[1] - time[0])))) if len(time) > 1 else 1
        source = np.maximum(indices - delay, 0)
        attacked[indices] = clean[source]
    return attacked, labels
