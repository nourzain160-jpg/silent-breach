"""Two-state Kalman-filter baseline."""
import numpy as np
from config import SENSOR_NOISE_STD

def run_kalman_filter(measurement, force, Ad, Bd, sensor_std=SENSOR_NOISE_STD,
                      process_noise_position=1e-7, process_noise_velocity=1e-5):
    z = np.asarray(measurement, dtype=float)
    u = np.asarray(force, dtype=float)
    if len(z) != len(u):
        raise ValueError("measurement and force lengths must match")

    H = np.array([[1.0, 0.0]])
    Q = np.diag([process_noise_position, process_noise_velocity])
    R = np.array([[sensor_std ** 2]])
    x = np.zeros(2, dtype=float)
    x[0] = z[0]
    P = np.eye(2)
    estimates = np.zeros((len(z), 2), dtype=float)
    innovations = np.zeros(len(z), dtype=float)
    innovation_std = np.zeros(len(z), dtype=float)

    for k in range(len(z)):
        if k > 0:
            x = Ad @ x + Bd * u[k - 1]
            P = Ad @ P @ Ad.T + Q
        innovation = float(z[k] - (H @ x)[0])
        S = float((H @ P @ H.T + R)[0, 0])
        K = (P @ H.T) / S
        x = x + K[:, 0] * innovation
        P = (np.eye(2) - K @ H) @ P
        estimates[k] = x
        innovations[k] = innovation
        innovation_std[k] = np.sqrt(max(S, 1e-12))

    return {
        "estimated_state": estimates,
        "innovation": innovations,
        "innovation_std": innovation_std
    }
