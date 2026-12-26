"""Exact zero-order-hold simulation of a mass-spring-damper system."""
import numpy as np
from scipy.linalg import expm
from config import (
    MASS, DAMPING, SPRING_K, DT, DURATION,
    INITIAL_POSITION, INITIAL_VELOCITY, SENSOR_NOISE_STD, RANDOM_SEED
)

def external_force(time):
    return 1.0 * np.sin(2.0 * np.pi * 0.4 * time) + 0.3 * np.sin(2.0 * np.pi * 0.9 * time)

def build_discrete_model():
    A = np.array([[0.0, 1.0], [-SPRING_K / MASS, -DAMPING / MASS]])
    B = np.array([[0.0], [1.0 / MASS]])
    augmented = np.zeros((3, 3))
    augmented[:2, :2] = A
    augmented[:2, 2:3] = B
    discrete = expm(augmented * DT)
    return A, B, discrete[:2, :2], discrete[:2, 2]

def simulate_system(seed=RANDOM_SEED, duration=DURATION, noise=True):
    rng = np.random.default_rng(seed)
    count = int(round(duration / DT))
    time = np.arange(count, dtype=float) * DT
    force = external_force(time)
    A, B, Ad, Bd = build_discrete_model()
    state = np.zeros((count, 2), dtype=float)
    state[0] = [INITIAL_POSITION, INITIAL_VELOCITY]
    for k in range(count - 1):
        state[k + 1] = Ad @ state[k] + Bd * force[k]
    measurement = state[:, 0].copy()
    if noise:
        measurement += rng.normal(0.0, SENSOR_NOISE_STD, size=count)
    return {
        "time": time, "state": state, "force": force,
        "measurement": measurement, "A": A, "B": B, "Ad": Ad, "Bd": Bd
    }

if __name__ == "__main__":
    data = simulate_system()
    print(f"Generated {len(data['time'])} samples ({data['time'][-1]:.2f} s).")
