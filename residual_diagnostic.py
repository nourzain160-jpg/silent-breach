import numpy as np
from pathlib import Path
from scipy.signal import savgol_filter

TS = 0.01
WINDOW_LENGTH = 21
POLYORDER = 3
HALF_WINDOW = WINDOW_LENGTH // 2

M, C, K = 1.0, 0.5, 2.0

DATA_DIR = Path("data/experiments")


def calculate_residual(position, force):
    velocity = savgol_filter(
        position, WINDOW_LENGTH, POLYORDER,
        deriv=1, delta=TS, axis=1, mode="interp"
    )

    acceleration = savgol_filter(
        position, WINDOW_LENGTH, POLYORDER,
        deriv=2, delta=TS, axis=1, mode="interp"
    )

    sl = slice(HALF_WINDOW, -HALF_WINDOW)

    return (
        M * acceleration[:, sl]
        + C * velocity[:, sl]
        + K * position[:, sl]
        - force[:, sl]
    )


def main():
    dataset = np.load(DATA_DIR / "test_known.npz")

    measured_residual = calculate_residual(
        dataset["position_measured"],
        dataset["force_measured"]
    )

    oracle_residual = calculate_residual(
        dataset["x_true"],
        dataset["force_true"]
    )

    labels = dataset["attack_label"][:, HALF_WINDOW:-HALF_WINDOW]

    for name, residual in [
        ("Measured signals", measured_residual),
        ("Oracle diagnostic only", oracle_residual)
    ]:
        normal = residual[labels == 0]
        attacked = residual[labels == 1]

        print(f"\n{name}")
        print(f"Normal residual RMS: {np.sqrt(np.mean(normal**2)):.8f}")
        print(f"Attack residual RMS: {np.sqrt(np.mean(attacked**2)):.8f}")
        print(f"Normal |residual| 99th percentile: {np.quantile(np.abs(normal), 0.99):.8f}")
        print(f"Attack |residual| median: {np.median(np.abs(attacked)):.8f}")


if __name__ == "__main__":
    main()