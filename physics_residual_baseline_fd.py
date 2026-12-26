import numpy as np
from pathlib import Path
from scipy.signal import savgol_filter

TS = 0.01
WINDOW_LENGTH = 21
POLYORDER = 3
HALF_WINDOW = WINDOW_LENGTH // 2

# Fixed nominal model parameters.
# Do not read the true test parameters from dataset metadata.
M = 1.0
C = 0.5
K = 2.0

DATA_DIR = Path("data/experiments")


def calculate_residual(dataset):
    y = dataset["position"]
    force = dataset["force"]

    # Estimate derivatives using Savitzky-Golay filtering.
    velocity = savgol_filter(
        y,
        window_length=WINDOW_LENGTH,
        polyorder=POLYORDER,
        deriv=1,
        delta=TS,
        axis=1,
        mode="interp"
    )

    acceleration = savgol_filter(
        y,
        window_length=WINDOW_LENGTH,
        polyorder=POLYORDER,
        deriv=2,
        delta=TS,
        axis=1,
        mode="interp"
    )

    # Remove edge samples to avoid relying on boundary estimates.
    sl = slice(HALF_WINDOW, -HALF_WINDOW)

    residual = (
        M * acceleration[:, sl]
        + C * velocity[:, sl]
        + K * y[:, sl]
        - force[:, sl]
    )

    return residual


def evaluate_dataset(dataset, threshold):
    residual = calculate_residual(dataset)
    labels = dataset["attack_label"][:, HALF_WINDOW:-HALF_WINDOW]

    alarms = np.abs(residual) > threshold

    attack_samples = labels == 1
    normal_samples = labels == 0

    tpr = (
        np.sum(alarms & attack_samples) / np.sum(attack_samples)
        if np.sum(attack_samples) else 0.0
    )

    fpr = (
        np.sum(alarms & normal_samples) / np.sum(normal_samples)
        if np.sum(normal_samples) else 0.0
    )

    detected_events = []
    delays = []

    for i in range(len(labels)):
        attack_indices = np.where(labels[i] == 1)[0]

        if len(attack_indices) == 0:
            continue

        first_attack = attack_indices[0]
        last_attack = attack_indices[-1]

        event_alarms = np.where(
            alarms[i, first_attack:last_attack + 1]
        )[0]

        if len(event_alarms) > 0:
            detected_events.append(True)
            first_alarm = first_attack + event_alarms[0]
            delays.append((first_alarm - first_attack) * TS)
        else:
            detected_events.append(False)

    event_detection_rate = (
        np.mean(detected_events) if detected_events else 0.0
    )

    mean_delay = np.mean(delays) if delays else float("nan")

    return tpr, fpr, event_detection_rate, mean_delay


def main():
    calibration = np.load(DATA_DIR / "calibration.npz")
    calibration_residual = calculate_residual(calibration)

    threshold = np.quantile(
        np.abs(calibration_residual),
        0.995
    )

    print("Calibration complete")
    print(f"Filter window: {WINDOW_LENGTH} samples ({WINDOW_LENGTH * TS:.2f} s)")
    print(f"Threshold: {threshold:.6f}")
    print("Target calibration FPR: 0.50%")

    test_files = [
        "test_known.npz",
        "test_unseen_attack.npz",
        "test_unseen_conditions.npz"
    ]

    for filename in test_files:
        dataset = np.load(DATA_DIR / filename)

        tpr, fpr, event_rate, delay = evaluate_dataset(
            dataset,
            threshold
        )

        print(f"\n{filename.replace('.npz', '')}")
        print(f"TPR: {tpr * 100:.2f}%")
        print(f"FPR: {fpr * 100:.2f}%")
        print(f"Event detection rate: {event_rate * 100:.2f}%")
        print(f"Mean detection delay: {delay:.4f} seconds")


if __name__ == "__main__":
    main()