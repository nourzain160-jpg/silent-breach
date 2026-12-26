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
    y = dataset["position_measured"]
    force= dataset["position_measured"]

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


MIN_ALARM_DURATION = 0.10
MIN_ALARM_SAMPLES = int(MIN_ALARM_DURATION / TS)


def find_alarm_events(alarm_mask):
    """Return consecutive alarm intervals as (start, end) pairs."""
    indices = np.flatnonzero(alarm_mask)

    if len(indices) == 0:
        return []

    split_points = np.where(np.diff(indices) > 1)[0] + 1
    groups = np.split(indices, split_points)

    events = []

    for group in groups:
        start = int(group[0])
        end = int(group[-1]) + 1

        if end - start >= MIN_ALARM_SAMPLES:
            events.append((start, end))

    return events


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

    detected_events = 0
    total_attack_events = 0
    detection_delays = []
    false_alarm_events = 0

    for i in range(len(labels)):
        attack_indices = np.flatnonzero(labels[i] == 1)

        alarm_events = find_alarm_events(alarms[i])

        if len(attack_indices) == 0:
            false_alarm_events += len(alarm_events)
            continue

        total_attack_events += 1

        attack_start = int(attack_indices[0])
        attack_end = int(attack_indices[-1]) + 1

        detected = False

        for start, end in alarm_events:

            # Count detection only if a sustained alarm
            # starts during the attack interval.
            if attack_start <= start < attack_end:
                if not detected:
                    detected_events += 1
                    detection_delays.append(
                        (start - attack_start) * TS
                    )
                    detected = True

            # Count alarm episodes entirely outside the attack.
            elif end <= attack_start or start >= attack_end:
                false_alarm_events += 1

    event_detection_rate = (
        detected_events / total_attack_events
        if total_attack_events else 0.0
    )

    mean_delay = (
        np.mean(detection_delays)
        if detection_delays else float("nan")
    )

    normal_hours = np.sum(normal_samples) * TS / 3600

    false_alarms_per_hour = (
        false_alarm_events / normal_hours
        if normal_hours > 0 else float("nan")
    )

    return (
        tpr,
        fpr,
        event_detection_rate,
        mean_delay,
        false_alarm_events,
        false_alarms_per_hour
    )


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

        (
            tpr,
            fpr,
            event_rate,
            delay,
            false_alarm_count,
            false_alarms_per_hour
        ) = evaluate_dataset(dataset, threshold)

        print(f"\n{filename.replace('.npz', '')}")
        print(f"TPR: {tpr * 100:.2f}%")
        print(f"FPR: {fpr * 100:.2f}%")
        print(f"Event detection rate: {event_rate * 100:.2f}%")
        print(f"Mean detection delay: {delay:.4f} seconds")
        print(f"False alarm events: {false_alarm_count}")
        print(f"False alarms per hour: {false_alarms_per_hour:.4f}")


if __name__ == "__main__":
    main()