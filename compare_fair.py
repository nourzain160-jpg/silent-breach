import numpy as np
from pathlib import Path

import kalman_innovation_baseline as baseline
import adaptive_kalman as adaptive

TS = 0.01
DETECTION_START = 8.0
START_INDEX = int(DETECTION_START / TS)

MIN_ALARM_SAMPLES = int(0.10 / TS)
QUANTILE = 0.995

DATA_DIR = Path("data/experiments")


def get_events(mask):
    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return []

    splits = np.where(np.diff(indices) > 1)[0] + 1
    groups = np.split(indices, splits)

    return [
        (int(g[0]), int(g[-1]) + 1)
        for g in groups
        if len(g) >= MIN_ALARM_SAMPLES
    ]


def evaluate(dataset, nis, threshold):

    labels = dataset["attack_label"]

    valid = np.zeros_like(labels, dtype=bool)
    valid[:, START_INDEX:] = True

    alarms = (nis > threshold) & valid

    attack = (labels == 1) & valid
    normal = (labels == 0) & valid

    tpr = (
        np.sum(alarms & attack) / np.sum(attack)
        if np.sum(attack) else 0.0
    )

    fpr = (
        np.sum(alarms & normal) / np.sum(normal)
        if np.sum(normal) else 0.0
    )

    detected = 0
    total_attacks = 0
    delays = []
    false_events = 0

    for i in range(len(labels)):

        attack_indices = np.flatnonzero(attack[i])
        events = get_events(alarms[i])

        if len(attack_indices) == 0:
            false_events += len(events)
            continue

        total_attacks += 1

        attack_start = int(attack_indices[0])
        attack_end = int(attack_indices[-1]) + 1

        found = False

        for start, end in events:

            overlaps_attack = (
                start < attack_end and end > attack_start
            )

            if overlaps_attack:
                if not found:
                    detected += 1
                    detection_sample = max(start, attack_start)

                    delays.append(
                        (detection_sample - attack_start) * TS
                    )

                    found = True
            else:
                false_events += 1

    event_rate = (
        detected / total_attacks
        if total_attacks else 0.0
    )

    mean_delay = (
        np.mean(delays)
        if delays else float("nan")
    )

    normal_hours = np.sum(normal) * TS / 3600

    false_per_hour = (
        false_events / normal_hours
        if normal_hours > 0 else float("nan")
    )

    return {
        "TPR": tpr,
        "FPR": fpr,
        "event_rate": event_rate,
        "delay": mean_delay,
        "false_events": false_events,
        "false_per_hour": false_per_hour,
        "normal_hours": normal_hours
    }


def print_results(name, result):

    print(f"\n{name}")
    print("-" * 45)

    print(f"TPR: {result['TPR'] * 100:.2f}%")
    print(f"FPR: {result['FPR'] * 100:.2f}%")

    print(
        f"Event detection: "
        f"{result['event_rate'] * 100:.2f}%"
    )

    print(
        f"Mean detection delay: "
        f"{result['delay']:.4f} seconds"
    )

    print(f"False alarm events: {result['false_events']}")

    print(
        f"False alarms/hour: "
        f"{result['false_per_hour']:.2f}"
    )

    print(
        f"Evaluated normal exposure: "
        f"{result['normal_hours'] * 60:.2f} minutes"
    )


def main():

    print("=" * 55)
    print("FAIR BASELINE vs ADAPTIVE KALMAN COMPARISON")
    print("=" * 55)

    calibration = np.load(
        DATA_DIR / "calibration.npz"
    )

    # Baseline NIS
    baseline_nis = baseline.calculate_nis(calibration)

    baseline_values = baseline_nis[:, START_INDEX:]
    baseline_values = baseline_values[np.isfinite(baseline_values)]

    baseline_threshold = np.quantile(
        baseline_values,
        QUANTILE
    )

    # Adaptive NIS
    adaptive_nis, _, _ = adaptive.calculate_nis(calibration)

    adaptive_values = adaptive_nis[:, START_INDEX:]
    adaptive_values = adaptive_values[np.isfinite(adaptive_values)]

    adaptive_threshold = np.quantile(
        adaptive_values,
        QUANTILE
    )

    print(f"\nDetection starts at: {DETECTION_START:.2f} seconds")
    print(f"Threshold quantile: {QUANTILE}")
    print(f"Baseline threshold: {baseline_threshold:.6f}")
    print(f"Adaptive threshold: {adaptive_threshold:.6f}")

    test_files = [
        "test_known.npz",
        "test_unseen_attack.npz",
        "test_unseen_conditions.npz"
    ]

    for filename in test_files:

        dataset = np.load(DATA_DIR / filename)

        # Both methods use the same test trajectories.
        baseline_test_nis = baseline.calculate_nis(dataset)

        adaptive_test_nis, _, _ = adaptive.calculate_nis(dataset)

        baseline_result = evaluate(
            dataset,
            baseline_test_nis,
            baseline_threshold
        )

        adaptive_result = evaluate(
            dataset,
            adaptive_test_nis,
            adaptive_threshold
        )

        print("\n" + "=" * 55)
        print(filename.replace(".npz", ""))

        print_results("BASELINE KALMAN", baseline_result)
        print_results("ADAPTIVE-PARAMETER KALMAN", adaptive_result)


if __name__ == "__main__":
    main()