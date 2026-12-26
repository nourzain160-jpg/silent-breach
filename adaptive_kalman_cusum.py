import numpy as np
from pathlib import Path
import adaptive_kalman as adaptive

# =====================================================
# Experiment settings
# =====================================================

TS = adaptive.TS
START_INDEX = int(8.0 / TS)

THRESHOLD_QUANTILE = 0.995

# Assumed variance increase under an attack.
# Fixed before testing; not optimized on test data.
ATTACK_SCALE = 4.0

MIN_ALARM_DURATION = 0.10
MIN_ALARM_SAMPLES = int(MIN_ALARM_DURATION / TS)

DATA_DIR = Path("data/experiments")

TEST_FILES = [
    "test_known.npz",
    "test_unseen_attack.npz",
    "test_unseen_conditions.npz"
]


# =====================================================
# CUSUM detector
# =====================================================

def calculate_cusum(nis):

    count, n_samples = nis.shape
    scores = np.full_like(nis, np.nan, dtype=float)

    # Log-likelihood ratio for:
    # H0: NIS follows chi-square(1)
    # H1: NIS follows ATTACK_SCALE * chi-square(1)

    log_constant = -0.5 * np.log(ATTACK_SCALE)
    data_coefficient = 0.5 * (
        1.0 - 1.0 / ATTACK_SCALE
    )

    for i in range(count):

        cumulative = 0.0

        # Start detection at 8 seconds.
        # Pre-attack NIS is not accumulated.
        for j in range(START_INDEX, n_samples):

            value = nis[i, j]

            if not np.isfinite(value):
                continue

            log_likelihood_ratio = (
                log_constant
                + data_coefficient * value
            )

            cumulative = max(
                0.0,
                cumulative + log_likelihood_ratio
            )

            scores[i, j] = cumulative

    return scores


# =====================================================
# Alarm events
# =====================================================

def find_alarm_events(mask):

    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return []

    split_points = np.where(
        np.diff(indices) > 1
    )[0] + 1

    groups = np.split(indices, split_points)

    return [
        (int(group[0]), int(group[-1]) + 1)
        for group in groups
        if len(group) >= MIN_ALARM_SAMPLES
    ]


# =====================================================
# Calibration
# =====================================================

def calibrate_threshold():

    calibration = np.load(
        DATA_DIR / "calibration.npz"
    )

    print("Calculating Adaptive Kalman NIS on calibration...")

    calibration_nis, _, _ = adaptive.calculate_nis(
        calibration
    )

    calibration_scores = calculate_cusum(
        calibration_nis
    )

    values = calibration_scores[
        :, START_INDEX:
    ]

    values = values[np.isfinite(values)]

    threshold = np.quantile(
        values,
        THRESHOLD_QUANTILE
    )

    calibration_fpr = np.mean(
        values > threshold
    )

    print("\nCUSUM calibration:")
    print(f"Attack scale: {ATTACK_SCALE:.2f}")
    print(f"Threshold: {threshold:.6f}")
    print(
        f"Calibration sample-level FPR: "
        f"{calibration_fpr * 100:.3f}%"
    )

    return threshold


# =====================================================
# Evaluation
# =====================================================

def evaluate_dataset(dataset, threshold):

    nis, parameters, costs = adaptive.calculate_nis(
        dataset
    )

    scores = calculate_cusum(nis)

    labels = dataset["attack_label"]

    valid = np.zeros_like(labels, dtype=bool)
    valid[:, START_INDEX:] = True

    alarms = (scores > threshold) & valid

    attack = (labels == 1) & valid
    normal = (labels == 0) & valid

    tpr = (
        np.sum(alarms & attack) / np.sum(attack)
        if np.sum(attack) else np.nan
    )

    fpr = (
        np.sum(alarms & normal) / np.sum(normal)
        if np.sum(normal) else np.nan
    )

    total_attack_events = 0
    detected_events = 0

    delays = []
    false_alarm_events = 0

    for i in range(len(labels)):

        attack_indices = np.flatnonzero(attack[i])
        events = find_alarm_events(alarms[i])

        if len(attack_indices) == 0:
            false_alarm_events += len(events)
            continue

        total_attack_events += 1

        attack_start = int(attack_indices[0])
        attack_end = int(attack_indices[-1]) + 1

        detected = False

        for start, end in events:

            overlaps_attack = (
                start < attack_end
                and end > attack_start
            )

            if overlaps_attack:

                if not detected:
                    detected_events += 1

                    detection_index = max(
                        start,
                        attack_start
                    )

                    delays.append(
                        (detection_index - attack_start) * TS
                    )

                    detected = True

            else:
                false_alarm_events += 1

    event_rate = (
        detected_events / total_attack_events
        if total_attack_events else np.nan
    )

    mean_delay = (
        np.mean(delays)
        if delays else np.nan
    )

    normal_hours = (
        np.sum(normal) * TS / 3600
    )

    false_alarms_per_hour = (
        false_alarm_events / normal_hours
        if normal_hours > 0 else np.nan
    )

    return {
        "tpr": tpr,
        "fpr": fpr,
        "event_rate": event_rate,
        "delay": mean_delay,
        "false_events": false_alarm_events,
        "false_per_hour": false_alarms_per_hour,
        "normal_minutes": normal_hours * 60,
        "parameters": parameters
    }


# =====================================================
# Main
# =====================================================

def main():

    print("=" * 60)
    print("ADAPTIVE KALMAN + CUSUM DETECTOR")
    print("=" * 60)

    print("\nDetection starts at 8 seconds.")
    print("CUSUM attack scale:", ATTACK_SCALE)

    threshold = calibrate_threshold()

    for filename in TEST_FILES:

        dataset = np.load(DATA_DIR / filename)

        result = evaluate_dataset(
            dataset,
            threshold
        )

        print("\n" + "=" * 60)
        print(filename)

        print("\nDetection performance:")
        print(f"TPR: {result['tpr'] * 100:.2f}%")
        print(f"FPR: {result['fpr'] * 100:.2f}%")
        print(
            f"Event detection: "
            f"{result['event_rate'] * 100:.2f}%"
        )
        print(
            f"Mean detection delay: "
            f"{result['delay']:.4f} seconds"
        )
        print(
            f"False alarm events: "
            f"{result['false_events']}"
        )
        print(
            f"False alarms/hour: "
            f"{result['false_per_hour']:.2f}"
        )
        print(
            f"Normal exposure: "
            f"{result['normal_minutes']:.2f} minutes"
        )

        params = result["parameters"]

        print("\nEstimated physical parameters:")
        print(f"m median: {np.median(params[:, 0]):.4f}")
        print(f"c median: {np.median(params[:, 1]):.4f}")
        print(f"k median: {np.median(params[:, 2]):.4f}")


if __name__ == "__main__":
    main()