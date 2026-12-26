import numpy as np
from pathlib import Path
import adaptive_kalman as adaptive

TS = adaptive.TS
START_INDEX = int(8.0 / TS)

ATTACK_SCALE = 4.0
THRESHOLD_QUANTILE = 0.95

ALARM_HOLD_SECONDS = 0.10
ALARM_HOLD_SAMPLES = int(ALARM_HOLD_SECONDS / TS)

DATA_DIR = Path("data/experiments")

TEST_FILES = [
    "test_known.npz",
    "test_unseen_attack.npz",
    "test_unseen_conditions.npz"
]


# =====================================================
# CUSUM likelihood ratio
# =====================================================

def log_likelihood_ratio(nis):

    return (
        -0.5 * np.log(ATTACK_SCALE)
        + 0.5 * (1.0 - 1.0 / ATTACK_SCALE) * nis
    )


def calculate_cusum_maxima(nis):

    maxima = []

    for i in range(len(nis)):

        cumulative = 0.0
        maximum = 0.0

        for j in range(START_INDEX, nis.shape[1]):

            value = nis[i, j]

            if not np.isfinite(value):
                continue

            cumulative = max(
                0.0,
                cumulative + log_likelihood_ratio(value)
            )

            maximum = max(maximum, cumulative)

        maxima.append(maximum)

    return np.asarray(maxima)


# =====================================================
# Resetting CUSUM detector
# =====================================================

def detect_alarms(nis, threshold):

    count, n_samples = nis.shape

    alarms = np.zeros(
        (count, n_samples),
        dtype=bool
    )

    crossing_indices = [[] for _ in range(count)]

    for i in range(count):

        cumulative = 0.0
        hold_until = START_INDEX

        for j in range(START_INDEX, n_samples):

            if j < hold_until:
                continue

            value = nis[i, j]

            if not np.isfinite(value):
                continue

            cumulative = max(
                0.0,
                cumulative + log_likelihood_ratio(value)
            )

            if cumulative >= threshold:

                crossing_indices[i].append(j)

                end = min(
                    j + ALARM_HOLD_SAMPLES,
                    n_samples
                )

                alarms[i, j:end] = True

                # Reset after declaring an alarm.
                cumulative = 0.0
                hold_until = end

    return alarms, crossing_indices


# =====================================================
# Calibration
# =====================================================

def calibrate_threshold():

    calibration = np.load(
        DATA_DIR / "calibration.npz"
    )

    nis, _, _ = adaptive.calculate_nis(calibration)

    rng = np.random.default_rng(42)

    indices = rng.permutation(len(nis))

    split = int(0.67 * len(indices))

    fit_indices = indices[:split]
    validation_indices = indices[split:]

    fit_nis = nis[fit_indices]

    maxima = calculate_cusum_maxima(fit_nis)

    threshold = np.quantile(
        maxima,
        THRESHOLD_QUANTILE
    )

    validation_nis = nis[validation_indices]

    validation_alarms, validation_crossings = detect_alarms(
        validation_nis,
        threshold
    )

    validation_false_trajectories = sum(
        len(events) > 0
        for events in validation_crossings
    )

    validation_rate = (
        validation_false_trajectories
        / len(validation_indices)
    )

    print("\nCUSUM calibration")
    print(f"Attack scale: {ATTACK_SCALE}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Threshold-fit trajectories: {len(fit_indices)}")
    print(f"Validation trajectories: {len(validation_indices)}")
    print(
        "Validation trajectories with false alarms: "
        f"{validation_false_trajectories}/"
        f"{len(validation_indices)} "
        f"({validation_rate * 100:.2f}%)"
    )

    return threshold


# =====================================================
# Evaluation
# =====================================================

def evaluate_dataset(dataset, threshold):

    nis, parameters, costs = adaptive.calculate_nis(dataset)

    labels = dataset["attack_label"]
    alarms, crossings = detect_alarms(
        nis,
        threshold
    )

    valid = np.zeros_like(labels, dtype=bool)
    valid[:, START_INDEX:] = True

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
    false_events = 0

    for i in range(len(labels)):

        attack_indices = np.flatnonzero(attack[i])

        if len(attack_indices) == 0:
            false_events += len(crossings[i])
            continue

        total_attack_events += 1

        attack_start = int(attack_indices[0])
        attack_end = int(attack_indices[-1]) + 1

        detected = False

        for crossing in crossings[i]:

            if attack_start <= crossing < attack_end:

                if not detected:
                    detected_events += 1

                    delays.append(
                        (crossing - attack_start) * TS
                    )

                    detected = True

            else:
                false_events += 1

    event_rate = (
        detected_events / total_attack_events
        if total_attack_events else np.nan
    )

    mean_delay = (
        np.mean(delays) if delays else np.nan
    )

    normal_hours = np.sum(normal) * TS / 3600

    false_per_hour = (
        false_events / normal_hours
        if normal_hours > 0 else np.nan
    )

    return {
        "tpr": tpr,
        "fpr": fpr,
        "event_rate": event_rate,
        "delay": mean_delay,
        "false_events": false_events,
        "false_per_hour": false_per_hour,
        "normal_minutes": normal_hours * 60,
        "parameters": parameters,
        "crossings": crossings
    }


# =====================================================
# Main
# =====================================================

def main():

    print("=" * 60)
    print("ADAPTIVE KALMAN + RESETTING CUSUM")
    print("=" * 60)

    print(f"Detection starts at: {START_INDEX * TS:.2f}s")
    print(f"Alarm hold: {ALARM_HOLD_SECONDS:.2f}s")

    threshold = calibrate_threshold()

    for filename in TEST_FILES:

        dataset = np.load(DATA_DIR / filename)

        result = evaluate_dataset(
            dataset,
            threshold
        )

        print("\n" + "=" * 60)
        print(filename)

        print(f"TPR: {result['tpr'] * 100:.2f}%")
        print(f"FPR: {result['fpr'] * 100:.2f}%")
        print(
            f"Event detection: "
            f"{result['event_rate'] * 100:.2f}%"
        )
        print(
            f"Mean detection delay: "
            f"{result['delay']:.4f}s"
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


if __name__ == "__main__":
    main()