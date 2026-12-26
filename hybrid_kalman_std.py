from pathlib import Path
import numpy as np

from innovation_core import (
    load_dataset,
    build_innovations,
    temporal_features,
    TS,
    WINDOW,
    BURN_IN,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "experiments"

CALIBRATION_FILE = DATA_DIR / "calibration.npz"
TEST_FILES = {
    "Known attacks": DATA_DIR / "test_known.npz",
    "Unseen attack": DATA_DIR / "test_unseen_attack.npz",
    "Unseen conditions": DATA_DIR / "test_unseen_conditions.npz",
}

# Detection settings
CALIBRATION_QUANTILE = 99.5
PERSISTENCE_WINDOW = 10
MIN_PERSISTENCE = 2

# rolling_std is feature number 3
STD_FEATURE_INDEX = 3

# All detectors are evaluated over the same valid time range.
VALID_START = max(BURN_IN + WINDOW - 1, 0)


def load_trajectories(path):
    data = load_dataset(path)
    return data


def extract_signals(dataset):
    """Extract standardized Kalman innovations and rolling features."""
    all_z = []
    all_features = []

    n_trajectories = len(dataset["position_measured"])

    for i in range(n_trajectories):
        y = dataset["position_measured"][i]
        force = dataset["force_measured"][i]
        time = dataset["time"][i]

        z = build_innovations(y, force, time)
        features = temporal_features(z)

        all_z.append(z)
        all_features.append(features)

    return all_z, all_features


def robust_location_scale(values):
    """Robust center and scale using median and MAD."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("No finite calibration values available.")

    center = np.median(values)
    mad = np.median(np.abs(values - center))
    scale = 1.4826 * mad

    if scale < 1e-12:
        scale = np.std(values)

    if scale < 1e-12:
        scale = 1.0

    return center, scale


def robust_squared_score(values, center, scale):
    values = np.asarray(values, dtype=float)
    scores = np.full(values.shape, np.nan, dtype=float)

    valid = np.isfinite(values)
    scores[valid] = ((values[valid] - center) / scale) ** 2

    return scores


def causal_rolling_count(binary, window):
    """Count exceedances in the current and previous samples only."""
    binary = np.asarray(binary, dtype=int)
    result = np.zeros(len(binary), dtype=int)

    for i in range(len(binary)):
        start = max(0, i - window + 1)
        result[i] = np.sum(binary[start:i + 1])

    return result


def finite_values(arrays, start=VALID_START):
    parts = []

    for arr in arrays:
        values = np.asarray(arr)[start:]
        values = values[np.isfinite(values)]

        if len(values):
            parts.append(values)

    if not parts:
        raise ValueError("No valid values found for calibration.")

    return np.concatenate(parts)


def calibrate(calibration_data):
    print("\nExtracting clean calibration signals...")

    z_list, feature_list = extract_signals(calibration_data)

    # 1. Kalman innovation threshold
    calibration_nis = finite_values(
        [z ** 2 for z in z_list]
    )

    nis_threshold = np.percentile(
        calibration_nis,
        CALIBRATION_QUANTILE
    )

    # 2. Rolling STD robust score and threshold
    calibration_std = finite_values(
        [f[:, STD_FEATURE_INDEX] for f in feature_list]
    )

    std_center, std_scale = robust_location_scale(calibration_std)

    std_score_list = [
        robust_squared_score(
            f[:, STD_FEATURE_INDEX],
            std_center,
            std_scale
        )
        for f in feature_list
    ]

    calibration_std_scores = finite_values(std_score_list)

    std_threshold = np.percentile(
        calibration_std_scores,
        CALIBRATION_QUANTILE
    )

    # 3. Calibrate persistence using clean trajectories only
    clean_counts = []

    for z in z_list:
        nis = z ** 2
        candidate = np.zeros(len(nis), dtype=bool)

        valid = np.isfinite(nis)
        candidate[valid] = nis[valid] > nis_threshold
        counts = causal_rolling_count(
            candidate,
            PERSISTENCE_WINDOW
        )

        clean_counts.extend(counts[VALID_START:].tolist())

    persistence_reference = np.percentile(
        clean_counts,
        CALIBRATION_QUANTILE
    )

    persistence_threshold = max(
        MIN_PERSISTENCE,
        int(np.floor(persistence_reference)) + 1
    )

    print("\nCalibration thresholds")
    print("----------------------")
    print(f"Kalman NIS threshold:       {nis_threshold:.6f}")
    print(f"Rolling STD score threshold: {std_threshold:.6f}")
    print(f"Persistence threshold:      {persistence_threshold} "
          f"of last {PERSISTENCE_WINDOW} samples")

    return {
        "nis_threshold": nis_threshold,
        "std_center": std_center,
        "std_scale": std_scale,
        "std_threshold": std_threshold,
        "persistence_threshold": persistence_threshold,
    }


def get_alarm_masks(z, features, thresholds):
    nis = z ** 2

    kalman_alarm = (
        np.isfinite(nis) &
        (nis > thresholds["nis_threshold"])
    )

    std_score = robust_squared_score(
        features[:, STD_FEATURE_INDEX],
        thresholds["std_center"],
        thresholds["std_scale"]
    )

    std_alarm = (
        np.isfinite(std_score) &
        (std_score > thresholds["std_threshold"])
    )

    # Strict confirmation: both detectors must agree.
    hybrid_and = kalman_alarm & std_alarm

    # Persistence rescue: repeated Kalman exceedances.
    counts = causal_rolling_count(
        kalman_alarm,
        PERSISTENCE_WINDOW
    )

    persistence_alarm = (
        counts >= thresholds["persistence_threshold"]
    )

    # Combined detector: confirmation OR persistent evidence.
    hybrid_combined = hybrid_and | persistence_alarm

    return {
        "Kalman only": kalman_alarm,
        "Rolling STD only": std_alarm,
        "Hybrid AND": hybrid_and,
        "Hybrid + persistence": hybrid_combined,
    }


def count_events(mask, max_gap_samples=10):
    """Merge alarm segments separated by short gaps."""
    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return 0

    events = 1

    for previous, current in zip(indices[:-1], indices[1:]):
        if current - previous > max_gap_samples:
            events += 1

    return events


def evaluate_detector(dataset, thresholds, detector_name):
    z_list, feature_list = extract_signals(dataset)

    total_attack_samples = 0
    total_clean_samples = 0
    detected_attack_samples = 0
    false_alarm_samples = 0

    attacked_trajectories = 0
    detected_trajectories = 0
    delays = []

    false_alarm_events = 0
    total_clean_hours = 0.0

    for i, (z, features) in enumerate(zip(z_list, feature_list)):
        masks = get_alarm_masks(z, features, thresholds)
        alarm = masks[detector_name]

        labels = np.asarray(dataset["attack_label"][i]).astype(bool)

        # Use the same evaluation interval for every detector.
        alarm = alarm[VALID_START:]
        labels = labels[VALID_START:]

        valid = np.isfinite(z[VALID_START:])
        alarm = alarm & valid

        attack = labels
        clean = ~attack

        total_attack_samples += np.sum(attack)
        total_clean_samples += np.sum(clean)

        detected_attack_samples += np.sum(alarm & attack)
        false_alarm_samples += np.sum(alarm & clean)

        if np.any(attack):
            attacked_trajectories += 1

            attack_indices = np.flatnonzero(attack)
            alarm_attack_indices = np.flatnonzero(alarm & attack)

            if len(alarm_attack_indices):
                detected_trajectories += 1
                delay_samples = (
                    alarm_attack_indices[0] - attack_indices[0]
                )
                delays.append(delay_samples * TS)

        false_mask = alarm & clean
        false_alarm_events += count_events(false_mask)

        total_clean_hours += (
            np.sum(clean) * TS / 3600.0
        )
        tpr = (
        100 * detected_attack_samples / total_attack_samples
        if total_attack_samples else 0.0
    )

    fpr = (
        100 * false_alarm_samples / total_clean_samples
        if total_clean_samples else 0.0
    )

    event_detection = (
        100 * detected_trajectories / attacked_trajectories
        if attacked_trajectories else 0.0
    )

    mean_delay = np.mean(delays) if delays else np.nan

    false_alarms_per_hour = (
        false_alarm_events / total_clean_hours
        if total_clean_hours > 0 else 0.0
    )

    return {
        "TPR": tpr,
        "FPR": fpr,
        "Event detection": event_detection,
        "Delay": mean_delay,
        "False alarm events": false_alarm_events,
        "False alarms/hour": false_alarms_per_hour,
    }


def print_results(dataset_name, dataset, thresholds):
    detectors = [
        "Kalman only",
        "Rolling STD only",
        "Hybrid AND",
        "Hybrid + persistence",
    ]

    print(f"\n{'=' * 75}")
    print(dataset_name)
    print("=" * 75)

    print(
        f"{'Detector':<24}"
        f"{'TPR %':>9}"
        f"{'FPR %':>9}"
        f"{'Events %':>11}"
        f"{'Delay s':>10}"
        f"{'FA events':>12}"
        f"{'FA/hour':>11}"
    )

    print("-" * 86)

    for name in detectors:
        result = evaluate_detector(dataset, thresholds, name)

        delay = (
            f"{result['Delay']:.3f}"
            if np.isfinite(result["Delay"])
            else "N/A"
        )

        print(
            f"{name:<24}"
            f"{result['TPR']:>9.2f}"
            f"{result['FPR']:>9.2f}"
            f"{result['Event detection']:>11.2f}"
            f"{delay:>10}"
            f"{result['False alarm events']:>12}"
            f"{result['False alarms/hour']:>11.1f}"
        )


def main():
    print("HYBRID KALMAN + ROLLING STD DETECTOR")
    print("------------------------------------")

    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(CALIBRATION_FILE)

    calibration_data = load_trajectories(CALIBRATION_FILE)
    thresholds = calibrate(calibration_data)

    for dataset_name, path in TEST_FILES.items():
        if not path.exists():
            print(f"\nSkipping missing file: {path}")
            continue

        dataset = load_trajectories(path)
        print_results(dataset_name, dataset, thresholds)

    print("\nFinished.")
    print(
        "\nImportant: thresholds were calibrated using clean "
        "calibration data only."
    )


if __name__ == "__main__":
    main()