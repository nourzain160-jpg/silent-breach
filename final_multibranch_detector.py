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


# --------------------------------------------------
# Detector configuration
# --------------------------------------------------

CALIBRATION_QUANTILE = 99.5

PERSISTENCE_WINDOW = 4
MIN_PERSISTENCE = 2

# Replay correlation configuration
REPLAY_WINDOW = 400
REPLAY_MAX_LAG = 200
REPLAY_LAG_STEP = 10
REPLAY_UPDATE_STEP = 5

# Temporal feature indices
MEAN_INDEX = 0
STD_INDEX = 3

VALID_START = max(
    BURN_IN + WINDOW - 1,
    0,
)


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_trajectories(path):
    return load_dataset(path)


# --------------------------------------------------
# Innovation and temporal feature extraction
# --------------------------------------------------

def extract_innovations(dataset):
    z_list = []
    feature_list = []

    for i in range(
        len(dataset["position_measured"])
    ):
        z = build_innovations(
            dataset["position_measured"][i],
            dataset["force_measured"][i],
            dataset["time"][i],
        )

        features = temporal_features(z)

        z_list.append(z)
        feature_list.append(features)

    return z_list, feature_list


# --------------------------------------------------
# Robust calibration utilities
# --------------------------------------------------

def robust_location_scale(values):
    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError(
            "No finite calibration values."
        )

    center = np.median(values)

    mad = np.median(
        np.abs(values - center)
    )

    scale = 1.4826 * mad

    if scale < 1e-12:
        scale = np.std(values)

    if scale < 1e-12:
        scale = 1.0

    return float(center), float(scale)


def robust_squared_score(values, center, scale):
    values = np.asarray(
        values,
        dtype=float,
    )

    result = np.full(
        values.shape,
        np.nan,
    )

    valid = np.isfinite(values)

    result[valid] = (
        (values[valid] - center) / scale
    ) ** 2

    return result


def finite_values(arrays, start=VALID_START):
    parts = []

    for arr in arrays:
        arr = np.asarray(arr)

        values = arr[start:]
        values = values[np.isfinite(values)]

        if len(values):
            parts.append(values)

    if not parts:
        raise ValueError(
            "No valid calibration values."
        )

    return np.concatenate(parts)


# --------------------------------------------------
# Replay feature
# --------------------------------------------------

def rolling_replay_score(u, y):
    """
    Experimental causal replay indicator.

    At each update, compare a recent measured-position segment
    with earlier input segments over candidate time lags.

    A strongly negative maximum correlation produces a higher score.
    This feature is experimental and is not a guaranteed replay detector.
    """

    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(u) != len(y):
        raise ValueError(
            "Input and measured-position arrays must have equal lengths."
        )

    n = len(y)

    score = np.full(
        n,
        np.nan,
    )

    first_endpoint = (
        REPLAY_WINDOW + REPLAY_MAX_LAG
    )

    for end in range(
        first_endpoint,
        n,
        REPLAY_UPDATE_STEP,
    ):
        y_start = end - REPLAY_WINDOW
        y_segment = y[y_start:end]

        if not np.all(np.isfinite(y_segment)):
            continue

        y_std = np.std(y_segment)

        if y_std < 1e-12:
            continue

        best_corr = -np.inf

        for lag in range(
            0,
            REPLAY_MAX_LAG + 1,
            REPLAY_LAG_STEP,
        ):
            u_end = end - lag
            u_start = u_end - REPLAY_WINDOW

            if u_start < 0:
                continue

            u_segment = u[u_start:u_end]

            if len(u_segment) != REPLAY_WINDOW:
                continue

            if not np.all(np.isfinite(u_segment)):
                continue

            u_std = np.std(u_segment)

            if u_std < 1e-12:
                continue

            corr = np.corrcoef(
                u_segment,
                y_segment,
            )[0, 1]

            if np.isfinite(corr):
                best_corr = max(
                    best_corr,
                    corr,
                )

        if not np.isfinite(best_corr):
            continue

        raw_score = -best_corr

        next_end = min(
            end + REPLAY_UPDATE_STEP,
            n,
        )

        score[end:next_end] = raw_score

    return score


# --------------------------------------------------
# Causal persistence
# --------------------------------------------------

def causal_rolling_count(binary, window):
    binary = np.asarray(
        binary,
        dtype=bool,
    )

    result = np.zeros(
        len(binary),
        dtype=int,
    )

    for i in range(len(binary)):
        start = max(
            0,
            i - window + 1,
        )

        result[i] = np.sum(
            binary[start:i + 1]
        )

    return result


# --------------------------------------------------
# Feature extraction for all three paths
# --------------------------------------------------

def extract_all_paths(dataset):
    z_list, feature_list = extract_innovations(
        dataset
    )

    mean_list = []
    std_list = []
    replay_list = []

    for i in range(len(z_list)):
        features = feature_list[i]

        mean_list.append(
            features[:, MEAN_INDEX]
        )

        std_list.append(
            features[:, STD_INDEX]
        )

        replay = rolling_replay_score(
            dataset["u"][i],
            dataset["position_measured"][i],
        )

        replay_list.append(replay)

    return {
        "z": z_list,
        "mean": mean_list,
        "std": std_list,
        "replay": replay_list,
    }


# --------------------------------------------------
# Calibration
# --------------------------------------------------

def calibrate(calibration_data):
    print(
        "\nExtracting clean calibration data..."
    )

    paths = extract_all_paths(
        calibration_data
    )

    mean_values = finite_values(
        paths["mean"]
    )

    std_values = finite_values(
        paths["std"]
    )

    replay_values = finite_values(
        paths["replay"]
    )

    mean_center, mean_scale = robust_location_scale(
        mean_values
    )

    std_center, std_scale = robust_location_scale(
        std_values
    )

    replay_center, replay_scale = robust_location_scale(
        replay_values
    )

    calibration_scores = []

    for i in range(len(paths["z"])):
        mean_score = robust_squared_score(
            paths["mean"][i],
            mean_center,
            mean_scale,
        )

        std_score = robust_squared_score(
            paths["std"][i],
            std_center,
            std_scale,
        )

        replay_score = robust_squared_score(
            paths["replay"][i],
            replay_center,
            replay_scale,
        )

        combined = np.fmax.reduce(
            np.vstack([
                mean_score,
                std_score,
                replay_score,
            ]),
            axis=0,
        )

        combined[:VALID_START] = np.nan

        valid = combined[
            np.isfinite(combined)
        ]

        if len(valid):
            calibration_scores.append(valid)
            if not calibration_scores:
                raise ValueError(
            "Could not construct calibration scores."
            )

    calibration_scores = np.concatenate(
        calibration_scores
    )

    combined_threshold = np.percentile(
        calibration_scores,
        CALIBRATION_QUANTILE,
    )

    print("\nCalibration")
    print("-----------")

    print(
        f"Mean center:             {mean_center:.6f}"
    )

    print(
        f"Mean scale:              {mean_scale:.6f}"
    )

    print(
        f"STD center:              {std_center:.6f}"
    )

    print(
        f"STD scale:               {std_scale:.6f}"
    )

    print(
        f"Replay center:           {replay_center:.6f}"
    )

    print(
        f"Replay scale:            {replay_scale:.6f}"
    )

    print(
        f"Combined threshold:      {combined_threshold:.6f}"
    )

    print(
        f"Calibration quantile:    {CALIBRATION_QUANTILE:.2f}%"
    )

    return {
        "mean_center": mean_center,
        "mean_scale": mean_scale,
        "std_center": std_center,
        "std_scale": std_scale,
        "replay_center": replay_center,
        "replay_scale": replay_scale,
        "combined_threshold": combined_threshold,
    }


# --------------------------------------------------
# Alarm generation
# --------------------------------------------------

def get_alarm_masks(paths, i, thresholds):
    mean_score = robust_squared_score(
        paths["mean"][i],
        thresholds["mean_center"],
        thresholds["mean_scale"],
    )

    std_score = robust_squared_score(
        paths["std"][i],
        thresholds["std_center"],
        thresholds["std_scale"],
    )

    replay_score = robust_squared_score(
        paths["replay"][i],
        thresholds["replay_center"],
        thresholds["replay_scale"],
    )

    threshold = thresholds[
        "combined_threshold"
    ]

    mean_alarm = (
        np.isfinite(mean_score)
        & (mean_score > threshold)
    )

    std_alarm = (
        np.isfinite(std_score)
        & (std_score > threshold)
    )

    replay_alarm = (
        np.isfinite(replay_score)
        & (replay_score > threshold)
    )

    combined_score = np.fmax.reduce(
        np.vstack([
            mean_score,
            std_score,
            replay_score,
        ]),
        axis=0,
    )

    combined_alarm = (
        np.isfinite(combined_score)
        & (combined_score > threshold)
    )

    counts = causal_rolling_count(
        combined_alarm,
        PERSISTENCE_WINDOW,
    )

    confirmed_alarm = (
        counts >= MIN_PERSISTENCE
    )

    return {
        "Innovation mean": mean_alarm,
        "Temporal STD": std_alarm,
        "Replay correlation": replay_alarm,
        "Combined raw": combined_alarm,
        "Final detector": confirmed_alarm,
    }


# --------------------------------------------------
# Event counting and detection timing
# --------------------------------------------------

def count_events(mask, max_gap=10):
    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return 0

    events = 1

    for a, b in zip(
        indices[:-1],
        indices[1:],
    ):
        if b - a > max_gap:
            events += 1

    return events


def get_detection_delay(alarm, labels):
    """
    Calculate delay from the actual attack-label start.

    Only a new alarm onset occurring at or after attack onset
    is counted as detection. An alarm that started before the
    attack is not counted as a new detection.
    """

    alarm = np.asarray(
        alarm,
        dtype=bool,
    )

    labels = np.asarray(
        labels,
        dtype=bool,
    )

    attack_indices = np.flatnonzero(labels)

    if len(attack_indices) == 0:
        return None

    attack_start = attack_indices[0]

    rising_edges = (
        alarm
        & ~np.concatenate((
            [False],
            alarm[:-1],
        ))
    )

    valid_detection = (
        rising_edges
        & labels
        & (
            np.arange(len(labels))
            >= attack_start
        )
    )
    detection_indices = np.flatnonzero(
        valid_detection
    )

    if len(detection_indices) == 0:
        return None

    return (
        detection_indices[0] - attack_start
    ) * TS


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_one(
    dataset,
    paths,
    thresholds,
    detector_name,
):
    total_attack = 0
    total_clean = 0

    detected_attack = 0
    false_alarm_samples = 0

    attacked_trajectories = 0
    detected_trajectories = 0

    delays = []

    false_alarm_events = 0
    clean_hours = 0.0

    for i in range(len(paths["z"])):
        masks = get_alarm_masks(
            paths,
            i,
            thresholds,
        )

        alarm = masks[detector_name].copy()

        labels = np.asarray(
            dataset["attack_label"][i]
        ).astype(bool)

        z = paths["z"][i]

        valid = np.isfinite(z)

        evaluation = (
            np.arange(len(z)) >= VALID_START
        )

        attack = (
            labels
            & evaluation
            & valid
        )

        clean = (
            (~labels)
            & evaluation
            & valid
        )

        alarm &= (
            evaluation
            & valid
        )

        total_attack += np.sum(attack)
        total_clean += np.sum(clean)

        detected_attack += np.sum(
            alarm & attack
        )

        false_alarm_samples += np.sum(
            alarm & clean
        )

        if np.any(attack):
            attacked_trajectories += 1

            delay = get_detection_delay(
                alarm,
                labels,
            )

            if delay is not None:
                detected_trajectories += 1
                delays.append(delay)

        false_mask = alarm & clean

        false_alarm_events += count_events(
            false_mask
        )

        clean_hours += (
            np.sum(clean) * TS / 3600.0
        )

    tpr = (
        100.0 * detected_attack / total_attack
        if total_attack
        else 0.0
    )

    fpr = (
        100.0 * false_alarm_samples / total_clean
        if total_clean
        else 0.0
    )

    event_rate = (
        100.0
        * detected_trajectories
        / attacked_trajectories
        if attacked_trajectories
        else 0.0
    )

    mean_delay = (
        float(np.mean(delays))
        if delays
        else np.nan
    )

    fa_per_hour = (
        false_alarm_events / clean_hours
        if clean_hours > 0
        else 0.0
    )

    return {
        "TPR": tpr,
        "FPR": fpr,
        "Event detection": event_rate,
        "Delay": mean_delay,
        "False alarm events": false_alarm_events,
        "FA/hour": fa_per_hour,
    }


# --------------------------------------------------
# Print detector comparison
# --------------------------------------------------

def print_detector_results(
    dataset,
    paths,
    thresholds,
):
    names = [
        "Innovation mean",
        "Temporal STD",
        "Replay correlation",
        "Combined raw",
        "Final detector",
    ]

    print(
        f"{'Detector':<23}"
        f"{'TPR %':>9}"
        f"{'FPR %':>9}"
        f"{'Events %':>11}"
        f"{'Delay s':>10}"
        f"{'FA events':>12}"
        f"{'FA/hour':>11}"
    )

    print("-" * 85)

    for name in names:
        result = evaluate_one(
            dataset,
            paths,
            thresholds,
            name,
        )

        delay = (
            f"{result['Delay']:.3f}"
            if np.isfinite(result["Delay"])
            else "N/A"
        )

        print(
            f"{name:<23}"
            f"{result['TPR']:>9.2f}"
            f"{result['FPR']:>9.2f}"
            f"{result['Event detection']:>11.2f}"
            f"{delay:>10}"
            f"{result['False alarm events']:>12}"
            f"{result['FA/hour']:>11.1f}"
        )


# --------------------------------------------------
# Per-attack breakdown
# --------------------------------------------------

def print_attack_breakdown(
    dataset,
    paths,
    thresholds,
):
    attack_types = np.asarray(
        dataset["attack_type"]
    )

    unique_types = sorted(
        str(x)
        for x in np.unique(attack_types)
    )

    print(
        "\nPer-attack breakdown: Final detector"
    )

    print(
        "------------------------------------"
    )

    print(
        f"{'Attack type':<18}"
        f"{'Trajectories':>14}"
        f"{'Detected':>11}"
        f"{'TPR %':>10}"
        f"{'Mean delay':>13}"
    )

    for attack_type in unique_types:
        selected = [
            i
            for i, value in enumerate(attack_types)
            if str(value) == attack_type
        ]

        total_samples = 0
        detected_samples = 0

        trajectory_count = 0
        detected_count = 0

        delays = []

        for i in selected:
            masks = get_alarm_masks(
                paths,
                i,
                thresholds,
            )

            alarm = masks["Final detector"]

            labels = np.asarray(
                dataset["attack_label"][i]
            ).astype(bool)

            valid = np.isfinite(
                paths["z"][i]
            )

            evaluation = (
                np.arange(len(labels)) >= VALID_START
            )

            attack = (
                labels
                & valid
                & evaluation
            )

            total_samples += np.sum(attack)

            detected_samples += np.sum(
                alarm & attack
            )

            if np.any(attack):
                trajectory_count += 1

                delay = get_detection_delay(
                    alarm,
                    labels,
                )

                if delay is not None:
                    detected_count += 1
                    delays.append(delay)

        tpr = (
            100 * detected_samples / total_samples
            if total_samples
            else 0.0
        )

        delay = (
            float(np.mean(delays))
            if delays
            else np.nan
        )

        delay_text = (
            f"{delay:.3f}"
            if np.isfinite(delay)
            else "N/A"
        )

        print(
            f"{attack_type:<18}"
            f"{trajectory_count:>14}"
            f"{detected_count:>11}"
            f"{tpr:>10.2f}"
            f"{delay_text:>13}"
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    print("=" * 75)
    print(
        "FINAL MULTI-BRANCH SENSOR ATTACK DETECTOR"
    )
    print("=" * 75)

    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(
            CALIBRATION_FILE
        )

    calibration_data = load_trajectories(
        CALIBRATION_FILE
    )

    thresholds = calibrate(
        calibration_data
    )

    for dataset_name, path in TEST_FILES.items():

        if not path.exists():
            print(
                f"\nSkipping missing dataset: {path}"
            )
            continue

        print("\n" + "=" * 75)
        print(dataset_name)
        print("=" * 75)

        dataset = load_trajectories(path)

        print(
            "\nExtracting test features..."
        )

        paths = extract_all_paths(
            dataset
        )

        print(
            "\nOverall detector comparison"
        )

        print(
            "---------------------------"
        )

        print_detector_results(
            dataset,
            paths,
            thresholds,
        )

        print_attack_breakdown(
            dataset,
            paths,
            thresholds,
        )

    print("\n" + "=" * 75)
    print("Evaluation completed.")
    print("=" * 75)

    print(
        "\nThresholds were calibrated using clean "
        "calibration trajectories only."
    )

    print(
        "\nFalse alarms/hour are extrapolated from "
        "the available clean test intervals. "
        "Treat them as estimates, not long-duration "
        "operational rates."
    )

    print(
        "\nReplay correlation is an experimental branch. "
        "Its contribution must be judged from test results."
    )

    print(
        "\nDetection delay counts a new alarm onset "
        "at or after the attack-label start."
    )


if __name__ == "__main__":
    main()