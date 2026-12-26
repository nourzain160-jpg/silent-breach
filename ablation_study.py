from pathlib import Path
from itertools import combinations

import numpy as np

from final_multibranch_detector import (
    load_trajectories,
    extract_all_paths,
    robust_squared_score,
    finite_values,
    causal_rolling_count,
    count_events,
    get_detection_delay,
    TS,
    VALID_START,
    PERSISTENCE_WINDOW,
    MIN_PERSISTENCE,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "experiments"

CALIBRATION_FILE = DATA_DIR / "calibration.npz"

TEST_FILES = {
    "Known attacks": DATA_DIR / "test_known.npz",
    "Unseen attack": DATA_DIR / "test_unseen_attack.npz",
    "Unseen conditions": DATA_DIR / "test_unseen_conditions.npz",
}

CALIBRATION_QUANTILE = 99.5

BRANCHES = {
    "Innovation Mean": "mean",
    "Temporal STD": "std",
    "Replay Correlation": "replay",
}


# --------------------------------------------------
# Calibration: separate threshold for each branch
# --------------------------------------------------

def calibrate_branches(calibration_data):

    print(
        "\nExtracting calibration features..."
    )

    paths = extract_all_paths(
        calibration_data
    )

    thresholds = {}

    for branch_name, key in BRANCHES.items():

        values = finite_values(
            paths[key]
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

        scores = []

        for arr in paths[key]:
            score = robust_squared_score(
                arr,
                center,
                scale,
            )

            valid = score[VALID_START:]
            valid = valid[
                np.isfinite(valid)
            ]

            if len(valid):
                scores.append(valid)

        if not scores:
            raise ValueError(
                f"No valid calibration scores for {branch_name}"
            )

        scores = np.concatenate(scores)

        threshold = np.percentile(
            scores,
            CALIBRATION_QUANTILE,
        )

        thresholds[key] = {
            "center": center,
            "scale": scale,
            "threshold": threshold,
        }

        print(
            f"{branch_name}: "
            f"threshold={threshold:.4f}"
        )

    return thresholds


# --------------------------------------------------
# Generate individual branch alarms
# --------------------------------------------------

def get_branch_alarms(
    paths,
    index,
    thresholds,
):
    alarms = {}

    for branch_name, key in BRANCHES.items():

        config = thresholds[key]

        score = robust_squared_score(
            paths[key][index],
            config["center"],
            config["scale"],
        )

        alarm = (
            np.isfinite(score)
            & (score > config["threshold"])
        )

        alarms[branch_name] = alarm

    return alarms


# --------------------------------------------------
# Evaluate one branch combination
# --------------------------------------------------

def evaluate_combination(
    dataset,
    paths,
    thresholds,
    selected_branches,
):
    total_attack = 0
    total_clean = 0

    detected_attack = 0
    false_alarm_samples = 0

    attacked_trajectories = 0
    detected_trajectories = 0

    false_events = 0
    clean_hours = 0.0

    delays = []

    for i in range(len(paths["z"])):

        branch_alarms = get_branch_alarms(
            paths,
            i,
            thresholds,
        )

        # OR fusion: any selected branch can raise an alarm.
        raw_alarm = np.zeros(
            len(paths["z"][i]),
            dtype=bool,
        )

        for branch in selected_branches:
            raw_alarm |= branch_alarms[branch]

        # Apply the same persistence rule to every combination.
        counts = causal_rolling_count(
            raw_alarm,
            PERSISTENCE_WINDOW,
        )

        alarm = (
            counts >= MIN_PERSISTENCE
        )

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

        clean = (
            (~labels)
            & valid
            & evaluation
        )

        alarm &= (
            valid
            & evaluation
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

        false_events += count_events(
            alarm & clean
        )

        clean_hours += (
            np.sum(clean) * TS / 3600.0
        )

    tpr = (
        100 * detected_attack / total_attack
        if total_attack
        else 0.0
    )

    fpr = (
        100 * false_alarm_samples / total_clean
        if total_clean
        else 0.0
    )

    event_detection = (
        100 * detected_trajectories / attacked_trajectories
        if attacked_trajectories
        else 0.0
    )

    mean_delay = (
        float(np.mean(delays))
        if delays
        else np.nan
    )

    fa_per_hour = (
        false_events / clean_hours
        if clean_hours > 0
        else 0.0
    )

    return {
        "TPR": tpr,
        "FPR": fpr,
        "Event detection": event_detection,
        "Delay": mean_delay,
        "False events": false_events,
        "FA/hour": fa_per_hour,
    }


# --------------------------------------------------
# Run all seven combinations
# --------------------------------------------------

def get_combinations():

    names = list(BRANCHES.keys())

    result = []

    for size in range(
        1,
        len(names) + 1,
    ):
        result.extend(
            combinations(names, size)
        )

    return result


def run_dataset(
    dataset_name,
    path,
    thresholds,
):
    print("\n" + "=" * 90)
    print(dataset_name)
    print("=" * 90)

    dataset = load_trajectories(path)

    print(
        "Extracting test features..."
    )

    paths = extract_all_paths(
        dataset
    )

    print(
        f"{'Combination':<43}"
        f"{'TPR %':>9}"
        f"{'FPR %':>9}"
        f"{'Events %':>10}"
        f"{'Delay':>9}"
        f"{'FA/hour':>11}"
    )

    print("-" * 91)

    results = []

    for selected in get_combinations():

        result = evaluate_combination(
            dataset,
            paths,
            thresholds,
            selected,
        )

        name = " + ".join(selected)

        delay = (
            f"{result['Delay']:.3f}"
            if np.isfinite(result["Delay"])
            else "N/A"
        )

        print(
            f"{name:<43}"
            f"{result['TPR']:>9.2f}"
            f"{result['FPR']:>9.2f}"
            f"{result['Event detection']:>10.2f}"
            f"{delay:>9}"
            f"{result['FA/hour']:>11.1f}"
        )

        results.append({
            "Combination": name,
            **result,
        })

    return results


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("=" * 75)
    print("ABLATION STUDY")
    print("=" * 75)

    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(
            CALIBRATION_FILE
        )

    calibration_data = load_trajectories(
        CALIBRATION_FILE
    )

    thresholds = calibrate_branches(
        calibration_data
    )

    all_results = {}

    for dataset_name, path in TEST_FILES.items():
        if not path.exists():
            print(
                f"\nSkipping missing dataset: {path}"
            )
            continue

        all_results[dataset_name] = run_dataset(
            dataset_name,
            path,
            thresholds,
        )

    print("\n" + "=" * 75)
    print("ABLATION STUDY COMPLETED")
    print("=" * 75)

    print(
        "\nAll combinations use separate branch thresholds "
        "calibrated on clean calibration data."
    )

    print(
        "\nFusion rule: OR. Persistence is applied after fusion."
    )

    print(
        "\nDetection delay counts a new alarm onset "
        "at or after the attack-label start."
    )

    print(
        "\nThese results are for branch contribution analysis, "
        "not proof of operational readiness."
    )


if __name__ == "__main__":
    main()