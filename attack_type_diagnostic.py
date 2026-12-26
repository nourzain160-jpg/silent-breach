from pathlib import Path
import numpy as np

from hybrid_kalman_std import (
    load_trajectories,
    calibrate,
    extract_signals,
    get_alarm_masks,
    VALID_START,
    TS,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "experiments"

CALIBRATION_FILE = DATA_DIR / "calibration.npz"

TEST_FILES = {
    "Known attacks": DATA_DIR / "test_known.npz",
    "Unseen attack": DATA_DIR / "test_unseen_attack.npz",
    "Unseen conditions": DATA_DIR / "test_unseen_conditions.npz",
}

DETECTORS = [
    "Kalman only",
    "Rolling STD only",
    "Hybrid AND",
    "Hybrid + persistence",
]

MIN_ALARM_SAMPLES = 10
MAX_ALARM_GAP = 10


def decode_attack_type(value):
    value = np.asarray(value)

    if value.ndim == 0:
        value = value.item()
    elif value.size:
        value = value.flat[0]

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    return str(value).strip()


def get_attack_type(dataset, i):
    return decode_attack_type(dataset["attack_type"][i])


def qualifying_alarm_clusters(
    mask,
    max_gap=MAX_ALARM_GAP,
    min_samples=MIN_ALARM_SAMPLES,
):
    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return []

    clusters = []
    current = [indices[0]]

    for idx in indices[1:]:
        if idx - current[-1] <= max_gap:
            current.append(idx)
        else:
            if len(current) >= min_samples:
                clusters.append(current)

            current = [idx]

    if len(current) >= min_samples:
        clusters.append(current)

    return clusters


def evaluate_group(
    dataset,
    z_list,
    feature_list,
    thresholds,
    attack_name,
):
    results = {}

    for detector in DETECTORS:
        total_attack = 0
        total_clean = 0
        detected = 0
        false_alarms = 0

        attacked_trajectories = 0
        detected_trajectories = 0
        delays = []

        false_alarm_events = 0
        clean_hours = 0.0

        for i, (z, features) in enumerate(
            zip(z_list, feature_list)
        ):
            if get_attack_type(dataset, i).lower() != attack_name.lower():
                continue

            labels = np.asarray(
                dataset["attack_label"][i]
            ).astype(bool)

            alarm = get_alarm_masks(
                z,
                features,
                thresholds,
            )[detector]

            # Restrict sample-level evaluation to valid samples.
            valid_alarm = alarm[VALID_START:]
            valid_labels = labels[VALID_START:]
            valid_z = z[VALID_START:]

            valid_samples = np.isfinite(valid_z)
            valid_alarm = valid_alarm & valid_samples

            attack = valid_labels
            clean = ~attack

            total_attack += np.sum(attack)
            total_clean += np.sum(clean)

            detected += np.sum(valid_alarm & attack)
            false_alarms += np.sum(valid_alarm & clean)

            # Event detection: require a qualifying alarm cluster
            # entirely inside the original attack interval.
            if np.any(labels):
                attacked_trajectories += 1

                attack_indices = np.flatnonzero(labels)
                original_attack_start = attack_indices[0]
                original_attack_end = attack_indices[-1]

                attack_alarm = np.zeros(len(z), dtype=bool)

                attack_alarm[
                    original_attack_start:original_attack_end + 1
                ] = (
                    alarm[
                        original_attack_start:original_attack_end + 1
                    ]
                    &
                    np.isfinite(
                        z[
                            original_attack_start:original_attack_end + 1
                        ]
                    )
                )

                clusters = qualifying_alarm_clusters(attack_alarm)

                if clusters:
                    detected_trajectories += 1

                    first_detection = clusters[0][0]
                    delay = (
                        first_detection - original_attack_start
                    ) * TS

                    delays.append(delay)

            # Count false-alarm clusters in clean periods.
            false_mask = valid_alarm & clean

            false_clusters = qualifying_alarm_clusters(
                false_mask
            )

            false_alarm_events += len(false_clusters)

            clean_hours += (
                np.sum(clean) * TS / 3600.0
            )

        tpr = (
            100 * detected / total_attack
            if total_attack else np.nan
        )

        fpr = (
            100 * false_alarms / total_clean
            if total_clean else np.nan
        )

        event_rate = (
            100 * detected_trajectories / attacked_trajectories
            if attacked_trajectories else np.nan
        )

        delay = (
            np.mean(delays)
            if delays else np.nan
        )

        fa_per_hour = (
            false_alarm_events / clean_hours
            if clean_hours > 0 else np.nan
        )

        results[detector] = (
            tpr,
            fpr,
            event_rate,
            delay,
            false_alarm_events,
            fa_per_hour,
        )

    return results


def format_value(value, digits=2):
    if np.isfinite(value):
        return f"{value:.{digits}f}"

    return "N/A"


def main():
    print("ATTACK-TYPE DIAGNOSTIC")
    print("======================")

    print("\nLoading clean calibration data...")

    calibration = load_trajectories(CALIBRATION_FILE)
    thresholds = calibrate(calibration)

    for dataset_name, path in TEST_FILES.items():
        print("\n" + "=" * 95)
        print(dataset_name)
        print("=" * 95)

        dataset = load_trajectories(path)

        z_list, feature_list = extract_signals(dataset)

        attack_types = sorted({
            get_attack_type(dataset, i)
            for i in range(len(dataset["attack_type"]))
        })

        for attack_name in attack_types:
            results = evaluate_group(
                dataset,
                z_list,
                feature_list,
                thresholds,
                attack_name,
            )

            print(f"\nAttack type: {attack_name}")
            print("-" * 95)

            print(
                f"{'Detector':<24}"
                f"{'TPR %':>9}"
                f"{'FPR %':>9}"
                f"{'Events %':>11}"
                f"{'Delay s':>10}"
                f"{'FA events':>12}"
                f"{'FA/hour':>11}"
            )

            for detector, values in results.items():
                (
                    tpr,
                    fpr,
                    event_rate,
                    delay,
                    fa_events,
                    fa_hour,
                ) = values

                print(
                    f"{detector:<24}"
                    f"{format_value(tpr):>9}"
                    f"{format_value(fpr):>9}"
                    f"{format_value(event_rate):>11}"
                    f"{format_value(delay, 3):>10}"
                    f"{fa_events:>12}"
                    f"{format_value(fa_hour, 1):>11}"
                )

    print("\nDiagnostic completed.")

    print(
        f"\nEvent rule: minimum {MIN_ALARM_SAMPLES} alarm samples, "
        f"maximum gap {MAX_ALARM_GAP} samples."
    )


if __name__ == "__main__":
    main()