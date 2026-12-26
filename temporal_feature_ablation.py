import numpy as np
from pathlib import Path
from innovation_core import (
    collect_features,
    FEATURE_NAMES,
    load_dataset,
)

DATA_DIR = Path(__file__).resolve().parent / "data" / "experiments"


def robust_parameters(features, column):
    values = np.concatenate([
        f[np.isfinite(f[:, column]), column]
        for f in features
    ])
    center = np.median(values)
    scale = 1.4826 * np.median(np.abs(values - center))
    return center, max(scale, 1e-6)


def score_feature(features, column, center, scale):
    result = []
    for f in features:
        values = f[:, column]
        scores = np.full(len(values), np.nan)
        valid = np.isfinite(values)
        scores[valid] = ((values[valid] - center) / scale) ** 2
        result.append(scores)
    return result


def calibrate(features, column):
    oof = []

    for held_out in range(len(features)):
        train = [f for j, f in enumerate(features) if j != held_out]
        center, scale = robust_parameters(train, column)
        scores = score_feature([features[held_out]], column, center, scale)[0]
        oof.extend(scores[np.isfinite(scores)])

    return float(np.quantile(oof, 0.995))


def evaluate(dataset, scores, threshold):
    tp = fp = positives = negatives = 0
    detected_events = 0
    delays = []
    false_events = 0

    for i, score in enumerate(scores):
        labels = dataset["attack_label"][i].astype(bool)
        time = dataset["time"][i]
        valid = np.isfinite(score)
        alarm = valid & (score > threshold)

        attack = labels & valid
        normal = (~labels) & valid

        tp += np.sum(alarm & attack)
        fp += np.sum(alarm & normal)
        positives += np.sum(attack)
        negatives += np.sum(normal)

        indices = np.where(labels)[0]
        if len(indices):
            first, last = indices[0], indices[-1]
            hit = np.where(alarm[first:last + 1])[0]
            if len(hit):
                detected_events += 1
                delays.append(max(0, time[first + hit[0]] - time[first]))

        outside = alarm & ~labels
        changes = np.diff(np.r_[False, outside, False].astype(int))
        false_events += np.sum(changes == 1)

    total_events = sum(
        np.any(dataset["attack_label"][i])
        for i in range(len(scores))
    )

    hours = negatives * 0.01 / 3600

    return {
        "TPR": 100 * tp / max(positives, 1),
        "FPR": 100 * fp / max(negatives, 1),
        "Event": 100 * detected_events / max(total_events, 1),
        "Delay": np.mean(delays) if delays else np.nan,
        "FalseEvents": int(false_events),
        "FA_per_hour": false_events / max(hours, 1e-12),
    }


def main():
    print("Loading calibration data...")
    calibration = load_dataset("calibration.npz")
    calibration_features = collect_features(calibration)

    test_sets = [
        ("test_known.npz", "KNOWN"),
        ("test_unseen_attack.npz", "UNSEEN ATTACK"),
        ("test_unseen_conditions.npz", "UNSEEN CONDITIONS"),
    ]

    for column, name in enumerate(FEATURE_NAMES):
        print("\n" + "=" * 65)
        print("FEATURE:", name)
        print("=" * 65)

        threshold = calibrate(calibration_features, column)
        center, scale = robust_parameters(calibration_features, column)

        print(f"Threshold: {threshold:.6f}")

        for filename, label in test_sets:
            dataset = load_dataset(filename)
            features = collect_features(dataset)
            scores = score_feature(features, column, center, scale)

            result = evaluate(dataset, scores, threshold)

            print(f"\n{label}")
            for key, value in result.items():
                print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()