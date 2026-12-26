import numpy as np
from pathlib import Path

from innovation_temporal_detector import (
    load_dataset,
    collect_features,
    evaluate,
    FEATURE_NAMES,
)

DATA_DIR = Path(__file__).resolve().parent / "data" / "experiments"


def robust_parameters(features, column):
    values = np.concatenate([
        f[np.isfinite(f[:, column]), column]
        for f in features
    ])

    center = np.median(values)
    scale = 1.4826 * np.median(np.abs(values - center))
    scale = max(scale, 1e-6)

    return center, scale


def score_one_feature(features, column, center, scale):
    scores = []

    for f in features:
        values = f[:, column]
        valid = np.isfinite(values)

        out = np.full(len(values), np.nan)
        out[valid] = ((values[valid] - center) / scale) ** 2

        scores.append(out)

    return scores


def calibrate_threshold(features, column):
    """
    Leave-one-trajectory-out calibration.
    Each clean trajectory is scored using the other trajectories.
    """
    calibration_scores = []

    for held_out in range(len(features)):
        training = [
            features[j]
            for j in range(len(features))
            if j != held_out
        ]

        center, scale = robust_parameters(training, column)

        scores = score_one_feature(
            [features[held_out]],
            column,
            center,
            scale
        )[0]

        calibration_scores.extend(
            scores[np.isfinite(scores)].tolist()
        )

    return float(np.quantile(calibration_scores, 0.995))


def main():
    print("Loading clean calibration data...")
    calibration = load_dataset("calibration.npz")

    print("Extracting calibration features...")
    calibration_features = collect_features(calibration)

    test_names = [
        ("test_known.npz", "KNOWN ATTACKS"),
        ("test_unseen_attack.npz", "UNSEEN ATTACK"),
        ("test_unseen_conditions.npz", "UNSEEN CONDITIONS"),
    ]

    for column, feature_name in enumerate(FEATURE_NAMES):
        print("\n" + "=" * 65)
        print(f"FEATURE: {feature_name}")
        print("=" * 65)

        threshold = calibrate_threshold(
            calibration_features,
            column
        )

        print(f"Calibration threshold: {threshold:.6f}")

        center, scale = robust_parameters(
            calibration_features,
            column
        )

        print(f"Clean median: {center:.6f}")
        print(f"Clean robust scale: {scale:.6f}")

        for filename, label in test_names:
            dataset = load_dataset(filename)

            features = collect_features(dataset)

            scores = score_one_feature(
                features,
                column,
                center,
                scale
            )

            evaluate(
                dataset,
                scores,
                threshold,
                f"{label} | {feature_name}"
            )


if __name__ == "main":
    main()