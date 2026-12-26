from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "experiments"

TS = 0.01
WINDOW = 600          # 6 seconds
STEP = 25             # 0.25 seconds
MAX_LAG = 200         # 2 seconds
LAG_STEP = 5
CALIBRATION_QUANTILE = 5.0


def decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def signed_max_correlation(u, y):
    best_corr = np.nan
    best_abs = -1.0

    for lag in range(0, MAX_LAG + 1, LAG_STEP):
        if lag == 0:
            a, b = u, y
        else:
            a, b = u[:-lag], y[lag:]

        a = a - np.mean(a)
        b = b - np.mean(b)

        denominator = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
        if denominator < 1e-12:
            continue

        corr = float(np.sum(a * b) / denominator)

        if abs(corr) > best_abs:
            best_abs = abs(corr)
            best_corr = corr

    return best_corr


def window_scores(u, y, start_index, end_index):
    scores = []
    times = []

    for end in range(start_index + WINDOW, end_index + 1, STEP):
        start = end - WINDOW

        score = signed_max_correlation(
            u[start:end],
            y[start:end]
        )

        if np.isfinite(score):
            scores.append(score)
            times.append(end * TS)

    return np.asarray(scores), np.asarray(times)


def load_calibration():
    data = np.load(DATA_DIR / "calibration.npz", allow_pickle=True)

    all_minima = []

    for i in range(len(data["u"])):
        u = np.asarray(data["u"][i], dtype=float)
        y = np.asarray(data["position_measured"][i], dtype=float)

        scores, _ = window_scores(
            u, y,
            int(2.0 / TS),
            len(y)
        )

        if len(scores):
            all_minima.append(np.min(scores))

    return np.asarray(all_minima)


def evaluate_dataset(filename, dataset_name, threshold):
    data = np.load(DATA_DIR / filename, allow_pickle=True)

    positions = data["position_measured"]
    inputs = data["u"]
    attack_types = data["attack_type"]

    groups = {}

    for i in range(len(positions)):
        y = np.asarray(positions[i], dtype=float)
        u = np.asarray(inputs[i], dtype=float)
        attack_type = decode(attack_types[i])

        scores, times = window_scores(
            u, y,
            int(2.0 / TS),
            len(y)
        )

        alarm = scores < threshold

        attack_mask = (
            (times >= 8.0) &
            (times <= 16.0)
        )

        clean_mask = (
            (times >= 2.0) &
            (times < 8.0)
        )

        attack_scores = scores[attack_mask]
        attack_alarm = alarm[attack_mask]
        clean_alarm = alarm[clean_mask]

        tpr = np.mean(attack_alarm) * 100 if len(attack_alarm) else np.nan
        fpr = np.mean(clean_alarm) * 100 if len(clean_alarm) else np.nan

        detected_indices = np.where(attack_alarm)[0]
        detected = len(detected_indices) > 0

        if detected:
            attack_times = times[attack_mask]
            delay = attack_times[detected_indices[0]] - 8.0
        else:
            delay = np.nan

        groups.setdefault(attack_type, []).append({
            "tpr": tpr,
            "fpr": fpr,
            "detected": detected,
            "delay": delay,
            "attack_min": np.min(attack_scores) if len(attack_scores) else np.nan
        })

    print(f"\n{'=' * 70}")
    print(dataset_name)
    print(f"{'=' * 70}")

    for attack_type, rows in sorted(groups.items()):
        print(f"\n{attack_type} | n={len(rows)}")
        print(f"TPR: {np.nanmean([r['tpr'] for r in rows]):.2f}%")
        print(f"Pre-attack FPR: {np.nanmean([r['fpr'] for r in rows]):.2f}%")
        print(
            "Event detection: " f"{np.mean([r['detected'] for r in rows]) * 100:.2f}%"
        )
        print(f"Median delay: {np.nanmedian([r['delay'] for r in rows]):.3f}s")
        print(
            "Median minimum attack score: "
            f"{np.nanmedian([r['attack_min'] for r in rows]):.4f}"
        )


def main():
    calibration_minima = load_calibration()

    threshold = np.percentile(
        calibration_minima,
        CALIBRATION_QUANTILE
    )

    print("REPLAY CORRELATION DETECTOR")
    print(f"Calibration trajectories: {len(calibration_minima)}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Calibration quantile: {CALIBRATION_QUANTILE}%")

    evaluate_dataset(
        "test_known.npz",
        "KNOWN ATTACKS",
        threshold
    )

    evaluate_dataset(
        "test_unseen_attack.npz",
        "UNSEEN ATTACK",
        threshold
    )

    evaluate_dataset(
        "test_unseen_conditions.npz",
        "UNSEEN CONDITIONS",
        threshold
    )


if __name__ == "__main__":
    main()