from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "experiments"

TS = 0.01
CLEAN_START = 2.0
ATTACK_START = 8.0
ATTACK_END = 16.0

LAGS = [10, 25, 50, 75, 100, 125, 150, 200]


def decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def autocorrelation(signal, lag):
    signal = np.asarray(signal, dtype=float)
    if len(signal) <= lag + 2:
        return np.nan

    a = signal[:-lag]
    b = signal[lag:]

    a = a - np.mean(a)
    b = b - np.mean(b)

    denominator = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    if denominator < 1e-12:
        return np.nan

    return float(np.sum(a * b) / denominator)


def get_features(signal):
    signal = np.asarray(signal, dtype=float)
    diff = np.diff(signal)

    features = {}

    for lag in LAGS:
        features[f"position_lag_{lag}"] = autocorrelation(signal, lag)
        features[f"diff_lag_{lag}"] = autocorrelation(diff, lag)

    return features


def load_file(filename, dataset_name):
    path = DATA_DIR / filename

    if not path.exists():
        print(f"Missing: {path}")
        return []

    data = np.load(path, allow_pickle=True)

    position = data["position_measured"]
    attack_types = data["attack_type"] if "attack_type" in data else None

    results = []

    for i in range(len(position)):
        y = np.asarray(position[i], dtype=float)

        if attack_types is None:
            attack_type = "clean"
        else:
            attack_type = decode(attack_types[i])

        clean_start = int(CLEAN_START / TS)
        attack_start = int(ATTACK_START / TS)
        attack_end = int(ATTACK_END / TS)

        clean_segment = y[clean_start:attack_start]
        attack_segment = y[attack_start:attack_end + 1]

        if len(clean_segment) < 300 or len(attack_segment) < 300:
            continue

        results.append({
            "dataset": dataset_name,
            "attack_type": attack_type,
            "phase": "clean",
            "features": get_features(clean_segment)
        })

        if dataset_name != "calibration":
            results.append({
                "dataset": dataset_name,
                "attack_type": attack_type,
                "phase": "attack",
                "features": get_features(attack_segment)
            })

    return results


def summarize(results):
    groups = {}

    for item in results:
        key = (item["dataset"], item["attack_type"], item["phase"])
        groups.setdefault(key, []).append(item["features"])

    for key, rows in sorted(groups.items()):
        dataset, attack_type, phase = key

        print("\n" + "=" * 75)
        print(f"{dataset} | {attack_type} | {phase} | trajectories={len(rows)}")
        print("-" * 75)
        print(f"{'Feature':<22} {'Median':>12} {'Q25':>12} {'Q75':>12}")

        for lag in LAGS:
            for prefix in ["position", "diff"]:
                name = f"{prefix}_lag_{lag}"
                values = np.array(
                    [row[name] for row in rows],
                    dtype=float
                )
                values = values[np.isfinite(values)]

                if len(values) == 0:
                    continue

                median = np.median(values)
                q25, q75 = np.percentile(values, [25, 75])

                print(
                    f"{name:<22} "
                    f"{median:>12.4f} "
                    f"{q25:>12.4f} "
                    f"{q75:>12.4f}"
                )


def main():
    files = [
        ("calibration.npz", "calibration"),
        ("test_known.npz", "known"),
        ("test_unseen_attack.npz", "unseen_attack"),
        ("test_unseen_conditions.npz", "unseen_conditions"),
    ]

    all_results = []

    for filename, dataset_name in files:
        print(f"Loading {filename}...")
        all_results.extend(load_file(filename, dataset_name))

    if not all_results:
        print("No results found. Check the dataset paths.")
        return

    summarize(all_results)

if __name__ == "__main__":
    main()