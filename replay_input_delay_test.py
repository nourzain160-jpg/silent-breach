from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "experiments"

TS = 0.01
CLEAN_START = 2.0
ATTACK_START = 8.0
ATTACK_END = 16.0
MAX_LAG = 200


def decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def normalized_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = a - np.mean(a)
    b = b - np.mean(b)

    denominator = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))

    if denominator < 1e-12:
        return np.nan

    return float(np.sum(a * b) / denominator)


def best_delay(u, y):
    correlations = []

    for lag in range(MAX_LAG + 1):
        if lag == 0:
            a, b = u, y
        else:
            a, b = u[:-lag], y[lag:]

        correlations.append(normalized_corr(a, b))

    correlations = np.asarray(correlations)

    if not np.any(np.isfinite(correlations)):
        return np.nan, np.nan

    index = int(np.nanargmax(np.abs(correlations)))

    return index * TS, correlations[index]


def analyze_file(filename, dataset_name):
    path = DATA_DIR / filename

    if not path.exists():
        print(f"Missing file: {path}")
        return []

    data = np.load(path, allow_pickle=True)

    positions = data["position_measured"]
    inputs = data["u"]

    attack_types = data["attack_type"] if "attack_type" in data else None

    clean_start = int(CLEAN_START / TS)
    attack_start = int(ATTACK_START / TS)
    attack_end = int(ATTACK_END / TS)

    results = []

    for i in range(len(positions)):
        y = np.asarray(positions[i], dtype=float)
        u = np.asarray(inputs[i], dtype=float)

        if attack_types is None:
            attack_type = "clean"
        else:
            attack_type = decode(attack_types[i])

        clean_delay, clean_corr = best_delay(
            u[clean_start:attack_start],
            y[clean_start:attack_start]
        )

        result = {
            "dataset": dataset_name,
            "attack_type": attack_type,
            "clean_delay": clean_delay,
            "clean_corr": clean_corr,
        }

        if dataset_name != "calibration":
            attack_delay, attack_corr = best_delay(
                u[attack_start:attack_end + 1],
                y[attack_start:attack_end + 1]
            )

            result["attack_delay"] = attack_delay
            result["attack_corr"] = attack_corr
            result["delay_change"] = attack_delay - clean_delay

        results.append(result)

    return results


def print_summary(results):
    groups = {}

    for item in results:
        key = (item["dataset"], item["attack_type"])
        groups.setdefault(key, []).append(item)

    print("\n" + "=" * 90)
    print("INPUT-POSITION CROSS-CORRELATION DELAY RESULTS")
    print("=" * 90)

    for key, rows in sorted(groups.items()):
        dataset, attack_type = key

        clean_delays = np.array(
            [r["clean_delay"] for r in rows], dtype=float
        )
        clean_corrs = np.array(
            [r["clean_corr"] for r in rows], dtype=float
        )

        print(f"\n{dataset} | {attack_type} | n={len(rows)}")
        print(
            f"Clean:  delay median={np.nanmedian(clean_delays):.3f}s, "
            f"correlation median={np.nanmedian(clean_corrs):.4f}"
        )

        if "attack_delay" in rows[0]:
            attack_delays = np.array(
                [r["attack_delay"] for r in rows], dtype=float
            )
            attack_corrs = np.array(
                [r["attack_corr"] for r in rows], dtype=float
            )
            changes = np.array(
                [r["delay_change"] for r in rows], dtype=float
            )

            print(
                f"Attack: delay median={np.nanmedian(attack_delays):.3f}s, "
                f"correlation median={np.nanmedian(attack_corrs):.4f}"
            )
            print(
                f"Change: median={np.nanmedian(changes):+.3f}s, "
                f"Q25={np.nanpercentile(changes, 25):+.3f}s, "
                f"Q75={np.nanpercentile(changes, 75):+.3f}s"
            )


def main():
    files = [
        ("calibration.npz", "calibration"),
        ("test_known.npz", "known"),
        ("test_unseen_attack.npz", "unseen_attack"),
        ("test_unseen_conditions.npz", "unseen_conditions"),
    ]

    results = []

    for filename, dataset_name in files:
        print(f"Loading {filename}...")
        results.extend(analyze_file(filename, dataset_name))

    if results:
        print_summary(results)


if __name__ == "__main__":
    main()