import numpy as np
from pathlib import Path

DATA_DIR = Path("data/experiments")

FILES = [
    "calibration.npz",
    "test_known.npz",
    "test_unseen_attack.npz",
    "test_unseen_conditions.npz"
]

TS = 0.01


def describe_signal(values):

    values = np.asarray(values)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return None

    return {
        "mean": np.mean(values),
        "std": np.std(values),
        "median": np.median(values),
        "min": np.min(values),
        "max": np.max(values),
        "rms": np.sqrt(np.mean(values**2))
    }


def print_stats(name, stats):

    if stats is None:
        print(f"{name}: no data")
        return

    print(
        f"{name}: "
        f"mean={stats['mean']:.6f}, "
        f"std={stats['std']:.6f}, "
        f"median={stats['median']:.6f}, "
        f"min={stats['min']:.6f}, "
        f"max={stats['max']:.6f}, "
        f"RMS={stats['rms']:.6f}"
    )


def main():

    print("=" * 70)
    print("ATTACK AND DISTURBANCE CHARACTERIZATION")
    print("=" * 70)

    for filename in FILES:

        data = np.load(DATA_DIR / filename)

        print("\n" + "=" * 70)
        print(filename)

        print("Available arrays:", list(data.files))

        labels = data["attack_label"]
        attack_signal = data["attack_signal"]
        disturbance = data["disturbance"]

        print("\nTrajectory count:", len(labels))

        print("Attack type distribution:")

        if "attack_type" in data.files:

            types = data["attack_type"]

            unique, counts = np.unique(
                types,
                return_counts=True
            )

            for name, count in zip(unique, counts):
                print(f"  {name}: {count}")

        else:
            print("  attack_type not available")

        print("\nAttack and normal sample counts:")

        print("Attack samples:", np.sum(labels == 1))
        print("Normal samples:", np.sum(labels == 0))

        print("\nSignal characteristics:")

        for i in range(len(labels)):

            attack_mask = labels[i] == 1
            normal_mask = labels[i] == 0

            if not np.any(attack_mask):
                continue

            print(f"\nTrajectory {i}")

            print_stats(
                "Attack signal during attack",
                describe_signal(attack_signal[i, attack_mask])
            )

            print_stats(
                "Disturbance during attack",
                describe_signal(disturbance[i, attack_mask])
            )

            print_stats(
                "Disturbance during normal samples",
                describe_signal(disturbance[i, normal_mask])
            )

            attack_indices = np.flatnonzero(attack_mask)

            start = attack_indices[0]
            end = attack_indices[-1] + 1

            print(
                f"Attack interval: "
                f"{start * TS:.2f}s to {end * TS:.2f}s"
            )

            print(
                f"Attack duration: "
                f"{(end - start) * TS:.2f}s"
            )

            if i >= 2:
                print("... remaining trajectories omitted")
                break


if __name__ == "__main__":
    main()