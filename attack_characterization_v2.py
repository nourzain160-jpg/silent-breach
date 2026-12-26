import numpy as np
from pathlib import Path

DATA_DIR = Path("data/experiments")

FILES = [
    "test_known.npz",
    "test_unseen_attack.npz",
    "test_unseen_conditions.npz",
]

def decode_type(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)

def describe_signal(signal, time):
    signal = np.asarray(signal, dtype=float)
    time = np.asarray(time, dtype=float)

    if len(signal) < 2:
        return

    dt = np.median(np.diff(time))
    slope = np.polyfit(time, signal, 1)[0]
    differences = np.diff(signal)

    centered = signal - np.mean(signal)
    autocorr = np.correlate(centered, centered, mode="full")
    autocorr = autocorr[len(autocorr)//2:]

    if autocorr[0] > 0 and len(autocorr) > 1:
        normalized_ac = autocorr / autocorr[0]
        ac_lag = int(np.argmax(normalized_ac[1:]) + 1)
        ac_value = normalized_ac[ac_lag]
    else:
        ac_lag, ac_value = 0, 0.0

    print(f"  Mean: {np.mean(signal):.6f}")
    print(f"  Std: {np.std(signal):.6f}")
    print(f"  Min / Max: {np.min(signal):.6f} / {np.max(signal):.6f}")
    print(f"  RMS: {np.sqrt(np.mean(signal**2)):.6f}")
    print(f"  Linear slope: {slope:.6f} units/s")
    print(f"  Mean absolute difference: {np.mean(np.abs(differences)):.6f}")
    print(f"  Sign changes: {np.sum(np.diff(np.sign(signal)) != 0)}")
    print(f"  Strongest autocorrelation lag: {ac_lag * dt:.3f}s")
    print(f"  Autocorrelation value: {ac_value:.4f}")

    indices = np.linspace(0, len(signal)-1, 12, dtype=int)
    print("  Sample values:")
    print("  ", np.round(signal[indices], 5))

for filename in FILES:
    path = DATA_DIR / filename
    data = np.load(path, allow_pickle=True)

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    types = np.array([decode_type(x) for x in data["attack_type"]])
    time = data["time"]

    for attack_type in sorted(set(types)):
        indices = np.where(types == attack_type)[0]

        if attack_type == "clean":
            continue

        i = int(indices[0])
        labels = data["attack_label"][i].astype(bool)
        attack_indices = np.where(labels)[0]

        if len(attack_indices) == 0:
            continue

        start = attack_indices[0]
        end = attack_indices[-1] + 1

        attack_signal = data["attack_signal"][i, start:end]
        disturbance = data["disturbance"][i, start:end]
        t = time[i, start:end]

        print(f"\nAttack type: {attack_type}")
        print(f"Number of trajectories: {len(indices)}")
        print(f"Representative trajectory: {i}")
        print(f"Attack duration: {t[-1] - t[0]:.3f}s")

        print("\nAttack signal:")
        describe_signal(attack_signal, t)

        print("\nPhysical disturbance during attack:")
        describe_signal(disturbance, t)