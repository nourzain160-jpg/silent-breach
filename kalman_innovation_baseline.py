import numpy as np
from pathlib import Path
from scipy.linalg import expm

# Experiment settings
TS = 0.01
BURN_IN = 200          # Ignore first 2 seconds
MIN_ALARM_DURATION = 0.10
MIN_ALARM_SAMPLES = int(MIN_ALARM_DURATION / TS)

# Nominal physical parameters
M = 1.0
C = 0.5
K = 2.0

# Measurement noise assumptions from the dataset generator
POSITION_NOISE_SD = 0.002
FORCE_NOISE_SD = 0.01

DATA_DIR = Path("data/experiments")


def build_discrete_model():
    A = np.array([
        [0.0, 1.0],
        [-K / M, -C / M]
    ])

    B = np.array([
        [0.0],
        [1.0 / M]
    ])

    C_matrix = np.array([[1.0, 0.0]])

    augmented = np.zeros((3, 3))
    augmented[:2, :2] = A
    augmented[:2, 2:] = B

    discrete = expm(augmented * TS)

    A_d = discrete[:2, :2]
    B_d = discrete[:2, 2:]

    # Process uncertainty includes measured-force noise.
    Q = (
        B_d @ B_d.T * FORCE_NOISE_SD**2
        + np.diag([1e-10, 1e-8])
    )

    R = POSITION_NOISE_SD**2

    return A_d, B_d, C_matrix, Q, R


def calculate_nis(dataset):
    A_d, B_d, C_matrix, Q, R = build_discrete_model()

    y = dataset["position_measured"]
    force = dataset["force_measured"]

    n_trajectories, n_samples = y.shape

    nis = np.full((n_trajectories, n_samples), np.nan)

    identity = np.eye(2)

    for i in range(n_trajectories):

        # Initial state estimate
        state = np.array([y[i, 0], 0.0])

        # Initial uncertainty
        P = np.diag([1.0, 1.0])

        for k in range(1, n_samples):

            # Predict the next state
            state_pred = (
                A_d @ state
                + B_d[:, 0] * force[i, k - 1]
            )

            P_pred = A_d @ P @ A_d.T + Q

            # Predict the next position measurement
            innovation = (
                y[i, k] - (C_matrix @ state_pred)[0]
            )

            S = (
                C_matrix @ P_pred @ C_matrix.T
            )[0, 0] + R

            # Normalized Innovation Squared
            nis[i, k] = innovation**2 / S

            # Kalman update
            gain = (P_pred @ C_matrix.T) / S

            state = state_pred + gain[:, 0] * innovation

            # Joseph covariance update
            I_KC = identity - gain @ C_matrix

            P = (
                I_KC @ P_pred @ I_KC.T
                + gain @ gain.T * R
            )

    return nis


def find_alarm_events(alarm_mask):
    indices = np.flatnonzero(alarm_mask)

    if len(indices) == 0:
        return []

    split_points = np.where(np.diff(indices) > 1)[0] + 1
    groups = np.split(indices, split_points)

    events = []

    for group in groups:
        if len(group) >= MIN_ALARM_SAMPLES:
            events.append((
                int(group[0]),
                int(group[-1]) + 1
            ))

    return events


def evaluate_dataset(dataset, threshold):
    nis = calculate_nis(dataset)

    labels = dataset["attack_label"]

    valid = np.zeros_like(labels, dtype=bool)
    valid[:, BURN_IN:] = True

    alarms = (nis > threshold) & valid

    attack_samples = (labels == 1) & valid
    normal_samples = (labels == 0) & valid

    tpr = (
        np.sum(alarms & attack_samples)
        / np.sum(attack_samples)
        if np.sum(attack_samples) else 0.0
    )

    fpr = (
        np.sum(alarms & normal_samples)
        / np.sum(normal_samples)
        if np.sum(normal_samples) else 0.0
    )

    total_attack_events = 0
    detected_events = 0
    delays = []
    false_alarm_events = 0

    for i in range(len(labels)):

        attack_indices = np.flatnonzero(
            (labels[i] == 1) & valid[i]
        )

        alarm_events = find_alarm_events(alarms[i])

        if len(attack_indices) == 0:
            false_alarm_events += len(alarm_events)
            continue

        total_attack_events += 1

        attack_start = int(attack_indices[0])
        attack_end = int(attack_indices[-1]) + 1

        detected = False

        for start, end in alarm_events:

            if attack_start <= start < attack_end:
                if not detected:
                    detected_events += 1
                    delays.append(
                        (start - attack_start) * TS
                    )
                    detected = True

            elif end <= attack_start or start >= attack_end:
                false_alarm_events += 1

    event_rate = (
        detected_events / total_attack_events
        if total_attack_events else 0.0
    )

    mean_delay = (
        np.mean(delays) if delays else float("nan")
    )

    normal_hours = (
        np.sum(normal_samples) * TS / 3600
    )

    false_alarms_per_hour = (
        false_alarm_events / normal_hours
        if normal_hours > 0 else float("nan")
    )

    return (
        tpr,
        fpr,
        event_rate,
        mean_delay,
        false_alarm_events,
        false_alarms_per_hour
    )


def main():

    calibration = np.load(DATA_DIR / "calibration.npz")

    calibration_nis = calculate_nis(calibration)

    calibration_values = calibration_nis[
        :, BURN_IN:
    ]

    calibration_values = calibration_values[
        np.isfinite(calibration_values)
    ]

    threshold = np.quantile(
        calibration_values,
        0.995
    )

    calibration_fpr = np.mean(
        calibration_values > threshold
    )

    print("Kalman Innovation Baseline")
    print(f"Threshold: {threshold:.6f}")
    print(f"Calibration FPR: {calibration_fpr * 100:.2f}%")
    print(f"Burn-in: {BURN_IN * TS:.2f} seconds")

    test_files = [
        "test_known.npz",
        "test_unseen_attack.npz",
        "test_unseen_conditions.npz"
    ]

    for filename in test_files:

        dataset = np.load(DATA_DIR / filename)

        (
            tpr,
            fpr,
            event_rate,
            delay,
            false_count,
            false_per_hour
        ) = evaluate_dataset(dataset, threshold)

        print(f"\n{filename.replace('.npz', '')}")
        print(f"TPR: {tpr * 100:.2f}%")
        print(f"FPR: {fpr * 100:.2f}%")
        print(f"Event detection rate: {event_rate * 100:.2f}%")
        print(f"Mean detection delay: {delay:.4f} seconds")
        print(f"False alarm events: {false_count}")
        print(f"False alarms per hour: {false_per_hour:.4f}")


if __name__ == "__main__":
    main()