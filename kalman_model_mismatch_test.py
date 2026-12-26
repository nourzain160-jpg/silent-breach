import numpy as np
from scipy.linalg import expm
from pathlib import Path

TS = 0.01
BURN_IN = 200

M0, C0, K0 = 1.0, 0.5, 2.0

POSITION_NOISE_SD = 0.002
FORCE_NOISE_SD = 0.01

DATA_DIR = Path("data/experiments")


def build_model(m, c, k):
    A = np.array([
        [0.0, 1.0],
        [-k / m, -c / m]
    ])

    B = np.array([
        [0.0],
        [1.0 / m]
    ])

    C = np.array([[1.0, 0.0]])

    augmented = np.zeros((3, 3))
    augmented[:2, :2] = A
    augmented[:2, 2:] = B

    discrete = expm(augmented * TS)

    Ad = discrete[:2, :2]
    Bd = discrete[:2, 2:]

    Q = (
        Bd @ Bd.T * FORCE_NOISE_SD**2
        + np.diag([1e-10, 1e-8])
    )

    R = POSITION_NOISE_SD**2

    return Ad, Bd, C, Q, R


def calculate_nis(dataset, use_true_parameters=False):
    y = dataset["position_measured"]
    force = dataset["force_measured"]

    results = np.full(y.shape, np.nan)

    for i in range(len(y)):

        if use_true_parameters:
            m = float(dataset["m"][i])
            c = float(dataset["c"][i])
            k = float(dataset["k"][i])
        else:
            m, c, k = M0, C0, K0

        Ad, Bd, C, Q, R = build_model(m, c, k)

        state = np.array([y[i, 0], 0.0])
        P = np.diag([1.0, 1.0])
        I = np.eye(2)

        for j in range(1, y.shape[1]):

            state_pred = Ad @ state + Bd[:, 0] * force[i, j - 1]
            P_pred = Ad @ P @ Ad.T + Q

            innovation = y[i, j] - (C @ state_pred)[0]
            S = (C @ P_pred @ C.T)[0, 0] + R

            results[i, j] = innovation**2 / S

            gain = (P_pred @ C.T) / S

            state = state_pred + gain[:, 0] * innovation

            I_KC = I - gain @ C

            P = (
                I_KC @ P_pred @ I_KC.T
                + gain @ gain.T * R
            )

    return results


def get_metrics(nis, labels, threshold):
    valid = np.zeros_like(labels, dtype=bool)
    valid[:, BURN_IN:] = True

    alarms = (nis > threshold) & valid

    attack = (labels == 1) & valid
    normal = (labels == 0) & valid

    tpr = np.mean(alarms[attack]) * 100
    fpr = np.mean(alarms[normal]) * 100

    return tpr, fpr


def main():
    calibration = np.load(DATA_DIR / "calibration.npz")

    calibration_nis = calculate_nis(calibration)

    values = calibration_nis[:, BURN_IN:]
    values = values[np.isfinite(values)]

    threshold = np.quantile(values, 0.995)

    test = np.load(DATA_DIR / "test_unseen_conditions.npz")

    nominal_nis = calculate_nis(
        test,
        use_true_parameters=False
    )

    oracle_nis = calculate_nis(
        test,
        use_true_parameters=True
    )

    labels = test["attack_label"]

    nominal_tpr, nominal_fpr = get_metrics(
        nominal_nis, labels, threshold
    )

    oracle_tpr, oracle_fpr = get_metrics(
        oracle_nis, labels, threshold
    )

    print("Unseen Conditions: Model Mismatch Diagnostic")
    print(f"Calibration threshold: {threshold:.6f}")

    print("\nNominal parameters:")
    print(f"TPR: {nominal_tpr:.2f}%")
    print(f"FPR: {nominal_fpr:.2f}%")

    print("\nTrue parameters (diagnostic oracle):")
    print(f"TPR: {oracle_tpr:.2f}%")
    print(f"FPR: {oracle_fpr:.2f}%")


if __name__ == "__main__":
    main()