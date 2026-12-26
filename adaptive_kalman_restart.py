import numpy as np
from pathlib import Path
from scipy.linalg import expm
from scipy.optimize import least_squares

TS = 0.01
ESTIMATION_SECONDS = 8.0
N_START = int(ESTIMATION_SECONDS / TS)

POSITION_NOISE_SD = 0.002
FORCE_NOISE_SD = 0.01

THRESHOLD_QUANTILE = 0.995
MIN_ALARM_SAMPLES = 10

DATA_DIR = Path("data/experiments")

LOWER = np.array([0.5, 0.1, 0.5])
UPPER = np.array([1.5, 1.5, 4.0])
INITIAL = np.array([1.0, 0.5, 2.0])


def build_model(m, c, k):
    A = np.array([
        [0.0, 1.0],
        [-k / m, -c / m]
    ])

    B = np.array([[0.0], [1.0 / m]])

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

    return Ad, Bd, Q, R


def fit_parameters(y, force):
    n = min(N_START, len(y))

    if n < 100:
        raise ValueError("Insufficient calibration samples.")

    y_fit = y[:n]
    force_fit = force[:n - 1]

    x0 = y_fit[0]

    def simulate(theta):
        m, c, k, v0 = theta
        Ad, Bd, _, _ = build_model(m, c, k)

        state = np.array([x0, v0])
        prediction = np.zeros(n)
        prediction[0] = x0

        for j in range(n - 1):
            state = Ad @ state + Bd[:, 0] * force_fit[j]
            prediction[j + 1] = state[0]

        return prediction

    def objective(theta):
        return (
            simulate(theta) - y_fit
        ) / POSITION_NOISE_SD

    theta0 = np.array([*INITIAL, 0.0])
    lower = np.array([*LOWER, -5.0])
    upper = np.array([*UPPER, 5.0])

    result = least_squares(
        objective,
        theta0,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=500
    )

    if not result.success:
        raise RuntimeError(result.message)

    m, c, k, v0 = result.x

    # Approximate covariance of fitted initial velocity.
    dof = max(len(y_fit) - len(result.x), 1)
    residual_variance = 2.0 * result.cost / dof

    try:
        covariance_theta = (
            residual_variance
            * np.linalg.pinv(result.jac.T @ result.jac)
        )
        velocity_variance = covariance_theta[3, 3]
    except np.linalg.LinAlgError:
        velocity_variance = 1.0

    velocity_variance = float(
        np.clip(velocity_variance, 1e-6, 25.0)
    )

    return np.array([m, c, k]), v0, velocity_variance


def run_trajectory(y, force):
    n = min(N_START, len(y))

    params, v0, velocity_variance = fit_parameters(y, force)

    m, c, k = params
    Ad, Bd, Q, R = build_model(m, c, k)

    # Reconstruct state at the end of the clean estimation period.
    state = np.array([y[0], v0])

    P = np.diag([
        R,
        velocity_variance
    ])

    for j in range(n - 1):
        state = Ad @ state + Bd[:, 0] * force[j]
        P = Ad @ P @ Ad.T + Q

    # Start filtering at the first sample after the estimation window.
    nis = np.full(len(y), np.nan)
    I = np.eye(2)
    C = np.array([[1.0, 0.0]])

    for j in range(n, len(y)):
        state_pred = Ad @ state + Bd[:, 0] * force[j - 1]
        P_pred = Ad @ P @ Ad.T + Q

        innovation = y[j] - (C @ state_pred)[0]
        S = (C @ P_pred @ C.T)[0, 0] + R

        nis[j] = innovation**2 / max(S, 1e-15)

        gain = P_pred @ C.T / S

        state = state_pred + gain[:, 0] * innovation

        I_KC = I - gain @ C
        P = I_KC @ P_pred @ I_KC.T + gain @ gain.T * R

    return nis, params


def calculate_dataset(dataset):
    y = dataset["position_measured"]
    force = dataset["force_measured"]

    all_nis = np.full(y.shape, np.nan)
    all_params = []

    for i in range(len(y)):
        all_nis[i], params = run_trajectory(y[i], force[i])
        all_params.append(params)

    return all_nis, np.asarray(all_params)


def alarm_events(mask):
    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return []

    splits = np.where(np.diff(indices) > 1)[0] + 1
    groups = np.split(indices, splits)
    return [
        (int(g[0]), int(g[-1]) + 1)
        for g in groups
        if len(g) >= MIN_ALARM_SAMPLES
    ]


def evaluate(dataset, threshold):
    nis, params = calculate_dataset(dataset)

    labels = dataset["attack_label"].astype(bool)

    valid = np.zeros_like(labels, dtype=bool)
    valid[:, N_START:] = True

    alarms = (nis > threshold) & valid

    attack = labels & valid
    normal = (~labels) & valid

    tpr = np.sum(alarms & attack) / max(np.sum(attack), 1)
    fpr = np.sum(alarms & normal) / max(np.sum(normal), 1)

    detected = 0
    total_attacks = 0
    delays = []
    false_events = 0

    for i in range(len(labels)):
        events = alarm_events(alarms[i])
        attack_indices = np.flatnonzero(attack[i])

        if len(attack_indices) == 0:
            false_events += len(events)
            continue

        total_attacks += 1
        a_start = int(attack_indices[0])
        a_end = int(attack_indices[-1]) + 1

        detected_this = False

        for start, end in events:
            overlaps = start < a_end and end > a_start

            if overlaps:
                if not detected_this:
                    detected += 1
                    delays.append(
                        max(0, start - a_start) * TS
                    )
                    detected_this = True
            else:
                false_events += 1

    event_rate = detected / max(total_attacks, 1)

    normal_hours = np.sum(normal) * TS / 3600
    false_per_hour = (
        false_events / normal_hours
        if normal_hours > 0 else np.nan
    )

    return {
        "tpr": tpr,
        "fpr": fpr,
        "event_rate": event_rate,
        "delay": np.mean(delays) if delays else np.nan,
        "false_events": false_events,
        "false_per_hour": false_per_hour,
        "params": params
    }


def main():
    print("=" * 65)
    print("ADAPTIVE KALMAN — CLEAN-STATE INITIALIZATION")
    print("=" * 65)

    calibration = np.load(DATA_DIR / "calibration.npz")

    print("\nCalibrating threshold on clean trajectories...")

    calibration_nis, calibration_params = calculate_dataset(calibration)

    values = calibration_nis[:, N_START:]
    values = values[np.isfinite(values)]

    threshold = np.quantile(values, THRESHOLD_QUANTILE)

    print(f"Threshold: {threshold:.6f}")
    print(f"Calibration FPR: {np.mean(values > threshold)*100:.3f}%")

    print("\nMedian calibration parameters:")
    for j, name in enumerate(["m", "c", "k"]):
        print(f"{name}: {np.median(calibration_params[:, j]):.5f}")

    files = [
        "test_known.npz",
        "test_unseen_attack.npz",
        "test_unseen_conditions.npz"
    ]

    for filename in files:
        dataset = np.load(DATA_DIR / filename)
        result = evaluate(dataset, threshold)

        print("\n" + "=" * 65)
        print(filename)

        print(f"TPR: {result['tpr']*100:.2f}%")
        print(f"FPR: {result['fpr']*100:.2f}%")
        print(f"Event detection: {result['event_rate']*100:.2f}%")
        print(f"Mean delay: {result['delay']:.4f} s")
        print(f"False alarm events: {result['false_events']}")
        print(f"False alarms/hour: {result['false_per_hour']:.2f}")

        p = result["params"]
        print("Median estimated parameters:")
        print(f"m={np.median(p[:, 0]):.4f}")
        print(f"c={np.median(p[:, 1]):.4f}")
        print(f"k={np.median(p[:, 2]):.4f}")


if __name__ == "__main__":
    main()