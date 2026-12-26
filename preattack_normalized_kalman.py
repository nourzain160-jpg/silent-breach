import numpy as np
from pathlib import Path
from scipy.linalg import expm
from scipy.optimize import least_squares

# =====================================================
# Experiment settings
# =====================================================

TS = 0.01

ESTIMATION_SECONDS = 8.0
START_INDEX = int(ESTIMATION_SECONDS / TS)

BURN_IN_SECONDS = 2.0
BURN_IN = int(BURN_IN_SECONDS / TS)

MIN_ALARM_DURATION = 0.10
MIN_ALARM_SAMPLES = int(MIN_ALARM_DURATION / TS)

POSITION_NOISE_SD = 0.002
FORCE_NOISE_SD = 0.01

THRESHOLD_QUANTILE = 0.995
CHI2_DF1_MEDIAN = 0.4549364

DATA_DIR = Path("data/experiments")

PARAMETER_LOWER = np.array([0.5, 0.1, 0.5])
PARAMETER_UPPER = np.array([1.5, 1.5, 4.0])
INITIAL_GUESS = np.array([1.0, 0.5, 2.0])


# =====================================================
# Physical model
# =====================================================

def build_discrete_model(m, c, k):

    A = np.array([
        [0.0, 1.0],
        [-k / m, -c / m]
    ])

    B = np.array([
        [0.0],
        [1.0 / m]
    ])

    C_matrix = np.array([[1.0, 0.0]])

    augmented = np.zeros((3, 3))
    augmented[:2, :2] = A
    augmented[:2, 2:] = B

    discrete = expm(augmented * TS)

    A_d = discrete[:2, :2]
    B_d = discrete[:2, 2:]

    Q = (
        B_d @ B_d.T * FORCE_NOISE_SD**2
        + np.diag([1e-10, 1e-8])
    )

    R = POSITION_NOISE_SD**2

    return A_d, B_d, C_matrix, Q, R


# =====================================================
# Parameter estimation
# =====================================================

def simulate_position(params, force, x0, v0):

    m, c, k = params

    A_d, B_d, _, _, _ = build_discrete_model(m, c, k)

    state = np.array([x0, v0], dtype=float)

    predicted = np.zeros(len(force) + 1)
    predicted[0] = x0

    for j in range(len(force)):
        state = A_d @ state + B_d[:, 0] * force[j]
        predicted[j + 1] = state[0]

    return predicted


def estimate_parameters(y, force):

    n = min(START_INDEX, len(y))

    if n <= BURN_IN + 100:
        raise ValueError("Insufficient pre-attack data.")

    y_fit = y[:n]
    force_fit = force[:n - 1]

    x0 = y_fit[0]

    def objective(theta):

        m, c, k, v0 = theta

        predicted = simulate_position(
            [m, c, k],
            force_fit,
            x0,
            v0
        )

        return (predicted - y_fit) / POSITION_NOISE_SD

    initial = np.array([*INITIAL_GUESS, 0.0])

    lower = np.array([*PARAMETER_LOWER, -5.0])
    upper = np.array([*PARAMETER_UPPER, 5.0])

    result = least_squares(
        objective,
        initial,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=500
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.x[:3], result.x[3], result.cost


# =====================================================
# Kalman NIS
# =====================================================

def calculate_trajectory_nis(y, force, params, v0):

    m, c, k = params

    A_d, B_d, C_matrix, Q, R = build_discrete_model(m, c, k)

    n = len(y)

    nis = np.full(n, np.nan)

    state = np.array([y[0], v0], dtype=float)
    P = np.diag([POSITION_NOISE_SD**2, 1.0])

    identity = np.eye(2)

    for j in range(1, n):

        state_pred = (
            A_d @ state
            + B_d[:, 0] * force[j - 1]
        )

        P_pred = A_d @ P @ A_d.T + Q

        innovation = (
            y[j] - (C_matrix @ state_pred)[0]
        )

        S = (
            C_matrix @ P_pred @ C_matrix.T
        )[0, 0] + R

        nis[j] = innovation**2 / S

        gain = (P_pred @ C_matrix.T) / S

        state = state_pred + gain[:, 0] * innovation

        I_KC = identity - gain @ C_matrix

        P = (
            I_KC @ P_pred @ I_KC.T
            + gain @ gain.T * R
        )

    return nis


def calculate_dataset_scores(dataset):

    y = dataset["position_measured"]
    force = dataset["force_measured"]

    count, n_samples = y.shape

    normalized_nis = np.full(
        (count, n_samples),
        np.nan
    )

    scales = np.zeros(count)
    parameters = np.zeros((count, 3))
    costs = np.zeros(count)

    for i in range(count):

        params, v0, cost = estimate_parameters(
            y[i],
            force[i]
        )

        parameters[i] = params
        costs[i] = cost

        raw_nis = calculate_trajectory_nis(
            y[i],
            force[i],
            params,
            v0
        )

        # Estimate the normal innovation scale using
        # only the pre-attack interval [2s, 8s).

        reference = raw_nis[BURN_IN:START_INDEX]
        reference = reference[np.isfinite(reference)]

        if len(reference) == 0:
            raise ValueError("No valid pre-attack NIS samples.")

        scale = np.median(reference) / CHI2_DF1_MEDIAN

        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid innovation scale.")

        scales[i] = scale

        # Freeze the scale after the attack-start time.
        normalized_nis[i] = raw_nis / scale

    return normalized_nis, scales, parameters, costs


# =====================================================
# Alarm events
# =====================================================

def find_alarm_events(mask):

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


# =====================================================
# Threshold calibration
# =====================================================

def calibrate_threshold(calibration):

    scores, scales, params, costs = calculate_dataset_scores(
        calibration
    )

    # Split by trajectory, not by individual time samples.
    rng = np.random.default_rng(42)

    indices = rng.permutation(len(scores))

    split = int(0.67 * len(indices))

    fit_indices = indices[:split]
    validation_indices = indices[split:]

    fit_values = scores[fit_indices, START_INDEX:]
    fit_values = fit_values[np.isfinite(fit_values)]

    threshold = np.quantile(
        fit_values,
        THRESHOLD_QUANTILE
    )

    validation_values = scores[
        validation_indices, START_INDEX:
    ]

    validation_values = validation_values[
        np.isfinite(validation_values)
    ]

    validation_fpr = np.mean(
        validation_values > threshold
    )

    print("\nCalibration:")
    print(f"Threshold: {threshold:.6f}")
    print(f"Threshold-fit trajectories: {len(fit_indices)}")
    print(f"Independent validation trajectories: {len(validation_indices)}")
    print(f"Independent clean validation FPR: {validation_fpr * 100:.3f}%")

    return threshold


# =====================================================
# Evaluation
# =====================================================

def evaluate_dataset(dataset, threshold):

    scores, scales, parameters, costs = calculate_dataset_scores(
        dataset
    )

    labels = dataset["attack_label"]

    valid = np.zeros_like(labels, dtype=bool)
    valid[:, START_INDEX:] = True

    alarms = (scores > threshold) & valid

    attack = (labels == 1) & valid
    normal = (labels == 0) & valid

    tpr = (
        np.sum(alarms & attack) / np.sum(attack)
        if np.sum(attack) else np.nan
    )

    fpr = (
        np.sum(alarms & normal) / np.sum(normal)
        if np.sum(normal) else np.nan
    )

    total_events = 0
    detected_events = 0
    delays = []
    false_events = 0

    for i in range(len(labels)):

        attack_indices = np.flatnonzero(attack[i])
        events = find_alarm_events(alarms[i])

        if len(attack_indices) == 0:
            false_events += len(events)
            continue

        total_events += 1

        attack_start = int(attack_indices[0])
        attack_end = int(attack_indices[-1]) + 1

        detected = False

        for start, end in events:

            overlaps_attack = (
                start < attack_end and end > attack_start
            )

            if overlaps_attack:

                if not detected:
                    detected_events += 1

                    detection_index = max(start, attack_start)

                    delays.append(
                        (detection_index - attack_start) * TS
                    )

                    detected = True

            else:
                false_events += 1

    event_rate = (
        detected_events / total_events
        if total_events else np.nan
    )

    mean_delay = (
        np.mean(delays) if delays else np.nan
    )

    normal_hours = np.sum(normal) * TS / 3600

    false_per_hour = (
        false_events / normal_hours
        if normal_hours > 0 else np.nan
    )

    return {
        "tpr": tpr,
        "fpr": fpr,
        "event_rate": event_rate,
        "delay": mean_delay,
        "false_events": false_events,
        "false_per_hour": false_per_hour,
        "normal_minutes": normal_hours * 60,
        "scales": scales,
        "parameters": parameters,
        "costs": costs
    }


# =====================================================
# Main
# =====================================================

def main():

    print("=" * 65)
    print("PRE-ATTACK NORMALIZED ADAPTIVE KALMAN DETECTOR")
    print("=" * 65)

    calibration = np.load(DATA_DIR / "calibration.npz")

    threshold = calibrate_threshold(calibration)

    test_files = [
        "test_known.npz",
        "test_unseen_attack.npz",
        "test_unseen_conditions.npz"
    ]

    for filename in test_files:

        dataset = np.load(DATA_DIR / filename)

        result = evaluate_dataset(dataset, threshold)

        params = result["parameters"]

        print("\n" + "=" * 65)
        print(filename)

        print("\nPerformance:")
        print(f"TPR: {result['tpr'] * 100:.2f}%")
        print(f"FPR: {result['fpr'] * 100:.2f}%")
        print(f"Event detection: {result['event_rate'] * 100:.2f}%")
        print(f"Mean detection delay: {result['delay']:.4f} s")
        print(f"False alarm events: {result['false_events']}")
        print(f"False alarms/hour: {result['false_per_hour']:.2f}")
        print(f"Normal exposure: {result['normal_minutes']:.2f} minutes")

        print("\nEstimated physical parameters:")
        print(
            f"m median: {np.median(params[:, 0]):.4f}"
        )
        print(
            f"c median: {np.median(params[:, 1]):.4f}"
        )
        print(
            f"k median: {np.median(params[:, 2]):.4f}"
        )

        print("\nInnovation scale:")
        print(
            f"Median: {np.median(result['scales']):.4f}"
        )
        print(
            f"Range: [{np.min(result['scales']):.4f}, "
            f"{np.max(result['scales']):.4f}]"
        )


if __name__ == "__main__":
    main()