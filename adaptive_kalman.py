import numpy as np
from pathlib import Path
from scipy.linalg import expm
from scipy.optimize import least_squares

# =====================================================
# Experiment settings
# =====================================================

TS = 0.01

ESTIMATION_SECONDS = 8.0
ESTIMATION_SAMPLES = int(ESTIMATION_SECONDS / TS)

MIN_ALARM_DURATION = 0.10
MIN_ALARM_SAMPLES = int(MIN_ALARM_DURATION / TS)

POSITION_NOISE_SD = 0.002
FORCE_NOISE_SD = 0.01

THRESHOLD_QUANTILE = 0.995

DATA_DIR = Path("data/experiments")

# Parameter estimation bounds.
# These are declared search bounds, not assumed true values.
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

def simulate_position(params, force, initial_position, initial_velocity):

    m, c, k = params

    A_d, B_d, _, _, _ = build_discrete_model(m, c, k)

    n = len(force)

    state = np.array([
        initial_position,
        initial_velocity
    ])

    predicted_position = np.zeros(n + 1)
    predicted_position[0] = initial_position

    for j in range(n):

        state = (
            A_d @ state
            + B_d[:, 0] * force[j]
        )

        predicted_position[j + 1] = state[0]

    return predicted_position


def estimate_parameters(y, force):

    # Use only pre-attack observations.
    n = min(ESTIMATION_SAMPLES, len(y))

    if n < 100:
        raise ValueError("Insufficient pre-attack samples.")

    y_fit = y[:n]
    force_fit = force[:n - 1]

    initial_position = y_fit[0]

    def objective(theta):

        m, c, k, initial_velocity = theta

        predicted = simulate_position(
            [m, c, k],
            force_fit,
            initial_position,
            initial_velocity
        )

        residual = predicted - y_fit

        return residual / POSITION_NOISE_SD

    initial_theta = np.array([
        *INITIAL_GUESS,
        0.0
    ])

    lower_bounds = np.array([
        *PARAMETER_LOWER,
        -5.0
    ])

    upper_bounds = np.array([
        *PARAMETER_UPPER,
        5.0
    ])

    result = least_squares(
        objective,
        initial_theta,
        bounds=(lower_bounds, upper_bounds),
        x_scale="jac",
        max_nfev=500
    )

    if not result.success:
        raise RuntimeError(
            f"Parameter estimation failed: {result.message}"
        )

    m, c, k, initial_velocity = result.x

    return (
        np.array([m, c, k]),
        initial_velocity,
        result.cost
    )


# =====================================================
# Adaptive Kalman Filter
# =====================================================

def calculate_nis(dataset):

    y = dataset["position_measured"]
    force = dataset["force_measured"]

    n_trajectories, n_samples = y.shape

    nis = np.full(
        (n_trajectories, n_samples),
        np.nan
    )

    estimated_parameters = np.zeros(
        (n_trajectories, 3)
    )

    estimation_costs = np.zeros(n_trajectories)

    identity = np.eye(2)

    for i in range(n_trajectories):

        # Estimate parameters from the first 8 seconds.
        params, initial_velocity, cost = estimate_parameters(
            y[i],
            force[i]
        )
        estimated_parameters[i] = params
        estimation_costs[i] = cost

        m, c, k = params

        A_d, B_d, C_matrix, Q, R = build_discrete_model(
            m, c, k
        )

        state = np.array([
            y[i, 0],
            initial_velocity
        ])

        P = np.diag([
            POSITION_NOISE_SD**2,
            1.0
        ])

        for j in range(1, n_samples):

            # Predict using measured total applied force.
            state_pred = (
                A_d @ state
                + B_d[:, 0] * force[i, j - 1]
            )

            P_pred = (
                A_d @ P @ A_d.T + Q
            )

            innovation = (
                y[i, j]
                - (C_matrix @ state_pred)[0]
            )

            S = (
                C_matrix @ P_pred @ C_matrix.T
            )[0, 0] + R

            nis[i, j] = innovation**2 / S

            gain = (
                P_pred @ C_matrix.T
            ) / S

            state = (
                state_pred
                + gain[:, 0] * innovation
            )

            I_KC = identity - gain @ C_matrix

            P = (
                I_KC @ P_pred @ I_KC.T
                + gain @ gain.T * R
            )

    return nis, estimated_parameters, estimation_costs


# =====================================================
# Alarm event detection
# =====================================================

def find_alarm_events(alarm_mask):

    indices = np.flatnonzero(alarm_mask)

    if len(indices) == 0:
        return []

    split_points = (
        np.where(np.diff(indices) > 1)[0] + 1
    )

    groups = np.split(indices, split_points)

    return [
        (int(group[0]), int(group[-1]) + 1)
        for group in groups
        if len(group) >= MIN_ALARM_SAMPLES
    ]


# =====================================================
# Evaluation
# =====================================================

def evaluate_dataset(dataset, threshold):

    nis, parameters, costs = calculate_nis(dataset)

    labels = dataset["attack_label"]

    valid = np.zeros_like(labels, dtype=bool)
    valid[:, ESTIMATION_SAMPLES:] = True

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
            attack_samples[i]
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
        np.mean(delays)
        if delays else float("nan")
    )

    normal_hours = (
        np.sum(normal_samples) * TS / 3600
    )

    false_alarms_per_hour = (
        false_alarm_events / normal_hours
        if normal_hours > 0 else float("nan")
    )
    return {
        "tpr": tpr,
        "fpr": fpr,
        "event_rate": event_rate,
        "delay": mean_delay,
        "false_alarm_events": false_alarm_events,
        "false_alarms_per_hour": false_alarms_per_hour,
        "parameters": parameters,
        "costs": costs
    }


# =====================================================
# Main
# =====================================================

def main():

    print("=" * 55)
    print("ADAPTIVE-PARAMETER KALMAN FILTER")
    print("=" * 55)

    calibration = np.load(
        DATA_DIR / "calibration.npz"
    )

    print("\nEstimating parameters on clean calibration data...")

    calibration_nis, calibration_params, calibration_costs = (
        calculate_nis(calibration)
    )

    calibration_values = calibration_nis[
        :, ESTIMATION_SAMPLES:
    ]

    calibration_values = calibration_values[
        np.isfinite(calibration_values)
    ]

    threshold = np.quantile(
        calibration_values,
        THRESHOLD_QUANTILE
    )

    calibration_fpr = np.mean(
        calibration_values > threshold
    )

    print(f"\nThreshold: {threshold:.6f}")
    print(f"Calibration FPR: {calibration_fpr * 100:.2f}%")

    print("\nCalibration parameter estimates:")
    print(
        f"m: {np.median(calibration_params[:, 0]):.4f}"
    )
    print(
        f"c: {np.median(calibration_params[:, 1]):.4f}"
    )
    print(
        f"k: {np.median(calibration_params[:, 2]):.4f}"
    )

    print(
        f"Median fitting cost: {np.median(calibration_costs):.4f}"
    )

    test_files = [
        "test_known.npz",
        "test_unseen_attack.npz",
        "test_unseen_conditions.npz"
    ]

    for filename in test_files:

        dataset = np.load(DATA_DIR / filename)

        results = evaluate_dataset(
            dataset,
            threshold
        )

        params = results["parameters"]

        print("\n" + "=" * 55)
        print(filename.replace(".npz", ""))

        print("\nEstimated parameters:")
        print(
            f"m: median={np.median(params[:, 0]):.4f}, "
            f"range=[{np.min(params[:, 0]):.4f}, "
            f"{np.max(params[:, 0]):.4f}]"
        )

        print(
            f"c: median={np.median(params[:, 1]):.4f}, "
            f"range=[{np.min(params[:, 1]):.4f}, "
            f"{np.max(params[:, 1]):.4f}]"
        )

        print(
            f"k: median={np.median(params[:, 2]):.4f}, "
            f"range=[{np.min(params[:, 2]):.4f}, "
            f"{np.max(params[:, 2]):.4f}]"
        )

        print("\nDetection performance:")
        print(f"TPR: {results['tpr'] * 100:.2f}%")
        print(f"FPR: {results['fpr'] * 100:.2f}%")
        print(
            f"Event detection: "
            f"{results['event_rate'] * 100:.2f}%"
        )
        print(
            f"Mean detection delay: "
            f"{results['delay']:.4f} seconds"
        )
        print(
            f"False alarm events: "
            f"{results['false_alarm_events']}"
        )
        print(
            f"False alarms/hour: "
            f"{results['false_alarms_per_hour']:.4f}"
        )


if __name__ == "__main__":
    main()