from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "experiments"

TS = 0.01
ATTACK_START = 8.0
BURN_IN = int(ATTACK_START / TS)
WINDOW = 30

FORCE_NOISE_SD = 0.01
R = 0.002 ** 2

FEATURE_NAMES = [
    "rolling_mean",
    "rolling_abs_mean",
    "rolling_rms",
    "rolling_std",
    "rolling_diff_rms",
]


def load_dataset(name):
    """
    Load a dataset from either:
    - an absolute path, or
    - a filename inside data/experiments.
    """
    path = Path(name)

    if not path.is_absolute():
        path = DATA_DIR / path

    if not path.exists():
        raise FileNotFoundError(path)

    return np.load(path)


def simulate_step(x, v, force, m, c, k):
    """One RK4 integration step for the mass-spring-damper model."""

    def f(state, u):
        xx, vv = state

        return np.array([
            vv,
            (u - c * vv - k * xx) / m,
        ])

    state = np.array([x, v], dtype=float)

    a = f(state, force)
    b = f(state + 0.5 * TS * a, force)
    cc = f(state + 0.5 * TS * b, force)
    d = f(state + TS * cc, force)

    return state + (TS / 6.0) * (
        a + 2 * b + 2 * cc + d
    )


def fit_parameters(y, force, time):
    """Fit m, c, k and initial velocity using the pre-attack segment."""

    mask = time <= ATTACK_START

    tt = time[mask]
    yy = y[mask]
    ff = force[mask]

    if len(tt) < 2:
        raise ValueError(
            "Not enough pre-attack samples to fit system parameters."
        )

    def residual(p):
        m, c, k, v0 = p

        x = float(yy[0])
        v = float(v0)

        pred = np.empty_like(yy)
        pred[0] = x

        for j in range(1, len(tt)):
            x, v = simulate_step(
                x,
                v,
                ff[j - 1],
                m,
                c,
                k,
            )

            pred[j] = x

        return pred - yy

    result = least_squares(
        residual,
        x0=[1.0, 0.5, 2.0, 0.0],
        bounds=(
            [0.5, 0.1, 0.5, -5.0],
            [1.5, 1.5, 4.0, 5.0],
        ),
        max_nfev=150,
    )

    if not result.success:
        raise RuntimeError(
            f"Parameter fitting failed: {result.message}"
        )

    return result.x


def build_innovations(y, force, time):
    """
    Estimate standardized Kalman innovations.

    The model parameters are fitted using only the pre-attack segment.
    """

    y = np.asarray(y, dtype=float)
    force = np.asarray(force, dtype=float)
    time = np.asarray(time, dtype=float)

    if not (
        len(y) == len(force) == len(time)
    ):
        raise ValueError(
            "Position, force and time arrays must have equal lengths."
        )

    if len(y) <= BURN_IN:
        raise ValueError(
            "Trajectory is too short to reach the attack start."
        )

    m, c, k, v0 = fit_parameters(
        y,
        force,
        time,
    )

    x = float(y[0])
    v = float(v0)

    for j in range(1, BURN_IN + 1):
        x, v = simulate_step(
            x,
            v,
            force[j - 1],
            m,
            c,
            k,
        )

    A = np.array([
        [
            1.0 - (k / m) * TS**2,
            TS - (c / m) * TS**2,
        ],
        [
            -(k / m) * TS,
            1.0 - (c / m) * TS,
        ],
    ])

    B = np.array([
        [TS**2 / m],
        [TS / m],
    ])

    H = np.array([[1.0, 0.0]])

    Q = B @ B.T * FORCE_NOISE_SD**2
    Q += np.diag([1e-10, 1e-8])

    P = np.diag([R, 0.05])
    state = np.array([x, v], dtype=float)

    z = np.full(len(y), np.nan)

    for j in range(BURN_IN, len(y)):

        if j > BURN_IN:
            state = (
                A @ state
                + B[:, 0] * force[j - 1]
            )

            P = A @ P @ A.T + Q

        innovation = float(
            y[j] - (H @ state)[0]
        )

        S = float(
            (H @ P @ H.T)[0, 0] + R
        )

        z[j] = innovation / np.sqrt(
            max(S, 1e-12)
        )

        gain = (
            P @ H.T
        ) / max(S, 1e-12)

        state = (
            state
            + gain[:, 0] * innovation
        )

        P = (
            np.eye(2) - gain @ H
        ) @ P

    return z


def temporal_features(z):
    """Calculate causal rolling features from the innovation signal."""

    z = np.asarray(z, dtype=float)

    n = len(z)
    features = np.full((n, 5), np.nan)

    valid = np.nan_to_num(
        z,
        nan=0.0,
    )

    kernel = np.ones(WINDOW) / WINDOW

    mean = np.convolve(
        valid,
        kernel,
        mode="full",
    )[:n]

    abs_mean = np.convolve(
        np.abs(valid),
        kernel,
        mode="full",
    )[:n]

    rms = np.sqrt(
        np.convolve(
            valid**2,
            kernel,
            mode="full",
        )[:n]
    )

    mean_sq = np.convolve(
        valid**2,
        kernel,
        mode="full",
    )[:n]

    std = np.sqrt(
        np.maximum(
            mean_sq - mean**2,
            0,
        )
    )

    diff = np.zeros(n)
    diff[1:] = np.diff(valid)

    diff_rms = np.sqrt(
        np.convolve(
            diff**2,
            kernel,
            mode="full",
        )[:n]
    )

    features[:, 0] = mean
    features[:, 1] = abs_mean
    features[:, 2] = rms
    features[:, 3] = std
    features[:, 4] = diff_rms

    invalid_until = min(
        BURN_IN + WINDOW - 1,
        n,
    )

    features[:invalid_until] = np.nan

    return features


def collect_features(dataset):
    """Extract temporal features for every trajectory in a dataset."""

    all_features = []

    for i in range(
        len(dataset["position_measured"])
    ):
        z = build_innovations(
            dataset["position_measured"][i],
            dataset["force_measured"][i],
            dataset["time"][i],
        )

        all_features.append(
            temporal_features(z)
        )

    return all_features