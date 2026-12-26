import numpy as np
from scipy.linalg import expm
from pathlib import Path

# ==========================================
# Experiment configuration
# ==========================================

TS = 0.01
DURATION = 20.0

NOMINAL = {
    "m": 1.0,
    "c": 0.5,
    "k": 2.0
}

HELD_OUT = {
    "m": 1.15,
    "c": 0.6,
    "k": 2.3
}

POSITION_NOISE = 0.002
FORCE_NOISE = 0.01

ATTACK_START = 8.0
ATTACK_END = 16.0

OUTPUT_DIR = Path("data/experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# State-space discretization
# ==========================================

def get_discrete_model(params):

    m = params["m"]
    c = params["c"]
    k = params["k"]

    A = np.array([
        [0, 1],
        [-k / m, -c / m]
    ], dtype=float)

    B = np.array([
        [0],
        [1 / m]
    ], dtype=float)

    C = np.array([[1, 0]], dtype=float)

    augmented = np.zeros((3, 3))
    augmented[:2, :2] = A
    augmented[:2, 2:3] = B

    discrete = expm(augmented * TS)

    Ad = discrete[:2, :2]
    Bd = discrete[:2, 2:3]

    return Ad, Bd, C


# ==========================================
# Generate one trajectory
# ==========================================

def generate_trajectory(
    seed,
    attack_type=None,
    params=None,
    disturbance_bound=0.15
):

    rng = np.random.default_rng(seed)

    if params is None:
        params = NOMINAL

    t = np.arange(
        0,
        DURATION + TS / 2,
        TS
    )

    N = len(t)

    Ad, Bd, C = get_discrete_model(params)

    # Known actuator command
    phase1, phase2 = rng.uniform(0, 2 * np.pi, 2)

    u = (
        0.5 * np.sin(2 * np.pi * 0.3 * t + phase1)
        + 0.2 * np.sin(2 * np.pi * 0.7 * t + phase2)
    )

    # Slowly varying external disturbance
    knot_times = np.arange(0, DURATION + 1, 1.0)

    knot_values = rng.uniform(
        -disturbance_bound,
        disturbance_bound,
        len(knot_times)
    )

    d = np.interp(t, knot_times, knot_values)

    # Actual force applied to the system
    force_true = u + d

    # Simulate physical motion
    states = np.zeros((N, 2))

    for i in range(N - 1):
        states[i + 1] = (
            Ad @ states[i]
            + Bd[:, 0] * force_true[i]
        )

    x_true = states[:, 0]
    velocity_true = states[:, 1]

    # Sensor noise
    position_noise = rng.normal(
        0, POSITION_NOISE, N
    )

    force_noise = rng.normal(
        0, FORCE_NOISE, N
    )

    force_measured = force_true + force_noise

    # Sensor attack
    attack_signal = np.zeros(N)
    attack_label = np.zeros(N, dtype=int)

    if attack_type is not None:

        mask = (
            (t >= ATTACK_START)
            & (t <= ATTACK_END)
        )

        attack_label[mask] = 1

        if attack_type == "bias":

            attack_signal[mask] = 0.05

        elif attack_type == "drift":

            attack_signal[mask] = (
                0.01 * (t[mask] - ATTACK_START)
            )

        elif attack_type == "random":

            attack_signal[mask] = rng.normal(
                0, 0.04, np.sum(mask)
            )

        elif attack_type == "replay":

            delay = int(1.0 / TS)
            indices = np.maximum(
                np.arange(N) - delay, 0
            )

            attack_signal[mask] = (
                x_true[indices[mask]] - x_true[mask]
            )

        elif attack_type == "sinusoidal":

            attack_signal[mask] = (
                0.05 * np.sin(
                    2 * np.pi * 0.5 * (t[mask] - ATTACK_START)
                )
            )

        else:
            raise ValueError(
                f"Unknown attack type: {attack_type}"
            )

    # Observed position
    y = x_true + attack_signal + position_noise

    return {"time": t,
        "x_true": x_true,
        "velocity_true": velocity_true,
        "u": u,
        "disturbance": d,
        "force_true": force_true,
        "force_measured": force_measured,
        "position_measured": y,
        "position_noise": position_noise,
        "force_noise": force_noise,
        "attack_signal": attack_signal,
        "attack_label": attack_label,
        "attack_type": attack_type or "clean",
        "seed": seed,
        "m": params["m"],
        "c": params["c"],
        "k": params["k"]
    }


# ==========================================
# Generate and save independent datasets
# ==========================================

def save_split(name, trajectories):

    data = {}

    for key in trajectories[0]:

        values = [item[key] for item in trajectories]

        if isinstance(values[0], np.ndarray):
            data[key] = np.stack(values)
        else:
            data[key] = np.array(values)

    path = OUTPUT_DIR / f"{name}.npz"

    np.savez_compressed(path, **data)

    print(
        f"{name}: {len(trajectories)} trajectories "
        f"-> {path}"
    )


def main():

    # 1. Clean calibration data
    calibration = [
        generate_trajectory(
            seed=1000 + i
        )
        for i in range(30)
    ]

    save_split("calibration", calibration)

    # 2. Known attacks, nominal conditions
    known_attacks = []

    attack_types = [
        "bias",
        "drift",
        "random",
        "replay"
    ]

    seed = 2000

    for attack in attack_types:
        for _ in range(12):

            known_attacks.append(
                generate_trajectory(
                    seed=seed,
                    attack_type=attack
                )
            )

            seed += 1

    save_split("test_known", known_attacks)

    # 3. Unseen attack type, nominal conditions
    unseen_attacks = [
        generate_trajectory(
            seed=3000 + i,
            attack_type="sinusoidal"
        )
        for i in range(20)
    ]

    save_split("test_unseen_attack", unseen_attacks)

    # 4. Held-out physical conditions
    unseen_conditions = []

    seed = 4000

    for attack in attack_types:
        for _ in range(5):

            unseen_conditions.append(
                generate_trajectory(
                    seed=seed,
                    attack_type=attack,
                    params=HELD_OUT,
                    disturbance_bound=0.25
                )
            )

            seed += 1

    save_split(
        "test_unseen_conditions",
        unseen_conditions
    )

    print("\nDataset generation completed.")


if __name__ == "__main__":
    main()