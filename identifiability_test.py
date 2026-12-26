import numpy as np
from scipy.integrate import solve_ivp

# Physical parameters
m = 1.0
c = 0.5
k = 2.0

# Simulation settings
Ts = 0.01
t = np.arange(0, 10, Ts)

# Known actuator input
def u(time):
    return 0.5 * np.sin(2 * np.pi * 0.3 * time)

# Original physical system
def system(time, state):
    x, v = state
    acceleration = (u(time) - c*v - k*x) / m
    return [v, acceleration]

solution = solve_ivp(
    system,
    [t[0], t[-1]],
    [0.0, 0.0],
    t_eval=t,
    rtol=1e-9,
    atol=1e-11
)

x_true = solution.y[0]

# A smooth sensor attack
attack = 0.1 * np.exp(-((t - 5.0) / 1.2)**2)

# Scenario A: Sensor attack
y_attack = x_true + attack

# Scenario B: Physical disturbance
attack_velocity = np.gradient(attack, Ts)
attack_acceleration = np.gradient(attack_velocity, Ts)

disturbance = (
    m * attack_acceleration
    + c * attack_velocity
    + k * attack
)

x_disturbed = x_true + attack
y_disturbed = x_disturbed

# Compare the two observed signals
difference = np.max(np.abs(y_attack - y_disturbed))

print("Maximum measurement difference:", difference)
print("Equivalent disturbance peak:", np.max(np.abs(disturbance)))
print("Signals numerically identical:",
      np.allclose(y_attack, y_disturbed))

# Force measurements in both scenarios
force_attack = np.array([u(time) for time in t])

force_disturbed = force_attack + disturbance

force_difference = np.max(
    np.abs(force_attack - force_disturbed)
)

print("Maximum force measurement difference:",
      force_difference)

print("Force signals distinguish the scenarios:",
      not np.allclose(force_attack, force_disturbed))

# Independent-noise robustness experiment
rng = np.random.default_rng(42)

noise_levels = [0.001, 0.005, 0.01, 0.02, 0.05]
num_trials = 500

print("\nIndependent-noise robustness test:")

for sigma in noise_levels:
    false_alarms = 0
    detections = 0
    total_clean = 0
    total_attack = 0

    threshold = 3 * sigma

    for _ in range(num_trials):
        clean_noise = rng.normal(0, sigma, len(t))
        attack_noise = rng.normal(0, sigma, len(t))

        clean_residual = force_attack + clean_noise - force_attack
        attack_residual = force_disturbed + attack_noise - force_attack

        false_alarms += np.sum(
            np.abs(clean_residual) > threshold
        )

        detections += np.sum(
            np.abs(attack_residual) > threshold
        )

        total_clean += len(t)
        total_attack += len(t)

    fpr = false_alarms / total_clean * 100
    tpr = detections / total_attack * 100

    print(
        f"Noise SD: {sigma:.3f} | "
        f"FPR: {fpr:.2f}% | "
        f"Detection Rate: {tpr:.2f}%"
    )

    # Combined force-position consistency test

def predict_position(force_signal):
    def dynamics(time, state):
        position, velocity = state
        force = np.interp(time, t, force_signal)

        acceleration = (
            force - c * velocity - k * position
        ) / m

        return [velocity, acceleration]

    result = solve_ivp(
        dynamics,
        [t[0], t[-1]],
        [0.0, 0.0],
        t_eval=t,
        rtol=1e-9,
        atol=1e-11
    )

    return result.y[0]


# Predicted motion from measured force
x_pred_attack = predict_position(force_attack)
x_pred_disturbance = predict_position(force_disturbed)

# Position measurement residuals
residual_attack = y_attack - x_pred_attack
residual_disturbance = y_disturbed - x_pred_disturbance

print("\nCombined sensor consistency test:")
print(
    "Attack scenario residual RMS:",
    np.sqrt(np.mean(residual_attack**2))
)
print(
    "Disturbance scenario residual RMS:",
    np.sqrt(np.mean(residual_disturbance**2))
)