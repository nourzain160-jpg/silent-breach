import numpy as np

from simulator import simulate_system
from attacks import apply_attack
from baseline_kf import run_kalman_filter
from detection import detect_attacks
from proposed_method import run_proposed_detector


def evaluate(alarms, labels):
    tp = np.sum((alarms == 1) & (labels == 1))
    fp = np.sum((alarms == 1) & (labels == 0))
    fn = np.sum((alarms == 0) & (labels == 1))
    tn = np.sum((alarms == 0) & (labels == 0))

    detection_rate = tp / (tp + fn) if tp + fn else 0.0
    false_alarm_rate = fp / (fp + tn) if fp + tn else 0.0

    return detection_rate, false_alarm_rate, tp, fp, fn, tn


# Generate the same dataset for both methods
data = simulate_system()
time = data["time"]

measurement, labels = apply_attack(
    measurement = data["measurement"],
    time = time,
    attack_type = "bias",
    start_time = 10.0,
    end_time = 15.0,
    magnitude = 0.25,
)

# Baseline: fixed threshold
baseline_result = run_kalman_filter(data, measurement)

baseline_alarms, baseline_score = detect_attacks(
    baseline_result["innovation"],
    baseline_result["innovation_std"],
    threshold = 3.5,
)

# Proposed prototype: adaptive threshold
proposed_result = run_proposed_detector(data, measurement)
proposed_alarms = proposed_result["alarms"]

methods = [
    ("Baseline - Fixed Threshold", baseline_alarms),
    ("Prototype - Adaptive Threshold", proposed_alarms),
]

print("\n--- Fair Comparison on the Same Test Data ---")

for name, alarms in methods:
    dr, far, tp, fp, fn, tn = evaluate(alarms, labels)

    print(f"\n{name}")
    print(f"Detection Rate:   {dr * 100:.2f}%")
    print(f"False Alarm Rate: {far * 100:.2f}%")
    print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")

# The proposed prototype currently uses the same KF state estimator.
# Therefore, both methods should have the same state-estimation RMSE.
true_position = data["state"][:, 0]

baseline_rmse = np.sqrt(np.mean(
    (baseline_result["estimated_state"][:, 0] - true_position) ** 2
))

proposed_rmse = np.sqrt(np.mean(
    (proposed_result["estimated_state"][:, 0] - true_position) ** 2
))

print("\n--- State Estimation RMSE ---")
print(f"Baseline RMSE: {baseline_rmse:.6f} m")
print(f"Prototype RMSE: {proposed_rmse:.6f} m")