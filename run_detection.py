import numpy as np
import matplotlib.pyplot as plt

from simulator import simulate_system
from attacks import apply_attack
from baseline_kf import run_kalman_filter
from detection import detect_attacks


# 1. Generate sensor data
data = simulate_system()
time = data["time"]
normal_measurement = data["measurement"]

# 2. Inject an attack
attacked_measurement, true_labels = apply_attack(
    measurement=normal_measurement,
    time=time,
    attack_type="bias",
    start_time=10.0,
    end_time=15.0,
    magnitude=0.25,
)

# 3. Run the Kalman Filter
kf_result = run_kalman_filter(
    data,
    attacked_measurement,
)

# 4. Detect suspicious measurements
alarms, score = detect_attacks(
    kf_result["innovation"],
    kf_result["innovation_std"],
    threshold=3.5,
)

# 5. Calculate detection metrics
tp = np.sum((alarms == 1) & (true_labels == 1))
fp = np.sum((alarms == 1) & (true_labels == 0))
fn = np.sum((alarms == 0) & (true_labels == 1))
tn = np.sum((alarms == 0) & (true_labels == 0))

detection_rate = tp / (tp + fn) if tp + fn else 0.0
false_alarm_rate = fp / (fp + tn) if fp + tn else 0.0

print("\n--- Detection Results ---")
print(f"True Positives:  {tp}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Negatives:  {tn}")
print(f"Detection Rate:  {detection_rate:.2%}")
print(f"False Alarm Rate: {false_alarm_rate:.2%}")

# 6. Plot measurements and alarms
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

axes[0].plot(
    time, normal_measurement,
    label="Normal Measurement", alpha=0.7
)
axes[0].plot(
    time, attacked_measurement,
    label="Attacked Measurement", alpha=0.7
)
axes[0].plot(
    time, data["state"][:, 0],
    "--", label="True Position"
)
axes[0].axvspan(
    10, 15, alpha=0.15, label="Actual Attack"
)
axes[0].set_ylabel("Position (m)")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(time, score, label="Normalized Innovation")
axes[1].axhline(
    3.5, linestyle="--", label="Detection Threshold"
)
axes[1].set_ylabel("Detection Score")
axes[1].legend()
axes[1].grid(True)

axes[2].step(
    time, true_labels,
    where="post", label="Actual Attack", linewidth=2
)
axes[2].step(
    time, alarms,
    where="post", label="Detector Alarm", alpha=0.8
)
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("State (0/1)")
axes[2].set_yticks([0, 1])
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.show()