import numpy as np
import matplotlib.pyplot as plt

from simulator import simulate_system
from attacks import apply_attack
from proposed_method import run_proposed_detector


data = simulate_system()
time = data["time"]

attacked_measurement, true_labels = apply_attack(
    measurement = data["measurement"],
    time = time,
    attack_type = "bias",
    start_time = 10.0,
    end_time = 15.0,
    magnitude = 0.25,
)

result = run_proposed_detector(
    data,
    attacked_measurement,
)

alarms = result["alarms"]

tp = np.sum((alarms == 1) & (true_labels == 1))
fp = np.sum((alarms == 1) & (true_labels == 0))
fn = np.sum((alarms == 0) & (true_labels == 1))
tn = np.sum((alarms == 0) & (true_labels == 0))

detection_rate = tp / (tp + fn) if tp + fn else 0.0
false_alarm_rate = fp / (fp + tn) if fp + tn else 0.0

print("Detection rate:", round(detection_rate * 100, 2), "%")
print("False alarm rate:", round(false_alarm_rate * 100, 2), "%")

plt.figure(figsize = (12, 5))

plt.plot(
    time,
    result["innovation_score"],
    label = "Normalized Innovation Score",
)

plt.plot(
    time,
    result["adaptive_threshold"],
    "--",
    label = "Adaptive Threshold",
)

plt.axvspan(10, 15, alpha=0.15, label="Actual Attack")

plt.xlabel("Time (s)")
plt.ylabel("Score")
plt.title("Prototype Adaptive Attack Detector")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 3))

plt.step(time, true_labels, where="post", label="Actual Attack")
plt.step(time, alarms, where="post", label="Detector Alarm")

plt.xlabel("Time (s)")
plt.ylabel("State")
plt.yticks([0, 1])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()