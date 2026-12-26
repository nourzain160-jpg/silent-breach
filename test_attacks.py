import matplotlib.pyplot as plt

from simulator import simulate_system
from attacks import apply_attack


# Generate normal sensor measurements
data = simulate_system()

time = data["time"]
normal_measurement = data["measurement"]

# Select the attack to test
attack_type = "bias"

attacked_measurement, attack_labels = apply_attack(
    measurement = normal_measurement,
    time = time,
    attack_type = attack_type,
    start_time = 10.0,
    end_time = 15.0,
    magnitude = 0.25,
)

# Plot normal and attacked sensor data
plt.figure(figsize = (12, 5))

plt.plot(
    time,
    normal_measurement,
    label = "Normal Sensor Measurement",
    alpha = 0.8,
)

plt.plot(
    time,
    attacked_measurement,
    label = "Attacked Sensor Measurement",
    alpha = 0.8,
)

plt.plot(
    time,
    data["state"][:, 0],
    label = "True Position",
    linestyle = "--",
)

plt.axvspan(
    10.0,
    15.0,
    alpha = 0.15,
    label = "Attack Interval",
)

plt.xlabel("Time (s)")
plt.ylabel("Position (m)")
plt.title(f"Sensor FDI Attack Simulation: {attack_type}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("Total samples:", len(time))
print("Attack samples:", int(attack_labels.sum()))
print("Attack duration: 10 to 15 seconds")
print("Attack type:", attack_type)