from pathlib import Path

root = Path(__file__).resolve().parent
out = root / "results"

report = """
SILENT BREACH
FINAL EXPERIMENTAL RESULTS

1. RANDOM FOREST MACHINE LEARNING

Validation:
Accuracy: 76.08%
Precision: 85.05%
Recall: 59.26%
F1-score: 69.85%

Unseen Attack:
Accuracy: 52.79%
Precision: 47.85%
Recall: 10.83%
F1-score: 17.67%

Unseen Conditions:
Accuracy: 66.75%
Precision: 73.21%
Recall: 45.56%
F1-score: 56.16%


2. PIML VS KALMAN FILTER

Attack       PIML Detection    Kalman Detection
Bias         10.45%            49.25%
Drift         1.00%            16.92%
Random       77.11%            84.08%
Replay        2.49%            68.66%


3. PIML CLEAN TEST

MAE: 0.01642
RMSE: 0.02043
False Alarm Rate: 0.444%

Note: These clean-test metrics come from one simulated trajectory.


4. MAIN FINDINGS

- Random Forest achieved 76.08% validation accuracy.
- Random Forest generalization to unseen attacks remains weak.
- Kalman Filter outperformed PIML in detection rate for all
  four attack types in the recorded attack comparison.
- PIML clean-test results are based on one simulated trajectory.
- All current experiments use simulation-generated data.
- Real-world industrial validation has not been completed.


5. FUTURE WORK

- Improve detection of bias, drift, and replay attacks.
- Improve machine-learning generalization.
- Reduce false alarms.
- Evaluate on real industrial control system datasets.
- Explore embedded deployment.
- Develop an integrated monitoring dashboard.
"""

path = out / "FINAL_PROJECT_RESULTS.txt"
path.write_text(report.strip(), encoding="utf-8")

print("FINAL REPORT CREATED")
print(path)
print("\nReport size:", path.stat().st_size, "bytes")