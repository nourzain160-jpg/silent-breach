from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "random_forest.joblib"
DATA = ROOT / "data" / "experiments"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

metrics = [
    ["Dataset", "Accuracy", "Precision", "Recall", "F1"],
    ["Validation", 0.7608, 0.8505, 0.5926, 0.6985],
    ["Unseen Attack", 0.5279, 0.4785, 0.1083, 0.1767],
    ["Unseen Conditions", 0.6675, 0.7321, 0.4556, 0.5616],
]

with open(OUT / "ml_metrics.csv", "w", newline="") as f:
    csv.writer(f).writerows(metrics)

summary = """
SILENT BREACH - MACHINE LEARNING RESULTS

Model: Random Forest
Training samples: 5082
Validation samples: 924
Model file: models/random_forest.joblib

VALIDATION:
Accuracy: 76.08%
Precision: 85.05%
Recall: 59.26%
F1-score: 69.85%
Confusion Matrix:
[[447, 45],
 [176, 256]]

UNSEEN ATTACK:
Accuracy: 52.79%
Precision: 47.85%
Recall: 10.83%
F1-score: 17.67%
Confusion Matrix:
[[735, 85],
 [642, 78]]

UNSEEN CONDITIONS:
Accuracy: 66.75%
Precision: 73.21%
Recall: 45.56%
F1-score: 56.16%
Confusion Matrix:
[[700, 120],
 [392, 328]]

IMPORTANT LIMITATIONS:
- Experiments use simulation-generated data.
- Generalization to unseen attacks is limited.
- The model is experimental and not deployment-ready.
- Real-world validation has not been completed.
"""

(OUT / "ml_results_summary.txt").write_text(summary.strip(), encoding="utf-8")

print("\nPROJECT FILE CHECK")
print("-" * 40)
print("Random Forest model:", "FOUND" if MODEL.exists() else "MISSING")

for name in [
    "calibration.npz",
    "test_known.npz",
    "test_unseen_attack.npz",
    "test_unseen_conditions.npz",
]:
    p = DATA / name
    print(f"{name}: {'FOUND' if p.exists() else 'MISSING'}")

print("\nGENERATED FILES")
print(OUT / "ml_metrics.csv")
print(OUT / "ml_results_summary.txt")
print("\nFinal results documentation completed.")