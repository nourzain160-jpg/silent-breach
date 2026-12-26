"""One-command pipeline: train PIML, evaluate attacks, and save outputs."""
import json
from train_piml import train_model
from test_piml_attacks import load_piml, run_attack_evaluation

def main():
    print("=== 1. Training PIML predictor ===")
    train_model()
    print("\n=== 2. Multi-seed attack evaluation ===")
    model, threshold = load_piml()
    results = run_attack_evaluation(model, threshold)
    with open("attack_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: piml_model.pth, piml_results.json, attack_results.json")
    print("Evaluation completed. Interpret results; do not assume PIML outperforms KF.")

if __name__ == "__main__":
    main()
