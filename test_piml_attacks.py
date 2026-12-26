"""Compare PIML residual detector with the Kalman innovation baseline."""
import json
import numpy as np
import torch
from config import (
    HISTORY_SIZE, SENSOR_NOISE_STD, CALIBRATION_QUANTILE,
    ATTACK_START, ATTACK_END, ATTACK_MAGNITUDE,
    CONSECUTIVE_SAMPLES, TEST_SEEDS
)
from simulator import simulate_system
from attacks import apply_attack, SUPPORTED_ATTACKS
from baseline_kf import run_kalman_filter
from detection import normalized_scores, threshold_scores
from piml_model import PIMLPredictor, calculate_prediction_residual
from metrics import evaluate_detector

def load_piml(path="piml_model.pth"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = PIMLPredictor(checkpoint["history_size"], checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, float(checkpoint["threshold"])

def run_attack_evaluation(model, piml_threshold, seeds=TEST_SEEDS):
    rows = []
    for seed in seeds:
        clean = simulate_system(seed=seed)
        time, force = clean["time"], clean["force"]
        # Calibrate KF threshold on the initial clean calibration segment.
        kf_clean = run_kalman_filter(clean["measurement"], force, clean["Ad"], clean["Bd"])
        kf_scores_clean = normalized_scores(
            kf_clean["innovation"], kf_clean["innovation_std"]
        )
        calibration_mask = (time >= 21.0) & (time < 25.5)
        kf_threshold = float(np.quantile(
            kf_scores_clean[calibration_mask], CALIBRATION_QUANTILE
        ))

        for attack_type in SUPPORTED_ATTACKS:
            attacked, labels = apply_attack(
                clean["measurement"], time, attack_type=attack_type,
                start_time=ATTACK_START, end_time=ATTACK_END,
                magnitude=ATTACK_MAGNITUDE, seed=seed + 100
            )
            piml_residual = calculate_prediction_residual(
                model, attacked, force, HISTORY_SIZE
            )
            piml_scores = np.nan_to_num(
                np.abs(piml_residual) / SENSOR_NOISE_STD, nan=0.0, posinf=0.0
            )
            piml_alarms = threshold_scores(
                piml_scores, piml_threshold / SENSOR_NOISE_STD, CONSECUTIVE_SAMPLES
            )

            kf = run_kalman_filter(attacked, force, clean["Ad"], clean["Bd"])
            kf_scores = normalized_scores(kf["innovation"], kf["innovation_std"])
            kf_alarms = threshold_scores(kf_scores, kf_threshold, CONSECUTIVE_SAMPLES)

            # Report clean false alarms only before attack begins; recovery is reported separately.
            pre_attack_clean = time < ATTACK_START
            piml_metrics = evaluate_detector(
                piml_alarms, labels, time, clean_reference_mask=pre_attack_clean
            )
            kf_metrics = evaluate_detector(
                kf_alarms, labels, time, clean_reference_mask=pre_attack_clean
            )
            rows.append({
                "seed": int(seed),
                "attack": attack_type,
                "piml": piml_metrics,
                "kalman_filter": kf_metrics,
                "post_attack_recovery_alarm_samples_piml": int(
                    np.sum(piml_alarms[(time >= ATTACK_END)])
                ),
                "post_attack_recovery_alarm_samples_kf": int(
                    np.sum(kf_alarms[(time >= ATTACK_END)])
                )
            })
    return rows

if __name__ == "__main__":
    model, threshold = load_piml()
    results = run_attack_evaluation(model, threshold)
    with open("attack_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    for row in results:
        print(f"Seed {row['seed']} | {row['attack'].upper()}")
        for name in ("piml", "kalman_filter"):
            m = row[name]
            delay = m["mean_detection_delay_seconds"]
            print(
                f"  {name}: sample TPR={m['sample_detection_rate_percent']:.2f}% | "
                f"clean pre-attack FPR={m['clean_sample_false_alarm_rate_percent']:.2f}% | "
                f"event TPR={m['attack_event_detection_rate_percent']:.2f}% | "
                f"mean delay={delay if delay is not None else 'N/A'} | "
                f"false alarms/day={m['false_alarms_per_day']:.2f}"
            )
