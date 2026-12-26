"""Train the PIML predictor and calibrate its clean-data residual threshold."""
import json
import numpy as np
import torch
from torch import nn
from config import (
    RANDOM_SEED, HISTORY_SIZE, HIDDEN_SIZE, EPOCHS, LEARNING_RATE,
    PHYSICS_WEIGHT, CALIBRATION_QUANTILE, SENSOR_NOISE_STD
)
from simulator import simulate_system
from piml_model import (
    PIMLPredictor, prepare_training_data, calculate_physics_residual,
    physics_force_scale, calculate_prediction_residual
)

def train_model(output_dir=".", seed=RANDOM_SEED, epochs=EPOCHS):
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = simulate_system(seed=seed)
    X, y, context = prepare_training_data(
        data["measurement"], data["state"], data["force"], HISTORY_SIZE
    )
    n = len(X)
    train_end = int(0.70 * n)
    calibration_end = int(0.85 * n)
    X_train, y_train, c_train = X[:train_end], y[:train_end], context[:train_end]

    model = PIMLPredictor(HISTORY_SIZE, HIDDEN_SIZE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    mse = nn.MSELoss()
    scale = physics_force_scale(c_train)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        prediction = model(X_train)
        data_loss = mse(prediction, y_train)
        residual = calculate_physics_residual(prediction, c_train)
        physics_loss = torch.mean((residual / scale) ** 2)
        total_loss = data_loss + PHYSICS_WEIGHT * physics_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch+1}/{epochs}] | "
                f"Data Loss: {data_loss.item():.8f} | "
                f"Physics Loss: {physics_loss.item():.8f} | "
                f"Total Loss: {total_loss.item():.8f}"
            )

    model.eval()
    residuals = calculate_prediction_residual(
        model, data["measurement"], data["force"], HISTORY_SIZE
    )
    cal_start = HISTORY_SIZE + train_end
    cal_end = HISTORY_SIZE + calibration_end
    calibration_residual = np.abs(residuals[cal_start:cal_end])
    calibration_residual = calibration_residual[np.isfinite(calibration_residual)]
    threshold = float(np.quantile(calibration_residual, CALIBRATION_QUANTILE))

    test_residual = residuals[cal_end:]
    test_measurement = data["measurement"][cal_end:]
    test_truth = data["state"][cal_end:, 0]
    valid = np.isfinite(test_residual)
    mae = float(np.mean(np.abs(test_measurement[valid] - test_truth[valid])))
    rmse = float(np.sqrt(np.mean((test_measurement[valid] - test_truth[valid]) ** 2)))
    false_alarm_rate = float(np.mean(np.abs(test_residual[valid]) >= threshold) * 100.0)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "history_size": HISTORY_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "threshold": threshold,
        "seed": seed
    }
    torch.save(checkpoint, f"{output_dir}/piml_model.pth")
    results = {
        "seed": seed,
        "epochs": epochs,
        "physics_weight": PHYSICS_WEIGHT,
        "physics_scale": float(scale.item()),
        "calibration_quantile": CALIBRATION_QUANTILE,
        "threshold": threshold,
        "clean_test_measurement_mae": mae,
        "clean_test_measurement_rmse": rmse,
        "clean_test_sample_false_alarm_rate_percent": false_alarm_rate,
        "note": "Metrics are from one simulated trajectory; use run_experiment.py for multi-seed attack evaluation."
    }
    with open(f"{output_dir}/piml_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Calibration threshold: {threshold:.6f}")
    print(f"Clean test measurement MAE: {mae:.6f}")
    print(f"Clean test measurement RMSE: {rmse:.6f}")
    print(f"Clean test sample false alarm rate: {false_alarm_rate:.2f}%")
    return model, threshold, data, results

if __name__ == "__main__":
    train_model()
