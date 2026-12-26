"""Physics-informed next-step position predictor."""
import numpy as np
import torch
from torch import nn
from config import HISTORY_SIZE, HIDDEN_SIZE, DT, MASS, DAMPING, SPRING_K

class PIMLPredictor(nn.Module):
    def __init__(self, history_size=HISTORY_SIZE, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(history_size + 1, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, inputs):
        return self.network(inputs)

def prepare_training_data(measurements, true_state, force, history_size=HISTORY_SIZE):
    """Inputs mirror inference; physical residual uses simulator state for supervision."""
    measurements = np.asarray(measurements, dtype=np.float32)
    true_state = np.asarray(true_state, dtype=np.float32)
    force = np.asarray(force, dtype=np.float32)
    X, y, physical_context = [], [], []
    for i in range(history_size, len(measurements)):
        X.append(np.r_[measurements[i-history_size:i], force[i-1]])
        y.append(true_state[i, 0])
        # Context at i-1 and i-2, with force acting over interval i-1 -> i.
        physical_context.append([
            true_state[i-1, 0], true_state[i-2, 0],
            true_state[i-1, 1], force[i-1]
        ])
    return (
        torch.tensor(np.asarray(X), dtype=torch.float32),
        torch.tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1),
        torch.tensor(np.asarray(physical_context), dtype=torch.float32)
    )

def calculate_physics_residual(predicted_position, context):
    """
    Approximate continuous equation residual at i-1.
    Velocity is centered across i-2 and i; acceleration uses i, i-1, i-2.
    """
    previous = context[:, 0:1]
    previous_previous = context[:, 1:2]
    force = context[:, 3:4]
    velocity = (predicted_position - previous_previous) / (2.0 * DT)
    acceleration = (predicted_position - 2.0 * previous + previous_previous) / (DT ** 2)
    return MASS * acceleration + DAMPING * velocity + SPRING_K * previous - force

def physics_force_scale(context, sensor_std=0.02):
    """Noise-propagation scale for the finite-difference physics residual.

    A one-step position prediction error is amplified by approximately
    M/DT^2 + D/(2*DT) in the centered finite-difference residual. Scaling
    by that coefficient times sensor noise gives the residual a meaningful
    dimensionless scale rather than dividing only by std(force).
    """
    coefficient = MASS / (DT ** 2) + DAMPING / (2.0 * DT)
    return torch.tensor(max(sensor_std * coefficient, 1e-6), dtype=torch.float32)

def calculate_prediction_residual(model, measurements, force, history_size=HISTORY_SIZE,
                                  device=None):
    measurements = np.asarray(measurements, dtype=np.float32)
    force = np.asarray(force, dtype=np.float32)
    if device is None:
        device = next(model.parameters()).device
    residual = np.full(len(measurements), np.nan, dtype=float)
    for i in range(history_size, len(measurements)):
        row = np.r_[measurements[i-history_size:i], force[i-1]].astype(np.float32)
        x = torch.from_numpy(row).reshape(1, -1).to(device)
        with torch.no_grad():
            prediction = float(model(x).cpu().item())
        residual[i] = float(measurements[i] - prediction)
    return residual
