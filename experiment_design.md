# Experimental Design — Neuro-independent CPS Research

## 1. System
Mass-Spring-Damper

## 2. State Variables
- Position
- Velocity

## 3. Inputs
- Known actuator force
- Unknown external disturbance

## 4. Measurements
- Position sensor
- Force sensor

## 5. Threat Model
- Position sensor bias
- Position sensor drift
- Position sensor replay
- Position sensor random manipulation

## 6. Baselines
- Kalman Filter
- Physics-based residual detection

## 7. Proposed Approach
To be selected after baseline evaluation.

## 8. Evaluation
- Detection Rate
- False Positive Rate
- False Alarms per Day
- Detection Delay
- State Estimation RMSE
- Cross-condition Generalization

## 9. Validation
- Independent simulation seeds
- Unseen attack scenarios
- Unseen operating conditions
- Sensor noise and calibration errors
- Hardware validation, if available