PHYSICS SENSOR SECURITY - REVISED FILE SET

1) Back up your current project folder.
2) Copy these 11 Python files into the project root, replacing files with the same names:
   config.py
   simulator.py
   attacks.py
   baseline_kf.py
   detection.py
   proposed_method.py
   metrics.py
   piml_model.py
   train_piml.py
   test_piml_attacks.py
   run_experiment.py
3) Install dependencies if needed:
   python -m pip install numpy scipy matplotlib torch
4) Run the complete pipeline from PowerShell in the project folder:
   python run_experiment.py

Outputs:
- piml_model.pth       trained model checkpoint (binary; do not open as text)
- piml_results.json    training and clean-test summary
- attack_results.json  multi-seed comparison by attack type

Important research notes:
- This is an offline simulation experiment, not a deployed real-time detector.
- The PIML predictor is compared with the KF innovation baseline.
- proposed_method.py is explicitly an adaptive-KF reference, not a claimed PIML+KF fusion.
- Sample TPR, clean pre-attack sample FPR, event-level detection, delay, and false alarms/day
  are reported separately. Recovery alarms after attack end are reported separately.
- Five simulation seeds are used for attack evaluation, but the model is trained once on seed 42.
  For a stronger study, repeat training across independent training seeds and report aggregate
  mean and spread. Do not claim statistical generality from this initial run.
- The physics loss uses a centered finite-difference approximation to the equation of motion.
  Because the simulator uses exact zero-order-hold discretization, this remains an approximation;
  document it as such in the methodology.
