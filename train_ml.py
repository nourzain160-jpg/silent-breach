from pathlib import Path
from unicodedata import name
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "experiments"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

WINDOW = 100
STEP = 25
RANDOM_STATE = 42


def extract_windows(path):
    X, y, groups = [], [], []

    with np.load(path, allow_pickle=True) as data:
        position = data["position_measured"]
        force = data["force_measured"]
        labels = data["attack_label"]

        for trajectory in range(len(position)):
            p = position[trajectory]
            f = force[trajectory]
            label = labels[trajectory]

            for start in range(0, len(p) - WINDOW + 1, STEP):
                end = start + WINDOW

                pw = np.asarray(p[start:end], dtype=float)
                fw = np.asarray(f[start:end], dtype=float)

                if not (
                    np.all(np.isfinite(pw))
                    and np.all(np.isfinite(fw))
                ):
                    continue

                dp = np.diff(pw)
                df = np.diff(fw)

                features = [
                    np.mean(pw),
                    np.std(pw),
                    np.min(pw),
                    np.max(pw),
                    np.sqrt(np.mean(pw ** 2)),
                    np.mean(np.abs(dp)),
                    np.std(dp),
                    np.sqrt(np.mean(dp ** 2)),
                    np.mean(fw),
                    np.std(fw),
                    np.min(fw),
                    np.max(fw),
                    np.sqrt(np.mean(fw ** 2)),
                    np.mean(np.abs(df)),
                    np.std(df),
                    np.sqrt(np.mean(df ** 2)),
                ]

                X.append(features)
                y.append(int(np.any(label[start:end])))
                groups.append(trajectory)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(groups),
    )


def main():
    print("Loading training data...")

    clean_X, clean_y, clean_groups = extract_windows(
        DATA / "calibration.npz"
    )

    known_X, known_y, known_groups = extract_windows(
        DATA / "test_known.npz"
    )

    # Keep entire trajectories together when splitting.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    train_idx, val_idx = next(
        splitter.split(known_X, known_y, known_groups)
    )

    # Use clean calibration trajectories for training.
    X_train = np.vstack([
        clean_X,
        known_X[train_idx],
    ])

    y_train = np.concatenate([
        clean_y,
        known_y[train_idx],
    ])

    X_val = known_X[val_idx]
    y_val = known_y[val_idx]

    print("Training samples:", len(y_train))
    print("Validation samples:", len(y_val))

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    print("\nVALIDATION RESULTS")
    print("------------------")
    print("Accuracy:", round(accuracy_score(y_val, predictions), 4))
    print("Precision:", round(precision_score(y_val, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_val, predictions, zero_division=0), 4))
    print("F1:", round(f1_score(y_val, predictions, zero_division=0), 4))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_val, predictions))

    print("\nClassification report:")
    print(classification_report(
        y_val,
        predictions,
        target_names=["Clean", "Attack"],
        zero_division=0,
    ))

    model_path = MODEL_DIR / "random_forest.joblib"
    joblib.dump(model, model_path)

    print("\nSaved model:", model_path)

    print("\nUNSEEN DATA EVALUATION")

    for name in [
        "test_unseen_attack.npz",
        "test_unseen_conditions.npz",
    ]:
        test_X, test_y, _ = extract_windows(DATA / name)
        test_predictions = model.predict(test_X)

        print("\n", name)
        print("Accuracy:", round(accuracy_score(test_y, test_predictions), 4))
        print("Precision:", round(precision_score(test_y, test_predictions, zero_division=0), 4))
        print("Recall:", round(recall_score(test_y, test_predictions, zero_division=0), 4))
        print("F1:", round(f1_score(test_y, test_predictions, zero_division=0), 4))
        print("Confusion matrix:")
        print(confusion_matrix(test_y, test_predictions))

    print("\nTraining and evaluation completed.")


if __name__ == "__main__":
    main()