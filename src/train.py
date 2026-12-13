# src/train.py
"""Train and evaluate a Random Forest regressor for anaerobic digestion performance."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "waste_metrics.csv"
MODEL_PATH = ROOT / "models" / "rf_model.joblib"
FEATURES = ["pH_level", "temperature_C", "organic_loading_rate", "retention_time_days"]
TARGET = "methane_yield_L_CH4"
RANDOM_STATE = 42


def train(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> dict:
    """Fit, evaluate and save the model; return the evaluation summary."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run 'python scripts/generate_data.py' first."
        )

    df = pd.read_csv(data_path)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    )

    # 5-Fold Cross Validation on Training Set
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_r2 = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return {
        "rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_r2_std": float(cv_r2.std()),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "importances": dict(zip(FEATURES, model.feature_importances_)),
        "model_path": model_path,
    }


def main() -> None:
    try:
        summary = train()
    except FileNotFoundError as error:
        sys.exit(f"Error: {error}")
    print("=" * 45)
    print("Random Forest Training & Validation Summary")
    print("=" * 45)
    print(
        f"Dataset Size       : {summary['rows']} total "
        f"({summary['train_rows']} train, {summary['test_rows']} test)"
    )
    print(f"5-Fold CV Mean R²  : {summary['cv_r2_mean']:.4f} (± {summary['cv_r2_std']:.4f})")
    print(f"Test Set RMSE      : {summary['rmse']:.3f} L CH₄/kg VS")
    print(f"Test Set R²        : {summary['r2']:.4f}")
    print("-" * 45)
    print("Relative Feature Importances:")
    for feature, importance in sorted(
        summary["importances"].items(), key=lambda x: x[1], reverse=True
    ):
        print(f"  - {feature:<22}: {importance * 100:.2f}%")
    print("=" * 45)
    print(f"Model saved to: {summary['model_path']}")


if __name__ == "__main__":
    main()