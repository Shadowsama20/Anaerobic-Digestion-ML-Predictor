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


def main() -> None:
    if not DATA_PATH.exists():
        sys.exit(f"Error: Dataset not found at {DATA_PATH}. Run 'python scripts/generate_data.py' first.")

    df = pd.read_csv(DATA_PATH)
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
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("=" * 45)
    print("Random Forest Training & Validation Summary")
    print("=" * 45)
    print(f"Dataset Size       : {len(df)} total ({len(X_train)} train, {len(X_test)} test)")
    print(f"5-Fold CV Mean R²  : {cv_r2.mean():.4f} (± {cv_r2.std():.4f})")
    print(f"Test Set RMSE      : {rmse:.3f} L CH₄")
    print(f"Test Set R²        : {r2:.4f}")
    print("-" * 45)
    print("Relative Feature Importances:")
    for feature, importance in sorted(
        zip(FEATURES, model.feature_importances_), key=lambda x: x[1], reverse=True
    ):
        print(f"  - {feature:<22}: {importance * 100:.2f}%")
    print("=" * 45)
    print(f"Model saved to: {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()