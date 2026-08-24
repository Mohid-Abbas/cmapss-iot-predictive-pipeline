import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import joblib

from src.data_prep import FEATURE_COLUMNS, WINDOW_SIZE


def load_single_row_data(processed_dir: str = "data/processed") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train = pd.read_csv(os.path.join(processed_dir, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(processed_dir, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(processed_dir, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(processed_dir, "y_test.csv")).squeeze()

    X_train = X_train[["engine_id", "cycle"] + FEATURE_COLUMNS]
    X_test = X_test[["engine_id", "cycle"] + FEATURE_COLUMNS]

    return X_train, X_test, y_train, y_test


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    feature_cols = [c for c in X_train.columns if c not in ("engine_id", "cycle")]
    X_train_features = X_train[feature_cols].values

    model = XGBRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train_features, y_train)
    return model


def evaluate_model(model: XGBRegressor, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    feature_cols = [c for c in X_test.columns if c not in ("engine_id", "cycle")]
    X_test_features = X_test[feature_cols].values
    y_pred = model.predict(X_test_features)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "y_pred": y_pred,
        "y_true": y_test.values,
    }


def cross_validate_model(X_train: pd.DataFrame, y_train: pd.Series, n_splits: int = 5) -> list[float]:
    feature_cols = [c for c in X_train.columns if c not in ("engine_id", "cycle")]
    X = X_train[feature_cols].values
    y = y_train.values

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for train_idx, val_idx in tscv.split(X):
        model = XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        rmse = float(np.sqrt(mean_squared_error(y[val_idx], preds)))
        scores.append(rmse)
    return scores


def run_training(
    processed_dir: str = "data/processed",
    model_dir: str = "models",
) -> None:
    X_train, X_test, y_train, y_test = load_single_row_data(processed_dir)

    print("Training XGBoost model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Test RMSE: {metrics['rmse']}")
    print(f"Test MAE: {metrics['mae']}")

    print("Running TimeSeriesSplit cross-validation...")
    cv_scores = cross_validate_model(X_train, y_train, n_splits=5)
    print(f"CV RMSE scores: {[round(s, 4) for s in cv_scores]}")
    print(f"Mean CV RMSE: {round(np.mean(cv_scores), 4)}")

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "xgb_rul_model.pkl"))
    print(f"Saved model to {model_dir}/xgb_rul_model.pkl")


if __name__ == "__main__":
    run_training()
