import os
import joblib
import numpy as np

MODEL_DIR = os.environ.get("MODEL_DIR", "models")
_model = None
_scaler = None
_feature_columns = None


def load_artifacts(model_dir: str = MODEL_DIR) -> None:
    global _model, _scaler, _feature_columns
    if _model is None:
        model_path = os.path.join(model_dir, "xgb_rul_model.pkl")
        scaler_path = os.path.join(model_dir, "scaler.pkl")
        features_path = os.path.join(model_dir, "feature_columns.pkl")
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError("Model or scaler not found. Run training first.")
        _model = joblib.load(model_path)
        _scaler = joblib.load(scaler_path)
        _feature_columns = joblib.load(features_path)


def predict_rul(sensor_values: list[float]) -> float:
    if _model is None or _scaler is None:
        load_artifacts()
    features = np.array(sensor_values, dtype=np.float32).reshape(1, -1)
    scaled = _scaler.transform(features)
    prediction = _model.predict(scaled)[0]
    return float(max(0.0, prediction))


def get_status(rul: float) -> str:
    if rul < 30:
        return "Critical"
    elif rul < 50:
        return "Warning"
    return "Healthy"
