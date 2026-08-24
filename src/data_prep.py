import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

COLUMN_NAMES = [
    "engine_id", "cycle",
    "setting1", "setting2", "setting3",
    "sensor1", "sensor2", "sensor3", "sensor4", "sensor5",
    "sensor6", "sensor7", "sensor8", "sensor9", "sensor10",
    "sensor11", "sensor12", "sensor13", "sensor14", "sensor15",
    "sensor16", "sensor17", "sensor18", "sensor19", "sensor20",
    "sensor21",
]

SENSORS_TO_DROP = ["sensor1", "sensor5", "sensor6", "sensor10", "sensor16", "sensor18", "sensor19"]
FEATURE_COLUMNS = ["setting1", "setting2", "setting3"] + [
    f"sensor{i}" for i in range(1, 22) if f"sensor{i}" not in SENSORS_TO_DROP
]
WINDOW_SIZE = 30


def load_raw_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLUMN_NAMES)
    return train_df, test_df


def calculate_rul(df: pd.DataFrame) -> pd.DataFrame:
    max_cycle_per_engine = df.groupby("engine_id")["cycle"].max().reset_index()
    max_cycle_per_engine.rename(columns={"cycle": "max_cycle"}, inplace=True)
    df = df.merge(max_cycle_per_engine, on="engine_id", how="left")
    df["rul"] = df["max_cycle"] - df["cycle"]
    df.drop(columns=["max_cycle"], inplace=True)
    return df


def prepare_features(df: pd.DataFrame, scaler: MinMaxScaler | None = None) -> tuple[pd.DataFrame, MinMaxScaler]:
    features = df[FEATURE_COLUMNS].copy()
    if scaler is None:
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_features = scaler.fit_transform(features)
    else:
        scaled_features = scaler.transform(features)
    df_scaled = df[["engine_id", "cycle"]].copy()
    df_scaled[FEATURE_COLUMNS] = scaled_features
    if "rul" in df.columns:
        df_scaled["rul"] = df["rul"].values
    return df_scaled, scaler


def create_windowed_sequences(df: pd.DataFrame, window_size: int = WINDOW_SIZE) -> tuple[np.ndarray, np.ndarray]:
    x_windows, y_windows = [], []
    engine_ids = df["engine_id"].unique()

    for engine_id in engine_ids:
        engine_df = df[df["engine_id"] == engine_id].sort_values("cycle").reset_index(drop=True)
        if len(engine_df) < window_size:
            continue
        features = engine_df[FEATURE_COLUMNS].values
        rul = engine_df["rul"].values
        for i in range(window_size - 1, len(engine_df)):
            window = features[i - window_size + 1: i + 1]
            target = rul[i]
            x_windows.append(window)
            y_windows.append(target)

    return np.array(x_windows, dtype=np.float32), np.array(y_windows, dtype=np.float32)


def save_single_row_data(df: pd.DataFrame, output_path: str) -> None:
    single_row = df[["engine_id", "cycle"] + FEATURE_COLUMNS + ["rul"]].copy()
    single_row.to_csv(output_path, index=False)


def run_data_prep(
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    model_dir: str = "models",
) -> None:
    train_path = os.path.join(raw_dir, "train_FD001.txt")
    test_path = os.path.join(raw_dir, "test_FD001.txt")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            "Missing train_FD001.txt or test_FD001.txt in data/raw/. "
            "Download from NASA C-MAPSS and place them in data/raw/."
        )

    train_df, test_df = load_raw_data(train_path, test_path)
    train_df = calculate_rul(train_df)
    test_df = calculate_rul(test_df)

    train_scaled, scaler = prepare_features(train_df)
    test_scaled, _ = prepare_features(test_df, scaler)

    X_train_seq, y_train_seq = create_windowed_sequences(train_scaled, WINDOW_SIZE)
    X_test_seq, y_test_seq = create_windowed_sequences(test_scaled, WINDOW_SIZE)

    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    np.save(os.path.join(processed_dir, "X_train.npy"), X_train_seq)
    np.save(os.path.join(processed_dir, "y_train.npy"), y_train_seq)
    np.save(os.path.join(processed_dir, "X_test.npy"), X_test_seq)
    np.save(os.path.join(processed_dir, "y_test.npy"), y_test_seq)

    save_single_row_data(train_scaled, os.path.join(processed_dir, "X_train.csv"))
    save_single_row_data(test_scaled, os.path.join(processed_dir, "X_test.csv"))
    train_scaled[["rul"]].to_csv(os.path.join(processed_dir, "y_train.csv"), index=False)
    test_scaled[["rul"]].to_csv(os.path.join(processed_dir, "y_test.csv"), index=False)

    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(FEATURE_COLUMNS, os.path.join(model_dir, "feature_columns.pkl"))

    print(f"Saved processed data to {processed_dir}")
    print(f"Saved scaler and metadata to {model_dir}")
    print(f"X_train (windowed) shape: {X_train_seq.shape}, y_train shape: {y_train_seq.shape}")
    print(f"X_test (windowed) shape: {X_test_seq.shape}, y_test shape: {y_test_seq.shape}")
    print(f"Saved single-row CSV data for XGBoost inference")


if __name__ == "__main__":
    run_data_prep()
