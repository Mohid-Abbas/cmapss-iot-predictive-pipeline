import os
import time
import requests
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

API_URL = os.environ.get("API_URL", "http://localhost:8000")
RAW_DATA_PATH = os.path.join("data", "raw", "test_FD001.txt")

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


@st.cache_data
def load_raw_data() -> pd.DataFrame:
    if not os.path.exists(RAW_DATA_PATH):
        st.error(f"Raw data not found at {RAW_DATA_PATH}. Place test_FD001.txt in data/raw/")
        st.stop()
    df = pd.read_csv(RAW_DATA_PATH, sep=r"\s+", header=None, names=COLUMN_NAMES)
    return df


def get_engine_ids(df: pd.DataFrame) -> list[int]:
    return sorted(df["engine_id"].unique().tolist())


def simulate_stream(engine_id: int, df: pd.DataFrame, delay: float = 1.0):
    engine_df = df[df["engine_id"] == engine_id].sort_values("cycle").reset_index(drop=True)
    for _, row in engine_df.iterrows():
        sensor_data = row[FEATURE_COLUMNS].tolist()
        payload = {
            "engine_id": int(row["engine_id"]),
            "cycle": int(row["cycle"]),
            "sensor_data": sensor_data,
        }
        yield payload
        time.sleep(delay)


def main():
    st.set_page_config(page_title="IoT Predictive Maintenance Dashboard", layout="wide")
    st.title("IoT Predictive Maintenance Dashboard")

    df = load_raw_data()
    engine_ids = get_engine_ids(df)

    with st.sidebar:
        st.header("Controls")
        selected_engine = st.selectbox("Select Engine ID", engine_ids)
        delay = st.slider("Simulation delay (seconds)", 0.1, 5.0, 1.0, 0.1)
        start_simulation = st.button("Start Simulation")

    if not start_simulation:
        st.info("Select an engine and click **Start Simulation** to begin.")
        return

    engine_df = df[df["engine_id"] == selected_engine].sort_values("cycle").reset_index(drop=True)

    rul_placeholder = st.empty()
    chart_placeholder = st.empty()
    warning_placeholder = st.empty()

    history = {"cycle": [], "rul": []}

    for payload in simulate_stream(selected_engine, df, delay):
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()
        except Exception as e:
            st.error(f"API request failed: {e}")
            break

        history["cycle"].append(result["current_cycle"])
        history["rul"].append(result["predicted_rul"])

        with rul_placeholder.container():
            col1, col2, col3 = st.columns(3)
            col1.metric("Engine ID", result["engine_id"])
            col2.metric("Current Cycle", result["current_cycle"])
            if result["predicted_rul"] < 30:
                col3.metric("Predicted RUL", f"{result['predicted_rul']:.1f}", delta="CRITICAL", delta_color="inverse")
            elif result["predicted_rul"] < 50:
                col3.metric("Predicted RUL", f"{result['predicted_rul']:.1f}", delta="WARNING", delta_color="inverse")
            else:
                col3.metric("Predicted RUL", f"{result['predicted_rul']:.1f}", delta="Healthy", delta_color="normal")

        with chart_placeholder.container():
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(history["cycle"], history["rul"], marker="o", linestyle="-", color="#1f77b4")
            ax.axhline(y=50, color="orange", linestyle="--", label="Warning (RUL < 50)")
            ax.axhline(y=30, color="red", linestyle="--", label="Critical (RUL < 30)")
            ax.set_xlabel("Cycle")
            ax.set_ylabel("Predicted RUL")
            ax.set_title(f"Engine {selected_engine} Health Degradation")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

        with warning_placeholder.container():
            if result["predicted_rul"] < 30:
                st.error(f"⚠️ CRITICAL: Engine {selected_engine} at cycle {result['current_cycle']} has RUL {result['predicted_rul']:.1f}. Immediate maintenance required!")
            elif result["predicted_rul"] < 50:
                st.warning(f"⚠️ WARNING: Engine {selected_engine} at cycle {result['current_cycle']} has RUL {result['predicted_rul']:.1f}. Schedule maintenance soon.")


if __name__ == "__main__":
    main()
