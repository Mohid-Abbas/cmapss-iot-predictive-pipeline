# CMAPSS IoT Predictive Maintenance Pipeline

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange)
![Docker](https://img.shields.io/badge/Docker-ready-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.26%2B-red)

</div>

## Overview

End-to-end Machine Learning pipeline for **Remaining Useful Life (RUL)** prediction on NASA C-MAPSS turbofan engine data. The system ingests simulated sensor readings, predicts engine degradation using XGBoost, and serves predictions via a containerized REST API to a real-time Streamlit dashboard.

**Business Value:** Demonstrates production-grade ML engineering with decoupled inference, scalable containerization (Docker), and cloud-ready architecture.

## Author

**Muhammad Mohid Abbas**
- LinkedIn: [https://www.linkedin.com/in/muhammad-mohid-abbas/](https://www.linkedin.com/in/muhammad-mohid-abbas/)
- Email: [mohidabbas.ai@gmail.com](mailto:mohidabbas.ai@gmail.com)

## Table of Contents

- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [API Documentation](#api-documentation)
- [Docker Deployment](#docker-deployment)
- [CI/CD](#cicd)
- [Model Performance](#model-performance)

## Architecture

```mermaid
flowchart LR
    subgraph DataLayer [Data Layer]
        A1["C-MAPSS Raw Data\ntrain_FD001.txt\ntest_FD001.txt"]
        A2["Processed Data\nScaled CSV + NPY\nW=30 windowing"]
    end

    subgraph ModelLayer [Model Layer]
        B1["XGBoost Regressor\nn_estimators=100\nmax_depth=5, lr=0.1"]
        B2["Scaler + Artifacts\nMinMaxScaler\nscaler.pkl"]
    end

    subgraph APILayer [API Layer]
        C1["FastAPI Service\nPort 8000\n/health + /predict"]
        C2["Pydantic Validation\nSensorReading\n17 floats strict"]
    end

    subgraph UILayer [UI Layer]
        D1["Streamlit Dashboard\nPort 8501\nReal-time Metrics"]
        D2["Simulation Engine\n1s delay\nSensor streaming"]
    end

    subgraph DeployLayer [Deployment]
        E1["Docker Compose\nMulti-container\nOrchestration"]
    end

    A1 -->|data_prep.py| A2
    A2 -->|train.py| B1
    B1 --> C1
    B2 --> C1
    C2 --> C1
    C1 -->|REST JSON| D1
    D2 -->|requests.post| C1
    E1 -->|api service| C1
    E1 -->|ui service| D1

    classDef dataLayer fill:#bbdefb,stroke:#1976d2,stroke-width:2px,color:#000
    classDef modelLayer fill:#c8e6c9,stroke:#388e3c,stroke-width:2px,color:#000
    classDef apiLayer fill:#ffe0b2,stroke:#f57c00,stroke-width:2px,color:#000
    classDef uiLayer fill:#f8bbd0,stroke:#c2185b,stroke-width:2px,color:#000
    classDef deployLayer fill:#e1bee7,stroke:#7b1fa2,stroke-width:2px,color:#000

    class A1,A2 dataLayer
    class B1,B2 modelLayer
    class C1,C2 apiLayer
    class D1,D2 uiLayer
    class E1 deployLayer
```

## Project Structure

```
├── data/
│   ├── raw/                  # Original C-MAPSS .txt files
│   └── processed/            # Scaled, windowed CSV files
├── models/                   # Serialized .pkl files (model & scaler)
├── src/
│   ├── data_prep.py          # Script to generate processed data
│   ├── train.py              # Script to train and save the XGBoost model
│   └── inference.py          # Helper functions for the API
├── api/
│   ├── main.py               # FastAPI application
│   ├── schemas.py            # Pydantic data validation models
│   └── Dockerfile.api        # API container specification
├── dashboard/
│   ├── app.py                # Streamlit application
│   └── Dockerfile.ui         # UI container specification
├── docker-compose.yml        # Multi-container orchestration
├── requirements.txt          # Python dependencies
└── .github/workflows/ci.yml  # Automated testing pipeline
```

## Quick Start

### Prerequisites

- Python 3.10+
- Docker & Docker Compose (optional, for containerized deployment)

### 1. Clone the Repository

```bash
git clone https://github.com/mohidabbas/cmapss-iot-predictive-pipeline.git
cd cmapss-iot-predictive-pipeline
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download C-MAPSS Data

Download `train_FD001.txt` and `test_FD001.txt` from [NASA C-MAPSS](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/) and place them in `data/raw/`.

### 4. Prepare Data

```bash
python src/data_prep.py
```

**Output:**
- `data/processed/X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv`
- `models/scaler.pkl`

### 5. Train Model

```bash
python src/train.py
```

**Output:** `models/xgb_rul_model.pkl`

## API Documentation

### Start the API Server

```bash
uvicorn api.main:app --reload --port 8000
```

### Interactive Docs

Open your browser to: `http://localhost:8000/docs`

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check — returns `{"status": "API is operational"}` |
| `POST` | `/predict` | Predict RUL from sensor readings |

### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "engine_id": 1,
    "cycle": 142,
    "sensor_data": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  }'
```

### Example Response

```json
{
  "engine_id": 1,
  "current_cycle": 142,
  "predicted_rul": 45.2,
  "status": "Warning"
}
```

## Docker Deployment

### Run with Docker Compose

```bash
docker-compose up --build
```

| Service | Port | URL |
|---------|------|-----|
| API | 8000 | http://localhost:8000 |
| Dashboard | 8501 | http://localhost:8501 |

### Run Individually

```bash
# API only
docker build -f api/Dockerfile.api -t rul-api .
docker run -p 8000:8000 rul-api

# Dashboard only
docker build -f dashboard/Dockerfile.ui -t rul-dashboard .
docker run -p 8501:8501 rul-dashboard
```

## CI/CD

The project includes a GitHub Actions workflow (`.github/workflows/ci.yml`) that runs on every push and pull request to `main`:

- **Project structure validation**
- **Import validation** for all modules
- **Linting** with `flake8`
- **Unit test execution** (if tests exist)

## Model Performance

| Metric | Description |
|--------|-------------|
| **Algorithm** | XGBoost Regressor |
| **Hyperparameters** | `n_estimators=100`, `max_depth=5`, `learning_rate=0.1` |
| **Evaluation** | RMSE, MAE |
| **Validation** | TimeSeriesSplit (5-fold) |
| **Sensor Features** | 14 operational sensors + 3 settings (after dropping constant sensors) |
| **Windowing** | 30-cycle rolling sequences |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model | XGBoost |
| API Framework | FastAPI |
| Dashboard | Streamlit |
| Data Processing | pandas, NumPy, scikit-learn |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Validation | Pydantic v2 |

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Built with ❤️ by [Muhammad Mohid Abbas](https://www.linkedin.com/in/muhammad-mohid-abbas/)

</div>
