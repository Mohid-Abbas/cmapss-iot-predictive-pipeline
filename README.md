# IoT Predictive Maintenance System

End-to-end ML pipeline for Remaining Useful Life (RUL) prediction on NASA C-MAPSS turbofan engine data.

## Project Structure

```
iot-predictive-maintenance/
├── data/
│   ├── raw/                  # C-MAPSS .txt files (train_FD001.txt, test_FD001.txt)
│   └── processed/            # Scaled, windowed CSV and NPY files
├── models/                   # Serialized .pkl files (model & scaler)
├── src/
│   ├── data_prep.py          # Data ingestion, RUL calculation, scaling, windowing
│   ├── train.py              # XGBoost model training and evaluation
│   └── inference.py          # Helper functions for the API
├── api/
│   ├── main.py               # FastAPI application
│   ├── schemas.py            # Pydantic data validation models
│   └── Dockerfile.api        # API container specification
├── dashboard/
│   ├── app.py                # Streamlit real-time dashboard
│   └── Dockerfile.ui         # UI container specification
├── docker-compose.yml        # Multi-container orchestration
├── requirements.txt          # Python dependencies
└── .github/workflows/ci.yml  # Automated testing pipeline
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download C-MAPSS Data
Download `train_FD001.txt` and `test_FD001.txt` from [NASA C-MAPSS](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/) and place them in `data/raw/`.

### 3. Prepare Data
```bash
python src/data_prep.py
```

### 4. Train Model
```bash
python src/train.py
```

### 5. Run API
```bash
uvicorn api.main:app --reload --port 8000
```

### 6. Run Dashboard
```bash
streamlit run dashboard/app.py
```

## Docker

```bash
docker-compose up --build
```

- API: http://localhost:8000
- Dashboard: http://localhost:8501
