# Quick Start Guide

## 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 2. Generate Sample Data

```bash
python scripts/generate_sample_data.py --output data/raw/training_data.csv --samples 1000
```

## 3. Train Initial Model

```bash
python pipelines/training_pipeline.py --data data/raw/training_data.csv
```

## 4. Start API Server

```bash
python api/app.py
```

Visit http://localhost:8000/docs for interactive API documentation.

## 5. Test Prediction

### Using curl:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "P12345",
    "age": 45,
    "gender": "Male",
    "hemoglobin": 14.5,
    "glucose": 95,
    "cholesterol_total": 180,
    "cholesterol_ldl": 90,
    "cholesterol_hdl": 55,
    "triglycerides": 120,
    "wbc_count": 7500,
    "rbc_count": 5.0,
    "platelet_count": 250000,
    "systolic_bp": 120,
    "diastolic_bp": 80,
    "creatinine": 1.0,
    "alt": 25,
    "ast": 22
  }'
```

### Using Python:
```python
import requests

report = {
    "patient_id": "P12345",
    "age": 45,
    "gender": "Male",
    "hemoglobin": 14.5,
    "glucose": 95,
    "cholesterol_total": 180,
    "systolic_bp": 120,
    "diastolic_bp": 80
}

response = requests.post("http://localhost:8000/predict", json=report)
print(response.json())
```

## 6. Check Monitoring

```bash
# Get monitoring status
curl "http://localhost:8000/monitoring/status?hours=24"

# Get model info
curl "http://localhost:8000/model/info"
```

## 7. Retrain Model

```bash
# Generate new data with drift
python scripts/generate_sample_data.py --output data/raw/new_data.csv --samples 500

# Run retraining pipeline
python pipelines/retraining_pipeline.py --data data/raw/new_data.csv
```

## 8. Docker Deployment

```bash
# Build image
docker build -f docker/Dockerfile -t medical-anomaly-detector .

# Run container
docker run -p 8000:8000 medical-anomaly-detector

# Or use docker-compose
cd docker
docker-compose up -d
```

## Common Commands

### Data Ingestion
```python
from src.ingestion.ingest import DataIngestion

ingestion = DataIngestion()
df = ingestion.ingest_csv("data/raw/medical_data.csv")
```

### Data Validation
```python
from src.validation.validate import DataValidator

validator = DataValidator()
validated_df, report = validator.validate_data(df)
```

### Model Training
```python
from src.training.train_model import ModelTrainer

trainer = ModelTrainer()
X, y = trainer.prepare_features(df)
trainer.train(X, y)
version = trainer.save_model(metrics, "my_model")
```

### Drift Detection
```python
from src.monitoring.data_drift import DriftDetector

detector = DriftDetector()
detector.save_reference_data(df, "reference")
drift_report = detector.check_drift(new_df, "reference")
```

## Troubleshooting

### Model not loading in API
- Ensure you've trained a model first: `python pipelines/training_pipeline.py --data data/raw/training_data.csv`
- Check that `models/model_registry/` contains model files

### Import errors
- Make sure you're in the project root directory
- Check that all dependencies are installed: `pip install -r requirements.txt`

### Data validation errors
- Check your data matches the schema in `configs/schema.yaml`
- Ensure all required columns are present

## Next Steps

1. Explore the Jupyter notebooks in `notebooks/` for analysis
2. Customize model parameters in `configs/params.yaml`
3. Adjust monitoring thresholds in `configs/thresholds.yaml`
4. Set up CI/CD pipeline with your repository
5. Deploy to production using Docker or Kubernetes
