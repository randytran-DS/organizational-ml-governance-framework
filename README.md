# Organizational ML Governance Framework

A comprehensive, enterprise-grade Machine Learning governance framework implementing full lifecycle management for ML models with data validation, feature engineering, model registry, and monitoring capabilities.

> **📋 Project Status**: This is a portfolio project and is not actively maintained. See [NOT_MAINTAINED.md](NOT_MAINTAINED.md) for details.

**Author:** Randy Tran  
**Version:** 1.0.0  
**License:** MIT

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Module Documentation](#module-documentation)
7. [Configuration](#configuration)
8. [Governance Features](#governance-features)
9. [Enterprise Use Case](#enterprise-use-case)
10. [API Reference](#api-reference)
11. [Authentication & Authorization](#authentication--authorization)
12. [Monitoring Daemon](#monitoring-daemon)
13. [Docker Deployment](#docker-deployment)
14. [CI/CD Pipeline](#cicd-pipeline)

---

## 🎯 Overview

This framework demonstrates **ML Ops best practices** suitable for enterprise and government applications. It provides:

- **Data Quality Governance**: Automated validation with quality scoring
- **Feature Engineering Pipeline**: Reproducible transformations with metadata tracking
- **Model Lifecycle Management**: Versioning, approval workflows, and status transitions
- **Monitoring & Drift Detection**: Statistical tests for data and model drift
- **Comprehensive Audit Trail**: JSON-based metadata for all pipeline stages

### Key Governance Principles

| Principle | Implementation |
|-----------|---------------|
| **Reproducibility** | Config-driven pipelines with versioned artifacts |
| **Traceability** | Complete data lineage and model provenance |
| **Accountability** | Owner tracking and approval workflows |
| **Transparency** | Explainability via SHAP values |
| **Reliability** | Automated quality gates and drift monitoring |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     ML GOVERNANCE FRAMEWORK                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────┐    ┌────────────┐    ┌─────────────┐    ┌──────────────┐     │
│  │  DATA    │───▶│ VALIDATION │───▶│  FEATURE    │───▶│    MODEL     │     │
│  │ INGESTION│    │   LAYER    │    │ ENGINEERING │    │   TRAINING   │     │
│  └──────────┘    └────────────┘    └─────────────┘    └──────────────┘     │
│       │               │                   │                   │              │
│       ▼               ▼                   ▼                   ▼              │
│  ┌──────────────────────────────────────────────────────────────────┐      │
│  │                      METADATA LAYER                               │      │
│  │  • Data Lineage  • Feature Metadata  • Model Registry            │      │
│  └──────────────────────────────────────────────────────────────────┘      │
│                                      │                                       │
│                                      ▼                                       │
│  ┌──────────────────────────────────────────────────────────────────┐      │
│  │                    MONITORING LAYER                               │      │
│  │  • Drift Detection  • Performance Tracking  • Alerting           │      │
│  └──────────────────────────────────────────────────────────────────┘      │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Data Flow

```
Raw Data → Validation (Quality Score) → Feature Engineering → Model Training
                ↓                              ↓                      ↓
        validation_report.json        feature_metadata.json    model_registry.json
                                                                       ↓
                                                               Monitoring & Drift
```

---

## 📁 Project Structure

```
organizational-ml-governance-framework/
│
├── data/
│   ├── raw/                    # Raw data storage
│   └── processed/              # Processed datasets
│
├── ingestion/
│   └── ingest.py               # Data ingestion module
│
├── validation/
│   └── validate.py             # Data validation with quality scoring
│
├── features/
│   └── build_features.py       # Feature engineering pipeline
│
├── models/
│   ├── train.py                # Model training (LR, RF, XGBoost)
│   ├── evaluate.py             # Model evaluation with SHAP
│   ├── registry.py             # Model lifecycle management
│   ├── loader.py               # Model loading and inference
│   └── artifacts/              # Saved model files
│
├── api/
│   └── main.py                 # FastAPI REST API
│
├── monitoring/
│   ├── drift.py                # KS test, PSI, Chi-square drift detection
│   └── performance.py          # Performance tracking & degradation alerts
│
├── metadata/
│   ├── model_registry.json     # Model version tracking
│   ├── feature_metadata.json   # Feature transformation log
│   ├── validation_report.json  # Data quality reports
│   └── data_lineage.json       # Data provenance
│
├── configs/
│   └── config.yaml             # Central configuration
│
├── dashboards/
│   └── quality_report.ipynb    # Interactive quality dashboard
│
├── docs/
│   ├── api/                    # API documentation
│   └── model_cards/            # Model cards
│
├── tests/                      # Unit tests
├── scripts/                    # Utility scripts
├── logs/                       # Application logs
│
├── requirements.txt
├── Makefile                    # Common commands
└── README.md
```

---

## 🚀 Installation

### Prerequisites

- Python 3.9+
- pip package manager

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd organizational-ml-governance-framework

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.1.0
xgboost>=1.6.0
scipy>=1.9.0
pyyaml>=6.0
joblib>=1.1.0
shap>=0.41.0
matplotlib>=3.5.0
seaborn>=0.11.0
jupyter>=1.0.0
```

---

## ⚡ Quick Start

### Run Full Pipeline

```bash
# Using Makefile
make all

# Or step by step
make ingest      # Data ingestion
make validate    # Data validation
make features    # Feature engineering
make train       # Model training
make evaluate    # Model evaluation
make monitor     # Run monitoring
```

### Python API

```python
import yaml
from ingestion.ingest import DataIngestion
from validation.validate import DataValidator
from features.build_features import FeatureEngineer
from models.train import ModelTrainer
from models.registry import ModelRegistry

# Load config
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Run pipeline
ingestion = DataIngestion(config)
df, _ = ingestion.run(source='synthetic')

validator = DataValidator(config)
results = validator.run_full_validation(df)

engineer = FeatureEngineer(config)
df_processed, metadata = engineer.run_feature_engineering(df)

trainer = ModelTrainer(config)
training_results = trainer.run_training_pipeline()

# Register model
registry = ModelRegistry(config)
registry.register_model(
    model_id='v1.0.0',
    algorithm='XGBoost',
    features=metadata['final_features'],
    metrics=training_results['best_model']['metrics'],
    owner='Randy Tran'
)
```

---

## 📚 Module Documentation

### 1. Data Ingestion (`ingestion/ingest.py`)

Handles data loading from multiple sources with automatic schema detection.

**Features:**
- Synthetic data generation for testing
- CSV file loading with validation
- Data profiling and statistics
- Data lineage tracking

```python
from ingestion.ingest import DataIngestion

ingestion = DataIngestion(config)
df, metadata = ingestion.run(source='synthetic')
```

### 2. Data Validation (`validation/validate.py`)

Comprehensive data quality validation with scoring.

**Validation Checks:**
- Schema enforcement
- Null threshold checks (warning: 5%, error: 20%)
- Range checks and outlier detection (Z-score, IQR)
- Type validation
- Duplicate detection
- Statistical distribution analysis

**Quality Score Components:**
| Component | Weight | Description |
|-----------|--------|-------------|
| Completeness | 40% | Missing value analysis |
| Validity | 30% | Type/range violations |
| Consistency | 20% | Data contradictions |
| Uniqueness | 10% | Duplicate records |

```python
from validation.validate import DataValidator

validator = DataValidator(config)
results = validator.run_full_validation(df)
print(f"Quality Score: {results['quality_score']['overall_score']}/100")
```

### 3. Feature Engineering (`features/build_features.py`)

Reproducible feature transformations with full metadata tracking.

**Transformations:**
- Missing value imputation (median/most_frequent)
- Outlier handling (IQR clipping)
- Categorical encoding (label, one-hot, target, frequency)
- Numeric scaling (standard, minmax, robust)
- Feature selection (mutual information)

```python
from features.build_features import FeatureEngineer

engineer = FeatureEngineer(config)
df_processed, metadata = engineer.run_feature_engineering(df, target_column='is_fraud')
```

### 4. Model Training (`models/train.py`)

Multi-model training with cross-validation and selection.

**Supported Models:**
- Logistic Regression (baseline)
- Random Forest
- XGBoost (primary)

**Features:**
- Stratified train-test splitting
- Class imbalance handling (scale_pos_weight)
- 5-fold cross-validation
- Automatic best model selection

```python
from models.train import ModelTrainer

trainer = ModelTrainer(config)
results = trainer.run_training_pipeline()
print(f"Best Model: {results['best_model']['name']}")
print(f"AUC: {results['best_model']['metrics']['roc_auc']:.4f}")
```

### 5. Model Registry (`models/registry.py`)

Full model lifecycle management with approval workflows.

**Model States:**
```
development → staging → validated → production → deprecated
```

**Features:**
- Model versioning
- Status transitions with audit trail
- Approval workflow simulation
- Model comparison

```python
from models.registry import ModelRegistry

registry = ModelRegistry(config)

# Register model
registry.register_model(
    model_id='v1.0.0',
    algorithm='XGBoost',
    features=['amount', 'hour', 'customer_age'],
    metrics={'roc_auc': 0.95, 'f1': 0.87},
    owner='Randy Tran'
)

# Approve and promote
registry.approve_model('v1.0.0', 'Lead Data Scientist')
registry.transition_status('v1.0.0', 'production')
```

### 6. Drift Detection (`monitoring/drift.py`)

Statistical drift detection for data and model monitoring.

**Detection Methods:**
| Method | Use Case | Threshold |
|--------|----------|-----------|
| KS Test | Numeric features | p < 0.05 |
| PSI | Distribution shift | > 0.10 |
| Chi-Square | Categorical features | p < 0.05 |

```python
from monitoring.drift import DriftDetector

detector = DriftDetector(config)
results = detector.detect_drift(reference_df, current_df)
print(f"Drift Status: {results['overall_status']}")
```

### 7. Performance Monitoring (`monitoring/performance.py`)

Track model performance over time with degradation alerts.

**Features:**
- Baseline performance tracking
- Degradation detection (threshold: 5%)
- Alert triggers (threshold: 10%)
- Performance trend analysis

```python
from monitoring.performance import PerformanceMonitor

monitor = PerformanceMonitor(config)
monitor.set_baseline('v1.0.0', {'roc_auc': 0.95, 'f1': 0.87})
monitor.log_performance('v1.0.0', {'roc_auc': 0.93, 'f1': 0.85})

degradation = monitor.check_degradation('v1.0.0', {'roc_auc': 0.93})
```

---

## ⚙️ Configuration

Configuration is centralized in `configs/config.yaml`:

```yaml
project:
  name: "organizational-ml-governance-framework"
  version: "1.0.0"
  author: "Randy Tran"

data:
  raw_path: "data/raw/"
  processed_path: "data/processed/processed_data.csv"
  test_size: 0.2
  random_state: 42

validation:
  report_path: "metadata/validation_report.json"
  null_threshold_warning: 0.05
  null_threshold_error: 0.20

features:
  numeric:
    imputation: "median"
    scaling: "standard"
  categorical:
    encoding: "label"

training:
  baseline:
    algorithm: "LogisticRegression"
  primary:
    algorithm: "XGBoost"
  cross_validation:
    n_folds: 5

monitoring:
  drift:
    ks_threshold: 0.05
    psi_threshold: 0.10
  performance:
    degradation_threshold: 0.05
    alert_threshold: 0.10
```

---

## 🛡️ Governance Features

### Model Registry Entry Example

```json
{
  "model_id": "v1.0.0",
  "algorithm": "XGBoost",
  "training_date": "2026-02-28T13:00:00",
  "features": ["amount", "hour", "customer_age", "account_age_days"],
  "metrics": {
    "roc_auc": 0.95,
    "f1": 0.87,
    "precision": 0.85,
    "recall": 0.89
  },
  "status": "production",
  "owner": "Randy Tran",
  "approver": "Lead Data Scientist",
  "approval_date": "2026-02-28T14:00:00",
  "status_history": [
    {"status": "development", "timestamp": "2026-02-28T13:00:00"},
    {"status": "staging", "timestamp": "2026-02-28T13:30:00"},
    {"status": "validated", "timestamp": "2026-02-28T14:00:00"},
    {"status": "production", "timestamp": "2026-02-28T14:30:00"}
  ]
}
```

### Data Quality Report

```json
{
  "quality_score": {
    "overall_score": 92.5,
    "grade": "A",
    "interpretation": "Excellent - Ready for production",
    "components": {
      "completeness": {"score": 98.0, "weight": 0.40},
      "validity": {"score": 95.0, "weight": 0.30},
      "consistency": {"score": 90.0, "weight": 0.20},
      "uniqueness": {"score": 85.0, "weight": 0.10}
    }
  }
}
```

---

## 🏢 Enterprise Use Case

This framework is designed to meet enterprise and government ML governance requirements:

### Compliance Alignment

| Standard | Framework Support |
|----------|------------------|
| **SOC 2** | Audit trails, access control, monitoring |
| **GDPR** | Data lineage, right to explanation |
| **AI Act** | Model cards, risk documentation |
| **MLOps Maturity** | Full lifecycle management |

### Key Enterprise Features

1. **Audit Trail**: Every transformation logged with timestamps
2. **Approval Workflows**: Multi-stage model promotion
3. **Data Lineage**: Full provenance from raw data to predictions
4. **Drift Monitoring**: Automated detection with alerting
5. **Explainability**: SHAP values for model interpretation

---

## 🔌 REST API

The framework includes a FastAPI-based REST API for model serving and governance operations.

### Starting the API

```bash
# From the project root
cd organizational-ml-governance-framework
python -m api.main

# Or with uvicorn directly
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/models` | GET | List all models |
| `/models/{model_id}` | GET | Get model info |
| `/models/{model_id}/health` | GET | Model health check |
| `/models/register` | POST | Register new model |
| `/models/{model_id}/approve` | POST | Approve model |
| `/models/{model_id}/transition` | POST | Transition model status |
| `/predict/{model_id}` | POST | Run predictions |
| `/predict/production` | POST | Predict with production model |
| `/drift/check` | POST | Check data drift |
| `/drift/report` | GET | Get latest drift report |
| `/registry/summary` | GET | Get registry summary |

### Example Usage

```python
import requests

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# List models
response = requests.get("http://localhost:8000/models")
print(response.json())

# Run prediction
prediction_data = {
    "data": [
        {"amount": 1500, "hour": 14, "customer_age": 35},
        {"amount": 5000, "hour": 3, "customer_age": 28}
    ],
    "return_proba": True
}
response = requests.post(
    "http://localhost:8000/predict/production",
    json=prediction_data
)
print(response.json())

# Check drift
drift_data = {
    "reference_data": [{"feature1": 1.0, "feature2": "A"}] * 100,
    "current_data": [{"feature1": 1.5, "feature2": "B"}] * 100
}
response = requests.post(
    "http://localhost:8000/drift/check",
    json=drift_data
)
print(response.json())
```

### API Documentation

Interactive API documentation is available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## 📊 Dashboard

The `dashboards/quality_report.ipynb` notebook provides:

- Data Quality Score visualization
- Feature engineering summary
- Model performance comparison
- Registry status overview
- Drift detection results
- Pipeline execution status

```bash
jupyter notebook dashboards/quality_report.ipynb
```

---

## 🔧 Pipeline Orchestration

The framework includes a comprehensive pipeline orchestration script (`scripts/run_pipeline.py`) with:

- **DAG-based execution**: Automatic dependency resolution between stages
- **Stage isolation**: Run individual stages or full pipeline
- **Error recovery**: Partial results saved on failure
- **Progress tracking**: State persistence for monitoring

### Usage

```bash
# Run full pipeline
python scripts/run_pipeline.py --stage all

# Run individual stages
python scripts/run_pipeline.py --stage data
python scripts/run_pipeline.py --stage train

# Check pipeline status
python scripts/run_pipeline.py --status

# Use custom config
python scripts/run_pipeline.py --config configs/custom.yaml --stage all
```

### Pipeline Stages and Dependencies

```
data → validate → features → train → evaluate → monitor
                                          └→ register
```

---

## ⚖️ Bias & Fairness Testing

The framework includes comprehensive bias detection and fairness analysis (`validation/bias_testing.py`).

### Supported Fairness Metrics

| Metric | Description | Default Threshold |
|--------|-------------|-------------------|
| **Demographic Parity** | Equal positive prediction rates across groups | ≤ 0.10 |
| **Disparate Impact Ratio** | Ratio of positive rates between groups | ≥ 0.80 |
| **Equalized Odds** | Equal TPR and FPR across groups | ≤ 0.10 |

### Usage

```python
from validation.bias_testing import BiasAnalyzer, MitigationStrategies

# Analyze bias
analyzer = BiasAnalyzer(config)
results = analyzer.analyze(
    y_true=y_true,
    y_pred=y_pred,
    y_prob=y_prob,
    protected_attributes=df[['age_group', 'region']],
    attribute_names=['age_group', 'region']
)

# Generate report
print(analyzer.generate_report(output_path='bias_report.txt'))

# Apply mitigation
weights = MitigationStrategies.compute_sample_weights(
    protected_attributes=df['age_group'],
    y_true=y_true
)
```

### Mitigation Strategies

- **Sample Reweighting**: Balance protected groups during training
- **Threshold Adjustment**: Group-specific classification thresholds

---

## 📋 Model Cards

Model cards provide standardized documentation for model transparency and regulatory compliance.

### Template Location

`docs/model_cards/template.md`

### Model Card Sections

- **Model Details**: Algorithm, version, owner
- **Intended Use**: Primary use cases and limitations
- **Training Data**: Sources, composition, preprocessing
- **Performance Metrics**: By segment and overall
- **Fairness Analysis**: Protected attribute analysis
- **Limitations**: Technical, data, and operational
- **Ethical Considerations**: Risks and mitigations
- **Deployment Info**: Requirements and monitoring
- **Approval History**: Governance workflow

---

## 🧪 Testing

### Test Coverage

The framework includes comprehensive unit tests for all modules:

| Module | Test File | Coverage |
|--------|-----------|----------|
| Data Ingestion | `tests/test_ingestion.py` | Schema, loading, lineage |
| Data Validation | `tests/test_validation.py` | Quality scoring, thresholds |
| Model Registry | `tests/test_registry.py` | Registration, transitions, approval |

### Running Tests

```bash
# Run all tests
make test

# Or with pytest
pytest tests/ -v --cov=.

# Run specific test file
pytest tests/test_registry.py -v

# Run with coverage report
pytest tests/ -v --cov=. --cov-report=html
```

---

## 📝 Makefile Commands

| Command | Description |
|---------|-------------|
| `make all` | Run full pipeline |
| `make ingest` | Data ingestion |
| `make validate` | Data validation |
| `make features` | Feature engineering |
| `make train` | Model training |
| `make evaluate` | Model evaluation |
| `make monitor` | Run monitoring |
| `make test` | Run tests |
| `make clean` | Clean artifacts |
| `make dashboard` | Launch Jupyter dashboard |

---

## 📄 License

MIT License - See LICENSE file for details.

---

## 👤 Author

**Randy Tran**
- ML Engineer / Data Scientist
- Specializing in MLOps, ML Governance, and Enterprise AI

---

## 🙏 Acknowledgments

This framework incorporates best practices from:
- Google's ML Test Score
- Microsoft's ML Governance guidelines
- NIST AI Risk Management Framework
- EU AI Act requirements

---

## 🔐 Authentication & Authorization

The framework includes a comprehensive authentication and authorization module (`auth/auth_handler.py`) with Role-Based Access Control (RBAC).

### User Roles

| Role | Permissions |
|------|-------------|
| **Viewer** | Read models, registry, monitoring data |
| **Developer** | Read/write models, registry, monitoring |
| **Reviewer** | Developer + model approval |
| **Admin** | Full access including user management |

### Usage

```python
from auth.auth_handler import AuthManager, Role, Permission

# Initialize auth manager
auth = AuthManager(config)

# Create users
admin = auth.create_user('admin', 'admin@example.com', Role.ADMIN)
developer = auth.create_user('dev', 'dev@example.com', Role.DEVELOPER)

# Generate API keys
api_key = auth.generate_api_key(admin.user_id, 'admin-key')

# Validate API key
user = auth.validate_api_key(api_key)

# Check permissions
if auth.check_permission(user, Permission.MODEL_APPROVE):
    print("User can approve models")

# Audit logging
auth.log_action(user, 'model_approve', 'model/v1.0.0', {'status': 'approved'})
```

### FastAPI Integration

```python
from fastapi import Depends
from auth.auth_handler import create_auth_dependency

auth_manager = AuthManager(config)
get_current_user = create_auth_dependency(auth_manager)

@app.post("/models/{model_id}/approve")
async def approve_model(
    model_id: str,
    user: User = Depends(get_current_user)
):
    if not auth_manager.check_permission(user, Permission.MODEL_APPROVE):
        raise HTTPException(403, "Insufficient permissions")
    # ... approval logic
```

---

## 👁️ Monitoring Daemon

The persistent monitoring daemon (`monitoring/daemon.py`) provides continuous drift and performance monitoring with alerting.

### Features

- **Scheduled Checks**: Configurable check intervals
- **Multiple Alerters**: Email, Slack, Webhook support
- **Alert Management**: Acknowledgment workflow
- **Check History**: Full audit trail

### Usage

```python
from monitoring.daemon import MonitoringDaemon, CheckType, AlertSeverity

# Initialize daemon
daemon = MonitoringDaemon(config)

# Register custom checks
def health_check():
    result = daemon.run_performance_check('v1.0.0', {'roc_auc': 0.93})
    print(f"Check status: {result.status}")

daemon.register_check('health_check', health_check)

# Start daemon (runs in background)
daemon.start()

# Create alerts manually
daemon.create_alert(
    check_type=CheckType.DRIFT,
    severity=AlertSeverity.WARNING,
    model_id='v1.0.0',
    message='Data drift detected in feature "amount"',
    details={'feature': 'amount', 'psi': 0.15}
)

# Get active alerts
alerts = daemon.get_active_alerts()

# Acknowledge alert
daemon.acknowledge_alert(alert.alert_id, 'admin')

# Stop daemon
daemon.stop()
```

### Configuration

```yaml
monitoring:
  daemon:
    check_interval_seconds: 300
    alerts_path: "metadata/alerts.json"
    history_path: "metadata/check_history.json"
    alerting:
      email:
        enabled: true
        smtp_host: "smtp.example.com"
        to_addresses: ["alerts@example.com"]
      slack:
        enabled: true
        webhook_url: "https://hooks.slack.com/..."
```

---

## 🐳 Docker Deployment

The framework includes Docker support with multi-stage builds for production deployment.

### Build Image

```bash
# Build production image
docker build -t ml-governance:latest .

# Build development image
docker build --target development -t ml-governance:dev .
```

### Run Container

```bash
# Run API server
docker run -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  ml-governance:latest

# Run with environment variables
docker run -p 8000:8000 \
  -e CONFIG_PATH=/app/configs/config.yaml \
  ml-governance:latest
```

### Docker Compose

```bash
# Start API only
docker-compose up -d api

# Start with monitoring daemon
docker-compose --profile monitoring up -d

# Start full stack with observability
docker-compose --profile monitoring --profile observability up -d
```

### Services

| Service | Port | Description |
|---------|------|-------------|
| api | 8000 | REST API server |
| monitoring | - | Monitoring daemon |
| redis | 6379 | Caching (optional) |
| prometheus | 9090 | Metrics (optional) |
| grafana | 3000 | Dashboards (optional) |

---

## 🔄 CI/CD Pipeline

The framework includes a GitHub Actions CI/CD pipeline (`.github/workflows/ci.yml`).

### Pipeline Stages

1. **Lint**: Code formatting and style checks (Black, isort, Flake8, MyPy)
2. **Test**: Unit tests with coverage reporting
3. **Security**: Security scanning (Bandit, Safety)
4. **Build**: Docker image build and push
5. **Integration**: Integration tests
6. **Deploy**: Production deployment

### Triggering

- **Push to main/develop**: Full pipeline
- **Pull Request**: Lint, Test, Security stages

### Required Secrets

| Secret | Description |
|--------|-------------|
| `DOCKER_USERNAME` | Docker Hub username |
| `DOCKER_PASSWORD` | Docker Hub password/token |

### Local Testing

```bash
# Run linting locally
pip install black flake8 mypy isort
black --check .
isort --check-only .
flake8 . --count --select=E9,F63,F7,F82

# Run tests locally
pytest tests/ -v --cov=.
```
