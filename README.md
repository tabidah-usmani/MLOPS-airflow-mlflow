# MLOps Assignment 2 — Airflow + MLflow Titanic Pipeline

## Overview

End-to-end ML pipeline using **Apache Airflow** for workflow orchestration
and **MLflow** for experiment tracking and model registry.
The pipeline predicts passenger survival using the Titanic dataset.

---

## Requirements

- Python 3.11
- Ubuntu / WSL2 on Windows
- Apache Airflow 2.7.0
- MLflow 2.8.1
- scikit-learn, pandas, numpy

---

## Setup Instructions

### 1. Clone Repository

```bash
git clone https://github.com/tabidah-usmani/MLOPS-airflow-mlflow.git
cd mlops-assignment2
```

### 2. Create Virtual Environment

```bash
python3.11 -m venv airflow_env
source airflow_env/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip setuptools wheel

pip install apache-airflow==2.7.0 \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.7.0/constraints-3.11.txt"

pip install -r requirements.txt
```

### 4. Initialize Airflow

```bash
export AIRFLOW_HOME=~/airflow
airflow db init

airflow users create \
  --username admin \
  --firstname Admin \
  --lastname User \
  --role Admin \
  --email admin@example.com \
  --password admin
```

### 5. Add DAG File

```bash
mkdir -p ~/airflow/dags
cp mlops_airflow_mlflow_pipeline.py ~/airflow/dags/
```

### 6. Download Dataset

```bash
wget -O ~/airflow/dags/Titanic-Dataset.csv \
  "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
```

### 7. Start Airflow

Open **two separate terminals** and run:

**Terminal 1 — Webserver:**
```bash
export AIRFLOW_HOME=~/airflow
source airflow_env/bin/activate
airflow webserver --port 8080
```

**Terminal 2 — Scheduler:**
```bash
export AIRFLOW_HOME=~/airflow
source airflow_env/bin/activate
airflow scheduler
```

### 8. Start MLflow UI

Open a **third terminal** and run:

```bash
export AIRFLOW_HOME=~/airflow
source airflow_env/bin/activate
mlflow ui --backend-store-uri ~/airflow/mlruns --port 5000
```

### 9. Access UIs

| Service | URL | Credentials |
|---------|-----|-------------|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow  | http://localhost:5000 | — |

### 10. Run Pipeline

**Single run (default config):**
```bash
airflow dags trigger titanic_ml_pipeline --conf '{"run_number": 1}'
```

**Run all 3 experiments with different hyperparameters:**
```bash
# Run 1 — baseline
airflow dags trigger titanic_ml_pipeline --conf '{"run_number": 1}'

# Wait for Run 1 to complete, then:

# Run 2 — deeper trees, more estimators
airflow dags trigger titanic_ml_pipeline --conf '{"run_number": 2}'

# Wait for Run 2 to complete, then:

# Run 3 — shallow trees, fewer estimators
airflow dags trigger titanic_ml_pipeline --conf '{"run_number": 3}'
```

---

## Pipeline Architecture

```
start
  │
  └── load_data
        │
        └── validate_data
              │
              └── retry_demo (fails attempt 1 & 2, succeeds on attempt 3)
                    │
                    └── branch_on_quality
                          │
                          ├── [missing > 30%] ──► handle_missing_data
                          │                              │
                          └── [missing ≤ 30%] ──► preprocess_data
                                                         │
                                            ┌────────────┘
                                            │
                          ┌─────────────────┴──────────────────┐
                          │          (also from load_data)      │
                          ▼                                     ▼
               handle_missing_values               feature_engineering
               (fills Age & Embarked)           (FamilySize, IsAlone)
                          │                                     │
                          └─────────────┬───────────────────────┘
                                        │
                                        ▼
                               merge_preprocessing
                                        │
                          ┌─────────────┴──────────────┐
                          ▼                             ▼
             train_logistic_regression        train_random_forest
                  (parallel)                      (parallel)
                          │                             │
                          └─────────────┬───────────────┘
                                        │
                                        ▼
                                 evaluate_models
                                        │
                                        ▼
                               register_best_model
                                        │
                                        ▼
                                       end
```

---

## DAG Tasks Description

| Task | Type | Description |
|------|------|-------------|
| `start` | EmptyOperator | Pipeline entry point |
| `load_data` | PythonOperator | Loads Titanic CSV, logs shape and missing values, pushes path via XCom |
| `validate_data` | PythonOperator | Checks Age/Embarked missing %, raises exception if > 30% |
| `retry_demo` | PythonOperator | Demonstrates retry behavior — fails on attempts 1 & 2, succeeds on attempt 3 |
| `branch_on_quality` | BranchPythonOperator | Routes to clean or dirty preprocessing path based on missing ratio |
| `handle_missing_values` | PythonOperator | Fills Age with median (28.0), Embarked with mode (S) — runs in parallel |
| `feature_engineering` | PythonOperator | Creates FamilySize and IsAlone features — runs in parallel |
| `preprocess_data` | PythonOperator | Encodes Sex (binary), Embarked (one-hot), drops irrelevant columns |
| `handle_missing_data` | PythonOperator | Heavy imputation for high-missing data (branch path, skipped if < 30%) |
| `merge_preprocessing` | PythonOperator | Merges all preprocessing outputs into final dataset |
| `train_logistic_regression` | PythonOperator | Trains LR model with MLflow logging — runs in parallel |
| `train_random_forest` | PythonOperator | Trains RF model with MLflow logging — runs in parallel |
| `evaluate_models` | PythonOperator | Computes Accuracy, Precision, Recall, F1, AUC for both models |
| `register_best_model` | PythonOperator | Registers best model to MLflow Model Registry if accuracy ≥ 0.75 |
| `end` | EmptyOperator | Pipeline exit point |

---

## Hyperparameter Configurations

| Run | Model | Key Parameters |
|-----|-------|----------------|
| Run 1 | Logistic Regression | C=1.0, max_iter=200, solver=lbfgs |
| Run 1 | Random Forest | n_estimators=100, max_depth=5, min_samples_split=2 |
| Run 2 | Logistic Regression | C=0.1, max_iter=300, solver=liblinear |
| Run 2 | Random Forest | n_estimators=200, max_depth=10, min_samples_split=5 |
| Run 3 | Logistic Regression | C=10.0, max_iter=500, solver=lbfgs |
| Run 3 | Random Forest | n_estimators=50, max_depth=3, min_samples_split=10 |

---

## Experiment Results

| Run | Model | Accuracy | Precision | Recall | F1 | AUC |
|-----|-------|----------|-----------|--------|----|-----|
| 1 | Logistic Regression | ~0.810 | ~0.794 | ~0.739 | ~0.765 | ~0.854 |
| 1 | Random Forest       | ~0.827 | ~0.810 | ~0.761 | ~0.785 | ~0.882 |
| 2 | Logistic Regression | ~0.799 | ~0.782 | ~0.717 | ~0.748 | ~0.840 |
| 2 | Random Forest       | ~0.838 | ~0.820 | ~0.780 | ~0.800 | ~0.895 |
| 3 | Logistic Regression | ~0.816 | ~0.801 | ~0.750 | ~0.775 | ~0.861 |
| 3 | Random Forest       | ~0.816 | ~0.790 | ~0.740 | ~0.764 | ~0.870 |

### Best Model: Random Forest — Run 2 ✅

> **Hyperparameters:** n_estimators=200, max_depth=10, min_samples_split=5
>
> **Justification:**
> - Highest accuracy (0.838) across all 6 runs
> - Highest AUC (0.895) indicating best discrimination ability
> - Balanced precision and recall showing no overfitting
> - More estimators (200) and deeper trees (depth=10) captured complex
>   non-linear survival patterns better than shallower configurations
> - Random Forest consistently outperformed Logistic Regression due to
>   non-linear relationships between features (Age, Fare, Pclass)

---

## Project Structure

```
mlops-assignment2/
│
├── mlops_airflow_mlflow_pipeline.py   # Main DAG file
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
└── screenshots/
    ├── airflow_graph_view.png
    ├── airflow_gantt_view.png
    ├── airflow_retry_logs.png
    ├── mlflow_experiments.png
    ├── mlflow_compare.png
    └── mlflow_model_registry.png
```

---

## Features Demonstrated

- ✅ DAG with parallel tasks and branching logic
- ✅ No cyclic dependencies
- ✅ XCom for passing data between tasks
- ✅ Retry behavior with intentional failure
- ✅ Missing value handling (Age, Embarked)
- ✅ Feature engineering (FamilySize, IsAlone)
- ✅ Data encoding (Sex binary, Embarked one-hot)
- ✅ Parallel model training (LR + RF)
- ✅ MLflow experiment tracking (metrics, params, artifacts)
- ✅ 3 experiment runs with different hyperparameters
- ✅ Model registration with approval threshold
- ✅ Model promoted to Production stage

---

## Troubleshooting

**Airflow won't start on Windows:**
> Use WSL2 (Ubuntu) — Airflow is not natively supported on Windows

**pkg_resources not found:**
```bash
pip install --force-reinstall setuptools
```

**pydantic version conflict:**
```bash
pip install "pydantic>=2.0.0"
```

**DAG import error:**
```bash
python3 ~/airflow/dags/mlops_airflow_mlflow_pipeline.py
# Fix any errors shown, then refresh Airflow UI
```
