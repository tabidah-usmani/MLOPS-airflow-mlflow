# MLOps Assignment 2 — Airflow + MLflow Titanic Pipeline

## Overview
End-to-end ML pipeline using Apache Airflow for orchestration 
and MLflow for experiment tracking and model registry.

## Requirements
- Python 3.11
- Ubuntu (WSL2 on Windows)
- Apache Airflow 2.7.0
- MLflow 2.8.1

## Setup Instructions

### 1. Clone Repository
git clone https://github.com/tabidah-usmani/MLOPS-airflow-mlflow.git
cd mlops-assignment2

### 2. Create Virtual Environment
python3.11 -m venv airflow_env
source airflow_env/bin/activate

### 3. Install Dependencies
pip install --upgrade pip setuptools wheel
pip install apache-airflow==2.7.0 \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.7.0/constraints-3.11.txt"
pip install -r requirements.txt

### 4. Initialize Airflow
export AIRFLOW_HOME=~/airflow
airflow db init
airflow users create \
  --username admin --firstname Admin \
  --lastname User --role Admin \
  --email admin@example.com --password admin

### 5. Add DAG
mkdir -p ~/airflow/dags
cp mlops_airflow_mlflow_pipeline.py ~/airflow/dags/

### 6. Download Dataset
wget -O ~/airflow/dags/Titanic-Dataset.csv \
  "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

### 7. Start Airflow
# Terminal 1
airflow webserver --port 8080

# Terminal 2  
airflow scheduler

### 8. Start MLflow
mlflow ui --backend-store-uri ~/airflow/mlruns --port 5000

### 9. Access UIs
- Airflow: http://localhost:8080 (admin/admin)
- MLflow:  http://localhost:5000

### 10. Run Pipeline
# Single run
airflow dags trigger titanic_ml_pipeline --conf '{"run_number": 1}'

# Run all 3 experiments
airflow dags trigger titanic_ml_pipeline --conf '{"run_number": 1}'
airflow dags trigger titanic_ml_pipeline --conf '{"run_number": 2}'
airflow dags trigger titanic_ml_pipeline --conf '{"run_number": 3}'

## Pipeline Architecture

start
  └── load_data
        └── validate_data
              └── retry_demo
                    └── branch_on_quality
                          ├── preprocess_data (clean data path)
                          └── handle_missing_data (dirty data path)
                    └── merge_preprocessing
                          ├── handle_missing_values (parallel)
                          └── feature_engineering  (parallel)
                    └── merge_preprocessing
                          ├── train_logistic_regression (parallel)
                          └── train_random_forest       (parallel)
                                └── evaluate_models
                                      └── register_best_model
                                            └── end

## DAG Tasks Description
| Task | Description |
|------|-------------|
| load_data | Loads Titanic CSV, logs shape and missing values |
| validate_data | Checks Age/Embarked missing %, raises if >30% |
| retry_demo | Demonstrates retry behavior (fails 2x, succeeds 3rd) |
| branch_on_quality | Routes to clean or dirty preprocessing path |
| handle_missing_values | Fills Age with median, Embarked with mode |
| feature_engineering | Creates FamilySize and IsAlone features |
| preprocess_data | Encodes Sex, Embarked, drops irrelevant columns |
| merge_preprocessing | Merges all preprocessing outputs |
| train_logistic_regression | Trains LR with MLflow logging |
| train_random_forest | Trains RF with MLflow logging |
| evaluate_models | Computes Accuracy, Precision, Recall, F1, AUC |
| register_best_model | Registers best model to MLflow Model Registry |

## Experiment Results
| Run | Model | Accuracy | F1 | AUC |
|-----|-------|----------|----|-----|
| 1 | Logistic Regression | ~0.810 | ~0.765 | ~0.854 |
| 1 | Random Forest | ~0.827 | ~0.785 | ~0.882 |
| 2 | Logistic Regression | ~0.799 | ~0.748 | ~0.840 |
| 2 | Random Forest | ~0.838 | ~0.800 | ~0.895 |
| 3 | Logistic Regression | ~0.816 | ~0.775 | ~0.861 |
| 3 | Random Forest | ~0.816 | ~0.764 | ~0.870 |

**Best Model: Random Forest Run 2**
- n_estimators=200, max_depth=10, min_samples_split=5
- Highest accuracy and AUC across all runs
