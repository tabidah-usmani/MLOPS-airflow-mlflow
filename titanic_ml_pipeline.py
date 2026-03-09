from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator
from datetime import datetime, timedelta
import os

default_args = {
    'owner': 'student',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'retries': 3,
    'retry_delay': timedelta(seconds=30),
}

def load_data(**kwargs):
    import pandas as pd
    dataset_path = os.path.expanduser('~/airflow/dags/Titanic-Dataset.csv')
    df = pd.read_csv(dataset_path)
    print(f"Dataset Shape: {df.shape}")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    missing_values = df.isnull().sum()
    print("\nMissing Values Per Column:")
    print(missing_values[missing_values > 0])
    print(f"Total Missing Values: {df.isnull().sum().sum()}")
    kwargs['ti'].xcom_push(key='dataset_path', value=dataset_path)
    print(f"Dataset path pushed to XCom: {dataset_path}")

def validate_data(**kwargs):
    import pandas as pd
    dataset_path = kwargs['ti'].xcom_pull(key='dataset_path', task_ids='load_data')
    df = pd.read_csv(dataset_path)
    age_missing_pct      = (df['Age'].isnull().sum()      / len(df)) * 100
    embarked_missing_pct = (df['Embarked'].isnull().sum() / len(df)) * 100
    print(f"Age missing:      {age_missing_pct:.2f}% ({df['Age'].isnull().sum()}/{len(df)})")
    print(f"Embarked missing: {embarked_missing_pct:.2f}% ({df['Embarked'].isnull().sum()}/{len(df)})")
    if age_missing_pct > 30:
        raise ValueError(f"VALIDATION FAILED: Age {age_missing_pct:.2f}% > 30%!")
    print(f"Age validation PASSED: {age_missing_pct:.2f}% < 30%")
    if embarked_missing_pct > 30:
        raise ValueError(f"VALIDATION FAILED: Embarked {embarked_missing_pct:.2f}% > 30%!")
    print(f"Embarked validation PASSED: {embarked_missing_pct:.2f}% < 30%")
    overall_missing_ratio = df.isnull().sum().sum() / (df.shape[0] * df.shape[1])
    kwargs['ti'].xcom_push(key='missing_ratio', value=overall_missing_ratio)
    print(f"Overall missing ratio: {overall_missing_ratio:.4f}")
    print("Validation completed successfully!")

def intentional_failure(**kwargs):
    attempt = kwargs['ti'].try_number
    print(f"Attempt number: {attempt}")
    if attempt < 3:
        raise Exception(f"Intentional failure on attempt {attempt} — retrying...")
    print("Succeeded on attempt 3! Retry behavior demonstrated.")

def branch_on_quality(**kwargs):
    missing_ratio = kwargs['ti'].xcom_pull(key='missing_ratio')
    print(f"Missing ratio: {missing_ratio}")
    if missing_ratio > 0.3:
        return 'handle_missing_data'
    return 'preprocess_data'

def handle_missing_values(**kwargs):
    import pandas as pd
    dataset_path = kwargs['ti'].xcom_pull(key='dataset_path', task_ids='load_data')
    df = pd.read_csv(dataset_path)
    print("=== Handling Missing Values ===")
    print(f"Before — Age missing:      {df['Age'].isnull().sum()}")
    print(f"Before — Embarked missing: {df['Embarked'].isnull().sum()}")
    age_median = df['Age'].median()
    df['Age'] = df['Age'].fillna(age_median)
    embarked_mode = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(embarked_mode)
    print(f"Age filled with median: {age_median:.1f}")
    print(f"Embarked filled with mode: {embarked_mode}")
    print(f"After — Age missing:      {df['Age'].isnull().sum()}")
    print(f"After — Embarked missing: {df['Embarked'].isnull().sum()}")
    cleaned_path = os.path.expanduser('~/airflow/dags/titanic_missing_handled.csv')
    df.to_csv(cleaned_path, index=False)
    kwargs['ti'].xcom_push(key='missing_handled_path', value=cleaned_path)
    print(f"Saved to: {cleaned_path}")

def feature_engineering(**kwargs):
    import pandas as pd
    dataset_path = kwargs['ti'].xcom_pull(key='dataset_path', task_ids='load_data')
    df = pd.read_csv(dataset_path)
    print("=== Feature Engineering ===")
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    print(f"FamilySize — Min: {df['FamilySize'].min()}, Max: {df['FamilySize'].max()}, Mean: {df['FamilySize'].mean():.2f}")
    print(f"IsAlone — Alone: {df['IsAlone'].sum()}, With family: {(df['IsAlone']==0).sum()}")
    engineered_path = os.path.expanduser('~/airflow/dags/titanic_engineered.csv')
    df.to_csv(engineered_path, index=False)
    kwargs['ti'].xcom_push(key='engineered_path', value=engineered_path)
    print(f"Saved to: {engineered_path}")

def preprocess_data(**kwargs):
    import pandas as pd
    dataset_path = kwargs['ti'].xcom_pull(key='dataset_path', task_ids='load_data')
    df = pd.read_csv(dataset_path)
    print("=== Task 5: Data Encoding ===")
    print(f"Shape before: {df.shape}")
    df['Age']      = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    print("\n--- Encoding Sex ---")
    print(f"Before: {df['Sex'].unique()}")
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    print(f"After:  {df['Sex'].unique()}")
    print("\n--- Encoding Embarked ---")
    embarked_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked', drop_first=True)
    df = pd.concat([df, embarked_dummies], axis=1)
    df.drop(columns=['Embarked'], inplace=True)
    print(f"Embarked encoded into: {list(embarked_dummies.columns)}")
    print("\n--- Dropping Irrelevant Columns ---")
    cols_to_drop = [c for c in ['PassengerId','Name','Ticket','Cabin'] if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"Dropped: {cols_to_drop}")
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone']    = (df['FamilySize'] == 1).astype(int)
    print(f"\nShape after: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(df.head(3).to_string())
    encoded_path = os.path.expanduser('~/airflow/dags/titanic_encoded.csv')
    df.to_csv(encoded_path, index=False)
    kwargs['ti'].xcom_push(key='encoded_path', value=encoded_path)
    print(f"Saved to: {encoded_path}")

def handle_missing_data(**kwargs):
    import pandas as pd
    dataset_path = kwargs['ti'].xcom_pull(key='dataset_path', task_ids='load_data')
    df = pd.read_csv(dataset_path)
    numeric_cols = df.select_dtypes(include='number').columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    categorical_cols = df.select_dtypes(include='object').columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    imputed_path = os.path.expanduser('~/airflow/dags/titanic_imputed.csv')
    df.to_csv(imputed_path, index=False)
    kwargs['ti'].xcom_push(key='encoded_path', value=imputed_path)
    print(f"Saved to: {imputed_path}")

def merge_preprocessing(**kwargs):
    import pandas as pd
    encoded_path = kwargs['ti'].xcom_pull(key='encoded_path', task_ids='preprocess_data')
    missing_path = kwargs['ti'].xcom_pull(key='missing_handled_path', task_ids='handle_missing_values')
    engineered_path = kwargs['ti'].xcom_pull(key='engineered_path', task_ids='feature_engineering')
    print(f"Encoded path:    {encoded_path}")
    print(f"Missing path:    {missing_path}")
    print(f"Engineered path: {engineered_path}")
    df = pd.read_csv(encoded_path if encoded_path else missing_path)
    if 'FamilySize' not in df.columns and engineered_path:
        df_eng = pd.read_csv(engineered_path)
        if 'PassengerId' in df.columns:
            df = df.merge(df_eng[['PassengerId','FamilySize','IsAlone']], on='PassengerId', how='left')
    print(f"Final shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    final_path = os.path.expanduser('~/airflow/dags/titanic_final.csv')
    df.to_csv(final_path, index=False)
    kwargs['ti'].xcom_push(key='final_path', value=final_path)
    print(f"Final dataset saved to: {final_path}")

# ── Task 6: Model Training with MLflow ────────────────────────────
# ── Hyperparameter Configurations ─────────────────────────────────
EXPERIMENT_CONFIGS = [
    {
        'run': 1,
        'lr':  {'C': 1.0,  'max_iter': 200, 'solver': 'lbfgs',     'random_state': 42},
        'rf':  {'n_estimators': 100, 'max_depth': 5,  'min_samples_split': 2, 'random_state': 42},
    },
    {
        'run': 2,
        'lr':  {'C': 0.1,  'max_iter': 300, 'solver': 'liblinear', 'random_state': 42},
        'rf':  {'n_estimators': 200, 'max_depth': 10, 'min_samples_split': 5, 'random_state': 42},
    },
    {
        'run': 3,
        'lr':  {'C': 10.0, 'max_iter': 500, 'solver': 'lbfgs',     'random_state': 42},
        'rf':  {'n_estimators': 50,  'max_depth': 3,  'min_samples_split': 10,'random_state': 42},
    },
]

def get_run_config():
    """Returns config based on how many runs exist in MLflow"""
    import mlflow
    mlflow.set_tracking_uri(os.path.expanduser('~/airflow/mlruns'))
    mlflow.set_experiment('titanic_survival_prediction')
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=os.path.expanduser('~/airflow/mlruns'))
    experiment = client.get_experiment_by_name('titanic_survival_prediction')
    if experiment:
        runs = client.search_runs(experiment.experiment_id)
        run_count = len([r for r in runs if 'training' in (r.data.tags.get('phase',''))])
    else:
        run_count = 0
    config_index = min(run_count // 2, 2)  # cycles through 0,1,2
    print(f"Using config index: {config_index}")
    return EXPERIMENT_CONFIGS[config_index]


def train_logistic_regression(**kwargs):
    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, roc_auc_score

    print("=== Task 6: Logistic Regression with MLflow ===")

    encoded_path = os.path.expanduser('~/airflow/dags/titanic_encoded.csv')
    df = pd.read_csv(encoded_path)
    cols_to_drop = [c for c in ['PassengerId','Name','Ticket','Cabin','Embarked'] if c in df.columns]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)

    X = df.drop(columns=['Survived'])
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Get hyperparams from XCom or use run 1 default
    dag_run_id = kwargs['dag_run'].run_id
    if 'manual' in dag_run_id:
        # Count previous manual runs to pick config
        run_number = kwargs['ti'].xcom_pull(key='run_number', task_ids='load_data') or 1
    else:
        run_number = 1

    # Use conf if passed, otherwise pick based on run
    conf = kwargs['dag_run'].conf or {}
    run_num = conf.get('run_number', 1)
    config  = EXPERIMENT_CONFIGS[min(run_num - 1, 2)]
    hyperparams = config['lr']

    print(f"Run Number: {run_num}")
    print(f"Hyperparameters: {hyperparams}")

    mlflow.set_tracking_uri(os.path.expanduser('~/airflow/mlruns'))
    mlflow.set_experiment('titanic_survival_prediction')

    with mlflow.start_run(run_name=f'logistic_regression_run{run_num}'):
        mlflow.set_tag('model_type', 'LogisticRegression')
        mlflow.set_tag('phase', 'training')
        mlflow.set_tag('run_number', str(run_num))
        mlflow.log_params(hyperparams)
        mlflow.log_param('dataset_size', X.shape[0])
        mlflow.log_param('num_features', X.shape[1])

        model = LogisticRegression(**hyperparams)
        model.fit(X_train, y_train)

        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        accuracy = accuracy_score(y_test, y_pred)
        auc      = roc_auc_score(y_test, y_proba)

        mlflow.log_metric('accuracy', accuracy)
        mlflow.log_metric('auc', auc)
        mlflow.sklearn.log_model(model, artifact_path='logistic_regression_model')

        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC:      {auc:.4f}")
        print("Model artifact logged!")

        run_id = mlflow.active_run().info.run_id
        kwargs['ti'].xcom_push(key='lr_accuracy', value=accuracy)
        kwargs['ti'].xcom_push(key='lr_auc',      value=auc)
        kwargs['ti'].xcom_push(key='lr_run_id',   value=run_id)

    print("=== Logistic Regression Complete ===")


def train_random_forest(**kwargs):
    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, roc_auc_score

    print("=== Task 6: Random Forest with MLflow ===")

    encoded_path = os.path.expanduser('~/airflow/dags/titanic_encoded.csv')
    df = pd.read_csv(encoded_path)
    cols_to_drop = [c for c in ['PassengerId','Name','Ticket','Cabin','Embarked'] if c in df.columns]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)

    X = df.drop(columns=['Survived'])
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    conf    = kwargs['dag_run'].conf or {}
    run_num = conf.get('run_number', 1)
    config  = EXPERIMENT_CONFIGS[min(run_num - 1, 2)]
    hyperparams = config['rf']

    print(f"Run Number: {run_num}")
    print(f"Hyperparameters: {hyperparams}")

    mlflow.set_tracking_uri(os.path.expanduser('~/airflow/mlruns'))
    mlflow.set_experiment('titanic_survival_prediction')

    with mlflow.start_run(run_name=f'random_forest_run{run_num}'):
        mlflow.set_tag('model_type', 'RandomForest')
        mlflow.set_tag('phase', 'training')
        mlflow.set_tag('run_number', str(run_num))
        mlflow.log_params(hyperparams)
        mlflow.log_param('dataset_size', X.shape[0])
        mlflow.log_param('num_features', X.shape[1])

        model = RandomForestClassifier(**hyperparams)
        model.fit(X_train, y_train)

        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        accuracy = accuracy_score(y_test, y_pred)
        auc      = roc_auc_score(y_test, y_proba)

        mlflow.log_metric('accuracy', accuracy)
        mlflow.log_metric('auc', auc)
        mlflow.sklearn.log_model(model, artifact_path='random_forest_model')

        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC:      {auc:.4f}")
        print("Model artifact logged!")

        run_id = mlflow.active_run().info.run_id
        kwargs['ti'].xcom_push(key='rf_accuracy', value=accuracy)
        kwargs['ti'].xcom_push(key='rf_auc',      value=auc)
        kwargs['ti'].xcom_push(key='rf_run_id',   value=run_id)

    print("=== Random Forest Complete ===")
def evaluate_models(**kwargs):
    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (accuracy_score, precision_score,
                                  recall_score, f1_score, roc_auc_score)

    print("=== Task 7: Model Evaluation ===")

    encoded_path = os.path.expanduser('~/airflow/dags/titanic_encoded.csv')
    df = pd.read_csv(encoded_path)
    cols_to_drop = [c for c in ['PassengerId','Name','Ticket','Cabin','Embarked'] if c in df.columns]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)

    X = df.drop(columns=['Survived'])
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Get run number from conf
    conf    = kwargs['dag_run'].conf or {}
    run_num = conf.get('run_number', 1)

    mlflow.set_tracking_uri(os.path.expanduser('~/airflow/mlruns'))
    mlflow.set_experiment('titanic_survival_prediction')

    results = {}

    # Evaluate Logistic Regression
    print("\n--- Evaluating Logistic Regression ---")
    config_lr = EXPERIMENT_CONFIGS[min(run_num - 1, 2)]['lr']
    with mlflow.start_run(run_name=f'evaluation_lr_run{run_num}'):
        mlflow.set_tag('model_type', 'LogisticRegression')
        mlflow.set_tag('phase', 'evaluation')
        mlflow.set_tag('run_number', str(run_num))

        lr_model = LogisticRegression(**config_lr)
        lr_model.fit(X_train, y_train)
        y_pred_lr  = lr_model.predict(X_test)
        y_proba_lr = lr_model.predict_proba(X_test)[:, 1]

        lr_metrics = {
            'accuracy':  accuracy_score(y_test, y_pred_lr),
            'precision': precision_score(y_test, y_pred_lr),
            'recall':    recall_score(y_test, y_pred_lr),
            'f1_score':  f1_score(y_test, y_pred_lr),
            'auc':       roc_auc_score(y_test, y_proba_lr),
        }
        mlflow.log_metrics(lr_metrics)
        print(f"  Accuracy:  {lr_metrics['accuracy']:.4f}")
        print(f"  Precision: {lr_metrics['precision']:.4f}")
        print(f"  Recall:    {lr_metrics['recall']:.4f}")
        print(f"  F1-Score:  {lr_metrics['f1_score']:.4f}")
        print(f"  AUC:       {lr_metrics['auc']:.4f}")
        results['logistic_regression'] = lr_metrics

    # Evaluate Random Forest
    print("\n--- Evaluating Random Forest ---")
    config_rf = EXPERIMENT_CONFIGS[min(run_num - 1, 2)]['rf']
    with mlflow.start_run(run_name=f'evaluation_rf_run{run_num}'):
        mlflow.set_tag('model_type', 'RandomForest')
        mlflow.set_tag('phase', 'evaluation')
        mlflow.set_tag('run_number', str(run_num))

        rf_model = RandomForestClassifier(**config_rf)
        rf_model.fit(X_train, y_train)
        y_pred_rf  = rf_model.predict(X_test)
        y_proba_rf = rf_model.predict_proba(X_test)[:, 1]

        rf_metrics = {
            'accuracy':  accuracy_score(y_test, y_pred_rf),
            'precision': precision_score(y_test, y_pred_rf),
            'recall':    recall_score(y_test, y_pred_rf),
            'f1_score':  f1_score(y_test, y_pred_rf),
            'auc':       roc_auc_score(y_test, y_proba_rf),
        }
        mlflow.log_metrics(rf_metrics)
        print(f"  Accuracy:  {rf_metrics['accuracy']:.4f}")
        print(f"  Precision: {rf_metrics['precision']:.4f}")
        print(f"  Recall:    {rf_metrics['recall']:.4f}")
        print(f"  F1-Score:  {rf_metrics['f1_score']:.4f}")
        print(f"  AUC:       {rf_metrics['auc']:.4f}")
        results['random_forest'] = rf_metrics

    # Compare models
    print("\n--- Model Comparison ---")
    print(f"{'Metric':<12} {'Log.Reg':>10} {'Rand.Forest':>12}")
    print("-" * 36)
    for metric in ['accuracy','precision','recall','f1_score','auc']:
        print(f"{metric:<12} {results['logistic_regression'][metric]:>10.4f} "
              f"{results['random_forest'][metric]:>12.4f}")

    # Best model
    best_model = ('random_forest'
                  if results['random_forest']['accuracy'] > results['logistic_regression']['accuracy']
                  else 'logistic_regression')
    best_accuracy = results[best_model]['accuracy']

    print(f"\nBest Model:    {best_model}")
    print(f"Best Accuracy: {best_accuracy:.4f}")

    # Push to XCom
    kwargs['ti'].xcom_push(key='best_model',    value=best_model)
    kwargs['ti'].xcom_push(key='best_accuracy', value=best_accuracy)
    kwargs['ti'].xcom_push(key='lr_accuracy',   value=results['logistic_regression']['accuracy'])
    kwargs['ti'].xcom_push(key='rf_accuracy',   value=results['random_forest']['accuracy'])
    print("Metrics pushed to XCom!")
    print("=== Evaluation Complete ===")

def register_best_model(**kwargs):
    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    print("=== Task 9: Model Registration ===")

    # Pull best model info from XCom
    best_model   = kwargs['ti'].xcom_pull(key='best_model',    task_ids='evaluate_models')
    best_accuracy = kwargs['ti'].xcom_pull(key='best_accuracy', task_ids='evaluate_models')
    lr_accuracy  = kwargs['ti'].xcom_pull(key='lr_accuracy',   task_ids='evaluate_models')
    rf_accuracy  = kwargs['ti'].xcom_pull(key='rf_accuracy',   task_ids='evaluate_models')

    print(f"Best Model:      {best_model}")
    print(f"Best Accuracy:   {best_accuracy:.4f}")
    print(f"LR Accuracy:     {lr_accuracy:.4f}")
    print(f"RF Accuracy:     {rf_accuracy:.4f}")

    # ── Approval threshold ─────────────────────────────────────────
    APPROVAL_THRESHOLD = 0.75
    print(f"\nApproval Threshold: {APPROVAL_THRESHOLD}")

    mlflow.set_tracking_uri(os.path.expanduser('~/airflow/mlruns'))
    mlflow.set_experiment('titanic_survival_prediction')

    # ── Check if model is approved ─────────────────────────────────
    if best_accuracy < APPROVAL_THRESHOLD:
        # ── Log rejection reason ───────────────────────────────────
        print(f"\n❌ MODEL REJECTED!")
        print(f"Reason: Best accuracy {best_accuracy:.4f} is below threshold {APPROVAL_THRESHOLD}")

        with mlflow.start_run(run_name='model_rejected'):
            mlflow.set_tag('status', 'REJECTED')
            mlflow.set_tag('model_type', best_model)
            mlflow.set_tag('rejection_reason',
                           f'Accuracy {best_accuracy:.4f} below threshold {APPROVAL_THRESHOLD}')
            mlflow.log_metric('best_accuracy',    best_accuracy)
            mlflow.log_metric('approval_threshold', APPROVAL_THRESHOLD)
            mlflow.log_param('rejected_model', best_model)
            print("Rejection reason logged to MLflow!")

        raise ValueError(
            f"Model rejected: accuracy {best_accuracy:.4f} < threshold {APPROVAL_THRESHOLD}"
        )

    # ── Model is approved — train and register ─────────────────────
    print(f"\n✅ MODEL APPROVED!")
    print(f"Accuracy {best_accuracy:.4f} >= threshold {APPROVAL_THRESHOLD}")
    print(f"Registering: {best_model}")

    # Load dataset
    encoded_path = os.path.expanduser('~/airflow/dags/titanic_encoded.csv')
    df = pd.read_csv(encoded_path)
    cols_to_drop = [c for c in ['PassengerId','Name','Ticket','Cabin','Embarked']
                    if c in df.columns]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)

    X = df.drop(columns=['Survived'])
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train best model on full data
    if best_model == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=100, max_depth=5,
            min_samples_split=2, random_state=42
        )
        model_name = 'TitanicSurvival_RandomForest'
    else:
        model = LogisticRegression(
            C=1.0, max_iter=200,
            solver='lbfgs', random_state=42
        )
        model_name = 'TitanicSurvival_LogisticRegression'

    model.fit(X_train, y_train)
    print(f"Model trained: {model_name}")

    # ── Register in MLflow Model Registry ─────────────────────────
    with mlflow.start_run(run_name='model_registration') as run:
        mlflow.set_tag('status',     'APPROVED')
        mlflow.set_tag('model_type', best_model)
        mlflow.log_metric('best_accuracy',      best_accuracy)
        mlflow.log_metric('lr_accuracy',        lr_accuracy)
        mlflow.log_metric('rf_accuracy',        rf_accuracy)
        mlflow.log_metric('approval_threshold', APPROVAL_THRESHOLD)
        mlflow.log_param('registered_model',    model_name)
        mlflow.log_param('dataset_size',        X.shape[0])
        mlflow.log_param('num_features',        X.shape[1])

        # Log and register model
        mlflow.sklearn.log_model(
            model,
            artifact_path='model',
            registered_model_name=model_name
        )
        print(f"Model registered as: {model_name}")

        run_id = run.info.run_id
        print(f"Run ID: {run_id}")

    # ── Set model alias to Production ─────────────────────────────
    client = MlflowClient(
        tracking_uri=os.path.expanduser('~/airflow/mlruns')
    )

    # Get latest version
    latest_version = client.get_latest_versions(model_name)[0].version
    print(f"Model version: {latest_version}")

    # Transition to Production
    client.transition_model_version_stage(
        name=model_name,
        version=latest_version,
        stage='Production'
    )
    print(f"Model transitioned to Production stage!")

    # Push to XCom
    kwargs['ti'].xcom_push(key='registered_model_name', value=model_name)
    kwargs['ti'].xcom_push(key='model_version',         value=latest_version)

    print(f"\n=== Registration Summary ===")
    print(f"Model Name:    {model_name}")
    print(f"Version:       {latest_version}")
    print(f"Stage:         Production")
    print(f"Accuracy:      {best_accuracy:.4f}")
    print("=== Task 9 Complete ===")

# ── DAG Definition ─────────────────────────────────────────────────
with DAG(
    dag_id='titanic_ml_pipeline',
    default_args=default_args,
    description='Titanic survival prediction ML pipeline',
    schedule_interval='@daily',
    catchup=False,
    tags=['ml', 'titanic', 'mlflow'],
) as dag:

    start = DummyOperator(task_id='start')
    end   = DummyOperator(task_id='end', trigger_rule='none_failed_min_one_success')

    t_load       = PythonOperator(task_id='load_data',         python_callable=load_data)
    t_validate   = PythonOperator(task_id='validate_data',     python_callable=validate_data)
    t_retry_demo = PythonOperator(task_id='retry_demo',        python_callable=intentional_failure,
                                  retries=3, retry_delay=timedelta(seconds=30))
    t_branch     = BranchPythonOperator(task_id='branch_on_quality', python_callable=branch_on_quality)
    t_preproc    = PythonOperator(task_id='preprocess_data',   python_callable=preprocess_data)
    t_missing    = PythonOperator(task_id='handle_missing_data', python_callable=handle_missing_data)
    t_handle_missing = PythonOperator(task_id='handle_missing_values', python_callable=handle_missing_values)
    t_feature_eng    = PythonOperator(task_id='feature_engineering',   python_callable=feature_engineering)
    t_merge      = PythonOperator(task_id='merge_preprocessing', python_callable=merge_preprocessing,
                                  trigger_rule='one_success')
    t_lr         = PythonOperator(task_id='train_logistic_regression', python_callable=train_logistic_regression)
    t_rf         = PythonOperator(task_id='train_random_forest',       python_callable=train_random_forest)
    t_eval       = PythonOperator(task_id='evaluate_models',    python_callable=evaluate_models)
    t_register   = PythonOperator(task_id='register_best_model', python_callable=register_best_model)

    start >> t_load >> t_validate >> t_retry_demo >> t_branch
    t_branch >> [t_preproc, t_missing]
    [t_preproc, t_missing] >> t_merge
    t_load >> [t_handle_missing, t_feature_eng]
    [t_handle_missing, t_feature_eng] >> t_merge
    t_merge >> [t_lr, t_rf]
    [t_lr, t_rf] >> t_eval
    t_eval >> t_register >> end
