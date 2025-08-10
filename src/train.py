# src/train.py
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "iris.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

mlflow.set_experiment("Iris_Classification")

def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_and_log():
    X_train, X_test, y_train, y_test = load_data()

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=300),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    best_acc = -1.0
    best_name = None
    best_model = None

    for name, model in candidates.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc = float(accuracy_score(y_test, preds))
            mlflow.log_param("model_name", name)
            mlflow.log_metric("accuracy", acc)
            mlflow.sklearn.log_model(model, artifact_path=name)
            print(f"[TRAIN] {name} accuracy={acc:.4f}")

            if acc > best_acc:
                best_acc = acc
                best_name = name
                best_model = model

    if best_model is not None:
        best_path = MODELS_DIR / "best_model"
        best_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, best_path / "model.joblib")
        # also save via mlflow's save_model for portability (folder)
        mlflow.sklearn.save_model(best_model, str(best_path / "mlflow_model"))
        print(f"[TRAIN] Saved best model '{best_name}' acc={best_acc:.4f} -> {best_path}")

if __name__ == "__main__":
    train_and_log()
