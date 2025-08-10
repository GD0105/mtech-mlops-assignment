from sklearn.datasets import load_iris
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def load_and_save_iris():
    iris = load_iris(as_frame=True)
    df = iris.frame
    # ensure column 'target' exists (iris.frame already has it)
    csv_path = DATA_DIR / "iris.csv"
    df.to_csv(csv_path, index=False)
    print(f"[DATA] Saved iris dataset to {csv_path}")

if __name__ == "__main__":
    load_and_save_iris()