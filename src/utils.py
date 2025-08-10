# src/utils.py
import logging
from pathlib import Path
from sqlalchemy import create_engine, Table, Column, Integer, String, MetaData

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "predictions.log"

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# SQLite DB for storing requests
DB_PATH = LOG_DIR / "predictions.db"
engine = create_engine(f"sqlite:///{DB_PATH}")
metadata = MetaData()

requests_table = Table(
    "requests", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("input_json", String),
    Column("prediction", String)
)

metadata.create_all(engine)

def log_request_db(input_json: str, prediction: str):
    try:
        with engine.connect() as conn:
            conn.execute(requests_table.insert().values(input_json=input_json, prediction=prediction))
    except Exception as e:
        logging.error(f"Failed to write to DB: {e}")
