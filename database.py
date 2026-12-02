
import sqlite3
import json
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "churniq.db"


def initialize_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                customer_data TEXT NOT NULL,
                churn_score REAL NOT NULL,
                prediction TEXT NOT NULL,
                risk_level TEXT NOT NULL
            )
        """)


def save_prediction(customer_data, score,
                    prediction, risk_level):

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO predictions (
                created_at,
                customer_data,
                churn_score,
                prediction,
                risk_level
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.now(timezone.utc).isoformat(),
            json.dumps(customer_data, default=float),
            float(score),
            str(prediction),
            str(risk_level)
        ))


def get_predictions():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC",
            conn
        )


initialize_database()
