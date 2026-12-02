
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

BASE = Path(__file__).resolve().parent

app = FastAPI(
    title="ChurnIQ REST API",
    description="Machine Learning Customer Churn Prediction API",
    version="1.0.0"
)

# Load trained model and project files
model = joblib.load(BASE / "churn_model.pkl")
features = joblib.load(BASE / "feature_names.pkl")
df = pd.read_csv(BASE / "customer_data.csv")

with open(BASE / "model_metrics.json") as f:
    metrics = json.load(f)


# Define customer input structure
class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call__failure: int
    complains: int
    subscription__length: int
    charge__amount: int
    seconds_of_use: int
    frequency_of_use: int
    frequency_of_sms: int
    distinct_called_numbers: int
    age_group: int
    tariff_plan: int
    status: int
    age: int
    customer_value: float


# Risk classification
def classify_risk(score):
    if score >= 0.70:
        return "High"
    elif score >= 0.30:
        return "Medium"
    return "Low"


# Home endpoint
@app.get("/")
def home():
    return {
        "application": "ChurnIQ",
        "version": "1.0.0",
        "status": "Running"
    }


# Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# Model performance endpoint
@app.get("/metrics")
def model_metrics():
    return metrics


# Sample customer endpoint
@app.get("/sample")
def sample_customer():
    customer = df[features].iloc[0].to_dict()
    return customer


# Prediction endpoint
@app.post("/predict")
def predict_customer(customer: Customer):

    try:
        data = customer.model_dump()

        customer_df = pd.DataFrame([data])[features]

        categories = [
            "complains",
            "age_group",
            "tariff_plan",
            "status",
            "charge__amount",
            "age"
        ]

        # Validate input
        if not np.isfinite(
            customer_df.to_numpy()
        ).all():
            raise ValueError("Invalid numeric values.")

        for feature in features:

            value = data[feature]

            if feature in categories:
                if value not in df[feature].unique():
                    raise ValueError(
                        f"Invalid category: {feature}"
                    )

            if not (
                df[feature].min()
                <= value
                <= df[feature].max()
            ):
                raise ValueError(
                    f"{feature} is outside the observed range."
                )

        prediction = int(
            model.predict(customer_df)[0]
        )

        churn_score = float(
            model.predict_proba(customer_df)[
                0, list(model.classes_).index(1)
            ]
        )

        return {
            "prediction": prediction,
            "customer_status": (
                "Likely to churn"
                if prediction == 1
                else "Likely to stay"
            ),
            "churn_score": round(churn_score, 4),
            "churn_score_percentage": round(
                churn_score * 100, 2
            ),
            "risk_level": classify_risk(churn_score)
        }

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )
