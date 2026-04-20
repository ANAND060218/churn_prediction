"""
app.py - FastAPI Backend for Churn Prediction System
Endpoints:
  POST /predict        -> Single customer prediction + SHAP + retention action
  POST /predict-batch  -> Bulk predictions from customer list
  GET  /               -> Health check
"""

import pickle
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

app = FastAPI(title="Churn Prediction API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Load model once at startup
print("[FastAPI] Loading model.pkl...")
with open("model.pkl", "rb") as f:
    saved = pickle.load(f)
    model = saved["model"]
    feature_columns = saved["features"]

explainer = shap.TreeExplainer(model)
print(f"[FastAPI] Model loaded! {len(feature_columns)} features")


class Customer(BaseModel):
    account_length: int
    international_plan: int       # 0=No, 1=Yes
    voice_mail_plan: int          # 0=No, 1=Yes
    number_vmail_messages: int
    total_day_minutes: float
    total_day_charge: float
    total_eve_minutes: float
    total_eve_charge: float
    total_night_minutes: float
    total_night_charge: float
    total_intl_minutes: float
    total_intl_calls: int
    total_intl_charge: float
    customer_service_calls: int


# Human-readable labels for SHAP display
FEATURE_LABELS = {
    "Account length": "Account Length",
    "International plan": "Intl Plan",
    "Voice mail plan": "Voicemail",
    "Number vmail messages": "Voicemail Msgs",
    "Total day minutes": "Day Minutes",
    "Total day charge": "Day Charge",
    "Total eve minutes": "Eve Minutes",
    "Total eve charge": "Eve Charge",
    "Total night minutes": "Night Minutes",
    "Total night charge": "Night Charge",
    "Total intl minutes": "Intl Minutes",
    "Total intl calls": "Intl Calls",
    "Total intl charge": "Intl Charge",
    "Customer service calls": "Service Calls",
    "Total charge": "Total Charge",
    "Total minutes": "Total Minutes",
    "Total calls": "Total Calls",
    "Charge per minute": "Charge/Min",
}


def prepare_features(c: Customer) -> pd.DataFrame:
    """Convert raw customer input into model-ready feature row."""
    total_charge = c.total_day_charge + c.total_eve_charge + c.total_night_charge + c.total_intl_charge
    total_minutes = c.total_day_minutes + c.total_eve_minutes + c.total_night_minutes + c.total_intl_minutes
    total_calls = 0  # not available from single input, will be filled
    charge_per_min = total_charge / max(total_minutes, 1)

    row = {
        "Account length": c.account_length,
        "International plan": c.international_plan,
        "Voice mail plan": c.voice_mail_plan,
        "Number vmail messages": c.number_vmail_messages,
        "Total day minutes": c.total_day_minutes,
        "Total day charge": c.total_day_charge,
        "Total eve minutes": c.total_eve_minutes,
        "Total eve charge": c.total_eve_charge,
        "Total night minutes": c.total_night_minutes,
        "Total night charge": c.total_night_charge,
        "Total intl minutes": c.total_intl_minutes,
        "Total intl calls": c.total_intl_calls,
        "Total intl charge": c.total_intl_charge,
        "Customer service calls": c.customer_service_calls,
        "Total charge": total_charge,
        "Total minutes": total_minutes,
        "Total calls": total_calls,
        "Charge per minute": charge_per_min,
    }
    df = pd.DataFrame([row])
    return df.reindex(columns=feature_columns, fill_value=0)


def get_action(prob: float, customer_dict: dict) -> dict:
    """Rule-based retention strategy engine."""
    svc_calls = customer_dict.get("customer_service_calls", 0)
    intl_plan = customer_dict.get("international_plan", 0)

    if prob >= 0.70:
        risk = "High"
        if svc_calls >= 4:
            action = "Priority support upgrade + dedicated account manager"
            cost = 500
        elif intl_plan == 1:
            action = "50% off international calling for 3 months"
            cost = 400
        else:
            action = "20% discount on next 3 months recharge"
            cost = 300
        roi = round((prob * 2400) - cost, 2)

    elif prob >= 0.40:
        risk = "Medium"
        if svc_calls >= 3:
            action = "Free OTT subscription + service quality callback"
            cost = 150
        else:
            action = "Loyalty reward points + plan upgrade offer"
            cost = 100
        roi = round((prob * 1200) - cost, 2)

    else:
        risk = "Low"
        action = "No action needed - monitor monthly"
        cost, roi = 0, 0.0

    return {"risk": risk, "action": action, "roi": roi, "cost": cost}


@app.post("/predict")
def predict(customer: Customer):
    row = prepare_features(customer)
    prob = float(model.predict_proba(row)[0][1])

    shap_vals = explainer.shap_values(row)
    sv = shap_vals[0] if isinstance(shap_vals, np.ndarray) else shap_vals.values[0]
    shap_dict = {FEATURE_LABELS.get(col, col): round(float(val), 4) for col, val in zip(feature_columns, sv)}
    top_drivers = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:6]

    action_info = get_action(prob, customer.dict())

    return {
        "churn_probability": round(prob * 100, 1),
        "risk_level": action_info["risk"],
        "recommended_action": action_info["action"],
        "estimated_roi": action_info["roi"],
        "retention_cost": action_info["cost"],
        "top_churn_drivers": top_drivers,
    }


@app.post("/predict-batch")
def predict_batch(customers: List[Customer]):
    results = []
    for c in customers:
        row = prepare_features(c)
        prob = float(model.predict_proba(row)[0][1])
        action_info = get_action(prob, c.dict())
        results.append({
            "churn_probability": round(prob * 100, 1),
            "risk_level": action_info["risk"],
            "recommended_action": action_info["action"],
            "estimated_roi": action_info["roi"],
            "retention_cost": action_info["cost"],
        })
    return results


@app.get("/")
def health():
    return {"status": "running", "model": "XGBoost churn predictor (Telecom)"}
