import os
import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

app = FastAPI(title="ChurnGuard AI API")

# Comma-separated allowed origins for production (e.g. GitHub Pages / Vercel)
raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000"
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("model.joblib")
imputer = joblib.load("imputer.joblib")
features = joblib.load("features.joblib")
explainer = shap.TreeExplainer(model)

FEATURE_LABELS = {
    "tenure_months": "Tenure (Months)",
    "monthly_charges": "Monthly Charges ($)",
    "support_tickets": "Support Tickets",
    "login_days_last_30": "Active Days (Last 30d)",
    "contract_type": "Contract Type",
    "payment_delays": "Payment Delays",
}

class CustomerInput(BaseModel):
    # Optional fields simulate real-world partial data; imputer fills any missing values safely
    tenure_months: Optional[float] = Field(None, ge=0, le=120)
    monthly_charges: Optional[float] = Field(None, ge=0, le=500)
    support_tickets: Optional[float] = Field(0, ge=0, le=30)
    login_days_last_30: Optional[float] = Field(None, ge=0, le=30)
    contract_type: int = Field(0, ge=0, le=2)
    payment_delays: Optional[float] = Field(0, ge=0, le=20)

@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "model": "XGBoost + Imputer + SHAP"}

@app.post("/predict")
def predict_churn(data: CustomerInput):
    raw_df = pd.DataFrame([data.model_dump()])[features]
    imputed_df = pd.DataFrame(imputer.transform(raw_df), columns=features)

    prob = float(model.predict_proba(imputed_df)[0, 1])
    shap_values = explainer.shap_values(imputed_df)[0]

    impacts = []
    for feat, val, sv in zip(features, imputed_df.iloc[0].values, shap_values):
        impacts.append({
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "value": round(float(val), 2),
            "impact": round(float(sv), 4),
            "direction": "increases_risk" if sv > 0 else "decreases_risk",
        })
    impacts.sort(key=lambda x: abs(x["impact"]), reverse=True)

    risk_tier = "HIGH" if prob >= 0.7 else "MEDIUM" if prob >= 0.4 else "LOW"
    return {
        "churn_probability": round(prob * 100, 1),
        "risk_tier": risk_tier,
        "prediction": "Likely to Churn" if prob >= 0.5 else "Likely to Retain",
        "shap_explanations": impacts,
    }