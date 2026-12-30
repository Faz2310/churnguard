# ChurnGuard AI

[![Deploy Next.js to GitHub Pages](https://github.com/Faz2310/churnguard/actions/workflows/deploy.yml/badge.svg)](https://github.com/Faz2310/churnguard/actions/workflows/deploy.yml)

An end-to-end **customer churn prediction and explainability platform** built with **XGBoost**, **SHAP**, **MLflow**, **FastAPI**, and **Next.js**. Instead of stopping at a raw probability score, ChurnGuard explains *why* each customer is at risk and translates those drivers into an actionable retention playbook with a live "What-If" simulator.

## Live Links
- **Frontend (GitHub Pages):** [https://faz2310.github.io/churnguard/](https://faz2310.github.io/churnguard/)
- **Backend API (Render):** [https://churnguard-api-d9p6.onrender.com/health](https://churnguard-api-d9p6.onrender.com/health)
- **Interactive API Docs:** [https://churnguard-api-d9p6.onrender.com/docs](https://churnguard-api-d9p6.onrender.com/docs)

> *Note: The backend runs on Render's free tier, so the first request after inactivity may take ~30–60 seconds to wake up.*

---

## Key Features
- **Imbalance-Aware ML Pipeline:** Compares a **Logistic Regression** baseline against an imbalance-aware **XGBoost** classifier (`scale_pos_weight`) trained on messy data containing missing values, handled safely via median imputation (`SimpleImputer`) fit only on the training split to prevent data leakage.
- **Experiment Tracking with MLflow:** Logs parameters and evaluation metrics (`ROC-AUC`, `F1-Score`, `Precision`, `Recall`, `Accuracy`) across model runs.
- **Real-Time SHAP Explainability:** Uses `shap.TreeExplainer` inside FastAPI to return exact per-feature contributions for every individual customer prediction.
- **Actionable Retention Playbook:** Maps each customer's top risk-increasing SHAP drivers to plain-English business recommendations (e.g., priority support escalation, annual plan discounts, auto-pay setup).
- **Interactive "What-If" Simulator:** Test interventions (such as resolving open tickets or upgrading from Month-to-Month to a 1-Year contract) and see how the predicted churn risk updates in real time.
- **Customer Watchlist:** Save and reload multiple customer profiles in the dashboard to compare risk tiers side by side.

---

## Tech Stack
| Layer | Technologies |
| :--- | :--- |
| **ML & Explainability** | Python, XGBoost, scikit-learn, SHAP (`TreeExplainer`), MLflow, pandas, NumPy, joblib |
| **Backend API** | FastAPI, Pydantic, Uvicorn |
| **Frontend UI** | Next.js (App Router, Static Export), TypeScript, Tailwind CSS |
| **Deployment** | Render (Backend), GitHub Pages & GitHub Actions (Frontend) |

---

## Project Structure
```text
churnguard/
├── .github/workflows/
│   └── deploy.yml          # GitHub Actions workflow for GitHub Pages
├── backend/
│   ├── train.py            # Data generation, imputation, MLflow tracking & XGBoost training
│   ├── main.py             # FastAPI inference & SHAP explanation server
│   ├── model.joblib        # Saved XGBoost model
│   ├── imputer.joblib      # Saved SimpleImputer preprocessing pipeline
│   ├── features.joblib     # Saved feature ordering
│   └── requirements.txt    # Lean production dependencies
└── frontend/
    ├── app/
    │   ├── globals.css     # Obsidian & neon-white theme styles
    │   └── page.tsx        # Interactive dashboard, playbook, simulator & watchlist
    └── next.config.ts      # Static export config for GitHub Pages
