import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "login_days_last_30",
    "contract_type",
    "payment_delays",
]

def generate_messy_dataset(n: int = 3000) -> pd.DataFrame:
    tenure_months = np.random.randint(1, 72, size=n).astype(float)
    monthly_charges = np.round(np.random.uniform(20, 120, size=n), 2)
    support_tickets = np.random.poisson(lam=1.6, size=n).astype(float)
    login_days_last_30 = np.random.randint(0, 31, size=n).astype(float)
    contract_type = np.random.choice([0, 1, 2], size=n, p=[0.55, 0.25, 0.20])
    payment_delays = np.random.poisson(lam=0.5, size=n).astype(float)

    # Inject real-world imperfections (~4% missing values)
    for arr in (tenure_months, monthly_charges, login_days_last_30):
        mask = np.random.rand(n) < 0.04
        arr[mask] = np.nan

    # Imbalanced log-odds (~22-28% churners, realistic for SaaS)
    clean_tenure = np.nan_to_num(tenure_months, nan=np.nanmedian(tenure_months))
    clean_charges = np.nan_to_num(monthly_charges, nan=np.nanmedian(monthly_charges))
    clean_logins = np.nan_to_num(login_days_last_30, nan=np.nanmedian(login_days_last_30))

    log_odds = (
        -1.9
        - 0.04 * clean_tenure
        + 0.025 * clean_charges
        + 0.50 * support_tickets
        - 0.09 * clean_logins
        - 1.15 * contract_type
        + 0.68 * payment_delays
        + np.random.normal(0, 0.6, size=n)
    )
    prob = 1 / (1 + np.exp(-log_odds))
    churn = (prob > 0.5).astype(int)

    return pd.DataFrame({
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "support_tickets": support_tickets,
        "login_days_last_30": login_days_last_30,
        "contract_type": contract_type,
        "payment_delays": payment_delays,
        "churn": churn,
    })

def main():
    df = generate_messy_dataset()
    df.to_csv("churn_data.csv", index=False)

    X = df[FEATURES]
    y = df["churn"]

    # Handle missing values with median imputation (fit ONLY on train to prevent data leakage)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=FEATURES)
    X_test = pd.DataFrame(imputer.transform(X_test_raw), columns=FEATURES)

    # Calculate class imbalance weight: negative / positive
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = float(neg / max(pos, 1))
    print(f"Class balance -> Retain: {neg}, Churn: {pos} | scale_pos_weight: {scale_pos_weight:.2f}")

    mlflow.set_experiment("ChurnGuard_Production")

    # Baseline: Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    with mlflow.start_run(run_name="LogisticRegression_Baseline"):
        lr = LogisticRegression(max_iter=500, class_weight="balanced")
        lr.fit(X_train_scaled, y_train)
        lr_probs = lr.predict_proba(X_test_scaled)[:, 1]
        lr_preds = (lr_probs >= 0.5).astype(int)
        mlflow.log_metric("roc_auc", round(roc_auc_score(y_test, lr_probs), 4))
        mlflow.log_metric("f1_score", round(f1_score(y_test, lr_preds), 4))
        print(f"[Baseline LR] AUC: {roc_auc_score(y_test, lr_probs):.4f} | F1: {f1_score(y_test, lr_preds):.4f}")

    # Production Model: Imbalance-Aware XGBoost
    with mlflow.start_run(run_name="XGBoost_ImbalanceAware"):
        params = {
            "n_estimators": 140,
            "max_depth": 4,
            "learning_rate": 0.07,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "logloss",
            "random_state": 42,
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)

        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        metrics = {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds), 4),
            "recall": round(recall_score(y_test, preds), 4),
            "f1_score": round(f1_score(y_test, preds), 4),
            "roc_auc": round(roc_auc_score(y_test, probs), 4),
        }
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, artifact_path="model")
        print(f"[XGBoost] {metrics}")

    # Save model, imputer, and feature list for safe production inference
    joblib.dump(model, "model.joblib")
    joblib.dump(imputer, "imputer.joblib")
    joblib.dump(FEATURES, "features.joblib")
    print("Saved model.joblib, imputer.joblib, and features.joblib!")

if __name__ == "__main__":
    main()