import pandas as pd
from sklearn.linear_model import LogisticRegression
import numpy as np

def train_and_predict(df, new_entry):
    if len(df) < 5:
        return None, "Need at least 5 transactions to start AI learning."

    # Create a copy to work on
    train_df = df.copy()

    # Encode Target
    train_df["status"] = train_df["status"].map({"SUCCESS": 0, "FAILED": 1})
    
    # Check if we have both classes (Success/Fail) to train
    if train_df["status"].nunique() < 2:
        return None, "Need both SUCCESS and FAILED examples to learn patterns."

    # Select Features
    # For simplicity, we use Amount (numeric), Device (categorical), Network (categorical)
    features = train_df[["amount", "device", "network"]]
    target = train_df["status"]

    # One-Hot Encoding for categorical variables
    X = pd.get_dummies(features, columns=["device", "network"], drop_first=False)
    y = target

    # Train Model
    try:
        model = LogisticRegression()
        model.fit(X, y)
    except Exception as e:
        return None, f"Model training error: {str(e)}"

    # Prepare New Entry for Prediction
    new_data = pd.DataFrame([new_entry])
    new_X = pd.get_dummies(new_data, columns=["device", "network"], drop_first=False)

    # Align columns: Ensure new_X has all columns from X, fill missing with 0
    new_X = new_X.reindex(columns=X.columns, fill_value=0)

    # Predict Probability of Failure (Class 1)
    prob_failure = model.predict_proba(new_X)[0][1] * 100

    # Determine Reason (Simple heuristic based on coefficients or simple stats for explainability)
    # Getting the most risky factor from simple stats for explainability is often safer/clearer for small data than interpreting LogReg coefs directly in a hackathon
    
    # Simple reason logic:
    risky_reason = "Based on complex pattern analysis."
    
    # Check simple device/network failure rates in history
    device_fail_rate = train_df[train_df['device'] == new_entry['device']]['status'].mean()
    network_fail_rate = train_df[train_df['network'] == new_entry['network']]['status'].mean()
    
    if device_fail_rate > 0.5:
        risky_reason = f"Historical data shows high failure rate for {new_entry['device']} devices."
    elif network_fail_rate > 0.5:
        risky_reason = f"Historical data shows connectivity issues with {new_entry['network']}."
    elif new_entry['amount'] > train_df['amount'].mean() * 2:
        risky_reason = "Transaction amount is significantly higher than average."

    return round(prob_failure, 2), risky_reason
