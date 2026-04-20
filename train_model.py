"""
train_model.py - XGBoost Churn Prediction Training Pipeline
Dataset: Telecom Customer Churn (BigML - 2,666 customers)
Strong signal features: service calls, charges, plans, usage patterns
"""

# -- 1. IMPORTS ---------------------------------------------------------------
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from xgboost import XGBClassifier

print("=" * 60)
print("  CHURN PREDICTION MODEL - TRAINING PIPELINE")
print("=" * 60)

# -- 2. LOAD DATA -------------------------------------------------------------
print("\n[Step 1/10] Loading dataset...")
df = pd.read_csv("data/churn-bigml-80.csv")
print(f"  -> Loaded {len(df):,} customers, {df.shape[1]} columns")

# -- 3. BASIC CLEANING --------------------------------------------------------
print("\n[Step 2/10] Cleaning data...")

# Convert Churn to int (True/False -> 1/0)
df["Churn"] = df["Churn"].astype(int)

# Drop State and Area code (too many categories, low signal)
df = df.drop(columns=["State", "Area code"])

before = len(df)
df = df.drop_duplicates()
print(f"  -> Removed {before - len(df)} duplicates")

# -- 4. FEATURE ENGINEERING ----------------------------------------------------
print("\n[Step 3/10] Engineering features...")

# Total charges = day + eve + night + intl
df["Total charge"] = (df["Total day charge"] + df["Total eve charge"] +
                       df["Total night charge"] + df["Total intl charge"])

# Total minutes
df["Total minutes"] = (df["Total day minutes"] + df["Total eve minutes"] +
                        df["Total night minutes"] + df["Total intl minutes"])

# Total calls
df["Total calls"] = (df["Total day calls"] + df["Total eve calls"] +
                      df["Total night calls"] + df["Total intl calls"])

# Charge per minute (value for money)
df["Charge per minute"] = df["Total charge"] / df["Total minutes"].clip(lower=1)

print(f"  -> Created: Total charge, Total minutes, Total calls, Charge per minute")

# -- 5. ENCODE CATEGORICAL FEATURES -------------------------------------------
print("\n[Step 4/10] Encoding categorical features...")

# International plan: Yes=1, No=0
df["International plan"] = (df["International plan"] == "Yes").astype(int)

# Voice mail plan: Yes=1, No=0
df["Voice mail plan"] = (df["Voice mail plan"] == "Yes").astype(int)

print(f"  -> Encoded International plan (Yes=1, No=0)")
print(f"  -> Encoded Voice mail plan (Yes=1, No=0)")

# -- 6. SELECT FEATURES -------------------------------------------------------
print("\n[Step 5/10] Selecting features...")

feature_cols = [
    "Account length",
    "International plan",
    "Voice mail plan",
    "Number vmail messages",
    "Total day minutes",
    "Total day charge",
    "Total eve minutes",
    "Total eve charge",
    "Total night minutes",
    "Total night charge",
    "Total intl minutes",
    "Total intl calls",
    "Total intl charge",
    "Customer service calls",
    "Total charge",
    "Total minutes",
    "Total calls",
    "Charge per minute",
]

X = df[feature_cols]
y = df["Churn"]

print(f"  -> {len(feature_cols)} features selected")
print(f"  -> Target: Churn (0=stayed, 1=churned)")
print(f"  -> Churn rate: {y.mean():.1%}")

# -- 7. TRAIN/TEST SPLIT ------------------------------------------------------
print("\n[Step 6/10] Splitting data (80/20, stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  -> Train: {len(X_train):,} | Test: {len(X_test):,}")

# -- 8. TRAIN XGBOOST ---------------------------------------------------------
print("\n[Step 7/10] Training XGBoost classifier...")

# Class imbalance: ~14.5% churn
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"  -> Computed scale_pos_weight: {pos_weight:.2f}")

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=pos_weight,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss",
)

model.fit(X_train, y_train, verbose=False)
print("  -> Training complete!")

# -- 9. EVALUATE ---------------------------------------------------------------
print("\n[Step 8/10] Evaluating model...")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\n  +-----------------------------------+")
print(f"  |  Accuracy:   {acc:.4f}              |")
print(f"  |  Precision:  {prec:.4f}              |")
print(f"  |  Recall:     {rec:.4f}              |")
print(f"  |  F1 Score:   {f1:.4f}              |")
print(f"  +-----------------------------------+")
print(f"\n  Confusion Matrix:")
print(f"    TN={cm[0][0]:,}  FP={cm[0][1]:,}")
print(f"    FN={cm[1][0]:,}  TP={cm[1][1]:,}")

print(f"\n  Full Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))

# -- 10. FEATURE IMPORTANCE ---------------------------------------------------
print("[Step 9/10] Feature importance (built-in)...")
importances = model.feature_importances_
for feat, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True):
    bar = "#" * int(imp * 50)
    print(f"  {feat:25s} {imp:.4f} {bar}")

# -- 11. SAVE MODEL -----------------------------------------------------------
print("\n[Step 10/10] Saving model...")

save_data = {
    "model": model,
    "features": feature_cols,
}

with open("model.pkl", "wb") as f:
    pickle.dump(save_data, f)

print(f"  -> Saved model.pkl")
print(f"  -> Feature columns saved: {feature_cols}")

# Also save the test set as a sample CSV for the batch dashboard demo
print("\n[Bonus] Saving sample batch CSV for dashboard demo...")
# Build a clean CSV with raw-ish features for batch demo
sample_df = df.sample(n=min(500, len(df)), random_state=42)
sample_df.to_csv("data/sample_customers.csv", index=False)
print(f"  -> Saved data/sample_customers.csv ({len(sample_df)} customers)")

print("\n" + "=" * 60)
print("  TRAINING COMPLETE - model.pkl ready for FastAPI")
print("=" * 60)
