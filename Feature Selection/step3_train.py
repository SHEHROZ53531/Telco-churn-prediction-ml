# ============================================================
#  STEP 3: MACHINE LEARNING - TRAIN 4 ALGORITHMS
#  Algorithms:
#   1. Logistic Regression
#   2. Random Forest
#   3. Decision Tree
#   4. Gradient Boosting
# ============================================================

import pandas as pd
import numpy as np
import pickle
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)

os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

print("=" * 55)
print("  STEP 3: TRAINING ML MODELS")
print("=" * 55)

# ── Load processed data ──────────────────────────────────────
X = pd.read_csv("outputs/X_processed.csv")
y = pd.read_csv("outputs/y_processed.csv").squeeze()   # squeeze to Series

print(f"\n  Loaded X: {X.shape}")
print(f"  Loaded y: {y.shape}  (Churn=1: {y.sum()}, No Churn=0: {(y==0).sum()})")

# ── Train/Test Split (80% train, 20% test) ───────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train set : {X_train.shape[0]} rows")
print(f"  Test  set : {X_test.shape[0]} rows")

# ── Scale features (needed for Logistic Regression) ──────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Save scaler for dashboard prediction later
with open("outputs/models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("\n  Scaler saved.")

# ── Define the 4 models ──────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=6, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}

print("\n── Training each model ───────────────────────\n")

for name, model in models.items():

    # Logistic Regression works better with scaled data
    if name == "Logistic Regression":
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        y_prob = model.predict_proba(X_test_sc)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    acc  = round(accuracy_score(y_test, y_pred)  * 100, 2)
    prec = round(precision_score(y_test, y_pred) * 100, 2)
    rec  = round(recall_score(y_test, y_pred)    * 100, 2)
    f1   = round(f1_score(y_test, y_pred)        * 100, 2)
    auc  = round(roc_auc_score(y_test, y_prob)   * 100, 2)
    cm   = confusion_matrix(y_test, y_pred).tolist()

    results[name] = {
        "accuracy":  acc,
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "auc":       auc,
        "confusion": cm,
    }

    # Save model file
    fname = name.lower().replace(" ", "_")
    with open(f"outputs/models/{fname}.pkl", "wb") as f:
        pickle.dump(model, f)

    print(f"  ✓ {name}")
    print(f"    Accuracy={acc}%  Precision={prec}%  Recall={rec}%  F1={f1}%  AUC={auc}%")
    print()

# Save feature list (needed by dashboard)
feature_cols = X.columns.tolist()
with open("outputs/models/features.json", "w") as f:
    json.dump(feature_cols, f)

# Save results for visualization step
with open("outputs/results.json", "w") as f:
    json.dump(results, f, indent=2)

print("  All models saved to outputs/models/")
print("  Results saved to outputs/results.json")
print("\n STEP 3 DONE ✓  →  Now run: python step4_visualize.py")