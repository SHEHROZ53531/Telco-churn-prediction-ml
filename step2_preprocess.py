# ============================================================
#  STEP 2: DATA PREPROCESSING
#  Covers:
#   - Cleaning (fix TotalCharges, drop customerID)
#   - Binary Encoding  (Yes/No → 1/0)
#   - One-Hot Encoding (multi-category columns)
#   - Feature Selection (drop low-importance columns)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("churn_data.csv")

print("=" * 55)
print("  STEP 2: DATA PREPROCESSING")
print("=" * 55)

# ──────────────────────────────────────────────────────────────
# 2A. CLEANING
# ──────────────────────────────────────────────────────────────
print("\n── 2A. Cleaning ──────────────────────────────")

# TotalCharges has some spaces " " which makes it a string
# Fix: convert to number, replace blanks with 0
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
blanks = df["TotalCharges"].isna().sum()
print(f"  TotalCharges blank rows found: {blanks}")
df["TotalCharges"] = df["TotalCharges"].fillna(0)
print("  Filled blanks with 0")

# Drop customerID - it is just an ID, not useful for prediction
df.drop(columns=["customerID"], inplace=True)
print("  Dropped column: customerID")

print(f"  Shape after cleaning: {df.shape}")

# ──────────────────────────────────────────────────────────────
# 2B. BINARY ENCODING  (columns with only Yes / No)
# ──────────────────────────────────────────────────────────────
print("\n── 2B. Binary Encoding (Yes=1, No=0) ────────")

# These columns only have two values: Yes / No
binary_cols = [
    "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", "Churn"
]

for col in binary_cols:
    df[col] = df[col].map({"Yes": 1, "No": 0})
    print(f"  {col:<20} → 1/0 encoded")

# gender: Male=1, Female=0
df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
print(f"  {'gender':<20} → Male=1, Female=0")

print(f"\n  Shape after binary encoding: {df.shape}")

# ──────────────────────────────────────────────────────────────
# 2C. ONE-HOT ENCODING  (columns with 3+ categories)
# ──────────────────────────────────────────────────────────────
print("\n── 2C. One-Hot Encoding (multi-category) ─────")

# These columns have more than 2 unique values
# We turn each unique value into its own 0/1 column
ohe_cols = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

for col in ohe_cols:
    unique_vals = df[col].unique()
    print(f"  {col:<22} → {list(unique_vals)}")

df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)
print(f"\n  Shape after One-Hot Encoding: {df.shape}")

# ──────────────────────────────────────────────────────────────
# 2D. FEATURE SELECTION
# ──────────────────────────────────────────────────────────────
print("\n── 2D. Feature Selection ─────────────────────")

# Separate features (X) and target (y)
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Use correlation with Churn to find top features
corr = df.corr()["Churn"].drop("Churn").abs().sort_values(ascending=False)
print("\n  Top 10 features most correlated with Churn:")
print(corr.head(10).to_string())

# Keep only features with correlation > 0.05 (removes noise)
top_features = corr[corr > 0.05].index.tolist()
print(f"\n  Features selected (corr > 0.05): {len(top_features)}")
print(f"  {top_features}")

X = X[top_features]

# ── Plot: Feature correlation bar chart ─────────────────────
plt.figure(figsize=(10, 6))
corr.head(15).sort_values().plot(kind="barh", color="steelblue", edgecolor="black")
plt.title("Top 15 Features - Correlation with Churn")
plt.xlabel("Absolute Correlation")
plt.tight_layout()
plt.savefig("outputs/4_feature_correlation.png")
plt.close()

# ── Save processed data for next step ───────────────────────
X.to_csv("outputs/X_processed.csv", index=False)
y.to_csv("outputs/y_processed.csv", index=False)

print("\n  Saved: outputs/X_processed.csv")
print("  Saved: outputs/y_processed.csv")
print(f"\n  Final feature count : {X.shape[1]}")
print(f"  Final sample count  : {X.shape[0]}")

print("\n STEP 2 DONE ✓  →  Now run: python step3_train.py")