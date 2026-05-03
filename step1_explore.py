# ============================================================
#  STEP 1: DATA LOADING & EXPLORATION
#  Goal: Understand what data we have before doing anything
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

# ── Load the dataset ─────────────────────────────────────────
df = pd.read_csv("churn_data.csv")

print("=" * 55)
print("  STEP 1: EXPLORING THE DATASET")
print("=" * 55)

# Basic shape
print(f"\n Total rows    : {df.shape[0]}")
print(f" Total columns : {df.shape[1]}")

# Show first 5 rows
print("\n── First 5 rows ──────────────────────────────")
print(df.head())

# Column names and types
print("\n── Column types ──────────────────────────────")
print(df.dtypes)

# Check missing values
print("\n── Missing values ────────────────────────────")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "  No missing values found!")

# Basic stats for numeric columns
print("\n── Numeric column statistics ─────────────────")
print(df.describe())

# Churn breakdown
print("\n── Churn distribution ────────────────────────")
print(df["Churn"].value_counts())
print(f"\n  Churn Rate: {df['Churn'].value_counts(normalize=True)['Yes']*100:.1f}%")

# ── Plot 1: Churn count ──────────────────────────────────────
plt.figure(figsize=(6, 4))
df["Churn"].value_counts().plot(kind="bar", color=["steelblue", "tomato"], edgecolor="black")
plt.title("Customer Churn Count")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/1_churn_count.png")
plt.close()

# ── Plot 2: Tenure distribution ──────────────────────────────
plt.figure(figsize=(8, 4))
df.groupby("Churn")["tenure"].plot(kind="hist", bins=30, alpha=0.6, legend=True)
plt.title("Tenure Distribution by Churn")
plt.xlabel("Tenure (months)")
plt.legend(["No Churn", "Churned"])
plt.tight_layout()
plt.savefig("outputs/2_tenure_distribution.png")
plt.close()

# ── Plot 3: Monthly charges box plot ─────────────────────────
plt.figure(figsize=(6, 4))
df.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Monthly Charges vs Churn")
plt.suptitle("")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges ($)")
plt.tight_layout()
plt.savefig("outputs/3_monthly_charges.png")
plt.close()

print("\n Plots saved to outputs/ folder")
print("\n STEP 1 DONE ✓  →  Now run: python step2_preprocess.py")