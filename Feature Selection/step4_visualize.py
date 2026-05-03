# ============================================================
#  STEP 4: VISUALIZATION
#  Creates clear plots for every evaluation metric
# ============================================================

import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, ConfusionMatrixDisplay
import pickle

os.makedirs("outputs", exist_ok=True)

print("=" * 55)
print("  STEP 4: VISUALIZATION")
print("=" * 55)

# Load results
with open("outputs/results.json") as f:
    results = json.load(f)

names  = list(results.keys())
short  = ["LR", "RF", "DT", "GB"]
colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759"]

# ── Plot 1: Accuracy Comparison ──────────────────────────────
accs = [results[n]["accuracy"] for n in names]

plt.figure(figsize=(8, 5))
bars = plt.bar(short, accs, color=colors, edgecolor="black", width=0.5)
plt.ylim(60, 100)
plt.title("Algorithm Accuracy Comparison", fontsize=14)
plt.ylabel("Accuracy (%)")
plt.xlabel("Algorithm")
for bar, val in zip(bars, accs):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val}%", ha="center", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/5_accuracy_comparison.png")
plt.close()
print("  ✓ Saved: 5_accuracy_comparison.png")

# ── Plot 2: All Metrics Grouped Bar ──────────────────────────
metrics = ["accuracy", "precision", "recall", "f1", "auc"]
x = np.arange(len(names))
width = 0.15

fig, ax = plt.subplots(figsize=(12, 6))
for i, metric in enumerate(metrics):
    vals = [results[n][metric] for n in names]
    ax.bar(x + i * width, vals, width, label=metric.capitalize())

ax.set_xticks(x + width * 2)
ax.set_xticklabels(short)
ax.set_ylim(0, 110)
ax.set_title("All Metrics — All Algorithms", fontsize=14)
ax.set_ylabel("Score (%)")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/6_all_metrics.png")
plt.close()
print("  ✓ Saved: 6_all_metrics.png")

# ── Plot 3: Confusion Matrices ────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
fig.suptitle("Confusion Matrices", fontsize=14)

for ax, (name, res), col in zip(axes, results.items(), colors):
    cm = np.array(res["confusion"])
    sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                cmap="Blues", cbar=False,
                linewidths=1, linecolor="gray")
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticklabels(["No Churn", "Churn"])
    ax.set_yticklabels(["No Churn", "Churn"], rotation=0)

plt.tight_layout()
plt.savefig("outputs/7_confusion_matrices.png")
plt.close()
print("  ✓ Saved: 7_confusion_matrices.png")

# ── Plot 4: ROC Curves ───────────────────────────────────────
# Reload data to compute ROC
X = pd.read_csv("outputs/X_processed.csv")
y = pd.read_csv("outputs/y_processed.csv").squeeze()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
with open("outputs/models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
X_test_sc = scaler.transform(X_test)

plt.figure(figsize=(8, 6))
model_files = {
    "Logistic Regression": ("logistic_regression", True),
    "Random Forest":       ("random_forest",       False),
    "Decision Tree":       ("decision_tree",        False),
    "Gradient Boosting":   ("gradient_boosting",    False),
}

for (name, (fname, use_scaled)), col in zip(model_files.items(), colors):
    with open(f"outputs/models/{fname}.pkl", "rb") as f:
        model = pickle.load(f)
    X_use = X_test_sc if use_scaled else X_test
    y_prob = model.predict_proba(X_use)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[name]["auc"]
    plt.plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC={auc}%)")

plt.plot([0,1],[0,1], "k--", lw=1)
plt.title("ROC Curves — All Algorithms", fontsize=14)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/8_roc_curves.png")
plt.close()
print("  ✓ Saved: 8_roc_curves.png")

# ── Plot 5: Feature Importance (Random Forest) ──────────────
with open("outputs/models/random_forest.pkl", "rb") as f:
    rf = pickle.load(f)

feature_names = X.columns.tolist()
importances = pd.Series(rf.feature_importances_, index=feature_names)
top15 = importances.sort_values(ascending=True).tail(15)

plt.figure(figsize=(10, 6))
top15.plot(kind="barh", color="steelblue", edgecolor="black")
plt.title("Top 15 Important Features — Random Forest", fontsize=14)
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("outputs/9_feature_importance.png")
plt.close()
print("  ✓ Saved: 9_feature_importance.png")

print("\n STEP 4 DONE ✓  →  Now open dashboard.html in your browser!")