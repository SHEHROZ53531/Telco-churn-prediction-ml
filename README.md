# ChurnIQ — Telco Customer Churn Prediction

> An end-to-end Machine Learning project that predicts whether a telecom customer will churn or stay, built with Python and an interactive HTML dashboard for real-world monitoring.

**Submitted to:** Sir Junaid Khan  
**University:** Riphah International University  
**Course:** Artificial Intelligence  
**Group Members:**
| Name | Roll No |
|---|---|
| Muhammad Sarmad Chughtai | 54915 |
| Shahroz Khalid | 53531 |
| Basit Ali | 54596 |

---

## What This Project Does

This project takes real telecom customer data and predicts which customers are at risk of leaving the service (churning). It goes through every stage of a real ML pipeline — from raw data all the way to a live browser dashboard where you can enter a customer's details and instantly see a churn prediction.

---

## Project Structure

```
ChurnProject/
│
├── churn_data.csv            ← Real dataset (7,043 Telco customers)
│
├── step1_explore.py          ← Stage 1: Load data & explore it
├── step2_preprocess.py       ← Stage 2: Clean, encode, select features
├── step3_train.py            ← Stage 3: Train 4 ML algorithms
├── step4_visualize.py        ← Stage 4: Generate evaluation charts
│
├── dashboard.html            ← Live interactive prediction dashboard
│
├── outputs/                  ← Auto-created when you run the scripts
│   ├── X_processed.csv       ← Cleaned feature matrix
│   ├── y_processed.csv       ← Target labels
│   ├── results.json          ← Model metrics (accuracy, F1, AUC etc.)
│   ├── *.png                 ← All generated charts
│   └── models/
│       ├── logistic_regression.pkl
│       ├── random_forest.pkl
│       ├── decision_tree.pkl
│       ├── gradient_boosting.pkl
│       ├── scaler.pkl
│       └── features.json
│
└── README.md                 ← This file
```

---

## Dataset

**Source:** IBM Watson Telco Customer Churn Dataset (Kaggle)  
**Records:** 7,043 customers  
**Features:** 21 columns including tenure, contract type, internet service, payment method, monthly charges, and more  
**Target:** `Churn` — Yes (left) or No (stayed)  
**Churn Rate:** 26.5%

---

## Pipeline Stages

### Stage 1 — Exploration (`step1_explore.py`)
- Loads the CSV dataset
- Prints shape, column types, missing values
- Shows basic statistics (mean, min, max)
- Displays churn distribution
- Saves 3 charts: churn count, tenure histogram, monthly charges boxplot

### Stage 2 — Preprocessing (`step2_preprocess.py`)

**Cleaning:**
- Converts `TotalCharges` from string to number (11 blank rows filled with 0)
- Drops `customerID` (not useful for prediction)

**Binary Encoding:**
Converts Yes/No columns directly to 1 and 0:
```
Partner, Dependents, PhoneService, PaperlessBilling, Churn → 1 / 0
gender → Male=1, Female=0
```

**One-Hot Encoding:**
Converts multi-category columns into separate 0/1 columns:
```
MultipleLines, InternetService, OnlineSecurity, OnlineBackup,
DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
Contract, PaymentMethod
```

**Feature Selection:**
- Calculates correlation of every feature with `Churn`
- Keeps only features with correlation > 0.05
- Reduces from 31 columns down to 26 most important features

### Stage 3 — Model Training (`step3_train.py`)
- Splits data: 80% training, 20% testing
- Scales features using StandardScaler (required for Logistic Regression)
- Trains 4 algorithms and evaluates each:

| Algorithm | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Logistic Regression | 79.77% | 64.13% | 54.01% | 58.64% | 84.14% |
| Random Forest | 77.93% | 60.54% | 48.40% | 53.79% | 82.21% |
| Decision Tree | 79.77% | 63.95% | 54.55% | 58.87% | 83.27% |
| Gradient Boosting | 79.35% | 63.88% | 51.07% | 56.76% | 84.10% |

- Saves every trained model as a `.pkl` file

### Stage 4 — Visualization (`step4_visualize.py`)
Generates 5 charts saved to `outputs/`:
1. **Accuracy Comparison** — bar chart of all 4 algorithms
2. **All Metrics** — grouped bar chart (accuracy, precision, recall, F1, AUC)
3. **Confusion Matrices** — side-by-side heatmaps for all 4 models
4. **ROC Curves** — how well each model separates churn vs no-churn
5. **Feature Importance** — top 15 features from Random Forest

---

## Dashboard (`dashboard.html`)

An interactive browser-based dashboard with:

- **Live Predictor (sidebar)** — fill in any customer's details and get an instant churn prediction with probability score
- **Flag for Review** — mark high-risk customers
- **Algorithm selector** — choose which model to use for prediction
- **Overview tab** — KPI cards (7043 customers, 26.5% churn rate) + dataset charts
- **Models tab** — all metrics with ★ Best badges, confusion matrices
- **Charts tab** — ROC curves, feature importance, correlation analysis

---

## How to Run

### Requirements
- Python 3.8 or higher
- pip

### Step 1 — Install libraries
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Step 2 — Navigate to the project folder
```bash
cd ~/Documents/ChurnProject
```

### Step 3 — Run each script in order
```bash
python3 step1_explore.py
python3 step2_preprocess.py
python3 step3_train.py
python3 step4_visualize.py
```

Each script prints exactly what it is doing and tells you when to move to the next step.

### Step 4 — Open the dashboard
Open `dashboard.html` in your browser:
```bash
xdg-open dashboard.html        # Linux
open dashboard.html            # Mac
start dashboard.html           # Windows
```
Or right-click → Open with → Chrome / Firefox.

---

## Technologies Used

| Tool | Purpose |
|---|---|
| Python 3 | Main programming language |
| pandas | Data loading, cleaning, encoding |
| NumPy | Numerical operations |
| scikit-learn | ML algorithms, train/test split, scaling, metrics |
| Matplotlib | Plotting charts |
| seaborn | Heatmaps and styled plots |
| HTML / CSS / JavaScript | Interactive dashboard |

---

## ML Algorithms Explained Simply

**Logistic Regression** — Draws a mathematical line to separate churners from non-churners. Simple, fast, and surprisingly effective. Works best with scaled features.

**Random Forest** — Builds 100 decision trees and takes a majority vote. Very reliable and handles messy data well.

**Decision Tree** — A flowchart of yes/no questions like "Is tenure < 12 months?" → "Is contract Month-to-month?". Easy to understand and visualize.

**Gradient Boosting** — Builds trees one at a time, where each new tree corrects the mistakes of the previous one. Usually gives the best AUC score.

---

## Key Findings

- Customers on **Month-to-month contracts** churn at much higher rates than yearly contracts
- **Short tenure** (under 12 months) is the strongest predictor of churn
- **Fiber optic internet** customers churn more than DSL customers
- Customers paying via **Electronic check** have higher churn rates
- Having **Tech Support** and **Online Security** significantly reduces churn risk

---

## License

This project is for academic purposes — Riphah International University, AI Course.
