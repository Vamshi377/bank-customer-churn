"""
Bank Customer Churn Prediction
------------------------------
Goal: predict whether a bank customer will leave the bank (Exited = 1)
or stay (Exited = 0), using 10,000 customer records.

Why it matters: keeping an existing customer is cheaper than winning a new one.
If the bank knows who is likely to leave, it can offer them something to stay.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files instead of opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"          # results (metrics + chart) are saved here
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# STEP 1: Load the data
# ---------------------------------------------------------------------------
df = pd.read_csv(ROOT / "data" / "Churn_Modelling.csv")

# RowNumber, CustomerId and Surname are just identifiers.
# They don't tell us anything about churn, so we remove them.
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

# ---------------------------------------------------------------------------
# STEP 2: Exploratory Data Analysis (EDA)
# Look at the churn rate overall, then inside different customer groups.
# ---------------------------------------------------------------------------
print("Rows:", len(df), "| Churn rate: %.2f%%" % (df["Exited"].mean() * 100))
# ~20% of customers left -> the data is imbalanced (80% stay, 20% leave)

for col in ["Geography", "Gender", "IsActiveMember", "NumOfProducts"]:
    # mean of a 0/1 column = share of 1s, so this gives churn % per group
    churn_pct = df.groupby(col)["Exited"].mean().mul(100).round(1)
    print(churn_pct.rename(f"churn % by {col}"), "\n")

# ---------------------------------------------------------------------------
# STEP 3: Feature engineering - create new, more useful columns
# ---------------------------------------------------------------------------
# How big is the balance compared with the salary?
df["BalanceToSalary"] = df["Balance"] / df["EstimatedSalary"]
# Many customers have exactly 0 balance; flag them separately
df["ZeroBalance"] = (df["Balance"] == 0).astype(int)
# Group ages into ranges, because churn changes a lot between age bands
df["AgeGroup"] = pd.cut(df["Age"], [0, 30, 40, 50, 60, 100],
                        labels=["<30", "30-40", "40-50", "50-60", "60+"])

# X = input features, y = what we want to predict
X = df.drop(columns=["Exited"])
y = df["Exited"]

# Text columns must be turned into numbers (one-hot encoding).
# Number columns are scaled to a similar range (standard scaling).
categorical = ["Geography", "Gender", "AgeGroup"]
numeric = [c for c in X.columns if c not in categorical]

prep = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
])

# ---------------------------------------------------------------------------
# STEP 4: Train / test split
# 80% of rows to train the models, 20% (2,000 customers) to test them.
# stratify=y keeps the same 20% churn rate in both parts.
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Three models, from simple to more powerful.
# class_weight="balanced" makes the model pay more attention to the
# smaller "churned" class, so it doesn't just predict "stay" for everyone.
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            min_samples_leaf=3, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

# ---------------------------------------------------------------------------
# STEP 5: Train each model and measure it on the test set
# ---------------------------------------------------------------------------
results = {}
fitted = {}
for name, model in models.items():
    # Pipeline = preprocessing + model in one object, so the test data
    # is transformed exactly the same way as the training data
    pipe = Pipeline([("prep", prep), ("model", model)]).fit(X_train, y_train)

    # Probability that each test customer will churn (0.0 to 1.0)
    proba = pipe.predict_proba(X_test)[:, 1]

    # Default cut-off is 0.5. We use 0.35 so more customers get flagged:
    # missing a real churner costs the bank more than a false alarm.
    pred = (proba >= 0.35).astype(int)

    results[name] = {
        "accuracy": round(accuracy_score(y_test, pred), 4),    # % of all predictions correct
        "precision": round(precision_score(y_test, pred), 4),  # of flagged customers, % who really left
        "recall": round(recall_score(y_test, pred), 4),        # of customers who left, % we caught
        "f1": round(f1_score(y_test, pred), 4),                # balance of precision and recall
        "roc_auc": round(roc_auc_score(y_test, proba), 4),     # how well it ranks churners above stayers
    }
    fitted[name] = (pipe, pred)

print(pd.DataFrame(results).T.to_string())

# Pick the best model by ROC-AUC (does not depend on the 0.35 cut-off)
best = max(results, key=lambda n: results[n]["roc_auc"])
print("\nBest model by ROC-AUC:", best)
print(classification_report(y_test, fitted[best][1]))

# ---------------------------------------------------------------------------
# STEP 6: Feature importance - which columns drive churn the most?
# (Logistic Regression has no feature_importances_, so fall back to Random Forest.)
# ---------------------------------------------------------------------------
tree_name = best if best != "Logistic Regression" else "Random Forest"
pipe = fitted[tree_name][0]
names = pipe.named_steps["prep"].get_feature_names_out()
imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names).sort_values()

imp.tail(10).plot.barh(title=f"Top churn drivers ({tree_name})", figsize=(7, 5))
plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=120)
print("Top drivers:\n", imp.tail(5)[::-1].round(3).to_string())

# Save all metrics so they can be checked later without re-running
(OUT / "metrics.json").write_text(json.dumps({"best_model": best, "results": results}, indent=2))
