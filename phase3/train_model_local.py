import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
import xgboost as xgb
import os

# ── Step 1: Load Phase 2 output ───────────────────────────────────────────────
df = pd.read_csv('sample_data/weekly_aggregated.csv')
print("Loaded dataset:", df.shape)

# ── FIX: Re-attach Heart Attack Risk label from original Kaggle dataset ───────
labels = pd.read_csv('sample_data/heart_attack_prediction_dataset.csv')[['Patient ID', 'Heart Attack Risk']]
df = df.merge(labels, on='Patient ID', how='left')
print("After re-attaching label:", df.shape)
print("Heart Attack Risk distribution:\n", df['Heart Attack Risk'].value_counts().to_dict())

# ── Step 2: Preprocess ────────────────────────────────────────────────────────
# Split Blood Pressure "146/77" → BP_Systolic=146, BP_Diastolic=77
bp = df["Blood Pressure"].astype(str).str.split("/", n=1, expand=True)
df["BP_Systolic"]  = pd.to_numeric(bp[0], errors="coerce")
df["BP_Diastolic"] = pd.to_numeric(bp[1], errors="coerce")
df.drop(columns=["Blood Pressure"], inplace=True)

# Drop ID and location columns
df = df.drop(columns=["Patient ID", "Country", "Continent", "Hemisphere"], errors="ignore")

# One-hot encode Sex and Diet
df = pd.get_dummies(df, drop_first=True).fillna(0)
print("After preprocessing:", df.shape)

# ── Step 3: Train/Test Split ──────────────────────────────────────────────────
y = df["Heart Attack Risk"].astype(int)
X = df.drop(columns=["Heart Attack Risk"])

# Save feature list for Lambda (Phase 4)
os.makedirs("models", exist_ok=True)
with open("models/feature_list.txt", "w") as f:
    f.write("\n".join(X.columns))
print("Feature list saved → models/feature_list.txt")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# ── Step 4: Train XGBoost ─────────────────────────────────────────────────────
model = xgb.XGBClassifier(
    objective        = "binary:logistic",
    n_estimators     = 100,
    learning_rate    = 0.1,
    max_depth        = 5,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    eval_metric      = "auc",
    use_label_encoder= False,
    random_state     = 42
)
model.fit(X_train, y_train)
print("Model training complete!")

# ── Step 5: Evaluate ──────────────────────────────────────────────────────────
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n--- Model Evaluation ---")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.2f}")
try:
    print(f"AUC Score: {roc_auc_score(y_test, y_proba):.2f}")
except Exception:
    print("AUC Score: N/A (only one class in test set — expected with 20 rows)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ── Step 6: Save Model & Predictions ─────────────────────────────────────────
model.save_model("models/xgboost_heart_model.json")
print("Model saved → models/xgboost_heart_model.json")

preds = X_test.copy()
preds["Heart Attack Risk"] = y_test.values
preds["Risk Score"]        = y_proba
preds["Risk Status"]       = preds["Risk Score"].apply(
    lambda s: "HIGH_RISK" if s >= 0.45 else "LOW_RISK"
)
preds.to_csv("models/local_predictions.csv", index=False)
print("Predictions saved → models/local_predictions.csv")
print("\nDone!")