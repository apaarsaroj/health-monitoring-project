"""
Phase 1: Generate simulated_vitals.csv
Run from project root: python phase1/generate_simulated_vitals.py
Output: sample_data/simulated_vitals.csv
"""
import pandas as pd
import random
import time
import os

random.seed(int(time.time()))  # different values each run (realistic)

# Load real patient IDs from the historical dataset
hist_df = pd.read_csv("sample_data/heart_attack_prediction_dataset.csv")
patient_ids = hist_df["Patient ID"].sample(20, random_state=42).tolist()

print(f"Using {len(patient_ids)} real patient IDs from historical dataset")
print(f"IDs: {patient_ids}")

records = []
for pid in patient_ids:
    for i in range(7):
        records.append({
            "Patient ID":                pid,
            "Heart Rate":                random.randint(60, 110),
            "BP_Systolic":               random.randint(100, 170),
            "BP_Diastolic":              random.randint(60, 120),
            "Sleep Hours Per Day":       round(random.uniform(3, 9), 1),
            "Physical Activity Per day": random.randint(0, 1),
            "Timestamp":                 int(time.time()) + i * 86400
        })

df = pd.DataFrame(records)
os.makedirs("sample_data", exist_ok=True)
df.to_csv("sample_data/simulated_vitals.csv", index=False)

print(f"\n✅ Generated sample_data/simulated_vitals.csv")
print(f"   Rows: {len(df)} (20 patients x 7 days)")
print(f"   Columns: {list(df.columns)}")
print(f"\nPreview (first 7 rows — one patient):")
print(df.head(7).to_string(index=False))
