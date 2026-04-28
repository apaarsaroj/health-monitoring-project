# 🫀 Intelligent Health Monitoring & Heart Attack Prediction System

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PySpark](https://img.shields.io/badge/PySpark-4.1.1-orange?logo=apache-spark)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-green)
![AWS](https://img.shields.io/badge/AWS-EMR%20%7C%20SageMaker%20%7C%20Lambda%20%7C%20SNS%20%7C%20Athena-yellow?logo=amazon-aws)
![Status](https://img.shields.io/badge/Status-Simulated%20Locally-orange)

> **End-to-end cloud data pipeline** — from simulated wearable vitals to real-time heart attack risk alerts using AWS EMR, SageMaker, Lambda, SNS, and Athena.

---

## ⚠️ Simulation Notice

> **This project was originally built and deployed on AWS as part of the course _IFT 512 — Advanced Big Data Analytics & AI_ at Arizona State University (ASU).**
>
> The AWS environment (EMR cluster, SageMaker endpoint, Lambda function, SNS topic, and Athena tables) is **no longer active**, as access was tied to the course's AWS account, which has since expired.
>
> This repository **simulates the full pipeline locally** using pandas and XGBoost in place of EMR and SageMaker. All AWS scripts (Phase 2 EMR, Phase 3 SageMaker, Phase 4 Lambda, Phase 5 Athena) are preserved in the repo exactly as they were deployed — they are fully functional and can be re-deployed on any AWS account. The screenshots in this README were captured from the **live AWS run** during the course.

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Local Run (No AWS)](#local-run-no-aws)
- [AWS Run (Full Cloud Pipeline)](#aws-run-full-cloud-pipeline)
- [Screenshots](#screenshots)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Key Design Decisions](#key-design-decisions)

---

## Project Overview

This project simulates a hospital scenario where **20 patients** wear continuous health monitors. Every day their vitals are recorded. At the end of the week:

1. 7-day readings are **aggregated** into weekly averages per patient
2. Aggregated vitals are **joined** with the patient's historical medical record
3. An **XGBoost model** produces a risk score (0–1) for each patient
4. Patients scoring **≥ 0.45** trigger an **SNS email alert** to the care team

### AWS Services Used

| Service | Role |
|---------|------|
| **S3** | Raw data, processed data, model artifacts, predictions |
| **EMR + Spark** | Distributed data processing & feature engineering |
| **SageMaker** | XGBoost training + real-time inference endpoint |
| **Lambda** | Serverless scorer — invokes endpoint, fires alerts |
| **SNS** | Email notification for high-risk patients |
| **Athena** | SQL analytics over S3 prediction results |

---

## Architecture

```
Phase 1           Phase 2              Phase 3            Phase 4        Phase 5
─────────         ────────             ────────            ───────        ───────
Kaggle CSV   →   EMR Spark        →   SageMaker       →   Lambda    →   Athena
+ Simulated       join & aggregate     train XGBoost       invoke         SQL
  Vitals          7-day averages       deploy endpoint     endpoint       queries
(20 patients)     → S3 processed/                         ↓
                                                          SNS Email
                                                        (HIGH_RISK ≥ 0.45)
                                                          ↓
                                                       Predictions → S3
```

> **Local simulation:** Phase 2 runs via `emr_local_pandas.py` (pandas), Phase 3 via `train_model_local.py` (local XGBoost). All other phases require an active AWS account.

---

## Dataset

**Source:** [Heart Attack Prediction Dataset — Kaggle](https://www.kaggle.com/datasets/iamsouravbanerjee/heart-attack-prediction-dataset)

- **8,763** patient records
- Features: Age, Sex, Cholesterol, Blood Pressure, Heart Rate, Diabetes, Family History, Smoking, Obesity, Alcohol Consumption, Exercise Hours Per Week, Diet, Previous Heart Problems, Medication Use, Stress Level, Sedentary Hours Per Day, Income, BMI, Triglycerides, Physical Activity Days Per Week, Sleep Hours Per Day, Country, Continent, Hemisphere

> ⚠️ The CSV is **not included** in this repo (too large). Download it from Kaggle and place it at `sample_data/heart_attack_prediction_dataset.csv`.

---

## Local Run (No AWS)

> These steps reproduce the full pipeline on your local machine using the simulation scripts. No AWS account needed.

### Prerequisites

- Python 3.11+
- Git

### Setup

```bash
git clone https://github.com/YOUR_USERNAME/health-monitoring-project.git
cd health-monitoring-project

python3 -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows

pip install pandas numpy scikit-learn xgboost joblib
```

Place the Kaggle CSV at:
```
sample_data/heart_attack_prediction_dataset.csv
```

---

### Phase 1 — Generate Simulated Wearable Vitals

```bash
python phase1/generate_vitals.py
```

Generates **140 rows** of daily vitals (20 patients × 7 days) and saves to `simulated_vitals.csv`.

```
Generated simulated_vitals.csv
```

---

### Phase 2 — Local Data Processing

```bash
python phase2/emr_local_pandas.py
```

Mirrors the EMR Spark job using pandas. Aggregates 7-day vitals into weekly averages, joins with Kaggle demographics, and drops `Heart Attack Risk` to prevent data leakage.

```
Phase 2 complete!
Saved: sample_data/weekly_aggregated.csv
(20, 25)
```

---

### Phase 3 — Train XGBoost Model

```bash
python phase3/train_model_local.py
```

Re-attaches the label from the Kaggle CSV, preprocesses features, trains XGBoost, and saves the model.

```
Loaded dataset: (20, 25)
After re-attaching label: (20, 26)
Heart Attack Risk distribution: {0: 13, 1: 7}
Train: (16, 23) | Test: (4, 23)
Model training complete!
Model saved → models/xgboost_heart_model.json
Feature list saved → models/feature_list.txt
Predictions saved → models/local_predictions.csv
✅ Phase 3 complete!
```

> **Note on metrics:** With only 20 synthetic patients the AUC score is unreliable — this is expected. The original AWS run on the full 8,763-record Kaggle dataset produced meaningful evaluation scores.

---

## AWS Run (Full Cloud Pipeline)

> These steps require an active AWS account. The scripts below are exactly what was deployed during the course on ASU's AWS environment.

### Step 1 — Upload to S3

```bash
aws s3 cp sample_data/heart_attack_prediction_dataset.csv s3://YOUR-BUCKET/raw/historical/
aws s3 cp simulated_vitals.csv s3://YOUR-BUCKET/raw/simulated/
```

### Step 2 — EMR Spark Job

1. Upload: `aws s3 cp phase2/emr_spark.py s3://YOUR-BUCKET/scripts/`
2. Create EMR cluster (release `emr-7.0.0`, application: Spark)
3. Add Step → Spark → `s3://YOUR-BUCKET/scripts/emr_spark.py`
4. Update S3 paths in `emr_spark.py`:
```python
HIST_PATH = "s3://YOUR-BUCKET/raw/historical/heart_attack_prediction_dataset.csv"
SIM_PATH  = "s3://YOUR-BUCKET/raw/simulated/simulated_vitals.csv"
OUT_PATH  = "s3://YOUR-BUCKET/processed/final-health-dataset-csv"
```

### Step 3 — SageMaker Training & Deployment

Open a SageMaker Notebook and run `phase3/sagemaker_train_deploy.py` cell by cell. Update:
```python
bucket = "YOUR-BUCKET"
region = "us-east-1"
```
Note the **endpoint name** from the output — needed for Phase 4.

### Step 4 — Lambda Deployment

Update `phase4/lambda_function.py`:
```python
ENDPOINT_NAME   = "xgb-heart-attack-endpoint-YYYY-MM-DD-HH-MM-SS"
BUCKET_NAME     = "YOUR-BUCKET"
ALERT_TOPIC_ARN = "arn:aws:sns:us-east-1:ACCOUNT_ID:heart-attack-alerts"
```
Deploy with Python 3.12 runtime, 256 MB memory, 5-min timeout. Attach IAM role with S3 + SageMaker + SNS permissions.

### Step 5 — Athena Queries

Run the DDL in `phase5/athena_queries.sql`. Update `LOCATION` paths, then run any of the 5 analytical queries:
- Top 10 highest-risk patients
- Count above 0.45 threshold
- Average risk by age group
- Sleep hours vs. risk correlation
- Physical activity vs. heart rate vs. risk

---

## Screenshots

> All screenshots below were captured from the **live AWS deployment** during IFT 512 at ASU.

### S1 — Upload Data to S3
![S3 Upload](screenshots/s1_s3_upload.png)

### S2 — EMR Cluster Creation
![EMR Cluster Creation](screenshots/s2_emr_cluster.png)

### S3 — EMR Cluster Running
![EMR Cluster Running](screenshots/s3_emr_cluster_running.png)

### S4 — Processed Data in S3
![Processed Bucket](screenshots/s4_processed_bucket.png)

### S5 — SageMaker Endpoint Live
![SageMaker Endpoint](screenshots/s5_sagemaker_endpoint.png)

### S6 — SNS Alert Topic
![SNS Topic](screenshots/s6_sns_topic.png)

### S7 — Email Alert Received
![SNS Email](screenshots/s7_sns_email.png)

### S8 — Athena Query Results
![Athena Query](screenshots/s8_athena_query.png)

---

## Project Structure

```
health-monitoring-project/
│
├── phase1/
│   └── generate_vitals.py              ← Generates simulated_vitals.csv (20 patients × 7 days)
│
├── phase2/
│   ├── emr_spark.py                    ← AWS EMR PySpark job (cloud)
│   └── emr_local_pandas.py            ← Local pandas equivalent (no AWS needed) ✅ simulated
│
├── phase3/
│   ├── train_model_local.py           ← Local XGBoost training & evaluation ✅ simulated
│   └── sagemaker_train_deploy.py      ← AWS SageMaker training & endpoint deployment
│
├── phase4/
│   └── lambda_function.py             ← AWS Lambda: score patients + SNS alerts
│
├── phase5/
│   └── athena_queries.sql             ← Athena DDL + 5 analytical SQL queries
│
├── sample_data/
│   └── heart_attack_prediction_dataset.csv   ← Download from Kaggle (not in repo)
│
├── models/                            ← Auto-created by Phase 3
│   ├── xgboost_heart_model.json
│   ├── feature_list.txt
│   └── local_predictions.csv
│
├── screenshots/                       ← Live AWS run screenshots (captured during course)
│   ├── s1_s3_upload.png
│   ├── s2_emr_cluster.png
│   ├── s3_emr_cluster_running.png
│   ├── s4_processed_bucket.png
│   ├── s5_sagemaker_endpoint.png
│   ├── s6_sns_topic.png
│   ├── s7_sns_email.png
│   └── s8_athena_query.png
│
├── .gitignore
└── README.md
```

---

## Technologies Used

| Tool | Version | Role |
|------|---------|------|
| Python | 3.11 | Core language |
| PySpark | 4.1.1 | Distributed processing (EMR) |
| XGBoost | 3.2.0 | ML classifier |
| scikit-learn | latest | Preprocessing & metrics |
| pandas | latest | Local data processing |
| numpy | latest | Numerical operations |
| AWS S3 | — | Data lake storage |
| AWS EMR | 7.0.0 | Spark cluster |
| AWS SageMaker | — | Model training & deployment |
| AWS Lambda | Python 3.12 | Serverless inference |
| AWS SNS | — | Email alerting |
| AWS Athena | — | SQL analytics |

---

## Key Design Decisions

**Why two Phase 2 scripts?**
`emr_spark.py` runs on AWS EMR with YARN and reads S3 URIs. `emr_local_pandas.py` mirrors identical logic using pandas for local simulation without a cluster.

**Why re-attach the label in Phase 3?**
Phase 2 intentionally drops `Heart Attack Risk` before the join to prevent data leakage — the model shouldn't see the answer as an input feature. Phase 3 re-attaches it separately using `Patient ID` as the key, which is the correct ML pattern.

**Why a 0.45 risk threshold (not 0.5)?**
In healthcare, missing a true positive (false negative) is more dangerous than a false alarm. A lower threshold increases recall at the cost of some precision — the right tradeoff for clinical alerting.

**Why XGBoost?**
It handles missing values natively, works well with mixed data types, and is available as a SageMaker built-in container — enabling fast cloud training without custom Docker images.

---

## Author

**Apaar Saroj**
Ira A. Fulton Schools of Engineering, Arizona State University
IFT 512 — Advanced Big Data Analytics & AI | Prof. Durgesh Sharma

---

*Originally deployed on AWS as part of a graduate course at ASU. Now simulated locally for portfolio purposes. Built with too many AWS console tabs open and a lot of coffee ☕*
# health-monitoring-project
