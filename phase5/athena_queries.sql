-- DDL for Processed Vitals Data
CREATE EXTERNAL TABLE IF NOT EXISTS heart_attack_processed_data (
  `Patient ID` string,
  `Heart Rate` double,
  `Sleep Hours Per Day` double,
  `Physical Activity Days Per Week` int,
  `Blood Pressure` string,
  `Age` int,
  `Sex` string,
  `Cholesterol` double,
  `Diabetes` int,
  `Family History` int,
  `Smoking` int,
  `Obesity` int,
  `Alcohol Consumption` double,
  `Exercise Hours Per Week` double,
  `Diet` string,
  `Previous Heart Problems` int,
  `Medication Use` int,
  `Stress Level` int,
  `Sedentary Hours Per Day` double,
  `Income` bigint,
  `BMI` double,
  `Triglycerides` int,
  `Country` string,
  `Continent` string,
  `Hemisphere` string
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES (
  "separatorChar" = ",",
  "quoteChar"     = "\""
)
LOCATION 's3://healthcare-project-data-apaar/processed/final_health_dataset_csv/'
TBLPROPERTIES ('skip.header.line.count'='1');

-- Verify:
SELECT COUNT(*) FROM heart_attack_processed_data;


-- DDL for Predictions Data
CREATE EXTERNAL TABLE IF NOT EXISTS heart_attack_predictions (
  `Patient ID` string,
  `Heart Attack Risk` double,
  `Risk_Status` string,
  `ScoredAt` string
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES (
  "separatorChar" = ",",
  "quoteChar"     = "\""
)
LOCATION 's3://healthcare-project-data-apaar/predictions/'
TBLPROPERTIES ('skip.header.line.count'='1');

-- Verify:
SELECT COUNT(*) FROM heart_attack_predictions;


-- d. Who are the highest-risk patients and what are their other features?
SELECT
  p."Patient ID" AS patient_id,
  p."Heart Attack Risk" AS predicted_risk,
  p.Risk_Status,
  from_iso8601_timestamp(p.ScoredAt) AS scored_at,
  d.Age,
  d.Sex,
  d."Cholesterol",
  d."Blood Pressure",
  d.Country
FROM heart_attack_predictions p
LEFT JOIN heart_attack_processed_data d
  ON p."Patient ID" = d."Patient ID"
ORDER BY p."Heart Attack Risk" DESC
LIMIT 200;


-- e. How many patients exceed the alert threshold (> 0.45)?
SELECT
  COUNT(*) AS high_risk_count
FROM heart_attack_predictions
WHERE "Heart Attack Risk" > 0.45;


-- f. Which age groups have higher average predicted risk?
SELECT
  CASE
    WHEN d.Age < 30              THEN '20-29'
    WHEN d.Age BETWEEN 30 AND 39 THEN '30-39'
    WHEN d.Age BETWEEN 40 AND 49 THEN '40-49'
    WHEN d.Age BETWEEN 50 AND 59 THEN '50-59'
    WHEN d.Age BETWEEN 60 AND 69 THEN '60-69'
    ELSE '70+'
  END AS age_group,
  ROUND(AVG(p."Heart Attack Risk"), 3) AS avg_predicted_risk,
  COUNT(*) AS patients
FROM heart_attack_predictions p
JOIN heart_attack_processed_data d
  ON p."Patient ID" = d."Patient ID"
GROUP BY
  CASE
    WHEN d.Age < 30              THEN '20-29'
    WHEN d.Age BETWEEN 30 AND 39 THEN '30-39'
    WHEN d.Age BETWEEN 40 AND 49 THEN '40-49'
    WHEN d.Age BETWEEN 50 AND 59 THEN '50-59'
    WHEN d.Age BETWEEN 60 AND 69 THEN '60-69'
    ELSE '70+'
  END
ORDER BY age_group;


-- g. Is shorter sleep associated with higher predicted risk?
SELECT
  FLOOR(d."Sleep Hours Per Day") AS sleep_hours_floor,
  ROUND(AVG(d."Sleep Hours Per Day"), 2) AS avg_sleep,
  ROUND(AVG(p."Heart Attack Risk"), 3) AS avg_predicted_risk,
  COUNT(*) AS patients
FROM heart_attack_predictions p
JOIN heart_attack_processed_data d
  ON p."Patient ID" = d."Patient ID"
GROUP BY FLOOR(d."Sleep Hours Per Day")
ORDER BY sleep_hours_floor;


-- h. How does physical activity correlate with heart rate and predicted risk?
SELECT
  ROUND(AVG(d."Physical Activity Days Per Week"), 2) AS avg_activity_days,
  ROUND(AVG(d."Heart Rate"), 1) AS avg_heart_rate,
  ROUND(AVG(p."Heart Attack Risk"), 3) AS avg_predicted_risk
FROM heart_attack_predictions p
JOIN heart_attack_processed_data d
  ON p."Patient ID" = d."Patient ID";