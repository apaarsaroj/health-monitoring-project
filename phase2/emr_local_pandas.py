import pandas as pd

hist = pd.read_csv('sample_data/heart_attack_prediction_dataset.csv')
sim = pd.read_csv('sample_data/simulated_vitals.csv')

agg = sim.groupby('Patient ID').agg(
    Heart_Rate=('Heart Rate', 'mean'),
    AvgBP_Systolic=('BP_Systolic', 'mean'),
    AvgBP_Diastolic=('BP_Diastolic', 'mean'),
    Sleep=('Sleep Hours Per Day', 'mean'),
    Activity=('Physical Activity Per day', 'sum')
).reset_index()

agg['Heart Rate'] = agg['Heart_Rate'].round(0)
agg['Blood Pressure'] = (
    agg['AvgBP_Systolic'].astype(int).astype(str) + '/' +
    agg['AvgBP_Diastolic'].astype(int).astype(str)
)
agg['Sleep Hours Per Day'] = agg['Sleep'].round(2)
agg['Physical Activity Days Per Week'] = agg['Activity'].astype(int)

agg = agg[
    ['Patient ID', 'Heart Rate', 'Blood Pressure',
     'Sleep Hours Per Day', 'Physical Activity Days Per Week']
]

hist_clean = hist.drop(
    columns=[
        'Heart Rate',
        'Blood Pressure',
        'Sleep Hours Per Day',
        'Physical Activity Days Per Week',
        'Heart Attack Risk'
    ],
    errors='ignore'
)

final = agg.merge(hist_clean, on='Patient ID', how='left')
final.to_csv('sample_data/weekly_aggregated.csv', index=False)

print('Phase 2 complete!')
print('Saved: sample_data/weekly_aggregated.csv')
print(final.head())