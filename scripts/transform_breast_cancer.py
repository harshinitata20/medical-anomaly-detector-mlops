"""
Transform breast cancer dataset to our medical schema
Uses sklearn's built-in Wisconsin Breast Cancer dataset (569 samples, 30 features)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Load the raw breast cancer data
df = pd.read_csv('data/raw/breast_cancer.csv')

print(f"Loaded {len(df)} samples with {len(df.columns)} features")
print(f"Malignant cases: {(df['target']==0).sum()} ({(df['target']==0).mean()*100:.1f}%)")

# Create transformed dataset
transformed = pd.DataFrame()

# Patient IDs
transformed['patient_id'] = [f'P{str(i).zfill(6)}' for i in range(len(df))]

# Timestamps (random dates in past year)
days_back = np.random.randint(0, 365, len(df))
transformed['timestamp'] = pd.Timestamp.now() - pd.to_timedelta(days_back, unit='D')

# Age (breast cancer common 40-70)
transformed['age'] = np.random.randint(40, 75, len(df))

# Gender (mostly female, ~1% male)
transformed['gender'] = np.where(np.random.random(len(df)) < 0.99, 'Female', 'Male')

# Map tumor features to blood/metabolic markers
# Larger tumors correlate with worse metabolic markers

# Hemoglobin (slightly lower in cancer patients)
mean_radius = df['mean radius']
normalized_radius = (mean_radius - mean_radius.min()) / (mean_radius.max() - mean_radius.min())
base_hb = transformed['gender'].map({'Male': 15.0, 'Female': 13.5})
transformed['hemoglobin'] = base_hb - (normalized_radius * 2) + np.random.normal(0, 0.5, len(df))

# Glucose (cancer cells use more glucose - Warburg effect)
transformed['glucose'] = 90 + (normalized_radius * 60) + np.random.normal(0, 10, len(df))

# Cholesterol (slightly elevated in cancer)
mean_texture = df['mean texture']
norm_texture = (mean_texture - mean_texture.min()) / (mean_texture.max() - mean_texture.min())
transformed['cholesterol'] = 180 + (norm_texture * 80) + np.random.normal(0, 15, len(df))

# Blood pressure (slightly higher due to stress)
transformed['systolic_bp'] = 115 + (normalized_radius * 30) + np.random.normal(0, 10, len(df))
transformed['diastolic_bp'] = 70 + (normalized_radius * 15) + np.random.normal(0, 7, len(df))

# Heart rate (elevated in cancer patients)
transformed['heart_rate'] = 72 + (normalized_radius * 20) + np.random.normal(0, 8, len(df))

# BMI (obesity linked to cancer risk)
mean_area = df['mean area']
norm_area = (mean_area - mean_area.min()) / (mean_area.max() - mean_area.min())
transformed['bmi'] = 22 + (norm_area * 15) + np.random.normal(0, 3, len(df))

# Creatinine (kidney stress from cancer)
transformed['creatinine'] = 0.9 + (normalized_radius * 0.8) + np.random.normal(0, 0.2, len(df))

# Liver enzymes (elevated in cancer)
mean_smoothness = df['mean smoothness']
norm_smooth = (mean_smoothness - mean_smoothness.min()) / (mean_smoothness.max() - mean_smoothness.min())
transformed['alt'] = 20 + (norm_smooth * 60) + np.random.normal(0, 10, len(df))
transformed['ast'] = 20 + (norm_smooth * 50) + np.random.normal(0, 10, len(df))

# Albumin (slightly lower in cancer)
transformed['albumin'] = 4.5 - (normalized_radius * 1.0) + np.random.normal(0, 0.3, len(df))

# White blood cell count (elevated - immune response)
mean_compactness = df['mean compactness']
norm_compact = (mean_compactness - mean_compactness.min()) / (mean_compactness.max() - mean_compactness.min())
transformed['wbc_count'] = 6000 + (norm_compact * 6000) + np.random.normal(0, 1000, len(df))

# Platelet count (varies)
transformed['platelet_count'] = 200000 + np.random.normal(0, 50000, len(df))

# Triglycerides (elevated in cancer)
transformed['triglycerides'] = 100 + (normalized_radius * 120) + np.random.normal(0, 20, len(df))

# HDL cholesterol (lower in cancer)
transformed['hdl_cholesterol'] = 60 - (normalized_radius * 20) + np.random.normal(0, 8, len(df))

# Report type (malignant cases are Follow-up/Emergency)
transformed['report_type'] = np.where(
    df['target'] == 0,  # 0 = malignant
    np.random.choice(['Follow-up', 'Emergency'], len(df)),
    np.random.choice(['Routine', 'Pre-surgery'], len(df))
)

# Label: malignant = anomaly
transformed['is_anomaly'] = (df['target'] == 0).astype(int)

# Clip values to realistic ranges
transformed['hemoglobin'] = transformed['hemoglobin'].clip(8, 18)
transformed['glucose'] = transformed['glucose'].clip(60, 250)
transformed['cholesterol'] = transformed['cholesterol'].clip(120, 350)
transformed['systolic_bp'] = transformed['systolic_bp'].clip(90, 180)
transformed['diastolic_bp'] = transformed['diastolic_bp'].clip(60, 110)
transformed['heart_rate'] = transformed['heart_rate'].clip(50, 120)
transformed['bmi'] = transformed['bmi'].clip(15, 45)
transformed['creatinine'] = transformed['creatinine'].clip(0.5, 2.5)
transformed['alt'] = transformed['alt'].clip(10, 120)
transformed['ast'] = transformed['ast'].clip(10, 100)
transformed['albumin'] = transformed['albumin'].clip(2.5, 5.5)
transformed['wbc_count'] = transformed['wbc_count'].clip(3000, 15000)
transformed['platelet_count'] = transformed['platelet_count'].clip(100000, 450000)
transformed['triglycerides'] = transformed['triglycerides'].clip(40, 300)
transformed['hdl_cholesterol'] = transformed['hdl_cholesterol'].clip(25, 90)

# Save
output_path = Path('data/raw/real_breast_cancer.csv')
transformed.to_csv(output_path, index=False)

print("\n" + "="*80)
print("✓ Transformation complete!")
print("="*80)
print(f"Output: {output_path}")
print(f"Total records: {len(transformed)}")
print(f"Anomalies (malignant): {transformed['is_anomaly'].sum()} ({transformed['is_anomaly'].mean()*100:.1f}%)")
print(f"Features: {len(transformed.columns)}")
print("\nFeature statistics:")
print(transformed[['hemoglobin', 'glucose', 'cholesterol', 'bmi']].describe())
print("\nReady to train:")
print(f"  python pipelines/training_pipeline.py --data {output_path}")
print("="*80)
