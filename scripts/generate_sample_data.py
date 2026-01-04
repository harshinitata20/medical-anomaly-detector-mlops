"""
Generate synthetic medical report data for testing
Creates realistic medical data with both normal and abnormal cases
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import argparse
from pathlib import Path


def generate_patient_id(i):
    """Generate patient ID"""
    return f"P{str(i).zfill(6)}"


def generate_medical_data(n_samples=1000, abnormal_rate=0.15):
    """
    Generate synthetic medical report data
    
    Args:
        n_samples: Number of samples to generate
        abnormal_rate: Proportion of abnormal cases
        
    Returns:
        DataFrame with medical data
    """
    np.random.seed(42)
    
    # Calculate number of abnormal cases
    n_abnormal = int(n_samples * abnormal_rate)
    n_normal = n_samples - n_abnormal
    
    data = []
    
    # Generate normal cases
    for i in range(n_normal):
        gender = np.random.choice(['Male', 'Female'])
        age = np.random.randint(18, 80)
        
        # Normal ranges with some variation
        record = {
            'patient_id': generate_patient_id(i),
            'report_date': (datetime.now() - timedelta(days=np.random.randint(0, 365))).strftime('%Y-%m-%d %H:%M:%S'),
            'age': age,
            'gender': gender,
            'report_type': np.random.choice(['Routine', 'Follow-up', 'Pre-surgery']),
            
            # Blood parameters - normal ranges
            'hemoglobin': np.random.normal(15.0 if gender == 'Male' else 13.5, 1.0),
            'glucose': np.random.normal(90, 10),
            'cholesterol_total': np.random.normal(180, 20),
            'cholesterol_ldl': np.random.normal(90, 15),
            'cholesterol_hdl': np.random.normal(55, 10),
            'triglycerides': np.random.normal(100, 25),
            
            # Blood cell counts - normal ranges
            'wbc_count': np.random.normal(7500, 1500),
            'rbc_count': np.random.normal(5.0 if gender == 'Male' else 4.5, 0.3),
            'platelet_count': np.random.normal(250000, 50000),
            
            # Vital signs - normal ranges
            'systolic_bp': np.random.normal(120, 10),
            'diastolic_bp': np.random.normal(80, 8),
            
            # Kidney & liver function - normal ranges
            'creatinine': np.random.normal(1.0, 0.2),
            'alt': np.random.normal(25, 10),
            'ast': np.random.normal(22, 8),
            
            # Label
            'is_abnormal': 0
        }
        
        data.append(record)
    
    # Generate abnormal cases
    for i in range(n_normal, n_samples):
        gender = np.random.choice(['Male', 'Female'])
        age = np.random.randint(18, 80)
        
        # Create abnormalities by randomly selecting which parameters to make abnormal
        abnormal_params = np.random.choice(
            ['hemoglobin', 'glucose', 'cholesterol', 'bp', 'kidney', 'liver'],
            size=np.random.randint(1, 4),
            replace=False
        )
        
        record = {
            'patient_id': generate_patient_id(i),
            'report_date': (datetime.now() - timedelta(days=np.random.randint(0, 365))).strftime('%Y-%m-%d %H:%M:%S'),
            'age': age,
            'gender': gender,
            'report_type': np.random.choice(['Routine', 'Emergency', 'Follow-up']),
            
            # Start with normal values
            'hemoglobin': np.random.normal(15.0 if gender == 'Male' else 13.5, 1.0),
            'glucose': np.random.normal(90, 10),
            'cholesterol_total': np.random.normal(180, 20),
            'cholesterol_ldl': np.random.normal(90, 15),
            'cholesterol_hdl': np.random.normal(55, 10),
            'triglycerides': np.random.normal(100, 25),
            'wbc_count': np.random.normal(7500, 1500),
            'rbc_count': np.random.normal(5.0 if gender == 'Male' else 4.5, 0.3),
            'platelet_count': np.random.normal(250000, 50000),
            'systolic_bp': np.random.normal(120, 10),
            'diastolic_bp': np.random.normal(80, 8),
            'creatinine': np.random.normal(1.0, 0.2),
            'alt': np.random.normal(25, 10),
            'ast': np.random.normal(22, 8),
            'is_abnormal': 1
        }
        
        # Introduce abnormalities
        if 'hemoglobin' in abnormal_params:
            # Anemia or polycythemia
            record['hemoglobin'] = np.random.choice([
                np.random.uniform(5, 10),  # Low (anemia)
                np.random.uniform(19, 22)  # High
            ])
        
        if 'glucose' in abnormal_params:
            # Diabetes or hypoglycemia
            record['glucose'] = np.random.choice([
                np.random.uniform(40, 65),   # Low
                np.random.uniform(150, 400)  # High (diabetes)
            ])
        
        if 'cholesterol' in abnormal_params:
            record['cholesterol_total'] = np.random.uniform(220, 350)
            record['cholesterol_ldl'] = np.random.uniform(130, 200)
            record['triglycerides'] = np.random.uniform(200, 500)
        
        if 'bp' in abnormal_params:
            # Hypertension or hypotension
            if np.random.random() > 0.5:
                record['systolic_bp'] = np.random.uniform(140, 200)
                record['diastolic_bp'] = np.random.uniform(90, 120)
            else:
                record['systolic_bp'] = np.random.uniform(70, 90)
                record['diastolic_bp'] = np.random.uniform(40, 60)
        
        if 'kidney' in abnormal_params:
            record['creatinine'] = np.random.uniform(2.0, 8.0)
        
        if 'liver' in abnormal_params:
            record['alt'] = np.random.uniform(80, 500)
            record['ast'] = np.random.uniform(70, 400)
        
        data.append(record)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Shuffle the data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic medical data')
    parser.add_argument('--output', type=str, default='data/raw/medical_data.csv',
                       help='Output file path')
    parser.add_argument('--samples', type=int, default=1000,
                       help='Number of samples to generate')
    parser.add_argument('--abnormal-rate', type=float, default=0.15,
                       help='Proportion of abnormal cases (0-1)')
    
    args = parser.parse_args()
    
    # Generate data
    print(f"Generating {args.samples} medical records...")
    df = generate_medical_data(n_samples=args.samples, abnormal_rate=args.abnormal_rate)
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    # Print summary
    print(f"\n✓ Data generation complete!")
    print(f"  Total records: {len(df)}")
    print(f"  Normal cases: {(df['is_abnormal'] == 0).sum()}")
    print(f"  Abnormal cases: {(df['is_abnormal'] == 1).sum()}")
    print(f"  Abnormal rate: {(df['is_abnormal'] == 1).sum() / len(df) * 100:.1f}%")
    print(f"\n  Output saved to: {output_path}")
    
    # Show sample
    print("\nSample records:")
    print(df.head())


if __name__ == "__main__":
    main()
