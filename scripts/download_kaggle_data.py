"""
Download and process Kaggle medical datasets for anomaly detection

Supports multiple medical datasets:
1. Heart Disease Dataset (UCI)
2. Diabetes Health Indicators
3. Stroke Prediction Dataset

Usage:
    python scripts/download_kaggle_data.py --dataset heart --output data/raw/kaggle_data.csv
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class KaggleDataDownloader:
    """Download and process Kaggle medical datasets"""
    
    DATASETS = {
        'heart': {
            'name': 'Heart Disease UCI',
            'kaggle_id': 'ronitf/heart-disease-uci',
            'file': 'heart.csv',
            'description': 'Heart disease dataset with 14 medical attributes'
        },
        'diabetes': {
            'name': 'Diabetes Health Indicators',
            'kaggle_id': 'alexteboul/diabetes-health-indicators-dataset',
            'file': 'diabetes_012_health_indicators_BRFSS2015.csv',
            'description': 'CDC diabetes health indicators with 21 features'
        },
        'stroke': {
            'name': 'Stroke Prediction Dataset',
            'kaggle_id': 'fedesoriano/stroke-prediction-dataset',
            'file': 'healthcare-dataset-stroke-data.csv',
            'description': 'Stroke prediction with 11 clinical features'
        }
    }
    
    def __init__(self):
        self.logger = logger
        
    def check_kaggle_credentials(self):
        """Check if Kaggle API credentials are configured"""
        kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
        if not kaggle_json.exists():
            self.logger.error("Kaggle credentials not found!")
            self.logger.info("Please follow these steps:")
            self.logger.info("1. Go to https://www.kaggle.com/settings")
            self.logger.info("2. Scroll to 'API' section and click 'Create New Token'")
            self.logger.info("3. This will download kaggle.json")
            self.logger.info(f"4. Place it in: {Path.home() / '.kaggle'}")
            return False
        return True
    
    def download_dataset(self, dataset_key: str, output_dir: str = 'data/raw/kaggle'):
        """Download dataset from Kaggle"""
        if dataset_key not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_key}. Choose from: {list(self.DATASETS.keys())}")
        
        if not self.check_kaggle_credentials():
            raise RuntimeError("Kaggle credentials not configured")
        
        dataset_info = self.DATASETS[dataset_key]
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Downloading {dataset_info['name']}...")
        self.logger.info(f"Dataset: {dataset_info['kaggle_id']}")
        
        try:
            import kaggle
            
            # Download dataset
            kaggle.api.dataset_download_files(
                dataset_info['kaggle_id'],
                path=output_path,
                unzip=True
            )
            
            csv_file = output_path / dataset_info['file']
            if csv_file.exists():
                self.logger.info(f"✓ Downloaded successfully: {csv_file}")
                return str(csv_file)
            else:
                # Try to find any CSV in the directory
                csv_files = list(output_path.glob('*.csv'))
                if csv_files:
                    self.logger.warning(f"Expected file not found, using: {csv_files[0]}")
                    return str(csv_files[0])
                else:
                    raise FileNotFoundError(f"No CSV files found in {output_path}")
                
        except ImportError:
            self.logger.error("Kaggle package not installed!")
            self.logger.info("Install with: pip install kaggle")
            raise
        except Exception as e:
            self.logger.error(f"Failed to download dataset: {e}")
            raise
    
    def transform_heart_disease(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform heart disease dataset to our schema"""
        self.logger.info("Transforming heart disease dataset...")
        
        # Create synthetic patient IDs
        df['patient_id'] = [f'P{str(i).zfill(6)}' for i in range(len(df))]
        
        # Generate timestamps (random dates in past year)
        days_back = np.random.randint(0, 365, len(df))
        df['timestamp'] = pd.Timestamp.now() - pd.to_timedelta(days_back, unit='D')
        
        # Age: Use actual age (already in dataset)
        if 'age' not in df.columns:
            df['age'] = np.random.randint(30, 80, len(df))
        
        # Gender: Map sex (1=male, 0=female)
        df['gender'] = df.get('sex', np.random.randint(0, 2, len(df))).map({1: 'Male', 0: 'Female'})
        
        # Hemoglobin: Estimate from other features
        base_hb = df['gender'].map({'Male': 15.0, 'Female': 13.5})
        df['hemoglobin'] = base_hb + np.random.normal(0, 1.5, len(df))
        
        # Glucose: Use fasting blood sugar (fbs) or synthesize
        if 'fbs' in df.columns:
            df['glucose'] = np.where(df['fbs'] == 1, 
                                     np.random.uniform(126, 200, len(df)),
                                     np.random.uniform(70, 125, len(df)))
        else:
            df['glucose'] = np.random.uniform(70, 140, len(df))
        
        # Cholesterol: Use chol if available
        if 'chol' in df.columns:
            df['cholesterol'] = df['chol']
        else:
            df['cholesterol'] = np.random.uniform(150, 280, len(df))
        
        # Blood Pressure: Use trestbps (resting BP) or map
        if 'trestbps' in df.columns:
            df['systolic_bp'] = df['trestbps']
            df['diastolic_bp'] = df['trestbps'] * 0.6 + np.random.normal(0, 5, len(df))
        else:
            df['systolic_bp'] = np.random.uniform(100, 160, len(df))
            df['diastolic_bp'] = np.random.uniform(60, 100, len(df))
        
        # Heart Rate: Use thalach (max heart rate) or synthesize
        if 'thalach' in df.columns:
            df['heart_rate'] = df['thalach'] * 0.7  # Convert max to resting
        else:
            df['heart_rate'] = np.random.uniform(60, 100, len(df))
        
        # BMI: Calculate or estimate
        df['bmi'] = 20 + np.random.exponential(4, len(df))
        df['bmi'] = df['bmi'].clip(15, 45)
        
        # Creatinine: Estimate based on age and gender
        base_creat = df['gender'].map({'Male': 1.1, 'Female': 0.9})
        df['creatinine'] = base_creat + np.random.normal(0, 0.3, len(df))
        
        # Liver enzymes (ALT, AST): Estimate
        df['alt'] = np.random.uniform(10, 60, len(df))
        df['ast'] = np.random.uniform(10, 55, len(df))
        
        # Albumin: Normal range with some variation
        df['albumin'] = np.random.uniform(3.5, 5.0, len(df))
        
        # Blood counts
        df['wbc_count'] = np.random.uniform(4000, 11000, len(df))
        df['platelet_count'] = np.random.uniform(150000, 400000, len(df))
        
        # Lipids
        df['triglycerides'] = np.random.uniform(50, 200, len(df))
        df['hdl_cholesterol'] = np.random.uniform(35, 80, len(df))
        
        # Report type: Based on target (heart disease presence)
        if 'target' in df.columns:
            df['report_type'] = df['target'].map({
                0: 'Routine',
                1: 'Follow-up'
            })
            # Use target as label (1 = has disease = anomaly)
            df['is_anomaly'] = df['target']
        else:
            df['report_type'] = np.random.choice(['Routine', 'Follow-up', 'Pre-surgery'], len(df))
            df['is_anomaly'] = 0
        
        # Select required columns
        required_cols = [
            'patient_id', 'timestamp', 'age', 'gender',
            'hemoglobin', 'glucose', 'cholesterol',
            'systolic_bp', 'diastolic_bp', 'heart_rate', 'bmi',
            'creatinine', 'alt', 'ast', 'albumin',
            'wbc_count', 'platelet_count', 'triglycerides', 'hdl_cholesterol',
            'report_type', 'is_anomaly'
        ]
        
        result_df = df[required_cols].copy()
        
        self.logger.info(f"✓ Transformed {len(result_df)} records")
        self.logger.info(f"  Anomalies (heart disease): {result_df['is_anomaly'].sum()} ({result_df['is_anomaly'].mean()*100:.1f}%)")
        
        return result_df
    
    def transform_diabetes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform diabetes dataset to our schema"""
        self.logger.info("Transforming diabetes dataset...")
        
        # Create patient IDs
        df['patient_id'] = [f'P{str(i).zfill(6)}' for i in range(len(df))]
        
        # Timestamps
        days_back = np.random.randint(0, 365, len(df))
        df['timestamp'] = pd.Timestamp.now() - pd.to_timedelta(days_back, unit='D')
        
        # Age: Map from age category if available
        if 'Age' in df.columns:
            # Age is categorical (1-13), convert to actual age
            df['age'] = df['Age'] * 5 + 20  # Rough conversion
        else:
            df['age'] = np.random.randint(25, 80, len(df))
        
        # Gender: Use Sex if available, else random
        if 'Sex' in df.columns:
            df['gender'] = df['Sex'].map({1: 'Male', 0: 'Female'})
        else:
            df['gender'] = np.random.choice(['Male', 'Female'], len(df))
        
        # BMI: Use BMI if available
        if 'BMI' in df.columns:
            df['bmi'] = df['BMI']
        else:
            df['bmi'] = np.random.uniform(18, 40, len(df))
        
        # Blood Pressure: Use HighBP indicator
        if 'HighBP' in df.columns:
            df['systolic_bp'] = np.where(df['HighBP'] == 1,
                                         np.random.uniform(140, 180, len(df)),
                                         np.random.uniform(100, 135, len(df)))
        else:
            df['systolic_bp'] = np.random.uniform(100, 160, len(df))
        df['diastolic_bp'] = df['systolic_bp'] * 0.65 + np.random.normal(0, 5, len(df))
        
        # Glucose: Use HighChol as proxy
        if 'HighChol' in df.columns:
            df['glucose'] = np.where(df['HighChol'] == 1,
                                     np.random.uniform(126, 250, len(df)),
                                     np.random.uniform(70, 125, len(df)))
        else:
            df['glucose'] = np.random.uniform(70, 200, len(df))
        
        # Cholesterol
        if 'HighChol' in df.columns:
            df['cholesterol'] = np.where(df['HighChol'] == 1,
                                         np.random.uniform(240, 350, len(df)),
                                         np.random.uniform(150, 239, len(df)))
        else:
            df['cholesterol'] = np.random.uniform(150, 280, len(df))
        
        # Other features - synthesize based on diabetes status
        has_diabetes = df.get('Diabetes_012', 0) > 0
        
        # Hemoglobin (lower in diabetes due to complications)
        base_hb = df['gender'].map({'Male': 15.0, 'Female': 13.5})
        df['hemoglobin'] = np.where(has_diabetes,
                                     base_hb - np.random.uniform(0, 2, len(df)),
                                     base_hb + np.random.normal(0, 1, len(df)))
        
        # Heart rate
        df['heart_rate'] = np.random.uniform(60, 100, len(df))
        
        # Kidney function (worse with diabetes)
        df['creatinine'] = np.where(has_diabetes,
                                     np.random.uniform(1.0, 2.5, len(df)),
                                     np.random.uniform(0.7, 1.3, len(df)))
        
        # Liver enzymes
        df['alt'] = np.random.uniform(10, 80, len(df))
        df['ast'] = np.random.uniform(10, 70, len(df))
        df['albumin'] = np.random.uniform(3.2, 5.0, len(df))
        
        # Blood counts
        df['wbc_count'] = np.random.uniform(4000, 11000, len(df))
        df['platelet_count'] = np.random.uniform(150000, 400000, len(df))
        
        # Lipids
        df['triglycerides'] = np.where(has_diabetes,
                                       np.random.uniform(150, 300, len(df)),
                                       np.random.uniform(50, 200, len(df)))
        df['hdl_cholesterol'] = np.where(has_diabetes,
                                         np.random.uniform(30, 50, len(df)),
                                         np.random.uniform(40, 80, len(df)))
        
        # Report type
        df['report_type'] = np.where(has_diabetes, 'Follow-up', 'Routine')
        
        # Label: diabetes as anomaly
        if 'Diabetes_012' in df.columns:
            df['is_anomaly'] = (df['Diabetes_012'] > 0).astype(int)
        else:
            df['is_anomaly'] = 0
        
        # Select columns
        required_cols = [
            'patient_id', 'timestamp', 'age', 'gender',
            'hemoglobin', 'glucose', 'cholesterol',
            'systolic_bp', 'diastolic_bp', 'heart_rate', 'bmi',
            'creatinine', 'alt', 'ast', 'albumin',
            'wbc_count', 'platelet_count', 'triglycerides', 'hdl_cholesterol',
            'report_type', 'is_anomaly'
        ]
        
        result_df = df[required_cols].copy()
        
        self.logger.info(f"✓ Transformed {len(result_df)} records")
        self.logger.info(f"  Anomalies (diabetes): {result_df['is_anomaly'].sum()} ({result_df['is_anomaly'].mean()*100:.1f}%)")
        
        return result_df
    
    def transform_stroke(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform stroke dataset to our schema"""
        self.logger.info("Transforming stroke dataset...")
        
        # Use existing patient IDs or create new
        if 'id' in df.columns:
            df['patient_id'] = 'P' + df['id'].astype(str).str.zfill(6)
        else:
            df['patient_id'] = [f'P{str(i).zfill(6)}' for i in range(len(df))]
        
        # Timestamps
        days_back = np.random.randint(0, 365, len(df))
        df['timestamp'] = pd.Timestamp.now() - pd.to_timedelta(days_back, unit='D')
        
        # Age and gender already in dataset
        df['age'] = df['age'].fillna(df['age'].median())
        df['gender'] = df['gender'].map({'Male': 'Male', 'Female': 'Female', 'Other': 'Male'})
        
        # BMI
        df['bmi'] = df['bmi'].fillna(df['bmi'].median())
        
        # Glucose
        df['glucose'] = df['avg_glucose_level'].fillna(df['avg_glucose_level'].median())
        
        # Blood pressure (hypertension indicator)
        has_hypertension = df['hypertension'] == 1
        df['systolic_bp'] = np.where(has_hypertension,
                                     np.random.uniform(140, 180, len(df)),
                                     np.random.uniform(100, 135, len(df)))
        df['diastolic_bp'] = df['systolic_bp'] * 0.65 + np.random.normal(0, 5, len(df))
        
        # Cholesterol (estimate from heart disease)
        has_heart_disease = df['heart_disease'] == 1
        df['cholesterol'] = np.where(has_heart_disease,
                                     np.random.uniform(240, 320, len(df)),
                                     np.random.uniform(150, 240, len(df)))
        
        # Hemoglobin
        base_hb = df['gender'].map({'Male': 15.0, 'Female': 13.5})
        df['hemoglobin'] = base_hb + np.random.normal(0, 1.5, len(df))
        
        # Heart rate
        df['heart_rate'] = np.random.uniform(60, 100, len(df))
        
        # Kidney and liver markers
        df['creatinine'] = np.random.uniform(0.7, 1.5, len(df))
        df['alt'] = np.random.uniform(10, 70, len(df))
        df['ast'] = np.random.uniform(10, 60, len(df))
        df['albumin'] = np.random.uniform(3.5, 5.0, len(df))
        
        # Blood counts
        df['wbc_count'] = np.random.uniform(4000, 11000, len(df))
        df['platelet_count'] = np.random.uniform(150000, 400000, len(df))
        
        # Lipids
        df['triglycerides'] = np.random.uniform(50, 250, len(df))
        df['hdl_cholesterol'] = np.random.uniform(35, 80, len(df))
        
        # Report type
        df['report_type'] = np.where(df['stroke'] == 1, 'Emergency', 'Routine')
        
        # Label: stroke as anomaly
        df['is_anomaly'] = df['stroke']
        
        # Select columns
        required_cols = [
            'patient_id', 'timestamp', 'age', 'gender',
            'hemoglobin', 'glucose', 'cholesterol',
            'systolic_bp', 'diastolic_bp', 'heart_rate', 'bmi',
            'creatinine', 'alt', 'ast', 'albumin',
            'wbc_count', 'platelet_count', 'triglycerides', 'hdl_cholesterol',
            'report_type', 'is_anomaly'
        ]
        
        result_df = df[required_cols].copy()
        
        self.logger.info(f"✓ Transformed {len(result_df)} records")
        self.logger.info(f"  Anomalies (stroke): {result_df['is_anomaly'].sum()} ({result_df['is_anomaly'].mean()*100:.1f}%)")
        
        return result_df
    
    def process_dataset(self, dataset_key: str, output_file: str, sample_size: int = None):
        """Download and transform Kaggle dataset"""
        self.logger.info("=" * 80)
        self.logger.info(f"Processing Kaggle Dataset: {self.DATASETS[dataset_key]['name']}")
        self.logger.info("=" * 80)
        
        # Download
        raw_csv = self.download_dataset(dataset_key)
        
        # Load
        self.logger.info(f"Loading dataset from: {raw_csv}")
        df = pd.read_csv(raw_csv)
        self.logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
        
        # Sample if requested
        if sample_size and sample_size < len(df):
            self.logger.info(f"Sampling {sample_size} records...")
            df = df.sample(n=sample_size, random_state=42)
        
        # Transform based on dataset type
        if dataset_key == 'heart':
            transformed_df = self.transform_heart_disease(df)
        elif dataset_key == 'diabetes':
            transformed_df = self.transform_diabetes(df)
        elif dataset_key == 'stroke':
            transformed_df = self.transform_stroke(df)
        else:
            raise ValueError(f"No transformer for dataset: {dataset_key}")
        
        # Save
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        transformed_df.to_csv(output_path, index=False)
        
        self.logger.info("=" * 80)
        self.logger.info(f"✓ Dataset processed successfully!")
        self.logger.info(f"  Output file: {output_path}")
        self.logger.info(f"  Total records: {len(transformed_df)}")
        self.logger.info(f"  Anomaly rate: {transformed_df['is_anomaly'].mean()*100:.1f}%")
        self.logger.info(f"  Features: {len(transformed_df.columns)}")
        self.logger.info("=" * 80)
        
        return str(output_path)


def main():
    parser = argparse.ArgumentParser(description='Download and process Kaggle medical datasets')
    parser.add_argument('--dataset', type=str, default='heart',
                       choices=['heart', 'diabetes', 'stroke'],
                       help='Dataset to download (default: heart)')
    parser.add_argument('--output', type=str, default='data/raw/kaggle_heart_disease.csv',
                       help='Output CSV file path')
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Sample size (default: use all records)')
    parser.add_argument('--list', action='store_true',
                       help='List available datasets')
    
    args = parser.parse_args()
    
    downloader = KaggleDataDownloader()
    
    if args.list:
        print("\nAvailable Kaggle Medical Datasets:")
        print("=" * 80)
        for key, info in downloader.DATASETS.items():
            print(f"\nDataset: {key}")
            print(f"  Name: {info['name']}")
            print(f"  Description: {info['description']}")
            print(f"  Kaggle ID: {info['kaggle_id']}")
        print("=" * 80)
        return
    
    try:
        output_file = downloader.process_dataset(args.dataset, args.output, args.sample_size)
        print(f"\n✓ Ready to train! Run:")
        print(f"  python pipelines/training_pipeline.py --data {output_file}")
    except Exception as e:
        logger.error(f"Failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
