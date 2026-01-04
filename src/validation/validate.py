"""
Data validation module for medical reports
Validates data quality, ranges, and schema compliance
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.logger import Logger, load_config

logger = Logger.get_logger(__name__)


class DataValidator:
    """Validate medical report data against schema and business rules"""
    
    def __init__(self, schema_path: str = "configs/schema.yaml"):
        self.schema = load_config(schema_path)
        logger.info(f"DataValidator initialized with schema: {schema_path}")
    
    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate DataFrame against expected schema
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, list of errors)
        """
        errors = []
        
        # Check required columns
        expected_columns = []
        for feature in self.schema['features']['numerical']:
            expected_columns.append(feature['name'])
        for feature in self.schema['features']['categorical']:
            expected_columns.append(feature['name'])
        
        missing_columns = set(expected_columns) - set(df.columns)
        if missing_columns:
            errors.append(f"Missing required columns: {missing_columns}")
        
        is_valid = len(errors) == 0
        return is_valid, errors
    
    def validate_numerical_ranges(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Validate numerical features are within acceptable ranges
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (validated DataFrame, validation report)
        """
        report = {
            'total_records': len(df),
            'invalid_records': 0,
            'invalid_features': {}
        }
        
        validated_df = df.copy()
        mask = pd.Series([True] * len(df))
        
        for feature in self.schema['features']['numerical']:
            name = feature['name']
            
            if name not in df.columns:
                continue
            
            min_val = feature.get('min', -np.inf)
            max_val = feature.get('max', np.inf)
            
            # Check range violations
            invalid_mask = (df[name] < min_val) | (df[name] > max_val)
            invalid_count = invalid_mask.sum()
            
            if invalid_count > 0:
                report['invalid_features'][name] = {
                    'count': int(invalid_count),
                    'min_value': float(df[name].min()),
                    'max_value': float(df[name].max()),
                    'expected_min': min_val,
                    'expected_max': max_val
                }
                
                # Mark records as invalid
                mask &= ~invalid_mask
        
        report['invalid_records'] = int((~mask).sum())
        report['valid_records'] = int(mask.sum())
        
        # Filter to valid records only
        validated_df = validated_df[mask].reset_index(drop=True)
        
        logger.info(f"Range validation: {report['valid_records']}/{report['total_records']} records valid")
        
        return validated_df, report
    
    def validate_categorical(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Validate categorical features have allowed values
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (validated DataFrame, validation report)
        """
        report = {
            'total_records': len(df),
            'invalid_records': 0,
            'invalid_features': {}
        }
        
        validated_df = df.copy()
        mask = pd.Series([True] * len(df))
        
        for feature in self.schema['features']['categorical']:
            name = feature['name']
            
            if name not in df.columns:
                continue
            
            allowed_values = feature.get('allowed_values', [])
            
            # Check invalid values
            invalid_mask = ~df[name].isin(allowed_values)
            invalid_count = invalid_mask.sum()
            
            if invalid_count > 0:
                invalid_values = df[name][invalid_mask].unique().tolist()
                report['invalid_features'][name] = {
                    'count': int(invalid_count),
                    'invalid_values': invalid_values,
                    'allowed_values': allowed_values
                }
                
                mask &= ~invalid_mask
        
        report['invalid_records'] = int((~mask).sum())
        report['valid_records'] = int(mask.sum())
        
        validated_df = validated_df[mask].reset_index(drop=True)
        
        logger.info(f"Categorical validation: {report['valid_records']}/{report['total_records']} records valid")
        
        return validated_df, report
    
    def check_missing_values(self, df: pd.DataFrame) -> Dict:
        """
        Check for missing values in the dataset
        
        Args:
            df: DataFrame to check
            
        Returns:
            Dictionary with missing value statistics
        """
        missing_stats = {}
        
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                missing_stats[col] = {
                    'count': int(missing_count),
                    'percentage': float(missing_count / len(df) * 100)
                }
        
        return missing_stats
    
    def detect_outliers(self, df: pd.DataFrame, method: str = 'iqr', 
                       threshold: float = 3.0) -> Dict:
        """
        Detect outliers in numerical features
        
        Args:
            df: DataFrame to check
            method: Detection method ('iqr' or 'zscore')
            threshold: Threshold for outlier detection
            
        Returns:
            Dictionary with outlier statistics
        """
        outlier_stats = {}
        
        for feature in self.schema['features']['numerical']:
            name = feature['name']
            
            if name not in df.columns:
                continue
            
            if method == 'iqr':
                Q1 = df[name].quantile(0.25)
                Q3 = df[name].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = (df[name] < lower_bound) | (df[name] > upper_bound)
            
            elif method == 'zscore':
                z_scores = np.abs((df[name] - df[name].mean()) / df[name].std())
                outliers = z_scores > threshold
            
            outlier_count = outliers.sum()
            if outlier_count > 0:
                outlier_stats[name] = {
                    'count': int(outlier_count),
                    'percentage': float(outlier_count / len(df) * 100)
                }
        
        return outlier_stats
    
    def validate_data(self, df: pd.DataFrame, 
                     strict_mode: bool = False) -> Tuple[pd.DataFrame, Dict]:
        """
        Complete data validation pipeline
        
        Args:
            df: DataFrame to validate
            strict_mode: If True, reject records with any issues
            
        Returns:
            Tuple of (validated DataFrame, validation report)
        """
        logger.info(f"Starting validation for {len(df)} records")
        
        # Initialize report
        report = {
            'input_records': len(df),
            'schema_validation': {},
            'range_validation': {},
            'categorical_validation': {},
            'missing_values': {},
            'outliers': {},
            'output_records': 0
        }
        
        # Schema validation
        schema_valid, schema_errors = self.validate_schema(df)
        report['schema_validation'] = {
            'is_valid': schema_valid,
            'errors': schema_errors
        }
        
        if not schema_valid:
            logger.error(f"Schema validation failed: {schema_errors}")
            if strict_mode:
                raise ValueError(f"Schema validation failed: {schema_errors}")
        
        # Range validation
        validated_df, range_report = self.validate_numerical_ranges(df)
        report['range_validation'] = range_report
        
        # Categorical validation
        validated_df, cat_report = self.validate_categorical(validated_df)
        report['categorical_validation'] = cat_report
        
        # Check missing values
        report['missing_values'] = self.check_missing_values(validated_df)
        
        # Detect outliers (informational only, don't filter)
        report['outliers'] = self.detect_outliers(validated_df)
        
        report['output_records'] = len(validated_df)
        
        logger.info(f"Validation complete: {report['output_records']}/{report['input_records']} records passed")
        
        return validated_df, report


def main():
    """Example usage"""
    validator = DataValidator()
    logger.info("Data validation module ready")


if __name__ == "__main__":
    main()
