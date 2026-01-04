"""
Data drift detection module
Monitors for changes in data distribution over time
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
from scipy import stats
import json
from datetime import datetime
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.logger import Logger, load_config

logger = Logger.get_logger(__name__)


class DriftDetector:
    """Detect data drift in medical reports"""
    
    def __init__(self, thresholds_path: str = "configs/thresholds.yaml",
                 reference_data_path: str = "data/drift_samples"):
        self.thresholds = load_config(thresholds_path)
        self.reference_data_path = Path(reference_data_path)
        self.reference_data_path.mkdir(parents=True, exist_ok=True)
        
        self.drift_config = self.thresholds['data_drift']
        logger.info("DriftDetector initialized")
    
    def save_reference_data(self, df: pd.DataFrame, name: str = "reference"):
        """
        Save reference data distribution for future drift checks
        
        Args:
            df: Reference DataFrame
            name: Name for the reference data
        """
        filepath = self.reference_data_path / f"{name}.csv"
        df.to_csv(filepath, index=False)
        
        # Save statistics (only for numerical columns, exclude identifiers)
        stats_filepath = self.reference_data_path / f"{name}_stats.json"
        # Get only numerical columns, excluding identifiers like patient_id and timestamp
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df_numerical = df[numerical_cols]
        
        stats_dict = {
            'mean': df_numerical.mean().to_dict(),
            'std': df_numerical.std().to_dict(),
            'min': df_numerical.min().to_dict(),
            'max': df_numerical.max().to_dict(),
            'timestamp': datetime.now().isoformat()
        }
        
        with open(stats_filepath, 'w') as f:
            json.dump(stats_dict, f, indent=2)
        
        logger.info(f"Reference data saved: {filepath}")
    
    def load_reference_data(self, name: str = "reference") -> pd.DataFrame:
        """
        Load reference data
        
        Args:
            name: Name of the reference data
            
        Returns:
            Reference DataFrame
        """
        filepath = self.reference_data_path / f"{name}.csv"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Reference data not found: {filepath}")
        
        return pd.read_csv(filepath)
    
    def kolmogorov_smirnov_test(self, reference: np.ndarray, 
                                current: np.ndarray) -> Tuple[float, float]:
        """
        Perform Kolmogorov-Smirnov test for drift detection
        
        Args:
            reference: Reference data distribution
            current: Current data distribution
            
        Returns:
            Tuple of (statistic, p_value)
        """
        statistic, p_value = stats.ks_2samp(reference, current)
        return float(statistic), float(p_value)
    
    def population_stability_index(self, reference: np.ndarray, 
                                   current: np.ndarray, bins: int = 10) -> float:
        """
        Calculate Population Stability Index (PSI)
        
        Args:
            reference: Reference data distribution
            current: Current data distribution
            bins: Number of bins for discretization
            
        Returns:
            PSI value
        """
        # Create bins based on reference data
        breakpoints = np.linspace(reference.min(), reference.max(), bins + 1)
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf
        
        # Calculate distributions
        ref_counts = np.histogram(reference, bins=breakpoints)[0]
        cur_counts = np.histogram(current, bins=breakpoints)[0]
        
        # Avoid division by zero
        ref_percents = (ref_counts + 1) / (len(reference) + bins)
        cur_percents = (cur_counts + 1) / (len(current) + bins)
        
        # Calculate PSI
        psi = np.sum((cur_percents - ref_percents) * np.log(cur_percents / ref_percents))
        
        return float(psi)
    
    def detect_feature_drift(self, reference_df: pd.DataFrame, 
                            current_df: pd.DataFrame) -> Dict:
        """
        Detect drift for each feature
        
        Args:
            reference_df: Reference DataFrame
            current_df: Current DataFrame
            
        Returns:
            Dictionary with drift results per feature
        """
        drift_results = {}
        test_method = self.drift_config['statistical_test']
        p_value_threshold = self.drift_config['p_value_threshold']
        
        # Get numerical columns
        numerical_cols = reference_df.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if col not in current_df.columns:
                continue
            
            ref_data = reference_df[col].dropna().values
            cur_data = current_df[col].dropna().values
            
            if len(ref_data) == 0 or len(cur_data) == 0:
                continue
            
            # Perform statistical test
            if test_method == 'ks':
                statistic, p_value = self.kolmogorov_smirnov_test(ref_data, cur_data)
                drift_detected = p_value < p_value_threshold
            
            # Calculate PSI
            psi = self.population_stability_index(ref_data, cur_data)
            psi_thresholds = self.drift_config['psi']
            
            if psi < psi_thresholds['no_change']:
                psi_status = 'no_change'
            elif psi < psi_thresholds['moderate_change']:
                psi_status = 'moderate_change'
            else:
                psi_status = 'significant_change'
            
            drift_results[col] = {
                'test_statistic': statistic if test_method == 'ks' else None,
                'p_value': p_value if test_method == 'ks' else None,
                'drift_detected': drift_detected if test_method == 'ks' else psi_status == 'significant_change',
                'psi': psi,
                'psi_status': psi_status,
                'reference_mean': float(np.mean(ref_data)),
                'current_mean': float(np.mean(cur_data)),
                'reference_std': float(np.std(ref_data)),
                'current_std': float(np.std(cur_data))
            }
        
        return drift_results
    
    def check_drift(self, current_df: pd.DataFrame, 
                   reference_name: str = "reference") -> Dict:
        """
        Check for drift against reference data
        
        Args:
            current_df: Current data to check
            reference_name: Name of reference data to compare against
            
        Returns:
            Comprehensive drift report
        """
        logger.info("Starting drift detection")
        
        # Load reference data
        try:
            reference_df = self.load_reference_data(reference_name)
        except FileNotFoundError:
            logger.warning(f"Reference data not found: {reference_name}")
            return {
                'drift_detected': False,
                'message': 'No reference data available'
            }
        
        # Detect drift per feature
        feature_drift = self.detect_feature_drift(reference_df, current_df)
        
        # Calculate overall drift
        total_features = len(feature_drift)
        drifted_features = sum(1 for v in feature_drift.values() if v['drift_detected'])
        drift_ratio = drifted_features / total_features if total_features > 0 else 0
        
        drift_threshold = self.drift_config['drift_feature_threshold']
        overall_drift_detected = drift_ratio > drift_threshold
        
        # Create report
        report = {
            'timestamp': datetime.now().isoformat(),
            'reference_name': reference_name,
            'total_features_checked': total_features,
            'drifted_features_count': drifted_features,
            'drift_ratio': float(drift_ratio),
            'drift_threshold': drift_threshold,
            'overall_drift_detected': overall_drift_detected,
            'feature_drift': feature_drift,
            'recommendation': self._get_recommendation(overall_drift_detected, drift_ratio)
        }
        
        logger.info(f"Drift detection complete - Overall drift: {overall_drift_detected}")
        
        return report
    
    def _get_recommendation(self, drift_detected: bool, drift_ratio: float) -> str:
        """
        Get recommendation based on drift detection results
        
        Args:
            drift_detected: Whether drift was detected
            drift_ratio: Ratio of drifted features
            
        Returns:
            Recommendation string
        """
        if not drift_detected:
            return "No significant drift detected. Continue monitoring."
        elif drift_ratio < 0.5:
            return "Moderate drift detected. Consider retraining the model."
        else:
            return "Significant drift detected. Model retraining recommended immediately."


def main():
    """Example usage"""
    detector = DriftDetector()
    logger.info("Data drift detection module ready")


if __name__ == "__main__":
    main()
