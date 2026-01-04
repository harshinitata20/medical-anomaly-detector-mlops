"""
Inference module for making predictions on new medical reports
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Union
import json
from datetime import datetime
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.logger import Logger, load_config
from src.utils.model_utils import ModelRegistry

logger = Logger.get_logger(__name__)


class Predictor:
    """Make predictions on new medical reports with audit logging"""
    
    def __init__(self, model_version: str = None):
        self.model_registry = ModelRegistry()
        self.model_package = None
        self.model_version = None
        self.audit_log_path = Path("logs/audit_predictions.jsonl")
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load model
        self.load_model(model_version)
        
        logger.info(f"Predictor initialized with model version: {self.model_version}")
    
    def load_model(self, version: str = None):
        """
        Load model from registry
        
        Args:
            version: Model version (if None, loads active model)
        """
        try:
            self.model_package = self.model_registry.load_model(version)
            
            if version is None:
                model_info = self.model_registry.get_active_model_info()
                self.model_version = model_info['version']
            else:
                self.model_version = version
            
            logger.info(f"Model loaded: {self.model_version}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def preprocess_input(self, data: Union[pd.DataFrame, Dict, List[Dict]]) -> pd.DataFrame:
        """
        Preprocess input data for prediction
        
        Args:
            data: Input data (DataFrame, dict, or list of dicts)
            
        Returns:
            Preprocessed DataFrame
        """
        # Convert to DataFrame if needed
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = data.copy()
        
        # Ensure required features are present
        expected_features = self.model_package['feature_names']
        
        # Add missing columns with default values
        for feature in expected_features:
            if feature not in df.columns:
                # Check if it's a one-hot encoded feature
                if '_' in feature:
                    df[feature] = 0
                else:
                    logger.warning(f"Missing feature: {feature}, filling with 0")
                    df[feature] = 0
        
        # Select and order features
        df = df[expected_features]
        
        # Handle missing values
        df = df.fillna(df.median())
        
        # Scale features
        scaler = self.model_package['scaler']
        X_scaled = scaler.transform(df)
        
        return X_scaled, df
    
    def predict(self, data: Union[pd.DataFrame, Dict, List[Dict]], 
                include_confidence: bool = True) -> List[Dict]:
        """
        Make predictions on input data
        
        Args:
            data: Input data
            include_confidence: Include confidence scores
            
        Returns:
            List of prediction dictionaries
        """
        # Preprocess
        X_scaled, original_df = self.preprocess_input(data)
        
        # Get model
        model = self.model_package['model']
        
        # Predict
        predictions = model.predict(X_scaled)
        
        # Handle different model types
        algorithm = self.model_package['params']['model']['algorithm']
        
        if algorithm == 'IsolationForest':
            # IsolationForest returns -1 for anomalies, 1 for normal
            predictions = (predictions == -1).astype(int)
            
            # Get anomaly scores for confidence
            if include_confidence:
                scores = model.score_samples(X_scaled)
                # Normalize scores to 0-1 range (confidence)
                confidence = 1 / (1 + np.exp(-scores))
            else:
                confidence = np.ones(len(predictions))
        
        else:
            # For classifiers
            if include_confidence and hasattr(model, 'predict_proba'):
                probas = model.predict_proba(X_scaled)
                confidence = np.max(probas, axis=1)
            else:
                confidence = np.ones(len(predictions))
        
        # Format results
        results = []
        for i, (pred, conf) in enumerate(zip(predictions, confidence)):
            result = {
                'prediction': int(pred),
                'prediction_label': 'Abnormal' if pred == 1 else 'Normal',
                'confidence': float(conf),
                'model_version': self.model_version,
                'timestamp': datetime.now().isoformat()
            }
            
            # Add input data for audit
            if isinstance(data, pd.DataFrame):
                result['input_data'] = original_df.iloc[i].to_dict()
            elif isinstance(data, list):
                result['input_data'] = data[i]
            else:
                result['input_data'] = data
            
            results.append(result)
        
        # Log predictions
        self._audit_log(results)
        
        logger.info(f"Made {len(results)} predictions")
        
        return results
    
    def predict_single(self, report: Dict) -> Dict:
        """
        Make prediction on a single medical report
        
        Args:
            report: Medical report dictionary
            
        Returns:
            Prediction result
        """
        results = self.predict(report)
        return results[0]
    
    def predict_batch(self, reports: List[Dict]) -> List[Dict]:
        """
        Make predictions on a batch of medical reports
        
        Args:
            reports: List of medical report dictionaries
            
        Returns:
            List of prediction results
        """
        return self.predict(reports)
    
    def get_feature_importance(self) -> Dict:
        """
        Get feature importance from model (if available)
        
        Returns:
            Dictionary with feature importance
        """
        model = self.model_package['model']
        
        if hasattr(model, 'feature_importances_'):
            feature_names = self.model_package['feature_names']
            importances = model.feature_importances_
            
            # Sort by importance
            indices = np.argsort(importances)[::-1]
            
            feature_importance = {
                feature_names[i]: float(importances[i])
                for i in indices
            }
            
            return feature_importance
        
        return {}
    
    def _audit_log(self, predictions: List[Dict]):
        """
        Log predictions for audit trail
        
        Args:
            predictions: List of prediction results
        """
        try:
            with open(self.audit_log_path, 'a') as f:
                for pred in predictions:
                    # Create audit entry
                    audit_entry = {
                        'timestamp': pred['timestamp'],
                        'model_version': pred['model_version'],
                        'prediction': pred['prediction'],
                        'confidence': pred['confidence'],
                        'patient_id': pred['input_data'].get('patient_id', 'unknown')
                    }
                    
                    f.write(json.dumps(audit_entry) + '\n')
        except Exception as e:
            logger.error(f"Error writing audit log: {str(e)}")


def main():
    """Example usage"""
    try:
        predictor = Predictor()
        logger.info("Inference module ready")
    except:
        logger.info("Inference module ready (no model loaded yet)")


if __name__ == "__main__":
    main()
