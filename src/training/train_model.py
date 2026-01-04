"""
Model training module for medical anomaly detection
Supports multiple algorithms and hyperparameter tuning
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.logger import Logger, load_config, get_timestamp
from src.utils.model_utils import ModelRegistry

logger = Logger.get_logger(__name__)


class ModelTrainer:
    """Train anomaly detection models for medical reports"""
    
    def __init__(self, params_path: str = "configs/params.yaml"):
        self.params = load_config(params_path)
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.model_registry = ModelRegistry(
            self.params['model_versioning']['registry_path']
        )
        logger.info("ModelTrainer initialized")
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features for training
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        # Separate features and target
        target_col = 'is_abnormal'
        
        # Identify feature columns
        numerical_cols = []
        categorical_cols = []
        
        # Get from data
        for col in df.columns:
            if col in [target_col, 'patient_id', 'report_date', 'hospital_id']:
                continue
            if df[col].dtype in ['int64', 'float64']:
                numerical_cols.append(col)
            else:
                categorical_cols.append(col)
        
        logger.info(f"Features: {len(numerical_cols)} numerical, {len(categorical_cols)} categorical")
        
        # Prepare feature matrix
        X = df[numerical_cols + categorical_cols].copy()
        
        # One-hot encode categorical features
        if categorical_cols:
            X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        
        # Handle target
        if target_col in df.columns:
            y = df[target_col]
        else:
            # No labels - unsupervised mode
            y = None
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def preprocess_data(self, X: pd.DataFrame) -> np.ndarray:
        """
        Preprocess features (scaling, etc.)
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Preprocessed feature array
        """
        # Handle missing values
        strategy = self.params['preprocessing']['handle_missing']['strategy']
        if strategy == 'median':
            X = X.fillna(X.median())
        elif strategy == 'mean':
            X = X.fillna(X.mean())
        elif strategy == 'drop':
            X = X.dropna()
        
        # Scaling
        scaling_method = self.params['preprocessing']['scaling']['method']
        
        if self.scaler is None:
            if scaling_method == 'standard':
                self.scaler = StandardScaler()
            elif scaling_method == 'minmax':
                self.scaler = MinMaxScaler()
            else:
                self.scaler = StandardScaler()
            
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def create_model(self) -> Any:
        """
        Create model based on configuration
        
        Returns:
            Configured model instance
        """
        algorithm = self.params['model']['algorithm']
        
        if algorithm == 'IsolationForest':
            params = self.params['model']['isolation_forest']
            model = IsolationForest(**params)
            logger.info("Created IsolationForest model")
        
        elif algorithm == 'RandomForest':
            params = self.params['model']['random_forest']
            model = RandomForestClassifier(**params)
            logger.info("Created RandomForestClassifier model")
        
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        
        return model
    
    def train(self, X: pd.DataFrame, y: pd.Series = None) -> Dict:
        """
        Train the model
        
        Args:
            X: Feature DataFrame
            y: Target Series (optional for unsupervised)
            
        Returns:
            Training metrics
        """
        logger.info(f"Starting training with {len(X)} samples")
        
        # Preprocess
        X_processed = self.preprocess_data(X)
        
        # Create model
        self.model = self.create_model()
        algorithm = self.params['model']['algorithm']
        
        # Train
        if y is not None:
            # Supervised training
            self.model.fit(X_processed, y)
            
            # Cross-validation if enabled (skip for IsolationForest)
            if (self.params['training']['cross_validation']['enabled'] and 
                algorithm != 'IsolationForest'):
                n_folds = self.params['training']['cross_validation']['n_folds']
                cv_scores = cross_val_score(self.model, X_processed, y, cv=n_folds)
                logger.info(f"Cross-validation scores: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
        else:
            # Unsupervised training
            self.model.fit(X_processed)
        
        logger.info("Training completed")
        
        return {
            'algorithm': self.params['model']['algorithm'],
            'n_samples': len(X),
            'n_features': X_processed.shape[1]
        }
    
    def save_model(self, metrics: Dict, model_name: str = "anomaly_detector") -> str:
        """
        Save trained model with versioning
        
        Args:
            metrics: Model performance metrics
            model_name: Base name for the model
            
        Returns:
            Model version identifier
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        # Package model components
        model_package = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'params': self.params
        }
        
        # Save to registry
        version = self.model_registry.save_model(
            model=model_package,
            model_name=model_name,
            metrics=metrics,
            params=self.params['model']
        )
        
        # Set as active
        self.model_registry.set_active_model(version)
        
        logger.info(f"Model saved with version: {version}")
        
        return version
    
    def load_model(self, version: str = None):
        """
        Load a model from registry
        
        Args:
            version: Model version (if None, loads active model)
        """
        model_package = self.model_registry.load_model(version)
        
        self.model = model_package['model']
        self.scaler = model_package['scaler']
        self.feature_names = model_package['feature_names']
        
        logger.info(f"Model loaded: {version if version else 'active'}")


def main():
    """Example usage"""
    trainer = ModelTrainer()
    logger.info("Model training module ready")


if __name__ == "__main__":
    main()
