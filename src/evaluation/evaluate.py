"""
Model evaluation module
Calculate metrics and generate evaluation reports
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import json
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.logger import Logger, get_timestamp

logger = Logger.get_logger(__name__)


class ModelEvaluator:
    """Evaluate model performance with comprehensive metrics"""
    
    def __init__(self):
        logger.info("ModelEvaluator initialized")
    
    def evaluate_classification(self, y_true: np.ndarray, y_pred: np.ndarray,
                               y_proba: np.ndarray = None) -> Dict:
        """
        Evaluate classification model performance
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        metrics['precision'] = float(precision_score(y_true, y_pred, average='binary', zero_division=0))
        metrics['recall'] = float(recall_score(y_true, y_pred, average='binary', zero_division=0))
        metrics['f1_score'] = float(f1_score(y_true, y_pred, average='binary', zero_division=0))
        
        # ROC AUC if probabilities available
        if y_proba is not None:
            try:
                metrics['roc_auc'] = float(roc_auc_score(y_true, y_proba))
            except:
                metrics['roc_auc'] = None
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = {
            'true_negative': int(cm[0, 0]) if cm.shape == (2, 2) else 0,
            'false_positive': int(cm[0, 1]) if cm.shape == (2, 2) else 0,
            'false_negative': int(cm[1, 0]) if cm.shape == (2, 2) else 0,
            'true_positive': int(cm[1, 1]) if cm.shape == (2, 2) else 0
        }
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        metrics['classification_report'] = report
        
        logger.info(f"Evaluation metrics - Accuracy: {metrics['accuracy']:.3f}, "
                   f"F1: {metrics['f1_score']:.3f}")
        
        return metrics
    
    def evaluate_anomaly_detection(self, y_true: np.ndarray, 
                                   anomaly_scores: np.ndarray) -> Dict:
        """
        Evaluate anomaly detection performance
        
        Args:
            y_true: True labels (1 for anomaly, 0 for normal)
            anomaly_scores: Anomaly scores from model
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Convert anomaly scores to predictions
        # For IsolationForest: -1 = anomaly, 1 = normal
        y_pred = (anomaly_scores == -1).astype(int)
        
        metrics = self.evaluate_classification(y_true, y_pred)
        
        # Add anomaly-specific metrics
        metrics['anomaly_rate'] = float(y_pred.sum() / len(y_pred))
        metrics['true_anomaly_rate'] = float(y_true.sum() / len(y_true))
        
        return metrics
    
    def calculate_prediction_confidence(self, y_proba: np.ndarray) -> Dict:
        """
        Calculate confidence statistics for predictions
        
        Args:
            y_proba: Prediction probabilities
            
        Returns:
            Dictionary with confidence statistics
        """
        confidence_stats = {
            'mean_confidence': float(np.mean(y_proba)),
            'median_confidence': float(np.median(y_proba)),
            'min_confidence': float(np.min(y_proba)),
            'max_confidence': float(np.max(y_proba)),
            'std_confidence': float(np.std(y_proba))
        }
        
        # Confidence buckets
        high_conf = (y_proba > 0.9).sum()
        medium_conf = ((y_proba >= 0.7) & (y_proba <= 0.9)).sum()
        low_conf = (y_proba < 0.7).sum()
        
        total = len(y_proba)
        confidence_stats['high_confidence_pct'] = float(high_conf / total * 100)
        confidence_stats['medium_confidence_pct'] = float(medium_conf / total * 100)
        confidence_stats['low_confidence_pct'] = float(low_conf / total * 100)
        
        return confidence_stats
    
    def generate_evaluation_report(self, metrics: Dict, 
                                   output_path: str = None) -> str:
        """
        Generate comprehensive evaluation report
        
        Args:
            metrics: Evaluation metrics dictionary
            output_path: Path to save report (optional)
            
        Returns:
            Formatted report string
        """
        report_lines = [
            "=" * 80,
            "MODEL EVALUATION REPORT",
            "=" * 80,
            f"Timestamp: {get_timestamp()}",
            "",
            "PERFORMANCE METRICS:",
            "-" * 80,
            f"Accuracy:  {metrics.get('accuracy', 0):.4f}",
            f"Precision: {metrics.get('precision', 0):.4f}",
            f"Recall:    {metrics.get('recall', 0):.4f}",
            f"F1 Score:  {metrics.get('f1_score', 0):.4f}",
        ]
        
        if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
            report_lines.append(f"ROC AUC:   {metrics['roc_auc']:.4f}")
        
        report_lines.extend([
            "",
            "CONFUSION MATRIX:",
            "-" * 80,
        ])
        
        cm = metrics.get('confusion_matrix', {})
        if cm:
            report_lines.extend([
                f"True Negative:  {cm.get('true_negative', 0)}",
                f"False Positive: {cm.get('false_positive', 0)}",
                f"False Negative: {cm.get('false_negative', 0)}",
                f"True Positive:  {cm.get('true_positive', 0)}",
            ])
        
        report_lines.append("=" * 80)
        
        report_text = "\n".join(report_lines)
        
        # Save to file if path provided
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Evaluation report saved to: {output_path}")
        
        return report_text
    
    def save_metrics(self, metrics: Dict, output_path: str):
        """
        Save metrics to JSON file
        
        Args:
            metrics: Metrics dictionary
            output_path: Path to save JSON file
        """
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Metrics saved to: {output_path}")
    
    def compare_models(self, metrics_list: list, model_names: list) -> pd.DataFrame:
        """
        Compare multiple models side by side
        
        Args:
            metrics_list: List of metrics dictionaries
            model_names: List of model names
            
        Returns:
            DataFrame with comparison
        """
        comparison_data = []
        
        for name, metrics in zip(model_names, metrics_list):
            row = {
                'Model': name,
                'Accuracy': metrics.get('accuracy', 0),
                'Precision': metrics.get('precision', 0),
                'Recall': metrics.get('recall', 0),
                'F1 Score': metrics.get('f1_score', 0),
                'ROC AUC': metrics.get('roc_auc', 0)
            }
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        logger.info("Model comparison completed")
        
        return comparison_df


def main():
    """Example usage"""
    evaluator = ModelEvaluator()
    logger.info("Model evaluation module ready")


if __name__ == "__main__":
    main()
