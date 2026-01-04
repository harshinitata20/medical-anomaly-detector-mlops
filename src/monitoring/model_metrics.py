"""
Model performance monitoring module
Track metrics, confidence, and performance degradation
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List
import json
from datetime import datetime, timedelta
from collections import deque
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.logger import Logger, load_config

logger = Logger.get_logger(__name__)


class ModelMonitor:
    """Monitor model performance in production"""
    
    def __init__(self, thresholds_path: str = "configs/thresholds.yaml",
                 metrics_log_path: str = "logs/model_metrics.jsonl"):
        self.thresholds = load_config(thresholds_path)
        self.perf_config = self.thresholds['model_performance']
        self.metrics_log_path = Path(metrics_log_path)
        self.metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # In-memory metrics buffer
        self.metrics_buffer = deque(maxlen=1000)
        
        logger.info("ModelMonitor initialized")
    
    def log_prediction(self, prediction: Dict):
        """
        Log a prediction for monitoring
        
        Args:
            prediction: Prediction dictionary with result and confidence
        """
        metrics_entry = {
            'timestamp': datetime.now().isoformat(),
            'prediction': prediction.get('prediction'),
            'confidence': prediction.get('confidence'),
            'model_version': prediction.get('model_version')
        }
        
        # Add to buffer
        self.metrics_buffer.append(metrics_entry)
        
        # Write to file
        with open(self.metrics_log_path, 'a') as f:
            f.write(json.dumps(metrics_entry) + '\n')
    
    def log_predictions_batch(self, predictions: List[Dict]):
        """
        Log multiple predictions
        
        Args:
            predictions: List of prediction dictionaries
        """
        for pred in predictions:
            self.log_prediction(pred)
    
    def get_recent_predictions(self, hours: int = 24) -> List[Dict]:
        """
        Get predictions from the last N hours
        
        Args:
            hours: Number of hours to look back
            
        Returns:
            List of prediction dictionaries
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        recent_predictions = []
        
        # Read from file
        if self.metrics_log_path.exists():
            with open(self.metrics_log_path, 'r') as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        entry_time = datetime.fromisoformat(entry['timestamp'])
                        
                        if entry_time >= cutoff_time:
                            recent_predictions.append(entry)
                    except:
                        continue
        
        return recent_predictions
    
    def calculate_confidence_stats(self, predictions: List[Dict]) -> Dict:
        """
        Calculate confidence statistics
        
        Args:
            predictions: List of predictions
            
        Returns:
            Confidence statistics
        """
        if not predictions:
            return {}
        
        confidences = [p['confidence'] for p in predictions if 'confidence' in p]
        
        if not confidences:
            return {}
        
        stats = {
            'mean_confidence': float(np.mean(confidences)),
            'median_confidence': float(np.median(confidences)),
            'min_confidence': float(np.min(confidences)),
            'max_confidence': float(np.max(confidences)),
            'std_confidence': float(np.std(confidences))
        }
        
        # Confidence buckets
        high_conf = sum(1 for c in confidences if c > 0.9)
        medium_conf = sum(1 for c in confidences if 0.7 <= c <= 0.9)
        low_conf = sum(1 for c in confidences if c < 0.7)
        
        total = len(confidences)
        stats['high_confidence_pct'] = float(high_conf / total * 100)
        stats['medium_confidence_pct'] = float(medium_conf / total * 100)
        stats['low_confidence_pct'] = float(low_conf / total * 100)
        
        return stats
    
    def check_confidence_threshold(self, predictions: List[Dict]) -> Dict:
        """
        Check if low confidence predictions exceed threshold
        
        Args:
            predictions: List of predictions
            
        Returns:
            Alert information
        """
        confidence_stats = self.calculate_confidence_stats(predictions)
        
        if not confidence_stats:
            return {'alert': False}
        
        low_conf_pct = confidence_stats['low_confidence_pct']
        threshold = self.perf_config['low_confidence_alert_threshold'] * 100
        
        alert = low_conf_pct > threshold
        
        return {
            'alert': alert,
            'low_confidence_percentage': low_conf_pct,
            'threshold': threshold,
            'message': f"Low confidence predictions: {low_conf_pct:.1f}% (threshold: {threshold:.1f}%)"
        }
    
    def calculate_prediction_distribution(self, predictions: List[Dict]) -> Dict:
        """
        Calculate distribution of predictions
        
        Args:
            predictions: List of predictions
            
        Returns:
            Prediction distribution statistics
        """
        if not predictions:
            return {}
        
        pred_values = [p['prediction'] for p in predictions if 'prediction' in p]
        
        if not pred_values:
            return {}
        
        unique, counts = np.unique(pred_values, return_counts=True)
        distribution = {str(k): int(v) for k, v in zip(unique, counts)}
        
        total = len(pred_values)
        percentages = {str(k): float(v / total * 100) for k, v in zip(unique, counts)}
        
        return {
            'counts': distribution,
            'percentages': percentages,
            'total_predictions': total
        }
    
    def get_monitoring_report(self, hours: int = 24) -> Dict:
        """
        Generate comprehensive monitoring report
        
        Args:
            hours: Number of hours to analyze
            
        Returns:
            Monitoring report dictionary
        """
        logger.info(f"Generating monitoring report for last {hours} hours")
        
        # Get recent predictions
        predictions = self.get_recent_predictions(hours)
        
        if not predictions:
            return {
                'status': 'no_data',
                'message': f'No predictions found in the last {hours} hours'
            }
        
        # Calculate statistics
        confidence_stats = self.calculate_confidence_stats(predictions)
        confidence_alert = self.check_confidence_threshold(predictions)
        prediction_dist = self.calculate_prediction_distribution(predictions)
        
        # Create report
        report = {
            'timestamp': datetime.now().isoformat(),
            'period_hours': hours,
            'total_predictions': len(predictions),
            'confidence_statistics': confidence_stats,
            'confidence_alert': confidence_alert,
            'prediction_distribution': prediction_dist,
            'status': 'alert' if confidence_alert.get('alert') else 'healthy'
        }
        
        logger.info(f"Monitoring report generated - Status: {report['status']}")
        
        return report
    
    def check_performance_degradation(self, current_metrics: Dict, 
                                     baseline_metrics: Dict) -> Dict:
        """
        Check for performance degradation compared to baseline
        
        Args:
            current_metrics: Current model metrics
            baseline_metrics: Baseline model metrics
            
        Returns:
            Degradation report
        """
        degradation_threshold = self.perf_config['degradation_threshold']
        
        degradation_report = {
            'degradation_detected': False,
            'metrics_comparison': {},
            'recommendations': []
        }
        
        metric_names = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        for metric in metric_names:
            if metric not in current_metrics or metric not in baseline_metrics:
                continue
            
            baseline_value = baseline_metrics[metric]
            current_value = current_metrics[metric]
            
            if baseline_value == 0:
                continue
            
            degradation = (baseline_value - current_value) / baseline_value
            
            degradation_report['metrics_comparison'][metric] = {
                'baseline': baseline_value,
                'current': current_value,
                'degradation_pct': float(degradation * 100),
                'threshold_pct': float(degradation_threshold * 100),
                'degraded': degradation > degradation_threshold
            }
            
            if degradation > degradation_threshold:
                degradation_report['degradation_detected'] = True
                degradation_report['recommendations'].append(
                    f"Performance degradation detected in {metric}: "
                    f"{degradation * 100:.1f}% drop from baseline"
                )
        
        if degradation_report['degradation_detected']:
            degradation_report['recommendations'].append(
                "Consider retraining the model with recent data"
            )
        
        return degradation_report


def main():
    """Example usage"""
    monitor = ModelMonitor()
    logger.info("Model monitoring module ready")


if __name__ == "__main__":
    main()
