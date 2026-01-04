"""
Retraining Pipeline
Triggered by drift detection or performance degradation
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.ingestion.ingest import DataIngestion
from src.validation.validate import DataValidator
from src.training.train_model import ModelTrainer
from src.evaluation.evaluate import ModelEvaluator
from src.monitoring.data_drift import DriftDetector
from src.monitoring.model_metrics import ModelMonitor
from src.utils.logger import Logger, load_config, get_timestamp

logger = Logger.get_logger(__name__)


class RetrainingPipeline:
    """Automated retraining pipeline with trigger checks"""
    
    def __init__(self):
        self.ingestion = DataIngestion()
        self.validator = DataValidator()
        self.trainer = ModelTrainer()
        self.evaluator = ModelEvaluator()
        self.drift_detector = DriftDetector()
        self.monitor = ModelMonitor()
        
        # Load thresholds
        self.thresholds = load_config("configs/thresholds.yaml")
        self.retraining_config = self.thresholds['retraining_triggers']
        
        logger.info("RetrainingPipeline initialized")
    
    def check_triggers(self, current_data_path: str = None) -> dict:
        """
        Check if retraining should be triggered
        
        Args:
            current_data_path: Path to current data for drift check
            
        Returns:
            Dictionary with trigger status and reasons
        """
        logger.info("Checking retraining triggers...")
        
        triggers_met = []
        trigger_details = {}
        
        if not self.retraining_config['auto_retrain']:
            return {
                'should_retrain': False,
                'reason': 'Auto-retraining is disabled'
            }
        
        # Check each trigger condition
        for condition in self.retraining_config['conditions']:
            condition_type = condition['type']
            
            if not condition.get('enabled', True):
                continue
            
            # Drift detection trigger
            if condition_type == 'drift_detected' and current_data_path:
                try:
                    current_df = self.ingestion.ingest_data(current_data_path)
                    drift_report = self.drift_detector.check_drift(current_df)
                    
                    if drift_report.get('overall_drift_detected'):
                        triggers_met.append('drift_detected')
                        trigger_details['drift'] = drift_report
                        logger.info("✓ Drift trigger activated")
                except Exception as e:
                    logger.warning(f"Could not check drift: {str(e)}")
            
            # Performance degradation trigger
            elif condition_type == 'performance_degradation':
                # This would require actual production metrics
                # For now, we'll skip it in the automated check
                logger.info("Skipping performance degradation check (requires production metrics)")
            
            # Time-based trigger
            elif condition_type == 'time_based':
                # This would require tracking last training time
                # For now, we'll skip it
                logger.info("Skipping time-based check (requires training history)")
        
        should_retrain = len(triggers_met) > 0
        
        result = {
            'should_retrain': should_retrain,
            'triggers_met': triggers_met,
            'trigger_details': trigger_details,
            'recommendation': 'Proceed with retraining' if should_retrain else 'No retraining needed'
        }
        
        logger.info(f"Trigger check complete - Should retrain: {should_retrain}")
        
        return result
    
    def run(self, new_data_path: str, check_triggers_first: bool = True) -> dict:
        """
        Run the retraining pipeline
        
        Args:
            new_data_path: Path to new training data
            check_triggers_first: Whether to check triggers before retraining
            
        Returns:
            Dictionary with pipeline results
        """
        logger.info("=" * 80)
        logger.info("STARTING RETRAINING PIPELINE")
        logger.info("=" * 80)
        
        results = {
            'pipeline_start': get_timestamp(),
            'data_path': new_data_path,
            'trigger_check': None,
            'stages': {}
        }
        
        # Check triggers if requested
        if check_triggers_first:
            trigger_result = self.check_triggers(new_data_path)
            results['trigger_check'] = trigger_result
            
            if not trigger_result['should_retrain']:
                logger.info("No retraining triggers met. Skipping retraining.")
                results['status'] = 'skipped'
                results['reason'] = 'No triggers met'
                return results
        
        try:
            # Stage 1: Data Ingestion
            logger.info("\n[STAGE 1/7] Data Ingestion")
            df = self.ingestion.ingest_data(new_data_path)
            results['stages']['ingestion'] = {
                'status': 'success',
                'records': len(df)
            }
            logger.info(f"✓ Ingested {len(df)} records")
            
            # Stage 2: Data Validation
            logger.info("\n[STAGE 2/7] Data Validation")
            validated_df, validation_report = self.validator.validate_data(df)
            results['stages']['validation'] = {
                'status': 'success',
                'valid_records': validation_report['output_records']
            }
            logger.info(f"✓ Validated {validation_report['output_records']} records")
            
            # Stage 3: Load Old Model for Comparison
            logger.info("\n[STAGE 3/7] Loading Previous Model")
            old_trainer = ModelTrainer()
            try:
                old_trainer.load_model()
                old_model_info = old_trainer.model_registry.get_active_model_info()
                old_metrics = old_model_info.get('metrics', {})
                logger.info(f"✓ Loaded previous model: {old_model_info['version']}")
            except:
                old_metrics = None
                logger.warning("No previous model found for comparison")
            
            # Stage 4: Train New Model
            logger.info("\n[STAGE 4/7] Training New Model")
            new_trainer = ModelTrainer()
            X, y = new_trainer.prepare_features(validated_df)
            training_info = new_trainer.train(X, y)
            results['stages']['training'] = {
                'status': 'success',
                **training_info
            }
            logger.info(f"✓ New model trained")
            
            # Stage 5: Evaluate New Model
            logger.info("\n[STAGE 5/7] Evaluating New Model")
            X_processed = new_trainer.preprocess_data(X)
            y_pred = new_trainer.model.predict(X_processed)
            
            if training_info['algorithm'] == 'IsolationForest':
                y_pred = (y_pred == -1).astype(int)
            
            if y is not None:
                new_metrics = self.evaluator.evaluate_classification(y.values, y_pred)
            else:
                new_metrics = {'n_samples': len(X)}
            
            results['stages']['evaluation'] = {
                'status': 'success',
                'metrics': new_metrics
            }
            logger.info(f"✓ New model evaluated")
            
            # Stage 6: Compare Models
            logger.info("\n[STAGE 6/7] Comparing Models")
            if old_metrics and 'f1_score' in new_metrics and 'f1_score' in old_metrics:
                improvement = new_metrics['f1_score'] - old_metrics['f1_score']
                results['stages']['comparison'] = {
                    'status': 'success',
                    'old_f1': old_metrics['f1_score'],
                    'new_f1': new_metrics['f1_score'],
                    'improvement': improvement,
                    'should_deploy': improvement >= 0
                }
                logger.info(f"✓ Model comparison - Improvement: {improvement:.4f}")
            else:
                results['stages']['comparison'] = {
                    'status': 'success',
                    'should_deploy': True,
                    'reason': 'No previous model or insufficient metrics for comparison'
                }
                logger.info("✓ No comparison baseline available, will deploy new model")
            
            # Stage 7: Deploy New Model
            logger.info("\n[STAGE 7/7] Deploying New Model")
            should_deploy = results['stages']['comparison']['should_deploy']
            
            if should_deploy:
                version = new_trainer.save_model(new_metrics, model_name="medical_anomaly_detector")
                
                # Save new reference data
                self.drift_detector.save_reference_data(
                    validated_df, 
                    name=f"reference_{get_timestamp()}"
                )
                
                results['stages']['deployment'] = {
                    'status': 'success',
                    'model_version': version,
                    'deployed': True
                }
                logger.info(f"✓ New model deployed: {version}")
            else:
                results['stages']['deployment'] = {
                    'status': 'skipped',
                    'deployed': False,
                    'reason': 'New model did not improve performance'
                }
                logger.info("✗ New model not deployed (no improvement)")
            
            results['status'] = 'success'
            results['pipeline_end'] = get_timestamp()
            
            logger.info("\n" + "=" * 80)
            logger.info("RETRAINING PIPELINE COMPLETED")
            logger.info("=" * 80)
            
        except Exception as e:
            logger.error(f"Retraining pipeline failed: {str(e)}")
            results['status'] = 'failed'
            results['error'] = str(e)
            raise
        
        return results


def main():
    """Run the retraining pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run the retraining pipeline')
    parser.add_argument('--data', type=str, required=True, help='Path to new training data')
    parser.add_argument('--force', action='store_true', help='Force retraining without checking triggers')
    
    args = parser.parse_args()
    
    pipeline = RetrainingPipeline()
    results = pipeline.run(args.data, check_triggers_first=not args.force)
    
    if results['status'] == 'success':
        logger.info("\n✓ Retraining pipeline completed successfully!")
    elif results['status'] == 'skipped':
        logger.info(f"\nℹ Retraining skipped: {results.get('reason', 'Unknown')}")
    else:
        logger.error("\n✗ Retraining pipeline failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
