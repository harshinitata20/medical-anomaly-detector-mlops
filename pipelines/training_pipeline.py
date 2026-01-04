"""
Training Pipeline
Orchestrates the complete model training workflow
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.ingestion.ingest import DataIngestion
from src.validation.validate import DataValidator
from src.training.train_model import ModelTrainer
from src.evaluation.evaluate import ModelEvaluator
from src.monitoring.data_drift import DriftDetector
from src.utils.logger import Logger, get_timestamp

logger = Logger.get_logger(__name__)


class TrainingPipeline:
    """End-to-end training pipeline"""
    
    def __init__(self):
        self.ingestion = DataIngestion()
        self.validator = DataValidator()
        self.trainer = ModelTrainer()
        self.evaluator = ModelEvaluator()
        self.drift_detector = DriftDetector()
        
        logger.info("TrainingPipeline initialized")
    
    def run(self, data_path: str, save_reference: bool = True) -> dict:
        """
        Run the complete training pipeline
        
        Args:
            data_path: Path to training data
            save_reference: Whether to save as reference data for drift detection
            
        Returns:
            Dictionary with pipeline results
        """
        logger.info("=" * 80)
        logger.info("STARTING TRAINING PIPELINE")
        logger.info("=" * 80)
        
        results = {
            'pipeline_start': get_timestamp(),
            'data_path': data_path,
            'stages': {}
        }
        
        try:
            # Stage 1: Data Ingestion
            logger.info("\n[STAGE 1/6] Data Ingestion")
            df = self.ingestion.ingest_data(data_path)
            data_summary = self.ingestion.get_data_summary(df)
            results['stages']['ingestion'] = {
                'status': 'success',
                'records': len(df),
                'features': len(df.columns)
            }
            logger.info(f"✓ Ingested {len(df)} records with {len(df.columns)} features")
            
            # Stage 2: Data Validation
            logger.info("\n[STAGE 2/6] Data Validation")
            validated_df, validation_report = self.validator.validate_data(df)
            results['stages']['validation'] = {
                'status': 'success',
                'input_records': validation_report['input_records'],
                'output_records': validation_report['output_records'],
                'invalid_records': validation_report['input_records'] - validation_report['output_records']
            }
            logger.info(f"✓ Validation complete: {validation_report['output_records']}/{validation_report['input_records']} records passed")
            
            # Save validated data
            self.ingestion.save_processed_data(validated_df, f"validated_data_{get_timestamp()}.csv")
            
            # Stage 3: Feature Preparation
            logger.info("\n[STAGE 3/6] Feature Preparation")
            X, y = self.trainer.prepare_features(validated_df)
            results['stages']['feature_preparation'] = {
                'status': 'success',
                'n_features': len(self.trainer.feature_names),
                'feature_names': self.trainer.feature_names
            }
            logger.info(f"✓ Prepared {len(X)} samples with {X.shape[1]} features")
            
            # Stage 4: Model Training
            logger.info("\n[STAGE 4/6] Model Training")
            training_info = self.trainer.train(X, y)
            results['stages']['training'] = {
                'status': 'success',
                **training_info
            }
            logger.info(f"✓ Training complete - Algorithm: {training_info['algorithm']}")
            
            # Stage 5: Model Evaluation
            logger.info("\n[STAGE 5/6] Model Evaluation")
            X_processed = self.trainer.preprocess_data(X)
            y_pred = self.trainer.model.predict(X_processed)
            
            # Handle IsolationForest output
            if training_info['algorithm'] == 'IsolationForest':
                y_pred = (y_pred == -1).astype(int)
            
            # Evaluate if we have ground truth
            if y is not None:
                metrics = self.evaluator.evaluate_classification(y.values, y_pred)
            else:
                # For unsupervised, create dummy metrics
                metrics = {
                    'algorithm': training_info['algorithm'],
                    'n_samples': training_info['n_samples'],
                    'n_features': training_info['n_features']
                }
            
            results['stages']['evaluation'] = {
                'status': 'success',
                'metrics': metrics
            }
            logger.info(f"✓ Evaluation complete")
            
            # Stage 6: Model Saving
            logger.info("\n[STAGE 6/6] Model Saving")
            version = self.trainer.save_model(metrics, model_name="medical_anomaly_detector")
            results['stages']['model_saving'] = {
                'status': 'success',
                'model_version': version
            }
            logger.info(f"✓ Model saved with version: {version}")
            
            # Save reference data for drift detection
            if save_reference:
                self.drift_detector.save_reference_data(validated_df, name=f"reference_{get_timestamp()}")
                logger.info("✓ Reference data saved for drift detection")
            
            # Final status
            results['pipeline_end'] = get_timestamp()
            results['status'] = 'success'
            
            logger.info("\n" + "=" * 80)
            logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            
            # Print summary
            self._print_summary(results)
            
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            results['status'] = 'failed'
            results['error'] = str(e)
            raise
        
        return results
    
    def _print_summary(self, results: dict):
        """Print pipeline summary"""
        logger.info("\nPIPELINE SUMMARY:")
        logger.info("-" * 80)
        
        for stage_name, stage_info in results['stages'].items():
            status_symbol = "✓" if stage_info['status'] == 'success' else "✗"
            logger.info(f"{status_symbol} {stage_name.upper()}: {stage_info['status']}")
        
        if 'evaluation' in results['stages'] and 'metrics' in results['stages']['evaluation']:
            metrics = results['stages']['evaluation']['metrics']
            if 'accuracy' in metrics:
                logger.info("\nMODEL METRICS:")
                logger.info(f"  Accuracy:  {metrics.get('accuracy', 0):.4f}")
                logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
                logger.info(f"  Recall:    {metrics.get('recall', 0):.4f}")
                logger.info(f"  F1 Score:  {metrics.get('f1_score', 0):.4f}")


def main():
    """Run the training pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run the training pipeline')
    parser.add_argument('--data', type=str, required=True, help='Path to training data')
    parser.add_argument('--no-reference', action='store_true', help='Do not save reference data')
    
    args = parser.parse_args()
    
    pipeline = TrainingPipeline()
    results = pipeline.run(args.data, save_reference=not args.no_reference)
    
    if results['status'] == 'success':
        logger.info("\n✓ Training pipeline completed successfully!")
    else:
        logger.error("\n✗ Training pipeline failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
