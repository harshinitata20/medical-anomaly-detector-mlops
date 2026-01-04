"""
Multi-Dataset Training Pipeline
Trains models on multiple datasets and compares performance
"""

import os
import sys
import argparse
import pandas as pd
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.logger import Logger
from src.ingestion.ingest import DataIngestion
from src.validation.validate import DataValidator
from src.training.train_model import ModelTrainer
from src.evaluation.evaluate import ModelEvaluator

logger = Logger.get_logger(__name__)


class MultiDatasetPipeline:
    """Train and compare models across multiple datasets"""
    
    def __init__(self, config_path: str = 'configs'):
        self.config_path = Path(config_path)
        self.results = []
        self.logger = logger
        
    def run_single_dataset(self, dataset_path: str, dataset_name: str):
        """Run complete pipeline on a single dataset"""
        self.logger.info("=" * 80)
        self.logger.info(f"Processing Dataset: {dataset_name}")
        self.logger.info(f"Path: {dataset_path}")
        self.logger.info("=" * 80)
        
        result = {
            'dataset_name': dataset_name,
            'dataset_path': dataset_path,
            'timestamp': datetime.now().isoformat(),
            'stages': {}
        }
        
        try:
            # Stage 1: Data Ingestion
            self.logger.info("\n[STAGE 1/6] Data Ingestion")
            ingestor = DataIngestion()
            df = ingestor.ingest_csv(dataset_path)
            self.logger.info(f"✓ Ingested {len(df)} records with {len(df.columns)} features")
            result['stages']['ingestion'] = {
                'status': 'success',
                'records': len(df),
                'features': len(df.columns)
            }
            
            # Stage 2: Data Validation
            self.logger.info("\n[STAGE 2/6] Data Validation")
            validator = DataValidator(str(self.config_path / 'schema.yaml'))
            df, validation_report = validator.validate_data(df)
            
            passed = validation_report['output_records']
            total = validation_report['input_records']
            pass_rate = (passed / total * 100) if total > 0 else 0
            
            self.logger.info(f"✓ Validation complete: {passed}/{total} records passed ({pass_rate:.1f}%)")
            result['stages']['validation'] = {
                'status': 'success',
                'passed': passed,
                'total': total,
                'pass_rate': pass_rate
            }
            
            # Stage 3: Feature Preparation
            self.logger.info("\n[STAGE 3/6] Feature Preparation")
            trainer = ModelTrainer(str(self.config_path / 'params.yaml'))
            X, feature_names = trainer.prepare_features(df)
            self.logger.info(f"✓ Prepared {len(X)} samples with {X.shape[1]} features")
            result['stages']['feature_prep'] = {
                'status': 'success',
                'samples': len(X),
                'features': X.shape[1]
            }
            
            # Stage 4: Model Training
            self.logger.info("\n[STAGE 4/6] Model Training")
            y = df.get('is_anomaly', None)
            
            trainer.train(df, y=y)
            algorithm = trainer.params['model']['algorithm']
            self.logger.info(f"✓ Training complete - Algorithm: {algorithm}")
            result['stages']['training'] = {
                'status': 'success',
                'algorithm': algorithm
            }
            
            # Stage 5: Model Evaluation
            self.logger.info("\n[STAGE 5/6] Model Evaluation")
            evaluator = ModelEvaluator()
            
            # Make predictions
            predictions = trainer.model.predict(X)
            
            # Evaluate
            if y is not None:
                metrics = evaluator.evaluate_classification(trainer.model, X, y)
                self.logger.info(f"Evaluation metrics - Accuracy: {metrics['accuracy']:.3f}, F1: {metrics['f1_score']:.3f}")
                result['stages']['evaluation'] = {
                    'status': 'success',
                    'metrics': {
                        'accuracy': float(metrics['accuracy']),
                        'precision': float(metrics['precision']),
                        'recall': float(metrics['recall']),
                        'f1_score': float(metrics['f1_score']),
                        'roc_auc': float(metrics['roc_auc'])
                    }
                }
            else:
                # For unsupervised, just count anomalies
                anomaly_count = (predictions == -1).sum()
                anomaly_rate = anomaly_count / len(predictions) * 100
                self.logger.info(f"Detected {anomaly_count} anomalies ({anomaly_rate:.1f}%)")
                result['stages']['evaluation'] = {
                    'status': 'success',
                    'anomaly_count': int(anomaly_count),
                    'anomaly_rate': float(anomaly_rate)
                }
            
            # Stage 6: Model Saving
            self.logger.info("\n[STAGE 6/6] Model Saving")
            model_dir = Path('models/model_registry')
            version = trainer.save_model(str(model_dir))
            self.logger.info(f"Model saved with version: {version}")
            result['stages']['model_saving'] = {
                'status': 'success',
                'version': version
            }
            
            # Save reference data for drift detection
            reference_dir = Path('data/drift_samples')
            reference_dir.mkdir(parents=True, exist_ok=True)
            reference_file = reference_dir / f"reference_{version.split('_v')[-1]}.csv"
            df.to_csv(reference_file, index=False)
            self.logger.info(f"Reference data saved: {reference_file}")
            
            result['status'] = 'success'
            self.logger.info(f"\n✓ Pipeline completed successfully for {dataset_name}")
            
        except Exception as e:
            self.logger.error(f"Pipeline failed for {dataset_name}: {e}")
            result['status'] = 'failed'
            result['error'] = str(e)
            
        result['completion_time'] = datetime.now().isoformat()
        self.results.append(result)
        return result
    
    def run_multiple_datasets(self, datasets: list):
        """Run pipeline on multiple datasets"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("MULTI-DATASET TRAINING PIPELINE")
        self.logger.info(f"Total Datasets: {len(datasets)}")
        self.logger.info("=" * 80)
        
        for idx, (name, path) in enumerate(datasets, 1):
            self.logger.info(f"\n\n{'='*80}")
            self.logger.info(f"Dataset {idx}/{len(datasets)}: {name}")
            self.logger.info(f"{'='*80}")
            
            if not Path(path).exists():
                self.logger.error(f"Dataset not found: {path}")
                self.results.append({
                    'dataset_name': name,
                    'dataset_path': path,
                    'status': 'failed',
                    'error': 'File not found'
                })
                continue
                
            self.run_single_dataset(path, name)
        
        # Generate comparison report
        self.generate_comparison_report()
    
    def generate_comparison_report(self):
        """Generate comparison report across all datasets"""
        self.logger.info("\n\n" + "=" * 80)
        self.logger.info("MULTI-DATASET COMPARISON REPORT")
        self.logger.info("=" * 80)
        
        successful = [r for r in self.results if r['status'] == 'success']
        failed = [r for r in self.results if r['status'] == 'failed']
        
        self.logger.info(f"\nTotal Datasets: {len(self.results)}")
        self.logger.info(f"Successful: {len(successful)}")
        self.logger.info(f"Failed: {len(failed)}")
        
        if successful:
            self.logger.info("\n" + "-" * 80)
            self.logger.info("Performance Comparison:")
            self.logger.info("-" * 80)
            
            # Header
            header = f"{'Dataset':<30} {'Records':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}"
            self.logger.info(header)
            self.logger.info("-" * 80)
            
            for result in successful:
                name = result['dataset_name'][:28]
                records = result['stages']['ingestion']['records']
                
                if 'metrics' in result['stages']['evaluation']:
                    metrics = result['stages']['evaluation']['metrics']
                    row = f"{name:<30} {records:<10} {metrics['accuracy']:<10.4f} {metrics['precision']:<10.4f} {metrics['recall']:<10.4f} {metrics['f1_score']:<10.4f}"
                    self.logger.info(row)
                else:
                    row = f"{name:<30} {records:<10} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10}"
                    self.logger.info(row)
        
        # Save detailed report
        report_path = Path('reports/multi_dataset_comparison.json')
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w') as f:
            json.dump({
                'summary': {
                    'total_datasets': len(self.results),
                    'successful': len(successful),
                    'failed': len(failed),
                    'timestamp': datetime.now().isoformat()
                },
                'results': self.results
            }, f, indent=2)
        
        self.logger.info(f"\n✓ Detailed report saved: {report_path}")
        self.logger.info("=" * 80)
        
        return report_path


def main():
    parser = argparse.ArgumentParser(description='Multi-dataset training pipeline')
    parser.add_argument('--datasets', nargs='+', 
                       help='Dataset paths (format: name:path name:path ...)')
    parser.add_argument('--config', default='configs',
                       help='Configuration directory path')
    
    args = parser.parse_args()
    
    # Default datasets if none provided
    if not args.datasets:
        datasets = [
            ('Synthetic Medical Data', 'data/raw/training_data.csv'),
            ('Real Breast Cancer Data', 'data/raw/real_breast_cancer.csv'),
        ]
    else:
        # Parse format: "name:path"
        datasets = []
        for item in args.datasets:
            if ':' in item:
                name, path = item.split(':', 1)
                datasets.append((name, path))
            else:
                datasets.append((Path(item).stem, item))
    
    # Run pipeline
    pipeline = MultiDatasetPipeline(config_path=args.config)
    pipeline.run_multiple_datasets(datasets)
    
    print("\n" + "="*80)
    print("✓ Multi-dataset pipeline completed!")
    print(f"✓ Trained on {len(datasets)} datasets")
    print("✓ Check reports/multi_dataset_comparison.json for details")
    print("="*80)


if __name__ == "__main__":
    main()
