"""
Advanced Data Ingestion Pipeline
Handles multiple data sources, formats, and quality checks
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class AdvancedDataIngestion:
    """Advanced data ingestion with multiple source support"""
    
    def __init__(self, output_dir: str = 'data/processed'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self.ingestion_stats = []
    
    def ingest_from_csv(self, filepath: str, source_name: str = None) -> pd.DataFrame:
        """Ingest data from CSV file"""
        self.logger.info(f"Ingesting CSV: {filepath}")
        
        if source_name is None:
            source_name = Path(filepath).stem
        
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    df = pd.read_csv(filepath, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("Could not decode file with any encoding")
            
            self._log_ingestion_stats(source_name, 'csv', df, filepath)
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to ingest CSV {filepath}: {e}")
            raise
    
    def ingest_from_json(self, filepath: str, source_name: str = None) -> pd.DataFrame:
        """Ingest data from JSON/JSONL file"""
        self.logger.info(f"Ingesting JSON: {filepath}")
        
        if source_name is None:
            source_name = Path(filepath).stem
        
        try:
            # Try as regular JSON
            try:
                df = pd.read_json(filepath)
            except ValueError:
                # Try as JSON Lines
                df = pd.read_json(filepath, lines=True)
            
            self._log_ingestion_stats(source_name, 'json', df, filepath)
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to ingest JSON {filepath}: {e}")
            raise
    
    def ingest_from_excel(self, filepath: str, sheet_name: str = 0, source_name: str = None) -> pd.DataFrame:
        """Ingest data from Excel file"""
        self.logger.info(f"Ingesting Excel: {filepath}, Sheet: {sheet_name}")
        
        if source_name is None:
            source_name = Path(filepath).stem
        
        try:
            df = pd.read_excel(filepath, sheet_name=sheet_name)
            self._log_ingestion_stats(source_name, 'excel', df, filepath)
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to ingest Excel {filepath}: {e}")
            raise
    
    def ingest_from_database(self, connection_string: str, query: str, source_name: str = 'database') -> pd.DataFrame:
        """Ingest data from database"""
        self.logger.info(f"Ingesting from database: {source_name}")
        
        try:
            import sqlalchemy
            engine = sqlalchemy.create_engine(connection_string)
            df = pd.read_sql(query, engine)
            self._log_ingestion_stats(source_name, 'database', df)
            return df
            
        except ImportError:
            self.logger.error("sqlalchemy not installed. Install with: pip install sqlalchemy")
            raise
        except Exception as e:
            self.logger.error(f"Failed to ingest from database: {e}")
            raise
    
    def merge_datasets(self, datasets: List[pd.DataFrame], merge_strategy: str = 'concat') -> pd.DataFrame:
        """Merge multiple datasets"""
        self.logger.info(f"Merging {len(datasets)} datasets using strategy: {merge_strategy}")
        
        if merge_strategy == 'concat':
            # Simple concatenation
            merged = pd.concat(datasets, ignore_index=True)
            self.logger.info(f"✓ Concatenated {len(datasets)} datasets: {len(merged)} total records")
            
        elif merge_strategy == 'union':
            # Remove duplicates after concat
            merged = pd.concat(datasets, ignore_index=True)
            before = len(merged)
            merged = merged.drop_duplicates()
            after = len(merged)
            self.logger.info(f"✓ Union of {len(datasets)} datasets: {after} records ({before-after} duplicates removed)")
            
        else:
            raise ValueError(f"Unknown merge strategy: {merge_strategy}")
        
        return merged
    
    def apply_quality_checks(self, df: pd.DataFrame) -> Dict:
        """Apply data quality checks"""
        self.logger.info("Running data quality checks...")
        
        quality_report = {
            'total_records': len(df),
            'total_features': len(df.columns),
            'checks': {}
        }
        
        # Check 1: Missing values
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        quality_report['checks']['missing_values'] = {
            'total': int(missing.sum()),
            'by_column': {col: {'count': int(missing[col]), 'percentage': float(missing_pct[col])} 
                         for col in df.columns if missing[col] > 0}
        }
        
        # Check 2: Duplicate rows
        duplicates = df.duplicated().sum()
        quality_report['checks']['duplicates'] = {
            'count': int(duplicates),
            'percentage': float(duplicates / len(df) * 100)
        }
        
        # Check 3: Data types
        quality_report['checks']['data_types'] = {
            col: str(df[col].dtype) for col in df.columns
        }
        
        # Check 4: Constant columns (no variance)
        constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
        quality_report['checks']['constant_columns'] = constant_cols
        
        # Check 5: High cardinality (potential ID columns)
        high_cardinality = [col for col in df.columns if df[col].nunique() > len(df) * 0.95]
        quality_report['checks']['high_cardinality_columns'] = high_cardinality
        
        # Summary
        issues = []
        if quality_report['checks']['missing_values']['total'] > 0:
            issues.append(f"Missing values: {quality_report['checks']['missing_values']['total']}")
        if duplicates > 0:
            issues.append(f"Duplicates: {duplicates}")
        if constant_cols:
            issues.append(f"Constant columns: {len(constant_cols)}")
        
        quality_report['summary'] = {
            'has_issues': len(issues) > 0,
            'issues': issues
        }
        
        self.logger.info(f"✓ Quality checks complete: {len(issues)} issue types found")
        for issue in issues:
            self.logger.warning(f"  - {issue}")
        
        return quality_report
    
    def save_processed_data(self, df: pd.DataFrame, name: str = 'processed') -> str:
        """Save processed data with timestamp"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{name}_{timestamp}.csv"
        filepath = self.output_dir / filename
        
        df.to_csv(filepath, index=False)
        self.logger.info(f"✓ Saved processed data: {filepath}")
        
        return str(filepath)
    
    def generate_ingestion_report(self) -> str:
        """Generate ingestion report"""
        report_path = self.output_dir / 'ingestion_report.json'
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_sources': len(self.ingestion_stats),
            'sources': self.ingestion_stats
        }
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"✓ Ingestion report saved: {report_path}")
        return str(report_path)
    
    def _log_ingestion_stats(self, source_name: str, source_type: str, df: pd.DataFrame, filepath: str = None):
        """Log ingestion statistics"""
        stats = {
            'source_name': source_name,
            'source_type': source_type,
            'filepath': filepath,
            'records': len(df),
            'features': len(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
            'timestamp': datetime.now().isoformat()
        }
        
        self.ingestion_stats.append(stats)
        self.logger.info(f"✓ Ingested {len(df)} records with {len(df.columns)} features from {source_name}")


class DataIngestionPipeline:
    """Complete data ingestion pipeline"""
    
    def __init__(self, config_file: str = None):
        self.ingestor = AdvancedDataIngestion()
        self.logger = logger
        self.config = self._load_config(config_file) if config_file else {}
    
    def _load_config(self, config_file: str) -> Dict:
        """Load pipeline configuration"""
        with open(config_file, 'r') as f:
            if config_file.endswith('.json'):
                return json.load(f)
            elif config_file.endswith('.yaml') or config_file.endswith('.yml'):
                import yaml
                return yaml.safe_load(f)
        return {}
    
    def run(self, sources: List[Dict], merge_strategy: str = 'concat', 
            quality_check: bool = True, save_output: bool = True) -> pd.DataFrame:
        """
        Run complete ingestion pipeline
        
        Args:
            sources: List of source configs, e.g.:
                [
                    {'type': 'csv', 'path': 'data/file1.csv', 'name': 'Dataset1'},
                    {'type': 'json', 'path': 'data/file2.json', 'name': 'Dataset2'}
                ]
            merge_strategy: How to merge datasets ('concat' or 'union')
            quality_check: Whether to run quality checks
            save_output: Whether to save processed output
        """
        self.logger.info("=" * 80)
        self.logger.info("DATA INGESTION PIPELINE")
        self.logger.info(f"Sources: {len(sources)}")
        self.logger.info("=" * 80)
        
        # Step 1: Ingest all sources
        datasets = []
        for idx, source in enumerate(sources, 1):
            self.logger.info(f"\n[SOURCE {idx}/{len(sources)}] {source.get('name', 'Unknown')}")
            
            source_type = source['type']
            source_path = source['path']
            source_name = source.get('name', Path(source_path).stem)
            
            try:
                if source_type == 'csv':
                    df = self.ingestor.ingest_from_csv(source_path, source_name)
                elif source_type == 'json':
                    df = self.ingestor.ingest_from_json(source_path, source_name)
                elif source_type == 'excel':
                    sheet = source.get('sheet_name', 0)
                    df = self.ingestor.ingest_from_excel(source_path, sheet, source_name)
                elif source_type == 'database':
                    df = self.ingestor.ingest_from_database(
                        source['connection_string'],
                        source['query'],
                        source_name
                    )
                else:
                    self.logger.error(f"Unknown source type: {source_type}")
                    continue
                
                datasets.append(df)
                
            except Exception as e:
                self.logger.error(f"Failed to ingest {source_name}: {e}")
                continue
        
        if not datasets:
            raise ValueError("No datasets were successfully ingested")
        
        # Step 2: Merge datasets
        self.logger.info("\n" + "-" * 80)
        self.logger.info("Merging datasets...")
        merged_data = self.ingestor.merge_datasets(datasets, merge_strategy)
        
        # Step 3: Quality checks
        if quality_check:
            self.logger.info("\n" + "-" * 80)
            quality_report = self.ingestor.apply_quality_checks(merged_data)
            
            # Save quality report
            report_path = Path('data/processed/quality_report.json')
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, 'w') as f:
                json.dump(quality_report, f, indent=2)
            self.logger.info(f"✓ Quality report saved: {report_path}")
        
        # Step 4: Save output
        if save_output:
            self.logger.info("\n" + "-" * 80)
            output_file = self.ingestor.save_processed_data(merged_data, 'merged')
            self.logger.info(f"✓ Output saved: {output_file}")
        
        # Step 5: Generate ingestion report
        self.logger.info("\n" + "-" * 80)
        self.ingestor.generate_ingestion_report()
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("✓ INGESTION PIPELINE COMPLETED")
        self.logger.info(f"  Total Records: {len(merged_data)}")
        self.logger.info(f"  Total Features: {len(merged_data.columns)}")
        self.logger.info(f"  Sources Processed: {len(datasets)}/{len(sources)}")
        self.logger.info("=" * 80)
        
        return merged_data


if __name__ == "__main__":
    # Example usage
    pipeline = DataIngestionPipeline()
    
    sources = [
        {
            'type': 'csv',
            'path': 'data/raw/training_data.csv',
            'name': 'Synthetic Training Data'
        },
        {
            'type': 'csv',
            'path': 'data/raw/real_breast_cancer.csv',
            'name': 'Real Breast Cancer Data'
        }
    ]
    
    merged_data = pipeline.run(
        sources=sources,
        merge_strategy='concat',
        quality_check=True,
        save_output=True
    )
    
    print(f"\n✓ Pipeline complete! Merged dataset: {len(merged_data)} records")
