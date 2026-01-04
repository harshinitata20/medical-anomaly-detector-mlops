"""
Data ingestion module for medical reports
Handles CSV, JSON, and other formats
"""
import pandas as pd
import json
from pathlib import Path
from typing import Union, Dict
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class DataIngestion:
    """Handle ingestion of medical report data from various sources"""
    
    def __init__(self, raw_data_dir: str = "data/raw", 
                 processed_data_dir: str = "data/processed"):
        self.raw_data_dir = Path(raw_data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        
        # Create directories if they don't exist
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"DataIngestion initialized with raw_dir: {raw_data_dir}")
    
    def ingest_csv(self, file_path: str) -> pd.DataFrame:
        """
        Ingest data from CSV file
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            DataFrame with ingested data
        """
        try:
            logger.info(f"Ingesting CSV from: {file_path}")
            df = pd.read_csv(file_path)
            logger.info(f"Successfully ingested {len(df)} records from CSV")
            return df
        except Exception as e:
            logger.error(f"Error ingesting CSV: {str(e)}")
            raise
    
    def ingest_json(self, file_path: str) -> pd.DataFrame:
        """
        Ingest data from JSON file
        
        Args:
            file_path: Path to JSON file
            
        Returns:
            DataFrame with ingested data
        """
        try:
            logger.info(f"Ingesting JSON from: {file_path}")
            
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Handle different JSON structures
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                if 'records' in data:
                    df = pd.DataFrame(data['records'])
                else:
                    df = pd.DataFrame([data])
            else:
                raise ValueError("Unsupported JSON structure")
            
            logger.info(f"Successfully ingested {len(df)} records from JSON")
            return df
        except Exception as e:
            logger.error(f"Error ingesting JSON: {str(e)}")
            raise
    
    def ingest_data(self, file_path: str) -> pd.DataFrame:
        """
        Auto-detect format and ingest data
        
        Args:
            file_path: Path to data file
            
        Returns:
            DataFrame with ingested data
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Determine file type and ingest
        if file_path.suffix.lower() == '.csv':
            return self.ingest_csv(str(file_path))
        elif file_path.suffix.lower() == '.json':
            return self.ingest_json(str(file_path))
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def save_processed_data(self, df: pd.DataFrame, filename: str):
        """
        Save processed data to the processed directory
        
        Args:
            df: DataFrame to save
            filename: Output filename
        """
        output_path = self.processed_data_dir / filename
        
        try:
            if filename.endswith('.csv'):
                df.to_csv(output_path, index=False)
            elif filename.endswith('.json'):
                df.to_json(output_path, orient='records', indent=2)
            else:
                # Default to CSV
                output_path = output_path.with_suffix('.csv')
                df.to_csv(output_path, index=False)
            
            logger.info(f"Saved processed data to: {output_path}")
        except Exception as e:
            logger.error(f"Error saving processed data: {str(e)}")
            raise
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Get summary statistics of ingested data
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary with summary statistics
        """
        summary = {
            'num_records': len(df),
            'num_features': len(df.columns),
            'columns': df.columns.tolist(),
            'missing_values': df.isnull().sum().to_dict(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
        }
        
        return summary


def main():
    """Example usage"""
    # Initialize ingestion
    ingestion = DataIngestion()
    
    # Example: Ingest from CSV
    # df = ingestion.ingest_csv("data/raw/medical_reports.csv")
    # summary = ingestion.get_data_summary(df)
    # print(f"Data Summary: {summary}")
    
    logger.info("Data ingestion module ready")


if __name__ == "__main__":
    main()
