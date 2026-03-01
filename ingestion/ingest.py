"""
Data Ingestion Module
=====================

Handles data acquisition from various sources (OpenML, local files, etc.)
and initial data preparation for the ML governance pipeline.

Author: Randy Tran
"""

import logging
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataIngestion:
    """
    Data ingestion class for acquiring and preparing datasets.
    
    Attributes:
        config (Dict[str, Any]): Configuration dictionary
        raw_data_path (Path): Path to save raw data
        metadata_path (Path): Path to save ingestion metadata
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize DataIngestion with configuration.
        
        Args:
            config: Configuration dictionary containing data settings
        """
        self.config = config
        self.raw_data_path = Path(config['data']['raw_path'])
        self.metadata_path = Path('metadata/data_lineage.json')
        
        # Initialize source metadata
        self.source_metadata = {
            'source': 'unknown',
            'load_date': datetime.now().isoformat(),
        }
        
        # Ensure directories exist
        self.raw_data_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info("DataIngestion initialized")
    
    def load_from_openml(self, dataset_id: int) -> pd.DataFrame:
        """
        Load dataset from OpenML.
        
        Args:
            dataset_id: OpenML dataset ID
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            ImportError: If openml package is not installed
            Exception: If dataset loading fails
        """
        try:
            from sklearn.datasets import fetch_openml
        except ImportError:
            logger.error("scikit-learn not installed. Install with: pip install scikit-learn")
            raise
        
        logger.info(f"Fetching OpenML dataset ID: {dataset_id}")
        
        try:
            # Fetch dataset
            dataset = fetch_openml(data_id=dataset_id, as_frame=True, parser='auto')
            df = dataset.frame
            
            logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
            
            # Store metadata about the source
            self.source_metadata = {
                'source': 'openml',
                'dataset_id': dataset_id,
                'dataset_name': dataset.details.get('name', 'unknown'),
                'fetch_date': datetime.now().isoformat(),
            }
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to load OpenML dataset: {e}")
            raise
    
    def load_from_file(self, file_path: str) -> pd.DataFrame:
        """
        Load dataset from a local file.
        
        Args:
            file_path: Path to the data file (CSV, Parquet, Excel)
            
        Returns:
            pd.DataFrame: Loaded dataset
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        logger.info(f"Loading data from: {file_path}")
        
        # Determine file type and load accordingly
        suffix = path.suffix.lower()
        
        if suffix == '.csv':
            df = pd.read_csv(file_path)
        elif suffix == '.parquet':
            df = pd.read_parquet(file_path)
        elif suffix in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
        
        logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        self.source_metadata = {
            'source': 'local_file',
            'file_path': str(path.absolute()),
            'file_size_bytes': path.stat().st_size,
            'load_date': datetime.now().isoformat(),
        }
        
        return df
    
    def create_synthetic_fraud_data(
        self, 
        n_samples: int = 10000,
        fraud_rate: float = 0.01,
        random_state: int = 42
    ) -> pd.DataFrame:
        """
        Create a synthetic fraud detection dataset for demonstration.
        
        This creates realistic-looking transaction data with:
        - Transaction amount
        - Time features
        - Customer features
        - Merchant features
        - Fraud label (imbalanced)
        
        Args:
            n_samples: Number of samples to generate
            fraud_rate: Proportion of fraudulent transactions
            random_state: Random seed for reproducibility
            
        Returns:
            pd.DataFrame: Synthetic fraud dataset
        """
        logger.info(f"Generating synthetic fraud data: {n_samples} samples, {fraud_rate*100}% fraud rate")
        
        np.random.seed(random_state)
        
        # Generate fraud labels (imbalanced)
        n_fraud = int(n_samples * fraud_rate)
        n_legit = n_samples - n_fraud
        
        # Transaction amounts (fraud tends to have different distribution)
        legit_amounts = np.random.lognormal(mean=4, sigma=1.5, size=n_legit)
        fraud_amounts = np.random.lognormal(mean=5, sigma=2, size=n_fraud)
        
        # Time features
        legit_hours = np.random.randint(0, 24, n_legit)
        fraud_hours = np.random.choice([0, 1, 2, 3, 22, 23], size=n_fraud)  # Fraud more common at night
        
        # Customer age
        legit_age = np.random.normal(45, 15, n_legit).clip(18, 90)
        fraud_age = np.random.normal(40, 12, n_fraud).clip(18, 90)
        
        # Account age in days
        legit_account_age = np.random.exponential(500, n_legit).clip(1, 2000)
        fraud_account_age = np.random.exponential(100, n_fraud).clip(1, 500)  # Newer accounts
        
        # Transaction frequency (transactions per day)
        legit_freq = np.random.exponential(3, n_legit).clip(0.1, 20)
        fraud_freq = np.random.exponential(10, n_fraud).clip(0.1, 30)  # Higher frequency
        
        # Distance from home (km)
        legit_distance = np.random.exponential(10, n_legit).clip(0, 500)
        fraud_distance = np.random.exponential(100, n_fraud).clip(0, 1000)  # Further from home
        
        # Merchant category (encoded)
        categories = ['grocery', 'gas_station', 'restaurant', 'online', 'retail', 'travel', 'entertainment']
        legit_merchant = np.random.choice(categories, n_legit, p=[0.25, 0.20, 0.15, 0.15, 0.15, 0.05, 0.05])
        fraud_merchant = np.random.choice(categories, n_fraud, p=[0.05, 0.05, 0.10, 0.40, 0.15, 0.15, 0.10])
        
        # Card type
        card_types = ['debit', 'credit', 'prepaid']
        legit_card = np.random.choice(card_types, n_legit, p=[0.50, 0.45, 0.05])
        fraud_card = np.random.choice(card_types, n_fraud, p=[0.30, 0.40, 0.30])  # More prepaid
        
        # Create DataFrames
        legit_df = pd.DataFrame({
            'transaction_id': [f'TXN_{i:06d}' for i in range(n_legit)],
            'amount': legit_amounts,
            'hour': legit_hours,
            'customer_age': legit_age,
            'account_age_days': legit_account_age,
            'transaction_freq': legit_freq,
            'distance_from_home': legit_distance,
            'merchant_category': legit_merchant,
            'card_type': legit_card,
            'is_fraud': 0
        })
        
        fraud_df = pd.DataFrame({
            'transaction_id': [f'TXN_{i:06d}' for i in range(n_legit, n_samples)],
            'amount': fraud_amounts,
            'hour': fraud_hours,
            'customer_age': fraud_age,
            'account_age_days': fraud_account_age,
            'transaction_freq': fraud_freq,
            'distance_from_home': fraud_distance,
            'merchant_category': fraud_merchant,
            'card_type': fraud_card,
            'is_fraud': 1
        })
        
        # Combine and shuffle
        df = pd.concat([legit_df, fraud_df], ignore_index=True)
        df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        # Add some missing values (realistic scenario)
        missing_idx = np.random.choice(len(df), int(len(df) * 0.02), replace=False)
        df.loc[missing_idx[:len(missing_idx)//2], 'customer_age'] = np.nan
        df.loc[missing_idx[len(missing_idx)//2:], 'transaction_freq'] = np.nan
        
        logger.info(f"Synthetic dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
        logger.info(f"Fraud distribution: {df['is_fraud'].value_counts().to_dict()}")
        
        self.source_metadata = {
            'source': 'synthetic',
            'generation_date': datetime.now().isoformat(),
            'n_samples': n_samples,
            'fraud_rate': fraud_rate,
            'random_state': random_state,
        }
        
        return df
    
    def compute_data_hash(self, df: pd.DataFrame) -> str:
        """
        Compute a hash of the dataframe for versioning/lineage tracking.
        
        Args:
            df: Input dataframe
            
        Returns:
            str: SHA256 hash of the data
        """
        # Convert to bytes and hash
        data_bytes = df.to_csv(index=False).encode('utf-8')
        return hashlib.sha256(data_bytes).hexdigest()[:16]
    
    def save_raw_data(
        self, 
        df: pd.DataFrame, 
        path: Optional[str] = None
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Save raw data to disk with metadata.
        
        Args:
            df: Dataframe to save
            path: Optional custom path (uses config default if not provided)
            
        Returns:
            Tuple[str, Dict]: Path to saved file and metadata dictionary
        """
        save_path = Path(path) if path else self.raw_data_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save data
        df.to_csv(save_path, index=False)
        logger.info(f"Raw data saved to: {save_path}")
        
        # Compute hash for versioning
        data_hash = self.compute_data_hash(df)
        
        # Create metadata
        metadata = {
            'ingestion_timestamp': datetime.now().isoformat(),
            'data_path': str(save_path),
            'data_hash': data_hash,
            'n_rows': int(df.shape[0]),
            'n_columns': int(df.shape[1]),
            'columns': list(df.columns),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'memory_usage_mb': float(df.memory_usage(deep=True).sum() / 1024 / 1024),
            'source': self.source_metadata,
        }
        
        # Save metadata
        self._save_lineage_metadata(metadata)
        
        return str(save_path), metadata
    
    def _save_lineage_metadata(self, metadata: Dict[str, Any]) -> None:
        """
        Save data lineage metadata to JSON file.
        
        Args:
            metadata: Metadata dictionary to save
        """
        # Load existing lineage or create new
        if self.metadata_path.exists():
            with open(self.metadata_path, 'r') as f:
                lineage = json.load(f)
        else:
            lineage = {'versions': []}
        
        # Add new version
        lineage['versions'].append(metadata)
        lineage['current_version'] = metadata['data_hash']
        lineage['last_updated'] = datetime.now().isoformat()
        
        # Save
        with open(self.metadata_path, 'w') as f:
            json.dump(lineage, f, indent=2)
        
        logger.info(f"Lineage metadata saved to: {self.metadata_path}")
    
    def run(self, source: str = 'synthetic', **kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run the complete ingestion pipeline.
        
        Args:
            source: Data source ('openml', 'local', 'synthetic')
            **kwargs: Additional arguments for specific sources
            
        Returns:
            Tuple[pd.DataFrame, Dict]: Loaded dataframe and metadata
        """
        logger.info(f"Starting data ingestion from source: {source}")
        
        # Load data based on source
        if source == 'openml':
            dataset_id = kwargs.get('dataset_id', self.config['data'].get('openml_id', 42475))
            df = self.load_from_openml(dataset_id)
        elif source == 'local':
            file_path = kwargs.get('file_path', self.config['data']['raw_path'])
            df = self.load_from_file(file_path)
        elif source == 'synthetic':
            df = self.create_synthetic_fraud_data(
                n_samples=kwargs.get('n_samples', 10000),
                fraud_rate=kwargs.get('fraud_rate', 0.01),
                random_state=kwargs.get('random_state', 42)
            )
        else:
            raise ValueError(f"Unknown source: {source}")
        
        # Save raw data
        path, metadata = self.save_raw_data(df)
        
        logger.info("Data ingestion completed successfully")
        
        return df, metadata


def main():
    """Main entry point for data ingestion."""
    import yaml
    
    # Load configuration
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize and run ingestion
    ingestion = DataIngestion(config)
    df, metadata = ingestion.run(source='synthetic')
    
    # Print summary
    print("\n" + "="*60)
    print("DATA INGESTION SUMMARY")
    print("="*60)
    print(f"Rows: {metadata['n_rows']}")
    print(f"Columns: {metadata['n_columns']}")
    print(f"Data Hash: {metadata['data_hash']}")
    print(f"Saved to: {metadata['data_path']}")
    print("="*60)


if __name__ == '__main__':
    main()