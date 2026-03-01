"""
Unit Tests for Data Ingestion Module
=====================================

Tests cover:
- DataIngestion class initialization
- Synthetic data generation
- File loading (CSV, Parquet)
- Metadata generation
- Data lineage tracking

Author: Randy Tran
"""

import pytest
import pandas as pd
import numpy as np
import json
import tempfile
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.ingest import DataIngestion


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        'data': {
            'raw_path': 'data/raw/test_data.csv',
            'processed_path': 'data/processed/processed_data.csv',
            'test_size': 0.2,
            'random_state': 42
        }
    }


@pytest.fixture
def temp_dir():
    """Create temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


class TestDataIngestionInit:
    """Tests for DataIngestion initialization."""
    
    def test_init_with_valid_config(self, sample_config):
        """Test successful initialization with valid config."""
        ingestion = DataIngestion(sample_config)
        
        assert ingestion.config == sample_config
        assert ingestion.raw_data_path == Path(sample_config['data']['raw_path'])
    
    def test_init_creates_directories(self, sample_config, temp_dir):
        """Test that initialization creates required directories."""
        sample_config['data']['raw_path'] = str(temp_dir / 'raw' / 'test.csv')
        
        ingestion = DataIngestion(sample_config)
        
        assert ingestion.raw_data_path.parent.exists()


class TestSyntheticDataGeneration:
    """Tests for synthetic fraud data generation."""
    
    def test_create_synthetic_data_shape(self, sample_config):
        """Test synthetic data has correct shape."""
        ingestion = DataIngestion(sample_config)
        
        df = ingestion.create_synthetic_fraud_data(n_samples=1000, fraud_rate=0.1)
        
        assert df.shape[0] == 1000
        assert 'is_fraud' in df.columns
    
    def test_create_synthetic_data_fraud_rate(self, sample_config):
        """Test synthetic data has correct fraud rate."""
        ingestion = DataIngestion(sample_config)
        
        fraud_rate = 0.05
        df = ingestion.create_synthetic_fraud_data(n_samples=10000, fraud_rate=fraud_rate)
        
        actual_rate = df['is_fraud'].mean()
        # Allow 1% tolerance due to randomness
        assert abs(actual_rate - fraud_rate) < 0.01
    
    def test_create_synthetic_data_columns(self, sample_config):
        """Test synthetic data has expected columns."""
        ingestion = DataIngestion(sample_config)
        
        df = ingestion.create_synthetic_fraud_data()
        
        expected_columns = [
            'transaction_id', 'amount', 'hour', 'customer_age',
            'account_age_days', 'transaction_freq', 'distance_from_home',
            'merchant_category', 'card_type', 'is_fraud'
        ]
        
        for col in expected_columns:
            assert col in df.columns
    
    def test_create_synthetic_data_has_missing_values(self, sample_config):
        """Test synthetic data includes some missing values."""
        ingestion = DataIngestion(sample_config)
        
        df = ingestion.create_synthetic_fraud_data(n_samples=1000)
        
        # Should have some missing values (2% injected)
        assert df.isnull().sum().sum() > 0
    
    def test_create_synthetic_data_reproducibility(self, sample_config):
        """Test synthetic data is reproducible with same random state."""
        ingestion = DataIngestion(sample_config)
        
        df1 = ingestion.create_synthetic_fraud_data(n_samples=100, random_state=42)
        df2 = ingestion.create_synthetic_fraud_data(n_samples=100, random_state=42)
        
        pd.testing.assert_frame_equal(df1, df2)


class TestFileLoading:
    """Tests for file loading functionality."""
    
    def test_load_csv_file(self, sample_config, temp_dir):
        """Test loading data from CSV file."""
        # Create test CSV
        test_df = pd.DataFrame({
            'col1': [1, 2, 3],
            'col2': ['a', 'b', 'c']
        })
        csv_path = temp_dir / 'test.csv'
        test_df.to_csv(csv_path, index=False)
        
        ingestion = DataIngestion(sample_config)
        loaded_df = ingestion.load_from_file(str(csv_path))
        
        pd.testing.assert_frame_equal(loaded_df, test_df)
    
    def test_load_nonexistent_file_raises_error(self, sample_config):
        """Test loading nonexistent file raises FileNotFoundError."""
        ingestion = DataIngestion(sample_config)
        
        with pytest.raises(FileNotFoundError):
            ingestion.load_from_file('nonexistent.csv')
    
    def test_load_unsupported_format_raises_error(self, sample_config, temp_dir):
        """Test loading unsupported file format raises ValueError."""
        # Create test file with unsupported extension
        test_file = temp_dir / 'test.xyz'
        test_file.write_text('some data')
        
        ingestion = DataIngestion(sample_config)
        
        with pytest.raises(ValueError, match='Unsupported file format'):
            ingestion.load_from_file(str(test_file))


class TestDataHash:
    """Tests for data hash computation."""
    
    def test_compute_data_hash_consistency(self, sample_config):
        """Test hash is consistent for same data."""
        ingestion = DataIngestion(sample_config)
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        
        hash1 = ingestion.compute_data_hash(df)
        hash2 = ingestion.compute_data_hash(df)
        
        assert hash1 == hash2
    
    def test_compute_data_hash_different_for_different_data(self, sample_config):
        """Test hash is different for different data."""
        ingestion = DataIngestion(sample_config)
        df1 = pd.DataFrame({'a': [1, 2, 3]})
        df2 = pd.DataFrame({'a': [4, 5, 6]})
        
        hash1 = ingestion.compute_data_hash(df1)
        hash2 = ingestion.compute_data_hash(df2)
        
        assert hash1 != hash2


class TestSaveRawData:
    """Tests for saving raw data."""
    
    def test_save_raw_data_creates_file(self, sample_config, temp_dir):
        """Test saving raw data creates file."""
        sample_config['data']['raw_path'] = str(temp_dir / 'raw' / 'test.csv')
        
        ingestion = DataIngestion(sample_config)
        df = pd.DataFrame({'a': [1, 2, 3]})
        
        path, metadata = ingestion.save_raw_data(df)
        
        assert Path(path).exists()
    
    def test_save_raw_data_returns_metadata(self, sample_config, temp_dir):
        """Test saving raw data returns proper metadata."""
        sample_config['data']['raw_path'] = str(temp_dir / 'raw' / 'test.csv')
        
        ingestion = DataIngestion(sample_config)
        df = pd.DataFrame({'a': [1, 2, 3], 'b': ['x', 'y', 'z']})
        
        path, metadata = ingestion.save_raw_data(df)
        
        assert 'data_hash' in metadata
        assert metadata['n_rows'] == 3
        assert metadata['n_columns'] == 2
        assert 'columns' in metadata
        assert 'ingestion_timestamp' in metadata


class TestRunPipeline:
    """Tests for the run() method."""
    
    def test_run_with_synthetic_source(self, sample_config, temp_dir):
        """Test run() with synthetic data source."""
        sample_config['data']['raw_path'] = str(temp_dir / 'raw' / 'test.csv')
        
        ingestion = DataIngestion(sample_config)
        df, metadata = ingestion.run(source='synthetic', n_samples=100)
        
        assert df.shape[0] == 100
        assert metadata['source']['source'] == 'synthetic'
    
    def test_run_with_invalid_source_raises_error(self, sample_config):
        """Test run() with invalid source raises ValueError."""
        ingestion = DataIngestion(sample_config)
        
        with pytest.raises(ValueError, match='Unknown source'):
            ingestion.run(source='invalid')


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_empty_dataframe_handling(self, sample_config, temp_dir):
        """Test handling of empty dataframe."""
        sample_config['data']['raw_path'] = str(temp_dir / 'raw' / 'test.csv')
        
        ingestion = DataIngestion(sample_config)
        df = pd.DataFrame()
        
        path, metadata = ingestion.save_raw_data(df)
        
        assert metadata['n_rows'] == 0
    
    def test_large_dataframe_handling(self, sample_config, temp_dir):
        """Test handling of large dataframe."""
        sample_config['data']['raw_path'] = str(temp_dir / 'raw' / 'test.csv')
        
        ingestion = DataIngestion(sample_config)
        df = pd.DataFrame({
            'a': np.random.randn(10000),
            'b': np.random.randn(10000)
        })
        
        path, metadata = ingestion.save_raw_data(df)
        
        assert metadata['n_rows'] == 10000
        assert Path(path).exists()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])