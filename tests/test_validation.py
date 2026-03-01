"""
Unit Tests for Data Validation Module
======================================

Tests cover:
- DataValidator class initialization
- Schema validation
- Null threshold checks
- Outlier detection
- Duplicate detection
- Quality score computation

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

from validation.validate import DataValidator


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        'validation': {
            'report_path': 'metadata/test_validation_report.json',
            'null_threshold_warning': 0.05,
            'null_threshold_error': 0.20,
            'quality_score_weights': {
                'completeness': 0.40,
                'validity': 0.30,
                'consistency': 0.20,
                'uniqueness': 0.10
            }
        }
    }


@pytest.fixture
def clean_dataframe():
    """Create a clean dataframe for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        'numeric_col': np.random.randn(100),
        'categorical_col': ['A', 'B', 'C'] * 33 + ['A'],
        'is_fraud': [0] * 90 + [1] * 10
    })


@pytest.fixture
def dirty_dataframe():
    """Create a dataframe with various quality issues."""
    np.random.seed(42)
    df = pd.DataFrame({
        'numeric_col': np.random.randn(100),
        'categorical_col': ['A', 'B', 'C'] * 33 + ['A'],
        'is_fraud': [0] * 90 + [1] * 10
    })
    
    # Add nulls
    df.loc[0:10, 'numeric_col'] = np.nan
    
    # Add duplicates
    df = pd.concat([df, df.head(10)], ignore_index=True)
    
    return df


@pytest.fixture
def temp_dir():
    """Create temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


class TestDataValidatorInit:
    """Tests for DataValidator initialization."""
    
    def test_init_with_valid_config(self, sample_config):
        """Test successful initialization with valid config."""
        validator = DataValidator(sample_config)
        
        assert validator.config == sample_config
        assert 'quality_score' in validator.results
    
    def test_init_with_empty_config(self):
        """Test initialization with empty config uses defaults."""
        validator = DataValidator({})
        
        assert validator.validation_config == {}


class TestSchemaValidation:
    """Tests for schema validation."""
    
    def test_validate_schema_pass(self, sample_config, clean_dataframe):
        """Test schema validation passes for valid data."""
        validator = DataValidator(sample_config)
        
        result = validator.validate_schema(
            clean_dataframe,
            expected_columns=['numeric_col', 'categorical_col', 'is_fraud']
        )
        
        assert result['passed'] is True
        assert len(result['missing_columns']) == 0
    
    def test_validate_schema_missing_columns(self, sample_config, clean_dataframe):
        """Test schema validation detects missing columns."""
        validator = DataValidator(sample_config)
        
        result = validator.validate_schema(
            clean_dataframe,
            expected_columns=['numeric_col', 'nonexistent_col']
        )
        
        assert result['passed'] is False
        assert 'nonexistent_col' in result['missing_columns']
    
    def test_validate_schema_extra_columns(self, sample_config, clean_dataframe):
        """Test schema validation warns about extra columns."""
        validator = DataValidator(sample_config)
        
        result = validator.validate_schema(
            clean_dataframe,
            expected_columns=['numeric_col']
        )
        
        assert len(result['extra_columns']) > 0


class TestNullThresholds:
    """Tests for null threshold checking."""
    
    def test_check_null_thresholds_clean_data(self, sample_config, clean_dataframe):
        """Test null check passes for clean data."""
        validator = DataValidator(sample_config)
        
        result = validator.check_null_thresholds(clean_dataframe)
        
        assert result['passed'] is True
        assert len(result['columns_with_errors']) == 0
    
    def test_check_null_thresholds_detects_high_nulls(self, sample_config, dirty_dataframe):
        """Test null check detects high null columns."""
        validator = DataValidator(sample_config)
        
        result = validator.check_null_thresholds(dirty_dataframe)
        
        # Should have warnings for columns with nulls
        assert result['overall_null_pct'] > 0
    
    def test_check_null_thresholds_custom_thresholds(self, sample_config, clean_dataframe):
        """Test null check with custom thresholds."""
        validator = DataValidator(sample_config)
        
        result = validator.check_null_thresholds(
            clean_dataframe,
            warning_threshold=0.01,
            error_threshold=0.05
        )
        
        assert 'warning_threshold' in result
        assert 'error_threshold' in result


class TestOutlierDetection:
    """Tests for outlier detection."""
    
    def test_check_ranges_and_outliers(self, sample_config, clean_dataframe):
        """Test outlier detection runs successfully."""
        validator = DataValidator(sample_config)
        
        result = validator.check_ranges_and_outliers(clean_dataframe)
        
        assert 'numeric_columns' in result
        assert 'zscore_threshold' in result
    
    def test_outlier_detection_with_extreme_values(self, sample_config):
        """Test outlier detection identifies extreme values."""
        validator = DataValidator(sample_config)
        
        df = pd.DataFrame({
            'normal': np.random.randn(100),
            'extreme': [1] * 95 + [1000] * 5  # Some extreme outliers
        })
        
        result = validator.check_ranges_and_outliers(df)
        
        assert 'extreme' in result['numeric_columns']


class TestDuplicateDetection:
    """Tests for duplicate detection."""
    
    def test_check_duplicates_no_duplicates(self, sample_config, clean_dataframe):
        """Test duplicate check for data without duplicates."""
        validator = DataValidator(sample_config)
        
        # Remove duplicates first
        clean_df = clean_dataframe.drop_duplicates()
        result = validator.check_duplicates(clean_df)
        
        assert result['duplicate_rows'] == 0
    
    def test_check_duplicates_detects_duplicates(self, sample_config, dirty_dataframe):
        """Test duplicate check detects duplicates."""
        validator = DataValidator(sample_config)
        
        result = validator.check_duplicates(dirty_dataframe)
        
        assert result['duplicate_rows'] > 0
    
    def test_check_duplicates_subset(self, sample_config):
        """Test duplicate check on column subset."""
        validator = DataValidator(sample_config)
        
        df = pd.DataFrame({
            'a': [1, 1, 2],
            'b': [1, 2, 3],  # Different values
            'c': ['x', 'x', 'y']
        })
        
        result = validator.check_duplicates(df, subset=['a'])
        
        # Should find duplicates on column 'a'
        assert result['duplicate_rows'] == 1


class TestQualityScore:
    """Tests for quality score computation."""
    
    def test_compute_quality_score_clean_data(self, sample_config, clean_dataframe):
        """Test quality score for clean data."""
        validator = DataValidator(sample_config)
        
        result = validator.compute_quality_score(clean_dataframe)
        
        assert 'overall_score' in result
        assert result['overall_score'] >= 0
        assert result['overall_score'] <= 100
        assert 'grade' in result
    
    def test_compute_quality_score_dirty_data(self, sample_config, clean_dataframe, dirty_dataframe):
        """Test quality score for dirty data is lower."""
        validator = DataValidator(sample_config)
        
        clean_score = validator.compute_quality_score(clean_dataframe)
        dirty_score = validator.compute_quality_score(dirty_dataframe)
        
        # Clean data should have higher score
        assert clean_score['overall_score'] >= dirty_score['overall_score']
    
    def test_quality_score_grades(self, sample_config):
        """Test quality score grade assignment."""
        validator = DataValidator(sample_config)
        
        # Create data that should get an A
        perfect_df = pd.DataFrame({
            'a': list(range(100)),
            'b': list(range(100))
        })
        
        result = validator.compute_quality_score(perfect_df)
        
        assert result['grade'] in ['A', 'B', 'C', 'D', 'F']


class TestFullValidation:
    """Tests for full validation pipeline."""
    
    def test_run_full_validation(self, sample_config, clean_dataframe, temp_dir):
        """Test running full validation pipeline."""
        sample_config['validation']['report_path'] = str(temp_dir / 'validation_report.json')
        
        validator = DataValidator(sample_config)
        
        results = validator.run_full_validation(clean_dataframe)
        
        assert 'checks' in results
        assert 'quality_score' in results
        assert 'passed' in results
    
    def test_save_report(self, sample_config, clean_dataframe, temp_dir):
        """Test saving validation report."""
        report_path = str(temp_dir / 'validation_report.json')
        sample_config['validation']['report_path'] = report_path
        
        validator = DataValidator(sample_config)
        validator.run_full_validation(clean_dataframe)
        
        # Check report was saved
        assert Path(report_path).exists()
        
        # Verify report content
        with open(report_path, 'r') as f:
            saved_report = json.load(f)
        
        assert 'quality_score' in saved_report


class TestDataTypes:
    """Tests for data type analysis."""
    
    def test_check_data_types(self, sample_config, clean_dataframe):
        """Test data type checking."""
        validator = DataValidator(sample_config)
        
        result = validator.check_data_types(clean_dataframe)
        
        assert 'columns' in result
        for col in clean_dataframe.columns:
            assert col in result['columns']


class TestStatisticalDistribution:
    """Tests for statistical distribution analysis."""
    
    def test_check_statistical_distribution(self, sample_config, clean_dataframe):
        """Test statistical distribution analysis."""
        validator = DataValidator(sample_config)
        
        result = validator.check_statistical_distribution(clean_dataframe)
        
        assert 'numeric_columns' in result
        
        # Check that statistics are computed
        for col, stats in result['numeric_columns'].items():
            assert 'mean' in stats
            assert 'std' in stats
            assert 'skewness' in stats


if __name__ == '__main__':
    pytest.main([__file__, '-v'])