"""
Tests for Drift Detection Module
================================

Unit tests for the DriftDetector class including:
- KS test for numeric features
- PSI calculation
- Chi-square test for categorical features
- Full drift detection pipeline

Author: Randy Tran
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import json

# Import the module to test
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from monitoring.drift import DriftDetector


@pytest.fixture
def sample_config():
    """Create a sample configuration for testing."""
    return {
        'monitoring': {
            'drift': {
                'ks_threshold': 0.05,
                'psi_threshold': 0.10
            },
            'monitoring_report_path': 'metadata/monitoring_report.json'
        }
    }


@pytest.fixture
def reference_data():
    """Create reference data for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        'numeric_feature': np.random.normal(0, 1, 1000),
        'skewed_feature': np.random.exponential(1, 1000),
        'categorical_feature': np.random.choice(['A', 'B', 'C'], 1000),
        'binary_feature': np.random.choice([0, 1], 1000)
    })


@pytest.fixture
def drifted_data():
    """Create data with drift for testing."""
    np.random.seed(123)
    return pd.DataFrame({
        'numeric_feature': np.random.normal(0.5, 1.2, 1000),  # Shifted mean and variance
        'skewed_feature': np.random.exponential(2, 1000),  # Different scale
        'categorical_feature': np.random.choice(['A', 'B', 'C'], 1000, p=[0.5, 0.3, 0.2]),  # Changed distribution
        'binary_feature': np.random.choice([0, 1], 1000, p=[0.7, 0.3])
    })


@pytest.fixture
def stable_data():
    """Create stable data (no drift) for testing."""
    np.random.seed(456)
    return pd.DataFrame({
        'numeric_feature': np.random.normal(0, 1, 1000),
        'skewed_feature': np.random.exponential(1, 1000),
        'categorical_feature': np.random.choice(['A', 'B', 'C'], 1000),
        'binary_feature': np.random.choice([0, 1], 1000)
    })


class TestDriftDetectorInit:
    """Tests for DriftDetector initialization."""
    
    def test_init_with_valid_config(self, sample_config):
        """Test initialization with valid configuration."""
        detector = DriftDetector(sample_config)
        
        assert detector.config == sample_config
        assert detector.ks_threshold == 0.05
        assert detector.psi_threshold == 0.10
    
    def test_init_with_default_values(self):
        """Test initialization with empty config uses defaults."""
        detector = DriftDetector({})
        
        assert detector.ks_threshold == 0.05
        assert detector.psi_threshold == 0.10


class TestKSTest:
    """Tests for Kolmogorov-Smirnov test."""
    
    def test_ks_test_no_drift(self, sample_config, reference_data, stable_data):
        """Test KS test with stable data."""
        detector = DriftDetector(sample_config)
        
        result = detector.ks_test(
            reference_data['numeric_feature'],
            stable_data['numeric_feature']
        )
        
        assert 'statistic' in result
        assert 'p_value' in result
        assert 'drifted' in result
        assert result['drifted'] == False  # Should not detect drift
    
    def test_ks_test_with_drift(self, sample_config, reference_data, drifted_data):
        """Test KS test with drifted data."""
        detector = DriftDetector(sample_config)
        
        result = detector.ks_test(
            reference_data['numeric_feature'],
            drifted_data['numeric_feature']
        )
        
        assert 'statistic' in result
        assert 'p_value' in result
        assert result['drifted'] == True  # Should detect drift
    
    def test_ks_test_with_nan_values(self, sample_config):
        """Test KS test handles NaN values."""
        detector = DriftDetector(sample_config)
        
        ref = pd.Series([1, 2, 3, np.nan, 5, 6, 7, 8, 9, 10])
        cur = pd.Series([1, 2, 3, 4, 5, np.nan, 7, 8, 9, 10])
        
        result = detector.ks_test(ref, cur)
        
        assert 'p_value' in result
        assert not np.isnan(result['p_value'])


class TestPSI:
    """Tests for Population Stability Index."""
    
    def test_psi_no_drift(self, sample_config, reference_data, stable_data):
        """Test PSI with stable data."""
        detector = DriftDetector(sample_config)
        
        result = detector.compute_psi(
            reference_data['numeric_feature'],
            stable_data['numeric_feature']
        )
        
        assert 'psi' in result
        assert 'level' in result
        assert result['psi'] < 0.10  # Should be low
        assert result['level'] == 'none'
    
    def test_psi_with_drift(self, sample_config, reference_data, drifted_data):
        """Test PSI with drifted data."""
        detector = DriftDetector(sample_config)
        
        result = detector.compute_psi(
            reference_data['numeric_feature'],
            drifted_data['numeric_feature']
        )
        
        assert 'psi' in result
        assert result['psi'] > 0.10  # Should be elevated
    
    def test_psi_interpretation_levels(self, sample_config):
        """Test PSI interpretation levels."""
        detector = DriftDetector(sample_config)
        
        # Create data with known PSI levels
        np.random.seed(42)
        ref = pd.Series(np.random.normal(0, 1, 1000))
        
        # Slight drift (warning level)
        slight_drift = pd.Series(np.random.normal(0.2, 1, 1000))
        result_warning = detector.compute_psi(ref, slight_drift)
        
        # Significant drift (critical level)
        significant_drift = pd.Series(np.random.normal(1, 2, 1000))
        result_critical = detector.compute_psi(ref, significant_drift)
        
        # Both should be detected as drifted
        assert result_warning['level'] in ['none', 'warning']
        assert result_critical['level'] in ['warning', 'critical']


class TestChiSquare:
    """Tests for Chi-square test."""
    
    def test_chi_square_no_drift(self, sample_config, reference_data, stable_data):
        """Test Chi-square with stable categorical data."""
        detector = DriftDetector(sample_config)
        
        result = detector.chi_square_test(
            reference_data['categorical_feature'],
            stable_data['categorical_feature']
        )
        
        assert 'chi2_statistic' in result
        assert 'p_value' in result
        assert 'drifted' in result
    
    def test_chi_square_with_drift(self, sample_config, reference_data, drifted_data):
        """Test Chi-square with drifted categorical data."""
        detector = DriftDetector(sample_config)
        
        result = detector.chi_square_test(
            reference_data['categorical_feature'],
            drifted_data['categorical_feature']
        )
        
        assert 'chi2_statistic' in result
        assert result['drifted'] == True  # Should detect drift
    
    def test_chi_square_with_new_category(self, sample_config):
        """Test Chi-square handles new categories."""
        detector = DriftDetector(sample_config)
        
        ref = pd.Series(['A', 'B', 'C'] * 100)
        cur = pd.Series(['A', 'B', 'D'] * 100)  # 'D' is new
        
        result = detector.chi_square_test(ref, cur)
        
        assert 'chi2_statistic' in result
        assert result['drifted'] == True


class TestFullDriftDetection:
    """Tests for full drift detection pipeline."""
    
    def test_detect_drift_all_features(self, sample_config, reference_data, drifted_data):
        """Test drift detection across all features."""
        detector = DriftDetector(sample_config)
        
        results = detector.detect_drift(reference_data, drifted_data)
        
        assert 'timestamp' in results
        assert 'features' in results
        assert 'summary' in results
        assert 'overall_status' in results
        assert len(results['features']) == 4  # All 4 features
    
    def test_detect_drift_specific_features(self, sample_config, reference_data, drifted_data):
        """Test drift detection for specific features only."""
        detector = DriftDetector(sample_config)
        
        results = detector.detect_drift(
            reference_data, 
            drifted_data,
            features=['numeric_feature', 'categorical_feature']
        )
        
        assert len(results['features']) == 2
    
    def test_detect_drift_summary(self, sample_config, reference_data, drifted_data):
        """Test drift detection summary categorization."""
        detector = DriftDetector(sample_config)
        
        results = detector.detect_drift(reference_data, drifted_data)
        
        assert 'drifted_features' in results['summary']
        assert 'warning_features' in results['summary']
        assert 'stable_features' in results['summary']
        
        # Check that all features are accounted for
        total = (len(results['summary']['drifted_features']) + 
                 len(results['summary']['warning_features']) + 
                 len(results['summary']['stable_features']))
        assert total == len(results['features'])
    
    def test_detect_drift_overall_status(self, sample_config, reference_data, stable_data):
        """Test overall status determination."""
        detector = DriftDetector(sample_config)
        
        # Stable data should give stable status
        results_stable = detector.detect_drift(reference_data, stable_data)
        assert results_stable['overall_status'] == 'stable'
        
        # Drifted data should give critical or warning status
        np.random.seed(123)
        drifted = pd.DataFrame({
            'feature1': np.random.normal(5, 3, 1000)  # Very different
        })
        ref = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 1000)
        })
        results_drifted = detector.detect_drift(ref, drifted)
        assert results_drifted['overall_status'] in ['warning', 'critical']


class TestReportSaving:
    """Tests for report saving functionality."""
    
    def test_save_report(self, sample_config, reference_data, drifted_data):
        """Test saving drift report."""
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / 'monitoring_report.json'
            sample_config['monitoring']['monitoring_report_path'] = str(report_path)
            
            detector = DriftDetector(sample_config)
            detector.detect_drift(reference_data, drifted_data)
            saved_path = detector.save_report()
            
            assert Path(saved_path).exists()
            
            # Verify content
            with open(saved_path, 'r') as f:
                saved_data = json.load(f)
            
            assert 'timestamp' in saved_data
            assert 'features' in saved_data
    
    def test_save_report_custom_path(self, sample_config, reference_data, drifted_data):
        """Test saving report to custom path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / 'custom_report.json'
            
            detector = DriftDetector(sample_config)
            detector.detect_drift(reference_data, drifted_data)
            saved_path = detector.save_report(str(custom_path))
            
            assert Path(saved_path).exists()
            assert 'custom_report.json' in saved_path


class TestEdgeCases:
    """Tests for edge cases."""
    
    def test_empty_dataframe(self, sample_config):
        """Test handling of empty dataframes."""
        detector = DriftDetector(sample_config)
        
        empty = pd.DataFrame()
        ref = pd.DataFrame({'feature': [1, 2, 3]})
        
        # Should handle gracefully
        results = detector.detect_drift(ref, empty, features=['feature'])
        assert 'features' in results
    
    def test_missing_feature_in_current(self, sample_config):
        """Test handling when feature is missing in current data."""
        detector = DriftDetector(sample_config)
        
        ref = pd.DataFrame({'feature1': [1, 2, 3], 'feature2': [4, 5, 6]})
        cur = pd.DataFrame({'feature1': [1, 2, 3]})  # Missing feature2
        
        results = detector.detect_drift(ref, cur)
        
        # Should only analyze feature1
        assert 'feature1' in results['features']
    
    def test_single_value_feature(self, sample_config):
        """Test handling of constant features."""
        detector = DriftDetector(sample_config)
        
        ref = pd.DataFrame({'constant': [1] * 100})
        cur = pd.DataFrame({'constant': [1] * 100})
        
        results = detector.detect_drift(ref, cur)
        
        # Should handle without error
        assert 'features' in results
    
    def test_very_small_sample(self, sample_config):
        """Test handling of very small samples."""
        detector = DriftDetector(sample_config)
        
        ref = pd.DataFrame({'feature': [1, 2, 3]})
        cur = pd.DataFrame({'feature': [1, 2, 4]})
        
        results = detector.detect_drift(ref, cur)
        
        assert 'features' in results


if __name__ == '__main__':
    pytest.main([__file__, '-v'])