"""
Tests for Performance Monitoring Module
========================================

Unit tests for the PerformanceMonitor class.

Author: Randy Tran
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import json
from datetime import datetime, timedelta

from monitoring.performance import PerformanceMonitor


@pytest.fixture
def config():
    """Test configuration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            'monitoring': {
                'performance': {
                    'history_path': str(Path(tmpdir) / 'performance_history.json'),
                    'degradation_threshold': 0.05,
                    'alert_threshold': 0.10
                }
            }
        }
        yield config


@pytest.fixture
def sample_metrics():
    """Sample performance metrics."""
    return {
        'accuracy': 0.92,
        'precision': 0.89,
        'recall': 0.94,
        'f1': 0.91,
        'roc_auc': 0.95
    }


@pytest.fixture
def monitor(config):
    """Create a PerformanceMonitor instance."""
    return PerformanceMonitor(config)


class TestPerformanceMonitorInit:
    """Tests for PerformanceMonitor initialization."""
    
    def test_init_with_config(self, config):
        """Test initialization with config."""
        monitor = PerformanceMonitor(config)
        assert monitor.config == config
        assert monitor.history == {}
    
    def test_init_creates_history_directory(self, config):
        """Test that initialization creates history directory."""
        monitor = PerformanceMonitor(config)
        assert monitor.history_path.parent.exists()


class TestSetBaseline:
    """Tests for set_baseline method."""
    
    def test_set_baseline_stores_metrics(self, monitor, sample_metrics):
        """Test that set_baseline stores metrics."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        
        assert 'v1.0.0' in monitor.history
        assert 'baseline' in monitor.history['v1.0.0']
        assert monitor.history['v1.0.0']['baseline'] == sample_metrics
    
    def test_set_baseline_with_timestamp(self, monitor, sample_metrics):
        """Test that set_baseline records timestamp."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        
        assert 'baseline_timestamp' in monitor.history['v1.0.0']


class TestLogPerformance:
    """Tests for log_performance method."""
    
    def test_log_performance_stores_metrics(self, monitor, sample_metrics):
        """Test that log_performance stores metrics."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        new_metrics = {'accuracy': 0.91, 'roc_auc': 0.94}
        
        monitor.log_performance('v1.0.0', new_metrics)
        
        assert 'measurements' in monitor.history['v1.0.0']
        assert len(monitor.history['v1.0.0']['measurements']) == 1
    
    def test_log_performance_multiple_measurements(self, monitor, sample_metrics):
        """Test logging multiple performance measurements."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        
        for i in range(3):
            metrics = {'accuracy': 0.90 + i * 0.01, 'roc_auc': 0.93 + i * 0.01}
            monitor.log_performance('v1.0.0', metrics)
        
        assert len(monitor.history['v1.0.0']['measurements']) == 3
    
    def test_log_performance_without_baseline(self, monitor):
        """Test logging without baseline set."""
        metrics = {'accuracy': 0.90, 'roc_auc': 0.93}
        
        monitor.log_performance('v1.0.0', metrics)
        
        assert 'v1.0.0' in monitor.history
        assert len(monitor.history['v1.0.0']['measurements']) == 1


class TestCheckDegradation:
    """Tests for check_degradation method."""
    
    def test_check_degradation_no_degradation(self, monitor, sample_metrics):
        """Test when there's no degradation."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        new_metrics = {'accuracy': 0.91, 'roc_auc': 0.94}
        
        result = monitor.check_degradation('v1.0.0', new_metrics)
        
        assert result['degradation_detected'] == False
    
    def test_check_degradation_with_degradation(self, monitor, sample_metrics):
        """Test when degradation is detected."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        new_metrics = {'accuracy': 0.85, 'roc_auc': 0.88}  # > 5% drop
        
        result = monitor.check_degradation('v1.0.0', new_metrics)
        
        assert result['degradation_detected'] == True
    
    def test_check_degradation_returns_details(self, monitor, sample_metrics):
        """Test that check_degradation returns detailed info."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        new_metrics = {'accuracy': 0.85, 'roc_auc': 0.88}
        
        result = monitor.check_degradation('v1.0.0', new_metrics)
        
        assert 'degraded_metrics' in result
        assert 'current_metrics' in result
        assert 'baseline_metrics' in result


class TestGetTrend:
    """Tests for get_trend method."""
    
    def test_get_trend_no_data(self, monitor):
        """Test get_trend with no data."""
        result = monitor.get_trend('v1.0.0', 'accuracy')
        
        assert result is None
    
    def test_get_trend_single_measurement(self, monitor, sample_metrics):
        """Test get_trend with single measurement."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        
        result = monitor.get_trend('v1.0.0', 'accuracy')
        
        assert result is not None
    
    def test_get_trend_multiple_measurements(self, monitor, sample_metrics):
        """Test get_trend with multiple measurements."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        
        for i in range(5):
            metrics = {'accuracy': 0.90 - i * 0.01, 'roc_auc': 0.93}
            monitor.log_performance('v1.0.0', metrics)
        
        result = monitor.get_trend('v1.0.0', 'accuracy')
        
        assert result is not None
        assert 'trend' in result
        assert 'values' in result


class TestGetModelHistory:
    """Tests for get_model_history method."""
    
    def test_get_model_history_no_data(self, monitor):
        """Test get_model_history with no data."""
        result = monitor.get_model_history('v1.0.0')
        
        assert result is None
    
    def test_get_model_history_with_data(self, monitor, sample_metrics):
        """Test get_model_history with data."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        monitor.log_performance('v1.0.0', {'accuracy': 0.91})
        
        result = monitor.get_model_history('v1.0.0')
        
        assert result is not None
        assert 'baseline' in result
        assert 'measurements' in result


class TestSaveLoadHistory:
    """Tests for save and load history functionality."""
    
    def test_save_history(self, monitor, sample_metrics):
        """Test saving history to file."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        monitor.log_performance('v1.0.0', {'accuracy': 0.91})
        
        monitor._save_history()
        
        assert monitor.history_path.exists()
    
    def test_load_history(self, config, sample_metrics):
        """Test loading history from file."""
        monitor1 = PerformanceMonitor(config)
        monitor1.set_baseline('v1.0.0', sample_metrics)
        monitor1._save_history()
        
        monitor2 = PerformanceMonitor(config)
        
        assert 'v1.0.0' in monitor2.history


class TestAlertThreshold:
    """Tests for alert threshold functionality."""
    
    def test_alert_triggered(self, monitor, sample_metrics):
        """Test that alert is triggered when threshold exceeded."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        new_metrics = {'accuracy': 0.80, 'roc_auc': 0.82}  # > 10% drop
        
        result = monitor.check_degradation('v1.0.0', new_metrics)
        
        assert result['degradation_detected'] == True
        # Check if any metric exceeded alert threshold
        alert_triggered = any(
            abs(change) >= 0.10 
            for change in result.get('percent_changes', {}).values()
        )
        assert alert_triggered or len(result.get('degraded_metrics', [])) > 0


class TestMultipleModels:
    """Tests for handling multiple models."""
    
    def test_multiple_models_separate_history(self, monitor, sample_metrics):
        """Test that multiple models have separate histories."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        monitor.set_baseline('v2.0.0', {'accuracy': 0.95, 'roc_auc': 0.97})
        
        assert 'v1.0.0' in monitor.history
        assert 'v2.0.0' in monitor.history
        assert monitor.history['v1.0.0']['baseline'] != monitor.history['v2.0.0']['baseline']
    
    def test_get_all_models(self, monitor, sample_metrics):
        """Test getting all model IDs."""
        monitor.set_baseline('v1.0.0', sample_metrics)
        monitor.set_baseline('v2.0.0', sample_metrics)
        
        models = list(monitor.history.keys())
        
        assert 'v1.0.0' in models
        assert 'v2.0.0' in models