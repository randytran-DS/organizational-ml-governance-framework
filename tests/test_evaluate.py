"""
Tests for Model Evaluation Module
==================================

Unit tests for the ModelEvaluator class.

Author: Randy Tran
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import json

from models.evaluate import ModelEvaluator


@pytest.fixture
def config():
    """Test configuration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            'evaluation': {
                'evaluation_report_path': str(Path(tmpdir) / 'evaluation_report.json')
            }
        }
        yield config


@pytest.fixture
def sample_data():
    """Sample test data."""
    np.random.seed(42)
    n_samples = 100
    
    X = pd.DataFrame({
        'feature_1': np.random.randn(n_samples),
        'feature_2': np.random.randn(n_samples),
        'feature_3': np.random.randn(n_samples)
    })
    
    y_true = np.random.randint(0, 2, n_samples)
    y_pred = np.where(X['feature_1'] > 0, 1, 0)
    y_prob = np.clip(X['feature_1'] * 0.5 + 0.5 + np.random.randn(n_samples) * 0.1, 0, 1)
    
    return X, y_true, y_pred, y_prob


@pytest.fixture
def mock_model(sample_data):
    """Mock model for testing."""
    from sklearn.linear_model import LogisticRegression
    
    X, y_true, _, _ = sample_data
    model = LogisticRegression(random_state=42)
    model.fit(X, y_true)
    return model


class TestModelEvaluatorInit:
    """Tests for ModelEvaluator initialization."""
    
    def test_init_with_config(self, config):
        """Test initialization with config."""
        evaluator = ModelEvaluator(config)
        assert evaluator.config == config
        assert evaluator.evaluation_results == {}
    
    def test_init_creates_report_directory(self, config):
        """Test that initialization creates report directory."""
        evaluator = ModelEvaluator(config)
        assert evaluator.report_path.parent.exists()


class TestComputeAllMetrics:
    """Tests for compute_all_metrics method."""
    
    def test_compute_all_metrics_returns_dict(self, config, sample_data):
        """Test that compute_all_metrics returns a dictionary."""
        _, y_true, y_pred, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        metrics = evaluator.compute_all_metrics(y_true, y_pred, y_prob)
        
        assert isinstance(metrics, dict)
    
    def test_compute_all_metrics_contains_expected_keys(self, config, sample_data):
        """Test that metrics contain all expected keys."""
        _, y_true, y_pred, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        metrics = evaluator.compute_all_metrics(y_true, y_pred, y_prob)
        
        expected_keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 
                         'average_precision', 'brier_score']
        for key in expected_keys:
            assert key in metrics
    
    def test_compute_all_metrics_values_between_0_and_1(self, config, sample_data):
        """Test that all metric values are between 0 and 1."""
        _, y_true, y_pred, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        metrics = evaluator.compute_all_metrics(y_true, y_pred, y_prob)
        
        for key, value in metrics.items():
            assert 0 <= value <= 1, f"{key} = {value} is not between 0 and 1"
    
    def test_compute_all_metrics_perfect_predictions(self, config):
        """Test metrics with perfect predictions."""
        evaluator = ModelEvaluator(config)
        
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1, 1])
        y_prob = np.array([0.1, 0.9, 0.1, 0.9, 0.9])
        
        metrics = evaluator.compute_all_metrics(y_true, y_pred, y_prob)
        
        assert metrics['accuracy'] == 1.0
        assert metrics['precision'] == 1.0
        assert metrics['recall'] == 1.0
        assert metrics['f1'] == 1.0


class TestComputeConfusionMatrix:
    """Tests for compute_confusion_matrix method."""
    
    def test_compute_confusion_matrix_returns_dict(self, config):
        """Test that confusion matrix returns a dictionary."""
        evaluator = ModelEvaluator(config)
        
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 0, 1])
        
        result = evaluator.compute_confusion_matrix(y_true, y_pred)
        
        assert isinstance(result, dict)
    
    def test_compute_confusion_matrix_correct_values(self, config):
        """Test confusion matrix values are correct."""
        evaluator = ModelEvaluator(config)
        
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 0, 1])
        
        result = evaluator.compute_confusion_matrix(y_true, y_pred)
        
        assert result['true_positives'] == 2
        assert result['true_negatives'] == 3
        assert result['false_positives'] == 0
        assert result['false_negatives'] == 1
    
    def test_compute_confusion_matrix_specificity(self, config):
        """Test specificity calculation."""
        evaluator = ModelEvaluator(config)
        
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1, 1])
        
        result = evaluator.compute_confusion_matrix(y_true, y_pred)
        
        assert result['specificity'] == 0.5


class TestOptimizeThreshold:
    """Tests for optimize_threshold method."""
    
    def test_optimize_threshold_returns_dict(self, config, sample_data):
        """Test that optimize_threshold returns a dictionary."""
        _, y_true, _, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.optimize_threshold(y_true, y_prob)
        
        assert isinstance(result, dict)
    
    def test_optimize_threshold_contains_expected_keys(self, config, sample_data):
        """Test that result contains expected keys."""
        _, y_true, _, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.optimize_threshold(y_true, y_prob)
        
        assert 'optimal_threshold' in result
        assert 'best_score' in result
        assert 'metric_optimized' in result
    
    def test_optimize_threshold_between_0_and_1(self, config, sample_data):
        """Test that optimal threshold is between 0 and 1."""
        _, y_true, _, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.optimize_threshold(y_true, y_prob)
        
        assert 0 <= result['optimal_threshold'] <= 1


class TestComputeCalibration:
    """Tests for compute_calibration method."""
    
    def test_compute_calibration_returns_dict(self, config, sample_data):
        """Test that compute_calibration returns a dictionary."""
        _, y_true, _, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.compute_calibration(y_true, y_prob)
        
        assert isinstance(result, dict)
    
    def test_compute_calibration_contains_expected_keys(self, config, sample_data):
        """Test that result contains expected keys."""
        _, y_true, _, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.compute_calibration(y_true, y_prob)
        
        assert 'prob_true' in result
        assert 'prob_pred' in result
        assert 'n_bins' in result
        assert 'calibration_error' in result
    
    def test_compute_calibration_custom_bins(self, config, sample_data):
        """Test calibration with custom number of bins."""
        _, y_true, _, y_prob = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.compute_calibration(y_true, y_prob, n_bins=5)
        
        assert result['n_bins'] == 5


class TestGenerateShapExplanations:
    """Tests for generate_shap_explanations method."""
    
    def test_generate_shap_returns_dict(self, config, mock_model, sample_data):
        """Test that SHAP explanations returns a dictionary."""
        X, _, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.generate_shap_explanations(mock_model, X)
        
        assert isinstance(result, dict)
    
    def test_generate_shap_contains_enabled_key(self, config, mock_model, sample_data):
        """Test that result contains enabled key."""
        X, _, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.generate_shap_explanations(mock_model, X)
        
        assert 'enabled' in result
    
    def test_generate_shap_with_sampling(self, config, mock_model):
        """Test SHAP with large dataset (sampling)."""
        np.random.seed(42)
        X_large = pd.DataFrame(np.random.randn(5000, 3), columns=['f1', 'f2', 'f3'])
        evaluator = ModelEvaluator(config)
        
        result = evaluator.generate_shap_explanations(mock_model, X_large, n_samples=100)
        
        assert 'n_samples_used' in result


class TestEvaluateModel:
    """Tests for evaluate_model method."""
    
    def test_evaluate_model_returns_dict(self, config, mock_model, sample_data):
        """Test that evaluate_model returns a dictionary."""
        X, y_true, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.evaluate_model(mock_model, X, y_true, 'test_model')
        
        assert isinstance(result, dict)
    
    def test_evaluate_model_stores_results(self, config, mock_model, sample_data):
        """Test that evaluate_model stores results."""
        X, y_true, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        evaluator.evaluate_model(mock_model, X, y_true, 'test_model')
        
        assert 'test_model' in evaluator.evaluation_results
    
    def test_evaluate_model_contains_expected_keys(self, config, mock_model, sample_data):
        """Test that result contains all expected keys."""
        X, y_true, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        result = evaluator.evaluate_model(mock_model, X, y_true, 'test_model')
        
        expected_keys = ['model_name', 'evaluation_timestamp', 'n_samples', 
                         'metrics', 'confusion_matrix', 'threshold_optimization',
                         'calibration', 'explainability']
        for key in expected_keys:
            assert key in result


class TestSaveReport:
    """Tests for save_report method."""
    
    def test_save_report_creates_file(self, config, mock_model, sample_data):
        """Test that save_report creates a file."""
        X, y_true, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        evaluator.evaluate_model(mock_model, X, y_true, 'test_model')
        save_path = evaluator.save_report()
        
        assert Path(save_path).exists()
    
    def test_save_report_valid_json(self, config, mock_model, sample_data):
        """Test that saved report is valid JSON."""
        X, y_true, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        evaluator.evaluate_model(mock_model, X, y_true, 'test_model')
        save_path = evaluator.save_report()
        
        with open(save_path, 'r') as f:
            data = json.load(f)
        
        assert 'test_model' in data
    
    def test_save_report_custom_path(self, config, mock_model, sample_data):
        """Test saving report to custom path."""
        X, y_true, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            custom_path = f.name
        
        evaluator.evaluate_model(mock_model, X, y_true, 'test_model')
        save_path = evaluator.save_report(custom_path)
        
        assert Path(custom_path).exists()
        Path(custom_path).unlink()


class TestPrintSummary:
    """Tests for print_summary method."""
    
    def test_print_summary_no_results(self, config, capsys):
        """Test print_summary with no results."""
        evaluator = ModelEvaluator(config)
        evaluator.print_summary()
        # Should not raise an error
    
    def test_print_summary_with_results(self, config, mock_model, sample_data, capsys):
        """Test print_summary with results."""
        X, y_true, _, _ = sample_data
        evaluator = ModelEvaluator(config)
        
        evaluator.evaluate_model(mock_model, X, y_true, 'test_model')
        evaluator.print_summary()
        
        captured = capsys.readouterr()
        assert 'MODEL EVALUATION SUMMARY' in captured.out
        assert 'test_model' in captured.out