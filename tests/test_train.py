"""
Tests for Model Training Module
===============================

Unit tests for the ModelTrainer class including:
- Data loading and splitting
- Model training (baseline, RF, XGBoost)
- Cross-validation
- Model selection and saving

Author: Randy Tran
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import yaml

# Import the module to test
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.train import ModelTrainer


@pytest.fixture
def sample_config():
    """Create a sample configuration for testing."""
    return {
        'project': {
            'name': 'test-project',
            'version': '1.0.0'
        },
        'data': {
            'processed_path': 'data/processed/processed_data.csv',
            'test_size': 0.2,
            'random_state': 42,
            'stratify': True
        },
        'training': {
            'baseline': {
                'algorithm': 'logistic_regression',
                'params': {
                    'max_iter': 1000,
                    'class_weight': 'balanced',
                    'random_state': 42
                }
            },
            'primary': {
                'algorithm': 'xgboost',
                'params': {
                    'n_estimators': 10,
                    'max_depth': 3,
                    'learning_rate': 0.1,
                    'random_state': 42
                }
            },
            'alternative': {
                'algorithm': 'random_forest',
                'params': {
                    'n_estimators': 10,
                    'max_depth': 3,
                    'class_weight': 'balanced',
                    'random_state': 42
                }
            },
            'cross_validation': {
                'enabled': True,
                'n_folds': 3,
                'stratified': True,
                'scoring': 'roc_auc'
            },
            'imbalance': {
                'detect': True,
                'threshold': 0.1,
                'strategy': 'scale_pos_weight'
            },
            'model_artifacts_path': 'models/artifacts/',
            'model_registry_path': 'metadata/model_registry.json'
        }
    }


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n_samples = 200
    
    data = pd.DataFrame({
        'feature_1': np.random.randn(n_samples),
        'feature_2': np.random.randn(n_samples),
        'feature_3': np.random.rand(n_samples),
        'feature_4': np.random.randint(0, 100, n_samples),
        'is_fraud': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    })
    
    return data


@pytest.fixture
def temp_dir(sample_data):
    """Create a temporary directory with test data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create directory structure
        Path(tmpdir).joinpath('data/processed').mkdir(parents=True, exist_ok=True)
        Path(tmpdir).joinpath('models/artifacts').mkdir(parents=True, exist_ok=True)
        Path(tmpdir).joinpath('metadata').mkdir(parents=True, exist_ok=True)
        
        # Save sample data
        data_path = Path(tmpdir) / 'data/processed/processed_data.csv'
        sample_data.to_csv(data_path, index=False)
        
        yield Path(tmpdir)


class TestModelTrainerInit:
    """Tests for ModelTrainer initialization."""
    
    def test_init_with_valid_config(self, sample_config):
        """Test initialization with valid configuration."""
        trainer = ModelTrainer(sample_config)
        
        assert trainer.config == sample_config
        assert trainer.training_config == sample_config['training']
        assert trainer.models == {}
        assert trainer.training_metadata == {}
    
    def test_init_creates_directories(self, sample_config, temp_dir):
        """Test that initialization creates required directories."""
        sample_config['training']['model_artifacts_path'] = str(temp_dir / 'models/artifacts/')
        sample_config['training']['model_registry_path'] = str(temp_dir / 'metadata/model_registry.json')
        
        trainer = ModelTrainer(sample_config)
        
        assert trainer.artifacts_path.exists()
        assert trainer.registry_path.parent.exists()


class TestDataLoading:
    """Tests for data loading functionality."""
    
    def test_load_data_success(self, sample_config, temp_dir):
        """Test successful data loading."""
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        trainer = ModelTrainer(sample_config)
        
        X_train, X_test, y_train, y_test = trainer.load_data()
        
        assert len(X_train) > 0
        assert len(X_test) > 0
        assert len(X_train) + len(X_test) == 200  # Total samples
        assert len(y_train) == len(X_train)
        assert len(y_test) == len(X_test)
    
    def test_load_data_file_not_found(self, sample_config):
        """Test data loading with missing file."""
        sample_config['data']['processed_path'] = 'nonexistent/path.csv'
        trainer = ModelTrainer(sample_config)
        
        with pytest.raises(FileNotFoundError):
            trainer.load_data()
    
    def test_load_data_missing_target_column(self, sample_config, temp_dir):
        """Test data loading when target column is missing."""
        # Create data without target column
        data = pd.DataFrame({
            'feature_1': [1, 2, 3],
            'feature_2': [4, 5, 6]
        })
        data_path = temp_dir / 'data/processed/no_target.csv'
        data.to_csv(data_path, index=False)
        
        sample_config['data']['processed_path'] = str(data_path)
        trainer = ModelTrainer(sample_config)
        
        with pytest.raises(ValueError, match="Target column"):
            trainer.load_data(target_column='is_fraud')
    
    def test_stratified_split(self, sample_config, temp_dir):
        """Test that stratified split preserves class distribution."""
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        sample_config['data']['stratify'] = True
        trainer = ModelTrainer(sample_config)
        
        trainer.load_data()
        
        # Check that stratification preserved class ratios
        train_class_ratio = trainer.y_train.mean()
        test_class_ratio = trainer.y_test.mean()
        
        # Ratios should be similar (within 1%)
        assert abs(train_class_ratio - test_class_ratio) < 0.01


class TestClassImbalance:
    """Tests for class imbalance detection."""
    
    def test_check_class_imbalance_balanced(self, sample_config):
        """Test imbalance detection with balanced data."""
        trainer = ModelTrainer(sample_config)
        trainer.y_train = pd.Series([0] * 100 + [1] * 100)
        
        result = trainer.check_class_imbalance()
        
        assert result['is_imbalanced'] == False
        assert result['minority_class_percentage'] == 50.0
    
    def test_check_class_imbalance_imbalanced(self, sample_config):
        """Test imbalance detection with imbalanced data."""
        trainer = ModelTrainer(sample_config)
        trainer.y_train = pd.Series([0] * 95 + [1] * 5)
        
        result = trainer.check_class_imbalance()
        
        assert result['is_imbalanced'] == True
        assert result['minority_class_percentage'] == 5.0
    
    def test_get_scale_pos_weight(self, sample_config):
        """Test scale_pos_weight calculation."""
        trainer = ModelTrainer(sample_config)
        trainer.y_train = pd.Series([0] * 90 + [1] * 10)
        
        scale_weight = trainer.get_scale_pos_weight()
        
        assert scale_weight == 9.0  # 90/10


class TestModelTraining:
    """Tests for model training."""
    
    def test_train_baseline_model(self, sample_config, temp_dir):
        """Test baseline model training."""
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        trainer = ModelTrainer(sample_config)
        trainer.load_data()
        
        model, metadata = trainer.train_baseline_model()
        
        assert model is not None
        assert 'LogisticRegression' in str(type(model))
        assert 'metrics' in metadata
        assert 'roc_auc' in metadata['metrics']
        assert 'feature_names' in metadata
    
    def test_train_random_forest(self, sample_config, temp_dir):
        """Test Random Forest training."""
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        trainer = ModelTrainer(sample_config)
        trainer.load_data()
        
        model, metadata = trainer.train_random_forest()
        
        assert model is not None
        assert 'RandomForest' in str(type(model))
        assert 'feature_importance' in metadata
    
    def test_train_xgboost(self, sample_config, temp_dir):
        """Test XGBoost training."""
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        trainer = ModelTrainer(sample_config)
        trainer.load_data()
        
        model, metadata = trainer.train_xgboost()
        
        # XGBoost might not be installed
        if model is not None:
            assert 'XGB' in str(type(model))
            assert 'feature_importance' in metadata
    
    def test_metrics_computation(self, sample_config):
        """Test metrics computation."""
        trainer = ModelTrainer(sample_config)
        
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1])
        y_prob = np.array([0.3, 0.6, 0.7, 0.9])
        
        metrics = trainer._compute_metrics(y_true, y_pred, y_prob)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        assert 0 <= metrics['roc_auc'] <= 1


class TestCrossValidation:
    """Tests for cross-validation."""
    
    def test_cross_validate(self, sample_config, temp_dir):
        """Test cross-validation."""
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        sample_config['training']['cross_validation']['n_folds'] = 3
        trainer = ModelTrainer(sample_config)
        trainer.load_data()
        
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(random_state=42)
        
        cv_results = trainer.cross_validate(model, n_folds=3)
        
        assert 'scores' in cv_results
        assert 'mean_score' in cv_results
        assert 'std_score' in cv_results
        assert len(cv_results['scores']) == 3


class TestModelSelection:
    """Tests for model selection."""
    
    def test_select_best_model(self, sample_config, temp_dir):
        """Test best model selection."""
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        trainer = ModelTrainer(sample_config)
        trainer.load_data()
        
        # Train models
        trainer.train_baseline_model()
        trainer.train_random_forest()
        
        # Select best
        best_name, best_model, best_metadata = trainer.select_best_model()
        
        assert best_name in ['baseline', 'random_forest', 'xgboost']
        assert best_model is not None
        assert 'metrics' in best_metadata
    
    def test_select_best_model_no_models(self, sample_config):
        """Test selection with no trained models."""
        trainer = ModelTrainer(sample_config)
        
        with pytest.raises(ValueError, match="No models trained"):
            trainer.select_best_model()


class TestModelSaving:
    """Tests for model saving."""
    
    def test_save_model(self, sample_config, temp_dir):
        """Test model saving."""
        sample_config['training']['model_artifacts_path'] = str(temp_dir / 'models/artifacts/')
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        trainer = ModelTrainer(sample_config)
        trainer.load_data()
        
        model, metadata = trainer.train_baseline_model()
        model_path = trainer.save_model(model, 'test_model', metadata)
        
        assert Path(model_path).exists()
        assert model_path.endswith('.pkl')


class TestTrainingPipeline:
    """Tests for the full training pipeline."""
    
    def test_run_training_pipeline(self, sample_config, temp_dir):
        """Test complete training pipeline."""
        sample_config['data']['processed_path'] = str(temp_dir / 'data/processed/processed_data.csv')
        sample_config['training']['model_artifacts_path'] = str(temp_dir / 'models/artifacts/')
        sample_config['training']['model_registry_path'] = str(temp_dir / 'metadata/model_registry.json')
        
        trainer = ModelTrainer(sample_config)
        results = trainer.run_training_pipeline()
        
        assert 'training_timestamp' in results
        assert 'models_trained' in results
        assert 'best_model' in results
        assert 'metrics' in results['best_model']
        assert len(results['models_trained']) >= 2  # At least baseline and RF


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_empty_data(self, sample_config, temp_dir):
        """Test handling of empty data."""
        empty_data = pd.DataFrame(columns=['feature_1', 'feature_2', 'is_fraud'])
        data_path = temp_dir / 'data/processed/empty.csv'
        empty_data.to_csv(data_path, index=False)
        
        sample_config['data']['processed_path'] = str(data_path)
        trainer = ModelTrainer(sample_config)
        
        with pytest.raises(ValueError):
            trainer.load_data()
    
    def test_single_class_data(self, sample_config, temp_dir):
        """Test handling of single-class data."""
        single_class = pd.DataFrame({
            'feature_1': [1, 2, 3],
            'feature_2': [4, 5, 6],
            'is_fraud': [0, 0, 0]
        })
        data_path = temp_dir / 'data/processed/single_class.csv'
        single_class.to_csv(data_path, index=False)
        
        sample_config['data']['processed_path'] = str(data_path)
        trainer = ModelTrainer(sample_config)
        
        # Should load but might fail during training
        trainer.load_data()
        # Training with single class should handle gracefully
        # This depends on implementation


if __name__ == '__main__':
    pytest.main([__file__, '-v'])