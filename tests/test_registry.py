"""
Unit Tests for Model Registry Module
=====================================

Tests cover:
- Model registration
- Status transitions
- Approval workflow
- Model comparison
- Registry persistence

Author: Randy Tran
"""

import pytest
import json
import tempfile
from pathlib import Path
from datetime import datetime
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.registry import ModelRegistry


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield {
            'training': {
                'model_registry_path': str(Path(tmpdir) / 'model_registry.json')
            },
            'registry': {
                'stages': ['development', 'staging', 'validated', 'production', 'deprecated'],
                'approval': {
                    'required_for': ['staging', 'production']
                }
            }
        }


@pytest.fixture
def sample_metrics():
    """Sample model metrics for testing."""
    return {
        'roc_auc': 0.95,
        'f1': 0.87,
        'precision': 0.85,
        'recall': 0.89
    }


@pytest.fixture
def sample_features():
    """Sample feature list for testing."""
    return ['amount', 'hour', 'customer_age', 'account_age_days']


class TestModelRegistryInit:
    """Tests for ModelRegistry initialization."""
    
    def test_init_creates_empty_registry(self, sample_config):
        """Test initialization creates empty registry."""
        registry = ModelRegistry(sample_config)
        
        assert registry.registry['models'] == []
        assert registry.registry['current_production'] is None
    
    def test_init_loads_existing_registry(self, sample_config):
        """Test initialization loads existing registry file."""
        # Create existing registry
        registry_path = Path(sample_config['training']['model_registry_path'])
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        
        existing_data = {
            'models': [{'model_id': 'existing_model'}],
            'current_production': 'existing_model'
        }
        with open(registry_path, 'w') as f:
            json.dump(existing_data, f)
        
        registry = ModelRegistry(sample_config)
        
        assert len(registry.registry['models']) == 1
        assert registry.registry['current_production'] == 'existing_model'


class TestModelRegistration:
    """Tests for model registration."""
    
    def test_register_model_basic(self, sample_config, sample_metrics, sample_features):
        """Test basic model registration."""
        registry = ModelRegistry(sample_config)
        
        entry = registry.register_model(
            model_id='v1.0.0',
            algorithm='XGBoost',
            features=sample_features,
            metrics=sample_metrics,
            owner='Test User'
        )
        
        assert entry['model_id'] == 'v1.0.0'
        assert entry['algorithm'] == 'XGBoost'
        assert entry['status'] == 'development'
        assert entry['owner'] == 'Test User'
    
    def test_register_model_with_hyperparameters(self, sample_config, sample_metrics, sample_features):
        """Test model registration with hyperparameters."""
        registry = ModelRegistry(sample_config)
        
        hyperparams = {'n_estimators': 100, 'max_depth': 6}
        
        entry = registry.register_model(
            model_id='v1.0.0',
            algorithm='XGBoost',
            features=sample_features,
            metrics=sample_metrics,
            hyperparameters=hyperparams
        )
        
        assert entry['hyperparameters'] == hyperparams
    
    def test_register_model_persists(self, sample_config, sample_metrics, sample_features):
        """Test model registration persists to file."""
        registry = ModelRegistry(sample_config)
        
        registry.register_model(
            model_id='v1.0.0',
            algorithm='XGBoost',
            features=sample_features,
            metrics=sample_metrics
        )
        
        # Reload registry
        registry2 = ModelRegistry(sample_config)
        
        assert len(registry2.registry['models']) == 1
    
    def test_register_multiple_models(self, sample_config, sample_metrics, sample_features):
        """Test registering multiple models."""
        registry = ModelRegistry(sample_config)
        
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        registry.register_model('v1.1.0', 'RandomForest', sample_features, sample_metrics)
        
        assert len(registry.registry['models']) == 2


class TestStatusTransitions:
    """Tests for model status transitions."""
    
    def test_transition_status_valid(self, sample_config, sample_metrics, sample_features):
        """Test valid status transition."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        
        result = registry.transition_status('v1.0.0', 'staging')
        
        assert result is True
        model = registry.get_model('v1.0.0')
        assert model['status'] == 'staging'
    
    def test_transition_status_invalid(self, sample_config, sample_metrics, sample_features):
        """Test invalid status transition raises error."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        
        with pytest.raises(ValueError, match='Invalid status'):
            registry.transition_status('v1.0.0', 'invalid_status')
    
    def test_transition_status_nonexistent_model(self, sample_config):
        """Test transition for nonexistent model returns False."""
        registry = ModelRegistry(sample_config)
        
        result = registry.transition_status('nonexistent', 'staging')
        
        assert result is False
    
    def test_transition_to_production_updates_current(self, sample_config, sample_metrics, sample_features):
        """Test transitioning to production updates current_production."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        
        registry.transition_status('v1.0.0', 'staging')
        registry.transition_status('v1.0.0', 'validated')
        registry.transition_status('v1.0.0', 'production')
        
        assert registry.registry['current_production'] == 'v1.0.0'
    
    def test_status_history_tracking(self, sample_config, sample_metrics, sample_features):
        """Test status history is tracked."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        
        registry.transition_status('v1.0.0', 'staging', actor='test_user')
        
        model = registry.get_model('v1.0.0')
        assert len(model['status_history']) == 2  # development + staging
        assert model['status_history'][-1]['actor'] == 'test_user'


class TestApprovalWorkflow:
    """Tests for approval workflow."""
    
    def test_approve_model(self, sample_config, sample_metrics, sample_features):
        """Test model approval."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        
        result = registry.approve_model('v1.0.0', 'Lead Data Scientist')
        
        assert result is True
        model = registry.get_model('v1.0.0')
        assert model['approver'] == 'Lead Data Scientist'
        assert model['approval_date'] is not None
    
    def test_approve_nonexistent_model(self, sample_config):
        """Test approving nonexistent model returns False."""
        registry = ModelRegistry(sample_config)
        
        result = registry.approve_model('nonexistent', 'Approver')
        
        assert result is False


class TestModelRetrieval:
    """Tests for model retrieval."""
    
    def test_get_model_existing(self, sample_config, sample_metrics, sample_features):
        """Test getting existing model."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        
        model = registry.get_model('v1.0.0')
        
        assert model is not None
        assert model['model_id'] == 'v1.0.0'
    
    def test_get_model_nonexistent(self, sample_config):
        """Test getting nonexistent model returns None."""
        registry = ModelRegistry(sample_config)
        
        model = registry.get_model('nonexistent')
        
        assert model is None
    
    def test_get_production_model(self, sample_config, sample_metrics, sample_features):
        """Test getting current production model."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        registry.transition_status('v1.0.0', 'production')
        
        model = registry.get_production_model()
        
        assert model is not None
        assert model['model_id'] == 'v1.0.0'
    
    def test_get_production_model_none(self, sample_config):
        """Test getting production model when none exists."""
        registry = ModelRegistry(sample_config)
        
        model = registry.get_production_model()
        
        assert model is None
    
    def test_list_models_all(self, sample_config, sample_metrics, sample_features):
        """Test listing all models."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        registry.register_model('v1.1.0', 'RandomForest', sample_features, sample_metrics)
        
        models = registry.list_models()
        
        assert len(models) == 2
    
    def test_list_models_by_status(self, sample_config, sample_metrics, sample_features):
        """Test listing models filtered by status."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        registry.register_model('v1.1.0', 'RandomForest', sample_features, sample_metrics)
        registry.transition_status('v1.0.0', 'production')
        
        prod_models = registry.list_models(status='production')
        dev_models = registry.list_models(status='development')
        
        assert len(prod_models) == 1
        assert len(dev_models) == 1


class TestModelComparison:
    """Tests for model comparison."""
    
    def test_compare_models(self, sample_config, sample_features):
        """Test comparing multiple models."""
        registry = ModelRegistry(sample_config)
        
        registry.register_model('v1.0.0', 'XGBoost', sample_features, 
                               {'roc_auc': 0.95, 'f1': 0.87})
        registry.register_model('v1.1.0', 'RandomForest', sample_features,
                               {'roc_auc': 0.92, 'f1': 0.85})
        
        comparison = registry.compare_models(['v1.0.0', 'v1.1.0'])
        
        assert len(comparison) == 2
        assert comparison['v1.0.0']['metrics']['roc_auc'] == 0.95
        assert comparison['v1.1.0']['metrics']['roc_auc'] == 0.92
    
    def test_compare_models_nonexistent(self, sample_config, sample_features):
        """Test comparison handles nonexistent models."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, {'roc_auc': 0.95})
        
        comparison = registry.compare_models(['v1.0.0', 'nonexistent'])
        
        assert len(comparison) == 1  # Only existing model included


class TestDeprecation:
    """Tests for model deprecation."""
    
    def test_deprecate_model(self, sample_config, sample_metrics, sample_features):
        """Test deprecating a model."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        
        result = registry.deprecate_model('v1.0.0', reason='Replaced by v1.1.0')
        
        assert result is True
        model = registry.get_model('v1.0.0')
        assert model['status'] == 'deprecated'
        assert model['deprecation_reason'] == 'Replaced by v1.1.0'


class TestRegistrySummary:
    """Tests for registry summary."""
    
    def test_get_registry_summary(self, sample_config, sample_metrics, sample_features):
        """Test getting registry summary."""
        registry = ModelRegistry(sample_config)
        registry.register_model('v1.0.0', 'XGBoost', sample_features, sample_metrics)
        registry.register_model('v1.1.0', 'RandomForest', sample_features, sample_metrics)
        registry.transition_status('v1.0.0', 'production')
        
        summary = registry.get_registry_summary()
        
        assert summary['total_models'] == 2
        assert summary['current_production'] == 'v1.0.0'
        assert 'status_counts' in summary


if __name__ == '__main__':
    pytest.main([__file__, '-v'])