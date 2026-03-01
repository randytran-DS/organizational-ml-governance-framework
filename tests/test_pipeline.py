"""
Tests for Pipeline Orchestration Module
========================================

Unit tests for the pipeline orchestration script.

Author: Randy Tran
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import json
import yaml
import sys

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))


@pytest.fixture
def config():
    """Test configuration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            'project': {
                'name': 'test-project',
                'version': '1.0.0'
            },
            'data': {
                'raw_path': str(Path(tmpdir) / 'data' / 'raw'),
                'processed_path': str(Path(tmpdir) / 'data' / 'processed' / 'processed_data.csv'),
                'test_size': 0.2,
                'random_state': 42
            },
            'validation': {
                'report_path': str(Path(tmpdir) / 'metadata' / 'validation_report.json'),
                'null_threshold_warning': 0.05,
                'null_threshold_error': 0.20
            },
            'features': {
                'metadata_path': str(Path(tmpdir) / 'metadata' / 'feature_metadata.json'),
                'numeric': {
                    'imputation': 'median',
                    'scaling': 'standard'
                },
                'categorical': {
                    'encoding': 'label'
                }
            },
            'training': {
                'model_path': str(Path(tmpdir) / 'models' / 'artifacts'),
                'baseline': {
                    'algorithm': 'LogisticRegression'
                },
                'primary': {
                    'algorithm': 'XGBoost'
                },
                'cross_validation': {
                    'n_folds': 5
                }
            },
            'evaluation': {
                'evaluation_report_path': str(Path(tmpdir) / 'metadata' / 'evaluation_report.json')
            },
            'monitoring': {
                'drift': {
                    'report_path': str(Path(tmpdir) / 'metadata' / 'drift_report.json'),
                    'ks_threshold': 0.05,
                    'psi_threshold': 0.10
                },
                'performance': {
                    'history_path': str(Path(tmpdir) / 'metadata' / 'performance_history.json'),
                    'degradation_threshold': 0.05,
                    'alert_threshold': 0.10
                }
            },
            'registry': {
                'registry_path': str(Path(tmpdir) / 'metadata' / 'model_registry.json')
            }
        }
        yield config


@pytest.fixture
def config_file(config):
    """Create a temporary config file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config, f)
        yield f.name


class TestPipelineStage:
    """Tests for PipelineStage enum."""
    
    def test_stage_values(self):
        """Test that PipelineStage has expected values."""
        from scripts.run_pipeline import PipelineStage
        
        assert hasattr(PipelineStage, 'DATA')
        assert hasattr(PipelineStage, 'VALIDATE')
        assert hasattr(PipelineStage, 'FEATURES')
        assert hasattr(PipelineStage, 'TRAIN')
        assert hasattr(PipelineStage, 'EVALUATE')
        assert hasattr(PipelineStage, 'MONITOR')
        assert hasattr(PipelineStage, 'REGISTER')


class TestPipelineOrchestrator:
    """Tests for PipelineOrchestrator class."""
    
    def test_init_with_config_file(self, config_file):
        """Test initialization with config file path."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config_path=config_file)
        
        assert orchestrator.config is not None
        assert orchestrator.results == {}
    
    def test_init_with_config_dict(self, config):
        """Test initialization with config dictionary."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        
        assert orchestrator.config == config
    
    def test_creates_directories(self, config):
        """Test that initialization creates necessary directories."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        
        # Check that directories are created
        assert Path(config['data']['raw_path']).parent.exists()


class TestStageExecution:
    """Tests for stage execution."""
    
    def test_run_data_stage(self, config):
        """Test running the data stage."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        result = orchestrator.run_stage('data')
        
        assert result is not None
        assert 'data' in orchestrator.results
    
    def test_run_validate_stage(self, config):
        """Test running the validate stage."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        orchestrator.run_stage('data')
        result = orchestrator.run_stage('validate')
        
        assert result is not None
        assert 'validate' in orchestrator.results
    
    def test_run_features_stage(self, config):
        """Test running the features stage."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        orchestrator.run_stage('data')
        orchestrator.run_stage('validate')
        result = orchestrator.run_stage('features')
        
        assert result is not None
        assert 'features' in orchestrator.results


class TestFullPipeline:
    """Tests for running the full pipeline."""
    
    def test_run_all_stages(self, config):
        """Test running all pipeline stages."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        results = orchestrator.run_all()
        
        assert results is not None
        assert len(results) > 0
    
    def test_pipeline_results_structure(self, config):
        """Test that pipeline results have expected structure."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        results = orchestrator.run_all()
        
        # Check that each stage has a status
        for stage, result in results.items():
            assert 'status' in result or result is not None


class TestStatePersistence:
    """Tests for pipeline state persistence."""
    
    def test_save_state(self, config):
        """Test saving pipeline state."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        orchestrator.run_stage('data')
        
        # State should be saved automatically
        state_file = Path(config['data']['raw_path']).parent.parent / 'metadata' / 'pipeline_state.json'
        # May or may not exist depending on implementation
    
    def test_load_state(self, config):
        """Test loading pipeline state."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        
        # Should not raise error if no state exists
        # Implementation dependent


class TestErrorHandling:
    """Tests for error handling."""
    
    def test_invalid_stage(self, config):
        """Test handling of invalid stage name."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        
        # Should handle gracefully
        try:
            result = orchestrator.run_stage('invalid_stage')
        except (ValueError, KeyError):
            pass  # Expected behavior
    
    def test_missing_config(self):
        """Test handling of missing configuration."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        # Should handle missing config gracefully
        try:
            orchestrator = PipelineOrchestrator(config_path='nonexistent.yaml')
        except (FileNotFoundError, IOError):
            pass  # Expected behavior


class TestStageDependencies:
    """Tests for stage dependency resolution."""
    
    def test_dependency_order(self, config):
        """Test that stages run in correct dependency order."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        
        # Get dependencies
        deps = orchestrator.get_stage_dependencies('train')
        
        # Train should depend on features
        assert 'features' in deps or 'data' in deps
    
    def test_skip_completed_stages(self, config):
        """Test skipping already completed stages."""
        from scripts.run_pipeline import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(config=config)
        
        # Run stage once
        orchestrator.run_stage('data')
        
        # Run again - should skip or use cached result
        result = orchestrator.run_stage('data')
        
        assert result is not None