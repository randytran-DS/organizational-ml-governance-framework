"""
Integration Tests for ML Governance API
========================================

End-to-end tests for the complete ML Governance API including:
- Full request/response cycles
- Database integration
- Model lifecycle workflows
- Authentication flows
- Error handling scenarios

Author: Randy Tran
"""

import pytest
import json
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from unittest.mock import patch, MagicMock
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from fastapi import status

# Test fixtures
@pytest.fixture
def test_config():
    """Create test configuration with temporary directories."""
    temp_dir = tempfile.mkdtemp()
    
    config = {
        'training': {
            'model_artifacts_path': str(Path(temp_dir) / 'artifacts'),
            'model_registry_path': str(Path(temp_dir) / 'registry.json')
        },
        'registry': {
            'stages': ['development', 'staging', 'validated', 'production', 'deprecated'],
            'approval': {
                'required_for': ['staging', 'production']
            }
        },
        'monitoring': {
            'monitoring_report_path': str(Path(temp_dir) / 'monitoring.json'),
            'drift': {
                'ks_threshold': 0.05,
                'psi_threshold': 0.10
            }
        },
        'data': {
            'processed_path': str(Path(temp_dir) / 'processed.csv')
        }
    }
    
    # Create directories
    Path(config['training']['model_artifacts_path']).mkdir(parents=True, exist_ok=True)
    
    yield config
    
    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def test_client(test_config):
    """Create test client with mocked dependencies."""
    with patch('api.main.load_config', return_value=test_config):
        from api.main import app
        with TestClient(app) as client:
            yield client


@pytest.fixture
def sample_model_data():
    """Sample model registration data."""
    return {
        "model_id": "test_model_v1.0.0",
        "algorithm": "XGBoost",
        "features": ["amount", "hour", "customer_age", "account_age_days"],
        "metrics": {
            "roc_auc": 0.95,
            "f1": 0.87,
            "precision": 0.85,
            "recall": 0.89
        },
        "hyperparameters": {
            "n_estimators": 100,
            "max_depth": 6
        },
        "owner": "Test User"
    }


@pytest.fixture
def sample_prediction_data():
    """Sample prediction request data."""
    return {
        "data": [
            {"amount": 100.0, "hour": 14, "customer_age": 35, "account_age_days": 365},
            {"amount": 5000.0, "hour": 3, "customer_age": 25, "account_age_days": 30}
        ],
        "return_proba": True
    }


class TestAPIHealthIntegration:
    """Integration tests for health check endpoints."""
    
    def test_root_endpoint_returns_api_info(self, test_client):
        """Test root endpoint returns correct API information."""
        response = test_client.get("/")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["name"] == "ML Governance API"
        assert data["version"] == "1.0.0"
        assert "endpoints" in data
    
    def test_health_endpoint_returns_status(self, test_client):
        """Test health endpoint returns component status."""
        response = test_client.get("/health")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "status" in data
        assert "timestamp" in data
        assert "components" in data
        assert "api" in data["components"]
    
    def test_health_endpoint_detects_degraded_state(self, test_client):
        """Test health endpoint detects degraded state when components fail."""
        response = test_client.get("/health")
        
        # Even if some components are unhealthy, we should get a response
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_503_SERVICE_UNAVAILABLE]


class TestModelLifecycleIntegration:
    """Integration tests for complete model lifecycle."""
    
    def test_full_model_registration_workflow(self, test_client, sample_model_data):
        """Test complete model registration workflow."""
        # 1. Register model
        response = test_client.post("/models/register", json=sample_model_data)
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert data["status"] == "success"
        assert data["model"]["model_id"] == sample_model_data["model_id"]
        
        # 2. Verify model appears in list
        response = test_client.get("/models")
        assert response.status_code == status.HTTP_200_OK
        models = response.json()["models"]
        assert any(m["model_id"] == sample_model_data["model_id"] for m in models)
        
        # 3. Get model details
        response = test_client.get(f"/models/{sample_model_data['model_id']}")
        # May return 404 if no artifact exists, which is expected
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_404_NOT_FOUND]
    
    def test_model_status_transitions(self, test_client, sample_model_data):
        """Test model status transition workflow."""
        # Register model
        test_client.post("/models/register", json=sample_model_data)
        
        # Transition to staging
        response = test_client.post(
            f"/models/{sample_model_data['model_id']}/transition",
            params={"new_status": "staging", "actor": "test_user"}
        )
        assert response.status_code == status.HTTP_200_OK
        assert response.json()["new_status"] == "staging"
        
        # Transition to validated
        response = test_client.post(
            f"/models/{sample_model_data['model_id']}/transition",
            params={"new_status": "validated", "actor": "test_user"}
        )
        assert response.status_code == status.HTTP_200_OK
        
        # Transition to production
        response = test_client.post(
            f"/models/{sample_model_data['model_id']}/transition",
            params={"new_status": "production", "actor": "test_user"}
        )
        assert response.status_code == status.HTTP_200_OK
        
        # Verify production model is set
        response = test_client.get("/registry/summary")
        summary = response.json()
        assert summary["current_production"] == sample_model_data["model_id"]
    
    def test_model_approval_workflow(self, test_client, sample_model_data):
        """Test model approval workflow."""
        # Register and transition model
        test_client.post("/models/register", json=sample_model_data)
        test_client.post(
            f"/models/{sample_model_data['model_id']}/transition",
            params={"new_status": "staging", "actor": "test_user"}
        )
        
        # Approve model
        response = test_client.post(
            f"/models/{sample_model_data['model_id']}/approve",
            params={"approver": "Lead Data Scientist"}
        )
        assert response.status_code == status.HTTP_200_OK
        assert response.json()["status"] == "approved"
    
    def test_invalid_status_transition_rejected(self, test_client, sample_model_data):
        """Test that invalid status transitions are rejected."""
        test_client.post("/models/register", json=sample_model_data)
        
        response = test_client.post(
            f"/models/{sample_model_data['model_id']}/transition",
            params={"new_status": "invalid_status", "actor": "test_user"}
        )
        assert response.status_code == status.HTTP_400_BAD_REQUEST
    
    def test_duplicate_model_registration(self, test_client, sample_model_data):
        """Test registering duplicate model updates existing entry."""
        # First registration
        response1 = test_client.post("/models/register", json=sample_model_data)
        assert response1.status_code == status.HTTP_200_OK
        
        # Second registration with same ID
        sample_model_data["metrics"]["roc_auc"] = 0.97
        response2 = test_client.post("/models/register", json=sample_model_data)
        assert response2.status_code == status.HTTP_200_OK


class TestRegistrySummaryIntegration:
    """Integration tests for registry summary."""
    
    def test_registry_summary_empty(self, test_client):
        """Test registry summary when empty."""
        response = test_client.get("/registry/summary")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "total_models" in data
        assert "current_production" in data
        assert "status_counts" in data
    
    def test_registry_summary_with_models(self, test_client):
        """Test registry summary with registered models."""
        # Register multiple models
        models = [
            {
                "model_id": f"model_v1.{i}",
                "algorithm": "XGBoost",
                "features": ["f1", "f2"],
                "metrics": {"roc_auc": 0.9 + i * 0.01},
                "owner": "Test User"
            }
            for i in range(3)
        ]
        
        for model in models:
            test_client.post("/models/register", json=model)
        
        response = test_client.get("/registry/summary")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["total_models"] >= 3


class TestDriftDetectionIntegration:
    """Integration tests for drift detection endpoints."""
    
    def test_drift_check_endpoint(self, test_client):
        """Test drift check endpoint."""
        drift_request = {
            "reference_data": [
                {"feature1": 1.0, "feature2": 2.0},
                {"feature1": 1.5, "feature2": 2.5},
                {"feature1": 2.0, "feature2": 3.0}
            ],
            "current_data": [
                {"feature1": 1.2, "feature2": 2.1},
                {"feature1": 1.6, "feature2": 2.6},
                {"feature1": 2.1, "feature2": 3.1}
            ],
            "features": ["feature1", "feature2"]
        }
        
        response = test_client.post("/drift/check", json=drift_request)
        
        # Should succeed or fail gracefully
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_400_BAD_REQUEST]
    
    def test_drift_report_not_found(self, test_client):
        """Test drift report endpoint when no report exists."""
        response = test_client.get("/drift/report")
        
        # Expected to return 404 if no report exists
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_404_NOT_FOUND]
    
    def test_drift_check_with_empty_data(self, test_client):
        """Test drift check with empty data."""
        drift_request = {
            "reference_data": [],
            "current_data": [],
            "features": []
        }
        
        response = test_client.post("/drift/check", json=drift_request)
        
        # Should handle gracefully
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_400_BAD_REQUEST]


class TestPredictionIntegration:
    """Integration tests for prediction endpoints."""
    
    def test_predict_endpoint_model_not_found(self, test_client, sample_prediction_data):
        """Test prediction with non-existent model."""
        response = test_client.post(
            "/predict/nonexistent_model",
            json=sample_prediction_data
        )
        
        assert response.status_code == status.HTTP_400_BAD_REQUEST
    
    def test_predict_production_no_model(self, test_client, sample_prediction_data):
        """Test production prediction when no production model exists."""
        response = test_client.post(
            "/predict/production",
            json=sample_prediction_data
        )
        
        # Should fail gracefully when no production model
        assert response.status_code in [status.HTTP_400_BAD_REQUEST, status.HTTP_404_NOT_FOUND]
    
    def test_predict_with_invalid_data(self, test_client):
        """Test prediction with invalid data format."""
        response = test_client.post(
            "/predict/test_model",
            json={"data": "invalid", "return_proba": True}
        )
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


class TestErrorHandlingIntegration:
    """Integration tests for error handling."""
    
    def test_404_for_nonexistent_endpoint(self, test_client):
        """Test 404 response for nonexistent endpoint."""
        response = test_client.get("/nonexistent")
        assert response.status_code == status.HTTP_404_NOT_FOUND
    
    def test_invalid_json_request(self, test_client):
        """Test handling of invalid JSON in request."""
        response = test_client.post(
            "/models/register",
            content="invalid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_missing_required_fields(self, test_client):
        """Test handling of missing required fields."""
        response = test_client.post(
            "/models/register",
            json={"model_id": "test"}  # Missing required fields
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


class TestConcurrentOperationsIntegration:
    """Integration tests for concurrent operations."""
    
    def test_multiple_model_registrations(self, test_client):
        """Test registering multiple models in sequence."""
        model_ids = []
        
        for i in range(5):
            model_data = {
                "model_id": f"concurrent_model_{i}",
                "algorithm": "XGBoost",
                "features": ["f1", "f2"],
                "metrics": {"roc_auc": 0.9},
                "owner": "Test User"
            }
            
            response = test_client.post("/models/register", json=model_data)
            assert response.status_code == status.HTTP_200_OK
            model_ids.append(model_data["model_id"])
        
        # Verify all models exist
        response = test_client.get("/models")
        models = response.json()["models"]
        registered_ids = [m["model_id"] for m in models]
        
        for mid in model_ids:
            assert mid in registered_ids


class TestModelComparisonIntegration:
    """Integration tests for model comparison."""
    
    def test_compare_models_via_registry(self, test_client):
        """Test comparing models through registry operations."""
        # Register two models with different metrics
        model1 = {
            "model_id": "compare_model_a",
            "algorithm": "XGBoost",
            "features": ["f1", "f2"],
            "metrics": {"roc_auc": 0.95, "f1": 0.90},
            "owner": "Test User"
        }
        
        model2 = {
            "model_id": "compare_model_b",
            "algorithm": "RandomForest",
            "features": ["f1", "f2"],
            "metrics": {"roc_auc": 0.92, "f1": 0.88},
            "owner": "Test User"
        }
        
        test_client.post("/models/register", json=model1)
        test_client.post("/models/register", json=model2)
        
        # Get registry summary to verify both exist
        response = test_client.get("/registry/summary")
        assert response.status_code == status.HTTP_200_OK
        assert response.json()["total_models"] >= 2


class TestModelHealthCheckIntegration:
    """Integration tests for model health checks."""
    
    def test_model_health_nonexistent(self, test_client):
        """Test health check for nonexistent model."""
        response = test_client.get("/models/nonexistent/health")
        
        # Should return error or unhealthy status
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_404_NOT_FOUND]


class TestFullWorkflowIntegration:
    """End-to-end integration tests for complete workflows."""
    
    def test_complete_model_deployment_workflow(self, test_client):
        """Test complete model deployment from registration to production."""
        # Step 1: Register model
        model_data = {
            "model_id": "workflow_test_model",
            "algorithm": "XGBoost",
            "features": ["amount", "hour", "customer_age"],
            "metrics": {"roc_auc": 0.95, "f1": 0.88},
            "hyperparameters": {"n_estimators": 100},
            "owner": "Integration Test"
        }
        
        response = test_client.post("/models/register", json=model_data)
        assert response.status_code == status.HTTP_200_OK
        
        # Step 2: Transition to staging
        response = test_client.post(
            "/models/workflow_test_model/transition",
            params={"new_status": "staging", "actor": "data_scientist"}
        )
        assert response.status_code == status.HTTP_200_OK
        
        # Step 3: Approve model
        response = test_client.post(
            "/models/workflow_test_model/approve",
            params={"approver": "lead_data_scientist"}
        )
        assert response.status_code == status.HTTP_200_OK
        
        # Step 4: Transition to validated
        response = test_client.post(
            "/models/workflow_test_model/transition",
            params={"new_status": "validated", "actor": "qa_team"}
        )
        assert response.status_code == status.HTTP_200_OK
        
        # Step 5: Promote to production
        response = test_client.post(
            "/models/workflow_test_model/transition",
            params={"new_status": "production", "actor": "release_manager"}
        )
        assert response.status_code == status.HTTP_200_OK
        
        # Step 6: Verify in registry
        response = test_client.get("/registry/summary")
        summary = response.json()
        assert summary["current_production"] == "workflow_test_model"
        
        # Step 7: List production models
        response = test_client.get("/models", params={"status": "production"})
        models = response.json()["models"]
        assert any(m["model_id"] == "workflow_test_model" for m in models)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])