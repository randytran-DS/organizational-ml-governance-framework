"""
Unit Tests for ML Governance Exceptions
========================================

Tests cover:
- Exception hierarchy
- Error information structure
- Graceful degradation
- HTTP status mapping

Author: Randy Tran
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from exceptions import (
    MLGovernanceError,
    ErrorSeverity,
    ErrorCategory,
    ModelError,
    ModelNotFoundError,
    ModelNotReadyError,
    ModelLoadError,
    ModelPredictionError,
    NoProductionModelError,
    InvalidModelStatusError,
    ModelRegistrationError,
    DataError,
    DataValidationError,
    InvalidInputError,
    MissingFieldError,
    DataDriftError,
    ValidationError,
    SchemaValidationError,
    QualityThresholdError,
    AuthError,
    AuthenticationError,
    AuthorizationError,
    TokenExpiredError,
    SystemError,
    ConfigurationError,
    DatabaseError,
    ExternalServiceError,
    ResourceExhaustedError,
    GracefulDegradation,
    handle_error_gracefully,
)


class TestMLGovernanceError:
    """Tests for base MLGovernanceError."""
    
    def test_basic_error_creation(self):
        """Test creating basic error."""
        error = MLGovernanceError(
            message="Test error",
            error_code="TEST_ERROR",
            http_status=500
        )
        
        assert str(error) == "Test error"
        assert error.error_code == "TEST_ERROR"
        assert error.http_status == 500
        assert error.severity == ErrorSeverity.MEDIUM
        assert error.category == ErrorCategory.SYSTEM
    
    def test_error_to_dict(self):
        """Test converting error to dictionary."""
        error = MLGovernanceError(
            message="Test error",
            error_code="TEST",
            http_status=400,
            severity=ErrorSeverity.HIGH,
            category=ErrorCategory.MODEL,
            details={"key": "value"},
            recoverable=True,
            suggested_action="Try again"
        )
        
        result = error.to_dict()
        
        assert result["error"] is True
        assert result["error_code"] == "TEST"
        assert result["message"] == "Test error"
        assert result["severity"] == "high"
        assert result["category"] == "model"
        assert result["recoverable"] is True
        assert result["suggested_action"] == "Try again"
        assert result["details"]["key"] == "value"
    
    def test_error_with_default_values(self):
        """Test error with default values."""
        error = MLGovernanceError(message="Default error")
        
        assert error.error_code == "UNKNOWN_ERROR"
        assert error.http_status == 500
        assert error.recoverable is False
        assert error.details == {}


class TestModelErrors:
    """Tests for model-related exceptions."""
    
    def test_model_not_found_error(self):
        """Test ModelNotFoundError."""
        error = ModelNotFoundError("model_v1.0")
        
        assert "model_v1.0" in str(error)
        assert error.http_status == 404
        assert error.recoverable is False
        assert error.details["model_id"] == "model_v1.0"
    
    def test_model_not_ready_error(self):
        """Test ModelNotReadyError."""
        error = ModelNotReadyError(
            model_id="model_v1",
            current_status="development",
            required_status="production"
        )
        
        assert "development" in str(error)
        assert "production" in str(error)
        assert error.http_status == 400
        assert error.recoverable is True
        assert error.details["current_status"] == "development"
    
    def test_model_load_error(self):
        """Test ModelLoadError."""
        error = ModelLoadError("model_v1", "File not found")
        
        assert "File not found" in str(error)
        assert error.http_status == 500
        assert error.severity == ErrorSeverity.HIGH
        assert error.recoverable is True
    
    def test_model_prediction_error(self):
        """Test ModelPredictionError."""
        error = ModelPredictionError("model_v1", "Invalid input shape")
        
        assert "Invalid input shape" in str(error)
        assert error.error_code == "MODEL_PREDICTION_ERROR"
        assert error.recoverable is True
    
    def test_no_production_model_error(self):
        """Test NoProductionModelError."""
        error = NoProductionModelError()
        
        assert "No production model" in str(error)
        assert error.http_status == 404
        assert error.recoverable is True
    
    def test_invalid_model_status_error(self):
        """Test InvalidModelStatusError."""
        error = InvalidModelStatusError(
            invalid_status="unknown",
            valid_statuses=["development", "production"]
        )
        
        assert "unknown" in str(error)
        assert error.http_status == 400
        assert error.recoverable is False
        assert "development" in error.suggested_action
    
    def test_model_registration_error(self):
        """Test ModelRegistrationError."""
        error = ModelRegistrationError("model_v1", "Duplicate ID")
        
        assert "Duplicate ID" in str(error)
        assert error.http_status == 400


class TestDataErrors:
    """Tests for data-related exceptions."""
    
    def test_data_validation_error(self):
        """Test DataValidationError."""
        error = DataValidationError(
            validation_errors=["Missing field A", "Invalid format B"]
        )
        
        assert "Missing field A" in str(error)
        assert error.http_status == 400
        assert error.recoverable is True
        assert len(error.details["validation_errors"]) == 2
    
    def test_invalid_input_error(self):
        """Test InvalidInputError."""
        error = InvalidInputError("amount", "Must be positive")
        
        assert "amount" in str(error)
        assert "Must be positive" in str(error)
        assert error.http_status == 400
        assert error.severity == ErrorSeverity.LOW
    
    def test_missing_field_error(self):
        """Test MissingFieldError."""
        error = MissingFieldError("model_id")
        
        assert "model_id" in str(error)
        assert error.error_code == "MISSING_FIELD"
        assert error.recoverable is True
    
    def test_data_drift_error(self):
        """Test DataDriftError."""
        error = DataDriftError(
            features=["feature1", "feature2"],
            drift_scores={"feature1": 0.3, "feature2": 0.15}
        )
        
        assert "feature1" in str(error)
        assert error.http_status == 200  # Warning, not error
        assert error.severity == ErrorSeverity.HIGH


class TestValidationErrors:
    """Tests for validation exceptions."""
    
    def test_schema_validation_error(self):
        """Test SchemaValidationError."""
        schema_errors = [
            {"field": "a", "error": "required"},
            {"field": "b", "error": "type mismatch"}
        ]
        error = SchemaValidationError(schema_errors)
        
        assert "2 errors" in str(error)
        assert error.http_status == 400
    
    def test_quality_threshold_error(self):
        """Test QualityThresholdError."""
        error = QualityThresholdError(
            quality_score=0.65,
            threshold=0.80
        )
        
        assert "0.65" in str(error)
        assert "0.80" in str(error)
        assert error.severity == ErrorSeverity.HIGH


class TestAuthErrors:
    """Tests for authentication/authorization exceptions."""
    
    def test_authentication_error(self):
        """Test AuthenticationError."""
        error = AuthenticationError("Invalid token")
        
        assert "Invalid token" in str(error)
        assert error.http_status == 401
        assert error.recoverable is True
    
    def test_authorization_error(self):
        """Test AuthorizationError."""
        error = AuthorizationError(
            resource="model_v1",
            action="delete"
        )
        
        assert "delete" in str(error)
        assert "model_v1" in str(error)
        assert error.http_status == 403
    
    def test_token_expired_error(self):
        """Test TokenExpiredError."""
        error = TokenExpiredError()
        
        assert "expired" in str(error).lower()
        assert error.http_status == 401
        assert error.severity == ErrorSeverity.LOW


class TestSystemErrors:
    """Tests for system-related exceptions."""
    
    def test_configuration_error(self):
        """Test ConfigurationError."""
        error = ConfigurationError(
            config_key="database.url",
            reason="Connection string is empty"
        )
        
        assert "database.url" in str(error)
        assert error.http_status == 500
        assert error.recoverable is False
    
    def test_database_error(self):
        """Test DatabaseError."""
        error = DatabaseError(
            operation="insert",
            reason="Connection timeout"
        )
        
        assert "insert" in str(error)
        assert "Connection timeout" in str(error)
        assert error.recoverable is True
    
    def test_external_service_error(self):
        """Test ExternalServiceError."""
        error = ExternalServiceError(
            service="OAuth Provider",
            reason="Service unavailable"
        )
        
        assert "OAuth Provider" in str(error)
        assert error.http_status == 502
        assert error.recoverable is True
    
    def test_resource_exhausted_error(self):
        """Test ResourceExhaustedError."""
        error = ResourceExhaustedError("memory")
        
        assert "memory" in str(error)
        assert error.http_status == 503
        assert error.severity == ErrorSeverity.CRITICAL


class TestGracefulDegradation:
    """Tests for graceful degradation functionality."""
    
    def test_register_and_use_fallback(self):
        """Test registering and using fallback handler."""
        degr = GracefulDegradation()
        
        def primary():
            raise ValueError("Primary failed")
        
        def fallback():
            return "fallback_result"
        
        degr.register_fallback("test_component", fallback)
        
        result = degr.execute_with_fallback("test_component", primary)
        
        assert result == "fallback_result"
        assert degr.is_degraded("test_component")
    
    def test_no_fallback_raises_exception(self):
        """Test that exception is raised when no fallback exists."""
        degr = GracefulDegradation()
        
        def primary():
            raise ValueError("Primary failed")
        
        with pytest.raises(ValueError):
            degr.execute_with_fallback("no_fallback", primary)
    
    def test_primary_success_marks_healthy(self):
        """Test that successful primary action marks component healthy."""
        degr = GracefulDegradation()
        
        def primary():
            return "success"
        
        degr.execute_with_fallback("component", primary)
        
        assert not degr.is_degraded("component")
    
    def test_mark_degraded_and_healthy(self):
        """Test marking components as degraded and healthy."""
        degr = GracefulDegradation()
        
        degr.mark_degraded("comp1", "Test reason")
        assert degr.is_degraded("comp1")
        
        degr.mark_healthy("comp1")
        assert not degr.is_degraded("comp1")
    
    def test_get_degraded_components(self):
        """Test getting all degraded components."""
        degr = GracefulDegradation()
        
        degr.mark_degraded("comp1", "Reason 1")
        degr.mark_degraded("comp2", "Reason 2")
        
        degraded = degr.get_degraded_components()
        
        assert len(degraded) == 2
        assert "comp1" in degraded
        assert "comp2" in degraded


class TestHandleErrorGracefully:
    """Tests for handle_error_gracefully decorator."""
    
    def test_decorator_returns_fallback_on_error(self):
        """Test decorator returns fallback value on error."""
        @handle_error_gracefully(fallback_value="default")
        def risky_function():
            raise ValueError("Something went wrong")
        
        result = risky_function()
        
        assert result == "default"
    
    def test_decorator_returns_value_on_success(self):
        """Test decorator returns actual value on success."""
        @handle_error_gracefully(fallback_value="default")
        def safe_function():
            return "actual_result"
        
        result = safe_function()
        
        assert result == "actual_result"
    
    def test_decorator_with_none_fallback(self):
        """Test decorator with None as fallback."""
        @handle_error_gracefully(fallback_value=None)
        def failing_function():
            raise RuntimeError("Error")
        
        result = failing_function()
        
        assert result is None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])