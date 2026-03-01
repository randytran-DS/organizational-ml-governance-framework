"""
ML Governance Framework Exceptions
===================================

Custom exception classes for the ML Governance Framework providing:
- Hierarchical exception structure
- Graceful degradation support
- Structured error information
- HTTP status code mapping

Author: Randy Tran
"""

from typing import Optional, Dict, Any, List
from enum import Enum


class ErrorSeverity(str, Enum):
    """Error severity levels for logging and alerting."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCategory(str, Enum):
    """Error categories for classification."""
    VALIDATION = "validation"
    MODEL = "model"
    DATA = "data"
    SYSTEM = "system"
    AUTH = "auth"
    EXTERNAL = "external"


class MLGovernanceError(Exception):
    """
    Base exception class for ML Governance Framework.
    
    Provides structured error information for consistent error handling
    and graceful degradation across the system.
    
    Attributes:
        message: Human-readable error message
        error_code: Unique error code for programmatic handling
        http_status: HTTP status code for API responses
        severity: Error severity level
        category: Error category for classification
        details: Additional error details
        recoverable: Whether the error can be recovered from
        suggested_action: Suggested action to resolve the error
    """
    
    def __init__(
        self,
        message: str,
        error_code: str = "UNKNOWN_ERROR",
        http_status: int = 500,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        category: ErrorCategory = ErrorCategory.SYSTEM,
        details: Optional[Dict[str, Any]] = None,
        recoverable: bool = False,
        suggested_action: Optional[str] = None
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.http_status = http_status
        self.severity = severity
        self.category = category
        self.details = details or {}
        self.recoverable = recoverable
        self.suggested_action = suggested_action
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for API responses."""
        return {
            "error": True,
            "error_code": self.error_code,
            "message": self.message,
            "severity": self.severity.value,
            "category": self.category.value,
            "recoverable": self.recoverable,
            "suggested_action": self.suggested_action,
            "details": self.details
        }


# =============================================================================
# Model-Related Exceptions
# =============================================================================

class ModelError(MLGovernanceError):
    """Base exception for model-related errors."""
    
    def __init__(
        self,
        message: str,
        error_code: str = "MODEL_ERROR",
        http_status: int = 500,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        details: Optional[Dict[str, Any]] = None,
        recoverable: bool = False,
        suggested_action: Optional[str] = None
    ):
        super().__init__(
            message=message,
            error_code=error_code,
            http_status=http_status,
            severity=severity,
            category=ErrorCategory.MODEL,
            details=details,
            recoverable=recoverable,
            suggested_action=suggested_action
        )


class ModelNotFoundError(ModelError):
    """Raised when a requested model is not found."""
    
    def __init__(self, model_id: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=f"Model '{model_id}' not found",
            error_code="MODEL_NOT_FOUND",
            http_status=404,
            severity=ErrorSeverity.LOW,
            details={"model_id": model_id, **(details or {})},
            recoverable=False,
            suggested_action="Verify the model ID and ensure the model is registered"
        )


class ModelNotReadyError(ModelError):
    """Raised when a model is not ready for the requested operation."""
    
    def __init__(
        self,
        model_id: str,
        current_status: str,
        required_status: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Model '{model_id}' is in '{current_status}' status, requires '{required_status}'",
            error_code="MODEL_NOT_READY",
            http_status=400,
            severity=ErrorSeverity.MEDIUM,
            details={
                "model_id": model_id,
                "current_status": current_status,
                "required_status": required_status,
                **(details or {})
            },
            recoverable=True,
            suggested_action=f"Transition model to '{required_status}' status before this operation"
        )


class ModelLoadError(ModelError):
    """Raised when a model fails to load."""
    
    def __init__(
        self,
        model_id: str,
        reason: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Failed to load model '{model_id}': {reason}",
            error_code="MODEL_LOAD_ERROR",
            http_status=500,
            severity=ErrorSeverity.HIGH,
            details={"model_id": model_id, "reason": reason, **(details or {})},
            recoverable=True,
            suggested_action="Check model artifact integrity and dependencies"
        )


class ModelPredictionError(ModelError):
    """Raised when model prediction fails."""
    
    def __init__(
        self,
        model_id: str,
        reason: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Prediction failed for model '{model_id}': {reason}",
            error_code="MODEL_PREDICTION_ERROR",
            http_status=500,
            severity=ErrorSeverity.HIGH,
            details={"model_id": model_id, "reason": reason, **(details or {})},
            recoverable=True,
            suggested_action="Verify input data format and model compatibility"
        )


class NoProductionModelError(ModelError):
    """Raised when no production model is available."""
    
    def __init__(self, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message="No production model is currently deployed",
            error_code="NO_PRODUCTION_MODEL",
            http_status=404,
            severity=ErrorSeverity.MEDIUM,
            details=details or {},
            recoverable=True,
            suggested_action="Deploy a model to production before making predictions"
        )


class InvalidModelStatusError(ModelError):
    """Raised when an invalid model status is provided."""
    
    def __init__(
        self,
        invalid_status: str,
        valid_statuses: List[str],
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Invalid status '{invalid_status}'. Valid statuses: {valid_statuses}",
            error_code="INVALID_MODEL_STATUS",
            http_status=400,
            severity=ErrorSeverity.LOW,
            details={
                "invalid_status": invalid_status,
                "valid_statuses": valid_statuses,
                **(details or {})
            },
            recoverable=False,
            suggested_action=f"Use one of the valid statuses: {', '.join(valid_statuses)}"
        )


class ModelRegistrationError(ModelError):
    """Raised when model registration fails."""
    
    def __init__(
        self,
        model_id: str,
        reason: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Failed to register model '{model_id}': {reason}",
            error_code="MODEL_REGISTRATION_ERROR",
            http_status=400,
            severity=ErrorSeverity.MEDIUM,
            details={"model_id": model_id, "reason": reason, **(details or {})},
            recoverable=True,
            suggested_action="Verify model metadata and try again"
        )


# =============================================================================
# Data-Related Exceptions
# =============================================================================

class DataError(MLGovernanceError):
    """Base exception for data-related errors."""
    
    def __init__(
        self,
        message: str,
        error_code: str = "DATA_ERROR",
        http_status: int = 400,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        details: Optional[Dict[str, Any]] = None,
        recoverable: bool = False,
        suggested_action: Optional[str] = None
    ):
        super().__init__(
            message=message,
            error_code=error_code,
            http_status=http_status,
            severity=severity,
            category=ErrorCategory.DATA,
            details=details,
            recoverable=recoverable,
            suggested_action=suggested_action
        )


class DataValidationError(DataError):
    """Raised when data validation fails."""
    
    def __init__(
        self,
        validation_errors: List[str],
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Data validation failed: {'; '.join(validation_errors)}",
            error_code="DATA_VALIDATION_ERROR",
            http_status=400,
            severity=ErrorSeverity.MEDIUM,
            details={"validation_errors": validation_errors, **(details or {})},
            recoverable=True,
            suggested_action="Fix validation errors and resubmit"
        )


class InvalidInputError(DataError):
    """Raised when input data is invalid."""
    
    def __init__(
        self,
        field: str,
        reason: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Invalid input for field '{field}': {reason}",
            error_code="INVALID_INPUT",
            http_status=400,
            severity=ErrorSeverity.LOW,
            details={"field": field, "reason": reason, **(details or {})},
            recoverable=True,
            suggested_action=f"Provide valid value for '{field}'"
        )


class MissingFieldError(DataError):
    """Raised when a required field is missing."""
    
    def __init__(
        self,
        field: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Required field '{field}' is missing",
            error_code="MISSING_FIELD",
            http_status=400,
            severity=ErrorSeverity.LOW,
            details={"field": field, **(details or {})},
            recoverable=True,
            suggested_action=f"Provide the required field '{field}'"
        )


class DataDriftError(DataError):
    """Raised when significant data drift is detected."""
    
    def __init__(
        self,
        features: List[str],
        drift_scores: Dict[str, float],
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Significant drift detected in features: {features}",
            error_code="DATA_DRIFT_DETECTED",
            http_status=200,  # Not an error per se, but a warning
            severity=ErrorSeverity.HIGH,
            details={"features": features, "drift_scores": drift_scores, **(details or {})},
            recoverable=True,
            suggested_action="Review drifted features and consider model retraining"
        )


# =============================================================================
# Validation-Related Exceptions
# =============================================================================

class ValidationError(MLGovernanceError):
    """Base exception for validation errors."""
    
    def __init__(
        self,
        message: str,
        error_code: str = "VALIDATION_ERROR",
        http_status: int = 400,
        severity: ErrorSeverity = ErrorSeverity.LOW,
        details: Optional[Dict[str, Any]] = None,
        recoverable: bool = True,
        suggested_action: Optional[str] = None
    ):
        super().__init__(
            message=message,
            error_code=error_code,
            http_status=http_status,
            severity=severity,
            category=ErrorCategory.VALIDATION,
            details=details,
            recoverable=recoverable,
            suggested_action=suggested_action
        )


class SchemaValidationError(ValidationError):
    """Raised when schema validation fails."""
    
    def __init__(
        self,
        schema_errors: List[Dict[str, Any]],
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Schema validation failed with {len(schema_errors)} errors",
            error_code="SCHEMA_VALIDATION_ERROR",
            http_status=400,
            severity=ErrorSeverity.MEDIUM,
            details={"schema_errors": schema_errors, **(details or {})},
            suggested_action="Ensure data conforms to expected schema"
        )


class QualityThresholdError(ValidationError):
    """Raised when data quality falls below threshold."""
    
    def __init__(
        self,
        quality_score: float,
        threshold: float,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Data quality score {quality_score:.2f} below threshold {threshold:.2f}",
            error_code="QUALITY_THRESHOLD_ERROR",
            http_status=400,
            severity=ErrorSeverity.HIGH,
            details={
                "quality_score": quality_score,
                "threshold": threshold,
                **(details or {})
            },
            suggested_action="Improve data quality before processing"
        )


# =============================================================================
# Authentication/Authorization Exceptions
# =============================================================================

class AuthError(MLGovernanceError):
    """Base exception for authentication/authorization errors."""
    
    def __init__(
        self,
        message: str,
        error_code: str = "AUTH_ERROR",
        http_status: int = 401,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        details: Optional[Dict[str, Any]] = None,
        recoverable: bool = True,
        suggested_action: Optional[str] = None
    ):
        super().__init__(
            message=message,
            error_code=error_code,
            http_status=http_status,
            severity=severity,
            category=ErrorCategory.AUTH,
            details=details,
            recoverable=recoverable,
            suggested_action=suggested_action
        )


class AuthenticationError(AuthError):
    """Raised when authentication fails."""
    
    def __init__(
        self,
        reason: str = "Invalid credentials",
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Authentication failed: {reason}",
            error_code="AUTHENTICATION_FAILED",
            http_status=401,
            severity=ErrorSeverity.MEDIUM,
            details=details or {},
            suggested_action="Verify credentials and try again"
        )


class AuthorizationError(AuthError):
    """Raised when authorization fails."""
    
    def __init__(
        self,
        resource: str,
        action: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Not authorized to {action} on {resource}",
            error_code="AUTHORIZATION_FAILED",
            http_status=403,
            severity=ErrorSeverity.MEDIUM,
            details={"resource": resource, "action": action, **(details or {})},
            suggested_action="Contact administrator for required permissions"
        )


class TokenExpiredError(AuthError):
    """Raised when authentication token has expired."""
    
    def __init__(self, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message="Authentication token has expired",
            error_code="TOKEN_EXPIRED",
            http_status=401,
            severity=ErrorSeverity.LOW,
            details=details or {},
            suggested_action="Refresh authentication token"
        )


# =============================================================================
# System-Related Exceptions
# =============================================================================

class SystemError(MLGovernanceError):
    """Base exception for system-related errors."""
    
    def __init__(
        self,
        message: str,
        error_code: str = "SYSTEM_ERROR",
        http_status: int = 500,
        severity: ErrorSeverity = ErrorSeverity.HIGH,
        details: Optional[Dict[str, Any]] = None,
        recoverable: bool = False,
        suggested_action: Optional[str] = None
    ):
        super().__init__(
            message=message,
            error_code=error_code,
            http_status=http_status,
            severity=severity,
            category=ErrorCategory.SYSTEM,
            details=details,
            recoverable=recoverable,
            suggested_action=suggested_action
        )


class ConfigurationError(SystemError):
    """Raised when configuration is invalid or missing."""
    
    def __init__(
        self,
        config_key: str,
        reason: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Configuration error for '{config_key}': {reason}",
            error_code="CONFIGURATION_ERROR",
            http_status=500,
            severity=ErrorSeverity.HIGH,
            details={"config_key": config_key, "reason": reason, **(details or {})},
            recoverable=False,
            suggested_action="Check configuration file and environment variables"
        )


class DatabaseError(SystemError):
    """Raised when database operations fail."""
    
    def __init__(
        self,
        operation: str,
        reason: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Database {operation} failed: {reason}",
            error_code="DATABASE_ERROR",
            http_status=500,
            severity=ErrorSeverity.HIGH,
            details={"operation": operation, "reason": reason, **(details or {})},
            recoverable=True,
            suggested_action="Check database connection and retry"
        )


class ExternalServiceError(SystemError):
    """Raised when external service calls fail."""
    
    def __init__(
        self,
        service: str,
        reason: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"External service '{service}' error: {reason}",
            error_code="EXTERNAL_SERVICE_ERROR",
            http_status=502,
            severity=ErrorSeverity.HIGH,
            details={"service": service, "reason": reason, **(details or {})},
            recoverable=True,
            suggested_action="Check external service availability and retry"
        )


class ResourceExhaustedError(SystemError):
    """Raised when system resources are exhausted."""
    
    def __init__(
        self,
        resource: str,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            message=f"Resource exhausted: {resource}",
            error_code="RESOURCE_EXHAUSTED",
            http_status=503,
            severity=ErrorSeverity.CRITICAL,
            details={"resource": resource, **(details or {})},
            recoverable=True,
            suggested_action="Wait and retry, or scale resources"
        )


# =============================================================================
# Graceful Degradation Support
# =============================================================================

class GracefulDegradation:
    """
    Provides graceful degradation capabilities for the ML Governance Framework.
    
    Allows the system to continue operating in a degraded mode when
    non-critical components fail.
    """
    
    def __init__(self):
        self._degraded_components: Dict[str, str] = {}
        self._fallback_handlers: Dict[str, callable] = {}
    
    def register_fallback(self, component: str, handler: callable):
        """Register a fallback handler for a component."""
        self._fallback_handlers[component] = handler
    
    def mark_degraded(self, component: str, reason: str):
        """Mark a component as degraded."""
        self._degraded_components[component] = reason
    
    def mark_healthy(self, component: str):
        """Mark a component as healthy."""
        self._degraded_components.pop(component, None)
    
    def is_degraded(self, component: str) -> bool:
        """Check if a component is degraded."""
        return component in self._degraded_components
    
    def get_degraded_components(self) -> Dict[str, str]:
        """Get all degraded components and their reasons."""
        return self._degraded_components.copy()
    
    def get_fallback(self, component: str) -> Optional[callable]:
        """Get fallback handler for a component."""
        return self._fallback_handlers.get(component)
    
    def execute_with_fallback(
        self,
        component: str,
        primary_action: callable,
        *args,
        **kwargs
    ):
        """
        Execute an action with fallback support.
        
        If primary action fails and a fallback is registered,
        the fallback will be executed.
        """
        try:
            result = primary_action(*args, **kwargs)
            self.mark_healthy(component)
            return result
        except Exception as e:
            self.mark_degraded(component, str(e))
            
            fallback = self.get_fallback(component)
            if fallback:
                return fallback(*args, **kwargs)
            
            raise


# Global graceful degradation instance
graceful_degradation = GracefulDegradation()


def handle_error_gracefully(
    fallback_value: Any = None,
    log_error: bool = True
):
    """
    Decorator for graceful error handling.
    
    Catches exceptions and returns a fallback value instead of raising.
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if log_error:
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.error(f"Error in {func.__name__}: {e}")
                return fallback_value
        return wrapper
    return decorator