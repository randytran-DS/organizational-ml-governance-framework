"""
ML Governance Framework Structured Logging
===========================================

Structured logging configuration providing:
- JSON-formatted log output
- Context-aware logging
- Correlation ID support
- Performance metrics logging
- Audit logging capabilities

Author: Randy Tran
"""

import logging
import json
import sys
import traceback
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Union
from pathlib import Path
from contextvars import ContextVar
from dataclasses import dataclass, field, asdict
from enum import Enum
import uuid


# Context variables for request tracking
correlation_id_var: ContextVar[Optional[str]] = ContextVar('correlation_id', default=None)
user_id_var: ContextVar[Optional[str]] = ContextVar('user_id', default=None)
request_id_var: ContextVar[Optional[str]] = ContextVar('request_id', default=None)


class LogLevel(str, Enum):
    """Log levels for structured logging."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogCategory(str, Enum):
    """Categories for log classification."""
    SYSTEM = "system"
    API = "api"
    MODEL = "model"
    DATA = "data"
    SECURITY = "security"
    PERFORMANCE = "performance"
    AUDIT = "audit"
    BUSINESS = "business"


@dataclass
class LogContext:
    """Structured log context information."""
    correlation_id: Optional[str] = None
    user_id: Optional[str] = None
    request_id: Optional[str] = None
    session_id: Optional[str] = None
    service_name: str = "ml-governance"
    service_version: str = "1.0.0"
    environment: str = "development"
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert context to dictionary."""
        result = {
            "service_name": self.service_name,
            "service_version": self.service_version,
            "environment": self.environment,
        }
        if self.correlation_id:
            result["correlation_id"] = self.correlation_id
        if self.user_id:
            result["user_id"] = self.user_id
        if self.request_id:
            result["request_id"] = self.request_id
        if self.session_id:
            result["session_id"] = self.session_id
        if self.extra:
            result.update(self.extra)
        return result


class StructuredLogRecord:
    """Structured log record for JSON output."""
    
    def __init__(
        self,
        level: str,
        message: str,
        logger_name: str,
        category: str = LogCategory.SYSTEM.value,
        context: Optional[LogContext] = None,
        exception: Optional[Exception] = None,
        extra: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.level = level
        self.message = message
        self.logger_name = logger_name
        self.category = category
        self.context = context or LogContext()
        self.exception = exception
        self.extra = extra or {}
        self.additional_fields = kwargs
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert log record to dictionary."""
        record = {
            "timestamp": self.timestamp,
            "level": self.level,
            "message": self.message,
            "logger": self.logger_name,
            "category": self.category,
        }
        
        # Add context
        record.update(self.context.to_dict())
        
        # Add extra fields
        if self.extra:
            record["extra"] = self.extra
        
        # Add additional fields
        if self.additional_fields:
            record.update(self.additional_fields)
        
        # Add exception info
        if self.exception:
            record["exception"] = {
                "type": type(self.exception).__name__,
                "message": str(self.exception),
                "traceback": traceback.format_exception(
                    type(self.exception),
                    self.exception,
                    self.exception.__traceback__
                )
            }
        
        return record
    
    def to_json(self) -> str:
        """Convert log record to JSON string."""
        return json.dumps(self.to_dict(), default=str)


class JSONFormatter(logging.Formatter):
    """
    JSON formatter for structured logging.
    
    Outputs log records as JSON objects suitable for log aggregation
    systems like ELK, Splunk, or CloudWatch.
    """
    
    def __init__(
        self,
        context: Optional[LogContext] = None,
        include_extra: bool = True
    ):
        super().__init__()
        self.context = context or LogContext()
        self.include_extra = include_extra
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        # Get context from context variables
        correlation_id = correlation_id_var.get()
        user_id = user_id_var.get()
        request_id = request_id_var.get()
        
        # Create structured record
        context = LogContext(
            correlation_id=correlation_id,
            user_id=user_id,
            request_id=request_id,
            service_name=self.context.service_name,
            service_version=self.context.service_version,
            environment=self.context.environment,
        )
        
        # Extract extra fields from record
        extra = {}
        if self.include_extra:
            standard_attrs = {
                'name', 'msg', 'args', 'created', 'filename', 'funcName',
                'levelname', 'levelno', 'lineno', 'module', 'msecs',
                'pathname', 'process', 'processName', 'relativeCreated',
                'stack_info', 'exc_info', 'exc_text', 'thread', 'threadName',
                'message', 'asctime'
            }
            for key, value in record.__dict__.items():
                if key not in standard_attrs:
                    extra[key] = value
        
        # Get category if set
        category = getattr(record, 'category', LogCategory.SYSTEM.value)
        
        structured_record = StructuredLogRecord(
            level=record.levelname,
            message=record.getMessage(),
            logger_name=record.name,
            category=category,
            context=context,
            extra=extra if extra else None
        )
        
        # Add exception info if present
        if record.exc_info:
            structured_record.exception = record.exc_info[1]
        
        return structured_record.to_json()


class HumanReadableFormatter(logging.Formatter):
    """
    Human-readable formatter for development.
    
    Provides colored, readable output for local development.
    """
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record for human reading."""
        # Get context
        correlation_id = correlation_id_var.get()
        user_id = user_id_var.get()
        
        # Build prefix
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        color = self.COLORS.get(record.levelname, '')
        level = f"{color}{record.levelname:8}{self.RESET}"
        
        # Build context string
        context_parts = []
        if correlation_id:
            context_parts.append(f"cid={correlation_id[:8]}")
        if user_id:
            context_parts.append(f"user={user_id}")
        context_str = f" [{', '.join(context_parts)}]" if context_parts else ""
        
        # Format message
        message = f"{timestamp} {level} {record.name}:{context_str} {record.getMessage()}"
        
        # Add exception if present
        if record.exc_info:
            message += f"\n{self.formatException(record.exc_info)}"
        
        return message


class StructuredLogger:
    """
    Structured logger with context support.
    
    Provides a high-level interface for structured logging with
    automatic context management and category-based logging.
    """
    
    def __init__(
        self,
        name: str,
        context: Optional[LogContext] = None,
        category: str = LogCategory.SYSTEM.value
    ):
        self._logger = logging.getLogger(name)
        self._context = context or LogContext()
        self._category = category
    
    def _log(
        self,
        level: int,
        message: str,
        category: Optional[str] = None,
        exc: Optional[Exception] = None,
        **kwargs
    ):
        """Internal logging method."""
        extra = {
            'category': category or self._category,
            **kwargs
        }
        
        if exc:
            self._logger.log(level, message, exc_info=exc, extra=extra)
        else:
            self._logger.log(level, message, extra=extra)
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self._log(logging.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self._log(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self._log(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, exc: Optional[Exception] = None, **kwargs):
        """Log error message."""
        self._log(logging.ERROR, message, exc=exc, **kwargs)
    
    def critical(self, message: str, exc: Optional[Exception] = None, **kwargs):
        """Log critical message."""
        self._log(logging.CRITICAL, message, exc=exc, **kwargs)
    
    def exception(self, message: str, **kwargs):
        """Log exception with traceback."""
        self._log(logging.ERROR, message, exc=True, **kwargs)
    
    # Category-specific logging methods
    def api(self, level: int, message: str, **kwargs):
        """Log API-related message."""
        self._log(level, message, category=LogCategory.API.value, **kwargs)
    
    def model(self, level: int, message: str, **kwargs):
        """Log model-related message."""
        self._log(level, message, category=LogCategory.MODEL.value, **kwargs)
    
    def data(self, level: int, message: str, **kwargs):
        """Log data-related message."""
        self._log(level, message, category=LogCategory.DATA.value, **kwargs)
    
    def security(self, level: int, message: str, **kwargs):
        """Log security-related message."""
        self._log(level, message, category=LogCategory.SECURITY.value, **kwargs)
    
    def performance(self, level: int, message: str, **kwargs):
        """Log performance-related message."""
        self._log(level, message, category=LogCategory.PERFORMANCE.value, **kwargs)
    
    def audit(self, level: int, message: str, **kwargs):
        """Log audit-related message."""
        self._log(level, message, category=LogCategory.AUDIT.value, **kwargs)
    
    def business(self, level: int, message: str, **kwargs):
        """Log business-related message."""
        self._log(level, message, category=LogCategory.BUSINESS.value, **kwargs)
    
    def with_context(self, **kwargs) -> 'StructuredLogger':
        """Create a new logger with additional context."""
        new_context = LogContext(
            correlation_id=kwargs.get('correlation_id', self._context.correlation_id),
            user_id=kwargs.get('user_id', self._context.user_id),
            request_id=kwargs.get('request_id', self._context.request_id),
            session_id=kwargs.get('session_id', self._context.session_id),
            service_name=self._context.service_name,
            service_version=self._context.service_version,
            environment=self._context.environment,
            extra={**self._context.extra, **kwargs.get('extra', {})}
        )
        return StructuredLogger(
            self._logger.name,
            context=new_context,
            category=self._category
        )


class AuditLogger:
    """
    Specialized logger for audit events.
    
    Provides structured logging for compliance and security audit trails.
    """
    
    def __init__(self, logger: StructuredLogger):
        self._logger = logger
    
    def log_model_event(
        self,
        action: str,
        model_id: str,
        actor: str,
        details: Optional[Dict[str, Any]] = None
    ):
        """Log model-related audit event."""
        self._logger.audit(
            logging.INFO,
            f"Model {action}",
            action=action,
            model_id=model_id,
            actor=actor,
            details=details or {}
        )
    
    def log_data_event(
        self,
        action: str,
        resource: str,
        actor: str,
        details: Optional[Dict[str, Any]] = None
    ):
        """Log data-related audit event."""
        self._logger.audit(
            logging.INFO,
            f"Data {action}",
            action=action,
            resource=resource,
            actor=actor,
            details=details or {}
        )
    
    def log_auth_event(
        self,
        action: str,
        user: str,
        success: bool,
        details: Optional[Dict[str, Any]] = None
    ):
        """Log authentication/authorization event."""
        self._logger.security(
            logging.INFO if success else logging.WARNING,
            f"Auth {action}",
            action=action,
            user=user,
            success=success,
            details=details or {}
        )
    
    def log_config_change(
        self,
        config_key: str,
        old_value: str,
        new_value: str,
        actor: str
    ):
        """Log configuration change."""
        self._logger.audit(
            logging.INFO,
            f"Configuration changed",
            config_key=config_key,
            old_value="[REDACTED]" if "password" in config_key.lower() else old_value,
            new_value="[REDACTED]" if "password" in config_key.lower() else new_value,
            actor=actor
        )


class PerformanceLogger:
    """
    Specialized logger for performance metrics.
    
    Provides timing and metrics logging capabilities.
    """
    
    def __init__(self, logger: StructuredLogger):
        self._logger = logger
        self._timers: Dict[str, datetime] = {}
    
    def start_timer(self, operation: str):
        """Start a timer for an operation."""
        self._timers[operation] = datetime.now()
    
    def stop_timer(
        self,
        operation: str,
        log_level: int = logging.INFO,
        **kwargs
    ) -> float:
        """Stop timer and log duration."""
        if operation not in self._timers:
            self._logger.warning(f"Timer not found: {operation}")
            return 0.0
        
        start_time = self._timers.pop(operation)
        duration_ms = (datetime.now() - start_time).total_seconds() * 1000
        
        self._logger.performance(
            log_level,
            f"Operation completed: {operation}",
            operation=operation,
            duration_ms=round(duration_ms, 2),
            **kwargs
        )
        
        return duration_ms
    
    def log_metric(
        self,
        metric_name: str,
        value: float,
        unit: str = "count",
        **kwargs
    ):
        """Log a performance metric."""
        self._logger.performance(
            logging.INFO,
            f"Metric: {metric_name}",
            metric_name=metric_name,
            metric_value=value,
            metric_unit=unit,
            **kwargs
        )


def configure_logging(
    level: str = "INFO",
    json_format: bool = False,
    log_file: Optional[str] = None,
    context: Optional[LogContext] = None
) -> None:
    """
    Configure structured logging for the application.
    
    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        json_format: Use JSON format for logs
        log_file: Optional log file path
        context: Default logging context
    """
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    root_logger.handlers.clear()
    
    # Create context
    log_context = context or LogContext()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    if json_format:
        console_handler.setFormatter(JSONFormatter(context=log_context))
    else:
        console_handler.setFormatter(HumanReadableFormatter())
    root_logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(JSONFormatter(context=log_context))
        root_logger.addHandler(file_handler)


def get_logger(
    name: str,
    category: str = LogCategory.SYSTEM.value
) -> StructuredLogger:
    """
    Get a structured logger instance.
    
    Args:
        name: Logger name (typically __name__)
        category: Default category for log messages
    
    Returns:
        StructuredLogger instance
    """
    return StructuredLogger(name, category=category)


def set_correlation_id(correlation_id: Optional[str] = None) -> str:
    """
    Set correlation ID for request tracking.
    
    Args:
        correlation_id: Optional correlation ID (generates UUID if not provided)
    
    Returns:
        The correlation ID that was set
    """
    if correlation_id is None:
        correlation_id = str(uuid.uuid4())
    correlation_id_var.set(correlation_id)
    return correlation_id


def set_user_id(user_id: str) -> None:
    """Set user ID for request context."""
    user_id_var.set(user_id)


def set_request_id(request_id: str) -> None:
    """Set request ID for request context."""
    request_id_var.set(request_id)


def get_correlation_id() -> Optional[str]:
    """Get current correlation ID."""
    return correlation_id_var.get()


def clear_context() -> None:
    """Clear all context variables."""
    correlation_id_var.set(None)
    user_id_var.set(None)
    request_id_var.set(None)


# Convenience function for FastAPI middleware
def setup_request_context(
    correlation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    request_id: Optional[str] = None
) -> str:
    """
    Setup logging context for a request.
    
    Returns the correlation ID for the request.
    """
    cid = set_correlation_id(correlation_id)
    if user_id:
        set_user_id(user_id)
    if request_id:
        set_request_id(request_id)
    return cid


# Initialize default logging configuration
def init_logging_from_config(config: Dict[str, Any]) -> None:
    """
    Initialize logging from configuration dictionary.
    
    Args:
        config: Configuration dictionary with logging settings
    """
    logging_config = config.get('logging', {})
    
    configure_logging(
        level=logging_config.get('level', 'INFO'),
        json_format=logging_config.get('json_format', False),
        log_file=logging_config.get('file'),
        context=LogContext(
            service_name=config.get('project', {}).get('name', 'ml-governance'),
            service_version=config.get('project', {}).get('version', '1.0.0'),
            environment=config.get('environment', 'development')
        )
    )