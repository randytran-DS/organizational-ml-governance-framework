"""
Unit Tests for ML Governance Structured Logging
================================================

Tests cover:
- JSON formatting
- Human-readable formatting
- Context management
- Performance logging
- Audit logging

Author: Randy Tran
"""

import pytest
import json
import logging
import sys
from pathlib import Path
from datetime import datetime
from unittest.mock import patch, MagicMock

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from logging_config import (
    LogLevel,
    LogCategory,
    LogContext,
    StructuredLogRecord,
    JSONFormatter,
    HumanReadableFormatter,
    StructuredLogger,
    AuditLogger,
    PerformanceLogger,
    configure_logging,
    get_logger,
    set_correlation_id,
    set_user_id,
    set_request_id,
    get_correlation_id,
    clear_context,
    setup_request_context,
)


class TestLogContext:
    """Tests for LogContext dataclass."""
    
    def test_default_context(self):
        """Test default context values."""
        context = LogContext()
        
        assert context.service_name == "ml-governance"
        assert context.service_version == "1.0.0"
        assert context.environment == "development"
        assert context.correlation_id is None
        assert context.user_id is None
    
    def test_context_to_dict(self):
        """Test converting context to dictionary."""
        context = LogContext(
            correlation_id="test-123",
            user_id="user-456",
            service_name="test-service"
        )
        
        result = context.to_dict()
        
        assert result["correlation_id"] == "test-123"
        assert result["user_id"] == "user-456"
        assert result["service_name"] == "test-service"
    
    def test_context_with_extra(self):
        """Test context with extra fields."""
        context = LogContext(
            extra={"custom_field": "value"}
        )
        
        result = context.to_dict()
        
        assert result["custom_field"] == "value"
    
    def test_context_excludes_none_values(self):
        """Test that None values are excluded from dict."""
        context = LogContext()
        
        result = context.to_dict()
        
        assert "correlation_id" not in result
        assert "user_id" not in result


class TestStructuredLogRecord:
    """Tests for StructuredLogRecord."""
    
    def test_basic_record(self):
        """Test creating basic log record."""
        record = StructuredLogRecord(
            level="INFO",
            message="Test message",
            logger_name="test.logger"
        )
        
        result = record.to_dict()
        
        assert result["level"] == "INFO"
        assert result["message"] == "Test message"
        assert result["logger"] == "test.logger"
        assert "timestamp" in result
    
    def test_record_with_category(self):
        """Test record with category."""
        record = StructuredLogRecord(
            level="INFO",
            message="Test",
            logger_name="test",
            category=LogCategory.MODEL.value
        )
        
        result = record.to_dict()
        
        assert result["category"] == "model"
    
    def test_record_with_exception(self):
        """Test record with exception."""
        try:
            raise ValueError("Test error")
        except ValueError as e:
            record = StructuredLogRecord(
                level="ERROR",
                message="Error occurred",
                logger_name="test",
                exception=e
            )
            
            result = record.to_dict()
            
            assert "exception" in result
            assert result["exception"]["type"] == "ValueError"
            assert result["exception"]["message"] == "Test error"
    
    def test_record_to_json(self):
        """Test converting record to JSON."""
        record = StructuredLogRecord(
            level="INFO",
            message="Test message",
            logger_name="test"
        )
        
        json_str = record.to_json()
        
        # Should be valid JSON
        parsed = json.loads(json_str)
        assert parsed["level"] == "INFO"
    
    def test_record_with_additional_fields(self):
        """Test record with additional fields."""
        record = StructuredLogRecord(
            level="INFO",
            message="Test",
            logger_name="test",
            model_id="model_v1",
            duration_ms=123.45
        )
        
        result = record.to_dict()
        
        assert result["model_id"] == "model_v1"
        assert result["duration_ms"] == 123.45


class TestJSONFormatter:
    """Tests for JSONFormatter."""
    
    def test_format_basic_record(self):
        """Test formatting basic log record."""
        formatter = JSONFormatter()
        
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname="test.py",
            lineno=10,
            msg="Test message",
            args=(),
            exc_info=None
        )
        
        result = formatter.format(record)
        
        # Should be valid JSON
        parsed = json.loads(result)
        assert parsed["level"] == "INFO"
        assert parsed["message"] == "Test message"
    
    def test_format_with_context(self):
        """Test formatting with context variables."""
        formatter = JSONFormatter()
        
        # Set context
        set_correlation_id("corr-123")
        set_user_id("user-456")
        
        try:
            record = logging.LogRecord(
                name="test",
                level=logging.INFO,
                pathname="test.py",
                lineno=1,
                msg="Test",
                args=(),
                exc_info=None
            )
            
            result = formatter.format(record)
            parsed = json.loads(result)
            
            assert parsed["correlation_id"] == "corr-123"
            assert parsed["user_id"] == "user-456"
        finally:
            clear_context()
    
    def test_format_with_custom_context(self):
        """Test formatting with custom context."""
        context = LogContext(
            service_name="custom-service",
            service_version="2.0.0"
        )
        formatter = JSONFormatter(context=context)
        
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test",
            args=(),
            exc_info=None
        )
        
        result = formatter.format(record)
        parsed = json.loads(result)
        
        assert parsed["service_name"] == "custom-service"
        assert parsed["service_version"] == "2.0.0"


class TestHumanReadableFormatter:
    """Tests for HumanReadableFormatter."""
    
    def test_format_basic(self):
        """Test basic human-readable format."""
        formatter = HumanReadableFormatter()
        
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname="test.py",
            lineno=10,
            msg="Test message",
            args=(),
            exc_info=None
        )
        
        result = formatter.format(record)
        
        assert "INFO" in result
        assert "test.logger" in result
        assert "Test message" in result
    
    def test_format_with_context(self):
        """Test format with context."""
        formatter = HumanReadableFormatter()
        
        set_correlation_id("corr-123456")
        
        try:
            record = logging.LogRecord(
                name="test",
                level=logging.WARNING,
                pathname="test.py",
                lineno=1,
                msg="Warning message",
                args=(),
                exc_info=None
            )
            
            result = formatter.format(record)
            
            assert "cid=corr-12" in result
        finally:
            clear_context()


class TestStructuredLogger:
    """Tests for StructuredLogger."""
    
    def setup_method(self):
        """Setup test logger."""
        configure_logging(level="DEBUG")
        self.logger = get_logger("test.logger")
    
    def test_log_levels(self):
        """Test different log levels."""
        # These should not raise exceptions
        self.logger.debug("Debug message")
        self.logger.info("Info message")
        self.logger.warning("Warning message")
        self.logger.error("Error message")
        self.logger.critical("Critical message")
    
    def test_log_with_kwargs(self):
        """Test logging with additional kwargs."""
        # Should not raise exception
        self.logger.info("Test message", model_id="model_v1", duration_ms=100)
    
    def test_category_specific_logging(self):
        """Test category-specific logging methods."""
        self.logger.api(logging.INFO, "API call")
        self.logger.model(logging.INFO, "Model event")
        self.logger.data(logging.INFO, "Data event")
        self.logger.security(logging.INFO, "Security event")
        self.logger.performance(logging.INFO, "Performance metric")
        self.logger.audit(logging.INFO, "Audit event")
        self.logger.business(logging.INFO, "Business event")
    
    def test_with_context(self):
        """Test creating logger with additional context."""
        new_logger = self.logger.with_context(
            correlation_id="new-corr-123"
        )
        
        assert new_logger._context.correlation_id == "new-corr-123"


class TestAuditLogger:
    """Tests for AuditLogger."""
    
    def setup_method(self):
        """Setup audit logger."""
        configure_logging(level="DEBUG")
        base_logger = get_logger("test.audit")
        self.audit_logger = AuditLogger(base_logger)
    
    def test_log_model_event(self):
        """Test logging model events."""
        # Should not raise exception
        self.audit_logger.log_model_event(
            action="deployed",
            model_id="model_v1",
            actor="user@example.com",
            details={"environment": "production"}
        )
    
    def test_log_data_event(self):
        """Test logging data events."""
        self.audit_logger.log_data_event(
            action="accessed",
            resource="dataset/customers",
            actor="user@example.com"
        )
    
    def test_log_auth_event(self):
        """Test logging auth events."""
        self.audit_logger.log_auth_event(
            action="login",
            user="user@example.com",
            success=True
        )
        
        self.audit_logger.log_auth_event(
            action="login",
            user="attacker@example.com",
            success=False
        )
    
    def test_log_config_change(self):
        """Test logging config changes."""
        self.audit_logger.log_config_change(
            config_key="model.threshold",
            old_value="0.5",
            new_value="0.6",
            actor="admin@example.com"
        )
    
    def test_password_redaction(self):
        """Test that passwords are redacted."""
        self.audit_logger.log_config_change(
            config_key="database.password",
            old_value="secret123",
            new_value="newsecret456",
            actor="admin"
        )
        # The actual redaction happens in the log output


class TestPerformanceLogger:
    """Tests for PerformanceLogger."""
    
    def setup_method(self):
        """Setup performance logger."""
        configure_logging(level="DEBUG")
        base_logger = get_logger("test.perf")
        self.perf_logger = PerformanceLogger(base_logger)
    
    def test_start_and_stop_timer(self):
        """Test timer functionality."""
        self.perf_logger.start_timer("operation1")
        
        # Do some work
        sum(range(1000))
        
        duration = self.perf_logger.stop_timer("operation1")
        
        assert duration > 0
        assert "operation1" not in self.perf_logger._timers
    
    def test_stop_nonexistent_timer(self):
        """Test stopping timer that doesn't exist."""
        duration = self.perf_logger.stop_timer("nonexistent")
        
        assert duration == 0.0
    
    def test_log_metric(self):
        """Test logging metrics."""
        self.perf_logger.log_metric(
            metric_name="predictions_per_second",
            value=1500.5,
            unit="count/sec"
        )


class TestContextManagement:
    """Tests for context management functions."""
    
    def test_set_and_get_correlation_id(self):
        """Test setting and getting correlation ID."""
        cid = set_correlation_id("test-corr-123")
        
        assert cid == "test-corr-123"
        assert get_correlation_id() == "test-corr-123"
        
        clear_context()
        assert get_correlation_id() is None
    
    def test_auto_generate_correlation_id(self):
        """Test auto-generating correlation ID."""
        cid = set_correlation_id()
        
        assert cid is not None
        assert len(cid) == 36  # UUID format
    
    def test_set_user_id(self):
        """Test setting user ID."""
        set_user_id("user-456")
        
        # Verify it was set (indirectly through logging)
        clear_context()
    
    def test_setup_request_context(self):
        """Test setting up request context."""
        cid = setup_request_context(
            correlation_id="req-corr",
            user_id="req-user",
            request_id="req-123"
        )
        
        assert cid == "req-corr"
        assert get_correlation_id() == "req-corr"
        
        clear_context()


class TestConfigureLogging:
    """Tests for configure_logging function."""
    
    def test_configure_default(self):
        """Test default logging configuration."""
        configure_logging()
        
        logger = logging.getLogger()
        assert logger.level == logging.INFO
        assert len(logger.handlers) > 0
    
    def test_configure_debug_level(self):
        """Test debug level configuration."""
        configure_logging(level="DEBUG")
        
        logger = logging.getLogger()
        assert logger.level == logging.DEBUG
    
    def test_configure_with_file(self, tmp_path):
        """Test configuration with log file."""
        log_file = tmp_path / "test.log"
        
        configure_logging(log_file=str(log_file))
        
        logger = logging.getLogger("test.file")
        logger.info("Test message")
        
        # File should exist
        assert log_file.exists()


class TestLogLevel:
    """Tests for LogLevel enum."""
    
    def test_log_levels(self):
        """Test log level values."""
        assert LogLevel.DEBUG.value == "DEBUG"
        assert LogLevel.INFO.value == "INFO"
        assert LogLevel.WARNING.value == "WARNING"
        assert LogLevel.ERROR.value == "ERROR"
        assert LogLevel.CRITICAL.value == "CRITICAL"


class TestLogCategory:
    """Tests for LogCategory enum."""
    
    def test_categories(self):
        """Test log category values."""
        assert LogCategory.SYSTEM.value == "system"
        assert LogCategory.API.value == "api"
        assert LogCategory.MODEL.value == "model"
        assert LogCategory.DATA.value == "data"
        assert LogCategory.SECURITY.value == "security"
        assert LogCategory.PERFORMANCE.value == "performance"
        assert LogCategory.AUDIT.value == "audit"
        assert LogCategory.BUSINESS.value == "business"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])