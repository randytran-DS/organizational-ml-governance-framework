"""
Database Models
===============

SQLAlchemy models for the ML Governance Framework database.

Author: Randy Tran
"""

from datetime import datetime
from typing import List, Optional
from sqlalchemy import (
    Column, String, DateTime, Float, Integer, Boolean, 
    Text, JSON, ForeignKey, Enum as SQLEnum, Index
)
from sqlalchemy.orm import relationship, declarative_base
from sqlalchemy.ext.declarative import declared_attr
import enum
import uuid

Base = declarative_base()


class ModelStatus(str, enum.Enum):
    """Model lifecycle status."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    VALIDATED = "validated"
    PRODUCTION = "production"
    DEPRECATED = "deprecated"


class ApprovalStatus(str, enum.Enum):
    """Approval workflow status."""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


class NotificationType(str, enum.Enum):
    """Types of notifications."""
    EMAIL = "email"
    SLACK = "slack"
    WEBHOOK = "webhook"
    IN_APP = "in_app"


class TimestampMixin:
    """Mixin for created_at and updated_at timestamps."""
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class ModelRecord(Base, TimestampMixin):
    """
    Model registry record stored in database.
    
    Replaces the JSON-based model registry with proper database storage.
    """
    __tablename__ = 'model_records'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(String(100), unique=True, nullable=False, index=True)
    algorithm = Column(String(100), nullable=False)
    
    # Model metadata
    version = Column(String(50), nullable=True)
    description = Column(Text, nullable=True)
    owner = Column(String(100), nullable=False)
    
    # Training information
    training_date = Column(DateTime, default=datetime.utcnow, nullable=False)
    training_duration_seconds = Column(Float, nullable=True)
    training_data_hash = Column(String(128), nullable=True)
    
    # Features and metrics stored as JSON
    features = Column(JSON, nullable=False, default=list)
    metrics = Column(JSON, nullable=False, default=dict)
    hyperparameters = Column(JSON, nullable=True)
    feature_importance = Column(JSON, nullable=True)
    
    # Status and lifecycle
    status = Column(
        SQLEnum(ModelStatus), 
        default=ModelStatus.DEVELOPMENT, 
        nullable=False,
        index=True
    )
    is_production = Column(Boolean, default=False, index=True)
    
    # Approval information
    approver = Column(String(100), nullable=True)
    approval_date = Column(DateTime, nullable=True)
    approval_notes = Column(Text, nullable=True)
    
    # Deprecation
    deprecation_reason = Column(Text, nullable=True)
    deprecated_at = Column(DateTime, nullable=True)
    deprecated_by = Column(String(100), nullable=True)
    
    # Artifact paths
    artifact_path = Column(String(500), nullable=True)
    scaler_path = Column(String(500), nullable=True)
    
    # Tags for categorization
    tags = Column(JSON, nullable=True, default=list)
    
    # Relationships
    status_history = relationship("StatusHistory", back_populates="model", cascade="all, delete-orphan")
    approvals = relationship("ApprovalWorkflow", back_populates="model", cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="model", cascade="all, delete-orphan")
    performance_records = relationship("PerformanceRecord", back_populates="model", cascade="all, delete-orphan")
    
    # Indexes
    __table_args__ = (
        Index('ix_model_records_status_owner', 'status', 'owner'),
        Index('ix_model_records_algorithm_status', 'algorithm', 'status'),
    )
    
    def to_dict(self) -> dict:
        """Convert model record to dictionary."""
        return {
            'id': self.id,
            'model_id': self.model_id,
            'algorithm': self.algorithm,
            'version': self.version,
            'description': self.description,
            'owner': self.owner,
            'training_date': self.training_date.isoformat() if self.training_date else None,
            'training_duration_seconds': self.training_duration_seconds,
            'training_data_hash': self.training_data_hash,
            'features': self.features or [],
            'metrics': self.metrics or {},
            'hyperparameters': self.hyperparameters or {},
            'feature_importance': self.feature_importance or {},
            'status': self.status.value if self.status else None,
            'is_production': self.is_production,
            'approver': self.approver,
            'approval_date': self.approval_date.isoformat() if self.approval_date else None,
            'approval_notes': self.approval_notes,
            'deprecation_reason': self.deprecation_reason,
            'artifact_path': self.artifact_path,
            'scaler_path': self.scaler_path,
            'tags': self.tags or [],
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class StatusHistory(Base, TimestampMixin):
    """Track model status transitions."""
    __tablename__ = 'status_history'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey('model_records.id'), nullable=False)
    
    from_status = Column(SQLEnum(ModelStatus), nullable=True)
    to_status = Column(SQLEnum(ModelStatus), nullable=False)
    
    actor = Column(String(100), nullable=False)
    reason = Column(Text, nullable=True)
    
    # Relationship
    model = relationship("ModelRecord", back_populates="status_history")
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'from_status': self.from_status.value if self.from_status else None,
            'to_status': self.to_status.value if self.to_status else None,
            'actor': self.actor,
            'reason': self.reason,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ApprovalWorkflow(Base, TimestampMixin):
    """
    Approval workflow for model promotion.
    
    Supports multi-level approvals with notifications.
    """
    __tablename__ = 'approval_workflows'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    workflow_id = Column(String(100), unique=True, nullable=False, default=lambda: str(uuid.uuid4()))
    
    # Model being approved
    model_id = Column(Integer, ForeignKey('model_records.id'), nullable=False)
    
    # Approval level (for multi-level approvals)
    approval_level = Column(Integer, default=1)
    required_levels = Column(Integer, default=1)
    
    # Status
    status = Column(
        SQLEnum(ApprovalStatus), 
        default=ApprovalStatus.PENDING, 
        nullable=False,
        index=True
    )
    
    # Request details
    requested_by = Column(String(100), nullable=False)
    request_notes = Column(Text, nullable=True)
    target_status = Column(SQLEnum(ModelStatus), nullable=False)
    
    # Approval details
    approved_by = Column(String(100), nullable=True)
    approved_at = Column(DateTime, nullable=True)
    approval_notes = Column(Text, nullable=True)
    
    # Rejection details
    rejected_by = Column(String(100), nullable=True)
    rejected_at = Column(DateTime, nullable=True)
    rejection_reason = Column(Text, nullable=True)
    
    # Expiration
    expires_at = Column(DateTime, nullable=True)
    
    # Notifications sent
    notifications_sent = Column(JSON, default=list)
    
    # Relationships
    model = relationship("ModelRecord", back_populates="approvals")
    approval_steps = relationship("ApprovalStep", back_populates="workflow", cascade="all, delete-orphan")
    
    # Indexes
    __table_args__ = (
        Index('ix_approval_workflows_status_model', 'status', 'model_id'),
    )
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'workflow_id': self.workflow_id,
            'model_id': self.model_id,
            'approval_level': self.approval_level,
            'required_levels': self.required_levels,
            'status': self.status.value if self.status else None,
            'requested_by': self.requested_by,
            'request_notes': self.request_notes,
            'target_status': self.target_status.value if self.target_status else None,
            'approved_by': self.approved_by,
            'approved_at': self.approved_at.isoformat() if self.approved_at else None,
            'approval_notes': self.approval_notes,
            'rejected_by': self.rejected_by,
            'rejected_at': self.rejected_at.isoformat() if self.rejected_at else None,
            'rejection_reason': self.rejection_reason,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'notifications_sent': self.notifications_sent or [],
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class ApprovalStep(Base, TimestampMixin):
    """Individual step in a multi-level approval workflow."""
    __tablename__ = 'approval_steps'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    workflow_id = Column(Integer, ForeignKey('approval_workflows.id'), nullable=False)
    
    level = Column(Integer, nullable=False)
    approver_role = Column(String(100), nullable=False)  # e.g., "lead_data_scientist"
    approver_user = Column(String(100), nullable=True)
    
    status = Column(SQLEnum(ApprovalStatus), default=ApprovalStatus.PENDING, nullable=False)
    
    approved_at = Column(DateTime, nullable=True)
    notes = Column(Text, nullable=True)
    
    # Relationship
    workflow = relationship("ApprovalWorkflow", back_populates="approval_steps")
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'workflow_id': self.workflow_id,
            'level': self.level,
            'approver_role': self.approver_role,
            'approver_user': self.approver_user,
            'status': self.status.value if self.status else None,
            'approved_at': self.approved_at.isoformat() if self.approved_at else None,
            'notes': self.notes,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class AuditLog(Base):
    """
    Comprehensive audit log for all governance actions.
    
    Provides complete traceability for compliance requirements.
    """
    __tablename__ = 'audit_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # Timestamp
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    
    # Actor information
    actor = Column(String(100), nullable=False, index=True)
    actor_ip = Column(String(50), nullable=True)
    actor_user_agent = Column(String(500), nullable=True)
    
    # Action details
    action = Column(String(100), nullable=False, index=True)
    resource_type = Column(String(100), nullable=False)  # model, approval, user, etc.
    resource_id = Column(String(100), nullable=False, index=True)
    
    # Model reference (optional)
    model_id = Column(Integer, ForeignKey('model_records.id'), nullable=True)
    
    # Changes
    old_value = Column(JSON, nullable=True)
    new_value = Column(JSON, nullable=True)
    
    # Additional context
    details = Column(JSON, nullable=True)
    correlation_id = Column(String(100), nullable=True, index=True)  # For tracing related actions
    
    # Status
    success = Column(Boolean, default=True, nullable=False)
    error_message = Column(Text, nullable=True)
    
    # Relationship
    model = relationship("ModelRecord", back_populates="audit_logs")
    
    # Indexes
    __table_args__ = (
        Index('ix_audit_logs_timestamp_action', 'timestamp', 'action'),
        Index('ix_audit_logs_resource', 'resource_type', 'resource_id'),
    )
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'actor': self.actor,
            'actor_ip': self.actor_ip,
            'action': self.action,
            'resource_type': self.resource_type,
            'resource_id': self.resource_id,
            'model_id': self.model_id,
            'old_value': self.old_value,
            'new_value': self.new_value,
            'details': self.details,
            'correlation_id': self.correlation_id,
            'success': self.success,
            'error_message': self.error_message
        }


class PerformanceRecord(Base, TimestampMixin):
    """Track model performance over time."""
    __tablename__ = 'performance_records'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey('model_records.id'), nullable=False)
    
    # Measurement timestamp
    measured_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    
    # Metrics
    metrics = Column(JSON, nullable=False, default=dict)
    
    # Data characteristics
    sample_size = Column(Integer, nullable=True)
    data_date_range_start = Column(DateTime, nullable=True)
    data_date_range_end = Column(DateTime, nullable=True)
    
    # Drift information
    drift_detected = Column(Boolean, default=False)
    drift_details = Column(JSON, nullable=True)
    
    # Alert status
    alert_triggered = Column(Boolean, default=False)
    alert_details = Column(JSON, nullable=True)
    
    # Relationship
    model = relationship("ModelRecord", back_populates="performance_records")
    
    # Indexes
    __table_args__ = (
        Index('ix_performance_records_model_measured', 'model_id', 'measured_at'),
    )
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'model_id': self.model_id,
            'measured_at': self.measured_at.isoformat() if self.measured_at else None,
            'metrics': self.metrics or {},
            'sample_size': self.sample_size,
            'data_date_range_start': self.data_date_range_start.isoformat() if self.data_date_range_start else None,
            'data_date_range_end': self.data_date_range_end.isoformat() if self.data_date_range_end else None,
            'drift_detected': self.drift_detected,
            'drift_details': self.drift_details,
            'alert_triggered': self.alert_triggered,
            'alert_details': self.alert_details,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class NotificationTemplate(Base, TimestampMixin):
    """Templates for approval notifications."""
    __tablename__ = 'notification_templates'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), unique=True, nullable=False)
    notification_type = Column(SQLEnum(NotificationType), nullable=False)
    
    # Template content
    subject_template = Column(String(500), nullable=True)
    body_template = Column(Text, nullable=False)
    
    # Variables available in template
    template_vars = Column(JSON, nullable=True, default=list)
    
    # Status
    is_active = Column(Boolean, default=True)
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'name': self.name,
            'notification_type': self.notification_type.value if self.notification_type else None,
            'subject_template': self.subject_template,
            'body_template': self.body_template,
            'template_vars': self.template_vars or [],
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }