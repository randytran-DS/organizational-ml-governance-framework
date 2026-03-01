"""Initial schema for ML Governance Framework

Revision ID: 001
Revises: 
Create Date: 2026-02-28

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import String, DateTime, Float, Integer, Boolean, Text, JSON, Enum

# revision identifiers, used by Alembic.
revision: str = '001'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade database schema."""
    # Create enum types
    model_status_enum = sa.Enum(
        'development', 'staging', 'validated', 'production', 'deprecated',
        name='modelstatus',
        create_type=False
    )
    
    approval_status_enum = sa.Enum(
        'pending', 'approved', 'rejected', 'cancelled',
        name='approvalstatus',
        create_type=False
    )
    
    notification_type_enum = sa.Enum(
        'email', 'slack', 'webhook', 'in_app',
        name='notificationtype',
        create_type=False
    )
    
    # Create model_records table
    op.create_table(
        'model_records',
        sa.Column('id', Integer, primary_key=True, autoincrement=True),
        sa.Column('model_id', String(100), unique=True, nullable=False),
        sa.Column('algorithm', String(100), nullable=False),
        sa.Column('version', String(50), nullable=True),
        sa.Column('description', Text, nullable=True),
        sa.Column('owner', String(100), nullable=False),
        sa.Column('training_date', DateTime, nullable=False),
        sa.Column('training_duration_seconds', Float, nullable=True),
        sa.Column('training_data_hash', String(128), nullable=True),
        sa.Column('features', JSON, nullable=False, default=list),
        sa.Column('metrics', JSON, nullable=False, default=dict),
        sa.Column('hyperparameters', JSON, nullable=True),
        sa.Column('feature_importance', JSON, nullable=True),
        sa.Column('status', sa.Enum('development', 'staging', 'validated', 'production', 'deprecated', name='model_status_enum'), nullable=False, default='development'),
        sa.Column('is_production', Boolean, default=False),
        sa.Column('approver', String(100), nullable=True),
        sa.Column('approval_date', DateTime, nullable=True),
        sa.Column('approval_notes', Text, nullable=True),
        sa.Column('deprecation_reason', Text, nullable=True),
        sa.Column('deprecated_at', DateTime, nullable=True),
        sa.Column('deprecated_by', String(100), nullable=True),
        sa.Column('artifact_path', String(500), nullable=True),
        sa.Column('scaler_path', String(500), nullable=True),
        sa.Column('tags', JSON, nullable=True, default=list),
        sa.Column('created_at', DateTime, nullable=False),
        sa.Column('updated_at', DateTime, nullable=False),
    )
    
    # Create indexes for model_records
    op.create_index('ix_model_records_model_id', 'model_records', ['model_id'])
    op.create_index('ix_model_records_status', 'model_records', ['status'])
    op.create_index('ix_model_records_is_production', 'model_records', ['is_production'])
    op.create_index('ix_model_records_status_owner', 'model_records', ['status', 'owner'])
    op.create_index('ix_model_records_algorithm_status', 'model_records', ['algorithm', 'status'])
    
    # Create status_history table
    op.create_table(
        'status_history',
        sa.Column('id', Integer, primary_key=True, autoincrement=True),
        sa.Column('model_id', Integer, sa.ForeignKey('model_records.id'), nullable=False),
        sa.Column('from_status', sa.Enum('development', 'staging', 'validated', 'production', 'deprecated', name='model_status_enum_1'), nullable=True),
        sa.Column('to_status', sa.Enum('development', 'staging', 'validated', 'production', 'deprecated', name='model_status_enum_2'), nullable=False),
        sa.Column('actor', String(100), nullable=False),
        sa.Column('reason', Text, nullable=True),
        sa.Column('created_at', DateTime, nullable=False),
        sa.Column('updated_at', DateTime, nullable=False),
    )
    
    # Create approval_workflows table
    op.create_table(
        'approval_workflows',
        sa.Column('id', Integer, primary_key=True, autoincrement=True),
        sa.Column('workflow_id', String(100), unique=True, nullable=False),
        sa.Column('model_id', Integer, sa.ForeignKey('model_records.id'), nullable=False),
        sa.Column('approval_level', Integer, default=1),
        sa.Column('required_levels', Integer, default=1),
        sa.Column('status', sa.Enum('pending', 'approved', 'rejected', 'cancelled', name='approval_status_enum'), nullable=False, default='pending'),
        sa.Column('requested_by', String(100), nullable=False),
        sa.Column('request_notes', Text, nullable=True),
        sa.Column('target_status', sa.Enum('development', 'staging', 'validated', 'production', 'deprecated', name='model_status_enum_3'), nullable=False),
        sa.Column('approved_by', String(100), nullable=True),
        sa.Column('approved_at', DateTime, nullable=True),
        sa.Column('approval_notes', Text, nullable=True),
        sa.Column('rejected_by', String(100), nullable=True),
        sa.Column('rejected_at', DateTime, nullable=True),
        sa.Column('rejection_reason', Text, nullable=True),
        sa.Column('expires_at', DateTime, nullable=True),
        sa.Column('notifications_sent', JSON, default=list),
        sa.Column('created_at', DateTime, nullable=False),
        sa.Column('updated_at', DateTime, nullable=False),
    )
    
    # Create indexes for approval_workflows
    op.create_index('ix_approval_workflows_workflow_id', 'approval_workflows', ['workflow_id'])
    op.create_index('ix_approval_workflows_status', 'approval_workflows', ['status'])
    op.create_index('ix_approval_workflows_status_model', 'approval_workflows', ['status', 'model_id'])
    
    # Create approval_steps table
    op.create_table(
        'approval_steps',
        sa.Column('id', Integer, primary_key=True, autoincrement=True),
        sa.Column('workflow_id', Integer, sa.ForeignKey('approval_workflows.id'), nullable=False),
        sa.Column('level', Integer, nullable=False),
        sa.Column('approver_role', String(100), nullable=False),
        sa.Column('approver_user', String(100), nullable=True),
        sa.Column('status', sa.Enum('pending', 'approved', 'rejected', 'cancelled', name='approval_status_enum_1'), nullable=False, default='pending'),
        sa.Column('approved_at', DateTime, nullable=True),
        sa.Column('notes', Text, nullable=True),
        sa.Column('created_at', DateTime, nullable=False),
        sa.Column('updated_at', DateTime, nullable=False),
    )
    
    # Create audit_logs table
    op.create_table(
        'audit_logs',
        sa.Column('id', Integer, primary_key=True, autoincrement=True),
        sa.Column('timestamp', DateTime, nullable=False),
        sa.Column('actor', String(100), nullable=False),
        sa.Column('actor_ip', String(50), nullable=True),
        sa.Column('actor_user_agent', String(500), nullable=True),
        sa.Column('action', String(100), nullable=False),
        sa.Column('resource_type', String(100), nullable=False),
        sa.Column('resource_id', String(100), nullable=False),
        sa.Column('model_id', Integer, sa.ForeignKey('model_records.id'), nullable=True),
        sa.Column('old_value', JSON, nullable=True),
        sa.Column('new_value', JSON, nullable=True),
        sa.Column('details', JSON, nullable=True),
        sa.Column('correlation_id', String(100), nullable=True),
        sa.Column('success', Boolean, default=True, nullable=False),
        sa.Column('error_message', Text, nullable=True),
    )
    
    # Create indexes for audit_logs
    op.create_index('ix_audit_logs_timestamp', 'audit_logs', ['timestamp'])
    op.create_index('ix_audit_logs_actor', 'audit_logs', ['actor'])
    op.create_index('ix_audit_logs_action', 'audit_logs', ['action'])
    op.create_index('ix_audit_logs_resource_id', 'audit_logs', ['resource_id'])
    op.create_index('ix_audit_logs_correlation_id', 'audit_logs', ['correlation_id'])
    op.create_index('ix_audit_logs_timestamp_action', 'audit_logs', ['timestamp', 'action'])
    op.create_index('ix_audit_logs_resource', 'audit_logs', ['resource_type', 'resource_id'])
    
    # Create performance_records table
    op.create_table(
        'performance_records',
        sa.Column('id', Integer, primary_key=True, autoincrement=True),
        sa.Column('model_id', Integer, sa.ForeignKey('model_records.id'), nullable=False),
        sa.Column('measured_at', DateTime, nullable=False),
        sa.Column('metrics', JSON, nullable=False, default=dict),
        sa.Column('sample_size', Integer, nullable=True),
        sa.Column('data_date_range_start', DateTime, nullable=True),
        sa.Column('data_date_range_end', DateTime, nullable=True),
        sa.Column('drift_detected', Boolean, default=False),
        sa.Column('drift_details', JSON, nullable=True),
        sa.Column('alert_triggered', Boolean, default=False),
        sa.Column('alert_details', JSON, nullable=True),
        sa.Column('created_at', DateTime, nullable=False),
        sa.Column('updated_at', DateTime, nullable=False),
    )
    
    # Create indexes for performance_records
    op.create_index('ix_performance_records_measured_at', 'performance_records', ['measured_at'])
    op.create_index('ix_performance_records_model_measured', 'performance_records', ['model_id', 'measured_at'])
    
    # Create notification_templates table
    op.create_table(
        'notification_templates',
        sa.Column('id', Integer, primary_key=True, autoincrement=True),
        sa.Column('name', String(100), unique=True, nullable=False),
        sa.Column('notification_type', sa.Enum('email', 'slack', 'webhook', 'in_app', name='notification_type_enum'), nullable=False),
        sa.Column('subject_template', String(500), nullable=True),
        sa.Column('body_template', Text, nullable=False),
        sa.Column('template_vars', JSON, nullable=True, default=list),
        sa.Column('is_active', Boolean, default=True),
        sa.Column('created_at', DateTime, nullable=False),
        sa.Column('updated_at', DateTime, nullable=False),
    )


def downgrade() -> None:
    """Downgrade database schema."""
    # Drop tables in reverse order
    op.drop_table('notification_templates')
    op.drop_table('performance_records')
    op.drop_table('audit_logs')
    op.drop_table('approval_steps')
    op.drop_table('approval_workflows')
    op.drop_table('status_history')
    op.drop_table('model_records')