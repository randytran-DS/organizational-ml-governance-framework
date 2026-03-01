"""
Database Module
===============

SQLAlchemy-based database backend for the ML Governance Framework.
Supports PostgreSQL, SQLite, and other SQLAlchemy-compatible databases.

Author: Randy Tran
"""

from .models import Base, ModelRecord, ApprovalWorkflow, AuditLog
from .session import DatabaseManager, get_db_session
from .repositories import ModelRepository, ApprovalRepository, AuditRepository

__all__ = [
    'Base',
    'ModelRecord',
    'ApprovalWorkflow', 
    'AuditLog',
    'DatabaseManager',
    'get_db_session',
    'ModelRepository',
    'ApprovalRepository',
    'AuditRepository'
]