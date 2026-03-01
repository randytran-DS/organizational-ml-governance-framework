"""
Authentication Module
=====================

Provides authentication and authorization for the ML Governance Framework.
"""

from auth.auth_handler import (
    AuthManager,
    User,
    APIKey,
    Role,
    Permission,
    ROLE_PERMISSIONS,
    create_auth_dependency,
    get_current_user,
)

__all__ = [
    'AuthManager',
    'User',
    'APIKey',
    'Role',
    'Permission',
    'ROLE_PERMISSIONS',
    'create_auth_dependency',
    'get_current_user',
]