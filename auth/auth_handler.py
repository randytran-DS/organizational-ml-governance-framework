"""
Authentication and Authorization Module
========================================

Provides authentication and authorization for the ML Governance Framework.
Supports API keys, JWT tokens, and Role-Based Access Control (RBAC).

Author: Randy Tran
"""

import logging
import json
import hashlib
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps

logger = logging.getLogger(__name__)


class Role(Enum):
    """User roles for RBAC."""
    VIEWER = "viewer"
    DEVELOPER = "developer"
    REVIEWER = "reviewer"
    ADMIN = "admin"


class Permission(Enum):
    """Permissions for various operations."""
    # Model permissions
    MODEL_READ = "model:read"
    MODEL_WRITE = "model:write"
    MODEL_APPROVE = "model:approve"
    MODEL_DELETE = "model:delete"
    
    # Registry permissions
    REGISTRY_READ = "registry:read"
    REGISTRY_WRITE = "registry:write"
    
    # Monitoring permissions
    MONITORING_READ = "monitoring:read"
    MONITORING_WRITE = "monitoring:write"
    
    # Admin permissions
    USER_MANAGE = "user:manage"
    SYSTEM_CONFIG = "system:config"


# Role to permissions mapping
ROLE_PERMISSIONS: Dict[Role, Set[Permission]] = {
    Role.VIEWER: {
        Permission.MODEL_READ,
        Permission.REGISTRY_READ,
        Permission.MONITORING_READ,
    },
    Role.DEVELOPER: {
        Permission.MODEL_READ,
        Permission.MODEL_WRITE,
        Permission.REGISTRY_READ,
        Permission.REGISTRY_WRITE,
        Permission.MONITORING_READ,
    },
    Role.REVIEWER: {
        Permission.MODEL_READ,
        Permission.MODEL_WRITE,
        Permission.MODEL_APPROVE,
        Permission.REGISTRY_READ,
        Permission.REGISTRY_WRITE,
        Permission.MONITORING_READ,
    },
    Role.ADMIN: {
        Permission.MODEL_READ,
        Permission.MODEL_WRITE,
        Permission.MODEL_APPROVE,
        Permission.MODEL_DELETE,
        Permission.REGISTRY_READ,
        Permission.REGISTRY_WRITE,
        Permission.MONITORING_READ,
        Permission.MONITORING_WRITE,
        Permission.USER_MANAGE,
        Permission.SYSTEM_CONFIG,
    },
}


@dataclass
class User:
    """User representation."""
    user_id: str
    username: str
    email: str
    role: Role
    api_key: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    last_login: Optional[datetime] = None
    is_active: bool = True
    
    def has_permission(self, permission: Permission) -> bool:
        """Check if user has a specific permission."""
        return permission in ROLE_PERMISSIONS.get(self.role, set())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert user to dictionary."""
        return {
            'user_id': self.user_id,
            'username': self.username,
            'email': self.email,
            'role': self.role.value,
            'api_key': self.api_key,
            'created_at': self.created_at.isoformat(),
            'last_login': self.last_login.isoformat() if self.last_login else None,
            'is_active': self.is_active,
        }


@dataclass
class APIKey:
    """API Key representation."""
    key_hash: str
    user_id: str
    name: str
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    last_used: Optional[datetime] = None
    is_active: bool = True
    
    def is_expired(self) -> bool:
        """Check if API key is expired."""
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert API key to dictionary (without hash)."""
        return {
            'user_id': self.user_id,
            'name': self.name,
            'created_at': self.created_at.isoformat(),
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'last_used': self.last_used.isoformat() if self.last_used else None,
            'is_active': self.is_active,
        }


class AuthManager:
    """
    Authentication and Authorization Manager.
    
    Handles user management, API keys, and permission checks.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize AuthManager with configuration."""
        self.config = config
        auth_config = config.get('auth', {})
        
        self.users_path = Path(auth_config.get('users_path', 'metadata/users.json'))
        self.api_keys_path = Path(auth_config.get('api_keys_path', 'metadata/api_keys.json'))
        
        self.users: Dict[str, User] = {}
        self.api_keys: Dict[str, APIKey] = {}
        
        self.api_key_prefix = auth_config.get('api_key_prefix', 'mlgov')
        self.default_key_expiry_days = auth_config.get('default_key_expiry_days', 365)
        
        # Ensure directories exist
        self.users_path.parent.mkdir(parents=True, exist_ok=True)
        self.api_keys_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load existing data
        self._load_users()
        self._load_api_keys()
        
        logger.info(f"AuthManager initialized with {len(self.users)} users")
    
    def _load_users(self) -> None:
        """Load users from storage."""
        if self.users_path.exists():
            try:
                with open(self.users_path, 'r') as f:
                    data = json.load(f)
                
                for user_data in data.get('users', []):
                    user = User(
                        user_id=user_data['user_id'],
                        username=user_data['username'],
                        email=user_data['email'],
                        role=Role(user_data['role']),
                        api_key=user_data.get('api_key'),
                        created_at=datetime.fromisoformat(user_data['created_at']),
                        last_login=datetime.fromisoformat(user_data['last_login']) if user_data.get('last_login') else None,
                        is_active=user_data.get('is_active', True),
                    )
                    self.users[user.user_id] = user
                
                logger.info(f"Loaded {len(self.users)} users")
            except Exception as e:
                logger.error(f"Error loading users: {e}")
    
    def _save_users(self) -> None:
        """Save users to storage."""
        data = {
            'users': [user.to_dict() for user in self.users.values()],
            'updated_at': datetime.now().isoformat(),
        }
        
        with open(self.users_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def _load_api_keys(self) -> None:
        """Load API keys from storage."""
        if self.api_keys_path.exists():
            try:
                with open(self.api_keys_path, 'r') as f:
                    data = json.load(f)
                
                for key_data in data.get('api_keys', []):
                    api_key = APIKey(
                        key_hash=key_data['key_hash'],
                        user_id=key_data['user_id'],
                        name=key_data['name'],
                        created_at=datetime.fromisoformat(key_data['created_at']),
                        expires_at=datetime.fromisoformat(key_data['expires_at']) if key_data.get('expires_at') else None,
                        last_used=datetime.fromisoformat(key_data['last_used']) if key_data.get('last_used') else None,
                        is_active=key_data.get('is_active', True),
                    )
                    self.api_keys[api_key.key_hash] = api_key
                
                logger.info(f"Loaded {len(self.api_keys)} API keys")
            except Exception as e:
                logger.error(f"Error loading API keys: {e}")
    
    def _save_api_keys(self) -> None:
        """Save API keys to storage."""
        data = {
            'api_keys': [key.to_dict() | {'key_hash': key.key_hash} for key in self.api_keys.values()],
            'updated_at': datetime.now().isoformat(),
        }
        
        with open(self.api_keys_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def _hash_key(self, key: str) -> str:
        """Hash an API key."""
        return hashlib.sha256(key.encode()).hexdigest()
    
    # User Management
    
    def create_user(self, username: str, email: str, role: Role) -> User:
        """Create a new user."""
        # Check if username exists
        for user in self.users.values():
            if user.username == username:
                raise ValueError(f"Username '{username}' already exists")
        
        user_id = f"user_{secrets.token_hex(8)}"
        
        user = User(
            user_id=user_id,
            username=username,
            email=email,
            role=role,
        )
        
        self.users[user_id] = user
        self._save_users()
        
        logger.info(f"Created user: {username} with role: {role.value}")
        return user
    
    def get_user(self, user_id: str) -> Optional[User]:
        """Get a user by ID."""
        return self.users.get(user_id)
    
    def get_user_by_username(self, username: str) -> Optional[User]:
        """Get a user by username."""
        for user in self.users.values():
            if user.username == username:
                return user
        return None
    
    def update_user_role(self, user_id: str, role: Role) -> None:
        """Update a user's role."""
        if user_id not in self.users:
            raise ValueError(f"User '{user_id}' not found")
        
        self.users[user_id].role = role
        self._save_users()
        
        logger.info(f"Updated user {user_id} role to: {role.value}")
    
    def deactivate_user(self, user_id: str) -> None:
        """Deactivate a user."""
        if user_id not in self.users:
            raise ValueError(f"User '{user_id}' not found")
        
        self.users[user_id].is_active = False
        self._save_users()
        
        # Deactivate all API keys for this user
        for key in self.api_keys.values():
            if key.user_id == user_id:
                key.is_active = False
        self._save_api_keys()
        
        logger.info(f"Deactivated user: {user_id}")
    
    def list_users(self) -> List[User]:
        """List all users."""
        return list(self.users.values())
    
    # API Key Management
    
    def generate_api_key(self, user_id: str, name: str, expires_in_days: int = None) -> str:
        """Generate an API key for a user."""
        if user_id not in self.users:
            raise ValueError(f"User '{user_id}' not found")
        
        # Generate random key
        raw_key = f"{self.api_key_prefix}_{secrets.token_urlsafe(32)}"
        key_hash = self._hash_key(raw_key)
        
        expires_at = None
        if expires_in_days or self.default_key_expiry_days:
            days = expires_in_days or self.default_key_expiry_days
            expires_at = datetime.now() + timedelta(days=days)
        
        api_key = APIKey(
            key_hash=key_hash,
            user_id=user_id,
            name=name,
            expires_at=expires_at,
        )
        
        self.api_keys[key_hash] = api_key
        self._save_api_keys()
        
        logger.info(f"Generated API key '{name}' for user: {user_id}")
        
        # Return the raw key (only time it's shown)
        return raw_key
    
    def validate_api_key(self, raw_key: str) -> Optional[User]:
        """Validate an API key and return the associated user."""
        key_hash = self._hash_key(raw_key)
        
        api_key = self.api_keys.get(key_hash)
        if not api_key:
            return None
        
        if not api_key.is_active:
            return None
        
        if api_key.is_expired():
            return None
        
        user = self.users.get(api_key.user_id)
        if not user or not user.is_active:
            return None
        
        # Update last used
        api_key.last_used = datetime.now()
        self._save_api_keys()
        
        return user
    
    def revoke_api_key(self, raw_key: str) -> bool:
        """Revoke an API key."""
        key_hash = self._hash_key(raw_key)
        
        if key_hash not in self.api_keys:
            return False
        
        self.api_keys[key_hash].is_active = False
        self._save_api_keys()
        
        logger.info(f"Revoked API key: {key_hash[:16]}...")
        return True
    
    def list_user_api_keys(self, user_id: str) -> List[Dict[str, Any]]:
        """List API keys for a user."""
        keys = []
        for key in self.api_keys.values():
            if key.user_id == user_id:
                keys.append(key.to_dict())
        return keys
    
    # Authorization
    
    def check_permission(self, user: User, permission: Permission) -> bool:
        """Check if a user has a specific permission."""
        if not user.is_active:
            return False
        return user.has_permission(permission)
    
    def require_permission(self, permission: Permission):
        """Decorator to require a permission for a function."""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, user: User = None, **kwargs):
                if user is None:
                    raise PermissionError("Authentication required")
                
                if not self.check_permission(user, permission):
                    raise PermissionError(f"Permission '{permission.value}' required")
                
                return func(*args, **kwargs)
            return wrapper
        return decorator
    
    # Audit Logging
    
    def log_action(self, user: User, action: str, resource: str, details: Dict = None) -> None:
        """Log a user action for audit purposes."""
        audit_entry = {
            'timestamp': datetime.now().isoformat(),
            'user_id': user.user_id,
            'username': user.username,
            'role': user.role.value,
            'action': action,
            'resource': resource,
            'details': details or {},
        }
        
        audit_path = self.users_path.parent / 'audit_log.json'
        
        audit_log = []
        if audit_path.exists():
            with open(audit_path, 'r') as f:
                audit_log = json.load(f)
        
        audit_log.append(audit_entry)
        
        with open(audit_path, 'w') as f:
            json.dump(audit_log, f, indent=2, default=str)
        
        logger.info(f"Audit: {user.username} performed '{action}' on '{resource}'")


# FastAPI Integration

def get_current_user(auth_manager: AuthManager, api_key: str = None) -> Optional[User]:
    """Get current user from API key (for FastAPI dependency)."""
    if not api_key:
        return None
    return auth_manager.validate_api_key(api_key)


def create_auth_dependency(auth_manager: AuthManager):
    """Create FastAPI dependency for authentication."""
    from fastapi import Header, HTTPException
    
    async def get_user(api_key: str = Header(None, alias="X-API-Key")) -> User:
        if not api_key:
            raise HTTPException(status_code=401, detail="API key required")
        
        user = auth_manager.validate_api_key(api_key)
        if not user:
            raise HTTPException(status_code=401, detail="Invalid or expired API key")
        
        return user
    
    return get_user


def main():
    """Demo usage of AuthManager."""
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            'auth': {
                'users_path': f'{tmpdir}/users.json',
                'api_keys_path': f'{tmpdir}/api_keys.json',
            }
        }
        
        auth = AuthManager(config)
        
        # Create users
        admin = auth.create_user('admin', 'admin@example.com', Role.ADMIN)
        developer = auth.create_user('developer', 'dev@example.com', Role.DEVELOPER)
        viewer = auth.create_user('viewer', 'viewer@example.com', Role.VIEWER)
        
        # Generate API keys
        admin_key = auth.generate_api_key(admin.user_id, 'admin-key')
        dev_key = auth.generate_api_key(developer.user_id, 'dev-key')
        
        print(f"Admin API Key: {admin_key}")
        print(f"Developer API Key: {dev_key}")
        
        # Validate keys
        user = auth.validate_api_key(admin_key)
        print(f"Validated user: {user.username} with role: {user.role.value}")
        
        # Check permissions
        print(f"Admin can approve models: {auth.check_permission(admin, Permission.MODEL_APPROVE)}")
        print(f"Developer can approve models: {auth.check_permission(developer, Permission.MODEL_APPROVE)}")
        print(f"Viewer can write models: {auth.check_permission(viewer, Permission.MODEL_WRITE)}")
        
        # Log action
        auth.log_action(admin, 'model_approve', 'model/v1.0.0', {'status': 'approved'})


if __name__ == '__main__':
    main()