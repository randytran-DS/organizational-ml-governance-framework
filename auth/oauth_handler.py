"""
OAuth2/OIDC Authentication Handler
===================================

Implements OAuth2 and OpenID Connect authentication for the ML Governance Framework.
Supports multiple identity providers: Auth0, Okta, Azure AD, and generic OIDC.

Author: Randy Tran
"""

import logging
import os
import secrets
import time
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field
from enum import Enum
from urllib.parse import urlencode, parse_qs, urlparse

import httpx
from fastapi import HTTPException, Request, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

logger = logging.getLogger(__name__)


class OAuthProvider(str, Enum):
    """Supported OAuth providers."""
    AUTH0 = "auth0"
    OKTA = "okta"
    AZURE_AD = "azure_ad"
    GOOGLE = "google"
    GENERIC_OIDC = "generic_oidc"


@dataclass
class OAuthConfig:
    """OAuth provider configuration."""
    provider: OAuthProvider
    client_id: str
    client_secret: str
    # Provider URLs
    authorization_url: str
    token_url: str
    userinfo_url: str
    jwks_url: Optional[str] = None
    issuer: Optional[str] = None
    # Scopes
    scopes: List[str] = field(default_factory=lambda: ["openid", "profile", "email"])
    # Callback
    redirect_uri: str = "http://localhost:8000/auth/callback"
    # Token settings
    access_token_lifetime: int = 3600  # 1 hour
    refresh_token_lifetime: int = 86400 * 7  # 7 days


@dataclass
class OAuthUser:
    """Authenticated OAuth user."""
    user_id: str
    email: str
    name: Optional[str] = None
    picture: Optional[str] = None
    roles: List[str] = field(default_factory=list)
    groups: List[str] = field(default_factory=list)
    provider: OAuthProvider = OAuthProvider.GENERIC_OIDC
    access_token: Optional[str] = None
    refresh_token: Optional[str] = None
    token_expires_at: Optional[int] = None
    raw_claims: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'user_id': self.user_id,
            'email': self.email,
            'name': self.name,
            'picture': self.picture,
            'roles': self.roles,
            'groups': self.groups,
            'provider': self.provider.value,
            'token_expires_at': self.token_expires_at
        }


class OAuthHandler:
    """
    OAuth2/OIDC authentication handler.
    
    Supports multiple identity providers with automatic discovery.
    
    Usage:
        # Initialize with provider config
        oauth = OAuthHandler(config)
        
        # Get authorization URL
        auth_url, state = oauth.get_authorization_url()
        
        # Handle callback
        user = oauth.handle_callback(code, state)
    """
    
    # Provider discovery URLs
    PROVIDER_CONFIGS = {
        OAuthProvider.AUTH0: {
            'domain_template': '{domain}',
            'authorization_template': 'https://{domain}/authorize',
            'token_template': 'https://{domain}/oauth/token',
            'userinfo_template': 'https://{domain}/userinfo',
            'jwks_template': 'https://{domain}/.well-known/jwks.json',
            'issuer_template': 'https://{domain}/'
        },
        OAuthProvider.OKTA: {
            'domain_template': '{domain}',
            'authorization_template': 'https://{domain}/oauth2/v1/authorize',
            'token_template': 'https://{domain}/oauth2/v1/token',
            'userinfo_template': 'https://{domain}/oauth2/v1/userinfo',
            'jwks_template': 'https://{domain}/oauth2/v1/keys',
            'issuer_template': 'https://{domain}'
        },
        OAuthProvider.AZURE_AD: {
            'domain_template': 'login.microsoftonline.com/{tenant_id}',
            'authorization_template': 'https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/authorize',
            'token_template': 'https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token',
            'userinfo_template': 'https://graph.microsoft.com/v1.0/me',
            'jwks_template': 'https://login.microsoftonline.com/{tenant_id}/discovery/v2.0/keys',
            'issuer_template': 'https://login.microsoftonline.com/{tenant_id}/v2.0'
        },
        OAuthProvider.GOOGLE: {
            'domain_template': 'accounts.google.com',
            'authorization_template': 'https://accounts.google.com/o/oauth2/v2/auth',
            'token_template': 'https://oauth2.googleapis.com/token',
            'userinfo_template': 'https://www.googleapis.com/oauth2/v3/userinfo',
            'jwks_template': 'https://www.googleapis.com/oauth2/v3/certs',
            'issuer_template': 'https://accounts.google.com'
        }
    }
    
    def __init__(self, config: OAuthConfig, domain: Optional[str] = None, tenant_id: Optional[str] = None):
        """
        Initialize OAuth handler.
        
        Args:
            config: OAuth configuration
            domain: Provider domain (e.g., 'your-tenant.auth0.com')
            tenant_id: Tenant ID for Azure AD
        """
        self.config = config
        self.domain = domain
        self.tenant_id = tenant_id
        
        # Auto-configure provider URLs if not set
        self._configure_provider_urls()
        
        # State storage (in production, use Redis or database)
        self._state_store: Dict[str, Dict[str, Any]] = {}
        
        # Session storage
        self._session_store: Dict[str, OAuthUser] = {}
        
        logger.info(f"OAuthHandler initialized for provider: {config.provider}")
    
    def _configure_provider_urls(self):
        """Configure provider URLs based on provider type."""
        if self.config.provider == OAuthProvider.GENERIC_OIDC:
            return  # Use URLs from config
        
        provider_config = self.PROVIDER_CONFIGS.get(self.config.provider)
        if not provider_config:
            return
        
        # Build domain if needed
        domain = self.domain or ''
        tenant_id = self.tenant_id or 'common'
        
        format_kwargs = {'domain': domain, 'tenant_id': tenant_id}
        
        if not self.config.authorization_url:
            self.config.authorization_url = provider_config['authorization_template'].format(**format_kwargs)
        
        if not self.config.token_url:
            self.config.token_url = provider_config['token_template'].format(**format_kwargs)
        
        if not self.config.userinfo_url:
            self.config.userinfo_url = provider_config['userinfo_template'].format(**format_kwargs)
        
        if not self.config.jwks_url:
            self.config.jwks_url = provider_config['jwks_template'].format(**format_kwargs)
        
        if not self.config.issuer:
            self.config.issuer = provider_config['issuer_template'].format(**format_kwargs)
    
    def get_authorization_url(
        self,
        state: Optional[str] = None,
        redirect_uri: Optional[str] = None,
        scopes: Optional[List[str]] = None,
        prompt: Optional[str] = None,
        **additional_params
    ) -> tuple[str, str]:
        """
        Generate OAuth authorization URL.
        
        Args:
            state: Optional state parameter (auto-generated if not provided)
            redirect_uri: Override default redirect URI
            scopes: Override default scopes
            prompt: Prompt parameter (login, consent, select_account)
            **additional_params: Additional authorization parameters
        
        Returns:
            Tuple of (authorization_url, state)
        """
        if not state:
            state = secrets.token_urlsafe(32)
        
        # Store state for verification
        self._state_store[state] = {
            'created_at': time.time(),
            'redirect_uri': redirect_uri or self.config.redirect_uri
        }
        
        params = {
            'client_id': self.config.client_id,
            'redirect_uri': redirect_uri or self.config.redirect_uri,
            'scope': ' '.join(scopes or self.config.scopes),
            'response_type': 'code',
            'state': state
        }
        
        if prompt:
            params['prompt'] = prompt
        
        # Provider-specific parameters
        if self.config.provider == OAuthProvider.AUTH0:
            params['audience'] = self.config.issuer
        elif self.config.provider == OAuthProvider.AZURE_AD:
            params['response_mode'] = 'query'
        
        params.update(additional_params)
        
        auth_url = f"{self.config.authorization_url}?{urlencode(params)}"
        
        logger.info(f"Generated authorization URL for state: {state[:8]}...")
        return auth_url, state
    
    async def handle_callback(
        self,
        code: str,
        state: str,
        redirect_uri: Optional[str] = None
    ) -> OAuthUser:
        """
        Handle OAuth callback.
        
        Args:
            code: Authorization code from callback
            state: State parameter from callback
            redirect_uri: Must match the redirect URI used in authorization
        
        Returns:
            Authenticated OAuthUser
        
        Raises:
            HTTPException: If state validation fails or token exchange fails
        """
        # Validate state
        stored_state = self._state_store.pop(state, None)
        if not stored_state:
            raise HTTPException(status_code=400, detail="Invalid state parameter")
        
        # Check state expiration (5 minutes)
        if time.time() - stored_state['created_at'] > 300:
            raise HTTPException(status_code=400, detail="State expired")
        
        redirect_uri = redirect_uri or stored_state['redirect_uri']
        
        # Exchange code for tokens
        token_data = await self._exchange_code(code, redirect_uri)
        
        # Get user info
        user = await self._get_user_info(token_data['access_token'])
        
        # Store tokens in user object
        user.access_token = token_data.get('access_token')
        user.refresh_token = token_data.get('refresh_token')
        user.token_expires_at = int(time.time()) + token_data.get('expires_in', 3600)
        
        logger.info(f"User authenticated: {user.email}")
        return user
    
    async def _exchange_code(self, code: str, redirect_uri: str) -> Dict[str, Any]:
        """Exchange authorization code for tokens."""
        token_params = {
            'grant_type': 'authorization_code',
            'code': code,
            'redirect_uri': redirect_uri,
            'client_id': self.config.client_id,
            'client_secret': self.config.client_secret
        }
        
        headers = {
            'Content-Type': 'application/x-www-form-urlencoded',
            'Accept': 'application/json'
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                self.config.token_url,
                data=token_params,
                headers=headers
            )
            
            if response.status_code != 200:
                logger.error(f"Token exchange failed: {response.text}")
                raise HTTPException(
                    status_code=400,
                    detail=f"Token exchange failed: {response.text}"
                )
            
            return response.json()
    
    async def _get_user_info(self, access_token: str) -> OAuthUser:
        """Get user information from provider."""
        headers = {
            'Authorization': f'Bearer {access_token}',
            'Accept': 'application/json'
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.get(
                self.config.userinfo_url,
                headers=headers
            )
            
            if response.status_code != 200:
                logger.error(f"Failed to get user info: {response.text}")
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to get user info: {response.text}"
                )
            
            user_data = response.json()
        
        return self._parse_user_info(user_data)
    
    def _parse_user_info(self, data: Dict[str, Any]) -> OAuthUser:
        """Parse user info from provider response."""
        provider = self.config.provider
        
        if provider == OAuthProvider.AUTH0:
            return OAuthUser(
                user_id=data.get('sub', ''),
                email=data.get('email', ''),
                name=data.get('name'),
                picture=data.get('picture'),
                roles=data.get('https://ml-governance/roles', []),
                groups=data.get('https://ml-governance/groups', []),
                provider=provider,
                raw_claims=data
            )
        
        elif provider == OAuthProvider.OKTA:
            return OAuthUser(
                user_id=data.get('sub', ''),
                email=data.get('email', ''),
                name=data.get('name'),
                picture=data.get('picture'),
                roles=data.get('ml_governance_roles', []),
                groups=data.get('groups', []),
                provider=provider,
                raw_claims=data
            )
        
        elif provider == OAuthProvider.AZURE_AD:
            return OAuthUser(
                user_id=data.get('id', ''),
                email=data.get('mail') or data.get('userPrincipalName', ''),
                name=data.get('displayName'),
                roles=data.get('appRoles', []),
                groups=[],  # Groups require separate API call in Azure AD
                provider=provider,
                raw_claims=data
            )
        
        elif provider == OAuthProvider.GOOGLE:
            return OAuthUser(
                user_id=data.get('sub', ''),
                email=data.get('email', ''),
                name=data.get('name'),
                picture=data.get('picture'),
                roles=[],
                groups=[],
                provider=provider,
                raw_claims=data
            )
        
        else:
            # Generic OIDC
            return OAuthUser(
                user_id=data.get('sub', ''),
                email=data.get('email', ''),
                name=data.get('name') or data.get('preferred_username'),
                picture=data.get('picture'),
                roles=data.get('roles', []),
                groups=data.get('groups', []),
                provider=provider,
                raw_claims=data
            )
    
    async def refresh_tokens(self, refresh_token: str) -> Dict[str, Any]:
        """Refresh access token using refresh token."""
        refresh_params = {
            'grant_type': 'refresh_token',
            'refresh_token': refresh_token,
            'client_id': self.config.client_id,
            'client_secret': self.config.client_secret
        }
        
        headers = {
            'Content-Type': 'application/x-www-form-urlencoded',
            'Accept': 'application/json'
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                self.config.token_url,
                data=refresh_params,
                headers=headers
            )
            
            if response.status_code != 200:
                logger.error(f"Token refresh failed: {response.text}")
                raise HTTPException(
                    status_code=401,
                    detail="Token refresh failed"
                )
            
            return response.json()
    
    async def logout(self, logout_url: Optional[str] = None) -> str:
        """
        Get logout URL for provider.
        
        Args:
            logout_url: URL to redirect after logout
        
        Returns:
            Logout URL to redirect user to
        """
        if self.config.provider == OAuthProvider.AUTH0:
            params = {
                'client_id': self.config.client_id
            }
            if logout_url:
                params['returnTo'] = logout_url
            return f"https://{self.domain}/v2/logout?{urlencode(params)}"
        
        elif self.config.provider == OAuthProvider.OKTA:
            if logout_url:
                return f"https://{self.domain}/oauth2/v1/logout?id_token_hint=&post_logout_redirect_uri={logout_url}"
            return f"https://{self.domain}/oauth2/v1/logout"
        
        elif self.config.provider == OAuthProvider.AZURE_AD:
            if logout_url:
                return f"https://login.microsoftonline.com/{self.tenant_id}/oauth2/v2.0/logout?post_logout_redirect_uri={logout_url}"
            return f"https://login.microsoftonline.com/{self.tenant_id}/oauth2/v2.0/logout"
        
        return logout_url or "/"


# FastAPI Integration
security = HTTPBearer(auto_error=False)


def create_oauth_dependency(oauth_handler: OAuthHandler) -> Callable:
    """
    Create FastAPI dependency for OAuth authentication.
    
    Usage:
        oauth = OAuthHandler(config)
        get_current_user = create_oauth_dependency(oauth)
        
        @app.get("/protected")
        async def protected(user: OAuthUser = Depends(get_current_user)):
            return {"user": user.to_dict()}
    """
    async def get_current_user(
        request: Request,
        credentials: HTTPAuthorizationCredentials = Depends(security)
    ) -> OAuthUser:
        if not credentials:
            raise HTTPException(
                status_code=401,
                detail="Not authenticated",
                headers={"WWW-Authenticate": "Bearer"}
            )
        
        token = credentials.credentials
        
        # Validate token with provider
        try:
            # For now, use userinfo endpoint to validate
            # In production, validate JWT signature locally
            user = await oauth_handler._get_user_info(token)
            user.access_token = token
            return user
        except Exception as e:
            logger.error(f"Token validation failed: {e}")
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired token",
                headers={"WWW-Authenticate": "Bearer"}
            )
    
    return get_current_user


# Configuration helpers
def create_auth0_config(
    domain: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    audience: Optional[str] = None
) -> OAuthConfig:
    """Create Auth0 OAuth configuration."""
    return OAuthConfig(
        provider=OAuthProvider.AUTH0,
        client_id=client_id,
        client_secret=client_secret,
        authorization_url=f"https://{domain}/authorize",
        token_url=f"https://{domain}/oauth/token",
        userinfo_url=f"https://{domain}/userinfo",
        jwks_url=f"https://{domain}/.well-known/jwks.json",
        issuer=f"https://{domain}/",
        redirect_uri=redirect_uri,
        scopes=["openid", "profile", "email"]
    )


def create_okta_config(
    domain: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    auth_server_id: Optional[str] = "default"
) -> OAuthConfig:
    """Create Okta OAuth configuration."""
    return OAuthConfig(
        provider=OAuthProvider.OKTA,
        client_id=client_id,
        client_secret=client_secret,
        authorization_url=f"https://{domain}/oauth2/{auth_server_id}/v1/authorize",
        token_url=f"https://{domain}/oauth2/{auth_server_id}/v1/token",
        userinfo_url=f"https://{domain}/oauth2/{auth_server_id}/v1/userinfo",
        jwks_url=f"https://{domain}/oauth2/{auth_server_id}/v1/keys",
        issuer=f"https://{domain}/oauth2/{auth_server_id}",
        redirect_uri=redirect_uri,
        scopes=["openid", "profile", "email", "groups"]
    )


def create_azure_ad_config(
    tenant_id: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str
) -> OAuthConfig:
    """Create Azure AD OAuth configuration."""
    return OAuthConfig(
        provider=OAuthProvider.AZURE_AD,
        client_id=client_id,
        client_secret=client_secret,
        authorization_url=f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/authorize",
        token_url=f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token",
        userinfo_url="https://graph.microsoft.com/v1.0/me",
        jwks_url=f"https://login.microsoftonline.com/{tenant_id}/discovery/v2.0/keys",
        issuer=f"https://login.microsoftonline.com/{tenant_id}/v2.0",
        redirect_uri=redirect_uri,
        scopes=["openid", "profile", "email", "https://graph.microsoft.com/.default"]
    )


def create_oauth_handler_from_env() -> OAuthHandler:
    """
    Create OAuth handler from environment variables.
    
    Required env vars:
        OAUTH_PROVIDER: auth0, okta, azure_ad, google, or generic_oidc
        OAUTH_CLIENT_ID: Client ID
        OAUTH_CLIENT_SECRET: Client secret
        OAUTH_REDIRECT_URI: Callback URL
    
    Provider-specific:
        OAUTH_DOMAIN: Domain for Auth0/Okta
        OAUTH_TENANT_ID: Tenant ID for Azure AD
    """
    provider_str = os.environ.get('OAUTH_PROVIDER', 'generic_oidc')
    provider = OAuthProvider(provider_str)
    
    client_id = os.environ.get('OAUTH_CLIENT_ID', '')
    client_secret = os.environ.get('OAUTH_CLIENT_SECRET', '')
    redirect_uri = os.environ.get('OAUTH_REDIRECT_URI', 'http://localhost:8000/auth/callback')
    domain = os.environ.get('OAUTH_DOMAIN')
    tenant_id = os.environ.get('OAUTH_TENANT_ID')
    
    if provider == OAuthProvider.AUTH0:
        config = create_auth0_config(
            domain=domain or '',
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri
        )
    elif provider == OAuthProvider.OKTA:
        config = create_okta_config(
            domain=domain or '',
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri
        )
    elif provider == OAuthProvider.AZURE_AD:
        config = create_azure_ad_config(
            tenant_id=tenant_id or '',
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri
        )
    else:
        # Generic OIDC
        config = OAuthConfig(
            provider=provider,
            client_id=client_id,
            client_secret=client_secret,
            authorization_url=os.environ.get('OAUTH_AUTHORIZATION_URL', ''),
            token_url=os.environ.get('OAUTH_TOKEN_URL', ''),
            userinfo_url=os.environ.get('OAUTH_USERINFO_URL', ''),
            redirect_uri=redirect_uri
        )
    
    return OAuthHandler(config, domain=domain, tenant_id=tenant_id)