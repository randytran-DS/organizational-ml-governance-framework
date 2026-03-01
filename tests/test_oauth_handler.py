"""
Unit Tests for OAuth Handler
=============================

Tests for OAuth2/OIDC authentication functionality.

Author: Randy Tran
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, AsyncMock
import asyncio
import time

from auth.oauth_handler import (
    OAuthHandler, OAuthConfig, OAuthUser, OAuthProvider,
    create_auth0_config, create_okta_config, create_azure_ad_config,
    create_oauth_dependency
)
from fastapi import HTTPException


# Test fixtures
@pytest.fixture
def auth0_config():
    """Create Auth0 OAuth configuration for testing."""
    return OAuthConfig(
        provider=OAuthProvider.AUTH0,
        client_id='test_client_id',
        client_secret='test_client_secret',
        authorization_url='https://test.auth0.com/authorize',
        token_url='https://test.auth0.com/oauth/token',
        userinfo_url='https://test.auth0.com/userinfo',
        jwks_url='https://test.auth0.com/.well-known/jwks.json',
        issuer='https://test.auth0.com/',
        redirect_uri='http://localhost:8000/auth/callback',
        scopes=['openid', 'profile', 'email']
    )


@pytest.fixture
def okta_config():
    """Create Okta OAuth configuration for testing."""
    return OAuthConfig(
        provider=OAuthProvider.OKTA,
        client_id='test_client_id',
        client_secret='test_client_secret',
        authorization_url='https://test.okta.com/oauth2/v1/authorize',
        token_url='https://test.okta.com/oauth2/v1/token',
        userinfo_url='https://test.okta.com/oauth2/v1/userinfo',
        jwks_url='https://test.okta.com/oauth2/v1/keys',
        issuer='https://test.okta.com',
        redirect_uri='http://localhost:8000/auth/callback'
    )


@pytest.fixture
def azure_ad_config():
    """Create Azure AD OAuth configuration for testing."""
    return OAuthConfig(
        provider=OAuthProvider.AZURE_AD,
        client_id='test_client_id',
        client_secret='test_client_secret',
        authorization_url='https://login.microsoftonline.com/test-tenant/oauth2/v2.0/authorize',
        token_url='https://login.microsoftonline.com/test-tenant/oauth2/v2.0/token',
        userinfo_url='https://graph.microsoft.com/v1.0/me',
        jwks_url='https://login.microsoftonline.com/test-tenant/discovery/v2.0/keys',
        issuer='https://login.microsoftonline.com/test-tenant/v2.0',
        redirect_uri='http://localhost:8000/auth/callback'
    )


@pytest.fixture
def generic_oidc_config():
    """Create generic OIDC configuration for testing."""
    return OAuthConfig(
        provider=OAuthProvider.GENERIC_OIDC,
        client_id='test_client_id',
        client_secret='test_client_secret',
        authorization_url='https://oidc.example.com/authorize',
        token_url='https://oidc.example.com/token',
        userinfo_url='https://oidc.example.com/userinfo',
        redirect_uri='http://localhost:8000/auth/callback'
    )


@pytest.fixture
def auth0_handler(auth0_config):
    """Create OAuth handler with Auth0 config."""
    return OAuthHandler(auth0_config, domain='test.auth0.com')


class TestOAuthConfig:
    """Tests for OAuthConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating OAuth configuration."""
        config = OAuthConfig(
            provider=OAuthProvider.AUTH0,
            client_id='client_id',
            client_secret='client_secret',
            authorization_url='https://example.com/auth',
            token_url='https://example.com/token',
            userinfo_url='https://example.com/userinfo'
        )
        
        assert config.provider == OAuthProvider.AUTH0
        assert config.access_token_lifetime == 3600
        assert config.refresh_token_lifetime == 86400 * 7
        assert 'openid' in config.scopes
    
    def test_config_with_custom_scopes(self):
        """Test config with custom scopes."""
        config = OAuthConfig(
            provider=OAuthProvider.AUTH0,
            client_id='client_id',
            client_secret='client_secret',
            authorization_url='https://example.com/auth',
            token_url='https://example.com/token',
            userinfo_url='https://example.com/userinfo',
            scopes=['openid', 'custom_scope']
        )
        
        assert 'custom_scope' in config.scopes


class TestOAuthUser:
    """Tests for OAuthUser dataclass."""
    
    def test_user_creation(self):
        """Test creating OAuth user."""
        user = OAuthUser(
            user_id='user123',
            email='test@example.com',
            name='Test User',
            provider=OAuthProvider.AUTH0
        )
        
        assert user.user_id == 'user123'
        assert user.email == 'test@example.com'
        assert user.roles == []
        assert user.groups == []
    
    def test_user_to_dict(self):
        """Test user serialization to dict."""
        user = OAuthUser(
            user_id='user123',
            email='test@example.com',
            name='Test User',
            picture='https://example.com/pic.jpg',
            roles=['admin', 'developer'],
            groups=['team-a'],
            provider=OAuthProvider.AUTH0,
            token_expires_at=int(time.time()) + 3600
        )
        
        result = user.to_dict()
        
        assert result['user_id'] == 'user123'
        assert result['email'] == 'test@example.com'
        assert result['name'] == 'Test User'
        assert result['roles'] == ['admin', 'developer']
        assert result['provider'] == 'auth0'


class TestOAuthHandler:
    """Tests for OAuthHandler class."""
    
    def test_handler_initialization(self, auth0_config):
        """Test handler initialization."""
        handler = OAuthHandler(auth0_config, domain='test.auth0.com')
        
        assert handler.config == auth0_config
        assert handler.domain == 'test.auth0.com'
    
    def test_get_authorization_url(self, auth0_handler):
        """Test generating authorization URL."""
        url, state = auth0_handler.get_authorization_url()
        
        assert 'https://test.auth0.com/authorize' in url
        assert 'client_id=test_client_id' in url
        assert 'redirect_uri=' in url
        assert 'response_type=code' in url
        assert f'state={state}' in url
        assert state in auth0_handler._state_store
    
    def test_get_authorization_url_with_custom_params(self, auth0_handler):
        """Test authorization URL with custom parameters."""
        url, state = auth0_handler.get_authorization_url(
            redirect_uri='https://custom.callback',
            scopes=['openid', 'email'],
            prompt='login'
        )
        
        assert 'redirect_uri=https' in url
        assert 'scope=openid+email' in url
        assert 'prompt=login' in url
    
    def test_state_storage(self, auth0_handler):
        """Test that state is stored for validation."""
        url, state = auth0_handler.get_authorization_url()
        
        assert state in auth0_handler._state_store
        stored = auth0_handler._state_store[state]
        assert 'created_at' in stored
        assert 'redirect_uri' in stored
    
    def test_parse_user_info_auth0(self, auth0_handler):
        """Test parsing Auth0 user info."""
        data = {
            'sub': 'auth0|123',
            'email': 'test@example.com',
            'name': 'Test User',
            'picture': 'https://example.com/pic.jpg',
            'https://ml-governance/roles': ['admin'],
            'https://ml-governance/groups': ['team-a']
        }
        
        user = auth0_handler._parse_user_info(data)
        
        assert user.user_id == 'auth0|123'
        assert user.email == 'test@example.com'
        assert user.name == 'Test User'
        assert user.roles == ['admin']
        assert user.groups == ['team-a']
        assert user.provider == OAuthProvider.AUTH0
    
    def test_parse_user_info_okta(self, okta_config):
        """Test parsing Okta user info."""
        handler = OAuthHandler(okta_config, domain='test.okta.com')
        
        data = {
            'sub': 'okta|123',
            'email': 'okta@example.com',
            'name': 'Okta User',
            'ml_governance_roles': ['developer'],
            'groups': ['team-b']
        }
        
        user = handler._parse_user_info(data)
        
        assert user.user_id == 'okta|123'
        assert user.email == 'okta@example.com'
        assert user.roles == ['developer']
        assert user.groups == ['team-b']
        assert user.provider == OAuthProvider.OKTA
    
    def test_parse_user_info_azure_ad(self, azure_ad_config):
        """Test parsing Azure AD user info."""
        handler = OAuthHandler(azure_ad_config, tenant_id='test-tenant')
        
        data = {
            'id': 'azure|123',
            'mail': 'azure@example.com',
            'displayName': 'Azure User',
            'appRoles': ['reader']
        }
        
        user = handler._parse_user_info(data)
        
        assert user.user_id == 'azure|123'
        assert user.email == 'azure@example.com'
        assert user.name == 'Azure User'
        assert user.provider == OAuthProvider.AZURE_AD
    
    def test_parse_user_info_google(self):
        """Test parsing Google user info."""
        config = OAuthConfig(
            provider=OAuthProvider.GOOGLE,
            client_id='test',
            client_secret='test',
            authorization_url='https://accounts.google.com/o/oauth2/v2/auth',
            token_url='https://oauth2.googleapis.com/token',
            userinfo_url='https://www.googleapis.com/oauth2/v3/userinfo'
        )
        handler = OAuthHandler(config)
        
        data = {
            'sub': 'google|123',
            'email': 'google@example.com',
            'name': 'Google User',
            'picture': 'https://google.com/pic.jpg'
        }
        
        user = handler._parse_user_info(data)
        
        assert user.user_id == 'google|123'
        assert user.email == 'google@example.com'
        assert user.provider == OAuthProvider.GOOGLE
    
    def test_parse_user_info_generic_oidc(self, generic_oidc_config):
        """Test parsing generic OIDC user info."""
        handler = OAuthHandler(generic_oidc_config)
        
        data = {
            'sub': 'oidc|123',
            'email': 'oidc@example.com',
            'preferred_username': 'oidcuser',
            'roles': ['user'],
            'groups': ['users']
        }
        
        user = handler._parse_user_info(data)
        
        assert user.user_id == 'oidc|123'
        assert user.email == 'oidc@example.com'
        assert user.name == 'oidcuser'
        assert user.roles == ['user']
        assert user.groups == ['users']
    
    @pytest.mark.asyncio
    async def test_handle_callback_invalid_state(self, auth0_handler):
        """Test callback with invalid state raises error."""
        with pytest.raises(HTTPException) as exc:
            await auth0_handler.handle_callback('code', 'invalid_state')
        
        assert exc.value.status_code == 400
        assert 'Invalid state' in exc.value.detail
    
    @pytest.mark.asyncio
    async def test_handle_callback_expired_state(self, auth0_handler):
        """Test callback with expired state raises error."""
        # Create state with old timestamp
        state = 'test_state'
        auth0_handler._state_store[state] = {
            'created_at': time.time() - 400,  # Expired (> 5 min)
            'redirect_uri': 'http://localhost:8000/auth/callback'
        }
        
        with pytest.raises(HTTPException) as exc:
            await auth0_handler.handle_callback('code', state)
        
        assert exc.value.status_code == 400
        assert 'expired' in exc.value.detail.lower()
    
    @pytest.mark.asyncio
    async def test_get_logout_url_auth0(self, auth0_handler):
        """Test getting logout URL for Auth0."""
        url = await auth0_handler.logout('http://localhost:8000')
        
        assert 'test.auth0.com/v2/logout' in url
        assert 'client_id=' in url
        assert 'returnTo=' in url
    
    @pytest.mark.asyncio
    async def test_get_logout_url_okta(self, okta_config):
        """Test getting logout URL for Okta."""
        handler = OAuthHandler(okta_config, domain='test.okta.com')
        url = await handler.logout('http://localhost:8000')
        
        assert 'test.okta.com/oauth2/v1/logout' in url
    
    @pytest.mark.asyncio
    async def test_get_logout_url_azure_ad(self, azure_ad_config):
        """Test getting logout URL for Azure AD."""
        handler = OAuthHandler(azure_ad_config, tenant_id='test-tenant')
        url = await handler.logout('http://localhost:8000')
        
        assert 'login.microsoftonline.com' in url
        assert 'logout' in url


class TestOAuthHelperFunctions:
    """Tests for OAuth helper functions."""
    
    def test_create_auth0_config(self):
        """Test creating Auth0 configuration helper."""
        config = create_auth0_config(
            domain='test.auth0.com',
            client_id='client_id',
            client_secret='client_secret',
            redirect_uri='http://localhost:8000/callback'
        )
        
        assert config.provider == OAuthProvider.AUTH0
        assert 'test.auth0.com' in config.authorization_url
        assert 'test.auth0.com' in config.token_url
        assert 'test.auth0.com' in config.userinfo_url
    
    def test_create_okta_config(self):
        """Test creating Okta configuration helper."""
        config = create_okta_config(
            domain='test.okta.com',
            client_id='client_id',
            client_secret='client_secret',
            redirect_uri='http://localhost:8000/callback',
            auth_server_id='custom'
        )
        
        assert config.provider == OAuthProvider.OKTA
        assert 'custom' in config.authorization_url
        assert 'custom' in config.token_url
    
    def test_create_azure_ad_config(self):
        """Test creating Azure AD configuration helper."""
        config = create_azure_ad_config(
            tenant_id='test-tenant-id',
            client_id='client_id',
            client_secret='client_secret',
            redirect_uri='http://localhost:8000/callback'
        )
        
        assert config.provider == OAuthProvider.AZURE_AD
        assert 'test-tenant-id' in config.authorization_url
        assert 'test-tenant-id' in config.token_url
    
    @patch.dict('os.environ', {
        'OAUTH_PROVIDER': 'auth0',
        'OAUTH_CLIENT_ID': 'env_client_id',
        'OAUTH_CLIENT_SECRET': 'env_client_secret',
        'OAUTH_REDIRECT_URI': 'http://localhost:8000/callback',
        'OAUTH_DOMAIN': 'env.auth0.com'
    })
    def test_create_oauth_handler_from_env(self):
        """Test creating OAuth handler from environment variables."""
        from auth.oauth_handler import create_oauth_handler_from_env
        
        handler = create_oauth_handler_from_env()
        
        assert handler.config.provider == OAuthProvider.AUTH0
        assert handler.config.client_id == 'env_client_id'
        assert handler.domain == 'env.auth0.com'


class TestOAuthDependency:
    """Tests for FastAPI OAuth dependency."""
    
    @pytest.mark.asyncio
    async def test_create_oauth_dependency_no_credentials(self, auth0_handler):
        """Test dependency with no credentials raises error."""
        from fastapi import Request
        
        get_current_user = create_oauth_dependency(auth0_handler)
        
        # Mock request without credentials
        request = Mock(spec=Request)
        
        with pytest.raises(HTTPException) as exc:
            await get_current_user(request, None)
        
        assert exc.value.status_code == 401
    
    @pytest.mark.asyncio
    async def test_create_oauth_dependency_invalid_token(self, auth0_handler):
        """Test dependency with invalid token raises error."""
        from fastapi import Request
        from fastapi.security import HTTPAuthorizationCredentials
        
        get_current_user = create_oauth_dependency(auth0_handler)
        
        request = Mock(spec=Request)
        credentials = HTTPAuthorizationCredentials(
            scheme='Bearer',
            credentials='invalid_token'
        )
        
        with patch.object(auth0_handler, '_get_user_info', side_effect=Exception('Invalid token')):
            with pytest.raises(HTTPException) as exc:
                await get_current_user(request, credentials)
            
            assert exc.value.status_code == 401


class TestProviderURLConfiguration:
    """Tests for automatic provider URL configuration."""
    
    def test_auth0_url_auto_configuration(self):
        """Test Auth0 URLs are auto-configured."""
        config = OAuthConfig(
            provider=OAuthProvider.AUTH0,
            client_id='test',
            client_secret='test',
            authorization_url='',  # Empty, should be auto-filled
            token_url='',
            userinfo_url=''
        )
        
        handler = OAuthHandler(config, domain='auto.auth0.com')
        
        assert 'auto.auth0.com/authorize' in handler.config.authorization_url
        assert 'auto.auth0.com/oauth/token' in handler.config.token_url
        assert 'auto.auth0.com/userinfo' in handler.config.userinfo_url
    
    def test_okta_url_auto_configuration(self):
        """Test Okta URLs are auto-configured."""
        config = OAuthConfig(
            provider=OAuthProvider.OKTA,
            client_id='test',
            client_secret='test',
            authorization_url='',
            token_url='',
            userinfo_url=''
        )
        
        handler = OAuthHandler(config, domain='auto.okta.com')
        
        assert 'auto.okta.com/oauth2/v1/authorize' in handler.config.authorization_url
        assert 'auto.okta.com/oauth2/v1/token' in handler.config.token_url
    
    def test_azure_ad_url_auto_configuration(self):
        """Test Azure AD URLs are auto-configured."""
        config = OAuthConfig(
            provider=OAuthProvider.AZURE_AD,
            client_id='test',
            client_secret='test',
            authorization_url='',
            token_url='',
            userinfo_url=''
        )
        
        handler = OAuthHandler(config, tenant_id='auto-tenant')
        
        assert 'auto-tenant' in handler.config.authorization_url
        assert 'auto-tenant' in handler.config.token_url


# Run tests
if __name__ == '__main__':
    pytest.main([__file__, '-v'])