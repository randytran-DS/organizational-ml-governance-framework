"""
Database Session Management
===========================

Manages database connections and sessions for the ML Governance Framework.
Supports PostgreSQL, SQLite, and other SQLAlchemy-compatible databases.

Author: Randy Tran
"""

import logging
import os
from contextlib import contextmanager
from typing import Generator, Optional, Dict, Any
from sqlalchemy import create_engine, event, pool
from sqlalchemy.orm import sessionmaker, Session, scoped_session
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.exc import SQLAlchemyError

from .models import Base

logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Database connection and session manager.
    
    Supports multiple database backends:
    - SQLite (default for development)
    - PostgreSQL (recommended for production)
    - MySQL, Oracle, etc. (via SQLAlchemy)
    
    Usage:
        # Initialize
        db = DatabaseManager(database_url='postgresql://user:pass@localhost/ml_governance')
        
        # Get session
        with db.get_session() as session:
            # Use session
            pass
        
        # Or use context manager
        session = db.create_session()
        try:
            # Use session
            session.commit()
        finally:
            session.close()
    """
    
    def __init__(
        self,
        database_url: Optional[str] = None,
        echo: bool = False,
        pool_size: int = 5,
        max_overflow: int = 10,
        pool_timeout: int = 30,
        pool_recycle: int = 3600,
        create_tables: bool = True
    ):
        """
        Initialize database manager.
        
        Args:
            database_url: SQLAlchemy database URL. If not provided, uses
                         DATABASE_URL env var or falls back to SQLite.
            echo: Echo SQL statements to logger
            pool_size: Connection pool size (for PostgreSQL, etc.)
            max_overflow: Max connections beyond pool_size
            pool_timeout: Seconds to wait for connection from pool
            pool_recycle: Recycle connections after N seconds
            create_tables: Create tables on initialization
        """
        self.database_url = database_url or os.environ.get(
            'DATABASE_URL',
            'sqlite:///./data/ml_governance.db'
        )
        
        self.echo = echo
        self.pool_size = pool_size
        self.max_overflow = max_overflow
        self.pool_timeout = pool_timeout
        self.pool_recycle = pool_recycle
        
        self._engine = None
        self._session_factory = None
        self._scoped_session = None
        
        self._initialize_engine()
        
        if create_tables:
            self.create_tables()
        
        logger.info(f"DatabaseManager initialized with URL: {self._mask_password(self.database_url)}")
    
    def _mask_password(self, url: str) -> str:
        """Mask password in database URL for logging."""
        if '@' in url and ':' in url:
            # URL format: dialect://user:password@host/db
            parts = url.split('://')
            if len(parts) == 2:
                credentials_host = parts[1].split('@')
                if len(credentials_host) == 2:
                    user_pass = credentials_host[0].split(':')
                    if len(user_pass) == 2:
                        return f"{parts[0]}://{user_pass[0]}:****@{credentials_host[1]}"
        return url
    
    def _initialize_engine(self):
        """Initialize SQLAlchemy engine with appropriate settings."""
        engine_kwargs = {
            'echo': self.echo,
            'pool_pre_ping': True,  # Enable connection health checks
        }
        
        # SQLite-specific settings
        if self.database_url.startswith('sqlite'):
            engine_kwargs['connect_args'] = {'check_same_thread': False}
            engine_kwargs['poolclass'] = pool.StaticPool
        else:
            # PostgreSQL and other databases
            engine_kwargs['pool_size'] = self.pool_size
            engine_kwargs['max_overflow'] = self.max_overflow
            engine_kwargs['pool_timeout'] = self.pool_timeout
            engine_kwargs['pool_recycle'] = self.pool_recycle
        
        self._engine = create_engine(self.database_url, **engine_kwargs)
        
        # Add event listeners for connection management
        @event.listens_for(self._engine, "connect")
        def receive_connect(dbapi_connection, connection_record):
            logger.debug("Database connection established")
        
        @event.listens_for(self._engine, "checkout")
        def receive_checkout(dbapi_connection, connection_record, connection_proxy):
            logger.debug("Connection checked out from pool")
        
        # Create session factory
        self._session_factory = sessionmaker(
            bind=self._engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False
        )
        
        # Create scoped session for thread safety
        self._scoped_session = scoped_session(self._session_factory)
    
    def create_tables(self):
        """Create all database tables."""
        try:
            Base.metadata.create_all(self._engine)
            logger.info("Database tables created successfully")
        except SQLAlchemyError as e:
            logger.error(f"Failed to create tables: {e}")
            raise
    
    def drop_tables(self):
        """Drop all database tables. Use with caution!"""
        try:
            Base.metadata.drop_all(self._engine)
            logger.warning("All database tables dropped")
        except SQLAlchemyError as e:
            logger.error(f"Failed to drop tables: {e}")
            raise
    
    def create_session(self) -> Session:
        """Create a new database session."""
        return self._session_factory()
    
    @contextmanager
    def get_session(self) -> Generator[Session, None, None]:
        """
        Context manager for database sessions.
        
        Automatically handles commit/rollback and session cleanup.
        
        Usage:
            with db.get_session() as session:
                session.add(model)
                # Auto-commits on successful exit
        """
        session = self.create_session()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Session rolled back due to error: {e}")
            raise
        finally:
            session.close()
    
    def get_scoped_session(self) -> Session:
        """Get thread-local scoped session."""
        return self._scoped_session()
    
    def remove_scoped_session(self):
        """Remove the current scoped session."""
        self._scoped_session.remove()
    
    @property
    def engine(self):
        """Get the SQLAlchemy engine."""
        return self._engine
    
    def dispose(self):
        """Dispose of the engine and all connections."""
        if self._engine:
            self._engine.dispose()
            logger.info("Database engine disposed")
    
    def health_check(self) -> Dict[str, Any]:
        """Check database connectivity."""
        try:
            with self.get_session() as session:
                session.execute('SELECT 1')
            return {
                'status': 'healthy',
                'database': self._mask_password(self.database_url),
                'pool_size': self.pool_size
            }
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'database': self._mask_password(self.database_url)
            }


# Global database manager instance
_db_manager: Optional[DatabaseManager] = None


def init_database(
    database_url: Optional[str] = None,
    **kwargs
) -> DatabaseManager:
    """
    Initialize the global database manager.
    
    Args:
        database_url: Database connection URL
        **kwargs: Additional arguments for DatabaseManager
    
    Returns:
        DatabaseManager instance
    """
    global _db_manager
    _db_manager = DatabaseManager(database_url=database_url, **kwargs)
    return _db_manager


def get_db_manager() -> DatabaseManager:
    """
    Get the global database manager.
    
    Raises:
        RuntimeError: If database not initialized
    """
    if _db_manager is None:
        raise RuntimeError(
            "Database not initialized. Call init_database() first."
        )
    return _db_manager


def get_db_session() -> Generator[Session, None, None]:
    """
    FastAPI dependency for database sessions.
    
    Usage:
        @app.get("/models")
        def get_models(db: Session = Depends(get_db_session)):
            return db.query(ModelRecord).all()
    """
    db = get_db_manager()
    with db.get_session() as session:
        yield session


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """
    Context manager for database sessions using global manager.
    
    Usage:
        with session_scope() as session:
            session.add(model)
    """
    db = get_db_manager()
    with db.get_session() as session:
        yield session


# Database URL builders for common databases
def build_postgresql_url(
    host: str,
    port: int,
    database: str,
    user: str,
    password: str,
    driver: str = 'psycopg2'
) -> str:
    """Build PostgreSQL connection URL."""
    return f'postgresql+{driver}://{user}:{password}@{host}:{port}/{database}'


def build_sqlite_url(path: str) -> str:
    """Build SQLite connection URL."""
    # Ensure directory exists
    import os
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    return f'sqlite:///{path}'


def build_mysql_url(
    host: str,
    port: int,
    database: str,
    user: str,
    password: str,
    driver: str = 'pymysql'
) -> str:
    """Build MySQL connection URL."""
    return f'mysql+{driver}://{user}:{password}@{host}:{port}/{database}'