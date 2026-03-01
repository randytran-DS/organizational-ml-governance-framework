"""
Alembic Environment Configuration

Configures Alembic for database migrations with SQLAlchemy.
"""

import sys
from logging.config import fileConfig
from pathlib import Path

from sqlalchemy import engine_from_config
from sqlalchemy import pool
from alembic import context
import os

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import models to ensure they are registered
from database.models import Base
from config import load_config

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# add your model's MetaData object here
# for 'autogenerate' support
target_metadata = Base.metadata


def get_url():
    """
    Get database URL from environment or config.
    
    Priority:
    1. DATABASE_URL environment variable
    2. Config file database settings
    3. Default SQLite database
    """
    # Check environment variable first
    database_url = os.environ.get('DATABASE_URL')
    if database_url:
        return database_url
    
    # Try to load from config file
    try:
        cfg = load_config()
        db_config = cfg.get('database', {})
        
        if db_config.get('url'):
            return db_config['url']
        
        # Build URL from components
        db_type = db_config.get('type', 'sqlite')
        
        if db_type == 'postgresql':
            host = db_config.get('host', 'localhost')
            port = db_config.get('port', 5432)
            name = db_config.get('name', 'ml_governance')
            user = db_config.get('user', 'postgres')
            password = db_config.get('password', '')
            
            return f"postgresql://{user}:{password}@{host}:{port}/{name}"
        
        elif db_type == 'mysql':
            host = db_config.get('host', 'localhost')
            port = db_config.get('port', 3306)
            name = db_config.get('name', 'ml_governance')
            user = db_config.get('user', 'root')
            password = db_config.get('password', '')
            
            return f"mysql+pymysql://{user}:{password}@{host}:{port}/{name}"
        
        else:
            # Default to SQLite
            db_path = db_config.get('path', 'data/ml_governance.db')
            return f"sqlite:///{db_path}"
            
    except Exception:
        # Fallback to default SQLite
        return "sqlite:///data/ml_governance.db"


def run_migrations_offline() -> None:
    """
    Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.
    """
    url = get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,  # Required for SQLite
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """
    Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.
    """
    configuration = config.get_section(config.config_ini_section)
    configuration["sqlalchemy.url"] = get_url()
    
    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection, 
            target_metadata=target_metadata,
            render_as_batch=True,  # Required for SQLite
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()