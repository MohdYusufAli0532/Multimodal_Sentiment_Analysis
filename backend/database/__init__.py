"""
Database package — async SQLAlchemy engine + session factory for SQLite.
"""
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase
import os

DATABASE_URL = "sqlite+aiosqlite:///" + os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "sentiment.db"
)

engine = create_async_engine(DATABASE_URL, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def init_db():
    """Create all tables on startup and migrate schema if needed."""
    from database.models import Analysis, ModalityResult  # noqa: F401
    from sqlalchemy import text as sa_text
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # Migrate existing databases: add new columns if missing
        migrations = [
            "ALTER TABLE analyses ADD COLUMN full_input_text TEXT",
            "ALTER TABLE analyses ADD COLUMN input_file_path VARCHAR(500)",
            "ALTER TABLE analyses ADD COLUMN user_corrected_label VARCHAR(50)",
        ]
        for sql in migrations:
            try:
                await conn.execute(sa_text(sql))
            except Exception:
                pass  # column already exists


async def close_db():
    """Dispose engine on shutdown."""
    await engine.dispose()


async def get_db() -> AsyncSession:
    """Dependency that yields a DB session."""
    async with async_session() as session:
        yield session
