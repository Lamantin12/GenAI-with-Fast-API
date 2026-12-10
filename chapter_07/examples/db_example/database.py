# Examples 7-3 and 7-4: engine, session factory, session dependency.
# 7-3's init_db (drop_all + create_all on every start) is left out: Alembic owns the schema.
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends
from settings import AppSettings
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

engine = create_async_engine(str(AppSettings().pg_dsn), echo=True)

async_session = async_sessionmaker(
    bind=engine, class_=AsyncSession, autocommit=False, autoflush=False
)


async def get_db_session() -> AsyncGenerator[AsyncSession]:
    async with async_session() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


DBSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
