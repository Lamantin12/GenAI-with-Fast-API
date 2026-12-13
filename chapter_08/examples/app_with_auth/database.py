# Chapter 7's examples 7-3 and 7-4: engine, session factory, session dependency.
# 7-3's init_db (drop_all + create_all on every start) is left out: Alembic owns the schema.
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends
from settings import settings
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

engine = create_async_engine(str(settings.pg_dsn), echo=True)

# expire_on_commit=False: login commits the token row and then reads the user it loaded before;
# with expiry on, that read would be a lazy load outside the async context and raise.
async_session = async_sessionmaker(
    bind=engine, class_=AsyncSession, autocommit=False, autoflush=False, expire_on_commit=False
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
