# Chapter 7 as one app: conversations CRUD over Postgres (7-2 … 7-10), streamed replies saved as
# messages (7-15), titles from the first prompt (7-16).
# Run from this folder:
#   sh postgres.sh                                                    7-1
#   uv run alembic init alembic                                       7-11, layout in 7-12
#   then in alembic/env.py                                            7-13
#       from entities import Base
#       from settings import AppSettings
#       config.set_main_option("sqlalchemy.url", str(AppSettings().pg_dsn))
#       target_metadata = Base.metadata
#   uv run alembic revision --autogenerate -m "Initial Migration"     writes what 7-14 shows
#   uv run alembic upgrade head
#   uv run fastapi dev main.py
#   uv run pytest test_app.py                                         SQLite, model stubbed
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager

from database import async_session, engine
from entities import Message
from fastapi import BackgroundTasks, FastAPI
from fastapi.responses import StreamingResponse
from repositories.messages import MessageRepository
from routers.conversations import GetConversationDep, router as conversations_router
from stream import chat_client


# 7-3, without init_db
@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    yield
    await engine.dispose()


app = FastAPI(lifespan=lifespan)

app.include_router(conversations_router)  # 7-9


# 7-15
async def store_message(prompt_content: str, response_content: str, conversation_id: int) -> None:
    message = Message(
        conversation_id=conversation_id,
        prompt_content=prompt_content,
        response_content=response_content,
    )
    # its own session: the request's one may already be closed when a background task runs
    async with async_session() as session:
        await MessageRepository(session).create(message)


# The book tees the stream and joins one copy at add_task time. itertools.tee does not take async
# iterators, and the join would drain the stream before the response started. So: collect the
# chunks while yielding them, and queue the write once the stream is finished.
async def stream_and_capture(
    source: AsyncIterator[str], prompt: str, conversation_id: int, background_task: BackgroundTasks
) -> AsyncGenerator[str]:
    chunks: list[str] = []
    async for chunk in source:
        chunks.append(chunk)
        yield chunk
    background_task.add_task(store_message, prompt, "".join(chunks), conversation_id)


@app.get("/text/generate/stream")
async def stream_llm_controller(
    prompt: str, background_task: BackgroundTasks, conversation: GetConversationDep
) -> StreamingResponse:
    return StreamingResponse(
        stream_and_capture(
            chat_client.chat_stream(prompt), prompt, conversation.id, background_task
        )
    )
