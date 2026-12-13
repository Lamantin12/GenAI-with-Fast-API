# The resource router of 8-12, holding chapter 7's streamed generation (7-15). main.py protects
# the whole router with one dependency, so a route added here is protected by default.
from collections.abc import AsyncGenerator, AsyncIterator

from database import async_session
from entities import Message
from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import StreamingResponse
from repositories.messages import MessageRepository
from routers.conversations import GetConversationDep
from stream import chat_client

router = APIRouter(prefix="/generate", tags=["Generate"])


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


# GetConversationDep only resolves conversations the caller owns (or any, for an ADMIN)
@router.get("/text/stream")
async def stream_llm_controller(
    prompt: str, background_task: BackgroundTasks, conversation: GetConversationDep
) -> StreamingResponse:
    return StreamingResponse(
        stream_and_capture(
            chat_client.chat_stream(prompt), prompt, conversation.id, background_task
        )
    )
