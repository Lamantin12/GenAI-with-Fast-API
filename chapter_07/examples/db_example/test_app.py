# The whole app on a throwaway SQLite file with the model stubbed: no Postgres, no API call.
#   uv run pytest test_app.py
# ruff: noqa: S101
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace

import database
import httpx
import main
import pytest
from entities import Base
from services.conversations import ConversationService
from sqlalchemy.ext.asyncio import create_async_engine
from stream import chat_client


async def fake_chat_stream(prompt: str) -> AsyncGenerator[str]:
    for token in ("Hello", " ", "world"):
        yield token


async def fake_completion(**_: object) -> SimpleNamespace:
    message = SimpleNamespace(content="A generated title")
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
async def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[httpx.AsyncClient]:
    # both ways into the real model are replaced, so no test can reach it
    monkeypatch.setattr(chat_client, "chat_stream", fake_chat_stream)
    completions = SimpleNamespace(create=fake_completion)
    monkeypatch.setattr(
        chat_client, "aclient", SimpleNamespace(chat=SimpleNamespace(completions=completions))
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    database.async_session.configure(bind=engine)

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http
    await engine.dispose()


async def test_conversation_crud(client: httpx.AsyncClient) -> None:
    created = await client.post("/conversations", json={"title": "first", "model_type": "gpt"})
    assert created.status_code == 201
    uid = created.json()["id"]

    assert [c["id"] for c in (await client.get("/conversations")).json()] == [uid]
    assert (await client.get(f"/conversations/{uid}")).json()["title"] == "first"

    updated = await client.put(
        f"/conversations/{uid}", json={"title": "renamed", "model_type": "gpt"}
    )
    assert updated.status_code == 202
    assert updated.json()["title"] == "renamed"
    assert updated.json()["updated_at"] >= created.json()["updated_at"]

    assert (await client.delete(f"/conversations/{uid}")).status_code == 204
    assert (await client.get(f"/conversations/{uid}")).status_code == 404
    assert (await client.get("/conversations")).json() == []


async def test_timestamps_are_per_row(client: httpx.AsyncClient) -> None:
    body = {"title": "t", "model_type": "gpt"}
    first = (await client.post("/conversations", json=body)).json()
    second = (await client.post("/conversations", json=body)).json()
    assert first["created_at"] < second["created_at"]


async def test_stream_is_stored_as_message(client: httpx.AsyncClient) -> None:
    uid = (await client.post("/conversations", json={"title": "t", "model_type": "gpt"})).json()[
        "id"
    ]
    assert (await client.get(f"/conversations/{uid}/messages")).json() == []

    params = {"prompt": "hi", "conversation_id": uid}
    streamed = await client.get("/text/generate/stream", params=params)
    assert streamed.text == "Hello world"

    messages = (await client.get(f"/conversations/{uid}/messages")).json()
    assert [(m["prompt_content"], m["response_content"]) for m in messages] == [
        ("hi", "Hello world")
    ]

    missing = await client.get("/text/generate/stream", params={**params, "conversation_id": 999})
    assert missing.status_code == 404


async def test_title_is_generated_for_new_conversation(client: httpx.AsyncClient) -> None:
    async with database.async_session() as session:
        conversation = await ConversationService(session).create_conversation("What is RAG?")
    assert conversation.title == "A generated title"
    assert (await client.get(f"/conversations/{conversation.id}")).json()["title"] == (
        "A generated title"
    )
