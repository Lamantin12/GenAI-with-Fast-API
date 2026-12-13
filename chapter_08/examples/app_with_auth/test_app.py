# The whole app on a throwaway SQLite file with the model and GitHub stubbed: no Postgres, no
# network.
#   uv run pytest test_app.py
# ruff: noqa: S101, S105
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace

import database
import httpx
import jwt
import main
import pytest
from dependencies.auth import (
    ExchangeCodeTokenDep,
    exchange_grant_with_access_token,
    get_github_user,
)
from entities import Base, User
from repositories.users import UserRepository
from services.conversations import ConversationService
from settings import settings
from sqlalchemy import update
from sqlalchemy.ext.asyncio import create_async_engine
from stream import chat_client

PASSWORD = "Secret123"
Login = Callable[[str], Awaitable[dict[str, str]]]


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
    main.app.dependency_overrides.clear()
    await engine.dispose()


@pytest.fixture
def login(client: httpx.AsyncClient) -> Login:
    """Register a user, log in, return the Authorization header."""

    async def _login(username: str) -> dict[str, str]:
        registered = await client.post(
            "/auth/register", json={"username": username, "password": PASSWORD}
        )
        assert registered.status_code == 201, registered.text
        token = await client.post("/auth/token", data={"username": username, "password": PASSWORD})
        assert token.status_code == 200, token.text
        return {"Authorization": f"Bearer {token.json()['access_token']}"}

    return _login


async def make_admin(username: str) -> None:
    async with database.async_session() as session:
        await session.execute(update(User).where(User.username == username).values(role="ADMIN"))
        await session.commit()


async def new_conversation(client: httpx.AsyncClient, headers: dict[str, str]) -> int:
    created = await client.post(
        "/conversations", json={"title": "t", "model_type": "gpt"}, headers=headers
    )
    assert created.status_code == 201
    return created.json()["id"]


# --- authentication ---


async def test_register_login_and_protected_route(client: httpx.AsyncClient, login: Login) -> None:
    assert (await client.get("/conversations")).status_code == 401
    headers = await login("alice")
    assert (await client.get("/conversations", headers=headers)).json() == []
    assert (await client.get("/auth/users/me", headers=headers)).json()["username"] == "alice"
    bad = {"Authorization": "Bearer not-a-jwt"}
    assert (await client.get("/conversations", headers=bad)).status_code == 401


async def test_register_rejects_duplicates_and_weak_passwords(
    client: httpx.AsyncClient, login: Login
) -> None:
    await login("alice")
    again = await client.post("/auth/register", json={"username": "alice", "password": PASSWORD})
    assert again.status_code == 400
    for username, password in [
        ("bob", "alllowercase1"),  # no uppercase
        ("bob", "NoDigitsHere"),
        ("bob", "Short1"),
        ("bob", "Aa1" + "é" * 40),  # 43 chars but 83 bytes: past bcrypt's limit
        ("bob-x", PASSWORD),  # not alphanumeric
    ]:
        weak = await client.post(
            "/auth/register", json={"username": username, "password": password}
        )
        assert weak.status_code == 422, (username, password)


async def test_github_usernames_cannot_be_registered(client: httpx.AsyncClient) -> None:
    taken = await client.post("/auth/register", json={"username": "gh42", "password": PASSWORD})
    assert taken.status_code == 400


async def test_register_cannot_choose_role(client: httpx.AsyncClient) -> None:
    body = {"username": "mallory", "password": PASSWORD, "role": "ADMIN", "is_active": True}
    assert (await client.post("/auth/register", json=body)).json()["role"] == "USER"


async def test_wrong_password_is_401(client: httpx.AsyncClient, login: Login) -> None:
    await login("alice")
    wrong = await client.post("/auth/token", data={"username": "alice", "password": "Wrong1234"})
    assert wrong.status_code == 401
    nobody = await client.post("/auth/token", data={"username": "nobody", "password": PASSWORD})
    assert nobody.status_code == 401


async def test_logout_revokes_the_token(client: httpx.AsyncClient, login: Login) -> None:
    headers = await login("alice")
    assert (await client.post("/auth/logout", headers=headers)).status_code == 200
    assert (await client.get("/conversations", headers=headers)).status_code == 401


async def test_token_signed_with_another_key_is_401(
    client: httpx.AsyncClient, login: Login
) -> None:
    headers = await login("alice")
    payload = jwt.decode(
        headers["Authorization"].removeprefix("Bearer "),
        settings.app_secret,
        algorithms=["HS256"],
        issuer="genai-service",
    )
    forged = jwt.encode(payload, "another-key-that-is-at-least-32-bytes!", algorithm="HS256")
    resp = await client.get("/conversations", headers={"Authorization": f"Bearer {forged}"})
    assert resp.status_code == 401


# --- authorization ---


async def test_users_only_see_their_own_conversations(
    client: httpx.AsyncClient, login: Login
) -> None:
    alice, bob = await login("alice"), await login("bob")
    uid = await new_conversation(client, alice)

    assert [c["id"] for c in (await client.get("/conversations", headers=alice)).json()] == [uid]
    assert (await client.get("/conversations", headers=bob)).json() == []
    for method in ("GET", "DELETE"):
        resp = await client.request(method, f"/conversations/{uid}", headers=bob)
        assert resp.status_code == 404
    stream = await client.get(
        "/generate/text/stream", params={"prompt": "hi", "conversation_id": uid}, headers=bob
    )
    assert stream.status_code == 404


async def test_admin_route_is_403_for_users_and_open_to_admins(
    client: httpx.AsyncClient, login: Login
) -> None:
    alice, root = await login("alice"), await login("root")
    uid = await new_conversation(client, alice)

    assert (await client.get("/conversations/all", headers=alice)).status_code == 403
    await make_admin("root")
    assert [c["id"] for c in (await client.get("/conversations/all", headers=root)).json()] == [uid]
    assert (await client.get(f"/conversations/{uid}", headers=root)).status_code == 200


# --- chapter 7 behaviour, now behind a login ---


async def test_conversation_crud(client: httpx.AsyncClient, login: Login) -> None:
    headers = await login("alice")
    created = await client.post(
        "/conversations", json={"title": "first", "model_type": "gpt"}, headers=headers
    )
    uid = created.json()["id"]
    assert (await client.get(f"/conversations/{uid}", headers=headers)).json()["title"] == "first"

    updated = await client.put(
        f"/conversations/{uid}", json={"title": "renamed", "model_type": "gpt"}, headers=headers
    )
    assert updated.status_code == 202
    assert updated.json()["title"] == "renamed"

    assert (await client.delete(f"/conversations/{uid}", headers=headers)).status_code == 204
    assert (await client.get(f"/conversations/{uid}", headers=headers)).status_code == 404


async def test_stream_is_stored_as_message(client: httpx.AsyncClient, login: Login) -> None:
    headers = await login("alice")
    uid = await new_conversation(client, headers)

    params = {"prompt": "hi", "conversation_id": uid}
    assert (await client.get("/generate/text/stream", params=params)).status_code == 401
    streamed = await client.get("/generate/text/stream", params=params, headers=headers)
    assert streamed.text == "Hello world"

    messages = (await client.get(f"/conversations/{uid}/messages", headers=headers)).json()
    assert [(m["prompt_content"], m["response_content"]) for m in messages] == [
        ("hi", "Hello world")
    ]


async def test_title_is_generated_for_new_conversation(
    client: httpx.AsyncClient, login: Login
) -> None:
    headers = await login("alice")
    async with database.async_session() as session:
        alice = await UserRepository(session).get_by_username("alice")
        assert alice is not None
        conversation = await ConversationService(session).create_conversation(
            "What is RAG?", alice.id
        )
    assert conversation.title == "A generated title"
    got = await client.get(f"/conversations/{conversation.id}", headers=headers)
    assert got.json()["title"] == "A generated title"


# --- GitHub OAuth ---


async def test_oauth_login_and_callback(client: httpx.AsyncClient) -> None:
    exchanged: list[str] = []

    async def fake_exchange(code: str) -> str:
        exchanged.append(code)
        return "github-token"

    main.app.dependency_overrides[exchange_grant_with_access_token] = fake_exchange

    async def fake_github_user(access_token: ExchangeCodeTokenDep) -> dict:
        assert access_token == "github-token"
        return {"id": 42, "login": "octocat"}

    main.app.dependency_overrides[get_github_user] = fake_github_user

    start = await client.get("/auth/oauth/github/login")
    assert start.status_code == 307
    assert start.headers["location"].startswith("https://github.com/login/oauth/authorize?")

    # wrong state: refused, and the stored one is used up with it
    wrong = await client.get(
        "/auth/oauth/github/callback", params={"code": "the-code", "state": "x"}
    )
    assert wrong.status_code == 401
    assert exchanged == []  # the code never went to GitHub

    start = await client.get("/auth/oauth/github/login")
    state = httpx.URL(start.headers["location"]).params["state"]
    done = await client.get(
        "/auth/oauth/github/callback", params={"code": "the-code", "state": state}
    )
    assert done.status_code == 307
    assert exchanged == ["the-code"]
    assert done.headers["location"] == settings.frontend_url
    token = done.cookies["access_token"]
    assert token != "github-token"  # our JWT, not GitHub's

    me = await client.get("/auth/users/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json()["username"] == "gh42"

    # replaying the same state fails: it was popped
    replay = await client.get(
        "/auth/oauth/github/callback", params={"code": "the-code", "state": state}
    )
    assert replay.status_code == 401
