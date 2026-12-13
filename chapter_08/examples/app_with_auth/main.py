# Chapter 8 as one app, on chapter 7's db_example: users and JWT login over Postgres (8-2 … 8-12),
# GitHub OAuth (8-13 … 8-18), role and ownership checks (8-19 … 8-21).
# Left out: 8-1 (Basic auth, replaced by JWT) and 8-22 (a separate authorization service).
# Run from this folder:
#   APP_SECRET=<32+ chars> in the repo-root .env (and GITHUB_CLIENT_ID / GITHUB_CLIENT_SECRET for
#   OAuth, from a GitHub OAuth app whose callback is http://localhost:8000/auth/oauth/github/callback)
#   sh postgres.sh                                    its own database, host port 5434
#   uv run alembic upgrade head                       users, tokens, conversations, messages
#   uv run fastapi dev main.py
#   uv run streamlit run client.py                    8-14, the "Login with GitHub" button
#   uv run pytest test_app.py                         SQLite, model and GitHub stubbed
# Make an admin by hand: UPDATE users SET role = 'ADMIN' WHERE username = '...';
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from database import engine
from dependencies.auth import get_current_user
from fastapi import Depends, FastAPI
from routers.auth import router as auth_router
from routers.conversations import router as conversations_router
from routers.generate import router as generate_router
from settings import settings
from starlette.middleware.sessions import SessionMiddleware


# 7-3, without init_db
@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    yield
    await engine.dispose()


app = FastAPI(lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=settings.app_secret)  # 8-17, for the OAuth state

# 8-12: the auth routes are open, everything else needs a valid token
app.include_router(auth_router)
app.include_router(conversations_router, dependencies=[Depends(get_current_user)])
app.include_router(generate_router, dependencies=[Depends(get_current_user)])
