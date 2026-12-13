# The authentication and authorization dependencies:
#   get_current_user   8-10/8-12, a function of (header, session); the book's
#                      Depends(AuthService.get_current_user) would ask for `self` as a query param
#   has_role, is_admin 8-19 and 8-20, as a factory. 8-20's lambda admits everybody (../../README.md)
#   GitHub OAuth       8-15 (code -> access token) and 8-18 (access token -> user info)
from collections.abc import Awaitable, Callable
from typing import Annotated

import aiohttp
from database import DBSessionDep
from entities import User
from exceptions import ForbiddenException, UnauthorizedException
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from services.auth import AuthService
from settings import settings

security = HTTPBearer()
AuthHeaderDep = Annotated[HTTPAuthorizationCredentials, Depends(security)]


async def get_current_user(credentials: AuthHeaderDep, session: DBSessionDep) -> User:
    if credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise UnauthorizedException
    return await AuthService(session).get_current_user(credentials.credentials)


CurrentUserDep = Annotated[User, Depends(get_current_user)]


def has_role(*roles: str) -> Callable[[User], Awaitable[User]]:
    async def guard(user: CurrentUserDep) -> User:
        if user.role not in roles:
            raise ForbiddenException  # 403: we know who you are, and no
        return user

    return guard


is_admin = has_role("ADMIN")


# 8-15
async def exchange_grant_with_access_token(code: str) -> str:
    body = {
        "client_id": settings.github_client_id,
        "client_secret": settings.github_client_secret,
        "code": code,
    }
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    try:
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                "https://github.com/login/oauth/access_token", json=body, headers=headers
            ) as resp,
        ):
            access_token_data = await resp.json()
    except Exception as e:
        logger.warning(f"Failed to fetch the access token. Error: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Failed to fetch access token"
        ) from e
    # GitHub reports a bad or reused code as a 200 with an "error" field, not as an HTTP error
    if not (access_token := (access_token_data or {}).get("access_token")):
        logger.warning(f"GitHub returned no access token: {access_token_data}")
        raise UnauthorizedException
    return access_token


ExchangeCodeTokenDep = Annotated[str, Depends(exchange_grant_with_access_token)]


# 8-18, fed by 8-15 instead of a bearer header: the browser never holds the GitHub token
async def get_github_user(access_token: ExchangeCodeTokenDep) -> dict:
    headers = {"Authorization": f"Bearer {access_token}"}
    try:
        async with (
            aiohttp.ClientSession() as session,
            session.get("https://api.github.com/user", headers=headers) as resp,
        ):
            user_info = await resp.json()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Failed to obtain user info"
        ) from e
    if "id" not in user_info:
        raise UnauthorizedException
    return user_info


GitHubUserDep = Annotated[dict, Depends(get_github_user)]
