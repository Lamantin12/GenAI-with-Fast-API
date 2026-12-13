# Examples 8-6, 8-9 and 8-10: PasswordService, TokenService, AuthService.
# Changes from the book, following ../../README.md "For this repo":
#   - bcrypt and PyJWT instead of passlib and python-jose, which are unmaintained.
#   - TokenService holds a TokenRepository instead of subclassing it (the chapter 7 fix).
#   - The secret comes from settings, not the literal "your_secret_key".
#   - The services take plain values, not FastAPI dependencies, so dependencies/auth.py can wire
#     them per request. The book builds AuthService() at import time with no session.
#   - The JWT carries the username and the token row id, not user._asdict(): the ORM object has
#     no _asdict, and a UUID or datetime cannot go into JSON.
import asyncio
import re
import secrets
import uuid
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from entities import User
from exceptions import AlreadyRegisteredException, UnauthorizedException
from repositories.tokens import TokenRepository
from repositories.users import UserRepository
from schemas import TokenCreate, TokenUpdate, UserCreate, UserInDB
from settings import settings
from sqlalchemy.ext.asyncio import AsyncSession

GITHUB_USERNAME = re.compile(r"gh\d+")


# 8-6. bcrypt makes and embeds the salt. It is slow on purpose, so it runs off the event loop.
class PasswordService:
    async def verify_password(self, password: str, hashed_password: str) -> bool:
        return await asyncio.to_thread(
            bcrypt.checkpw, password.encode("utf-8"), hashed_password.encode("utf-8")
        )

    async def get_password_hash(self, password: str) -> str:
        hashed = await asyncio.to_thread(bcrypt.hashpw, password.encode("utf-8"), bcrypt.gensalt())
        return hashed.decode("utf-8")


# 8-9
class TokenService:
    algorithm = "HS256"
    issuer = "genai-service"
    expires_in_minutes = 60

    def __init__(self, session: AsyncSession) -> None:
        self.tokens = TokenRepository(session)

    async def create_access_token(
        self,
        user: User,
        expires_delta: timedelta | None = None,
        ip_address: str | None = None,
    ) -> str:
        expire = datetime.now(UTC) + (expires_delta or timedelta(minutes=self.expires_in_minutes))
        token = await self.tokens.create(
            TokenCreate(user_id=user.id, expires_at=expire, ip_address=ip_address)
        )
        payload = {
            "sub": str(token.id),  # the token row, so logout can revoke it before exp
            "username": user.username,
            "exp": expire,
            "iss": self.issuer,
        }
        return jwt.encode(payload, settings.app_secret, algorithm=self.algorithm)

    async def deactivate(self, token_id: uuid.UUID) -> None:
        await self.tokens.update(token_id, TokenUpdate(is_active=False))

    def decode(self, encoded_token: str) -> dict:
        try:
            return jwt.decode(
                encoded_token,
                settings.app_secret,
                algorithms=[self.algorithm],
                issuer=self.issuer,
                options={"require": ["exp", "iss", "sub"]},
            )
        except jwt.InvalidTokenError:
            raise UnauthorizedException from None

    def token_id(self, payload: dict) -> uuid.UUID:
        try:
            return uuid.UUID(payload["sub"])
        except (KeyError, ValueError):
            raise UnauthorizedException from None

    async def validate(self, token_id: uuid.UUID) -> bool:
        return (token := await self.tokens.get(token_id)) is not None and token.is_active


# 8-10
class AuthService:
    def __init__(self, session: AsyncSession) -> None:
        self.password_service = PasswordService()
        self.token_service = TokenService(session)
        self.users = UserRepository(session)

    async def register_user(self, user: UserCreate) -> User:
        # gh<digits> is where GitHub logins land (authenticate_github_user); registering one by hand
        # would hand its password-holder whatever GitHub user later signs in with that id
        if await self.users.get_by_username(user.username) or GITHUB_USERNAME.fullmatch(
            user.username
        ):
            raise AlreadyRegisteredException
        hashed_password = await self.password_service.get_password_hash(user.password)
        # role and is_active keep their defaults: nothing from the client sets them
        return await self.users.create(
            UserInDB(username=user.username, hashed_password=hashed_password)
        )

    async def authenticate_user(
        self, username: str, password: str, ip_address: str | None = None
    ) -> str:
        user = await self.users.get_by_username(username)
        # same 401 for an unknown user and a wrong password, so neither can be probed
        if not user or not user.is_active:
            raise UnauthorizedException
        if not await self.password_service.verify_password(password, user.hashed_password):
            raise UnauthorizedException
        return await self.token_service.create_access_token(user, ip_address=ip_address)

    async def get_current_user(self, token: str) -> User:
        payload = self.token_service.decode(token)
        if not await self.token_service.validate(self.token_service.token_id(payload)):
            raise UnauthorizedException
        if not (username := payload.get("username")):
            raise UnauthorizedException
        user = await self.users.get_by_username(username)
        if not user or not user.is_active:
            raise UnauthorizedException
        return user

    async def logout(self, token: str) -> None:
        payload = self.token_service.decode(token)
        await self.token_service.deactivate(self.token_service.token_id(payload))

    # The README's advice for 8-16: hand the browser our own token, not GitHub's. A GitHub account
    # maps to a local user "gh<github id>", made on first login with a password nobody knows.
    async def authenticate_github_user(self, github_user: dict) -> str:
        username = f"gh{github_user['id']}"
        if not (user := await self.users.get_by_username(username)):
            hashed_password = await self.password_service.get_password_hash(
                secrets.token_urlsafe(32)
            )
            user = await self.users.create(
                UserInDB(username=username, hashed_password=hashed_password)
            )
        if not user.is_active:
            raise UnauthorizedException
        return await self.token_service.create_access_token(user)

    # shortcut: a stub, as in the book. A real reset mails a one-time link and deactivates every
    # active token of that user; build it once there is an email column and a mailer.
    async def reset_password(self) -> None: ...
