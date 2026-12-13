# Chapter 8 — Authentication and Authorization

`pp. 281–334` · *Building Generative AI Services with FastAPI* · Alireza Parandeh, O'Reilly 2025

Authentication answers "who is this", authorization answers "may they do this", and both land in
FastAPI as dependencies. The chapter's own analogy is the best one: authentication is showing
your passport, authorization is having the right visa.

## What the chapter argues

Four authentication mechanisms, and the choice is mostly determined by where the service runs:

| method | benefits | limits | for |
| ------ | -------- | ------ | --- |
| **Basic** | trivial, ~25 lines, nothing to store | credentials in plain text on **every** request | prototypes, internal only |
| **JWT** | stateless, scales, self-contained so fewer database round-trips, travels in a header | short-lived tokens need refreshing, tokens get large, client-side storage is a risk | REST APIs, SPAs, mobile |
| **OAuth 2.0** | delegates identity to a provider, no passwords to store, standard | complex, every provider deviates slightly | SSO, access to a user's data elsewhere |
| **Key-based** | SSH-like | key management, scaling | small internal apps |

The authorization half is the more transferable material: three models (roles, relationships,
attributes) that stack rather than compete, and a working definition of authorization as a
function of **(actor, action, resource) → allow or deny**.

## Basic authentication

```python
# Example 8-1, trimmed
security = HTTPBasic()

def authenticate_user(credentials: Annotated[HTTPBasicCredentials, Depends(security)]) -> str:
    correct_username = secrets.compare_digest(
        credentials.username.encode("UTF-8"), username_bytes
    )
    correct_password = secrets.compare_digest(
        credentials.password.encode("UTF-8"), password_bytes
    )
    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect credentials",           # generic on purpose
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username

AuthenticatedUserDep = Annotated[str, Depends(authenticate_user)]
```

Three details that generalise well past basic auth:

- **`secrets.compare_digest`, never `==`.** String comparison short-circuits on the first
  differing byte, so the time it takes leaks how much of the guess was right. Constant-time
  comparison closes that. It only takes bytes or ASCII strings, hence the explicit `.encode()`.
- **The error message says nothing.** "Incorrect credentials" and not "no such user", because
  the second one confirms which accounts exist.
- **`WWW-Authenticate` in the header** is what makes browsers re-prompt.

The credentials travel base64-encoded, which is encoding and not encryption. Anyone on the path
reads them.

## JWT

Three parts, dot-separated and base64url-encoded: **header** (type, signing algorithm),
**payload** (the claims), **signature** over the encoded header, encoded payload, and a secret.
Base64 is for compactness and URL safety; the signature is what provides integrity. A JWT is
readable by anyone holding it — signing stops forgery, not reading, so nothing secret goes in
the payload.

Two tables. `users` holds identity; `tokens` has a one-to-many relationship to it, recording
each successful login so tokens can be **revoked**. That table is what makes logout, forced
logout, and "revoke everything on password reset" possible, and it is also what makes the tokens
not fully stateless.

```python
# Example 8-2, trimmed — with callable timestamp defaults
class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(length=255), unique=True)
    hashed_password: Mapped[str] = mapped_column(String(length=255))
    is_active: Mapped[bool] = mapped_column(default=True)
    role: Mapped[str] = mapped_column(default="USER")
    created_at: Mapped[datetime] = mapped_column(default=lambda: datetime.now(UTC))
    ...
    __table_args__ = (Index("ix_users_email", "email"),)
```

Design decisions in that table worth copying:

- **UUID primary keys**, so nobody can enumerate users by incrementing an integer.
- **`hashed_password`**, never a password. The column name is the documentation.
- **`is_active`** on both users and tokens, so accounts and sessions can be disabled without
  deleting rows.
- **`role`** defaulting to `"USER"`, which the authorization half then reads.
- **Unique constraint plus index on `email`** — one enforces correctness, the other makes the
  lookup on every login fast.
- **`expires_at` on tokens**, because a stolen token should stop working.
- **`ip_address` on tokens**, indexed, for detecting something odd.

Pydantic mirrors it with a schema per direction, which is how the hash stays server-side:

```python
# Example 8-3, trimmed
ValidUsername = Annotated[str, Field(min_length=3, max_length=20), AfterValidator(validate_username)]
ValidPassword = Annotated[str, Field(min_length=8, max_length=64), AfterValidator(validate_password)]

class UserBase(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    username: ValidUsername
    is_active: bool = True
    role: str = "USER"

class UserCreate(UserBase):  password: ValidPassword       # in, plaintext, never stored
class UserInDB(UserBase):    hashed_password: str          # internal only
class UserOut(UserBase):     id: UUID4; created_at: datetime; updated_at: datetime
```

`UserOut` has neither password field, so the hash cannot leak through a response by accident.
That separation is the entire point of having four classes.

## Hashing and salting

Hashing is one-way, unlike base64. But identical passwords hash identically, so an attacker with
the table can look them up in a precomputed **rainbow table**.

A **salt** is random bytes generated per password, appended before hashing, and stored prefixed
to the hash so verification can reuse it. Two users with the same password now have different
hashes, and rainbow tables stop working.

What salting does **not** stop, stated plainly on p. 298: **password spraying** (a few common
passwords against many accounts) and **credential stuffing** (known breached pairs). Those need
rate limiting, lockouts, and MFA. Typical salt lengths are 16 bytes, or 32 for sensitive systems.

```python
# Example 8-6, trimmed — services/auth.py
class PasswordService:
    pwd_context = CryptContext(schemes=["bcrypt"])

    async def verify_password(self, password: str, hashed_password: str) -> bool:
        return self.pwd_context.verify(password, hashed_password)

    async def get_password_hash(self, password: str) -> str:
        return self.pwd_context.hash(password)
```

`bcrypt` generates and embeds the salt itself, which is why nothing here mentions one.

**Currency check.** The chapter installs `passlib` and `python-jose`; both have been effectively
unmaintained for a while and are not what you would pick for new work today. `bcrypt` directly
or `argon2-cffi` for hashing, `pyjwt` for tokens. The mechanisms in the chapter are unchanged —
only the imports are.

## The service layering

Three services, each with one job:

- **`PasswordService`** — hash and verify. No database.
- **`TokenService`** — issue, decode, validate, deactivate. Needs the database, so it holds a
  `TokenRepository`.
- **`AuthService`** — the flows: register, authenticate, get current user, log out. Composes the
  other two plus `UserService`.

```python
# Example 8-9, trimmed and corrected — composition instead of inheritance
class TokenService:
    secret_key = settings.app_secret       # not a literal in the source
    algorithm = "HS256"
    expires_in_minutes = 60

    def __init__(self, session: AsyncSession) -> None:
        self.tokens = TokenRepository(session)

    async def create_access_token(self, user: User, expires_delta: timedelta | None = None) -> str:
        expire = datetime.now(UTC) + (expires_delta or timedelta(minutes=self.expires_in_minutes))
        token = await self.tokens.create(TokenCreate(user_id=user.id, expires_at=expire))
        payload = {
            "sub": str(token.id),          # the DB row, so it can be revoked
            "username": user.username,
            "exp": expire,
            "iss": "your_service_name",
        }
        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)

    def decode(self, encoded_token: str) -> dict:
        try:
            return jwt.decode(encoded_token, self.secret_key, algorithms=[self.algorithm])
        except JWTError:
            raise UnauthorizedException

    async def validate(self, token_id: str) -> bool:
        return (token := await self.tokens.get(token_id)) is not None and token.is_active
```

The book subclasses `TokenService(TokenRepository)`, the same layer-welding as chapter 7.
Composition keeps the service testable against a fake repository.

**`sub` carries the token row id, not the user id.** That is what turns a stateless JWT into a
revocable one: `validate()` checks the row's `is_active` on every request, so logout can flip
one boolean and the token dies before its `exp`.

Two exceptions, defined once:

```python
# Example 8-7
UnauthorizedException = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated",
    headers={"WWW-Authenticate": "Bearer"},
)
AlreadyRegisteredException = HTTPException(
    status_code=status.HTTP_400_BAD_REQUEST, detail="Username already registered",
)
```

`get_current_user` is the one to read closely, because it checks four things in order: the
scheme is `Bearer`, the token decodes, the token row is still active, and the user still exists.
Skipping the third makes revocation a lie.

Protection goes on the **router**, not each handler:

```python
# Example 8-12, trimmed
app.include_router(routes.auth.router, prefix="/auth", tags=["Auth"])
app.include_router(
    routes.resource.router,
    dependencies=[Depends(auth_service.get_current_user)],   # every route below is protected
    prefix="/generate", tags=["Generate"],
)
```

One line covers every generation endpoint, and a new endpoint added to that router is protected
by default rather than by remembering.

## Flows beyond login

The three core flows are register, login, logout. The chapter's list of what a production system
also needs is the useful part, because each one is easy to skip:

- **Email verification**, or bots register accounts and consume your GPU.
- **Password reset**, which must revoke every active token for that user.
- **Forced logout** across all clients.
- **Disable** and **delete** account, the second one distinguishing personal data from the rest.
- **Lockout after repeated failures.**
- **Refresh tokens** — a short-lived access token plus a long-lived refresh token, so the access
  token can expire quickly without making people log in constantly.
- **2FA/MFA.**

Plus OWASP's Top 10 and Authentication Cheat Sheet, rate limiting, and IP tracking. Or Auth0,
Firebase Auth, Keycloak, or Cognito, which ship all of it.

## OAuth 2.0, authorization code flow

Seven steps (pp. 310–311):

1. User clicks login.
2. Redirect to the provider, carrying your **client ID** and requested **scopes**.
3. User authenticates with the provider and sees a consent screen.
4. User grants some, all, or none of the scopes.
5. Provider redirects back to your **pre-registered redirect URI** with a **grant code**.
6. Your backend exchanges the grant code (plus the client secret) for a short-lived **access
   token** and a long-lived **refresh token**.
7. You call the provider's resource server with the access token.

The **`state` parameter** runs through all of it and is not optional. You generate a random
value, store it in the server-side session, send it in the redirect, and compare on the way
back. Without it, an attacker's forged callback is indistinguishable from the provider's.

```python
# Examples 8-13, 8-16, 8-17 combined and corrected — one value, one key, both places
@router.get("/oauth/github/login")
def oauth_github_login_controller(request: Request) -> RedirectResponse:
    state = secrets.token_urlsafe(16)
    request.session["oauth_state"] = state          # same value that goes in the URL
    redirect_uri = request.url_for("oauth_github_callback_controller")
    return RedirectResponse(
        url=f"https://github.com/login/oauth/authorize"
            f"?client_id={client_id}&scope=user&state={state}&redirect_uri={redirect_uri}",
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
    )

def check_csrf_state(request: Request, state: str) -> None:
    if not state or state != request.session.get("oauth_state"):
        raise HTTPException(status_code=401, detail="Bad request")

@router.get("/oauth/github/callback", dependencies=[Depends(check_csrf_state)])
async def oauth_github_callback_controller(access_token: ExchangeCodeTokenDep) -> RedirectResponse:
    response = RedirectResponse(url="http://localhost:8501")
    response.set_cookie(key="access_token", value=access_token, httponly=True)
    return response
```

Generating one random value and comparing a different one is a check that always fails, or
always passes, depending on which side you got wrong. Store and compare **the same key**.

`request.session` needs Starlette's middleware, and the session is server-side for a reason:

```python
# Example 8-17
app.add_middleware(SessionMiddleware, secret_key=settings.app_secret)
```

Never keep the state in a plain cookie. Cookies are client data, and client data is not trusted.

**Do not hand the provider's access token to the browser.** If it leaks, the user's GitHub
account is compromised, not just their account on your service. Exchange it for your own
short-lived token tied to it, and blast radius stays inside your application.

`authlib` implements all of this, and the chapter says so after building it by hand.

### The other flows

| flow | what it does | when |
| ---- | ------------ | ---- |
| **Authorization code** | code → token, exchanged server-side | anything with a backend. The default |
| **+ PKCE** | adds a hashed `code_challenge` up front, the plaintext `code_verifier` at exchange | mobile and anywhere the code can be intercepted, or the secret cannot be kept |
| **Implicit** | token directly, no code | SPAs with no backend. Less secure — the token reaches the browser |
| **Client credentials** | client ID and secret → token, no user | machine to machine, acting as yourself |
| **Resource owner password** | username and password → token | legacy only. Avoid |
| **Device authorization** | code entered on a second device | TVs, consoles, IoT |

Common failures, all configuration: unregistered redirect URI, wrong client ID or secret,
expired token (use the refresh token), missing scopes, wrong token endpoint, CORS, wrong grant
type.

## Authorization models

An authorization decision is a function of **actor, action, resource**, returning allow or deny.
Written as scattered `if` statements it works until the rules change, and then the logic is
interwoven with the application and impossible to extract.

| model | decides on | strength | weakness |
| ----- | ---------- | -------- | -------- |
| **RBAC** | the user's role | simple, auditable | role explosion; no hierarchy, no context |
| **ReBAC** | relationships between entities | handles teams, folders, inheritance; supports reverse queries | needs relationship data, hard to audit |
| **ABAC** | attributes of user, resource, environment | finest-grained, dynamic | answering "who can see X" means evaluating every user |

They stack rather than compete: ABAC can override ReBAC, ReBAC can extend RBAC. Real systems
are hybrids — admins see everything (RBAC), team members see team resources (ReBAC), anything
marked public is public (ABAC).

## RBAC as a dependency

The simple guard, layered on the authentication dependency:

```python
# Example 8-19, trimmed
async def is_admin(user: CurrentUserDep) -> User:
    if user.role != "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not allowed to perform this action",
        )
    return user

@router.post("/image", dependencies=[Depends(is_admin)])
async def generate_image_controller(): ...
```

401 means "I do not know who you are"; **403 means "I know, and no"**. Using 401 for the second
tells an authenticated user to log in again, which will not help them.

For several roles, use a **dependency factory** — a plain function returning the actual
dependency:

```python
def has_role(*roles: str):
    async def guard(user: CurrentUserDep) -> User:
        if user.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not allowed to perform this action",
            )
        return user
    return guard

@router.post("/image", dependencies=[Depends(has_role("ADMIN", "MODERATOR"))])
async def generate_image_controller(): ...
```

**Do not reach for a lambda here.** `Depends(lambda user: has_role(user, [...]))` — which is
what Example 8-20 does — fails twice over, and both failures are silent:

1. The lambda's `user` parameter carries no annotation, so FastAPI resolves it as a **query
   parameter** named `user` rather than as the current user. The `CurrentUserDep` annotation is
   on `has_role`'s signature, and FastAPI never sees it.
2. The lambda is synchronous and returns the coroutine `has_role(...)` **un-awaited**. FastAPI
   takes that object as the dependency's value. A coroutine object is truthy and raises nothing.

The endpoint reads as guarded and admits everybody. The factory version has neither problem
because the inner `guard` is a real `async def` with real annotations.

Two more points from this section:

- **Authorize in the application, not the prompt.** Telling a model "only answer admins" is not
  access control; prompt injection walks straight through it. Chapter 9 is about that.
- The same role can select a different system prompt or a different fine-tuned model, not only
  allow or deny.

## Hybrid, and pulling it out

```python
# Example 8-21, trimmed
def authorize(user: CurrentUserDep, resource: ResourceDep, team: TeamMembershipDep) -> bool:
    if user.role == "ADMIN":         return True    # RBAC
    if user.id in team.members:      return True    # ReBAC
    if resource.is_public:           return True    # ABAC
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access Denied")
```

Three models, three lines, one dependency on the router. Readable now, and the chapter is honest
that it will not stay readable as exceptions accumulate.

When permissions change more often than the code, move the decision out: a separate service that
takes (user, resource, action) and returns `allowed: bool`, with the GenAI service enforcing
whatever it is told. Rules then change without redeploying the application. Oso, Permify, and
Auth0 sell this.

## For this repo

`examples/8-*.py` are the book's listings as published. `examples/app_with_auth/` is chapter 7's
`db_example` with the chapter built in, following the order below. How to run it is at the top
of its `main.py`. The tests (`uv run pytest test_app.py`) cover login, logout revocation, the
403/200 role guard, users not seeing each other's conversations, and the OAuth `state` check.
Left out: 8-1 (Basic auth) and 8-22 (a separate authorization service). Build order:

1. **`entities.py`** — `User` and `Token`, UUID primary keys, callable timestamp defaults, and
   an Alembic migration.
2. **`schemas.py`** — the four user schemas, with `ValidUsername` and `ValidPassword` as
   `Annotated` aliases.
3. **`services/auth.py`** — `PasswordService`, `TokenService`, `AuthService`, composed. Use
   `bcrypt` and `pyjwt` rather than the book's `passlib` and `python-jose`.
4. **`routers/auth.py`** — register, token, logout. Then move the generation endpoints onto a
   resource router and protect the whole router with one dependency.
5. **`dependencies/auth.py`** — `has_role` as a factory. Never a lambda.
6. **GitHub OAuth** last, since it needs a registered application and a real redirect URI.

The signing secret comes from `AppSettings.app_secret` (`APP_SECRET` in `.env`), constrained to
32 characters minimum as in chapter 4's settings model. The book hard-codes `"your_secret_key"` in every example
and says not to.

Decision: **deterministic controls first.** Authentication and authorization are cheap and
certain; chapter 9's guardrails cost a model call and are probabilistic, so they belong after
these, not instead of them.

The chapter closes by saying the next one is testing. Chapter 9 is security; testing is
chapter 11.

---

*Study notes from* **Building Generative AI Services with FastAPI** *by Alireza Parandeh
(O'Reilly, 2025) — summarised for personal reference, with short cited excerpts. All ideas and
examples are the author's; see [Attribution](../README.md#attribution). Buy the book:
<https://buildinggenai.com>*
