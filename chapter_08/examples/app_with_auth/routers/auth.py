# Example 8-11 (register, token, logout, reset-password), 8-1's /users/me, and the GitHub OAuth routes of 8-13 and
# 8-16, with the book's slips fixed:
#   - the prefix is set once here; 8-12 adds "/auth" again at include_router.
#   - "reset-password" gets its leading slash.
#   - 8-13 has no HTTP_301_REDIRECT, and puts one random value in the URL and a different one, under
#     a different key, in the session. 8-16 then checks yet another key. One value, one key here.
#   - 8-16 hands GitHub's token to the browser; this hands over our own (see services/auth.py).
import secrets
from typing import Annotated
from urllib.parse import urlencode

from database import DBSessionDep
from dependencies.auth import AuthHeaderDep, CurrentUserDep, GitHubUserDep
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from schemas import TokenOut, UserCreate, UserOut
from services.auth import AuthService
from settings import settings

router = APIRouter(prefix="/auth", tags=["Authentication"])

LoginFormDep = Annotated[OAuth2PasswordRequestForm, Depends()]
OAUTH_STATE_KEY = "oauth_state"


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register_user_controller(new_user: UserCreate, session: DBSessionDep) -> UserOut:
    user = await AuthService(session).register_user(new_user)
    return UserOut.model_validate(user)


@router.post("/token")
async def login_for_access_token_controller(
    form_data: LoginFormDep, request: Request, session: DBSessionDep
) -> TokenOut:
    access_token = await AuthService(session).authenticate_user(
        form_data.username, form_data.password, request.client.host if request.client else None
    )
    return TokenOut(access_token=access_token)


# 8-1's route, answered from the bearer token instead of Basic credentials
@router.get("/users/me")
async def get_current_user_controller(user: CurrentUserDep) -> UserOut:
    return UserOut.model_validate(user)


@router.post("/logout")
async def logout_access_token_controller(credentials: AuthHeaderDep, session: DBSessionDep) -> dict:
    await AuthService(session).logout(credentials.credentials)
    return {"message": "Logged out"}


@router.post("/reset-password")
async def reset_password_controller(session: DBSessionDep) -> dict:
    await AuthService(session).reset_password()
    return {
        "message": "If an account exists, a password reset link will be sent to the provided email"
    }


# 8-13
@router.get("/oauth/github/login", status_code=status.HTTP_307_TEMPORARY_REDIRECT)
def oauth_github_login_controller(request: Request) -> RedirectResponse:
    state = secrets.token_urlsafe(16)
    request.session[OAUTH_STATE_KEY] = state  # the same value that goes in the URL
    query = urlencode(
        {
            "client_id": settings.github_client_id,
            "scope": "user",
            "state": state,
            "redirect_uri": str(request.url_for("oauth_github_callback_controller")),
        }
    )
    return RedirectResponse(url=f"https://github.com/login/oauth/authorize?{query}")


# 8-16. pop: a state is good for one callback only
def check_csrf_state(request: Request, state: str) -> None:
    expected = request.session.pop(OAUTH_STATE_KEY, None)
    if not expected or not secrets.compare_digest(state, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bad request")


# Route-level dependencies run before the endpoint's own, so the state is checked before the
# code is sent to GitHub.
@router.get("/oauth/github/callback", dependencies=[Depends(check_csrf_state)])
async def oauth_github_callback_controller(
    github_user: GitHubUserDep, session: DBSessionDep
) -> RedirectResponse:
    access_token = await AuthService(session).authenticate_github_user(github_user)
    response = RedirectResponse(url=settings.frontend_url)
    # shortcut: nothing reads this cookie yet. get_current_user takes only the Authorization header
    # and client.py runs on another origin; accept the cookie there (with CSRF care) to finish it.
    response.set_cookie(key="access_token", value=access_token, httponly=True, samesite="lax")
    return response
