# Chapter 7's conversation schemas (7-5, plus MessageOut), the user schemas (8-3) and the token
# schemas (8-4, plus the TokenUpdate that 8-8 and 8-9 import but the book never defines).

import uuid
from datetime import datetime
from typing import Annotated

from pydantic import UUID4, AfterValidator, BaseModel, ConfigDict, Field


class ConversationBase(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    title: str
    model_type: str


class ConversationCreate(ConversationBase):
    pass


class ConversationUpdate(ConversationBase):
    pass


class ConversationOut(ConversationBase):
    id: int
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_id: int
    prompt_content: str
    response_content: str
    created_at: datetime


# 8-3, without the book's @validate_call: AfterValidator already hands these a str
def validate_username(value: str) -> str:
    if not value.isalnum():
        raise ValueError("Username must be alphanumeric")
    return value


def validate_password(value: str) -> str:
    validations = [
        (
            lambda v: any(char.isdigit() for char in v),
            "Password must contain at least one digit",
        ),
        (
            lambda v: any(char.isupper() for char in v),
            "Password must contain at least one uppercase letter",
        ),
        (
            lambda v: any(char.islower() for char in v),
            "Password must contain at least one lowercase letter",
        ),
        # bcrypt reads at most 72 bytes and bcrypt 5 raises past that; 64 non-ASCII chars can exceed it
        (
            lambda v: len(v.encode("utf-8")) <= 72,
            "Password must be at most 72 bytes",
        ),
    ]
    for condition, error_message in validations:
        if not condition(value):
            raise ValueError(error_message)
    return value


ValidUsername = Annotated[
    str, Field(min_length=3, max_length=20), AfterValidator(validate_username)
]
ValidPassword = Annotated[
    str, Field(min_length=8, max_length=64), AfterValidator(validate_password)
]


class UserBase(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    username: ValidUsername
    is_active: bool = True
    role: str = "USER"


# Registration takes only these two. The book's UserCreate inherits role and is_active from
# UserBase, so a client could send "role": "ADMIN" and promote themselves.
class UserCreate(BaseModel):
    username: ValidUsername
    password: ValidPassword


class UserInDB(UserBase):
    hashed_password: str


class UserOut(UserBase):
    id: UUID4
    created_at: datetime
    updated_at: datetime


# 8-4
class TokenBase(BaseModel):
    user_id: uuid.UUID
    expires_at: datetime
    is_active: bool = True
    ip_address: str | None = None


class TokenCreate(TokenBase):
    pass


class TokenUpdate(BaseModel):
    is_active: bool | None = None


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "Bearer"  # noqa: S105 - a scheme name, not a password
