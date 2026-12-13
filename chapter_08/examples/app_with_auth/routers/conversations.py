# Chapter 7's conversation routes (7-9, 7-10), now per user.
# get_conversation is the hybrid check of 8-21, cut to the two rules this app has data for:
# an ADMIN sees every conversation (RBAC), everyone else only their own (ownership, the ReBAC
# idea). 8-21's Team and Resource models do not exist here.
# Paths use {conversation_id}, not the book's {id}: get_conversation takes conversation_id, so
# with {id} FastAPI would ask for it again as a query parameter.
from typing import Annotated

from database import DBSessionDep
from dependencies.auth import CurrentUserDep, is_admin
from entities import Conversation
from fastapi import APIRouter, Depends, HTTPException, status
from repositories.conversations import ConversationRepository
from schemas import ConversationCreate, ConversationOut, ConversationUpdate, MessageOut
from services.conversations import ConversationService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


async def get_conversation(
    conversation_id: int, user: CurrentUserDep, session: DBSessionDep
) -> Conversation:
    conversation = await ConversationRepository(session).get(conversation_id)
    # 404, not 403, for someone else's conversation: no hint that the id exists
    if not conversation or (user.role != "ADMIN" and conversation.user_id != user.id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    return conversation


GetConversationDep = Annotated[Conversation, Depends(get_conversation)]


@router.get("")
async def list_conversations_controller(
    user: CurrentUserDep, session: DBSessionDep, skip: int = 0, take: int = 100
) -> list[ConversationOut]:
    conversations = await ConversationRepository(session).list(skip, take, user_id=user.id)
    return [ConversationOut.model_validate(c) for c in conversations]


# 8-19. Declared before /{conversation_id}, which would otherwise try to parse "all" as an id.
@router.get("/all", dependencies=[Depends(is_admin)])
async def list_all_conversations_controller(
    session: DBSessionDep, skip: int = 0, take: int = 100
) -> list[ConversationOut]:
    conversations = await ConversationRepository(session).list(skip, take)
    return [ConversationOut.model_validate(c) for c in conversations]


@router.get("/{conversation_id}")
async def get_conversation_controller(
    conversation: GetConversationDep,
) -> ConversationOut:
    return ConversationOut.model_validate(conversation)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_conversation_controller(
    conversation: ConversationCreate, user: CurrentUserDep, session: DBSessionDep
) -> ConversationOut:
    new_conversation = await ConversationRepository(session).create(conversation, user.id)
    return ConversationOut.model_validate(new_conversation)


@router.put("/{conversation_id}", status_code=status.HTTP_202_ACCEPTED)
async def update_conversation_controller(
    conversation: GetConversationDep,
    updated_conversation: ConversationUpdate,
    session: DBSessionDep,
) -> ConversationOut:
    updated = await ConversationRepository(session).update(conversation.id, updated_conversation)
    return ConversationOut.model_validate(updated)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation_controller(
    conversation: GetConversationDep, session: DBSessionDep
) -> None:
    await ConversationRepository(session).delete(conversation.id)


# 7-10
@router.get("/{conversation_id}/messages")
async def list_conversation_messages_controller(
    conversation: GetConversationDep,
    session: DBSessionDep,
) -> list[MessageOut]:
    messages = await ConversationService(session).list_messages(conversation.id)
    return [MessageOut.model_validate(m) for m in messages]
