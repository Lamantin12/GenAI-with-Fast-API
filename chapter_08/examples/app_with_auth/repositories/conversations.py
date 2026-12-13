# Chapter 7's example 7-8, without the book's `async with self.session.begin():` blocks. SQLAlchemy 2 refuses
# a refresh after a commit inside such a block, and a block that closes around a read expires the
# object it just loaded. The session begins a transaction by itself on first use.
import uuid

from entities import Conversation
from repositories.interfaces import Repository
from schemas import ConversationCreate, ConversationUpdate
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


class ConversationRepository(Repository):
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # user_id=None lists everyone's: the admin view
    async def list(
        self, skip: int, take: int, user_id: uuid.UUID | None = None
    ) -> list[Conversation]:
        query = select(Conversation).offset(skip).limit(take)
        if user_id is not None:
            query = query.where(Conversation.user_id == user_id)
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def get(self, conversation_id: int) -> Conversation | None:
        result = await self.session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        return result.scalars().first()

    async def create(self, conversation: ConversationCreate, user_id: uuid.UUID) -> Conversation:
        new_conversation = Conversation(**conversation.model_dump(), user_id=user_id)
        self.session.add(new_conversation)
        await self.session.commit()
        await self.session.refresh(new_conversation)
        return new_conversation

    async def update(
        self, conversation_id: int, updated_conversation: ConversationUpdate
    ) -> Conversation | None:
        conversation = await self.get(conversation_id)
        if not conversation:
            return None
        for key, value in updated_conversation.model_dump().items():
            setattr(conversation, key, value)
        await self.session.commit()
        await self.session.refresh(conversation)
        return conversation

    async def delete(self, conversation_id: int) -> None:
        conversation = await self.get(conversation_id)
        if not conversation:
            return
        await self.session.delete(conversation)
        await self.session.commit()
