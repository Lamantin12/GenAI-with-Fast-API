# Chapter 7's examples 7-10 and 7-16; conversations now belong to a user.
# 7-10 subclasses ConversationRepository; this composes the repositories instead, so the service
# depends on their interface and not their internals (see chapter_07/README.md).
import uuid

from entities import Conversation, Message
from repositories.conversations import ConversationRepository
from repositories.messages import MessageRepository
from schemas import ConversationCreate
from sqlalchemy.ext.asyncio import AsyncSession
from stream import chat_client


class ConversationService:
    def __init__(self, session: AsyncSession) -> None:
        self.conversations = ConversationRepository(session)
        self.messages = MessageRepository(session)

    # 7-10
    async def list_messages(self, conversation_id: int) -> list[Message]:
        return await self.messages.list_for_conversation(conversation_id)

    # 7-16: the first prompt names the conversation
    async def create_conversation(self, initial_prompt: str, user_id: uuid.UUID) -> Conversation:
        completion = await chat_client.aclient.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "Suggest a title for the conversation based on the user prompt",
                },
                {"role": "user", "content": initial_prompt},
            ],
            model=chat_client.model,
        )
        title = completion.choices[0].message.content
        return await self.conversations.create(
            ConversationCreate(title=title, model_type=chat_client.model), user_id
        )
