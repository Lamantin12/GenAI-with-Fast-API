# The MessageRepository that 7-15 imports but the book never defines.
# shortcut: only the two methods 7-10 and 7-15 call, so not a full Repository; subclass
# interfaces.Repository once messages need get/update/delete.
from entities import Message
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


class MessageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_for_conversation(self, conversation_id: int) -> list[Message]:
        result = await self.session.execute(
            select(Message).where(Message.conversation_id == conversation_id)
        )
        return list(result.scalars().all())

    async def create(self, message: Message) -> Message:
        self.session.add(message)
        await self.session.commit()
        await self.session.refresh(message)
        return message
