# The UserService that 8-10 imports from services.users but the book never defines. It only
# queries, so it lives with the repositories.
# shortcut: only the two methods AuthService calls, so not a full Repository; subclass
# interfaces.Repository once users need list/update/delete (disable, delete account).
from entities import User
from schemas import UserInDB
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


class UserRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_username(self, username: str) -> User | None:
        result = await self.session.execute(select(User).where(User.username == username))
        return result.scalars().first()

    async def create(self, user: UserInDB) -> User:
        new_user = User(**user.model_dump())
        self.session.add(new_user)
        await self.session.commit()
        await self.session.refresh(new_user)
        return new_user
