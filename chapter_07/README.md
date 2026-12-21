# Chapter 7 — Integrating Databases into AI Services

`pp. 247–280` · *Building Generative AI Services with FastAPI* · Alireza Parandeh, O'Reilly 2025

Postgres, SQLAlchemy 2.0 async, and Alembic, arranged so the route handler never sees a query.
The two parts worth carrying elsewhere: `create_all` does not survive a schema change, and you
cannot write a stream to a database until the stream has finished.

## What the chapter argues

It opens by arguing *against* a database, which is the right instinct. Nine cases where you do
not need one, and they collapse into a single question: does anything have to outlive the
request? A demo image generator does not. It starts fresh, does not know who you are, shares
nothing between sessions, and can regenerate anything it loses.

What a database buys once you do need one: backup and restore, concurrent access management,
indexing, caching, and role-based access control. Those come with the engine, and rebuilding
even one of them by hand is more work than adopting the engine.

The rest is a workflow: ORM models, an async engine, a session dependency, CRUD, then the
repository and service layers to get the queries out of the controllers, then Alembic so schema
changes stop being destructive.

## Choosing a store

Every database system, SQL or not, decomposes the same way: server → database → schema → tables
or collections → rows or documents. NoSQL engines often skip the strict schema. Recognising that
shape makes each new engine cheaper to learn.

| type | model | examples | for |
| ---- | ----- | -------- | --- |
| Key-value | key → value | Redis, DynamoDB, Memcached | caching, sessions |
| Graph | nodes and edges | Neo4j, Neptune, ArangoDB | social graphs, recommendations, fraud |
| Document | documents | MongoDB, CouchDB, DocumentDB | content management, e-commerce, real-time analytics |
| Vector | high-dimensional vectors | Pinecone, Weaviate, Qdrant | RAG retrieval, image and text search |
| Wide-column | rows and columns, sparse | Cassandra, HBase, ScyllaDB | time series, logging, real-time analytics |

The chapter's worked example uses five at once: a graph store for document relationships, a
vector store for embeddings, Postgres for users and conversation history, a key-value store for
cached responses, and a document store for versioned prompt templates. Instructive as an
illustration, expensive as an architecture. Each engine is another thing to run, back up, and
reconcile.

## Setting up

```bash
# Example 7-1
docker run -p 5432:5432 \
  -e POSTGRES_USER=fastapi \
  -e POSTGRES_PASSWORD=mysecretpassword \
  -e POSTGRES_DB=backend_db \
  -e PGDATA=/var/lib/postgresql/data \
  -v "$(pwd)"/dbstorage:/var/lib/postgresql/data \
  postgres:latest
```

Three packages: **`sqlalchemy`** (toolkit and ORM), **`alembic`** (migrations, by the SQLAlchemy
authors), **`psycopg[binary]`** (the Postgres driver — psycopg 3).

An ORM maps tables to classes, columns to attributes, rows to instances, so
`SELECT * FROM users WHERE id = 1` becomes `session.query(User).filter(User.id == 1).first()`.

| ORM pros | ORM cons |
| -------- | -------- |
| abstracts database interaction | trades flexibility for developer experience |
| faster to write | its own learning curve |
| more maintainable | complex queries can be slower than hand-written SQL |
| several options — SQLAlchemy, SQLModel, Tortoise, Django ORM | debugging is harder |

## ORM models

```python
# Example 7-2, trimmed — with callable timestamp defaults
class Base(DeclarativeBase):
    pass

class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column()
    model_type: Mapped[str] = mapped_column(index=True)
    created_at: Mapped[datetime] = mapped_column(default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC)
    )

    messages: Mapped[list["Message"]] = relationship(
        "Message", back_populates="conversation", cascade="all, delete-orphan"
    )

class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    prompt_content: Mapped[str] = mapped_column()
    response_content: Mapped[str] = mapped_column()
    prompt_tokens: Mapped[int | None] = mapped_column()
    ...
    conversation: Mapped["Conversation"] = relationship(
        "Conversation", back_populates="messages"
    )
```

Mechanics worth naming:

- **`Mapped[...]` drives the column type.** `mapped_column()` reads the annotation, so
  `Mapped[int | None]` is how a column becomes nullable. No `nullable=True` needed.
- **A callable default, not a call.** `default=datetime.now(UTC)` evaluates once at import and
  stamps every row with the process start time. `default=lambda: datetime.now(UTC)` runs per
  insert. Same trap as chapter 4's Pydantic defaults, same fix. `server_default=func.now()` is
  the alternative that puts the clock in the database instead.
- **Two deletes, both needed.** `cascade="all, delete-orphan"` is SQLAlchemy cleaning up objects
  it knows about; `ondelete="CASCADE"` on the foreign key is the database doing it for rows
  SQLAlchemy never loaded.
- **`back_populates` on both sides** keeps the in-memory objects consistent without a round trip.
- **`index=True` on `model_type`** because filtering conversations by model is expected.

## Engine, session, dependency

```python
# Example 7-3, trimmed — database.py
database_url = "postgresql+psycopg://fastapi:mysecretpassword@localhost:5432/backend_db"
engine = create_async_engine(database_url, echo=True)

async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)     # prototyping only
        await conn.run_sync(Base.metadata.create_all)
```

The connection string is `<driver>://<user>:<password>@<host>/<database>`, and `echo=True` logs
every statement, which is how you find out what the ORM actually emitted.

**`init_db` as written destroys the database on every server start.** That is deliberate at the
prototyping stage and untenable the moment anyone else uses the service. Alembic replaces it
later in the chapter, and the drop should come out the day a second person runs the code. The
book hard-codes the connection string in every example and says plainly not to: chapter 4's
`BaseSettings` is where it belongs.

The session factory plus a dependency:

```python
# Example 7-4 — database.py
async_session = async_sessionmaker(
    bind=engine, class_=AsyncSession, autocommit=False, autoflush=False
)

async def get_db_session():
    async with async_session() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

DBSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
```

`autocommit=False` and `autoflush=False` mean nothing reaches the database until you say so, and
nothing gets flushed as a side effect of a query. More typing, no surprises.

`DBSessionDep` as an `Annotated` alias is the pattern to steal: every controller writes
`session: DBSessionDep` instead of repeating `Depends(get_db_session)`, and if the dependency
changes there is one place to edit.

Dependencies are cached **per request**, so several handlers and sub-dependencies in one request
share a session. Across requests they do not.

## CRUD, and API schemas separate from ORM models

```python
# Example 7-5 — schemas.py
class ConversationBase(BaseModel):
    model_config = ConfigDict(from_attributes=True)   # read attributes off ORM objects
    title: str
    model_type: str

class ConversationCreate(ConversationBase): pass
class ConversationUpdate(ConversationBase): pass
class ConversationOut(ConversationBase):
    id: int
    created_at: datetime
    updated_at: datetime
```

`from_attributes=True` is what lets `ConversationOut.model_validate(orm_object)` work. The
duplication between Pydantic and SQLAlchemy models is deliberate: the API schema and the table
schema change for different reasons and at different times. `sqlmodel` collapses them into one
class, and the chapter warns it gives up flexibility on advanced SQLAlchemy use.

The dependency that removes three copies of the same lookup:

```python
# Example 7-6, trimmed
async def get_conversation(conversation_id: int, session: DBSessionDep) -> Conversation:
    async with session.begin():
        result = await session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        conversation = result.scalars().first()
    if not conversation:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    return conversation

GetConversationDep = Annotated[Conversation, Depends(get_conversation)]
```

Get, update, and delete all need "does this exist"; one dependency answers it once and the 404
lives in one place.

Status codes the chapter insists on, and they are the conventional ones:

| operation | code |
| --------- | ---- |
| read | 200 |
| create | 201 Created |
| update | 202 Accepted |
| delete | 204 No Content, empty body |

Pagination is `.offset(skip).limit(take)`, defaulting to `take=100`. Listing without a limit is
how a service falls over the first time a table gets large.

## Repository, then service

The repository mediates between business logic and the ORM. An abstract base enforces the shape:

```python
# Example 7-7 — repositories/interfaces.py
class Repository(ABC):
    @abstractmethod
    async def list(self) -> list[Any]: ...
    @abstractmethod
    async def get(self, uid: int) -> Any: ...
    @abstractmethod
    async def create(self, record: Any) -> Any: ...
    @abstractmethod
    async def update(self, uid: int, record: Any) -> Any: ...
    @abstractmethod
    async def delete(self, uid: int) -> None: ...
```

The concrete class takes a session and owns every `select`, `add`, and `commit` for one table.
Controllers shrink to a line each:

```python
# Example 7-9, trimmed — routers/conversations.py
router = APIRouter(prefix="/conversations")

@router.get("")
async def list_conversations_controller(
    session: DBSessionDep, skip: int = 0, take: int = 100
) -> list[ConversationOut]:
    conversations = await ConversationRepository(session).list(skip, take)
    return [ConversationOut.model_validate(c) for c in conversations]
```

`APIRouter(prefix=...)` plus `app.include_router(...)` in `main.py` is how routes stop
accumulating in one file.

A **service** sits above the repository and holds business logic that spans several data
operations. The chapter builds `ConversationService` by *subclassing* `ConversationRepository`,
then closes the same section by warning against coupling services to repository implementations.
Compose instead:

```python
# services/conversations.py — composed rather than inherited
class ConversationService:
    def __init__(self, session: AsyncSession) -> None:
        self.conversations = ConversationRepository(session)
        self.messages = MessageRepository(session)

    async def list_messages(self, conversation_id: int) -> list[Message]:
        return await self.messages.list_for_conversation(conversation_id)
```

The service now depends on the repository's interface rather than its internals, which is the
whole point of having two layers. Its own guidance for the boundary: repositories do data access
and nothing else, services hold the logic, and neither hard-codes configuration.

## Migrations

```bash
alembic init alembic                                  # creates alembic/ and alembic.ini
alembic revision --autogenerate -m "Initial Migration"
alembic upgrade head
alembic downgrade -1                                  # to revert
```

Point `env.py` at the models so autogeneration has something to diff against:

```python
# alembic/env.py
from entities import Base
from settings import AppSettings

settings = AppSettings()
target_metadata = Base.metadata          # the MetaData object, not the Base class
db_url = str(settings.pg_dsn)
```

`target_metadata` must be `Base.metadata`. Given the `Base` class instead, autogenerate finds no
tables and cheerfully writes an empty migration.

Each generated file has `upgrade()` and `downgrade()` and a `revision` / `down_revision` pair
that chains them into a history. Alembic keeps an `alembic_version` table recording what has run,
so `alembic upgrade head` is idempotent.

Two rules that follow from that table:

- **Commit migration files to git** the moment they run.
- **Never edit a migration that has already been applied.** Alembic checks the version table, not
  the file contents, so your edit is silently skipped. Write a new migration.

If history and schema drift apart beyond repair: delete the files in `versions/`, truncate
`alembic_version`, and re-initialise against the existing database.

## Persisting a streamed response

A stream cannot be written to a relational database as it arrives — ACID transactions and an
open-ended stream do not fit together. Write **after** the stream completes, from a background
task.

The book's version calls `itertools.tee` on the response stream and `"".join()`s one copy into
the background task. Neither works: `tee` does not handle async iterators, and the `join` is
evaluated eagerly at `add_task` time, so it would drain the stream before the response ever
started. A generator that accumulates as it yields does work:

```python
# the shape Example 7-15 is reaching for
async def stream_and_capture(source, prompt, conversation_id, background_task):
    chunks: list[str] = []
    async for chunk in source:
        chunks.append(chunk)
        yield chunk
    background_task.add_task(store_message, prompt, "".join(chunks), conversation_id)

@app.get("/text/generate/stream")
async def stream_llm_controller(
    prompt: str,
    background_task: BackgroundTasks,
    conversation: Conversation = Depends(get_conversation),
) -> StreamingResponse:
    response_stream = ...        # LLM stream
    return StreamingResponse(
        stream_and_capture(response_stream, prompt, conversation.id, background_task)
    )
```

**The background task needs its own session.** `get_db_session` closes the request's session in
its `finally` block, which runs when the response is done — before the background task. Passing
that session through gives the task a closed connection. `store_message` should open a session
from `async_session()` itself.

This works identically for SSE and WebSocket, because the capture happens at the generator, not
at the transport.

The same trick generates a conversation title (Example 7-16): send the first prompt to the model
with a system message asking for a title, then create the conversation record with the result.

## For this repo

`examples/` holds the book's originals (7-1 … 7-16, copied verbatim from the companion repo) and
`examples/db_example/`, the same code assembled into one app. Build order:

1. **Postgres in Docker**, alongside the Qdrant container from chapter 5. Two engines, one for
   transactions and one for vectors.
2. **`entities.py`** — `Conversation` and `Message` with callable timestamp defaults. The `User`
   table arrives in chapter 8.
3. **`database.py`** — async engine, `async_sessionmaker`, `get_db_session`, `DBSessionDep`.
   Connection string from `AppSettings`, never inline.
4. **Alembic from the start**, skipping `create_all` entirely. The book's ordering exists to
   motivate migrations; there is no reason to repeat the detour.
5. **`repositories/` and `services/`**, composed rather than inherited.
6. **`routers/conversations.py`** with `APIRouter`, included from `main.py`.
7. **Streaming persistence** via the accumulating generator, with its own session.

Decision: **SQLAlchemy 2.0 async plus Alembic.** Two tools and an `env.py` to wire where Django
would have handed over one, but `create_all` cannot alter a table and this service will change
its schema.

Chapter 4 promised Prisma for auto-generated types "later in the book". This is where it would
have been, and it is not here.

---

*Study notes from* **Building Generative AI Services with FastAPI** *by Alireza Parandeh
(O'Reilly, 2025) — summarised for personal reference, with short cited excerpts. All ideas and
examples are the author's; see [Attribution](../README.md#attribution). Buy the book:
<https://buildinggenai.com>*
