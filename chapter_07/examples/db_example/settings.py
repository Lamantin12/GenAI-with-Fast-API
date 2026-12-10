# The AppSettings that 7-13 imports, in the chapter 4 shape (chapter_04/examples/04_pydantic.py).
# Set DATABASE_URL in .env to point somewhere other than the 7-1 container (postgres.sh, host port 5433).
from typing import Annotated

from dotenv import find_dotenv
from pydantic import Field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    # find_dotenv walks up to the repo-root .env; extra="ignore" because its other keys are not ours
    model_config = SettingsConfigDict(env_file=find_dotenv(), extra="ignore")

    pg_dsn: Annotated[
        PostgresDsn,
        Field(
            alias="DATABASE_URL",
            default="postgresql+psycopg://fastapi:mysecretpassword@localhost:5433/backend_db",
        ),
    ]
