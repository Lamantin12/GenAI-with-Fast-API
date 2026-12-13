# The chapter 7 settings plus the secrets the book hard-codes as "your_secret_key" (8-9, 8-17)
# and "your_client_id" (8-13, 8-15). app_secret is required, in the chapter 4 shape
# (chapter_04/examples/04_pydantic.py): put APP_SECRET (32+ chars) in the repo-root .env.
# DATABASE_URL defaults to this app's own container (postgres.sh, host port 5434), not chapter 7's.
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
            default="postgresql+psycopg://fastapi:mysecretpassword@localhost:5434/auth_db",
        ),
    ]
    app_secret: Annotated[str, Field(min_length=32)]
    # only the GitHub OAuth routes need these (8-13, 8-15); the rest of the app runs without them
    github_client_id: str = ""
    github_client_secret: str = ""
    frontend_url: str = "http://localhost:8501"  # where 8-16 sends the browser: client.py


settings = AppSettings()
