from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from pydantic_settings import BaseSettings, SettingsConfigDict

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = ""
    gemini_api_key: str = ""
    vault_path: str = ""
    agent_keys: str = ""
    viewer_token: str = ""


def connect() -> psycopg.Connection:
    """Open a connection with the pgvector type registered."""
    url = Settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not set (copy .env.example to .env)")
    conn = psycopg.connect(url)
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA_PATH.read_text())
    conn.commit()
