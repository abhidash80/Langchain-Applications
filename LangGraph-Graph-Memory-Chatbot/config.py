"""Settings loaded from the .env file that sits next to this module."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).with_name(".env")

# Chat models on Groq that support tool calling. The first one is the default.
PREFERRED_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
# A small, fast model is enough to pull facts out of one message.
DEFAULT_EXTRACTION_MODEL = "openai/gpt-oss-20b"


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str
    tavily_api_key: str
    extraction_model: str


def load_settings() -> Settings:
    # override=True so this folder's .env wins over variables already in the shell.
    load_dotenv(ENV_FILE, override=True)

    required = ["GROQ_API_KEY", "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"]
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError(f"Add {', '.join(missing)} to {ENV_FILE}")

    return Settings(
        groq_api_key=os.environ["GROQ_API_KEY"].strip(),
        neo4j_uri=os.environ["NEO4J_URI"].strip(),
        neo4j_username=os.environ["NEO4J_USERNAME"].strip(),
        neo4j_password=os.environ["NEO4J_PASSWORD"].strip(),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        extraction_model=os.getenv("EXTRACTION_MODEL", "").strip() or DEFAULT_EXTRACTION_MODEL,
    )
