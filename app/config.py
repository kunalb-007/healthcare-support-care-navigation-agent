"""
app/config.py
-------------
Centralized application configuration loaded from environment variables.

Provides a single validated configuration source for the application.
Fails fast at startup on critical missing values.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """
    Application settings loaded from environment variables.

    Plain class intentionally — Pydantic BaseSettings would add startup
    overhead without meaningful benefit for this project's complexity.
    validate() provides the same fail-fast guarantee at startup.
    """

    # ------------------------------------------------------------------
    # LLM — Groq provider via OpenAI-compatible API
    # ------------------------------------------------------------------
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b"
                               )
    # ------------------------------------------------------------------
    # Neo4j
    # ------------------------------------------------------------------
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")          # fixed: was NEO4J_USERNAME
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "password")

    # ------------------------------------------------------------------
    # Auth — JWT
    # ------------------------------------------------------------------
    jwt_secret_key: str = os.getenv("JWT_SECRET_KEY", "")
    jwt_algorithm: str = "HS256"
    jwt_expiry_minutes: int = int(os.getenv("JWT_EXPIRY_MINUTES", "60"))

    # ------------------------------------------------------------------
    # Agent behaviour
    # ------------------------------------------------------------------
    max_agent_turns: int = int(os.getenv("MAX_AGENT_TURNS", "10"))

    # ------------------------------------------------------------------
    # CORS — comma-separated list of allowed origins
    # Defaults to localhost dev; MUST be restricted in production.
    # ------------------------------------------------------------------
    allowed_origins_raw: str = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")

    @property
    def allowed_origins(self) -> list[str]:
        """Return allowed origins as a list."""
        return [o.strip() for o in self.allowed_origins_raw.split(",") if o.strip()]

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    def validate(self) -> None:
        """
        Raise ValueError for critical missing configuration.
        Called at application startup for fail-fast behaviour.
        """
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Copy .env.example to .env and add your Groq API key."
            )
        if not self.jwt_secret_key:
            raise ValueError(
                "JWT_SECRET_KEY is not set. "
                "Generate one with: python -c \"import secrets; print(secrets.token_hex(32))\""
            )
        if not self.neo4j_password or self.neo4j_password == "password":
            logging.getLogger(__name__).warning(
                "NEO4J_PASSWORD appears to be the default value. "
                "Set a strong password for any non-local environment."
            )


# Single shared instance — imported by all modules
settings = Settings()