"""
Application configuration management using Pydantic Settings.
Reads environment variables from .env file with fallback defaults.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Application Info
    APP_NAME: str = "Agentic Financial Risk Assistant"
    DEBUG: str = "True"

    # Server Binding
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # LLM Settings
    OPENAI_API_KEY: str
    LLM_MODEL: str = "gpt-4o-mini"

    # Redis Settings
    REDIS_URL: str = "redis://localhost:6379"

    # Enable reading from .env file automatically
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


# Global settings object
settings = Settings()