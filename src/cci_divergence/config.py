"""Central application settings.

Secrets are read from environment variables and must never be committed.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CCI Divergence Research"
    database_url: str = "sqlite:///./cci_research.db"
    log_level: str = "INFO"
    bybit_api_key: str = ""
    bybit_api_secret: str = ""
    telegram_bot_token: str = ""
    allowed_user_ids: str = ""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
