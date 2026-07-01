from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration shared by the API, trainers, and live engine."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    trading_symbols: str = Field(default="AAPL,MSFT,NVDA", alias="TRADING_SYMBOLS")
    model_artifact_path: Path = Field(
        default=Path("artifacts/directional_ensemble.joblib"),
        alias="MODEL_ARTIFACT_PATH",
    )
    buy_threshold: float = Field(default=0.62, alias="BUY_THRESHOLD")
    sell_threshold: float = Field(default=0.38, alias="SELL_THRESHOLD")
    max_feature_cache_rows: int = Field(default=512, alias="MAX_FEATURE_CACHE_ROWS")
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    postgres_dsn: str = Field(
        default="postgresql://trader:trader@localhost:5432/trading",
        alias="POSTGRES_DSN",
    )

    @property
    def symbols(self) -> list[str]:
        return [symbol.strip().upper() for symbol in self.trading_symbols.split(",") if symbol.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

