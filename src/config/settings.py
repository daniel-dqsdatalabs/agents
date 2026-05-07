from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_PATH = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings with comprehensive LLM provider configurations"""

    model_config = SettingsConfigDict(
        env_file=BASE_PATH / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # =============================================================================
    # LLM Provider Configuration
    # =============================================================================

    llm_temperature: float = 0.7
    llm_model: str = "QWEN35"

    llm_base_url: str = Field(alias="BASE_URL_OPENAI", default="")
    llm_api_key: str = Field(alias="OPENAI_API_KEY", default="")
    llm_firecrawl_api_key: str = Field(alias="FIRECRAWL_API_KEY", default="")

    # =============================================================================
    # Pushover Configuration
    # =============================================================================

    pushover_base_url: str = Field(alias="PUSHOVER_BASE_URL", default="")
    pushover_user_key: str = Field(alias="PUSHOVER_USER_KEY", default="")
    pushover_app_token: str = Field(alias="PUSHOVER_APP_TOKEN", default="")

    # =============================================================================
    # MCP Configuration
    # =============================================================================

    mcp_timeout: int = 30
    max_concurrent_tools: int = 5
    mcp_docker_timeout: int = 60

    # =============================================================================
    # Logging Configuration
    # =============================================================================

    log_level: str = "INFO"
    datefmt: str = "%Y-%m-%d %H:%M:%S"
    log_file: Path = BASE_PATH / "logs/llm.log"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # =============================================================================
    # Configuration Validation
    # =============================================================================

    @field_validator(
        "llm_api_key",
        "llm_base_url",
        "llm_firecrawl_api_key",
        "pushover_base_url",
        "pushover_user_key",
        "pushover_app_token",
    )
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        """Strip whitespace from the value"""
        return v.strip() if v else v


settings = Settings()
