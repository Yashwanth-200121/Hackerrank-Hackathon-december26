"""Runtime configuration (12-factor style: environment / code/.env, never hardcoded secrets)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(CODE_DIR / ".env"), env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["anthropic", "openai", "google", "offline"] = "anthropic"

    anthropic_reasoning_model: str = "claude-sonnet-5-5"
    anthropic_vision_model: str = "claude-sonnet-5-5"
    openai_reasoning_model: str = "gpt-4.1"
    openai_vision_model: str = "gpt-4.1"
    google_reasoning_model: str = "gemini-2.5-flash"
    google_vision_model: str = "gemini-2.5-flash"

    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    google_api_key: Optional[str] = None

    max_workers: int = 6
    llm_temperature: float = 0.0
    llm_max_retries: int = 4
    llm_max_output_tokens: int = 4096

    price_input_per_mtok: Optional[float] = None
    price_output_per_mtok: Optional[float] = None

    dataset_dir: Path = REPO_ROOT / "dataset"
    output_csv: Path = REPO_ROOT / "output.csv"
    traces_dir: Path = CODE_DIR / "traces"
    cache_dir: Path = CODE_DIR / ".cache"
    evaluation_dir: Path = CODE_DIR / "evaluation"

    # Video inspection: frames sampled per clip for the vision model.
    video_frames: int = 6

    def model_for(self, role: Literal["reasoning", "vision"]) -> str:
        return getattr(self, f"{self.llm_provider}_{role}_model", "offline")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
