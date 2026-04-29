"""Application configuration loaded from config.toml + .env."""

from __future__ import annotations

import tomllib
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


def _load_toml() -> dict:
    path = Path(__file__).resolve().parents[2] / "config.toml"
    if path.exists():
        return tomllib.loads(path.read_text(encoding="utf-8"))
    return {}


_toml = _load_toml()


class AudioConfig(BaseSettings):
    sample_rate: int = _toml.get("audio", {}).get("sample_rate", 16000)
    block_size: int = _toml.get("audio", {}).get("block_size", 480)
    vad_threshold: float = _toml.get("audio", {}).get("vad_threshold", 0.5)
    min_silence_ms: int = _toml.get("audio", {}).get("min_silence_ms", 600)
    utterance_tail_ms: int = _toml.get("audio", {}).get("utterance_tail_ms", 500)


class STTConfig(BaseSettings):
    provider: str = _toml.get("stt", {}).get("provider", "faster-whisper")
    model_size: str = _toml.get("stt", {}).get("model_size", "large-v3")
    language: str = _toml.get("stt", {}).get("language", "ru")
    device: str = _toml.get("stt", {}).get("device", "cuda")
    compute_type: str = _toml.get("stt", {}).get("compute_type", "float16")


class LLMConfig(BaseSettings):
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    provider: str = _toml.get("llm", {}).get("provider", "deepseek")
    default_model: str = _toml.get("llm", {}).get("default_model", "deepseek-chat")
    boost_model: str = _toml.get("llm", {}).get("boost_model", "deepseek-reasoner")
    max_tokens: int = _toml.get("llm", {}).get("max_tokens", 900)
    auto_trigger: bool = _toml.get("llm", {}).get("auto_trigger", True)
    auto_trigger_min_duration_s: float = _toml.get("llm", {}).get("auto_trigger_min_duration_s", 2.0)
    auto_trigger_silence_s: float = _toml.get("llm", {}).get("auto_trigger_silence_s", 1.2)
    early_suggest_first_s: float = _toml.get("llm", {}).get("early_suggest_first_s", 5.0)
    early_suggest_interval_s: float = _toml.get("llm", {}).get("early_suggest_interval_s", 4.0)

    model_config = {"env_file": ".env", "extra": "ignore"}


class DialogConfig(BaseSettings):
    max_utterances: int = _toml.get("dialog", {}).get("max_utterances", 20)
    summarize_after: int = _toml.get("dialog", {}).get("summarize_after", 20)


class UIConfig(BaseSettings):
    opacity: float = _toml.get("ui", {}).get("opacity", 0.92)
    always_on_top: bool = _toml.get("ui", {}).get("always_on_top", True)


class ContextConfig(BaseSettings):
    active_profile: str = _toml.get("context", {}).get("active_profile", "meat_exam")


class AppConfig:
    def __init__(self):
        self.audio = AudioConfig()
        self.stt = STTConfig()
        self.llm = LLMConfig()
        self.dialog = DialogConfig()
        self.ui = UIConfig()
        self.context = ContextConfig()


cfg = AppConfig()
