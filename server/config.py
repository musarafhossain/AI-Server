from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    data_dir: Path = ROOT / "runtime"
    api_key: str = Field(min_length=32)
    engine: Path
    models: Path
    final_model: str = "whisper-large-v3"
    live_model: str = "whisper-large-v3-turbo"
    device: str = "auto"
    preload_models: bool = True
    worker_python: Path | None = None
    llm_provider: Literal['ollama', 'llama_cpp'] = 'ollama'
    ollama_url: str = 'http://127.0.0.1:11434'
    llm_model: str = "gemma3:4b"
    llm_path: Path | None = None
    llm_context: int = Field(default=16384, ge=4096, le=32768)
    llm_gpu_layers: int = Field(default=-1, ge=-1)
    llm_keep_alive: int | str = -1
    # Shared budget: a live session, file transcription or LLM request costs one slot.
    slots: int = Field(default=1, ge=1, le=64)
    queue_limit: int = Field(default=10000, ge=1)
    per_user_limit: int = Field(default=100, ge=1)
    max_live_connections: int = Field(default=200, ge=1)
    max_uploads: int = Field(default=4, ge=1)
    max_upload_bytes: int = Field(default=512 * 1024 * 1024, ge=1)
    min_free_bytes: int = Field(default=2 * 1024**3, ge=0)
    job_timeout: int = Field(default=7200, ge=1)
    live_seconds: int = Field(default=1800, ge=1)
    live_idle_seconds: int = Field(default=60, ge=1)
    retention_hours: int = Field(default=24, ge=1)

    @model_validator(mode='before')
    @classmethod
    def preserve_existing_gguf_config(cls, value):
        if isinstance(value, dict) and 'llm_provider' not in value and value.get('llm_path'):
            return {**value, 'llm_provider': 'llama_cpp'}
        return value

    @classmethod
    def load(cls):
        import os
        return cls.model_validate_json(Path(os.getenv("SERVER_CONFIG", ROOT / "runtime/config.json")).read_text())
