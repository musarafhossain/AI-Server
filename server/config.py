import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)
# Settings of the removed in-process llama.cpp provider (T13A): warned about and ignored.
OBSOLETE_LLM_KEYS = ('llm_path', 'llm_gpu_layers')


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
    llm_provider: Literal['ollama'] = 'ollama'      # Ollama is the only LLM provider (T13A)
    ollama_url: str = 'http://127.0.0.1:11434'
    llm_model: str = "gemma3:4b"
    llm_context: int = Field(default=16384, ge=4096, le=32768)
    llm_keep_alive: int | str = -1
    # Whisper budget: each live session or file transcription holds one slot.
    slots: int = Field(default=1, ge=1, le=64)
    # Separate LLM budget (chat + notes) so LLM jobs never wait behind a long live session.
    # 0 folds LLM jobs back into the shared Whisper slots (the old behaviour).
    llm_slots: int = Field(default=1, ge=0, le=16)
    # Concurrent live sessions the persistent Whisper worker time-slices (round-robin partials).
    # Used only when the worker multiplexes (not low-VRAM); otherwise live sessions share `slots`.
    live_sessions: int = Field(default=4, ge=1, le=64)
    queue_limit: int = Field(default=10000, ge=1)
    per_user_limit: int = Field(default=100, ge=1)
    # Server-side job priorities by kind (lower is claimed first); overrides jobs/policy.py DEFAULT_PRIORITIES.
    # Clients cannot set a priority. Example: {"notes": 30}.
    job_priorities: dict[str, int] = Field(default_factory=dict)
    max_live_connections: int = Field(default=200, ge=1)
    max_uploads: int = Field(default=4, ge=1)
    max_upload_bytes: int = Field(default=512 * 1024 * 1024, ge=1)
    min_free_bytes: int = Field(default=2 * 1024**3, ge=0)
    job_timeout: int = Field(default=7200, ge=1)
    live_seconds: int = Field(default=1800, ge=1)
    live_idle_seconds: int = Field(default=60, ge=1)
    live_reconnect_grace_sec: float = Field(default=30, ge=0)   # /v1/ai live: detached session survives this long
    live_buffer_frames: int = Field(default=32, ge=1)           # /v1/ai live: per-session packet buffer bound
    retention_hours: int = Field(default=24, ge=1)
    # T06 temporary artifact storage (chunked uploads). AdonisJS keeps the permanent originals.
    blob_max_bytes: int = Field(default=2 * 1024**3, ge=1)          # largest single artifact
    blob_chunk_bytes: int = Field(default=8 * 1024**2, ge=1024)     # largest chunk (bounds memory per request)
    blob_quota_bytes: int = Field(default=50 * 1024**3, ge=1)       # all reserved + committed artifacts
    blob_owner_quota_bytes: int = Field(default=10 * 1024**3, ge=1)
    blob_max_uploads: int = Field(default=16, ge=1)                 # concurrent open uploads, all owners
    blob_owner_max_uploads: int = Field(default=4, ge=1)
    blob_upload_ttl: int = Field(default=3600, ge=60)               # idle open upload is abandoned after this
    blob_artifact_ttl: int = Field(default=24 * 3600, ge=60)        # unpinned committed artifact kept this long
    # T07 multiplexed /v1/ai socket and T05a EventHub bounds.
    ai_max_connections: int = Field(default=8, ge=1)                # trusted backend sockets at once
    ai_max_inflight: int = Field(default=32, ge=1)                  # concurrent commands per socket
    ai_max_subscriptions: int = Field(default=512, ge=1)            # job subscriptions per socket
    ai_max_message_bytes: int = Field(default=8 * 1024**2, ge=4096) # largest JSON control frame (notes need ~6 MiB)
    ai_queue_bytes: int = Field(default=32 * 1024**2, ge=65536)     # queued outgoing bytes per socket
    ai_result_chunk_bytes: int = Field(default=256 * 1024, ge=1024) # largest result page
    events_max_bytes: int = Field(default=64 * 1024**2, ge=1024**2) # retained event history, all jobs
    events_scoped_per_owner: int = Field(default=8, ge=1)
    # T10 LLM token streaming (text_delta events). Deltas are batched: flushed at this many
    # characters or after this many milliseconds, whichever comes first. Streamed text per job is
    # bounded; past the cap the stream is marked truncated and the final result stays authoritative.
    llm_stream: bool = True
    llm_stream_batch_chars: int = Field(default=256, ge=1, le=65536)
    llm_stream_interval_ms: int = Field(default=100, ge=10, le=5000)
    llm_stream_max_chars: int = Field(default=131072, ge=1024, le=4 * 1024**2)
    # T11 LLM progress events: phase changes publish at once; counter updates at most once per interval.
    llm_progress: bool = True
    llm_progress_interval_ms: int = Field(default=500, ge=50, le=10000)
    # T12 resource-aware admission. One memory budget (Apple unified memory = RAM + GPU). None = detect
    # from host metrics (psutil, optional); if metrics are unavailable the conservative fallback is used.
    resource_admission: bool = True
    resource_memory_budget_mb: int | None = Field(default=None, ge=512)
    resource_fallback_budget_mb: int = Field(default=8192, ge=512)
    resource_reserve_mb: int = Field(default=3072, ge=0)            # left for OS, Node/Adonis, buffers
    # Estimated peak working set per running job of a kind (MB). Models already resident in a persistent
    # worker are charged through resource_model_costs_mb once, not per job.
    resource_job_costs_mb: dict[str, int] = Field(default_factory=lambda: {
        'live': 384, 'transcription': 1536, 'diarization': 2048, 'merge': 128, 'llm': 1024, 'notes': 1024})
    resource_model_costs_mb: dict[str, int] = Field(default_factory=dict)
    # T13C dedicated accelerator memory. Used only on non-unified hosts with a non-CPU device and a known VRAM
    # size (configured, or probed with nvidia-smi when present). Apple silicon charges VRAM costs to the single
    # unified budget once; without VRAM telemetry they are charged to host RAM (conservative).
    resource_vram_budget_mb: int | None = Field(default=None, ge=256)
    resource_vram_reserve_mb: int = Field(default=1024, ge=0)
    resource_job_vram_costs_mb: dict[str, int] = Field(default_factory=dict)
    resource_model_vram_costs_mb: dict[str, int] = Field(default_factory=dict)
    resource_vram_probe: bool = True
    resource_vram_probe_interval_sec: float = Field(default=10, ge=1)
    resource_max_live_sessions: int | None = Field(default=None, ge=1)   # global; None = live_sessions
    resource_max_queued: int = Field(default=1000, ge=1)            # queued jobs across all owners
    resource_pressure_high: float = Field(default=0.90, gt=0, le=1)  # stop admitting non-live work above
    resource_pressure_low: float = Field(default=0.80, gt=0, le=1)   # resume below (hysteresis)
    resource_cpu_high: float = Field(default=0.95, gt=0, le=1)
    resource_starvation_sec: float = Field(default=120, ge=1)       # oldest queued job blocks bypassing
    resource_metrics_interval_sec: float = Field(default=2, ge=0.1)
    resource_drain_timeout_sec: float = Field(default=30, ge=0)
    model_idle_evict_sec: float = Field(default=0, ge=0)            # 0 = never evict idle models

    @model_validator(mode='before')
    @classmethod
    def reject_obsolete_llm_config(cls, value):
        """llama.cpp was removed: never fall back to another provider or model silently."""
        if not isinstance(value, dict):
            return value
        if value.get('llm_provider') == 'llama_cpp':
            raise ValueError("llm_provider 'llama_cpp' was removed; set llm_provider to 'ollama' and "
                             "llm_model to an Ollama model tag (e.g. 'gemma3:4b') pulled with `ollama pull`")
        obsolete = [key for key in OBSOLETE_LLM_KEYS if key in value]
        if obsolete:
            logger.warning('Ignoring obsolete llama.cpp settings %s; Ollama serves llm_model=%r',
                           ', '.join(obsolete), value.get('llm_model', 'gemma3:4b'))
            value = {k: v for k, v in value.items() if k not in OBSOLETE_LLM_KEYS}
        return value

    @classmethod
    def load(cls):
        import os
        return cls.model_validate_json(Path(os.getenv("SERVER_CONFIG", ROOT / "runtime/config.json")).read_text())
