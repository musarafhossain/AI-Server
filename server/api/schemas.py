"""Request bodies and query options accepted by the HTTP and WebSocket API."""
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class TranscriptionOptions(BaseModel):
    language: str | None = Field(default=None, pattern=r'^[a-z]{2,3}$')
    diarize: bool = True
    num_speakers: int | None = Field(default=None, ge=1, le=32)

    @field_validator('language', mode='before')
    @classmethod
    def normalize_language(cls, value):
        if isinstance(value, str):
            value = value.strip().lower()
            return None if value == 'auto' else value
        return value


IDENTIFIER = r'^[A-Za-z0-9._:-]{1,128}$'
MAX_ATTEMPT = 1_000_000
JOB_ID = r'^[A-Za-z0-9_-]{1,64}$'


class DiarizationRequest(BaseModel):
    """Diarizes the words and audio of a completed transcription job of the same owner."""
    source_job_id: str = Field(pattern=JOB_ID)
    num_speakers: int | None = Field(default=None, ge=1, le=32)


class MergeRequest(BaseModel):
    """Merges a completed diarization with its transcription. transcription_job_id defaults to the
    transcription the diarization was made from."""
    diarization_job_id: str = Field(pattern=JOB_ID)
    transcription_job_id: str | None = Field(default=None, pattern=JOB_ID)


class ArtifactUpload(BaseModel):
    """Starts a resumable artifact upload: the exact size and SHA-256 are declared up front and verified at commit."""
    size: int = Field(ge=1)
    sha256: str = Field(pattern=r'^[0-9a-fA-F]{64}$')
    meeting_id: str | None = Field(default=None, pattern=IDENTIFIER)


class JobIdentity(BaseModel):
    """Optional job identity sent beside a request. The owner is never part of it: it comes from authentication."""
    meeting_id: str | None = Field(default=None, pattern=IDENTIFIER)
    session_id: str | None = Field(default=None, pattern=IDENTIFIER)
    workflow_id: str | None = Field(default=None, pattern=IDENTIFIER)
    stage: str | None = Field(default=None, pattern=IDENTIFIER)
    attempt: int = Field(default=0, ge=0, le=MAX_ATTEMPT)
    idempotency_key: str | None = Field(default=None, pattern=IDENTIFIER)

    @model_validator(mode='after')
    def attempt_needs_scope(self):
        # Attempts are compared per (owner, meeting_id, stage); without both there is nothing to compare.
        if self.attempt and not (self.meeting_id and self.stage):
            raise ValueError('attempt requires meeting_id and stage')
        return self

    def store_fields(self):
        return self.model_dump()


class Message(BaseModel):
    role: Literal['system', 'user', 'assistant']
    content: str = Field(min_length=1, max_length=16000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=1024, ge=1, le=4096)
    temperature: float = Field(default=.7, ge=0, le=2)
    use_gpu: bool = True
    context_size: int = Field(default=16384, ge=4096, le=32768)

    @model_validator(mode='after')
    def bounded_prompt(self):
        if sum(len(m.content) for m in self.messages) > 16000:
            raise ValueError('Total prompt must be at most 16000 characters')
        return self


class NotesRequest(BaseModel):
    """Notes from transcript text (e.g. a finalized transcript AdonisJS stored) or from a completed merge job of
    the same owner (source_job_id). Exactly one of the two."""
    transcript: str | None = Field(default=None, min_length=1, max_length=1000000)
    source_job_id: str | None = Field(default=None, pattern=JOB_ID)
    language: str = Field(default='auto', min_length=1, max_length=80)
    template: str | None = Field(default=None, max_length=8000)
    max_tokens: int = Field(default=2048, ge=1, le=4096)
    temperature: float = Field(default=.3, ge=0, le=2)
    use_gpu: bool = True
    context_size: int = Field(default=16384, ge=4096, le=32768)

    @field_validator('language')
    @classmethod
    def validate_language(cls, value):
        value = value.strip()
        if not value or not any(c.isalpha() for c in value) or not all(
            c.isalnum() or c in " -_()'" or unicodedata.category(c).startswith('M')
            for c in value
        ):
            raise ValueError('Use a language name, language code, or auto')
        return 'auto' if value.casefold() == 'auto' else value

    @model_validator(mode='after')
    def one_source(self):
        if (self.transcript is None) == (self.source_job_id is None):
            raise ValueError('Give exactly one of transcript or source_job_id')
        return self
