"""Adapters to the external engines: Whisper and the language models."""
from .llm import LanguageModel, LLMError, Ollama, create_language_model
from .whisper import Transcriber, WhisperEngine

__all__ = [
    'LanguageModel', 'LLMError', 'Ollama', 'create_language_model',
    'Transcriber', 'WhisperEngine',
]
