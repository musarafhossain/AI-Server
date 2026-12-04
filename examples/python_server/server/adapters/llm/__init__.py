"""Language model adapter (Ollama over HTTP) and the notes flow."""
from .errors import LLMError
from .model import LanguageModel, Ollama, create_language_model

__all__ = ['LLMError', 'LanguageModel', 'Ollama', 'create_language_model']
