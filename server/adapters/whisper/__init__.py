"""Whisper transcription adapter.

worker.py is a standalone script (it imports from the repo's src/) and is not imported here.
"""
from .engine import Transcriber, WhisperEngine

__all__ = ['Transcriber', 'WhisperEngine']
