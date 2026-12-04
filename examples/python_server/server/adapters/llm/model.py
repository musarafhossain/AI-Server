"""Language model adapter: Ollama over HTTP (the only LLM provider since T13A).

Ollama owns model loading, devices and memory; this adapter only speaks its /api/chat protocol.
Closing an HTTP stream does NOT prove remote inference stopped or that memory was released.
"""
import json
import logging
from typing import Protocol

import httpx

from .errors import LLMError
from .reasoning import ReasoningFilter, strip_reasoning

log = logging.getLogger(__name__)


class LanguageModel(Protocol):
    """What InferenceService needs from a language model; async start() is optional."""
    async def chat(self, payload: dict) -> dict: ...
    async def notes(self, payload: dict) -> dict: ...


def create_language_model(settings):
    """Always Ollama. Obsolete llama.cpp settings are rejected or ignored in Settings, never auto-mapped."""
    return Ollama(settings)


def _http_error(exc, model):
    """Maps an httpx failure to a structured LLMError (the raw provider text goes to the log only)."""
    if isinstance(exc, httpx.TimeoutException):
        return LLMError('llm_timeout', 'Ollama did not respond within the configured timeout')
    if isinstance(exc, httpx.ConnectError):
        return LLMError('llm_unavailable', 'Ollama is not reachable at the configured ollama_url')
    if isinstance(exc, httpx.HTTPStatusError):
        log.warning('Ollama HTTP %s: %s', exc.response.status_code, exc.response.text[:300])
        if exc.response.status_code == 404:
            return LLMError('llm_model_missing', f'Ollama model {model!r} is not installed (run: ollama pull {model})')
        return LLMError('llm_provider_error', f'Ollama returned HTTP {exc.response.status_code}')
    return LLMError('llm_interrupted', 'Connection to Ollama was interrupted; generation state is unconfirmed')


def _provider_error(text, model):
    log.warning('Ollama error: %s', text)
    if 'not found' in str(text).lower():
        return LLMError('llm_model_missing', f'Ollama model {model!r} is not installed (run: ollama pull {model})')
    return LLMError('llm_provider_error', 'Ollama reported an error; consult server logs with job ID')


class Ollama:
    """Local Ollama HTTP adapter; shares the queue budget with Whisper jobs."""
    provider_managed = True     # T12/T13A: Ollama owns residency (keep_alive); no unload confirmation exists
    supports_streaming = True   # T10: real incremental text via Ollama's NDJSON /api/chat stream
    supports_llm_progress = True    # T11: phases, call counts and Ollama-reported eval_count/eval_duration

    def __init__(self, settings):
        self.settings = settings

    async def _stream_chat(self, body, timeout, stream):
        """Streams /api/chat; forwards only visible message.content to stream.write. The `thinking` field is
        never read, and <think>...</think> spans are removed even when a tag is split across chunks."""
        s = self.settings
        parts, last, visible = [], {}, ReasoningFilter()
        try:
            async with httpx.AsyncClient(base_url=s.ollama_url, timeout=timeout, trust_env=False) as client:
                async with client.stream('POST', '/api/chat', json={'model': s.llm_model, 'stream': True,
                                                                     'keep_alive': s.llm_keep_alive, **body}) as response:
                    if response.is_error:
                        await response.aread()   # the body (Ollama's error text) is logged by _http_error
                        response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            value = json.loads(line)
                        except ValueError:
                            raise LLMError('llm_malformed_stream', 'Ollama sent an unreadable stream line') from None
                        if not isinstance(value, dict):
                            raise LLMError('llm_malformed_stream', 'Ollama sent an unexpected stream object')
                        if value.get('error'):
                            raise _provider_error(value['error'], s.llm_model)
                        text = visible.feed((value.get('message') or {}).get('content') or '')
                        if text:
                            parts.append(text)
                            stream.write(text)
                        last = value
                        if value.get('done'):
                            break
        except httpx.HTTPError as exc:
            raise _http_error(exc, s.llm_model) from exc
        if not last.get('done'):
            # The stream closed early. That does not confirm Ollama stopped generating or freed memory.
            raise LLMError('llm_interrupted', 'Ollama stream ended before completion; generation state is unconfirmed')
        text = visible.finish()
        if text:
            parts.append(text)
            stream.write(text)
        message = {k: v for k, v in (last.get('message') or {}).items() if k not in ('content', 'thinking')}
        return {**last, 'message': {'role': 'assistant', **message, 'content': ''.join(parts)}}

    async def _post_chat(self, body, timeout):
        s = self.settings
        try:
            async with httpx.AsyncClient(base_url=s.ollama_url, timeout=timeout, trust_env=False) as client:
                response = await client.post('/api/chat', json={'model': s.llm_model, 'stream': False,
                                                                 'keep_alive': s.llm_keep_alive, **body})
                response.raise_for_status()
                try:
                    value = response.json()
                except ValueError:
                    raise LLMError('llm_malformed_stream', 'Ollama sent an unreadable response') from None
        except httpx.HTTPError as exc:
            raise _http_error(exc, s.llm_model) from exc
        if not isinstance(value, dict):
            raise LLMError('llm_malformed_stream', 'Ollama sent an unexpected response object')
        if value.get('error'):
            raise _provider_error(value['error'], s.llm_model)
        message = value.get('message')
        if isinstance(message, dict):
            visible = {k: v for k, v in message.items() if k != 'thinking'}
            visible['content'] = strip_reasoning(message.get('content') or '')
            value = {**value, 'message': visible}
        return value

    async def start(self):
        s = self.settings
        if not getattr(s, 'preload_models', True) or s.llm_keep_alive == 0:
            return
        try:
            log.info('Preloading Ollama model (%s)...', s.llm_model)
            await self._post_chat({'messages': [], 'options': {'num_ctx': s.llm_context}}, timeout=300)
            log.info('Ollama model preloaded (%s, keep_alive=%r)', s.llm_model, s.llm_keep_alive)
        except Exception as exc:
            log.warning('Could not preload Ollama model %s: %s', s.llm_model, exc)

    @staticmethod
    def usage(response):
        """Ollama-reported generation metrics (eval_count tokens; durations in ns), or None."""
        tokens = response.get('eval_count') if isinstance(response, dict) else None
        if not isinstance(tokens, int):
            return None
        usage = {'completion_tokens': tokens}
        for key, name in (('eval_duration', 'eval_ms'), ('load_duration', 'load_ms')):
            if isinstance(response.get(key), (int, float)):
                usage[name] = response[key] / 1e6
        return usage

    async def chat(self, payload, stream=None, progress=None):
        if progress is None:
            return await self._chat(payload, stream)
        progress({'phase': 'generating', 'calls': {'completed': 0, 'total': 1}})
        response = await self._chat(payload, stream)
        event = {'calls': {'completed': 1, 'total': 1}}
        usage = self.usage(response)
        if usage:
            event['usage'] = usage
        progress(event)
        return response

    async def _chat(self, payload, stream=None):
        s = self.settings
        context = min(payload.get('context_size', s.llm_context), s.llm_context)
        options = {'num_predict': payload['max_tokens'], 'num_ctx': context,
                   'temperature': payload['temperature']}
        if not payload.get('use_gpu', True):
            options['num_gpu'] = 0
        body = {'messages': payload['messages'], 'options': options}
        if stream is not None:
            return await self._stream_chat(body, s.job_timeout, stream)
        return await self._post_chat(body, timeout=s.job_timeout)

    async def notes(self, payload, stream=None, progress=None):
        from .notes import NotesFlow
        adapter = self

        class RemoteModel:
            @staticmethod
            def tokenize(text, add_bos=False):
                # Ollama has no tokenizer endpoint. UTF-8 byte count deliberately overestimates tokens.
                return range(len(text))

            @staticmethod
            def reset():
                pass

            async def create_chat_completion(self, text_stream=None, **request):
                # Only NotesFlow's final user-facing call passes text_stream; intermediates never stream.
                response = await adapter._chat({**payload, **request}, stream=text_stream)
                result = {'choices': [{'message': response['message'],
                                       'finish_reason': response.get('done_reason', 'stop')}]}
                usage = adapter.usage(response)
                if usage:
                    result['usage'] = usage
                return result

        context = min(payload.get('context_size', self.settings.llm_context), self.settings.llm_context)
        result = await NotesFlow(RemoteModel(), context, -1 if payload.get('use_gpu', True) else 0,
                                 stream=stream, progress=progress).arun(payload)
        result.update(runtime='ollama', token_budget_method='conservative_utf8_bytes', gpuLayers=None)
        result['summary'] = f"{result['mode']}, {result['calls']} call(s), context {context}, Ollama-managed device"
        return result

