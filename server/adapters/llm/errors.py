"""Structured LLM provider failures. str() is '<code>: <message>' and is safe to persist and show to clients."""

LLM_ERROR_CODES = ('llm_unavailable', 'llm_model_missing', 'llm_timeout', 'llm_malformed_stream',
                   'llm_interrupted', 'llm_provider_error', 'llm_config_obsolete')


class LLMError(RuntimeError):
    def __init__(self, code, message):
        if code not in LLM_ERROR_CODES:
            raise ValueError(f'unknown LLM error code {code!r}')
        super().__init__(f'{code}: {message}')
        self.code = code
        self.message = message
