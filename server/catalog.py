"""GGUF catalog matching Ilvi-ui/src/shared/ai-models.ts."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    repo: str
    filename: str
    size: int

    @property
    def url(self):
        return f'https://huggingface.co/{self.repo}/resolve/main/{self.filename}'


LLM_MODELS = {
    'gemma-3-4b': Model('unsloth/gemma-3-4b-it-GGUF', 'gemma-3-4b-it-Q4_K_M.gguf', 2489894016),
    'qwen-1.5b': Model('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf', 1117320736),
    'qwen-3b': Model('Qwen/Qwen2.5-3B-Instruct-GGUF', 'qwen2.5-3b-instruct-q4_k_m.gguf', 2104932768),
    'qwen-7b': Model('bartowski/Qwen2.5-7B-Instruct-GGUF', 'Qwen2.5-7B-Instruct-Q4_K_M.gguf', 4683074240),
    'llama-1b': Model('bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q4_K_M.gguf', 807694464),
}
