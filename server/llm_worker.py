"""Native inference subprocess. Only this module imports llama-cpp-python."""
import json
import sys
import traceback
from pathlib import Path

from .notes import NotesFlow


def execute(request):
    from llama_cpp import Llama

    model = Llama(model_path=request['model'], n_ctx=request['context'],
                  n_gpu_layers=request['gpu_layers'], verbose=False)
    try:
        payload = request['payload']
        if request['kind'] == 'notes':
            return NotesFlow(model, request['context'], request['gpu_layers']).run(payload)
        response = model.create_chat_completion(messages=payload['messages'],
                    max_tokens=payload['max_tokens'], temperature=payload['temperature'], stream=False)
        # Keep the previous API's message.content location while also returning standard choices and usage.
        return {**response, 'message': response['choices'][0]['message'],
                'runtime': 'llama.cpp', 'gpu_layers_requested': request['gpu_layers']}
    finally:
        model.close()


def main():
    try:
        request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
        result = execute(request)
        Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    except ValueError:
        traceback.print_exc()
        return 2  # Invalid prompt/context: CPU retry cannot fix it.
    except Exception:
        traceback.print_exc()
        return 5  # Adapter retries once on CPU; native aborts are also isolated here.
    return 0


if __name__ == '__main__':
    sys.exit(main())
