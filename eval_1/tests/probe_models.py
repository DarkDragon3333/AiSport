import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ollama import Client

import service.agent.agent as agent_module

HOST = "http://127.0.0.1:11434"
client = Client(host=HOST, timeout=120)

TOOLS = []
for item in agent_module.tools:
    TOOLS.append(
        {
            "type": "function",
            "function": {
                "name": item.name,
                "description": item.description,
                "parameters": item.args_schema.model_json_schema()
                if hasattr(item, "args_schema") and item.args_schema
                else {"type": "object", "properties": {}},
            },
        }
    )

MODELS = [
    "granite4.2:8b-q3_K_M",
    "granite4.2:8b-q3_K_L",
    "granite3.3:8b",
    "phi4-mini:latest",
]
QUESTION = "Сколько в базе автоголов?"
SYSTEM = "Для запуска sql запросов к БД используй run_sql. Верни вызов инструмента."


def show(model, think):
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": QUESTION},
        ],
        "tools": TOOLS,
        "think": think,
        "options": {"temperature": 0, "num_predict": 400, "num_ctx": 4096},
    }
    try:
        response = client.chat(**kwargs)
    except Exception as error:
        print(f"ERR {model} think={think} {type(error).__name__}: {error}", flush=True)
        return
    message = response.message
    content = message.content or ""
    calls = message.tool_calls or []
    print(
        f"MODEL {model} think={think} content_len={len(content)} calls={len(calls)}",
        flush=True,
    )
    print("CONTENT", content[:500].replace("\n", "\\n"), flush=True)
    if calls:
        call = calls[0]
        print("CALL", call.function.name, str(call.function.arguments)[:300], flush=True)


def main():
    for model in MODELS:
        show(model, False)
        client.generate(model=model, keep_alive=0)


if __name__ == "__main__":
    main()
