"""Адаптер no_tools: модель без bind_tools + text_tool_bridge.

Для тегов, где Ollama отвечает 400 does not support tools или 500 на шаблоне
tools (GigaChat3 bartowski splitlines). В API tools не уходят; вызов
инструмента собирается из текста ответа. Цикл графа общий.
"""

from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_BRIDGE = Path(__file__).resolve().parents[1] / "text_tool_bridge.py"


def _load_bridge():
    spec = importlib.util.spec_from_file_location("text_tool_bridge", _BRIDGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def apply(chat, agent_module):
    bridge = _load_bridge()
    bridge.install_bridge()
    agent_module.model = chat
    # Без bind_tools: в запрос Ollama tools не попадают.
    agent_module.model_with_tools = chat
    return "вызывает модель без tools API и разбирает текст в вызов инструмента"
