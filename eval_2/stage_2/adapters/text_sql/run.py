"""Адаптер text_sql: JSON / XML / SELECT в тексте → tool_calls.

Правка только узла llm_call через text_tool_bridge. Цикл прогона общий.
Модель по-прежнему вызывается с bind_tools.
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
    agent_module.model_with_tools = chat.bind_tools(agent_module.tools)
    return "разбирает JSON, XML-теги и SELECT в тексте в вызов инструмента"
