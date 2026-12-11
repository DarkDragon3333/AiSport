"""Адаптер DeepSeek-R1-Distill: text_tool_bridge + reasoning=False.

Модель умеет tools API, но на этапе 1 писала SQL в тексте. Цикл общий.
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


def apply(chat, agent_module, *, reasoning=False):
    bridge = _load_bridge()
    bridge.install_bridge()
    if hasattr(chat, "reasoning"):
        chat.reasoning = reasoning
    agent_module.model = chat
    agent_module.model_with_tools = chat.bind_tools(agent_module.tools)
    return "настраивает reasoning и разбирает текст в вызов инструмента"
