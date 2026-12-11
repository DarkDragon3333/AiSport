"""Адаптер GigaChat3 bartowski: тот же вход, что no_tools.

Шаблон падает на tool['description'].splitlines при наличии tools.
Скрипт тонкий: делегирует в adapters/no_tools/run.py.
"""

from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_NO_TOOLS = Path(__file__).resolve().parents[1] / "no_tools" / "run.py"


def apply(chat, agent_module):
    spec = importlib.util.spec_from_file_location("no_tools_run", _NO_TOOLS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.apply(chat, agent_module)
