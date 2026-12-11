"""Проверка гипотезы: при temperature = 0 Gemma меняет скобки вокруг OR.

Гипотеза. Фраза «a AND (b OR c)» лежит в постоянном блоке и доходит до модели.
temperature = 0 берёт самый вероятный токен, а не выполняет правило как if.
Если два продолжения почти равны, скобки в SQL прыгают между запусками.

Первая причина, этот файл. Промпт замораживается один раз.
Десять вызовов графа идут с этой копией, без нового поиска правил и без seed.
Если среди десяти SQL есть и скобки вокруг всего OR, и OR снаружи, дрожание токена подтверждено.
Если все десять совпали, шум при одинаковом входе ни при чём.

Вторая причина здесь не проверяется. Это другой текст восьмёрки правил при той же фразе про OR.
"""

import os
import re
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

load_dotenv()

from service.agent import agent as agent_module

QUESTION = (
    "Сколько голов забил Lionel Messi в матчах, которые Barcelona проиграла? "
    "Автоголы не считай."
)
REPEATS = 10
MODEL = "gemma4:e4b"
TOP_K = "8"
# None — первая причина, seed не задан. 42 — вторая проверка, она уже прогнана.
# Третья: временно MODEL = gemma4-nodraft, SEED = 42, cause = 3.
# Четвёртая прогнана на уже загруженной gemma4-nodraft, SEED = 42, cause = 4.
# Эмбеддинг вопроса в четвёртой шёл с num_gpu=0, чтобы не выгрузить раннер с GPU.
SEED = None


def parentheses_kind(sql: str) -> str:
    if not sql:
        return "нет sql"
    compact = re.sub(r"\s+", "", sql).upper()
    if "AND((" in compact:
        return "скобки вокруг всего OR"
    if ")OR(" in compact:
        return "OR снаружи скобок"
    return "другая форма"


def use_gemma():
    os.environ["MODEL"] = MODEL
    os.environ["RULES_TOP_K"] = TOP_K
    fresh = ChatOllama(model=MODEL, temperature=0, seed=SEED)
    agent_module.model = fresh
    agent_module.model_with_tools = fresh.bind_tools(agent_module.tools)


def main():
    use_gemma()
    frozen = agent_module.get_relevant_rules(QUESTION)
    agent_module.get_relevant_rules = lambda _question: frozen
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cause = "1" if SEED is None else "2"
    out = _ROOT / "eval" / "results" / f"проверка_гипотезы_причина{cause}_{stamp}.txt"
    seed_text = "seed не задан" if SEED is None else f"seed = {SEED}"
    lines = [
        f"Файл: {out.name}",
        f"Причина {cause}: один и тот же промпт, temperature = 0, {seed_text}.",
        f"Модель: {MODEL}",
        f"Правило про скобки в промпте: {'a = 1 AND (b = 2 OR c = 3)' in frozen}",
        f"Длина промпта: {len(frozen)}",
        "",
    ]
    kinds = []
    for index in range(1, REPEATS + 1):
        result = agent_module.ask(QUESTION)
        answer = result.get("answer") or ""
        query = result.get("query")
        kind = parentheses_kind(query or "")
        kinds.append(kind)
        lines.append(f"{index:02d} {kind}")
        lines.append(f"  ответ: {answer}")
        lines.append(f"  sql: {query}")
        lines.append("")
        print(f"{index:02d} {kind} | {answer}", flush=True)
    lines.append(f"разные формы скобок: {len(set(kinds))}")
    for kind in sorted(set(kinds)):
        lines.append(f"  {kind}: {kinds.count(kind)}")
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
