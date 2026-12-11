import os
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

load_dotenv()

from service.agent import agent as agent_module

OUT = _ROOT / "eval" / "results" / "hard10_gemma_qwen_rules_5_and_8_new_prompt_second_run.txt"
HOST = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

QUESTIONS = [
    ("Сколько мячей значится за Barcelona в счетах матчей сезона 2011/2012?", "111"),
    ("Сколько матчей в базе закончились с разницей ровно в один мяч?", "34"),
    (
        "Сколько пар «игрок и сезон», в которых игрок забил больше 10 голов? "
        "Один игрок может войти несколько раз, по разу на сезон. Автоголы не считай.",
        "11",
    ),
    ("В скольких матчах против Real Madrid забивал Lionel Messi? Автоголы не считай.", "4"),
    (
        "Сколько сухих побед у Barcelona за все сезоны в базе? "
        "Сухая победа — Barcelona выиграла, а соперник не забил.",
        "63",
    ),
    ("Сколько мячей пропустила Barcelona в гостях за все сезоны в базе?", "58"),
    ("В скольких матчах базы обе команды забили хотя бы по одному мячу?", "66"),
    (
        "Сколько голов правой ногой забито после 60-й минуты в сезоне 2008/2009? "
        "Автоголы не считай.",
        "22",
    ),
    (
        "Сколько разных игроков забивали за Barcelona в сезоне 2009/2010? "
        "Автоголы не считай.",
        "15",
    ),
    (
        "Сколько матчей Barcelona выиграла, хотя соперник забил раньше неё? "
        "Учитывай только голы, которые не автоголы. "
        "Соперник открыл счёт, если минута его гола меньше минуты первого гола Barcelona.",
        "10",
    ),
]

RUNS = [
    ("qwen3.5:4b", 8),
    ("gemma4:e4b", 8),
]


def log(text=""):
    print(text, flush=True)
    with OUT.open("a", encoding="utf-8") as file:
        file.write(text + "\n")


def has_number(answer, expected):
    if not answer:
        return False
    return re.search(rf"(?<!\d){re.escape(expected)}(?!\d)", answer) is not None


def selected_rules(question):
    text = agent_module.get_relevant_rules(question)
    rules_text = text.split("Rules:", 1)[-1]
    found = []
    for rule in agent_module.rules:
        position = rules_text.find(rule.strip())
        if position >= 0:
            found.append((position, rule.strip()))
    found.sort()
    return [rule for _, rule in found]


def use_model(name):
    os.environ["MODEL"] = name
    fresh = ChatOllama(model=name, temperature=0)
    agent_module.model = fresh
    agent_module.model_with_tools = fresh.bind_tools(agent_module.tools)


def unload(name):
    try:
        requests.post(
            f"{HOST}/api/generate",
            json={"model": name, "keep_alive": 0},
            timeout=60,
        )
    except requests.RequestException as error:
        log(f"не удалось выгрузить {name}: {error}")


def main():
    OUT.write_text("", encoding="utf-8")
    log("10 сложных вопросов. Прогон через агента, правила — ближайшие по векторам.")
    log("Верно: эталон встречается в ответе отдельным числом, не как часть другого числа.")
    log("")
    for model, top_k in RUNS:
        os.environ["RULES_TOP_K"] = str(top_k)
        use_model(model)
        log(f"===== {model}, правил в промпте: {top_k} =====")
        ok_count = 0
        elapsed_sum = 0.0
        for index, (question, expected) in enumerate(QUESTIONS, start=1):
            started = time.perf_counter()
            answer = ""
            query = None
            error = None
            try:
                rules = selected_rules(question)
                result = agent_module.ask(question)
                answer = result.get("answer") or ""
                query = result.get("query")
            except Exception as exc:
                error = str(exc)
                rules = []
            elapsed = time.perf_counter() - started
            elapsed_sum += elapsed
            ok = has_number(answer, expected)
            if ok:
                ok_count += 1
            mark = "OK" if ok else "FAIL"
            log(f"{mark} {index:02d} {elapsed:6.1f}s | {question}")
            log(f"  эталон: {expected}")
            log(f"  ответ: {answer or 'пусто'}")
            log(f"  sql: {query}")
            if error:
                log(f"  ошибка: {error}")
            log("  правила: " + " | ".join(rules))
        average = elapsed_sum / len(QUESTIONS)
        log(f"{model}, top {top_k}: {ok_count}/{len(QUESTIONS)}, среднее {average:.1f}s")
        log("")
        agent_module.langfuse.flush()
        unload(model)
    log("===== КОНЕЦ =====")


if __name__ == "__main__":
    main()
