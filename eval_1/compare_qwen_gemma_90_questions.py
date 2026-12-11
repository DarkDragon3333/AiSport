import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

load_dotenv()

from service.agent import agent as agent_module

HOST = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OUT = None

QUESTIONS = [
    ("Сколько голов забил Lionel Messi в сезоне 2010/2011?", "31"),
    ("Сколько всего голов забил Lionel Messi?", "138"),
    ("Сколько домашних матчей сыграла Barcelona в сезоне 2009/2010?", "16"),
    ("Кто лучший бомбардир сезона 2011/2012?", "50"),
    ("Сколько пенальти забил Lionel Messi?", "18"),
    ("Сколько голов забил Lionel Messi в сезоне 2010/2011 в матчах с чётным днём месяца?", "15"),
    ("Сколько матчей в базе?", "136"),
    ("Сколько всего голов в базе?", "482"),
    ("Сколько в базе автоголов?", "14"),
    ("Сколько голов забил Lionel Messi в сезоне 2008/2009?", "23"),
    ("Сколько сезонов в базе?", "4"),
    ("Сколько игроков в базе?", "827"),
    ("Сколько команд в базе?", "28"),
    ("Сколько соревнований в базе?", "1"),
    ("Сколько голов забил Lionel Messi в сезоне 2009/2010?", "34"),
    ("Сколько выездных матчей сыграла Barcelona в сезоне 2009/2010?", "19"),
    ("Сколько голов со штрафных забил Lionel Messi?", "6"),
    ("Сколько голов головой забил Lionel Messi?", "6"),
    ("Сколько голов забил Alexis Sánchez в сезоне 2011/2012?", "11"),
    ("В скольких матчах сезона 2010/2011 забивал Lionel Messi?", "20"),
    (
        "Сколько хет-триков у Lionel Messi? "
        "Хет-трик — 3 или больше его голов в одном матче. Автоголы не считай.",
        "13",
    ),
    ("Сколько разных игроков забивали хотя бы один пенальти? Автоголы не считай.", "13"),
    ("Сколько матчей в базе закончились вничью?", "21"),
    ("Сколько матчей Barcelona выиграла в гостях? Считай все сезоны в базе.", "48"),
    (
        "Сколько голов забито в самом результативном матче базы? "
        "Возьми максимум суммы голов обеих команд в одном матче.",
        "8",
    ),
    (
        "Сколько игроков забивали хотя бы один гол в каждом сезоне, который есть в базе? "
        "Автоголы не считай.",
        "7",
    ),
    (
        "Сколько голов правой ногой в первом тайме забил Lionel Messi в сезоне 2011/2012? "
        "Автоголы не считай.",
        "3",
    ),
     (
         "Сколько голов забил Lionel Messi в матчах, которые Barcelona проиграла? "
         "Автоголы не считай.",
         "1",
     ),
    (
        "Сколько игроков забивали и хотя бы один пенальти, и хотя бы один гол со штрафного? "
        "Автоголы не считай.",
        "3",
    ),
    (
        "Сколько голов забил Lionel Messi в матчах, которые прошли в субботу? "
        "Автоголы не считай.",
        "81",
    ),
    ("Сколько голов забито в сезоне 2008/2009?", "123"),
    ("Сколько голов забито в сезоне 2009/2010?", "116"),
    ("Сколько голов забито в сезоне 2010/2011?", "104"),
    ("Сколько голов забито в сезоне 2011/2012?", "139"),
    ("Сколько матчей в сезоне 2008/2009?", "31"),
    ("Сколько матчей в сезоне 2009/2010?", "35"),
    ("Сколько матчей в сезоне 2010/2011?", "33"),
    ("Сколько матчей в сезоне 2011/2012?", "37"),
    ("Сколько автоголов в сезоне 2008/2009?", "3"),
    ("Сколько автоголов в сезоне 2011/2012?", "5"),
    ("Сколько пенальти в базе?", "32"),
    ("Сколько голов со штрафных в базе?", "19"),
    ("Сколько голов головой в базе?", "56"),
    ("Сколько голов левой ногой в базе?", "186"),
    ("Сколько голов с игры в базе?", "417"),
    ("Сколько голов забито в первом тайме?", "220"),
    ("Сколько голов забито во втором тайме?", "248"),
    ("Сколько стадионов в базе?", "29"),
    ("Сколько судей в базе?", "26"),
    ("Сколько стран представлено среди игроков?", "63"),
    ("Сколько игроков из Spain в базе?", "482"),
    ("Сколько игроков из Argentina в базе?", "62"),
    ("Сколько домашних матчей сыграла Barcelona?", "65"),
    ("Сколько выездных матчей сыграла Barcelona?", "71"),
    ("Сколько домашних матчей сыграла Barcelona в сезоне 2008/2009?", "15"),
    ("Сколько выездных матчей сыграла Barcelona в сезоне 2008/2009?", "16"),
    ("Сколько домашних матчей сыграла Barcelona в сезоне 2011/2012?", "18"),
    ("Сколько выездных матчей сыграла Barcelona в сезоне 2011/2012?", "19"),
    ("Сколько ничьих в сезоне 2010/2011?", "5"),
    ("Сколько домашних побед у Barcelona?", "58"),
    ("Сколько домашних побед у Barcelona в сезоне 2011/2012?", "16"),
    ("Сколько выездных побед у Barcelona в сезоне 2010/2011?", "12"),
    ("Сколько голов левой ногой забил Lionel Messi?", "112"),
    ("Сколько голов правой ногой забил Lionel Messi?", "20"),
    ("Сколько голов в первом тайме забил Lionel Messi?", "54"),
    ("Сколько голов во втором тайме забил Lionel Messi?", "84"),
    ("Сколько голов с игры забил Lionel Messi?", "114"),
    ("Сколько голов забил Lionel Messi в сезоне 2011/2012?", "50"),
    ("Сколько голов забил David Villa в сезоне 2010/2011?", "17"),
    ("Сколько голов забил Samuel Eto'o в сезоне 2008/2009?", "26"),
    ("Сколько всего голов забил Xavi?", "уточнение"),
    ("Сколько всего голов забил Andrés Iniesta?", "12"),
    ("Сколько всего голов забил Pedro?", "уточнение"),
    ("Сколько всего голов забил David Villa?", "22"),
    ("В скольких матчах забивал Lionel Messi?", "83"),
    ("В скольких матчах сезона 2011/2012 забивал Lionel Messi?", "25"),
    ("Сколько разных игроков забивали в сезоне 2010/2011?", "28"),
    ("Сколько разных игроков забивали за Barcelona в сезоне 2011/2012?", "16"),
    ("Сколько голов забили игроки Barcelona в сезоне 2010/2011?", "85"),
    ("Сколько матчей между Barcelona и Real Madrid в базе?", "8"),
    ("Сколько матчей закончились со счётом 0:0?", "4"),
    ("Сколько голов забил Lionel Messi по воскресеньям?", "42"),
    ("Сколько голов забил Lionel Messi до 15-й минуты?", "14"),
    ("Сколько голов забито на 90-й минуте и позже?", "20"),
    ("Сколько пенальти забил Lionel Messi в сезоне 2011/2012?", "10"),
    ("Сколько голов забили игроки из Argentina?", "146"),
    ("Сколько игроков из Spain забивали хотя бы один гол?", "49"),
    ("Сколько разных туров есть в базе?", "38"),
    ("Сколько матчей проиграла Barcelona?", "9"),
    ("Сколько голов забил Diego Forlán?", "4"),
]
TEST_Q = [
    ("Кто лучший бомбардир сезона 2011/2012?", "50"),
    ("Сколько голов со штрафных забил Lionel Messi?", "6"),
    ("Сколько голов со штрафных в базе?", "19"),
    ("Сколько пенальти забил Lionel Messi?", "18"),
    ("Сколько пенальти в базе?", "32"),
    ("Сколько игроков забивали и хотя бы один пенальти, и хотя бы один гол со штрафного? Автоголы не считай.", "3"),
    ("Сколько игроков забивали хотя бы один гол в каждом сезоне, который есть в базе? Автоголы не считай.", "7"),
    ("Сколько голов забито в сезоне 2008/2009?", "123"),
]

#QUESTIONS = TEST_Q

RUNS = [
    ("gemma4:e4b", 8),
    ("qwen3.5:4b", 15),
]


def result_path():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _ROOT / "eval" / "results" / (
        "model_compare_gemma_qwen_rules_"
        f"{stamp}.txt"
    )


def log(text=""):
    print(text, flush=True)
    with OUT.open("a", encoding="utf-8") as file:
        file.write(text + "\n")


def has_number(answer, expected):
    if not answer:
        return False
    if expected == "уточнение":
        return "уточн" in answer.lower()
    return re.search(rf"(?<!\d){re.escape(expected)}(?!\d)", answer) is not None


def selected_rules(question):
    text = agent_module.get_relevant_rules(question)
    rules_text = text.split("Rules:", 1)[-1]
    found = []
    for rule in agent_module.rules:
        position = rules_text.find(rule.strip())
        if position >= 0:
            found.append((position, rule.strip()))
    if "головой" in question.lower():
        found.append((len(rules_text), "Гол головой — Head."))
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
    global OUT
    OUT = result_path()
    OUT.write_text("", encoding="utf-8")
    log(f"Файл: {OUT.name}")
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
