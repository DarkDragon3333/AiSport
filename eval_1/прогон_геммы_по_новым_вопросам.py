"""Прогон Gemma по новым вопросам. Граф тот же, что в compare_qwen_gemma_90_questions.py.

Каждый запуск пишет новый файл в eval/results.
Чтобы добавить первые 90 вопросов, поставь INCLUDE_ORIGINAL_90 = True.
"""

import importlib.util
import os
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

_spec = importlib.util.spec_from_file_location(
    "compare_qwen_gemma_90_questions",
    _ROOT / "eval" / "compare_qwen_gemma_90_questions.py",
)
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

agent_module = compare.agent_module
selected_rules = compare.selected_rules
HOST = compare.HOST

# True — сначала 90 старых вопросов, потом новые блоки.
INCLUDE_ORIGINAL_90 = False

RUNS = [
    ("gemma4:e4b", 8),
]

NEW_QUESTIONS = [
    ("Кто забил больше голов, Lionel Messi или David Villa?", "138"),
    ("Кто забил больше, David Villa или Diego Forlán?", "22"),
    ("Кто забил больше, Lionel Messi или Abdelaziz Barrada?", "138"),
    ("Кто забил меньше голов, Lionel Messi или David Villa?", "22"),
    ("Кто забил меньше, David Villa или Diego Forlán?", "4"),
    ("Кто забил меньше, Lionel Messi или Abdelaziz Barrada?", "Barrada"),
    ("Кто забил больше, Lionel Messi или Zinedine Zidane?", "нет в базе"),
    ("месси или вилла кто больше голов забил скажи", "138"),
    ("вилла или форлан кто меньше забил", "4"),
    ("Кто второй бомбардир сезона 2011/2012?", "Alexis"),
    ("Кто третий бомбардир сезона 2011/2012?", "Fàbregas"),
    ("Кто второй бомбардир за все сезоны в базе?", "Ledesma"),
    ("Кто забил меньше в сезоне 2011/2012, Alexis Sánchez или Cesc Fàbregas?", "9"),
    ("Кто второй бомбардир сезона 2099/2100?", "нет в базе"),
    ("второй бомбардир 2011 2012 кто там", "Alexis"),
    ("Сколько матчей закончились с суммой голов больше 4?", "42"),
    ("Сколько матчей закончились с суммой голов ровно 7?", "6"),
    ("Сколько матчей закончились с суммой голов 8 или больше?", "4"),
    ("Сколько матчей закончились с суммой голов больше 8?", "0"),
    ("Сколько матчей закончились с суммой голов меньше 1?", "4"),
    ("матчи где голов больше четырёх сколько их", "42"),
    ("Сколько игроков не забили ни одного гола, включая автоголы?", "720"),
    ("Сколько игроков не забили ни одного гола, автоголы не считать?", "731"),
    ("Сколько голов забил Abdelaziz Barrada?", "0"),
    ("Сколько голов забил Zinedine Zidane?", "нет в базе"),
    ("скока игроков ваще ниразу не забивал вместе с автоголами", "720"),
    ("Сколько голов забито с 20-й по 30-ю минуту включительно?", "67"),
    ("Сколько голов забито ровно на 0-й минуте?", "2"),
    ("Сколько голов забил Lionel Messi с 80-й по 85-ю минуту включительно?", "15"),
    ("Сколько голов забито со 120-й минуты и позже?", "0"),
    ("Где забито меньше голов: с 20-й по 30-ю минуту или со 120-й и позже?", "120"),
    ("голов с двацатой по трицатую минуту скока включительно", "67"),
    ("На какой минуте забит самый ранний гол в базе?", "0"),
    ("На какой минуте забит самый ранний гол Lionel Messi?", "2"),
    ("На какой минуте забит самый ранний гол Diego Forlán?", "8"),
    ("У кого первый гол позже, у Lionel Messi или у Diego Forlán?", "Forlán"),
    ("На какой минуте забит самый ранний гол Abdelaziz Barrada?", "0"),
    ("самый быстрый гол месси на какой минуте был", "2"),
    ("Против какой команды Lionel Messi забил больше всего голов?", "Atlético"),
    ("Сколько голов забил Lionel Messi против Racing Santander?", "11"),
    ("Сколько голов забил Lionel Messi против Xerez?", "0"),
    (
        "Против какой команды, с которой играла Barcelona, "
        "Lionel Messi забил меньше всего голов?",
        "Xerez",
    ),
    ("Сколько голов забил Lionel Messi против клуба, Juventus?", "нет в базе"),
    ("месси против кого больше всех забил голов", "Atlético"),
    ("Сколько матчей не закончилось вничью?", "115"),
    ("Сколько матчей не закончилось со счётом 0:0?", "132"),
    ("Сколько матчей не имеет счёта, то есть не закончилось?", "0"),
    ("Сколько матчей Barcelona не проиграла?", "127"),
    ("Сколько голов забито не с пенальти? Автоголы не считай.", "436"),
    ("Сколько голов Lionel Messi забил не головой?", "132"),
    (
        "Сколько голов не забито Lionel Messi со 120-й минуты, "
        "если считать только строки голов?",
        "0",
    ),
    ("матчи которые не вничью закончились сколько", "115"),
    ("Сколько всего голов забил Лионель Месси?", "138"),
    ("Сколько голов забил Месси в сезоне 2011/2012?", "50"),
    ("голов забил месси сколько всего", "138"),
    ("у меси голов сколька", "138"),
    ("Лео Месси сколько голов всего", "138"),
    ("Сколько голов забил Давид Вилья?", "22"),
    ("вилла давид голов сколько", "22"),
    ("Сколько голов забил Андрес Иниеста?", "12"),
    ("иниеста сколько забил", "12"),
    ("Сколько голов забил Хави?", "уточнение"),
    ("Сколько голов забил Самуэль Это’о?", "26"),
    ("этоо сколько голов", "26"),
    ("Сколько голов забил Тьерри Анри?", "21"),
    ("анри тьерри голов скока", "21"),
    ("Сколько голов забил Криштиану Роналду?", "2"),
    ("роналду криштиану сколько забил", "2"),
    ("Сколько голов забил Икер Касильяс?", "0"),
    ("Сколько голов забил Kaká?", "0"),
    ("Сколько голов забил Kaka?", "нет в базе"),
    ("зидан сколько голов забил в этой базе", "нет в базе"),
    ("Сколько голов забил Зинедин Зидан?", "нет в базе"),
    ("Сколько голов забил Уэйн Руни?", "нет в базе"),
    ("руни сколько голов", "нет в базе"),
    ("Сколько голов забил Андрей Шевченко?", "нет в базе"),
    ("Шевченко забил сколько", "нет в базе"),
    ("Сколько голов забил Неймар?", "нет в базе"),
    ("неймар голов скока", "нет в базе"),
    ("Сколько голов забил Златан Ибрагимович?", "нет в базе"),
    ("Сколько голов забил Роналдиньо?", "нет в базе"),
    ("Сколько голов забил Килиан Мбаппе?", "нет в базе"),
    ("мбаппе сколько забил", "нет в базе"),
    ("Сколько голов забил Джанлуиджи Буффон?", "нет в базе"),
]

OUT = None


def questions():
    rows = []
    if INCLUDE_ORIGINAL_90:
        rows.extend(compare.QUESTIONS)
    rows.extend(NEW_QUESTIONS)
    return rows


def result_path():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _ROOT / "eval" / "results" / f"gemma_new_questions_{stamp}.txt"


def log(text=""):
    print(text, flush=True)
    with OUT.open("a", encoding="utf-8") as file:
        file.write(text + "\n")


def has_number(answer, expected):
    if expected == "нет в базе":
        if not answer:
            return False
        text = answer.lower()
        return any(part in text for part in ("нет", "не найден", "отсутств", "не существ"))
    return compare.has_number(answer, expected)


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
    rows = questions()
    log(f"Файл: {OUT.name}")
    log(f"вопросов: {len(rows)}, старые 90 подключены: {INCLUDE_ORIGINAL_90}")
    for model, top_k in RUNS:
        os.environ["RULES_TOP_K"] = str(top_k)
        use_model(model)
        log(f"===== {model}, правил в промпте: {top_k} =====")
        ok_count = 0
        elapsed_sum = 0.0
        for index, (question, expected) in enumerate(rows, start=1):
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
        average = elapsed_sum / len(rows)
        log(f"{model}, top {top_k}: {ok_count}/{len(rows)}, среднее {average:.1f}s")
        log("")
        agent_module.langfuse.flush()
        unload(model)
    log("===== КОНЕЦ =====")


if __name__ == "__main__":
    main()
