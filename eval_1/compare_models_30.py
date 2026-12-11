import os
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import httpx
import psycopg as pg
import requests
from dotenv import load_dotenv
from langfuse import get_client
from ollama import Client

from service.agent.agent import langfuse
from service.sql_guard import validate_sql

load_dotenv()
for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
):
    os.environ.pop(key, None)

# 20 вопросов из _compare_models.py (файла compare_two.py в репозитории нет).
# Остальные эталоны посчитаны запросами к базе football.
QUESTIONS = [
    ("Сколько голов забил Lionel Messi в сезоне 2010/2011?", "31"),
    ("Сколько всего голов забил Lionel Messi?", "138"),
    ("Сколько домашних матчей сыграла Barcelona в сезоне 2009/2010?", "16"),
    ("Кто лучший бомбардир сезона 2011/2012 и сколько голов он забил?", "Lionel Messi, 50"),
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
    ("Сколько всего голов забил Pedro?", "27"),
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

SCHEMA = """
Таблицы:
competitions (competition_id, competition_name, country_name);
seasons (season_id, season_name);
teams (team_id, team_name);
players (player_id, player_name, player_nickname, country_name);
matches (match_id, competition_id, season_id, match_date, kick_off, match_week, competition_stage, home_team_id, away_team_id, home_score, away_score, stadium_name, referee_name);
goals (goal_id, match_id, player_id, team_id, period, minute, second, goal_type, body_part, is_own_goal);
Связи: goals.player_id = players.player_id; goals.match_id = matches.match_id; matches.season_id = seasons.season_id.
matches.home_team_id и matches.away_team_id обе ссылаются на teams.team_id.
Домашний матч команды — строка, где её team_id в home_team_id. Выездной — в away_team_id.
Победа хозяев: home_score > away_score. Победа гостей: away_score > home_score. Ничья: home_score = away_score.
Игрока ищи по players.player_nickname, команду по teams.team_name, сезон по seasons.season_name.
В goals нет season_id. Сезон бери через JOIN с matches и seasons.
goal_type: Open Play, Penalty, Free Kick. Штрафной — Free Kick, пенальти — Penalty.
body_part: Left Foot, Right Foot, Head. Гол головой — Head. Левая нога — Left Foot, правая — Right Foot.
period: 1 — первый тайм, 2 — второй тайм.
День недели матча: EXTRACT(DOW FROM match_date). 0 — воскресенье, 6 — суббота.
Голы игрока: count(*), is_own_goal = false. Вопрос про все строки таблицы goals считай без этого фильтра.
Строка goals — один гол. Строка matches — один матч.
Вопрос про число матчей считает разные match_id, даже если отбор идёт через голы. Вопрос про число голов считает строки goals.
Команда играет матч в двух случаях: её team_id в home_team_id или в away_team_id. Это два отдельных предиката. Не соединяй teams одним JOIN через OR по обеим колонкам: матч задвоится, season_id и счёт станут неоднозначными.
Мячи команды по счёту матча: дома это home_score, в гостях это away_score. Пропущенные мячи — счёт соперника в той же строке.
Победа, ничья и поражение считаются с точки зрения названной команды и дома, и в гостях.
Колонки бери только из схемы. В goals нет имени игрока и нет season_id. В players нет team_id.
Два условия, соединённые «и», истинны оба. IN по одной колонке означает «или».
Ответ «сколько» — одна строка и одно число. Если для отбора нужна группировка, снаружи посчитай число групп через COUNT(*).
Верни один запрос PostgreSQL SELECT и ничего больше.
"""

HOST = "http://127.0.0.1:11434"
OUT = Path(__file__).with_name("model_compare_results.txt")
SUMMARY_OUT: Path | None = None
SKIP_MODELS = frozenset({"sqlcoder:7b"})
client = Client(host=HOST, timeout=httpx.Timeout(240.0, connect=10.0))


def log(text=""):
    print(text, flush=True)
    with OUT.open("a", encoding="utf-8") as file:
        file.write(text + "\n")


def whole_numbers(row):
    found = []
    for value in row:
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            found.append(str(value))
        elif isinstance(value, Decimal) and value == value.to_integral_value():
            found.append(str(int(value)))
    return found


def is_correct(expected, rows):
    if not rows:
        return False
    if expected.isdigit():
        return len(rows) == 1 and expected in whole_numbers(rows[0])
    name, number = [part.strip() for part in expected.split(",", 1)]
    needle = name.split()[-1].lower()
    for row in rows:
        text = " ".join(str(value) for value in row).lower()
        if needle in text and number in whole_numbers(row):
            return True
    return False


def extract_sql(message):
    calls = getattr(message, "tool_calls", None) or []
    if calls:
        args = calls[0].function.arguments
        if isinstance(args, dict) and args.get("query"):
            return args["query"]
    text = message.content or ""
    fenced = re.search(r"```sql\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1)
    match = re.search(r"SELECT\b.*", text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    sql = match.group(0).strip().strip("`")
    if ";" in sql:
        sql = sql.split(";", 1)[0]
    return sql.strip()


def run(sql):
    with pg.connect(os.environ["DATABASE_AGENT_USER_URL"]) as conn:
        conn.read_only = True
        with conn.cursor() as cursor:
            safe = validate_sql(sql)
            cursor.execute(safe)
            return cursor.fetchall()


def ask_model(model, question):
    langfuse = get_client()
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": SCHEMA},
            {"role": "user", "content": question},
        ],
        "think": False,
        "keep_alive": "30m",
        "options": {"temperature": 0, "num_predict": 400, "num_ctx": 4096},
    }
    try:
        with langfuse.start_as_current_observation(
                as_type="generation",
                name="ask-model",
                model=model,
                input=question,
        ) as generation:
            try:
                response = client.chat(**kwargs)
            except Exception as error:
                if "think" not in str(error).lower():
                    raise
                kwargs.pop("think")
                response = client.chat(**kwargs)
            message = response.message
            generation.update(output=message.content)
            return message
    finally:
        langfuse.flush()

def unload(model):
    try:
        requests.post(
            f"{HOST}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=30,
        )
    except requests.RequestException as error:
        log(f"не удалось выгрузить {model}: {error}")


def model_names():
    listed = client.list()
    names = []
    for item in listed.models:
        name = getattr(item, "model", None) or getattr(item, "name", None)
        if name and name not in SKIP_MODELS:
            names.append(name)
    return sorted(names)


def write_summary_table(scores, averages, total):
    if SUMMARY_OUT is None:
        return
    lines = [
        f"Сводка: {total} вопросов, text-to-SQL, схема football.",
        f"Детальный протокол: {OUT.name}",
        "",
        "Модель                              | Верно |  %   | ср., с",
        "------------------------------------+-------+------+-------",
    ]
    ranking = sorted(scores, key=lambda name: (-scores[name], averages[name], name))
    for name in ranking:
        ok = scores[name]
        pct = 100.0 * ok / total if total else 0
        lines.append(f"{name:35} | {ok:3}/{total:<3} | {pct:4.1f} | {averages[name]:5.1f}")
    lines.append("")
    winner = ranking[0]
    lines.append(
        f"Лидер по правилу «больше верных, при равенстве быстрее»: "
        f"{winner} ({scores[winner]}/{total}, {averages[winner]:.1f}s)"
    )
    SUMMARY_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    models = model_names()
    OUT.write_text("", encoding="utf-8")
    log(f"Моделей: {len(models)}")
    log(", ".join(models))
    log(f"Вопросов: {len(QUESTIONS)}")
    scores = {}
    averages = {}
    for model in models:
        log(f"\n===== {model} =====")
        ok_count = 0
        elapsed_sum = 0.0
        for index, (question, expected) in enumerate(QUESTIONS, start=1):
            started = time.perf_counter()
            sql = None
            try:
                message = ask_model(model, question)
                sql = extract_sql(message)
                if sql:
                    rows = run(sql)
                    result = str(rows)
                    ok = is_correct(expected, rows)
                else:
                    result = "НЕТ SQL"
                    ok = False
            except Exception as error:
                result = f"ОШИБКА: {error}"
                ok = False
            elapsed = time.perf_counter() - started
            elapsed_sum += elapsed
            if ok:
                ok_count += 1
            mark = "OK" if ok else "FAIL"
            log(f"{mark} {index:02d} {elapsed:6.1f}s | {question}")
            log(f"  эталон: {expected}")
            log(f"  sql: {sql}")
            log(f"  результат: {result}")
        average = elapsed_sum / len(QUESTIONS)
        scores[model] = ok_count
        averages[model] = average
        log(f"{model}: {ok_count}/{len(QUESTIONS)}, среднее {average:.1f}s")
        unload(model)

    ranking = sorted(scores, key=lambda name: (-scores[name], averages[name], name))
    log("\n===== ИТОГ =====")
    for name in ranking:
        log(f"{name}: {scores[name]}/{len(QUESTIONS)}, среднее {averages[name]:.1f}s")
    winner = ranking[0]
    log(
        f"ВЫБОР: {winner} "
        f"({scores[winner]}/{len(QUESTIONS)}, среднее {averages[winner]:.1f}s)"
    )
    log("Правило выбора: больше верных ответов, при равенстве — меньше среднее время.")
    write_summary_table(scores, averages, len(QUESTIONS))


if __name__ == "__main__":
    main()
