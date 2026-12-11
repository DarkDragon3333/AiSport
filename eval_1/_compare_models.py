import os
import re
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import psycopg as pg
from dotenv import load_dotenv
from ollama import Client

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
Домашний матч — home_team_id, выездной — away_team_id.
Игрока ищи по players.player_nickname, сезон по seasons.season_name.
В goals нет season_id.
goal_type: Open Play, Penalty, Free Kick. Штрафной — Free Kick, пенальти — Penalty.
body_part: Left Foot, Right Foot, Head. Гол головой — Head.
Голы игрока: count(*), is_own_goal = false. Вопрос про все строки таблицы считай без этого фильтра.
Верни один запрос PostgreSQL SELECT и ничего больше.
"""

MODELS = ["bonsai-2:9b", "sqlcoder:7b"]
client = Client(host="http://127.0.0.1:11434")


def extract_sql(message):
    calls = getattr(message, "tool_calls", None) or []
    if calls:
        args = calls[0].function.arguments
        if isinstance(args, dict) and args.get("query"):
            return args["query"]
    text = message.content or ""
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
            return str(cursor.fetchall())


def ask_model(model, question):
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": SCHEMA},
            {"role": "user", "content": question},
        ],
        "think": False,
        "options": {"temperature": 0},
    }
    try:
        response = client.chat(**kwargs)
    except Exception:
        kwargs.pop("think")
        response = client.chat(**kwargs)
    return response.message


def main():
    scores = {model: 0 for model in MODELS}
    for model in MODELS:
        print(f"\n===== {model} =====", flush=True)
        for question, expected in QUESTIONS:
            started = time.perf_counter()
            sql = None
            try:
                message = ask_model(model, question)
                sql = extract_sql(message)
                result = run(sql) if sql else "НЕТ SQL"
                ok = expected in result
            except Exception as error:
                result = f"ОШИБКА: {error}"
                ok = False
            if ok:
                scores[model] += 1
            elapsed = time.perf_counter() - started
            mark = "OK" if ok else "FAIL"
            print(f"{mark} {elapsed:5.1f}s | {question}", flush=True)
            print(f"  эталон: {expected}", flush=True)
            print(f"  sql: {sql}", flush=True)
            print(f"  результат: {result}", flush=True)
        print(f"{model}: {scores[model]}/{len(QUESTIONS)}", flush=True)


if __name__ == "__main__":
    main()
