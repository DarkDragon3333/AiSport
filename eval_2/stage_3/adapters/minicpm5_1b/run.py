"""Прогоны MiniCPM5‑1B на пяти вопросах этапа 1."""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx
import psycopg
from ollama import Client, ResponseError

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
ROOT = STAGE.parents[1]
RESULTS = STAGE / "results"
sys.path.insert(0, str(ROOT))

from eval_2.stage_1 import stage1
from service.sql_guard import validate_sql

MODEL_FILE = HERE / "model.txt"
OPTIONS = {"temperature": 0, "num_ctx": 4096, "num_predict": 400}
DIRECT_INSTRUCTION = (
    "Ответь на вопрос по базе PostgreSQL. Верни только один SQL-запрос SELECT "
    "без пояснений и без вызова инструментов."
)


def model_query(content: str) -> str:
    text = content.strip()
    fenced = re.fullmatch(r"```(?:sql)?[ \t]*\n(.*?)\n?```", text, flags=re.I | re.S)
    return fenced.group(1).strip() if fenced else text


def execute(query: str, timeout_s: int):
    sql = validate_sql(query)
    with psycopg.connect(
        os.environ["DATABASE_AGENT_USER_URL"],
        connect_timeout=10,
        options=f"-c statement_timeout={timeout_s * 1000}",
    ) as conn:
        conn.read_only = True
        return conn.execute(sql).fetchall()


def run_direct(timeout_s: int):
    if sys.stdout.encoding:
        sys.stdout.reconfigure(encoding="utf-8")
    tag = MODEL_FILE.read_text(encoding="utf-8").strip()
    rules = stage1.system_text().split("\n\n", 1)[1]
    prompt = f"{DIRECT_INSTRUCTION}\n\n{rules}"
    client = Client(host=stage1.HOST, timeout=httpx.Timeout(timeout_s, connect=10))
    client.show(tag)
    gold_rows = [execute(sql, timeout_s) for _, sql in stage1.QUESTIONS]
    settings = {**OPTIONS, "think": False, "tools": False}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"stage1_minicpm5_1b_direct_{stamp}.txt"
    counts: Counter[str] = Counter()
    timed_out = False

    with path.open("x", encoding="utf-8", buffering=1) as log:
        def write(line):
            print(line, file=log)

        write(f"Файл: {path.name}")
        write(f"Модель: {tag}")
        write(f"Прямой SQL со схемой и общими правилами. {settings}")
        write(f"Лимит ожидания Ollama: {timeout_s} с. Выгрузка после каждого вопроса.")

        for index, ((question, _), expected) in enumerate(zip(stage1.QUESTIONS, gold_rows), start=1):
            if timed_out:
                counts["SKIP"] += 1
                write(f"SKIP {index:02d} | {question}")
                continue

            start = time.perf_counter()
            reason = ""
            response = None
            try:
                response = client.chat(
                    model=tag, think=False, options=OPTIONS, stream=False,
                    messages=[{"role": "system", "content": prompt}, {"role": "user", "content": question}],
                )
                query = model_query(response.message.content or "")
                if not query:
                    mark, reason = "FAIL", "Модель вернула пустой ответ."
                else:
                    rows = execute(query, timeout_s)
                    mark = "OK" if rows == expected else "FAIL"
                    reason = f"Строк SQL: {len(rows)}, строк эталона: {len(expected)}."
            except httpx.ReadTimeout:
                mark, reason, timed_out = "SKIP", "Ollama превысил лимит ожидания.", True
            except (ConnectionError, httpx.HTTPError, ResponseError, psycopg.OperationalError) as error:
                mark, reason = "ERROR", str(error)
            except (ValueError, psycopg.Error) as error:
                mark, reason = "FAIL", str(error)
            finally:
                stage1.unload(tag)

            counts[mark] += 1
            content = response.message.content if response else ""
            write(f"{mark} {index:02d} {time.perf_counter() - start:.1f}s | {question}")
            write(f"  ответ модели: {stage1.plain_text(content) or 'пусто'}")
            write(f"  исход SQL: {stage1.plain_text(reason) or 'совпадение'}")
            if response:
                write(f"  Ollama: {response.done_reason}, токены={response.prompt_eval_count}+{response.eval_count}")

        summary = ", ".join(f"{status} {counts[status]}" for status in ("OK", "FAIL", "ERROR", "SKIP"))
        write(f"Итог: {summary}")
        write("===== КОНЕЦ =====")

    print(summary)
    print(f"Журнал: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    timeout_s = int(os.getenv("EVAL2_GRAPH_LIMIT_S", "300"))
    if timeout_s <= 0:
        parser.error("EVAL2_GRAPH_LIMIT_S должен быть положительным")
    run_direct(timeout_s)


if __name__ == "__main__":
    main()
