"""Повтор пяти вопросов этапа 1 для всех моделей с адаптером.

Списки: models_text_tool.txt, models_reasoning_retry.txt, models_no_tools.txt.
Запуск: uv run python eval_2/stage_2/adapters/run_adapted_stage1.py
Новый лог в eval_2/stage_2/results/.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage1_mod = load_module("stage1_mod", HERE.parents[1] / "stage_1" / "stage1.py")
text_sql = load_module("text_sql_run", HERE / "text_sql" / "run.py")
deepseek_r1 = load_module("deepseek_r1_run", HERE / "deepseek_r1" / "run.py")
no_tools = load_module("no_tools_run", HERE / "no_tools" / "run.py")

TEXT_TOOL_LIST = HERE / "models_text_tool.txt"
REASONING_LIST = HERE / "models_reasoning_retry.txt"
NO_TOOLS_LIST = HERE / "models_no_tools.txt"
RESULTS = HERE.parent / "results"


def read_names(path: Path):
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if "#" in text:
            text = text.split("#", 1)[0].strip()
        if not text:
            continue
        names.append(text)
    return names


def plan():
    """Упорядоченный список (tag, kind). kind: text_sql | deepseek_r1 | no_tools."""
    rows = []
    for name in read_names(REASONING_LIST):
        rows.append((name, "deepseek_r1"))
    for name in read_names(TEXT_TOOL_LIST):
        rows.append((name, "text_sql"))
    for name in read_names(NO_TOOLS_LIST):
        rows.append((name, "no_tools"))
    return rows


def completed_tags_in_log(text: str) -> set[str]:
    """Теги с завершённым блоком (есть строка «нагрузка:»)."""
    done: set[str] = set()
    for match in re.finditer(
        r"^===== (.+?) =====\n(.*?)(?=\n===== |\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    ):
        if "нагрузка:" in match.group(2):
            done.add(match.group(1))
    return done


def trim_log_for_resume(text: str) -> str:
    """Убрать незавершённый хвост и служебные секции в конце."""
    text = text.rstrip() + "\n"
    text = re.sub(r"\n===== НАГРУЗКА =====[\s\S]*", "", text)
    text = re.sub(r"\n===== КОНЕЦ =====\s*", "\n", text)
    parts = re.split(r"(?=^===== )", text, flags=re.MULTILINE)
    if len(parts) > 1:
        last = parts[-1]
        if "нагрузка:" not in last and last.strip().startswith("====="):
            text = "".join(parts[:-1])
    return text.rstrip() + "\n"


def run_model(name: str, kind: str, unload_each: bool = False, *,
              questions=None, stage="2", reasoning=None):
    from langchain_ollama import ChatOllama
    import service.agent.agent as agent_module

    os.environ["MODEL"] = name
    os.environ["EVAL2_STAGE"] = stage
    questions = stage1_mod.QUESTIONS if questions is None else questions
    kwargs = {"model": name, "temperature": 0, "num_ctx": 4096}
    if stage == "3":
        kwargs["base_url"] = stage1_mod.HOST
    # --unstable: резать длинные хвосты (openPangu/MiniCPM), как в eval/compare_models_90.
    if unload_each:
        kwargs["num_predict"] = 400
    if reasoning is not None:
        kwargs["reasoning"] = reasoning
    elif kind == "deepseek_r1" and stage == "2":
        kwargs["reasoning"] = False
    chat = ChatOllama(**kwargs)
    if kind == "native":
        agent_module.model = chat
        agent_module.model_with_tools = chat.bind_tools(agent_module.tools)
        note = "использует родные вызовы инструментов"
    elif kind == "deepseek_r1" and stage == "2":
        note = deepseek_r1.apply(chat, agent_module)
    elif kind == "no_tools":
        note = no_tools.apply(chat, agent_module)
    else:
        note = text_sql.apply(chat, agent_module)
    print(json.dumps({"event": "adapter", "kind": kind, "note": note}, ensure_ascii=False), flush=True)
    rules = stage1_mod.system_text()
    if kind in ("no_tools", "text_sql"):
        rules = (
            rules
            + "\n\nФормат вызова, если tools API недоступен: один JSON "
            '{"name": "run_sql", "arguments": {"query": "SELECT ..."}} '
            "или тег <run_sql>SELECT ...</run_sql>. "
            "Не отказывайся: доступ к базе есть через этот вызов. "
            "Не добавляй выдуманный result рядом с query."
        )
    if stage == "3" and kind != "native":
        rules += (
            '\nДля поиска игрока при текстовом вызове используй '
            '{"name": "find_player", "arguments": {"player_name": "..."}}.'
        )

    def is_ollama_eof(error: BaseException | str) -> bool:
        text = str(error).lower()
        return "unexpected eof" in text or "status code: -1" in text

    for index, (question, gold_sql) in enumerate(questions, start=1):
        print(json.dumps({"event": "graph_start", "index": index}, ensure_ascii=False), flush=True)
        started = time.perf_counter()
        result = None
        last_error = None
        for attempt in (1, 2):
            try:
                result = agent_module.ask(question, system_text=rules)
                last_error = None
                break
            except Exception as error:
                last_error = error
                # IQ4_XS и сходные: один повтор после unload+паузы на EOF Ollama.
                if stage == "2" and attempt == 1 and is_ollama_eof(error):
                    print(json.dumps({
                        "event": "eof_retry",
                        "index": index,
                        "attempt": attempt,
                        "error": str(error),
                    }, ensure_ascii=False), flush=True)
                    stage1_mod.unload(name)
                    time.sleep(3)
                    continue
                break
        if last_error is not None and result is None:
            print(json.dumps({
                "event": "question",
                "index": index,
                "question": question,
                "error": str(last_error),
                "seconds": round(time.perf_counter() - started, 1),
            }, ensure_ascii=False), flush=True)
            if unload_each or is_ollama_eof(last_error):
                stage1_mod.unload(name)
            if is_ollama_eof(last_error):
                time.sleep(2)
            continue
        query = result.get("query")
        seconds = round(time.perf_counter() - started, 1)
        executed = result.get("sql_executed", False)
        if stage == "3":
            sql_result = result.get("sql_result")
            try:
                rows = ast.literal_eval(sql_result) if sql_result else None
            except (ValueError, SyntaxError):
                rows = None
            match = rows is not None and rows == stage1_mod.execute(gold_sql)
        else:
            match = stage1_mod.same_rows(query, gold_sql)
        print(json.dumps({
            "event": "question",
            "index": index,
            "question": question,
            "answer": stage1_mod.plain_text(result.get("answer")),
            "sql": query,
            "match": match,
            "executed": executed,
            "trace_id": result.get("trace_id"),
            "steps": result.get("steps"),
            "prompt_tokens": result.get("prompt_tokens"),
            "completion_tokens": result.get("completion_tokens"),
            "seconds": seconds if stage == "3" else round(time.perf_counter() - started, 1),
        }, ensure_ascii=False), flush=True)
        if unload_each:
            stage1_mod.unload(name)


def plan_from_only_file(path: Path):
    """Подмножество тегов из файла; kind берётся из полного plan()."""
    wanted = read_names(path)
    kinds = {name: kind for name, kind in plan()}
    rows = []
    missing = []
    for name in wanted:
        kind = kinds.get(name)
        if kind is None:
            missing.append(name)
            continue
        rows.append((name, kind))
    if missing:
        print(f"Нет в списках адаптеров: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    return rows


def parent(*, runs=None, worker=None, questions=None, results=RESULTS, summary=None):
    results.mkdir(exist_ok=True)
    questions = stage1_mod.QUESTIONS if questions is None else questions
    stage3 = runs is not None
    resume_path = None
    only_path = None
    unstable = "--unstable" in sys.argv
    if "--resume" in sys.argv:
        idx = sys.argv.index("--resume")
        resume_path = Path(sys.argv[idx + 1])
        if not resume_path.is_file():
            print(f"Нет файла для продолжения: {resume_path}", file=sys.stderr)
            sys.exit(1)
    if "--only-file" in sys.argv:
        idx = sys.argv.index("--only-file")
        only_path = Path(sys.argv[idx + 1])
        if not only_path.is_file():
            print(f"Нет файла списка: {only_path}", file=sys.stderr)
            sys.exit(1)
    graph_limit = stage1_mod.GRAPH_LIMIT_S
    if not stage3:
        base_rows = plan_from_only_file(only_path) if only_path else plan()
        runs = [(name, name, kind, []) for name, kind in base_rows]
    manifest = "Модели: " + ", ".join(label for label, *_ in runs)
    if resume_path:
        out = resume_path
        body = out.read_text(encoding="utf-8")
        if stage3 and manifest not in body.splitlines():
            raise ValueError("Для продолжения используйте тот же список тегов и режимов.")
        done = completed_tags_in_log(body)
        rows = [run for run in runs if run[0] not in done]
        lines = trim_log_for_resume(body).splitlines()
        if lines and not lines[-1].strip():
            pass
        elif lines:
            lines.append("")
        print(f"Продолжение {out.name}: готово {len(done)}, осталось {len(rows)}", flush=True)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "stage3" if stage3 else "stage1_adapted"
        out = results / f"{prefix}_{stamp}.txt"
        rows = runs
        lines = [
            f"Файл: {out.name}",
            ("Этап 3. Режим рассуждения. T=0, num_ctx=4096."
             if stage3 else "Повтор этапа 1 с адаптерами. T=0, num_ctx=4096."),
            f"Ход графа дольше {graph_limit} с — модель пропускается.",
        ]
        if not stage3:
            lines.append("Адаптеры: text_sql, deepseek_r1 (reasoning=False), no_tools (без bind_tools).")
        if unstable:
            lines.append("Режим --unstable: выгрузка модели из Ollama после каждого вопроса.")
        lines.extend([
            manifest,
            "",
        ])
    for index, (label, name, kind, options) in enumerate(rows, start=1):
        if stage3:
            print(f"[{index}/{len(rows)}] {label}", flush=True)
        lines.append(f"===== {label} =====")
        lines.append(f"адаптер: {kind}")
        sampler = stage1_mod.LoadSampler(model_name=name)
        sampler.start()
        python_cmd = [sys.executable, "-X", "utf8"] if stage3 else [sys.executable]
        child_cmd = [*python_cmd, str(worker or Path(__file__).resolve()),
                     "--model", name, "--kind", kind, *options]
        if unstable:
            child_cmd.append("--unstable")
        proc = subprocess.Popen(
            child_cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        skipped = False
        started_at = time.time()
        deadline = None
        seen = set()
        last_output = ""
        lines_queue = queue.Queue()

        def read_stdout():
            for line in proc.stdout:
                lines_queue.put(line)
            lines_queue.put(None)

        threading.Thread(target=read_stdout, daemon=True).start()
        try:
            while True:
                try:
                    line = lines_queue.get(timeout=0.2)
                except queue.Empty:
                    now = time.time()
                    if deadline is not None and now > deadline:
                        skipped = True
                        stage1_mod.kill(proc)
                        break
                    if deadline is None and now > started_at + stage1_mod.LOAD_LIMIT_S:
                        skipped = True
                        stage1_mod.kill(proc)
                        break
                    continue
                if line is None:
                    break
                text = line.strip()
                if not text.startswith("{"):
                    if text:
                        last_output = text
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if event.get("event") == "adapter":
                    lines.append(f"  {event.get('note')}")
                    continue
                if event.get("event") == "graph_start":
                    deadline = time.time() + stage1_mod.GRAPH_LIMIT_S
                    continue
                if event.get("event") == "eof_retry":
                    # Повтор после EOF: обнулить бюджет хода, иначе 180+с первая
                    # попытка съедает лимит до второго ask.
                    deadline = time.time() + stage1_mod.GRAPH_LIMIT_S
                    lines.append(
                        f"  eof_retry Q{event.get('index'):02d}: "
                        f"{stage1_mod.plain_text(event.get('error'))}"
                    )
                    continue
                if event.get("event") != "question":
                    continue
                deadline = None
                started_at = time.time()
                seen.add(event["index"])
                mark = "OK" if event.get("match") else "FAIL"
                if event.get("error"):
                    mark = "ERROR"
                lines.append(
                    f"{mark} {event['index']:02d} {event.get('seconds', 0):6}s "
                    f"шаги={event.get('steps')} "
                    f"токены={event.get('prompt_tokens')}+{event.get('completion_tokens')} "
                    + (f"SQL={'да' if event.get('executed') else 'нет'} " if stage3 else "")
                    + f"| {event.get('question', '')}"
                )
                if event.get("error"):
                    lines.append(f"  ошибка: {stage1_mod.plain_text(event['error'])}")
                else:
                    lines.append(
                        stage1_mod.log_answer_line(
                            event.get("answer"),
                            has_sql=bool(event.get("sql")),
                        )
                    )
                    lines.append(f"  sql: {event.get('sql')}")
                    if stage3 and event.get("trace_id"):
                        lines.append(f"  trace: {event['trace_id']}")
            if skipped:
                reason = (f"ход графа дольше {graph_limit} с" if deadline is not None
                          else f"ожидание хода дольше {stage1_mod.LOAD_LIMIT_S} с")
                lines.append(f"ПРОПУСК: {reason}. Текущий проход остановлен.")
                for index, (question, _) in enumerate(questions, start=1):
                    if index not in seen:
                        lines.append(f"SKIP {index:02d} | {question}")
            else:
                returncode = proc.wait()
                if returncode or len(seen) != len(questions):
                    raise RuntimeError(
                        f"{name}: процесс завершился с кодом {returncode}, "
                        f"получено исходов {len(seen)} из {len(questions)}. "
                        f"Запись текущего блока отменена. {stage1_mod.plain_text(last_output)}"
                    )
        finally:
            if proc.poll() is None:
                stage1_mod.kill(proc)
            sampler.stop()
            lines.append(stage1_mod.load_line(sampler, name))
            stage1_mod.unload(name)
        lines.append("")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    body = "\n".join(lines)
    load_rows = []
    for match in re.finditer(
        r"^===== ([^\n]+) =====\n(?:(?!===== )[^\n]*\n)*?(нагрузка: [^\n]+)$",
        body,
        flags=re.MULTILINE,
    ):
        tag, load = match.group(1), match.group(2)
        load_rows.append(f"{tag} | {load.removeprefix('нагрузка: ')}")
    lines.append("===== НАГРУЗКА =====")
    lines.extend(load_rows)
    lines.append("")
    if summary is not None:
        lines.extend(summary(body, runs))
        lines.append("")
    lines.append("===== КОНЕЦ =====")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Итог: {out}")


if __name__ == "__main__":
    if "--model" in sys.argv:
        name = sys.argv[sys.argv.index("--model") + 1]
        kind = sys.argv[sys.argv.index("--kind") + 1]
        run_model(name, kind, unload_each="--unstable" in sys.argv)
    else:
        parent()
