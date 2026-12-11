"""Проверка полного графа AiSport и сравнение режимов рассуждения."""

import argparse
import io
import json
import math
import os
import statistics
import subprocess
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_2.stage_1 import stage1
from eval_2.stage_3 import manifest as provenance
from eval_2.stage_3.evaluation import counters, evaluate, legacy_score, ordered_path
from eval_2.stage_3.telemetry import (
    METRICS, AttemptTelemetry, Redactor, append_event, masked_observation, read_events, utc_now,
)
from service.agent import research

RESULTS = HERE / "results"
PROFILE_DIR = HERE / "models_detting"
GOALS = "SELECT COUNT(*) FROM goals WHERE is_own_goal = false"
MESSI = GOALS + " AND player_id = 5503"
GOAL_QUESTIONS = [
    ("Сколько всего голов забил Lionel Messi?", MESSI),
    ("Сколько всего голов забил Andrés Iniesta?", GOALS + " AND player_id = 5216"),
    ("Сколько всего голов забил David Villa?", GOALS + " AND player_id = 12737"),
    ("Сколько голов забил Diego Forlán?", GOALS + " AND player_id = 26199"),
    ("Сколько пенальти забил Lionel Messi?", MESSI + " AND goal_type = 'Penalty'"),
    ("Сколько голов со штрафных забил Lionel Messi?", MESSI + " AND goal_type = 'Free Kick'"),
    ("Сколько голов с игры забил Lionel Messi?", MESSI + " AND goal_type = 'Open Play'"),
    ("Сколько голов головой забил Lionel Messi?", MESSI + " AND body_part = 'Head'"),
    ("Сколько голов левой ногой забил Lionel Messi?", MESSI + " AND body_part = 'Left Foot'"),
    ("Сколько голов правой ногой забил Lionel Messi?", MESSI + " AND body_part = 'Right Foot'"),
]
QUESTIONS = [
    (question, sql, ["run_sql"]) for question, sql in stage1.QUESTIONS
] + [(question, sql, ["find_player", "run_sql"]) for question, sql in GOAL_QUESTIONS]
SMOKE_BASE_QUESTIONS = [QUESTIONS[0], QUESTIONS[2], QUESTIONS[len(stage1.QUESTIONS)]]
SMOKE_QUESTIONS = [
    SMOKE_BASE_QUESTIONS[0],
    (SMOKE_BASE_QUESTIONS[1][0] + " Сначала вызови get_schema_from_db, затем run_sql.",
     SMOKE_BASE_QUESTIONS[1][1], ["get_schema_from_db", "run_sql"]),
    (SMOKE_BASE_QUESTIONS[2][0] + " Сначала вызови get_schema_from_db, "
     "затем find_player, затем run_sql с полученным player_id.",
     MESSI, ["get_schema_from_db", "find_player", "run_sql"]),
]
SMOKE_TAGS = [
    "gemma4:e4b", "qwen3.5:4b", "hf.co/MTSAIR/Cotype-Nano-GGUF:cotype_nano_bf16.gguf",
    "hf.co/MTSAIR/Kodify-Nano-GGUF:Kodify_Nano.gguf", "phi4-mini:latest",
]
REASONING = {"off": False, "on": True, "default": None}
EVENT_PREFIX = "STAGE3_RESULT "
FORMAT = 3


def profiles():
    settings = {}
    for path in sorted(PROFILE_DIR.glob("*.json")):
        profile = json.loads(path.read_text(encoding="utf-8"))
        tag = profile.pop("tag")
        if tag in settings:
            raise ValueError(f"Повтор профиля для тега {tag}")
        profile["file"] = path.name
        settings[tag] = profile
    adapters_dir = HERE / "adapters"
    adapter_tags = {
        tag
        for filename in ("models_text_tool.txt", "models_no_tools.txt", "models_reasoning_retry.txt")
        for line in (adapters_dir / filename).read_text(encoding="utf-8").splitlines()
        if (tag := line.split("#", 1)[0].strip())
    }
    if set(settings) != adapter_tags:
        raise ValueError(
            f"Профили и списки адаптеров расходятся: {sorted(set(settings) ^ adapter_tags)}"
        )
    return settings


def default_profile():
    return {
        "adapter": "native", "temperature": 0, "num_ctx": 4096, "num_predict": None,
        "graph_timeout_s": 180, "unload_each_question": False, "eof_retries": 0,
        "smoke_reasoning": "off",
    }


def configure_model(tag, mode, profile, graph, capture=None):
    from importlib import import_module
    from langchain_ollama import ChatOllama

    kwargs = {
        "model": tag, "base_url": stage1.HOST, "temperature": profile["temperature"],
        "num_ctx": profile["num_ctx"],
    }
    if profile["num_predict"] is not None:
        kwargs["num_predict"] = profile["num_predict"]
    if REASONING[mode] is not None:
        kwargs["reasoning"] = REASONING[mode]
    if capture is not None:
        kwargs["sync_client_kwargs"] = capture.client_options()
    chat = ChatOllama(**kwargs)
    adapter = profile["adapter"]
    if adapter == "native":
        graph.model = chat
        graph.model_with_tools = chat.bind_tools(graph.tools)
        return "использует родные вызовы инструментов"
    module = import_module(f"eval_2.stage_3.adapters.{adapter}.run")
    if adapter == "deepseek_r1":
        return module.apply(chat, graph, reasoning=REASONING[mode])
    return module.apply(chat, graph)


def system_text(adapter):
    tools = (
        '\nПри явном запросе схемы первым вызови get_schema_from_db.'
        '\nДля вопроса о названном игроке сначала вызови find_player с его именем. '
        'Подставь полученный player_id в SQL. Для обычных голов исключи автоголы.'
    )
    if adapter != "native":
        tools += (
            '\nФормат текстового вызова: {"name":"get_schema_from_db","arguments":{}}, '
            '{"name":"find_player","arguments":{"player_name":"<имя игрока>"}} '
            'или {"name":"run_sql","arguments":{"query":"<SQL>"}}. '
            'Передавай один вызов за ход и используй результат инструмента.'
        )
    return stage1.system_text() + tools


def run_question(tag, mode, profile, question, expected_rows, expected_tools, trace_id,
                 parent_span_id, progress_path, diagnostic):
    os.environ["MODEL"] = tag
    os.environ["EVAL2_STAGE"] = "3"
    from langchain_core.callbacks import BaseCallbackHandler
    from langfuse import Langfuse

    redact = Redactor()
    Langfuse(mask=redact)
    from service.agent import agent as graph

    capture = AttemptTelemetry(Path(progress_path), redact, diagnostic=diagnostic)

    class GraphPath(BaseCallbackHandler):
        def on_chain_start(self, serialized, inputs, *, name=None, metadata=None, **kwargs):
            if name in ("LangGraph", "llm_call", "tool_node", "should_continue"):
                nodes.append(name)
                capture.emit("node", name=name)
                if name == "LangGraph":
                    with graph.langfuse.start_as_current_observation(
                        as_type="span", name="stage3-graph-start",
                    ):
                        pass

    note = configure_model(tag, mode, profile, graph, capture)
    nodes = []
    result = {"status": "ERROR", "trace_id": trace_id, "graph_returned": False,
              "nodes": nodes, "adapter_note": note}
    started = time.perf_counter()
    with capture.observation(
        graph.langfuse,
        as_type="span", name="stage3-question",
        trace_context={"trace_id": trace_id, "parent_span_id": parent_span_id},
        input=question, metadata={"tag": tag, "mode": mode, "profile": profile},
    ) as observation:
        token = research.observer.set(capture)
        try:
            answer = graph.ask(question, system_text(profile["adapter"]), graph_callback=GraphPath())
            result["graph_returned"] = True
            result.update({key: answer.get(key) for key in (
                "answer", "query", "steps", "prompt_tokens", "completion_tokens",
                "sql_executed", "tool_path",
            )})
            result["status"], reason = legacy_score(answer, expected_rows)
            if reason:
                result.update(evaluation_error=reason, error=reason)
            result["graph_verified"] = (
                ordered_path(nodes, ["LangGraph", "llm_call", "tool_node", "llm_call"])
                and ordered_path(answer.get("tool_path", []), expected_tools)
                and bool(answer.get("sql_executed"))
            )
        except Exception as error:
            result.update(error=f"{type(error).__name__}: {error}", error_type=type(error).__name__)
        finally:
            research.observer.reset(token)
        if capture.recording_error:
            result["telemetry_error"] = capture.recording_error
        result["seconds"] = round(time.perf_counter() - started, 3)
        observation.update(output={
            key: result.get(key) for key in
            ("status", "graph_returned", "graph_verified", "nodes", "tool_path")
        })
    print(EVENT_PREFIX + json.dumps(redact(result), ensure_ascii=False), flush=True)
    graph.langfuse.flush()


def run_child(payload, timeout):
    command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker"]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "LANGFUSE_FLUSH_INTERVAL": "1"},
    ) as child:
        expired = False
        try:
            output, _ = child.communicate(json.dumps(payload, ensure_ascii=False), timeout=timeout)
        except subprocess.TimeoutExpired:
            expired = True
            if os.name == "nt" and child.poll() is None:
                # The Windows venv launcher can have a separate Python child holding the pipes.
                try:
                    subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                                   capture_output=True, timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            child.kill()
            output, _ = child.communicate()
        return output, child.returncode, expired


def unload_model(tag, redact):
    output = io.StringIO()
    with redirect_stdout(output):
        stage1.unload(tag)
    if message := output.getvalue():
        print(redact(message), end="", flush=True)


def worker(question_job, profile, item, expected_rows, *, journal, run_id, client, redact, diagnostic):
    tag, mode = question_job["tag"], question_job["mode"]
    question, expected_sql, expected_tools = item
    attempts = []
    timeout = profile["graph_timeout_s"]
    directory = journal.with_name(journal.stem + "_telemetry")
    directory.mkdir(exist_ok=True)
    for attempt_no in range(1, profile["eof_retries"] + 2):
        trace_id = uuid4().hex
        attempt_id = uuid4().hex
        progress_path = directory / f"{attempt_id}.jsonl"
        progress_path.touch(exist_ok=False)
        resident = provenance.optional_api("ps").get("models")
        loaded = next((model for model in (resident if isinstance(resident, list) else [])
                       if model.get("name") == tag or model.get("model") == tag), {})
        attempt = dict(
            **question_job, run_id=run_id, trace_id=trace_id, attempt_id=attempt_id, attempt_no=attempt_no,
            started_at=utc_now(), timeout_s=timeout,
            model_resident_before_attempt=bool(loaded) if isinstance(resident, list) else None,
            resident_bytes=loaded.get("size"), resident_vram_bytes=loaded.get("size_vram"),
            telemetry_path=progress_path.relative_to(journal.parent).as_posix(),
        )
        with masked_observation(
            client, redact,
            as_type="span", name="stage3-attempt", trace_context={"trace_id": trace_id}, metadata=attempt,
        ) as root:
            attempt["parent_span_id"] = root.id
            append_event(journal, dict(event="attempt_start", **attempt), redact)
            payload = dict(
                tag=tag, mode=mode, profile=profile, question=question, expected_rows=expected_rows,
                expected_tools=expected_tools, trace_id=trace_id, parent_span_id=root.id,
                progress_path=str(progress_path.resolve()), diagnostic=diagnostic,
            )
            started = time.perf_counter()
            try:
                output, exit_code, expired = run_child(payload, timeout)
                launch_error = None
            except OSError as error:
                output, exit_code, expired, launch_error = "", None, False, type(error).__name__
            elapsed = time.perf_counter() - started
            finished_at = utc_now()
            event = next((line for line in reversed(output.splitlines()) if line.startswith(EVENT_PREFIX)), None)
            events = read_events(progress_path)
            if expired or not event or exit_code:
                seen = {row["call_id"] for row in events if row["event"] == "ollama_metrics"}
                for row in tuple(events):
                    if row["event"] == "ollama_start" and row["call_id"] not in seen:
                        missing = dict(event="ollama_metrics", timestamp=finished_at, call_id=row["call_id"],
                                       done=False, missing=dict.fromkeys(METRICS, "worker_interrupted"),
                                       **dict.fromkeys(METRICS))
                        # A killed worker can leave a partial line. Keep it intact for forensics.
                        events.append(missing)
                # Save the recovered metrics in the parent record, not in the worker's file.
            if event:
                result = json.loads(event[len(EVENT_PREFIX):])
            else:
                result = dict(
                    status="TIMEOUT" if expired else "ERROR", graph_returned=False, seconds=round(elapsed, 3),
                    error=(f"Предел вопроса {timeout} с" if expired else
                           launch_error or f"Процесс завершился с кодом {exit_code} до записи результата."),
                    nodes=[row["name"] for row in events if row["event"] == "node"],
                )
            completion_reason = (
                "deadline" if expired else "worker_launch_failed" if launch_error else
                "worker_exit" if not event or exit_code else
                result.get("evaluation_error") or result.get("error_type") or "returned"
            )
            result.update(
                **attempt, finished_at=finished_at, elapsed_s=elapsed, exit_code=exit_code,
                completion_reason=completion_reason, child_trace_incomplete=expired or not event or exit_code != 0,
                attempt_status=("timeout" if expired else "error" if not event or exit_code
                                or not result.get("graph_returned") else "completed"),
                counters=counters(events), interrupted_calls=[
                    row for row in events if row["event"] == "ollama_metrics"
                    and row.get("missing", {}).get("eval_count") == "worker_interrupted"
                ],
            )
            result.setdefault("telemetry_error", None)
            result["evaluation"] = evaluate(result, events, expected_sql, expected_rows, expected_tools)
            result["legacy_status"] = result["status"]
            append_event(journal, dict(
                event="attempt_end", **attempt, **{key: result[key] for key in (
                    "status", "attempt_status", "finished_at", "elapsed_s", "exit_code",
                    "completion_reason", "child_trace_incomplete", "counters", "evaluation",
                    "interrupted_calls", "telemetry_error",
                )},
            ), redact)
            root.update(output={key: result[key] for key in (
                "status", "attempt_status", "graph_returned", "completion_reason", "child_trace_incomplete",
                "counters", "evaluation", "telemetry_error",
            )})
        attempts.append(result)
        eof = any(marker in result.get("error", "").lower() for marker in ("unexpected eof", "status code: -1"))
        if profile["unload_each_question"] or eof or result["status"] == "TIMEOUT":
            unload_model(tag, redact)
        if not eof or attempt_no == profile["eof_retries"] + 1:
            break
        time.sleep(3)
    return {"event":"question", **question_job, "question":question,
            "required_tools":expected_tools, "attempts":attempts, **attempts[-1]}


def log_question(log, row, question):
    for attempt in row["attempts"][:-1]:
        print(f"  eof_retry Q{row['index']:02d}: {stage1.plain_text(attempt.get('error'))}", file=log)
    print(f"{row['status']} {row['index']:02d} {row.get('seconds', 0):6}s "
          f"шаги={row.get('steps')} "
          f"токены={row.get('prompt_tokens')}+{row.get('completion_tokens')} | {question}", file=log)
    if row.get("error"):
        print(f"  ошибка: {stage1.plain_text(row['error'])}", file=log)
    else:
        print(stage1.log_answer_line(row.get("answer"), has_sql=bool(row.get("query"))), file=log)
        print(f"  sql: {row.get('query')}", file=log)


def log_load_summary(log, loads):
    print("\n===== НАГРУЗКА =====", file=log)
    for (tag, mode), load in loads.items():
        print(f"{tag} [{mode}] | {load.removeprefix('нагрузка: ')}", file=log)
    print("\n===== КОНЕЦ =====", file=log)


def show_model(tag):
    response = stage1.requests.post(
        f"{stage1.HOST.rstrip('/')}/api/show", json={"model":tag}, timeout=10,
    )
    response.raise_for_status()
    return response.json()


def preflight(tags, settings, selected, smoke):
    installed = {record["name"]: record for record in provenance.optional_api("tags").get("models", [])}
    plan, models = {}, {}
    for tag in tags:
        show = show_model(tag)
        if "thinking" in show["capabilities"]:
            plan[tag] = [settings[tag]["smoke_reasoning"]] if smoke else ["off", "on"]
        else:
            plan[tag] = ["default"]
        models[tag] = provenance.model_metadata(tag, show, installed.get(tag, {}), settings[tag],
                                               plan[tag], REASONING)
    with stage1.pg.connect(os.environ["DATABASE_AGENT_USER_URL"], connect_timeout=5) as db:
        db.read_only = True
        db.isolation_level = stage1.pg.IsolationLevel.REPEATABLE_READ
        gold = [[list(row) for row in db.execute(sql).fetchall()] for _,sql,_ in selected]
        data = provenance.db_snapshot(db)
    return plan, gold, data, models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Три вопроса с разными маршрутами графа.")
    parser.add_argument("--tag", action="append", help="Выбрать теги. Параметр можно повторять.")
    parser.add_argument("--questions", action="store_true", help="Показать вопросы и обязательные инструменты.")
    parser.add_argument("--question-number", type=int, action="append", metavar="N",
                        help="В режиме --smoke выбрать вопрос из полного списка по номеру. Можно повторять.")
    parser.add_argument("--case", action="append", nargs=3, metavar=("TAG", "MODE", "N[,N]"),
                        help="Выбрать тег, режим и номера вопросов полного этапа. Можно повторять.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS, help="Каталог журналов нового прогона.")
    parser.add_argument("--resume", type=Path, help="Продолжить JSONL текущей версии с теми же параметрами.")
    parser.add_argument("--export-traces", type=Path, help="Скачать трассы Langfuse по JSONL прогона.")
    parser.add_argument("--diagnostic", action="store_true", help="Сохранить очищенные payload и поля ответа Ollama.")
    parser.add_argument("--hardware-interval", type=float, help="Интервал временного ряда нагрузки, секунды.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        payload = json.load(sys.stdin)
        payload["expected_rows"] = [tuple(row) for row in payload["expected_rows"]]
        run_question(**payload)
        return
    if args.export_traces:
        from eval_2.stage_3.trace_export import export_traces
        export_traces(args.export_traces)
        return
    if args.hardware_interval is not None and (
        not math.isfinite(args.hardware_interval) or args.hardware_interval <= 0
    ):
        parser.error("--hardware-interval должен быть положительным.")

    cases = {}
    if args.case:
        if args.smoke or args.question_number or args.tag:
            parser.error("--case нельзя сочетать с --smoke, --question-number или --tag.")
        for tag, mode, numbers in args.case:
            try:
                indices = [int(value) for value in numbers.split(",")]
            except ValueError:
                parser.error("--case требует номера вопросов через запятую.")
            if mode not in REASONING or any(not 1 <= n <= len(QUESTIONS) for n in indices):
                parser.error(f"Неверный режим или номер вопроса в --case: {tag} {mode} {numbers}.")
            schedule = cases.setdefault(tag, {}).setdefault(mode, [])
            schedule[:] = list(dict.fromkeys(schedule + indices))
        question_numbers = sorted({number for modes in cases.values() for ids in modes.values() for number in ids})
        questions = [QUESTIONS[number - 1] for number in question_numbers]
        display_questions = questions
    elif args.question_number:
        if not args.smoke or any(not 1 <= number <= len(QUESTIONS) for number in args.question_number):
            parser.error(f"--question-number требует --smoke и номер от 1 до {len(QUESTIONS)}.")
        question_numbers = list(dict.fromkeys(args.question_number))
        questions = [QUESTIONS[number - 1] for number in question_numbers]
        display_questions = questions
    else:
        questions = SMOKE_QUESTIONS if args.smoke else QUESTIONS
        display_questions = SMOKE_BASE_QUESTIONS if args.smoke else QUESTIONS
        question_numbers = list(range(1, len(questions) + 1))
    display_by_number = dict(zip(question_numbers, display_questions))
    if args.questions:
        for i,(q,_,tools) in zip(question_numbers, questions):
            print(f"{i}. {q} | {' → '.join(tools)}")
        return

    available = stage1.models()
    tags = list(dict.fromkeys(list(cases) or args.tag or (SMOKE_TAGS if args.smoke else available)))
    unknown = set(tags) - set(available)
    if unknown:
        parser.error(f"Теги вне списка: {', '.join(sorted(unknown))}")
    saved_profiles = profiles()
    settings = {tag:saved_profiles.get(tag, default_profile()) for tag in tags}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    label = "selected" if cases else "smoke" if args.smoke else "full"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = args.resume or args.output_dir / f"stage3_{label}_{stamp}.jsonl"
    text_log = path.with_suffix(".txt")
    redact = Redactor()
    from langfuse import Langfuse
    client = Langfuse(mask=redact)

    def write_event(path, event):
        append_event(path, event, redact)

    def report(message):
        print(message, flush=True)
        with text_log.open("a", encoding="utf-8") as log:
            print(message, file=log)

    manifest = {
        "event":"manifest", "format":FORMAT, "smoke":args.smoke, "tags":tags, "profiles":settings,
        "questions":[{"question":q,"sql":sql,"required_tools":needs} for q,sql,needs in questions],
        "diagnostic": args.diagnostic, "hardware_interval_s": args.hardware_interval,
    }
    if args.question_number or cases:
        manifest["question_numbers"] = question_numbers
    if cases:
        manifest["cases"] = cases
    if args.resume:
        saved = read_events(path)
        if not saved or any(saved[0].get(key) != value for key, value in manifest.items()):
            parser.error("Для продолжения нужен журнал текущей версии с теми же тегами, вопросами и профилями.")
    else:
        saved = []
    if not text_log.exists():
        with text_log.open("w", encoding="utf-8") as log:
            print(f"Файл: {text_log.name}", file=log)
            print("Этап 3. Проверка полного графа и режимов рассуждения.", file=log)
            print("Настройки и предел хода графа задаются профилем модели.", file=log)
            print(f"Модели: {', '.join(tags)}", file=log)
    if args.resume:
        print(f"Продолжение {path.name}", flush=True)
    print(f"Журнал: {path}\nТекстовый лог: {text_log}", flush=True)
    try:
        plan, gold, data, specs = preflight(tags, settings, questions, args.smoke)
        for tag, requested_modes in cases.items():
            unknown_modes = set(requested_modes) - set(plan[tag])
            if unknown_modes:
                raise ValueError(f"Модель {tag} не поддерживает выбранный режим: {sorted(unknown_modes)}.")
            plan[tag] = list(requested_modes)
            specs[tag]["requested_generation"] = {
                mode: specs[tag]["requested_generation"][mode] for mode in requested_modes
            }
        prompts = {adapter: provenance.sha256(system_text(adapter))
                   for adapter in sorted({profile["adapter"] for profile in settings.values()})}
        metadata = provenance.run_metadata(ROOT, HERE, questions, gold, data, specs, prompts)
    except (stage1.requests.RequestException, stage1.pg.Error, KeyError, ValueError) as error:
        if not saved:
            write_event(path, dict(manifest, run_id=uuid4().hex))
        write_event(path, {"event":"blocked", "phase":"preflight", "error":str(error)})
        report(redact(f"Старт заблокирован: {error}"))
        raise SystemExit(1) from None
    if saved:
        if not saved[0].get("hashes"):
            parser.error("Этот журнал был заблокирован до начала прогона. Запустите новый прогон.")
        for key in ("git_commit", "hashes", "dataset", "models", "versions"):
            if saved[0][key] != redact(metadata[key]):
                parser.error(f"Для продолжения должны совпадать метаданные: {key}.")
        if any(event["event"] == "summary" for event in saved):
            parser.error("Прогон уже завершён.")
        run_id = saved[0]["run_id"]
        # Don't append after a trailing partial JSON record left by a process crash.
        if not path.read_bytes().endswith(b"\n"):
            parser.error("Журнал оканчивается повреждённой строкой; исправьте её перед продолжением.")
    else:
        run_id = uuid4().hex
        write_event(path, dict(manifest, run_id=run_id, **metadata))
    schedule = cases or {tag: {mode: question_numbers for mode in modes} for tag, modes in plan.items()}
    write_event(path, {"event":"plan", "modes":plan, "question_schedule":schedule})
    print(f"Вопросов: {len(questions)}. Тегов: {len(tags)}. "
          f"Проходов: {sum(map(len, plan.values()))}. "
          f"Тестов: {sum(len(ids) for modes in schedule.values() for ids in modes.values())}.", flush=True)
    completed = {(e["tag"],e["mode"],e["index"]):e for e in saved if e["event"]=="question"}
    loads = {(e["tag"], e["mode"]): e["text"] for e in saved if e["event"] == "load"}
    for tag,modes in plan.items():
        profile = settings[tag]
        for mode in modes:
            pending = [(index, item, expected)
                       for index, item, expected in zip(question_numbers, questions, gold)
                        if index in schedule[tag][mode] and (tag, mode, index) not in completed]
            if not pending:
                continue
            if args.hardware_interval is None:
                sampler = stage1.LoadSampler(model_name=tag)
            else:
                from eval_2.stage_3.hardware import HardwareSampler
                sampler = HardwareSampler(tag, mode, args.hardware_interval,
                                          path.with_suffix(".hardware.jsonl"), redact, run_id)
            sampler.start()
            try:
                for index, item, expected in pending:
                    job = dict(tag=tag, mode=mode, index=index)
                    row = worker(job, profile, item, expected, journal=path, run_id=run_id, client=client,
                                 redact=redact, diagnostic=args.diagnostic)
                    completed[tag, mode, index] = row
                    write_event(path, row)
                    with text_log.open("a", encoding="utf-8") as log:
                        if index == pending[0][0]:
                            print(f"\n===== {tag} [{mode}] =====", file=log)
                            print(f"адаптер: {profile['adapter']}", file=log)
                            if row.get("adapter_note"):
                                print(f"  {row['adapter_note']}", file=log)
                        log_question(log, row, display_by_number[index][0])
                    print(f"{tag} [{mode}] Q{index:02d} {row['status']} граф={row.get('graph_verified',False)}", flush=True)
            finally:
                sampler.stop()
                load = redact(stage1.load_line(sampler, tag))
                loads[tag, mode] = load
                write_event(path, dict(event="load", tag=tag, mode=mode, text=load))
                with text_log.open("a", encoding="utf-8") as log:
                    print(load, file=log)
                if not profile["unload_each_question"]:
                    unload_model(tag, redact)
    summary = []
    for tag,modes in plan.items():
        for mode in modes:
            rows = [completed[tag,mode,i] for i in schedule[tag][mode]]
            timed = [r["seconds"] for r in rows if "seconds" in r]
            summary.append(dict(tag=tag,mode=mode,ok=sum(r["status"]=="OK" for r in rows),
                                total=len(rows),graph_verified=sum(bool(r.get("graph_verified")) for r in rows),
                                mean_seconds=statistics.mean(timed) if timed else None,
                                statuses={status:sum(r["status"]==status for r in rows)
                                          for status in ("OK", "FAIL", "ERROR", "TIMEOUT")}))
    paired = {
        tag: [
            {"index": i, "off": completed[tag,"off",i]["status"], "on": completed[tag,"on",i]["status"]}
            for i in schedule[tag]["off"] if i in schedule[tag]["on"]
        ]
        for tag,modes in plan.items() if set(modes) == {"off","on"}
    }
    write_event(path,{"event":"summary","passes":summary,"paired":paired})
    totals = f"Всего совпадений с эталоном SQL: {sum(row['ok'] for row in summary)}/{sum(row['total'] for row in summary)}."
    with text_log.open("a", encoding="utf-8") as log:
        log_load_summary(log, loads)
    print(f"Прогон завершён. {totals}", flush=True)
    client.flush()
    if args.smoke or cases:
        from eval_2.stage_3.trace_export import export_traces
        export_traces(path)
        if args.smoke and not all(row["graph_verified"] == row["total"] for row in summary):
            raise SystemExit("Как минимум один обязательный маршрут графа не подтверждён.")


if __name__ == "__main__":
    main()

