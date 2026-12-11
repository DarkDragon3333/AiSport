"""Проверка полного графа AiSport и сравнение режимов рассуждения."""

import argparse
import ast
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_2.stage_1 import stage1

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
NODE_PREFIX = "STAGE3_NODE "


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


def configure_model(tag, mode, profile, graph):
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


def ordered_path(actual, expected):
    path = iter(actual)
    return all(any(node == wanted for node in path) for wanted in expected)


def run_question(tag, mode, profile, question, expected_rows, expected_tools, trace_id):
    os.environ["MODEL"] = tag
    os.environ["EVAL2_STAGE"] = "3"
    from langchain_core.callbacks import BaseCallbackHandler
    from service.agent import agent as graph

    class GraphPath(BaseCallbackHandler):
        def on_chain_start(self, serialized, inputs, *, name=None, metadata=None, **kwargs):
            if name in ("LangGraph", "llm_call", "tool_node", "should_continue"):
                nodes.append(name)
                print(NODE_PREFIX + name, flush=True)
                if name == "LangGraph":
                    with graph.langfuse.start_as_current_observation(
                        as_type="span", name="stage3-graph-start",
                    ):
                        pass

    note = configure_model(tag, mode, profile, graph)
    nodes = []
    result = {"status": "ERROR", "trace_id": trace_id, "graph_returned": False,
              "nodes": nodes, "adapter_note": note}
    started = time.perf_counter()
    with graph.langfuse.start_as_current_observation(
        as_type="span", name="stage3-question", trace_context={"trace_id": trace_id},
        input=question, metadata={"tag": tag, "mode": mode, "profile": profile},
    ) as observation:
        try:
            answer = graph.ask(question, system_text(profile["adapter"]), graph_callback=GraphPath())
            result["graph_returned"] = True
            result.update({key: answer.get(key) for key in (
                "answer", "query", "steps", "prompt_tokens", "completion_tokens",
                "sql_executed", "tool_path",
            )})
            rows = ast.literal_eval(answer["sql_result"]) if answer.get("sql_result") else None
            result["status"] = "OK" if rows == expected_rows else "FAIL"
            result["graph_verified"] = (
                ordered_path(nodes, ["LangGraph", "llm_call", "tool_node", "llm_call"])
                and ordered_path(answer.get("tool_path", []), expected_tools)
                and bool(answer.get("sql_executed"))
            )
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
        result["seconds"] = round(time.perf_counter() - started, 3)
        observation.update(output={
            key: result.get(key) for key in
            ("status", "graph_returned", "graph_verified", "nodes", "tool_path")
        })
    print(EVENT_PREFIX + json.dumps(result, ensure_ascii=False, default=str), flush=True)
    graph.langfuse.flush()


def worker(question_job, profile, item, expected_rows):
    tag, mode = question_job["tag"], question_job["mode"]
    question, _, expected_tools = item
    attempts = []
    for attempt in range(profile["eof_retries"] + 1):
        trace_id = uuid4().hex
        payload = dict(
            tag=tag, mode=mode, profile=profile, question=question,
            expected_rows=expected_rows, expected_tools=expected_tools, trace_id=trace_id,
        )
        # Ограничиваем весь процесс вопроса, включая блокирующий вызов Ollama.
        try:
            child = subprocess.run(
                [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker"],
                input=json.dumps(payload, ensure_ascii=False), capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "LANGFUSE_FLUSH_INTERVAL": "1"},
                timeout=profile["graph_timeout_s"],
            )
            output = child.stdout
            exit_error = f"Процесс завершился с кодом {child.returncode} до записи результата."
            fallback = {"status":"ERROR", "error": exit_error}
        except subprocess.TimeoutExpired as error:
            output = error.stdout or b""
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            fallback = {"status":"TIMEOUT", "error":f"Предел вопроса {profile['graph_timeout_s']} с"}
        event = next((ln for ln in reversed(output.splitlines()) if ln.startswith(EVENT_PREFIX)), None)
        result = json.loads(event[len(EVENT_PREFIX):]) if event else fallback
        if not event:
            result["nodes"] = [ln[len(NODE_PREFIX):] for ln in output.splitlines()
                               if ln.startswith(NODE_PREFIX)]
        result["trace_id"] = trace_id
        attempts.append(result)
        eof = any(marker in result.get("error", "").lower() for marker in ("unexpected eof", "status code: -1"))
        if profile["unload_each_question"] or eof or result["status"] == "TIMEOUT":
            stage1.unload(tag)
        if not eof or attempt == profile["eof_retries"]:
            break
        time.sleep(3)
    return {"event":"question", **question_job, "question":question,
            "required_tools":expected_tools, "attempts":attempts, **attempts[-1]}


def write_event(path, event):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(event, ensure_ascii=False, default=str)+"\n")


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


def installed_modes(tag, profile, smoke):
    response = stage1.requests.post(
        f"{stage1.HOST.rstrip('/')}/api/show", json={"model":tag}, timeout=10,
    )
    response.raise_for_status()
    capabilities = response.json()["capabilities"]
    if "thinking" not in capabilities:
        return ["default"]
    return [profile["smoke_reasoning"]] if smoke else ["off","on"]


def preflight(tags, settings, selected, smoke):
    plan = {
        tag: installed_modes(tag, settings[tag], smoke) for tag in tags
    }
    with stage1.pg.connect(os.environ["DATABASE_AGENT_USER_URL"], connect_timeout=5) as db:
        db.read_only = True
        gold = [[list(row) for row in db.execute(sql).fetchall()] for _,sql,_ in selected]
    return plan, gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Три вопроса с разными маршрутами графа.")
    parser.add_argument("--tag", action="append", help="Выбрать теги. Параметр можно повторять.")
    parser.add_argument("--questions", action="store_true", help="Показать вопросы и обязательные инструменты.")
    parser.add_argument("--resume", type=Path, help="Продолжить JSONL текущей версии с теми же параметрами.")
    parser.add_argument("--export-traces", type=Path, help="Скачать трассы Langfuse по JSONL прогона.")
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

    questions = SMOKE_QUESTIONS if args.smoke else QUESTIONS
    display_questions = SMOKE_BASE_QUESTIONS if args.smoke else QUESTIONS
    if args.questions:
        for i,(q,_,tools) in enumerate(questions, 1):
            print(f"{i}. {q} | {' → '.join(tools)}")
        return

    available = stage1.models()
    tags = list(dict.fromkeys(args.tag or (SMOKE_TAGS if args.smoke else available)))
    unknown = set(tags) - set(available)
    if unknown:
        parser.error(f"Теги вне списка: {', '.join(sorted(unknown))}")
    saved_profiles = profiles()
    settings = {tag:saved_profiles.get(tag, default_profile()) for tag in tags}
    RESULTS.mkdir(exist_ok=True)
    label = "smoke" if args.smoke else "full"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = args.resume or RESULTS / f"stage3_{label}_{stamp}.jsonl"
    text_log = path.with_suffix(".txt")

    def report(message):
        print(message, flush=True)
        with text_log.open("a", encoding="utf-8") as log:
            print(message, file=log)

    manifest = {
        "event":"manifest", "format":2, "smoke":args.smoke, "tags":tags, "profiles":settings,
        "questions":[{"question":q,"sql":sql,"required_tools":needs} for q,sql,needs in questions],
    }
    if args.resume:
        saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if not saved or saved[0] != manifest:
            parser.error("Для продолжения нужен журнал текущей версии с теми же тегами, вопросами и профилями.")
    else:
        write_event(path,manifest)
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
        plan,gold = preflight(tags, settings, questions, args.smoke)
    except (stage1.requests.RequestException, stage1.pg.Error, KeyError, ValueError) as error:
        write_event(path,{"event":"blocked","phase":"preflight","error":str(error)})
        report(f"Старт заблокирован: {error}")
        raise SystemExit(1) from None
    write_event(path,{"event":"plan","modes":plan})
    print(f"Вопросов: {len(questions)}. Тегов: {len(tags)}. "
          f"Проходов: {sum(map(len, plan.values()))}.", flush=True)
    completed = {(e["tag"],e["mode"],e["index"]):e for e in saved if e["event"]=="question"}
    loads = {(e["tag"], e["mode"]): e["text"] for e in saved if e["event"] == "load"}
    for tag,modes in plan.items():
        profile = settings[tag]
        for mode in modes:
            pending = [(index, item, expected)
                       for index, (item, expected) in enumerate(zip(questions, gold), 1)
                       if (tag, mode, index) not in completed]
            if not pending:
                continue
            sampler = stage1.LoadSampler(model_name=tag)
            sampler.start()
            try:
                for index, item, expected in pending:
                    job = dict(tag=tag, mode=mode, index=index)
                    row = worker(job, profile, item, expected)
                    completed[tag, mode, index] = row
                    write_event(path, row)
                    with text_log.open("a", encoding="utf-8") as log:
                        if index == pending[0][0]:
                            print(f"\n===== {tag} [{mode}] =====", file=log)
                            print(f"адаптер: {profile['adapter']}", file=log)
                            if row.get("adapter_note"):
                                print(f"  {row['adapter_note']}", file=log)
                        log_question(log, row, display_questions[index - 1][0])
                    print(f"{tag} [{mode}] Q{index:02d} {row['status']} граф={row.get('graph_verified',False)}", flush=True)
            finally:
                sampler.stop()
                load = stage1.load_line(sampler, tag)
                loads[tag, mode] = load
                write_event(path, dict(event="load", tag=tag, mode=mode, text=load))
                with text_log.open("a", encoding="utf-8") as log:
                    print(load, file=log)
                if not profile["unload_each_question"]:
                    stage1.unload(tag)
    summary = []
    for tag,modes in plan.items():
        for mode in modes:
            rows = [completed[tag,mode,i] for i in range(1,len(questions)+1)]
            timed = [r["seconds"] for r in rows if "seconds" in r]
            summary.append(dict(tag=tag,mode=mode,ok=sum(r["status"]=="OK" for r in rows),
                                total=len(rows),graph_verified=sum(bool(r.get("graph_verified")) for r in rows),
                                mean_seconds=statistics.mean(timed) if timed else None,
                                statuses={status:sum(r["status"]==status for r in rows)
                                          for status in ("OK", "FAIL", "ERROR", "TIMEOUT")}))
    paired = {
        tag: [
            {"index": i, "off": completed[tag,"off",i]["status"], "on": completed[tag,"on",i]["status"]}
            for i in range(1,len(questions)+1)
        ]
        for tag,modes in plan.items() if modes == ["off","on"]
    }
    write_event(path,{"event":"summary","passes":summary,"paired":paired})
    totals = f"Всего совпадений с эталоном SQL: {sum(row['ok'] for row in summary)}/{sum(row['total'] for row in summary)}."
    with text_log.open("a", encoding="utf-8") as log:
        log_load_summary(log, loads)
    print(f"Прогон завершён. {totals}", flush=True)
    if args.smoke:
        from eval_2.stage_3.trace_export import export_traces
        export_traces(path)
        if not all(row["graph_verified"] == row["total"] for row in summary):
            raise SystemExit("Как минимум один обязательный маршрут графа не подтверждён.")


if __name__ == "__main__":
    main()

