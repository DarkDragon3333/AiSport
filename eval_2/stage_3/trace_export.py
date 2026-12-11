"""Download detailed Langfuse observations and index them alongside local telemetry."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv
from langfuse import get_client

from eval_2.stage_3.evaluation import counters, tool_records
from eval_2.stage_3.telemetry import METRICS, Redactor, read_events

FIELDS = "core,basic,io,model,metrics,metadata,usage"
OBSERVATION_ALIASES = {
    "trace_id": "traceId",
    "end_time": "endTime",
    "parent_observation_id": "parentObservationId",
    "usage_details": "usageDetails",
    "time_to_first_token": "timeToFirstToken",
}


def expected_attempts(events):
    attempts = {}
    seen = set()
    for event in events:
        kind = event["event"]
        if kind == "attempt_start":
            trace = event["trace_id"]
            if trace in attempts:
                raise ValueError("Duplicate attempt_start trace_id")
            attempts[trace] = dict(event, status="INTERRUPTED", child_trace_incomplete=True)
        if kind == "attempt_end":
            trace = event["trace_id"]
            if trace not in attempts or attempts[trace]["event"] == "attempt_end":
                raise ValueError("Missing or duplicate attempt_end trace_id")
            attempts[trace] = event
        if kind == "question":
            for attempt in event["attempts"]:
                trace = attempt["trace_id"]
                if trace in seen:
                    raise ValueError("Duplicate question attempt trace_id")
                seen.add(trace)
                if trace in attempts:
                    fields = ("status", "attempt_id", "telemetry_path", "counters", "evaluation", "completion_reason")
                    if any(attempts[trace].get(key) != attempt.get(key) for key in fields):
                        raise ValueError("Question and attempt records disagree")
                attempts.setdefault(trace, dict(
                    attempt, tag=event["tag"], mode=event["mode"], index=event["index"],
                ))
    return attempts


def fetch_observations(client, attempt):
    trace = attempt["trace_id"]
    parent = attempt.get("parent_span_id")
    observations = []
    for retry in range(4):
        try:
            observations = [
                obs.model_dump(mode="json")
                for page in client.iter_observation_pages(trace_id=trace, fields=FIELDS)
                for obs in page.data
            ]
        except Exception as error:
            return [], type(error).__name__
        has_parent = not parent or any(obs.get("id") == parent for obs in observations)
        has_child = (not parent or attempt.get("child_trace_incomplete")
                     or any(obs.get("name") == "stage3-question" for obs in observations))
        generations = sum(obs.get("type", "").upper() == "GENERATION" for obs in observations)
        needed = 0 if attempt.get("child_trace_incomplete") else attempt.get("counters", {}).get("ollama_calls", 0)
        if observations and has_parent and has_child and generations >= needed:
            break
        if retry < 3:
            time.sleep(5)
    return observations, None


def as_dict(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def observation_field(observation, field):
    value = observation.get(field)
    return value if value is not None else observation.get(OBSERVATION_ALIASES[field])


def check_attempt(attempt, observations, events):
    ids = [obs.get("id") for obs in observations]
    problems = []
    if not ids or any(not oid for oid in ids):
        problems.append("missing_observations")
    if len(ids) != len(set(ids)):
        problems.append("duplicate_observation_ids")
    if any(observation_field(obs, "trace_id") != attempt["trace_id"] for obs in observations):
        problems.append("trace_id_mismatch")
    parent_id = attempt.get("parent_span_id")
    child = next((obs for obs in observations if obs.get("name") == "stage3-question"), {})
    child_output = as_dict(child.get("output"))
    route_ok = child_output.get("graph_verified") if child_output.get("graph_returned") else None
    if not parent_id:  # Format 2 didn't have a parent attempt or local per-call usage.
        return problems, route_ok, {}
    if attempt.get("telemetry_error"):
        problems.append("local_telemetry_write_error")

    parent = next((obs for obs in observations if obs.get("id") == parent_id), {})
    parent_output = as_dict(parent.get("output"))
    if parent.get("name") != "stage3-attempt" or not observation_field(parent, "end_time"):
        problems.append("missing_closed_parent")
    if child and observation_field(child, "parent_observation_id") != parent_id:
        problems.append("wrong_child_parent")
    if not attempt.get("child_trace_incomplete") and not observation_field(child, "end_time"):
        problems.append("missing_closed_child")
    if attempt.get("counters") != counters(events):
        problems.append("local_counters_mismatch")
    if any(parent_output.get(key) != attempt.get(key)
           for key in ("status", "counters", "completion_reason", "evaluation")):
        problems.append("parent_output_mismatch")
    if not attempt.get("child_trace_incomplete") and child_output.get("status") != attempt.get("status"):
        problems.append("child_status_mismatch")

    generations = {}
    for obs in observations:
        inv = as_dict(obs.get("metadata")).get("invocation_id")
        if inv and obs.get("type", "").upper() == "GENERATION":
            if inv in generations:
                problems.append("duplicate_generation")
            generations[inv] = obs
    final_metrics = {e["call_id"]: e for e in events if e["event"] == "ollama_metrics"}
    completed_messages = {e["invocation_id"] for e in events if e["event"] == "model_message"}
    by_call = {}
    for e in events:
        if e["event"] != "ollama_start":
            continue
        call_id, invocation = e["call_id"], e["invocation_id"]
        metrics = final_metrics.get(call_id, {})
        if any(metrics.get(key) is None and not metrics.get("missing", {}).get(key) for key in METRICS):
            problems.append("unexplained_missing_ollama_metrics")
        generation = generations.get(invocation, {})
        usage = as_dict(observation_field(generation, "usage_details"))
        missing_usage = {}
        for api, lf in (("prompt_eval_count", "input"), ("eval_count", "output")):
            if usage.get(lf) is None:
                missing_usage[lf] = ("no_generation_observation" if not generation else
                                     "callback_did_not_report_usage")
            elif metrics.get(api) is not None and usage[lf] != metrics[api]:
                problems.append("generation_token_mismatch")
        if invocation in completed_messages and not generation and not attempt.get("child_trace_incomplete"):
            problems.append("missing_completed_generation")
        ttft = observation_field(generation, "time_to_first_token")
        by_call[call_id] = dict(
            observation_id=generation.get("id"), usage=usage, usage_missing=missing_usage,
            time_to_first_token=ttft,
            ttft_missing_reason=None if ttft is not None else "not_reported_by_langfuse",
        )
    return sorted(set(problems)), route_ok, by_call


def local_events(journal, attempt):
    relative = attempt.get("telemetry_path")
    if not relative:
        return []
    directory = journal.with_name(journal.stem + "_telemetry").resolve()
    path = (journal.parent / relative).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Invalid telemetry_path")
    return read_events(path) + attempt.get("interrupted_calls", [])


def export_traces(journal, *, client=None):
    load_dotenv()
    journal = Path(journal)
    events = read_events(journal)
    if not events or events[0].get("format") not in (2, 3):
        raise SystemExit("Выгрузка поддерживает журналы этапа 3 форматов 2 и 3.")
    manifest = events[0]
    try:
        attempts = expected_attempts(events)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if not attempts:
        raise SystemExit("В журнале нет идентификаторов трасс.")
    client = get_client() if client is None else client
    redact = Redactor()

    base = journal.with_name(journal.stem + "_langfuse")
    if base.with_name(base.name + ".json").exists() or base.exists():
        base = base.with_name(base.name + "_" + str(time.time_ns()))
    destination = base.with_name(base.name + ".json")
    base.mkdir()
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=4) as executor:
        raw = stack.enter_context(destination.open("x", encoding="utf-8"))
        tables = {name: stack.enter_context((base / f"{name}.jsonl").open("x", encoding="utf-8"))
                  for name in ("runs", "model_configs", "attempts", "ollama_calls", "tool_calls",
                               "adapter_events", "evaluations", "hardware_samples")}

        def table(name, row):
            print(json.dumps(redact(row), ensure_ascii=False), file=tables[name])

        run_id = manifest.get("run_id", journal.stem)
        table("runs", dict({k: v for k, v in manifest.items() if k != "models"}, run_id=run_id))
        for tag, model in manifest.get("models", {}).items():
            for mode, params in model["requested_generation"].items():
                table("model_configs", dict(
                    {k: v for k, v in model.items() if k not in ("requested_generation", "template")},
                    tag=tag, mode=mode, run_id=run_id, requested_generation=params,
                ))
        for sample in read_events(journal.with_suffix(".hardware.jsonl")):
            table("hardware_samples", sample)

        print("[", file=raw)
        complete = 0
        routes = 0
        results = executor.map(lambda attempt: fetch_observations(client, attempt), attempts.values())
        for index, (attempt, (observations, error)) in enumerate(zip(attempts.values(), results)):
            trace_id = attempt["trace_id"]
            records = local_events(journal, attempt)
            problems, route, usage = check_attempt(attempt, observations, records)
            if error:
                problems.append("api_" + error)
            complete += not problems
            routes += route is True
            ids = {key: attempt.get(key) for key in ("trace_id", "attempt_id", "tag", "mode", "index")}
            ids["run_id"] = run_id
            if index:
                print(",", file=raw)
            names = {obs.get("name") for obs in observations}
            child = next((obs for obs in observations if obs.get("name") == "stage3-question"), {})
            json.dump(redact(dict(
                **ids, status=attempt["status"], graph_verified=route if manifest["format"] == 3 else bool(route),
                graph_started=bool({"LangGraph", "stage3-graph-start"} & names),
                graph_returned=bool(as_dict(child.get("output")).get("graph_returned")),
                export_complete=not problems,
                child_trace_incomplete=attempt.get("child_trace_incomplete"),
                issues=problems, observations=observations,
            )), raw, ensure_ascii=False)
            table("attempts", dict(
                {k: attempt.get(k) for k in ("status", "attempt_status", "attempt_no", "started_at", "finished_at", "elapsed_s",
                                             "timeout_s", "exit_code", "completion_reason", "telemetry_path",
                                             "parent_span_id", "child_trace_incomplete", "counters",
                                             "model_resident_before_attempt", "resident_bytes", "resident_vram_bytes")},
                **ids, route_ok=attempt.get("evaluation", {}).get("route_ok", route),
                legacy_graph_verified=route, export_complete=not problems, issues=problems,
            ))
            if "evaluation" in attempt:
                table("evaluations", dict(**ids, legacy_status=attempt["status"], **attempt["evaluation"]))
            for tool in tool_records(records):
                table("tool_calls", dict(**ids, **tool))
            metrics = {e["call_id"]: e for e in records if e["event"] == "ollama_metrics"}
            for event in records:
                if event["event"] == "ollama_start":
                    call_id = event["call_id"]
                    table("ollama_calls", dict(
                        **ids, **{k: v for k, v in event.items() if k not in ("request", "event")},
                        ollama_metrics=metrics.get(call_id), langfuse=usage.get(call_id),
                    ))
                elif event["event"] == "transformation":
                    table("adapter_events", dict(**ids, **{k: v for k, v in event.items() if k != "content"}))
        print("\n]", file=raw)

    print(f"Langfuse: полных выгрузок {complete}/{len(attempts)}, маршрутов подтверждено {routes}. {destination}",
          flush=True)
    if complete != len(attempts):
        raise SystemExit("Неполная или несогласованная выгрузка. Причины записаны в attempts.jsonl.")
