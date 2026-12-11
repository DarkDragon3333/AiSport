"""Cross-check this diagnostic run and replay two cases from the archived full run."""

import ast
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from eval_2.stage_3.evaluation import counters, evaluate, legacy_score, tool_records
from eval_2.stage_3.stage3 import QUESTIONS
from eval_2.stage_3.telemetry import METRICS, read_events
from eval_2.stage_3.trace_export import as_dict, check_attempt, expected_attempts, local_events

HISTORICAL = {
    "2bfd7a40832245a5941d617d7a202058": (20, True, False),
    "a5ff55f9885f4795808da682dbe22929": (6, False, True),
}


def key(row):
    return row["tag"], row["mode"], row["index"]


def replay_historical():
    previous = HERE.parent
    journal = read_events(previous / "stage3_full_20261210_162224_874383.jsonl")
    questions = {r["trace_id"]: r for r in journal if r["event"] == "question"
                 and r["trace_id"] in HISTORICAL}
    traces = json.loads((previous / "run_1_results/stage3_first_full.json").read_text(encoding="utf-8"))
    results = []
    for trace in traces:
        trace_id = trace["trace_id"]
        if trace_id not in HISTORICAL:
            continue
        gold, correct, grouped = HISTORICAL[trace_id]
        row = questions[trace_id]
        tools = []
        for call in sorted(trace["observations"], key=lambda o: o.get("startTime") or o.get("start_time") or ""):
            if call.get("name") != "run_sql":
                continue
            sql = as_dict(call["input"])["query"]
            output = call["output"]
            try:
                rows = [list(result) for result in ast.literal_eval(output)]
            except (SyntaxError, ValueError, TypeError):
                rows = None
            tools.append(dict(event="tool_end", tool_id=call["id"], name="run_sql", executed_sql=sql,
                              execution_attempted=True, sql_succeeded=rows is not None, rows=rows,
                              status="ok" if rows is not None else "error", error_category=None))
        _, sql, required = QUESTIONS[row["index"] - 1]
        history = tools + [dict(event="final_message", source="model")]
        result = evaluate(row, history, sql, [(gold,)], required)
        last_rows = [tuple(values) for values in tools[-1]["rows"]]
        legacy, _ = legacy_score({"sql_result": repr(last_rows)}, [(gold,)])
        assert legacy == row["status"] == "FAIL"
        assert result["last_sql_result_correct"] is False
        assert result["answer_correct"] is correct and result["answer_grounded"] is correct
        assert result["intermediate_sql_correct"] and bool(result["grouped_evidence_tool_ids"]) is grouped
        results.append(dict(trace_id=trace_id, tag=row["tag"], index=row["index"], legacy_status=legacy,
                            recorded_answer=row["answer"], last_rows=last_rows, evaluation=result))
    assert {row["trace_id"] for row in results} == set(HISTORICAL)
    return results


def verify(journal, export):
    events = read_events(journal)
    manifest = events[0]
    cases = manifest["cases"]
    expected = {(tag, mode, number) for tag, modes in cases.items()
                for mode, numbers in modes.items() for number in numbers}
    questions = [row for row in events if row["event"] == "question"]
    assert len(questions) == len(expected) and {key(row) for row in questions} == expected
    assert len(expected) == 33 and sum(len(modes) for modes in cases.values()) == 13
    assert manifest["git_commit"] and manifest["dataset"]["sha256"]
    assert all(manifest["hashes"].values())
    for model in manifest["models"].values():
        assert model["digest"] and model["template_sha256"] and model["quantization"]

    attempts = expected_attempts(events)
    exported = {row["trace_id"]: row for row in json.loads(export.read_text(encoding="utf-8"))}
    assert len(exported) == len(attempts) and set(exported) == set(attempts)
    tables = {name: read_events(export.with_suffix("") / f"{name}.jsonl") for name in (
        "runs", "model_configs", "attempts", "evaluations", "ollama_calls", "tool_calls",
        "adapter_events", "hardware_samples",
    )}
    assert len(tables["runs"]) == 1 and len(tables["model_configs"]) == 13
    assert len(tables["attempts"]) == len(attempts) == len(tables["evaluations"])
    assert {row["trace_id"] for row in tables["attempts"]} == set(attempts)
    assert {row["trace_id"] for row in tables["evaluations"]} == set(attempts)
    normalized = {row["call_id"]: row for row in tables["ollama_calls"]}
    assert len(normalized) == len(tables["ollama_calls"])
    by_trace = {}
    errors = []
    missing = Counter()
    tool_count = intervention_count = chunk_count = 0
    seen_calls = set()
    hardware_covered = []
    for trace_id, attempt in attempts.items():
        local = local_events(journal, attempt)
        assert local, trace_id
        observations = exported[trace_id]["observations"]
        problems, route, _ = check_attempt(attempt, observations, local)
        assert not problems and exported[trace_id]["export_complete"], (trace_id, problems)
        assert counters(local) == attempt["counters"]
        started = datetime.fromisoformat(attempt["started_at"])
        finished = datetime.fromisoformat(attempt["finished_at"])
        if any(
            sample["tag"] == attempt["tag"] and sample["mode"] == attempt["mode"]
            and datetime.fromisoformat(sample["timestamp"]) <= finished
            and datetime.fromisoformat(sample["sample_finished_at"]) >= started
            for sample in tables["hardware_samples"]
        ):
            hardware_covered.append(trace_id)

        starts = [e for e in local if e["event"] == "ollama_start"]
        metrics = {e["call_id"]: e for e in local if e["event"] == "ollama_metrics"}
        ends = {e["call_id"]: e for e in local if e["event"] == "ollama_end"}
        messages = {e["call_id"]: e for e in local if e["event"] == "model_message"}
        model_errors = {e["call_id"]: e for e in local if e["event"] == "model_error"}
        changes = [e for e in local if e["event"] == "transformation"]
        tools = tool_records(local)
        tool_count += len(tools)
        intervention_count += sum(e["source"] != "graph" for e in changes)
        assert sum(e["event"] == "ollama_metrics" for e in local) == len(metrics)
        assert len(starts) == attempt["counters"]["ollama_calls"]
        message_refs = {e.get("message_ref") for e in local if e["event"] in ("model_message", "transformation")}
        tool_ids = {t["tool_id"] for t in tools}
        for event in changes:
            assert not event.get("original_message_ref") or event["original_message_ref"] in message_refs
            assert not event.get("source_tool_id") or event["source_tool_id"] in tool_ids
        for begin in starts:
            call_id = begin["call_id"]
            assert call_id not in seen_calls and normalized[call_id]["trace_id"] == trace_id
            seen_calls.add(call_id)
            assert begin["think_present"] == ("think" in begin["request"])
            assert begin["think"] == begin["request"].get("think")
            if attempt["mode"] in ("off", "on"):
                assert begin["think_present"] and begin["think"] is (attempt["mode"] == "on")
            else:
                assert not begin["think_present"]
            metric = metrics[call_id]
            assert normalized[call_id]["ollama_metrics"] == metric
            for field in METRICS:
                if metric[field] is None:
                    assert field in metric["missing"]
                    missing[(field, metric["missing"][field])] += 1
            if metric.get("done"):
                assert call_id in ends and isinstance(ends[call_id]["message"], dict)
                if begin["streaming"]:
                    assert ends[call_id]["stream_chunks"][-1]["done"]
            chunk_count += len(ends.get(call_id, {}).get("stream_chunks", []))
            if (metric.get("http_status") or 0) >= 400:
                error = metric["error"]
                assert error and model_errors[call_id]["error"] == error
                assert any(error in (obs.get("statusMessage") or obs.get("status_message") or "")
                           for obs in observations)
                errors.append(dict(tag=attempt["tag"], index=attempt["index"], trace_id=trace_id,
                                   call_id=call_id, http_status=metric["http_status"], error=error))
        by_trace[trace_id] = (local, starts, metrics, ends, messages, changes, tools)
    assert seen_calls == set(normalized)
    assert tool_count == len(tables["tool_calls"])
    assert intervention_count == len(tables["adapter_events"])
    assert all(row["legacy_status"] == row["status"] for row in questions)
    assert all(row["legacy_status"] == attempts[row["trace_id"]]["status"] for row in questions)
    assert all(row["counters"]["ollama_calls"] == len(by_trace[row["trace_id"]][1]) for row in questions)

    configs = defaultdict(list)
    for attempt in attempts.values():
        _, starts, metrics, ends, messages, changes, tools = by_trace[attempt["trace_id"]]
        summary = {}
        for field in ("eval_count", "eval_duration", "prompt_eval_count", "load_duration", "prompt_eval_duration"):
            values = [metric[field] for metric in metrics.values() if metric.get(field) is not None]
            summary[field] = sum(values) if values else None
            summary[field + "_available"] = len(values)
        paired = [m for m in metrics.values() if m.get("eval_count") is not None and m.get("eval_duration")]
        summary["decode_tokens_per_second"] = (sum(m["eval_count"] for m in paired) * 1e9 /
                                                sum(m["eval_duration"] for m in paired)) if paired else None
        for prefix, field in (("wire", "content"), ("wire", "thinking"), ("chat", "content"), ("chat", "reasoning")):
            values = ([e["message"].get(field) for e in ends.values()] if prefix == "wire" else
                      [e["content"] if field == "content" else e["additional_kwargs"].get("reasoning_content")
                       for e in messages.values()])
            summary[f"{prefix}_{field}_chars"] = sum(len(value) for value in values if isinstance(value, str))
        configs[(attempt["tag"], attempt["mode"])].append(dict(
            **summary, index=attempt["index"], trace_id=attempt["trace_id"], attempt_no=attempt["attempt_no"],
            status=attempt["status"], elapsed_s=attempt["elapsed_s"], calls=len(starts),
            tools=[{"name": t["name"], "arguments": t["arguments"], "rows": t["rows"]} for t in tools],
            interventions=[e["action"] for e in changes],
            visible_provider_outputs=[ends[e["call_id"]]["message"].get("content") for e in starts if e["call_id"] in ends],
            evaluation=attempt["evaluation"],
            answer=next((q["answer"] for q in questions if q["trace_id"] == attempt["trace_id"] and "answer" in q), None),
        ))
    return dict(
        journal=journal.name, export=export.name, questions=len(questions), attempts=len(attempts),
        configurations=len(configs), observations=sum(len(row["observations"]) for row in exported.values()),
        legacy_statuses=dict(Counter(row["status"] for row in questions)),
        routes=dict(Counter(str(row["evaluation"]["route_ok"]) for row in questions)),
        calls=len(seen_calls), tools=tool_count, adapter_interventions=intervention_count,
        synthetic_answers=sum(a["counters"]["synthetic_answers"] for a in attempts.values()),
        stream_chunks=chunk_count, http_errors=errors, row_counts={name: len(rows) for name, rows in tables.items()},
        hardware_samples=len(tables["hardware_samples"]), hardware_covered_attempts=len(hardware_covered),
        hardware_not_sampled=sorted(set(attempts)-set(hardware_covered)),
        missing_metrics=[dict(field=field, reason=reason, count=count) for (field, reason), count in sorted(missing.items())],
        results=[dict(tag=tag, mode=mode, attempts=records) for (tag, mode), records in configs.items()],
        historical_regressions=replay_historical(),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--historical"]:
        results = replay_historical()
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        journal, export = map(Path, sys.argv[1:])
        results = verify(journal, export)
        with (HERE / "verification.json").open("x", encoding="utf-8") as file:
            json.dump(results, file, ensure_ascii=False, indent=2)
            file.write("\n")
        print(f"Verified: {results['questions']} tests, {results['attempts']} attempts, {results['calls']} Ollama calls.")
