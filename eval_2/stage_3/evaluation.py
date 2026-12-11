"""Independent measures for the current count questions, outside LangGraph."""

import ast
import re
from collections import Counter

from eval_2.stage_3.telemetry import METRICS


def legacy_score(answer, expected_rows):
    try:
        rows = ast.literal_eval(answer["sql_result"]) if answer.get("sql_result") else None
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return "ERROR", "malformed_sql_result"
    return ("OK" if rows == expected_rows else "FAIL"), None


def tool_records(events):
    records = {}
    for event in events:
        if event["event"] in ("tool_start", "tool_phase", "tool_end"):
            records.setdefault(event["tool_id"], {}).update(
                {key: value for key, value in event.items() if key not in ("event", "timestamp")}
            )
    return list(records.values())


def answer_number(answer):
    if not isinstance(answer, str) or re.search(
        r"```|[{}<>]|(?:\bSELECT\b|\brun_sql\b)|"
        r"\b(?:не знаю|нет данных|не могу|возможно|предположительно|probably|maybe)\b",
        answer, re.I,
    ):
        return None
    numbers = re.findall(r"(?<![\w.,])[-+]?\d+(?!\w|[.,]\d)", answer)
    return int(numbers[0]) if len(numbers) == 1 and len(numbers[0]) <= 18 else None


def grouped_evidence(tool, expected_sql, expected_rows):
    """Accept a labelled breakdown as evidence, not as an exact result match."""
    predicate = re.search(r"\b(goal_type|body_part)\s*=\s*'([^']+)'", expected_sql)
    if predicate is None or not expected_rows or len(expected_rows[0]) != 1:
        return False
    column, label = predicate.groups()
    if not re.search(rf"\bGROUP\s+BY\s+(?:\w+\.)?{column}\b", tool.get("executed_sql") or "", re.I):
        return False
    return any(row == [label, expected_rows[0][0]] for row in tool["rows"])


def ordered_path(actual, expected):
    path = iter(actual)
    return all(any(node == wanted for node in path) for wanted in expected)


def evaluate(result, events, expected_sql, expected_rows, expected_tools):
    expected = [list(row) for row in expected_rows]
    calls = tool_records(events)
    sql = [call for call in calls if call["name"] == "run_sql"]
    successful = [call for call in sql if call["status"] == "ok" and call["rows"] is not None]
    phase = result["status"]
    returned = bool(result.get("graph_returned"))
    route = (
        ordered_path(result["nodes"], ["LangGraph", "llm_call", "tool_node", "llm_call"])
        and ordered_path(result.get("tool_path", []), expected_tools)
    ) if returned else None
    completed_sql = next((call for call in reversed(sql) if call["execution_attempted"]), None)
    last_rows = completed_sql.get("rows") if completed_sql else None
    exact_ids = [call["tool_id"] for call in successful if call["rows"] == expected]
    group_ids = [call["tool_id"] for call in successful if grouped_evidence(call, expected_sql, expected)]
    intermediate = [tool_id for tool_id in exact_ids + group_ids
                    if completed_sql is None or tool_id != completed_sql["tool_id"]]
    final = next((event for event in reversed(events) if event["event"] == "final_message"), {})
    answer = result.get("answer")
    number = answer_number(answer)
    expected_number = expected[0][0] if len(expected) == 1 and len(expected[0]) == 1 else None
    correct = number == expected_number if number is not None and type(expected_number) is int else None
    if returned and isinstance(answer, str) and not answer.strip():
        correct = False
    grounded = None
    if correct is False or (number is not None and returned and not successful):
        grounded = False
    elif correct and (exact_ids or group_ids):
        grounded = True

    categories = {call["error_category"] for call in calls if call["error_category"]}
    if phase in ("ERROR", "TIMEOUT"):
        categories.add(result.get("completion_reason") or phase.lower())
    if result.get("telemetry_error"):
        categories.add("local_telemetry_incomplete")
    if returned and route is False:
        categories.add("required_route_missing")
    if last_rows is not None and last_rows != expected:
        categories.add("last_sql_result_mismatch")
    if correct is False:
        categories.add("answer_missing" if not answer else "answer_mismatch")
    return {
        "test_status": "completed" if returned else phase.lower(), "route_ok": route,
        "sql_executed": bool(completed_sql), "sql_succeeded": bool(successful),
        "last_sql_succeeded": completed_sql["status"] == "ok" if completed_sql else None,
        "last_sql_result_correct": last_rows == expected if last_rows is not None else None,
        "intermediate_sql_correct": bool(intermediate), "exact_evidence_tool_ids": exact_ids,
        "intermediate_exact_sql_match": any(tool_id in exact_ids for tool_id in intermediate),
        "grouped_evidence_tool_ids": group_ids, "intermediate_evidence_tool_ids": intermediate,
        "sql_semantic_correct": None, "answer_correct": correct, "answer_grounded": grounded,
        "answer_review": "requires_review" if returned and correct is None else None,
        "answer_source": final.get("source", "unknown"), "answer_message_ref": final.get("message_ref"),
        "adapter_assisted": any(e["event"] == "transformation" and e["source"] != "graph" for e in events),
        "error_categories": sorted(categories),
    }


def counters(events):
    nodes = Counter(e["name"] for e in events if e["event"] == "node")
    requests = {e["call_id"]: e for e in events if e["event"] == "ollama_start"}
    metrics = {e["call_id"]: e for e in events if e["event"] == "ollama_metrics"}
    changes = [e for e in events if e["event"] == "transformation"]
    tools = tool_records(events)
    totals = {}
    for field in METRICS[:2]:
        series = [metrics.get(call_id, {}).get(field) for call_id in requests]
        totals[field] = sum(series) if series and all(type(value) is int for value in series) else None
        totals[field + "_missing_reason"] = (
            None if totals[field] is not None else "incomplete_metrics" if series else "no_ollama_calls"
        )
    return dict(
        llm_call_visits=nodes["llm_call"], ollama_calls=len(requests), tool_node_visits=nodes["tool_node"],
        tools_started=len(tools), tools_executed=sum(tool["status"] != "incomplete" for tool in tools),
        tools_succeeded=sum(tool["status"] == "ok" for tool in tools),
        adapter_extra_calls=sum(bool(call["adapter_reason"]) for call in requests.values()),
        synthetic_answers=sum(bool(e["synthetic"]) for e in changes),
        adapter_interventions=sum(e["source"] != "graph" for e in changes),
        **totals,
    )
