"""Opt-in observations; none of these records are passed back to the model."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from uuid import uuid4

from psycopg import OperationalError
from pydantic import ValidationError


observer = ContextVar("research_observer", default=None)
invocation = ContextVar("research_invocation", default=None)
adapter_reason = ContextVar("research_adapter_reason", default=None)
active_tool = ContextVar("research_tool", default=None)


def invoke_model(model, messages, *, reason="graph", **kwargs):
    capture = observer.get()
    if capture is None:
        return model.invoke(messages, **kwargs)
    adapter = adapter_reason.get() or {}
    call = {"invocation_id": uuid4().hex, "reason": reason, "adapter_reason": adapter.get("reason"),
            "trigger_message_ref": adapter.get("message_ref")}
    token = invocation.set(call)
    try:
        response = model.invoke(messages, config={"metadata": call}, **kwargs)
        capture.model_message(response, call)
        return response
    except Exception as error:
        capture.model_error(error, call)
        raise
    finally:
        capture.finish_invocation(call)
        invocation.reset(token)


@contextmanager
def adapter_call(reason, message):
    capture = observer.get()
    ref = capture.reference(message) if capture is not None else {}
    token = adapter_reason.set({"reason": reason, "message_ref": ref.get("message_ref")})
    try:
        yield
    finally:
        adapter_reason.reset(token)


def transformed(before, after, action, reason, *, source="mixed"):
    capture = observer.get()
    if capture is not None:
        capture.transformation(before, after, action, reason, source)
    return after


def tool_phase(phase, **details):
    record = active_tool.get()
    if record is not None:
        record.update(details, phase=phase)
        observer.get().emit("tool_phase", tool_id=record["tool_id"], phase=phase, **details)


def tool_result(rows):
    record = active_tool.get()
    if record is not None:
        record.update(rows=rows, row_count=len(rows))


def tool_error(kind, error):
    record = active_tool.get()
    if record is None:
        return
    sqlstate = getattr(error, "sqlstate", None)
    if kind == "validator" and record["phase"] != "validate":
        kind = "data_format" if record["phase"] in ("fetch", "format") else "python"
    if kind == "postgresql" and (
        record["phase"] == "connect" or (sqlstate or "").startswith("08")
        or (sqlstate is None and isinstance(error, OperationalError))
    ):
        kind = "connection"
    record.update(error_category=kind, sqlstate=sqlstate, error_type=type(error).__name__,
                  error=str(error), validator_reason=str(error) if kind == "validator" else None)


def invoke_tool(tool, call):
    capture = observer.get()
    if capture is None:
        return tool.invoke(call["args"])
    started = perf_counter()
    record = dict(
        tool_id=uuid4().hex, tool_call_id=call.get("id"), name=call["name"], arguments=call["args"],
        original_sql=call["args"].get("query"), executed_sql=None, execution_attempted=False,
        sql_succeeded=False, rows=None, row_count=None, status="incomplete", phase="invoke",
        error_category=None, sqlstate=None, validator_reason=None,
    )
    capture.emit("tool_start", **record)
    token = active_tool.set(record)
    try:
        result = tool.invoke(call["args"])
        record["status"] = "error" if record["error_category"] else "ok"
        return result
    except Exception as error:
        malformed = record["phase"] in ("fetch", "format") or isinstance(error, ValidationError)
        tool_error("data_format" if malformed else "python", error)
        record["status"] = "error"
        raise
    finally:
        active_tool.reset(token)
        capture.emit("tool_end", **record, duration_s=perf_counter() - started)
