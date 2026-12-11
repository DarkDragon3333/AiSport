"""Local attempt events and passive observation of the existing HTTPX/Ollama path."""

import json
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from time import perf_counter
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4

from service.agent.research import invocation


METRICS = (
    "prompt_eval_count", "eval_count", "total_duration", "load_duration", "prompt_eval_duration",
    "eval_duration", "done_reason", "time_to_first_token",
)
SECRET_KEY = re.compile(
    r"(?:password|passwd|secret|api[_-]?key|public_key|authorization|cookie|connection_string)"
    r"|^(?:access_token|refresh_token|token|dsn)$", re.I,
)
SECRET_ENV = re.compile(r"password|passwd|secret|(?:_key|_token)$", re.I)
SENSITIVE_TEXT = re.compile(
    r"(?:postgres(?:ql)?|redis(?:s)?|mysql|mongodb(?:\+srv)?|mssql)://[^\s\"'<>]+"
    r"|https?://[^/\s\"'<>]+:[^@\s\"'<>]+@[^/\s\"'<>]+"
    r"|\b(?:sk-lf-|pk-lf-|gh[pousr]_|github_pat_|sk-proj-|hf_|xox[baprs]-)[\w-]{16,}"
    r"|-----BEGIN [ \w]*PRIVATE KEY-----[\s\S]*?-----END [ \w]*PRIVATE KEY-----"
    r"|\b(?:Bearer|Basic) [\w./+=-]+"
    r"|\b(?:password|passwd|secret|api[_-]?key|token|dsn)[\"']?\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
    re.I,
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Redactor:
    def __init__(self, env=None):
        values = set()
        for key, value in (os.environ if env is None else env).items():
            if not value:
                continue
            if SECRET_ENV.search(key) or "DATABASE" in key and "URL" in key:
                values.add(value)
            if key.endswith(("_URL", "_HOST", "_DSN")):
                try:
                    password = urlsplit(value).password
                    if password:
                        values.update((password, unquote(password)))
                except ValueError:
                    pass
        values.update(quote(value, safe="") for value in tuple(values))
        parts = [r"(?<!\w)" + re.escape(value) + r"(?!\w)" if len(value) < 8 else re.escape(value)
                 for value in sorted(values, key=len, reverse=True)]
        self.literal = re.compile("|".join(parts)) if parts else None

    def __call__(self, data, **kwargs):
        if hasattr(data, "model_dump"):
            data = data.model_dump()
        if isinstance(data, dict):
            return {self(str(key)): "[REDACTED]" if SECRET_KEY.search(str(key)) else self(value)
                    for key, value in data.items()}
        if isinstance(data, (tuple, list)):
            return [self(value) for value in data]
        if isinstance(data, str):
            data = SENSITIVE_TEXT.sub("[REDACTED]", data)
            return self.literal.sub("[REDACTED]", data) if self.literal else data
        if data is None or isinstance(data, (bool, int, float)):
            return data
        return self(str(data))


def append_event(path, event, redact):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(redact(event), ensure_ascii=False) + "\n")


def read_events(path):
    if not path.exists():
        return []
    raw = path.read_bytes()
    # An old journal may have a complete final event without a newline. In a worker
    # journal only the final unterminated line can be a partial write.
    *lines, tail = raw.split(b"\n")
    events = [json.loads(line) for line in lines if line.strip()]
    if tail.strip():
        try:
            events.append(json.loads(tail))
        except ValueError:
            pass
    return events


@contextmanager
def masked_observation(client, redact, **kwargs):
    error = None
    with client.start_as_current_observation(**kwargs) as span:
        try:
            yield span
        except Exception as exc:
            error = exc
            span.update(level="ERROR", status_message=redact(str(exc)))
    if error is not None:
        raise error


class AttemptTelemetry:
    def __init__(self, path, redact, *, diagnostic=False):
        self.path = path
        self.redact = redact
        self.diagnostic = diagnostic
        self.messages = {}
        self.requests = {}
        self.last_sql_id = None
        self.recording_error = None

    def emit(self, event, **fields):
        if event == "tool_end" and fields["name"] == "run_sql":
            self.last_sql_id = fields["tool_id"]
        if self.recording_error:
            return
        try:
            append_event(self.path, dict(event=event, timestamp=utc_now(), **fields), self.redact)
        except OSError as error:
            # Losing the research sidecar must not interrupt a tool or a model.
            self.recording_error = type(error).__name__

    def observation(self, client, **kwargs):
        return masked_observation(client, self.redact, **kwargs)

    def langfuse_callback(self):
        from langfuse.langchain import CallbackHandler

        redact = self.redact

        class MaskedErrors(CallbackHandler):
            def on_llm_error(self, error, **kwargs):
                super().on_llm_error(RuntimeError(redact(str(error))), **kwargs)

            def on_chain_error(self, error, **kwargs):
                super().on_chain_error(RuntimeError(redact(str(error))), **kwargs)

            def on_tool_error(self, error, **kwargs):
                super().on_tool_error(RuntimeError(redact(str(error))), **kwargs)

        return MaskedErrors(public_key=os.environ.get("LANGFUSE_PUBLIC_KEY"))

    def model_message(self, message, call):
        call_ids = [request["call_id"] for request in self.requests.get(call["invocation_id"], [])]
        ref = dict(message_ref=uuid4().hex, call_id=call_ids[-1] if call_ids else None, source="model")
        self.messages[id(message)] = message, ref
        self.emit(
            "model_message", **ref, **call, message_id=message.id, content=message.content,
            response_metadata=message.response_metadata, usage_metadata=message.usage_metadata,
            additional_kwargs=message.additional_kwargs, tool_calls=message.tool_calls,
            invalid_tool_calls=message.invalid_tool_calls,
        )

    def model_error(self, error, call):
        requests = self.requests.get(call["invocation_id"], [])
        text = str(error)
        call_id = None
        if requests:
            request = requests[-1]
            call_id = request["call_id"]
            if not request["done"] or (request["status_code"] or 0) >= 400:
                request["wire_error"] = text
        self.emit("model_error", **call, call_id=call_id, error=text, error_type=type(error).__name__)

    def reference(self, message):
        entry = self.messages.get(id(message))
        return entry[1] if entry else {}

    def transformation(self, before, after, action, reason, source):
        original = self.reference(before)
        ref = dict(message_ref=uuid4().hex, call_id=original.get("call_id"), source=source)
        self.messages[id(after)] = after, ref
        old_calls = getattr(before, "tool_calls", None) or []
        new_calls = after.tool_calls
        old_by_id = {call.get("id"): call for call in old_calls if call.get("id") is not None}
        new_by_id = {call.get("id"): call for call in new_calls if call.get("id") is not None}
        self.emit(
            "transformation", **ref, action=action, reason=reason,
            original_message_ref=original.get("message_ref"),
            source_tool_id=self.last_sql_id if action == "sql_fallback" else None,
            content=after.content if after.content != getattr(before, "content", None) else None,
            added_calls=[call for call in new_calls if call not in old_calls and call.get("id") not in old_by_id],
            removed_calls=[call for call in old_calls if call not in new_calls and call.get("id") not in new_by_id],
            changed_calls=[{"before": old_by_id[key], "after": value} for key, value in new_by_id.items()
                           if key in old_by_id and old_by_id[key] != value],
            synthetic=source in ("adapter", "graph"),
        )

    def final_message(self, message):
        self.emit("final_message", **self.reference(message))

    def client_options(self):
        return {"event_hooks": {"request": [self.on_request], "response": [self.on_response]}}

    def on_request(self, request):
        call = invocation.get()
        if call is None or request.url.path.rstrip("/") != "/api/chat":
            return
        body = json.loads(request.content)
        record = dict(call_id=uuid4().hex, **call, started=perf_counter(), metrics={},
                      status_code=None, done=False, first_output_s=None, wire_message={},
                      wire_error=None, chunks=[] if self.diagnostic else None)
        request.extensions["aisport_capture"] = record
        self.requests.setdefault(call["invocation_id"], []).append(record)
        self.emit(
            "ollama_start", **call, call_id=record["call_id"], model=body.get("model"),
            think_present="think" in body, think=body.get("think"), streaming=body.get("stream"),
            parameters={key: value for key, value in body.items() if key not in ("messages", "tools")},
            tools_sent=bool(body.get("tools")),
            **({"request": body} if self.diagnostic else {}),
        )

    def on_response(self, response):
        record = response.request.extensions.get("aisport_capture")
        if record is None:
            return
        record["status_code"] = response.status_code
        original_lines, original_json = response.iter_lines, response.json

        def lines(*args, **kwargs):
            for line in original_lines(*args, **kwargs):
                try:
                    part = json.loads(line)
                except ValueError:
                    part = None  # Ollama still sees the same original line.
                self.observe_part(record, part, streamed=True)
                yield line

        def parse(*args, **kwargs):
            part = original_json(*args, **kwargs)
            self.observe_part(record, part, streamed=False)
            return part

        response.iter_lines = lines
        response.json = parse

    def observe_part(self, record, part, *, streamed):
        if not isinstance(part, dict):
            return
        record["metrics"].update({key: part[key] for key in METRICS if key in part})
        record["done"] |= part.get("done") is True
        record["wire_error"] = part.get("error") or record["wire_error"]
        message = part.get("message")
        message = message if isinstance(message, dict) else {}
        if streamed and record["first_output_s"] is None and any(
            message.get(key) for key in ("content", "thinking", "tool_calls")
        ):
            record["first_output_s"] = perf_counter() - record["started"]
        if self.diagnostic:
            if streamed:
                record["chunks"].append(part)
            summary = record["wire_message"]
            for field in ("content", "thinking"):
                if field in message:
                    if isinstance(message[field], str):
                        summary[field] = (summary.get(field) or "") + message[field]
                    elif field not in summary:
                        summary[field] = message[field]
            if "tool_calls" in message:
                if streamed:
                    summary.setdefault("tool_calls_parts", []).append(message["tool_calls"])
                else:
                    summary["tool_calls"] = message["tool_calls"]
        if part.get("done") is True:
            self.record_metrics(record)

    def record_metrics(self, record):
        metrics = {key: record["metrics"].get(key) for key in METRICS}
        reason = "not_reported_by_ollama" if record["done"] else "response_incomplete"
        self.emit(
            "ollama_metrics", call_id=record["call_id"], **metrics,
            missing={key: reason for key, value in metrics.items() if value is None},
            done=record["done"], http_status=record["status_code"],
            first_output_chunk_s=record["first_output_s"],
            first_output_chunk_missing_reason=(None if record["first_output_s"] is not None
                                               else "no_streamed_output_chunk"),
            generation_tokens_per_s=(metrics["eval_count"] * 1e9 / metrics["eval_duration"]
                                     if metrics["eval_count"] is not None and metrics["eval_duration"] else None),
            error=record["wire_error"],
        )

    def finish_invocation(self, call):
        for record in self.requests.pop(call["invocation_id"], []):
            if not record["done"]:
                self.record_metrics(record)
            self.emit(
                "ollama_end", call_id=record["call_id"], duration_s=perf_counter() - record["started"],
                **({"message": record["wire_message"], "stream_chunks": self.safe_chunks(record)}
                   if self.diagnostic else {}),
            )

    def safe_chunks(self, record):
        # Secrets may span token chunks. Mask the entire affected text field
        # instead of persisting its individual fragments.
        hidden = {key for key, value in record["wire_message"].items()
                  if isinstance(value, str) and self.redact(value) != value}
        return [
            dict(part, message={key: "[REDACTED]" if key in hidden else value
                                for key, value in part["message"].items()})
            if hidden and isinstance(part.get("message"), dict) else part
            for part in record["chunks"]
        ]
