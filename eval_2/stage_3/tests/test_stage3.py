import json
import io
import os
import subprocess
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import psycopg
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from eval_2.stage_3 import stage3
from eval_2.stage_3.evaluation import counters, evaluate, legacy_score, tool_records
from eval_2.stage_3.telemetry import METRICS, AttemptTelemetry, Redactor, append_event, read_events
from eval_2.stage_3.trace_export import FIELDS, export_traces
from service.agent import research


class FakeLangfuse:
    def __init__(self):
        self.roots = []

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        observation = MagicMock()
        observation.id = f"root-{len(self.roots)}"
        self.roots.append((kwargs, observation))
        yield observation


class ObservationsClient:
    def __init__(self, by_trace):
        self.by_trace = by_trace
        self.fields = []

    def iter_observation_pages(self, *, trace_id, fields):
        self.fields.append(fields)
        return [SimpleNamespace(data=[
            SimpleNamespace(model_dump=lambda mode, row=row: row)
            for row in self.by_trace[trace_id]
        ])]


class Stage3Test(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.enterContext(patch.dict(os.environ, {"MODEL": "fixture"}))
        self.path = Path(self.directory.name) / "run.jsonl"
        self.redact = Redactor({})

    @contextmanager
    def capture(self, path=None, diagnostic=False):
        capture = AttemptTelemetry(path or self.path, self.redact, diagnostic=diagnostic)
        token = research.observer.set(capture)
        try:
            yield capture
        finally:
            research.observer.reset(token)

    def test_before_after_and_no_duplicate_usage(self):
        raw = AIMessage(
            id="model-id", content="SQL from text", response_metadata={"eval_count": 8},
            usage_metadata={"input_tokens": 10, "output_tokens": 8, "total_tokens": 18},
            additional_kwargs={"reasoning_content": "explanation"},
            invalid_tool_calls=[{"name": "tool", "args": "broken", "id": "invalid", "error": "bad JSON"}],
        )
        with self.capture() as capture:
            capture.requests["inv"] = [{"call_id": "call"}]
            capture.emit("ollama_start", call_id="call", adapter_reason=None)
            capture.emit("ollama_metrics", call_id="call", prompt_eval_count=10, eval_count=8)
            capture.model_message(raw, {"invocation_id": "inv"})
            message = research.transformed(
                raw, AIMessage(content="", tool_calls=[{"name": "run_sql", "args": {"query": "SELECT 1"},
                                                       "id": "tool"}]), "parse", "text",
            )
            capture.final_message(message)
            capture.emit("node", name="llm_call")
            capture.emit("node", name="llm_call")
        events = read_events(self.path)
        original, transformed = events[2:4]
        self.assertEqual(original["message_id"], "model-id")
        self.assertEqual(original["invalid_tool_calls"][0]["id"], "invalid")
        self.assertEqual(original["additional_kwargs"]["reasoning_content"], "explanation")
        self.assertEqual(original["usage_metadata"]["output_tokens"], 8)
        self.assertEqual(original["response_metadata"]["eval_count"], 8)
        self.assertEqual(transformed["original_message_ref"], original["message_ref"])
        self.assertEqual(transformed["call_id"], "call")
        self.assertEqual(transformed["added_calls"][0]["id"], "tool")
        self.assertEqual(message.additional_kwargs, {})
        self.assertIsNone(message.usage_metadata)
        self.assertEqual(counters(events)["eval_count"], 8)
        self.assertEqual(counters(events)["llm_call_visits"], 2)

    def evaluate_count(self, index, answer, rows, final_source="model", *, status="FAIL",
                       graph_verified=True, tool_path=("find_player", "run_sql")):
        question, sql, tools = stage3.QUESTIONS[index - 1]
        events = [
            dict(event="tool_end", status="ok", name="run_sql", tool_id=str(i), rows=result,
                 executed_sql=executed, execution_attempted=True, sql_succeeded=True, error_category=None)
            for i, (executed, result) in enumerate(rows)
        ] + [dict(event="final_message", source=final_source)]
        result = dict(status=status, graph_returned=True, graph_verified=graph_verified, answer=answer,
                      nodes=["LangGraph", "llm_call", "tool_node", "llm_call"], tool_path=tool_path)
        gold = {1: 136, 11: 6, 15: 20}[index]
        return evaluate(result, events, sql, [(gold,)], tools)

    def test_bonsai_on_q15(self):
        result = self.evaluate_count(15, "20", [(None, [[20]]), (None, [[0]])])
        self.assertTrue(result["answer_correct"])
        self.assertTrue(result["answer_grounded"])
        self.assertIsNone(result["sql_semantic_correct"])
        self.assertFalse(result["last_sql_result_correct"])
        self.assertTrue(result["intermediate_sql_correct"])
        self.assertEqual(legacy_score({"sql_result": "[(0,)]"}, [(20,)]), ("FAIL", None))

    def test_qwen_on_q11(self):
        result = self.evaluate_count(11, "Месси забил 18.", [
            ("SELECT goal_type, COUNT(*) FROM goals GROUP BY goal_type",
             [["Penalty", 18], ["Open Play", 114], ["Free Kick", 6]]),
            (None, [[18]]),
        ])
        self.assertTrue(result["intermediate_sql_correct"])
        self.assertEqual(result["grouped_evidence_tool_ids"], ["0"])
        self.assertFalse(result["answer_correct"])
        self.assertFalse(result["answer_grounded"])

    def test_synthetic_answer_and_unknown_text(self):
        result = self.evaluate_count(1, "136", [(None, [[136]])], "adapter", tool_path=["run_sql"])
        self.assertTrue(result["answer_correct"])
        self.assertEqual(result["answer_source"], "adapter")
        self.assertIsNone(self.evaluate_count(1, "возможно 136", [])["answer_correct"])

    def test_legacy_malformed_sql_and_independent_route(self):
        for malformed in ("[(Decimal('2'),)]", "[", {"result": 136}):
            self.assertEqual(legacy_score({"sql_result": malformed}, [(136,)]),
                             ("ERROR", "malformed_sql_result"))
        result = self.evaluate_count(1, "", [], graph_verified=False, tool_path=["run_sql"])
        self.assertTrue(result["route_ok"])
        self.assertFalse(result["sql_executed"])

    def test_tool_results_and_errors(self):
        from service.agent import agent as graph

        cases = (
            ("SELECT COUNT(*) FROM matches", None, None, None, "[(136,)]"),
            ("SELECT 1", psycopg.errors.UndefinedColumn("bad column"), "postgresql", "42703", "Ошибка SQL: bad column"),
            ("DROP TABLE matches", None, "validator", None, "Запрос отклонён: Разрешены только SELECT-запросы"),
            ("SELECT 1", psycopg.OperationalError("connection refused"), "connection", None, "Ошибка SQL: connection refused"),
        )
        with self.capture():
            for sql, error, category, sqlstate, expected in cases:
                with patch.dict(os.environ, {"DATABASE_AGENT_USER_URL": "local-test"}), patch.object(graph.pg, "connect") as connect:
                    db = connect.return_value.__enter__.return_value
                    cursor = db.cursor.return_value.__enter__.return_value
                    cursor.fetchall.return_value = [(136,)]
                    if category == "connection":
                        connect.side_effect = error
                    else:
                        cursor.execute.side_effect = error
                    result = research.invoke_tool(graph.run_sql, {"name": "run_sql", "args": {"query": sql}})
                    self.assertEqual(result, expected)
        records = tool_records(read_events(self.path))
        self.assertEqual([record["error_category"] for record in records], [c[2] for c in cases])
        self.assertEqual([record["sqlstate"] for record in records], [c[3] for c in cases])
        self.assertEqual(records[0]["rows"], [[136]])
        self.assertTrue(records[0]["executed_sql"].endswith("LIMIT 100"))
        self.assertIsNone(records[2]["executed_sql"])
        self.assertTrue(records[2]["validator_reason"])
        self.assertTrue(all(record["duration_s"] >= 0 for record in records))

    def test_tool_data_format_and_python_exceptions_are_unchanged(self):
        cases = [("format", ValueError("invalid row"), "data_format"),
                 ("invoke", RuntimeError("unexpected error"), "python")]
        with self.capture():
            for phase, error, _ in cases:
                def fail(args):
                    research.tool_phase(phase)
                    raise error

                call = {"name": "find_player", "args": {"player_name": "Fixture"}}
                with self.assertRaises(type(error)) as seen:
                    research.invoke_tool(SimpleNamespace(invoke=fail), call)
                self.assertIs(seen.exception, error)
        records = tool_records(read_events(self.path))
        self.assertEqual([record["error_category"] for record in records], [case[2] for case in cases])

    def run_graph(self, adapter, responses, path=None, diagnostic=False, mode="off"):
        from service.agent import agent as graph

        bodies = []
        model = "fixture"
        baseline_func = graph.agent.nodes["llm_call"].bound.func
        original_models = graph.model, graph.model_with_tools
        profiles = stage3.default_profile() | {"adapter": adapter}

        def respond(request):
            body = json.loads(request.content)
            bodies.append(body)
            message = dict(role="assistant", **next(responses))
            chunk = dict(model=model, message=message, done=True, done_reason="stop",
                         prompt_eval_count=10, eval_count=8, eval_duration=2_000_000_000)
            return httpx.Response(200, content=json.dumps(chunk).encode() + b"\n")

        def invoke(capture):
            options = capture.client_options() if capture else {}
            options["transport"] = httpx.MockTransport(respond)
            from langchain_ollama import ChatOllama

            def chat(**kwargs):
                return ChatOllama(**dict(kwargs, sync_client_kwargs=options))

            with patch("langchain_ollama.ChatOllama", side_effect=chat):
                stage3.configure_model(model, mode, profiles, graph, capture)
            with patch.dict(os.environ, {"DATABASE_AGENT_USER_URL": "local-test"}), patch.object(graph.pg, "connect") as connect:
                db = connect.return_value.__enter__.return_value
                db.cursor.return_value.__enter__.return_value.fetchall.return_value = [(136,)]
                state = graph.agent.invoke({"messages": [
                    SystemMessage(content=stage3.system_text(adapter)),
                    HumanMessage(content=stage3.QUESTIONS[0][0]),
                ]})
            if capture:
                capture.final_message(state["messages"][-1])
            return [(m.type, m.content, [(tc["name"], tc["args"]) for tc in getattr(m, "tool_calls", [])])
                    for m in state["messages"]], state["llm_calls"]

        try:
            if path:
                with self.capture(path, diagnostic) as capture:
                    state = invoke(capture)
            else:
                state = invoke(None)
            return state, bodies
        finally:
            graph.agent.nodes["llm_call"].bound.func = baseline_func
            graph.model, graph.model_with_tools = original_models

    def test_all_stage3_graph_adapters_keep_messages_and_requests(self):
        text = {"content": '{"name":"run_sql","arguments":{"query":"SELECT COUNT(*) FROM matches"}}',
                "thinking": "reasoning marker"}
        native = {"content": "", "tool_calls": [
            {"function": {"name": "run_sql", "arguments": {"query": "SELECT COUNT(*) FROM matches"}}},
        ]}
        for adapter in ("native", "text_sql", "no_tools", "deepseek_r1", "gigachat3_template"):
            with self.subTest(adapter=adapter):
                responses = [native, {"content": "136"}] if adapter == "native" else [text]
                baseline, requests = self.run_graph(adapter, iter(responses), mode="on")
                path = self.path.with_name(adapter + ".jsonl")
                observed, emitted = self.run_graph(adapter, iter(responses), path=path, mode="on")
                self.assertEqual(observed, baseline)
                self.assertEqual(emitted, requests)
                events = read_events(path)
                stats = counters(events)
                self.assertEqual(stats["ollama_calls"], len(responses))
                self.assertEqual(stats["eval_count"], 8 * len(responses))
                self.assertEqual(stats["synthetic_answers"], int(adapter != "native"))
                self.assertEqual(events[-1]["source"], "model" if adapter == "native" else "adapter")
                self.assertIn("response_metadata", next(e for e in events if e["event"] == "model_message"))
                self.assertNotIn("request", next(e for e in events if e["event"] == "ollama_start"))

    def test_retry_after_schema_and_diagnostic(self):
        responses = [
            {"content": '{"name":"get_schema_from_db","arguments":{}}'},
            {"content": "not a tool"},
            {"content": '{"name":"run_sql","arguments":{"query":"SELECT COUNT(*) FROM matches"}}'},
        ]
        _, requests = self.run_graph("text_sql", iter(responses), self.path, diagnostic=True, mode="default")
        events = read_events(self.path)
        stats = counters(events)
        self.assertEqual(stats["adapter_extra_calls"], 1)
        self.assertEqual(stats["ollama_calls"], 3)
        self.assertEqual(requests[-1]["format"], "json")
        self.assertNotIn("think", requests[0])
        start = next(e for e in events if e["event"] == "ollama_start")
        self.assertEqual(start["request"], requests[0])
        self.assertFalse(start["think_present"])
        self.assertTrue(start["streaming"])
        self.assertEqual(next(e for e in events if e["event"] == "ollama_metrics")["generation_tokens_per_s"], 4)
        end = next(e for e in events if e["event"] == "ollama_end")
        self.assertEqual(end["message"]["content"], responses[0]["content"])

    def test_nudge_counts_and_points_to_original_message(self):
        responses = [
            {"content": "No usable tool."},
            {"content": '{"name":"run_sql","arguments":{"query":"SELECT COUNT(*) FROM matches"}}'},
        ]
        _, requests = self.run_graph("no_tools", iter(responses), self.path)
        events = read_events(self.path)
        stats = counters(events)
        self.assertEqual(stats["adapter_extra_calls"], 1)
        self.assertEqual(stats["ollama_calls"], 2)
        raw, retry = [event for event in events if event["event"] == "ollama_start"]
        source = next(e for e in events if e["event"] == "model_message" and e["call_id"] == raw["call_id"])
        self.assertEqual(retry["trigger_message_ref"], source["message_ref"])
        self.assertEqual(retry["adapter_reason"], "start_nudge")
        self.assertEqual(requests[1]["think"], False)
        self.assertEqual(len(requests[1]["messages"]), 4)

    def test_wire_capture_does_not_coerce_think_or_take_ownership_of_stream(self):
        fragments = [
            {"message": {"content": "4", "thinking": "thinking", "tool_calls": []}, "done": False},
            {"message": {"content": "2"}, "done": True, "eval_count": 2, "done_reason": "stop"},
        ]
        token = research.invocation.set({"invocation_id": "inv", "adapter_reason": None})
        try:
            with self.capture(diagnostic=True) as capture, httpx.Client(
                transport=httpx.MockTransport(lambda req: httpx.Response(
                    200, content="".join(json.dumps(chunk) + "\n" for chunk in fragments).encode(),
                )),
                **capture.client_options(),
            ) as client:
                for variant in ({}, {"think": None}, {"think": False}, {"think": True}):
                    with client.stream("POST", "http://offline/api/chat",
                                       json={"model": "fixture", "stream": True, **variant}) as response:
                        self.assertEqual([json.loads(line) for line in response.iter_lines()], fragments)
                capture.finish_invocation({"invocation_id": "inv"})
        finally:
            research.invocation.reset(token)
        events = read_events(self.path)
        starts = [event for event in events if event["event"] == "ollama_start"]
        self.assertEqual([(event["think_present"], event["think"]) for event in starts],
                         [(False, None), (True, None), (True, False), (True, True)])
        final = next(event for event in events if event["event"] == "ollama_end")
        self.assertEqual(final["message"], {"content": "42", "thinking": "thinking", "tool_calls_parts": [[]]})
        self.assertEqual(final["stream_chunks"], fragments)

    def test_http_500_error_is_linked_to_call(self):
        from langchain_ollama import ChatOllama
        from ollama import ResponseError

        message = 'llama-server returned invalid tool call arguments for "run_sql": unexpected end of JSON input'
        with self.capture(diagnostic=True) as capture:
            options = capture.client_options()
            options["transport"] = httpx.MockTransport(lambda req: httpx.Response(500, json={"error": message}))
            chat = ChatOllama(model="fixture", sync_client_kwargs=options)
            with self.assertRaises(ResponseError) as observed:
                research.invoke_model(chat, [HumanMessage(content="fixture")])
        events = read_events(self.path)
        error = next(e for e in events if e["event"] == "model_error")
        metrics = next(e for e in events if e["event"] == "ollama_metrics")
        self.assertEqual(metrics["http_status"], 500)
        self.assertEqual(metrics["error"], str(observed.exception))
        self.assertEqual(error["error"], metrics["error"])
        self.assertEqual(error["call_id"], metrics["call_id"])
        self.assertIsNone(metrics["eval_count"])

    def test_redaction(self):
        data = {
            "password": "unknown secret",
            "content": "postgresql://user:p4ss@localhost/db Bearer token123 customSECRET",
            "nested": {"LANGFUSE_PUBLIC_KEY": "pk-lf-123456789012345678901234"},
            "eval_count": 10,
        }
        mask = Redactor({"DATABASE_AGENT_USER_URL": "postgresql://user:p4ss@localhost/db",
                         "MY_SECRET": "customSECRET"})
        output = json.dumps(mask(data))
        for value in ("unknown secret", "p4ss", "pk-lf-", "token123", "customSECRET"):
            self.assertNotIn(value, output)
        self.assertEqual(mask(data)["eval_count"], 10)

    def test_forced_worker_timeout_and_export(self):
        script = self.path.with_name("child.py")
        script.write_text(
            'import json,sys,time\nfrom pathlib import Path\njob=json.load(sys.stdin)\n'
            'with Path(job["progress_path"]).open("a") as f:\n'
            ' print(json.dumps(dict(event="node",name="llm_call")),file=f)\n'
            ' print(json.dumps(dict(event="ollama_start",call_id="call",invocation_id="inv",adapter_reason=None)),file=f)\n'
            'time.sleep(60)\n', encoding="utf-8",
        )
        root = FakeLangfuse()
        popen = subprocess.Popen

        def launch(command, *args, **kwargs):
            if command[-1] == "--worker":
                command[3] = str(script)
            return popen(command, *args, **kwargs)

        append_event(self.path, {"event": "manifest", "format": 3, "run_id": "run"}, self.redact)
        with patch.object(stage3.subprocess, "Popen", side_effect=launch), patch.object(stage3.stage1, "unload"), \
             patch.object(stage3.provenance, "optional_api", return_value={}):
            question = stage3.worker(dict(tag="fixture", mode="on", index=1),
                                     dict(graph_timeout_s=2, eof_retries=0, unload_each_question=False),
                                     stage3.QUESTIONS[0], [[136]], journal=self.path,
                                     run_id="run", client=root, redact=self.redact, diagnostic=False)
        append_event(self.path, question, self.redact)
        attempt = question["attempts"][0]
        self.assertEqual(attempt["status"], "TIMEOUT")
        self.assertGreaterEqual(attempt["elapsed_s"], 2)
        self.assertIsNotNone(attempt["exit_code"])
        self.assertTrue(attempt["child_trace_incomplete"])
        self.assertEqual(attempt["counters"]["llm_call_visits"], 1)
        self.assertEqual(attempt["counters"]["ollama_calls"], 1)
        self.assertIsNone(attempt["counters"]["eval_count"])
        root_args, span = root.roots[0]
        trace = attempt["trace_id"]
        self.assertEqual(root_args["trace_context"]["trace_id"], trace)
        self.assertEqual(attempt["parent_span_id"], span.id)
        client = ObservationsClient({trace: [dict(
            id=span.id, traceId=trace, name="stage3-attempt", endTime="date",
            output=span.update.call_args.kwargs["output"],
        )]})
        export_traces(self.path, client=client)
        exported = json.loads(self.path.with_name("run_langfuse.json").read_text(encoding="utf-8"))[0]
        self.assertTrue(exported["export_complete"])
        self.assertIsNone(exported["graph_verified"])
        self.assertEqual(client.fields, [FIELDS])

    def test_eof_retry_and_legacy_export(self):
        responses = [
            (stage3.EVENT_PREFIX + '{"status":"ERROR","error":"unexpected EOF","graph_returned":false}', 0, False),
            (stage3.EVENT_PREFIX + '{"status":"FAIL","seconds":1,"graph_returned":false}', 0, False),
        ]
        parent = FakeLangfuse()
        def simulated_child(payload, _timeout):
            number = len(parent.roots)
            path = Path(payload["progress_path"])
            for event in (
                dict(event="ollama_start", call_id=f"call-{number}", adapter_reason=None),
                dict(event="ollama_metrics", call_id=f"call-{number}", prompt_eval_count=10 * number, eval_count=2 * number),
            ):
                append_event(path, event, self.redact)
            return responses[number - 1]

        with patch.object(stage3, "run_child", side_effect=simulated_child), patch.object(stage3.time, "sleep"), \
             patch.object(stage3.stage1, "unload") as unload, \
             patch.object(stage3.provenance, "optional_api", return_value={}):
            result = stage3.worker(dict(tag="fixture", mode="off", index=1),
                                   dict(graph_timeout_s=180, eof_retries=1, unload_each_question=False),
                                   stage3.QUESTIONS[0], [[136]], journal=self.path, run_id="run",
                                   client=parent, redact=self.redact, diagnostic=False)
        self.assertEqual([row["attempt_no"] for row in result["attempts"]], [1, 2])
        self.assertEqual(len({row["trace_id"] for row in result["attempts"]}), 2)
        self.assertEqual(len({row["attempt_id"] for row in result["attempts"]}), 2)
        self.assertEqual({(row["tag"], row["mode"], row["index"]) for row in result["attempts"]},
                         {("fixture", "off", 1)})
        self.assertEqual([row["counters"]["eval_count"] for row in result["attempts"]], [2, 4])
        self.assertEqual(result["counters"]["eval_count"], 4)
        self.assertTrue(all(row["elapsed_s"] > 0 for row in result["attempts"]))
        unload.assert_called_once_with("fixture")
        legacy = self.path.with_name("legacy.jsonl")
        append_event(legacy, {"event": "manifest", "format": 2}, self.redact)
        append_event(legacy, dict(event="question", tag="fixture", mode="off", index=1,
                                  attempts=[dict(trace_id="trace", status="FAIL")]), self.redact)
        export_traces(legacy, client=ObservationsClient({"trace": [
            dict(id="one", trace_id="trace", name="stage3-question",
                 output={"graph_verified": False, "graph_returned": True}),
        ]}))
        rows = json.loads(legacy.with_name("legacy_langfuse.json").read_text(encoding="utf-8"))
        self.assertTrue(rows[0]["export_complete"])
        self.assertFalse(rows[0]["graph_verified"])

    def test_missing_metrics_with_reason(self):
        with self.capture() as capture:
            call = dict(metrics={}, done=False, first_output_s=None, status_code=None,
                        call_id="one", wire_error=None)
            capture.record_metrics(call)
        metrics, = read_events(self.path)
        self.assertEqual(metrics["missing"], dict.fromkeys(METRICS, "response_incomplete"))
        self.assertTrue(all(metrics[key] is None for key in METRICS))

    def test_worker_with_real_langfuse_sdk_in_memory(self):
        from langfuse import Langfuse
        from langchain_ollama import ChatOllama
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from service.agent import agent as graph

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        client = Langfuse(public_key="pk-offline-fixture", secret_key="sk-offline-fixture",
                          base_url="http://127.0.0.1:1", tracer_provider=provider,
                          span_exporter=exporter, mask=self.redact)
        trace_id = "1" * 32
        responses = iter([
            {"content": "", "tool_calls": [{"function": {
                "name": "run_sql", "arguments": {"query": "SELECT COUNT(*) FROM matches"},
            }}]},
            {"content": "136"},
        ])

        def transport(request):
            return httpx.Response(200, content=(json.dumps(dict(
                message=dict(role="assistant", **next(responses)), done=True, done_reason="stop",
                prompt_eval_count=10, eval_count=8, eval_duration=1_000_000_000,
            )) + "\n").encode())

        def chat(**kwargs):
            return ChatOllama(**dict(kwargs, sync_client_kwargs={
                **kwargs["sync_client_kwargs"], "transport": httpx.MockTransport(transport),
            }))

        original_models = graph.model, graph.model_with_tools
        self.addCleanup(setattr, graph, "model", original_models[0])
        self.addCleanup(setattr, graph, "model_with_tools", original_models[1])
        with patch("langfuse.Langfuse", return_value=client), patch("langchain_ollama.ChatOllama", side_effect=chat), \
             patch.object(graph, "langfuse", client), patch.object(graph.pg, "connect") as connect, \
             patch.dict(os.environ, {"DATABASE_AGENT_USER_URL": "local-test",
                                     "LANGFUSE_PUBLIC_KEY": "pk-offline-fixture"}), redirect_stdout(io.StringIO()) as output:
            db = connect.return_value.__enter__.return_value
            db.cursor.return_value.__enter__.return_value.fetchall.return_value = [(136,)]
            with client.start_as_current_observation(name="stage3-attempt", trace_context={"trace_id": trace_id}) as root:
                stage3.run_question("fixture", "on", stage3.default_profile(), stage3.QUESTIONS[0][0],
                                    [(136,)], ["run_sql"], trace_id, root.id, self.path, False)
        client.flush()
        result = json.loads(output.getvalue().split(stage3.EVENT_PREFIX)[-1])
        self.assertEqual(result["status"], "OK")
        events = read_events(self.path)
        self.assertEqual(counters(events)["llm_call_visits"], 2)
        self.assertEqual(counters(events)["tool_node_visits"], 1)
        self.assertEqual(counters(events)["tools_executed"], 1)
        spans = exporter.get_finished_spans()
        child = next(span for span in spans if span.name == "stage3-question")
        self.assertEqual(f"{child.parent.span_id:016x}", root.id)
        self.assertEqual(f"{child.context.trace_id:032x}", trace_id)
        observed_generations = [span for span in spans if span.attributes.get("langfuse.observation.type") == "generation"]
        self.assertEqual(len(observed_generations), 2)
        self.assertEqual(
            {json.loads(span.attributes["langfuse.observation.metadata.invocation_id"]) for span in observed_generations},
            {e["invocation_id"] for e in events if e["event"] == "ollama_start"},
        )


if __name__ == "__main__":
    unittest.main()
