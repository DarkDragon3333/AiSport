import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_EVAL = Path(__file__).resolve().parent
for _path in (_ROOT, _EVAL):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langfuse import get_client
from langfuse.langchain import CallbackHandler

import compare_models_30 as bench
import service.agent.agent as agent_module

_results_name = os.environ.get(
    "COMPARE_OUT",
    "data/model_compare_4_final_models_90_questions_with_RAG_old_prompt_with_8_rules_results.txt",
)
bench.OUT = _EVAL / _results_name
if _results_name.endswith("_results.txt"):
    _summary_name = _results_name.replace("_results.txt", "_summary.txt")
else:
    _summary_name = "model_compare_90_summary.txt"
bench.SUMMARY_OUT = _EVAL / _summary_name


def message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return ""


def tool_calls_from_tags(text):
    calls = []
    pattern = re.compile(
        r"<(run_sql|find_player|get_schema_from_db)\b([^>]*)/?>",
        re.IGNORECASE,
    )
    attributes = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
    for match in pattern.finditer(text):
        name = match.group(1).lower()
        if name not in agent_module.tools_by_name:
            continue
        args = {}
        for attr in attributes.finditer(match.group(2) or ""):
            args[attr.group(1)] = attr.group(2) if attr.group(2) is not None else attr.group(3)
        calls.append({
            "name": name,
            "args": args,
            "id": str(uuid.uuid4()),
            "type": "tool_call",
        })
    return calls


def tool_calls_from_text(content):
    text = message_text(content)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    tagged = tool_calls_from_tags(text)
    if tagged:
        return tagged
    if "{" not in text:
        return loose_tool_calls(text)
    decoder = json.JSONDecoder()
    calls = []
    outside = []
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            outside.append(text[index:])
            break
        outside.append(text[index:start])
        try:
            payload, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            outside.append("{")
            index = start + 1
            continue
        index = end
        name = payload.get("name") if isinstance(payload, dict) else None
        arguments = None
        if isinstance(payload, dict):
            arguments = payload.get("arguments", payload.get("args", payload.get("parameters")))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = None
        if name in agent_module.tools_by_name and isinstance(arguments, dict):
            calls.append({
                "name": name,
                "args": arguments,
                "id": str(uuid.uuid4()),
                "type": "tool_call",
            })
        else:
            outside.append(text[start:end])
    if not calls:
        return loose_tool_calls(text)
    leftover = "".join(outside)
    for marker in ("```json", "```", "<tool_call>", "</tool_call>"):
        leftover = leftover.replace(marker, "")
    if leftover.strip():
        return loose_tool_calls(text)
    return calls


def tool_call(name, args):
    return {
        "name": name,
        "args": args,
        "id": str(uuid.uuid4()),
        "type": "tool_call",
    }


def sql_from_text(text):
    fenced = re.search(r"```sql\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    source = fenced.group(1) if fenced else text
    match = re.search(r"SELECT\b.*", source, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    sql = match.group(0).strip().strip("`")
    if ";" in sql:
        sql = sql.split(";", 1)[0]
    sql = sql.strip()
    return sql or None


def loose_tool_calls(text):
    match = re.search(
        r'"(?:function_name|name)"\s*:\s*"(run_sql|find_player|get_schema_from_db)"',
        text,
        flags=re.IGNORECASE,
    )
    if match:
        name = match.group(1).lower()
        window = text[match.end(): match.end() + 800]
        args = {}
        if name == "run_sql":
            query = re.search(r'"query"\s*:\s*"((?:\\.|[^"\\])*)"', window)
            if not query:
                query_text = sql_from_text(text)
                if not query_text:
                    return []
                args = {"query": query_text}
            else:
                args = {"query": json.loads(f'"{query.group(1)}"')}
        elif name == "find_player":
            player = re.search(r'"player_name"\s*:\s*"((?:\\.|[^"\\])*)"', window)
            if not player:
                return []
            args = {"player_name": json.loads(f'"{player.group(1)}"')}
        return [tool_call(name, args)]
    query_text = sql_from_text(text)
    if query_text:
        return [tool_call("run_sql", {"query": query_text})]
    bare = re.search(r"\b(get_schema_from_db|find_player|run_sql)\b", text)
    if not bare or bare.group(1).lower() != "get_schema_from_db":
        return []
    return [tool_call("get_schema_from_db", {})]


def already_called(state, name):
    for message in state["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            if call.get("name") == name:
                return True
    return False


def last_tool_failed(state):
    for message in reversed(state["messages"]):
        if type(message).__name__ != "ToolMessage":
            continue
        content = message.content if isinstance(message.content, str) else ""
        return content.startswith(("Ошибка SQL", "Запрос отклонён"))
    return False


def usable_calls(state, calls):
    kept = []
    for call in calls:
        name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
        args = call.get("args", {}) if isinstance(call, dict) else getattr(call, "args", {})
        if name not in agent_module.tools_by_name:
            continue
        if name == "run_sql":
            query = args.get("query") if isinstance(args, dict) else None
            if not query:
                continue
            if already_called(state, name) and not last_tool_failed(state):
                continue
        elif already_called(state, name):
            continue
        kept.append(call)
    return kept[:1]


NUDGE = (
    "Схема уже есть в истории. Вызови только run_sql. "
    'В arguments.query положи один SELECT. get_schema_from_db больше не вызывай.'
)
ANSWER_NUDGE = (
    "Запрос уже выполнен, результат есть в истории. "
    "Инструменты больше не вызывай. Напиши короткий ответ человеку."
)


def looks_like_tool(text):
    return bool(re.search(r"\b(run_sql|get_schema_from_db|find_player)\b|\{", text))


def nudge_once(state, message, nudge_text):
    retry_state = {
        "messages": state["messages"] + [
            AIMessage(content=message_text(getattr(message, "content", ""))),
            HumanMessage(content=nudge_text),
        ],
        "llm_calls": state.get("llm_calls", 0),
    }
    retry = _original_llm_call(retry_state)
    retry_message = retry["messages"][-1]
    native = usable_calls(state, getattr(retry_message, "tool_calls", None) or [])
    if native:
        return AIMessage(content="", tool_calls=native)
    parsed = usable_calls(state, tool_calls_from_text(getattr(retry_message, "content", "")))
    if parsed:
        return AIMessage(content="", tool_calls=parsed)
    return retry_message


def llm_call(state):
    result = _original_llm_call(state)
    message = result["messages"][-1]
    native = usable_calls(state, getattr(message, "tool_calls", None) or [])
    if native:
        if native != list(message.tool_calls):
            result["messages"][-1] = AIMessage(content="", tool_calls=native)
        return result
    parsed = usable_calls(state, tool_calls_from_text(getattr(message, "content", "")))
    if parsed:
        result["messages"][-1] = AIMessage(content="", tool_calls=parsed)
        return result
    text = message_text(getattr(message, "content", ""))
    if already_called(state, "get_schema_from_db") and not already_called(state, "run_sql"):
        result["messages"][-1] = nudge_once(state, message, NUDGE)
        return result
    if (
        already_called(state, "run_sql")
        and not last_tool_failed(state)
        and looks_like_tool(text)
    ):
        result["messages"][-1] = nudge_once(state, message, ANSWER_NUDGE)
        return result
    return result


_original_llm_call = agent_module.agent.nodes["llm_call"].bound.func
agent_module.agent.nodes["llm_call"].bound.func = llm_call


def ask_through_graph(model, question):
    os.environ["MODEL"] = model
    chat = ChatOllama(
        model=model,
        temperature=0,
        num_predict=400,
        num_ctx=4096,
        reasoning=True
    )
    agent_module.model = chat
    agent_module.model_with_tools = chat.bind_tools(agent_module.tools)
    langfuse = get_client()
    try:
        with langfuse.start_as_current_observation(
            as_type="generation",
            name="creating-answer",
        ) as span:
            with langfuse.start_as_current_observation(
                as_type="generation",
                name="llm-response",
                model=model,
                input=question,
            ) as generation:
                state = agent_module.agent.invoke(
                    {"messages": [HumanMessage(content=question)]},
                    config={
                        "recursion_limit": 15,
                        "callbacks": [CallbackHandler()],
                    },
                )
                answer = state["messages"][-1].content
                query = agent_module.last_sql(state["messages"])
                output = answer if not query else f"{answer}\n{query}"
                sent, absent = agent_module.chat_request_parameters(chat)
                trace_meta = {
                    "rules_top_k": os.environ.get("RULES_TOP_K"),
                    "recursion_limit": 15,
                    "options_not_sent": ",".join(absent),
                    "fallback_parser": True,
                }
                span.update(
                    input=question,
                    output=output,
                    model=model,
                    model_parameters=sent,
                    metadata=trace_meta,
                )
                generation.update(
                    input=question,
                    output=output,
                    model=model,
                    model_parameters=sent,
                    metadata=trace_meta,
                )
                return {"answer": answer, "query": query}
    finally:
        langfuse.flush()


def main():
    mo = "gemma4:e4b qwen3.5:4b qwen2.5-coder:7b-instruct-q3_K_M qwen2.5-coder:7b"
    wanted = mo
    if wanted:
        models = [name.strip() for name in wanted.replace(",", " ").split() if name.strip()]
    else:
        models = bench.model_names()
    bench.OUT.write_text("", encoding="utf-8")
    bench.log(f"Моделей: {len(models)}")
    bench.log(", ".join(models))
    bench.log(f"Вопросов: {len(bench.QUESTIONS)}")
    scores = {}
    averages = {}
    for model in models:
        bench.log(f"\n===== {model} =====")
        ok_count = 0
        elapsed_sum = 0.0
        for index, (question, expected) in enumerate(bench.QUESTIONS, start=1):
            started = time.perf_counter()
            sql = None
            try:
                result = ask_through_graph(model, question)
                sql = result["query"]
                if sql:
                    rows = bench.run(sql)
                    answer = str(rows)
                    ok = bench.is_correct(expected, rows)
                else:
                    answer = "НЕТ SQL"
                    ok = False
            except Exception as error:
                answer = f"ОШИБКА: {error}"
                ok = False
            elapsed = time.perf_counter() - started
            elapsed_sum += elapsed
            if ok:
                ok_count += 1
            mark = "OK" if ok else "FAIL"
            bench.log(f"{mark} {index:02d} {elapsed:6.1f}s | {question}")
            bench.log(f"  эталон: {expected}")
            bench.log(f"  sql: {sql}")
            bench.log(f"  результат: {answer}")
        average = elapsed_sum / len(bench.QUESTIONS)
        scores[model] = ok_count
        averages[model] = average
        bench.log(f"{model}: {ok_count}/{len(bench.QUESTIONS)}, среднее {average:.1f}s")
        bench.unload(model)

    ranking = sorted(scores, key=lambda name: (-scores[name], averages[name], name))
    bench.log("\n===== ИТОГ =====")
    for name in ranking:
        bench.log(f"{name}: {scores[name]}/{len(bench.QUESTIONS)}, среднее {averages[name]:.1f}s")
    winner = ranking[0]
    bench.log(
        f"ВЫБОР: {winner} "
        f"({scores[winner]}/{len(bench.QUESTIONS)}, среднее {averages[winner]:.1f}s)"
    )
    bench.log("Правило выбора: больше верных ответов, при равенстве — меньше среднее время.")
    bench.write_summary_table(scores, averages, len(bench.QUESTIONS))


if __name__ == "__main__":
    main()
