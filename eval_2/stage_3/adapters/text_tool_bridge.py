"""Разбор текста ответа в вызов инструмента для моделей без native tool-calls.

Общий код для семейных скриптов этапа 2. Не копирует цикл прогона.
После install_bridge() узел llm_call графа принимает JSON, XML-теги и
ограждённый SELECT так же, как fallback в eval/compare_models_90.py.
"""

from __future__ import annotations

import json
import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage

import service.agent.agent as agent_module
from service.agent import research

_original_llm_call = None

NUDGE = (
    "Схема уже есть в истории. Если нужно найти названного игрока и его ID ещё нет, "
    'верни {"name":"find_player","arguments":{"player_name":"<имя игрока>"}}. '
    'Иначе верни {"name":"run_sql","arguments":{"query":"<SQL>"}}. '
    "Подставь имя или запрос и не добавляй пояснений."
)
START_NUDGE = (
    "Доступ к базе есть через инструменты. Выбери следующий шаг: "
    "get_schema_from_db для схемы, find_player с player_name для поиска названного "
    "игрока или run_sql с query для SELECT. Верни один вызов JSON без пояснений."
)
ANSWER_NUDGE = (
    "Запрос run_sql уже выполнен, результат есть в истории сообщений. "
    "Не пиши, что доступа к базе нет и не проси уточнить. "
    "Инструменты больше не вызывай. "
    "Напиши короткий ответ человеку с числом из результата run_sql."
)
# Проверка таблицы только для пяти вопросов этапа 1.
_COUNT_TABLES = {
    "сколько матчей в базе?": "matches",
    "сколько сезонов в базе?": "seasons",
    "сколько игроков в базе?": "players",
    "сколько команд в базе?": "teams",
    "сколько соревнований в базе?": "competitions",
}
_NUDGE_PREFIXES = (
    "Схема уже есть",
    "Доступ к базе",
    "Запрос run_sql уже",
)


def message_text(content):
    if content is None:
        return ""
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


def tool_call(name, args):
    return {
        "name": name,
        "args": args,
        "id": str(uuid.uuid4()),
        "type": "tool_call",
    }


def tool_calls_from_tags(text):
    calls = []
    attributes = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
    paired = re.compile(
        r"<(run_sql|find_player|get_schema_from_db)\b([^>]*)>(.*?)</\1\s*>",
        re.IGNORECASE | re.DOTALL,
    )
    for match in paired.finditer(text):
        name = match.group(1).lower()
        if name not in agent_module.tools_by_name:
            continue
        args = {}
        for attr in attributes.finditer(match.group(2) or ""):
            args[attr.group(1)] = attr.group(2) if attr.group(2) is not None else attr.group(3)
        body = (match.group(3) or "").strip()
        if name == "find_player" and "player_name" not in args and body:
            args["player_name"] = body
        if name == "run_sql" and "query" not in args and body:
            query = sql_from_text(body) or body.strip().strip("`")
            if re.match(r"(?is)SELECT\b", query or ""):
                args["query"] = query.split(";", 1)[0].strip()
        if name == "run_sql" and not args.get("query"):
            continue
        calls.append(tool_call(name, args))
    if calls:
        return calls
    pattern = re.compile(
        r"<(run_sql|find_player|get_schema_from_db)\b([^>]*)/?>",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        name = match.group(1).lower()
        if name not in agent_module.tools_by_name:
            continue
        args = {}
        for attr in attributes.finditer(match.group(2) or ""):
            args[attr.group(1)] = attr.group(2) if attr.group(2) is not None else attr.group(3)
        if name == "run_sql" and not args.get("query"):
            continue
        calls.append(tool_call(name, args))
    return calls


def sql_from_text(text):
    fenced = re.search(r"```sql\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    source = fenced.group(1) if fenced else text
    match = re.search(r"SELECT\b.*", source, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    sql = match.group(0).strip().strip("`")
    if ";" in sql:
        sql = sql.split(";", 1)[0]
    # Обрезать хвост сломанной JSON-оболочки, сохранив многострочный SQL.
    sql = re.split(r'"\s*(?=[},])', sql, maxsplit=1)[0] if not fenced else sql
    sql = sql.strip().rstrip(",").strip()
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
            if arguments is None and isinstance(payload.get("query"), str):
                query = payload["query"].strip()
                if re.match(r"(?is)SELECT\b", query):
                    calls.append(tool_call("run_sql", {"query": query}))
                    continue
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = None
        if name in agent_module.tools_by_name and isinstance(arguments, dict):
            calls.append(tool_call(name, arguments))
        else:
            outside.append(text[start:end])
    if calls:
        # Уже есть валидный вызов из JSON (в т.ч. {"query": "SELECT…"}).
        # Хвост с фейковым result / фразой не должен откатывать разбор в жадный SELECT.
        return calls
    return loose_tool_calls(text)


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


def last_user_question(state):
    """Последний HumanMessage пользователя, не nudge моста."""
    for message in reversed(state["messages"]):
        if "Human" not in type(message).__name__:
            continue
        text = message_text(getattr(message, "content", "")).strip()
        if not text:
            continue
        if text.startswith(_NUDGE_PREFIXES):
            continue
        return text
    active = getattr(agent_module, "active_question", None)
    return (active or "").strip()


def expected_count_table(question):
    return _COUNT_TABLES.get((question or "").strip().casefold())


def expected_table_from_state(state):
    return expected_count_table(last_user_question(state))


def sql_from_table(query):
    match = re.search(r"\bFROM\s+([A-Za-z_][\w]*)", query or "", flags=re.IGNORECASE)
    return match.group(1).lower() if match else None


def usable_calls(state, calls):
    expected = expected_table_from_state(state)
    kept = []
    for call in calls:
        name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
        args = call.get("args", {}) if isinstance(call, dict) else getattr(call, "args", {})
        if name not in agent_module.tools_by_name:
            continue
        if not isinstance(args, dict):
            continue
        if name == "run_sql":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                continue
            if already_called(state, name) and not last_tool_failed(state):
                continue
            # Cotype и сходные: COUNT по competitions на вопрос про команд.
            if expected:
                got = sql_from_table(query)
                if got and got != expected:
                    continue
        else:
            if already_called(state, name):
                continue
            if name == "find_player":
                player_name = args.get("player_name")
                if not isinstance(player_name, str) or not player_name.strip():
                    continue
        kept.append(call)
    return kept[:1]


def looks_like_tool(text):
    return bool(re.search(r"\b(run_sql|get_schema_from_db|find_player)\b|\{", text))


def unknown_tool_names(text):
    """Имена инструментов из JSON/текста, которых нет в tools_by_name (Cotype)."""
    names = []
    for match in re.finditer(
        r'"(?:function_name|name)"\s*:\s*"([^"]+)"',
        text or "",
        flags=re.IGNORECASE,
    ):
        name = match.group(1).strip()
        if name and name not in agent_module.tools_by_name:
            names.append(name)
    return names


def looks_like_clarification(text):
    lowered = (text or "").lower()
    markers = (
        "уточните",
        "уточни",
        "предоставьте",
        "предоставите",
        "нужно знать имя",
        "какого игрока",
        "какую таблицу",
        "о какой базе",
        "без дополнительного",
    )
    return any(marker in lowered for marker in markers)


def looks_like_refusal(text):
    lowered = (text or "").lower()
    markers = (
        "нет доступа",
        "не имею доступа",
        "не могу ответить",
        "не понимаю, о какой базе",
        "не знаю, о какой базе",
        "о какой базе идёт речь",
        "без контекста я не могу",
        "уточните ваш вопрос",
        "уточните, пожалуйста",
        "уточните запрос",
    )
    return any(marker in lowered for marker in markers) or looks_like_clarification(text)


def drop_unknown_tool_calls(message):
    """Убрать tool_calls с именами вне tools_by_name, чтобы tool_node не падал."""
    calls = getattr(message, "tool_calls", None) or []
    if not calls:
        return message
    kept = []
    for call in calls:
        name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
        if name in agent_module.tools_by_name:
            kept.append(call)
    if len(kept) == len(calls):
        return message
    return research.transformed(
        message, AIMessage(content=message_text(getattr(message, "content", "")), tool_calls=kept),
        "drop_unknown_tools", "tool_not_registered",
    )


def has_useful_number(text):
    return bool(re.search(r"\d", text or ""))


def needs_answer_nudge(text):
    text = (text or "").strip()
    if not text:
        return True
    if looks_like_refusal(text):
        return True
    if not has_useful_number(text):
        return True
    return False


def last_successful_run_sql_content(state):
    for message in reversed(state["messages"]):
        if type(message).__name__ != "ToolMessage":
            continue
        name = getattr(message, "name", None)
        content = message.content if isinstance(message.content, str) else ""
        if name and name != "run_sql":
            continue
        if content.startswith(("Ошибка SQL", "Запрос отклонён")):
            return None
        return content
    return None


def answer_from_tool_result(tool_content):
    if not tool_content:
        return None
    match = re.search(r"\((\-?\d+(?:\.\d+)?)", tool_content)
    if match:
        return match.group(1)
    digits = re.search(r"\-?\d+(?:\.\d+)?", tool_content)
    if digits:
        return digits.group(0)
    cleaned = tool_content.strip()
    return cleaned or None


def nudge_once(state, message, nudge_text):
    reason = "start_nudge" if nudge_text == START_NUDGE else "answer_nudge"
    retry_state = {
        "messages": state["messages"] + [
            research.transformed(
                message, AIMessage(content=message_text(getattr(message, "content", ""))),
                "nudge", reason,
            ),
            HumanMessage(content=nudge_text),
        ],
        "llm_calls": state.get("llm_calls", 0),
    }
    with research.adapter_call(reason, message):
        retry = _original_llm_call(retry_state)
    retry_message = drop_unknown_tool_calls(retry["messages"][-1])
    native = usable_calls(state, getattr(retry_message, "tool_calls", None) or [])
    if native:
        return research.transformed(retry_message, AIMessage(content="", tool_calls=native),
                                    "select_tools", reason)
    parsed = usable_calls(state, tool_calls_from_text(getattr(retry_message, "content", "")))
    if parsed:
        return research.transformed(retry_message, AIMessage(content="", tool_calls=parsed),
                                    "parse_text_tools", reason)
    retry_text = message_text(getattr(retry_message, "content", ""))
    if unknown_tool_names(retry_text):
        return research.transformed(retry_message, AIMessage(content=""),
                                    "discard_text", "unknown_tool_after_nudge", source="adapter")
    return research.transformed(retry_message, AIMessage(content=retry_text),
                                "unwrap_nudge_response", reason, source="model")


def retry_sql_after_schema(state, candidates, original_message):
    expected = expected_table_from_state(state)
    rejected = next((
        table for call in candidates
        if call["name"] == "run_sql"
        and (table := sql_from_table(call["args"].get("query")))
        and expected and table != expected
    ), None)
    feedback = f"Таблица {rejected} в предыдущем запросе не подходит. " if rejected else ""
    with research.adapter_call("retry_after_schema", original_message):
        retry = research.invoke_model(
            agent_module.model, state["messages"] + [HumanMessage(content=NUDGE + " " + feedback)],
            format="json",
        )
    candidates = list(retry.tool_calls) + tool_calls_from_text(retry.content)
    calls = usable_calls(state, candidates)
    reason = ""
    if not calls:
        reason = (
            "Пустой ответ после получения схемы и повтора."
            if not message_text(retry.content).strip() and not retry.tool_calls
            else "После получения схемы и повтора нет пригодного вызова инструмента."
        )
    return research.transformed(
        retry, AIMessage(content=reason, tool_calls=calls, usage_metadata=retry.usage_metadata),
        "retry_after_schema", "wrong_table" if rejected else "missing_usable_tool",
        source="mixed" if calls else "adapter",
    )


def llm_call(state):
    # После успешного run_sql не зовём модель снова: openPangu/MiniCPM уходят в
    # длинную генерацию (тысячи токенов) и упираются в GRAPH_LIMIT. EX_local
    # смотрит на SQL, поэтому достаточно числа из ToolMessage.
    if already_called(state, "run_sql") and not last_tool_failed(state):
        fallback = answer_from_tool_result(last_successful_run_sql_content(state))
        if fallback:
            return {
                "messages": [research.transformed(None, AIMessage(content=fallback), "sql_fallback",
                                                 "return_tool_result", source="adapter")],
                "llm_calls": state.get("llm_calls", 0) + 1,
            }

    result = _original_llm_call(state)
    message = drop_unknown_tool_calls(result["messages"][-1])
    result["messages"][-1] = message
    native_candidates = list(message.tool_calls)
    native = usable_calls(state, native_candidates)
    if native:
        if native != list(message.tool_calls or []):
            result["messages"][-1] = research.transformed(
                message, AIMessage(content="", tool_calls=native), "select_tools", "keep_usable_tool",
            )
        return result
    parsed_candidates = tool_calls_from_text(message.content)
    parsed = usable_calls(state, parsed_candidates)
    if parsed:
        result["messages"][-1] = research.transformed(
            message, AIMessage(content="", tool_calls=parsed), "parse_text_tools", "usable_text_call",
        )
        return result
    text = message_text(getattr(message, "content", ""))
    if native_candidates:
        result["messages"][-1] = research.transformed(
            message, AIMessage(content=text, usage_metadata=message.usage_metadata),
            "drop_tools", "no_usable_native_call",
        )
    if already_called(state, "get_schema_from_db") and not already_called(state, "run_sql"):
        result["messages"][-1] = retry_sql_after_schema(state, native_candidates + parsed_candidates, message)
        result["llm_calls"] += 1
        return result
    if not already_called(state, "run_sql"):
        result["messages"][-1] = nudge_once(state, message, START_NUDGE)
        return result
    # Сюда почти не попадаем: short-circuit выше. На случай сбоя ToolMessage —
    # короткий ответ или один ANSWER_NUDGE без tool-looking циклов.
    if needs_answer_nudge(text) or looks_like_tool(text):
        fallback = answer_from_tool_result(last_successful_run_sql_content(state))
        if fallback:
            result["messages"][-1] = research.transformed(
                message, AIMessage(content=fallback), "sql_fallback", "replace_unusable_answer", source="adapter",
            )
            return result
        result["messages"][-1] = nudge_once(state, message, ANSWER_NUDGE)
        return result
    return result


def install_bridge():
    global _original_llm_call
    if _original_llm_call is not None:
        return
    _original_llm_call = agent_module.agent.nodes["llm_call"].bound.func
    agent_module.agent.nodes["llm_call"].bound.func = llm_call


def uninstall_bridge():
    global _original_llm_call
    if _original_llm_call is None:
        return
    agent_module.agent.nodes["llm_call"].bound.func = _original_llm_call
    _original_llm_call = None
