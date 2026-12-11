import operator
import os
import unicodedata
from typing import Literal

import ollama
import psycopg as pg
from dotenv import load_dotenv
from langchain.messages import AnyMessage
from langchain.messages import HumanMessage
from langchain.messages import SystemMessage
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, Annotated

from service.sql_guard import validate_sql
from service.agent import research

load_dotenv()

tables = """
        competitions (competition_id, competition_name, country_name);
        seasons (season_id, season_name);
        teams (team_id, team_name);
        players (player_id, player_name, player_nickname, country_name);
        matches (match_id, competition_id, season_id, match_date, kick_off, match_week, competition_stage, home_team_id, away_team_id, home_score,away_score, stadium_name, referee_name);
        goals (goal_id, match_id, player_id, team_id, period, minute, second, goal_type, body_part, is_own_goal); 
    """

rules = [
    "matches.home_team_id и matches.away_team_id обе ссылаются на teams.team_id. ",
    "Игрока ищи по players.player_nickname. ",
    "Сезон ищи по seasons.season_name. ",
    "Связи: goals.player_id = players.player_id; ",
    "goals.match_id = matches.match_id. ",
    "matches.season_id = seasons.season_id. ",
    "goal_type бывает только Open Play, Penalty, Free Kick. ",
    "Штрафной — goal_type = 'Free Kick'. ",
    "Пенальти — goal_type = 'Penalty'. ",
    "Гол с игры — Open Play. ",
    "body_part бывает только Left Foot, Right Foot, Head. ",
    "Гол левой ногой — body_part = Left Foot. ",
    "Гол правой ногой — body_part = Right Foot. ",
    "period: 1 — первый тайм, 2 — второй тайм. ",
    "minute лежит в goals, не в matches. ",
    "В players нет team_id. ",
    "В goals нет season_id. ",
    "сезон определяй через JOIN с matches и seasons. ",
    "День недели матча: EXTRACT(DOW FROM match_date). 0 — воскресенье, 6 — суббота. ",
    "Тур — matches.match_week. ",
    "Голы игрока и игроков считай с is_own_goal = false. „Сколько голов забито в сезоне“ и „сколько всего голов в базе“ считай без этого фильтра. ",
    "Поражение, победа без слов «дома» или «в гостях» и матч двух команд требуют двух условий: home_team_id и away_team_id. ",
    "Ответ «сколько» — одна строка и одно число. Если внутри есть GROUP BY, снаружи нужен COUNT(*). ",
    "Число матчей — это разные match_id, а не строки goals. ",
    "Автоголы учитывай только в вопросах «всего голов в базе», «сколько голов забито в сезоне» и «сколько автоголов»; для таймов, минут, стран и бомбардиров ставь is_own_goal = false. ",
    "Сколько автоголов» — это is_own_goal = true. ",
    "До N-й минуты — это нестрогое неравенство minute <= N (например, до 15-й минуты: minute <= 15). ",

]

rule_vectors = None
guard_question_sql = False
active_question = ""

or_rule = (
    "Если одно условие должно действовать на обе ветки OR, пиши его один раз "
    "перед общими скобками: WHERE a = 1 AND (b = 2 OR c = 3). "
    "Форма AND (b = 2) OR (c = 3) оставляет вторую ветку без условия a. "
)

own_goal_rule = (
    "По умолчанию при любой выборке из таблицы goals всегда добавляй условие is_own_goal = false. "
    "Исключения: "
    "1) «сколько автоголов» (тут ставится is_own_goal = true); "
    "2) «сколько всего голов в базе» (без каких-либо фильтров); "
    "3) если пользователь просит учесть автогол, то ставь is_own_goal = true. "
    "4) «сколько голов забито в сезоне X» (когда единственный фильтр в запросе — это сезон, "
    "без игрока, команды, тайма, минуты, части тела или типа гола) фильтр не ставить. "
)


@tool
def run_sql(query: str) -> str:
    """
    Выполни SQL запрос к БД PostgreSQL

    Args:
        query: запрос на языке PostgreSQL
    """

    try:
        research.tool_phase("connect")
        with pg.connect(os.environ["DATABASE_AGENT_USER_URL"]) as conn:
            conn.read_only = True
            with conn.cursor() as cursor:
                research.tool_phase("validate")
                valid_query = validate_sql(
                    query,
                    active_question if guard_question_sql else "",
                )
                research.tool_phase("execute", executed_sql=valid_query, execution_attempted=True)
                cursor.execute(valid_query)
                research.tool_phase("fetch", sql_succeeded=True)
                rows = cursor.fetchall()
                research.tool_result(rows)
                return str(rows)
    except ValueError as e:
        research.tool_error("validator", e)
        return f"Запрос отклонён: {e}"
    except pg.Error as e:
        research.tool_error("postgresql", e)
        return f"Ошибка SQL: {e}"


CYRILLIC_TO_LATIN = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}
APOSTROPHES = "'`’ʼ"


def normalize_player_name(name: str) -> str:
    """
    Имя к виду, в котором его можно сравнить с никнеймом в базе.

    Кириллица перекладывается в латиницу таблицей букв.
    Ударения и апостроф снимаются: Eto'o и «этоо» становятся etoo.
    """
    folded = unicodedata.normalize("NFKD", name.casefold())
    letters = []
    for char in folded:
        if unicodedata.combining(char):
            continue
        if char in APOSTROPHES or char.isspace() or char == "-":
            continue
        letters.append(CYRILLIC_TO_LATIN.get(char, char))
    return "".join(letters)


def edit_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            extra = 0 if left_char == right_char else 1
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + extra,
            ))
        previous = current
    return previous[-1]


def player_name_forms(player_name: str | None, player_nickname: str | None) -> list[str]:
    forms = []
    for value in (player_name, player_nickname):
        if not value:
            continue
        folded = normalize_player_name(value)
        if folded:
            forms.append(folded)
        for word in value.split():
            word_folded = normalize_player_name(word)
            if len(word_folded) >= 4:
                forms.append(word_folded)
    return forms


def name_matches(query: str, forms: list[str]) -> int | None:
    """
    0 — то же имя или общее начало слова: xavi и xavitorres.
    1 или 2 — число правок, если длины почти совпали: mesi и messi.
    None — имя слишком далеко.
    """
    if not query or not forms:
        return None
    best = None
    for form in forms:
        if query == form:
            return 0
        shorter, longer = (query, form) if len(query) <= len(form) else (form, query)
        if len(shorter) >= 4 and longer.startswith(shorter):
            return 0
        if min(len(query), len(form)) < 4 or abs(len(query) - len(form)) > 2:
            continue
        distance = edit_distance(query, form)
        if distance == 2 and query[:3] != form[:3]:
            continue
        if distance <= 2 and (best is None or distance < best):
            best = distance
    return best


@tool
def find_player(player_name: str) -> str:
    """
        Найди id игрока по имени с помощью SQL запроса к БД PostgreSQL

        Args:
            player_name: имя игрока
    """
    sql_query = """
        SELECT player_id, player_name, player_nickname
        FROM players
        LIMIT 5000
    """
    query = normalize_player_name(player_name)
    try:
        research.tool_phase("connect", original_sql=sql_query)
        with pg.connect(os.environ["DATABASE_AGENT_USER_URL"]) as conn:
            conn.read_only = True
            with conn.cursor() as cursor:
                research.tool_phase("validate")
                valid_query = validate_sql(sql_query)
                research.tool_phase("execute", executed_sql=valid_query, execution_attempted=True)
                cursor.execute(valid_query)
                research.tool_phase("fetch", sql_succeeded=True)
                ranked = []
                rows = cursor.fetchall()
                research.tool_phase("format")
                for player_id, name, nickname in rows:
                    distance = name_matches(query, player_name_forms(name, nickname))
                    if distance is not None:
                        ranked.append((distance, player_id, name, nickname))
        if not ranked:
            research.tool_result([])
            return "[]"
        best = min(item[0] for item in ranked)
        found = [
            (player_id, name, nickname)
            for distance, player_id, name, nickname in ranked
            if distance == best
        ]
        research.tool_result(found)
        return str(found)
    except ValueError as e:
        research.tool_error("validator", e)
        return f"Запрос отклонён: {e}"
    except pg.Error as e:
        research.tool_error("postgresql", e)
        return f"Ошибка SQL: {e}"


@tool
def get_schema_from_db() -> str:
    """
    Получить схему базы данных PostgreSQL
    """
    sql_query = """
    SELECT table_name, column_name
    FROM information_schema.columns
    WHERE table_schema = 'public'
    """

    try:
        research.tool_phase("connect", original_sql=sql_query)
        with pg.connect(os.environ["DATABASE_AGENT_USER_URL"]) as conn:
            conn.read_only = True
            with conn.cursor() as cursor:
                research.tool_phase("validate")
                valid_query = validate_sql(sql_query)
                research.tool_phase("execute", executed_sql=valid_query, execution_attempted=True)
                cursor.execute(valid_query)
                research.tool_phase("fetch", sql_succeeded=True)
                rows = cursor.fetchall()
                research.tool_result(rows)
                return str(rows)
    except ValueError as e:
        research.tool_error("validator", e)
        return f"Запрос отклонён: {e}"
    except pg.Error as e:
        research.tool_error("postgresql", e)
        return f"Ошибка SQL: {e}"


model = ChatOllama(
    model=os.environ["MODEL"],
    temperature=0
)

# Поля, которые ChatOllama кладёт в options только если они не None.
_SENT_OPTION_FIELDS = (
    "mirostat",
    "mirostat_eta",
    "mirostat_tau",
    "num_ctx",
    "num_gpu",
    "num_thread",
    "num_predict",
    "repeat_last_n",
    "repeat_penalty",
    "temperature",
    "seed",
    "tfs_z",
    "top_k",
    "top_p",
)
# Эти пустые поля в трейсе нужны явно: иначе кажется, что сработал дефолт библиотеки.
_TRACKED_IF_ABSENT = (
    "num_ctx",
    "num_predict",
    "top_p",
    "top_k",
    "seed",
    "reasoning",
)


def chat_request_parameters(chat):
    sent = {}
    absent = []
    for name in _SENT_OPTION_FIELDS:
        value = getattr(chat, name, None)
        if value is None:
            if name in _TRACKED_IF_ABSENT:
                absent.append(name)
            continue
        if isinstance(value, (str, int, float, bool)):
            sent[name] = value
    reasoning = getattr(chat, "reasoning", None)
    if reasoning is None:
        absent.append("reasoning")
    elif isinstance(reasoning, (str, int, float, bool)):
        sent["reasoning"] = reasoning
    return sent, absent


def question_fragments(question: str) -> list[str]:
    words = question.strip("?").split()
    fragments = [question]
    for index in range(len(words) - 1):
        fragments.append(words[index] + " " + words[index + 1])
    return fragments


def read_saved_vectors(connection):
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT rule_id, rule, rule_vector FROM rules_vectors ORDER BY rule_id"
        )
        rows = cursor.fetchall()
    if len(rows) != len(rules):
        return None
    vectors = []
    for index, rule in enumerate(rules):
        row = rows[index]
        if row[0] != index or row[1] != rule:
            return None
        vectors.append(row[2])
    return vectors


def save_vectors(connection, vectors):
    with connection.cursor() as cursor:
        cursor.execute("DELETE FROM rules_vectors")
        for index, rule in enumerate(rules):
            cursor.execute(
                "INSERT INTO rules_vectors (rule_id, rule, rule_vector) VALUES (%s, %s, %s)",
                (index, rule, vectors[index]),
            )


def load_rule_vectors():
    global rule_vectors
    if rule_vectors is not None:
        return

    with pg.connect(os.environ["DATABASE_USER_URL"]) as connection:
        saved = read_saved_vectors(connection)
        if saved is not None:
            rule_vectors = saved
            return
        vectors = ollama.embed(model="embeddinggemma", input=rules).embeddings
        save_vectors(connection, vectors)
        rule_vectors = vectors


def get_relevant_rules(user_question: str) -> str:
    load_rule_vectors()
    fragment_vectors = ollama.embed(
        model="embeddinggemma",
        input=question_fragments(user_question),
    ).embeddings

    scored = []
    for rule_vector, rule in zip(rule_vectors, rules):
        best_score = max(
            sum(left * right for left, right in zip(rule_vector, fragment_vector))
            for fragment_vector in fragment_vectors
        )
        scored.append((best_score, rule))
    scored.sort(reverse=True)
    top_k = int(os.environ.get("RULES_TOP_K", "8"))
    head_rule = "головой" in user_question.lower()
    limit = max(top_k - 1, 0) if head_rule else top_k
    found = "".join(rule for _, rule in scored[:limit])
    if head_rule:
        found += "Гол головой — Head. "

    permanent = (
        "Всегда перед выполнением задания выполняй функцию get_schema_from_db. "
        "Нельзя подставлять имя игрока из собщения в финальный SQL запрос. Сначала вызови функцию find_player и подставь полученные значения в твой запрос. "
        "Если пользователь не уточнил конкретного игрока и find_player вернул много игроков, то надо уточнить уточнить у пользователя конкретного игрока. "
        + or_rule +
        #"Всегда, если вопрос про конкретного игрока, сначала вызывай функцию find_player и только по его ответу продолжай искать информацию об этом игроке. "
        "Для запуска sql запросов к БД используй run_sql. "
        "Если SQL вернул ошибку, исправь запрос и вызови run_sql снова. "
        "Если какие-то из основные правил расходятся с уточнениями пользовательского сообщения, следуй уточнению пользователя"
        + own_goal_rule
    )
    return permanent + "PostgreSQL DB schema: " + tables + "Rules: " + found


# Augment the LLM with tools
tools = [run_sql, find_player, get_schema_from_db]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)


# Step 3: Define state
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


# Step 4: Define model node
def sql_error_count(state: MessagesState):
    count = 0
    for message in state["messages"]:
        if isinstance(message, ToolMessage) and message.content.startswith(
                ("Ошибка SQL", "Запрос отклонён")
        ):
            count += 1
    return count


ANSWER_NUDGE = (
    "Результат run_sql уже есть. Инструменты больше не вызывай. "
    "Напиши короткий ответ человеку."
)
CONTINUE_NUDGE = (
    "Ответ человеку пустой. Если числа из базы ещё нет, вызови следующий инструмент. "
    "Если find_player вернул несколько игроков и пользователь не выбрал одного, спроси, кого считать. "
    "Число без run_sql не придумывай."
)
NUDGES = {ANSWER_NUDGE, CONTINUE_NUDGE}


def message_text(message):
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    return ""


def last_tool_message(state: MessagesState):
    for message in reversed(state["messages"]):
        if isinstance(message, ToolMessage):
            return message
    return None


def run_sql_finished(message) -> bool:
    if message is None or getattr(message, "name", None) != "run_sql":
        return False
    text = message_text(message)
    return not text.startswith(("Ошибка SQL", "Запрос отклонён"))


def already_nudged(state: MessagesState) -> bool:
    return any(
        isinstance(message, HumanMessage) and message.content in NUDGES
        for message in state["messages"]
    )


def llm_call(state: MessagesState):
    """LLM decides whether to call a tool or not"""
    if sql_error_count(state) >= 3:
        return {
            "messages": [
                research.transformed(None, AIMessage(content="Не удалось построить запрос за 3 попытки."),
                                     "sql_error_limit", "three_tool_errors", source="graph")
            ],
            "llm_calls": state.get("llm_calls", 0) + 1
        }

    response = research.invoke_model(model_with_tools, state["messages"])
    calls = state.get("llm_calls", 0) + 1
    if response.tool_calls or message_text(response) or already_nudged(state):
        return {"messages": [response], "llm_calls": calls}

    nudge_text = ANSWER_NUDGE if run_sql_finished(last_tool_message(state)) else CONTINUE_NUDGE
    nudge = HumanMessage(content=nudge_text)
    follow = research.invoke_model(model_with_tools, state["messages"] + [response, nudge], reason="graph_nudge")
    return {
        "messages": [response, nudge, follow],
        "llm_calls": calls + 1
    }


# Step 5: Define tool node
def tool_node(state: MessagesState):
    """Performs the tool call"""

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = research.invoke_tool(tool, tool_call)
        result.append(
            ToolMessage(
                content=observation,
                tool_call_id=tool_call["id"],
                name=tool_call["name"],
            )
        )
    return {"messages": result}


def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """
    Decide if we should continue the loop or
    stop based upon whether the LLM made a tool call
    """

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END


agent_builder = StateGraph(MessagesState)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
agent_builder.add_edge("tool_node", "llm_call")
agent = agent_builder.compile()

langfuse = get_client()


def last_sql(messages):
    for message in reversed(messages):
        tool_calls = getattr(message, "tool_calls", None) or []
        for tool_call in tool_calls:
            if tool_call.get("name") == "run_sql":
                return tool_call.get("args", {}).get("query")
    return None


def message_tokens(state):
    prompt = 0
    completion = 0
    found = False
    for message in state["messages"]:
        usage = getattr(message, "usage_metadata", None) or {}
        if not usage:
            continue
        found = True
        prompt += usage.get("input_tokens") or 0
        completion += usage.get("output_tokens") or 0
    if not found:
        return None, None
    return prompt, completion


def ask(request: str, system_text: str | None = None, *, graph_callback=None):
    global active_question
    active_question = request
    model_name = os.environ["MODEL"]
    capture = research.observer.get()
    observation_type = "span" if capture is not None else "generation"
    def observe(**kwargs):
        if capture is not None:
            return capture.observation(langfuse, **kwargs)
        return langfuse.start_as_current_observation(**kwargs)

    with observe(as_type=observation_type, name="creating-answer") as span:
        with observe(
                as_type=observation_type,
                name="llm-response",
                model=model_name
        ) as generation:
            callbackHandler = capture.langfuse_callback() if capture is not None else CallbackHandler()
            callbacks = [callbackHandler]
            if graph_callback is not None:
                callbacks.append(graph_callback)
            messages = [
                SystemMessage(content=system_text or get_relevant_rules(request)),
                HumanMessage(content=request),
            ]
            state = agent.invoke(
                {"messages": messages},
                config={
                    "recursion_limit": 25,
                    "callbacks": callbacks
                }
            )
            answer = state["messages"][-1].content
            query = last_sql(state["messages"])
            prompt_tokens, completion_tokens = message_tokens(state)
            sent, absent = chat_request_parameters(model)
            trace_meta = {
                "rules_top_k": os.environ.get("RULES_TOP_K"),
                "recursion_limit": 25,
                "options_not_sent": ",".join(absent),
                "steps": state.get("llm_calls"),
            }
            if os.environ.get("EVAL2_STAGE"):
                trace_meta["eval2_stage"] = os.environ["EVAL2_STAGE"]
            if capture is None:
                span.update(input=request, output=answer, model=model_name, model_parameters=sent,
                            metadata=trace_meta)
                generation.update(input=request, output=answer + (query or ""), model=model_name,
                                  model_parameters=sent, metadata=trace_meta)
                print(state["messages"][-1])
            else:
                span.update(metadata=trace_meta)
                capture.final_message(state["messages"][-1])
            result = {
                "answer": answer,
                "query": query,
                "steps": state.get("llm_calls"),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            if os.environ.get("EVAL2_STAGE") == "3":
                sql_messages = [
                    message for message in state["messages"]
                    if isinstance(message, ToolMessage) and message.name == "run_sql"
                ]
                last_result = sql_messages[-1] if sql_messages else None
                result.update(
                    sql_executed=any(run_sql_finished(message) for message in sql_messages),
                    sql_result=message_text(last_result) if run_sql_finished(last_result) else None,
                    trace_id=langfuse.get_current_trace_id(),
                    tool_path=[
                        message.name for message in state["messages"] if isinstance(message, ToolMessage)
                    ],
                )
            return result
