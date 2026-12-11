import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama

import service.agent.agent as agent_module

name = "phi4-mini:latest"
chat = ChatOllama(
    model=name,
    temperature=0,
    num_predict=400,
    num_ctx=4096,
    reasoning=False,
)
bound = chat.bind_tools(agent_module.tools)
message = bound.invoke(
    [
        SystemMessage(content="You are a helpful assistant tasked, which help get data from PostgreSQL. "),
        agent_module.rules,
        HumanMessage(content="Сколько в базе автоголов?"),
    ]
)
content = message.content or ""
print("len", len(content), "done", message.response_metadata.get("done_reason"), "eval", message.response_metadata.get("eval_count"))
print("TAIL", content[-400:])
print("CALLS", message.tool_calls)
