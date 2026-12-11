import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import os

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

import service.agent.agent as agent_module
from eval_1.compare_models_90 import tool_calls_from_text

name = "phi4-mini:latest"
os.environ["MODEL"] = name
chat = ChatOllama(
    model=name,
    temperature=0,
    num_predict=400,
    num_ctx=4096,
    reasoning=False,
)
agent_module.model = chat
agent_module.model_with_tools = chat.bind_tools(agent_module.tools)
state = agent_module.agent.invoke(
    {"messages": [HumanMessage(content="Сколько в базе автоголов?")]},
    config={"recursion_limit": 15},
)
print("messages", len(state["messages"]))
for index, message in enumerate(state["messages"]):
    content = getattr(message, "content", "")
    text = content if isinstance(content, str) else repr(content)
    print("=" * 20, index, type(message).__name__)
    print("tool_calls", getattr(message, "tool_calls", None))
    print("invalid", getattr(message, "invalid_tool_calls", None))
    print("parsed", tool_calls_from_text(content))
    print("len", len(text))
    print(text[:1500])
