import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama

import service.agent.agent as agent_module

QUESTION = "Сколько в базе автоголов?"
MODELS = ["granite3.3:8b", "phi4-mini:latest"]


def main():
    for name in MODELS:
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
                HumanMessage(content=QUESTION),
            ]
        )
        content = message.content or ""
        print("MODEL", name, "calls", message.tool_calls, flush=True)
        print(content[:1200], flush=True)
        print("---", flush=True)


if __name__ == "__main__":
    main()
