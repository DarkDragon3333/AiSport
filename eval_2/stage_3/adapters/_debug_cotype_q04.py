"""One-shot debug: why Cotype Q04 misses expected table / force inject."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import service.agent.agent as agent_module

bridge_path = Path(__file__).resolve().parent / "text_tool_bridge.py"
spec = importlib.util.spec_from_file_location("text_tool_bridge", bridge_path)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)

rules = (ROOT / "eval_2" / "stage_1" / "rules_stage1.txt").read_text(encoding="utf-8")
question = "Сколько команд в базе?"
agent_module.active_question = question

bad_json = (
    '{"name": "run_sql", "arguments": '
    '{"query": "SELECT COUNT(competition_id) FROM competitions"}}'
)

state = {
    "messages": [
        SystemMessage(content=rules),
        HumanMessage(content=question),
    ],
    "llm_calls": 0,
}

print("last_user_question:", repr(bridge.last_user_question(state)))
print("expected_table_from_state:", bridge.expected_table_from_state(state))
print("from rules alone:", bridge.expected_count_table(rules))
print("parsed bad json:", bridge.tool_calls_from_text(bad_json))
print("usable of bad:", bridge.usable_calls(state, bridge.tool_calls_from_text(bad_json)))

# Simulate install + one llm_call with mocked original
calls = {"n": 0}

def fake_original(st):
    calls["n"] += 1
    return {
        "messages": [AIMessage(content=bad_json)],
        "llm_calls": st.get("llm_calls", 0) + 1,
    }

bridge._original_llm_call = fake_original
bridge.install_bridge = lambda: None  # already set
out = bridge.llm_call(state)
msg = out["messages"][-1]
print("llm_call tool_calls:", getattr(msg, "tool_calls", None))
print("llm_call content:", repr(getattr(msg, "content", None))[:200])
print("fake calls:", calls["n"])
