"""Выгрузка наблюдений Langfuse по идентификаторам вопросов нового прогона."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from langfuse import get_client


def export_traces(journal):
    load_dotenv()
    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines() if line]
    if not events or events[0].get("format") != 2:
        raise SystemExit("Выгрузка поддерживает журналы нового прогона этапа 3.")
    questions = [e for e in events if e.get("event") == "question"]
    if not questions:
        raise SystemExit("В журнале нет вопросов и идентификаторов трасс.")
    requests = [(q,a) for q in questions for a in q["attempts"]]
    client = get_client()

    def collect(item):
        question,attempt = item
        trace_id = attempt["trace_id"]
        error = None
        observations = []
        for retry in range(4):
            try:
                observations = [
                    obs.model_dump(mode="json")
                    for page in client.iter_observation_pages(
                        trace_id=trace_id, fields="core,basic,io,model,metrics,metadata",
                    )
                    for obs in page.data
                ]
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break
            names = {obs.get("name") for obs in observations}
            if "LangGraph" in names and ("tool_node" in names or not attempt.get("graph_verified")):
                break
            if retry < 3:
                time.sleep(5)
        names = {obs.get("name") for obs in observations}
        root = next((obs for obs in observations if obs.get("name")=="stage3-question"), {})
        output = root.get("output") or {}
        if isinstance(output,str):
            try:
                output = json.loads(output)
            except ValueError:
                output = {}
        if not isinstance(output,dict):
            output = {}
        verified = (
            {"LangGraph","llm_call","tool_node"} <= names
            and bool(output.get("graph_verified"))
            and bool(output.get("graph_returned"))
        )
        return {
            "tag":question["tag"],"mode":question["mode"],"index":question["index"],
            "trace_id":trace_id,"status":attempt["status"],
            "graph_started":bool({"LangGraph", "stage3-graph-start"} & names),
            "graph_returned":bool(output.get("graph_returned")),
            "graph_verified":verified,
            "observations":observations,
            **({"error":error} if error else {}),
        }

    rows = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows.extend(executor.map(collect,requests))
    destination = journal.with_name(journal.stem+"_langfuse.json")
    destination.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    by_trace = {row["trace_id"]:row for row in rows}
    final_rows = [by_trace[q["attempts"][-1]["trace_id"]] for q in questions]
    count = sum(row["graph_verified"] for row in final_rows)
    print(f"Langfuse: {count}/{len(questions)} подтверждённых маршрутов. {destination}",flush=True)
    if count != len(questions):
        raise SystemExit("Часть маршрутов не подтверждена по выгрузке Langfuse.")

