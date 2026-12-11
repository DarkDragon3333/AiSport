"""Reproducibility metadata for the stage 3 runner."""

import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version

from eval_2.stage_1 import stage1
from eval_2.stage_3.telemetry import utc_now


DATA_TABLES = {
    "competitions": "competition_id", "seasons": "season_id", "teams": "team_id",
    "players": "player_id", "matches": "match_id", "goals": "goal_id",
}


def sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def optional_api(path):
    try:
        response = stage1.requests.get(f"{stage1.HOST.rstrip('/')}/api/{path}", timeout=3)
        response.raise_for_status()
        return response.json()
    except (stage1.requests.RequestException, ValueError):
        return {}


def command(*args, cwd=None):
    try:
        return subprocess.check_output(args, cwd=cwd, text=True, encoding="utf-8", errors="replace",
                                       stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def model_metadata(tag, show, installed, profile, modes, reasoning):
    details = show.get("details") or {}
    info = show.get("model_info") or {}
    architecture = info.get("general.architecture")
    template = show.get("template")
    return dict(
        tag=tag, digest=installed.get("digest"), architecture=architecture,
        parameters=info.get("general.parameter_count"),
        active_parameters=info.get("general.active_parameter_count"),
        quantization=details.get("quantization_level"), capabilities=show["capabilities"],
        reported_size_bytes=installed.get("size"), size_source="ollama:/api/tags" if "size" in installed else None,
        max_context=info.get(f"{architecture}.context_length"),
        template=template, template_sha256=hashlib.sha256(template.encode()).hexdigest() if template else None,
        requested_generation={mode: dict(
            temperature=profile["temperature"], num_ctx=profile["num_ctx"], num_predict=profile["num_predict"],
            reasoning=reasoning[mode],
        ) for mode in modes},
        sent_generation_source="telemetry:ollama_start.parameters",
    )


def db_snapshot(db):
    tables = {}
    for table, key in DATA_TABLES.items():
        digest = hashlib.sha256()
        count = 0
        # Identifiers come from the fixed table list above, not model output.
        for (row,) in db.execute(f"SELECT row_to_json(t)::text FROM {table} t ORDER BY {key}"):
            count += 1
            digest.update(row.encode("utf-8") + b"\n")
        tables[table] = dict(rows=count, sha256=digest.hexdigest())
    return dict(tables=tables, sha256=sha256(tables), method="row_to_json ordered by primary key")


def run_metadata(root, here, selected, expected, data, model_specs, prompts):
    code_files = [root / "service/agent/agent.py", root / "service/sql_guard.py",
                  root / "service/agent/research.py", root / "db/schema.sql",
                  root / "eval_2/stage_1/stage1.py"]
    code_files += sorted(here.glob("*.py")) + sorted((here / "adapters").rglob("*.py"))
    hashes = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in code_files}
    dependencies = {}
    for package in ("ollama", "langchain", "langchain-core", "langchain-ollama", "langgraph", "langfuse"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    status = command("git", "status", "--porcelain", "--untracked-files=normal", cwd=root)
    ram = stage1.ram_snapshot()
    return dict(
        created_at=utc_now(), git_commit=command("git", "rev-parse", "HEAD", cwd=root),
        git_dirty=bool(status) if status is not None else None,
        hashes=dict(source_files=hashes, prompts=prompts, questions=sha256(selected), gold=sha256(expected)),
        dataset=data, gold_rows=expected, models=model_specs,
        versions=dict(python=platform.python_version(), ollama_server=optional_api("version").get("version"),
                      packages=dependencies),
        hardware=dict(os=platform.platform(), cpu=platform.processor() or None, logical_cpu=os.cpu_count(),
                      ram_bytes=ram[2] if ram else None,
                      gpu_inventory=command("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                            "--format=csv,noheader")),
    )
