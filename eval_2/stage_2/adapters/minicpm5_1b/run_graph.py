"""Прогон MiniCPM5‑1B через общий граф этапа 1."""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTERS = HERE.parent
ROOT = ADAPTERS.parents[2]


if __name__ == "__main__":
    subprocess.run(
        [sys.executable, str(ADAPTERS / "run_adapted_stage1.py"),
         "--only-file", str(HERE / "model.txt"), "--unstable"],
        cwd=ROOT,
        env={**os.environ, "EVAL2_GRAPH_LIMIT_S": os.getenv("EVAL2_GRAPH_LIMIT_S", "300"), "PYTHONUTF8": "1"},
        check=True,
    )
