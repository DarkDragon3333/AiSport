"""Этап 1. Пять лёгких вопросов через граф service.agent.agent.

Модель и параметры подставляются в тот же граф. Один ход графа дольше трёх минут —
модель пропускается, запускается следующая.
Пока модель запущена, раз в две секунды снимается нагрузка процессора, оперативной
памяти и видеокарты. Среднее значение по замерам и пик пишутся в лог и печатаются после прогона.
Запуск из корня репозитория: uv run python eval_2/stage_1/stage1.py
"""

import ctypes
import json
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import psycopg as pg
import requests
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

HERE = Path(__file__).resolve().parent
RULES_PATH = HERE / "rules_stage1.txt"
MODELS_PATH = HERE / "models_stage1.txt"
RESULTS = HERE / "results"
GRAPH_LIMIT_S = int(os.environ.get("EVAL2_GRAPH_LIMIT_S", "180"))
LOAD_LIMIT_S = 600
SAMPLE_S = 2.0
HOST = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _FileTime(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


def _filetime_int(value):
    return (value.dwHighDateTime << 32) | value.dwLowDateTime


def cpu_times():
    if sys.platform != "win32":
        return None
    idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
    ok = ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    )
    if not ok:
        return None
    return _filetime_int(idle), _filetime_int(kernel), _filetime_int(user)


def cpu_percent(previous, current):
    idle_delta = current[0] - previous[0]
    total_delta = (current[1] - previous[1]) + (current[2] - previous[2])
    if total_delta <= 0:
        return None
    percent = 100.0 * (total_delta - idle_delta) / total_delta
    if percent < 0:
        return None
    return min(percent, 100.0)


def ram_snapshot():
    if sys.platform != "win32":
        return None
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    used = status.ullTotalPhys - status.ullAvailPhys
    return status.dwMemoryLoad, used, status.ullTotalPhys


def gpu_snapshot():
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or f"код {proc.returncode}"
        return None, detail
    rows = proc.stdout.strip().splitlines()
    if not rows:
        return None, "пустой ответ nvidia-smi"
    parts = [part.strip() for part in rows[0].split(",")]
    if len(parts) < 3:
        return None, rows[0]

    def number(text):
        try:
            return float(text)
        except ValueError:
            return None

    return (number(parts[0]), number(parts[1]), number(parts[2])), None


class LoadSampler:
    def __init__(self, model_name=None):
        self.model_name = model_name
        self.cpu = []
        self.ram_pct = []
        self.ram_used = []
        self.ram_total = None
        self.gpu_pct = []
        self.vram_used = []
        self.vram_total = None
        self.gpu_error = None
        # Last successful /api/ps snapshot while the model was resident.
        # Needed when --unstable unloads before parent calls load_line.
        self.ollama_load = None
        self._previous_cpu = cpu_times()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=8)
        self._take()

    def _loop(self):
        while not self._stop.wait(SAMPLE_S):
            self._take()

    def _take(self):
        with self._lock:
            current = cpu_times()
            if self._previous_cpu and current:
                percent = cpu_percent(self._previous_cpu, current)
                if percent is not None:
                    self.cpu.append(percent)
            if current:
                self._previous_cpu = current
            ram = ram_snapshot()
            if ram:
                self.ram_pct.append(ram[0])
                self.ram_used.append(ram[1])
                self.ram_total = ram[2]
            gpu, error = gpu_snapshot()
            if error and self.gpu_error is None:
                self.gpu_error = error
            if gpu:
                util, used, total = gpu
                if util is not None:
                    self.gpu_pct.append(util)
                if used is not None:
                    self.vram_used.append(used)
                if total is not None:
                    self.vram_total = total
        # Outside the lock: /api/ps can take up to a few seconds.
        if not self.model_name:
            return
        try:
            text, _error = _ollama_stats_from_api(self.model_name)
        except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError):
            return
        if text:
            with self._lock:
                self.ollama_load = text


def _level(values, kind):
    if not values:
        return None
    if kind == "peak":
        return round(max(values))
    return round(statistics.median(values))


def _cell(value, suffix=""):
    if value is None:
        return "нет"
    return f"{value}{suffix}"


def _size_label(nbytes):
    value = float(nbytes)
    for unit, step in (("ГБ", 1e9), ("МБ", 1e6), ("КБ", 1e3)):
        if value >= step:
            return f"{value / step:.1f} {unit}"
    return f"{int(value)} Б"


def _match_ollama_name(loaded_name, wanted):
    if not loaded_name or not wanted:
        return False
    if loaded_name == wanted:
        return True
    return loaded_name.endswith("/" + wanted) or wanted.endswith("/" + loaded_name)


def _ollama_stats_from_api(model_name):
    response = requests.get(f"{HOST}/api/ps", timeout=5)
    response.raise_for_status()
    models = response.json().get("models") or []
    for item in models:
        tag = item.get("model") or item.get("name") or ""
        if not _match_ollama_name(tag, model_name):
            continue
        size = item.get("size")
        size_vram = item.get("size_vram")
        if not size:
            return None, "ollama: нет размера"
        gpu = 0
        if size_vram is not None and size:
            gpu = min(100, max(0, round(100.0 * float(size_vram) / float(size))))
        cpu = 100 - gpu
        return (f"ollama вес {_size_label(size)} | слои CPU/GPU {cpu}%/{gpu}%"), None
    if not models:
        return None, "ollama: пусто"
    return None, "ollama: модель не в памяти"


def _ollama_stats_from_docker(model_name):
    proc = subprocess.run(
        ["docker", "exec", "aisport-ollama-1", "ollama", "ps"],
        capture_output=True,
        text=True,
        timeout=8,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or f"код {proc.returncode}"
        return None, f"ollama: docker ({detail})"
    for line in proc.stdout.splitlines()[1:]:
        text = line.strip()
        if not text:
            continue
        parts = text.split()
        if len(parts) < 5:
            continue
        tag = parts[0]
        if not _match_ollama_name(tag, model_name):
            continue
        match = re.search(r"(\d+(?:\.\d+)?)\s*([KMGT]?B)\s+(\d+)%/(\d+)%\s*CPU/GPU", text, re.I)
        if not match:
            return None, "ollama: нет PROCESSOR"
        size_text = f"{match.group(1)} {match.group(2).upper()}".replace("GB", "ГБ").replace(
            "MB", "МБ"
        ).replace("KB", "КБ")
        return (
            f"ollama вес {size_text} | слои CPU/GPU {match.group(3)}%/{match.group(4)}%",
            None,
        )
    return None, "ollama: модель не в памяти"


def ollama_load_fragment(model_name):
    """Вес и доля слоёв CPU/GPU загруженной модели. Не роняет прогон."""
    if not model_name:
        return "ollama: нет тега"
    try:
        text, error = _ollama_stats_from_api(model_name)
        if text:
            return text
        api_error = error
    except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError) as error:
        api_error = f"ollama: нет связи ({error})"
    try:
        text, error = _ollama_stats_from_docker(model_name)
        if text:
            return text
        return error or api_error
    except (OSError, subprocess.TimeoutExpired) as error:
        return api_error if api_error.startswith("ollama:") else f"ollama: нет связи ({error})"


def load_line(sampler, model_name=None):
    cpu_med = _level(sampler.cpu, "median")
    cpu_peak = _level(sampler.cpu, "peak")
    ram_peak = _level(sampler.ram_pct, "peak")
    gpu_med = _level(sampler.gpu_pct, "median")
    gpu_peak = _level(sampler.gpu_pct, "peak")
    parts = []
    if cpu_med is None:
        parts.append("проц: нет замера")
    else:
        parts.append(f"проц среднее {cpu_med}% пик {cpu_peak}%")
    if ram_peak is None or not sampler.ram_used or sampler.ram_total is None:
        parts.append("озу: нет замера")
    else:
        used = max(sampler.ram_used) / (1024 ** 3)
        total = sampler.ram_total / (1024 ** 3)
        parts.append(f"озу пик {ram_peak}% ({used:.1f}/{total:.1f} ГиБ)")
    if gpu_med is None:
        reason = sampler.gpu_error or "нет точек"
        parts.append(f"видеокарта: нет замера ({reason})")
    else:
        parts.append(f"видеокарта среднее {gpu_med}% пик {gpu_peak}%")
    if sampler.vram_used and sampler.vram_total is not None:
        parts.append(
            f"видеопамять пик {round(max(sampler.vram_used))}/{round(sampler.vram_total)} МиБ"
        )
    else:
        parts.append("видеопамять: нет замера")
    cached = getattr(sampler, "ollama_load", None)
    ollama_text = ollama_load_fragment(model_name)
    # Prefer live resident stats; if already unloaded (--unstable), keep
    # the last good snapshot taken during the model run.
    if cached and ("вес" in cached) and (
        not ollama_text or "вес" not in ollama_text
    ):
        ollama_text = cached
    elif ollama_text and "вес" in ollama_text:
        sampler.ollama_load = ollama_text
    else:
        sampler.ollama_load = ollama_text
    parts.append(ollama_text)
    return "нагрузка: " + " | ".join(parts)


def load_row(name, sampler):
    vram = "нет"
    if sampler.vram_used and sampler.vram_total is not None:
        vram = f"{round(max(sampler.vram_used))}/{round(sampler.vram_total)} МиБ"
    ollama_text = getattr(sampler, "ollama_load", None) or ollama_load_fragment(name)
    return (
        f"{name} | проц {_cell(_level(sampler.cpu, 'median'), '%')} / "
        f"пик {_cell(_level(sampler.cpu, 'peak'), '%')} | "
        f"озу пик {_cell(_level(sampler.ram_pct, 'peak'), '%')} | "
        f"видеокарта {_cell(_level(sampler.gpu_pct, 'median'), '%')} / "
        f"пик {_cell(_level(sampler.gpu_pct, 'peak'), '%')} | "
        f"видеопамять пик {vram} | {ollama_text}"
    )

QUESTIONS = [
    ("Сколько матчей в базе?", "SELECT COUNT(*) FROM matches"),
    ("Сколько сезонов в базе?", "SELECT COUNT(*) FROM seasons"),
    ("Сколько игроков в базе?", "SELECT COUNT(*) FROM players"),
    ("Сколько команд в базе?", "SELECT COUNT(*) FROM teams"),
    ("Сколько соревнований в базе?", "SELECT COUNT(*) FROM competitions"),
]


def models():
    names = []
    for line in MODELS_PATH.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if "#" in text:
            text = text.split("#", 1)[0].strip()
        if not text:
            continue
        names.append(text)
    return names


def system_text():
    return RULES_PATH.read_text(encoding="utf-8").strip()


def plain_text(value):
    """Содержимое ответа модели в одну строку текста."""
    if value is None:
        return ""
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        value = "\n".join(parts)
    text = str(value)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    # DeepSeek-R1 и родственные модели оборачивают число в LaTeX \boxed{…}.
    text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def log_answer_line(answer, has_sql=False):
    text = plain_text(answer)
    if text:
        return f"  ответ: {text}"
    if has_sql:
        return "  ответ: пусто (SQL выполнен, текста ответа нет)"
    return "  ответ: пусто"


def execute(sql):
    from service.sql_guard import validate_sql

    with pg.connect(os.environ["DATABASE_AGENT_USER_URL"]) as conn:
        conn.read_only = True
        with conn.cursor() as cursor:
            cursor.execute(validate_sql(sql))
            return cursor.fetchall()


def same_rows(model_sql, gold_sql):
    if not model_sql:
        return False
    try:
        return execute(model_sql) == execute(gold_sql)
    except Exception:
        return False


def unload(name):
    try:
        requests.post(
            f"{HOST}/api/generate",
            json={"model": name, "keep_alive": 0},
            timeout=60,
        )
    except requests.RequestException as error:
        print(json.dumps({"event": "unload_error", "error": str(error)}, ensure_ascii=False), flush=True)


def use_model(name):
    import service.agent.agent as agent_module

    os.environ["MODEL"] = name
    os.environ["EVAL2_STAGE"] = "1"
    fresh = ChatOllama(model=name, temperature=0, num_ctx=4096)
    agent_module.model = fresh
    agent_module.model_with_tools = fresh.bind_tools(agent_module.tools)
    return agent_module


def run_model(name):
    agent_module = use_model(name)
    rules = system_text()
    for index, (question, gold_sql) in enumerate(QUESTIONS, start=1):
        print(json.dumps({"event": "graph_start", "index": index}, ensure_ascii=False), flush=True)
        started = time.perf_counter()
        try:
            result = agent_module.ask(question, system_text=rules)
        except Exception as error:
            print(json.dumps({
                "event": "question",
                "index": index,
                "question": question,
                "error": str(error),
                "seconds": round(time.perf_counter() - started, 1),
            }, ensure_ascii=False), flush=True)
            continue
        query = result.get("query")
        print(json.dumps({
            "event": "question",
            "index": index,
            "question": question,
            "answer": plain_text(result.get("answer")),
            "sql": query,
            "match": same_rows(query, gold_sql),
            "steps": result.get("steps"),
            "prompt_tokens": result.get("prompt_tokens"),
            "completion_tokens": result.get("completion_tokens"),
            "seconds": round(time.perf_counter() - started, 1),
        }, ensure_ascii=False), flush=True)


def kill(proc):
    proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def parent():
    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS / f"stage1_{stamp}.txt"
    names = models()
    lines = [
        f"Файл: {out.name}",
        "Этап 1. Пять вопросов, один список правил, T=0, num_ctx=4096.",
        "Ход графа дольше 180 с — модель пропускается.",
        "Нагрузка: проц, озу, видеокарта и видеопамять. Замер раз в 2 с, пока модель запущена, до выгрузки. В долю верных ответов не входит.",
        f"Модели: {', '.join(names)}",
        "",
    ]
    measured = []
    for name in names:
        lines.append(f"===== {name} =====")
        sampler = LoadSampler(model_name=name)
        sampler.start()
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--model", name],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        skipped = False
        started_at = time.time()
        deadline = None
        seen = set()
        lines_queue = queue.Queue()

        def read_stdout():
            for line in proc.stdout:
                lines_queue.put(line)
            lines_queue.put(None)

        threading.Thread(target=read_stdout, daemon=True).start()
        try:
            while True:
                try:
                    line = lines_queue.get(timeout=0.2)
                except queue.Empty:
                    now = time.time()
                    if deadline is not None and now > deadline:
                        skipped = True
                        kill(proc)
                        break
                    if deadline is None and now > started_at + LOAD_LIMIT_S:
                        skipped = True
                        kill(proc)
                        break
                    if proc.poll() is not None and lines_queue.empty():
                        break
                    continue
                if line is None:
                    break
                text = line.strip()
                if not text.startswith("{"):
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if event.get("event") == "graph_start":
                    deadline = time.time() + GRAPH_LIMIT_S
                    continue
                if event.get("event") != "question":
                    continue
                deadline = None
                started_at = time.time()
                seen.add(event["index"])
                mark = "OK" if event.get("match") else "FAIL"
                if event.get("error"):
                    mark = "ERROR"
                lines.append(
                    f"{mark} {event['index']:02d} {event.get('seconds', 0):6}s "
                    f"шаги={event.get('steps')} "
                    f"токены={event.get('prompt_tokens')}+{event.get('completion_tokens')} "
                    f"| {event.get('question', '')}"
                )
                if event.get("error"):
                    lines.append(f"  ошибка: {plain_text(event['error'])}")
                else:
                    lines.append(
                        log_answer_line(event.get("answer"), has_sql=bool(event.get("sql")))
                    )
                    lines.append(f"  sql: {event.get('sql')}")
            if skipped:
                lines.append("ПРОПУСК: ход графа дольше 180 с. Дальше эта модель не идёт.")
                for index, (question, _) in enumerate(QUESTIONS, start=1):
                    if index not in seen:
                        lines.append(f"SKIP {index:02d} | {question}")
            elif proc.returncode not in (0, None):
                lines.append(f"ПРОЦЕСС завершился с кодом {proc.returncode}")
        finally:
            sampler.stop()
        lines.append(load_line(sampler, name))
        measured.append((name, sampler))
        unload(name)
        lines.append("")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines.append("===== НАГРУЗКА =====")
    lines.append(
        "Замер раз в 2 с, пока модель запущена, до выгрузки. Среднее и пик по этим точкам. В долю верных ответов не входит."
    )
    for name, sampler in measured:
        lines.append(load_row(name, sampler))
    lines.append("")
    lines.append("===== КОНЕЦ =====")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Итог: {out}")
    print("Нагрузка:")
    for name, sampler in measured:
        print(load_row(name, sampler))


if __name__ == "__main__":
    if "--model" in sys.argv:
        run_model(sys.argv[sys.argv.index("--model") + 1])
    else:
        parent()
