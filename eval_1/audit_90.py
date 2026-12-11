"""Audit of the 90-question text-to-SQL graph run. All figures come from this script."""

import ast
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import psycopg as pg
from dotenv import load_dotenv

DATA = Path(__file__).resolve().parent / "data"
REPORT = DATA / "model_compare_11_models_90_questions_results.txt"
TRACES = DATA / "langfuse_20261128_11models_90q.jsonl"
OUT = Path(__file__).with_name("audit_90.json")

SEASONS = ("2008/2009", "2009/2010", "2010/2011", "2011/2012")
SEASON_QUESTIONS = {31, 32, 33, 34}


def parse_report(path: Path):
    model = None
    rows = []
    current = None
    mode = None

    def finish():
        nonlocal current, mode
        if current is None:
            return
        current["sql"] = "\n".join(current["sql_lines"]).strip()
        current["result"] = "\n".join(current["result_lines"]).strip()
        del current["sql_lines"]
        del current["result_lines"]
        rows.append(current)
        current = None
        mode = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        header = re.match(r"^===== (.+) =====$", raw)
        if header:
            finish()
            model = header.group(1)
            continue
        started = re.match(r"^(OK|FAIL)\s+(\d+)\s+([\d.]+)s \| (.*)$", raw)
        if started:
            finish()
            current = {
                "model": model,
                "status": started.group(1),
                "index": int(started.group(2)),
                "bench_seconds": float(started.group(3)),
                "question": started.group(4),
                "expected": "",
                "sql_lines": [],
                "result_lines": [],
            }
            mode = None
            continue
        if current is None:
            continue
        if raw.startswith("  эталон:"):
            current["expected"] = raw.split(":", 1)[1].strip()
            mode = None
            continue
        if raw.startswith("  sql:"):
            current["sql_lines"].append(raw.split(":", 1)[1].strip())
            mode = "sql"
            continue
        if raw.startswith("  результат:"):
            current["result_lines"].append(raw.split(":", 1)[1].strip())
            mode = "result"
            continue
        if mode == "sql":
            current["sql_lines"].append(raw.strip())
        elif mode == "result":
            current["result_lines"].append(raw.rstrip())
    finish()
    return rows


def load_latency(path: Path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            grouped[(row["model"], row["input"])].append(row["latency"])
    return grouped


def parsed_result(text: str):
    first = text.splitlines()[0].strip() if text else ""
    if not first.startswith("["):
        return None
    first = re.sub(r"Decimal\('(-?\d+(?:\.\d+)?)'\)", r"\1", first)
    try:
        value = ast.literal_eval(first)
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, list) else None


def first_number(value):
    if not value or len(value) != 1:
        return None
    row = value[0]
    if not isinstance(row, tuple) or len(row) != 1:
        return None
    number = row[0]
    if isinstance(number, bool):
        return None
    if isinstance(number, float) and number == int(number):
        return int(number)
    if not isinstance(number, int):
        return None
    return number


def technical_kind(sql: str, result: str) -> str:
    low = result.lower()
    sql_low = sql.lower()
    if "recursion limit" in low:
        return "pipeline_recursion"
    if "context size" in low or "exceeds the available context" in low:
        return "pipeline_context"
    if "error tokenizing" in low:
        return "pipeline_tokenizing"
    if "нет sql" in low or sql.strip() in {"", "None", "null"}:
        return "pipeline_no_sql"
    if (
        "invalid tool call" in low
        or "unexpected end of json" in low
        or "invalid character" in low
        or "status code:" in low
    ):
        return "pipeline_tool_call"
    if "sql не разобран" in low or "syntax error" in low:
        return "syntax_sql"
    if re.search(r"%s|\{[a-zA-Z_]+\}|</?[a-zA-Z_]+>", sql):
        return "syntax_template"
    if "```" in sql:
        return "syntax_markdown"
    if "missing from-clause" in low:
        return "schema_or_type"
    schema_markers = (
        "does not exist",
        "operator does not exist",
        "invalid input syntax",
        "is ambiguous",
        "must appear in the group by",
        "not implemented",
        "more than one row",
        "unit ",
        "function pg_catalog",
    )
    if any(marker in low for marker in schema_markers):
        return "schema_or_type"
    return "technical_other"


def normalize_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", sql).strip()


def logical_kind(row, own_by_season, own_total) -> str:
    question = row["question"].lower()
    sql = row["sql"]
    sql_one = normalize_sql(sql)
    sql_low = sql_one.lower()
    value = row["parsed"]
    number = first_number(value)
    expected = row["expected"]

    asks_for_own_goals = "автогол" in question and "не считай" not in question
    if asks_for_own_goals:
        if re.search(r"is_own_goal\s*=\s*false", sql_low):
            return "own_goal_inverted"
        if not re.search(r"is_own_goal\s*(=|is)\s*true", sql_low):
            return "own_goal_missing_filter"

    season = next((name for name in SEASONS if name in row["question"]), None)
    asks_all_goals = (
        "автогол" not in question
        and "гол" in question
        and (
            "забито" in question
            or "всего голов в базе" in question
            or "голов в базе" in question
        )
        and "messi" not in question
        and "barcelona" not in question
    )
    if asks_all_goals and re.search(r"is_own_goal\s*=\s*false", sql_low) and number is not None:
        if expected.isdigit():
            target = int(expected)
            if season and number == target - own_by_season.get(season, -999):
                return "own_goal_stripped_from_total"
            if "в базе" in question and number == target - own_total:
                return "own_goal_stripped_from_total"

    if "пенальти" in question and "free kick" in sql_low and "penalty" not in sql_low:
        return "penalty_as_free_kick"
    if "штрафн" in question and "penalty" in sql_low and "free kick" not in sql_low:
        return "free_kick_as_penalty"
    if "с игры" in question and "open play" not in sql_low:
        return "open_play_missing"
    if "головой" in question and not re.search(r"body_part\s*=\s*'head'", sql_low):
        return "body_part_head"
    if "левой ног" in question and "left foot" not in sql_low:
        return "body_part_left"
    if "правой ног" in question and "right foot" not in sql_low:
        return "body_part_right"

    if value is not None and len(value) > 1 and (
        "хет-трик" in question or "каждом сезоне" in question
    ):
        return "group_by_without_outer_count"
    if ("хет-трик" in question or "каждом сезоне" in question) and "group by" in sql_low:
        return "group_by_without_outer_count"

    if value is not None and len(value) > 1:
        return "multi_row_instead_of_count"

    match_question = (
        "сколько матч" in question
        or "в скольких матчах" in question
        or "ничь" in question
    )
    counts_goal_rows = (
        re.search(r"count\s*\(\s*\*\s*\)", sql_low)
        and "from goals" in sql_low
        and "count(distinct" not in sql_low
        and "match_id" not in sql_low.split("where", 1)[-1]
    )
    if match_question and counts_goal_rows:
        return "goals_counted_as_matches"

    if "хет-трик" in question or "в каждом сезоне" in question:
        if "group by" in sql_low and not re.search(
            r"select\s+count\s*\(", sql_low
        ):
            return "group_by_without_outer_count"

    if "проигра" in question and not (
        "home_team_id" in sql_low and "away_team_id" in sql_low
    ):
        return "one_sided_result"
    if "домашн" in question and "away_team_id" in sql_low and "home_team_id" not in sql_low:
        return "home_away_swapped"
    if "выезд" in question and "home_team_id" in sql_low and "away_team_id" not in sql_low:
        return "home_away_swapped"
    if ("побед" in question or "выигра" in question) and "домашн" not in question and "выезд" not in question:
        if not ("home_team_id" in sql_low and "away_team_id" in sql_low):
            return "one_sided_result"

    if "суббот" in question and "extract" in sql_low and not re.search(r"\b6\b", sql_one):
        return "dow_saturday"
    if "воскрес" in question and "extract" in sql_low and not re.search(r"\b0\b", sql_one):
        return "dow_sunday"

    if "тур" in question and "match_week" not in sql_low:
        return "tour_not_match_week"
    if "90" in question and "минут" in question and "minute" in sql_low:
        return "minute_boundary"
    if "чётным днём" in question:
        if "extract" not in sql_low or not re.search(r"\bday\b", sql_low):
            return "even_calendar_day"

    for found in re.findall(r"20\d\d/20\d\d", sql):
        if found not in SEASONS:
            return "hallucinated_season"

    return "logical_other"


def own_goal_counts():
    load_dotenv()
    url = os.environ["DATABASE_AGENT_USER_URL"]
    with pg.connect(url) as conn:
        conn.read_only = True
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT s.season_name,
                       COUNT(*) FILTER (WHERE g.is_own_goal) AS own_goals,
                       COUNT(*) AS all_goals
                FROM goals g
                JOIN matches m ON g.match_id = m.match_id
                JOIN seasons s ON m.season_id = s.season_id
                GROUP BY s.season_name
                ORDER BY s.season_name
                """
            )
            by_season = {
                name: {"own_goals": own, "all_goals": all_goals}
                for name, own, all_goals in cursor.fetchall()
            }
            cursor.execute("SELECT COUNT(*) FROM goals WHERE is_own_goal")
            total_own = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM goals")
            total_goals = cursor.fetchone()[0]
    return by_season, total_own, total_goals


def main():
    rows = parse_report(REPORT)
    latency = load_latency(TRACES)
    by_season, total_own, total_goals = own_goal_counts()
    own_by_season = {name: item["own_goals"] for name, item in by_season.items()}

    missing_latency = 0
    duplicate_latency = 0
    for row in rows:
        samples = latency.get((row["model"], row["question"]), [])
        if not samples:
            missing_latency += 1
            row["latency"] = None
        else:
            if len(samples) > 1:
                duplicate_latency += 1
            row["latency"] = samples[0]
        row["parsed"] = parsed_result(row["result"])
        row["number"] = first_number(row["parsed"])
        if row["status"] == "OK":
            row["failure"] = None
            row["kind"] = None
        elif row["result"].startswith("[") and row["parsed"] is not None:
            row["failure"] = "logical"
            row["kind"] = logical_kind(row, own_by_season, total_own)
        else:
            row["failure"] = "technical"
            row["kind"] = technical_kind(row["sql"], row["result"])

    models = []
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
    for model, items in by_model.items():
        ok = sum(item["status"] == "OK" for item in items)
        technical = sum(item["failure"] == "technical" for item in items)
        logical = sum(item["failure"] == "logical" for item in items)
        samples = [item["latency"] for item in items if item["latency"] is not None]
        models.append({
            "model": model,
            "n": len(items),
            "ok": ok,
            "accuracy_pct": round(100 * ok / len(items), 1),
            "technical": technical,
            "technical_pct": round(100 * technical / len(items), 1),
            "logical": logical,
            "logical_pct": round(100 * logical / len(items), 1),
            "latency_mean": round(statistics.mean(samples), 2) if samples else None,
            "latency_median": round(statistics.median(samples), 2) if samples else None,
            "latency_n": len(samples),
        })
    models.sort(key=lambda item: (-item["ok"], item["latency_mean"] or 999, item["model"]))

    kind_counts = Counter(row["kind"] for row in rows if row["kind"])
    tech_group = Counter()
    for row in rows:
        if row["failure"] != "technical":
            continue
        kind = row["kind"]
        if kind.startswith("pipeline"):
            tech_group["pipeline"] += 1
        elif kind.startswith("syntax"):
            tech_group["syntax"] += 1
        elif kind == "schema_or_type":
            tech_group["schema"] += 1
        else:
            tech_group["other"] += 1

    logical_counts = Counter(
        row["kind"] for row in rows if row["failure"] == "logical"
    )
    other_logical = [
        {
            "model": row["model"],
            "index": row["index"],
            "question": row["question"],
            "expected": row["expected"],
            "number": row["number"],
            "sql": normalize_sql(row["sql"])[:240],
            "result": row["result"].splitlines()[0][:160],
        }
        for row in rows
        if row["kind"] == "logical_other"
    ]
    other_questions = Counter(item["question"] for item in other_logical)

    tech_other = [
        {
            "model": row["model"],
            "index": row["index"],
            "question": row["question"],
            "result": row["result"][:240],
            "sql": normalize_sql(row["sql"])[:180],
        }
        for row in rows
        if row["kind"] == "technical_other"
    ]

    question_fail = []
    by_question = defaultdict(list)
    for row in rows:
        by_question[row["index"]].append(row)
    for index, items in sorted(by_question.items()):
        fails = [item for item in items if item["status"] == "FAIL"]
        kinds = Counter(item["kind"] for item in fails)
        numbers = Counter(
            item["number"] for item in fails if item["number"] is not None
        )
        question_fail.append({
            "index": index,
            "question": items[0]["question"],
            "expected": items[0]["expected"],
            "fail": len(fails),
            "ok": sum(item["status"] == "OK" for item in items),
            "top_kinds": kinds.most_common(3),
            "top_numbers": numbers.most_common(4),
        })
    hardest = sorted(question_fail, key=lambda item: (-item["fail"], item["index"]))[:10]

    season_audit = []
    for index in (8, 31, 32, 33, 34):
        items = by_question[index]
        expected = int(items[0]["expected"])
        season = next((name for name in SEASONS if name in items[0]["question"]), None)
        own = own_by_season[season] if season else total_own
        stripped = expected - own
        false_fails = []
        for item in items:
            if item["status"] != "FAIL":
                continue
            if item["number"] == stripped and re.search(
                r"is_own_goal\s*=\s*false", item["sql"], flags=re.IGNORECASE
            ):
                false_fails.append(item["model"])
        season_audit.append({
            "index": index,
            "question": items[0]["question"],
            "expected": expected,
            "own_goals_in_scope": own,
            "without_own_goals": stripped,
            "false_fail_models": false_fails,
            "false_fail_count": len(false_fails),
            "fail_count": sum(item["status"] == "FAIL" for item in items),
        })

    fails = [row for row in rows if row["status"] == "FAIL"]
    pareto_source = Counter(row["kind"] for row in fails)
    pareto = []
    running = 0
    for kind, count in pareto_source.most_common():
        running += count
        pareto.append({
            "kind": kind,
            "count": count,
            "share_pct": round(100 * count / len(fails), 1),
            "cumulative_pct": round(100 * running / len(fails), 1),
        })

    per_model_kinds = {
        model: Counter(item["kind"] for item in items if item["kind"])
        for model, items in by_model.items()
    }

    payload = {
        "rows": len(rows),
        "models_in_report": sorted(by_model),
        "missing_latency": missing_latency,
        "duplicate_latency": duplicate_latency,
        "db": {
            "own_goals_total": total_own,
            "goals_total": total_goals,
            "by_season": by_season,
        },
        "models": models,
        "kind_counts": kind_counts,
        "tech_group": tech_group,
        "logical_counts": logical_counts,
        "logical_fail_total": sum(logical_counts.values()),
        "technical_fail_total": sum(tech_group.values()),
        "pareto": pareto,
        "hardest": hardest,
        "season_audit": season_audit,
        "false_fail_total": sum(item["false_fail_count"] for item in season_audit),
        "other_logical_questions": other_questions.most_common(25),
        "other_logical_examples": other_logical[:40],
        "technical_other": tech_other[:30],
        "per_model_kinds": {
            model: counts.most_common()
            for model, counts in per_model_kinds.items()
        },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"rows {len(rows)} models {len(by_model)} missing_latency {missing_latency}")
    print("db own", total_own, "goals", total_goals, by_season)
    print("--- models ---")
    for item in models:
        print(
            f"{item['model']}: {item['ok']}/90 {item['accuracy_pct']}% "
            f"tech {item['technical']} ({item['technical_pct']}%) "
            f"logic {item['logical']} ({item['logical_pct']}%) "
            f"mean {item['latency_mean']}s median {item['latency_median']}s n={item['latency_n']}"
        )
    print("--- tech groups", dict(tech_group))
    print("--- kinds", kind_counts.most_common())
    print("--- logical", logical_counts.most_common())
    print("--- season audit")
    for item in season_audit:
        print(item["index"], item["expected"], "stripped", item["without_own_goals"], "false", item["false_fail_count"], "/", item["fail_count"])
    print("--- hardest")
    for item in hardest:
        print(item["index"], item["fail"], item["expected"], item["question"][:80], item["top_kinds"])
    print("--- other logical questions")
    for question, count in other_questions.most_common(15):
        print(count, question[:110])
    print("--- top3 gaps")
    leaders = ["qwen3.5:4b", "ministral-3:8b", "gemma4:e4b"]
    leader_rows = {name: {item["index"]: item["status"] for item in by_model[name]} for name in leaders}
    for left, right in (("qwen3.5:4b", "gemma4:e4b"), ("qwen3.5:4b", "ministral-3:8b")):
        only_left = []
        only_right = []
        for index, status in leader_rows[left].items():
            other = leader_rows[right][index]
            if status == "OK" and other != "OK":
                only_left.append(index)
            if status != "OK" and other == "OK":
                only_right.append(index)
        print(left, "only", only_left)
        print(right, "only", only_right)
    for index in (21, 26, 30, 62, 67, 84, 88, 89):
        print(f"## Q{index}")
        for item in by_question[index]:
            if item["status"] != "FAIL":
                continue
            print(
                item["model"],
                item["kind"],
                "num",
                item["number"],
                "exp",
                item["expected"],
            )
            print(" ", normalize_sql(item["sql"])[:300])
    print("--- technical other", len(tech_other))
    for item in tech_other[:12]:
        print(item["model"], item["result"][:140])


if __name__ == "__main__":
    main()
