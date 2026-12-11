import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval_1 import compare_models_30 as bench
from eval_1.compare_models_90 import ask_through_graph

MODELS = [
    "granite3.3:8b",
]
QUESTION = "Сколько в базе автоголов?"


def main():
    for model in MODELS:
        print(f"START {model}", flush=True)
        try:
            result = ask_through_graph(model, QUESTION)
            answer = str(result.get("answer", "")).replace("\n", " ")[:220]
            print(f"DONE {model} sql={result.get('query')!r} answer={answer!r}", flush=True)
        except Exception as error:
            print(f"FAIL {model} {type(error).__name__}: {error}", flush=True)
        bench.unload(model)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
