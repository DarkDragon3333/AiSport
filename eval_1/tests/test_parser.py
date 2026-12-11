import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval_1.compare_models_90 import tool_calls_from_text

samples = [
    '[{"type":"function","name":"get_schema_from_db","arguments":{"}}]',
    'план\n```python\n{ "function_name": "get_schema_from_db" }\n```',
    '{"name":"run_sql","arguments":{"query":"SELECT 1"}}',
    "Я начну с вызова функции get_schema_from_db, чтобы убедиться.",
]
for sample in samples:
    print("---")
    print(tool_calls_from_text(sample))
