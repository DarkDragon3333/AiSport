# Адаптеры этапа 2

Общий разбор текста — `text_tool_bridge.py`. Семейные папки только подключают мост и настраивают `ChatOllama`. Цикл пяти вопросов общий: `run_adapted_stage1.py`.

| Папка | Список тегов | Что делает |
| --- | --- | --- |
| `text_sql/` | `models_text_tool.txt` | `bind_tools` + разбор JSON/XML/SELECT |
| `deepseek_r1/` | `models_reasoning_retry.txt` | то же + `reasoning=False` |
| `no_tools/` | `models_no_tools.txt` | без `bind_tools` + разбор текста |
| `gigachat3_template/` | оба кванта bartowski GigaChat3 в `models_no_tools.txt` | делегирует в `no_tools` |

Файлы `__init__.py` не нужны: скрипты грузят модули по пути, как `stage1.py`.

Запуск из корня репозитория:

```text
uv run python eval_2/stage_2/adapters/run_adapted_stage1.py
```

Новый лог — `eval_2/stage_2/results/stage1_adapted_YYYYMMDD_HHMMSS.txt`. Продолжение оборванного прогона — тот же файл:

```text
uv run python eval_2/stage_2/adapters/run_adapted_stage1.py --resume eval_2/stage_2/results/stage1_adapted_YYYYMMDD_HHMMSS.txt
```

Сводка второго прогона — `eval_2/stage_2/results/stage_1_1.md`.
