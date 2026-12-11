# Прогоны MiniCPM5‑1B на этапе 1

Из корня AiSport на стенде с Ollama, PostgreSQL и `.env`:

```powershell
.venv\Scripts\python.exe eval_2/stage_2/adapters/minicpm5_1b/run.py
```

Модель получает пять вопросов этапа 1, схему и правила из `rules_stage1.txt`. Первое указание просит вернуть один `SELECT` без вызова инструментов. Скрипт отключает рассуждение, проверяет SQL, запускает его под ролью только для чтения и сравнивает строки с эталоном. В локальном журнале сохраняются ответ, исход SQL, причина остановки Ollama и число токенов.

Для повтора через обычный граф:

```powershell
.venv\Scripts\python.exe eval_2/stage_2/adapters/minicpm5_1b/run_graph.py
```

Тег задан в `model.txt`. Оба режима записывают новые журналы в [results](../../results/). Для диагностики создаётся `stage1_minicpm5_1b_direct_*.txt`. Прогон через граф использует общий скрипт с `--unstable`, его настройки трассировки и журналы `stage1_adapted_*.txt`.
