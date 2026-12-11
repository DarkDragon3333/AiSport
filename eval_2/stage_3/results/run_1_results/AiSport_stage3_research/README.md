# AiSport — исследовательское досье этапа 3

Обновлено по полному журналу и выгрузке Langfuse от 10.12.2026. Формат Markdown выбран для использования в репозитории и редактирования через IDE.

| Документ | Содержание |
| --- | --- |
| [01. Результаты](01_Результаты_этапа_3.md) | 72 конфигурации, 15 вопросов, thinking, кванты, корреляции, ограничения |
| [02. Ошибки](02_Ошибки_и_классификация.md) | взаимоисключающие исходы, 20 типов симптомов, причины и доказательства |
| [03. Аномалии](03_Аномалии_моделей.md) | 15 наблюдений, факты/гипотезы, исправления предыдущих выводов |
| [04. Доработки](04_План_доработок.md) | P0/P1/P2, критерии приёмки и последовательность экспериментов |
| [05. Модели](05_Указатель_моделей.md) | 55 отдельных файлов, режимы, примеры trace_id, гипотезы |

## Данные и воспроизводимость

`data/trace_attempts.csv` — 1091 попытка, `data/llm_calls.csv` — 2970 наблюдений ChatOllama, `data/tool_calls.csv` — 1923 наблюдения TOOL, `data/thinking_trace_pairs.csv` — 255 пар, `data/config_trace_metrics.csv` — 72 агрегата. Метрики строго сопоставлены только когда у родителя один ChatOllama и одно AIMessage с полными счётчиками; это не сырой HTTP. `configurations.csv`, `questions.csv`, `quant_pairs.csv`, `reasoning_pairs.csv`, `correlations.csv`, `rank_*`, `pareto_*` и остальные CSV — исходный анализ журнала, сохранённый без пересчёта по новой методике оценки. `figures/` — графики журнала, не пересчитанные по новым данным Langfuse.

`method/extract_traces.py` — повторяемый аудит Langfuse, `method/analyze_journal.py` — расчёты журнала; `method/build_reports.py` — генератор досье, использует предыдущие агрегаты. Запускать в отдельной директории с pandas/scipy/matplotlib, не в рабочем проекте. Входы не модифицируются. [Экспорт наблюдений](../stage3_first_full.json) хранится в Git LFS. В опубликованной версии замаскирован ключ проекта Langfuse; идентификаторы трасс и данные наблюдений сохранены.

### Входные файлы и SHA-256

| Файл | SHA-256 |
| --- | --- |
| stage3_full_20261210_162224_874383.jsonl | 467a9dabfdbff5faf19ab3d4719bb91c586d5a714c9e3cf3b75e1889efbc250f |
| stage3_first_full.json (без ключа проекта) | 3d7cca48a4a47f6d6220b1a2ece23c19e2cb8f468b77a2d349601edce14fa29d |
| AiSport.zip | 04c33c0faa2d305b56f4dbba260d60a22dce065ddd2316dd5ed4265d6717fffd |

Исходные коды для ключевых выводов: `AiSport/eval_2/stage_3/stage3.py` (профили, status, worker), `AiSport/eval_2/stage_3/adapters/text_tool_bridge.py` (fallback, преобразование AIMessage), `AiSport/service/agent/agent.py` (find_player, last_sql, message_tokens, ask), `AiSport/eval_2/stage_3/trace_export.py` (экспорт), `AiSport/eval_2/stage_3/adapters/deepseek_r1/run.py`.

Ограничения: не проводился новый прогон, не подключались к БД/Ollama, не менялся код. Оценка конечного ответа частичная; автоматические флаги — кандидаты, не доказанные семантические ошибки. Архитектура и обучение — предварительные сведения upstream; точные веса не верифицированы. Ранее опубликованное утверждение о полном совпадении DeepSeek уточнено: совпадают видимые траектории, но ON сохраняет reasoning. Granite M/L перенесён из аномалий в обычный анализ производительности.

### Команды воспроизведения

```bash
python method/analyze_journal.py /path/to/full.jsonl --out /path/to/journal_analysis
python method/extract_traces.py /path/to/full.jsonl /path/to/stage3_first_full.json data
python method/build_reports.py /path/to/full.jsonl /path/to/stage3_first_full.json /path/to/AiSport.zip --journal-analysis /path/to/journal_analysis
```

Генератор отчётов использует также конкретные вручную проверенные примеры из этого прогона; не предназначен для автоматического вывода таких же гипотез на произвольных новых данных. Необработанные рассуждения из отдельного поля не экспортируются, однако исходные итоговые ответы в CSV сохранены (в том числе текст thinking, если он попал в content).
