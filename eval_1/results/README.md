# Решающие прогоны

Указатель файлов, которые входят в репозиторий. Промежуточные повторы в него не входят: они остаются только на машине, где гонялся агент.

Счёт ниже скрипт ставит, если эталон входит в текст ответа целиком.

## Отсев

На отсев вышли 11 моделей. Набор — 90 вопросов.

| Модель | Страница на Ollama |
| --- | --- |
| `qwen3.5:4b` | <https://ollama.com/library/qwen3.5:4b> |
| `ministral-3:8b` | <https://ollama.com/library/ministral-3:8b> |
| `gemma4:e4b` | <https://ollama.com/library/gemma4:e4b> |
| `granite4.2:8b-q3_K_L` | <https://ollama.com/library/granite4.2:8b-q3_K_L> |
| `granite4.2:8b-q3_K_M` | <https://ollama.com/library/granite4.2:8b-q3_K_M> |
| `bonsai-2:9b` | <https://ollama.com/library/bonsai-2:9b> |
| `qwen2.5-coder:7b-instruct-q3_K_M` | <https://ollama.com/library/qwen2.5-coder:7b-instruct-q3_K_M> |
| `qwen2.5-coder:7b` | <https://ollama.com/library/qwen2.5-coder:7b> |
| `granite4:tiny-h` | <https://ollama.com/library/granite4:tiny-h> |
| `phi4-mini:latest` | <https://ollama.com/library/phi4-mini:latest> |
| `granite3.3:8b` | <https://ollama.com/library/granite3.3:8b> |

К тегам, которые уже стояли в сравнении, на отсев добавлены два более крупных кванта тех же моделей. [`qwen2.5-coder:7b`](https://ollama.com/library/qwen2.5-coder:7b) — 4,7 ГБ, рядом с [`qwen2.5-coder:7b-instruct-q3_K_M`](https://ollama.com/library/qwen2.5-coder:7b-instruct-q3_K_M) на 3,8 ГБ. [`granite4.2:8b-q3_K_L`](https://ollama.com/library/granite4.2:8b-q3_K_L) — 4,7 ГБ, рядом с [`granite4.2:8b-q3_K_M`](https://ollama.com/library/granite4.2:8b-q3_K_M) на 4,3 ГБ.

Лидеры скрипта — `qwen3.5:4b` и `ministral-3:8b`, по 68 из 90. `gemma4:e4b` — 65 из 90. Фраза в разборе, что Gemma выбрана сразу после этого прогона, относится к отсеву. Моделью прототипа она названа в следующей главе, на парном прогоне: Gemma 89 из 90, Qwen 86 из 90.

`sqlcoder:7b` снят до этого прогона и в одиннадцати моделях его нет.

Из дальнейшего сравнения после этого прогона исключены четыре модели. На том же промпте, где лидеры набрали 65–68 из 90, они не доводят ход до нужного SQL. Причина в том, как они обучены отвечать, а не в пропусках схемы. Подробно это раздел «Кто идёт дальше» в [model_compare_90_analysis.md](<scripts_processed results/model_compare_90_analysis.md>). Примеры поломок: [model_compare_90_excluded_examples.md](<scripts_processed results/model_compare_90_excluded_examples.md>).

`granite3.3:8b`, 17 из 90. Рассказывает запрос словами: обрывки фразы, неразобранный SQL, шаблоны `{barcelona_id}` вместо вызова `run_sql`.

`phi4-mini:latest`, 36 из 90. Останавливается на плане по-русски и не вызывает инструмент.

`granite4.2:8b-q3_K_L`, 62 из 90. Инструмент вызывает, но застревает в повторных запросах схемы и упирается в 15 шагов.

`granite4.2:8b-q3_K_M`, 57 из 90. Тот же обрыв цикла. Когда SQL всё же выполняется, автогол читает наоборот: `is_own_goal = false` на вопрос про автоголы, 468 вместо 14.

В том же разделе эти четыре заменяются на `phi4-mini:3.8b-q8_0` и `granite4.2:3b-q8_0`. До `run_sql` на этом прогоне доходят семь моделей: `qwen3.5:4b`, `ministral-3:8b`, `gemma4:e4b`, `bonsai-2:9b`, оба кванта `qwen2.5-coder:7b` и `granite4:tiny-h`. Их ошибки — смысл запроса, их можно проверять новыми правилами.

`granite4:tiny-h` до `run_sql` доходит, но на этих 90 у неё 47 из 90. Это ниже coder, bonsai и Granite 4.2, поэтому дальше её нет в списке оставшихся. Заметки об исключении не было: [granite4_tiny-h.md](granite4_tiny-h.md).

`bonsai-2:9b` на том же прогоне 52 из 90. На 20 вопросах с RAG по смыслу ответа 16 из 20 против 20 из 20 у Gemma. Исключена из-за низкой результативности. Разбор промахов: [rules_rag_4_runs_30_11.md](rules_rag_4_runs_30_11.md).

Дальше повышенные кванты Granite и phi тоже сняты, затем оба кванта coder. Остаются `gemma4:e4b` и `qwen3.5:4b`. Ход и файлы заметок: [отсев_до_gemma_и_qwen.md](отсев_до_gemma_и_qwen.md).

| Разбор | Лог скрипта | Трасса Langfuse |
| --- | --- | --- |
| [model_compare_90_analysis.md](<scripts_processed results/model_compare_90_analysis.md>) | [model_compare_11_models_90_questions_results.txt](../data/model_compare_11_models_90_questions_results.txt) | [langfuse_20261128_11models_90q.jsonl](../data/langfuse_20261128_11models_90q.jsonl) |

## Сравнение Gemma и Qwen

В сравнении остались `gemma4:e4b` и `qwen3.5:4b`, набор 90 вопросов. Сначала обеим давали 5 ближайших правил. На 10 сложных вопросах Gemma закрыла все 10 уже при 8 правилах, Qwen при 8 осталась на 8 из 10. Ей поставили 15, Gemma оставили 8. Прогоны и почему так: [rules_top_k_5_8_15.md](rules_top_k_5_8_15.md). Сводка дальнейших полных 90: [gemma_qwen_comparison.md](gemma_qwen_comparison.md).

Раньше строк таблицы три полных прогона агента: у Gemma 80 и 86 из 90, у Qwen 83, 79 и 83. Сырых логов этих повторов в репозитории нет, счёт записан в [gemma_qwen_comparison.md](gemma_qwen_comparison.md).

Отдельно от агента есть повтор графа `compare_models_90` на тех же 90, уже после литералов колонок и правил про автогол, дом и выезд. Это не строка таблицы ниже. Gemma 79 из 90 (было 65), Qwen 70 из 90 (было 68). Часы протокола не записаны. Разбор: [qwen_gemma_90_new_rules.md](qwen_gemma_90_new_rules.md).

| Gemma | Qwen | Лог скрипта | Трасса Langfuse |
| --- | --- | --- | --- |
| 86 из 90 | 82 из 90 | [model_compare_gemma_qwen_rules_20261203_220220.txt](model_compare_gemma_qwen_rules_20261203_220220.txt) | [langfuse_20261203_2202_gemma_qwen_90q.jsonl](../data/langfuse_20261203_2202_gemma_qwen_90q.jsonl) |
| 89 из 90 | 80 из 90 | [model_compare_gemma_qwen_rules_20261204_114421.txt](model_compare_gemma_qwen_rules_20261204_114421.txt) | [langfuse_20261204_1144_gemma_qwen_90q.jsonl](../data/langfuse_20261204_1144_gemma_qwen_90q.jsonl) |
| 89 из 90 | 86 из 90 | [model_compare_gemma_qwen_rules_20261204_132349.txt](model_compare_gemma_qwen_rules_20261204_132349.txt) | [langfuse_20261204_1323_gemma_qwen_90q.jsonl](../data/langfuse_20261204_1323_gemma_qwen_90q.jsonl) |

Последняя строка — прогон, после которого Gemma названа моделью прототипа. Скрипт напечатал 89 из 90. Единственная пометка — 29 игроков сезона 2010/2011 вместо эталона 28: лишний Santiago Acasiete, в сезоне у него только автогол. Если считать всех, кто есть в `goals`, это 90 из 90. Снимок этих правил: [gemma_rules_90.md](gemma_rules_90.md). Дальнейшие правки правил были попыткой подтянуть Qwen. Она не удалась. Банк 174 вопросов после этого шёл на снимке максимального счёта Gemma. Это решение оставить лучший набор, а не продолжать доводку Qwen.

Узкие повторы ниже — доводка правил и кода сервиса, не новый отбор моделей. Так же устроен короткий прогон Gemma 12 из 12 и Qwen 9 из 12 между полными 89 и 80 и 89 и 86: закрылись пустой ответ, Xavi, Pedro и 90-я минута. Он описан в [ход_сессии.md](ход_сессии.md), отдельного лога в указателе нет. Экспериментом обе модели упёрлись в один потолок: есть вопросы, на которые без жёсткого ограничения верный SQL не держится. У Gemma это проверено на скобках `AND`/`OR`. У Qwen та же стена на штрафном как `Penalty` и на таблице «в каждом сезоне», отдельной проверки вроде четырёх прогонов скобок для неё нет.

| Gemma | Qwen | Лог скрипта | Трасса Langfuse |
| --- | --- | --- | --- |
| 7 из 8 | 5 из 8 | [model_compare_gemma_qwen_rules_20261204_142304.txt](model_compare_gemma_qwen_rules_20261204_142304.txt) | [langfuse_20261204_1423_gemma_qwen_8q.jsonl](../data/langfuse_20261204_1423_gemma_qwen_8q.jsonl) |
| 8 из 8 | 5 из 8 | [model_compare_gemma_qwen_rules_20261204_143146.txt](model_compare_gemma_qwen_rules_20261204_143146.txt) | [langfuse_20261204_1431_gemma_qwen_8q.jsonl](../data/langfuse_20261204_1431_gemma_qwen_8q.jsonl) |
| — | 4 из 5, дважды | [model_compare_gemma_qwen_rules_20261204_161513.txt](model_compare_gemma_qwen_rules_20261204_161513.txt) | [langfuse_20261204_1615_qwen_penalty.jsonl](../data/langfuse_20261204_1615_qwen_penalty.jsonl) |

В последней строке Gemma не запускалась. Оба прохода Qwen — по пять вопросов про штрафной, пенальти и «в каждом сезоне». На штрафных без литерала `Penalty` ответы 6 и 19.

## Банк 174 вопросов

После выбора модели полный набор гоняла только Gemma, на правилах прогона, где у неё максимальный счёт. Снимок: [gemma_rules_90.md](gemma_rules_90.md). Типы новых вопросов: [gemma_new_question_types.md](gemma_new_question_types.md). Ход: [ход_сессии.md](ход_сессии.md).

`find_player` в рамках проекта дальше не дорабатывается. Новые правки и правила под имена подгонялись бы под отдельные вопросы. Маленькой Gemma тяжело сопоставить криво написанное русское имя с верным латинским.

| Что гоняли | Счёт | Лог скрипта | Трасса Langfuse |
| --- | --- | --- | --- |
| Только новые вопросы | 54 из 84 | [gemma_new_questions_20261204_172353.txt](gemma_new_questions_20261204_172353.txt) | [langfuse_20261204_1723_gemma_new_questions.jsonl](../data/langfuse_20261204_1723_gemma_new_questions.jsonl) |
| Старые и новые вместе | 150 из 174 | [gemma_new_questions_20261204_182040.txt](gemma_new_questions_20261204_182040.txt) | [langfuse_20261204_1820_gemma_174q.jsonl](../data/langfuse_20261204_1820_gemma_174q.jsonl) |

Снимок правил: [gemma_rules_90.md](gemma_rules_90.md). Группы вопросов: [questions_90_groups.md](questions_90_groups.md). Три промаха Gemma рядом со сравнением пары, не с этим банком: [langfuse_20261203_gemma_three_fails.json](../data/langfuse_20261203_gemma_three_fails.json).

## AND не накрывает обе ветки OR

Она возникла на вопросе: «Сколько голов забил Lionel Messi в матчах, которые Barcelona проиграла? Автоголы не считай.» Эталон — 1. Форма `AND (домашнее поражение) OR (выездное)` отдаёт 20, потому что выездная ветка остаётся без игрока и без фильтра автогола.

На полном наборе 90 ответ был 1. На банке 174, при той же фразе про скобки в постоянном блоке, ответ был 20.

Гипотеза: `temperature = 0` берёт самый вероятный следующий токен, а скобки — такие же токены, как `AND` и `OR`. Если два продолжения близки по оценке, выбор расходится. Первая часть: один и тот же текст промпта всё равно даёт разные скобки. Вторая: текст не один и тот же, постоянная фраза про `OR` совпадает, а восьмёрка ближайших правил рядом с ней другая. Для Gemma четыре проверки это подтверждают. У Qwen потолок того же рода, без такой проверки.

Разбор и четыре проверки: [гипотеза_and_or_без_общих_скобок.md](гипотеза_and_or_без_общих_скобок.md), [проверка_гипотезы_причина1_20261204_194105.txt](проверка_гипотезы_причина1_20261204_194105.txt), [проверка_гипотезы_причина2_20261204_201848.txt](проверка_гипотезы_причина2_20261204_201848.txt), [проверка_гипотезы_причина3_20261204_203144.txt](проверка_гипотезы_причина3_20261204_203144.txt), [проверка_гипотезы_причина4_20261204_210503.txt](проверка_гипотезы_причина4_20261204_210503.txt). Сорок трасс этих проверок, которых в выгрузках не было: [langfuse_20261204_or_brackets.jsonl](../data/langfuse_20261204_or_brackets.jsonl). Вывод, что проверку скобок в валидатор не включаем: [выводы.md](выводы.md).
