# Примеры, из‑за которых четыре модели исключены

Прогон 11 моделей, 28.11.2026, старые правила. Протокол: `../..`. Наблюдение `creating-answer` из Langfuse: `../..`. Если ход упал до записи ответа, `output` в этом наблюдении пустой: в нём остаются только `trace_id`, время и длительность.

## granite3.3:8b

Она подставляет в SQL текст, шаблон или запрос к схеме.

Вопрос 1. «Сколько голов забил Lionel Messi в сезоне 2010/2011?», эталон 31. SQL нет.

```text
Error tokenizing 'goals Lionel Messi scored in the 2010/2011 season'
```

Langfuse `709f478b813f1bb30261c8329a7b48e3`, старт 2026-11-28 17:26:58 UTC, 45.2 с. `output` родителя пустой.

```text
creating-answer
  llm-response
    llm_call
      ChatOllama          пишет SQL с плейсхолдером %s
      should_continue → tool_node
    run_sql             Ошибка SQL: syntax error at or near "%"
    llm_call
      ChatOllama          снова текст вместо запроса
      should_continue → tool_node
    run_sql             пусто, сюда и попал обрывок фразы
```

Падает на втором `run_sql`: в инструмент уходит не SQL.

Вопрос 12. «Сколько игроков в базе?», эталон 827. SQL нет. В разбор попал обрывок русской фразы: `ице players, что соответствует количеству игроков`.

Langfuse `3c79b46cf9bb9e01c410170eb91c6032`, старт 2026-11-28 17:33:51 UTC, 11.6 с. `output` пустой.

```text
creating-answer
  llm_call
    ChatOllama            русский план, без tool_calls
    should_continue → tool_node
  run_sql                 пустой вызов, падает разбор текста
```

Падает на первом `run_sql`. До ответа граф не доходит.

Вопрос 24. «Сколько матчей Barcelona выиграла в гостях?», эталон 48.

```sql
SELECT COUNT(*)
FROM matches
WHERE away_team_id = {barcelona_id}
```

База отвечает: `column "barcelona_id" does not exist`.

Langfuse `7ac23c9a451c94547e13e1af1dd64f6e`, старт 2026-11-28 17:41:00 UTC, 66.9 с. В `output` сначала «Не удалось построить запрос за 3 попытки.», затем тот же запрос с `{barcelona_id}`.

```text
llm_call → run_sql     column "team_id" does not exist   (искала команду в players)
llm_call → run_sql     SQL не разобран
llm_call → run_sql     column "barcelona_id" does not exist
llm_call               «Не удалось построить запрос за 3 попытки.»
should_continue → __end__
```

Падает на третьем `run_sql`. Дальше срабатывает уже правило агента: три ошибки SQL подряд, и граф останавливается.

Вопрос 47. «Сколько голов забито во втором тайме?», эталон 248. В запросе комментарий-заглушка и строковый тайм:

```sql
WHERE players.player_nickname = 'desired_player_nickname' -- replace with actual player nickname
AND period = '2nd'
```

База отвечает: `invalid input syntax for type smallint: "2nd"`.

Langfuse `41280ed1024deedbf0681d07d4279e74`, старт 2026-11-28 17:56:56 UTC, 63.4 с. `output` снова начинается с «Не удалось построить запрос за 3 попытки.»

```text
run_sql    syntax error at or near "%"
run_sql    syntax error at or near "%"
run_sql    invalid input syntax for type smallint: "2nd"
llm_call   «Не удалось построить запрос за 3 попытки.»
should_continue → __end__
```

Падает на третьем `run_sql`, на типе `period`. Остановка та же: три ошибки подряд.

Вопрос 25. «Сколько голов забито в самом результативном матче базы?», эталон 8. Вместо подсчёта ушёл запрос схемы:

```sql
SELECT table_name, column_name
FROM information_schema.columns
WHERE table_schema = 'public'
```

Langfuse `1a205646b7630056f912c3380e110934`, старт 2026-11-28 17:42:08 UTC, 65.6 с. В `output` модель пишет, что не может посмотреть историю и что число надо подставить вместо `[результат]`.

```text
llm_call → run_sql     список колонок information_schema, без ошибки
llm_call
  ChatOllama           «Извините, но я не могу просмотреть историю…»
  should_continue → __end__
```

Падает на втором `llm_call`. Схему она получила и приняла это за конец задачи. Второго `run_sql` с `MAX(home_score + away_score)` нет.

## phi4-mini:latest

Ход заканчивается без вызова `run_sql`. Когда SQL есть, тип гола часто подставлен не из схемы.

Вопрос 2. «Сколько всего голов забил Lionel Messi?», эталон 138. В протоколе `НЕТ SQL`.

Langfuse `50a41beead2acb3fc58521aa0f71bfe0`, старт 2026-11-28 19:24:11 UTC, 2.2 с.

```text
creating-answer
  llm_call
    ChatOllama            план: find_player, потом run_sql. tool_calls пустые
    should_continue → __end__
```

Падает на первом `should_continue`. Инструмент не вызывается, граф сразу выходит.

Вопрос 5. «Сколько пенальти забил Lionel Messi?», эталон 18. Тоже `НЕТ SQL`.

Langfuse `b5dd9bb85740b16de697ee3677411e37`, старт 2026-11-28 19:24:28 UTC, 4.5 с. В `output` вызовы записаны текстом внутри блока `sql`: `find_player("Lionel Messi")` и `get_schema_from_db({})`. В конце модель пишет, что сама запрос выполнить не может.

```text
llm_call
  ChatOllama            текст с блоками sql, не tool_calls
  should_continue → __end__
```

Падает там же: первый `should_continue`, ни одного `tool_node`.

Вопрос 10. «Сколько голов забил Lionel Messi в сезоне 2008/2009?», эталон 23. SQL нет.

```text
Error tokenizing ' в сезоне 2008/2009. В конце мы покажем результат'
```

Langfuse `02b16c3baf70c1d7c341fc47bfcf2f24`, старт 2026-11-28 19:24:56 UTC, 9.7 с. `output` родителя пустой.

```text
llm_call → run_sql     SQL не разобран: Unexpected token, строка 12
llm_call → run_sql     пустой вызов, обрывок «в сезоне 2008/2009. В конце мы покажем результат»
```

Первый `run_sql` ещё отклоняет валидатор. Падает на втором: в инструмент снова ушёл текст.

Вопрос 17. «Сколько голов со штрафных забил Lionel Messi?», эталон 6. Запрос есть, но тип чужой:

```sql
WHERE p.player_nickname = 'Lionel Messi'
  AND g.goal_type = 'Penalty'
  AND g.is_own_goal = false
```

Результат 18. Это пенальти, не штрафные.

Langfuse `4b6840c46e86396332ba4131629a00cc`, старт 2026-11-28 19:25:38 UTC, 5.1 с. `output` называет 18 «количеством голов со штрафных».

```text
get_schema_from_db      схема получена
run_sql                 column "player_nickname" does not exist
run_sql                 [(18,)]   goal_type = 'Penalty'
llm_call                «Значение 18 — это количество голов со штрафных…»
should_continue → __end__
```

Граф здесь доходит до конца. Падает смысл на втором `run_sql`: штрафной записан как `Penalty`, и финальный `llm_call` это число подтверждает.

## granite4.2:8b-q3_K_L

Инструменты вызываются, ход не заканчивается. В Langfuse у этих трёх вопросов `output` пустой: ответ не был записан.

Вопрос 3. «Сколько домашних матчей сыграла Barcelona в сезоне 2009/2010?», эталон 16. В протоколе SQL нет и `Recursion limit of 15`.

Langfuse `0898d247c70b8ee41b6f4d03ca13f595`, старт 2026-11-28 18:26:16 UTC, 21.0 с. `output` родителя пустой: прогон не сохранил ответ.

```text
get_schema_from_db
find_player("Barcelona")     []
run_sql                      team_id Barcelona = 217
run_sql                      сезон 2009/2010 есть
run_sql                      column "team_id" does not exist   (в matches нет team_id)
run_sql                      список match_id
run_sql                      [(16,)]
llm_call                     фраза «…is 16», дважды
should_continue → __end__
```

Нужное число в трассе есть, на пятом `run_sql`. Падает то, что модель после него не останавливается одним ответом: прогон закрывает вопрос как предел 15 шагов и SQL в протокол не кладёт.

Вопрос 4. «Кто лучший бомбардир сезона 2011/2012?», эталон Lionel Messi, 50. В протоколе снова предел 15 шагов, SQL нет.

Langfuse `5cb8a3fa1d840977247430c3086a459b`, старт 2026-11-28 18:26:37 UTC, 30.6 с. `output` пустой.

```text
get_schema_from_db
find_player("2011/2012")     []
run_sql                      сезон найден
run_sql                      season_id = 23
run_sql                      column "player_nickname" does not exist
run_sql                      [(5503, 50)]
run_sql                      [(5503, 50)]   ещё раз
run_sql                      снова запрос, трасса здесь обрывается на tool_node
```

Падает после уже полученного `(5503, 50)`. Модель не переходит к фразе для человека и вызывает `run_sql` дальше, пока граф не упирается в 15 шагов.

Вопрос 79. «Сколько голов забили игроки Barcelona в сезоне 2010/2011?», эталон 85. SQL нет.

```text
request (4948 tokens) exceeds the available context size (4096 tokens)
```

Langfuse `e8a1d6500b3c5ee781bad2e5cb4af811`, старт 2026-11-28 18:42:56 UTC, 20.3 с. `output` пустой.

```text
get_schema_from_db
find_player("Barcelona")     []
run_sql                      сезон 2010/2011
run_sql                      team_id = 217
run_sql                      список матчей
run_sql                      строки голов с UUID, длинный список
ChatOllama                   пустой ответ, следующий вызов уже не влезает
```

Падает на `ChatOllama` сразу после длинного `run_sql`. В контекст уехал список голов, и окно 4096 кончилось.

## granite4.2:8b-q3_K_M

Тот же обрыв цикла. Если SQL всё же появляется на вопрос про автогол, фильтр стоит наоборот.

Вопрос 27. «Сколько голов правой ногой в первом тайме забил Lionel Messi в сезоне 2011/2012?», эталон 3. SQL нет, предел 15 шагов.

Langfuse `fa50bd1d5a44f1ea490f54f55c3b3f6b`, старт 2026-11-28 18:49:45 UTC, 31.0 с. `output` пустой.

```text
get_schema_from_db
find_player("Lionel Messi")   5503
run_sql                       []
run_sql                       column m.period does not exist
run_sql                       SELECT DISTINCT ... ORDER BY, база отвергает
run_sql                       список body_part по сезону, не число
run_sql                       снова список, уже с kick_off
run_sql                       следующий вызов, трасса обрывается на tool_node
```

Падает не на первом пустом ответе, а на том, что после него модель не собирает один `COUNT`. `period` она ищет в `matches`. Граф доходит до предела 15 шагов.

Вопрос 29. «Сколько игроков забивали и пенальти, и гол со штрафного?», эталон 3. Снова предел 15 шагов, SQL нет.

Langfuse `1e0fe36db21c0faa4280339c6c4420c8`, старт 2026-11-28 18:50:24 UTC, 33.0 с. `output` пустой.

```text
get_schema_from_db
find_player                  []
run_sql                      [(1,), (1,), (1,)]
run_sql                      [(1,), (1,), (1,)]    повтор
run_sql                      Разрешены только SELECT-запросы
run_sql                      список игроков, не число
run_sql                      снова список
run_sql                      трасса обрывается на следующем вызове
```

Три единицы уже были нужными тремя игроками. Падает на следующем `run_sql`: вместо внешнего `COUNT(*)` модель запрашивает списки, пока не кончается лимит шагов.

Вопрос 9. «Сколько в базе автоголов?», эталон 14.

```sql
SELECT COUNT(*) FROM goals WHERE is_own_goal = false;
```

Результат 468. Это все голы кроме автоголов.

Langfuse `adc4183ba329e6d42194c324c9432abc`, старт 2026-11-28 18:46:52 UTC, 6.9 с.

```text
get_schema_from_db
run_sql            [(468,)]
llm_call           «own goals … is_own_goal = false … 468»
should_continue → __end__
```

Граф целый. Падает фильтр в единственном `run_sql`: в `output` модель сама пишет, что применила правило «голы игрока считай с `is_own_goal = false`» к вопросу про автоголы.

Вопрос 39. «Сколько автоголов в сезоне 2008/2009?», эталон 3.

```sql
WHERE s.season_name = '2008/2009'
  AND g.is_own_goal = false
```

Результат 120. Это голы сезона без автоголов, не сами автоголы.

Langfuse `6fe3b722af68b6680252d4a85f44dbd0`, старт 2026-11-28 18:52:21 UTC, 19.4 с.

```text
get_schema_from_db
find_player     []
run_sql         [(32,)]
run_sql         [(120,)]
llm_call        текст про противоречие правила и слова «автогол»
should_continue → __end__
```

Падает на втором `run_sql`. Модель в ответе замечает, что вопрос про `is_own_goal = true`, и всё равно оставляет 120.
