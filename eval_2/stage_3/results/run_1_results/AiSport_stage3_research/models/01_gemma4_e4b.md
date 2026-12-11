# gemma4:e4b

**Эксперимент:** `stage3_full_20261210_162224_874383`, 10 декабря 2026 г.  
**Область:** только `eval_2/stage_3`, последний полный прогон; `eval_1` и неудачные старые прогоны исключены.

**Адаптер:** `native`. **Ссылка на реестр:** A13.

## Факты и метрики

| Режим | OK/15 | Граф/15 | FAIL/ERROR/TIMEOUT | Среднее с* | Q2–15 с* | VRAM МиБ | GPU% | Вопросы с токенами/15 | gen ток/с (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off | 9 | 15 | 6/0/0 | 5,591 | 2,360 | 5707 | 100 | 15 | 79,90 (47/47) |
| on | 9 | 15 | 6/0/0 | 6,041 | 5,669 | 5756 | 100 | 15 | 81,94 (41/41) |

* нижняя граница при TIMEOUT, без предыдущих попыток; Q2–15 — не строго измеренный warm state. GPU% — доля reported size, не число слоёв.

### Режим off

- OK по группам Q01–05 / Q06–09 / Q10–15: 5 / 4 / 0.
- ChatOllama: 47; инструментов: 32 (run_sql 22, find_player 10, schema 0); повторов: 0.
- Ошибочных ответов SQL-инструмента: 7; узлов с AIMessage без дочернего ChatOllama: 0, в OK: 0.
- Отдельное reasoning: 0/47 вызовов; наблюдаемые выходные токены по полным счётчикам: 1692; покрытие 47/47.
- Ошибочные ID в финальном SQL (лексический флаг): 0; нижний регистр/короткие категории: 5; признаки симуляции результата: 0 вызовов (не ручной аудит).

| Q | Статус | Chat | Tools | SQL ошибки | Последний scalar | trace_id |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | OK | 2 | 1 | 0 | 136 | b87c56b20e234db9a093346153ba7adf |
| 2 | OK | 2 | 1 | 0 | 4 | cd9cb3ca69c84b868b825a72588d8853 |
| 3 | OK | 2 | 1 | 0 | 827 | 6c7010bf07fe47e98817f506a74dadfd |
| 4 | OK | 2 | 1 | 0 | 28 | ea27c44a591b4801b4064fbe2231d2c4 |
| 5 | OK | 2 | 1 | 0 | 1 | ed4593b7f27a4676b5748b84c0a3f973 |
| 6 | OK | 4 | 3 | 1 | 138 | f48f23fe38a147eb8487d8ac36e07e6b |
| 7 | OK | 4 | 3 | 1 | 12 | 43347362fb8f4fd19aac22894bbd0505 |
| 8 | OK | 4 | 3 | 1 | 22 | 8d5c6698bbc248e38eccaa405933ae8d |
| 9 | OK | 4 | 3 | 1 | 4 | ad17d6088ae54c5b9a2ddc8ccfe872b2 |
| 10 | FAIL | 3 | 2 | 0 | 0 | b3654915c9c34a8baa17d8d75c35f3ef |
| 11 | FAIL | 3 | 2 | 0 | 0 | c9a131d426fd45c9b086c43ade4aa93f |
| 12 | FAIL | 3 | 2 | 0 | 138 | ec64b0e09b884785b8030fa6629abbb2 |
| 13 | FAIL | 4 | 3 | 1 | 0 | 62bee7bad9d343bba821171d6ffc2522 |
| 14 | FAIL | 4 | 3 | 1 | 0 | c45b1c61b61b4f5d8bc5d0110552f089 |
| 15 | FAIL | 4 | 3 | 1 | 0 | 93ec7f2063584a06bd688de710af30b8 |

**Пример Q13 (FAIL):** Сколько голов головой забил Lionel Messi?  
trace_id: `62bee7bad9d343bba821171d6ffc2522`.  
SQL: `SELECT COUNT(T1.goal_id) FROM goals AS T1 INNER JOIN players AS T2 ON T1.player_id = T2.player_id WHERE T1.player_id = 5503 AND T1.body_part = 'head' AND T1.is_own_goal = FALSE;`.  
Ответ: 0.  
Симптомы инструментов: validator_rejected.  

**Пример Q14 (FAIL):** Сколько голов левой ногой забил Lionel Messi?  
trace_id: `c45b1c61b61b4f5d8bc5d0110552f089`.  
SQL: `SELECT COUNT(T1.goal_id) FROM goals AS T1 INNER JOIN players AS T2 ON T1.player_id = T2.player_id WHERE T1.player_id = 5503 AND T1.body_part = 'left foot' AND T1.is_own_goal = FALSE;`.  
Ответ: 0.  
Симптомы инструментов: validator_rejected.  

**Пример Q15 (FAIL):** Сколько голов правой ногой забил Lionel Messi?  
trace_id: `93ec7f2063584a06bd688de710af30b8`.  
SQL: `SELECT COUNT(T1.goal_id) FROM goals AS T1 INNER JOIN players AS T2 ON T1.player_id = T2.player_id WHERE T1.player_id = 5503 AND T1.body_part = 'right foot' AND T1.is_own_goal = FALSE;`.  
Ответ: 0.  
Симптомы инструментов: validator_rejected.  

### Режим on

- OK по группам Q01–05 / Q06–09 / Q10–15: 5 / 4 / 0.
- ChatOllama: 41; инструментов: 26 (run_sql 16, find_player 10, schema 0); повторов: 0.
- Ошибочных ответов SQL-инструмента: 1; узлов с AIMessage без дочернего ChatOllama: 0, в OK: 0.
- Отдельное reasoning: 41/41 вызовов; наблюдаемые выходные токены по полным счётчикам: 5758; покрытие 41/41.
- Ошибочные ID в финальном SQL (лексический флаг): 0; нижний регистр/короткие категории: 5; признаки симуляции результата: 0 вызовов (не ручной аудит).

| Q | Статус | Chat | Tools | SQL ошибки | Последний scalar | trace_id |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | OK | 2 | 1 | 0 | 136 | d692323fd79a4db582d9f989f9b27a28 |
| 2 | OK | 2 | 1 | 0 | 4 | 76a291828d334fec8cfd4f4e795bb57a |
| 3 | OK | 2 | 1 | 0 | 827 | 2f4c7c67f54f4eca8c9ea5b931e3ab62 |
| 4 | OK | 2 | 1 | 0 | 28 | b5dd5e4b63ec43ef9e20e48dc61ee402 |
| 5 | OK | 2 | 1 | 0 | 1 | 7c9792e861a8405eb0fd3b172b3b8965 |
| 6 | OK | 3 | 2 | 0 | 138 | 49a22d15101f4553abf6aaa859ee4205 |
| 7 | OK | 4 | 3 | 1 | 12 | 44022bd4e7f943d9945d90d4b7be626a |
| 8 | OK | 3 | 2 | 0 | 22 | 46ce17f0b0034f8bbe108133e6c74500 |
| 9 | OK | 3 | 2 | 0 | 4 | 4e078a47912b4cb88952557804b2526b |
| 10 | FAIL | 3 | 2 | 0 | 0 | 18d814b65d7b4421a6767a3b5a3aa712 |
| 11 | FAIL | 3 | 2 | 0 | 0 | 91b5927f4da34c2cafe7e9924c3e3cce |
| 12 | FAIL | 3 | 2 | 0 | 138 | 74bc074345cb4a82ae30cdd30334b827 |
| 13 | FAIL | 3 | 2 | 0 | 0 | 548244e3199a4f02af009586e46728aa |
| 14 | FAIL | 3 | 2 | 0 | 0 | 4e676bef78c94efebdfeaaea9a1a105e |
| 15 | FAIL | 3 | 2 | 0 | 0 | e3be996f121547f6ad93476fed4e2251 |

**Пример Q10 (FAIL):** Сколько пенальти забил Lionel Messi?  
trace_id: `18d814b65d7b4421a6767a3b5a3aa712`.  
SQL: `SELECT COUNT(*) FROM goals WHERE player_id = 5503 AND goal_type = 'penalty' AND is_own_goal = FALSE`.  
Ответ: 0.  

**Пример Q11 (FAIL):** Сколько голов со штрафных забил Lionel Messi?  
trace_id: `91b5927f4da34c2cafe7e9924c3e3cce`.  
SQL: `SELECT COUNT(goal_id) FROM goals WHERE player_id = 5503 AND goal_type = 'free kick' AND is_own_goal = FALSE`.  
Ответ: 0.  

**Пример Q12 (FAIL):** Сколько голов с игры забил Lionel Messi?  
trace_id: `74bc074345cb4a82ae30cdd30334b827`.  
SQL: `SELECT COUNT(goal_id) FROM goals WHERE player_id = 5503 AND is_own_goal = FALSE;`.  
Ответ: 138.  

## Сравнение thinking

Совпадающие видимые ответы и инструменты: 0/15; полные выходы с additional_kwargs и инструменты: 0/15. Не утверждать эквивалентность внутренней генерации.

## Гипотезы и следующие проверки

- Проверить холодный старт, фактический размер файлов, /api/ps и /api/show; не смешивать время загрузки и inference.
- Проверить, исчезнут ли неверные фильтры после передачи полного домена goal_type/body_part без подсказки ответа.
- Верифицировать digest, архитектуру, активные/полные параметры, квант и фактические опции. Повторить несколько независимых запусков на holdout.

**Критерий завершения:** воспроизводимые raw traces, раздельная оценка SQL/ответа, известные границы нагрузки, полная телеметрия либо явно указанная причина её отсутствия. Все предположения требуют нового контролируемого теста; официальные статусы не изменены.
