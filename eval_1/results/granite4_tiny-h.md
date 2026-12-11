# Почему `granite4:tiny-h` не пошла дальше

Отдельной заметки об исключении в тот день не было. Счёт ниже из прогонов. Модель доходит до `run_sql`, поэтому после отсева она ещё числилась среди семи, чьи ошибки — смысл запроса. В следующем списке оставшихся её уже нет: там Ministral, Gemma, оба кванта coder и `qwen3.5:4b`.

На 30 вопросах 11 из 30, среднее 1,4 с. На 10 сложных 5 из 10, среднее 2,2 с. В сводке того среза она лучшая на сложных и слабая на тридцати: вместе 16 из 40. Файл сводки: `eval/results/scripts_processed results/model_compare_summary.txt`.

На 90 вопросах 47 из 90, среднее 2,6 с. Технических сбоев 2, логических промахов 41. Лидеры того же прогона — 68, 68 и 65 из 90. Разбор: [scripts_processed results/model_compare_90_analysis.md](<scripts_processed results/model_compare_90_analysis.md>). Протокол: [../data/model_compare_11_models_90_questions_results.txt](../data/model_compare_11_models_90_questions_results.txt).

47 из 90 ниже и coder (51 и 52), и bonsai (52), и обоих квантов Granite 4.2 (62 и 57). Дальше её не сравнивали: результат хуже моделей, которые остались в отборе.
