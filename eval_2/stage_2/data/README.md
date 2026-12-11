# Трассы Langfuse повторов с адаптерами

Выгрузка включает трассы, на которые ссылаются сводки повторов этапа 2, и остальные трассы тех же прогонов. В каждом JSON указаны модель, вопрос, исход по журналу и наблюдения Langfuse. Время в JSON указано в UTC, отметка в имени файла взята из имени исходного журнала.

Для прямого прогона 1.6 трассировка была отключена. [Этап 1.6](../results/stage_1_6.md)

- **Cotype‑Nano, MiniCPM5‑1B и GLM Q4_1 до возобновления** — 15 трасс. [JSON](stage_1_3__20261207_134201__cotype_minicpm_glm_q4_1.json) · [Журнал](../results/stage1_adapted_20261207_134201.txt)
- **GLM IQ4_XS и базовый openPangu, возобновление 9 декабря** — 10 трасс. [JSON](stage_1_3__20261207_134201__resumed_glm_iq4_xs_openpangu.json) · [Журнал](../results/stage1_adapted_20261207_134201.txt)
- **Cotype‑Nano и MiniCPM5‑1B после правки адаптера** — 10 трасс. [JSON](stage_1_4__20261209_173753__cotype_minicpm.json) · [Журнал](../results/stage1_adapted_20261209_173753.txt)
- **MiniCPM5‑1B, рассуждение по умолчанию, 400 токенов** — 5 трасс. [JSON](stage_1_5__20261209_175049__minicpm_think_default_400.json) · [Журнал](../results/stage1_adapted_20261209_175049.txt)
- **MiniCPM5‑1B, рассуждение отключено, 400 токенов** — 5 трасс. [JSON](stage_1_5__20261209_175206__minicpm_think_off_400.json) · [Журнал](../results/stage1_adapted_20261209_175206.txt)
- **MiniCPM5‑1B, рассуждение по умолчанию, 800 токенов** — 5 трасс. [JSON](stage_1_5__20261209_175248__minicpm_think_default_800.json) · [Журнал](../results/stage1_adapted_20261209_175248.txt)
