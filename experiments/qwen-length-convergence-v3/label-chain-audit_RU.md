# Проверка передачи меток Qwen в v2 и v3

**Инверсия между исходной таблицей и входом функции потерь не обнаружена.** Для всех 12 размеченных строк исходный `is_robust` совпал с подготовленной меткой и фактическим `target`, переданным в `binary_cross_entropy_with_logits`. Также проверены порядок задач, целевые метки и соответствующие веса внутри каждого набора обучения. Полная таблица из 12 строк с исходными номерами, хешами текста и сохранёнными OOF-прогнозами находится только в приватном `prints.txt`.

Это новая проверка фактического вызова кода. Исходная подготовка данных вызвана с перехватом записей; её результат полностью совпал с сохранёнными данными. Реальные функции `arrays`, `select`, `fit_ensemble` и `fit_member` вызваны для frozen full/outer/inner-разбиений. `LengthNetwork.forward` заменён на нулевые синтетические logits, а вызов BCE перехвачен с печатью фактических аргументов и остановкой **до backward и шага оптимизатора**. Исторические конфигурации, seed и порядки всех компонентов сопоставлены с сохранёнными traces; full-refit проверен отдельно. Никакого нового обучения или применения обученных параметров не было.

| Проверенное | v2 | v3 |
|---|---:|---:|
| Компоненты из исторических traces | 338 | 43 |
| Компоненты full-refit | 3 | 3 |
| Фактические входы BCE | 341 | 46 |
| Различные порядки train | 13 | 13 |
| Проверенные появления строк в train | 1852 | 284 |
| Проверенные появления меток inner validation | 1332 | 144 |
| Несовпадения source → prepared → target | 0 | 0 |
| Шаги оптимизатора / training backward / learned forward | 0 / 0 / 0 | 0 / 0 / 0 |

Типовая цепочка: Arrow/Parquet `bool` → Python `bool` → JSON/Python `bool` → NumPy `int64` → Torch `float32`. Например, анонимизированная исходная `True` стала `1.0`, а `False` стала `0.0` в обеих версиях. Строковые `"True"`/`"False"` не использовались. В full-refit факторы класса: `True` — 0.75, `False` — 1.5; соответствующие итоговые веса строки — 0.0625 и 0.125. В каждом fold использованы его собственные положительные факторы класса, проверенные рядом с фактическими target и input.

**Смысл метки — устойчивость к возмущениям.** Локальный pinned README исходного набора задаёт `True` при `max_drop <= 0.10`, `False` при `max_drop >= 0.25`. Для всех 12 Qwen-строк метки соответствуют этим правилам; две исходные Qwen-строки с `null` исключены. Это не метка абсолютной правильности ответа на исходную задачу. Исходный набор не содержит оригинального `problem_id`: идентичность проверена через source/source_row, model/effort и полный SHA256 текста.

Положительный logit означает класс 1, то есть `is_robust=True`. Отдельная аналитическая проверка при logit=0 дала `dBCE/dlogit=-0.5` для target=1 и `+0.5` для target=0: шаг спуска соответственно повышал бы и понижал бы вероятность `True`. Шага спуска не выполняли. Реальные экспортные функции проверены на вручную заданных постоянных весах: logits −1/0/+1 дали вероятности 0.268941/0.5/0.731059 и ответы False/True/True; порог `p >= 0.5` включительный. Сохранённые OOF-вероятности прочитаны из результатов, обученная модель повторно не запускалась.

Проверенные места кода:

- [Исходная подготовка: чтение метки, native bool guard и сохранение](C:/Dev/AIMO-Interpretability-Challenge-2026/research/per_model_task_length__support.py:131).
- [v2: arrays](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_experiment.py:29), [реальное slicing внутри select](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_experiment.py:218), [target float32](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_predictor.py:21), [вход BCE](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_predictor.py:33), [sigmoid](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_predictor.py:67), [сохранение OOF](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_experiment.py:256).
- [v3: arrays](C:/Dev/AIMO-Interpretability-Challenge-2026/research/qwen_length_convergence_v3_experiment.py:27), [реальное slicing внутри select](C:/Dev/AIMO-Interpretability-Challenge-2026/research/qwen_length_convergence_v3_experiment.py:144), [target float32](C:/Dev/AIMO-Interpretability-Challenge-2026/research/qwen_length_convergence_v3_predictor.py:21), [вход BCE](C:/Dev/AIMO-Interpretability-Challenge-2026/research/qwen_length_convergence_v3_predictor.py:33), [sigmoid](C:/Dev/AIMO-Interpretability-Challenge-2026/research/qwen_length_convergence_v3_predictor.py:78), [сохранение OOF](C:/Dev/AIMO-Interpretability-Challenge-2026/research/qwen_length_convergence_v3_experiment.py:182).
- [v2: экспортный bool](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2-recovery-1/bundle/solution.py:12), [v3: экспортный bool](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/qwen-length-convergence-v3/bundle/solution.py:9).

Приватные свидетельства: [prints.txt](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/qwen-label-chain-audit/prints.txt), [receipt.json](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/qwen-label-chain-audit/receipt.json). SHA256 исходного parquet: `bedfb551ea0f4d95d5e70e1df7cf61395ce2d36eeba2869aba6a90fc3c198824`. Revision: `23791d9b120132087877b0459f953d5959fc8455`. SHA256 print-свидетельства: `3421aca11cb33ce1c03abe35181525c367ad2f8a52aeb4c7a75452c8ef384fda`.

Граница вывода: проверка подтверждает передачу сохранённых меток текущим pinned кодом, но не истинность внешних измерений `max_drop` и не правильность меток создателя набора. Неправильный OOF-ответ относительно неизменённой метки сам по себе не доказывает инверсию в обучении. Метки, датасеты, методический код, ZIP и Git не изменены.
