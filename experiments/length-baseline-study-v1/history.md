# История серии

- Изолированный worktree `C:/Dev/AIMO-length-baseline-study`, ветка `research/length-baseline-study`, исходный commit `071a9ee`.
- Подготовлены 426 записей длины из frozen metadata, без чтения H5/активаций. Freeze, labels и основной десятиfold split сохранены.
- До fit: compile и синтетические проверки семейных весов, mean(log length), mean(probability), tie-aware AUROC/AP/logloss. Реальные данные не обучались и не оценивались.
- Исторический `output-metrics-lstm-v1` подтверждён по сохранённому result: 417/72, пять folds, **mean-fold case AUROC 0.5940774566**. Более поздний `geometry-gru-study-v2`: **pooled family AUROC 0.6774691358**, mean-fold family AUROC 0.6729166667. Разные единица, агрегация, признаки, число случаев, split/training size и модельные настройки требуют отдельных контролей.
- Fresh pre-review APPROVEWITHLIMITS; замечания переданы пользователю, получен root gate для packet bc5259f32d81d0ddcd011d263c8ab15b52641c44068daa282db84d6af584744c.
- До Python thread limits=1; проверены все3pools. Launch900s завершён exit0:3640fits/28.2458s, без retry/failure/timeout.
- Все MLP receipts имеют ровно плановые50/200epochs. Полные OOF, private attempts и neutral postpacket сохранены. На момент окончания запуска документы ожидали независимой postreview.

- Fresh independent postreview ACCEPTWITHLIMITS: SHA256 effd9ff7a3209fe6aed3b64bb6e8e7f9005a515c5b90a9dd3ff1384d2b08c05b; замечания переданы пользователю, главный чат принял результат с ограничениями. [Запись принятия](acceptance.md). Завершение изменяет только документы/статус, без новых fits или пересчёта метрик; original neutral packets неизменны, рядом сохранена поправка про только30selectedrefits. Итоговый commit включает только четыре файла кода и публичные документы/агрегаты серии, без push.
