# Принятый USER checkpoint phase-sparse-fragments-v1

ROOT принял с ограничениями только первую завершённую пару после нового независимого фактического POST. Series остановлена для решения пользователя о продолжении. Завершены **2 из8 fits и1 из6 сравнений**; это не разрешение следующего запуска.

На уже изученном inner1 outer1 число верных семейств выросло **12→15 из22**, ACC0.545455→0.681818, LL0.65859175→0.60943911. Выполнен проспективный критерий ≥2 дополнительных верных семейств при LL не хуже.

| Метрика | ALL P32 | Individual P32 | Δ candidate−control | Условный95% CI |
|---|---:|---:|---:|---|
| accuracy | 0.54545455 | 0.68181818 | +0.13636364 | [-0.04545455, 0.31818182] |
| balanced_accuracy | 0.54545455 | 0.68181818 | +0.13636364 | [-0.04545455, 0.31818182] |
| logloss | 0.65859175 | 0.60943911 | -0.04915264 | [-0.11926686, 0.03309186] |
| AUROC | 0.61983471 | 0.83471074 | +0.21487603 | [0.07438017, 0.40516529] |
| Brier | 0.23373636 | 0.21047697 | -0.02325940 | [-0.05440577, 0.01106774] |

ACC/BA, LL и Brier CI включают0. Положительный AUROC CI условен на фиксированных прогнозах. Bootstrap5000 стратифицированных парных повторов по22 семействам, seed1042; новый fit или выбор checkpoint не повторяется.

Источник — saved Q/R/A **block-summary mean/sample variance**:36 строк на фазу, ширина8192. ALL — одна GRU-последовательность108 строк; individual —3 phase views по36 строк. В обоих случаях одна обучаемая проекцияP32 и GRU16. Это не128 токенов и не полный full-answer h.

Train249 случаев/42семейства; validation129/22(11/11 классов), outer48/8 не использовался. Случаи и views не создают дополнительных независимых наблюдений. Loss: равные family→case→позиционные массы view BCE; probabilities: sigmoid view→case поlen(view)/N→семейство поровну поcases.

Seed1143, AdamW lr.001/wd.1, max48, patience8; checkpoint — минимум того же inner family LL сepoch1, min_delta1e-6. ReduceLROnPlateau на том же LL: factor.5/patience3/minlr1e-5. Оба fits завершились после10 эпох, выбралиepoch2; LR.001 доepoch6, затем.0005. Это остановка по plateau, ане доказательство сходимости.

Signed-log и train-only центральные моменты float64; масса отсутствующей координаты исключается поvalid_positions/N, std floor1e-6, clip±20, imputation0, финальный float32. Каждая завершённая эпоха содержит все saved позиции:249 ALL views или747 individual views. Microbatch4 views и accumulation8 complete cases не урезают покрытие.

Validation использовалась для checkpoint, LR, patience и первой полезной пары. CI не учитывают эту адаптацию, уже изученный split, seed, retraining и множественность. Нет OOF/outer доказательства, обобщаемого преимущества или причинного вывода. Неполная серия не устанавливает отсутствие эффекта.

**Sparse, P64, прочие phase pairs/remainder и raw18 statistics не запускались в этом diagnostic.** Ранее timing pilot отдельный; он не является диагностической оценкой этих вариантов.

**Supervisor returncode1**, cleanup_complete=true, empty worker.log, failure receipt отсутствует. Совместимая гипотеза — own STOP был замечен watchdog до выхода bootstrap и вызвал Job termination; причина отдельно не подтверждена. Это не clean exit0.

Actual entry/end guard-проверка байтов выполнена; связанные receipts/stamps поддерживают свидетельство. Full H5 audit не повторялся POST, forensic loader isolation/подмена с восстановлением timestamps не исключаются. Старые source/result/checkpoint/history/budget/STOP сохранены.

Агрегированные кривые: [CURVES_RU.md](CURVES_RU.md), [CSV](curves.csv), [JSON](curves.json). Полные приватные case/family probabilities, fold ID, scalers/checkpoints, history и review receipts сохранены локально и не включены в Git.

Метод и порядок: [FINAL_PLAN_RU.md](FINAL_PLAN_RU.md). История: [HISTORY_RU.md](HISTORY_RU.md). Приёмка: [accepted.json](accepted.json), [REVIEW_SUMMARY_RU.md](REVIEW_SUMMARY_RU.md).
