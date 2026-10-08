# Попытки и завершённые эпохи

Статус: **свежий независимый POST завершён; ROOT принял только наблюдаемый частичный результат после передачи замечаний пользователю. Дальнейшее обучение остановлено.**

Счётчики относятся к first-fit receipts, а не к внешним независимым наблюдениям. Внешнее покрытие увеличивается только после complete sealed endpoint и проверки всех выходных файлов whole-fold unit.

| Попытка | Фактический terminal | Новые scientific fits | Завершённое внешнее покрытие | Частичная попытка |
|---|---|---:|---|---|
| Исходная | Allocation failure; actual worker exit 1, wrapper exit 0 | 14 complete + 1 failed | folds 1–3; 136 случаев/23 семейства | outer 4/inner 3:4 записанные эпохи; не reusable |
| Recovery01 | Host commit guard ниже 512 MiB; owned cleanup complete | 0 complete + 1 started partial | без увеличения:folds 1–3 | fresh outer 4/inner 3:3 эпохи, best 3, seed 1346; без RNG resume |
| Recovery02 | Host commit guard ниже 512 MiB; created bootstrap exit 1, cleanup complete | 7 complete + 1 started partial | новые folds 4/5; вместе folds 1–5, 220 случаев/37 семейств | outer 6/inner 2:6 эпох, best 1; не complete/reusable |
| CPU-агрегация | Created bootstrap exit 0; exact manifest и cleanup verified | 0 fits | сопоставлены сохранённые folds 1–5 | Новые prediction forward passes отсутствуют |

21 complete receipts = 14 исходных + 7 recovery02. Из них 20 обслуживают endpoints 1–5; один complete inner 1 fold 6 не делает внешний fold 6 завершённым. Два timing-only pilots по 2 эпохи не входят в 21 и не использованы как научные checkpoints.

Recovery02 добавил: outer 4 fresh inner 3 (12 эпох, best 4) и собственный outer refit (1 производная эпоха); три outer 5 inner fits (по 9 эпох, best 1) и outer 5 refit (1 производная эпоха); outer 6 inner 1 (9 эпох, best 1). Partial outer 6/inner 2 имеет 6 записанных эпох и отдельный best checkpoint; это незавершённый fit.

Inner cap 48/patience 8 и исходные seeds сохранены. Длительность outer refit выводится из собственных трёх inner receipts. Исходная failed 4-эпохная попытка и recovery01 partial 3-эпохная попытка сохранены отдельно; recovery02 не продолжал их RNG/checkpoint.

Для recovery02 и CPU-агрегации отдельно наблюдались created bootstrap returncode и native ownership/cleanup. Actual worker exit code отдельно не измерялся; его нельзя выдавать за непосредственно наблюдённый код. Complete выходы и их exact manifest проверены после bootstrap exit 0 и cleanup там, где unit завершился.
