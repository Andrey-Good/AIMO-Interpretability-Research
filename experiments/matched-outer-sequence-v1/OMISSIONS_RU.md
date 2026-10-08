# Пропуски и ограничения выполнения

Статус: **свежий независимый POST завершён; ROOT принял только наблюдаемый частичный результат после передачи замечаний пользователю. Дальнейшее обучение остановлено.**

| Стадия или попытка | Фактический статус | Причина и использование |
|---|---|---|
| Исходный outer 4/inner 3 | Failed, 4 записанные эпохи | Allocation failure; частичный checkpoint исключён из reusable complete fits |
| Recovery01 outer 4/inner 3 | Started partial, 3 эпохи | Guard доступного host commit ниже 512 MiB; не reusable |
| Recovery02 outer 6/inner 2 | Started partial, 6 эпох | Host commit 451121152 B ниже 536870912 B; не reusable; fold 6 не sealed |
| Recovery02 outer 6 inner 3/refit | Не запускались | Unit остановлен на inner 2; нет внешнего endpoint 6 |
| Outer folds 7–10 | Не запускались | Контроллер прекратил серию после guard failure; это не отдельные отрицательные whole-fold admission decisions |
| Secondary weighted mean/logistic/GRU2/GRU4 | Не запускались | Primary 10/10 не достигнут; условие контракта для meta stage не выполнено |
| Retained sparse position audit | Не запускался | Primary 10/10 не достигнут; позиционный stage не начат |
| CPU aggregation внутри recovery02 | Не запускалась | Recovery02 завершилась guard failure до aggregate unit |
| Отдельная CPU saved-prefix aggregation | Выполнена один раз | Отдельное разрешение; 220 случаев / 37 семейств; свежий независимый POST завершён; ROOT принял только частичный результат |
| Дальнейшее GPU-обучение | Не выполняется | Нет подтверждённого дешёвого equivalent fix для меняющегося host commit; ROOT остановил дальнейшее обучение |

После остановки консервативная оценка whole folds 6–10 с точным reuse completed inner 1 fold 6 составляла 30466.4 s при 11732.8 s до work cutoff на момент оценки. Это оценка оставшегося ресурса, не фактическая причина каждого отдельного runtime admission и не обещание полного 10 fold результата.

Наличие кода mean/logistic/GRU2/GRU4 или позиционных бинов не подтверждает их выполнение. Частичный fit, незапущенная стадия, guard termination, fresh POST и отдельная приёмка — разные статусы.
