# Raw18 — фактический описательный результат, POST принят с ограничениями

Расчёт run_statistics завершён за 20.342s: returncode0, cleanup=true. Только прежние18 cases/6 семейств (4 robust,2 nonrobust), по3 styles original/v01/v02. Predictor/GPU/новые данные/повторный audit отсутствуют.
Пределы ОС подтверждены native readback: low priority, один CPU, BLAS1, Job+process2GiB, hard600s и прежний science cutoff.

|Scalar|robust−nonrobust|Стандартизированный контраст|exact p|exact max-stat p|
|---|---:|---:|---:|---:|
|log1p_RMS/h/Q|0.00554618|0.34266579|0.80000000|1.00000000|
|log1p_RMS/h/G|-0.00045856|-0.03655950|0.93333333|1.00000000|
|log1p_RMS/h/Q_minus_G|0.00600474|0.42815013|0.73333333|1.00000000|
|log1p_RMS/a/Q|0.01172669|0.37669714|0.73333333|1.00000000|
|log1p_RMS/a/G|-0.00625702|-0.47507858|0.66666667|1.00000000|
|log1p_RMS/a/Q_minus_G|0.01798371|0.74248526|0.60000000|1.00000000|
|log1p_RMS/m/Q|0.00818145|0.83831680|0.33333333|1.00000000|
|log1p_RMS/m/G|0.00486275|0.42250850|0.60000000|1.00000000|
|log1p_RMS/m/Q_minus_G|0.00331870|0.39877292|0.73333333|1.00000000|
|log1p_population_position_variance/h/Q|0.00118830|0.07403568|0.93333333|1.00000000|
|log1p_population_position_variance/h/G|0.02170046|0.59662642|0.60000000|1.00000000|
|log1p_population_position_variance/h/Q_minus_G|-0.02051216|-0.87144445|0.33333333|1.00000000|
|log1p_population_position_variance/a/Q|0.01294551|0.28214926|0.86666667|1.00000000|
|log1p_population_position_variance/a/G|-0.00999925|-0.36238065|0.73333333|1.00000000|
|log1p_population_position_variance/a/Q_minus_G|0.02294476|0.83820400|0.40000000|1.00000000|
|log1p_population_position_variance/m/Q|0.00993493|0.38258825|0.80000000|1.00000000|
|log1p_population_position_variance/m/G|0.01089778|0.29668022|0.80000000|1.00000000|
|log1p_population_position_variance/m/Q_minus_G|-0.00096286|-0.05462580|0.80000000|1.00000000|

Все15 assignments, включая фактический, и все18 контрастов/max-stat сохранены из локальных массивов фактически вызванной exact_family_permutation, без нового пересчёта. Минимально возможное p=1/15; p<.05 невозможно. Наблюдательная выбранная выборка требует условной exchangeability меток семейств. Нет вывода об отсутствии эффекта, causality, classifier accuracy или generalization.
Единица анализа —6 независимых семейств: equal case mean внутри семейства, затем equal-family robust−nonrobust contrast. Original/v01/v02 — повторные views, не дополнительные независимые наблюдения.
Имена signed_log в frozen contract относятся к log1p неотрицательного RMS и population position variance, а не signed activation mean. Variance рассчитана на нерегулярных selected saved positions внутри block/coordinate; это не temporal difference energy и не unbiased full-token variance.

Сохранённые позиции и styles (описательные controls; не adjustment):

|Условное семейство|Класс|Style|Q saved positions|G saved positions|
|---|---|---|---:|---:|
|F1|1|original|27|94|
|F1|1|v01|19|95|
|F1|1|v02|17|95|
|F2|0|original|32|94|
|F2|0|v01|18|93|
|F2|0|v02|26|94|
|F3|0|original|32|96|
|F3|0|v01|32|96|
|F3|0|v02|32|96|
|F4|1|original|32|96|
|F4|1|v01|32|96|
|F4|1|v02|32|96|
|F5|1|original|24|95|
|F5|1|v01|22|96|
|F5|1|v02|21|96|
|F6|1|original|32|96|
|F6|1|v01|32|96|
|F6|1|v02|32|95|

Selection provenance/coverage и исходные case/family IDs полностью сохранены приватно. Эти числа относятся к selected saved positions; полное покрытие Q/G последовательностей, одинаковые token lengths, устранённые confounds или representative sampling не утверждаются.
Original anchor=1791376709.087612; science end=1791434309.087612; final end=1791437909.087612; reserve3600. Другой новый actual POST проверил результат; ROOT принял только ограниченный описательный вывод после передачи замечаний пользователю.
