# Независимая итоговая проверка activation-differences-study-v1

Вердикт: **PASS для расчётов и ограниченных exploratory выводов; FIX для публичной интерпретации G-моделей.**
Новых обучений, GPU-запусков, изменений кода/меток/разбиений и полного повторного H5-аудита не выполнялось.
Предыдущие рецензии и интерпретации других опытов не читались.

## Проверенные свидетельства

- SHA256 neutral-post-review-packet.json: 98bcda30d15cc65d51317204d1d8908273f831e0e9bcaea81c598f7ee377d170.
- Все 3 actual code hashes, 3 source snapshot hashes, 27 artifact hashes и ready.csv input hash совпали.
- Хеши provenance source files и двух fold OOF источников совпали; исторические неизвестные поля не заполнены предположениями.
- 417 случаев / 72 семейства; классы 36/36. Все варианты семьи имеют одну метку и один outer test fold.
- 10 folds: train/inner-val/test попарно раздельны и покрывают 72 семьи; каждая семья ровно один раз в test; оба класса в каждой части.
- OOF: 1512 уникальных family×head строк = 72×21, корректные labels/folds и полное покрытие.
- Constant равен prevalence только existing train каждого fold; pooled AUROC 0.4320987654 и mean-fold 0.5 корректны.
- Пересчёт всех pooled AUROC/logloss/AP/Brier/BA и mean-fold AUROC дал максимальное расхождение 0.
- Четыре выбранных actual train-only transforms (INT fold1, ALL fold10, INT_noG fold10, EALL fold1) точно совпали с сохранёнными state.
- Код обучает median/missing flags/constant removal/mean/SD/block scaling/products только на existing train; inner-val не участвует.
- Проверены средние/finite counts/any-case-missing выбранных признаков для трёх семей с 5/6 случаями, включая raw-bearing семью; совпали.
- Независимый пересчёт s01/s13/s15: effects расхождение <=6.7e-16, 4999 permutation p и 2000 bootstrap CI совпали точно.
- BY с m=24 пересчитан: все q=1, расхождение 0, открытий при q<0.05 нет.
- Paired 2000-bootstrap CI LV−L, ALL−L, ELO−EL воспроизведены точно; пары и class-stratified family resamples корректны.
- Все 12 combination-family-scatter records проверены: 72 семейные строки, компоненты, pooled median centered products, fixed sign regimes совпадают.
- 24 scalar tests / 12 combinations / 20 heads / 200 fits имеются; descriptive catalogue содержит 51178 features.
- Сохранённые extraction records: raw=18 случаев/6 семей; max phase energy identity discrepancy 0.000101864, max raw geometry discrepancy 3.5462e-7.
  Это сверка сохранённых свидетельств и кода, не повторное подтверждение всех 417 исходных payloads.

## Основные числа и допустимые выводы

- L: AUROC 0.6620370, logloss 0.6583875.
- LV: AUROC 0.6766975, logloss 0.6503814; LV−L ΔAUROC +0.0146605, CI [-0.0177469, 0.0478395]; Δlogloss -0.0080062, CI [-0.0179551, 0.0026811].
- EL: AUROC 0.6875000, logloss 0.6489838; ELO: 0.6890432 / 0.6485425.
  ELO−EL ΔAUROC +0.0015432, CI [-0.0385802, 0.0408951]; Δlogloss -0.0004413, CI [-0.0119252, 0.0128571].
- ALL: AUROC 0.6458333 / logloss 1.1457850; INT: 0.6265432 / 1.1631336.
- Ни одна из 24 marginal scalar associations не проходит BY. Минимальный p=0.0122 у s15_update_ratio, effect=-0.1863131, standardized=-0.6053, pointwise CI [-0.3319044,-0.0531085], q=1.
- Представленные paired fixed-OOF интервалы не устанавливают добавку O/G/V либо products сверх length в этом корпусе.
- Точечные AUROC около 0.66–0.69 описывают existing exploratory CV исторической метки, а не подтверждённую новую устойчивость или универсальную классификацию.

## FIX: явно раскрыть крайне уверенную ошибку G-моделей

В ALL одна robust семья в fold10 имеет сохранённый p=0. Её sklearn-clipped loss=36.0436534,
то есть 43.6911% общего ALL logloss. Logloss остальных 71 фиксированных OOF строк составляет 0.6542657.
Последнее число — диагностика влияния, не новая метрика опыта и не основание исключить семью.
Для ALL fold10 max |test design|=3319158.84 после block scaling; до scaling один G/Q variance признак достигает |z|=79659812.18.
Сохранённый transform совпадает с фактическим расчётом. Сам по себе finite extreme не доказывает повреждение источника или утечку;
он показывает тяжёлую экстраполяцию и насыщение вероятности. Полноценная диагностика причины по H5 здесь не проводилась.

Добавить в REPORT_RU.md и result.json numerical_caveat следующий смысл:
«G-содержащие модели дают для одной held-out robust семьи вероятность 0; эта строка в ALL составляет 43,69% суммарного logloss.
В fold10 имеются крайне большие standardized test geometry values. Поэтому ухудшение logloss зависит от уверенной ошибки/экстраполяции;
оно не доказывает отсутствия сигнала в geometry. Данные, модели и официальные OOF-метрики сохранены без исключения этой семьи».
Можно дополнить рекомендацией диагностировать source/moments и устойчивое преобразование в отдельном согласованном опыте;
нельзя молча менять preprocessing, удалять строку или перезапускать текущий зарегистрированный метод.

## Ограничения и недопустимые расширения

- Unknown historical assignment/grading/response overlap/timestamp, selection 36+36 из 137 и 15 missing canonical cases ограничивают estimand.
- Неравная variant coverage и collector/limit composition остаются confounding; provenance heads и full-sample residual means не устраняют его.
- Global family permutations дают только marginal reference при exchangeability. BY не чинит корпусный/исторический отбор гипотез.
- Pointwise bootstrap intervals не simultaneous; fixed OOF bootstrap не учитывает refitting, общие training sets CV и выбор метода.
- Early использует первые исходные 256 шагов, но всё ещё зависит от EOS-selected available variants; это не проверка online deployment.
- Raw наблюдается лишь в 2 nonrobust/4 robust семьях: только описание; 12 combinations и карты не имеют confirmatory p-values.
- Агрегация case features до family fit отличается от усреднения case probabilities GRU; межэкспериментальная paired inference недопустима.
- Нельзя утверждать доказанное отсутствие связи, causal mechanism, превосходство лучшего из 20 heads, generalization на 137 семей или новую robustness.
- Существенных ошибок единицы анализа, train/test leakage или расчёта метрик в проверенной части не найдено; core results не признаны invalid.

## Что передать пользователю

«Изучены числовые признаки 417 accepted-EOS ответов, объединённых в 72 независимые семьи по исторической метке.
После BY ни один из 24 заданных scalar tests не даёт подтверждённого отличия. Length baseline AUROC=0.662;
добавка activation/output blocks либо 12 products сверх length представленными интервалами не установлена.
Early baseline AUROC=0.688 и ELO=0.689 практически совпадают. G-модели дополнительно имеют одну крайне уверенную held-out ошибку,
поэтому их высокий logloss нельзя трактовать как доказательство бесполезности geometry. Вывод exploratory и ограничен данным EOS-корпусом».

Приёмка core findings допустима после этой точной правки интерпретации. Новое обучение для приёмки не требуется.

## Выполнение замечания после рецензии

Исполнитель добавил numerical_caveat в REPORT_RU.md/result.json и таблицу findings-table.csv. Вероятность0, большие test z и вклад 43,69% в ALL loss раскрыты. Официальные метрики полного набора не изменены; семья не исключена, fitting/preprocessing не менялись и новых запусков не было. Расчёты приняты в пределах exploratory интерпретации, разрешённой исходным заключением.
