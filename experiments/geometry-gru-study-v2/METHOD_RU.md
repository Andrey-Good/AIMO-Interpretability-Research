# Фактический метод geometry → GRU v2

Серия принята с ограничениями после новой независимой проверки: [final-independent-review.md](final-independent-review.md). Здесь описаны выполненные варианты; исторические более широкие планы не являются фактическим scope.

## Что и где измеряется

r — вход блока перед input layer norm; a — выход attention o_proj; u — промежуточный residual перед post_attention layer norm; m — выход MLP down_proj; h — выход блока. Collector вычислял FP32 dot products и squared norms на реальных состояниях; сырые векторы здесь заново не извлекались. Номера ниже — индексы каналов в коде.

| Индекс | ID | Русское название | Определение |
|---:|---|---|---|
| 0 | `r2` | Энергия входного residual | 〈r,r〉 |
| 1 | `a2` | Энергия attention update | 〈a,a〉 |
| 2 | `m2` | Энергия MLP update | 〈m,m〉 |
| 3 | `ra` | Согласованность residual и attention | 〈r,a〉 |
| 4 | `rm` | Согласованность residual и MLP | 〈r,m〉 |
| 5 | `am` | Согласованность attention и MLP | 〈a,m〉 |
| 6 | `a_plus_m2` | Энергия суммы двух ветвей | 〈a+m,a+m〉 |
| 7 | `h2` | Энергия выхода блока | 〈h,h〉 |
| 8 | `u2` | Энергия промежуточного residual | 〈u,u〉 |
| 9 | `ru` | Связь входа с промежуточным состоянием | 〈r,u〉 |
| 10 | `uh` | Связь промежуточного состояния с выходом | 〈u,h〉 |
| 11 | `rh` | Связь входа с выходом | 〈r,h〉 |
| 12 | `h_minus_r2` | Энергия фактического обновления блока | 〈h−r,h−r〉 |

Это не cosines: масштаб зависит от норм состояний, отрицательные dot products допустимы. Все 36 блоков сохранены. Один token даёт [36,13] → 468 координат в порядке block-major/channel-minor. Для одного канала используются 36 координат, пары — 72, тройки — 108.

a_plus_m2=a2+m2+2am и h_minus_r2=h2+r2−2rh создают алгебраическую избыточность. FP32 rounding даёт небольшие расхождения; реальные u/h сохраняются, а не заменяются формулами. После покоординатного signed-log эти связи не обязаны оставаться линейными.

## Sequence и train-only преобразования

Выполнены только generated geometry sequences, включая все whitespace/service tokens и EOS, все 36 блоков. Маски, truncation, временное усреднение, resampling, padding и TBPTT не применялись. Geometry соответствует состоянию после подачи данного generated token; output metrics относятся к выбору token до подачи, но output stream в этой серии не использовался. Прогноз доступен после полной генерации, а не до ответа.

Фиксированное sign(x)·log1p(abs(x)) → mean/std только из train. Каждый family получает одинаковый вес, cases внутри family — одинаковый вес, tokens внутри case образуют его распределение. Scale floor=1e−3. Raw/learned/L1 standardized coordinates ограничиваются ±20. PCA оценивается по unclipped standardized train covariance; ограничивается ±20 уже результат проекции. Нельзя описывать PCA как fit после общего clipping.

Learned compressor — линейный слой 468→d, совместно обучаемый с GRU, без дополнительной нелинейности. PCA не использует labels. L1 использует только train-family means/labels: liblinear, C=1, max_iter=5000, лимит 32; фактически во всех десяти folds выбрано 3–5 координат. Zero-feature control не возник. Предупреждение deprecated penalty API не отменило L1, что проверено рецензентом в установленной scikit-learn 1.8.0; коэффициенты selector отдельно не сохранялись и не пересчитывались.

## Все 25 стратегий: ID и размерность

| ID в result.json | Модель | Вход и размерность | Обучаемых параметров |
|---|---|---|---:|
| `all_raw468` | GRU: все 468 координат без сжатия | 468 → GRU8 | 11 481 |
| `baseline_geometry` | Длина + геометрия: семейная логистическая регрессия | 938 признаков → logistic | 939 |
| `baseline_length` | Только длина: семейная логистическая регрессия | 2 признака длины → logistic | 3 |
| `l1max32` | GRU: train L1-отбор, лимит 32 | 468 → train L1: фактически 3–5 → GRU8 | 321–369 |
| `learned16` | GRU: обучаемое линейное сжатие до 16 | 468 → linear16 → GRU8 | 8 137 |
| `learned32` | GRU: обучаемое линейное сжатие до 32 | 468 → linear32 → GRU8 | 16 025 |
| `learned64` | GRU: обучаемое линейное сжатие до 64 | 468 → linear64 → GRU8 | 31 801 |
| `nested_learned32` | GRU: learned32, вложенный подбор h/lr/эпох | 468 → linear32 → GRU h8/16/32 | 16 025 / 17 425 / 21 377 |
| `pca32` | GRU: train PCA до 32 | 468 → train PCA32 → GRU8 | 1 017 |
| `pca64` | GRU: train PCA до 64 | 468 → train PCA64 → GRU8 | 1 785 |
| `selected_2channels` | GRU: пара каналов, выбранная внутри fold | 72 → GRU8 | 1 977 |
| `selected_3channels` | GRU: тройка каналов, выбранная внутри fold | 108 → GRU8 | 2 841 |
| `single_a2` | GRU: энергия attention update | 36 → GRU8 | 1 113 |
| `single_a_plus_m2` | GRU: энергия суммы двух ветвей | 36 → GRU8 | 1 113 |
| `single_am` | GRU: согласованность attention и mlp | 36 → GRU8 | 1 113 |
| `single_h2` | GRU: энергия выхода блока | 36 → GRU8 | 1 113 |
| `single_h_minus_r2` | GRU: энергия фактического обновления блока | 36 → GRU8 | 1 113 |
| `single_m2` | GRU: энергия mlp update | 36 → GRU8 | 1 113 |
| `single_r2` | GRU: энергия входного residual | 36 → GRU8 | 1 113 |
| `single_ra` | GRU: согласованность residual и attention | 36 → GRU8 | 1 113 |
| `single_rh` | GRU: связь входа с выходом | 36 → GRU8 | 1 113 |
| `single_rm` | GRU: согласованность residual и mlp | 36 → GRU8 | 1 113 |
| `single_ru` | GRU: связь входа с промежуточным состоянием | 36 → GRU8 | 1 113 |
| `single_u2` | GRU: энергия промежуточного residual | 36 → GRU8 | 1 113 |
| `single_uh` | GRU: связь промежуточного состояния с выходом | 36 → GRU8 | 1 113 |

Для logistic указано число коэффициентов с intercept; train scaler/PCA/L1 не включены в число параметров GRU. Все фиксированные GRU: hidden8, lr0.001, 3 эпохи, seed42. Learned16/32/64 сравниваются с raw при этих одинаковых настройках. Сжатие входа не обязательно уменьшает число параметров: raw468→GRU8 имеет 11 481, learned32→GRU8 — 16 025. Общее линейное представление меняет параметризацию; при d≥3h оно не обязано ограничивать ранг входных gate matrices.

## Оптимизация, baselines и selection

Один полный case — один Adam step, batch1, одна GRU layer, последний hidden → linear logit. BCE coefficients обратно числу variants семьи суммируются одинаково по families, gradient norm clip=1.0. Per-case Adam и clipping не гарантируют равного влияния семей на updates.

Baseline «только длина» использует log1p числа generated и prompt tokens. Baseline «длина + геометрия» использует 468 signed-log means + 468 SD + те же две length covariates: 938 признаков, семейную логистическую регрессию C=1. Train-only scaler этих семейных признаков обучается заново. Это не geometry-only signal.

Дешёвый screening всех 78 пар и 286 троек также включает means/SD выбранных геометрических каналов **и две length covariates**. Он выполняется в трёх family folds только внутри original innertrain; полный GRU получает только sequence выбранных каналов. По два финалиста каждого размера обучаются 3 эпохи, отдельные 8 validation families выбирают одну пару и одну тройку. Screening logistic и полный GRU — разные модели.

Nested learned32: h8/16/32 × lr0.0003/0.001/0.003; k2 все 9 max1 epoch → k3 лучшие 2 max2, checkpoints1/2 → k5 лучший 1 max4, checkpoints1/2/4. Каждая стадия начинает свежие fits внутри original innertrain; выбор по среднему family logloss. Отдельные 8 validation families дают диагностику selected refit, но не выбирают nested параметры. Внешний test не участвует в selection. Выбранная настройка refit на original innertrain с seed42; параметры по fold находятся в REPORT_RU.md.

## Данные, агрегирование и границы вывода

Основной корпус опыта: 426 EOS cases, 72 семейства (36 каждого класса), 417 старых cases + 9 добавленных вариантов тех же семей. Исходный ready snapshot содержал 427 cases с одним исключённым новым случаем; к итоговой проверке ready.csv вырос до 428. Два случая сверх frozen426 не включены в обучение или OOF этой серии. Исторические метки, внешний family fold и исходные innertrain/validation сохранены. Рост корпуса не меняет denominator результата. Matched417 — подмножество текущих прогнозов, с заново усреднёнными семейными вероятностями; это не повтор старых тренировок и не парное сравнение с историческими GRU/LSTM.

Case probabilities усредняются внутри family. Primary — pooled family AUROC и logloss; AP, Brier и balanced accuracy@0.5 — secondary. Mean-fold AUROC/logloss имеют другую агрегацию; case metrics не считают варианты независимыми подтверждающими наблюдениями. Class-stratified paired bootstrap использует 36+36 семей с возвращением, seed93042, 2000 повторов на стратегию и одни и те же draws для baselines.

Все внешние folds ранее просматривались: это exploratory результат на замороженном EOS-корпусе, а не нетронутый финальный тест. Условные 95% интервалы не скорректированы за множественный поиск и выбор лучшего из 25 стратегий; они условны на корпусе, разбиениях и уже обученных моделях. Они не включают всю неопределённость обучения, seed variability и зависимость OOF fit через перекрывающиеся train sets. Парный family bootstrap не заменяет permutation test с повтором всего selection/training pipeline: такой тест не выполнялся. Ранний screening и successive halving могут исключать медленно обучающиеся настройки; размеры k, состав кандидатов и бюджеты эпох менялись вместе. У разных стратегий различаются бюджеты поиска. EOS-selection, версии collector, бюджеты генерации и историческая метка ограничивают переносимость. Предсказательная связь не доказывает причинную важность ветвей модели.

Не выполнялись prompt-only learned32, prompt+generated learned32, output3 GRU, learned8, PCA16 и L1max64. Дополнительные seed142/242 сняты до дальнейших внешних результатов по ресурсным соображениям; выполнен только seed42. Это отсутствующие результаты, а не отрицательные результаты этих вариантов. Устойчивость по seed не оценивалась. После просмотра результатов снятые варианты не добавлялись.

Лучший geometry GRU выбран post-hoc; выигрыша сверх baseline по длине опыт не подтвердил. Это не доказательство бесполезности геометрии и не causal/seed-stability вывод.
