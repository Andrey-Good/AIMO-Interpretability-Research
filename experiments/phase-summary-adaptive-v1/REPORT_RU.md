# Выполнение десяти сохранённых гипотез

Все десять гипотез выполнены. Четыре сохранены по заранее заданному внутреннему порогу; шесть отклонены. Итоговая процедура выбора по собственным внутренним folds дала внешний family logloss **0,768883** и AUROC **0,621914**. Это хуже по точечной оценке, чем прежняя модель длины (0,650518; 0,679012). Внутренний выигрыш четырёх кандидатов не является свидетельством внешнего улучшения.

Статус: **ACCEPT_WITH_LIMITS**, принят после новой независимой [POST-проверки](final-independent-review.md); замечания переданы пользователю до принятия. Это отдельное исследовательское продолжение после просмотра результатов исходной серии; гипотезы и двадцать прежних proposer/critic записей были заморожены до прежнего global quality closure и раскрытия агрегированной внешней оценки по сохранённому workflow. Старые запечатанные refits/probabilities уже существовали раньше: это не утверждение «до любого старого inference». Исчерпывающей forensic записи всех человеческих и внешних чтений нет. Новых гипотез, поиска по внешним метрикам или изменений сохранённых параметров не было.

## Данные, единица анализа и сопоставимость

Те же 426 EOS-примеров, 72 семьи (36/36), десять внешних family folds и неизменные метки. SHA входной заморозки: `ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475`. Ни одна семья внешнего test не попадает в обучение или внутреннюю проверку своего fold. Каждый case получает ровно один внешний прогноз.

Основная единица анализа — семья: вероятности всех её cases усредняются арифметически, затем считаются метрики 72 семей. Pooled 426-row и невзвешенное среднее десяти fold-метрик приведены отдельно в [full_metrics.csv](full_metrics.csv); они не заменяют основную оценку. BCE в обучении имеет равный суммарный вес семьи, но это средний case loss, а критерий выбора — logloss усреднённой family probability. Эти два критерия различаются.

Каналы Q/R/A/G и все 36 блоков сохранены. Geometry — 13 геометрических величин на блок, h — 4096 координат residual stream после attention/MLP до финальной глобальной нормировки. Статистики mean, M2 и variance=M2/(n−1) различаются; n=0 означает пропуск. G отсутствует во всех 426 cases. Равные h/geometry counts не дублируются. Counts/missingness/log-length covariates совпадают в соответствующих сравниваемых руках; M2 всё ещё масштабируется с длиной. Отсутствие явного length input не гарантирует отсутствие её косвенного сигнала.

Train-only семейно взвешенные scaling/imputation, signed-log, clipping и learned compression сохранены из исходной серии. GRU идёт вдоль decoder blocks, не вдоль токенов. Старые prepared/cache arrays использованы только для чтения, без новой выгрузки и копирования.

## Модели и замороженное правило выбора

Для каждого внешнего fold три собственных внутренних family folds (seed 1042; training seeds 43/44/45). Только одна сохранённая гипотеза на fold. AdamW, batch 16, dropout 0,1; остальные точные параметры и единственное изменение — в [hypotheses.csv](hypotheses.csv). Диагностический минимум 80 эпох, cap 400, patience 50, настоящий LR warmup 10, ReduceLR patience 20/factor 0,5, best checkpoint допустим с эпохи 1. После stop восстанавливается best.

Keep строго при новом pooled-inner-family logloss меньше собственного сохранённого base на более чем 1e−4. Отклонённый кандидат исключается. Финальный собственный winner выбирается по внутреннему logloss среди 38 старых fixed candidates, собственного более долгого diagnostic и нового кандидата только при keep. Эти одинаковые правила применены ко всем десяти folds. Все десять winner configs, epochs и LR replay заморожены до чтения старых внешних probabilities и новых outer refits. Epochs refit — median лучших inner epochs; LR — покоординатный во времени median трёх inner trajectories, с удержанием последнего значения коротких traces. Outer test не выбирает epochs или настройки.

| Fold | Base | Единственное изменение | Inner ΔLL (base−new) | Решение | Refit epochs | Источник внешнего прогноза |
|---:|---|---|---:|---|---:|---|
| 1 | m2_h | lr: 0.001 → 0.0003 | -0.067219 | discard | 10 | exact_fixed_reuse |
| 2 | m2_geometry | weight_decay: 0.01 → 0.1 | -0.050837 | discard | 96 | exact_fixed_reuse |
| 3 | m2_geometry | hidden: 16 → 8 | 0.000492 | keep | 50 | new_saved_hypothesis_refit |
| 4 | m2_geometry | hidden: 16 → 8 | -0.009044 | discard | 28 | exact_fixed_reuse |
| 5 | m2_geometry | hidden: 16 → 8 | -0.006942 | discard | 45 | exact_fixed_reuse |
| 6 | m2_h | lr: 0.001 → 0.0003 | -0.008471 | discard | 10 | exact_fixed_reuse |
| 7 | m2_h | lr: 0.001 → 0.0003 | 0.006583 | keep | 22 | new_saved_hypothesis_refit |
| 8 | raw_geometry_gru | weight_decay: 0.01 → 0.1 | -0.001702 | discard | 47 | exact_fixed_reuse |
| 9 | raw_geometry_gru | hidden: 16 → 8 | 0.003639 | keep | 66 | new_saved_hypothesis_refit |
| 10 | variance_geometry | hidden: 16 → 8 | 0.009434 | keep | 44 | new_saved_hypothesis_refit |

Шесть внешних прогнозов использованы повторно с точно совпадающими effective config, epochs, LR schedule, seed 42, train cases и происхождением. Проверены побитно идентичные floating-point probabilities и старые attempt IDs. Реальное происхождение training code проверено по архиву `fixed-frozen-source/research` и исходным fit identities; текущая старая обвязка позже менялась и не подменяла этот архив. Четыре новых refits относятся к сохранённым keep-гипотезам folds 3, 7, 9, 10. Неизменная запись `continuation_new_refit` в алгоритмическом receipt — общее название нового refit, а не отдельная новая гипотеза. Старые fixed-модели повторно не обучались.

## Фактические внешние результаты

| Модель | Family logloss ↓ | Family AUROC ↑ | AP | Brier ↓ |
|---|---:|---:|---:|---:|
| saved10_foldlocal_adaptive_algorithm | 0.768883 | 0.621914 | 0.595881 | 0.263426 |
| old_length | 0.650518 | 0.679012 | 0.627328 | 0.229111 |
| rich_counts | 0.665208 | 0.645062 | 0.599728 | 0.235798 |
| rich_counts_mlp | 0.652626 | 0.670525 | 0.646299 | 0.224174 |
| raw_h_mlp | 0.613912 | 0.696759 | 0.616990 | 0.212723 |

raw_h_mlp — описательный comparator: постфактум минимум logloss среди прежних 38 fixed endpoints. Он не был unbiased заранее выбранной контрольной моделью и не участвовал в новой настройке. Его старые запечатанные probabilities прочитаны после закрытия всех новых выборов. Исходные result.json и private-matched-oof.json не переписаны; этот дополнительный comparator находится в таблицах и actual-summary.json.

| Comparator | ΔLL (comparator−algorithm), плюс лучше | 95% CI | ΔAUROC | 95% CI |
|---|---:|---|---:|---|
| old_length | -0.118365 | [-0.275898, 0.025938] | -0.057099 | [-0.172840, 0.052469] |
| rich_counts | -0.103675 | [-0.252110, 0.032954] | -0.023148 | [-0.138889, 0.087963] |
| rich_counts_mlp | -0.116257 | [-0.231042, -0.006597] | -0.048611 | [-0.146624, 0.049402] |
| raw_h_mlp | -0.154971 | [-0.307189, -0.020358] | -0.074846 | [-0.185185, 0.027778] |

CI: 2000 парных bootstrap draws с class-stratified resampling семей, seed 104004, те же family IDs и probabilities во всех руках. Это точечные условные интервалы для уже полученного OOF, без поправки на множественные сравнения и неопределённость повторного обучения. Для old_length/rich_counts CI ΔLL включает ноль. Для rich_counts_mlp CI ΔLL отрицателен, что даёт номинальный условный сигнал ухудшения, но не универсальное доказательство проигрыша. Сравнение с posthoc raw_h_mlp ещё ограничено его прежним выбором среди 38. Предсказательная связь не доказывает причинность.

## Обучение, остановки и ресурсы

Все **34 новые попытки завершены**: 30 inner + 4 refit; неудачных новых fits нет. Все 30 inner остановлены как validation_plateau; 4 refits — refit_inner_derived_epochs. Диапазон inner epochs 80–165; cap 400 не достигнут. Validation plateau означает отсутствие улучшения по заданному patience, не сходимость train loss. Независимо проверено восстановление best weights: все 30 best.pt совпали с сохранённым best_model в последнем checkpoint; четыре refit best.pt — с последними refit tensors. Отдельные признаки train plateau, tail-overfit heuristic, лучшие и последние loss сохранены в [training_summary.csv](training_summary.csv); эвристика не доказывает наличие или отсутствие переобучения.

Сумма фактического времени fits 383.456 s; защищённая серия 623.612 s, включая проверки, повторное использование и агрегацию. Максимальный reserved GPU memory 1024.0 MiB; минимальный наблюдаемый free GPU 6074.0 MiB. Резерв 2500 MiB соблюдён, чужие процессы не затрагивались.

Новый независимый 4-часовой бюджет: anchor 1791176024.167254, deadline 1791190424.167254, automatic_extension=false, hard final reserve 3600 s. Windows JobObject: suspended child назначен до resume, membership подтверждён, завершение returncode 0 и cleanup подтверждены. Старый 12-часовой budget и принятый study не изменены. Пользовательского STOP или бюджетной остановки не было. После завершения обучения новых fits не запускали.

## Кривые и сохранённые материалы

Каждый график показывает среднее по трём перекрывающимся inner runs собственного fold на общем диапазоне эпох; N=3 в каждой точке. Это диагностические train/inner-validation кривые, не внешний OOF. Индивидуальные полные traces (включая более длинные хвосты), LR, метрики, checkpoint/optimizer/RNG, probabilities и fold IDs сохранены приватно. Разнородные конфигурации разных folds не объединены в одну модельную кривую.

![Fold 1: inner diagnostics](curves/fold01.png)

[CSV fold 1](curves/fold01.csv)

![Fold 2: inner diagnostics](curves/fold02.png)

[CSV fold 2](curves/fold02.csv)

![Fold 3: inner diagnostics](curves/fold03.png)

[CSV fold 3](curves/fold03.csv)

![Fold 4: inner diagnostics](curves/fold04.png)

[CSV fold 4](curves/fold04.csv)

![Fold 5: inner diagnostics](curves/fold05.png)

[CSV fold 5](curves/fold05.csv)

![Fold 6: inner diagnostics](curves/fold06.png)

[CSV fold 6](curves/fold06.csv)

![Fold 7: inner diagnostics](curves/fold07.png)

[CSV fold 7](curves/fold07.csv)

![Fold 8: inner diagnostics](curves/fold08.png)

[CSV fold 8](curves/fold08.csv)

![Fold 9: inner diagnostics](curves/fold09.png)

[CSV fold 9](curves/fold09.csv)

![Fold 10: inner diagnostics](curves/fold10.png)

[CSV fold 10](curves/fold10.csv)

Код: [features](../../research/phase_adaptive_features.py), [predictor](../../research/phase_adaptive_predictor.py), [experiment](../../research/phase_adaptive_experiment.py), [support](../../research/phase_adaptive_support.py). Версии файлов, входов, proposals, source reuse, fit identities и все результаты связаны SHA в приватном нейтральном POST-пакете. Публичные артефакты не содержат case/family IDs, меток, сырых H5, activation cache или probabilities.

## Границы вывода

Десять сохранённых moves исчерпаны. Четыре внутренних keep не улучшили общую внешнюю точечную оценку. Серия остаётся exploratory posthoc continuation на ранее использованном fixed test; интервалы условные и непоправленные, refit uncertainty не оценена. Ни causal effect, ни надёжное преимущество фазовых сводок над длиной здесь не установлены. Научные параметры после новых результатов не менялись. Новая отдельная POST-проверка независимо воспроизвела метрики и четыре CI, проверила 34 fits, четыре keep/шесть discard, шесть побитных reuses, checkpoint restoration, source archive и неизменность 2210 старых reference files. Результат принят с перечисленными ограничениями; итоговый commit локальный, без публикации приватных материалов.
