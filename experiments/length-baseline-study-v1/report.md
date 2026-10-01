# Только длина: принято с ограничениями

Статус: **accepted_with_limits**. 426 случаев / 72 семьи, неизменные десять внешних folds. Все 3640 fits завершены на CPU за 28.246 секунд при hard cap900s; все OpenMP/BLAS pools имели один поток. Кандидаты выбирались по mean inner family logloss, без outer выбора. Reserved validation8 не использовался.

Старое число воспроизведено точно: historical5_417 mean-fold **case** AUROC 0.5940774566. Его pooled **family** AUROC — 0.5694444444. Современный both-family baseline воспроизведён точно: pooled family AUROC 0.6774691358, mean-fold family AUROC 0.6729166667. Вычитание 0.594 из 0.677 не является улучшением одного метода.

Основное наблюдение в фиксированном одинаковом протоколе: длина prompt даёт более высокий точечный результат, чем длина response. Response-family 0.564815, prompt-family 0.681327, обе длины 0.677469. Добавление response к prompt не улучшает точечный результат. Это описательное наблюдение exposed корпуса, не причинный вывод и не доказательство превосходства: парные интервалы включают ноль.

Вложенный поиск не дал повышения pooled family AUROC относительно простого both-family baseline. Logistic — 0.665895 / logloss0.648004; MLP — 0.650463 / 0.649241; выбор между ними внутри train — 0.651235 / 0.650694. Качество отдельной конкретной MLP конфигурации не оценивалось на всех outerfolds; сравниваются стратегии вложенного выбора.

## Контролируемые фиксированные варианты

Все: 426/72, frozen10, log1p, train zscore (SD floor1e-3, clip±20), liblinear C1. Family: средние преобразованных case features, одна метка/семья, probability broadcast. Equal-family cases: case weight1/countfamily и weighted scaling; family score mean probabilities. Unweighted cases: weight1, обычный case scaling. Эти методы отличаются также агрегированием и регуляризацией.

| Признаки / train unit | pooled family AUROC [95% CI] | family logloss [95% CI] | mean-fold family AUROC | pooled case AUROC | mean-fold case AUROC |
|---|---:|---:|---:|---:|---:|
| fixed_response_family | 0.564815 [0.4275, 0.6983] | 0.695373 [0.6518, 0.7408] | 0.622917 | 0.563562 | 0.626838 |
| fixed_response_case_equal_family | 0.564043 [0.4274, 0.6991] | 0.693616 [0.6546, 0.7341] | 0.622917 | 0.553896 | 0.597882 |
| fixed_response_case_unweighted | 0.569444 [0.4305, 0.7006] | 0.693086 [0.6526, 0.7351] | 0.622917 | 0.555748 | 0.597882 |
| fixed_prompt_family | 0.681327 [0.5540, 0.7964] | 0.643306 [0.5760, 0.7127] | 0.664583 | 0.678431 | 0.664511 |
| fixed_prompt_case_equal_family | 0.682099 [0.5548, 0.7979] | 0.643079 [0.5826, 0.7044] | 0.664583 | 0.669944 | 0.662197 |
| fixed_prompt_case_unweighted | 0.682099 [0.5555, 0.7986] | 0.642172 [0.5773, 0.7076] | 0.664583 | 0.669723 | 0.662197 |
| fixed_both_family | 0.677469 [0.5455, 0.7963] | 0.652823 [0.5826, 0.7301] | 0.672917 | 0.675322 | 0.672844 |
| fixed_both_case_equal_family | 0.676698 [0.5440, 0.7940] | 0.651522 [0.5878, 0.7205] | 0.672917 | 0.665778 | 0.653509 |
| fixed_both_case_unweighted | 0.677469 [0.5455, 0.7963] | 0.650849 [0.5833, 0.7244] | 0.672917 | 0.665006 | 0.653171 |

## Контроли и вложенный подбор

Historical5 — отдельный seed42 протокол, reserve20%; oldreserve10 — те же outer test families, reserve20%. Основной frozen10 reserve12% не менялся. Matched417 — отдельный refit при прежних outer/train family memberships.

| Вариант | pooled family AUROC [95% CI] | family logloss [95% CI] | mean-fold family AUROC | pooled case AUROC | mean-fold case AUROC |
|---|---:|---:|---:|---:|---:|
| control_response_case_unweighted_scale0_lbfgs | 0.569444 [0.4305, 0.7006] | 0.693025 [0.6528, 0.7348] | 0.622917 | 0.555527 | 0.597882 |
| control_both_family_scale0_lbfgs | 0.666667 [0.5301, 0.7878] | 0.658739 [0.6052, 0.7162] | 0.654167 | 0.665138 | 0.654094 |
| control_response_case_unweighted_scale0_liblinear | 0.567130 [0.4259, 0.7006] | 0.689836 [0.6709, 0.7096] | 0.622917 | 0.551846 | 0.597882 |
| control_both_family_scale0_liblinear | 0.604167 [0.4684, 0.7384] | 0.677666 [0.6575, 0.6979] | 0.641667 | 0.600375 | 0.638913 |
| control_response_case_unweighted_scale1_lbfgs | 0.569444 [0.4305, 0.7006] | 0.693109 [0.6527, 0.7351] | 0.622917 | 0.555594 | 0.597882 |
| control_both_family_scale1_lbfgs | 0.673611 [0.5424, 0.7925] | 0.652930 [0.5828, 0.7301] | 0.672917 | 0.671355 | 0.672844 |
| matched417_response_case_unweighted | 0.572531 [0.4336, 0.7037] | 0.693446 [0.6476, 0.7403] | 0.622917 | 0.562934 | 0.603358 |
| matched417_both_family | 0.682870 [0.5517, 0.7994] | 0.651049 [0.5798, 0.7286] | 0.689583 | 0.686445 | 0.692139 |
| historical5_417 | 0.569444 [0.4344, 0.7037] | 0.689322 [0.6535, 0.7265] | 0.597449 | 0.558690 | 0.594077 |
| historical5_426 | 0.564043 [0.4274, 0.7006] | 0.691382 [0.6578, 0.7263] | 0.597449 | 0.550909 | 0.589521 |
| oldreserve10_426 | 0.577932 [0.4421, 0.7114] | 0.693013 [0.6507, 0.7368] | 0.622917 | 0.563419 | 0.597882 |
| nested_logistic | 0.665895 [0.5332, 0.7824] | 0.648004 [0.5850, 0.7161] | 0.633333 | 0.657798 | 0.638381 |
| nested_mlp | 0.650463 [0.5254, 0.7678] | 0.649241 [0.5601, 0.7438] | 0.645833 | 0.653918 | 0.650761 |
| nested_overall | 0.651235 [0.5255, 0.7693] | 0.650694 [0.5631, 0.7428] | 0.645833 | 0.655075 | 0.650500 |

При одинаковом frozen10 both-family: 417 случаев AUROC0.682870 против426 0.677469. Покрытие корпуса не объясняет повышения исторического результата: этот контроль меняет одновременно train cases и test-family averaging. Reserve20%/12% меняет и размер, и конкретный состав train; solver меняет штраф intercept; scale меняет penalty geometry и clipping. Поэтому таблица объясняет различия полных методов, а не изолированные причинные эффекты факторов.

Результат response-case unscaled lbfgs: old5/417 mean-fold case0.594077; old5/426 0.589521; old10/426 reserve20% 0.597882; frozen10/426 reserve12% 0.597882. На frozen10 scaling/solver сохраняют mean-fold case AUROC0.597882. Переход к familymean response даёт mean-fold family0.622917; добавление prompt —0.672917. Крупнейшее контролируемое различие связано с наличием prompt length, но никакого causal claim здесь нет.

Наибольшая точечная fixed AUROC среди основных426 arms —0.682099 у prompt case_equal_family и case_unweighted; минимальный fixed logloss0.642172 у prompt case_unweighted. Это **posthoc максимум**, не результат честного выбора по outer test. Простой prompt-family даёт0.681327/logloss0.643306; достаточный практический baseline по наблюдению, но его подтверждение требует новых независимых данных.

## Выбранные внутри train настройки MLP

| Outer fold | Длина | hidden | lr | epochs | mean inner family logloss |
|---|---|---:|---:|---:|---:|
| 1 | prompt | 8 | 0.003 | 50 | 0.660695 |
| 2 | both | 4 | 0.03 | 50 | 0.644759 |
| 3 | prompt | 8 | 0.03 | 50 | 0.637357 |
| 4 | both | 8 | 0.003 | 200 | 0.617322 |
| 5 | prompt | 8 | 0.003 | 50 | 0.623999 |
| 6 | both | 4 | 0.03 | 50 | 0.604403 |
| 7 | both | 8 | 0.03 | 50 | 0.592459 |
| 8 | both | 4 | 0.03 | 50 | 0.599367 |
| 9 | both | 4 | 0.03 | 50 | 0.634190 |
| 10 | both | 4 | 0.03 | 50 | 0.603749 |

Самая частая MLP настройка — обе длины, hidden4, lr0.03, 50epochs (5/10 folds). Единой выбранной настройки на весь корпус нет. Две стратегии MLP/overall не улучшают основной AUROC; сравнение разного числа эпох и lr было выполнено, но не установило преимущества более долгого обучения. Logistic обычно выбирает log1p+square/C100 (8/10), остальные2 выбирают prompt/log1p/C1. Overall выбирает MLP9/10 и logistic1/10.

## Полнота, интервалы и ограничения

Все 23 стратегии имеют полные OOF; 20 стандартных десятиfold вариантов, два исторических пятиfold контроля, один дополнительный десятиfold reserve-контроль. Полные pooled/mean-fold family/case AUROC, logloss, AP, Brier, balanced_accuracy@.5 и family CI доступны в `metrics.csv` и `result.json`. Каждый familyCI рассчитан из2000 stratified draws с равным весом семей. Paired delta vs fixed_both_family для prompt-family: AUROC[-0.031636,0.040123], logloss[-0.023915,0.004453]; для nestedlogistic: AUROC[-0.084877,0.053241], logloss[-0.042108,0.041271]; для MLP: AUROC[-0.115741,0.050154], logloss[-0.059927,0.061618]. Все эти интервалы включают ноль.

CI условны на готовых OOF, не включают retraining/tuning uncertainty, историческое использование corpus/folds и множественный выбор. Pooled AUROC содержит сравнения между folds; mean-fold AUROC оценивает ranking внутри folds. Case metrics вторичны: repeated family labels и broadcast predictions у family модели увеличивают вес больших семей. Один seed42 не проверяет seed stability. Предсказательная связь не доказывает причинность.

Приватные ignored `.runtime`: length table, memberships, folds, all inner predictions, scaler receipts, выбранные настройки, case OOF. Public документы содержат только агрегаты, конфигурации и hashes. Ни geometry, ни output metrics, ни текст не вошли в fit. Dataset, labels, final test и другие ветки не изменялись.

Независимая проверка завершена: [ACCEPTWITHLIMITS](final-independent-review.md). Главный чат принял сохранённые агрегаты и описательные выводы с перечисленными ограничениями; замечания рецензента переданы пользователю до принятия. [Запись принятия и поправка к provenance](acceptance.md) фиксирует проверенный результат и неизменность научного кода/метрик. Новых fits при завершении не выполнялось.
