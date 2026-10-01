# Независимая проверка до запуска: length-baseline-study-v1

**Вердикт: APPROVEWITHLIMITS.** Научных блокеров в проверенном коде и данных не обнаружено. Допуск относится только к описанной серии, без расширения кандидатов, повторных запусков после просмотра outer metrics или изменения frozen membership. Фактическое обучение и оценка не запускались.

Проверен нейтральный пакет SHA256 `bc5259f32d81d0ddcd011d263c8ab15b52641c44068daa282db84d6af584744c`. Все четыре code hashes, private data hash и control-splits hash совпадают с пакетом. Старые review и выводы не читались. Использован навык aimo-review; помощники не создавались.

## Условия исполнения до первого fit

1. Использовать `C:/Dev/AIMO-Interpretability-Challenge-2026/.venv/Scripts/python.exe`: проверены Python 3.13.5, NumPy 2.5.1, sklearn 1.8.0, SciPy 1.18.0; MLP.fit поддерживает sample_weight. Системный C:/Python313/python.exe не содержит sklearn.
2. Запускать action `launch` с точным reviewed packet hash из cwd `C:/Dev/AIMO-length-baseline-study`. Только launch оборачивает worker в subprocess timeout=900 секунд; прямой run имеет лишь кооперативные проверки 890 секунд между fits/bootstrap batches. Время одного fit кооперативно не прерывается. При timeout остановиться и сохранить failure; не переносить остаток серии в новый бюджет.
3. Задать OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1 в родительском окружении **до старта Python**. При обычном импорте support задаёт их слишком поздно: фактически обнаружены pools с 12 threads. Повторная проверка без fit с заранее заданным окружением подтвердила все три loaded OpenMP/BLAS pools по одному потоку. Это устраняет проблему без изменения reviewed code hashes.
4. Не превращать ограничения атрибуции ниже в причинные выводы. Если целью станет чистая оценка отдельного фактора reserve или training-only corpus coverage, потребуется новый заранее заданный контроль и обновлённый пакет до его запуска.

Если эти условия нарушены, допуск данной проверки не действует. Изменение кода, данных, splits либо кандидатной сетки также отменяет hash-based допуск; результат нельзя считать проверенным по этому отчёту.

## Проверенные факты

- 426 уникальных case IDs, 72 семьи, 36 положительных/36 отрицательных семей; метка едина внутри каждой семьи. Токеновые длины положительные целые. Все 426 metadata hashes, source hashes и обе длины совпали с подготовленным length-data. Membership, labels, response lengths, primary folds и prior417 exact совпали с source freeze SHA256 `ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475`.
- Frozen10 содержит ровно 72 уникальных OOF семьи. Каждый fold покрывает все семьи и имеет непересекающиеся train/validation/test: train56/57, validation8, test7/8. Все 30 внутренних folds целиком внутри исходного train, без reserved validation/outer test, и содержат обе метки. Prior417 сохраняет все72 семьи. Historical5 и old_reserve10 проверены отдельно, frozen10 не подменяются.
- Признаки: response/prompt token counts, фиксированные raw/log1p/log1p+square. Для family модели усредняются преобразованные case features; для case моделей family score — средняя вероятность. Case_equal_family имеет total weight1 на семью, включая train-only weighted scaling. Model/scaler fit использует только train.
- 90 logistic и 24 MLP кандидата. Inner selection — минимальная средняя family logloss по трём folds, deterministic order ties; outer labels/scores не участвуют. Фактически на полном original train refit получают **только победители** nested_logistic/nested_mlp/nested_overall. Фраза пакета “each candidate refit” неточна; её нельзя повторять в описании выполненного метода. Все кандидаты fit только на трёх inner-train subsets.
- MLP: family-only, hidden4/8, tanh, Adam full batch, lr.003/.03, epochs50/200, alpha.01, seed42. По проверенному sklearn source early stopping выключен, n_iter_no_change больше epoch cap: epochs являются фиксированным ресурсом кандидата, а не выбором по outer test. Epoch-cap ConvergenceWarning ожидаем; receipt iterations нужно сверить после серии. Logistic nonconvergence и nonfinite prediction останавливают серию.
- AUROC с ties, AP с threshold ties и logloss совпали со sklearn в checks без fit. Primary pooled family AUROC/logloss; pooled case и mean-fold case/family metrics отдельно. Bootstrap — 2000 stratified family draws, paired primary deltas относительно fixed_both_family на тех же семейных индексах. Private attempts сохраняют inner predictions, train/test family IDs и receipts; OOF/fold IDs сохраняются отдельно.
- Статический полный план — 3640 fits: 3420 inner, 30 selected refits, 190 fixed/control fits. Это ниже заявленных3800. Длительность60–300 секунд остаётся оценкой, не измерением. До проверки attempts/oof/selections/failure/hard-timeout отсутствовали. Pilot/realfits не выполнялись.

## Пределы интерпретации

- Это exploratory анализ ранее экспонированного корпуса, не независимое подтверждение. Изучается предсказательная связь length с существующей historical family robustness; причинность, устойчивость на новом корпусе и отсутствие содержательных confounders не установлены.
- Старое значение mean-fold CASE AUROC и pooled FAMILY AUROC нельзя вычитать как улучшение одного метода. Единица, aggregation, data membership, features и training protocol различаются. Важны отдельно приведённые метрики каждого arm.
- old_reserve10 и frozen10 имеют одинаковые outer test families, но их train sets не вложены: symmetric differences9/7/5/5/5/5/5/5/5/5 семей. Сравнение20% и12% reserve оценивает одновременно долю и конкретный состав train; чистый эффект размера train не изолирован. Historical5 меняет также outer partition и размер train. Атрибуция является описательной и зависит от порядка сравнений.
- case_unweighted против case_equal_family меняет не только относительные family weights, но total sample-weight mass и, при том же C, эффективную силу регуляризации; scaler moments также различаются. family versus case меняет агрегирование признаков и цель fit. Эти сравнения допустимы как различия полных заданных методов.
- lbfgs versus liblinear включает отличие regularization intercept; scaling влияет также на penalty geometry и clipping. Delta нельзя приписывать только численной оптимизации solver.
- 417 versus426 retrain изменяет case membership в train **и в test-family averaging**. Это эффект покрытия корпуса в целом, а не изолированный эффект добавления training cases. Обе версии содержат те же72 семьи.
- Conditional bootstrap intervals относятся к фиксированным OOF predictions с равным весом семей. Они не покрывают неопределённость переобучения, выбора сетки/метода, корреляцию обученных folds или множественные сравнения. Pooled OOF AUROC включает cross-fold ranking; mean-fold метрика должна оставаться отдельной. Нельзя выбирать “лучший” fixed arm по outer AUROC и затем представлять его обычный CI как подтверждение превосходства. Nested selection уменьшает outer leakage, но не устраняет историческое использование корпуса.

## Приёмка после запуска

Новый независимый reviewer должен проверить фактические code/data hashes, wall limit, actual fit count, no retry, family/OOF coverage, exact chosen configs, train-only scaler receipts, MLP epoch counts, finite outputs, метрики и family/paired CI из приватных predictions. Проверить, что публичные артефакты не содержат memberships, case/family IDs, raw predictions или сырых логов. До этой проверки результаты остаются pending review.
