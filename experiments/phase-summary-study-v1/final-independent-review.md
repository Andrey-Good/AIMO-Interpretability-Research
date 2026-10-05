# Независимая POST-проверка phase-summary-study-v1

**Вердикт: ACCEPT_WITH_LIMITS.** Фактические fixed38 × 10 outer folds и longer30 можно принять как описательный исследовательский результат в границах `REPORT_RU.md` с SHA ниже. Критических ошибок расчёта, обнаруженной семейной утечки или неверной атрибуции fixed результатов к версии кода не найдено. Обязательных исправлений чисел или метода перед приёмкой нет. Адаптивный алгоритм не был исполнен; этот вердикт не принимает его качество или end-to-end reuse.

Проверка выполнена новым независимым исполнителем: прочитаны нейтральный POST packet, фактические источники, настройки, receipts, приватные прогнозы и отчёт. Текстовые PRE reviews и заключения proposer/critic не читались. Обучение, скачивание моделей, изменение меток/разбиений, новые прогнозы или Git commit не выполнялись.

## Что проверено независимо

- Все 426 текущих whole-H5 SHA совпадают с исходным input freeze и preparation receipt; у всех manifest и шести phase payload SHA совпадают. EOS, case/family identity, generated length и prompt length согласованы. Q-mask/generated-roles payload проверены. Подготовленные массивы побайтно по значениям совпадают с исходными H5; все шесть signed-log кэшей пересчитаны для всех 426 случаев и совпали, включая missing и FP32 variance → FP64 log policy. Числа Q/R/A/G в `phase_count_aggregate.csv` согласуются с исходными counts: G отсутствует во всех 426, Q/R/A имеют n>1.
- Freeze содержит 72 семьи, по 36 каждого класса. Проверены все 10 внешних splits и воспроизведены 3 внутренних StratifiedKFold(seed1042) каждого outer-train. Каждая семья принадлежит ровно одному outer-test. Все фактические train/validation IDs в 1678 receipts согласованы с этими splits; пересечения семей train/validation или с собственным outer-test не найдены. Список fitted_families scaler соответствует только train.
- Для всех 38 endpoints присутствуют ровно 426 уникальных OOF case IDs, 72 семьи и все 10 folds: всего 16188 строк. Версии sealed predictions, selection freezes и aggregate OOF совпадают по SHA и содержимому. Проверены все 380 endpoint/fold selection records, собственные inner OOF и выбор C из .1/1/10 двух logistic baselines по pooled inner-family logloss.
- Независимо пересчитаны все пять метрик для pooled-family, pooled-row, каждого fold и mean-fold всех 38 моделей. Пересчитаны все 111 paired comparisons и все 2000-resample интервалы logloss/AUROC. Числа совпали с `result.json`, POST packet и CSV с максимальной абсолютной разницей 0.0. Bootstrap использует одинаково выбранные положительные и отрицательные **семьи** для обоих сравниваемых fixed OOF в каждой реплике, не строки/перефразы.
- Для 360 neural refits проверены median3 best epochs (диапазон 1–136), pointwise median внутренних LR histories с last-LR extension, совпадение записанного schedule с actual refit history, seed42 и отсутствие outer validation. Все 10 собственных inner selections завершались перед любым outer refit этого endpoint. Для actual neural inner fits warmup epochs1–10 совпадает с cfg lr × epoch/10. Научный fixed trainer разрешает best checkpoint с epoch1; min80/160 применяется к диагностической остановке, не к refit floor.
- Все 37 curve CSV независимо восстановлены из actual receipt histories. Это unweighted средние доступных overlapping inner fits, N≥3 с изменением состава после stopping; не метрики OOF и не оценка оптимальной общей эпохи. Все training aggregate группы/параметры/диапазоны epochs и model configurations сверены с actual records. Все CSV/PNG SHA совпали с packet; PNG raw_h_mlp и rich_counts_mlp дополнительно просмотрены визуально.
- Фактические source hashes шести frozen файлов проверены. Все 1670 scientific fixed/longer/C-search/refit receipts используют frozen training hash `e18f…25c`. Ещё 3 completed calibration receipts имеют ту же версию; 4 ранних pilot receipts используют старую версию, а единственная failed calibration — промежуточную. Эти попытки учитываются в бюджете, но не подменяют scientific fixed results. Current experiment hash `352d…232c` отличается adaptive eligibility/reuse control; underlying features/predictor/support не менялись, fixed scientific execution и current aggregation явно различены. Diff не меняет fixed training или final metric/CI definitions. Adaptive fits и adaptive outer endpoint отсутствуют.

## Результат и допустимые выводы

Минимальный наблюдаемый pooled72-family logloss действительно принадлежит raw_h_mlp: **0.6139123443624703**, AUROC **0.6967592592592593**. Для matched baselines: old_length 0.6505180232704326, rich_counts 0.6652079106312869, rich_counts_mlp 0.652626420030191.

| Сравнение raw_h_mlp | Улучшение family logloss | Pointwise 95% CI |
|---|---:|---:|
| old_length | 0.0366056789 | [−0.0249111324, 0.1006371920] |
| rich_counts | 0.0512955663 | [−0.0081694207, 0.1064748837] |
| rich_counts_mlp | 0.0387140757 | [−0.0415945570, 0.1277937429] |

Все три интервала включают ноль. Проверено также утверждение отчёта: logloss improvement CI каждого варианта против rich_counts включает ноль. Формулировка «надёжное дополнительное преимущество этой серией не установлено» допустима. Это не доказательство отсутствия сигнала или эквивалентности arms.

raw_h_mlp — **post-hoc минимум среди 38 внешних результатов**, а не победитель, подтверждённый новым тестом. Его интервалы pointwise и условны на уже обученных OOF моделях: они не учитывают выбор минимума, множественные сравнения, повторное обучение, неопределённость partitions и зависимость из-за перекрывающихся outer-train. Bootstrap согласован для описательной оценки fixed OOF, но не даёт полной неопределённости тренировочного алгоритма. В отчёте эти границы отражены; сохранять их при передаче итогового вывода.

Сопоставимы matched cohort, outer splits, family aggregation, input length/count covariates и inner-only selection. Различия ёмкости и optimizer dynamics между arms остаются: contrast не изолирует причинный эффект каждого фазового поля. Case BCE с равным суммарным family weight и family loss после арифметического среднего probabilities — два разных заданных objective. Mean/variance без explicit counts не гарантирует удаления implicit length: raw M2 масштабируется с n, а joint моментные тождества могут его кодировать. R/A features доступны после завершения trace. Это исследование предиктивной связи с historical robustness, не предварительный детектор и не причинный вывод. Исторические labels и переносимость на новый corpus этой проверкой не валидированы.

## Остановки, отрицательные результаты и ресурсы

Actual журнал содержит 1678 уникальных started attempts, 1677 completed и 1 failed: 180 C-search, 1080 fixed neural inner, 380 fixed outer refits, 30 longer inner, 4 pilot, 3 completed calibration, 1 failed calibration. Обнаруженных скрытых повторов attempt ID нет. Всего scientific neural inner fits1110: 1109 `validation_plateau`, один rich_counts_mlp `not_converged_epoch_budget` с cap400/best394. Метаданные его actual checkpoints сверены. Cap-fit допустимо сохранить как budget-limited результат; нельзя называть его сходимостью и нельзя считать baseline идеально оптимизированным.

У 1061/1110 scientific inner fits последняя validation loss выше собственного абсолютного минимума более чем на .02; лишь 340 имеют legacy tail-only `overfit=true`. Например, у raw_h_mlp средняя validation loss на epoch1 0.655262, на epoch80 2.793261, тогда как train loss падает примерно до 2.2×10⁻⁶. Это явное ухудшение обобщения после раннего минимума. `validation_plateau` означает отсутствие достаточного улучшения в заданном patience, не оптимизационную сходимость. Меняющийся N на aggregate curves может создавать ступени; late aggregate minimum не выбирает общую эпоху. Отчёт не скрывает эти ограничения.

Longer30 — свежие raw_geometry_gru fits min160/cap800 в собственных 10 outer-train, не continuation optimizer state и не новые outer scores. Пересчитанные pooled-inner differences к same-fold fixed: девять ровно0, один −0.004246386461994822. Это ограниченная inner диагностика данного конфига; она не доказывает отсутствие пользы большего бюджета для других arms. Representative longer checkpoint last212/best162 также проверен.

Единственная IO failure сохранила actual `last.pt` epoch41 и `last.pt.tmp` epoch42; оба имеют optimizer/scheduler/Numpy/Torch/CUDA RNG и best_model state. Completed calibration attempts имеют другие IDs; failed attempt не объявлен completed. Это IO failure, не NaN/quality failure. Утверждение отчёта о сохранении states подтверждено выборочным чтением этих двух checkpoints; остальные веса не проигрывались заново.

Все receipts закончили до исходного deadline1791175639.9424725: последнее scientific завершение1791161965.5482466, finalize supervisor закончился1791169322.9446843. Во всех семи сохранённых supervisor receipts один исходный deadline; recorded JobObject assign-before-resume, membership check, kill-on-close и cleanup подтверждены receipts и соответствующим кодом. Это проверка записанной process provenance, не повторный live-тест Windows kill. Сумма actual receipt time18781.513768s≈5.217h; она не равна полному wallclock. Actual1678 меньше actual admission ceiling1718; автоматического расширения бюджета не обнаружено.

Actual peak reserved2157969408 bytes и minimum scientific-inner CUDAfree5284823040 bytes подтверждены epoch records, запас2500MiB соблюдён по наблюдаемым records. Проверка не измеряет ненаблюдаемые межэпоховые CUDA free minima. Current cap-sensitive resource admission даёт6749.154194s необходимых против6349.347297s оставшихся; adaptive_admitted=false согласован с conditional fixed38-only scope. **Ни один adaptive fit не выполнен: нельзя выводить гипотетический выигрыш, признать completed autoresearch algorithm или end-to-end reuse.** Outer-driven изменение метода после этой проверки не разрешается.

## Точные версии проверенных артефактов

| Артефакт | SHA256 |
|---|---|
| neutral-post-review-packet.json | 64d1db99a8c6a236ab2f3a2152911ada1507ef2c619d2fe9d7385801a64db0bd |
| input-freeze.json | ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475 |
| preparation-receipt.json | 12c1eb10f754f2c2595477cd302e2ad9b144404aeadaa1308d0e66a6b4894168 |
| selection-freeze.json | 4cc6cea1da259f22e1d5f667ae1075e76ba2150d449b0ee465602927d48fbb49 |
| outer-oof.json | c05a4675000589a6e48a26fb732481d92a176e32da82ad190f8051051032a0dd |
| frozen snapshot-receipt.json | 32b4619c7cf4701033722e8b6351a9df1271283ecbca94378ba0657aec18c698 |
| original fixed neutral packet (SHA only) | def64680e23186863a81e4eb81e613bbc37a81c6fc6702b4bad12693b1c4122c |
| current neutral packet (SHA only) | 83f49a844f83e16ccef1bda44f629e0f621fac520f9c6605c5d1c4cf838ec70b |
| frozen phase_summary_experiment.py | e18f7645456a1d2e8960dcefdda30ea376a742a10e1ea5c6ef0d5f95458fe25c |
| aggregation phase_summary_experiment.py | 352d2203f33e6518e5d316bf0fd2551815a8ea84fe9c6543acb9cf56de82232c |
| phase_summary_features.py | 0d78b065458fc6cf3ae4f84bf977ae094debc7510bbc9b4f0dcac265afa98797 |
| phase_summary_predictor.py | 8ef6a24a83db0de8bbc146e10b8e3ede7e973ff132b1e0c951ff40d7d7769264 |
| phase_summary_support.py | 51b74af6a5e416e265481d9d5813598d690be221653b4207c92381cc0da2d692 |
| geometry_gru_support.py | 2e5f746ad7a49fa16a506e5a792cd77c60ac6cb88b813e4846aba108bb681784 |
| length_removed_predictor.py | e379d4b550ed2216c72295e1d8aa36f235830908caa2dc3854d7ec2c890dfa11 |
| result.json (до изменения review status) | ddac6927ef5e1a8a0961c66efa46e9614c5c6b148c2989bd2eaa323ecc3f376e |
| REPORT_RU.md (проверенный текст) | 7f389291a53d477cc6fd22fcc1ddb42bd9651adaec559f01885a0ca1c2f0668a |
| adaptive-resource-admission.json | a1d4e3a192e15e3e694913ad08847ddf5ba9799596129ccc7843d2072a2494eb |
| full_metrics.csv | fec2e2b052cf0c594d034daf66ce5aca3e2f8dd8601424402928d4b342728400 |
| fold_metrics.csv | 1c4c0e16df7c81b166acc1fcfbd80822e048efbb9f64e508e42b41c92459daf1 |
| paired_comparisons.csv | b743603d9d1110d06aa7e2c889a43513885f5d7a2d926459fa4ddeb7873713a4 |
| model_configurations.csv | d55575c861601fed7ee148eb5314b5257d1ca485ab4e64625f7b7fda970db1f0 |
| training_aggregate.csv | 2940ab3c8818316bde1e74fb46e333d3c2865780392304a9a94f99c9bd9bdf5e |
| phase_count_aggregate.csv | def2b6d7d700026e2986afc6d486b5ed27bc3af1eda7a1f4e5faed561b98a7ad |

Полный приватный реестр 189 проверенных SHA (включая prepared/log arrays, все 38 sealed prediction/selection files и 37 CSV+PNG pairs), arithmetic checks и observations: `.runtime/phase-summary-study-v1/final-postreview-audit.json`, SHA `d48bd31f568b5e49ca32f7213d7983c4df95ea975c1662f0a78a99f849d9f376`. Реестр всех426 current whole-source hashes и input/checkpoint checks: `final-postreview-input-audit.json`, SHA `41a7afced0521dca4ecea06634ff4e116777ff23f9182235b1dcefa00df0112e`. В обоих errors=[]; family/case IDs и прогнозы остаются приватными. Проверочные scripts имеют SHA `b6419d1c42b3d753f70a87dfcc3cd116e81ec83281a7852c2c3ad78f2a5c2b29` и `bb390523d8341075abe9e844d3def6628eec417d2e56071a5ef1a9f141f1b269` соответственно.

Принимаемый вывод: **fixed phase-summary grid исследован на matched исторических семьях; дополнительное преимущество сверх matched length/count baselines не установлено; adaptive этап ресурсно отклонён без выполнения.** Все оговорки о post-hoc выборе, условных CI, переобучении и cap-sensitive baseline обязательны при последующем изложении. Проверка завершена; root acceptance/итоговый commit остаются за координатором.
