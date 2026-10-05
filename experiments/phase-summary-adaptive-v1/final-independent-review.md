# Независимая POST-проверка phase-summary-adaptive-v1

**Вердикт: ACCEPT_WITH_LIMITS.** Критических исправлений для принятия фактического результата не обнаружено. Принимаются завершение десяти сохранённых гипотез, четыре inner keep / шесть discard, корректная замороженная процедура выбора и ограниченный вывод: её внешние точечные оценки хуже сопоставимых length/count baselines; преимущество фазовых сводок над длиной этой серией не установлено. Это не доказательство отсутствия полезного сигнала и не причинный вывод.

Проверка выполнена новым одноразовым рецензентом по нейтральному фактическому POST-пакету, коду, исходным конфигурациям, приватным OOF, folds, fit receipts, checkpoints и таблицам. PRE-заключения, proposer/critic заключения, прежняя POST-рецензия и история чата не читались. Файлы этих заключений при проверке неизменности reference обрабатывались только как непрозрачные байты для SHA256. Обучение и повторный inference не запускались, GPU не использовался. На CPU заново рассчитаны метрики и bootstrap; checkpoints загружены на CPU только для сравнения сохранённых tensors. Модели/данные не скачивались, reference, метки, folds, параметры и scientific result не изменялись; commit не создавался.

## Что подтверждено

**Данные и единица анализа.** Проверен исходный input-freeze SHA, ровно 426 уникальных cases, 72 семейства с 36/36 метками и десять полных непересекающихся внешних family folds. Каждое семейство входит во внешний test ровно один раз. Во всех пяти сравниваемых руках совпадают case membership, family membership, метки и outer-fold IDs; все probabilities конечны и допустимы. Полнота OOF — 426/426 для каждой руки. Основная оценка сначала арифметически усредняет case probabilities внутри семейства, затем считает метрики 72 семейств. Отдельно воспроизведены pooled-row метрики и невзвешенное среднее десяти fold-метрик; они не подменяют pooled-family результат.

**Train-only selection.** Заново восстановлены три внутренних stratified family folds каждого outer-train, seed 1042, и точные ordered train/validation case IDs каждого из 30 новых fits; seeds 43/44/45 совпали. Внешние test families отсутствуют в этих train/validation IDs. Подтверждены точная сохранённая конфигурация, одно эффективное изменение, отсутствие no-op/дублирования собственного завершённого кандидата, соответствие внутренних OOF сохранённым probabilities и независимый пересчёт inner-family метрик. Эти метрики также пересчитаны для всех 38 прежних fixed records и собственного continued record каждого fold.

Keep проверен как строгий `new_loss < own_base_loss - 1e-4`. Сохранены folds 3, 7, 9, 10; их внутренние улучшения соответственно 0.000491814926, 0.006583181581, 0.003638875935, 0.009434125185. Остальные шесть гипотез исключены. Для каждого fold независимо найден argmin среди собственных 38 fixed, собственного continued и сохранённой гипотезы только при keep. Он совпал с фактическим winner; глобальный выбор по внешней метрике в этом алгоритме отсутствует.

**Заморозка, refit и exact reuse.** Все десять winner configs, target epochs и LR schedules присутствуют в едином algorithm-selection-freeze. Его mtime 1791176521.8589995 предшествует самому раннему новому outer refit 1791176537.5196245. Код сначала полностью строит/проверяет этот freeze и только затем входит в цикл чтения старых внешних прогнозов либо новых refits. Финальный selection-freeze — маркер закрытия серии после этого цикла, а не исходный барьер перед inference.

| Fold | Фактический winner | Epochs | Источник |
|---:|---|---:|---|
| 1 | m2_h | 10 | exact old reuse |
| 2 | m2_geometry | 96 | exact old reuse |
| 3 | adaptive_foldlocal | 50 | новый refit сохранённой гипотезы |
| 4 | m2_geometry | 28 | exact old reuse |
| 5 | m2_geometry | 45 | exact old reuse |
| 6 | m2_h | 10 | exact old reuse |
| 7 | adaptive_foldlocal | 22 | новый refit сохранённой гипотезы |
| 8 | raw_geometry_gru | 47 | exact old reuse |
| 9 | adaptive_foldlocal | 66 | новый refit сохранённой гипотезы |
| 10 | adaptive_foldlocal | 44 | новый refit сохранённой гипотезы |

Во всех шести reuses проверены effective feature/model/optimizer config, median inner epochs, весь LR replay, seed 42, exact ordered training IDs, отсутствие validation, input/preparation hashes, original attempt ID и его identity hash, source training code hashes и hash запечатанного probability file. Скопированные probability double bytes и все исходные row fields, включая original attempt ID, совпали; изменён только target model name. Никакого нового fixed fit в 34 попытках нет.

Для source hashes использован реальный архив `fixed-frozen-source/research`, а не только текущая обвязка старого checkout: текущий старый experiment.py позднее менялся. Архив совпал с hashes в исходных fit identities. Независимое AST-сравнение подтвердило совпадение model/transforms/optimizer/loss/batching/checkpoint/LR функций и классов между этим архивом, принятой старой версией и продолжением; feature cache mapping ведёт к тем же read-only массивам. Это подтверждает пригодность конкретных шести старых прогнозов для данной frozen refit specification.

Все четыре новых refits используют точный own frozen config, seed 42, полный own outer-train и пустой validation. Epochs равны median трёх best inner epochs, LR — pointwise median трёх traces с last-held продолжением коротких traces; весь фактический LR history совпал с replay. В receipt generic source label `continuation_new_refit` не следует понимать как refit continued diagnostic: фактические configs — четыре kept saved hypotheses. Отчёт это корректно поясняет.

**Обучение и остановки.** Ровно 34 completed receipts и 34 started / 34 completed journal events: 30 adaptive_inner и 4 outer_refit, без failed attempts и дополнительных стадий. Проверены finite полные epoch histories, настоящий десятиэпоховый warmup, checkpoint eligibility с epoch 1 и best-epoch rule с улучшением более 1e-4. Во всех 30 inner runs stop — validation_plateau, epochs 80–165, cap 400 не достигнут. Сохранённые best.pt tensors совпали с best_model в последнем checkpoint; четыре refit best.pt совпали с последними refit tensors. Optimizer, scheduler и RNG states сохранены. Сумма fit time — 383.4560623169 s; защищённая серия — 623.6123950481 s.

Validation plateau здесь означает выполнение конкретного min-epochs/patience правила. Это не доказательство глобального оптимума, train convergence или отсутствия overfit. Refit остановки `refit_inner_derived_epochs` являются отдельной категорией и не называются plateau. Числовые CSV десяти графиков заново сверены с средними трёх inner histories на общем диапазоне: N=3 на каждой точке. Эти кривые не являются outer OOF или независимыми повторениями эксперимента.

**Бюджет и неизменность.** Текущий budget идентичен anchor и фактическому packet: 14400 s, automatic_extension=false, hard reserve 3600 s. Все 34 fits и supervisor finish завершились раньше compute deadline с reserve; запись supervisor подтверждает assigned-before-resume, membership, returncode 0 и owned_job_cleanup_complete=true. Наблюдаемые epoch free-memory values сохраняют 2500 MiB reserve. Подтверждены hashes всех 2210 reference files в readonly manifest и 13 prepared/log-cache arrays; старый budget также совпал с прежним hash. HEAD старой серии остаётся d7833e53f622aac82f92d534c51f170ae9331486. Достоверность всех возможных действий вне этих сохраняемых свидетельств и отсутствие доступа других процессов не выводятся из exit code.

## Независимый пересчёт результата

| Рука | Pooled-family logloss | Pooled-family AUROC |
|---|---:|---:|
| saved10_foldlocal_adaptive_algorithm | 0.7688831777843324 | 0.6219135802469136 |
| old_length | 0.6505180232704326 | 0.6790123456790125 |
| rich_counts | 0.6652079106312869 | 0.6450617283950617 |
| rich_counts_mlp | 0.6526264200301910 | 0.6705246913580247 |
| raw_h_mlp, descriptive posthoc | 0.6139123443624703 | 0.6967592592592593 |

Все пять наборов pooled-family/pooled-row/mean-fold метрик и все per-fold AUROC, logloss, AP, Brier, balanced accuracy воспроизведены с расхождением менее 1e-12. Для adaptive pooled-row logloss = 0.858909014973, mean-fold logloss = 0.764266285701; эти отличия ожидаемы из-за разных единиц и порядка агрегации. Сравнение pooled AUROC с mean-fold AUROC также не взаимозаменяемо.

| Comparator | ΔLL = comparator − algorithm | 95% CI ΔLL | ΔAUROC = algorithm − comparator | 95% CI ΔAUROC |
|---|---:|---|---:|---|
| old_length | -0.118365154514 | [-0.275898307878, 0.025938430904] | -0.057098765432 | [-0.172839506173, 0.052469135802] |
| rich_counts | -0.103675267153 | [-0.252110300749, 0.032954023592] | -0.023148148148 | [-0.138888888889, 0.087962962963] |
| rich_counts_mlp | -0.116256757754 | [-0.231041657601, -0.006597117083] | -0.048611111111 | [-0.146624228395, 0.049402006173] |
| raw_h_mlp, descriptive posthoc | -0.154970833422 | [-0.307188714958, -0.020357803010] | -0.074845679012 | [-0.185185185185, 0.027777777778] |

Независимо воспроизведены все четыре пары: 2000 class-stratified paired family bootstrap draws, seed 104004, те же 36+36 families в каждой руке, percentile CI. Положительные значения обоих Δ означают преимущество алгоритма; наблюдаемые значения отрицательны. Интервалы old_length/rich_counts по ΔLL включают ноль. Отрицательный rich_counts_mlp ΔLL CI — только номинальный условный сигнал ухудшения по этой метрике; ни один приведённый AUROC CI не исключает ноль.

После отдельного пересчёта старых 38 запечатанных endpoints raw_h_mlp действительно оказался minimum pooled-family logloss. Его выбор по уже известному outer результату делает сравнение описательным posthoc, а не fair preselected baseline или новой подтверждающей проверкой. Он не входил в настройку текущего алгоритма.

## Обязательные ограничения принятого вывода

1. Серия — exploratory continuation после раскрытия предыдущего результата на тех же внешних families. Copy/config hashes и mtime всех десяти исходных proposals совпали с оригиналами и предшествуют старому global quality closure 1791169312.8269305; latest proposal mtime = 1791168632.2383704. Исходный finalize сначала закрывает выбор, затем агрегирует/раскрывает outer quality. Однако старые запечатанные refits/probabilities создавались раньше proposals. Поэтому допустимо говорить «до прежнего раскрытия/агрегации по сохранённому workflow», а не «до любого старого inference». Полной forensic записи всех человеческих/внешних чтений и runtime model telemetry прежних proposer/critic нет; роли и версии моделей не выводятся из имени агента.
2. Bootstrap условен на полученных fixed OOF probabilities. Он не повторяет обучение/inner selection, не учитывает repeated-fit variability и зависимость обучения между overlapping CV folds; это не полный CI для будущих повторений процедуры. Поправка на множество сравнений и прежние просмотры отсутствует. Приведённые pointwise CI не становятся подтверждающими после этой рецензии.
3. Внутренние keep и отсутствие внешнего преимущества над baselines относятся к этой сохранённой процедуре и выборке. Для folds 3/7/9/10 не проводилась изолированная внешняя paired проверка «own base → own hypothesis», поэтому pooled baseline comparison не следует выдавать за оценку каждого individual move.
4. Семейно взвешенный case BCE в обучении и family logloss от среднего probability — разные objectives. Length/count covariates, M2 и missingness могут содержать прямой или косвенный length signal. Ни removal length confounding, ни сохранность всех координат после learned compression, ни причинность результатом не доказаны.
5. Новые внешние probabilities проверены по полным identities, checkpoint files и OOF membership, но не регенерированы повторным inference. Raw H5 extraction audit не повторялся: подтверждена неизменность ранее приготовленных входов/cache. Рецензия не разрешает новый training, изменение test или публикацию приватных материалов.

Критических fixes нет. REPORT_RU.md формулирует вывод и ограничения в допустимых границах. При принятии нужно сохранить exploratory/conditional/posthoc qualifiers и фактическую разницу между шести exact reuses и четырьмя новыми refits.

## Проверенные SHA256

| Артефакт | SHA256 |
|---|---|
| actual-neutral-post-review-packet.json | fe9e63e7a5a047e1e9fd7da9ad8da9a593c4895d298da6fe76773c203fcd3b19 |
| input-freeze.json | ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475 |
| frozen-proposals.json | d1700646b1543941e560a381b88b70deb72db05b6eb233a4260dc1adaa55a82a |
| readonly-reference.json | d8127b68e5222e0d0e2e2b05f3e7ded1dd085897e450177071518c1f35157bee |
| training-math-proof.json | 825e326b939e7e238a6dfada6ad319fe4b6f60b710a0d26ea22e7f94eda42603 |
| algorithm-selection-freeze.json | e0a802e5b7ba452b6752bcee1fa6279393b21e886b5e684bfbaa98f6f3cdc2ae |
| algorithm-outer-oof.json | 64b15e5239cfed5ce13530bcf2e6fecab19fa83f058a34e1bdd6a850b982afdd |
| private-matched-oof.json | 8d3f827829054f8ca98ed6031d2b839c1cc0e32f034e8e47d9b6490e05d58036 |
| algorithm-receipt.json | 0bbfe1f797c54e654fe623c36a22f976665213ebec556d8b452f67f476abe32a |
| final selection-freeze.json | 3d34076373c138d5503cf8bcafea4f20b455dc62f23cbd3f628312fd2903c067 |
| unchanged scientific result.json | e21e9c4086943c40ac2c255598399cd01f43f8328c15757c867eb168d06d04ea |
| REPORT_RU.md | d6a86e7e833b53ea8dd29c6d22de23edbc622b2ff27b679a988d5e57e4ce106d |
| phase_adaptive_features.py | 146f6626ca90bd6ddaeca58798cefc9d25140fb8d508084213d4a2c8d238f1d1 |
| phase_adaptive_predictor.py | 03711f0843596e22c0369cabfa4ee975eb438d06c31bbd29218e5d8f40101484 |
| phase_adaptive_experiment.py | 59911566fe238b4f821ab362b5b2d3d5892113976cfbf61b601ac008965e7b75 |
| phase_adaptive_support.py | b056f977faf773b0fe7c625c4bd909362b11617a5f9336c0ab6a2d0f450f2854 |
| geometry_gru_support.py | 2e5f746ad7a49fa16a506e5a792cd77c60ac6cb88b813e4846aba108bb681784 |
| length_removed_predictor.py | e379d4b550ed2216c72295e1d8aa36f235830908caa2dc3854d7ec2c890dfa11 |
| independent_post_verify.py, private reviewer script | 607e93b6d58fae27d02a2390b8f1ffb1e3ddbcbfcd9e4bada3c6c4ede278b017 |
| independent-post-verification.json, private recalculation/hash inventory | 3a70cacedd516a2be0ad6a7f938bf72b3ccb45ca7608e402718ad3e5b9b3715e |
| independent_post_supplement.py, private checkpoint/curve/old38 audit | 34fa9d500242618fcb3d52c4b154e6595aed5ce3664dad9bcdb692728c94a774 |
| independent-post-supplement.json | 5f6e7322c01fb613bebb93a82bdb39642dff0e93c75d23592eed82423ec94e2f |

Полный inventory проверенных reference/source/prediction/public hashes и независимые числовые результаты сохранены приватно в `.runtime/phase-summary-adaptive-v1/independent-post-verification.json`; дополнительная проверка checkpoints, curves и old38 minimum — в `independent-post-supplement.json`. Эти материалы не предназначены для Git/ZIP. Рабочая ветка — `research/phase-summary-adaptive`; рецензент commit не создавал.
