# Независимая проверка length-baseline-study-v1

**Вердикт: ACCEPTWITHLIMITS.** 2026-10-01. Научных или технических ошибок, требующих HOLD, не обнаружено. Принимаются сохранённые метрики и описательные выводы этой exploratory серии; причинные выводы, подтверждённое превосходство и перенос на новые семьи не принимаются.

Проверен neutral post packet SHA256 `2a0947d30a1120ae2bd1d0e4e6bc16fcc9c752900db0da0ecc10ad22f314b15f`; result SHA256 `1afbe0d5a7178c0012bd827897a75523faacf739d41a37124458192b50b6855c`. Новых fits, обучения, изменений данных, запусков GPU и коммитов рецензент не выполнял. Изменён только этот документ.

## Свидетельства проверки

- SHA256 фактических четырёх файлов кода, length-data, attempts, OOF, control-splits и всех перечисленных публичных документов совпали с packet. Нейтральный prepacket и его gate hash также совпали; код и входные данные после gate не менялись.
- Все 426 приватных строк сверены с frozen source и 426 metadata hashes: case/family membership, исторические labels, generated/prompt token counts и source SHA совпали. Только положительные token counts; 72 семьи с согласованными labels, 36/36. Старые 417 случаев являются подмножеством тех же 72 семей.
- Основные десять folds точно совпали с freeze: 56/57 train families, 8 validation, 7/8 test. Проверены disjointness, полное покрытие и однократное outer-test попадание каждой семьи. Исторические 5-fold и дополнительные 10-fold/reserve20% реконструированы независимо из seed42 и совпали; у reserve10 test families совпадают с основными folds.
- Проверены все **3640 fits**: 190 фиксированных/контрольных, 3420 внутренних (90 logistic +24 MLP, три inner folds, десять outer folds), 30 refits выбранных победителей. Train/test memberships каждого fit и последовательность прогнозируемых случаев совпали с ожидаемыми. Reserved validation не попадает ни в обучение, ни во внутренний выбор.
- Независимо пересчитаны train-only weighted means/SD и weight sums всех 3640 scaler receipts, включая family means после преобразования и case weights 1/family count. Предсказания конечны и в [0,1]. Все family-trained модели транслируют одну вероятность семье; logistic не содержит convergence warnings. Все 739 MLP fits имеют ровно предусмотренные эпохи: 377 по 50 и 362 по 200.
- Для всех 114 кандидатов каждого outer fold пересчитаны три inner **family logloss**, их невзвешенное среднее и выбор минимального среднего с index tie-break. Все три стратегии выбора и все 30 фактических refits совпали с selections/result. Выбор использует train-only inner scores, без outer метрик.
- Все 23 OOF arms имеют уникальные полные case coverage и совпадают с сохранёнными outer-fit predictions, labels и fold IDs. Family probability независимо усреднена по case probabilities. Пересчитаны все pooled/mean-fold, family/case AUROC, logloss, AP, Brier и balanced accuracy; совпадение с result и metrics.csv до абсолютной погрешности 2e-12. AUROC проверен через средние ранги с ties, AP и logloss — независимыми библиотечными функциями.
- Все **23 × 2000** stratified family bootstrap draws и все сохранённые paired AUROC/logloss интервалы независимо пересчитаны и совпали до 2e-12. Стратификация сохраняет 36/36 и одинаковые family draw indices в парных сравнениях.
- Runtime log подтверждает завершение за 28.2458102 секунды, суммарное записанное время fits —16.9723 секунды, timeout/failure файлов нет. Actual code использует CPU sklearn. Preflight зафиксировал три loaded OpenMP/BLAS pools по одному потоку; этот preflight является свидетельством настройки, а не непрерывной телеметрией каждого fit.
- Git не отслеживает `.runtime`; length-data, attempts, OOF, selections и control splits игнорируются. В result/report/plan/metrics.csv не обнаружено case/family identifiers из actual table. Эти выходы содержат только агрегаты, конфигурации и provenance. Проверка относится к указанным файлам, а не к произвольной публикации всей рабочей папки.

## Основные результаты и сопоставимость

| Стратегия | pooled family AUROC | pooled family logloss |
|---|---:|---:|
| fixed_response_family | 0.5648148148 | 0.6953730552 |
| fixed_prompt_family | 0.6813271605 | 0.6433062954 |
| fixed_both_family | 0.6774691358 | 0.6528225203 |
| nested_logistic | 0.6658950617 | 0.6480040757 |
| nested_mlp | 0.6504629630 | 0.6492406867 |
| nested_overall | 0.6512345679 | 0.6506936927 |

Историческое **0.5940774566** точно воспроизводится как mean-fold **case** AUROC historical5_417. Для тех же сохранённых прогнозов pooled **family** AUROC равно **0.5694444444**. Число 0.6774691358 — pooled family AUROC другого полного метода. Вычитание исходных 0.594 и 0.677 не оценивает улучшение одного сопоставимого метода.

Факторные сравнения пересчитаны в одинаковой единице и агрегации:

- historical5: добавление девяти случаев меняет mean-fold case AUROC на -0.0045567766; переход 5→10 folds при reserve20% на +0.0083616345; изменение reserve20%→12% даёт 0.0000000000 по этой метрике, но -0.0084876543 по pooled family AUROC. Следовательно, отсутствие изменения одной метрики не означает одинаковые predictions или отсутствие эффекта полного протокола.
- При frozen10 both-family 417→426 меняет pooled family AUROC на -0.0054012346. Контроль одновременно меняет обучающие cases и усреднение по test-family cases; это не отдельный причинный эффект покрытия.
- При frozen10/log1p/C1/liblinear/scale response-family→both-family даёт +0.1126543210 pooled family AUROC и -0.0425505349 logloss. Prompt-family→both-family даёт -0.0038580247 AUROC и +0.0095162249 logloss. Поэтому добавление response к prompt не улучшает точечные primary metrics в этом фиксированном сравнении.
- Family means, equal-family cases и unweighted cases — разные полные процедуры: преобразование/усреднение признаков и вероятностей, train weighting и эффективная регуляризация не сводятся к одному чистому фактору.
- При both-family/lbfgs scaling меняет pooled family AUROC на +0.0069444444; при scaled both-family solver lbfgs→liblinear на +0.0038580247. Solver также меняет penalization intercept; scaling меняет penalty geometry и clipping. Последовательная атрибуция зависит от порядка и взаимодействий, её нельзя трактовать как causal decomposition.

Парный conditional95% интервал prompt-family минус both-family: AUROC [-0.0316358025, 0.0401234568], logloss [-0.0239149885, 0.0044528326]. Дополнительно независимо рассчитан prompt-family минус response-family: AUROC [-0.0231867284, 0.2608024691], logloss [-0.1114636936, 0.0079332141]. Оба сравнения включают ноль. Для nested logistic, MLP и overall paired интервалы против both-family также включают ноль. Более высокую point estimate prompt нельзя превращать в доказанное превосходство; отсутствие AUROC прироста у nested стратегий нельзя превращать в доказанную эквивалентность или отсутствие возможной пользы подбора. Их logloss point estimates немного ниже both-family, без установленного выигрыша.

Проверены описанные частоты выбора: logistic log-quadratic/C100 в 8/10 folds, prompt/log/C1 в 2/10; MLP both/hidden4/lr0.03/50epochs в 5/10; overall выбирает MLP в 9/10 и logistic в 1/10. Это результаты стратегий train-only выбора. Единой MLP конфигурации, честно выбранной на весь корпус и отдельно проверенной на всех outer folds, здесь нет.

## Ограничения и документальная поправка

1. 72 семьи являются единицей основного анализа; 426 случаев не являются 426 независимыми задачами. Case metrics вторичны и меняют вес семей. Pooled AUROC содержит сравнения между folds, mean-fold AUROC — ранжирование внутри folds; они отвечают разным вопросам.
2. CI условны на фиксированных OOF. Они не включают повторное обучение/подбор, зависимость прогнозов из-за пересекающихся train sets, историю использования корпуса, seed variability и множественный просмотр вариантов. Все выводы exploratory на exposed корпусе. Posthoc fixed максимум 0.682099 не является оценкой честно выбранного победителя.
3. Предсказательная связь с длиной prompt не доказывает причинность, неизменность эффекта на новых задачах или превосходство над недлиновыми моделями. Geometry/text/output metrics в checked fit code не используются.
4. В prepacket и postpacket.method сохранилась неточная фраза «each candidate refit on full originalinnertrain». `result.protocol` и documentation_correction уже уточняют «only selected winners refit». Actual code/receipts подтверждают именно 30 selected refits. Это документальная неточность, не ошибка фактического метода или метрик; original gate packet следует сохранять как provenance и явно ссылаться на эту поправку.
5. Независимая проверка велась без чтения прежних научных рецензий/истории и без использования их выводов. Узкий поиск пути Python случайно показал две строки прежней pre-run-review о runtime/thread prerequisites; научные рассуждения и решения этой рецензии не читались и не использовались. Все перечисленные численные проверки выполнены новым рецензентом самостоятельно, без авторских metric functions и без новых fits.

**Допустимый итог:** длина prompt имеет более высокую точечную family AUROC и более низкий logloss, чем response, в этом фиксированном exposed протоколе; добавление response к prompt не улучшило точечные primary metrics; nested стратегии не дали AUROC прироста над fixed both-family. Интервалы не устанавливают превосходство. Исторический разрыв объясняется различиями полных протоколов и метрик, а не одним изолированным причинным фактором. Эти формулировки и фактические агрегаты можно принимать с указанными ограничениями.
