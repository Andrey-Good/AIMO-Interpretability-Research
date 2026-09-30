# Перечень исследования различий активаций

Статус: план проверок, не выполненный опыт. Дата: 2026-09-30. Схемы, источники, размеры, сохранённое/производное/отсутствующее подробно описаны в [data-context.md](data-context.md).

Независимая единица — family_id: 417 ответов, 72 семьи (36/36), 2 235 080 токенов. Raw h/a/m: 18 ответов, только 6 семей (4/2). Старый аудит402/70 и прежние CV folds уже просмотрены: новый анализ на них exploratory. Collector и лимит генерации неоднородны. Ассоциация, прогноз и причинность — разные вопросы.

## Минимальный маршрут и бюджет

1. Зафиксировать hash/состав данных, действующие folds, происхождение, missingness и момент доступности признаков. Сверить с data-context; labels/splits/finaltest не менять.
2. Один CPU-проход нужных полей, label-free компактные сводки всех групп. Один H5/чанк одновременно, приватный кеш. Новое извлечение LLM, Kaggle/GPU collection и downloads не нужны.
3. Обзор каждой группы плюс заранее выбранные20–40 семейных scalar гипотез. Подробные time/layer/coordinate карты — отдельная exploration, не обязательный новый полный historical audit.
4. Constant и length-only baseline; fixed regularized linear heads: output, geometry, vector summaries, combined. Ориентир ≤5 обучаемых конфигураций×10 существующих outer folds=50fits без tuning; иной действующий split сохраняется. Inner search и дополнительные модели входят в бюджет отдельно.
5. Ограниченные осмысленные пары, затем тройки/четвёрки и один простой nonlinear comparator только при отдельном вопросе. Не обещать перебор всех комбинаций.
6. Planner заранее определяет общий бюджет времени/памяти/единиц работы и точный checkpoint10%. Это не автоматически42случая, одинfold или10%эпох. Executor останавливается; reviewer проверяет фактические артефакты, после него тот же executor продолжает.

Физический корпус11.50GB; логически output_metrics≈35.8MB, generated_geometry≈4.18GB, два phase-h массива≈1.97GB. Permutation/folds работают с кешем, не перечитывают H5. Wall-time оценивается по checkpoint throughput; заранее подтверждённого времени нет. Полный high-order поиск, sequence sweeps и многократный полный coordinate audit не входят в минимум.

## Общий шаблон каждой числовой проверки

- Уровень: mean/median/quantiles и robust−nonrobust эффект с family-bootstrap CI — ищет сдвиг центра.
- Разброс/хвосты: SD/MAD/IQR/extreme quantiles — ищет всплески и неоднородность при сходном среднем.
- Форма: ECDF/quantile/Wasserstein или другой заранее выбранный statistic — ищет различие распределений. Inference переносит целые семьи, не независимые токены.
- Иерархия: per-case summaries→равновесное усреднение внутри семьи→равновесные семьи класса. Отдельно within-family вариативность по формулировкам; длинные ответы не получают больший вес.
- Время: fixed prefix/tail K, relative bins и Q/R/A; slope/change, autocorrelation, first differences/серии — ищет ранний, поздний и динамический сигнал.
- Глубина: профиль36блоков, фиксированные early/middle/late ranges, соседние differences — ищет локализацию по слоям.
- Совместность: correlation/covariance/joint regions и interaction сверх main effects — ищет связь, незаметную одномерно.
- Прогноз: same-fold OOF относительно constant/length baseline и group ablation с переобучением — проверяет добавочную пользу на held-out families.

## Полный охват сохранённых групп

| Группа | Что проверять и какую связь это обнаруживает |
|---|---|
| output logZ | Уровень/разброс/время; общий масштаб logits. Сравнить с centered logits/probabilities: uniform logit shift не меняет уверенность |
| output entropy | Полнословарная неопределённость, всплески/серии и R→A переходы; entropy в натах, не correctness |
| output chosen base logp | Surprisal, её средняя/хвост/динамика; уверенность в выбранной последовательности. Sum отдельно от mean из-за длины |
| output policy logp | Проверить greedy-константу0, тогда исключить как неинформативный. Несогласованность с manifest — остановка |
| top_logits всех20рангов | Gaps top1−2/top1−20, rank profile, exp(logit−logZ), shortlist/tail mass и partial entropy; peakedness без logit shift |
| top_ids/generated_ids | Категориальные membership/rank, Jaccard/смена лидера, повторения; IDs не усреднять как числовые амплитуды |
| geometry r2/a2/m2/h2/u2 | Нормы/относительные размеры ветвей и состояния по времени/слою/фазе; отделяет масштаб attention/MLP/residual |
| geometry ra/rm/am/ru/uh/rh | Signed dot и доступные cosine; отделяет направление, согласованность и компенсацию от размера |
| geometry a_plus_m2/h_minus_r2 | Размер суммы вкладов и фактического обновления; ratios/cancellation, precision sensitivity |
| phase_geometry_mean | Все13каналов×36слоёв×непустые фазы и Q→R→A контрасты; типичный уровень |
| phase_geometry_m2 | Variance=M2/(n−1) приn>1, relative variability; разброс без механического эффекта длины |
| phase_h_mean | Norm/coordinate center/unit direction, layer/phase contrasts; смещение векторного центра |
| phase_h_m2 | Диагональная variance/trace/концентрация; вариативность координат, не полная covariance |
| phase_geometry_n/phase_h_n | Counts/phase fractions/missingness и их согласованность; length/composition baseline |
| anchors_h_fp16 | Конец условия/промпта/ответа: нормы, направления, координаты и межъякорные contrasts на36слоях |
| sparse_h_fp16 | Начало/hash/конец по12слоям: norm/direction/change; snapshots выбранных точек, не полная траектория |
| raw_q/raw_g h | Снимки выходного состояния по позициям/36слоям и сверка geometry; только descriptive на6семьях |
| raw_q/raw_g a | Направление/координаты общего attention output и связь с h/m; не отдельные головы |
| raw_q/raw_g m | Направление/координаты down_proj output и связь с h/a; не gate/up neurons |
| masks/roles/positions/presence | Выравнивание Q/R/A, service exclusion и правила отбора; отсутствие не zero-активация |

Geometry channels исчерпываются13: r2,a2,m2,ra,rm,am,a_plus_m2,h2,u2,ru,uh,rh,h_minus_r2. Для каждого применить общий шаблон. По векторам координатные maps/PCA/projections возможны, но требуют train-only fitting/отбора и учёта multiplicity. Сравнить ||E h||² с E||h||²/trace variance при одинаковых masks: ищет cancellation направлений. Из geometry доступны Gram троек{r,a,m}/{r,u,h}, не полная Gram пяти векторов.

## Пары, тройки, четвёрки, нелинейность

- Пары: entropy×margin, entropy×surprisal, a2×m2, branch size×cos(a,m), norm×direction, early×late — trade-off/компенсация/согласованность.
- Тройки: entropy×margin×position, a2×m2×cos(a,m), magnitude×rotation×depth, Q→R→A — зависимость от стадии/третьего условия.
- Четвёрки: entropy×surprisal×margin×position; r2×a2×m2×cos(a,m); early/variability/late-R×A-confidence — компактные многомерные regimes.
- Log/ratio/cosine, products, threshold conjunction/XOR, ограниченный spline/GAM или неглубокое дерево — нелинейная добавка сверх additive model.
- Ограничить число terms/конфигураций заранее.100features дают4950пар,161700троек,3921225четвёрок. Не искать их все на72семьях. Несколько predeclared XOR-подобных candidates оставить без marginal-screen gate; остальные отбирать только inner-train/validation.

## Контроли и статистика

- FP16 uint16 reinterpret, finite/checksum совместимость, правильный block-major reshape и masks. n=0 missing, n=1 variance undefined. Sparse beginning/hash/end overlap учитывать; raw отсутствует у399случаев.
- output[t] до выбора token t, geometry[t] после обработки: связь с next-token output требует shift. Layer indices H5 не равны hidden_states tuple indices.
- Length-only log1p(G), Q/R/A counts; mean вместо sum, variance вместо M2, cosine отдельно от norm. Prompt/generated-length residual sensitivity, overlap/matched-length bins, fixed-prefix comparator. Adjustment не причинное очищение; total length запрещена в early predictor.
- Collector/limit/EOS inclusion и token composition — возможные объяснения. При недостаточном overlap не объявлять их отделёнными; новых данных не собирать.
- Family-bootstrap/permutation; effect/CI первичнее p. Registry всех windows/layers/coordinates/transforms/combos. BH по заранее определённой общей семье tests; для произвольной зависимости нужна подходящая процедура, обычныйBH не универсальная гарантия.
- Permutation:(extreme+1)/(B+1), seed/B/minimum attainable p; p=0 недопустимо. Старые499permutations недостаточны для extreme tails миллионов tests. Карты exploratory; повторнаяCV не fresh confirmation.

## Валидация и приёмка

Same family folds; все variants только в одной части. Scaling/PCA/feature selection/calibration/interactions fit внутри train; tuning inner-only. Сохранить private IDs/folds/OOF/settings/input hash/code. Row-to-family aggregation назвать явно; обучение не должно перевешивать семьи с6вариантами против3. Family AUROC/logloss primary, AP/Brier/balanced accuracy дополнительные; row metrics отдельно. Не смешивать mean-fold AUROC и pooled OOF AUROC. FoldSD не uncertainty десяти независимых опытов; bootstrap фиксированных OOF не охватывает всю training uncertainty.

Все обучение пишет Sol. До training/evaluation — новый Sol reviewer без истории, нейтральные код/данные/split/метрики/бюджет; замечания пользователю, существенные ошибки устранить. После — другой новый Sol reviewer без истории/выводов первого. Последовательность: checklist→critic→planner→executor10%→checkpoint reviewer→тот же executor→final reviewer.

Для каждой группы итоговая отметка: проверено/константа/отсутствует/descriptive/отложено по бюджету. Отчёт включает реальные N/агрегацию/множество попыток/альтернативные объяснения. Predictions не доказывают causal mechanisms; interventions не разрешены. Private raw/тексты/активации не вGit/ZIP. Этот этап изменяет только checklist.md/data-context.md, не запускает статистические опыты и не создаёт commit.
