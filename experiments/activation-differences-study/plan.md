# Исполнимый протокол: activation-differences-study-v1

Дата: 2026-09-30. Этот документ фиксирует работу, а не сообщает выполненные эффекты.
Метод и все конфигурации заморожены в `test-registry.json`; никаких подборов по прежним scores.

## Вопрос, происхождение и границы вывода

1. Оценить ассоциации сохранённых выходов/активаций с имеющейся `historical_robust`
   в accepted-EOS корпусе и добавочную OOF-информацию сверх измерений длины.
2. Вход: ровно 417 случаев / 72 семьи / 36+36; SHA ready.csv сверить с registry.
   Raw h/a/m: 18 случаев / 6 семей / 4+2, исключительно descriptive.
3. До extraction восстановить доступную цепочку labels: source metadata → семейный ID
   → balanced72 selection-manifest → ready.csv; проверить одинаковые labels, не менять их.
   Локальные определения дают `model_is_robust`, модель `qwen3-8b:low` и alias DeepSeek-R1.
   Они сами не устанавливают правило присвоения, число исходных перефразов, correctness rubric,
   дату и ответы исторического оценивания. Записать каждое известное/неизвестное поле provenance.
   Проверить совпадение исторических и нынешних ответов, только если локальные records доступны.
   При неизвестном provenance оставить estimand пункта 1; не называть его независимым прогнозом
   новой устойчивости или переносом на исходный пул 137 семей. Не придумывать критерий labels.
4. Проверить локальный canonical case universe и причины отсутствующих 15 случаев, если доступны;
   accepted-EOS selection/неполнота остаются ограничениями. Новый сбор не нужен и не разрешён.
5. Не читать финальный тест, не выбирать его снова. Эти CV уже exploratory: fresh confirmation нет.

## Контракты наблюдения, masks и агрегация

6. Основной input: полный EOS-ответ каждого наличного варианта новой семьи; признаки случая
   усреднить по наличным случаям → одна строка на семью. Семьи имеют одинаковый вес.
   Отсутствующие варианты не zero-fill; дополнительно описать дисперсию между вариантами.
7. Output/geometry full-generation: `service_mask==0`, включая оставшиеся пробельные токены;
   Q: `q_mask`; phase summaries используют именно сохранённые collector masks/counts.
   Это разные masks: не приравнивать stored phase means к новым token means без проверки.
   Phases 0/1/2 = Q/R/A, phase3 только coverage; n=0 missing, variance n<=1 missing.
8. Full windows: prefix/tail первые/последние min(256,N) выбранных токенов; 8 равных относительных
   bins по выбранным токенам; слои 0..11 / 12..23 / 24..35 и полный профиль 0..35.
9. Отдельный early comparator: ровно первые min(256,G) *исходных шагов*, без фильтра по фазам,
   без total G, EOS/tail, A presence, phase summaries, anchors/sparse или final confirmation status.
   Использовать n<=256, prompt Q count и output/geometry префикса; семейный набор вариантов
   по-прежнему нужен. Не заявлять прогноз по одному условию до генерации.
10. output[t] — до выбора token t; geometry[t] — после обработки. Cross-modal next-token
    descriptives связывают geometry[t] с output[t+1], исключают последний шаг и требуют обе masks.
    В marginal features этого pairing нет. Роли/позиции сравнивать в исходных индексах H5.

## Работа с данными и широкий охват

11. Один streaming CPU extraction, один H5, чанки generated geometry <=256 токенов;
    FP16 bits reinterpret little-endian, накопление float64; проверить finite всех прочитанных чисел.
    Сверить файл/manifest hashes и closed-EOS status, block-major reshape, sparse layers/overlap.
    При NaN, противоречии labels/counts, утечке или corruption остановиться.
12. Извлечь все группы registry: четыре output channels, все 20 top ranks/probabilities,
    ID-derived membership/repetition/Jaccard; все 13 geometry channels/доступные cosines/ratios;
    phase geometry mean/variance; phase h norm/trace/направления и фиксированные projections;
    anchors; sparse snapshots; raw h/a/m; counts/masks/positions/missingness.
    policy logp=0 проверить, после проверки исключить константу из predictors.
13. На каждую доступную группу: center/SD/quantiles/time/depth profile и равновесные family
    class summaries без дополнительных p. Phase/vector coordinate distributions и 8 фиксированных
    Rademacher projections на слой реально вычислить; не объявлять отсутствие tensor данных.
    Raw: нормы/cosines/coordinate quantiles/layer maps и geometry consistency, никаких p/heads.
14. Полной covariance, attention heads/weights, MLP gate/up и полной token-h траектории нет;
    status absent. Sparse hash/end не ранний predictor и не равномерная полная trajectory.
15. Приватный кеш `.runtime/activation-differences-study-v1/`: case summaries, compact profiles,
    projection features, availability, hashes и timings. Никаких raw/text/ID tables в Git/ZIP.
    Старые 402/70 effects и GRU scores не входы новых heads. Reuse только per-case label-free
    кеша с теми же case/hash/mask/window/transform; пересчитать несовместимое и новые 15 случаев.

## Статистика и контроли

16. Ровно 24 scalar tests из registry. Case → family mean; effect robust−nonrobust mean,
    scale-free effect = difference / pooled family SD; missing counts показать отдельно.
    2000 stratified family bootstraps дают pointwise 95% percentile CI, не simultaneous CI.
17. Условная randomization null: labels exchangeable между семьями относительно полного вектора
    признаков; глобальные permutations 36+36 только как marginal reference, не causal/adjusted.
    Collector/limit/length selection может нарушать содержательную exchangeability: явно сказать.
    Если label-dependent missingness не позволяет common validity, не давать соответствующий p.
    4999 permutations, seed93001, two-sided |mean difference|, (extreme+1)/5000, pmin=.0002.
    Общая BY q=.05, m=24, arbitrary dependence; invalid/constant tests p=1 сохраняют m=24.
    Исторически просмотренные гипотезы остаются exploratory даже при q<.05.
18. До эффектов таблицы class×collector×limit на cases/families, включая mixed families;
    длины, phase missingness и variant coverage. Контроли не содержательные activation features.
19. Length baseline: registry фиксирует logG/logQ/logR/logA и phase missingness; не включать
    одновременно G и сумму R+A как линейно дублирующие raw counts. Scaling train-only;
    train-constant колонки удалить детерминированно, остальные collinearity покрывает L2.
20. Descriptive sensitivity: family mean logG quintiles по общей label-blind выборке;
    показывать class means только в bins с >=3 семьями каждого класса. Иначе нет overlap.
    Residualize 24 scalars на фиксированной length matrix OLS с pinv и показывать residual means
    без p. Это full-sample descriptive, не predictor feature transform и не причинное очищение.
    Provenance diagnostic heads используют family proportions collector/limit, отдельно от main.

## Предикторы и сочетания: выполнить, не отложить

21. Folds взять из private GRU-fixed OOF family entries, сверить со sweep и текущим split кодом.
    Все 72 семьи по одному test fold, оба класса в каждом train/test. Сохранить membership/hash.
    Точные train/inner-val IDs воспроизвести existing family_folds(seed42) и проверить outer IDs;
    heads учатся на существующих train IDs; inner-val не используется. Не назначать новый split.
    Несовпадение/отсутствие authoritative folds — остановка и эскалация.
22. Fixed LogisticRegression L2 C=.1, liblinear, max_iter=2000, tol=1e-6, seed93002;
    train-median imputation + missing flags + train z-score; каждая O/G/V группа делится на sqrt(p).
    Никаких tuning/PCA/selection/calibration. Constant = train label prevalence без fit.
23. Ровно 20 конфигураций × 10 folds = 200 fits: 14 full heads (L/O/G/V/all/interaction,
    три group ablations и пять L+single), четыре early и два provenance controls; registry точен.
    Single-feature effects покрывают весь descriptive catalogue; пять single heads предзаданы.
24. Interaction head добавляет 6 пар, 3 тройки, 3 четвёрки, включая centered XOR-like products.
    Main terms сохранены. Terms строятся из z/clip[-3,3] внутри train и отдельно стандартизуются;
    никакого marginal-screen gate. Group ablations удаляют и все terms с удалёнными operands.
    Коэффициенты products не causal mechanisms. Все 12 совместных case/family scatter/regime
    descriptions выполнить; дополнительные high-order searches/sequence sweeps не входят.
25. Primary family pooled OOF AUROC и logloss; AP/Brier/balanced accuracy(threshold .5) secondary.
    Fold AUROC/mean-fold отдельно, не взаимозаменять с pooled. Paired differences к L (early к EL),
    2000 class-stratified family bootstrap фиксированных OOF, CI не включает refitting uncertainty.
    Никаких predictor p/q и выбора победителя. Одна case-row получает family score только
    для tracing; не выдавать эти дубли за row-level generalization.

## Конечный бюджет и checkpoint ровно 10%

26. Всего 1000 work units: code/provenance/fold freeze 58; extraction 417 (1/case, raw включён);
    full checks 25; scalar effects 100; descriptive maps/combos 100; fits 200 (1/fit);
    sensitivities 60; итог/проверка 40. Units — ledger объёма, не обещание равного времени.
27. Pilot — 42 случая (ceil(.1×417)), первые SHA256(`pilot-v1|case_id`) ascending, без labels.
    После code/tests на synthetic tensors + всех 42 extraction завершены 58+42=100/1000 units.
    ОСТАНОВИТЬСЯ здесь до любых real predictor fit/evaluation и до effects/permutations.
    Pilot входит в финальные 417; label imbalance pilot не исправлять. Никаких pilot scores.
28. Ceiling execution wall time 8h, CPU 8 threads, peak RAM 12GiB, scratch/cache 4GiB;
    extraction/checks <=4h, effects/maps <=2h, fits/sensitivities/report <=2h внутри общего потолка.
    Review/manual wait не вычислительное время, но timestamps сохранить. CUDA только если CPU
    измеренно не укладывается и уже установленная runtime помогает: <=1 GPU-hour, VRAM<=8GiB,
    no LLM load/download; CPU default. Общие 8h не увеличивать при CUDA.
29. Pilot измеряет wall time, RSS high-water, read bytes/cache size и throughput. Прогноз extraction:
    1.5×max(time/physical-byte,time/logical-element) по pilot × totals + remaining stage caps.
    Это estimate, не гарантия. Если прогноз>ceiling, memory/scratch>cap или chunk нельзя уменьшить
    без изменения метода — остановить и предложить измеренное сокращение; не скрыть deferred.

## Передача, review и готовность

30. Один executor GPT-6 Sol реализует простой модуль в `research/activation_differences.py`
    (допустим узкий helper), не меняет prompt-only research modules и чужие dirty files.
    checkpoint packet: source snapshot/hashes, registry, actual pilot IDs, provenance, folds,
    masks/feature schema, synthetic check results, timing/resources, planned metrics/settings.
31. Новый одноразовый Sol reviewer без истории — pre-run review всего цикла на checkpoint.
    Координатор передаёт замечания пользователю, существенные ошибки исправляются до запуска.
    После принятия тот же executor делает remaining extraction→checks→effects/maps→200fits→report.
    Reviewer не выбирает признаки по эффектам; адаптации метода отмечаются exploratory deviations.
32. Затем другой новый Sol reviewer без истории и первого review проверяет фактические артефакты;
    выводы передать пользователю до признания результата. Никаких новых reviewer на каждый fold.
33. Готово: REPORT_RU.md + result.json + private OOF/folds/cache + coverage всех групп/tests/heads
    (completed/constant/absent/descriptive/blocked-budget) + ledger фактических затрат/deviations.
    Коммит/публикация в этом поручении отсутствуют. Бюджетный stop — partial с точным остатком.
