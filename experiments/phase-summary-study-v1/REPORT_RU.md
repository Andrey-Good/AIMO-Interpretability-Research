# Сводки фаз → предиктор robustness: фактический результат

Статус: **ACCEPT_WITH_LIMITS** — результат принят после [независимой POST-проверки](final-independent-review.md) (SHA62f2136b35274b6f3d5c769bb37e9cb3fe87acf6ff70f05a6959c5ea52aa7a1c). Замечания переданы пользователю до принятия; числовых исправлений не потребовалось. Исследовательский набор, исторически использованный в предыдущих опытах, не является новым нетронутым тестом.

## Наблюдаемый результат

Все38 заранее описанных фиксированных вариантов выполнены на всех10 исходных внешних семейных разбиениях:426 EOS cases,72 семьи, по36 семей каждого класса. Минимальный наблюдаемый семейный logloss среди38 вариантов —0.613912 у raw_h_mlp; у matched old-length —0.650518, rich-counts logistic —0.665208, rich-counts MLP —0.652626. Это описательное сравнение большого набора, а не выбор универсального победителя по внешнему тесту.

Для raw_h_mlp улучшение logloss относительно rich-counts logistic равно0.051296, pointwise95%CI[-0.008169,0.106475]; относительно old-length 0.036606,CI[-0.024911,0.100637]; относительно counts MLP 0.038714,CI[-0.041595,0.127794]. Все эти интервалы включают ноль. У всех рассматриваемых вариантов интервал улучшения против rich-counts logistic включает ноль. Надёжное дополнительное преимущество фазовых признаков этой серией не установлено.

| Вариант | Pooled family logloss ↓ | Pooled family AUROC ↑ |
|---|---:|---:|
| old_length | 0.650518 | 0.679012 |
| rich_counts | 0.665208 | 0.645062 |
| rich_counts_mlp | 0.652626 | 0.670525 |
| raw_geometry_gru | 0.648703 | 0.696759 |
| raw_geometry_mlp | 0.642755 | 0.675926 |
| raw_h_gru | 0.657088 | 0.649691 |
| raw_h_mlp | 0.613912 | 0.696759 |
| raw_joint_gru | 0.665436 | 0.640432 |
| raw_joint_mlp | 0.659254 | 0.664352 |
| meanvar_geometry_gru | 0.682230 | 0.610340 |
| meanvar_h_gru | 0.688873 | 0.591049 |
| meanvar_joint_gru | 0.683493 | 0.608796 |
| meanvar_geometry_mlp | 0.680479 | 0.611883 |
| meanvar_h_mlp | 0.665675 | 0.650463 |
| meanvar_joint_mlp | 0.653423 | 0.675154 |
| meanvar_counts_geometry | 0.653716 | 0.685957 |
| meanvar_counts_h | 0.665314 | 0.658179 |
| meanvar_counts_joint | 0.706749 | 0.594907 |
| phase_0_h | 0.629975 | 0.705247 |

Полные38 строк и все метрики находятся в full_metrics.csv; fold_metrics.csv содержит отдельные10fold метрики; paired_comparisons.csv —111 заранее одинаково посчитанных парных сравнений. Порог классификации0.5. Не смешивать pooled72family, pooled426row и среднее10fold: три единицы представлены отдельными колонками.

## Метод и сопоставимость

Метки historical robustness и outer folds сохранены побайтно по input-freeze SHA ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475. Два добавленных позднее EOS случая исключены из426 matched cohort. Каждая семья целиком принадлежит одному внешнему тесту. Три внутренних семейных split используются только внутри собственного outer-train; scaler, selection и LR schedule не видят outer-test. Case BCE получает одинаковый суммарный вес на семью; при selection и итоговом подсчёте case probabilities арифметически усредняются по семье. Это разные, явно заданные objective.

Полные raw поля: counts один раз (geometry_n==h_n), means и Welford M2 для geometry13каналов и h4096координат каждого из36decoderblocks в Q/R/A/G. h снят после attention/MLP residual additions, до глобальной final norm. Geometry включает нормы, скалярные произведения и residual terms, а не только норму h; определения каждого канала приведены в feature-method-notes.md. G отсутствует во всех426; Q/R/A имеют n>1. Отсутствующая фаза —missing, а не нулевое наблюдение. Service/whitespace-only tokens исключаются согласно исходной политике сбора.

Raw M2 масштабируется с числом наблюдений; variance=M2/(n−1) при n>1. Mean+variance-only варианты исключают явные counts/length covariates, сохраняя8missing masks; это НЕ доказательство удаления скрытой информации о длине. Остальные raw и meanvar+counts arms имеют те же14count/missing/loglength covariates, что rich-counts baseline. Old-length baseline имеет исходные две длины. Joint geometry/h могут косвенно кодировать длину через моментные тождества; все сводки R/A требуют уже завершённой генерации, поэтому это анализ связи с completed trace, не заранее доступный сигнал.

Фиксированный label-blind signed-log применяется до train-only weighted normalization; missing заменяется train-mean, значения ограничиваются±20. Общая линейная проекция изучается лишь когда ширина входа больше заданного cap16/32/64, иначе Identity. GRU проходит по порядку36block vectors (или12/18 retained blocks), не по токенам и не по времени фаз. MLP усредняет block representations. Hidden16 в fixed series; точные размеры/параметры/фазы/retained indices находятся в model_configurations.csv и training_aggregate.csv. Совместный h+geometry не дал устойчивого выигрыша; увеличение projection64 и уменьшение числа blocks не показывают монотонного улучшения.

## Обучение, остановки и диагностика

AdamW lr.001,weight_decay.01,dropout.1,batch16,seed42+inner index. Десять эпох настоящего LR warmup; ReduceLROnPlateau по внутреннему validation(patience20,factor.5), restorebest. Every epoch начиная с1 eligible для checkpoint; диагностическая длина≥80, cap400, patience50 после warmup. Один count-MLP fit достиг400(cap), best394: это not_converged_epoch_budget, не plateau. Внешний refit использует median3bestepochs (фактически1–136), без искусственного floor80; per-epoch LR —pointwise median внутренних trajectories с удержанием последнего LR у более коротких. Это frozen inner-only schedule, без outer validation.

В научной серии1110 neural inner fits:1109 validation_plateau и1 cap400. У1061 из1110 последняя validation loss больше собственного минимального значения на>0.02. Plateau tail часто означает насыщение train вместе с ухудшением validation после раннего минимума. Не трактовать tail-only overfit=false как отсутствие переобучения.37 агрегированных графиков в curves/: unweighted mean доступных overlapping inner fits, меняющийся N≥3 после stopping; это диагностика, НЕ outer OOF score. Все исходные per-epoch train/validation/metrics/LR/GPU curves и checkpoints сохранены приватно. Продлённая проверка raw_geometry_gru:30fresh fits,min160/cap800, по всем10folds; pooled inner differences относительно собственного fixed base: min-0.00424639,max0.00000000. Диагностика не открывала внешний тест.

## Autoresearch-этап и бюджет

Применена адаптация принципа Karpathy autoresearch: фиксированные данные/evaluation, ограниченный следующий move, журнал решений и отрицательных результатов. Вместо исходного5min/autonomous infinite loop —согласованный локальный12h deadline, внешний независимый review и семейная nested evaluation. Источник: https://github.com/karpathy/autoresearch (program.md).

Каждый из10folds получил отдельного свежего proposer и другого critic, видевших только собственные inner результаты38fixed+continuation. Все10предложений одобрены PRE: h M2 lr.0003 для3folds, geometry M2 weight_decay.1 для1, geometry M2 hidden8 для3, raw geometry weight_decay.1 для1 и hidden8 для1, geometry variance hidden8 для1. **Ни одно адаптивное предложение не было обучено.** После проверок оставалось6349.347s; ресурсная оценка точных предложений30inner+≤10refits при cap400 —3029.154s, плюс120s coordination и обязательные3600s финала =6749.154s. Root заранее разрешил conditional fixed38-only finalization при невозможности вместить адаптацию. Срок1791175639.9424725(2026-10-05 09:47YEKT) не расширен, epochs не сокращены. Следовательно, эта работа даёт фактические результаты fixed grid и longer diagnostics, но не результат завершённого адаптивного алгоритма.

В подготовке адаптации выявлен и исправлен до первого adaptive fit дефект eligibility: discard мог попасть в финальный минимум. Новый код включает candidate только при new pooled inner loss<base−1e−4; effective no-op/dedup preflight и exact fixed prediction reuse требуют matching config/epoch/LR/seed/train IDs/provenance после freeze всех10choices. Синтетические boundary/mismatch checks и свежая независимая PRE прошли; фактический adaptive reuse не был выполнен и не выдаётся за проверенный end-to-end результат.

Всего1678actual attempts:1677completed,1 сохранённая calibration IO failure(WinError5 atomic replacement после42epochs). Неудача и оба checkpoints41/42, optimizer/scheduler/RNG/curves сохранены; после отдельного разрешения выполнены3fresh calibration attempts, без повторения optimizersteps. Все38fixed endpoints завершены равномерно; omitted fixed endpoints0. Существенные resource gates и отрицательные попытки отражены в HISTORY_RU.md. Зафиксированный train receipt time всех attempts≈5.217h; это не весь wallclock: preprocessing/проверки/координация/финал также потребляли budget.

Максимальный observed reserved GPU bytes в научных inner fits 2157969408; минимальный observed CUDAfree 5284823040, выше2500MiB. Запуски последовательные, защищённые Windows JobObject assign-before-resume+external deadline, чужие процессы не затрагивались. Все fit receipts приватно сохранены.

## Ограничения и воспроизводимость

72семьи, один исторический набор фиксированных folds,38моделей и много внутренних checkpoints. Bootstrap2000 stratified paired family resamples даёт pointwise95%CI по уже полученным OOF predictions: без поправки на multiple comparisons, без повторного обучения/неопределённости split. Различие feature arms не отделяет все варианты ёмкости и optimizer dynamics; наблюдаемая предиктивная связь не доказывает причинность. Отсутствующий G и constant missingness не проверяют перенос на новые phase masks. Публикационный test не создан и не объявлен pristine.

Fixed training experiment.py SHA e18f7645456a1d2e8960dcefdda30ea376a742a10e1ea5c6ef0d5f95458fe25c сохранён отдельно вместе с шестью исходниками. Текущий experiment.py SHA352d2203f33e6518e5d316bf0fd2551815a8ea84fe9c6543acb9cf56de82232c содержит reviewed adaptive control/reuse patch и вычислял финальную агрегацию; features/predictor/support hash не менялись. Result.json содержит aggregation hash; приватный POST packet явно содержит обе версии и их provenance. Raw H5/закрытые условия/метки/OOF/family IDs/checkpoints не включаются в Git. Независимая POST-проверка и root acceptance завершены; итог фиксируется одним локальным коммитом в research/phase-summary-study. Публикация не выполняется.
