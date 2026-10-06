# Сохранённые векторы и GRU: фактический результат

Результат принят главным чатом с ограничениями после новой независимой итоговой проверки: **ACCEPT WITH LIMITS**. Завершены семь из восьми фиксированных endpoints на всех десяти outer folds. Добавленная ценность сохранённых векторов сверх доступных shortcuts в этой проверке не подтверждена. Это не доказательство отсутствия информации в векторах. `both_plus_phase` и adaptive не обучались, выводов об их качестве нет.

## Что именно сравнивалось

| ID | Понятное название | Вход и роль |
|---|---|---|
| raw_h_mlp | Прежняя фазовая модель | Старый posthoc winner среди 38 вариантов: MLP на фазовых сводках, точные прежние OOF и замороженные веса |
| old_length | Прежний контроль длины | Точные прежние OOF той же популяции и folds |
| rich_counts | Прежний расширенный контроль счётчиков | Точные прежние OOF той же популяции и folds |
| metadata_alone | Новый контроль метаданных | Обе GRU-ветви, но координаты векторов занулены; позиции, роли, длины и маски доступны |
| metadata_plus_phase | Метаданные плюс прежняя фазовая модель | Тот же контроль с frozen prior logit и 16 frozen hidden признаками |
| anchors_alone / anchors_plus_phase | Якорные векторы отдельно / плюс phase | Три якоря и все 36 блоков; только anchor-ветвь |
| sparse_alone / sparse_plus_phase | Редкие векторы отдельно / плюс phase | Все записанные sparse-позиции и 12 блоков; только sparse-ветвь |
| both_alone / both_plus_phase | Обе векторные ветви отдельно / плюс phase | Конкатенация anchor и sparse представлений; последний вариант не допущен по ресурсу |

Metadata-контроль имеет BOTH-архитектуру. Поэтому `both_alone` против `metadata_alone` соответствует занулению координат в той же архитектуре. Для anchors/sparse контроль не абсолютно matched: отличаются число ветвей, positional metadata и capacity. Сравнения описывают исследованные pipelines, а не изолированную причинную роль координат.

## Данные, оси H5 и смысл сохранённых величин

Использованы ровно исходные 426 EOS-случаев и 72 семейства с замороженными десятью outer folds; две новые строки не вошли. Метки постоянны внутри семейства. Разбиения, cohort и метки не менялись. Независимая единица анализа — 72 семейства, а не 426 независимых наблюдений. Возможная тематическая зависимость семейств не исключена.

`anchors_h_fp16` имеет оси `[3,36,4096]`: якорь × decoder block × координата. Якоря: конец условия, конец промпта, последний содержательный токен генерации. `sparse_h_fp16` имеет `[S,12,4096]`, фактически S=30–32: позиция генерации × блок × координата; блоки 2,5,…,35. `h` снимается на выходе полного decoder block. Native `uint16` интерпретируется побитово как little-endian FP16, а не численно приводится к float; все декодированные координаты конечны. Использованы все 4096 координат и все записанные позиции/слои, без PCA или скрытого усечения.

Sparse отбор несёт биты 1=first8, 2=hash16, 4=last8, включая пересечения. Проверены сохранённые позиции, порядок, количество и роли отбора. `service_mask` сам по себе не восстанавливает полный content universe: сборщик дополнительно исключал whitespace-only токены. Повторная токенизация и реконструкция всех возможных токенов не выполнялись. Нулевые placeholders и padding имеют отдельные presence-маски и не считаются измерениями.

Независимый POST сверил все 426 H5 с whole-file SHA freeze, manifest, корпус, побитовое соответствие vector-cache оригиналам, восемь hashes vector arrays и 13 prior arrays. Подготовленный приватный кеш около 1,717 GB не публикуется. Замороженный cohort SHA: `ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475`.

## Архитектура и отсутствие утечки

Нормировка каждой координаты использует только текущий TRAIN: одинаковый суммарный вес семейства и равные веса валидных снимков внутри случая, затем clipping ±20. Одна обучаемая проекция 4096→32 и GELU применяется ко всем снимкам. Первая GRU читает слои с номером блока, вторая — три якоря либо sparse-токены; hidden=16. Для якорей доступны identity, log/относительная позиция и presence, для sparse — позиции и selection roles. Packing удаляет отсутствующие кадры. Во всех вариантах сохраняются log-длины, counts и masks; эти признаки могут кодировать длину. Утверждения «без длины» нет.

В phase-вариантах старые weights и scaler `raw_h_mlp` заморожены и обучены на точно тех же текущих inner TRAIN либо outer TRAIN. Проверены все 40 прежних checkpoints и training membership. Во всех 90 новых phase inner fits и 30 phase refits membership совпал с соответствующим prior fit. Исходный logit — фиксированный additive offset; 16 скрытых признаков поступают новой голове. При нулевом residual прогноз равен prior. Старый winner выбран постфактум, поэтому это incremental exploratory сравнение, а не независимый новый выбор победителя.

Inner TRAIN/validation и outer test непересекаются по семействам. Наружные прогнозы были закрыты до окончательного закрытия выбора параметров. Каждый новый fit имеет собственные receipt, history, scaler и checkpoints; логических повторов нет. Состояние сохранённых best weights проверено независимо. Семь scalers пересчитаны в точном объявленном dtype и совпали побитово; первоначальное отличие альтернативного higher-precision пересчёта до 0,000219 исчезло при воспроизведении FP32 арифметики. Научный код из-за этого не менялся.

## Все настройки и фактическое обучение

Фиксированная конфигурация всех core arms: compression=32, hidden=16, LR=0.001, weight_decay=0.01, dropout=0.1. Три inner family splits внутри каждого outer TRAIN. Семейно сбалансированный case BCE — обучающий surrogate; family inference использует среднее вероятностей, а не среднюю case loss.

Каждая эпоха начиная с первой может стать лучшей. Inner minimum=80, cap=400, warmup=10; ReduceLR при 20 эпохах без улучшения, factor=0.5; validation patience=50 после minimum. Best weights восстанавливаются. Каждый outer refit выполняет ровно median трёх inner best epochs и pointwise median их LR-траекторий; outer validation не используется. Minimum=80 относится к inner диагностике, поэтому refit в 1–96 эпох — объявленная схема, не скрытое сокращение.

Фактически выполнены 210 core inner fits и 70 refits, все completed, плюс три pilot fits: anchors, sparse, both+phase на первом inner split первого outer fold. Pilot minimum=80, cap=160; все три остановились на 80, лучшие epochs соответственно 9,5,2. Во всех 210 core inner fits stop reason=`validation_plateau`, cap=400 не достигнут. metadata_alone: 80–268 epochs, best=1–218; остальные завершённые endpoints: 80 inner epochs и ранние best checkpoints. Plateau означает выполненное правило остановки, не доказанную сходимость.

Первоначальный AUTO RESEARCH план позволял один fold-local proposal по одному полю из compression 16/32/64, hidden 8/16/32, LR .0003/.001/.003, decay .001/.01/.1 или cap 400/800. Этот этап **не был выполнен**. Фактический core-only gate запретил adaptive inner/outer, любые другие конфигурации и cap=800; MAX=323 включал 3 pilot+320 core. Оценки восьмого endpoint и adaptive отсутствуют.

## История восстановления и ресурсная остановка

Первый защищённый pilot launch завершился до любого fit: PID venv launcher shim не совпадал с настоящим Python runtime. Научных fits в этой попытке было ноль. Job cleanup и ошибка сохранены. Старый 8 h бюджет и его pilot window истекли; исходные bytes, попытка и checkpoints сохранены, не переоткрывались.

Пользователь вновь разрешил GPU и отдельную ограниченную серию. После разрешения более 8 часов с условием «не сутки» главный чат выбрал новый абсолютный 12 h бюджет, включая подготовку, итог и проверку, с жёстким последним часом на finalization. Anchor=1791227031.4746203, deadline=1791270231.4746203, scientific cutoff=1791266631.4746203. SHA consumed budget=`8434ba1ce6271f630e02c144ab9f803dd0ac7dbcebb2247ecfe0355ba5da699c`; продления и нового anchor не было.

CPU repair сохранил PID guard: реальный Python проверяется по executable, ancestry, creation и named Windows Job membership. Процесс создаётся suspended и привязывается к Job до resume. Испытаны настоящий shim/descendants, ранний shim exit, deadlines, STOP/sentinel, replay/config substitution, scope/count, endpoint admission и graceful partial. Критический guard-check нашёл missing terminal после hard Job timeout; parent после owned cleanup теперь создаёт terminal только если отсутствует, не перезаписывая существующий. Интегрированный CPU dummy timeout→terminal→production finalizer прошёл. До научного запуска root принял конкретную техническую delta по receipts; не утверждалось, что предшествующий reviewer видел новый hash. Финальный независимый POST проверил фактический итоговый код.

Три разрешённых pilot fits выполнились в часовом окне и завершились STOP перед resource gate. Первоначальный прогноз полного core+adaptive не помещался. Новый просмотренный core-only proposal сохранил восемь фиксированных arms и научную схему, но разрешил только best-effort полный ten-fold prefix в порядке controls first: metadata_alone, metadata_plus_phase, anchors_alone, anchors_plus_phase, sparse_alone, sparse_plus_phase, both_alone, both_plus_phase. Завершение всех восьми не обещалось.

Перед endpoint и fit стоимость оставшихся стадий оценивается по actual pilot/live p90 epoch times с IO, train case scaling, setup, train-only epoch tails, точным известным refit epochs, factor=1.5 и 1800 s coordination buffer; 400-epoch sensitivity сохраняется отдельно. Это эмпирическая оценка, не верхняя граница. Ни epochs, ни LR не сокращались под прогноз; outer quality в admission не читалась (288 records outer_quality_read=false).

Завершены первые семь endpoints на всех десяти folds. `both_plus_phase` отвергнут до первого fit: прогноз 23318.912 s > оставшиеся scientific 22574.009 s; cap sensitivity=24633.142 s. Незавершённых endpoints нет. Принятый ресурсный gate не пересматривался задним числом после открытия качества, бюджет не продлевался.

Protected study wall=11802.139 s (3.278 h), сумма времени core fits=10297.762 s. GPU epoch-end minimum free=4890 MiB при reserve=2500 MiB, maximum owned peak reserved=2206 MiB. Это наблюдённые точки, не непрерывное измерение всей системной VRAM. Supervisor exited0, owned Job active=0, cleanup complete; PID 9088/13040/40600 отсутствовали. STOP активен. Чужие процессы не останавливались; downloads, Kaggle, внешняя или платная compute не использовались.

## Оценка, полные метрики и ограниченный вывод

Первичная метрика — pooled-family logloss по 72 семействам. Family probability — арифметическое среднее case probabilities; case metrics, pooled-family и mean-fold показываются отдельно. AUROC, AP, Brier и balanced accuracy при 0.5 вторичны. Balanced accuracy не следует называть обычной ACC: обычная accuracy не сохранена. [Все пять метрик во всех агрегациях, каждый fold, pooled CI и все 26 paired comparisons](FULL_METRICS.md).

Новый metadata+phase имеет описательный logloss 0.602728 против prior raw_h_mlp 0.613912; delta=−0.011184, условный paired 95% CI [−0.045445,0.023599]. Это не подтверждённое улучшение. Все пять vector-vs-metadata delta положительны, и все CI включают ноль: anchors +0.023575 [−0.101011,0.141479]; sparse +0.063401 [−0.073494,0.197437]; both +0.034316 [−0.077909,0.134241]; anchors+phase +0.021585 [−0.019054,0.060631]; sparse+phase +0.026823 [−0.003226,0.056239]. В данной проверке добавленная ценность векторов не установлена.

Номинальный CI both_alone−raw_h_mlp [0.002882,0.140619] исключает ноль в сторону ухудшения, но после семи arms, 26 сравнений и прежнего поиска winner без multiplicity correction это не подтверждённое универсальное ранжирование. CI основаны на 10000 family draws, условны на fixed OOF и выполненный подбор; они не отражают retraining/selection uncertainty и перекрытие train folds. Это исторический уже изученный cohort, не pristine final test. Причинных выводов, доказанного отсутствия сигнала, обобщения на другие модели/популяции и утверждений о сходимости нет.

## Проверяемость, графики и принятие

Новый независимый Sol POST по нейтральному фактическому packet и коду проверил все source/data hashes, 283 memberships/configs, 566 checkpoint hashes, exact best weights, frozen phase, полные десять OOF наборов и их case/family/fold метрики. Расхождение метрик=0; CI воспроизведены с максимальным расхождением 1.11e−16. При сохранении перечисленных ограничений критических исправлений не требуется. [Полная независимая проверка](final-independent-review.md).

result.json сохранён в исходных bytes и исходном terminal status; принятие отдельно записано в accepted-receipt.json. Source/runtime/review lineage и отказ последнему endpoint сохранены приватно. Данные, task/family IDs, OOF, H5, weights, transforms и raw logs в Git не входят. В публичных файлах остаются код, агрегированные метрики/кривые и hashes provenance.

| Endpoint | Inner epochs | Best epochs | Refit epochs | Stop |
|---|---|---|---|---|
| metadata_alone | 80–268 | 1–218 | 26–96 | validation_plateau |
| metadata_plus_phase | 80–80 | 1–27 | 3–9 | validation_plateau |
| anchors_alone | 80–80 | 1–11 | 5–8 | validation_plateau |
| anchors_plus_phase | 80–80 | 1–9 | 1–7 | validation_plateau |
| sparse_alone | 80–80 | 1–10 | 5–8 | validation_plateau |
| sparse_plus_phase | 80–80 | 1–10 | 1–7 | validation_plateau |
| both_alone | 80–80 | 1–8 | 5–7 | validation_plateau |

Полные per-epoch inner trajectories: train/validation family logloss, LR, epoch time с IO, GPU free/owned reserved. Это диагностика обучения, не OOF качество. Все семь PNG просмотрены.

- [metadata_alone](curves/curves-metadata_alone.png)
- [metadata_plus_phase](curves/curves-metadata_plus_phase.png)
- [anchors_alone](curves/curves-anchors_alone.png)
- [anchors_plus_phase](curves/curves-anchors_plus_phase.png)
- [sparse_alone](curves/curves-sparse_alone.png)
- [sparse_plus_phase](curves/curves-sparse_plus_phase.png)
- [both_alone](curves/curves-both_alone.png)

Код: [признаки](../../research/saved_vectors_features.py), [предиктор](../../research/saved_vectors_predictor.py), [эксперимент](../../research/saved_vectors_experiment.py), [техническая обвязка](../../research/saved_vectors_support.py). CPU guard tests сохранены; после принятия научных пересчётов не выполнялось. Итоговый commit локальный в research/saved-vectors-gru; push не разрешён.
