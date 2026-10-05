# Независимая PRE-проверка обновлённого пакета

Вердикт: **APPROVE_ONLY_CALIBRATION**. Полная серия сейчас не одобрена.

Объект проверки — фактический `neutral-pre-review-packet.json`, SHA256
`ba0507da8f4c7c30e5e2f27856ecf612db1c21afb3f63c1d8e79e32675ab3365`,
`revised-pre-run-neutral.md`, текущие код, PLAN_RU, frozen inputs, folds,
arithmetic cache и технические свидетельства. Предыдущие PRE-отчёты и их выводы
не читались. Обучение, оценка предиктора и пересчёт fit-метрик не запускались.

Допустимы только три последовательных CUDA calibration fits из packet:
geometry/h/joint raw GRU с теми же 14 rich-count covariates,
compression64/hidden32, minimum80/maximum160 epochs, checkpoint eligible с epoch1.
Состав split подтверждён фактическим `calibration_design()`: outer7/inner3,
train262/validation126. Он выбран по числу случаев и фиксированному tie-break,
без model quality. Результаты calibration могут менять ресурсный прогноз;
они не разрешают глобальный отбор признаков, архитектур или folds.

Непосредственно перед запуском главный чат должен передать замечания пользователю
и создать новый gate, связанный с указанным SHA: `scope=calibration_only`,
`allowed_stages=[calibration]`, `maximum_actual_fits=7`,
`full_series_approved=false`, `fresh_sol_review=true`,
`remarks_delivered_to_user=true`. Запуск — через существующий supervised
Windows JobObject, с исходным deadline `1791175639.9424725` и неизменным budget.
Ровно четыре прежних completed pilot fits сохраняются; максимум три новых.
NaN/OOM/утечка/исчерпание бюджета останавливают работу без автоматического retry.

Что выдержало проверку:

- Независимая текущая read-only сверка SHA подтвердила packet, все шесть code
  hashes, PLAN_RU, исходный input-freeze, preparation receipt, все raw arrays,
  fixed-log receipt и все шесть log-cache arrays. Проверены также SHA math,
  revision-boundary, resident-equivalence, resident-profile и forecast свидетельств.
  Фактические candidates, split audit и calibration design равны packet.
  Найдены только четыре completed старых pilot receipts; actual resident
  calibration и resident forecast ещё отсутствуют. При этой сверке до исходного
  deadline оставалось около 37 706 секунд; это наблюдение, не новое начало бюджета.
- Единица primary анализа — 72 семьи, не 426 независимых решений. Case BCE имеет
  равную сумму коэффициентов по семье; inference усредняет вероятности внутри
  семьи. Inner selection использует pooled family logloss трёх family splits.
  Logistic length/counts C-grid использует те же splits и семьи. Pooled OOF,
  mean-fold и row metrics имеют разные названия и не должны смешиваться.
- Код исключает пересечение train/inner-validation/outer-test семей. Learned
  scaling и compression обучаются только на соответствующем train. Fixed FP64
  log-cache является label-blind арифметикой исходных FP32 mean/M2/variance;
  отсутствует PCA или feature selection по всему корпусу. Исходные 426 H5
  сверены при подготовке с frozen whole-file SHA и отдельно с payload checksums.
- Raw модели получают точный baseline набор: два log lengths, четыре log counts,
  четыре n=0 и четыре n<=1 индикатора, всего 14. Geometry/h counts совпадают и
  вводятся один раз. Mean/variance без explicit counts всё ещё несут missingness
  и потенциальную информацию о длине; считать длину полностью удалённой нельзя.
  G отсутствует во всех 426 случаях, имитируемого G-only сигнала нет.
- Любая epoch1+ может быть лучшей; minimum80/160 ограничивает диагностику/раннюю
  остановку, а не checkpoint selection. Cap400/800 не является доказательством
  сходимости. Refit epochs — точная медиана трёх inner best epochs без floor80.
  LR записывается до `scheduler.step`, то есть это LR фактически использованной
  эпохи; pointwise median трёх traces и hold-last корректно воспроизводятся
  при refit без validation/test. Это новый train-only refit protocol, а не
  восстановление прежнего optimizer trajectory. Все десять schedules фиксируются
  до outer prediction соответствующего endpoint.
- Тест resident/staging использует одинаковые batch values/order и CUDA RNG;
  CUDA logits/loss и градиенты совпали битово, optimizer updates отсутствовали.
  Cached-log equality проверена на representative cases всех groups/stats;
  глобальная integrity дополнительно покрыта фактическими SHA cache.
- Memory plan считает resident inputs, 10×parameter bytes, два input minibatches
  и 512MiB workspace сверх 2500MiB reserve. Allocator cap не повышается нижней
  границей. Отрицательный memory test имеется. No-fit профиль largest64/32
  показывает plan2.603/2.610GB для h/joint при available-after-reserve4.865GB.
  Он подтверждает размещение, а не training peak. Его feature/predictor hashes
  текущие; support hash профиля старее текущего gate-кода, поэтому актуальность
  gate-проверок обоснована отдельными current-code boundary tests.
- Root/stage gates связаны с packet/code/plan/input/cache. Старый pilot gate
  отвергает revised calibration/study. Full resource gate требует affirmative
  approval и совпадающие calibration/forecast SHA; отрицательные и stale
  fixtures отвергаются. Существующий JobObject boundary имеет проверенные
  create-suspended/assign-before-resume/kill-on-close и owned-process deadline.
- Endpoint order сохраняет все 38 names, core12 выполняется по всем десяти folds.
  Outer predictions не читаются для следующего выбора. Fold-local adaptive
  packets содержат только соответствующие inner results одинакового завершённого
  набора endpoints; incomplete longer ignored uniformly. Final selection closure
  запрещает новые actual fits до раскрытия outer metrics.

**CONDITIONS_FULL** — разрешение метода после измеренной calibration не является
разрешением исполнения полной серии. До следующего full gate обязательны:

1. Получить actual calibration receipts, histories, preparation/epoch cost и
   allocated/reserved GPU peaks; подтвердить reserve при фактическом обучении.
   Создать actual resident forecast и явно решить, помещается ли core12 с
   coordination/final/review reserves в оставшийся исходный бюджет. Max-fit ceiling,
   8GiB disk checks и per-endpoint admission сохраняются.
2. Исправить недооценку empirical longer reservation в
   `phase_summary_experiment.py:260`: `extra_epochs=max(empirical_epochs.values())`
   может быть 80–159, хотя longer diagnostic требует минимум160. Longer cost
   должен резервировать >=160 epochs; adaptive cost также должен учитывать
   minimum160, если допустима база `continued_all_fields`. Альтернатива —
   использовать >=160 scenario для этих admission reserves и явно закрепить
   это в root gate. Проверка одной monotone cap sensitivity этого не доказывает.
   Это техническая поправка бюджета, не разрешение научно менять состав серии.
3. Сохранить original budget equality при каждом launch. Сейчас `budget.json`
   точно совпадает с packet.original_budget, автоматического продления нет,
   но runtime берёт deadline из изменяемого `budget.json` без сравнения с
   reviewed original. Предпочтительно добавить явное сравнение до supervisor
   и stage entry; минимум — обязательная проверка главным чатом перед каждым
   stage. Изменение обоих resource-gate/budget deadlines не должно создавать
   новый разрешённый предел. При правке кода обновить hash-bound техническую
   проверку и packet до запуска.
4. Forecast empirical/160/cap400–800 — оценки чувствительности, не гарантия
   worst-case wall time. Три calibration fits не устанавливают stopping epoch
   всех будущих folds. Показать фактические сценарии и допускать endpoints только
   по ресурсам; явно перечислить omitted/incomplete endpoints, сохранить all10
   folds для каждого признанного результата. Полная серия требует отдельного
   affirmative current resource gate с исходным deadline и full scope.

Допустимость LR/refit, scaler, family metrics, baseline и sealed/fold-local
selection проверена для описанного метода. Научное изменение этих правил
потребует новой PRE. После фактической серии нужен другой свежий Sol POST
по code/data/configs/predictions/fold IDs. Эксперимент остаётся exploratory:
нет pristine final-test, причинного вывода, multiplicity/refit uncertainty
из одного pointwise bootstrap. Научный результат этой PRE-проверкой не признан.
