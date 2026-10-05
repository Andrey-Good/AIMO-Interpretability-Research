# Независимая PRE-проверка phase-summary-study-v1

**Вердикт: APPROVE_ONLY_PILOT; HOLD_FULL_SERIES.** Разрешён только ограниченный ресурсный пилот из четырёх уже заданных fit на первом inner split, без outer predictions и без автоматического перехода к полной серии. Для полной серии ниже есть два конкретных исправления. Замечания необходимо передать пользователю до первого научного запуска.

Проверен нейтральный пакет SHA256 `a21248f189b39674f9daf41bf54ca0b1e094ac45e552b32089d4680c58d14557` и фактический код. История чата, предыдущие рецензии и результаты закрытых опытов не использовались. Научных fit в этой проверке: **0**. Код не изменён; создан только этот отчёт. Проверка выполнена отдельным Sol-рецензентом без истории родительского чата.

## Что разрешено пилоту

- Ровно `rich_counts`, `raw_geometry_gru`, `raw_h_gru`, `raw_joint_gru`, на первом inner split первого outer fold, с текущей plateau policy. Это проверка стоимости и исполнимости; не оценка качества на outer test.
- Запуск через `supervise`, с Windows Job, исходным 12-часовым deadline от первого научного пилота, сохранением попыток/чекпоинтов и остановкой при NaN/OOM/нарушении разбиения.
- После четырёх fit остановка на `completed_awaiting_root_resource_gate`. Полная серия этим вердиктом не разрешена. Пилот не доказывает сходимость всей серии и не обосновывает её завершение за 12 часов.
- Перед запуском перепроверить доступную VRAM. На момент этой проверки свободно `7486832640` bytes из `8589410304`; текущий allocator cap оставляет ровно `2621440000` bytes (2500 MiB). Оговорка о нижней границе allocator cap ниже существенна, если свободная память изменится.

## Исправления до полной серии

### P1 — inner selection и outer refit используют разные LR trajectories

В `research/phase_summary_predictor.py:97-106` создаются AdamW, ReduceLROnPlateau и warmup. Scheduler вызывается только внутри `if validation` (`119-124`). В `phase_summary_experiment.py:167` outer refit получает пустую validation и только `target_epochs`, взятый из inner результатов. Поэтому после warmup refit держит исходный LR, хотя победившие inner fit могут многократно уменьшить его. Выбор median best epoch не переносит эту часть метода.

Это не утечка, но существенно меняет алгоритм после выбора: outer качество может отражать другой режим обучения. Особенно ненадёжна интерпретация continuation/plateau как достаточного обучения финального предиктора.

Минимальное исправление: до outer predictions определить и сохранить **inner-derived LR schedule вместе с числом эпох**, затем воспроизвести его при refit без outer информации. Альтернатива — один заранее заданный scheduler, не зависящий от validation, одинаковый в inner и refit. Проверка без научных fit должна показать, что refit действительно получает зафиксированную политику. Нельзя подбирать refit LR или epochs по outer метрике.

### P1 — ресурсный допуск не проверяет положительное решение, а forecast не является верхней оценкой

`phase_summary_support.py:57-60` проверяет только SHA пилотного receipt. Ни положительный вердикт resource gate, ни допустимость forecast, ни неизменность плана/лимитов не проверяются. Наличие файла с правильным SHA достаточно даже при отрицательном решении. В `phase_summary_experiment.py:95-100` forecast — максимум времени трёх raw GRU pilot fit, умноженный на 1720 и 1.25, плюс 5400+3600 секунд.

Фактор 1.25 не покрывает обоснованно все заданные различия: continuation допускает 800 эпох против 400 в пилоте; новые конфигурации могут остановиться позже пилотных; compression=64 увеличивает вычисления относительно 32; outer refit обучается на большем числе строк, чем один inner train. Поэтому названия `upper_count`/`conservative_seconds` не превращают этот расчёт в консервативный временной bound.

Минимальное исправление: требовать явный `approved=true`, привязанный к точному пилотному receipt, актуальному пакету/плану и исходному deadline; отрицательный/неполный gate должен отклоняться до fit. После пилота составить документированную оценку из фактических времён подготовки/эпох и предусмотренных максимальных эпох, размеров train, ширины/compression, refit и coordination/postreview reserves. Если оценка не помещается, остановить серию и вынести изменение объёма на пользователя. Не расширять исходные 12 часов и не урезать обещанную серию молча.

### P2 — reserve VRAM имеет неправильную нижнюю границу

`phase_summary_support.py:73` использует `max(.05, (free-reserve)/total)`. При `reserve < free < reserve + .05*total` разрешённый allocator cap может потратить часть обещанного 2500-MiB reserve. Текущий снимок памяти в этот интервал не попадает, поэтому это не блокирует ограниченный пилот при повторном подтверждении памяти.

До полной серии убрать повышающий floor или отклонять fit, если рассчитанный доступный cap слишком мал. Проверка границы не требует GPU fit. Reserve относится к allocator PyTorch; сторонние/неучтённые CUDA allocations всё равно надо наблюдать в ресурсном пилоте.

## Проверка данных, разбиений и метрик

- Все шесть фактических code hashes, семь cache-array SHA, preparation receipt, два приложенных test receipt и frozen input SHA совпали с пакетом. Frozen SHA: `ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475`. Содержимое H5 заново целиком не сканировалось: проверены связанный preparation receipt и его код полного H5/payload audit (`phase_summary_features.py:43-83`).
- Фактические frozen rows: 426 cases, 72 families, 36/36 family labels, 10 outer folds. Метка каждой строки совпадает с frozen family label; train+validation+test каждого fold покрывает frozen families. Код проверяет непересечение outer частей и единственное outer-test вхождение каждой семьи (`phase_summary_support.py:34-43`). Inner StratifiedKFold делит **семьи**, потом выбирает их строки (`phase_summary_predictor.py:26-33`), без смешивания перефразов между train и validation.
- Primary unit — 72 families, не 426 независимых задач. `weights` даёт каждой семье одинаковую суммарную массу (`predictor.py:23-25`); scaler использует эти веса только на текущем train (`35-49`). Case BCE с такими весами является surrogate: это не точно family logloss после усреднения вероятностей. Selection и final primary metric, однако, считают именно family logloss.
- `length_removed_predictor.py:15-27` арифметически усредняет case probabilities внутри каждой семьи, затем считает метрики по семьям. Inner selection использует pooled inner OOF family logloss (`phase_summary_experiment.py:103-116`); final pooled family и mean-fold metrics сохраняются отдельно (`177-192`). Logistic C=.1/1/10 выбирается теми же inner folds. Старый length baseline пересчитывается на этих же 426 cases, а не сравнивается с чужим историческим числом.
- Pooled outer endpoints, сохранение private case predictions/outer fold IDs и paired family bootstrap реализованы (`169-219`). Интервалы — pointwise bootstrap фиксированных OOF families; они не учитывают повторное обучение/CV или множественный перебор. Для победителя среди многих endpoints нельзя называть такой интервал подтверждающим новым чистым тестом.

## Проверка признаков и сопоставимости

- Raw включает means и **Welford M2**, плюс N/count covariates. M2 не является ни дисперсией, ни средним квадратом; n=1 допускает M2=0. Sample variance вычисляется как `M2/(n-1)` только при n>1. При n=0 mean/M2 — missing, при n<=1 variance — missing (`phase_summary_features.py:107-123`). Missing заменяется train mean после signed log/scaling, то есть zero в standardized coordinates (`predictor.py:50-58`).
- Raw geometry/h/joint и rich-count baselines получают **одни и те же 14 covariates**: log1p(prompt/generated length), четыре log1p(phase N), четыре n==0 и четыре n<=1 masks (`features.py:124-132`). Обе N arrays проверяются на равенство и не дублируются в head.
- Все 426 phase_status — confirmed; G отсутствует во всех случаях. Фактические minima N по Q/R/A/G: `[11,135,53,0]`, maxima `[153,34080,729,0]`. Поэтому G — константно missing, а не обнаруженный нулевой сигнал. Реальные Q/R/A не проверяют сценарий n=0/1; для него есть явная формула и synthetic arithmetic evidence.
- Mean/variance arms с `covariates='missing'` исключают явные N и length, но сохраняют восемь masks всех фаз. Это допустимая проверка «без явных count/length covariates», **не** доказательство удаления всякой информации о длине: величины summaries и их неопределённость тоже могут зависеть от N. Phase-only arms сохраняют masks всех фаз; это следует явно описать при интерпретации.
- Scaler усредняет статистику coordinate по retained blocks и train families; он не подбирает её на validation/test. Learned projection обучается только на train. GRU sequence axis — retained blocks в исходном порядке (`Head.forward:68-71`). MLP сначала применяет тот же проектор к каждому block, потом берёт mean по blocks: это ограниченный baseline без порядка глубины, не равноёмкостный flattened MLP.
- Docstring `predictor.py:4-5` говорит, что geometry сохраняет 13 channels, но фактический `Head` проецирует **весь concatenated phase/stat feature vector**, когда width>compression (`59-63`); в joint projector смешивает geometry и h. Все поля поступают на вход, но после learned compression не гарантируется сохранение всей информации. Это описание метода надо поправить до научного вывода, не менять признаки тайком.

## Epoch/plateau и адаптация

- Best checkpoints разрешены только начиная с epoch80, continuation — epoch160; best восстанавливается. Refit_epochs берутся из median inner best epochs и не из outer (`predictor.py:100-141`; `experiment.py:116,126-128,167`). Epoch cap маркируется `not_converged_epoch_budget`, а не сходимостью.
- Validation plateau — отсутствие улучшения на 1e-4 в течение patience50, с LR reductions; train plateau — отдельная диагностика последнего 20-epoch изменения меньше .001. Validation plateau не требует train plateau, а один пилот не гарантирует достаточность оптимизации 38 endpoints. Из наблюдаемого cap/падающего train loss нельзя делать вывод «модель достигла плато» без оговорки.
- Так называемая continuation **заново обучает** выбранную raw конфигурацию с тем же inner seed, увеличенными min/max_epochs, а не загружает предыдущий optimizer/checkpoint (`experiment.py:126-127`, `predictor.py:79-100`). Это допустимый longer-budget endpoint при явном названии; его стоимость надо учитывать полностью. CUDA RNG не сохраняется в `last.pt`, поэтому файл не доказывает точное возобновление прерванного CUDA fit; автоматического resume здесь нет.
- Fold-local packet содержит только результаты текущего fold, его training families и inner continuation; outer predictions на этой стадии отсутствуют (`experiment.py:123-133`). Все решения десяти folds фиксируются до первого outer prediction (`151-172`). Fresh proposer/другой fresh critic — организационная обязанность root: булевы поля gate сами по себе не доказывают независимость или положительный verdict. Им нельзя давать данные других folds/outer метрики при выборе конфигурации.
- Adaptive code привязывает config и packet SHA, существующий base name и ровно одну prespecified координату (`134-150`). Это исключает изменение labels/folds/evaluation через этот API. Пакет при этом разрешает также полный `[0,1,2,3]` phase set, хотя prose говорит о Q/R/A subsets; G константно missing. Уточнить описание; это не источник утечки.

## Ресурсные/операционные свидетельства и предел проверки

WindowsTrainingJob назначает suspended child до resume, проверяет membership и закрывает/убивает owned descendants; phase supervisor использует эти же классы (`phase_summary_support.py:78-109`, `geometry_gru_support.py:107-207`). Приложенные реальные dummy-process tests включают venv redirector, abrupt controller death и unrelated sentinel. Tests status all_passed и SHA проверены; повторно dummy tests не запускались. Частичная-preservation часть receipt проверяет helpers старого support, поэтому не является отдельным end-to-end test всей phase pipeline; текущий код сохраняет histories/checkpoints, а killed fit может остаться `started` и требует осмотра вместе с supervisor receipt. Автоматический retry неполной попытки запрещён (`predictor.py:153-168`).

JSON atomic write использует `allow_nan=False` (`support.py:23-32`). Последовательный single-child запуск и checks прошлого live supervisor имеются. Прямые CLI `pilot/fold_batch/adaptive/finalize` также доступны: root обязан использовать именно `supervise` для обещанной внешней Windows deadline/cleanup защиты. Состояние пользовательского обсуждения и факт доставки замечаний эта read-only проверка подтвердить не может.

**После пилота необходим новый конкретный ресурсный допуск. До полной серии исправить LR-policy/refit и resource gate/forecast, обновить связанные code hashes и нейтральный пакет, затем проверить изменения в пределах PRE-цикла. Эта рецензия не одобряет будущую изменённую версию кода автоматически.**
