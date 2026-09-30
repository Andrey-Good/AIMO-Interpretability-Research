# Geometry → GRU: план и журнал исследования

Цель: проверить, дают ли полные последовательности 13 геометрических каналов
предсказательную связь с исторической устойчивостью семейства задач, и сравнить
обучаемое сжатие, отдельные каналы, пары/тройки, PCA, L1 и параметры GRU.
Связь не является доказательством причинности.

## Исходный аудит

Старый `output_metrics_gru.py` читает только первые три output metrics и жёстко
ожидает 417 ответов / 72 семейства. Fixed: hidden=8, lr=0.001, 3 эпохи;
sweep: hidden=8/16/32, lr=0.0003/0.001/0.003, checkpoints=3/5/7.
10 внешних StratifiedKFold по семействам, seed=42. В каждом fold остаются
8 внутренних validation-семейств. Точное внешнее membership сохранилось в
приватном OOF; внутреннее восстановлено из неизменного кода разбиения.

| Прежний опыт | Pooled family AUROC | Средняя fold row AUROC | Wall time |
|---|---:|---:|---:|
| GRU fixed, 417 cases | 0.53858 | 0.57754 | 68.38 s |
| GRU sweep, 417 cases | 0.58179 | 0.59830 | 1388.10 s |
| LSTM more-folds, 417 cases | не сохранено достаточно private OOF | 0.57609 | 1431.99 s |

Эти величины — исторический контекст. Новое сравнение должно заново обучить
baselines на тех же frozen cases и folds. Нельзя сравнивать mean-fold row AUROC
с pooled family AUROC или выдавать изменение корпуса за paired улучшение.

На старте доступна RTX 3060 Ti 8 GiB; примерно 3.1 GiB занимают приложения.
Python GPU-процессов не наблюдалось. Broadcast и графические приложения
не трогаются. Фиты выполняются последовательно с резервом свободной памяти
2.5 GiB. CPU RAM cache одного fit ограничен 256 MiB; это ограничение кеша,
а не числа токенов. Модель получает каждый токен каждого выбранного ответа.

## Frozen data и единица анализа

В исходном аудите было 426 ответов, 72 семейства, 2 402 552 generated tokens,
максимальная длина 36 979. Корпус продолжает пополняться: snapshot должен
фиксировать конкретный список cases и SHA, а не читать живой CSV при обучении.
Во время подготовки появился 427-й case; координатор зафиксировал cutoff
initial426 и исключение только этого последнего случая. Его ID и SHA записаны
в приватном freeze manifest. Более поздние ingests не входят в серию.
Все 417 прежних cases сохраняются. Метки и family membership внешних folds
проверяются против прежнего OOF. Новые случаи принадлежат тем же семьям.

SHA исходных HDF5, manifest SHA, case ID, stop_reason=eos и payload SHA для
использованных массивов проверяются при extraction. Полные sequences и
membership остаются приватными в игнорируемом `.runtime`.

Основная независимая единица — семейство. Для GRU сначала получают вероятность
каждого случая, затем усредняют внутри семьи. Коэффициенты loss каждого случая
обратно числу случаев его семьи, поэтому их суммы по семьям одинаковы. Отдельный
Adam step на case и gradient clipping не гарантируют равное влияние семей на
обновления оптимизатора; это не объявляется точной семейной оптимизацией.
Tabular baselines обучаются непосредственно на семейных средних признаках.

Существующие внешние folds неоднократно просматривались. Всё исследование
считается exploratory; нового нетронутого final test здесь нет.

## Вход и арифметика

Geometry имеет форму `[tokens,36,13]`; flatten сохраняет порядок
`block*13+channel`. Один канал даёт 36 координат, два — 72, три — 108,
все — 468. Порядок: r2, a2, m2, ra, rm, am, a_plus_m2, h2, u2,
ru, uh, rh, h_minus_r2. Это скалярная геометрия, а не сырые hidden vectors.

Алгебраическая избыточность:
`a_plus_m2=a2+m2+2*am`; `h_minus_r2=h2+r2-2*rh`.
u и h отражают реально округлённые состояния модели; нельзя молча заменить
их теоретическим `r+a+m`. Отклонения двух идентичностей измеряются отдельно.

Сохраняются все prompt/generated tokens, все 36 блоков, включая whitespace,
service и EOS. Нет Q/content masks, временной обрезки, resampling, chunked
градиента или TBPTT. Primary — generated; дополнительно prompt-only и
prompt+generated (полный prompt перед полной generated sequence).

Перед GRU: фиксированный `sign(x)*log1p(abs(x))`, затем train-only среднее
и масштаб по равновесной смеси family/case/token distributions. Минимальный
масштаб 1e-3. Для raw/learned/L1 zscore явно ограничен [-20,20]. PCA обучается
на unclipped standardized train moments, после проекции её вход в GRU явно
ограничен [-20,20]. Число clipped coordinates сохраняется по cases приватно.

PCA и L1 никогда не обучаются на validation/test. PCA использует полные
train covariance moments, без случайного семплирования токенов. L1 —
logistic regression на train family means, C=1, liblinear; максимум 32/64
ненулевых координат. Если L1 не оставляет координат, используется явно
отмеченный constant-input GRU control, а не скрытый fallback.

## Запланированная серия

Фиксированный GRU: одна полная sequence — один Adam step; optional linear
projection → GRU одного слоя → последний h → линейный logit. BCE,
семейные веса, gradient norm clipping=1.0; hidden=8, lr=0.001, 3 эпохи.

26 fixed arms на каждом из 10 внешних folds: все 13 отдельных каналов без
сжатия; 468 без сжатия; learned 8/16/32/64; PCA 16/32/64; L1 max32/max64;
prompt learned32, prompt+generated learned32; output3 GRU.
Отдельно свежие length и simple geometry tabular baselines на тех же cases.

78 пар и 286 троек проходят дешёвый logistic screening по семейным mean/SD
в 3 внутренних group folds только внутри исходного innertrain. Для каждого
outer fold затем обучаются 2 лучшие пары и 2 лучшие тройки без сжатия.
Существующие 8 validation-семейств выбирают лучшую пару и тройку; outer test
используется только после этого. Полный expensive scan 364 комбинаций не
проводится. Все screening candidates и все реальные GRU attempts сохраняются.

Под top-k пользователь понимает число групп CV. Для learned32 nested search
проходит k=2→3→5: сначала 9 сочетаний hidden 8/16/32 и lr 0.0003/0.001/0.003,
затем 3 лучших, затем 2 лучших. Каждая trajectory до 7 эпох, checkpoints 1/3/7;
выбор — средний family logloss внутренних folds. Это staged search, а не
изолированная оценка причинного эффекта k. Все этапы группируются по family_id.
8 исходных validation-семейств дают диагностику финального выбранного fit.

Выбранная nested настройка повторяется с seeds 42/142/242 без повторного
подбора. Fixed arms используют seed42. Не выбираем лучший seed на outer test.

## Бюджет, контроль и отчёт

Hard cap всей серии — 24 часа. Верхний предел: 702 GPU trajectories
(260 fixed + 40 combinations + 370 nested + 30 selected seeds + 2 runtime
pilots), 10 920 дешёвых logistic screening fits. Runtime pilots — по одной
эпохе raw468 и learned32 на исходном innertrain первого fold; test не читается.
Если прогноз не укладывается в cap, нужен пересмотр протокола координатором.

Подготовительный checkpoint соответствует 10% практического этапа: readable
код, frozen membership, synthetic checks и label-blind extraction 42 случаев,
покрывающих длины. Он не означает, что обучение уже выполнено. Перед первым
обучением — новый независимый Sol review без истории; после результатов —
другой новый независимый Sol review. Изменение метода требует нового review.

Leakage, NaN/Inf, OOM, исчерпание времени останавливают серию. Неудачные
attempts сохраняются; нет слепого рестарта или автопродления бюджета.

Отчёт: primary pooled family AUROC/logloss, AP/Brier/balanced accuracy;
mean-fold metrics отдельно; paired family bootstrap относительно двух
baselines, 2000 стратифицированных повторов. Bootstrap условен на корпусе
и trained models. Повторные seeds показывают только часть training variability.
Matched417 subset новых OOF пересчитывается отдельно; прежние 417 models
не используются для прямого paired вывода.

Итоговый конспект должен содержать ход работы, изменения, все попытки,
таблицы, метрики, интервалы и ограничения. Private predictions/fold IDs
нужны для независимого пересчёта; в Git их не включать.

## Журнал подготовки

- Создан отдельный worktree `C:/Dev/AIMO-geometry-gru-study`, ветка
  `research/geometry-gru-study` от d15556e. Чужие изменения не затрагиваются.
- Прежние `features.py`, `predictor.py`, `experiment.py` уже обслуживают иной
  интерфейс. Для совместимости использованы четыре scoped файла
  `geometry_gru_features/predictor/experiment/support.py`, без нового framework.
- Synthetic checks проверили оси flatten, знаковый log для больших значений,
  moments, неизменность train transform при применении к test, градиент через
  первый токен и family probability averaging.
- До pre-run review ни один predictor не обучался и не оценивался на данных.
