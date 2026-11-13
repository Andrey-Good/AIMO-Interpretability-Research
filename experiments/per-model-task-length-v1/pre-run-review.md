# Независимая PRE-рецензия: HOLD

Дата: 2026-10-06. Проверен нейтральный пакет `per-model-task-length-v1`, SHA256
`7f682c7293185fa66c2fe8d6be3337e09bc0ba1c1662a5a7b5d5ead52a9de472`.
Проверялись текущие четыре файла метода, их сохранённые snapshots, фактические
prepared rows, шесть локальных закреплённых источников и retained DeepSeek payload.
Предыдущие рецензии и выводы координатора не использовались. Обучение и оценка
обученного предиктора не запускались; CPU fixtures ограничены арифметикой,
разбиениями, метриками и проверкой идентичности файлов.

## Существенная ошибка, блокирующая запуск

**GPT: одна семантическая задача пересекает train/validation под разными family ID.**
В закреплённом `aimo-interp/train-main-v2` строки `source_row=48` и `77`
описывают один и тот же подсчёт способов заполнения сетки Sudoku 3×9.
Единственное отличие — приведённая иллюстративная заполненная таблица. После
удаления блока `\\begin{array}...\\end{array}` тексты строго одинаковы;
оба имеют длину 747 Unicode-символов. Текущий `audit()` объединяет только
строго одинаковый текст либо объявленный dataset/problem ID, поэтому присваивает
разные семьи `33c24bdfaae2...` и `4ab03c2a86d3...`.

Фактическое воспроизведение `folds()` без fit показывает:

| Разбиение | Fold | Строка 48 | Строка 77 |
|---|---:|---|---|
| Outer, seed 42 | 0 | validation | train |
| Outer, seed 42 | 1 | train | validation |
| Full selection, seed 2026 | 0 | validation | train |
| Full selection, seed 2026 | 2 | train | validation |

Строка 48: effort high, label True; строка 77: effort medium, label False.
Разные labels законны для разных efforts и должны остаться двумя наблюдениями.
Их объединение в одну семью не означает объединение или усреднение labels.
Текущие 21 GPT text-group нельзя называть 21 независимой семантической семьёй.
Даже при отсутствии текстовых признаков одинаковая задача и её длина попадают в
обе части оценки, а family weighting и bootstrap считают её дважды независимой.
Это меняет единицу анализа, подбор и интервал неопределённости.

**Критерий снятия HOLD:** задать проверяемый canonical family ID для этой пары,
сохранить исходные тексты, labels, efforts и provenance; проверить все фактические
уникальные train-main задачи на аналогичные формальные/иллюстративные варианты;
заново сформировать prepared data и все outer/inner/full-selection folds.
Убедиться, что каждая semantic family целиком остаётся на одной стороне каждого
разбиения и все необходимые train/validation folds содержат оба класса.
Отдельно обосновать политику близких числовых вариантов, например строк GPT 47/71
с одной формулой и изменёнными числовыми параметрами: сходство само по себе не
доказывает общий original ID, но требует явной проверки и ограничения вывода.
Обновить фактические group counts, folds, SHA bindings и нейтральный пакет.
Исправленный пакет требует другого нового независимого PRE-рецензента до fit;
эта рецензия не разрешает запуск после незарецензированного изменения.

## Что выдержало проверку текущего пакета

- SHA256 четырёх файлов метода и snapshots совпадают с пакетом. Все шесть
  JSON/parquet SHA совпадают; фактические model ID, тексты, identity fields и
  explicit boolean/NULL labels совпадают между закреплёнными parquet и JSON.
  NULL исключён без восстановления метки по max_drop; legacy aliases не
  приравнены к официальным checkpoints. Новые fits ограничены Qwen/Olmo/GPT.
- Текущие точные text-groups не пересекаются внутри folds. Для Qwen 12 rows и
  Olmo 9 rows воспроизведены заявленные class-complete folds; для GPT 37 rows
  class-completeness также подтверждена, но semantic-group correction изменит
  folds и требует повторной проверки. Разные GPT effort labels не усредняются.
- Единственный фактический вход — log1p(raw Unicode character count).
  Weighted mean/SD и family weights обучаются только на training rows каждого
  fit. Проверены ручные примеры Unicode/whitespace, scale и zero-variance floor.
- Код перебирает 12 заданных конфигураций; pooled inner family-weighted accuracy
  при threshold 0.5 определяет выбор, затем logloss и заявленный порядок простоты.
  Outer predictions не входят в выбор; final parameters выбираются отдельным
  grouped CV на всех labelled rows и затем refit на всех этих rows. Ручные
  fixtures выбора и mixed-label family-weighted metrics прошли.
- Olmo использует фиксированную конфигурацию с 2-fold descriptive OOF без tuning.
  Majority baseline использует train-only family-weighted prevalence, а метрики
  baseline и модели считаются на одинаковых validation rows. Bootstrap
  перевыбирает семьи с сохранением каждой копии как отдельного bootstrap cluster.
- В `run` связаны packet/code/prepared SHA и точный study-model scope. Запуск
  должен идти через supervised action `run`, который ограничивает отдельный
  процесс 1800 с на search и 3600 с на всю серию. Прямой внутренний action
  `execute` не даёт hard watchdog. Фактический watchdog/timeout не проверялся
  запуском fit. CPU/Torch сети не вызывают GPU, tokenizer или model downloads.
- SHA пяти retained DeepSeek файлов и исторического ZIP
  `ec0afa86ab0ffe2efa2c07d7db039fb86974fb39e8af4f67cf81759434d8bfb2`
  подтверждены. Экспорт копирует их без изменения и передаёт DeepSeek вызов
  в прежний трёхаргументный интерфейс; общий wrapper поддерживает legacy
  двухаргументный вызов. Новая DeepSeek оценка не выполнялась.
- Экспорт проверяет allowlist кода/весов и оставляет данные, predictions, folds
  и curves в private runtime. Skywork явно исключён; artifact обозначен
  STAGE-ONLY-NOT-SUBMISSION-READY. Нет основания считать его готовым единым
  submission. Export/inference parity и container/backbone execution ещё не
  происходили и относятся к будущей POST-проверке.

## Пределы будущего результата после исправления

Qwen и особенно Olmo имеют очень мало независимых семей и отрицательных labels.
Один seed и 12 кандидатов не оценивают вариативность подбора/инициализации;
условный family bootstrap с фиксированными OOF predictions также её не оценивает.
Он не устраняет возможные нераспознанные общие источники задач. Nested CV защищает
оценку от прямого выбора по outer quality, но не создаёт большой независимый тест.
Нельзя называть выбранную сеть глобально лучшей архитектурой, доказанно сходящейся
или превосходящей baseline по обобщению лишь по точечному OOF ACC.

Row accuracy — official-compatible отчётная величина; criterion подбора в этом
пакете — family-weighted accuracy. Смешанные усилия GPT и разная кратность семей
означают, что это разные целевые величины. Cross-model сравнения также относятся
к разным наборам задач и классов. Final full-refit не имеет новой независимой
оценки: его качество нельзя подменять resubstitution ACC или выдавать nested
OOF за прямую оценку именно окончательных параметров. Curves сохраняются как
descriptive evidence, без гарантии convergence. В POST нужны actual OOF
probabilities/fold IDs, фактические выбранные configs, итоговые curves,
проверка refit rows, privacy allowlist и byte identity DeepSeek.

**Решение: HOLD. Fit count этой рецензии: 0. Критическое условие — исправленная
semantic-family grouping и новая независимая PRE-проверка её фактических folds.**
