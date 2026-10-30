# Независимая проверка фактического результата

**Вердикт: ACCEPT_WITH_LIMITS.** Критических ошибок в выполненном методе, пересчёте метрик, сохранённых прогнозах или локальных экспортных артефактах не найдено. Это принятие технически завершённого разведочного опыта с ограничениями, а не подтверждение превосходства, причинного эффекта балансировки или качества финального refit на новых задачах.

Проверка выполнена отдельным одноразовым рецензентом по actual code/data/receipts/probabilities. PRE-review, старые reviews и авторские итоговые интерпретации не читались. Старые сохранённые OOF-прогнозы использованы только как исторический компаратор после проверки совпадения строк, меток, provenance, семей и fold ID. Нового обучения, optimizer, learned forward, GPU, скачивания, браузера или действий Git в этой проверке не было. Только арифметика сохранённых вероятностей, проверка файлов и SHA-coin на искусственных строках.

Проверяемый POST: `.runtime/balanced-per-model-length-v2-recovery-1/post-packet.json`, SHA256 `a074bf0f59612a9376bf78ae2fb7163edfdbc057c550ca9a32bd746d3e6494f2`.

## Код, данные и границы

Все четыре текущих файла метода совпадают с SHA в POST, launch receipt и snapshot. SHA приватных данных, frozen folds, diagnostics, full heads и frozen choices совпали с POST. Prepared rows равны точному подмножеству предыдущих prepared rows для трёх изучаемых моделей; frozen folds равны соответствующим предыдущим folds. Все 58 исходных меток — native bool; каждая сверена с pinned source JSON по provenance, model ID, effort и точному тексту. Хэши source JSON сверены с manifest. Labels не преобразуются из строк через `bool(string)`.

Для всех outer, inner и full-selection folds проверены отсутствие пересечения семей, наличие обоих классов, покрытие и соответствие глобальных индексов. Inner folds находятся только внутри своего outer train. Qwen: 12 строк / 12 семей; Olmo: 9 / 9; GPT-OSS: 37 / 19. В GPT-OSS обнаружены **две семьи с разными индивидуальными метками**. Ни семейный majority label, ни усреднённая вероятность с одной меткой здесь не заменяют исходные пары строка–метка. Семейная зависимость сохранена при пересчёте и bootstrap.

Единственный признак — `log1p(len(raw_problem))`, включая пробелы и Unicode code points. Проверены 456 сохранённых scalers: weighted mean и SD пересчитаны только по train со стандартными равными весами семей, SD floor `1e-6`; сохранённые значения совпали точно. После этого координаты приводятся к float32. Метки и validation не участвуют в scaler.

Для train семейные веса нормируются в сумму 1; затем множитель класса равен `1/(2 * train_class_mass)`. Получаются суммарные веса классов 0.5/0.5. Эти множители проверены у каждого сохранённого компонента, включая полный refit. В смешанной семье после балансировки суммарный вес семьи может отличаться от других; это соответствует заявленной формуле. Балансировка коэффициентов loss не означает одинаковую норму реализованного градиента каждого примера или класса. AdamW с decay на всех параметрах, включая biases, full batch, Tanh/linear, фиксированные LR и epochs соответствуют фактическому коду.

## Подбор, порядок и ресурсы

Независимо пересчитаны **100 candidate scores** всех full-data и outer-inner поисков из сохранённых component/ensemble probabilities. Все компоненты конечны, в [0,1], ensemble probability равна их арифметическому среднему. Для каждого stage сохранены все кандидаты, глобальные row indices и fold ID; конфигурации и seeds соответствуют сетке. Seeds — `42 + fold + member`, полный refit — `42 + member`; поиска seeds нет.

Порядок выбора проверен: максимум pooled inner **family-weighted BA** при threshold 0.5; ties — family-class-balanced logloss, количество параметров ансамбля, epochs, более сильный decay, LR, index. Независимые choices:

| Модель | full-data choice | outer choices |
|---|---:|---|
| Qwen | 11: hidden 4, LR .03, decay .1, 500 epochs, 3 members | 12, 2, 12 |
| GPT-OSS | 4: hidden 4, LR .01, decay .01, 100 epochs, 1 member | 2, 0, 4 |
| Olmo | fixed hidden 2, LR .01, decay .01, 100 epochs, 1 member | fixed, fixed |

Первые 75 ensemble trace entries содержат оба full-selection поиска до первого outer computation. Actual source сначала записывает все frozen choices, затем вычисляет outer OOF и только после всех OOF делает полный refit. Frozen choice artifact совпадает с POST/diagnostics; время его записи предшествует partial outer diagnostics и full heads. Полный refit использует эти full-selection choices, не выбирает модель по outer score. OOF оценивает nested procedure; он не является оценкой именно экспортированного финального head.

Фактический подсчёт: **456 component fits, 122400 epochs** (233 trace ensembles и 5 full-refit components). Все epochs сохранены последовательно; train/inner-validation diagnostics конечны; inner-validation curves отсутствуют у outerfit. Ограничения 460 компонентов / 127200 epochs не превышены. Protected launch завершился `COMPLETE`, exit 0; actual child PID, parent PID, nonce, anchor, interpreter, venv и PRE SHA совпадают с runtime identity receipt `PASS_BEFORE_FIT`. CPU-only/thread=1 требования проверяются до fit. Время процесса с supervisor — **155.2829533 s**, ниже search 570 s и total 1170 s; метод POST сообщает 154.3648884 s. Исходный failed start и технические probes имеют отдельный receipt; recovery не увеличивает исходный предел 1200 s: используется 1170 s с резервом 30 s.

Кривые подтверждают выполнение заранее фиксированных caps, а не plateau или converged optimum. У outerfit изменение balanced training BCE за последние 20 epochs составляет от −0.0378208 до +0.000000358; у некоторых inner fits оно достигает −0.181381. Checkpoint/seed/LR/epochs не выбраны постфактум из этих кривых.

## Независимый численный пересчёт

Все семь row/family metrics, baseline и per-effort metrics совпали с POST с абсолютным допуском `1e-12`. Accuracy использует `p >= 0.5`; logloss — индивидуальную метку с clipping `[1e-12,1−1e-12]`. Family accuracy/logloss дают каждой семье одинаковый суммарный вес. Family BA — среднее двух class-conditional accuracy с исходными семейными весами внутри каждого класса; это не macro accuracy по одной метке семьи.

| Модель | Row ACC | Family ACC | Row BA | Family BA | Row LL | Family LL | Family-class-balanced LL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | .333333 | .333333 | .312500 | .312500 | .858760 | .858760 | .857768 |
| Olmo | .777778 | .777778 | .500000 | .500000 | .827521 | .827521 | 1.607078 |
| GPT-OSS | .567568 | .570175 | .638889 | .600234 | .808219 | .967462 | 1.074213 |

Baseline probability каждого outer fold независимо сверена с долей True в **outer train с равным весом семей**, без test labels. Его Family ACC/BA/LL: Qwen `.666667/.5/.677469`; Olmo `.777778/.5/.535099`; GPT-OSS `.640351/.5/.681052`. Для GPT row baseline accuracy `.756757`, поэтому row/family accuracy нельзя смешивать.

Независимо воспроизведены все опубликованные conditional 95% intervals: 2000 перевыборок семей с seed 4242. Повторно выбранная семья получает новый bootstrap cluster ID; все её строки, метки и matched probabilities переносятся совместно. У BA и balanced LL отсутствуют одноклассовые replicates: валидны Qwen 1982, Olmo 1782, GPT 2000; у ordinary ACC/LL валидны 2000. Изменчивость обучения/инициализации/подбора не пересчитывается.

Дополнительно рассчитаны **paired conditional intervals** на тех же семейных выборках. Ниже Δ означает v2 минус компаратор; положительная BA лучше. Historical v1 — фактические предыдущие OOF для тех же строк и folds, без нового forward.

| Модель | Δ Family BA vs train majority [95% CI] | Δ Family BA vs historical v1 [95% CI] |
|---|---|---|
| Qwen | −.187500 [−.437500, .157143] | −.062500 [−.375000, .333333] |
| Olmo | .000000 [.000000, .000000] | .000000 [.000000, .000000] |
| GPT-OSS | +.100234 [−.121635, .306840] | +.055129 [−.185759, .278674] |

Интервалы не подтверждают превосходство BA. У Olmo все OOF решения True, поэтому BA .5 и её условный вырожденный interval отражают постоянную классификацию, а не отсутствие общей неопределённости. Family-class-balanced LL Olmo хуже majority: Δ `+.728133`, conditional CI `[+.428795,+1.036543]`; хуже historical v1: Δ `+.423234`, CI `[+.055005,+.795859]`. Все paired ACC/LL/BA intervals сохранены приватно; они описывают данные условно на уже полученных прогнозах, не являются скорректированным тестом множества сравнений.

Balanced Qwen candidate 12 — control с прежней конфигурацией и новым balanced loss, а historical v1 — unbalanced nested OOF. Их нельзя смешивать или выдавать изменения сетки/ансамбля/selection за изолированный причинный эффект class weights. Reused outer folds уже повлияли на дизайн v2; даже nested evaluation внутри них теперь exploratory.

## Экспорт, DeepSeek и Skywork

Main ZIP SHA256 `c6634b7f2d978471431b0e9303cc0c2ff2be05e57fc8b4f1011b30c7eda406f4`, 1115242 bytes. Small ZIP SHA256 `f4785c998e80714cf266eb3a5d51b5388452712f68e481ebaae25a7896bfd9ab`, 1115338 bytes. У Main ровно 10 разрешённых members; Small содержит те же bytes каждого member и один пустой `small.txt`. Нет private receipts, OOF, labels, row/fold IDs, raw problem strings, activation arrays или raw logs. Clean heads содержат только configs/seeds/scalers/parameters трёх новых heads и точно совпадают с full-refit artifact. Inference functions совпадают AST с фактическим кодом; solution dispatch реализует двух- и трёхаргументный интерфейс и native bool output.

Пять retained DeepSeek members побайтно совпали с предыдущим Main ZIP, SHA которого проверен. Retained NPZ содержит только числовые scalers и weights, без case data. Независимо проверены ready CSV и binding к completed fit receipt: 428 cases, 72 семьи, row classes 213 True / 215 False, семьи 36/36, суммарные исходные family coefficients классов 36/36; дополнительные class factors 1/1. SHA actual weight source совпадает с receipt. Поэтому retained objective уже class balanced; нового fit/forward и проверки H5/backbone здесь не было.

Actual exporter выполнял NumPy/Torch parity на синтетических строках для пяти новых компонентов; максимальный сохранённый error `1.8083924235856585e-7` (<`1e-6`). Clean import/interface fixtures и DeepSeek dispatch stub предусмотрены фактическим кодом и прошли до записи POST. Эта независимая проверка подтверждает точный экспорт parameters и AST, проверяет сохранённые parity receipts и **не повторяет learned forward**, согласно границе поручения. Реальный retained DeepSeek forward, удалённый контейнер/backbone и загрузка ZIP не проверены.

Skywork coin независимо сверена с SHA256 length-prefix арифметикой на Unicode, повторах, разном batch order и разбиениях batch. Ключ состоит из фиксированного domain `aimo-skywork-coin-v2;seed=20261006\0`, точных model ID, effort и raw UTF-8 problem; меток, сети или иных моделей coin не читает. Выход **детерминированный для одинакового ключа**, а не новый случайный бросок при каждом вызове. Ожидаемая .5 — свойство псевдослучайного bit при моделировании hash, не измеренная accuracy Skywork и не гарантия ровно 50/50 в конечной пачке. Предыдущие формулировки о недетерминированном/random-per-call поведении неприменимы к этому ZIP. Не проводился поиск seed или label-conditioned hash.

## Условия допустимого итогового утверждения

Можно утверждать, что три scalar networks завершили заранее заданный CPU опыт с training-only равной class loss mass, что локальные Main/Small exports готовы и что приведённые exploratory OOF metrics воспроизведены. Нельзя утверждать улучшение всех accuracy, подтверждённое BA-превосходство, причинную связь длины с robustness, plateau, независимую confirmation, качество финального refit, новую оценку DeepSeek/Skywork или remote compatibility. Крошечные 12/9/19 семей, остаточная семантическая зависимость, reused OOF и multiplicity ограничивают вывод. Conditional intervals исключают неопределённость инициализации/подбора/источников и не исправляют весь этот выбор.

Приватные собственные свидетельства проверки:

- `.runtime/balanced-per-model-length-v2-recovery-1/independent-post-recalculation-private.json`, SHA256 `c7cca1e470b77f30b03606c53f8a5b6288547f02b3dfc21dcb122d4483a9c328`.
- `.runtime/balanced-per-model-length-v2-recovery-1/independent-export-audit-private.json`, SHA256 `2a3e44dd4316ba5f871e02ad00db6e40aa0077eff2e76f2c496253fdcf1d1084`.

**Критерии, требующие HOLD:** несовпадение actual hashes/data/folds; утечка validation/test в scaler/weights/choice; missing/nonfinite component predictions; невоспроизводимые BA/ties; OOF после непроверенной подмены frozen choices; resource/identity нарушения; изменение retained bytes; private raw data в ZIP. Проверенные свидетельства не показывают ни одного из этих нарушений. Принятие ограничено описанным локальным разведочным результатом; remote submission и commit этим review не выполняются и не подтверждаются.
