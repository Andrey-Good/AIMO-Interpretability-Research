# Независимая PRE-проверка phase-Q full-data submission

Дата: 2026-10-06. Итог: **HOLD для текущего пакета до одного исправления контроля входов**. После исправления допустим один фиксированный fit головы; эта проверка не удостоверяет готовность реального удалённого DeepSeek runtime.

Проверенный фактический SHA256 нейтрального пакета:
`39251a3f58226b2a770e98edad0eafdec8e86d4ddbba183c735a46290f430aeb`.

Рецензент получил только нейтральный пакет и фактические файлы. Предыдущие рецензии не читались. Прочитаны AGENTS.md и aimo-review/SKILL.md. GPU, обучение, новая оценка обученного предиктора, inference backbone, установка и скачивание не выполнялись. Существующая .venv использована исключительно для чтения CPU-массивов и локального tokenizer.

## Единственное необходимое исправление перед fit

В `research/phase_q_submission.py:217` функция `train()` повторно сверяет reviewed SHA кода, protocol/receipt, ready.csv, freeze и трёх исторических NPY. Однако `View` заново открывает две дополнительные H5 и берёт их moments; их whole-file SHA в `train()` не сверяется с `packet.data.extra_cases`. При изменении H5 после подготовки/pRE обучающие mean/M2 могут измениться, хотя все существующие проверки gate проходят. Это разрыв привязки фактических входов к пакету.

Минимальное исправление: до создания View/_fit проверить для обеих дополнительных строк их membership и whole-H5 SHA против `packet.data.extra_cases`, затем пересоздать пакет/его SHA. Повторить только проверку изменённого guard и текущего SHA; новый полный аудит 428 H5 не нужен. Предыдущие 426 examples при fit читаются из уже повторно хешируемых NPY.

## Что выдержало независимую проверку

- Фактический SHA пакета совпал с поручением. Все заявленные SHA кода, канонических collector/store файлов, protocol, preparation и CPU-contract совпали; CPU receipt совпадает с вложенным содержимым пакета.
- Ready содержит 428 уникальных строк и 72 семейства, 36/36 по семейным меткам, 213/215 по меткам строк. Старые 426 membership, labels, H5 paths/SHA и generated-token fields совпали с freeze; весь family-label mapping неизменён. Две новые whole-H5 SHA сейчас совпадают с ready/packet.
- Хеши трёх исторических NPY совпали и с пакетом, и с фактическим preparation receipt. Независимо сопоставлены все элементы 426 cached arrays с текущими H5: совпадение после нормализации формы [4,36,4096] versus [4,147456], ноль несовпадений. Полные исторические H5 повторно не хешировались; необходимые для текущего fit moments сравнены напрямую.
- Для всех 428 H5 проверены integrity manifest, model ID/revision/tokenizer SHA, native FP16, effective YARN attention_factor=1.0, EOS, case/family membership и формы moments. Пять collector-version SHA являются provenance strata, а не доказательством отсутствия любого численного различия версий.
- Для всех 428 фактический offline tokenizer воспроизвёл prompt IDs и полностью содержащиеся question-token offsets/qmask; число Q tokens равно сохранённому count. Наибольший сохранённый prompt — 156 токенов. Ready problem text не подменяет manifest input: известные Unicode-различия допустимы при использовании actual manifest input для проверки.
- Для всех 428 проверены конечность и точная арифметика serving signed-log features: 36 блоков, по 4096 means и sample variances; variance=M2/(n-1) в FP64, округление FP32 до FP64 signed-log. M2/variance не перепутаны с суммами. Missing covariates на всех строках равны [0,0,0,1,0,0,0,1].
- Все 30 referenced inner receipts существуют и completed; diagnostics/config совпадают с selection-freeze. Для каждого fit train/validation раздельны по семействам, а fitted_families совпадают с train. Median best_epoch ровно 5, pointwise median LR ровно [0.0001,0.0002,0.0003,0.0004,0.0005]. Функция frozen_protocol не читает outer metrics/probabilities. Это подтверждает источник epoch/LR, не доказывает независимость более раннего человеческого выбора метода от всех исторических результатов.
- Фактический `_fit` подходит для full refit: all428 train, пустая validation, fixed5epochs, seed42, equal total family weight, train-only coordinate transform across blocks, floorSD=.001, clip±20, batch16, AdamW/gradclip1. Serving Head совпадает с параметризацией исторического Head: shared8192→32, GRU32→16 по глубине, 8 covariates, dropout.1, sigmoid .5.
- Новый Capture собирает post-residual decoder-block h до global final RMSNorm. Порядок 36 блоков/CPU FP32 Welford и Q-only original prefill/use_cache=True соответствуют каноническому сборщику. Генерация в serving не нужна для Q states; последовательность Q updates не использует merge или поздние generated tokens.
- CPU fixtures относятся к одному prefill, means/sample variance, исключению service tokens, удалению hooks, deadline до forward, fallbackFalse и трёхаргументному boolean интерфейсу. Они достаточны для этих контрактов, но не подтверждают реальный checkpoint/runtime.

## Допустимость метрик и границы вывода

Новый fit на всех 428 строках не имеет held-out accuracy. Внутренний train_family_logloss — диагностическая величина обучения; по нему нельзя заявлять generalization или сравнивать full-data train с прежним validation. Исторические данные имеют 72 независимых семейства, а не 426 независимых задач. Pooled family ACC=BA при 36/36 labels; row ACC и среднее fold ACC не обязаны совпадать с family BA. Codabench возвращает решения по supplied problems, поэтому общий score и DeepSeek-only score требуют собственных явно прочитанных denominators.

Constant R/A/G missing masks в serving — явная transfer assumption. Их фиксация делает train-constant covariate contribution той же; это не проверка поведения вне EOS-selected training support и не доказательство robustness к иным missing patterns. Q<=1 и prompt>8192 fallbackFalse корректно сохраняют определённый контракт, но coverage этих ветвей на скрытых данных неизвестен. Reasoning effort не меняет обученный prompt и не даёт отдельного подтверждения для каждого effort.

## Ресурсы, экспорт и удалённый запуск

После guard-fix и matching root gate одобряю **один** head fit: 900s internal cap, owned child 1200s external subprocess timeout, существующая nativeCUDA, reserve2500MiB. `_fit` проверяет память до размещения и после каждой эпохи, ограничивает allocator текущим free-minus-reserve; других процессов не завершает. Контроль времени внутри fit кооперативный, жёсткий внешний предел — 1200s. Свежая проверка фактического GPU/free memory непосредственно перед запуском остаётся обязанностью координатора; этот CPU review не резервирует GPU.

Allowlist экспорта состоит из трёх solution modules, small.txt, head/scaler NPZ и metadata JSON; исключаются task text, labels, private IDs, folds, raw activations/logs, keys и backbone. Функция export исключает fitted_families из scaler и проверяет exact tensor roundtrip/archive members. Реального артефакта ещё нет: POST должен проверить finite/positive scaler, все weights/shapes, exact exported transform и CPU parity обученной головы с экспортом, плюс содержимое ZIP. `export()` сама не требует POST gate; последовательность POST→export/upload должен обеспечить координатор (или добавить короткий guard, если вызов будет автоматизирован).

**HOLD для заявления “готово к подтверждённому remote inference”**: нет numerical equivalence check реального LLM, доказательства наличия pinned weights в worker cache, совместимости remote Transformers/Qwen3 loader, GPU placement и actual throughput. `local_files_only=True` не скачивает веса; отсутствующий revision или load error ведёт к allFalse. Legacy две аргументные solutions не подтверждают актуальный интерфейс; новая solution и CPU fixture принимают три аргумента, но фактический вызов competition harness надо подтвердить.

Это ограничение не блокирует head fit и не требует покупки compute/download. После независимой POST и передачи замечаний пользователю новая Codabench отправка может быть обозначена как **runtime pilot** в уже разрешённом объёме, если worker — единственная доступная целевая среда. Минимальные свидетельства pilot: действительный трёхаргументный вызов/model ID, pinned loader success, хотя бы один Q_prefill_complete и learned prediction, learned/fallback counts, время/память/завершение, затем DeepSeek score отдельно от общего. Успешная загрузка ZIP или формальный remote score сами по себе не доказывают, что предиктор выполнялся. Unsupported-model False — осознанная политика; такие модели не являются переносом наученного probe.

Итоговое решение для SHA выше: **HOLD до повторной SHA-привязки двух новых H5 в train(); затем APPROVE ровно одного bounded head fit.** До признания результата и отправки нужен новый независимый POST. Подтверждённая работоспособность remote остаётся результатом отдельного runtime pilot.
