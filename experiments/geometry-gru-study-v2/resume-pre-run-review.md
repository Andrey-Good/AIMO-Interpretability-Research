# Независимая targeted pre-resume проверка

**Решение: HOLD.** Текущий код не допускается к возобновлению до исправления M1. Эта проверка касается сохранности попыток, возобновления, OOF и ресурсных ограничений; она не признаёт научный результат.

Проверен пакет `.runtime/geometry-gru-study-v2/technical-resume-review-packet.json`, SHA256 `c4dee6655ed3436d6764cde201f5cc3d1f4eab6ec98180bae90b6d358598f8d3`, actual experiment/support, receipt и код scoped synthetic checks. Предыдущие заключения рецензентов не читались. Новое обучение и оценка реального предиктора не запускались; воспроизведение M1 использовало копии JSON во временном каталоге.

## M1 — требуется исправление перед запуском

`research/geometry_gru_support.py:111–118`, вызов из `:173–175`: `mark_interrupted_attempts()` обходит все JSON со статусом `started`, включая сохранённые попытки от прошлого процесса. Реальный legacy `outer1-single_ra.json` имеет именно этот статус. При будущем внешнем дедлайне функция перезапишет его статус, причину и текст ошибки на `interrupted_external_deadline` / `ExternalHardTimeout`. Это ошибочно приписывает старую неизвестную остановку новому дедлайну и нарушает заявленную неизменность старой попытки. `find_fit()` сохраняет старый файл при restart (`research/geometry_gru_experiment.py:135–154`), но этот последующий путь отменяет сохранность.

Actual synthetic reproduction: legacy JSON скопирован без изменений в temporary cache; добавлена новая активная restart-попытка; вызвана actual `mark_interrupted_attempts()`. Результат: `legacy_bytes_preserved=false`; legacy и current оба стали `interrupted_external_deadline`. Настоящий legacy файл после проверки остался побайтно неизменным. Существующий тест `external_timeout_marks_active_attempt` проверяет активную попытку, но не соседство старой неизвестной остановки с новой активной попыткой.

Критерий устранения: timeout marking должен охватывать только попытки, принадлежащие текущему supervisor launch; допустима явная передача набора активных путей/launch identity или исключение архивных prior paths, которое корректно работает и до создания restart. Старый interrupted JSON и его неизвестная причина должны остаться побайтно неизменными. Добавить synthetic case с legacy `started`, текущей активной попыткой и completed attempt: меняется только текущая активная попытка, старый и completed файлы сохраняют bytes/history. Пересобрать code/test/neutral technical packet hashes и повторно предъявить только исправленный путь и свидетельства.

## m1 — малая несогласованность описания

`research/geometry_gru_experiment.py:41` по-прежнему обещает prompt-only и prompt+generated arms; `:54` обещает output3 GRU baseline. Actual `fixed_arms()` (`:72–85`) содержит ровно 23 arms, все 13 singles, raw468, learned8/16/32/64, PCA16/32/64, L1max32/64. Runtime protocol overrides `fixed`, removed list и budgets (`:59–69`) согласованы с resource reduction; цикл refit (`:581`) использует только seed42. Это metadata correction, а не обнаруженная смена выбора по outer metric. Удалить обещания снятых arms из sequence/baselines и отразить их как не выполненные по бюджету; затем обновить packet/hash. Эта малая правка сама по себе не требует менять научную схему.

## Подтверждённые части

- Actual четыре code SHA совпадают с packet и technical test receipts; snapshot SHA совпадает с packet; SHA файла 16 tests совпадает с packet. Все 16 записанных checks имеют `true`, `real_predictor_training=false`; прочитан их исполняемый код. Полный повтор H5 audit и старых reviews не выполнялся.
- Actual `load_resume()` без обучения принял 426 cases / 72 families, 280 persisted OOF rows, 0 completed outer folds и 5 завершённых arms текущего fold: два tabular baselines и три singles. Проверены frozen case/family/label coverage, mean within family, пересчитанные family metrics, отсутствие orphan/duplicate identities и backing completed single-fit receipts (`:374–422`). Legacy completed arms обходятся по сохранённым OOF; код не делает вид, что у них есть отсутствующий checkpoint.
- Новый fit связывает config, seed, train/validation families, checkpoint epochs и snapshot SHA; completed replay проверяет SHA и identity checkpoint, сохраняет transform/model/snapshots private (`:128–172`, `:217–223`). Attempt creation запрещает overwrite (`:105–109`); restart получает новый ID и не заявляет bitwise optimizer/RNG continuation (`:135–154`).
- OOF writer сохраняет прежний prefix и запрещает duplicates/removal (`:351–362`). First-fold gate связывает approval с packet/code/input/first-fold OOF SHA (`:425–435`); после первого fold предусмотрена обязательная остановка (`:591–600`).
- Supervisor требует fresh matching approval и original snapshot (`support:76–90`), отказывается от duplicate живого процесса (`:147–150`), использует прежний absolute deadline и внешнее убийство child (`:154–175`). Actual старые supervisor/child уже не живы. Причина прежней остановки остаётся UNKNOWN; OOM не установлен.
- `.runtime/` исключён из Git. Case predictions, fold IDs, transforms и checkpoints сохраняются private; текущая проверка не выполняла публикацию и не проверяла полный будущий publish bundle.

## Ресурсный допуск после исправлений

Actual read-only пересчёт на Unix `1790794058.5298338`: forecast `72602.4313453833 s`, mandatory reserve `1800 s`, remaining `74732.52465295792 s`; запас сверх обязательного резерва лишь `330.09330757462 s`. Deadline `1790868791.0544856` неизменен. Forecast учитывает token-weighted train/prediction workload, worst measured pilot rate и фактические completed fit rates, setup 2 s/fit, +15% и CPU allowance 1500 s (`experiment:439–496`); это эвристика, не гарантированная верхняя граница.

После времени на исправление/проверку/запуск обязательно заново сравнить актуальный forecast + 1800 s с actual remaining **до любых новых fit** (`:529–537`). Если gate больше не проходит — не запускать, не продлевать deadline и не ослаблять reserve без отдельного решения пользователя. Review time входит в тот же бюджет. Даже passing gate не гарантирует полный результат; внешний deadline и honest partial result остаются обязательными. Первый завершённый outer fold требует свежей независимой проверки до продолжения; итог — другого свежего post-review.

**Для допуска:** устранить M1 и подтвердить legacy byte preservation synthetic check; исправить m1; обновить matching hashes/packet и получить targeted acceptance исправления; пройти свежий runtime gate. До этого HOLD, независимо от близости срока.
