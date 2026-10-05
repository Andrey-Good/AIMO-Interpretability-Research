# Независимая PRE: APPROVE

Дата: 2026-10-05. Проверен фактический нейтральный packet `c5ef98cb513a6039d571aa86db4cda9d30319b1be163c91acf0cd454b9ed9163` и перечисленный ниже код ветки `research/phase-summary-adaptive` от `d7833e53f622aac82f92d534c51f170ae9331486`. Это новый одноразовый независимый PRE; прежние PRE/POST выводы и история чата не читались. Новые гипотезы не предлагались. Обучение, оценка предиктора, GPU allocations и скачивания не выполнялись. Единственная запись рецензента — этот файл.

**Решение: APPROVE для указанного packet и кода. Критических исправлений перед запуском нет.** Это научная/техническая рецензия, а не уже открытый launch gate: на момент проверки обе новые gates false, budget unanchored, новых fit receipts 0. Координатор должен передать пользователю замечания ниже, выполнить свежую ресурсную проверку и открыть matching PRE/root/resource gates; защищённый scientific launch должен создать новый immutable 14400s anchor до запуска child, включая child startup и повторную проверку входов. Старый бюджет не продлевается.

## Проверенное

- Фактически пересчитаны SHA packet, шести source files, плана, input freeze, reference manifest, frozen proposals, preparation receipt, CPU receipt, math proof и двух resource forecasts. Все совпали с packet. Проверены все 2210 файлов metadata из readonly-reference manifest и все 13 исходных/raw/signed-log массивов по их SHA. Полная отдельная проверка массивов заняла 51.594s. Новый preparation receipt byte-identical исходному.
- Проверены 50 копий файлов сохранённых предложений/role packets по SHA, ровно десять исходных configurations. В записанных provenance metadata proposal timestamps предшествуют исходному parameter closure `1791169312.8269305`. Новые предложения запрещены. Это подтверждение непрерывности сохранённых записей; отдельно восстановить человеческий доступ к ранее sealed результатам по этим файлам нельзя.
- Независимо пересчитано AST-сопоставление `View`, всех predictor functions/classes и обоих dependency modules: signatures исходного и нового кода совпадают с training-math-proof. Модель, transforms, семейные веса BCE, batching, optimizer, warmup, checkpoint eligibility и LR replay сохранены. Импорты намеренно направляют read-only feature arrays в исходный DATA_CACHE, а новые fit artifacts и identity — в отдельный CACHE.
- Проверены реальные 380 исходных outer-refit receipts для всех 38 fixed endpoints: completed status, seed42, исходные train-case IDs, отсутствие outer validation, input/preparation SHA, config, epochs и LR соответствуют своим ownfold inner records; median best epochs и pointwise median LR с last-held extension пересчитаны из трёх inner histories. Canonical identity SHA соответствует имени fit folder во всех 380 случаях. Все receipts используют именно fixed-training code hashes.
- Текущий исходный `phase_summary_experiment.py` имеет SHA `352d2203f33e6518e5d316bf0fd2551815a8ea84fe9c6543acb9cf56de82232c`, тогда как historical fixed-training identity содержит `e18f7645456a1d2e8960dcefdda30ea376a742a10e1ea5c6ef0d5f95458fe25c`. Полная byte-equivalence этих двух orchestration versions не заявляется. Features/predictor/support/dependencies совпадают с historical training SHA; actual fit settings/identities проверены выше, математическое equivalence сопоставляет неизменный training code, поэтому это не блокирует reuse замороженных predictions.
- Receipt CPU-tests SHA совпал; он содержит 67 passed checks, scientific_fits0/GPU_calls0, synthetic reuse с float/attempt preservation и отказом при provenance mismatch. Исходный check script прочитан, но повторно не запускался: он пишет artifacts и не нужен для независимой проверки уже подтверждённого кода.
- Данные: 426 уникальных cases, 72 families с единообразной меткой внутри каждой семьи, 36/36 семей по классам, исходные десять outer family folds. Inner selection не получает outer predictions: новые candidates учатся только на своих outer-train трёх family inner folds; no-op/dedup учитывают effective configuration и игнорируют name; keep строго `new_loss < own_base_loss - 1e-4`. Дальнейший winner выбирается из своих fixed38, своей continuation и своего candidate только при keep.
- Все десять winner/config/median epochs/LR schedules записываются до source prediction reading или новых outer refits. Reuse требует exact effective refit configuration, epochs, LR, seed42, train IDs, source code/input/preparation receipts и unchanged original prediction checksum. Вероятности и old attempt ID копируются, а не пересчитываются. Fixed fits повторно не запускаются. Этот PRE не читал сами исходные outer probabilities.
- Primary metric — pooled 72-family OOF после arithmetic mean case probabilities внутри семьи. Pooled426-row и mean10-fold отдельно. Парные comparisons с frozen old_length/rich_counts/rich_counts_mlp используют те же семьи. Bootstrap resamples paired families отдельно по классам, seed104004/2000, с корректным направлением logloss improvement и AUROC delta.
- Ресурсная сумма независимо пересчитана: `2003.1503538674542 + 1857.75903490384 + 3600 + 120 + 60.73416829109192 + 208.22206000011647 = 7849.865617062503s < 14400s`. Включены 30 inner cap400, ≤10 outer refits с cap800 sensitivity, полный final reserve и overhead checks. Это forecast с observed timings/25% margin, не доказанный hardware upper bound. Maximum40 new fit receipts и minibatch/epoch reserve3600 плюс внешний deadline ограничивают перерасход; неполный результат не принимается как OOF.
- Writer isolation проверяется по resolved paths; reference hashes проверяются на launch, перед новыми fits и после завершения. Новый immutable anchor binding не позволяет подменить старым 12h budget или автоматически продлить новый. STOP проверяется до launch/anchor и каждым training minibatch. Windows child создаётся suspended, membership JobObject проверяется перед resume; kill-on-close/owned cleanup/external deadline не затрагивают чужие процессы. Сохранённые last checkpoints/history/receipts позволяют диагностировать partial attempts; неуспешный exact fit не повторяется молча.

## Обязательные границы выполнения и выводов

1. Выполнять только frozen10, ≤40 новых fits, отдельный четырёхчасовой бюджет без сокращения согласованных epochs или изменения меток/семей/folds. До anchor нужна новая live GPU/resource admission; внутри каждого GPU fit actual cache/model/workspace estimate и allocator должны оставить ≥2500MiB. Проверенный snapshot/CPU metadata estimate не является GPU execution proof. Пользовательский STOP/NaN/budget exhaustion прекращают серию с сохранением partial artifacts.
2. Только после всех десяти selection freezes читать source outer probabilities. После выполнения другой свежий независимый POST должен проверить actual reused prediction hashes/values/attempt IDs, все новые diagnostics, full426-case/72-family coverage и comparator membership; synthetic reuse не заменяет эту фактическую проверку.
3. Продолжение остаётся exploratory post-hoc: прежние outer results уже известны, хотя десять proposals были сохранены до исходного closure/reveal по provenance records. Оно не даёт pristine independent test и не позволяет causal claim. Pointwise95% CIs условны на фиксированных OOF, без поправки на множественные сравнения, прошлый поиск и вариабельность повторного обучения. Проверка не должна превращать прежний post-hoc minimum в unbiased winner.
4. До нового POST результат имеет статус awaiting independent POST; не принимать partial/uneven OOF, не переписывать accepted experiment/budget и не публиковать private cases/predictions/logs.

## Проверенные SHA256

| Объект | SHA256 |
|---|---|
| neutral-pre-review-packet | c5ef98cb513a6039d571aa86db4cda9d30319b1be163c91acf0cd454b9ed9163 |
| phase_adaptive_features.py | 146f6626ca90bd6ddaeca58798cefc9d25140fb8d508084213d4a2c8d238f1d1 |
| phase_adaptive_predictor.py | 03711f0843596e22c0369cabfa4ee975eb438d06c31bbd29218e5d8f40101484 |
| phase_adaptive_experiment.py | 59911566fe238b4f821ab362b5b2d3d5892113976cfbf61b601ac008965e7b75 |
| phase_adaptive_support.py | b056f977faf773b0fe7c625c4bd909362b11617a5f9336c0ab6a2d0f450f2854 |
| geometry_gru_support.py | 2e5f746ad7a49fa16a506e5a792cd77c60ac6cb88b813e4846aba108bb681784 |
| length_removed_predictor.py | e379d4b550ed2216c72295e1d8aa36f235830908caa2dc3854d7ec2c890dfa11 |
| PLAN_RU.md | 619ddc75396a9d9340190e517458da96bb593a9fdab9cc1f37d5b1673e5a9ffc |
| input-freeze.json | ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475 |
| readonly-reference.json | d8127b68e5222e0d0e2e2b05f3e7ded1dd085897e450177071518c1f35157bee |
| frozen-proposals.json | d1700646b1543941e560a381b88b70deb72db05b6eb233a4260dc1adaa55a82a |
| preparation-receipt.json | 12c1eb10f754f2c2595477cd302e2ad9b144404aeadaa1308d0e66a6b4894168 |
| CPU-tests.json | 3c09e31470722f439902f1744d8c31b15db8de5e35ac51471c1936b6dc596b71 |
| training-math-proof.json | 825e326b939e7e238a6dfada6ad319fe4b6f60b710a0d26ea22e7f94eda42603 |
| resource-forecast.json | 363fa41d3bcd090cda3766faf1ef210c6ead9cc550fe9786bfe2b6d0a1433c09 |
| memory-forecast.json | 370b721e6e425b7162932ae805b37fc0867321d4458baa7e56f7c4830d126fa0 |
| unchanged old budget.json | b9b469829efc364635e6ea9dd0aa6cb1744b1dc8da578ad847907ed2996812d2 |

Полные 13 array SHA и 50 proposal-file SHA проверены против списков в packet/frozen-proposals; отдельные изменённые source/metadata файлы или новый packet требуют соответствующей новой проверки.
