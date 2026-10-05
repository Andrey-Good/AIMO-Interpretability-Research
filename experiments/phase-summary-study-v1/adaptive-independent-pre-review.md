# Независимая PRE-проверка адаптивного метода

Вердикт: **APPROVE — метод в указанном текущем пакете; это не разрешение запуска.**

Рецензент: новый одноразовый GPT-6.1 Sol, без истории предыдущих проверок и их выводов. Проверка read-only, кроме этого файла. Проверено 2026-10-05 около 01:31 UTC. Предыдущие reviews, внешние прогнозы и внешние метрики не открывались; обучение, оценка моделей и пересчёт внешних метрик не выполнялись. Использован aimo-review для проверки существенных утверждений.

## Что выдержало проверку

- Фактические SHA текущих шести исходников, пакета и synthetic receipt совпадают с нейтральным описанием. Единственное изменение относительно сохранённого fixed source — experiment.py; training/features/support остаются прежними. Проверен сам патч и соответствующие функции в фактическом исходнике.
- `adaptive_keep` требует `new_loss < base_loss - 1e-4`; `round_candidates` допускает предложенный вариант только при `round_decision == keep`. Discard действительно исключён из итогового набора. Если keep улучшает выбранную базу, но не лучший существующий вариант, конечный минимум корректно оставляет лучший существующий вариант.
- `adaptive_preflight` вызывается до `evaluate_candidate`. Ключ отражает используемые поля модели и внутреннего обучения. Logistic игнорирует neural/LR поля; C игнорируется neural моделями; Identity-проекция не различается по неиспользованному compression; count-only MLP не различается по длине нулевого входа, count-only GRU различается. Проверены случаи архитектурных дублей, C aliases и реальных отличий. Для внешнего refit корректно исключены диагностические bounds и исходный lr: до каждого шага задан полный LR replay, scheduler не влияет без validation.
- Внутренние split формируются по семьям внутри собственного outer-train; scaler и covariate scaler обучаются только на train соответствующего fit. Равные суммарные case BCE коэффициенты на семью — обучающий objective, а среднее вероятностей внутри семьи с последующим семейным logloss — selection objective. Они различаются намеренно и применяются последовательно. Основная внешняя метрика — pooled family OOF, отдельно от mean-fold и row метрик.
- Все десять full round packet SHA совпали с manifest; каждый пакет имеет 38 fixed записей плюс собственную continuation. Машинно сверены собственные train-family IDs с frozen fold и provenance 117 ссылок на inner fits в каждом пакете: ни другой outer fold, ни outer-refit context не обнаружены. Outer predictions не входят в схему пакетов. Текущие proposer/critic gate требуют пакет и config SHA, существующую собственную базу, fresh proposer и другого fresh critic. Фактическую чистоту будущих agent context должен обеспечить координатор; boolean сам по себе её не доказывает.
- `run_adaptive_endpoint` замораживает все десять algorithm choices до чтения fixed inference. Reuse проверяет effective model, refit epochs, полный replay LR, собственный fold, seed42, точные ordered train IDs, отсутствие validation IDs, frozen input/preparation SHA, исходные training code SHA и checksum prediction файла. Membership, family, label, fold, finite probability и original attempt ID проверяются перед копированием. Меняется только имя алгоритма; исходные вероятности и provenance сохраняются. Внешние прогнозы не используются для выбора.
- `cached_fit` связывает обычный кэш с config, train/validation IDs, context, seed, epochs/LR, freeze, preparation и code SHA. Новая experiment SHA создаёт новый обычный ключ; специальный reuse явно обходит ненужный повтор старого точного refit после selection freeze. Transform сохранён из train; inference использует его. Fixed log cache содержит только label-blind arithmetic; stage gate проверяет его и prepared arrays по SHA.
- Исходный budget совпадает с immutable константой: 1791132439.9424725 → 1791175639.9424725, ровно43200s, без продления. Neural epoch/minibatch guard сохраняет3600s для final; supervised job имеет исходный hard deadline. До каждого фактического fit проверяется root maximum; сейчас1718 при1678 receipts, то есть максимум40 новых попыток. GPU cache admission, allocator capacity и epoch checks сохраняют2500MiB. Epoch cap помечен `not_converged_epoch_budget`, а не convergence.

## Ограничения и обязательные условия следующего этапа

Критических правок метода для этого SHA не требуется. Оба текущих root gates имеют `approved=false`, fresh review/user remarks ещё не подтверждены; APPROVE здесь не открывает их. Замечания должны быть переданы пользователю, затем требуется новое root authorization. Для каждого fold всё ещё обязательны свежий собственный proposer и другой свежий critic, с передачей только текущего fold packet и метода. Нельзя давать им другие inner scores, сводный рейтинг или внешние прогнозы.

Старые `maximum_fit_ceiling`, `resource_forecast_protocol.maximum_total_actual_fits` и resident forecast ещё содержат1728. Исполняемый hard guard берёт1718 из текущего root-run-gate, а revision packet явно задаёт1718; поэтому расширения сейчас нет. Это устаревшая запись, не новое разрешение. При подготовке новых gate нельзя восстанавливать лимит из1728;1718 и максимум40 новых попыток должны остаться явными. Если эти поля обновляются в reviewed packet/code, SHA и относящиеся к ним разрешения необходимо обновить согласованно.

При контрольном времени1791163902.187 до deadline оставалось примерно11737.755s; опубликованный empirical reserve11050.264s ещё помещался с запасом около687.491s. Это наблюдение, не гарантия и не будущая resource admission. Перед каждым запуском координатор должен обновлять остаток времени и сохранять резервы; имеющийся forecast `core_fits_within_remaining_budget=true` относится к уже завершённому core и сам по себе не подтверждает остаточную адаптацию. All800 scenario16023.558s не помещается. Нельзя сокращать epochs или продлевать deadline ради завершения. При timeout/OOM/NaN/leakage сохраняется частичный результат; неполный adaptive algorithm не получает внешние метрики.

Synthetic receipt подтверждает чистые CPU проверки новых pure functions для текущего code SHA. Это не настоящий checkpoint и не полный интеграционный прогон `fixed_prediction_reuse`; его checks для ten-freeze, source receipt и provenance дополнительно проверены по коду. Изменённая inference reuse ещё не исполнялась на реальных внешних прогнозах в этой проверке. Перед признанием результата нужна другая свежая POST-проверка фактических настроек/предсказаний/provenance и aggregation.

72 семьи ранее наблюдались; это exploratory nested CV. Много вариантов и adaptive selection не дают pristine-test, causal или multiplicity-adjusted подтверждения. Фиксированный family OOF bootstrap в finalizer не учитывает повторное обучение/CV uncertainty; его трактовка должна сохранять записанное ограничение. Никаких выводов о качестве моделей эта PRE-проверка не делает.

## Точные проверенные SHA256

| Артефакт | SHA256 |
|---|---|
| neutral-pre-review-packet.json | 83f49a844f83e16ccef1bda44f629e0f621fac520f9c6605c5d1c4cf838ec70b |
| adaptive-pre-neutral.md | 73368bc4fc62c5d5675c361305e1d10e06f87c4dacd2c827b9368bda96a290d5 |
| adaptive-method.patch | e1d7fe19c8b5d39524e829c7f633f5e25989339c9edfe320b0347a0d21025da1 |
| adaptive-neutral-review-receipt.json | 146e94574c8eedc27f48bc977d40a6cc7e4448d7fa68205ee77294c7d1198e18 |
| adaptive-patch-tests.json | b97a9d57e0f49550311ae4d1ebd2efe9c85962ad37e1598b6aefca2a880e1ee7 |
| adaptive_patch_checks.py | 2965bfa8275317dfec61469c624b73eda5aac74a66ab53aaff5c4965a0056392 |
| research/phase_summary_features.py | 0d78b065458fc6cf3ae4f84bf977ae094debc7510bbc9b4f0dcac265afa98797 |
| research/phase_summary_predictor.py | 8ef6a24a83db0de8bbc146e10b8e3ede7e973ff132b1e0c951ff40d7d7769264 |
| research/phase_summary_experiment.py | 352d2203f33e6518e5d316bf0fd2551815a8ea84fe9c6543acb9cf56de82232c |
| research/phase_summary_support.py | 51b74af6a5e416e265481d9d5813598d690be221653b4207c92381cc0da2d692 |
| research/geometry_gru_support.py | 2e5f746ad7a49fa16a506e5a792cd77c60ac6cb88b813e4846aba108bb681784 |
| research/length_removed_predictor.py | e379d4b550ed2216c72295e1d8aa36f235830908caa2dc3854d7ec2c890dfa11 |
| fixed-frozen-source/research/phase_summary_experiment.py | e18f7645456a1d2e8960dcefdda30ea376a742a10e1ea5c6ef0d5f95458fe25c |
| fixed-frozen-source/neutral-pre-review-packet.json | def64680e23186863a81e4eb81e613bbc37a81c6fc6702b4bad12693b1c4122c |
| fixed-frozen-source/snapshot-receipt.json | 32b4619c7cf4701033722e8b6351a9df1271283ecbca94378ba0657aec18c698 |
| fixed-endpoint-set-freeze.json | 14e56afecd60a1a07d401f7b5d61e70373979575a8b6c94693d18a1958ae6746 |
| input-freeze.json | ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475 |
| preparation-receipt.json | 12c1eb10f754f2c2595477cd302e2ad9b144404aeadaa1308d0e66a6b4894168 |
| fixed-log-cache-receipt.json | 9d293992f60fc5d072eacf5c905ed3fb8977d668d6e34fc45d47ab2281541e5a |
| round-packet-manifest.json | ccb99627994d9dad4ac0bbf7e2375c433c9e8769fbf70cfe8a7d738a9d0edd93 |
| round-compact-manifest.json | 96ef84fb20fa819c0dcc7d7293139fb40b328d6f20e000222c78bdec05ccbe69 |
| root-run-gate.json | a0ca6e03a777edf4fadeb2efaa2d0389dd2bd96039c55e6894eca06dbec15c53 |
| root-resource-gate.json | 4912869017947e045b7ee7a0140ea5acc7ed053bf650965d465cd66478c81292 |
| resource-forecast-resident.json | f122f7000e28e7a7ee1fc98ce6aa7c238f10c52db173a917e26d2d3d02028545 |
| budget.json | b9b469829efc364635e6ea9dd0aa6cb1744b1dc8da578ad847907ed2996812d2 |

Full packets1..10 проверены по SHA из проверенного round-packet-manifest; их содержимое не служило для выбора варианта. Большие prepared arrays/log arrays, исходные426H5 и модели повторно не хешировались: проверены stage guard, их receipt SHA и неизменность соответствующего кода. Это ограничивает текущую проверку метода и provenance, а не отменяет обязательный byte check stage gate перед fit.
