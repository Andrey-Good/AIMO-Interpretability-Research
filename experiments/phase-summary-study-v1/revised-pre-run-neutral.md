# Нейтральный пакет перед resident calibration

Цель: измерить время/память новой реализации на трёх bounded fits перед ресурсным
решением по исходному исследованию38 endpoints. Четыре прежних pilot fits сохранены
с исходным кодом/packet. Новые scientific fits не запускались.

Packet: `.runtime/phase-summary-study-v1/neutral-pre-review-packet.json`;
SHA256 `ba0507da8f4c7c30e5e2f27856ecf612db1c21afb3f63c1d8e79e32675ab3365`.
Фактические код, data/fold hashes, candidate configurations и policies находятся в нём;
точный русский метод — `PLAN_RU.md`. Все private данные остаются внеGit.

Планируемая calibration: sequential CUDA geometry/h/joint raw GRU +теже14 counts,
compression64/hidden32, diagnostic minimum80/maximum160epochs, checkpoint eligible1,
AdamW .001/weight decay.01/dropout.1/batch16,LR warmup10/ReduceLR20/patience50.
Fixed outer7/inner3 выбран только по largest case counts: train262/validation126.
Метрики family mean probability/logloss и полный epoch history сохраняются приватно;
его quality не меняет глобальную сетку. Только фактическое время/память идут в forecast.

Изменения метода серии: checkpoint eligibility epoch1 независимо от диагностического
minimum80/160; exact median inner best epochs без80floor; pointwise median inner LR
traces replay при outer refit. Все десять selections фиксируются до outer predictions.
Порядок core12 затем remaining26, all10folds для каждого endpoint; внешний quality
закрыт до окончательного запрета всех новых fits. Omitted/incomplete имена явные.

Технический cache: label-blind FP64 log cache фиксирует исходную арифметику; scaler
train-only. FP32 входы fit переносятся вGPU единожды. Проверены exact input/order,
CUDA logits/loss и bitwise gradients между staging/resident без optimizer updates.
No-fit профиль largest64/32: h/joint inputs1.831/1.837GB, memory plan2.603/2.610GB,
доступно4.865GB сверх2500MiBreserve. CPUprep/H2D измерены отдельно; NN timing ещё нет.
Memory gate учитывает inputs+10×parameter bytes+две input batches+512MiBworkspace;
disk reserve8GiB проверяется перед каждымfit. Зафиксированы negative memory/gate tests.

Доказательства приватно: `resident-equivalence-tests.json`, `resident-cache-profile.json`,
`math-and-freeze-tests.json`, `revision-boundary-tests.json`, `resident-forecast-tests.json`,
`revised-packet-freeze-verification.json`, исходные JobObject lifecycle tests.
Новый actual forecast отсутствует до approved calibration. Forecast algorithm проверен
на synthetic timing fixture; он публикует empirical/160/cap400–800 sensitivity,
1.536585 outer ratio,50% allowance,90min coordination+60min aggregation/review reserve.
Ресурсный gate требует affirmative root approval и SHA actual calibration/forecast;
per-endpoint resource admission и максимальное число actual fits1727 обязательны.

Старый root gate не разрешает calibration или серию новой версии. Для calibration
нужен новый hash-bound gate: scope=calibration_only, allowed_stages=[calibration],
maximum_actual_fits=7 (четыре прежних+три новых), fresh_sol_review=true и
remarks_delivered_to_user=true. Полная серия им не разрешается.
Запуск только под Windows JobObject: create suspended, assign before resume,
kill-on-close и исходный deadline1791175639.9424725 Unix, без расширения бюджета.
