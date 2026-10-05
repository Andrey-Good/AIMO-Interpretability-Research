# История

Подготовка: создан отдельный worktree research/phase-summary-study от ebd92b2;
чужие изменения и remote не затронуты. Заново проверены 426 H5, fixed membership и folds.
Подготовлен приватный cache шести полей (~1.88GiB). Научных fit до pre-review нет.

Синтетические проверки: ось36blocks, shapes GRU/MLP, sample variance при n≤1,
NumPy scalar JSON, train-only scaler, равные веса семей и inference mean probability.
Процессные тесты: actual suspended job assignment, deadline, сиротские descendants,
actual .venv redirector, смерть controller; чужой sentinel сохраняется.

Гипотезы, keep/discard/crash, полный epoch history, checkpoint и точные fit identities
сохраняются приватно. Значимые решения и фактические агрегаты будут дополнены после запусков.

2026-10-04: независимая PRE разрешила only4 bounded pilot, HOLD_FULL_SERIES.
Главный чат передал замечания пользователю до запуска. Пилот на exact original
packet/code завершил ровно4fit без NaN/OOM: counts0.036s, geometry17.786s,
h109.823s, joint97.893s. Supervisor returncode0, owned_job_cleanup_complete=true.
Начальный12h deadline сохранён:1791175639.9424725 Unix. Исходный packet/code/receipts
приватно архивированы; они не переписываются новой реализацией.

Рецензент отметил разницу inner/refit LR trajectories и недостаточный resource gate.
Предложенная v2 переносит median inner LR trace в frozen refit schedule, требует
affirmative hash-bound scope/resource gate и убирает allocator floor. Синтетические
LR replay/negative gates/reserve boundary tests не обучают научные модели.
Сетка38 endpoints по cap-aware forecast не помещается в12h; дальнейшие scientific
fits остановлены до нового способа исполнения и свежей PRE-проверки.

Resident revision: сохранены все38 planned endpoints, введён endpoint-major порядок
core12 по всем10folds с закрытыми outer прогнозами. GPU cache и label-blind FP64
log cache проверены без scientific fit; synthetic CPU-staging/resident CUDA logits,
loss и gradients совпали битово. No-fit профиль h/joint ~1.84GB resident inputs,
план памяти ~2.61GB против4.865GB доступных сверх2500MiB reserve.
Diagnostic minimum80/160 отделён от checkpoint eligibility epoch1; refit exact median
inner best epochs без floor и inner-derived median LR replay. Это общая методическая
поправка; quality одного пилотного fold не меняет глобальную сетку.
Подготовлена новая ограниченная calibration3 geometry/h/joint largest64/32, min80/max160,
largest-case inner split. Scientific fits остаются4 до новой PRE и root gate.
Original deadline1791175639.9424725 сохранён; прогноз actual resident epoch costs будет
составлен только после одобренной calibration. Полная серия всё ещё не разрешена.

Следующая новая PRE approved only calibration3. Exact frozen geometry fit выполнил
42epochs за5.615s и остановился WinError5 при last.pt.tmp→last.pt. Supervisor36204/
child40696 exited1/cleanuptrue; budget unchanged. Readonly load подтверждает last.pt41
и last.pt.tmp42, optimizer/scheduler/RNG сохранены. H/joint не запускались. Итого4
completed старых+1failed новой попытки; actual calibration forecast пока отсутствует.
Подготовлены technical fixes: bounded same-IO atomicreplace retry без train retry,
original budget equality/mutation rejection, longer/adaptive cost clamp>=160,
actual per-epoch GPU memory telemetry/reserve. IO tests transient/persistent и100
реальных Windows замен прошли без scientific fits. На этом этапе recovery не была авторизована.

2026-10-05: root явно разрешил3новые calibration attempts/max8total, сохранив failed42.
Completed geometry8.478s,h26.367s,joint22.585s, по80epochs. Supervisor6832/child26748
exited0/cleanuptrue. Epoch CUDA free≥5.362GB, peakallocated≤2.039GB/reserved≤2.080GB.
Actual forecast: core12+longer/adaptive+90+60min reserves5.90h, all38empirical12.37h
при9.47h remaining;160sensitivity14.62h,worstcaps23.69h. Root отдельно разрешил
core12all10 endpoint-major +prespecifiedlonger +fresh-reviewedfoldlocaladaptive;
extra26 не допущены этим решением. Protected study supervisor41156/child14360 запущен
с exactpacketdef64680..., originaldeadline и max678total. Outerquality остаётся sealed.

2026-10-05: все12core endpoints завершены на всех10outerfolds. Study supervisor41156/
child14360 exited0, cleanuptrue; wall5768.294s. Итого608actualattempts:607completed и
1сохранённая calibrationIOfailure. Resource-only summary не открывает outerquality.
Каждый neural endpoint занял235.8–753.3s в суммеfitreceipts. Запущен разрешённый
longer diagnostic: supervisor43044/child46656, originaldeadline1791175639.9424725,
assign-before-resume/kill-on-close. Следующие26ещё требуют отдельного resource admission.

2026-10-05: longer30innerfits завершены равномерно для всех10folds; supervisor43044/
child46656 exited0/cleanuptrue, wall419.661s. Root разрешил remaining26 в исходном
fixed priority с anytime admission и max1718total. Завершение всех26не обещано:
каждый endpoint допускается по remaining compute reserve до начала, все10folds
обязательны. Current gate оставляет11050.264s на adaptation/coordination/final,
включая hard60minfinal. Protected supervisor37176/child36920 started1791149157.884;
оригинальный deadline не изменён, outerquality закрыто, научный код не менялся.


2026-10-05: remaining26 завершены полностью; fixed38×10 и longer30 завершены. Supervisor37176/36920 exit0,cleanuptrue,wall12811.609s. Outerquality оставалось sealed.1678attempts(1677completed+1preservedfailure).

После терминального fixed job сохранены originalfixedsource/packet/hashes. Минимальная правка experiment.py устранила discard eligibility, semantic no-op/dedup и подготовила точный inference reuse после freeze всех10выборов. Synthetic tests и новый independent PRE APPROVE(e00adbc0…) выполнены. Все10ownfold fresh proposer→different critic APPROVE сохранены приватно.

Ресурсный допуск adaptive отклонён ДО любого adaptive fit:6349.347s remaining против6749.154s cap-sensitive reservation с3600s final reserve. Сработало заранее данное root conditional fixed38-only finalization. Положительный gate разрешал только finalize;10round gates closed. Protected supervisor22944/13268 exit0/cleanuptrue,24.03s; все parameter choices закрыты до reveal OOF. Adaptive uniformly unexecuted, no epoch shortening/deadline extension, ни одного нового fit. Итог38endpoint metrics/111pairs/37curves подготовлен; POST pending, признания/commit пока нет.


Финальная независимая POST: ACCEPT_WITH_LIMITS, SHA62f2136b35274b6f3d5c769bb37e9cb3fe87acf6ff70f05a6959c5ea52aa7a1c. Перепроверены все426H5,38×10 selections/OOF,111CI, provenance и границы выводов; обязательных правок нет. Root сообщил замечания пользователю до приёмки и принял fixed38/longer30 с указанными ограничениями. Числа и raw/private результаты не изменялись. Разрешён один локальный whitelist commit; adaptive0, no new fits/recompute/push.
