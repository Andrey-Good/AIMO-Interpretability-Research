# Фактическая калибровка ресурсов

После technical IO recovery завершены ровно три новые calibration fits; architecture,
inputs, batches, optimizer/loss, checkpoint selection и frozen folds не менялись.
Предыдущая failed geometry42 сохранена, не заменена: всего8attempts,7completed/1failed.
Supervisor6832/child26748 exited0, JobObject cleanup complete. Original deadline
1791175639.9424725 (09:47 YEKT 2026-10-05) не менялся.

| Calibration GRU,64 compression/32 hidden | Seconds | Diagnostic epochs | Parameters | Peak allocated GB | Peak reserved GB | Min CUDA free GB |
|---|---:|---:|---:|---:|---:|---:|
| Geometry |8.478|80|17,665|0.035|0.044|7.399|
| h |26.367|80|2,108,161|2.035|2.070|5.373|
| Joint |22.585|80|2,114,817|2.039|2.080|5.362|

GB здесь decimal bytes/10^9. Actual CUDA free/reserved/allocated/peaks записаны на
каждой эпохе; reserve2500MiB выдержан. Все три остановлены validation plateau после
diagnostic minimum80. Это ресурсные наблюдения одного inner split, не outer performance
и не основание глобального выбора признаков. Checkpoint eligibility1 сохранена;
оптимальность более длинного обучения или перенос на новые семьи не проверены.

Measured mean epoch cost including history/checkpoint write:
geometry0.0865s,h0.1146s,joint0.1142s. Остаток total-fit cost вне этих epoch timings
(подготовка/размещение/финальная запись и учёт)1.56/17.19/13.45s соответственно.
Прогноз сохраняет group preparation cost, учитывает actual outer/inner ratio1.536585,
50% allowance и90min coordination+60min aggregation/post-review. Longer/adaptive
резервируют не меньше160epochs даже при calibration stopping80.

| Scope/scenario | Forecast hours |
|---|---:|
| Core12 all10 + longer/adaptive + coordination/final reserves |5.90|
| All38, empirical stopping cost |12.37|
| All38,160epoch sensitivity |14.62|
| All38, fixed400/longer-adaptive800 caps |23.69|

При формировании actual packet оставалось9.47h. Core12 допущен отдельным root gate;
полное выполнение всех38 не обещано. Каждый endpoint сначала завершает selections
и refits всех10folds. Дополнительные26 требуют следующего ресурсного решения;
их план сохраняется, omitted/incomplete имена будут указаны явно. Outer quality
остаётся закрытым до окончательного завершения любых model-selection действий.

В code guard full_series_approved=true означает разрешение stages после calibration,
а фактический scope текущего gate ограничен core12+prespecified longer+fresh-reviewed
fold-local adaptive rounds. Approved endpoint phase=core, all38_execution_approved=false.
Max678total=8existing+600core(480inner/120refit)+30longer+30adaptive+10adaptive-refit.
В gate planned candidate_names38 связывают неизменный план; approved_candidate_names12
явно определяют разрешённые fixed fits. Остальные endpoints не разрешены этим gate.

Private artifact SHA256:

- pre packet `def64680e23186863a81e4eb81e613bbc37a81c6fc6702b4bad12693b1c4122c`
- calibration `b1b5757a082b34c4abb61518ef731bc5dd432a6dd2ac973d858c07ad4a78d70b`
- forecast `fc55a23731cd2a21e24fc178a8e579f9d494a44fea8db7b31ed804df463ee4e2`
- calibration supervisor `cae411111dba2bcb57d370b03c22fa5b811e67bda68106164d547f4a3527258e`

Истории, receipts, checkpoints, OOF и fold IDs приватны. Итоговые научные выводы
требуют actual complete endpoints и отдельной свежей POST-проверки.
