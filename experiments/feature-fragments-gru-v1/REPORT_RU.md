# Принят предварительный диагностический checkpoint

На одном fixed inner split раздельные три сохранённых anchors выполнили заранее заданное правило:16/22 верныхсемейств против11/22, familyLL ниже. Серия остановлена после двухполненныхпар/четырёхfits. Это предварительный оптимистичный сигнал для обсуждения, не подтверждённое outer/OOF преимущество или причинный эффект длины фрагмента.

| Endpoint | Верно | ACC | BA | LL ↓ | AUROC ↑ | Brier ↓ | Эпох / best |
|---|---:|---:|---:|---:|---:|---:|---:|
| output whole |14/22|0.636364|0.636364|0.647094|0.785124|0.227365|39/31|
| output all interleaved128 |15/22|0.681818|0.681818|0.668329|0.661157|0.237549|48/47|
| anchors all |11/22|0.500000|0.500000|0.668642|0.884298|0.238307|9/1|
| anchors individual views |16/22|0.727273|0.727273|0.568063|0.818182|0.190323|25/17|

Output исправил3семьи и испортил2: net+1, ACC+4.55pp, условный pairedACC CI95%[-13.64,+22.73]pp. LL/Brier/AUROC ухудшились; полезныйкритерий не выполнен. Anchors исправил8семей и испортил3: net+5, ACC+22.73pp, CI[+4.55,+40.91]pp. LL/Brier снизились, AUROC снизился. Контрольanchorsall предсказывает отрицательныйкласс приthreshold.5 для всехсемей, но имеетAUROC.884: отсутствие сигнала не доказано. ИзмененияLL/Brier отдельно не доказывают улучшение калибровки. Отличаются GRU reset, supervision и pooling, не только длина.

Оценочныеединицы22семьи, не129cases/516предсказаний/тысячиviews. Та же validation управляет checkpoint/LR/stop и отчётом; остановка ещё выбирает первуюполезнуюпару. Bootstrapусловен наfixedpredictions и исключает selection/retraining/CV/split/seed/multiplicity. Положительнаянижняяграницаanchors CI не даёт подтверждённойзначимости. Других metric CI нет. Старые75% на72outerfamilies напрямуюнесопоставимы.

Fixedsmall16/seed1143; max48/patience8. Whole/anchorsALL/anchorsindividual остановились через8эпох послеbest31/1/17; outputI128 достиг48cap/best47. Финальныеметрики относятся к LL-checkpoints, не maxACC илипоследнейэпохе. Views/завершённую train эпоху:249/13182/249/747. Scalervaluesfloat64совпадаютвнутрипары. Приватно сохранены per-casepredictions/foldIDs/checkpoints/истории; CPUпроверка для текущихрезультатов закрыла риск zip-усечения scores(). Самкод не изменялся; явные length/unique/finite/range assertions остаются будущейправкой для новогоPRE.

ПолезныйUSERcheckpoint оставил phase/sparse/geometry/optionaloutputC128 неисполненными. Это не завершениевсехпятигрупп и не общийотрицательныйвывод. Научныйпроцесс exit0, ownedcleanup;STOPактивен,gatesзакрыты. Серия≈71.71min, суммаfit≈70.47min, комбинированныйstartup/verification/finalprediction overhead≈74.49s; часыисходногобюджета непродлевались. Встроенные allocationguards резервировали2500MiB, но наблюдаемыеVRAM/forecast не гарантируют непрерывныйрезерв илиhostRAM.

НовыйотдельныйCLI reviewer был запрошен какgpt-6.1-sol/high,fresh/nohistory; trustedlaunchreceipt подтверждает отдельныйпроцесс. ACCEPT_WITH_LIMITS — статическаяоценка предоставленныхкода/предсказаний/CPUсвидетельств: reviewer самостоятельно не исполнялкод,непересчитывалметрики,нехешировалфайлы/кеши ине проверялbinarycheckpoints. Rootпринял только этотпредварительныйcheckpoint после передачи замечанийпользователю.

Неизученныеграницы: полноеinputfreeze/определение historicalrobustnesslabels не данырецензенту; метки повторнонеаудировались. Bestweightbinary provenance поддерживается кодом/согласованностью, не независимым stateснимкомлучшейэпохи. Scalerпроверен executor CPU, не пересчитанreviewerизtrain. Collectoridentity непосредственнонаблюдалась уодногоmanifest; прежниеpayload/cacheаудиты принятыпоreceipt. Float64не возвращаетточность,утраченную вFP16/float32. Helperhash→отдельныйloaderread имеетраскрытоеTOCTOU; полнойфорензическойгарантии нет.

Старыеfit/rawPOSTreceipts остаются byteexact с pendingPOST-флагами на моментсоздания. Отдельныйacceptedreceipt и result.json авторитетны только для принятогоограниченноговывода. Новыхfits/refit/inference/expansion безрешенияпользователя нет. Коммит локальный; публикация/push не выполняются.
