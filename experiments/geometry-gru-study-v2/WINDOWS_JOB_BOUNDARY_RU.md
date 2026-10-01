# Исправление границы процессов после первого fold

Обучение остаётся остановленным. Научная проверка первого fold подтвердила1400OOFrows,25моделей,8testfamilies и train-only selection/aggregation. Первый checkpointbd6599e336122320c3ef45da4fc97ce864936b87f7d661e3a86ab070e07de41c остаётся неизменным.

RuntimeHOLD закрывается focused Windows Job Object. Supervisor создаёт non-inheritable job с KILL_ON_JOB_CLOSE, затем запускает child в CREATE_SUSPENDED, назначает его в job, проверяет membership и только после этого вызывает ResumeThread. До назначения child не может запустить фактический interpreter или descendant. Все обычные CreateProcess descendants наследуют job. Deadline вызывает TerminateJobObject и проверяет нулевой ActiveProcesses; обычный выход и finally закрывают job. При аварийном завершении самого supervisor OS закрывает его единственный jobhandle и завершает членов job, даже если shim/root уже исчез и ни один observer ещё не опросил PID.

Внешний task-ownedwatchdog остаётся отдельной защитой originaldeadline. Его rootkill теперь закрывает job: старое root-missingpoll уже не оставляет training descendant. Чужие processes/GPU jobs не включаются в job. Нормальный exit0 первого supervisor сохраняется в history и не переписывается как unknown failure.

9 actual dummy lifecycle checks прошли: fastshimexit до первого poll; исходныйdeadline killingroot/child/grandchild; root/shimkill первым и последующая orphancleanup; реальныйvenvredirector; abruptcontrollerexit; partialresult/history/OOF; побайтная сохранностьlegacyunknown; независимыйsentinel; отсутствиеrealpredictortraining/evaluation. Пакет содержит codeSHA и SHA скрипта проверок; ничего не устанавливалось.

Изменения метода/data/labels/folds/arms/selection/metrics отсутствуют. В experiment изменены только imports/runtimeapproval gate; в support — граница процессов и approvalchain. Предыдущие technicalpacket/approval и firstfoldpacket не заменяются: новый windows-job-runtime-review-packet связывает старые SHA и текущиеcodeSHA. Для продолжения нужны отдельно matching windows-job-runtime-approval и first-fold-review-approval с binding на этот runtimepacket. Старое научное approval само по себе недостаточно.

Actual private packetSHA e3629b21b944f2ea7138e93bb56e5fa70f8144e041af4156f59736e733a8178a. Прогноз61193.00s+1800sreserve при подготовке помещался в68073.83sremaining. Дедлайн1790868791.0544856 неизменен. Перед новым supervisor расчёт выполнится снова; launch — тот же source.venv Python -m research.geometry_gru_support --supervise --device cuda --resume в persistent foregroundsession, плюс отдельный watcher на его новыйactualPID.

Основание механизма: Microsoft Job Objects https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects ; ResumeThread https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-resumethread . Это runtime protection,не новая научная гипотеза.
