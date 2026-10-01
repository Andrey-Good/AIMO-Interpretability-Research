# Первый checkpoint geometry→GRU v2

Первый внешний fold завершён 30.09.2026 19:43:43 UTC. Запуск сам остановился и supervisor завершился с exit0. Дальнейшее обучение запрещено до свежей независимой проверки этого checkpoint. Общий научный результат ещё не признан.

Завершены 1/10 внешних folds и 25 моделей первого fold: две базовые модели,20 фиксированных вариантов, выбранная пара, выбранная тройка и nested learned32 с seed42. Сохранены1400case/familyOOFrows; membership,labels,усреднение вероятностей внутри семьи,метрики и отсутствие дублей сверены с frozen snapshot. Это только8 test families первого fold,не pooled72family итог.

Завершены55logicalGPUtrajectories включая pilot;56actualstarts включают одну старую прерванную попытку single_ra с неизвестной причиной. Она сохранена отдельно; новая попытка restart1 закончилась. Pilot,три ранних одиночных GRU и обе baselines повторно не обучались. Исходные4scientificcodeSHA после запуска совпадают с approval.

Основной план:20fixedarms,10outerfolds,все13singles,raw468,learned16/32/64,PCA32/64,L1max32,screening всех78пар+286троек внутри train,два GRU-кандидата каждого размера,grouped nested k2/3/5 hidden×lr/epochs и seed42. До новых результатов только по стоимости сняты seeds142/242,prompt-only,prompt+generated,output3GRU,learned8,PCA16,L1max64. Их качество и устойчивость по seed этот опыт не оценивает.

Вычисленный прогноз оставшихся9folds61193.00s+обязательные1800sрезерва помещался в71280.14sостатка. Это token-weighted эвристика,не верхняя граница. Абсолютный deadline1790868791.0544856 сохраняется; никакого нового24hокна. После новой проверки бюджет проверится снова.

Windowsvenv запускает дополнительный interpreter child; отдельный watchdog защищал всё проверенное дерево запуска. На synthetic root→child→grandchild доказано,что root-only kill оставляет дочерние процессы,а tree-kill завершает всё дерево и сохраняет независимый sentinel. Watchdog находился вне trainingtree,сверял PID,creationtime,exe,cmd и workspace и завершился нормально после supervisor. Следующий запуск требует нового task-ownedwatchdog на свой supervisorPID.

Private first-fold-review-packet SHA bd6599e336122320c3ef45da4fc97ce864936b87f7d661e3a86ab070e07de41c. Прогнозы,foldID,innerpredictions,attempts,models/transforms/checkpoints и watchdog identity остаются в ignored.runtime. Публичный документ не содержит private family IDs или сырых активаций.

Текущие ограничения: exploratory corpus и прежний просмотр folds; один fold не доказывает устойчивость; ранний nested pruning может исключать медленно обучающиеся параметры; длина последовательности может объяснять часть связи; связь не доказывает причинность. CUDA determinism не обещается. Другое свежое независимое заключение потребуется после всей серии.
