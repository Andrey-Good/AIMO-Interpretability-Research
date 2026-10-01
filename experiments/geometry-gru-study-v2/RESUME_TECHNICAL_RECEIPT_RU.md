# Восстановление geometry→GRU v2

Статус: подготовлено для новой независимой проверки; новый GPU запуск не выполнялся.

Старые supervisor/child отсутствуют; последний журнал оборвался во второй эпохе single_ra. Причина неизвестна, OOM не установлен. Сохраняются pilot+три завершённых fit и280OOFrows двух baselines+трёх singles.

Изменены только experiment/support и план: безопасное продолжение, проверки SHA/OOF и сохранение попыток. Старый single_ra остаётся неизменным; его restart получит новый ID. Нет точного продолжения состояния optimizer/RNG. Новые завершённые fit сохраняют private модель/transform/checkpoint snapshots и SHA для reuse без нового обучения.

По ресурсам сняты seeds142/242 и шесть optional controls(prompt-only,prompt+generated,output3GRU,learned8,PCA16,L1max64) до resume. Остались20fixedarms,10outerfolds,все13singles,raw468,learned16/32/64,PCA32/64,L1max32,pairs/triples,nestedh/lr/k/epochs,seed42,length/tabularbaselines. Метки, данные, разбиения и selection/aggregation не менялись.541logicaltrajectories/1261plannedepochs; максимум542actualstarts включает старую частичную попытку.

Прогноз оставшихся работ: 67646.23s; обязательный запас1800s; остаток при пакете73849.48s. Это эвристика с worstpilot45.746s,точными split tokens,полной training-rate оплатойprediction,2ssetup/fit,+15%,CPU1500s; не верхняя граница. Дедлайн1790868791.0544856 неизменен, каждый resume снова проверяет время.

Все17 scoped synthetic CPU checks прошли: reuse completed,новыйID interrupted,запретoverwrite,OOFprefix/duplicates/labels/aggregation,changedcontract/checkpoint/inputSHA,firstfoldreviewgate,deadline/partialfailure/processkill. Реальные данные проверены без обучения:280OOFrows согласованы с progress и frozen membership.

Первый outerfold останавливает процесс для свежего independentreview. Финальный результат потребует другого freshreviewer; текущая проверка не признаёт scientific result.

Private neutral packet SHA: `573fe52a5e35de49a7dc73ceefa5233c25264b5e715bee09d5599e82c3ecdac1`.
- `research\geometry_gru_features.py`: `bda4ee113b965d20e186439378581e34c57c346c4659400941a8ef35757eee85`
- `research\geometry_gru_predictor.py`: `169873602b3ec63432e4c8279962af8e8870697d808c8e982e6d771261dace9a`
- `research\geometry_gru_experiment.py`: `2aacdac5d1e6f3ff97ea20c05a8c42c0c0614ecac8bb2734e92819acca24b343`
- `research\geometry_gru_support.py`: `8a0fcf0db3fa4941c37adc9921ec6da48541d689624dcf3d35aca48ac5b7e143`
