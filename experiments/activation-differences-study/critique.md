# Независимая критика перечня

Дата: 2026-09-30. Прочитаны только checklist.md, data-context.md и aimo-review/SKILL.md.
Новые данные, source code, значения массивов и существующие эффекты не проверялись.
Вердикт: перечень научно пригоден для exploratory анализа; как исполнимый протокол пока недостаточно определён.
Ниже блокеры относятся к запуску/интерпретации следующего опыта, а не требуют нового сбора.

## Что уже достаточно

- Корректно названы 72 независимые семьи, семейная агрегация и ограничения raw: 6 семей, 4/2.
- Защищены family folds, train-only transformations, inner-only tuning и приватные OOF/fold IDs.
- Верно различены M2 и variance, ID и амплитуды, logit shift и confidence, до/после token state.
- Полно охвачены сохранённые группы и явно названы отсутствующие tensors/causal evidence.
- Указаны EOS selection, collector/limits, length confounding и исторически просмотренные CV.
- Исключены причинные выводы, независимость токенов и перебор миллионов комбинаций как минимум.

## Блокеры и точные исправления

1. **Цель метки и отбор корпуса пока не установлены.** Процедура historical_robust не перепроверена;
   канонический пул/исключения неизвестны. До смыслового вывода описать происхождение метки:
   модель, условия, число перефразов, правило присвоения, использованные ответы и момент разметки.
   Проверить доступные локальные manifests/records без изменения labels. Если восстановить нельзя,
   именовать estimand только «ассоциация с имеющейся исторической меткой в accepted-EOS корпусе».
   Не утверждать перенос на исходный пул или независимое предсказание устойчивости при совпадении
   ответов, участвовавших в разметке, с анализируемыми. Отсутствие provenance — ограничение,
   а не разрешение придумывать критерий метки или обязательно собирать новые данные.

2. **Общий шаблон не задаёт число проверок.** Mean/median/tails/time/depth на каждой группе
   превращают 20–40 гипотез в сотни/тысячи. Planner фиксирует точные scalar definitions, masks,
   windows, layer ranges, effect/statistic и единое множество inferential tests до просмотра эффектов.
   Остальные карты/координаты/формы распределений получают отметку descriptive/exploratory.
   Назвать одну конкретную multiplicity procedure: например BY для ограниченного общего набора,
   либо обоснованный permutation maxT. B/seed/минимальный p фиксируются заранее; q не даёт
   подтверждения гипотез, выбранных после исторического просмотра этих же данных.

3. **Неполное разделение marginal и conditional выводов.** Общая permutation family labels
   требует exchangeability и не снимает collector/limit/length confounding.
   Сначала показать class × collector/limit overlap на уровне семей и случаев, mixed-family состав,
   длины и missingness. Marginal family effects допустимы с этим ограничением.
   Для условного вывода заранее выбрать подходящий adjusted statistic и допустимые permutations
   либо ограничиться descriptive sensitivity без adjusted p. При отсутствии overlap не заявлять,
   что найден «сигнал активаций независимо от сбора». Match/bin правила не выбирать по эффекту.

4. **Prediction contract не завершён.** Выбрать один доступный момент данных и единицу input:
   для минимума — полный EOS ответ и объединение имеющихся вариантов новой семьи.
   Проще обучать на одной равновесной строке агрегированных признаков на семью; альтернативно
   точно задать family weights и family score aggregation. Проверить реальные fold memberships,
   двуклассовость test folds и запрет перехода вариантов между train/test.
   Для fixed heads inner CV не обязательна; любой выбор features/penalty/model по scores идёт
   только внутри outer train. Старые CV результаты и checkpoint scores не должны менять протокол
   под видом независимой проверки. Любая адаптация фиксируется как новая exploratory попытка.

5. **Length-only baseline слишком неопределён.** Заранее определить log1p(G), Q/R/A counts,
   prompt length, missing indicators и регуляризацию; одинаковые folds и scoring у всех heads.
   Описать rank/collinearity handling для зависимых counts; простая линейная поправка не доказывает
   полного устранения нелинейной длины. Нужны fixed-prefix и overlap sensitivity, но не обязательное
   добавление ещё одного большого model search. Отдельно full-answer и early prediction;
   total length, tail, A presence и family variants недоступны для early claim.

6. **Бюджет и 10% не измеримы.** 50 fits не учитывают extraction, bootstrap/permutation, fitting
   transforms и review. Planner задаёт work units, ресурсные пределы и точное место остановки.
   Практичный checkpoint: pilot extraction на заранее выбранных label-blind 10% case IDs,
   без inferential итогов; определить rounding, входит ли pilot в финальный кеш и правила продолжения.
   Дисбаланс pilot не исправлять подбором после просмотра labels. Измерить peak RAM/throughput;
   если потолок нарушен, согласовать сокращение до полного исполнения, не расширять бюджет молча.

## Минимальный исполнимый набор

1. Заморозить hash/IDs/folds/provenance, availability, masks и 24 scalar definitions/tests.
2. Один последовательный CPU extraction, включая дешёвые label-free summaries всех групп;
   raw только descriptive, sparse только snapshots выбранных позиций, не полная token distribution.
   Запрещать undefined ratios при почти нулевом denominator; проверить finite/FP16 и identity
   norm(mean)^2 + diagonal variance с правильным n и одинаковыми masks в малом sample.
3. Family-balanced effects и CI для 24 scalars, например B=4999 permutations и 2000 family bootstraps
   из компактного кеша; конкретную multiplicity/CI цель фиксирует planner. Семейный bootstrap
   должен сохранять классы для AUROC; интервал фиксированных OOF не включает переобучение.
4. Constant + пять fixed regularized configurations: length; length+output; length+geometry;
   length+vector summaries; length+all. Не выбирать «лучший» вариант как новый confirmed result.
   Сохранить paired family OOF, primary pooled AUROC/logloss, разницы с length и явную агрегацию.
   Pooled cross-fold AUROC зависит от сопоставимости score scales; fold AUROC отдельно, не смешивать.
5. Interaction candidates, тройки/четвёрки, PCA/coordinate maps и nonlinear comparator отложить;
   перечень этих возможностей достаточен, выполнять каждую для полноты не требуется.
6. Два независимых Sol reviews до/после training/evaluation плюс checkpoint review по установленной
   последовательности. Checkpoint reviewer проверяет correctness/ресурсы, не выбирает эффекты.

Это достаточный первый exploratory этап. 72 семьи не гарантируют мощность; широкие CI и null
результаты не доказывают отсутствие различий. Fresh confirmation без нового разрешённого независимого
набора здесь нет. Commit и статистические запуски на этапе критики не создавались.
