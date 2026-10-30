# Одно внутреннее диагностическое разбиение

Ресурсный пересмотр меняет только объём оценки: один заранее фиксированный
small16 и outer1/inner1 для всех сравниваемых голов. Это exploratory single-inner
diagnostic, а не полный поиск, outer test или OOF. Никакого подбора гиперпараметров,
refit, внешних прогнозов и автоматического расширения. Исходные результаты, код
пилота, данные и бюджет сохранены. Перед запуском нужна новая точная независимая
PRE и передача замечаний пользователю; текущий gate закрыт и STOP активен.

Внутри того же freeze426/72 и прежнего StratifiedKFold3 seed1042 используются
249 train cases/42 families и 129 validation cases/22 families. Внешние 48 cases/
8 families не используются. Все представления семьи остаются на одной стороне.
Seed головы1143, hidden16, AdamW lr.001/weight_decay.1, projection32 для geometry/h,
output3 без проекции. Максимум48 эпох, patience8 по внутреннему family LL,
min_delta1e-6. ReduceLROnPlateau(.5, patience3, min_lr1e-5), gradientclip1,
4 views/microbatch и накопление8 полных cases сохраняются. Никаких бюджетных
сокращений эпох; ранняя остановка следует прежнему правилу.

Каждая сохранённая позиция используется ровно один раз/эпоху. Для interleaved
K128: M=ceil(N/128), view_j={j+t*M<N} для всех j. Whole содержит все N позиции.
Для sparse group4: view_j={j+4t<N}. Anchors имеют три позиции; phase Q/R/A
имеют по36 сохранённых block summaries, всего108. G_unsegmented отсутствует
во всех426 случаях и не создаёт фиктивных видов. Mean+samplevariance M2/(n-1)
и explicit masks сохраняются; summary не превращается в токенную активацию.

Семья имеет массу1/F, case1/(F*C_family), каждый view массуlen(view)/N.
Loss — BCE каждого view с inherited task label. Нормировка обучается только
на train с теми же весами по всем позициям; маски/отсутствующие координаты
обрабатываются прежним scaler. Оценка: len(view)/N mean вероятностей → case,
затем equalmean cases → family. Порог.5; основной ACC, рядом BA/LL/AUC/Brier.
Сохраняются приватные case predictions/fold IDs, кривые, лучший checkpoint и LR.
Парный class-stratified family bootstrap5000 сравнивает головы на тех же22
validation families. Эта выборка используется и для ранней остановки: метрики
оптимистичны, CI условный и не учитывает retraining, CV, multiplicity.

Порядок фиксирован до качества: output_whole → output_interleaved128;
anchors_all → anchors_individual_views; phase_all → phase_individual_views;
sparse_all → sparse_interleaved4; geometry_contiguous128 → geometry_interleaved128.
Whole-vs-fragment output — первичное сравнение. После него дешёвые matched groups
повышают покрытие источников прежде дорогой geometry. Для geometry whole-сравнение
не заявляется. Вторичный output_contiguous128 допускается только после всех пяти
пар, если по времени ещё помещается; historical phaseQ не входит в этот этап.
Всего не более11 научных fits, каждый одна fixedconfig/oneinner, без tuning.

Пилот измерял только два train epochs и не вычислял validation. Прогноз для каждого
endpoint: seconds/2/pilot_train_cases ×249×48×1.5; для не измеренного split companion
ещё×2. Отдельно в консервативной прогнозе: та же цена train case ×129×49×1.5
(и×2 companion) для48 epoch validations плюс одного finalpredict. Это эвристическая
оценка времени, не измерение скорости validation. Entry/exit/startup/setup overhead
46.4360s×1.5 плюс600s включён в admission; pairing CPU work входит в этот tail.

Каждая следующая matched pair допускается целиком по фактически оставшемуся времени
до запуска первого fit. Перед каждым fit повторный admission резервирует текущий и все ещё не завершённые endpoint этой пары вместе с validation, final prediction и общим tail. Отказ до control не запускает fit; отказ после control сохраняет неполную пару без сравнения. Предыдущие фактические
времена могут освободить место для следующей пары; validation качество не используется
для маршрутизации. При недостатке времени — checkpoint STOP, без скрытой смены эпох,
конфигов или источников. Частично завершённая пара сохраняется, сравнение до второго
полного fit не признаётся. Общий отрицательный вывод не разрешается этим этапом.
После пяти полных пар без predefined signal допустимо лишь предварительное описание
«в этом fixed inner diagnostic не наблюдали predefined signal», с обязательной fresh POST.

После полной пары, если fragment голова правильно классифицирует минимум на две
validation families больше matched control при пороге.5 и её family LL не хуже
control, фиксируется preliminary useful signal и STOP для решения пользователя.
Правило задано до fits; частичная пара его не проверяет. Это не significance и
не outer gain. Автоматического outer/tuning/expansion нет.

Бюджет остаётся исходным: started1791356871.5782664, hardend1791400071.5782664,
scientific cutoff1791396471.5782664, final reserve3600s. Нового якоря нет.
Windows Job создаёт ребёнка suspended, проверяет membership, затем resume;
kill-on-close и supervisor STOP/deadline обрабатывают только собственные процессы.
Live CUDA reserve2500MiB проверяется перед каждой allocation. Input/code byte hashes
проверяются на входе и выходе защищённого этапа; input/code stat — по каждому case,
STOP/deadline — на allocation. Same-size mutation с восстановленными timestamps
может быть замечена лишь финальным byte check и аннулирует результат.

Техническая ревизия screen02 атомарно перемещает исходный STOP в уникальный архив
и проверяет именно перемещённые байты. Несовпадение или новый STOP прекращают запуск;
новый STOP никогда не удаляется. Ошибка после activation восстанавливает STOP без
перезаписи более нового. Helper проверяется до activation, весь запуск обёрнут в
обработку ошибок/owned cleanup. Local wrapper проверяет STOP непосредственно перед
ResumeThread и результаты закрытия Job/временных thread/snapshot handles.

Неизменяемая история хешируется на входе/выходе защищённого этапа, а не на каждом
validation pass. Частые guards сохраняют STOP/deadline и stat границы packet,
root gate, fresh review, scope и budget. Во всех runtime receipts остаётся
scientific_post_review_accepted=False/fresh_POST_required=True. Useful signal в
пятой паре или optional contiguous output также запрещает отрицательную формулировку.

Screen03 связывает смысл допуска с одним byte snapshot каждого packet/gate/review/
scope/budget и stage manifest: хешируются и разбираются одни и те же байты. Guard
принимает только ожидаемые SHA/stamp из этой проверки; конфликтующие duplicate paths
отклоняются. Изменение границы после проверки допуска не становится новым baseline.
Владелец exclusive claim отдельно отмечает перенос STOP. Проигравший конкурент не
восстанавливает STOP и не сохраняет общий supervisor receipt; закрывает лишь свой Job.
POST-флаги входят в сам fit receipt до JSON и .pt serialization. CI диагностики
использует фиксированные inner validation predictions, не OOF.

Output3: [logZ, entropy, chosen base logp]. LogZ — logsumexp исходных logits полного
словаря; entropy — -sum(p*logp), p=softmax исходных logits; chosen base logp —
logit[chosen]-logZ. Показатели выровнены с generated_ids[t] и вычислены до подачи
выбранного токена в следующий forward. Cache producer сохраняет output_metrics[:,:3].
Четвёртый policy logp при greedy равен0 и не входит в голову. Семантика подтверждена
кодом collector с SHA, совпавшим с metadata одного исходного H5; новая проверка всех
H5 не выполнялась. Это schema/provenance evidence, не прогнозная метрика.

Техническая версия screen04: перед ResumeThread проверяются STOP и исходный абсолютный scientific cutoff. Для рецензента включён весь исполняемый внешний geometry_gru_support.py с точным SHA. allfive_forecast_admitted означает только прохождение эвристического прогноза, не гарантию завершения.

Screen05 исправляет численную устойчивость intended train-only scaler: центральная дисперсия каждого case и weighted Welford merge в float64 с отдельной массой каждой конечной координаты. Mean/std и mask mean/std сохраняются float64; стандартизация выполняется float64, затем imputation, std floor1e-6, clipping[-20,20] и окончательный float32 для GRU. Веса family→case→valid positions и прочая математика не меняются. Дополнительная стоимость измеряется только CPU-нормировкой, без predictor evaluation/fit.
